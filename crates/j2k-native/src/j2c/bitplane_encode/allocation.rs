// SPDX-License-Identifier: MIT OR Apache-2.0

//! Conservative allocation model for one classic Tier-1 worker.
//!
//! The model deliberately separates retained output from worker-local scratch.
//! A driver can therefore account every block output for the lifetime of the
//! parallel phase while charging scratch only for simultaneously active workers.

use core::mem::size_of;

use crate::j2c::encode::allocation::{
    checked_add_bytes as checked_add, checked_mul_bytes as checked_mul,
};
use crate::{EncodeError, EncodeResult, DEFAULT_MAX_CODEC_BYTES};

use super::super::block::BlockEncoder;
use super::super::coefficient_view::validate_tier1_code_block_geometry;
use super::EncodedPart1Segment;

const MAX_CLASSIC_BITPLANES: u8 = 64;

/// Most bits one MQ symbol can renormalize: A stays below 0x10000 and every
/// coded sub-interval is at least 1, since 1 <= Qe and A - Qe >= 0x29FF.
const MAX_SHIFTS_PER_SYMBOL: usize = 15;

/// Fewest code bits in one output byte: seven after a stuffed 0xFF.
const MIN_BITS_PER_BYTE: usize = 7;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(clippy::struct_field_names, reason = "fields expose byte units")]
pub(crate) struct ClassicWorkerAllocation {
    /// Retained after the worker returns.
    pub(crate) output_bytes: usize,
    pub(crate) scratch_bytes: usize,
    pub(super) payload_bytes: usize,
}

impl ClassicWorkerAllocation {
    pub(crate) fn total_bytes(self) -> EncodeResult<usize> {
        checked_add(
            self.output_bytes,
            self.scratch_bytes,
            "classic Tier-1 worker allocation",
        )
    }
}

/// Bound output independently of scheduling. Retain each block's output but
/// charge [`BlockEncoder`] scratch only for active workers.
///
/// T.800 Annex D permits two symbols per coefficient per bitplane outside run
/// mode. A full four-row stripe column can need ten instead of eight in run
/// mode (one run symbol, two position bits, one sign and three decision/sign
/// pairs). Only disjoint full columns qualify. For `n` coefficients this adds
/// at most `2 * width * floor(height / 4) <= floor(n / 2)` symbols. Allow four
/// more per cleanup for SEGSYM. The first bitplane has only cleanup.
///
/// For MQ, `A >= 0x8000` and `1 <= Qe <= 0x5601`, so even after exchange the
/// subinterval is at least one. Renormalization takes at most 15 shifts per
/// symbol. CT starts at 12 and resets to eight, or seven after 0xFF. Thus `S`
/// shifts emit at most `floor(S / 7)` bytes before FLUSH. A carry changes only
/// the previous byte. Dropping a final 0xFF cannot increase the bound.
///
/// Raw bypass packs one bit per symbol, with seven usable bits after 0xFF.
/// Every segment consumes at least one pass. Four bytes per pass cover both MQ
/// flush bytes or one final raw byte. This encoder's block style disables
/// predictable termination. Recheck the allowance before enabling T.800 D.4.2
/// here.
pub(crate) fn classic_worker_allocation(
    width: usize,
    height: usize,
    total_bitplanes: u8,
) -> EncodeResult<ClassicWorkerAllocation> {
    if total_bitplanes > MAX_CLASSIC_BITPLANES {
        return Err(EncodeError::InvalidInput {
            what: "classic Tier-1 bitplane count exceeds u64 magnitude precision",
        });
    }

    let coefficients = validate_tier1_code_block_geometry(width, height)?;
    let bitplanes = usize::from(total_bitplanes);
    let coding_passes = if bitplanes == 0 {
        0
    } else {
        checked_add(
            1,
            checked_mul(3, bitplanes - 1, "classic Tier-1 coding-pass count")?,
            "classic Tier-1 coding-pass count",
        )?
    };

    let symbols_per_bitplane = checked_add(
        checked_add(
            checked_mul(2, coefficients, "classic Tier-1 symbols per bitplane")?,
            coefficients / 2,
            "classic Tier-1 run-length symbols",
        )?,
        4,
        "classic Tier-1 segmentation symbols",
    )?;
    let symbols = checked_mul(
        symbols_per_bitplane,
        bitplanes,
        "classic Tier-1 symbol bound",
    )?;
    let payload_bytes = checked_add(
        checked_add(
            checked_mul(
                MAX_SHIFTS_PER_SYMBOL,
                symbols,
                "classic Tier-1 payload bound",
            )?
            .div_ceil(MIN_BITS_PER_BYTE),
            checked_mul(4, coding_passes, "classic Tier-1 termination bound")?,
            "classic Tier-1 terminated payload bound",
        )?,
        16,
        "classic Tier-1 final payload bound",
    )?;

    let segment_metadata_bytes = checked_mul(
        coding_passes,
        size_of::<EncodedPart1Segment>(),
        "classic Tier-1 segment metadata",
    )?;
    let output_bytes = checked_add(
        payload_bytes,
        segment_metadata_bytes,
        "classic Tier-1 retained output",
    )?;

    let scratch_bytes = BlockEncoder::workspace_bytes(width, height, total_bitplanes).ok_or(
        EncodeError::InternalInvariant {
            what: "classic Tier-1 encoder has no plan for a valid code-block",
        },
    )?;

    let allocation = ClassicWorkerAllocation {
        output_bytes,
        scratch_bytes,
        payload_bytes,
    };
    let requested = allocation.total_bytes()?;
    if requested > DEFAULT_MAX_CODEC_BYTES {
        return Err(EncodeError::AllocationTooLarge {
            what: "classic Tier-1 worker allocation",
            requested,
            cap: DEFAULT_MAX_CODEC_BYTES,
        });
    }
    Ok(allocation)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_plan_rejects_sample_count_overflow() {
        assert_eq!(
            classic_worker_allocation(usize::MAX, 2, 1),
            Err(EncodeError::ArithmeticOverflow {
                what: "Tier-1 code-block sample count",
            })
        );
    }

    #[test]
    fn worker_plan_separates_retained_output_from_scratch() {
        let plan = classic_worker_allocation(64, 64, 31).expect("valid Part 1 code-block plan");
        assert!(plan.output_bytes > plan.payload_bytes);
        assert_eq!(
            Some(plan.scratch_bytes),
            BlockEncoder::workspace_bytes(64, 64, 31)
        );
        assert_eq!(
            plan.total_bytes().expect("plan total fits"),
            plan.output_bytes + plan.scratch_bytes
        );
    }
}
