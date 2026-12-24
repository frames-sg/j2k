// SPDX-License-Identifier: MIT OR Apache-2.0

//! HTJ2K code-blocks for the encoder: the checks, the memory, the choice
//! between coded versions of a block, and statistics. [`ht`] codes the passes.

use alloc::vec::Vec;

use super::bitplane_encode::EncodedBlock;
use super::coefficient_view::{validate_tier1_code_block_geometry, CoefficientBlockView};
use super::encode::allocation::{checked_add_bytes, try_untracked_vec};
use crate::j2c::ht;
#[cfg(feature = "simd")]
use crate::math::{dispatch, Level};
use crate::measures::HtSegmentLengths;
use crate::{EncodeError, EncodeResult, DEFAULT_MAX_CODEC_BYTES};
use j2k_types::MAX_HTJ2K_CODED_BITPLANES;

mod candidates;
mod distortion;
mod distribution;
#[cfg(test)]
mod golden_tests;
#[cfg(test)]
mod tests;
mod tile_candidates;

pub(crate) use candidates::{
    candidate_cleanup_bitplanes, code_block_set_distortion_deltas, truncate_code_block_candidate,
    try_encode_code_block_candidate_sets_with_workspace,
};
use distortion::pass_distortion_deltas;
pub(crate) use distribution::collect_encode_distribution;
pub(crate) use tile_candidates::{
    select_tile_code_block_candidates, tile_candidate_selection_workspace_bytes, HtCandidateRange,
    HtCandidateSelection,
};

const TOO_MANY_BITPLANES: EncodeError = EncodeError::InvalidInput {
    what: "HTJ2K scalar encoder currently supports 0..=31 bitplanes",
};
const MAGNITUDE_TOO_LARGE: EncodeError = EncodeError::InvalidInput {
    what: "HTJ2K block magnitude exceeds configured bitplane count",
};

/// The encoder with its memory, one for each CPU worker.
pub(crate) struct HtEncodeWorkspace {
    encoder: ht::Encoder,
}

impl HtEncodeWorkspace {
    /// Width, height and passes that take the most memory. It goes by the number of samples, which
    /// 64 by 64 has the most of.
    const LARGEST: (usize, usize, u8) = (64, 64, 3);

    /// Allocates nothing. The blocks do, as much as they need.
    pub(crate) const fn new() -> Self {
        Self {
            encoder: ht::Encoder::new(),
        }
    }

    /// Allocates what any code-block can need, so that none of them does.
    pub(crate) fn try_with_all_memory() -> EncodeResult<Self> {
        let mut workspace = Self::new();
        let (width, height, passes) = Self::LARGEST;
        workspace.encoder.prepare(width, height, passes)?;
        Ok(workspace)
    }

    /// The most memory that one workspace takes for any code-blocks.
    pub(crate) fn allocation_bytes() -> EncodeResult<usize> {
        let (width, height, passes) = Self::LARGEST;
        Ok(ht::Encoder::needed_bytes(width, height, passes)?)
    }

    fn encode(
        &mut self,
        parameters: &ht::Parameters,
        block: CoefficientBlockView<'_, i32>,
    ) -> EncodeResult<ht::Encoded<'_>> {
        let coder = &mut self.encoder;
        let (samples, stride) = block.strided();
        #[cfg(feature = "simd")]
        let block =
            dispatch!(Level::new(), simd => coder.encode_with(simd, parameters, samples, stride))?;
        #[cfg(not(feature = "simd"))]
        let block = coder.encode(parameters, samples, stride)?;
        Ok(block)
    }
}

/// The most memory that coding a block takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HtWorkerAllocation {
    /// For the coded block.
    pub(crate) output_bytes: usize,
    /// For the worker's [`HtEncodeWorkspace`].
    pub(crate) scratch_bytes: usize,
}

impl HtWorkerAllocation {
    pub(crate) fn total_bytes(self) -> EncodeResult<usize> {
        let what = "HTJ2K Tier-1 worker allocation";
        checked_add_bytes(self.output_bytes, self.scratch_bytes, what)
    }
}

pub(crate) fn ht_worker_allocation(
    width: usize,
    height: usize,
    target_coding_passes: u8,
) -> EncodeResult<HtWorkerAllocation> {
    validate_coding_passes(target_coding_passes)?;
    let samples = validate_tier1_code_block_geometry(width, height)?;
    let quads = width.div_ceil(2) * height.div_ceil(2);
    // MagSgn has up to 31 bits for a sample, 36 with stuffing. A quad takes up
    // to 21 bits of VLC and MEL, 24 with stuffing.
    let cleanup = samples * 36 / 8 + quads * 3 + 16;
    // SigProp has up to two bits for a sample and MagRef one.
    let refinement = if target_coding_passes == 1 {
        0
    } else {
        samples / 2 + 16
    };
    let allocation = HtWorkerAllocation {
        output_bytes: cleanup + refinement,
        scratch_bytes: HtEncodeWorkspace::allocation_bytes()?,
    };
    let requested = allocation.total_bytes()?;
    if requested > DEFAULT_MAX_CODEC_BYTES {
        return Err(EncodeError::AllocationTooLarge {
            what: "HTJ2K Tier-1 worker allocation",
            requested,
            cap: DEFAULT_MAX_CODEC_BYTES,
        });
    }
    Ok(allocation)
}

fn validate_coding_passes(target_coding_passes: u8) -> EncodeResult<()> {
    if (1..=3).contains(&target_coding_passes) {
        return Ok(());
    }
    Err(EncodeError::InvalidInput {
        what: "HTJ2K scalar encoder currently supports cleanup, sigprop, and one magref refinement pass",
    })
}

/// The passes that a block gets if `requested` are asked for. A sub-band with
/// a single bit-plane has none below it to refine.
pub(crate) const fn effective_coding_passes(total_bitplanes: u8, requested: u8) -> u8 {
    if total_bitplanes > 1 && requested > 1 {
        requested
    } else {
        1
    }
}

/// Encode the cleanup pass of all bit-planes.
pub(crate) fn try_encode_code_block(
    coefficients: &[i32],
    width: u32,
    height: u32,
    total_bitplanes: u8,
) -> EncodeResult<EncodedBlock> {
    try_encode_code_block_with_passes(coefficients, width, height, total_bitplanes, 1)
}

/// Encode a block with its own workspace, see
/// [`try_encode_code_block_with_passes_in_workspace`].
pub(crate) fn try_encode_code_block_with_passes(
    coefficients: &[i32],
    width: u32,
    height: u32,
    total_bitplanes: u8,
    target_coding_passes: u8,
) -> EncodeResult<EncodedBlock> {
    try_encode_code_block_with_passes_in_workspace(
        coefficients,
        width,
        height,
        total_bitplanes,
        target_coding_passes,
        None,
        &mut HtEncodeWorkspace::new(),
    )
}

/// Encode a block so that its last pass codes bit-plane 0: with one pass that
/// is the cleanup pass, with more it is a refinement pass. `max_magnitude` is
/// the largest magnitude if the caller has it.
pub(crate) fn try_encode_code_block_with_passes_in_workspace(
    coefficients: &[i32],
    width: u32,
    height: u32,
    total_bitplanes: u8,
    target_coding_passes: u8,
    max_magnitude: Option<u32>,
    workspace: &mut HtEncodeWorkspace,
) -> EncodeResult<EncodedBlock> {
    let block =
        CoefficientBlockView::try_contiguous(coefficients, width as usize, height as usize)?;
    HtSet::finest(total_bitplanes, target_coding_passes).encode(
        block,
        max_magnitude,
        false,
        workspace,
    )
}

/// Encode the HT set whose cleanup pass codes `cleanup_bitplane`, with the
/// distortion that each pass takes away.
pub(crate) fn try_encode_code_block_set_with_workspace(
    coefficients: &[i32],
    width: u32,
    height: u32,
    total_bitplanes: u8,
    cleanup_bitplane: u8,
    target_coding_passes: u8,
    workspace: &mut HtEncodeWorkspace,
) -> EncodeResult<EncodedBlock> {
    let block =
        CoefficientBlockView::try_contiguous(coefficients, width as usize, height as usize)?;
    let set = HtSet {
        total_bitplanes,
        cleanup_bitplane,
        coding_passes: target_coding_passes,
    };
    set.encode(block, None, true, workspace)
}

/// Which passes of a block are coded.
#[derive(Clone, Copy)]
struct HtSet {
    total_bitplanes: u8,
    /// Bit-plane 0 is the lowest one.
    cleanup_bitplane: u8,
    coding_passes: u8,
}

impl HtSet {
    /// The set that reaches down to bit-plane 0 with `requested` passes.
    fn finest(total_bitplanes: u8, requested: u8) -> Self {
        Self {
            total_bitplanes,
            cleanup_bitplane: u8::from(requested > 1 && total_bitplanes > 1),
            coding_passes: requested,
        }
    }

    fn validate(self) -> EncodeResult<()> {
        if self.total_bitplanes > MAX_HTJ2K_CODED_BITPLANES {
            return Err(TOO_MANY_BITPLANES);
        }
        validate_coding_passes(self.coding_passes)?;
        let what = if self.cleanup_bitplane >= self.total_bitplanes.max(1) {
            "HTJ2K cleanup bitplane must be below the configured bitplane count"
        } else if self.cleanup_bitplane == 0 && self.coding_passes > 1 {
            "HTJ2K cleanup bitplane zero cannot carry refinement passes"
        } else {
            return Ok(());
        };
        Err(EncodeError::InvalidInput { what })
    }

    fn encode(
        self,
        block: CoefficientBlockView<'_, i32>,
        max_magnitude: Option<u32>,
        with_distortion: bool,
        workspace: &mut HtEncodeWorkspace,
    ) -> EncodeResult<EncodedBlock> {
        self.validate()?;
        validate_tier1_code_block_geometry(block.width(), block.height())?;
        // All magnitudes combined have as many bits as the largest one.
        let largest = max_magnitude.unwrap_or_else(|| {
            let row = |row: &[i32]| row.iter().fold(0, |bits, &x| bits | x.unsigned_abs());
            block.rows().fold(0, |bits, samples| bits | row(samples))
        });
        let block_bitplanes = crate::math::bit_width_u32(largest);
        if block_bitplanes > self.total_bitplanes {
            return Err(MAGNITUDE_TOO_LARGE);
        }
        if block_bitplanes == 0 {
            return Ok(empty_block(self.total_bitplanes));
        }
        let missing = self.total_bitplanes - 1 - self.cleanup_bitplane;
        let parameters = ht::Parameters {
            width: block.width(),
            height: block.height(),
            // The coder is faster if it knows that a block has fewer bit-planes
            // than its sub-band. That only changes how many are missing.
            bitplanes: block_bitplanes.max(self.cleanup_bitplane + 1),
            plane: self.cleanup_bitplane,
            // Decoders leave refinement out after 29 or more missing ones.
            passes: if missing < 29 { self.coding_passes } else { 1 },
            vertically_causal: false,
        };
        let encoded = workspace.encode(&parameters, block)?;
        // The block has the passes that were asked for. If the refinement passes
        // have nothing to say, that is a byte of zeros.
        let (refinement, sig_prop) = if encoded.passes < self.coding_passes {
            (&[0][..], 1)
        } else {
            (encoded.refinement, encoded.sig_prop)
        };
        let cleanup = encoded.cleanup;
        let mut data = try_untracked_vec(cleanup.len() + refinement.len(), "HTJ2K block output")?;
        data.extend_from_slice(cleanup);
        data.extend_from_slice(refinement);
        Ok(EncodedBlock {
            bytes: data,
            pass_count: self.coding_passes,
            zero_bit_planes: missing,
            ht_lengths: HtSegmentLengths {
                cleanup: narrow(cleanup.len())?,
                refinement: narrow(refinement.len())?,
            },
            sig_prop_length: narrow(sig_prop)?,
            mag_ref_length: narrow(refinement.len() - sig_prop)?,
            error_reductions: if with_distortion {
                pass_distortion_deltas(block, self.cleanup_bitplane, self.coding_passes)
            } else {
                [0.0; 3]
            },
        })
    }
}

/// A block without coding passes, which packets leave out.
fn empty_block(total_bitplanes: u8) -> EncodedBlock {
    EncodedBlock {
        bytes: Vec::new(),
        pass_count: 0,
        zero_bit_planes: total_bitplanes,
        ht_lengths: HtSegmentLengths {
            cleanup: 0,
            refinement: 0,
        },
        sig_prop_length: 0,
        mag_ref_length: 0,
        error_reductions: [0.0; 3],
    }
}

fn narrow(length: usize) -> EncodeResult<u32> {
    u32::try_from(length).map_err(|_| EncodeError::InternalInvariant {
        what: "HTJ2K segment exceeds u32 length",
    })
}

impl From<ht::Error> for EncodeError {
    fn from(error: ht::Error) -> Self {
        match error {
            ht::Error::Exponent => MAGNITUDE_TOO_LARGE,
            ht::Error::OutOfMemory => Self::HostAllocationFailed {
                what: "HTJ2K encoder workspace",
                bytes: HtEncodeWorkspace::allocation_bytes().unwrap_or(0),
            },
            _ => Self::InternalInvariant {
                what: "HTJ2K encoder refused a validated block",
            },
        }
    }
}
