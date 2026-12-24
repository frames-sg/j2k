// SPDX-License-Identifier: MIT OR Apache-2.0

//! Parse-free CPU execution for referenced HTJ2K plans.

mod component;
#[cfg(feature = "parallel")]
pub(super) mod rows;
#[cfg(feature = "parallel")]
pub(super) use component::parallel_ht_decode_transient_bytes;
mod output;
mod payload;
mod reconstruction;

pub(super) use reconstruction::{finish_tile_components, BlockWorkspaces, ReferencedDecoder};

pub(super) use output::decoded_components;
pub use output::{J2kDirectDecodedComponents, J2kDirectDecodedPlane};
pub(super) use payload::payload_slice;

use crate::error::{DecodingError, Result};
use crate::{HtCodeBlockPayloadRanges, J2kReferencedHtj2kPlan};

use super::allocation::prepare_referenced_direct_scratch;
use super::plan_view::ReferencedPlanView;
use super::referenced_classic::validate_payload_ranges as validate_classic_payload_ranges;
use super::J2kDirectCpuScratch;
use payload::validate_payload_ranges;

/// Execute retained per-tile Gray/RGB/RGBA HTJ2K geometry without reparsing packets.
///
/// Compressed cleanup/refinement ranges are validated against `encoded_input`
/// and combined in one retained scratch buffer. Reconstructed component owners
/// remain in `scratch` and are borrowed by the returned view.
#[doc(hidden)]
pub fn execute_referenced_htj2k_plan<'scratch>(
    plan: &J2kReferencedHtj2kPlan,
    encoded_input: &[u8],
    signed: bool,
    scratch: &'scratch mut J2kDirectCpuScratch,
) -> Result<J2kDirectDecodedComponents<'scratch>> {
    execute_referenced_htj2k_plan_from_payloads(
        plan,
        encoded_input,
        plan.payloads(),
        signed,
        scratch,
    )
}

/// Execute retained HTJ2K geometry from caller-flattened payload ranges.
///
/// `payloads` must remain in the plan's component/step/job traversal order,
/// but their ranges may point anywhere inside the shared `payload_arena`.
#[doc(hidden)]
pub fn execute_referenced_htj2k_plan_from_payloads<'scratch>(
    plan: &J2kReferencedHtj2kPlan,
    payload_arena: &[u8],
    payloads: &[HtCodeBlockPayloadRanges],
    signed: bool,
    scratch: &'scratch mut J2kDirectCpuScratch,
) -> Result<J2kDirectDecodedComponents<'scratch>> {
    validate_ht_plan_payloads(plan, payload_arena, payloads)?;
    let budget = prepare_referenced_direct_scratch(plan, scratch)?;
    ReferencedDecoder::htj2k(payload_arena, payloads).execute_planes(
        ReferencedPlanView::Htj2k(plan),
        signed,
        scratch,
        budget,
    )
}

/// Decode eligible retained grayscale or RGB geometry directly into dense native samples.
/// `planar` selects channel-first order for RGB. Unsupported geometry returns `false`
/// before the destination is written.
#[doc(hidden)]
pub fn execute_referenced_htj2k_native(
    plan: &J2kReferencedHtj2kPlan,
    input: &[u8],
    signed: bool,
    planar: bool,
    output: &mut [u8],
    scratch: &mut J2kDirectCpuScratch,
) -> Result<bool> {
    super::native_output::execute(
        ReferencedPlanView::Htj2k(plan),
        signed,
        planar,
        output,
        scratch,
        || validate_ht_plan_payloads(plan, input, plan.payloads()),
        |tile| {
            Ok(ReferencedDecoder::htj2k(
                input,
                super::native_output::tile_records(tile, plan.payloads())?,
            ))
        },
    )
}

fn validate_ht_plan_payloads(
    plan: &J2kReferencedHtj2kPlan,
    input: &[u8],
    payloads: &[HtCodeBlockPayloadRanges],
) -> Result<()> {
    if payloads.len() != plan.payloads().len() {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    validate_payload_ranges(input, payloads)?;
    for tile in plan.tiles() {
        validate_classic_payload_ranges(input, tile.classic_payloads(), tile.classic_ranges())?;
    }
    Ok(())
}
