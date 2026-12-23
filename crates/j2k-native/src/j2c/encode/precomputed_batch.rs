// SPDX-License-Identifier: MIT OR Apache-2.0

//! Fallible preparation for shared Tier-1 precomputed 9/7 batches.

use j2k_types::encode_geometry::code_block_dimension;

use super::precomputed::allocation::ConstructionTracker;
use super::precomputed::orchestrator::{self, Prepared97PacketPlan};
use super::precomputed::{
    precomputed_97_level_count, validate_common_image, validate_precomputed_dwt97_geometry,
};
use super::tier1_allocation::prepared_subbands_ownership;
use super::{
    prepare_subband_for_session, ComputedStepSize, CpuOnlyJ2kEncodeStageAccelerator, EncodeOptions,
    F32SubbandEncodeRequest, NativeEncodePipelineError, NativeEncodePipelineResult,
    NativeEncodeSession, PrecomputedHtj2k97Component, PrecomputedHtj2k97Image,
    PreparedEncodeSubband, PreparedResolutionPacket, SubBandKind, SubbandSamples, Vec,
};

pub(super) fn prepare_precomputed_htj2k97_image_for_batch(
    image: &PrecomputedHtj2k97Image,
    options: &EncodeOptions,
    session: &NativeEncodeSession<'_>,
    retained_base_bytes: usize,
) -> NativeEncodePipelineResult<Prepared97PacketPlan> {
    validate_precomputed_request(image)?;
    validate_precomputed_dwt97_geometry(image).map_err(NativeEncodePipelineError::invalid_input)?;
    let level_count = precomputed_97_level_count(&image.components)
        .map_err(NativeEncodePipelineError::invalid_input)?;
    let mut tracker = ConstructionTracker::new(session, retained_base_bytes);
    let metadata = orchestrator::try_metadata(
        image.width,
        image.height,
        image.bit_depth,
        image.signed,
        image
            .components
            .iter()
            .map(|component| (component.x_rsiz, component.y_rsiz)),
        level_count,
        options,
        &mut tracker,
    )?;
    let code_block_width = code_block_dimension(options.code_block_width_exp)
        .map_err(|_| "code-block width exponent exceeds supported range")
        .map_err(NativeEncodePipelineError::invalid_input)?;
    let code_block_height = code_block_dimension(options.code_block_height_exp)
        .map_err(|_| "code-block height exponent exceeds supported range")
        .map_err(NativeEncodePipelineError::invalid_input)?;
    let mut component_packets = tracker.try_vec::<Vec<PreparedResolutionPacket>>(
        image.components.len(),
        "batch precomputed 9/7 component packet owners",
    )?;
    let mut cpu = CpuOnlyJ2kEncodeStageAccelerator;
    for (component_idx, component) in image.components.iter().enumerate() {
        component_packets.push(try_prepared_component(
            component_idx,
            component,
            &metadata.step_sizes,
            image.bit_depth,
            metadata.params.guard_bits,
            code_block_width,
            code_block_height,
            session,
            &mut tracker,
            &mut cpu,
        )?);
    }
    orchestrator::finish_plan(
        metadata,
        component_packets,
        options,
        session,
        retained_base_bytes,
    )
}

fn validate_precomputed_request(image: &PrecomputedHtj2k97Image) -> NativeEncodePipelineResult<()> {
    validate_common_image(
        image.width,
        image.height,
        image.bit_depth,
        image.components.len(),
        image
            .components
            .iter()
            .map(|component| (component.x_rsiz, component.y_rsiz)),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "the coefficient preparation boundary keeps image, coding, and budget state explicit"
)]
fn try_prepared_component(
    component_index: usize,
    component: &PrecomputedHtj2k97Component,
    step_sizes: &[ComputedStepSize],
    bit_depth: u8,
    guard_bits: u8,
    code_block_width: u32,
    code_block_height: u32,
    session: &NativeEncodeSession<'_>,
    tracker: &mut ConstructionTracker<'_, '_>,
    cpu: &mut CpuOnlyJ2kEncodeStageAccelerator,
) -> NativeEncodePipelineResult<Vec<PreparedResolutionPacket>> {
    let component_index = u16::try_from(component_index).map_err(|_| {
        NativeEncodePipelineError::arithmetic_overflow("component index exceeds u16")
    })?;
    let packet_count = component.dwt.levels.len().checked_add(1).ok_or(
        crate::EncodeError::ArithmeticOverflow {
            what: "batch precomputed 9/7 resolution count",
        },
    )?;
    let mut packets = tracker.try_vec::<PreparedResolutionPacket>(
        packet_count,
        "batch precomputed 9/7 prepared resolutions",
    )?;
    let mut ll_subbands =
        tracker.try_vec::<PreparedEncodeSubband>(1, "batch precomputed 9/7 LL subband owner")?;
    ll_subbands.push(try_prepared_subband(
        &component.dwt.ll,
        component.dwt.ll_width,
        component.dwt.ll_height,
        *step_sizes.first().ok_or_else(|| {
            NativeEncodePipelineError::internal_invariant("irreversible quantization step missing")
        })?,
        bit_depth,
        guard_bits,
        code_block_width,
        code_block_height,
        SubBandKind::LL,
        session,
        tracker,
        cpu,
    )?);
    packets.push(PreparedResolutionPacket {
        component: component_index,
        resolution: 0,
        precinct: 0,
        subbands: ll_subbands,
    });

    for (level_idx, level) in component.dwt.levels.iter().enumerate() {
        let step_base = level_idx
            .checked_mul(3)
            .and_then(|index| index.checked_add(1))
            .ok_or(crate::EncodeError::ArithmeticOverflow {
                what: "batch precomputed 9/7 step index",
            })?;
        let mut subbands = tracker
            .try_vec::<PreparedEncodeSubband>(3, "batch precomputed 9/7 detail subband owners")?;
        for (coefficients, width, height, step_index, sub_band_kind) in [
            (
                level.hl.as_slice(),
                level.high_width,
                level.low_height,
                step_base,
                SubBandKind::HL,
            ),
            (
                level.lh.as_slice(),
                level.low_width,
                level.high_height,
                step_base + 1,
                SubBandKind::LH,
            ),
            (
                level.hh.as_slice(),
                level.high_width,
                level.high_height,
                step_base + 2,
                SubBandKind::HH,
            ),
        ] {
            subbands.push(try_prepared_subband(
                coefficients,
                width,
                height,
                *step_sizes.get(step_index).ok_or_else(|| {
                    NativeEncodePipelineError::internal_invariant(
                        "irreversible quantization step missing",
                    )
                })?,
                bit_depth,
                guard_bits,
                code_block_width,
                code_block_height,
                sub_band_kind,
                session,
                tracker,
                cpu,
            )?);
        }
        packets.push(PreparedResolutionPacket {
            component: component_index,
            resolution: u32::try_from(level_idx + 1).map_err(|_| {
                NativeEncodePipelineError::arithmetic_overflow("resolution index exceeds u32")
            })?,
            precinct: 0,
            subbands,
        });
    }
    Ok(packets)
}

#[expect(
    clippy::too_many_arguments,
    reason = "the subband preparation boundary keeps codec geometry and retained ownership explicit"
)]
fn try_prepared_subband(
    coefficients: &[f32],
    width: u32,
    height: u32,
    step_size: ComputedStepSize,
    bit_depth: u8,
    guard_bits: u8,
    code_block_width: u32,
    code_block_height: u32,
    sub_band_kind: SubBandKind,
    session: &NativeEncodeSession<'_>,
    tracker: &mut ConstructionTracker<'_, '_>,
    cpu: &mut CpuOnlyJ2kEncodeStageAccelerator,
) -> NativeEncodePipelineResult<PreparedEncodeSubband> {
    let retained_base_bytes = tracker.retained_bytes("batch precomputed 9/7 prepared graph")?;
    let request = F32SubbandEncodeRequest {
        origin: (0, 0),
        coefficients: SubbandSamples::Contiguous(coefficients),
        width,
        height,
        step_size: &step_size,
        bit_depth,
        guard_bits,
        reversible: false,
        block_coding_mode: BlockCoder::HighThroughput,
        cb_width: code_block_width,
        cb_height: code_block_height,
        sub_band_kind,
        roi_shift: 0,
        roi_regions: &[],
        roi_scale: 1,
        ht_target_coding_passes: 1,
        single_layer: false,
        session,
        retained_base_bytes,
    };
    let prepared = prepare_subband_for_session(&request, cpu)?;
    let retained = prepared_subbands_ownership(core::slice::from_ref(&prepared), 0)?.total()?;
    tracker.retain_existing(retained, "batch precomputed 9/7 prepared subband")?;
    Ok(prepared)
}

#[cfg(test)]
mod test_support;
#[cfg(test)]
pub(super) use self::test_support::{
    copy_code_block_coefficients, downcast_i64_coefficients_to_i32,
};
use crate::measures::BlockCoder;
