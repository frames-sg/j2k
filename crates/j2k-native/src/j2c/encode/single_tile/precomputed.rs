// SPDX-License-Identifier: MIT OR Apache-2.0

//! Direct single-tile encoding from borrowed precomputed coefficient trees.

use super::super::{
    block_coding_mode, profile, EncodeComponentSampleInfo, EncodeOptions,
    J2kEncodeStageAccelerator, NativeEncodePipelineError, NativeEncodePipelineResult,
    NativeEncodeSession, PrecomputedHtj2k53Image, PrecomputedHtj2k97Image, Vec,
};
use super::finalize::finalize_precomputed_codestream;
use super::plan::{
    build_single_tile_plan, validate_non_pixel_single_tile_request, NonPixelSingleTileRequest,
};
use super::tile_encode::encode_tile_packets;

trait PrecomputedSingleTileImage {
    type Component;

    fn dimensions(&self) -> (u32, u32);
    fn bit_depth(&self) -> u8;
    fn signed(&self) -> bool;
    fn components(&self) -> &[Self::Component];
}

macro_rules! impl_precomputed_single_tile_image {
    ($image:ty, $component:ty) => {
        impl PrecomputedSingleTileImage for $image {
            type Component = $component;
            fn dimensions(&self) -> (u32, u32) {
                (self.width, self.height)
            }
            fn bit_depth(&self) -> u8 {
                self.bit_depth
            }
            fn signed(&self) -> bool {
                self.signed
            }
            fn components(&self) -> &[Self::Component] {
                &self.components
            }
        }
    };
}
impl_precomputed_single_tile_image!(
    PrecomputedHtj2k53Image,
    super::super::PrecomputedHtj2k53Component
);
impl_precomputed_single_tile_image!(
    PrecomputedHtj2k97Image,
    super::super::PrecomputedHtj2k97Component
);

fn encode_precomputed_single_tile<I>(
    image: &I,
    options: &EncodeOptions,
    component_sample_info: &[EncodeComponentSampleInfo],
    session: &NativeEncodeSession<'_>,
    accelerator: &mut impl J2kEncodeStageAccelerator,
) -> NativeEncodePipelineResult<Vec<u8>>
where
    I: PrecomputedSingleTileImage,
    I::Component: super::coefficient_source::DwtComponentSource,
{
    let (width, height) = image.dimensions();
    let components = image.components();
    let num_components = u16::try_from(components.len()).map_err(|_| {
        NativeEncodePipelineError::unsupported("component count exceeds the JPEG 2000 Part 1 limit")
    })?;
    let coding_mode = block_coding_mode(options);
    let validated = validate_non_pixel_single_tile_request(&NonPixelSingleTileRequest {
        width,
        height,
        num_components,
        bit_depth: image.bit_depth(),
        options,
        block_coding_mode: coding_mode,
        component_sample_info,
        multi_tile_error: "precomputed DWT encode requires a single whole-image tile",
        session,
    })?;
    let profile_enabled = profile::profile_stages_enabled();
    let total_start = profile::profile_now(profile_enabled);
    let mut plan = build_single_tile_plan(
        validated,
        width,
        height,
        num_components,
        image.bit_depth(),
        image.signed(),
        options,
        coding_mode,
        &[],
        component_sample_info,
        session,
    )?;
    let encoded = encode_tile_packets(
        width,
        height,
        num_components,
        image.bit_depth(),
        options,
        component_sample_info,
        &mut plan,
        components.iter(),
        0,
        0,
        profile_enabled,
        session,
        accelerator,
    )?;
    plan.params.required_ht_magnitude_bound = encoded.packetized_tile.required_ht_magnitude_bound;
    let final_plan = plan.into_codestream_final_plan();
    finalize_precomputed_codestream(
        options,
        &final_plan,
        &encoded,
        profile_enabled,
        total_start,
        session,
    )
}

pub(in crate::j2c::encode) fn encode_precomputed_53_single_tile(
    image: &PrecomputedHtj2k53Image,
    options: &EncodeOptions,
    component_sample_info: &[EncodeComponentSampleInfo],
    session: &NativeEncodeSession<'_>,
    accelerator: &mut impl J2kEncodeStageAccelerator,
) -> NativeEncodePipelineResult<Vec<u8>> {
    encode_precomputed_single_tile(image, options, component_sample_info, session, accelerator)
}

pub(in crate::j2c::encode) fn encode_precomputed_97_single_tile(
    image: &PrecomputedHtj2k97Image,
    options: &EncodeOptions,
    session: &NativeEncodeSession<'_>,
    accelerator: &mut impl J2kEncodeStageAccelerator,
) -> NativeEncodePipelineResult<Vec<u8>> {
    encode_precomputed_single_tile(image, options, &[], session, accelerator)
}
