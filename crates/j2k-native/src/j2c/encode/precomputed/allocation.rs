// SPDX-License-Identifier: MIT OR Apache-2.0

//! Exact retained-owner accounting for non-compact precomputed 9/7 inputs.

use alloc::vec::Vec;

use super::{
    CodestreamHeaderValues, NativeEncodePipelineResult, NativeEncodeSession,
    PrecomputedHtj2k53Component, PrecomputedHtj2k53Image, PrecomputedHtj2k97Component,
    PrecomputedHtj2k97Image, PreencodedHtj2k97Component, PreencodedHtj2k97Image,
    PreencodedHtj2k97Resolution, PreencodedHtj2k97Subband, PrequantizedHtj2k97Component,
    PrequantizedHtj2k97Image, PrequantizedHtj2k97Resolution, PrequantizedHtj2k97Subband,
};
pub(in crate::j2c::encode) use crate::j2c::encode::allocation::checked_add_capacity as add_capacity;
use crate::j2c::encode::allocation::{
    checked_add_bytes, checked_element_bytes, host_allocation_failed,
};
use crate::measures::SampleFormat;
use crate::EncodeResult;

pub(in crate::j2c::encode) struct ConstructionTracker<'session, 'input> {
    session: &'session NativeEncodeSession<'input>,
    retained_base_bytes: usize,
    live_bytes: usize,
}

macro_rules! precomputed_image_retained_bytes {
    ($name:ident, $image:ty, $component:ty, $level:ty, $label:literal) => {
        pub(in crate::j2c::encode) fn $name(image: &$image) -> EncodeResult<usize> {
            let mut bytes = add_capacity::<$component>(
                0,
                image.components.capacity(),
                concat!($label, " component owners"),
            )?;
            for component in &image.components {
                bytes = add_capacity::<f32>(
                    bytes,
                    component.dwt.ll.capacity(),
                    concat!($label, " LL"),
                )?;
                bytes = add_capacity::<$level>(
                    bytes,
                    component.dwt.levels.capacity(),
                    concat!($label, " level owners"),
                )?;
                for level in &component.dwt.levels {
                    bytes =
                        add_capacity::<f32>(bytes, level.hl.capacity(), concat!($label, " HL"))?;
                    bytes =
                        add_capacity::<f32>(bytes, level.lh.capacity(), concat!($label, " LH"))?;
                    bytes =
                        add_capacity::<f32>(bytes, level.hh.capacity(), concat!($label, " HH"))?;
                }
            }
            Ok(bytes)
        }
    };
}

precomputed_image_retained_bytes!(
    precomputed_53_image_retained_bytes,
    PrecomputedHtj2k53Image,
    PrecomputedHtj2k53Component,
    crate::J2kForwardDwt53Level,
    "precomputed 5/3"
);
precomputed_image_retained_bytes!(
    precomputed_97_image_retained_bytes,
    PrecomputedHtj2k97Image,
    PrecomputedHtj2k97Component,
    crate::J2kForwardDwt97Level,
    "precomputed 9/7"
);

impl<'session, 'input> ConstructionTracker<'session, 'input> {
    pub(in crate::j2c::encode) const fn new(
        session: &'session NativeEncodeSession<'input>,
        retained_base_bytes: usize,
    ) -> Self {
        Self {
            session,
            retained_base_bytes,
            live_bytes: 0,
        }
    }

    pub(in crate::j2c::encode) fn retained_bytes(&self, what: &'static str) -> EncodeResult<usize> {
        checked_add_bytes(self.retained_base_bytes, self.live_bytes, what)
    }

    pub(in crate::j2c::encode) fn check_temporary(
        &self,
        temporary_bytes: usize,
        what: &'static str,
    ) -> NativeEncodePipelineResult<()> {
        let phase_bytes = checked_add_bytes(self.live_bytes, temporary_bytes, what)?;
        self.session.checked_phase(
            checked_add_bytes(self.retained_base_bytes, phase_bytes, what)?,
            what,
        )?;
        Ok(())
    }

    pub(in crate::j2c::encode) fn retain_existing(
        &mut self,
        bytes: usize,
        what: &'static str,
    ) -> NativeEncodePipelineResult<()> {
        self.live_bytes = checked_add_bytes(self.live_bytes, bytes, what)?;
        self.session
            .checked_phase(self.retained_bytes(what)?, what)?;
        Ok(())
    }

    pub(in crate::j2c::encode) fn try_vec<T>(
        &mut self,
        count: usize,
        what: &'static str,
    ) -> NativeEncodePipelineResult<Vec<T>> {
        let requested_bytes = checked_element_bytes::<T>(count, what)?;
        self.check_temporary(requested_bytes, what)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|_| host_allocation_failed(what, requested_bytes))?;
        self.retain_existing(checked_element_bytes::<T>(values.capacity(), what)?, what)?;
        Ok(values)
    }

    pub(in crate::j2c::encode) fn try_copy_slice<T: Copy>(
        &mut self,
        values: &[T],
        what: &'static str,
    ) -> NativeEncodePipelineResult<Vec<T>> {
        let mut copy = self.try_vec::<T>(values.len(), what)?;
        copy.extend_from_slice(values);
        Ok(copy)
    }
}

pub(in crate::j2c::encode) fn precomputed_97_images_retained_bytes(
    images: &[PrecomputedHtj2k97Image],
    outer_capacity: usize,
) -> EncodeResult<usize> {
    let mut bytes = add_capacity::<PrecomputedHtj2k97Image>(
        0,
        outer_capacity,
        "precomputed 9/7 batch image owners",
    )?;
    for image in images {
        bytes = checked_add_bytes(
            bytes,
            precomputed_97_image_retained_bytes(image)?,
            "precomputed 9/7 batch retained inputs",
        )?;
    }
    Ok(bytes)
}

macro_rules! packet_image_retained_bytes {
    (
        $name:ident, $image:ty, $component:ty, $resolution:ty, $subband:ty,
        $block:ty, $payload:ty, $label:literal, $($payload_field:ident).+
    ) => {
        pub(in crate::j2c::encode) fn $name(image: &$image) -> EncodeResult<usize> {
            let mut bytes = add_capacity::<$component>(
                0, image.components.capacity(), concat!($label, " component owners"),
            )?;
            for component in &image.components {
                bytes = add_capacity::<$resolution>(
                    bytes, component.resolutions.capacity(), concat!($label, " resolution owners"),
                )?;
                for resolution in &component.resolutions {
                    bytes = add_capacity::<$subband>(
                        bytes, resolution.subbands.capacity(), concat!($label, " subband owners"),
                    )?;
                    for subband in &resolution.subbands {
                        bytes = add_capacity::<$block>(
                            bytes, subband.code_blocks.capacity(), concat!($label, " code-block owners"),
                        )?;
                        for block in &subband.code_blocks {
                            bytes = add_capacity::<$payload>(
                                bytes, block$(.$payload_field)+.capacity(), concat!($label, " payloads"),
                            )?;
                        }
                    }
                }
            }
            Ok(bytes)
        }
    };
}

packet_image_retained_bytes!(
    prequantized_97_image_retained_bytes,
    PrequantizedHtj2k97Image,
    PrequantizedHtj2k97Component,
    PrequantizedHtj2k97Resolution,
    PrequantizedHtj2k97Subband,
    crate::PrequantizedHtj2k97CodeBlock,
    i32,
    "prequantized 9/7",
    coefficients
);
packet_image_retained_bytes!(
    preencoded_97_image_retained_bytes,
    PreencodedHtj2k97Image,
    PreencodedHtj2k97Component,
    PreencodedHtj2k97Resolution,
    PreencodedHtj2k97Subband,
    crate::PreencodedHtj2k97CodeBlock,
    u8,
    "preencoded 9/7",
    encoded.data
);

pub(in crate::j2c::encode) fn encode_params_retained_bytes(
    header_values: &CodestreamHeaderValues,
) -> EncodeResult<usize> {
    encode_params_retained_bytes_with_labels(
        header_values,
        &EncodeParamsRetentionLabels {
            component_samples: "precomputed 9/7 component sample metadata",
            quantization_owners: "precomputed 9/7 component quantization owners",
            quantization_values: "precomputed 9/7 component quantization values",
            sampling: "precomputed 9/7 component sampling",
            roi_shifts: "precomputed 9/7 ROI shifts",
            precincts: "precomputed 9/7 precinct exponents",
        },
    )
}

pub(in crate::j2c::encode) struct EncodeParamsRetentionLabels {
    pub(in crate::j2c::encode) component_samples: &'static str,
    pub(in crate::j2c::encode) quantization_owners: &'static str,
    pub(in crate::j2c::encode) quantization_values: &'static str,
    pub(in crate::j2c::encode) sampling: &'static str,
    pub(in crate::j2c::encode) roi_shifts: &'static str,
    pub(in crate::j2c::encode) precincts: &'static str,
}

pub(in crate::j2c::encode) fn encode_params_retained_bytes_with_labels(
    header_values: &CodestreamHeaderValues,
    labels: &EncodeParamsRetentionLabels,
) -> EncodeResult<usize> {
    let mut bytes = add_capacity::<SampleFormat>(
        0,
        header_values.component_formats.capacity(),
        labels.component_samples,
    )?;
    bytes = add_capacity::<Vec<(u16, u16)>>(
        bytes,
        header_values.step_sizes.capacity(),
        labels.quantization_owners,
    )?;
    for steps in &header_values.step_sizes {
        bytes = add_capacity::<(u16, u16)>(bytes, steps.capacity(), labels.quantization_values)?;
    }
    bytes = add_capacity::<(u8, u8)>(
        bytes,
        header_values.sample_separations.capacity(),
        labels.sampling,
    )?;
    bytes = add_capacity::<u8>(
        bytes,
        header_values.roi_shifts.capacity(),
        labels.roi_shifts,
    )?;
    add_capacity::<(u8, u8)>(
        bytes,
        header_values.precinct_exponents.capacity(),
        labels.precincts,
    )
}
