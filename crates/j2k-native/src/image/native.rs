// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;

use crate::color::{
    native_component_plane_dimensions, DecodedNativeComponents, NativeComponentPlane,
};
use crate::error::{DecodingError, Result, ValidationError};
use crate::j2c::DecodedComponentPlane;
use crate::math::{dispatch, Level, Simd};
use crate::measures::SampleFormat;
use crate::{checked_decode_byte_len2, native_bytes_per_sample, try_reserve_decode_elements};

use super::Image;

/// Calls `$function($args..., convert)` with `convert` packing one `f32`
/// sample of `$bit_depth` bits, 1 to 16, and `$signed` into its
/// little-endian native bytes: clamped to the component's range, rounded
/// half away from zero, `[u8; 1]` up to 8 bits and `[u8; 2]` above. Other
/// depths evaluate `$wider`. Every native packer converts through this one
/// match; a macro because the bytes' width differs between arms.
macro_rules! with_native_converter {
    (
        $bit_depth:expr,
        $signed:expr,
        $function:ident($($arg:expr),* $(,)?),
        _ => $wider:expr $(,)?
    ) => {
        match ($bit_depth, $signed) {
            (bit_depth @ 1..=8, true) => {
                let (min, max) = $crate::math::signed_native_bounds(bit_depth);
                $function(
                    $($arg,)*
                    #[inline(always)]
                    move |sample: f32| {
                        [$crate::math::round_clamped_native(sample, min, max) as u8]
                    },
                )
            }
            (bit_depth @ 1..=8, false) => {
                let max = $crate::math::unsigned_native_max(bit_depth);
                $function(
                    $($arg,)*
                    #[inline(always)]
                    move |sample: f32| {
                        [$crate::math::round_clamped_native(sample, 0.0, max) as u8]
                    },
                )
            }
            (bit_depth @ 9..=16, true) => {
                let (min, max) = $crate::math::signed_native_bounds(bit_depth);
                $function(
                    $($arg,)*
                    #[inline(always)]
                    move |sample: f32| {
                        ($crate::math::round_clamped_native(sample, min, max) as u16).to_le_bytes()
                    },
                )
            }
            (bit_depth @ 9..=16, false) => {
                let max = $crate::math::unsigned_native_max(bit_depth);
                $function(
                    $($arg,)*
                    #[inline(always)]
                    move |sample: f32| {
                        ($crate::math::round_clamped_native(sample, 0.0, max) as u16).to_le_bytes()
                    },
                )
            }
            _ => $wider,
        }
    };
}

mod allocation;
mod interleave;
mod rgb;
mod rows;
pub(super) use allocation::{try_clone_color_space, NativeOutputBudget};
pub(crate) use rgb::{direct_rgb_pack_scratch_elements, pack_direct_rgb_native, IntegerRgbFormat};

pub(super) struct FusedNativeLastLevel<'a> {
    pub(super) level: crate::j2c::idwt::LastLevel,
    pub(super) transform: crate::j2c::mct::NativePackTransform,
    pub(super) ll: &'a [f32],
    pub(super) scratch: [&'a mut [f32]; 2],
}

#[derive(Clone, Copy)]
enum GrayNativeLevel<'a> {
    Packed {
        level: crate::j2c::idwt::LastLevel,
        plane: &'a [f32],
        ll: &'a [f32],
    },
    Direct(crate::J2kSingleDecompositionIdwtJob<'a>),
}

impl Image<'_> {
    pub(super) fn pack_native_component_planes(
        &self,
        components: &mut [DecodedComponentPlane],
        component_owner_capacity: usize,
        dimensions: (u32, u32),
        retained_baseline_bytes: usize,
        parallel: bool,
        mut final_level: Option<FusedNativeLastLevel<'_>>,
    ) -> Result<DecodedNativeComponents> {
        // The decode budget holds the `f32` planes the pack reads; the packed
        // planes are the output and have their own allowance.
        NativeOutputBudget::for_decoded_channels(
            retained_baseline_bytes,
            components,
            component_owner_capacity,
        )?;
        let mut budget = NativeOutputBudget::for_output();
        budget.include_elements::<NativeComponentPlane>(components.len())?;
        for (component_idx, component) in components.iter().enumerate() {
            let sampling = self.component_plane_sampling_at(component_idx);
            let bytes_per_sample = native_bytes_per_sample(component.sample_format.bits)?;
            let sample_count = component
                .samples_i64
                .as_ref()
                .map_or(component.samples_f32.without_padding().len(), Vec::len);
            let capacity = checked_decode_byte_len2(sample_count, bytes_per_sample)?;
            native_component_plane_dimensions(dimensions, sampling, sample_count)?;
            budget.include_elements::<u8>(capacity)?;
        }
        budget.include_color_space_clone(&self.colour_space)?;

        let color_space = try_clone_color_space(&self.colour_space)?;
        budget.include_color_space_clone_overage(&self.colour_space, &color_space)?;
        let mut planes = Vec::new();
        try_reserve_decode_elements(&mut planes, components.len())?;
        budget.include_capacity_overage::<NativeComponentPlane>(
            components.len(),
            planes.capacity(),
        )?;
        for (component_idx, component) in components.iter().enumerate() {
            let sampling = self.component_plane_sampling_at(component_idx);
            let bytes_per_sample = native_bytes_per_sample(component.sample_format.bits)?;
            let sample_count = component
                .samples_i64
                .as_ref()
                .map_or(component.samples_f32.without_padding().len(), Vec::len);
            let plane_dimensions =
                native_component_plane_dimensions(dimensions, sampling, sample_count)?;
            let capacity = checked_decode_byte_len2(sample_count, bytes_per_sample)?;
            let data = if final_level.is_some() && components.len() == 3 {
                let mut bytes = Vec::new();
                crate::try_zero_fill_decode_elements(&mut bytes, capacity)?;
                budget.include_capacity_overage::<u8>(capacity, bytes.capacity())?;
                bytes
            } else {
                Self::pack_native_component_bytes(
                    component,
                    sample_count,
                    capacity,
                    parallel,
                    &mut budget,
                    final_level.take(),
                )?
            };
            if data.len() != capacity {
                return Err(DecodingError::CodeBlockDecodeFailure.into());
            }
            planes.push(NativeComponentPlane {
                bytes: data,
                dimensions: plane_dimensions,
                bit_depth: component.sample_format.bits,
                signed: component.sample_format.signed,
                sampling,
                bytes_per_sample: u8::try_from(bytes_per_sample)
                    .map_err(|_| ValidationError::ImageTooLarge)?,
            });
        }

        if let Some(final_level) = final_level {
            let crate::j2c::mct::NativePackTransform::Rgb { mct } = final_level.transform else {
                return Err(DecodingError::IncompletePlaneStore.into());
            };
            let [r, g, b] = components else {
                return Err(DecodingError::IncompletePlaneStore.into());
            };
            let [ro, go, bo] = planes.as_mut_slice() else {
                return Err(DecodingError::IncompletePlaneStore.into());
            };
            let format = IntegerRgbFormat {
                sample_format: SampleFormat {
                    bits: ro.bit_depth,
                    signed: ro.signed,
                },
                separate_planes: true,
                multiple_component_transformation: mct,
            };
            rgb::pack_native_rgb_components(
                final_level.level,
                [&mut r.samples_f32, &mut g.samples_f32, &mut b.samples_f32],
                final_level.ll,
                format,
                [&mut ro.bytes, &mut go.bytes, &mut bo.bytes],
                parallel,
            )?;
        }
        let packed = DecodedNativeComponents {
            image_size: dimensions,
            colour_space: color_space,
            alpha_present: self.last_channel_alpha,
            planes,
        };
        NativeOutputBudget::validate_component_pack(&packed)?;
        Ok(packed)
    }

    fn pack_native_component_bytes(
        component: &DecodedComponentPlane,
        sample_count: usize,
        capacity: usize,
        parallel: bool,
        budget: &mut NativeOutputBudget,
        fused_gray: Option<FusedNativeLastLevel<'_>>,
    ) -> Result<Vec<u8>> {
        let mut data = Vec::new();
        if let Some(fused) = fused_gray {
            crate::try_zero_fill_decode_elements(&mut data, capacity)?;
            budget.include_capacity_overage::<u8>(capacity, data.capacity())?;
            pack_gray_native(
                GrayNativeLevel::Packed {
                    level: fused.level,
                    plane: component.samples_f32.without_padding(),
                    ll: fused.ll,
                },
                match fused.transform {
                    crate::j2c::mct::NativePackTransform::Gray(shift) => shift,
                    crate::j2c::mct::NativePackTransform::Rgb { .. } => {
                        return Err(DecodingError::IncompletePlaneStore.into())
                    }
                },
                fused.scratch,
                &mut data,
                component.sample_format.bits,
                component.sample_format.signed,
                parallel,
            )?;
            return Ok(data);
        }
        #[cfg(feature = "parallel")]
        let zeroed_parallel = crate::j2c::idwt::native_pack_uses_pool(sample_count, parallel)
            && component.samples_i64.is_none()
            && (1..=16).contains(&component.sample_format.bits)
            && crate::fresh_decode_buffers_come_zeroed();
        #[cfg(not(feature = "parallel"))]
        let zeroed_parallel = false;
        if zeroed_parallel {
            crate::try_zero_fill_decode_elements(&mut data, capacity)?;
        } else {
            try_reserve_decode_elements(&mut data, capacity)?;
        }
        budget.include_capacity_overage::<u8>(capacity, data.capacity())?;
        if zeroed_parallel {
            #[cfg(feature = "parallel")]
            Self::write_component_native_sample_bytes_parallel(
                &mut data,
                component,
                0..sample_count,
                component.sample_format.bits,
            );
        } else {
            Self::extend_component_native_sample_bytes(
                &mut data,
                component,
                0..sample_count,
                component.sample_format.bits,
                parallel,
            );
        }
        Ok(data)
    }

    /// Validate bounded bitmap reconstruction using effective tile styles.
    /// `retained_capacity` counts additional live owners beside this image and
    /// its retained planning baseline, such as reusable decoder scratch.
    ///
    /// # Errors
    /// Returns unsupported exact-integer sampled-region reconstruction, cancellation,
    /// tile metadata or aggregate allocation errors.
    #[doc(hidden)]
    pub fn validate_region_bitmap_layout_with_operation_control(
        &self,
        retained_capacity: usize,
        control: &crate::DecodeOperationControl,
    ) -> Result<()> {
        control.check()?;
        let retained = super::allocation::combine_retained_bytes(
            self.retained_planning_bytes()?,
            retained_capacity,
        )?;
        let baseline = super::allocation::combine_retained_bytes(control.baseline(retained)?, 0)?;
        crate::j2c::validate_region_bitmap_layout(
            self.tile_part_bytes,
            &self.main_header,
            baseline,
            control,
        )
    }

    /// Write the samples in `range` of one component into a pre-sized native
    /// buffer in parallel chunks.
    #[cfg(feature = "parallel")]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "samples are rounded and clamped to the component's 8- or 16-bit range before packing"
    )]
    fn write_component_native_sample_bytes_parallel(
        out: &mut [u8],
        component: &DecodedComponentPlane,
        range: core::ops::Range<usize>,
        bit_depth: u8,
    ) {
        let samples = &component.samples_f32.without_padding()[range];
        with_native_converter!(
            bit_depth,
            component.sample_format.signed,
            write_converted_parallel(out, samples),
            _ => {},
        );
    }

    /// Append the samples in `range` of one component as packed little-endian
    /// native samples. Produces the same bytes as calling
    /// [`Self::push_component_native_sample_bytes`] for every index, but packs
    /// eight- and sixteen-bit float planes in chunks the compiler vectorizes.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "samples are rounded and clamped to the component's 8- or 16-bit range before packing"
    )]
    pub(crate) fn extend_component_native_sample_bytes(
        out: &mut Vec<u8>,
        component: &DecodedComponentPlane,
        range: core::ops::Range<usize>,
        bit_depth: u8,
        parallel: bool,
    ) {
        if let Some(samples) = component.samples_i64.as_ref() {
            for &sample in &samples[range] {
                Self::push_native_i64_sample_bytes(
                    out,
                    sample,
                    bit_depth,
                    component.sample_format.signed,
                );
            }
            return;
        }
        let samples = &component.samples_f32.without_padding()[range];
        with_native_converter!(
            bit_depth,
            component.sample_format.signed,
            extend_converted(out, samples, parallel),
            _ => {
                for &sample in samples {
                    Self::push_native_sample_bytes(out, sample, bit_depth, component.sample_format.signed);
                }
            },
        );
    }

    pub(crate) fn push_component_native_sample_bytes(
        out: &mut Vec<u8>,
        component: &DecodedComponentPlane,
        index: usize,
        bit_depth: u8,
    ) {
        if let Some(samples) = component.samples_i64.as_ref() {
            Self::push_native_i64_sample_bytes(
                out,
                samples[index],
                bit_depth,
                component.sample_format.signed,
            );
        } else {
            Self::push_native_sample_bytes(
                out,
                component.samples_f32.without_padding()[index],
                bit_depth,
                component.sample_format.signed,
            );
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "samples are clamped to the declared signed or unsigned component range before packing"
    )]
    fn push_native_i64_sample_bytes(out: &mut Vec<u8>, sample: i64, bit_depth: u8, signed: bool) {
        if signed {
            let magnitude_bits = u32::from(bit_depth.saturating_sub(1));
            let min = -(1_i64 << magnitude_bits);
            let max = (1_i64 << magnitude_bits) - 1;
            let clamped = sample.clamp(min, max);
            if bit_depth <= 8 {
                out.push((clamped as i8) as u8);
            } else if bit_depth <= 16 {
                out.extend_from_slice(&(clamped as i16).to_le_bytes());
            } else {
                let bytes = clamped.to_le_bytes();
                let byte_count = native_bytes_per_sample(bit_depth).unwrap_or(8);
                out.extend_from_slice(&bytes[..byte_count]);
            }
        } else {
            let max = (1u64 << u32::from(bit_depth)) - 1;
            let clamped = if sample <= 0 {
                0
            } else {
                (sample as u64).min(max)
            };
            if bit_depth <= 8 {
                out.push(clamped as u8);
            } else if bit_depth <= 16 {
                out.extend_from_slice(&(clamped as u16).to_le_bytes());
            } else {
                let bytes = clamped.to_le_bytes();
                let byte_count = native_bytes_per_sample(bit_depth).unwrap_or(8);
                out.extend_from_slice(&bytes[..byte_count]);
            }
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "rounded samples are range-checked before stable native-width packing"
    )]
    pub(crate) fn push_native_sample_bytes(
        out: &mut Vec<u8>,
        sample: f32,
        bit_depth: u8,
        signed: bool,
    ) {
        let sample = f64::from(sample);
        if signed {
            let magnitude_bits = u32::from(bit_depth.saturating_sub(1));
            let min = -(1_i64 << magnitude_bits);
            let max = (1_i64 << magnitude_bits) - 1;
            let clamped = if sample.is_nan() {
                0
            } else if sample <= min as f64 {
                min
            } else if sample >= max as f64 {
                max
            } else if sample >= 0.0 {
                (sample + 0.5) as i64
            } else {
                (sample - 0.5) as i64
            };
            if bit_depth <= 8 {
                out.push((clamped as i8) as u8);
            } else if bit_depth <= 16 {
                out.extend_from_slice(&(clamped as i16).to_le_bytes());
            } else {
                let bytes = clamped.to_le_bytes();
                let byte_count = native_bytes_per_sample(bit_depth).unwrap_or(8);
                out.extend_from_slice(&bytes[..byte_count]);
            }
        } else {
            let max = (1u64 << u32::from(bit_depth)) - 1;
            let clamped = if sample.is_nan() || sample <= 0.0 {
                0
            } else if sample >= max as f64 {
                max
            } else {
                (sample + 0.5) as u64
            };
            if bit_depth <= 8 {
                out.push(clamped as u8);
            } else if bit_depth <= 16 {
                out.extend_from_slice(&(clamped as u16).to_le_bytes());
            } else {
                let bytes = clamped.to_le_bytes();
                let byte_count = native_bytes_per_sample(bit_depth).unwrap_or(8);
                out.extend_from_slice(&bytes[..byte_count]);
            }
        }
    }
}

/// Pack a retained window's centered samples with the native grayscale row converter.
pub(crate) fn pack_direct_gray_window_row(
    output: &mut [u8],
    output_pixels: usize,
    first_pixel: usize,
    row: &mut [f32],
    bit_depth: u8,
    signed: bool,
    addend: f32,
) -> Result<()> {
    use crate::j2c::idwt::GrayRowEmitter;
    if !(1..=16).contains(&bit_depth) || (signed && bit_depth <= 8) {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    let bytes = usize::from(bit_depth.div_ceil(8));
    if output.len() != crate::checked_decode_usize_product2(output_pixels, bytes)? {
        return Err(DecodingError::OutputBufferTooSmall.into());
    }
    let end = first_pixel
        .checked_add(row.len())
        .filter(|&end| end <= output_pixels)
        .ok_or(DecodingError::OutputBufferTooSmall)?;
    let dest = &mut output[first_pixel * bytes..end * bytes];
    let shift = crate::j2c::mct::SampleShift::new(addend, false);
    let (min, max) = native_bounds(bit_depth, signed);
    if bit_depth <= 8 {
        let emitter = NativeGrayU8Emitter { shift, min, max };
        dispatch!(Level::new(), simd => emitter.emit(simd,row,dest));
    } else {
        let emitter = NativeGrayU16Emitter { shift, min, max };
        dispatch!(Level::new(), simd => emitter.emit(simd,row,dest));
    }
    Ok(())
}

fn native_bounds(bit_depth: u8, signed: bool) -> (f32, f32) {
    if signed {
        crate::math::signed_native_bounds(bit_depth)
    } else {
        (0.0, crate::math::unsigned_native_max(bit_depth))
    }
}

/// Reconstruct a single-component grayscale image's final IDWT level and pack
/// each finished row straight into `output`.
#[expect(
    clippy::too_many_arguments,
    reason = "single-component fused last-level reconstruction keeps geometry, buffers, and packer explicit"
)]
pub(super) fn pack_last_level_gray_native(
    level: crate::j2c::idwt::LastLevel,
    shift: crate::j2c::mct::SampleShift,
    plane: &[f32],
    ll: &[f32],
    scratch: [&mut [f32]; 2],
    output: &mut [u8],
    bit_depth: u8,
    signed: bool,
    parallel: bool,
) -> Result<()> {
    pack_gray_native(
        GrayNativeLevel::Packed { level, plane, ll },
        shift,
        scratch,
        output,
        bit_depth,
        signed,
        parallel,
    )
}

pub(crate) fn pack_direct_gray_native(
    job: crate::J2kSingleDecompositionIdwtJob<'_>,
    shift: crate::j2c::mct::SampleShift,
    scratch: [&mut [f32]; 2],
    output: &mut [u8],
    bit_depth: u8,
    signed: bool,
    parallel: bool,
) -> Result<()> {
    pack_gray_native(
        GrayNativeLevel::Direct(job),
        shift,
        scratch,
        output,
        bit_depth,
        signed,
        parallel,
    )
}

fn pack_gray_native(
    level: GrayNativeLevel<'_>,
    shift: crate::j2c::mct::SampleShift,
    scratch: [&mut [f32]; 2],
    output: &mut [u8],
    bit_depth: u8,
    signed: bool,
    parallel: bool,
) -> Result<()> {
    if !(1..=16).contains(&bit_depth) {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    let (min, max) = native_bounds(bit_depth, signed);
    if bit_depth <= 8 {
        pack_gray_native_level(
            level,
            scratch,
            output,
            1,
            parallel,
            &NativeGrayU8Emitter { shift, min, max },
        )
    } else {
        pack_gray_native_level(
            level,
            scratch,
            output,
            2,
            parallel,
            &NativeGrayU16Emitter { shift, min, max },
        )
    }
}

fn pack_gray_native_level<E: crate::j2c::idwt::GrayRowEmitter>(
    input: GrayNativeLevel<'_>,
    scratch: [&mut [f32]; 2],
    output: &mut [u8],
    bytes_per_sample: usize,
    parallel: bool,
    emitter: &E,
) -> Result<()> {
    match input {
        GrayNativeLevel::Packed { level, plane, ll } => crate::j2c::idwt::pack_last_level_gray(
            level,
            plane,
            ll,
            scratch,
            output,
            bytes_per_sample,
            parallel,
            emitter,
        ),
        GrayNativeLevel::Direct(job) => crate::j2c::idwt::pack_single_decomposition_gray(
            job,
            scratch,
            output,
            bytes_per_sample,
            parallel,
            emitter,
        ),
    }
}

struct NativeGrayU8Emitter {
    shift: crate::j2c::mct::SampleShift,
    min: f32,
    max: f32,
}

impl crate::j2c::idwt::GrayRowEmitter for NativeGrayU8Emitter {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "samples are clamped to 8-bit bounds and inlined into the dispatched SIMD target"
    )]
    #[inline(always)]
    fn emit<S: Simd>(&self, _simd: S, row: &mut [f32], out_row: &mut [u8]) {
        let (min, max) = (self.min, self.max);
        match self.shift {
            crate::j2c::mct::SampleShift::Copy => {
                for (dst, &sample) in out_row.iter_mut().zip(row.iter()) {
                    *dst = crate::math::round_clamped_native(sample, min, max) as u8;
                }
            }
            crate::j2c::mct::SampleShift::Add(addend) => {
                for (dst, &sample) in out_row.iter_mut().zip(row.iter()) {
                    *dst = crate::math::round_clamped_native(sample + addend, min, max) as u8;
                }
            }
            crate::j2c::mct::SampleShift::RoundThenAdd(addend) => {
                for (dst, &sample) in out_row.iter_mut().zip(row.iter()) {
                    *dst = crate::math::round_clamped_native(
                        crate::math::round_ties_even_then_add(sample, addend),
                        min,
                        max,
                    ) as u8;
                }
            }
        }
    }
}

struct NativeGrayU16Emitter {
    shift: crate::j2c::mct::SampleShift,
    min: f32,
    max: f32,
}

impl crate::j2c::idwt::GrayRowEmitter for NativeGrayU16Emitter {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "samples are clamped to 16-bit bounds and inlined into the dispatched SIMD target"
    )]
    #[inline(always)]
    fn emit<S: Simd>(&self, _simd: S, row: &mut [f32], out_row: &mut [u8]) {
        let (min, max) = (self.min, self.max);
        let dst = out_row.as_chunks_mut::<2>().0;
        match self.shift {
            crate::j2c::mct::SampleShift::Copy => {
                for (dst, &sample) in dst.iter_mut().zip(row.iter()) {
                    *dst =
                        (crate::math::round_clamped_native(sample, min, max) as u16).to_le_bytes();
                }
            }
            crate::j2c::mct::SampleShift::Add(addend) => {
                for (dst, &sample) in dst.iter_mut().zip(row.iter()) {
                    *dst = (crate::math::round_clamped_native(sample + addend, min, max) as u16)
                        .to_le_bytes();
                }
            }
            crate::j2c::mct::SampleShift::RoundThenAdd(addend) => {
                for (dst, &sample) in dst.iter_mut().zip(row.iter()) {
                    *dst = (crate::math::round_clamped_native(
                        crate::math::round_ties_even_then_add(sample, addend),
                        min,
                        max,
                    ) as u16)
                        .to_le_bytes();
                }
            }
        }
    }
}

/// Write `convert(sample)` for every sample into `out` in parallel chunks.
#[cfg(feature = "parallel")]
fn write_converted_parallel<const N: usize>(
    out: &mut [u8],
    samples: &[f32],
    convert: impl Fn(f32) -> [u8; N] + Send + Sync,
) {
    use rayon::prelude::*;
    out.as_chunks_mut::<N>()
        .0
        .par_chunks_mut(16 * 1024)
        .zip(samples.par_chunks(16 * 1024))
        .for_each(|(destination, source)| {
            dispatch!(Level::new(), simd => convert_samples(simd, destination, source, &convert));
        });
}

/// Append `convert(sample)` for every sample, in chunks the compiler
/// vectorizes, splitting large planes across threads when `parallel`.
fn extend_converted<const N: usize>(
    out: &mut Vec<u8>,
    samples: &[f32],
    parallel: bool,
    convert: impl Fn(f32) -> [u8; N] + Send + Sync,
) {
    const CHUNK: usize = 64;
    #[cfg(feature = "parallel")]
    if crate::j2c::idwt::native_pack_uses_pool(samples.len(), parallel) {
        // Callers reserve the full output first, so this does not reallocate.
        let start = out.len();
        out.resize(start + samples.len() * N, 0);
        write_converted_parallel(&mut out[start..], samples, convert);
        return;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = parallel;

    dispatch!(Level::new(), simd => {
        let mut staged = [[0_u8; N]; CHUNK];
        for chunk in samples.chunks(CHUNK) {
            let staged = &mut staged[..chunk.len()];
            convert_samples(simd, staged, chunk, &convert);
            out.extend_from_slice(staged.as_flattened());
        }
    });
}

/// Write `convert(sample)` of every `source` sample to `destination`, at the
/// dispatched SIMD level (see `math`), where its rounding also vectorizes.
#[expect(
    clippy::inline_always,
    reason = "inlined into each SIMD dispatch target"
)]
#[inline(always)]
fn convert_samples<S: Simd, const N: usize>(
    _simd: S,
    destination: &mut [[u8; N]],
    source: &[f32],
    convert: impl Fn(f32) -> [u8; N],
) {
    for (destination, &sample) in destination.iter_mut().zip(source) {
        *destination = convert(sample);
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::Image;

    #[test]
    fn reversible_integer_packing_keeps_exact_clamping_semantics() {
        let mut out = Vec::new();
        for sample in [-129, -1, 127, 128] {
            Image::push_native_i64_sample_bytes(&mut out, sample, 8, true);
        }
        assert_eq!(out, [128, 255, 127, 127]);

        out.clear();
        for sample in [-1, 0, 255, 256] {
            Image::push_native_i64_sample_bytes(&mut out, sample, 8, false);
        }
        assert_eq!(out, [0, 0, 255, 255]);
    }

    /// Deterministic noise as `bit_depth`-bit samples in little-endian native
    /// containers, so every sub-band carries significant coefficients. Signed
    /// samples are sign-extended to their container.
    fn noisy_gray_samples(len: usize, bit_depth: u8, signed: bool) -> Vec<u8> {
        let sign_extension = u16::MAX.checked_shl(u32::from(bit_depth)).unwrap_or(0);
        let mut state = 0x9e37_79b9_u32;
        let mut samples = Vec::new();
        for _ in 0..len {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let [.., low, high] = state.to_le_bytes();
            let mut sample = u16::from_le_bytes([low, high]) >> (16 - bit_depth);
            if signed && sample >> (bit_depth - 1) != 0 {
                sample |= sign_extension;
            }
            let bytes = sample.to_le_bytes();
            samples.extend_from_slice(&bytes[..usize::from(bit_depth.div_ceil(8))]);
        }
        samples
    }

    #[test]
    fn native_rgb_final_rows_match_encoded_samples_and_staged_planes() {
        use crate::{CpuDecodeParallelism, DecodeSettings, DecoderContext, EncodeOptions};
        let (w, h) = (513u32, 513u32);
        for (signed, mct) in [(false, true), (true, false)] {
            let source = noisy_gray_samples((w * h * 3) as usize, 12, signed);
            let encoded = crate::encode_htj2k(
                &source,
                w,
                h,
                3,
                12,
                signed,
                &EncodeOptions {
                    reversible: true,
                    use_mct: mct,
                    num_decomposition_levels: 3,
                    ..EncodeOptions::default()
                },
            )
            .unwrap();
            let image = Image::new(&encoded, &DecodeSettings::default()).unwrap();
            let decode = |staged| {
                let mut ctx = DecoderContext::default();
                ctx.set_cpu_decode_parallelism(CpuDecodeParallelism::Serial);
                ctx.tile_decode_context.staged_rgb8_pack = staged;
                let output = image
                    .decode_native_components_with_context(&mut ctx)
                    .unwrap();
                (
                    output,
                    ctx.tile_decode_context.debug_counters.idwt_output_samples,
                )
            };
            let (fused, writes) = decode(false);
            let (staged, staged_writes) = decode(true);
            assert!(
                writes < staged_writes,
                "the final RGB level should write to the output planes"
            );
            for (c, (a, b)) in fused.planes().iter().zip(staged.planes()).enumerate() {
                assert_eq!(a.data(), b.data());
                assert!(a.data().as_chunks::<2>().0.iter().eq(source
                    .as_chunks::<6>()
                    .0
                    .iter()
                    .map(|p| &p[c * 2..c * 2 + 2])));
            }
        }
    }

    /// A single-component decode to native samples leaves its last IDWT level
    /// to the pack. That must match the staged decode, which stores the last
    /// level as a plane first, byte for byte: at sizes that are and are not a
    /// multiple of the SIMD width, serial or in parallel strips, for both
    /// transforms and block coders. A single level and a tiled image must keep
    /// the staged path.
    #[test]
    fn fused_gray_last_level_native_decode_matches_separate_idwt() {
        use crate::{CpuDecodeParallelism, DecodeSettings, DecoderContext, EncodeOptions};

        struct Case {
            size: (u32, u32),
            levels: u8,
            tile_size: Option<(u32, u32)>,
            fuses: bool,
        }
        let case = |size, levels, fuses| Case {
            size,
            levels,
            tile_size: None,
            fuses,
        };
        let cases = [
            case((131, 97), 3, true),
            case((96, 80), 2, true),
            // Large enough for several parallel strips.
            case((520, 136), 5, true),
            case((64, 2_048), 5, true),
            // A single level and a tiled image stay staged.
            case((96, 75), 1, false),
            Case {
                tile_size: Some((128, 64)),
                ..case((256, 128), 4, false)
            },
        ];
        for Case {
            size: (width, height),
            levels,
            tile_size,
            fuses,
        } in cases
        {
            for (bit_depth, signed) in [
                (5_u8, false),
                (8, false),
                (8, true),
                (12, false),
                (12, true),
                (16, false),
                (16, true),
            ] {
                let pixels = noisy_gray_samples((width * height) as usize, bit_depth, signed);
                for (reversible, high_throughput) in
                    [(true, true), (false, true), (true, false), (false, false)]
                {
                    let options = EncodeOptions {
                        reversible,
                        num_decomposition_levels: levels,
                        tile_size,
                        ..EncodeOptions::default()
                    };
                    let encode = if high_throughput {
                        crate::encode_htj2k
                    } else {
                        crate::encode
                    };
                    let encoded = encode(&pixels, width, height, 1, bit_depth, signed, &options)
                        .expect("encode grayscale");
                    let image =
                        Image::new(&encoded, &DecodeSettings::default()).expect("parse image");
                    for parallelism in [CpuDecodeParallelism::Auto, CpuDecodeParallelism::Serial] {
                        let label = alloc::format!(
                            "{width}x{height} levels={levels} tile={tile_size:?} \
                             depth={bit_depth} signed={signed} reversible={reversible} \
                             ht={high_throughput} {parallelism:?}"
                        );
                        let decode = |staged: bool| {
                            let mut context = DecoderContext::default();
                            context.set_cpu_decode_parallelism(parallelism);
                            context.tile_decode_context.staged_rgb8_pack = staged;
                            let first = image
                                .decode_native_components_with_context(&mut context)
                                .expect("native decode");
                            // A second decode reuses the first one's buffers.
                            let second = image
                                .decode_native_components_with_context(&mut context)
                                .expect("native decode with a reused context");
                            assert_eq!(second.planes[0].bytes, first.planes[0].bytes, "{label}");
                            let idwt_samples = context
                                .tile_decode_context
                                .debug_counters
                                .idwt_output_samples;
                            (
                                second.planes.into_iter().next().unwrap().bytes,
                                idwt_samples,
                            )
                        };
                        let (staged, staged_idwt_samples) = decode(true);
                        let (fused, fused_idwt_samples) = decode(false);
                        // Only the fused pass leaves the last level to the pack.
                        assert_eq!(fused_idwt_samples < staged_idwt_samples, fuses, "{label}");
                        assert_eq!(fused, staged, "{label}");
                        if reversible {
                            assert_eq!(fused, pixels, "{label}");
                        }
                    }
                }
            }
        }
    }
}
