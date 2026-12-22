// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{
    abi::{CudaJ2kStoreRgbNativeJob, CudaJ2kStoreRgbaNativeJob},
    layout::{output_pixel_index, pixel_coords, source_index},
    memory::{load_f32, store_i16, store_u16, store_u8},
    sample::{
        round_ties_even_f32, sample_as_native_i16, sample_as_native_u16, sample_as_native_u8,
    },
    transform::inverse_mct_sample,
};

// Transform selectors written by the host: 0 reversible 5/3 without MCT,
// 1 RCT, 2 ICT, 3 irreversible 9/7 without MCT.
const TRANSFORM_RCT: u32 = 1;
const TRANSFORM_ICT: u32 = 2;

#[inline(always)]
fn applies_mct(transform: u32) -> bool {
    transform == TRANSFORM_RCT || transform == TRANSFORM_ICT
}

// Every 9/7 selector rounds the centered sample ties-to-even before the level
// shift, as the CPU store does, whether or not an ICT ran.
#[inline(always)]
fn add_native_level_shift(sample: f32, addend: f32, transform: u32) -> f32 {
    let centered = if transform >= TRANSFORM_ICT {
        round_ties_even_f32(sample)
    } else {
        sample
    };
    centered + addend
}

#[inline(always)]
pub(crate) fn exact_rgb_samples(
    plane0: *const f32,
    plane1: *const f32,
    plane2: *const f32,
    job: CudaJ2kStoreRgbNativeJob,
    row: u32,
    col: u32,
) -> (f32, f32, f32) {
    let src0 = source_index(job.input_width0, job.source_x0, job.source_y0, row, col);
    let src1 = source_index(job.input_width1, job.source_x1, job.source_y1, row, col);
    let src2 = source_index(job.input_width2, job.source_x2, job.source_y2, row, col);
    let samples = (
        load_f32(plane0, src0),
        load_f32(plane1, src1),
        load_f32(plane2, src2),
    );
    let (out0, out1, out2) = if applies_mct(job.transform) {
        inverse_mct_sample(
            samples.0,
            samples.1,
            samples.2,
            u32::from(job.transform == TRANSFORM_ICT),
        )
    } else {
        samples
    };
    (
        add_native_level_shift(out0, job.addend0, job.transform),
        add_native_level_shift(out1, job.addend1, job.transform),
        add_native_level_shift(out2, job.addend2, job.transform),
    )
}

#[inline(always)]
pub(crate) fn exact_rgb_destination(
    job: CudaJ2kStoreRgbNativeJob,
    pixel: u32,
    channel: u32,
) -> u32 {
    if job.layout == 0 {
        pixel * 3 + channel
    } else {
        channel * job.output_width * job.output_height + pixel
    }
}

trait NativeSample: Copy {
    fn from_sample(sample: f32, bit_depth: u32) -> Self;
    fn store(output: *mut Self, index: u32, sample: Self);
}

impl NativeSample for u8 {
    #[inline(always)]
    fn from_sample(sample: f32, bit_depth: u32) -> Self {
        sample_as_native_u8(sample, bit_depth)
    }

    #[inline(always)]
    fn store(output: *mut Self, index: u32, sample: Self) {
        store_u8(output, index, sample);
    }
}

impl NativeSample for u16 {
    #[inline(always)]
    fn from_sample(sample: f32, bit_depth: u32) -> Self {
        sample_as_native_u16(sample, bit_depth)
    }

    #[inline(always)]
    fn store(output: *mut Self, index: u32, sample: Self) {
        store_u16(output, index, sample);
    }
}

impl NativeSample for i16 {
    #[inline(always)]
    fn from_sample(sample: f32, bit_depth: u32) -> Self {
        sample_as_native_i16(sample, bit_depth)
    }

    #[inline(always)]
    fn store(output: *mut Self, index: u32, sample: Self) {
        store_i16(output, index, sample);
    }
}

#[inline(always)]
fn store_rgb_native<T: NativeSample>(
    planes: (*const f32, *const f32, *const f32),
    output: *mut T,
    job: CudaJ2kStoreRgbNativeJob,
    gid: u32,
) {
    let (row, col) = pixel_coords(gid, job.copy_width);
    let pixel = output_pixel_index(job.output_width, job.output_x, job.output_y, row, col);
    let samples = exact_rgb_samples(planes.0, planes.1, planes.2, job, row, col);
    for (channel, sample, bit_depth) in [
        (0, samples.0, job.bit_depth0),
        (1, samples.1, job.bit_depth1),
        (2, samples.2, job.bit_depth2),
    ] {
        T::store(
            output,
            exact_rgb_destination(job, pixel, channel),
            T::from_sample(sample, bit_depth),
        );
    }
}

#[inline(always)]
pub(crate) fn store_rgb8_native_sample(
    plane0: *const f32,
    plane1: *const f32,
    plane2: *const f32,
    output: *mut u8,
    job: CudaJ2kStoreRgbNativeJob,
    gid: u32,
) {
    store_rgb_native((plane0, plane1, plane2), output, job, gid);
}

#[inline(always)]
pub(crate) fn store_rgb16_native_sample(
    plane0: *const f32,
    plane1: *const f32,
    plane2: *const f32,
    output: *mut u16,
    job: CudaJ2kStoreRgbNativeJob,
    gid: u32,
) {
    store_rgb_native((plane0, plane1, plane2), output, job, gid);
}

#[inline(always)]
pub(crate) fn store_rgbi16_native_sample(
    plane0: *const f32,
    plane1: *const f32,
    plane2: *const f32,
    output: *mut i16,
    job: CudaJ2kStoreRgbNativeJob,
    gid: u32,
) {
    store_rgb_native((plane0, plane1, plane2), output, job, gid);
}

#[inline(always)]
pub(crate) fn exact_rgba_samples(
    plane0: *const f32,
    plane1: *const f32,
    plane2: *const f32,
    plane3: *const f32,
    job: CudaJ2kStoreRgbaNativeJob,
    row: u32,
    col: u32,
) -> (f32, f32, f32, f32) {
    let src0 = source_index(job.input_width0, job.source_x0, job.source_y0, row, col);
    let src1 = source_index(job.input_width1, job.source_x1, job.source_y1, row, col);
    let src2 = source_index(job.input_width2, job.source_x2, job.source_y2, row, col);
    let src3 = source_index(job.input_width3, job.source_x3, job.source_y3, row, col);
    let rgb = (
        load_f32(plane0, src0),
        load_f32(plane1, src1),
        load_f32(plane2, src2),
    );
    let (out0, out1, out2) = if applies_mct(job.transform) {
        inverse_mct_sample(
            rgb.0,
            rgb.1,
            rgb.2,
            u32::from(job.transform == TRANSFORM_ICT),
        )
    } else {
        rgb
    };
    (
        add_native_level_shift(out0, job.addend0, job.transform),
        add_native_level_shift(out1, job.addend1, job.transform),
        add_native_level_shift(out2, job.addend2, job.transform),
        add_native_level_shift(load_f32(plane3, src3), job.addend3, job.transform),
    )
}

#[inline(always)]
pub(crate) fn exact_rgba_destination(
    job: CudaJ2kStoreRgbaNativeJob,
    pixel: u32,
    channel: u32,
) -> u32 {
    if job.layout == 0 {
        pixel * 4 + channel
    } else {
        channel * job.output_width * job.output_height + pixel
    }
}

#[inline(always)]
fn store_rgba_native<T: NativeSample>(
    planes: (*const f32, *const f32, *const f32, *const f32),
    output: *mut T,
    job: CudaJ2kStoreRgbaNativeJob,
    gid: u32,
) {
    let (row, col) = pixel_coords(gid, job.copy_width);
    let pixel = output_pixel_index(job.output_width, job.output_x, job.output_y, row, col);
    let samples = exact_rgba_samples(planes.0, planes.1, planes.2, planes.3, job, row, col);
    for (channel, sample, bit_depth) in [
        (0, samples.0, job.bit_depth0),
        (1, samples.1, job.bit_depth1),
        (2, samples.2, job.bit_depth2),
        (3, samples.3, job.bit_depth3),
    ] {
        T::store(
            output,
            exact_rgba_destination(job, pixel, channel),
            T::from_sample(sample, bit_depth),
        );
    }
}

#[inline(always)]
pub(crate) fn store_rgba8_native_sample(
    plane0: *const f32,
    plane1: *const f32,
    plane2: *const f32,
    plane3: *const f32,
    output: *mut u8,
    job: CudaJ2kStoreRgbaNativeJob,
    gid: u32,
) {
    store_rgba_native((plane0, plane1, plane2, plane3), output, job, gid);
}

#[inline(always)]
pub(crate) fn store_rgba16_native_sample(
    plane0: *const f32,
    plane1: *const f32,
    plane2: *const f32,
    plane3: *const f32,
    output: *mut u16,
    job: CudaJ2kStoreRgbaNativeJob,
    gid: u32,
) {
    store_rgba_native((plane0, plane1, plane2, plane3), output, job, gid);
}

#[inline(always)]
pub(crate) fn store_rgbai16_native_sample(
    plane0: *const f32,
    plane1: *const f32,
    plane2: *const f32,
    plane3: *const f32,
    output: *mut i16,
    job: CudaJ2kStoreRgbaNativeJob,
    gid: u32,
) {
    store_rgba_native((plane0, plane1, plane2, plane3), output, job, gid);
}
