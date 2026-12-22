// SPDX-License-Identifier: MIT OR Apache-2.0

//! The sampled-plane expansion kernel against a host model of the CPU
//! decoder's placement of a subsampled component.

use super::super::cuda_runtime_gate;
use crate::{
    f32_slice_as_bytes, f32_slice_as_bytes_mut, CudaContext, CudaJ2kExpandSampledPlaneJob,
};

/// Place every input sample over its footprint on the reference grid, clipped
/// to the output plane, as the CPU decoder places a subsampled component.
/// Output samples no footprint reaches keep the fill.
fn place_footprints(input: &[f32], job: &CudaJ2kExpandSampledPlaneJob) -> Vec<f32> {
    let size = |value: u32| usize::try_from(value).expect("test geometry fits usize");
    let width = size(job.output_width);
    let mut output = vec![job.fill; width * size(job.output_height)];
    let columns = size(job.offset_x)..size(job.offset_x) + width;
    let rows = size(job.offset_y)..size(job.offset_y) + size(job.output_height);
    for plane_row in 0..size(job.input_height) {
        let top = (size(job.input_y) + plane_row) * size(job.sampling_y);
        let covered_rows = top.max(rows.start)..(top + size(job.sampling_y)).min(rows.end);
        for plane_col in 0..size(job.input_width) {
            let left = (size(job.input_x) + plane_col) * size(job.sampling_x);
            let covered_columns =
                left.max(columns.start)..(left + size(job.sampling_x)).min(columns.end);
            let sample = input[plane_row * size(job.input_width) + plane_col];
            for row in covered_rows.clone() {
                for column in covered_columns.clone() {
                    output[(row - rows.start) * width + (column - columns.start)] = sample;
                }
            }
        }
    }
    output
}

/// Distinct samples, with fractions, negatives and both zeros.
fn plane(width: u32, height: u32) -> Vec<f32> {
    (0..width * height)
        .map(|index| match index % 97 {
            0 => -0.0,
            1 => 0.0,
            _ => {
                f32::from(u16::try_from(index).expect("test plane fits u16")).mul_add(0.37, -211.25)
            }
        })
        .collect()
}

fn job(
    input: (u32, u32),
    output: (u32, u32),
    sampling: (u32, u32),
) -> CudaJ2kExpandSampledPlaneJob {
    CudaJ2kExpandSampledPlaneJob {
        input_width: input.0,
        input_height: input.1,
        input_x: 0,
        input_y: 0,
        output_width: output.0,
        output_height: output.1,
        offset_x: 0,
        offset_y: 0,
        sampling_x: sampling.0,
        sampling_y: sampling.1,
        fill: -128.0,
    }
}

fn cases() -> Vec<CudaJ2kExpandSampledPlaneJob> {
    vec![
        // Whole footprints.
        job((4, 3), (8, 6), (2, 2)),
        job((4, 3), (8, 3), (2, 1)),
        job((4, 3), (4, 6), (1, 2)),
        job((4, 3), (12, 6), (3, 2)),
        job((4, 3), (16, 12), (4, 4)),
        job((4, 3), (4, 3), (1, 1)),
        job((1, 1), (255, 255), (255, 255)),
        // The last footprints are clipped at the image edge.
        job((5, 4), (9, 7), (2, 2)),
        job((5, 4), (13, 7), (3, 2)),
        job((1, 1), (1, 1), (2, 2)),
        // More than one launch block, with odd sizes.
        job((257, 131), (513, 261), (2, 2)),
        job((171, 87), (511, 173), (3, 2)),
        // An image origin of (1, 1): the plane starts at component sample
        // (1, 1), so the first output column and row are not covered.
        CudaJ2kExpandSampledPlaneJob {
            input_x: 1,
            input_y: 1,
            offset_x: 1,
            offset_y: 1,
            ..job((3, 2), (6, 5), (2, 2))
        },
        // An origin on a sample boundary leaves nothing uncovered.
        CudaJ2kExpandSampledPlaneJob {
            input_x: 2,
            input_y: 1,
            offset_x: 4,
            offset_y: 3,
            ..job((3, 3), (6, 6), (2, 3))
        },
        // A window of the component: the output to its right and below it
        // takes the fill.
        CudaJ2kExpandSampledPlaneJob {
            input_x: 2,
            input_y: 3,
            offset_x: 4,
            offset_y: 6,
            ..job((2, 2), (7, 9), (2, 2))
        },
        // No input at all.
        job((0, 0), (5, 3), (2, 2)),
    ]
}

#[test]
fn j2k_expand_sampled_plane_matches_cpu_placement_when_runtime_required() {
    if !cuda_runtime_gate() {
        return;
    }
    let context = CudaContext::system_default().expect("CUDA context");
    let pool = context.buffer_pool();
    let engine = crate::J2kCudaEngine::new(&context);
    for job in cases() {
        let input = plane(job.input_width, job.input_height);
        let expected = place_footprints(&input, &job);
        let input_buffer = context
            .upload(f32_slice_as_bytes(&input))
            .expect("upload sampled plane");
        let output = engine
            .j2k_expand_sampled_plane_device_with_pool(&input_buffer, job, &pool)
            .expect("expand sampled plane");
        assert_eq!(output.execution().kernel_dispatches(), 1, "{job:?}");
        let (buffer, _) = output.into_parts();
        assert_eq!(buffer.byte_len(), expected.len() * 4, "{job:?}");
        let mut actual = vec![f32::NAN; expected.len()];
        buffer
            .copy_to_host(f32_slice_as_bytes_mut(&mut actual))
            .expect("read expanded plane");
        let first_difference = actual
            .iter()
            .zip(&expected)
            .position(|(actual, expected)| actual.to_bits() != expected.to_bits());
        assert_eq!(
            first_difference.map(|index| (index, actual[index], expected[index])),
            None,
            "{job:?}"
        );
    }
}

/// The host model itself, on a case small enough to write out.
#[test]
fn the_host_model_places_footprints_and_fills_the_rest() {
    let model = CudaJ2kExpandSampledPlaneJob {
        input_x: 1,
        offset_x: 1,
        ..job((2, 1), (4, 3), (2, 2))
    };
    // Reference columns 1..5 hold component samples 0, 1, 1, 2; the plane
    // starts at sample 1 and has no row for reference row 2.
    assert_eq!(
        place_footprints(&[7.0, 9.0], &model),
        [-128.0, 7.0, 7.0, 9.0, -128.0, 7.0, 7.0, 9.0, -128.0, -128.0, -128.0, -128.0]
    );
}
