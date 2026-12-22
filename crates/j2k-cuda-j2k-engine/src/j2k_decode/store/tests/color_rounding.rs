// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{
    CudaContext, CudaError, CudaJ2kStoreRgbNativeJob, CudaJ2kStoreRgbNativeTarget,
    CudaJ2kStoreRgbaNativeJob, CudaJ2kStoreRgbaNativeTarget,
};

use super::color_native::exact_native_rgb_job;

mod display_mct;
mod rgba;

fn assert_invalid_argument<T>(result: Result<T, CudaError>, expected: &str) {
    match result {
        Err(CudaError::InvalidArgument { message }) => assert_eq!(message, expected),
        Err(error) => panic!("expected invalid argument '{expected}', got {error}"),
        Ok(_) => panic!("expected invalid argument '{expected}'"),
    }
}

#[test]
fn native_color_metadata_errors_precede_precision_when_runtime_required() {
    if !j2k_test_support::cuda_runtime_gate(module_path!()) {
        return;
    }
    let context = CudaContext::system_default().expect("CUDA context");
    let plane = context.upload_f32(&[0.0, 0.0]).expect("resident plane");
    let engine = crate::J2kCudaEngine::new(&context);

    let bad_layout = "layout must be NHWC or NCHW";
    let bad_metadata = "transform or reserved field is invalid";
    let bad_precision = "precision must fit in 8-bit storage";
    // Remove one invalid field at a time. Only alpha exceeds the RGBA precision limit.
    for (layout, transform, reserved, rgb_reason, alpha_reason) in [
        (2, 4, 1, bad_layout, bad_layout),
        (0, 4, 1, "transform selector is invalid", bad_metadata),
        (0, 0, 1, "reserved field must be zero", bad_metadata),
        (0, 0, 0, bad_precision, bad_precision),
    ] {
        let result =
            engine.j2k_store_rgb8_native_batch_contiguous_device(&[CudaJ2kStoreRgbNativeTarget {
                output_index: 0,
                plane0: &plane,
                plane1: &plane,
                plane2: &plane,
                job: CudaJ2kStoreRgbNativeJob {
                    transform,
                    reserved,
                    ..exact_native_rgb_job(9, layout)
                },
            }]);
        assert_invalid_argument(result, &format!("exact-native RGB {rgb_reason}"));
        let result = engine.j2k_store_rgba8_native_batch_contiguous_device(&[
            CudaJ2kStoreRgbaNativeTarget {
                output_index: 0,
                plane0: &plane,
                plane1: &plane,
                plane2: &plane,
                plane3: &plane,
                job: CudaJ2kStoreRgbaNativeJob {
                    layout,
                    transform,
                    reserved,
                    bit_depth3: 9,
                    ..rgba::irreversible_rgba_job()
                },
            },
        ]);
        assert_invalid_argument(result, &format!("exact-native RGBA {alpha_reason}"));
    }
}

#[test]
fn irreversible_native_rgb_rounds_centered_ties_even_before_shift_when_runtime_required() {
    if !j2k_test_support::cuda_runtime_gate(module_path!()) {
        return;
    }

    let context = CudaContext::system_default().expect("CUDA context");
    let plane0 = context.upload_f32(&[0.5, -1.5]).expect("plane 0");
    let plane1 = context.upload_f32(&[0.0, 0.0]).expect("plane 1");
    let plane2 = context.upload_f32(&[0.0, 0.0]).expect("plane 2");
    let mut job: CudaJ2kStoreRgbNativeJob = exact_native_rgb_job(8, 0);
    job.input_width0 = 2;
    job.input_width1 = 2;
    job.input_width2 = 2;
    job.copy_width = 2;
    job.output_width = 2;
    job.addend0 = 128.0;
    job.addend1 = 128.0;
    job.addend2 = 128.0;
    job.transform = 2;

    let output = crate::J2kCudaEngine::new(&context)
        .j2k_store_rgb8_native_batch_contiguous_device(&[CudaJ2kStoreRgbNativeTarget {
            output_index: 0,
            plane0: &plane0,
            plane1: &plane1,
            plane2: &plane2,
            job,
        }])
        .expect("irreversible RGB U8 batch store");
    let mut actual = [0_u8; 6];
    output
        .output()
        .copy_to_host(&mut actual)
        .expect("download irreversible RGB U8");
    assert_eq!(&actual[..3], &[128, 128, 128]);
    assert_eq!(&actual[3..], &[126, 126, 126]);
}

#[test]
fn irreversible_native_rgb_without_mct_rounds_each_plane_before_shift_when_runtime_required() {
    if !j2k_test_support::cuda_runtime_gate(module_path!()) {
        return;
    }

    let context = CudaContext::system_default().expect("CUDA context");
    let plane0 = context.upload_f32(&[0.5, -9.5]).expect("plane 0");
    let plane1 = context.upload_f32(&[2.5, -1.5]).expect("plane 1");
    let plane2 = context.upload_f32(&[-0.5, 7.5]).expect("plane 2");
    let mut job: CudaJ2kStoreRgbNativeJob = exact_native_rgb_job(8, 0);
    job.input_width0 = 2;
    job.input_width1 = 2;
    job.input_width2 = 2;
    job.copy_width = 2;
    job.output_width = 2;
    job.addend0 = 128.0;
    job.addend1 = 128.0;
    job.addend2 = 128.0;
    // 9/7 without MCT: each plane rounds ties-to-even, no ICT mixes them.
    job.transform = 3;

    let output = crate::J2kCudaEngine::new(&context)
        .j2k_store_rgb8_native_batch_contiguous_device(&[CudaJ2kStoreRgbNativeTarget {
            output_index: 0,
            plane0: &plane0,
            plane1: &plane1,
            plane2: &plane2,
            job,
        }])
        .expect("irreversible RGB U8 batch store without MCT");
    let mut actual = [0_u8; 6];
    output
        .output()
        .copy_to_host(&mut actual)
        .expect("download irreversible RGB U8 without MCT");
    assert_eq!(actual, [128, 130, 128, 118, 126, 136]);
}
