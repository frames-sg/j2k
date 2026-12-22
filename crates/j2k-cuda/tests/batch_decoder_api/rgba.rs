// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use j2k::{
    prepare_batch, BatchDecodeOptions, BatchLayout, CpuBatchDecoder, CpuBatchSamples,
    DecodeRequest, EncodedImage, NativeSampleType, Rect,
};
use j2k_core::Downscale;
use j2k_cuda::{CudaBatchDecoder, CudaSession};
use j2k_cuda_runtime::{CudaContext, CudaExternalDeviceBufferViewMut};
use j2k_test_support::rgba::{wrap_classic_rgba_jp2, wrap_rgba_jph};
use j2k_test_support::{generated_htj2k_rgba_fixture, Htj2kRgbaAlpha, Htj2kRgbaSampleProfile};

#[test]
fn exact_rgba_resident_and_external_match_cpu_across_codecs_types_geometry_and_layouts() {
    if !j2k_test_support::cuda_runtime_gate(module_path!()) {
        return;
    }
    let requests = [
        DecodeRequest::Full,
        DecodeRequest::Region {
            roi: Rect {
                x: 1,
                y: 2,
                w: 5,
                h: 4,
            },
        },
        DecodeRequest::Reduced {
            scale: Downscale::Half,
        },
        DecodeRequest::RegionReduced {
            roi: Rect {
                x: 1,
                y: 2,
                w: 5,
                h: 4,
            },
            scale: Downscale::Half,
        },
    ];
    let context = CudaContext::system_default().expect("CUDA context");
    for profile in [
        Htj2kRgbaSampleProfile::U8Rct,
        Htj2kRgbaSampleProfile::U12,
        Htj2kRgbaSampleProfile::I16,
    ] {
        let fixture = generated_htj2k_rgba_fixture(profile, Htj2kRgbaAlpha::Straight);
        let encodings = [
            (
                "HTJ2K",
                Arc::<[u8]>::from(wrap_rgba_jph(&fixture.encoded, fixture.alpha)),
            ),
            (
                "classic JPEG 2000",
                Arc::<[u8]>::from(wrap_classic_rgba_jp2(&fixture, 2)),
            ),
        ];
        for (codec, encoded) in encodings {
            for layout in [BatchLayout::Nhwc, BatchLayout::Nchw] {
                for request in requests {
                    assert_one_case(&context, codec, &encoded, layout, request, 1);
                }
            }
        }
    }
}

#[test]
fn exact_rgba_groups_above_the_decode_chunk_match_cpu_across_sample_types() {
    if !j2k_test_support::cuda_runtime_gate(module_path!()) {
        return;
    }
    // One more image than the 32-image CUDA colour decode chunk.
    let count = 33;
    let context = CudaContext::system_default().expect("CUDA context");
    for profile in [
        Htj2kRgbaSampleProfile::U8Rct,
        Htj2kRgbaSampleProfile::U12,
        Htj2kRgbaSampleProfile::I16,
    ] {
        let fixture = generated_htj2k_rgba_fixture(profile, Htj2kRgbaAlpha::Straight);
        let encoded = Arc::<[u8]>::from(wrap_rgba_jph(&fixture.encoded, fixture.alpha));
        for layout in [BatchLayout::Nhwc, BatchLayout::Nchw] {
            assert_one_case(
                &context,
                "HTJ2K",
                &encoded,
                layout,
                DecodeRequest::Full,
                count,
            );
        }
    }
}

fn assert_one_case(
    context: &CudaContext,
    codec: &str,
    encoded: &Arc<[u8]>,
    layout: BatchLayout,
    request: DecodeRequest,
    count: usize,
) {
    let options = {
        let mut options = BatchDecodeOptions::default();
        options.layout = layout;
        options
    };
    let prepared = prepare_batch(
        vec![EncodedImage::new(Arc::clone(encoded), request); count],
        options,
    )
    .unwrap_or_else(|error| panic!("prepare {codec} RGBA: {error}"));
    assert!(prepared.errors().is_empty(), "{codec} preflight errors");
    let [group] = prepared.groups() else {
        panic!("expected one {codec} RGBA group")
    };
    if codec == "HTJ2K" {
        assert!(group.images()[0].htj2k_plan().is_some());
    } else {
        assert!(group.images()[0].classic_plan().is_some());
    }

    let mut cpu = CpuBatchDecoder::new(options);
    let oracle = cpu
        .decode_prepared(&prepared)
        .unwrap_or_else(|error| panic!("CPU {codec} RGBA oracle: {error}"));
    let expected = samples_as_bytes(oracle.groups()[0].samples());

    let session = CudaSession::with_context(context.clone());
    let mut decoder = CudaBatchDecoder::with_session_and_options(session, options);
    let mut allocation = context
        .allocate(expected.len())
        .expect("RGBA external destination");
    let submitted = {
        let ptr = allocation.device_ptr();
        let len = allocation.byte_len();
        let alignment = match group.info().sample_type {
            NativeSampleType::U8 => 1,
            NativeSampleType::U16 | NativeSampleType::I16 => 2,
            _ => panic!("unsupported RGBA sample type"),
        };
        // SAFETY: the allocation is exclusively borrowed until submission
        // completion and is not read while codec work is pending.
        let mut destination = unsafe {
            CudaExternalDeviceBufferViewMut::from_raw_parts(
                context,
                ptr,
                len,
                alignment,
                &mut allocation,
            )
        }
        .expect("RGBA external view");
        // SAFETY: the destination owner remains live and inaccessible until wait.
        unsafe { decoder.submit_batch_into(group, &mut destination) }
            .unwrap_or_else(|error| panic!("submit external {codec} RGBA: {error}"))
    };
    submitted
        .wait()
        .unwrap_or_else(|error| panic!("wait external {codec} RGBA: {error}"));
    let mut external = vec![0_u8; expected.len()];
    allocation
        .copy_to_host(&mut external)
        .expect("download external RGBA");
    assert_eq!(
        external, expected,
        "external {codec} {layout:?} {request:?}"
    );

    let resident = decoder
        .decode_prepared(&prepared)
        .unwrap_or_else(|error| panic!("decode resident {codec} RGBA: {error}"));
    assert!(
        resident.group_errors().is_empty(),
        "{codec} resident errors"
    );
    let dense = resident.groups()[0].dense_output();
    let mut actual = vec![0_u8; expected.len()];
    dense
        .buffer()
        .copy_range_to_host(dense.ranges()[0].offset, &mut actual)
        .expect("download resident RGBA");
    assert_eq!(actual, expected, "resident {codec} {layout:?} {request:?}");
}

fn samples_as_bytes(samples: &CpuBatchSamples) -> Vec<u8> {
    match samples {
        CpuBatchSamples::U8(samples) => samples.clone(),
        CpuBatchSamples::U16(samples) => samples
            .iter()
            .flat_map(|sample| sample.to_ne_bytes())
            .collect(),
        CpuBatchSamples::I16(samples) => samples
            .iter()
            .flat_map(|sample| sample.to_ne_bytes())
            .collect(),
        other => panic!("unsupported RGBA oracle type: {other:?}"),
    }
}
