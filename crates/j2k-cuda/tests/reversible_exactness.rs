// SPDX-License-Identifier: MIT OR Apache-2.0

//! Reversible streams whose header doesn't prove the `f32` 5/3 and colour
//! transforms exact: the CPU decoder takes them with integers, or checks its
//! decoded coefficients and switches to integers where they need it. The
//! CUDA kernels run those transforms in `f32`, where such a stream may
//! decode to other samples, so every explicit CUDA route rejects it, and
//! automatic selection returns the CPU's bytes.

#![cfg(feature = "cuda-runtime")]

use std::sync::Arc;

use j2k::{prepare_batch, BatchDecodeOptions, DecodeRequest, DeviceDecodeRequest, EncodedImage};
use j2k_core::{
    BackendRequest, Downscale, ImageDecode, ImageDecodeDevice, PixelFormat, Rect,
    TileBatchDecodeManyDevice,
};
use j2k_cuda::{
    Codec, CudaBatchDecoder, CudaSession, Error, J2kContext, J2kDecoder, J2kScratchPool, Surface,
    SurfaceResidency,
};
use j2k_test_support::reversible_cases::{cases, Case};
use j2k_test_support::{
    cuda_runtime_and_strict_oxide_gate, lifting_mismatch_codestream, with_component_precision,
    LIFTING_MISMATCH_FULL_SAMPLE,
};

const REJECTION: &str = "J2K CUDA decode: reversible transform values may exceed 2^24; the device transforms are not exact for this stream";

const REGION: Rect = Rect {
    x: 4,
    y: 4,
    w: 24,
    h: 20,
};

/// What a route that must reject returned, or `None` for the rejection.
fn unexpected<T>(result: Result<T, Error>) -> Option<String> {
    match result {
        Err(error) => unexpected_error(&error),
        Ok(_) => Some("decoded".to_string()),
    }
}

fn unexpected_error(error: &Error) -> Option<String> {
    match error {
        Error::UnsupportedCudaRequest { reason } if *reason == REJECTION => None,
        error => Some(format!("{error:?}")),
    }
}

/// Runs `route`, which returns what [`unexpected`] makes of its result, on
/// the case's stream, which it must reject as such.
fn check_route(
    case: &Case,
    name: &str,
    failures: &mut Vec<String>,
    route: impl FnOnce(&[u8]) -> Option<String>,
) {
    if let Some(outcome) = route(&case.bytes) {
        failures.push(format!("{} {name}: {outcome}", case.label));
    }
}

fn explicit_route_failures(
    case: &Case,
    format: PixelFormat,
    session: &mut CudaSession,
) -> Vec<String> {
    let mut failures = Vec::new();
    check_route(case, &format!("{format:?} full"), &mut failures, |bytes| {
        unexpected(
            J2kDecoder::new(bytes)
                .expect("decoder")
                .decode_to_device(format, BackendRequest::Cuda),
        )
    });
    for (name, request) in [
        ("full with session", DeviceDecodeRequest::Full),
        ("region", DeviceDecodeRequest::Region { roi: REGION }),
        (
            "half",
            DeviceDecodeRequest::Scaled {
                scale: Downscale::Half,
            },
        ),
        (
            "region half",
            DeviceDecodeRequest::RegionScaled {
                roi: REGION,
                scale: Downscale::Half,
            },
        ),
    ] {
        check_route(
            case,
            &format!("{format:?} {name}"),
            &mut failures,
            |bytes| {
                unexpected(
                    J2kDecoder::new(bytes)
                        .expect("decoder")
                        .decode_request_to_device_with_session(format, request, session),
                )
            },
        );
    }
    let ordinary = case.ordinary.clone();
    for (name, inputs) in [
        ("batch of one", 1),
        ("batch of two identical", 2),
        ("batch of two distinct", 0),
    ] {
        let inputs_of = |bytes: &[u8]| -> Vec<Vec<u8>> {
            match inputs {
                0 => [bytes.to_vec(), ordinary.clone()].into(),
                count => core::iter::repeat_n(bytes.to_vec(), count).collect(),
            }
        };
        check_route(
            case,
            &format!("{format:?} {name}"),
            &mut failures,
            |bytes| {
                let owned = inputs_of(bytes);
                let inputs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
                unexpected(J2kDecoder::decode_batch_to_device_with_session(
                    &inputs, format, session,
                ))
            },
        );
        check_route(
            case,
            &format!("{format:?} tiles {name}"),
            &mut failures,
            |bytes| {
                let owned = inputs_of(bytes);
                let inputs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
                let mut ctx = J2kContext::default();
                let mut pool = J2kScratchPool::new();
                unexpected(Codec::decode_tiles_to_device(
                    &mut ctx,
                    &mut pool,
                    &inputs,
                    format,
                    BackendRequest::Cuda,
                ))
            },
        );
    }
    failures
}

/// The prepared-batch decoder for each request kind.
fn prepared_batch_failures(case: &Case) -> Vec<String> {
    let options = BatchDecodeOptions::default();
    let mut decoder = CudaBatchDecoder::new();
    let mut failures = Vec::new();
    for request in [
        DecodeRequest::Full,
        DecodeRequest::Region { roi: REGION },
        DecodeRequest::Reduced {
            scale: Downscale::Half,
        },
    ] {
        check_route(
            case,
            &format!("batch {request:?}"),
            &mut failures,
            |bytes| {
                let source: Arc<[u8]> = Arc::from(bytes);
                let prepared = prepare_batch(vec![EncodedImage::new(source, request)], options)
                    .expect("prepare");
                assert!(prepared.errors().is_empty(), "{:?}", prepared.errors());
                match decoder.decode_prepared(&prepared) {
                    Err(j2k_cuda::CudaBatchError::GroupExecution { source, .. }) => {
                        unexpected_error(&source)
                    }
                    Err(error) => Some(format!("{error:?}")),
                    Ok(output) => match output.group_errors() {
                        [] => Some("decoded".to_string()),
                        [only] => unexpected_error(only.source()),
                        errors => Some(format!("{errors:?}")),
                    },
                }
            },
        );
    }
    failures
}

/// Exact operations on a prepared image of each case: `j2k` prepares no
/// offset plan for it, and the CUDA batch decoder rejects the operation as
/// such rather than for the missing plan.
fn exact_operation_failures(case: &Case, decoder: &mut CudaBatchDecoder) -> Vec<String> {
    let options = BatchDecodeOptions::default();
    let source: Arc<[u8]> = Arc::from(case.bytes.as_slice());
    let prepared = prepare_batch(
        vec![EncodedImage::new(source, DecodeRequest::Full)],
        options,
    )
    .expect("prepare batch");
    assert!(prepared.errors().is_empty(), "{:?}", prepared.errors());
    let image = &prepared.groups()[0].images()[0];
    let (width, height) = dimensions(&case.bytes);
    let whole = Rect {
        x: 0,
        y: 0,
        w: width,
        h: height,
    };
    let mut failures = Vec::new();
    for (name, roi, levels) in [
        ("full", whole, 0),
        ("region", REGION, 0),
        ("reduced", whole, 1),
    ] {
        let operations = [j2k::PreparedImageOperation::new(image, roi, levels)];
        let outcome = match decoder.decode_operations(&operations) {
            Err(j2k_cuda::CudaBatchError::GroupExecution { source, .. }) => {
                unexpected_error(&source)
            }
            Err(error) => Some(format!("{error:?}")),
            Ok(output) => match (output.errors(), output.group_errors()) {
                ([], [only]) => unexpected_error(only.source()),
                ([], []) => Some("decoded".to_string()),
                (errors, group_errors) => Some(format!("{errors:?} {group_errors:?}")),
            },
        };
        if let Some(outcome) = outcome {
            failures.push(format!("{} operation {name}: {outcome}", case.label));
        }
    }
    failures
}

#[test]
fn exact_cuda_operations_reject_streams_whose_transforms_are_not_proven_exact() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }
    let mut decoder = CudaBatchDecoder::new();
    let mut failures = Vec::new();
    for case in cases() {
        failures.extend(exact_operation_failures(&case, &mut decoder));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn explicit_cuda_routes_reject_streams_whose_transforms_are_not_proven_exact() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }
    let mut session = CudaSession::default();
    let mut failures = Vec::new();
    for case in cases() {
        for &format in case.formats {
            failures.extend(explicit_route_failures(&case, format, &mut session));
        }
        failures.extend(prepared_batch_failures(&case));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn dimensions(bytes: &[u8]) -> (u32, u32) {
    j2k::J2kDecoder::new(bytes)
        .expect("decoder")
        .info()
        .dimensions
}

fn cpu_pixels(bytes: &[u8], format: PixelFormat) -> Vec<u8> {
    let (width, height) = dimensions(bytes);
    let stride = width as usize * format.bytes_per_pixel();
    let mut pixels = vec![0u8; stride * height as usize];
    J2kDecoder::new(bytes)
        .expect("decoder")
        .decode_into(&mut pixels, stride, format)
        .expect("CPU decode");
    pixels
}

fn download(surface: &Surface, bytes: &[u8], format: PixelFormat) -> Vec<u8> {
    let (width, height) = dimensions(bytes);
    let stride = width as usize * format.bytes_per_pixel();
    let mut pixels = vec![0u8; stride * height as usize];
    surface
        .download_into(&mut pixels, stride)
        .expect("download surface");
    pixels
}

/// Automatic selection takes CUDA for large classic lossless grey and RGB
/// images; for these, whose transforms the header doesn't prove, it
/// returns the CPU's bytes. 8-bit, so that the sample the `f32` transforms
/// get wrong, 131 on the CPU, shows in the output.
#[test]
fn automatic_selection_returns_the_cpu_decode_of_streams_whose_transforms_are_not_proven_exact() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }
    for (components, size, format) in [(1, 2592, PixelFormat::Gray8), (3, 1024, PixelFormat::Rgb8)]
    {
        let mut bytes = lifting_mismatch_codestream(false, size, components);
        for component in 0..usize::from(components) {
            bytes = with_component_precision(&bytes, component, 8);
        }
        let cpu = cpu_pixels(&bytes, format);
        let (x, y) = LIFTING_MISMATCH_FULL_SAMPLE;
        let at = (y * size + x) as usize * usize::from(components);
        assert_eq!(cpu[at], 131, "the integer transforms' sample");
        let surface = J2kDecoder::new(&bytes)
            .expect("decoder")
            .decode_to_device(format, BackendRequest::Auto)
            .expect("Auto decode");
        assert_ne!(surface.residency(), SurfaceResidency::CudaResidentDecode);
        assert!(
            download(&surface, &bytes, format) == cpu,
            "x{components} Auto"
        );
        let inputs = vec![bytes.as_slice(); 16];
        let mut ctx = J2kContext::default();
        let mut pool = J2kScratchPool::new();
        let tiles = Codec::decode_tiles_to_device(
            &mut ctx,
            &mut pool,
            &inputs,
            format,
            BackendRequest::Auto,
        )
        .expect("Auto tile batch");
        for tile in &tiles {
            assert!(
                download(tile, &bytes, format) == cpu,
                "x{components} Auto tiles"
            );
        }
    }
}
