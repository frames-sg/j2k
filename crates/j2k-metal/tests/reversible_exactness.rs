// SPDX-License-Identifier: MIT OR Apache-2.0

//! Reversible streams whose header doesn't prove the `f32` 5/3 and colour
//! transforms exact: the CPU decoder takes them with integers, or checks its
//! decoded coefficients and switches to integers where they need it. Every
//! explicit Metal route rejects them, so none reconstructs them in `f32`,
//! where they may differ from the CPU, nor on the CPU, and automatic
//! selection returns the CPU's bytes.

#![cfg(target_os = "macos")]

use std::sync::Arc;

use j2k::{J2kDecoder as CpuDecoder, J2kScratchPool};
use j2k_core::{BackendRequest, CodecError, Downscale, PixelFormat, Rect};
use j2k_metal::{Error, J2kDecoder, MetalDecodeRequest, MetalTileBatch, Surface};
use j2k_test_support::reversible_cases::{cases, four_component_streams, Case};
use j2k_test_support::{
    lifting_mismatch_codestream, metal_runtime_gate, with_component_precision,
    LIFTING_MISMATCH_EXACT, LIFTING_MISMATCH_FULL_SAMPLE,
};

const REJECTION: &str = "J2K Metal decode: reversible transform values may exceed 2^24; the device transforms are not exact for this stream";

const REGION: Rect = Rect {
    x: 4,
    y: 4,
    w: 24,
    h: 20,
};

fn bytes_per_pixel(format: PixelFormat) -> usize {
    format.bytes_per_pixel()
}

fn cpu_pixels(bytes: &[u8], format: PixelFormat, roi: Rect, scale: Downscale) -> Vec<u8> {
    let out = roi.scaled_covering(scale);
    let stride = out.w as usize * bytes_per_pixel(format);
    let mut pixels = vec![0u8; stride * out.h as usize];
    CpuDecoder::new(bytes)
        .expect("CPU decoder")
        .decode_region_scaled_into(
            &mut J2kScratchPool::default(),
            &mut pixels,
            stride,
            format,
            roi,
            scale,
        )
        .expect("CPU decode");
    pixels
}

fn download(surface: &Surface, roi: Rect, scale: Downscale, format: PixelFormat) -> Vec<u8> {
    let out = roi.scaled_covering(scale);
    let stride = out.w as usize * bytes_per_pixel(format);
    let mut pixels = vec![0u8; stride * out.h as usize];
    surface
        .download_into(&mut pixels, stride)
        .expect("download surface");
    pixels
}

fn whole(bytes: &[u8]) -> Rect {
    let (w, h) = CpuDecoder::new(bytes).expect("decoder").info().dimensions;
    Rect { x: 0, y: 0, w, h }
}

/// What a route that must reject returned, or `None` for the rejection.
fn unexpected<T>(result: Result<T, Error>) -> Option<String> {
    match result {
        Err(Error::UnsupportedMetalRequest { reason }) if reason == REJECTION => None,
        Err(error) => Some(format!("{error:?}")),
        Ok(_) => Some("decoded".to_string()),
    }
}

/// Every explicit Metal route of `case` in `format`, with what each did
/// other than reject it.
fn explicit_route_failures(case: &Case, format: PixelFormat) -> Vec<String> {
    let bytes = &case.bytes[..];
    let whole = whole(bytes);
    let session = j2k_metal::MetalBackendSession::system_default().expect("Metal session");
    let mut failures = Vec::new();
    let mut check = |route: &str, outcome: Option<String>| {
        if let Some(outcome) = outcome {
            failures.push(format!("{} {format:?} {route}: {outcome}", case.label));
        }
    };
    let requests = [
        (
            "full",
            MetalDecodeRequest::full(format, BackendRequest::Metal),
        ),
        (
            "region",
            MetalDecodeRequest::region(format, REGION, BackendRequest::Metal),
        ),
        (
            "half",
            MetalDecodeRequest::scaled(format, Downscale::Half, BackendRequest::Metal),
        ),
        (
            "region half",
            MetalDecodeRequest::region_scaled(
                format,
                REGION,
                Downscale::Half,
                BackendRequest::Metal,
            ),
        ),
    ];
    for (name, request) in requests {
        check(
            name,
            unexpected(
                J2kDecoder::new(bytes)
                    .expect("decoder")
                    .decode_request_to_device(request),
            ),
        );
        check(
            &format!("{name} with session"),
            unexpected(
                J2kDecoder::new(bytes)
                    .expect("decoder")
                    .decode_request_to_device_with_session(request, &session),
            ),
        );
        // One request, two identical ones (the repeated route) and two
        // different ones (the distinct route) of a tile batch.
        for inputs in [
            vec![bytes.to_vec()],
            vec![bytes.to_vec(); 2],
            vec![bytes.to_vec(), case.ordinary.clone()],
        ] {
            let count = inputs.len();
            let mut batch = MetalTileBatch::new();
            for input in inputs {
                batch
                    .push_shared_tile_request(Arc::from(input), request)
                    .expect("queue tile batch");
            }
            check(
                &format!("{name} tile batch of {count}"),
                unexpected(batch.decode_all()),
            );
        }
    }
    if format.channels() == 1 {
        check(
            "repeated grayscale direct",
            unexpected(
                J2kDecoder::new(bytes)
                    .expect("decoder")
                    .decode_repeated_grayscale_direct_to_device(format, 2),
            ),
        );
    } else {
        check(
            "repeated color direct",
            unexpected(
                J2kDecoder::new(bytes)
                    .expect("decoder")
                    .decode_repeated_color_direct_to_device(format, 2),
            ),
        );
    }
    // The formats a destination takes for this depth.
    if match format {
        PixelFormat::Gray8 | PixelFormat::Gray16 => true,
        PixelFormat::Rgb8 => case.bits == 8,
        PixelFormat::Rgb16 => case.bits > 8,
        _ => false,
    } {
        check(
            "into Metal buffer",
            unexpected(decode_into_buffer(bytes, format, whole, &session)),
        );
    }
    failures
}

fn decode_into_buffer(
    bytes: &[u8],
    format: PixelFormat,
    whole: Rect,
    session: &j2k_metal::MetalBackendSession,
) -> Result<(), Error> {
    let pitch = whole.w as usize * bytes_per_pixel(format);
    let len = pitch * whole.h as usize;
    let buffer = j2k_metal_support::checked_shared_buffer_for_len::<u8>(session.device(), len)
        .expect("destination buffer");
    let layout =
        j2k_metal::MetalImageLayout::new(0, (whole.w, whole.h), pitch, format).expect("layout");
    // SAFETY: the decode is synchronous and nothing else reads or writes the
    // buffer while it runs.
    let destination =
        unsafe { j2k_metal::MetalImageDestination::from_exclusive_buffer(buffer, layout) }
            .expect("destination");
    J2kDecoder::new(bytes)
        .expect("decoder")
        .decode_into_metal_with_session(&destination, session)
}

/// The prepared-batch decoder for each request kind.
fn prepared_batch_failures(case: &Case) -> Vec<String> {
    use j2k::{prepare_batch, BatchDecodeOptions, DecodeRequest, EncodedImage};
    let source: Arc<[u8]> = Arc::from(case.bytes.as_slice());
    let options = BatchDecodeOptions::default();
    let mut decoder =
        j2k_metal::MetalBatchDecoder::system_default_with_options(options).expect("Metal batch");
    let mut failures = Vec::new();
    for request in [
        DecodeRequest::Full,
        DecodeRequest::Region { roi: REGION },
        DecodeRequest::Reduced {
            scale: Downscale::Half,
        },
    ] {
        let prepared = prepare_batch(vec![EncodedImage::new(source.clone(), request)], options)
            .expect("prepare batch");
        assert!(prepared.errors().is_empty(), "{:?}", prepared.errors());
        let outcome = match decoder.decode_prepared(&prepared) {
            Err(error) => unexpected::<()>(Err(error)),
            Ok(output) => match output.group_errors() {
                [only] => unexpected::<()>(Err(only.source().clone())),
                [] => Some("decoded".to_string()),
                errors => Some(format!("{errors:?}")),
            },
        };
        if let Some(outcome) = outcome {
            failures.push(format!("{} batch {request:?}: {outcome}", case.label));
        }
    }
    failures
}

#[test]
fn explicit_metal_routes_reject_streams_whose_transforms_are_not_proven_exact() {
    if !metal_runtime_gate(module_path!()) {
        return;
    }
    let mut failures = Vec::new();
    let mut routes = 0;
    for case in cases() {
        for &format in case.formats {
            let found = explicit_route_failures(&case, format);
            routes += 1;
            failures.extend(found);
        }
        failures.extend(prepared_batch_failures(&case));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(routes > 30, "{routes}");
}

/// The constructed stream: before the gate, every Metal route above
/// returned 32772 where the CPU returns 32771. A wide error must not hide
/// that the error is this one.
#[test]
fn metal_rejects_the_lifting_mismatch_construction_the_cpu_decodes_exactly() {
    if !metal_runtime_gate(module_path!()) {
        return;
    }
    for high_throughput in [false, true] {
        let bytes = lifting_mismatch_codestream(high_throughput, 32, 1);
        let cpu = cpu_pixels(&bytes, PixelFormat::Gray16, whole(&bytes), Downscale::None);
        let (x, y) = LIFTING_MISMATCH_FULL_SAMPLE;
        let at = 2 * (y as usize * 32 + x as usize);
        assert_eq!(
            u16::from_ne_bytes([cpu[at], cpu[at + 1]]),
            LIFTING_MISMATCH_EXACT
        );
        let Err(error) = J2kDecoder::new(&bytes)
            .expect("decoder")
            .decode_request_to_device(MetalDecodeRequest::full(
                PixelFormat::Gray16,
                BackendRequest::Metal,
            ))
        else {
            panic!("explicit Metal decoded the stream");
        };
        assert!(error.is_unsupported(), "{error:?}");
        assert!(error.to_string().contains(REJECTION), "{error}");
    }
}

/// Images no plan builder takes, such as RGB with alpha, go to the native
/// decoder with Metal hooks, which bypasses the hooks for tiles it decodes
/// with integers. Such images are rejected whole, as a region and reduced:
/// the plan builders refuse them before that route, whose own entries
/// `engine::tests::hook_exactness` checks directly.
#[test]
fn the_metal_hook_route_rejects_streams_whose_transforms_are_not_proven_exact() {
    if !metal_runtime_gate(module_path!()) {
        return;
    }
    let mut failures = Vec::new();
    for high_throughput in [false, true] {
        let (source, raised) = four_component_streams(high_throughput);
        let bytes = rgba_jp2(&raised, high_throughput);
        for format in [PixelFormat::Rgb8, PixelFormat::Rgba8, PixelFormat::Rgb16] {
            for (name, request) in [
                (
                    "full",
                    MetalDecodeRequest::full(format, BackendRequest::Metal),
                ),
                (
                    "region",
                    MetalDecodeRequest::region(format, REGION, BackendRequest::Metal),
                ),
                (
                    "half",
                    MetalDecodeRequest::scaled(format, Downscale::Half, BackendRequest::Metal),
                ),
                (
                    "region half",
                    MetalDecodeRequest::region_scaled(
                        format,
                        REGION,
                        Downscale::Half,
                        BackendRequest::Metal,
                    ),
                ),
            ] {
                let result = J2kDecoder::new(&bytes)
                    .expect("decoder")
                    .decode_request_to_device(request);
                if let Some(outcome) = unexpected(result) {
                    failures.push(format!("HT={high_throughput} {format:?} {name}: {outcome}"));
                }
            }
        }
        // The same image with a header that proves its transforms decodes on
        // that route to the CPU's bytes.
        let bytes = rgba_jp2(&source, high_throughput);
        let whole = whole(&bytes);
        let surface = J2kDecoder::new(&bytes)
            .expect("decoder")
            .decode_request_to_device(MetalDecodeRequest::full(
                PixelFormat::Rgba8,
                BackendRequest::Metal,
            ))
            .expect("Metal decode of a proven stream");
        assert!(
            download(&surface, whole, Downscale::None, PixelFormat::Rgba8)
                == cpu_pixels(&bytes, PixelFormat::Rgba8, whole, Downscale::None),
            "HT={high_throughput}"
        );
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Exact operations on prepared images: `j2k` prepares no offset plan for a
/// stream whose transforms the header doesn't prove, and the Metal batch
/// decoder rejects the operation as such rather than for the missing plan.
#[test]
fn exact_metal_operations_reject_streams_whose_transforms_are_not_proven_exact() {
    use j2k::PreparedImageOperation;
    use j2k::{prepare_batch, BatchDecodeOptions, DecodeRequest, EncodedImage};
    if !metal_runtime_gate(module_path!()) {
        return;
    }
    let options = BatchDecodeOptions::default();
    let mut decoder =
        j2k_metal::MetalBatchDecoder::system_default_with_options(options).expect("Metal batch");
    let mut failures = Vec::new();
    for case in cases() {
        let source: Arc<[u8]> = Arc::from(case.bytes.as_slice());
        let prepared = prepare_batch(
            vec![EncodedImage::new(source, DecodeRequest::Full)],
            options,
        )
        .expect("prepare batch");
        assert!(prepared.errors().is_empty(), "{:?}", prepared.errors());
        let image = &prepared.groups()[0].images()[0];
        for (name, roi, levels) in [
            ("full", whole(&case.bytes), 0),
            ("region", REGION, 0),
            ("reduced", whole(&case.bytes), 1),
        ] {
            let operations = [PreparedImageOperation::new(image, roi, levels)];
            let outcome = match decoder.decode_operations(&operations) {
                Err(error) => unexpected::<()>(Err(error)),
                Ok(output) => match (output.errors(), output.group_errors()) {
                    ([], [only]) => unexpected::<()>(Err(only.source().clone())),
                    ([], []) => Some("decoded".to_string()),
                    (errors, group_errors) => Some(format!("{errors:?} {group_errors:?}")),
                },
            };
            if let Some(outcome) = outcome {
                failures.push(format!("{} operation {name}: {outcome}", case.label));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `codestream`, four components, wrapped as a JP2 or JPH file whose last
/// channel is opacity.
fn rgba_jp2(codestream: &[u8], high_throughput: bool) -> Vec<u8> {
    let definitions = core::array::from_fn::<_, 4, _>(|channel| j2k::J2kChannelDefinition {
        channel_index: u16::try_from(channel).expect("channel"),
        channel_type: if channel == 3 {
            j2k::J2kChannelType::Opacity
        } else {
            j2k::J2kChannelType::Color
        },
        association: if channel == 3 {
            j2k::J2kChannelAssociation::WholeImage
        } else {
            j2k::J2kChannelAssociation::Color {
                index: u16::try_from(channel + 1).expect("channel"),
            }
        },
    });
    j2k::wrap_j2k_codestream(
        codestream,
        if high_throughput {
            j2k::J2kFileWrapOptions::jph()
        } else {
            j2k::J2kFileWrapOptions::jp2()
        }
        .with_color(j2k::J2kFileColorSpec::Enumerated(
            j2k_core::Colorspace::SRgb,
        ))
        .with_metadata(j2k::J2kFileBoxMetadata {
            palette: None,
            component_mappings: &[],
            channel_definitions: &definitions,
        }),
    )
    .expect("wrap RGBA")
}

/// Automatic selection takes Metal for large grey HTJ2K and RGB images; for
/// these, whose transforms the header doesn't prove, it returns the CPU's
/// bytes. 8-bit, so that the sample the `f32` transforms get wrong, 131 on
/// the CPU, shows in the output.
#[test]
fn automatic_selection_returns_the_cpu_decode_of_streams_whose_transforms_are_not_proven_exact() {
    if !metal_runtime_gate(module_path!()) {
        return;
    }
    for (components, size, format) in [(1, 2048, PixelFormat::Gray8), (3, 1024, PixelFormat::Rgb8)]
    {
        let mut bytes = lifting_mismatch_codestream(true, size, components);
        for component in 0..usize::from(components) {
            bytes = with_component_precision(&bytes, component, 8);
        }
        let whole = whole(&bytes);
        let cpu = cpu_pixels(&bytes, format, whole, Downscale::None);
        let (x, y) = LIFTING_MISMATCH_FULL_SAMPLE;
        let at = (y * size + x) as usize * usize::from(components);
        assert_eq!(cpu[at], 131, "the integer transforms' sample");
        let surface = J2kDecoder::new(&bytes)
            .expect("decoder")
            .decode_request_to_device(MetalDecodeRequest::full(format, BackendRequest::Auto))
            .expect("Auto decode");
        assert!(
            download(&surface, whole, Downscale::None, format) == cpu,
            "x{components} Auto full"
        );
        let surfaces = if components == 1 {
            J2kDecoder::new(&bytes)
                .expect("decoder")
                .decode_repeated_grayscale_auto_to_device(format, 16)
        } else {
            let mut batch = MetalTileBatch::new();
            let shared: Arc<[u8]> = Arc::from(bytes.as_slice());
            for _ in 0..16 {
                batch
                    .push_shared_tile_request(
                        shared.clone(),
                        MetalDecodeRequest::full(format, BackendRequest::Auto),
                    )
                    .expect("queue Auto request");
            }
            batch.decode_all()
        }
        .expect("Auto repeated decode");
        for surface in &surfaces {
            assert!(
                download(surface, whole, Downscale::None, format) == cpu,
                "x{components} Auto repeated"
            );
        }
    }
}
