// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;

#[test]
fn explicit_metal_region_and_scaled_grayscale_matrix_matches_host_decode() {
    if !should_run_metal_runtime() {
        return;
    }

    for (label, bytes) in [("classic", fixture_gray8()), ("HTJ2K", fixture_ht_gray8())] {
        assert_region_and_scaled_grayscale_match_host(&bytes, label);
    }
}

fn assert_region_and_scaled_grayscale_match_host(bytes: &[u8], label: &str) {
    let roi = Rect {
        x: 0,
        y: 0,
        w: 2,
        h: 2,
    };

    let mut host_region_decoder = J2kDecoder::new(bytes)
        .unwrap_or_else(|error| panic!("{label} host region decoder: {error}"));
    let mut host_region = [0u8; 4];
    host_region_decoder
        .decode_region_into(
            &mut J2kScratchPool::new(),
            &mut host_region,
            2,
            PixelFormat::Gray8,
            roi,
        )
        .unwrap_or_else(|error| panic!("{label} host region decode: {error}"));

    let mut region_decoder =
        J2kDecoder::new(bytes).unwrap_or_else(|error| panic!("{label} region decoder: {error}"));
    let region_surface = region_decoder
        .decode_region_to_device(PixelFormat::Gray8, roi, BackendRequest::Metal)
        .unwrap_or_else(|error| panic!("{label} explicit Metal region decode: {error}"));
    assert_eq!(region_surface.backend_kind(), BackendKind::Metal, "{label}");
    assert_eq!(region_surface.dimensions(), (2, 2), "{label}");
    assert_eq!(
        region_surface.as_bytes().expect("surface byte access"),
        host_region.as_slice(),
        "{label}"
    );

    let mut host_scaled_decoder = J2kDecoder::new(bytes)
        .unwrap_or_else(|error| panic!("{label} host scaled decoder: {error}"));
    let mut host_scaled = [0u8; 4];
    host_scaled_decoder
        .decode_scaled_into(
            &mut J2kScratchPool::new(),
            &mut host_scaled,
            2,
            PixelFormat::Gray8,
            Downscale::Half,
        )
        .unwrap_or_else(|error| panic!("{label} host scaled decode: {error}"));

    let mut scaled_decoder =
        J2kDecoder::new(bytes).unwrap_or_else(|error| panic!("{label} scaled decoder: {error}"));
    let scaled_surface = scaled_decoder
        .decode_scaled_to_device(PixelFormat::Gray8, Downscale::Half, BackendRequest::Metal)
        .unwrap_or_else(|error| panic!("{label} explicit Metal scaled decode: {error}"));
    assert_eq!(scaled_surface.backend_kind(), BackendKind::Metal, "{label}");
    assert_eq!(scaled_surface.dimensions(), (2, 2), "{label}");
    assert_eq!(
        scaled_surface.as_bytes().expect("surface byte access"),
        host_scaled.as_slice(),
        "{label}"
    );
}

#[test]
fn explicit_metal_scaled_rgb8_matches_host_decode() {
    if !should_run_metal_runtime() {
        return;
    }

    let bytes = fixture_rgb8_sized(8, 8);
    let scale = Downscale::Half;
    let scaled = Rect {
        x: 0,
        y: 0,
        w: 8,
        h: 8,
    }
    .scaled_covering(scale);

    let mut host_decoder = J2kDecoder::new(&bytes).expect("host scaled decoder");
    let stride = scaled.w as usize * PixelFormat::Rgb8.bytes_per_pixel();
    let mut host = vec![0u8; stride * scaled.h as usize];
    host_decoder
        .decode_scaled_into(
            &mut J2kScratchPool::new(),
            &mut host,
            stride,
            PixelFormat::Rgb8,
            scale,
        )
        .expect("host scaled RGB8 decode");

    let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
    let surface = decoder
        .decode_scaled_to_device(PixelFormat::Rgb8, scale, BackendRequest::Metal)
        .expect("explicit Metal scaled RGB8 decode");
    assert_eq!(surface.backend_kind(), BackendKind::Metal);
    assert_eq!(surface.residency(), SurfaceResidency::MetalResidentDecode);
    assert_eq!(surface.dimensions(), (scaled.w, scaled.h));
    assert_eq!(
        surface.as_bytes().expect("surface byte access"),
        host.as_slice()
    );
}

#[test]
fn explicit_metal_region_scaled_grayscale_matrix_matches_host_decode() {
    if !should_run_metal_runtime() {
        return;
    }

    for (label, bytes) in [("classic", fixture_gray8()), ("HTJ2K", fixture_ht_gray8())] {
        assert_region_scaled_grayscale_matches_host(
            &bytes,
            Rect {
                x: 1,
                y: 0,
                w: 2,
                h: 3,
            },
            Downscale::Half,
            label,
        );
    }
}

fn assert_region_scaled_grayscale_matches_host(
    bytes: &[u8],
    roi: Rect,
    scale: Downscale,
    label: &str,
) {
    let scaled = roi.scaled_covering(scale);

    let mut host_decoder =
        J2kDecoder::new(bytes).unwrap_or_else(|error| panic!("{label} host decoder: {error}"));
    let mut host = vec![0u8; scaled.w as usize * scaled.h as usize];
    host_decoder
        .decode_region_scaled_into(
            &mut J2kScratchPool::new(),
            &mut host,
            scaled.w as usize,
            PixelFormat::Gray8,
            roi,
            scale,
        )
        .unwrap_or_else(|error| panic!("{label} host region-scaled decode: {error}"));

    let mut decoder =
        J2kDecoder::new(bytes).unwrap_or_else(|error| panic!("{label} decoder: {error}"));
    let surface = decoder
        .decode_region_scaled_to_device(PixelFormat::Gray8, roi, scale, BackendRequest::Metal)
        .unwrap_or_else(|error| panic!("{label} explicit Metal region-scaled decode: {error}"));
    assert_eq!(surface.backend_kind(), BackendKind::Metal, "{label}");
    assert_eq!(surface.dimensions(), (scaled.w, scaled.h), "{label}");
    assert_eq!(
        surface.as_bytes().expect("surface byte access"),
        host.as_slice(),
        "{label}"
    );
}

#[test]
fn explicit_metal_region_scaled_grayscale_large_cropped_matches_host_decode() {
    if !should_run_metal_runtime() {
        return;
    }

    let bytes = fixture_gray8_sized(1024, 1024);
    let roi = Rect {
        x: 128,
        y: 128,
        w: 512,
        h: 512,
    };

    for scale in [Downscale::Half, Downscale::None] {
        let scaled = roi.scaled_covering(scale);
        let mut host_decoder = J2kDecoder::new(&bytes).expect("host decoder");
        let mut host = vec![0u8; scaled.w as usize * scaled.h as usize];
        host_decoder
            .decode_region_scaled_into(
                &mut J2kScratchPool::new(),
                &mut host,
                scaled.w as usize,
                PixelFormat::Gray8,
                roi,
                scale,
            )
            .expect("host region scaled decode");

        let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
        let surface = decoder
            .decode_region_scaled_to_device(PixelFormat::Gray8, roi, scale, BackendRequest::Metal)
            .expect("explicit Metal region scaled decode");
        assert_eq!(surface.backend_kind(), BackendKind::Metal);
        assert_eq!(surface.dimensions(), (scaled.w, scaled.h));
        let surface_bytes = surface.as_bytes().expect("surface byte access");
        if surface_bytes.as_ref() != host.as_slice() {
            let mismatch = surface_bytes
                .iter()
                .zip(&host)
                .position(|(actual, expected)| actual != expected)
                .expect("mismatched buffers should have a differing byte");
            panic!(
                "scale={scale:?} first mismatch at byte {mismatch}: metal={} host={}",
                surface_bytes[mismatch], host[mismatch]
            );
        }
    }
}

#[test]
fn explicit_metal_region_scaled_htj2k_falls_back_when_direct_width_is_unsupported() {
    if !should_run_metal_runtime() {
        return;
    }

    assert_region_scaled_grayscale_matches_host(
        &fixture_ht_u8_unsupported_direct_width(1),
        Rect {
            x: 48,
            y: 2,
            w: 96,
            h: 4,
        },
        Downscale::None,
        "HTJ2K unsupported direct width fallback",
    );
}

/// A 17x13 image of `components` components that all share `sampling`.
/// A single-tile image is coded losslessly on its component grid. The
/// encoder doesn't sample tiled images, so a tiled one is coded unsampled and
/// its SIZ marker then declares the sampling: the CPU and Metal decode its
/// packets on the smaller component grid alike.
fn shared_subsampling_image(
    components: u8,
    sampling: (u8, u8),
    ht: bool,
    tile_size: Option<(u32, u32)>,
) -> Vec<u8> {
    let coded = if tile_size.is_some() {
        (1, 1)
    } else {
        sampling
    };
    let grid = (
        17_u32.div_ceil(u32::from(coded.0)),
        13_u32.div_ceil(u32::from(coded.1)),
    );
    let samples: Vec<Vec<u8>> = (0..u32::from(components))
        .map(|component| {
            (0..grid.0 * grid.1)
                .map(|index| u8::try_from((index * 37 + component * 50) % 251).expect("fits u8"))
                .collect()
        })
        .collect();
    let planes: Vec<_> = samples
        .iter()
        .map(|data| j2k_native::EncodeTypedComponentPlane {
            data,
            x_rsiz: coded.0,
            y_rsiz: coded.1,
            bit_depth: 8,
            signed: false,
        })
        .collect();
    let options = EncodeOptions {
        num_decomposition_levels: 2,
        use_ht_block_coding: ht,
        use_mct: false,
        tile_size,
        ..EncodeOptions::default()
    };
    let mut bytes = if tile_size.is_some() {
        let pixels: Vec<u8> = (0..samples[0].len())
            .flat_map(|index| samples.iter().map(move |plane| plane[index]))
            .collect();
        let encoder = if ht { encode_htj2k } else { encode };
        encoder(&pixels, 17, 13, u16::from(components), 8, false, &options)
    } else {
        j2k_native::encode_typed_component_planes_53(&planes, 17, 13, &options)
    }
    .expect("encode shared-subsampling image");
    if tile_size.is_some() {
        let siz = bytes
            .windows(2)
            .position(|window| window == [0xFF, 0x51])
            .expect("SIZ marker");
        for component in 0..usize::from(components) {
            // Each component's Ssiz, XRsiz and YRsiz follow the 40 bytes of
            // the marker, Lsiz, Rsiz, the grid sizes and Csiz (T.800 A.5.1).
            bytes[siz + 41 + 3 * component] = sampling.0;
            bytes[siz + 42 + 3 * component] = sampling.1;
        }
    }
    bytes
}

/// The CPU decode of `bytes` in `fmt` at `scale` as tightly packed rows,
/// and their dimensions.
fn cpu_rows(
    bytes: &[u8],
    fmt: PixelFormat,
    scale: Downscale,
) -> Result<(Vec<u8>, (u32, u32)), j2k::J2kError> {
    let mut cpu = j2k::J2kDecoder::new(bytes).expect("CPU decoder");
    let (width, height) = cpu.info().dimensions;
    let stride = width as usize * fmt.bytes_per_pixel();
    let mut out = vec![0_u8; stride * height as usize];
    let written = cpu
        .decode_scaled_into(
            &mut j2k::J2kScratchPool::new(),
            &mut out,
            stride,
            fmt,
            scale,
        )?
        .decoded;
    let row = written.w as usize * fmt.bytes_per_pixel();
    let rows = (0..written.h as usize)
        .flat_map(|y| out[y * stride..][..row].to_vec())
        .collect();
    Ok((rows, (written.w, written.h)))
}

/// The full (`Downscale::None`) or scaled decode of `bytes` in `fmt` on
/// every surface route: Metal and CPU requests, host and CPU-staged
/// surfaces, and tile batches of each backend.
fn shared_subsampling_surfaces(
    bytes: &[u8],
    fmt: PixelFormat,
    scale: Downscale,
    session: &MetalBackendSession,
) -> Vec<(String, Result<Surface, Error>)> {
    let request = |backend| {
        if scale == Downscale::None {
            MetalDecodeRequest::full(fmt, backend)
        } else {
            MetalDecodeRequest::scaled(fmt, scale, backend)
        }
    };
    let decoder = || J2kDecoder::new(bytes).expect("decoder");
    let mut surfaces = Vec::new();
    for backend in [BackendRequest::Metal, BackendRequest::Cpu] {
        surfaces.push((
            format!("{backend:?}"),
            decoder().decode_request_to_device_with_session(request(backend), session),
        ));
        let shared: Arc<[u8]> = Arc::from(bytes);
        let mut batch = MetalTileBatch::with_capacity(2);
        for _ in 0..2 {
            batch
                .push_shared_tile_request(Arc::clone(&shared), request(backend))
                .expect("queue tile batch request");
        }
        let label = format!("{backend:?} tile batch");
        match batch.decode_all() {
            Ok(batch) => surfaces.extend(batch.into_iter().map(|item| (label.clone(), Ok(item)))),
            Err(error) => surfaces.push((label, Err(error))),
        }
    }
    surfaces.push((
        "host surface".to_string(),
        decoder().decode_request_to_host_surface(request(BackendRequest::Cpu)),
    ));
    surfaces.push((
        "CPU-staged surface".to_string(),
        decoder().decode_request_to_cpu_staged_metal_surface_with_session(
            request(BackendRequest::Cpu),
            session,
        ),
    ));
    surfaces
}

/// Components that all share one sampling other than `(1, 1)` decode to
/// their smaller component grid. Metal must return the CPU's grid and
/// samples for full, scaled and region requests, on the device and on host
/// surfaces, and reject what the CPU rejects. A scaled Metal request once
/// failed with an invalid-dimensions error, host surfaces had the image
/// area's size around the grid, and region requests were unsupported.
#[test]
fn explicit_metal_decodes_shared_subsampling_on_the_cpu_component_grid() {
    if !should_run_metal_runtime() {
        return;
    }

    let session = MetalBackendSession::system_default().expect("Metal session");
    for (components, sampling, ht, tile_size) in [
        (1, (1, 2), false, None),
        (1, (2, 1), true, None),
        (1, (2, 2), false, None),
        (3, (2, 2), false, None),
        (3, (1, 2), true, None),
        (1, (1, 2), false, Some((8, 8))),
        (3, (2, 1), true, Some((8, 8))),
    ] {
        let bytes = shared_subsampling_image(components, sampling, ht, tile_size);
        let fmt = if components == 1 {
            PixelFormat::Gray8
        } else {
            PixelFormat::Rgb8
        };
        let name = format!("{components}x{sampling:?} ht={ht} tiles={tile_size:?}");
        for scale in [Downscale::None, Downscale::Half] {
            let surfaces = shared_subsampling_surfaces(&bytes, fmt, scale, &session);
            // The tiled fixtures' tiles have too few samples for a
            // reduction on their component grid; every route rejects it.
            let (expected, dimensions) = match cpu_rows(&bytes, fmt, scale) {
                Ok(expected) => expected,
                Err(error) => {
                    assert!(tile_size.is_some(), "{name} {scale:?}: {error}");
                    for (route, surface) in surfaces {
                        assert!(surface.is_err(), "{name} {scale:?} {route}: CPU: {error}");
                    }
                    continue;
                }
            };
            for (route, surface) in surfaces {
                let label = format!("{name} {scale:?} {route}");
                let surface = surface.unwrap_or_else(|error| panic!("{label}: {error}"));
                assert_eq!(surface.dimensions(), dimensions, "{label}");
                assert_eq!(
                    surface.as_bytes().expect("surface bytes").as_ref(),
                    expected.as_slice(),
                    "{label}"
                );
            }
        }
        assert_shared_subsampling_regions_match_the_cpu(&bytes, fmt, &name, &session);
    }
}

/// The CPU decode of `roi` of `bytes` in `fmt` at `scale` as tightly
/// packed rows, and their dimensions.
fn cpu_region_rows(
    bytes: &[u8],
    fmt: PixelFormat,
    roi: Rect,
    scale: Downscale,
) -> Result<(Vec<u8>, (u32, u32)), j2k::J2kError> {
    let mut cpu = j2k::J2kDecoder::new(bytes).expect("CPU decoder");
    let levels = u8::try_from(scale.denominator().trailing_zeros()).expect("levels");
    let covered = cpu
        .reference_grid()
        .reduced_region(roi, levels)
        .expect("valid region");
    let stride = covered.w as usize * fmt.bytes_per_pixel();
    let mut out = vec![0_u8; stride * covered.h as usize];
    let decoded = cpu
        .decode_region_scaled_into(
            &mut j2k::J2kScratchPool::new(),
            &mut out,
            stride,
            fmt,
            roi,
            scale,
        )?
        .decoded;
    assert_eq!(decoded, covered, "CPU region of {roi:?} at {scale:?}");
    Ok((out, (decoded.w, decoded.h)))
}

/// Region requests of a shared-sampling image decode the component samples
/// each region holds: every Metal and CPU route returns the CPU's
/// rectangle and samples, or fails where the CPU fails, as for a column
/// between two sampled columns.
fn assert_shared_subsampling_regions_match_the_cpu(
    bytes: &[u8],
    fmt: PixelFormat,
    name: &str,
    session: &MetalBackendSession,
) {
    let rect = |x, y, w, h| Rect { x, y, w, h };
    for (roi, scale) in [
        (rect(2, 2, 9, 7), Downscale::None),
        (rect(3, 1, 11, 10), Downscale::None),
        (rect(1, 1, 1, 1), Downscale::None),
        (rect(2, 2, 9, 7), Downscale::Half),
        (Rect::full((17, 13)), Downscale::Half),
    ] {
        let cpu = cpu_region_rows(bytes, fmt, roi, scale);
        let request = |backend| {
            if scale == Downscale::None {
                MetalDecodeRequest::region(fmt, roi, backend)
            } else {
                MetalDecodeRequest::region_scaled(fmt, roi, scale, backend)
            }
        };
        let decoder = || J2kDecoder::new(bytes).expect("decoder");
        let mut surfaces = Vec::new();
        for backend in [BackendRequest::Metal, BackendRequest::Cpu] {
            surfaces.push((
                format!("{backend:?}"),
                decoder().decode_request_to_device_with_session(request(backend), session),
            ));
            let shared: Arc<[u8]> = Arc::from(bytes);
            let mut batch = MetalTileBatch::with_capacity(2);
            for _ in 0..2 {
                batch
                    .push_shared_tile_request(Arc::clone(&shared), request(backend))
                    .expect("queue tile batch request");
            }
            let label = format!("{backend:?} tile batch");
            match batch.decode_all() {
                Ok(batch) => {
                    surfaces.extend(batch.into_iter().map(|item| (label.clone(), Ok(item))));
                }
                Err(error) => surfaces.push((label, Err(error))),
            }
        }
        surfaces.push((
            "host surface".to_string(),
            decoder().decode_request_to_host_surface(request(BackendRequest::Cpu)),
        ));
        for (route, surface) in surfaces {
            let label = format!("{name} {roi:?} {scale:?} {route}");
            match (&cpu, surface) {
                (Ok((expected, dimensions)), Ok(surface)) => {
                    assert_eq!(surface.dimensions(), *dimensions, "{label}");
                    if route.starts_with("Metal") {
                        assert_eq!(
                            surface.residency(),
                            SurfaceResidency::MetalResidentDecode,
                            "{label}"
                        );
                    }
                    assert_eq!(
                        surface.as_bytes().expect("surface bytes").as_ref(),
                        expected.as_slice(),
                        "{label}"
                    );
                }
                (Ok(_), Err(error)) => panic!("{label}: CPU decodes, Metal failed: {error}"),
                (Err(error), Ok(_)) => panic!("{label}: CPU rejects ({error}), Metal decoded"),
                (Err(cpu), Err(error)) => {
                    if matches!(cpu, j2k::J2kError::Unsupported(_)) {
                        assert!(error.is_unsupported(), "{label}: {error}");
                    }
                }
            }
        }
    }
}
