// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use crate::decoder::tiled::set_output_band_bytes_for_test;

struct BandBytes;

impl BandBytes {
    fn set(bytes: usize) -> Self {
        set_output_band_bytes_for_test(Some(bytes));
        Self
    }
}

impl Drop for BandBytes {
    fn drop(&mut self) {
        set_output_band_bytes_for_test(None);
    }
}

fn downloaded(surface: &Surface) -> Vec<u8> {
    let (width, height) = surface.dimensions();
    let row_bytes = width as usize * surface.pixel_format().bytes_per_pixel();
    let stride = row_bytes + 3;
    let mut padded = vec![0xA5; stride * height as usize];
    surface
        .download_into(&mut padded, stride)
        .expect("download a banded surface");
    padded
        .chunks(stride)
        .flat_map(|row| &row[..row_bytes])
        .copied()
        .collect()
}

/// Band boundaries fall inside tile rows so groups are written across two
/// bands.
#[test]
fn tiled_full_decode_splits_an_output_over_one_allocation_into_row_bands() {
    if !should_run_metal_runtime()
        || !j2k_test_support::run_under_metal_api_validation(
            module_path!(),
            "tiled_full_decode_splits_an_output_over_one_allocation_into_row_bands",
        )
    {
        return;
    }
    for ht in [false, true] {
        for (components, fmt) in [(1, PixelFormat::Gray8), (3, PixelFormat::Rgb16)] {
            let label = format!("ht={ht} {fmt:?}");
            let bytes = tiled_fixture(components, ht);
            let expected = cpu_pixels(&bytes, fmt);
            let whole = budgeted_decode(&bytes, fmt);
            let _budget = GroupBudget::set(whole.planned_bytes / 3);
            let _bands = BandBytes::set(DIMENSIONS.0 as usize * fmt.bytes_per_pixel() * 50);
            let surface = J2kDecoder::new(&bytes)
                .expect("Metal decoder")
                .decode_request_to_device(MetalDecodeRequest::full(fmt, BackendRequest::Metal))
                .expect("banded tiled decode");
            assert_eq!(surface.backend_kind(), BackendKind::Metal, "{label}");
            assert_eq!(
                surface.residency(),
                SurfaceResidency::MetalResidentDecode,
                "{label}"
            );
            assert!(
                surface.resident_metal_image().is_none(),
                "{label}: a banded surface has no single resident image"
            );
            assert!(surface.memory_range().is_none(), "{label}");
            assert_eq!(downloaded(&surface), expected, "{label}: download_into");
            assert_eq!(
                surface.as_bytes().expect("banded bytes").as_ref(),
                expected,
                "{label}: as_bytes"
            );
        }
    }
}

/// The RGB8 output just exceeds the 512 MiB limit for one allocation.
#[test]
#[ignore = "encodes and decodes a 512 MiB image; run with --ignored"]
fn tiled_full_decode_of_an_output_over_512_mib_matches_the_cpu() {
    if !should_run_metal_runtime() {
        return;
    }
    let (width, height) = (16384, 10923);
    let pixels = j2k_test_support::gradient_u8(width, height, 3);
    let bytes = j2k_native::encode(
        &pixels,
        width,
        height,
        3,
        8,
        false,
        &j2k_native::EncodeOptions {
            reversible: true,
            num_decomposition_levels: 2,
            tile_size: Some((2048, 2048)),
            ..j2k_native::EncodeOptions::default()
        },
    )
    .expect("encode a 512 MiB tiled image");
    drop(pixels);
    let stride = width as usize * 3;
    assert!(stride * height as usize > j2k_core::DEFAULT_MAX_HOST_ALLOCATION_BYTES);
    let mut expected = vec![0; stride * height as usize];
    j2k::J2kDecoder::new(&bytes)
        .expect("CPU decoder")
        .decode_into(&mut expected, stride, PixelFormat::Rgb8)
        .expect("CPU decode");
    let surface = J2kDecoder::new(&bytes)
        .expect("Metal decoder")
        .decode_request_to_device(MetalDecodeRequest::full(
            PixelFormat::Rgb8,
            BackendRequest::Metal,
        ))
        .expect("Metal decode of an output over 512 MiB");
    assert!(surface.resident_metal_image().is_none());
    let mut decoded = vec![0; expected.len()];
    surface
        .download_into(&mut decoded, stride)
        .expect("download the banded surface");
    assert!(decoded == expected, "Metal matches the CPU");
    assert!(matches!(
        surface.as_bytes(),
        Err(Error::Buffer(
            j2k_core::BufferError::AllocationTooLarge { .. }
        ))
    ));
}

/// The native hooks hold every component on the host, so decoding this whole
/// image through them would exceed the 512 MiB limit.
#[test]
#[ignore = "encodes and decodes a 538 MB image; run with --ignored"]
fn tiled_decode_over_the_native_limit_takes_the_hooks_for_a_rejected_group_alone() {
    if !should_run_metal_runtime() {
        return;
    }
    let (width, height) = (9472u32, 9472u32);
    let pixels = (0..height)
        .flat_map(|y| (0..width).flat_map(move |x| (0..3u32).map(move |c| (x, y, c))))
        .flat_map(|(x, y, c)| {
            let value = u16::try_from((x * 3 + y * 2 + c * 700) % 4096).unwrap_or(0);
            value.to_le_bytes()
        })
        .collect::<Vec<u8>>();
    let bytes = j2k_native::encode(
        &pixels,
        width,
        height,
        3,
        12,
        false,
        &j2k_native::EncodeOptions {
            reversible: true,
            num_decomposition_levels: 3,
            tile_size: Some((1024, 1024)),
            ..j2k_native::EncodeOptions::default()
        },
    )
    .expect("encode a tiled image over the native limit");
    drop(pixels);
    let fmt = PixelFormat::Rgb16;
    let stride = width as usize * fmt.bytes_per_pixel();
    let mut expected = vec![0; stride * height as usize];
    j2k::J2kDecoder::new(&bytes)
        .expect("CPU decoder")
        .decode_into(&mut expected, stride, fmt)
        .expect("CPU decode");
    let _rejected = RejectedGroup::set(1);
    reset_tile_groups_for_test();
    let surface = J2kDecoder::new(&bytes)
        .expect("Metal decoder")
        .decode_request_to_device(MetalDecodeRequest::full(fmt, BackendRequest::Metal))
        .expect("Metal decode with a rejected tile group");
    assert_eq!(hook_tile_groups_for_test(), 1);
    let mut decoded = vec![0; expected.len()];
    surface
        .download_into(&mut decoded, stride)
        .expect("download the decode");
    assert!(decoded == expected, "Metal matches the CPU");
}
