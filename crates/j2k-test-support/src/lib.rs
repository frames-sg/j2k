// SPDX-License-Identifier: MIT OR Apache-2.0

#![forbid(unsafe_code)]

use std::{
    fs,
    io::{self, ErrorKind},
    path::Path,
};

mod adobe_app14;
mod auto_routing;
pub mod coefficient_fixtures;
mod corpus;
mod cuda;
mod dicom_matrix;
mod dwt53;
mod fixtures;
pub mod forward_dwt;
mod gpu_gate;
#[cfg(feature = "j2k-native-fixtures")]
pub mod ht_parity;
#[cfg(feature = "j2k-reference")]
pub mod j2k_reference;
mod jpeg_encode_matrix;
#[cfg(feature = "jpeg-reference")]
pub mod jpeg_encode_reference;
mod jpeg_entropy_stage;
mod jpeg_fixtures;
mod jpeg_scan_tails;
mod lossless_matrix;
pub mod malformed;
mod manifest;
mod metal;
mod packet_edits;
mod pixels;
#[cfg(feature = "j2k-native-fixtures")]
pub mod reversible_cases;
mod reversible_streams;
#[cfg(feature = "j2k-reference")]
pub mod rgba;
mod scaled_matrix;

#[cfg(feature = "j2k-native-fixtures")]
pub use j2k_native;

pub use adobe_app14::{with_adobe_transform, RESERVED_ADOBE_TRANSFORMS};
pub use auto_routing::{
    append_auto_routing_output, auto_routing_cold_variant, auto_routing_operation_label,
    auto_routing_route_cell, auto_routing_sha256, load_auto_routing_manifest,
    load_auto_routing_pnm, load_auto_routing_siblings, validate_auto_routing_decode_identity,
    write_auto_routing_evidence, AutoRoutingBackend, AutoRoutingCell, AutoRoutingCodec,
    AutoRoutingContainer, AutoRoutingEvidence, AutoRoutingExecution, AutoRoutingManifest,
    AutoRoutingManifestCase, AutoRoutingOperation, AutoRoutingPixelFormat, AutoRoutingPlatform,
    AutoRoutingPnm, AutoRoutingRoute, AutoRoutingSiblings, AutoRoutingWorkload,
    AutoRoutingWorkloadKind, AutoRoutingWorkloadSet,
};
pub use corpus::{collect_jpeg_paths, is_jpeg_path, paths_from_env};
pub use cuda::{
    cuda_device_unavailable_is_skip, cuda_jpeg_hardware_decode_gate,
    cuda_jpeg_hardware_decode_required, cuda_oxide_ptx_missing_is_skip,
    cuda_runtime_and_strict_oxide_gate, cuda_runtime_gate, cuda_runtime_required,
    cuda_strict_oxide_gate, cuda_strict_oxide_required,
};
pub use dicom_matrix::{dicom_matrix_cases, DicomMatrixCase};
pub use dwt53::{
    dwt53_bands, dwt53_interleave, dwt53_samples_f32, inverse_dwt53, Dwt53Window,
    DWT53_LONE_SAMPLE_WINDOWS,
};
pub use fixtures::{
    baseline_grayscale_jpeg, minimal_baseline_jpeg, minimal_baseline_jpeg_with_restart_interval,
    minimal_grayscale_jpeg_with_dimensions, minimal_j2k_codestream, minimal_jp2,
    openhtj2k_refinement_fixture, openhtj2k_refinement_odd_fixture,
    openhtj2k_refinement_odd_pixels, openhtj2k_refinement_pixels, openhtj2k_sigprop_fixture,
    openhtj2k_sigprop_overlap_fixture, openhtj2k_sigprop_overlap_pixels,
    openhtj2k_sigprop_pixels_le, openjph_batch_fixtures, restart_coded_grayscale_jpeg,
    rewrite_j2k_component_sampling, wrap_jp2_codestream, wrap_jp2_rgba_codestream,
    OpenJphBatchFixture, JPEG_BASELINE_420_16X16, JPEG_BASELINE_420_16X16_RGB,
    JPEG_BASELINE_420_RESTART_32X16, JPEG_BASELINE_420_RESTART_32X16_RGB, JPEG_BASELINE_422_16X8,
    JPEG_BASELINE_422_16X8_RGB, JPEG_BASELINE_444_8X8, JPEG_BASELINE_444_8X8_RGB,
    JPEG_BASELINE_444_RESTART_67X45, JPEG_BASELINE_444_RESTART_67X45_EIGHTH_RGB,
    JPEG_BASELINE_444_RESTART_67X45_HALF_RGB, JPEG_BASELINE_444_RESTART_67X45_QUARTER_RGB,
    JPEG_GRAYSCALE_8X8, JPEG_GRAYSCALE_8X8_GRAY, NONZERO_ORIGIN_GRAY8_53X2,
    NONZERO_ORIGIN_GRAY8_53X2_TILE0, OPENJPEG_CPRL_97X61, OPENJPEG_CPRL_97X61_TILES_PLT,
    OPENJPEG_IRREVERSIBLE_RGB8_8X8, OPENJPEG_ORIGIN_23X17_AT_3_5, OPENJPEG_PCRL_97X61,
    OPENJPEG_PCRL_97X61_TILES_PLT, OPENJPEG_PROGRESSION_SOURCE_97X61_RGB,
    OPENJPH_ORIGIN_23X17_AT_3_5, ORIGIN_REDUCED_RGB, ORIGIN_SOURCE_23X17_RGB,
    REVERSIBLE_EARLY_STOP_LOSSLESS, REVERSIBLE_EARLY_STOP_LOSSLESS_U16LE,
    REVERSIBLE_EARLY_STOP_RATE_LIMITED, REVERSIBLE_EARLY_STOP_RATE_LIMITED_RGB8,
    REVERSIBLE_EARLY_STOP_RATE_LIMITED_RGB8_PIXELS, REVERSIBLE_EARLY_STOP_RATE_LIMITED_U16LE,
    REVERSIBLE_EARLY_STOP_ROI, REVERSIBLE_EARLY_STOP_ROI_GRAY8,
};
#[cfg(feature = "j2k-native-fixtures")]
pub use fixtures::{
    classic_j2k_gray8_fixture, generated_htj2k_rgba_fixture, htj2k_gray8_97_fixture,
    htj2k_gray8_fixture, htj2k_gray8_large_fixture, htj2k_rgb8_97_fixture, htj2k_rgb8_fixture,
    htj2k_rgb8_fixture_with_pixels, htj2k_rgb8_pattern_fixture, shared_sampling_j2k_fixture,
    Htj2kRgbaAlpha, Htj2kRgbaFixture, Htj2kRgbaSampleProfile, Htj2kRgbaSamples,
};
pub use gpu_gate::{
    gpu_device_unavailable_is_skip, gpu_test_gate, GPU_TEST_SKIP_LOG_ENV, GPU_TEST_SKIP_MARKER,
};
pub use jpeg_encode_matrix::{
    jpeg_encode_matrix_cases, jpeg_encode_matrix_digest, jpeg_encode_padded_cases,
    jpeg_encode_transcode_fixtures, replicate_edges, JpegEncodeFixture, JpegEncodeMatrixCase,
    JpegEncodeMatrixSampling, JPEG_ENCODE_MATRIX_SHA256, JPEG_ENCODE_TRANSCODE_FIXTURES_SHA256,
};
pub use jpeg_entropy_stage::{
    jpeg_entropy_segment, jpeg_entropy_stage_cases, jpeg_entropy_stage_coefficients,
    jpeg_entropy_stage_digest, jpeg_standard_tables, JpegHuffmanBySymbol, JpegStandardTables,
    JPEG_ENTROPY_STAGE_SHA256, JPEG_ENTROPY_STAGE_SIZE,
};
/// Convenience prelude for the intentionally broad JPEG fixture catalog.
///
/// Keeping this facade synchronized by hand would duplicate the catalog in
/// `jpeg_fixtures::builders`; the export-policy test below confines wildcard
/// re-exports to the fixture catalog.
pub use jpeg_fixtures::*;
pub use jpeg_scan_tails::{
    jpeg_scan_tail_cases, with_jpeg_scan_tail, ScanTailCase, ScanTailOutcome,
};
pub use lossless_matrix::{lossless_matrix_cases, LosslessMatrixCase};
pub use manifest::{
    canonicalize_manifest_row_path, manifest_column, manifest_field, manifest_optional_value,
    optional_manifest_column,
};
pub use metal::{
    metal_device_unavailable_is_skip, metal_runtime_gate, metal_runtime_required,
    run_under_metal_api_validation,
};
pub use packet_edits::{
    add_packet_length, edit_tile_parts, packed_packet_headers, packet_ranges,
    with_byte_after_last_packets, with_packet_lengths_edited, with_packets_filled,
    with_sop_marker_fields, with_surplus_packet_lengths, with_tile_cod_disabling_sop_eph,
    with_tile_parts_interleaved,
};
pub use pixels::{
    crop_interleaved_bytes, crop_interleaved_u16, project_scaled_interleaved_u16,
    project_scaled_interleaved_u8, rgb16le_to_rgba16le, rgb16ne_to_opaque_rgba16ne, rgb8_to_rgba8,
    scaled_rect_covering, u16_samples_to_le_bytes, PixelRect,
};
#[cfg(feature = "j2k-native-fixtures")]
pub use reversible_streams::lifting_mismatch_codestream;
pub use reversible_streams::{
    coarse_bands_raised, exponent_of_24_bits, lifting_mismatch_image, qcd_coded_bitplanes,
    qcd_guard_bits, qcd_segment, with_component_exponents, with_component_precision,
    with_qcd_exponents, with_roi_shift, LiftingMismatchImage, LIFTING_MISMATCH_EXACT,
    LIFTING_MISMATCH_FULL_SAMPLE, LIFTING_MISMATCH_HALF_SAMPLE,
};
pub use scaled_matrix::{scaled_matrix_cases, ScaledMatrixCase, SCALED_MATRIX_DENOMINATORS};

/// Generates deterministic RGB8 pixels for tests and benches.
pub fn patterned_rgb8(width: u32, height: u32) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(width as usize * height as usize * 3);
    for y in 0..height {
        for x in 0..width {
            pixels.push(((x * 17 + y * 3) & 0xFF) as u8);
            pixels.push(((x * 5 + y * 11 + 40) & 0xFF) as u8);
            pixels.push(((x * 13 + y * 7 + 90) & 0xFF) as u8);
        }
    }
    pixels
}

/// Generates deterministic grayscale pixels for tests and benches.
pub fn patterned_gray8(width: u32, height: u32) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(width as usize * height as usize);
    for y in 0..height {
        for x in 0..width {
            pixels.push(((x * 19 + y * 23) & 0xFF) as u8);
        }
    }
    pixels
}

/// Generates a simple deterministic gradient for reference codec parity cases.
pub fn gradient_u8(width: u32, height: u32, channels: usize) -> Vec<u8> {
    gradient_variant_u8(width, height, channels, 0)
}

/// Generates a deterministic gradient variant keyed by `seed`.
///
/// # Panics
///
/// Panics if `channels` exceeds the generator's `u32` channel-index domain.
pub fn gradient_variant_u8(width: u32, height: u32, channels: usize, seed: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(width as usize * height as usize * channels);
    for y in 0..height {
        for x in 0..width {
            for c in 0..channels {
                let channel = u32::try_from(c).expect("channel index must fit u32");
                out.push(((x + y + seed * 13 + channel * 17) & 0xFF) as u8);
            }
        }
    }
    out
}

/// Generates deterministic RGB8 pixels used by GPU upload/decode benches.
pub fn gpu_bench_rgb8(width: u32, height: u32) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(width as usize * height as usize * 3);
    for y in 0..height {
        for x in 0..width {
            rgb.push(((x * 13 + y * 3) & 0xff) as u8);
            rgb.push(((x * 5 + y * 11 + (x ^ y)) & 0xff) as u8);
            rgb.push(((x * 7 + y * 17 + (x.wrapping_mul(y) >> 5)) & 0xff) as u8);
        }
    }
    rgb
}

/// Generates contiguous RGB8 tiles for JPEG baseline encode benches.
///
/// # Panics
///
/// Panics if `tile_count` exceeds the generator's `u32` tile-index domain.
pub fn patterned_rgb8_tiles(width: u32, height: u32, tile_count: usize) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(width as usize * height as usize * 3 * tile_count);
    let tile_count = u32::try_from(tile_count).expect("tile count must fit u32");
    for tile in 0..tile_count {
        for y in 0..height {
            for x in 0..width {
                rgb.push(((x * 13 + y * 3 + tile * 29) & 0xff) as u8);
                rgb.push(((x * 5 + y * 11 + (x ^ y) + tile * 17) & 0xff) as u8);
                rgb.push(((x * 7 + y * 17 + (x.wrapping_mul(y) >> 5) + tile * 23) & 0xff) as u8);
            }
        }
    }
    rgb
}

/// Compatibility alias for the old JP2 fixture helper name.
#[must_use]
pub fn wrap_codestream_jp2(
    codestream: &[u8],
    width: u32,
    height: u32,
    components: u16,
    bit_depth: u8,
    colorspace_enum: u32,
) -> Vec<u8> {
    fixtures::wrap_jp2_codestream(
        codestream,
        width,
        height,
        components,
        bit_depth,
        colorspace_enum,
    )
}

/// Builds a binary PGM (`P5`) or PPM (`P6`) fixture from raw 8-bit pixels.
///
/// # Errors
///
/// Returns an error when `channels` is not `1` or `3`, when the dimensions
/// overflow, or when `pixels.len()` does not match the requested image shape.
pub fn pnm_bytes(pixels: &[u8], width: u32, height: u32, channels: usize) -> io::Result<Vec<u8>> {
    let magic = match channels {
        1 => "P5",
        3 => "P6",
        _ => {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "PNM fixtures support only 1 or 3 channels",
            ));
        }
    };
    let expected_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "PNM dimensions overflow"))?;
    if pixels.len() != expected_len {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            format!(
                "PNM pixel length {} does not match expected {expected_len}",
                pixels.len()
            ),
        ));
    }

    let mut bytes = format!("{magic}\n{width} {height}\n255\n").into_bytes();
    bytes.extend_from_slice(pixels);
    Ok(bytes)
}

/// Writes a binary PGM (`P5`) or PPM (`P6`) fixture.
///
/// # Errors
///
/// Returns an error when [`pnm_bytes`] rejects the image shape or when the file
/// cannot be written.
pub fn write_pnm(
    path: impl AsRef<Path>,
    pixels: &[u8],
    width: u32,
    height: u32,
    channels: usize,
) -> io::Result<()> {
    fs::write(path, pnm_bytes(pixels, width, height, channels)?)
}

/// Binary PGM/PPM image decoded from a staged PNM fixture.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PnmImage {
    /// Raw 8-bit pixel payload.
    pub pixels: Vec<u8>,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Component count, currently `1` for PGM or `3` for PPM.
    pub channels: usize,
}

/// Reads pixel payload bytes from a binary PGM (`P5`) or PPM (`P6`) fixture.
///
/// # Errors
///
/// Returns an error when the file cannot be read or the PNM header is missing
/// the expected `P5`/`P6` magic, dimensions, or max-value fields.
pub fn read_pnm_pixels(path: impl AsRef<Path>) -> io::Result<Vec<u8>> {
    read_pnm_image(path).map(|image| image.pixels)
}

/// Reads a binary PGM (`P5`) or PPM (`P6`) fixture with shape metadata.
///
/// # Errors
///
/// Returns an error when the file cannot be read, the PNM header is malformed,
/// the max value is not `255`, or the payload length does not match the shape.
pub fn read_pnm_image(path: impl AsRef<Path>) -> io::Result<PnmImage> {
    let bytes = fs::read(path)?;
    let mut cursor = 0;

    let magic = read_pnm_token(&bytes, &mut cursor)
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "PNM missing magic"))?;
    let channels = match magic {
        b"P5" => 1,
        b"P6" => 3,
        _ => {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "PNM magic must be P5 or P6",
            ));
        }
    };

    let width = parse_pnm_u32(read_pnm_token(&bytes, &mut cursor), "width")?;
    let height = parse_pnm_u32(read_pnm_token(&bytes, &mut cursor), "height")?;
    let max_value = parse_pnm_u32(read_pnm_token(&bytes, &mut cursor), "max value")?;
    if max_value != 255 {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            "PNM max value must be 255",
        ));
    }

    if cursor >= bytes.len() || !bytes[cursor].is_ascii_whitespace() {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            "PNM header must be followed by whitespace before pixel data",
        ));
    }
    cursor += 1;

    let expected_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "PNM dimensions overflow"))?;
    let pixels = bytes[cursor..].to_vec();
    if pixels.len() != expected_len {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            format!(
                "PNM pixel payload length {} does not match expected {expected_len}",
                pixels.len()
            ),
        ));
    }

    Ok(PnmImage {
        pixels,
        width,
        height,
        channels,
    })
}

/// Computes the FNV-1a 64-bit digest used by benchmark manifests.
#[must_use]
pub fn fnv1a64_hex(bytes: &[u8]) -> String {
    fnv1a64_hex_slices(&[bytes])
}

/// Computes the FNV-1a 64-bit digest of concatenated slices.
#[must_use]
pub fn fnv1a64_hex_slices(slices: &[&[u8]]) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for bytes in slices {
        for byte in *bytes {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    format!("{hash:016x}")
}

fn read_pnm_token<'a>(bytes: &'a [u8], cursor: &mut usize) -> Option<&'a [u8]> {
    skip_pnm_separators(bytes, cursor);
    if *cursor >= bytes.len() {
        return None;
    }

    let start = *cursor;
    while *cursor < bytes.len() {
        let byte = bytes[*cursor];
        if byte.is_ascii_whitespace() || byte == b'#' {
            break;
        }
        *cursor += 1;
    }

    (start != *cursor).then_some(&bytes[start..*cursor])
}

fn parse_pnm_u32(token: Option<&[u8]>, label: &str) -> io::Result<u32> {
    let token = token
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, format!("PNM missing {label}")))?;
    let text = std::str::from_utf8(token).map_err(|_| {
        io::Error::new(
            ErrorKind::InvalidData,
            format!("PNM {label} is not valid ASCII"),
        )
    })?;
    text.parse::<u32>().map_err(|error| {
        io::Error::new(
            ErrorKind::InvalidData,
            format!("invalid PNM {label} {text:?}: {error}"),
        )
    })
}

fn skip_pnm_separators(bytes: &[u8], cursor: &mut usize) {
    while *cursor < bytes.len() {
        let byte = bytes[*cursor];
        if byte.is_ascii_whitespace() {
            *cursor += 1;
            continue;
        }
        if byte == b'#' {
            *cursor += 1;
            while *cursor < bytes.len() && bytes[*cursor] != b'\n' {
                *cursor += 1;
            }
            continue;
        }
        break;
    }
}

#[cfg(test)]
mod tests {
    use super::{
        fnv1a64_hex, minimal_j2k_codestream, minimal_jp2, pnm_bytes, read_pnm_image,
        read_pnm_pixels, wrap_codestream_jp2, write_pnm,
    };

    #[test]
    fn minimal_j2k_codestream_has_j2k_magic_and_siz_marker() {
        let codestream = minimal_j2k_codestream();

        assert!(codestream.starts_with(&[0xFF, 0x4F]));
        assert!(codestream.windows(2).any(|marker| marker == [0xFF, 0x51]));
    }

    #[test]
    fn minimal_jp2_wraps_the_minimal_codestream() {
        let jp2 = minimal_jp2();

        assert!(jp2.starts_with(&[0, 0, 0, 12, b'j', b'P', b' ', b' ']));
        assert!(jp2.windows(4).any(|box_type| box_type == b"jp2c"));
        assert!(jp2.windows(2).any(|marker| marker == [0xFF, 0x4F]));
    }

    #[test]
    fn jp2_wrapper_writes_image_header_dimensions_and_colorspace() {
        let jp2 = wrap_codestream_jp2(&[0xFF, 0x4F], 320, 240, 3, 8, 16);

        assert!(jp2.windows(4).any(|box_type| box_type == b"jp2h"));
        assert!(jp2.windows(4).any(|value| value == 240u32.to_be_bytes()));
        assert!(jp2.windows(4).any(|value| value == 320u32.to_be_bytes()));
        assert!(jp2.windows(4).any(|value| value == 16u32.to_be_bytes()));
    }

    #[test]
    fn pnm_bytes_writes_p5_and_p6_headers() {
        assert_eq!(
            pnm_bytes(&[1, 2], 2, 1, 1).unwrap(),
            b"P5\n2 1\n255\n\x01\x02"
        );
        assert_eq!(
            pnm_bytes(&[1, 2, 3, 4, 5, 6], 1, 2, 3).unwrap(),
            b"P6\n1 2\n255\n\x01\x02\x03\x04\x05\x06"
        );
    }

    #[test]
    fn pnm_bytes_rejects_unsupported_shape() {
        assert!(pnm_bytes(&[1, 2], 1, 1, 2).is_err());
        assert!(pnm_bytes(&[1, 2], 2, 2, 1).is_err());
    }

    #[test]
    fn write_and_read_pnm_round_trips_pixels_with_comments() {
        let path =
            std::env::temp_dir().join(format!("j2k-test-support-pnm-{}.ppm", std::process::id()));
        let bytes = b"P6\n# generated by test\n2 1\n255\n\x01\x02\x03\x04\x05\x06";
        std::fs::write(&path, bytes).expect("write commented pnm fixture");

        assert_eq!(
            read_pnm_pixels(&path).expect("read pnm pixels"),
            vec![1, 2, 3, 4, 5, 6]
        );

        write_pnm(&path, &[7, 8], 2, 1, 1).expect("write pnm");
        assert_eq!(read_pnm_pixels(&path).expect("read pnm pixels"), vec![7, 8]);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn read_pnm_image_reports_shape_and_preserves_initial_whitespace_pixel() {
        let path = std::env::temp_dir().join(format!(
            "j2k-test-support-pnm-shape-{}.pgm",
            std::process::id()
        ));
        std::fs::write(&path, b"P5\n2 1\n255\n\x20\x0a").expect("write pnm fixture");

        let image = read_pnm_image(&path).expect("read pnm image");

        assert_eq!(image.width, 2);
        assert_eq!(image.height, 1);
        assert_eq!(image.channels, 1);
        assert_eq!(image.pixels, vec![0x20, 0x0a]);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn fnv1a64_digest_matches_manifest_value() {
        assert_eq!(fnv1a64_hex(b"abc"), "e71fa2190541574b");
    }
}
