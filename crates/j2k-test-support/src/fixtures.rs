// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared byte fixtures and container builders for integration tests.

/// `OpenJPEG` 2.5.3 PCRL and CPRL codestreams with several precincts per resolution.
///
/// `fixtures/openjpeg_progression/README.md` documents how `generate.sh` makes
/// them. Each decodes losslessly to [`OPENJPEG_PROGRESSION_SOURCE_97X61_RGB`].
pub const OPENJPEG_PCRL_97X61: &[u8] =
    include_bytes!("../fixtures/openjpeg_progression/pcrl_97x61.j2k");
pub const OPENJPEG_CPRL_97X61: &[u8] =
    include_bytes!("../fixtures/openjpeg_progression/cprl_97x61.j2k");
pub const OPENJPEG_PCRL_97X61_TILES_PLT: &[u8] =
    include_bytes!("../fixtures/openjpeg_progression/pcrl_97x61_tiles_plt.j2k");
pub const OPENJPEG_CPRL_97X61_TILES_PLT: &[u8] =
    include_bytes!("../fixtures/openjpeg_progression/cprl_97x61_tiles_plt.j2k");
/// Interleaved RGB8 source samples for the `OpenJPEG` progression fixtures.
pub const OPENJPEG_PROGRESSION_SOURCE_97X61_RGB: &[u8] =
    include_bytes!("../fixtures/openjpeg_progression/source_97x61.rgb");
/// `OpenJPEG` 2.5.4 RGB8 codestream of a 23 x 17 image at reference-grid origin (3, 5).
///
/// The origin is odd at every resolution, with three decomposition levels.
/// `fixtures/openjpeg_origin/README.md` documents how `generate.sh` makes it.
/// It decodes losslessly to [`ORIGIN_SOURCE_23X17_RGB`].
pub const OPENJPEG_ORIGIN_23X17_AT_3_5: &[u8] =
    include_bytes!("../fixtures/openjpeg_origin/rgb_23x17_origin_3_5.j2k");
/// `OpenJPH` HTJ2K codestream of the image of
/// [`OPENJPEG_ORIGIN_23X17_AT_3_5`], at the same origin and with the same
/// three decomposition levels. It decodes to the same samples at every
/// reduction.
pub const OPENJPH_ORIGIN_23X17_AT_3_5: &[u8] =
    include_bytes!("../fixtures/openjpeg_origin/rgb_23x17_origin_3_5_ht.j2c");
/// Reversible 5/3 Gray8 codestream of a 53 x 2 image at reference-grid origin
/// (0, 14).
///
/// It has 16 x 16 tiles and two decomposition levels. Its first reduction is
/// one sample tall at row 7, so the inverse transform meets a lone high-pass
/// sample there. Only tile 0 of its four tile columns is complete. It comes
/// from frames-sg/j2k#328.
pub const NONZERO_ORIGIN_GRAY8_53X2: &[u8] =
    include_bytes!("../fixtures/nonzero_origin/classic_gray8_nonzero_origin.j2c");
/// The two rows of tile 0 of [`NONZERO_ORIGIN_GRAY8_53X2`], as the CPU decodes
/// them.
pub const NONZERO_ORIGIN_GRAY8_53X2_TILE0: [[u8; 16]; 2] = [
    [
        169, 104, 24, 127, 144, 125, 118, 153, 134, 105, 130, 126, 116, 156, 89, 197,
    ],
    [
        121, 177, 253, 129, 119, 117, 127, 151, 122, 103, 138, 128, 112, 151, 84, 192,
    ],
];
/// Interleaved RGB8 source samples of the odd-origin fixtures.
pub const ORIGIN_SOURCE_23X17_RGB: &[u8] =
    include_bytes!("../fixtures/openjpeg_origin/source_23x17.rgb");
/// `OpenJPEG`'s decodes of the odd-origin fixtures with one, two and three
/// resolutions discarded: their dimensions and interleaved RGB8 samples.
pub const ORIGIN_REDUCED_RGB: [((u32, u32), &[u8]); 3] = [
    (
        (11, 8),
        include_bytes!("../fixtures/openjpeg_origin/reduced_r1.rgb"),
    ),
    (
        (6, 4),
        include_bytes!("../fixtures/openjpeg_origin/reduced_r2.rgb"),
    ),
    (
        (3, 2),
        include_bytes!("../fixtures/openjpeg_origin/reduced_r3.rgb"),
    ),
];

pub const JPEG_BASELINE_420_16X16: &[u8] =
    include_bytes!("../fixtures/conformance/baseline_420_16x16.jpg");
pub const JPEG_BASELINE_420_16X16_RGB: &[u8] =
    include_bytes!("../fixtures/conformance/baseline_420_16x16.rgb");
pub const JPEG_GRAYSCALE_8X8: &[u8] = include_bytes!("../fixtures/conformance/grayscale_8x8.jpg");
pub const JPEG_GRAYSCALE_8X8_GRAY: &[u8] =
    include_bytes!("../fixtures/conformance/grayscale_8x8.gray");
pub const JPEG_BASELINE_444_8X8: &[u8] =
    include_bytes!("../fixtures/conformance/baseline_444_8x8.jpg");
pub const JPEG_BASELINE_444_8X8_RGB: &[u8] =
    include_bytes!("../fixtures/conformance/baseline_444_8x8.rgb");
pub const JPEG_BASELINE_422_16X8: &[u8] =
    include_bytes!("../fixtures/conformance/baseline_422_16x8.jpg");
pub const JPEG_BASELINE_422_16X8_RGB: &[u8] =
    include_bytes!("../fixtures/conformance/baseline_422_16x8.rgb");
pub const JPEG_BASELINE_420_RESTART_32X16: &[u8] =
    include_bytes!("../fixtures/conformance/baseline_420_restart_32x16.jpg");
pub const JPEG_BASELINE_420_RESTART_32X16_RGB: &[u8] =
    include_bytes!("../fixtures/conformance/baseline_420_restart_32x16.rgb");

/// Synthetic 67x45 4:4:4 baseline JPEG with a 3-MCU restart interval.
///
/// This is the sampling and restart layout of Hamamatsu NDPI/VMS pyramids. The
/// content mixes gradients, flat patches (DC-only blocks), noise, and a
/// saturated corner.
///
/// `corpus/conformance/generate.sh` encodes it with libjpeg-turbo 3.1.4.1
/// `cjpeg -quality 90 -sample 1x1,1x1,1x1 -baseline -optimize -restart 3B`. The
/// `_HALF`, `_QUARTER`, and `_EIGHTH` references are `djpeg -rgb -scale 1/N`
/// output from the same build (the reduced IDCTs `OpenSlide` uses for scaled
/// levels), with the PPM header stripped.
pub const JPEG_BASELINE_444_RESTART_67X45: &[u8] =
    include_bytes!("../fixtures/conformance/baseline_444_restart_67x45.jpg");
pub const JPEG_BASELINE_444_RESTART_67X45_HALF_RGB: &[u8] =
    include_bytes!("../fixtures/conformance/baseline_444_restart_67x45_half.rgb");
pub const JPEG_BASELINE_444_RESTART_67X45_QUARTER_RGB: &[u8] =
    include_bytes!("../fixtures/conformance/baseline_444_restart_67x45_quarter.rgb");
pub const JPEG_BASELINE_444_RESTART_67X45_EIGHTH_RGB: &[u8] =
    include_bytes!("../fixtures/conformance/baseline_444_restart_67x45_eighth.rgb");

/// `OpenJPEG` 2.5.4 irreversible 8x8 RGB codestream used for adapter parity tests.
///
/// The source pixels are the deterministic `patterned_rgb8` formula. `OpenJPEG`
/// encoded them with `opj_compress -I -r 8 -n 4`.
pub const OPENJPEG_IRREVERSIBLE_RGB8_8X8: &[u8] = &[
    0xff, 0x4f, 0xff, 0x51, 0x00, 0x2f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x08,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x08,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x07, 0x01, 0x01, 0x07, 0x01, 0x01,
    0x07, 0x01, 0x01, 0xff, 0x52, 0x00, 0x0c, 0x00, 0x00, 0x00, 0x01, 0x01, 0x03, 0x04, 0x04, 0x00,
    0x00, 0xff, 0x5c, 0x00, 0x17, 0x42, 0x67, 0x38, 0x67, 0x50, 0x67, 0x50, 0x67, 0x68, 0x50, 0x05,
    0x50, 0x05, 0x50, 0x47, 0x57, 0xd3, 0x57, 0xd3, 0x57, 0x62, 0xff, 0x64, 0x00, 0x25, 0x00, 0x01,
    0x43, 0x72, 0x65, 0x61, 0x74, 0x65, 0x64, 0x20, 0x62, 0x79, 0x20, 0x4f, 0x70, 0x65, 0x6e, 0x4a,
    0x50, 0x45, 0x47, 0x20, 0x76, 0x65, 0x72, 0x73, 0x69, 0x6f, 0x6e, 0x20, 0x32, 0x2e, 0x35, 0x2e,
    0x34, 0xff, 0x90, 0x00, 0x0a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x28, 0x00, 0x01, 0xff, 0x93, 0xc7,
    0xea, 0x04, 0x06, 0xbf, 0x80, 0x80, 0xa0, 0xfb, 0xc0, 0x80, 0x01, 0x9f, 0xc1, 0xf7, 0x81, 0x00,
    0x04, 0x8f, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0xff, 0xd9,
];

/// Lossless reversible 64 x 64 16-bit codestream whose LL and coarsest LH
/// code blocks stop before their lowest bit-planes, from pydicom-data.
///
/// Provenance is in `crates/j2k-native/fixtures/reversible_early_stop/`.
pub const REVERSIBLE_EARLY_STOP_LOSSLESS: &[u8] = include_bytes!(
    "../../j2k-native/fixtures/reversible_early_stop/emri_small_jpeg_2k_lossless_frame1.j2c"
);
/// The uncompressed original of [`REVERSIBLE_EARLY_STOP_LOSSLESS`] as
/// row-major little-endian `u16` samples.
pub const REVERSIBLE_EARLY_STOP_LOSSLESS_U16LE: &[u8] =
    include_bytes!("../../j2k-native/fixtures/reversible_early_stop/emri_small_frame1.u16le");
/// `OpenJPEG` 2.5.4 rate-limited reversible 64 x 64 12-bit codestream in which
/// every code block stops early, four to a sub-band in the finest three.
///
/// Provenance is in `crates/j2k-native/fixtures/reversible_early_stop/`.
pub const REVERSIBLE_EARLY_STOP_RATE_LIMITED: &[u8] = include_bytes!(
    "../../j2k-native/fixtures/reversible_early_stop/openjpeg_53_rate3_gray12_64x64.j2k"
);
/// `opj_decompress` 2.5.4 samples for [`REVERSIBLE_EARLY_STOP_RATE_LIMITED`]
/// as row-major little-endian `u16`.
pub const REVERSIBLE_EARLY_STOP_RATE_LIMITED_U16LE: &[u8] = include_bytes!(
    "../../j2k-native/fixtures/reversible_early_stop/openjpeg_53_rate3_gray12_64x64.u16le"
);
/// `OpenJPEG` 2.5.4 rate-limited reversible 19 x 13 8-bit codestream whose
/// single component uses ROI maxshift 2 and stops coding passes early.
///
/// Provenance is in `crates/j2k-native/fixtures/reversible_early_stop/`.
pub const REVERSIBLE_EARLY_STOP_ROI: &[u8] = include_bytes!(
    "../../j2k-native/fixtures/reversible_early_stop/openjpeg_53_rate3_roi2_gray8_19x13.j2k"
);
/// `opj_decompress` 2.5.4 samples for [`REVERSIBLE_EARLY_STOP_ROI`].
pub const REVERSIBLE_EARLY_STOP_ROI_GRAY8: &[u8] = include_bytes!(
    "../../j2k-native/fixtures/reversible_early_stop/openjpeg_53_rate3_roi2_gray8_19x13.gray"
);
/// `OpenJPEG` 2.5.4 rate-limited reversible 128 x 128 RGB8 codestream with the
/// reversible color transform, in which every coded block stops early.
///
/// Provenance is in `crates/j2k-native/fixtures/reversible_early_stop/`.
pub const REVERSIBLE_EARLY_STOP_RATE_LIMITED_RGB8: &[u8] = include_bytes!(
    "../../j2k-native/fixtures/reversible_early_stop/openjpeg_53_rate12_rgb8_128x128.j2k"
);
/// Interleaved RGB samples `opj_decompress` 2.5.4 decodes from
/// [`REVERSIBLE_EARLY_STOP_RATE_LIMITED_RGB8`].
pub const REVERSIBLE_EARLY_STOP_RATE_LIMITED_RGB8_PIXELS: &[u8] = include_bytes!(
    "../../j2k-native/fixtures/reversible_early_stop/openjpeg_53_rate12_rgb8_128x128.rgb"
);

#[cfg(feature = "j2k-native-fixtures")]
mod generated_htj2k;
mod jp2;
mod jpeg;
mod openjph;

#[cfg(feature = "j2k-native-fixtures")]
pub use generated_htj2k::{
    classic_j2k_gray8_fixture, generated_htj2k_rgba_fixture, htj2k_gray8_97_fixture,
    htj2k_gray8_fixture, htj2k_gray8_large_fixture, htj2k_rgb8_97_fixture, htj2k_rgb8_fixture,
    htj2k_rgb8_fixture_with_pixels, htj2k_rgb8_pattern_fixture, shared_sampling_j2k_fixture,
    Htj2kRgbaAlpha, Htj2kRgbaFixture, Htj2kRgbaSampleProfile, Htj2kRgbaSamples,
};
pub use jp2::{
    minimal_j2k_codestream, minimal_jp2, rewrite_j2k_component_sampling, wrap_jp2_codestream,
    wrap_jp2_rgba_codestream,
};
pub use jpeg::{
    baseline_grayscale_jpeg, minimal_baseline_jpeg, minimal_baseline_jpeg_with_restart_interval,
    minimal_grayscale_jpeg_with_dimensions, restart_coded_grayscale_jpeg,
};
pub use openjph::{
    openhtj2k_refinement_fixture, openhtj2k_refinement_odd_fixture,
    openhtj2k_refinement_odd_pixels, openhtj2k_refinement_pixels, openhtj2k_sigprop_fixture,
    openhtj2k_sigprop_overlap_fixture, openhtj2k_sigprop_overlap_pixels,
    openhtj2k_sigprop_pixels_le, openjph_batch_fixtures, OpenJphBatchFixture,
};
