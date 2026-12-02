// SPDX-License-Identifier: MIT OR Apache-2.0

//! Valid seed inputs for the malformed-input harness: checked-in fixtures,
//! codestreams generated with the native encoder, and JPEG fixtures.

use std::path::Path;

/// Checked-in JPEG 2000 and HTJ2K fixtures used as seeds.
///
/// They cover classic and HT, lossless and lossy, gray and RGB, single- and
/// multi-tile, code-block style variants (bypass, termall, reset, segmark),
/// quality layers, PLT, and HT refinement passes.
///
/// # Panics
///
/// Panics when a listed fixture cannot be read, so a moved file fails loudly.
#[must_use]
pub fn j2k_fixture_seed_bytes() -> Vec<(String, Vec<u8>)> {
    const FILES: &[&str] = &[
        "j2k-test-support/fixtures/htj2k/openhtj2k_ds0_ht_09_b11.j2k",
        "j2k-test-support/fixtures/htj2k/openhtj2k_ds0_ht_12_b11.j2k",
        "j2k-test-support/fixtures/htj2k/openhtj2k_hifi_ht1_02.j2k",
        "j2k-test-support/fixtures/htj2k/openhtj2k_sigprop_refinement_overlap.j2k",
        "j2k-test-support/fixtures/htj2k/openjph_batch/gray_u8_53.j2c",
        "j2k-test-support/fixtures/htj2k/openjph_batch/gray_u12_97.j2c",
        "j2k-test-support/fixtures/htj2k/openjph_batch/gray_u16_53.j2c",
        "j2k-test-support/fixtures/htj2k/openjph_batch/gray_s12_53.j2c",
        "j2k-test-support/fixtures/htj2k/openjph_batch/gray_u12_53.jph",
        "j2k-test-support/fixtures/htj2k/openjph_batch/rgb_u8_53.j2c",
        "j2k-test-support/fixtures/htj2k/openjph_batch/rgb_u8_97.j2c",
        "j2k-test-support/fixtures/htj2k/openjph_batch/rgb_u16_53.j2c",
        "j2k-test-support/fixtures/openjpeg_origin/rgb_23x17_origin_3_5.j2k",
        "j2k-test-support/fixtures/openjpeg_origin/rgb_23x17_origin_3_5_ht.j2c",
        "j2k-test-support/fixtures/openjpeg_progression/pcrl_97x61.j2k",
        "j2k-test-support/fixtures/openjpeg_progression/cprl_97x61_tiles_plt.j2k",
        "j2k-test-support/fixtures/empty_coarse_levels/openjpeg_rgb_6x6_tile5x5_97.j2k",
        "j2k-native/fixtures/multi_segment/bypass_gray_53.j2k",
        "j2k-native/fixtures/multi_segment/bypass_termall_rgb_53.j2k",
        "j2k-native/fixtures/multi_segment/all_modes_gray_97.j2k",
        "j2k-native/fixtures/multi_segment/reset_rgb_97.j2k",
        "j2k-native/fixtures/multi_segment/segmark_gray_53.j2k",
        "j2k-native/fixtures/multi_segment/termall_rgb_53.j2k",
        "j2k-native/fixtures/quality_layers/openjpeg_rgb_96x80_3layers_97.j2k",
        "j2k-native/fixtures/reversible_early_stop/openjpeg_53_rate3_gray12_64x64.j2k",
        "j2k-native/fixtures/reversible_early_stop/openjpeg_53_rate12_rgb8_128x128.j2k",
        "j2k-native/fixtures/image_origin/openjpeg_71x53_origin7x1_tile32_97.j2k",
        "j2k-native/fixtures/htj2k/rgb_u12_53.j2c",
    ];
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    FILES
        .iter()
        .map(|file| {
            let path = root.join(file);
            let bytes = std::fs::read(&path)
                .unwrap_or_else(|error| panic!("read seed fixture {}: {error}", path.display()));
            (seed_name(file), bytes)
        })
        .collect()
}

fn seed_name(file: &str) -> String {
    let stem = Path::new(file)
        .file_name()
        .and_then(|name| name.to_str())
        .expect("fixture names are UTF-8");
    format!("file-{}", stem.replace('.', "_"))
}

/// One generated seed: name, block coder, size, components, bit depth, and
/// encoder options.
#[cfg(feature = "j2k-native-fixtures")]
struct GeneratedSpec {
    name: &'static str,
    ht: bool,
    size: (u32, u32),
    components: u16,
    bit_depth: u8,
    options: j2k_native::EncodeOptions,
}

/// The generated seeds: classic and HT, gray and RGB, 5/3 and 9/7, deeper
/// samples, tiles, layers, SOP/EPH, PLT, and ROI shifts, all with 4 x 4
/// code blocks so each band holds several code blocks.
#[cfg(feature = "j2k-native-fixtures")]
fn generated_specs() -> Vec<GeneratedSpec> {
    use j2k_native::{EncodeOptions, EncodeProgressionOrder};

    let base = |reversible: bool, levels: u8| EncodeOptions {
        reversible,
        num_decomposition_levels: levels,
        code_block_width_exp: 2,
        code_block_height_exp: 2,
        ..EncodeOptions::default()
    };
    let tiles = || EncodeOptions {
        tile_size: Some((32, 32)),
        ..base(true, 2)
    };
    let roi = || EncodeOptions {
        roi_component_shifts: vec![3, 0, 0],
        ..base(true, 2)
    };
    let spec = |name, ht, size, components, bit_depth, options| GeneratedSpec {
        name,
        ht,
        size,
        components,
        bit_depth,
        options,
    };
    vec![
        spec("gen-classic-gray8-53", false, (64, 48), 1, 8, base(true, 3)),
        spec("gen-classic-rgb8-97", false, (64, 48), 3, 8, base(false, 3)),
        spec("gen-classic-rgb8-53-tiles", false, (80, 56), 3, 8, tiles()),
        spec(
            "gen-classic-gray8-53-layers-sop-eph",
            false,
            (48, 40),
            1,
            8,
            EncodeOptions {
                num_layers: 3,
                write_sop: true,
                write_eph: true,
                progression_order: EncodeProgressionOrder::Rpcl,
                ..base(true, 2)
            },
        ),
        spec(
            "gen-classic-gray12-53",
            false,
            (48, 40),
            1,
            12,
            base(true, 3),
        ),
        spec("gen-classic-rgb8-53-roi", false, (48, 32), 3, 8, roi()),
        spec("gen-ht-gray8-53", true, (64, 48), 1, 8, base(true, 3)),
        spec("gen-ht-rgb8-53", true, (64, 48), 3, 8, base(true, 3)),
        spec("gen-ht-rgb8-97", true, (64, 48), 3, 8, base(false, 3)),
        spec("gen-ht-gray16-53", true, (48, 40), 1, 16, base(true, 3)),
        spec("gen-ht-rgb8-53-tiles", true, (80, 56), 3, 8, tiles()),
        spec(
            "gen-ht-gray8-53-plt-sop-eph",
            true,
            (48, 40),
            1,
            8,
            EncodeOptions {
                write_plt: true,
                write_sop: true,
                write_eph: true,
                ..base(true, 2)
            },
        ),
        spec("gen-ht-rgb8-53-roi", true, (48, 32), 3, 8, roi()),
    ]
}

/// JPEG 2000 and HTJ2K codestreams generated with the native encoder: larger
/// than most fixtures, with several code blocks per band so payload
/// mutations land in many kernel jobs.
///
/// # Panics
///
/// Panics when the native encoder rejects a configuration.
#[cfg(feature = "j2k-native-fixtures")]
#[must_use]
pub fn generated_j2k_seed_bytes() -> Vec<(String, Vec<u8>)> {
    generated_specs()
        .into_iter()
        .map(|spec| {
            let (width, height) = spec.size;
            let pixels = noisy_samples(width, height, spec.components, spec.bit_depth);
            let encoder = if spec.ht {
                j2k_native::encode_htj2k
            } else {
                j2k_native::encode
            };
            let bytes = encoder(
                &pixels,
                width,
                height,
                spec.components,
                spec.bit_depth,
                false,
                &spec.options,
            )
            .unwrap_or_else(|error| panic!("encode seed {}: {error}", spec.name));
            (spec.name.to_string(), bytes)
        })
        .collect()
}

/// Gradient plus deterministic noise, so every band carries several bit
/// planes; samples wider than 8 bits are little-endian `u16`.
#[cfg(feature = "j2k-native-fixtures")]
fn noisy_samples(width: u32, height: u32, components: u16, bit_depth: u8) -> Vec<u8> {
    let mut rng = super::SplitMix64::new(u64::from(width * 31 + height) ^ u64::from(bit_depth));
    let max = (1u32 << bit_depth) - 1;
    let mut out = Vec::new();
    for y in 0..height {
        for x in 0..width {
            for component in 0..u32::from(components) {
                let gradient = (x * 5 + y * 3 + component * 40) * max / 400;
                let noise = u32::try_from(rng.below(64)).expect("noise fits u32") * max / 255;
                let value = (gradient + noise).min(max);
                if bit_depth > 8 {
                    let value = u16::try_from(value).expect("sample fits u16");
                    out.extend_from_slice(&value.to_le_bytes());
                } else {
                    out.push(u8::try_from(value).expect("sample fits u8"));
                }
            }
        }
    }
    out
}

/// Checked-in JPEG fixtures: baseline 4:2:0, 4:2:2, 4:4:4, gray, restart
/// intervals, progressive, 12-bit extended, lossless, CMYK, and YCCK.
#[must_use]
pub fn jpeg_fixture_seed_bytes() -> Vec<(String, Vec<u8>)> {
    let fixtures: Vec<(&str, Vec<u8>)> = vec![
        (
            "baseline-420-16x16",
            crate::JPEG_BASELINE_420_16X16.to_vec(),
        ),
        ("baseline-422-16x8", crate::JPEG_BASELINE_422_16X8.to_vec()),
        ("baseline-444-8x8", crate::JPEG_BASELINE_444_8X8.to_vec()),
        (
            "baseline-420-restart-32x16",
            crate::JPEG_BASELINE_420_RESTART_32X16.to_vec(),
        ),
        (
            "baseline-444-restart-67x45",
            crate::JPEG_BASELINE_444_RESTART_67X45.to_vec(),
        ),
        ("gray-8x8", crate::JPEG_GRAYSCALE_8X8.to_vec()),
        ("progressive-8x8", crate::progressive_8x8_jpeg()),
        (
            "extended12-ycbcr-420-restart-32x32",
            crate::extended_12bit_ycbcr_420_restart_32x32_jpeg(),
        ),
        (
            "extended12-gray-restart-16x8",
            crate::extended_12bit_grayscale_restart_16x8_jpeg(),
        ),
        (
            "progressive12-ycbcr-420-32x32",
            crate::progressive_12bit_ycbcr_420_32x32_jpeg(),
        ),
        (
            "lossless-ycbcr16-422-4x2",
            crate::lossless_ycbcr_16bit_422_4x2_jpeg(1),
        ),
        ("cmyk-16x16-420", crate::cmyk_16x16_420_jpeg()),
        ("ycck-16x8-422", crate::ycck_16x8_422_jpeg()),
        ("rgb-app14-8x8", crate::rgb_app14_8x8_jpeg()),
    ];
    let mut seeds = fixtures
        .into_iter()
        .map(|(name, bytes)| (name.to_string(), bytes))
        .collect::<Vec<_>>();
    // A spread of the lossless matrix: predictors, precisions, restarts.
    for case in crate::lossless_matrix_cases().into_iter().step_by(9) {
        seeds.push((format!("lossless-{}", case.name), case.jpeg.to_vec()));
    }
    seeds
}
