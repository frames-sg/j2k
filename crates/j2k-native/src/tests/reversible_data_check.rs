// SPDX-License-Identifier: MIT OR Apache-2.0

//! Reversible streams whose headers allow transform values `f32` can't hold
//! decode to the integer transforms' samples on every whole-window route
//! (`reversible_streamed_check` takes the row-streamed ones).
//!
//! The QCD exponents below are raised past what any encoder writes for
//! 16-bit samples, so the decoded coefficients are scaled up and the 5/3 and
//! colour transforms reach values past 2^24. One exponent giving up to 31
//! bitplanes puts the coefficients themselves past 2^24, and the component
//! decodes with integers from Tier-1 on. Exponents raised by six keep the coefficients
//! below 2^24, and their decoded data shows the `f32` transforms inexact,
//! so those components switch to the integer transforms after Tier-1. A QCC
//! raising one component's exponents only switches that component, in the
//! middle of the image. Every case matches the samples of the integer
//! decode, which the test forces for every component; run under each SIMD
//! level, they match each other.

use alloc::vec::Vec;

use crate::j2c::codestream::FORCE_EXACT_INTEGER_DECODE;
use crate::j2c::keeping_wide_samples;
use crate::{
    encode, encode_htj2k, encode_precomputed_htj2k_53_with_mct, encode_precomputed_j2k_53_with_mct,
    CpuDecodeParallelism, DecodeSettings, DecoderContext, EncodeOptions, Image,
    J2kForwardDwt53Level, J2kForwardDwt53Output, PrecomputedHtj2k53Component,
    PrecomputedHtj2k53Image,
};

pub(super) const WIDTH: u32 = 96;
pub(super) const HEIGHT: u32 = 80;

/// A 16-bit source, coded losslessly over four levels: noise where `noisy`
/// holds, mid-grey elsewhere.
pub(super) fn codestream(
    (width, height): (u32, u32),
    components: u16,
    mct: bool,
    high_throughput: bool,
    tile_size: Option<(u32, u32)>,
    noisy: impl Fn(u32, u32) -> bool,
) -> Vec<u8> {
    let mut state = 0x2545_f491_u32;
    let mut pixels = Vec::new();
    for y in 0..height {
        for x in 0..width {
            for _ in 0..components {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let [low, high, ..] = state.to_le_bytes();
                let sample = if noisy(x, y) {
                    u16::from_le_bytes([low, high])
                } else {
                    0x8000
                };
                pixels.extend_from_slice(&sample.to_le_bytes());
            }
        }
    }
    let options = EncodeOptions {
        num_decomposition_levels: 4,
        reversible: true,
        use_mct: mct,
        tile_size,
        ..EncodeOptions::default()
    };
    if high_throughput {
        encode_htj2k(&pixels, width, height, components, 16, false, &options)
    } else {
        encode(&pixels, width, height, components, 16, false, &options)
    }
    .expect("encode source")
}

/// The offset and length of the main header's QCD marker segment.
fn qcd(bytes: &[u8]) -> (usize, usize) {
    let mut at = 2;
    loop {
        let marker = u16::from_be_bytes([bytes[at], bytes[at + 1]]);
        assert_ne!(marker, 0xFF90, "QCD in the main header");
        let length = usize::from(u16::from_be_bytes([bytes[at + 2], bytes[at + 3]]));
        if marker == 0xFF5C {
            return (at, length);
        }
        at += 2 + length;
    }
}

/// `bytes` with the main header's no-quantization exponents changed by
/// `change`, which takes the band index and exponent.
pub(super) fn with_qcd_exponents(bytes: &[u8], change: impl Fn(usize, u8) -> u8) -> Vec<u8> {
    let mut bytes = bytes.to_vec();
    let (at, length) = qcd(&bytes);
    assert_eq!(bytes[at + 4] & 0x1F, 0, "no quantization");
    for (band, byte) in bytes[at + 5..at + 2 + length].iter_mut().enumerate() {
        *byte = change(band, *byte >> 3) << 3;
    }
    bytes
}

/// `bytes` with a QCC after the QCD giving `component` the QCD's exponents
/// changed by `change`, which takes the band index and exponent.
pub(super) fn with_component_exponents(
    bytes: &[u8],
    component: u8,
    change: impl Fn(usize, u8) -> u8,
) -> Vec<u8> {
    let (at, length) = qcd(bytes);
    let qcd_body = &bytes[at + 4..at + 2 + length];
    let mut qcc = Vec::from([0xFF, 0x5D]);
    let qcc_length = u16::try_from(length + 1).expect("short marker");
    qcc.extend_from_slice(&qcc_length.to_be_bytes());
    qcc.push(component);
    qcc.push(qcd_body[0]);
    qcc.extend(
        qcd_body[1..]
            .iter()
            .enumerate()
            .map(|(band, byte)| change(band, byte >> 3) << 3),
    );
    let end = at + 2 + length;
    [&bytes[..end], &qcc, &bytes[end..]].concat()
}

/// Exponents with every band but the three finest detail bands (the last
/// of four levels' 13) raised to `ceiling`, at most 24 bits with the guard
/// bits: their coefficients stay integers `f32` holds, but the coarse
/// levels reconstruct samples near 2^24, and the finest level's sums of
/// those with its odd detail coefficients pass it.
pub(super) fn coarse_bands_raised(ceiling: u8) -> impl Fn(usize, u8) -> u8 {
    move |band, exponent| if band < 10 { ceiling } else { exponent }
}

/// The exponent that gives `bytes`' QCD 24 magnitude bits.
pub(super) fn exponent_of_24_bits(bytes: &[u8]) -> u8 {
    let (at, _) = qcd(bytes);
    25 - (bytes[at + 4] >> 5)
}

/// The tile-components whose IDWT and the tiles whose RCT switched to
/// integers in a native decode of `bytes`.
fn integer_switches(bytes: &[u8]) -> (usize, usize) {
    integer_switches_with(bytes, CpuDecodeParallelism::Serial)
}

fn integer_switches_with(bytes: &[u8], parallelism: CpuDecodeParallelism) -> (usize, usize) {
    let image = Image::new(bytes, &DecodeSettings::default()).expect("parse");
    let mut context = DecoderContext::default();
    context.set_cpu_decode_parallelism(parallelism);
    image
        .decode_native_with_context(&mut context)
        .expect("native decode");
    let counters = &context.tile_decode_context.debug_counters;
    (counters.integer_idwt_components, counters.integer_rct_tiles)
}

/// The full and region native decodes, the 8-bit decode and the full
/// component planes of `bytes`, serially and on the pool, on the
/// whole-window IDWT.
struct Decodes {
    native: Vec<u8>,
    /// The 8-bit decode, whose RGB pack may take the colour transform.
    eight_bit: Vec<u8>,
    regions: Vec<Vec<u8>>,
    planes: Vec<Vec<f32>>,
}

fn decodes(bytes: &[u8]) -> Decodes {
    let image = Image::new(bytes, &DecodeSettings::default()).expect("parse");
    let native = image.decode_native().expect("native decode").data;
    let eight_bit = image.decode().expect("8-bit decode");
    let mut regions = Vec::new();
    for parallelism in [CpuDecodeParallelism::Serial, CpuDecodeParallelism::Auto] {
        for roi in [(0, 0, image.width(), image.height()), (17, 9, 40, 33)] {
            let mut context = DecoderContext::default();
            context.set_cpu_decode_parallelism(parallelism);
            // On the whole-window IDWT; `reversible_streamed_check` takes the
            // row-streamed routes.
            context.set_line_region_idwt(false);
            regions.push(
                image
                    .decode_native_region_with_context(roi, &mut context)
                    .expect("native region decode")
                    .data,
            );
        }
    }
    let mut context = DecoderContext::default();
    context.set_cpu_decode_parallelism(CpuDecodeParallelism::Serial);
    let planes = image
        .decode_components_with_context(&mut context)
        .expect("component planes")
        .planes()
        .iter()
        .map(|plane| plane.samples().to_vec())
        .collect();
    Decodes {
        native,
        eight_bit,
        regions,
        planes,
    }
}

/// The decodes of `bytes` with every reversible component on the integer
/// path.
fn integer_decodes(bytes: &[u8], label: &str) -> Decodes {
    FORCE_EXACT_INTEGER_DECODE.with(|force| force.set(true));
    let image = Image::new(bytes, &DecodeSettings::default()).expect("parse");
    let mut context = DecoderContext::default();
    context.set_cpu_decode_parallelism(CpuDecodeParallelism::Serial);
    let native = image
        .decode_native_with_context(&mut context)
        .unwrap_or_else(|error| panic!("{label}: integer native decode: {error}"))
        .data;
    let eight_bit = image
        .decode_with_context(&mut context)
        .expect("integer 8-bit decode")
        .data;
    let mut regions = Vec::new();
    for _ in 0..2 {
        for roi in [(0, 0, image.width(), image.height()), (17, 9, 40, 33)] {
            let mut context = DecoderContext::default();
            context.set_cpu_decode_parallelism(CpuDecodeParallelism::Serial);
            regions.push(
                image
                    .decode_native_region_with_context(roi, &mut context)
                    .expect("integer region decode")
                    .data,
            );
        }
    }
    let mut context = DecoderContext::default();
    context.set_cpu_decode_parallelism(CpuDecodeParallelism::Serial);
    let planes = image
        .decode_components_with_context(&mut context)
        .expect("integer component planes")
        .planes()
        .iter()
        .map(|plane| plane.samples().to_vec())
        .collect();
    FORCE_EXACT_INTEGER_DECODE.with(|force| force.set(false));
    Decodes {
        native,
        eight_bit,
        regions,
        planes,
    }
}

fn assert_matches_integer_decode(bytes: &[u8], label: &str) {
    let expected = integer_decodes(bytes, label);
    let actual = decodes(bytes);
    assert!(actual.native == expected.native, "{label}: native decode");
    assert!(
        actual.eight_bit == expected.eight_bit,
        "{label}: 8-bit decode"
    );
    for (index, (actual, expected)) in actual.regions.iter().zip(&expected.regions).enumerate() {
        assert!(actual == expected, "{label}: region decode {index}");
    }
    // Float planes hold the integer samples exactly below 2^23; past that,
    // where every integer output clamps, they hold a large value of the
    // same sign.
    for (component, (actual, expected)) in actual.planes.iter().zip(&expected.planes).enumerate() {
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            let matches = if expected.abs() < 8_388_608.0 {
                actual.to_bits() == expected.to_bits()
            } else {
                actual.abs() >= 8_388_608.0 && actual.signum() == expected.signum()
            };
            assert!(
                matches,
                "{label}: component {component} sample {index}: {actual} != {expected}"
            );
        }
    }
}

/// The integer colour transform of the samples kept for it decodes `bytes`
/// as the integer path does. Their bounds show the `f32` transform exact,
/// so the test keeps them, as for samples past 2^24, which streams whose
/// coefficients `f32` holds reach only in rare crafted data. `switches` is
/// what [`integer_switches`] then counts.
fn assert_wide_samples_decode_like_the_integer_transforms(
    bytes: &[u8],
    switches: (usize, usize),
    label: &str,
) {
    keeping_wide_samples(|| {
        assert_eq!(integer_switches(bytes), switches, "{label}: wide samples");
        assert_matches_integer_decode(bytes, &alloc::format!("{label}: wide samples"));
    });
}

#[test]
fn reversible_streams_past_the_f32_range_decode_like_the_integer_transforms() {
    let everywhere = |_, _| true;
    for high_throughput in [false, true] {
        let coder = if high_throughput { "HT" } else { "classic" };
        for (components, mct) in [(1, false), (3, true)] {
            let source = codestream(
                (WIDTH, HEIGHT),
                components,
                mct,
                high_throughput,
                None,
                everywhere,
            );
            let label = alloc::format!("{coder} x{components}");
            // HT takes 31 bitplanes, as in the fuzzed stream whose exponent
            // of 31 with one guard bit first showed the error.
            let (at, _) = qcd(&source);
            let guard_bits = source[at + 4] >> 5;
            let exponent = if high_throughput { 32 - guard_bits } else { 27 };
            assert_matches_integer_decode(
                &with_qcd_exponents(
                    &source,
                    |band, current| {
                        if band == 1 {
                            exponent
                        } else {
                            current
                        }
                    },
                ),
                &alloc::format!("{label} exponent {exponent}"),
            );
            let raised =
                with_qcd_exponents(&source, coarse_bands_raised(exponent_of_24_bits(&source)));
            let label = alloc::format!("{label} coarse bands raised");
            assert_eq!(
                integer_switches(&raised).0,
                usize::from(components),
                "{label}"
            );
            assert_matches_integer_decode(&raised, &label);
            if mct {
                assert_wide_samples_decode_like_the_integer_transforms(&raised, (3, 1), &label);
            }
        }
        // One component switches to integers, the others stay on `f32`.
        for mct in [false, true] {
            let source = codestream((WIDTH, HEIGHT), 3, mct, high_throughput, None, everywhere);
            let raised = with_component_exponents(
                &source,
                1,
                coarse_bands_raised(exponent_of_24_bits(&source)),
            );
            let label = alloc::format!("{coder} x3 mct {mct} one component raised");
            assert_eq!(integer_switches(&raised).0, 1, "{label}");
            assert_matches_integer_decode(&raised, &label);
            if mct {
                assert_wide_samples_decode_like_the_integer_transforms(&raised, (1, 1), &label);
            }
        }
        // Only the tile that holds noise switches; the flat ones stay on
        // `f32`. The image is large enough for its tiles to decode on
        // workers under `Auto`.
        for (components, mct) in [(1, false), (3, true)] {
            let source = codestream(
                (256, 128),
                components,
                mct,
                high_throughput,
                Some((64, 64)),
                |x, y| x < 64 && y < 64,
            );
            let raised =
                with_qcd_exponents(&source, coarse_bands_raised(exponent_of_24_bits(&source)));
            let label = alloc::format!("{coder} x{components} tiled, one noisy tile");
            for parallelism in [CpuDecodeParallelism::Serial, CpuDecodeParallelism::Auto] {
                assert_eq!(
                    integer_switches_with(&raised, parallelism).0,
                    usize::from(components),
                    "{label} {parallelism:?}"
                );
            }
            assert_matches_integer_decode(&raised, &label);
            if mct {
                assert_wide_samples_decode_like_the_integer_transforms(&raised, (3, 1), &label);
            }
        }
    }
}

/// Random odd coefficients of four 5/3 levels of the image, each near the
/// largest magnitude its band takes for 20-bit samples with `guard_bits`
/// guard bits: with one, 20 bits in LL, 21 in HL and LH, 22 in HH, and a
/// bit more in each for every guard bit more, up to 24 in HH. They are
/// integers `f32` holds, but their inverse transform passes 2^24.
fn crafted_dwt(state: &mut u32, guard_bits: u8) -> J2kForwardDwt53Output {
    let extra = u32::from(guard_bits) - 1;
    let mut coefficients = |count: u32, bits: u32| -> Vec<f32> {
        (0..count)
            .map(|_| {
                *state ^= *state << 13;
                *state ^= *state >> 17;
                *state ^= *state << 5;
                let magnitude = (1 << (bits - 1)) | (*state & ((1 << (bits - 1)) - 1)) | 1;
                #[expect(clippy::cast_precision_loss, reason = "magnitudes of at most 22 bits")]
                let magnitude = magnitude as f32;
                if *state & (1 << 31) == 0 {
                    magnitude
                } else {
                    -magnitude
                }
            })
            .collect()
    };
    let mut sizes = Vec::new();
    let (mut width, mut height) = (WIDTH, HEIGHT);
    for _ in 0..4 {
        sizes.push((width, height));
        (width, height) = (width.div_ceil(2), height.div_ceil(2));
    }
    let levels = sizes
        .iter()
        .rev()
        .map(|&(width, height)| {
            let (low_width, low_height) = (width.div_ceil(2), height.div_ceil(2));
            let (high_width, high_height) = (width / 2, height / 2);
            J2kForwardDwt53Level {
                hl: coefficients(high_width * low_height, 21 + extra),
                lh: coefficients(low_width * high_height, 21 + extra),
                hh: coefficients(high_width * high_height, 22 + extra),
                width,
                height,
                low_width,
                low_height,
                high_width,
                high_height,
            }
        })
        .collect();
    J2kForwardDwt53Output {
        ll: coefficients(width * height, 20 + extra),
        ll_width: width,
        ll_height: height,
        levels,
    }
}

/// A 20-bit stream of `components` components of [`crafted_dwt`]
/// coefficients for `guard_bits` guard bits, with the RCT when `mct`.
pub(super) fn crafted_codestream(
    high_throughput: bool,
    components: u16,
    mct: bool,
    guard_bits: u8,
) -> Vec<u8> {
    let mut state = 0x9e37_79b9_u32;
    let image = PrecomputedHtj2k53Image {
        width: WIDTH,
        height: HEIGHT,
        bit_depth: 20,
        signed: false,
        components: (0..components)
            .map(|_| PrecomputedHtj2k53Component {
                x_rsiz: 1,
                y_rsiz: 1,
                dwt: crafted_dwt(&mut state, guard_bits),
            })
            .collect(),
    };
    let options = EncodeOptions {
        num_decomposition_levels: 4,
        reversible: true,
        use_ht_block_coding: high_throughput,
        use_mct: mct,
        guard_bits,
        validate_high_throughput_codestream: false,
        ..EncodeOptions::default()
    };
    if high_throughput {
        encode_precomputed_htj2k_53_with_mct(&image, &options, mct)
    } else {
        encode_precomputed_j2k_53_with_mct(&image, &options, mct)
    }
    .expect("encode crafted coefficients")
}

#[test]
fn crafted_coefficients_past_the_f32_range_take_the_integer_transforms() {
    for high_throughput in [false, true] {
        for (components, mct) in [(1_u16, false), (3, true)] {
            let label = alloc::format!(
                "{} x{components} crafted",
                if high_throughput { "HT" } else { "classic" }
            );
            let bytes = crafted_codestream(high_throughput, components, mct, 1);
            assert_eq!(
                integer_switches(&bytes),
                (usize::from(components), usize::from(mct)),
                "{label}"
            );
            assert_matches_integer_decode(&bytes, &label);
        }
    }
}
