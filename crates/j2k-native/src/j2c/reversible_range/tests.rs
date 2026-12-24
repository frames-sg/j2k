// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    lift, rct_fits, sample_bound, sample_bound_within, F32_EXACT_INTEGER_LIMIT, I32_LIFTING_LIMIT,
};

/// The reference 1D inverse 5/3 of T.800 F.3.8 with whole-sample symmetric
/// extension, of interleaved samples whose first index has parity `start`.
fn inverse_53(samples: &[i64], start: usize) -> Vec<i64> {
    let length = samples.len();
    if length == 1 {
        return vec![if start.is_multiple_of(2) {
            samples[0]
        } else {
            samples[0] / 2
        }];
    }
    let period = 2 * (length - 1);
    let at = |values: &[i64], index: isize| {
        let mut index =
            usize::try_from(index.rem_euclid(isize::try_from(period).expect("short signal")))
                .expect("non-negative");
        if index >= length {
            index = period - index;
        }
        values[index]
    };
    let mut out = samples.to_vec();
    for index in (0..length).filter(|index| (index + start).is_multiple_of(2)) {
        let i = isize::try_from(index).expect("short signal");
        out[index] = samples[index] - (at(samples, i - 1) + at(samples, i + 1) + 2).div_euclid(4);
    }
    let even = out.clone();
    for index in (0..length).filter(|index| (index + start) % 2 == 1) {
        let i = isize::try_from(index).expect("short signal");
        out[index] = samples[index] + (at(&even, i - 1) + at(&even, i + 1)).div_euclid(2);
    }
    out
}

/// Every placement of extreme low- and high-pass samples, on every short
/// signal and phase, stays within the bound of [`lift`].
#[test]
fn lift_bounds_every_extreme_signal() {
    let (low, high) = (7_i64, 5_i64);
    for length in 1..=7_usize {
        for signs in 0..(1_u32 << length) {
            for start in 0..2 {
                let samples: Vec<i64> = (0..length)
                    .map(|index| {
                        let magnitude = if (index + start).is_multiple_of(2) {
                            low
                        } else {
                            high
                        };
                        if signs & (1 << index) == 0 {
                            magnitude
                        } else {
                            -magnitude
                        }
                    })
                    .collect();
                let output = inverse_53(&samples, start);
                let mut largest = 0;
                let bound = lift(low.unsigned_abs(), high.unsigned_abs(), &mut largest);
                assert!(
                    output.iter().all(|value| value.unsigned_abs() <= bound),
                    "{samples:?} -> {output:?} above {bound}"
                );
            }
        }
    }
}

#[test]
fn sample_bound_accepts_common_sixteen_bit_headers_and_not_file7s() {
    let bands = |hl: u64, lh: u64, hh: u64| move |_| Ok(Some([hl, lh, hh]));
    // 16-bit lossless with one guard bit and five levels: LL below 2^16,
    // HL and LH below 2^17, HH below 2^18.
    let common = sample_bound(
        (1 << 16) - 1,
        5,
        bands((1 << 17) - 1, (1 << 17) - 1, (1 << 18) - 1),
    )
    .expect("bound");
    assert!(common.is_some_and(|bound| bound < F32_EXACT_INTEGER_LIMIT));
    // The T.803 file7 header: LL below 2^18, HL and LH 2^19, HH 2^20. Its
    // samples fit; the header alone can't show it.
    let file7 = sample_bound(
        (1 << 18) - 1,
        5,
        bands((1 << 19) - 1, (1 << 19) - 1, (1 << 20) - 1),
    )
    .expect("bound");
    assert_eq!(file7, None);
    assert!(rct_fits([1 << 20, 1 << 20, 1 << 20]));
    assert!(!rct_fits([1 << 23, 1 << 23, 1 << 23]));
}

/// A lossless noise image of `components` components, `bits` bits deep.
fn lossless_source(bits: u8, components: u16, mct: bool, levels: u8, guard_bits: u8) -> Vec<u8> {
    let size = 64_u32;
    let mut state = 0x9e37_79b9_u32;
    let bytes_per_sample = if bits <= 8 { 1 } else { 2 };
    let mut pixels = Vec::new();
    for _ in 0..size * size * u32::from(components) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        pixels.extend_from_slice(&(state & ((1 << bits) - 1)).to_le_bytes()[..bytes_per_sample]);
    }
    let options = crate::EncodeOptions {
        num_decomposition_levels: levels,
        reversible: true,
        use_mct: mct,
        guard_bits,
        ..crate::EncodeOptions::default()
    };
    crate::encode(&pixels, size, size, components, bits, false, &options).expect("encode source")
}

/// Whether the image decoder takes any tile of `bytes` with integers or
/// with its data check, which leave the header's proof.
fn cpu_leaves_header_proof(bytes: &[u8]) -> bool {
    let parsed =
        crate::j2c::open_codestream(bytes, &crate::DecodeSettings::default()).expect("parse");
    let tiles = crate::j2c::tile::parse(
        &mut crate::reader::BitCursor::new(parsed.tile_part_bytes),
        &parsed.main_header,
        0,
    )
    .expect("parse tiles");
    tiles
        .iter()
        .any(crate::j2c::decode::decodes_without_header_proof)
}

/// Whether the direct plan builder takes `bytes`, or refuses them for its
/// `f32` transforms; any other error fails the test.
fn plan_takes(bytes: &[u8], components: u16) -> bool {
    let image = crate::Image::new(bytes, &crate::DecodeSettings::default()).expect("image");
    let mut context = crate::DecoderContext::default();
    let result = if components == 1 {
        image
            .build_direct_grayscale_plan_with_context(&mut context)
            .map(drop)
    } else {
        image
            .build_direct_color_plan_with_context(&mut context)
            .map(drop)
    };
    match result {
        Ok(()) => true,
        Err(crate::DecodeError::Decoding(crate::DecodingError::UnsupportedFeature(what)))
            if what == super::PLAN_TRANSFORMS_NOT_EXACT =>
        {
            false
        }
        Err(error) => panic!("unexpected plan error: {error}"),
    }
}

/// The predicate decode plans and the GPU adapters' automatic selection
/// use, and the image decoder's own choice of integers or a data check,
/// agree over a table of headers: sample depths, guard bits, levels,
/// raised exponents, the colour transform, a raised QCC and ROI shifts.
#[test]
fn plans_and_the_image_decoder_agree_on_which_headers_prove_f32_exact() {
    use crate::tests::lifting_mismatch::lifting_mismatch_codestream;
    use j2k_test_support::{
        with_component_exponents, with_component_precision, with_qcd_exponents, with_roi_shift,
    };

    let mut table: Vec<(String, u16, Vec<u8>)> = Vec::new();
    for (components, mct) in [(1, false), (3, true), (3, false)] {
        for bits in [8, 12, 16] {
            for levels in [0, 1, 2, 4, 6] {
                for guard_bits in [1, 2, 7] {
                    let source = lossless_source(bits, components, mct, levels, guard_bits);
                    let label =
                        format!("x{components} mct={mct} {bits}-bit L{levels} G{guard_bits}");
                    for raise in [0, 1, 2, 3, 4, 6, 8] {
                        table.push((
                            format!("{label} +{raise}"),
                            components,
                            with_qcd_exponents(&source, |_, exponent| exponent + raise),
                        ));
                    }
                    if components == 3 {
                        table.push((
                            format!("{label} QCC +4"),
                            components,
                            with_component_exponents(&source, 2, |_, exponent| exponent + 4),
                        ));
                    }
                    for shift in [12, 20, 21, 22, 25] {
                        table.push((
                            format!("{label} ROI {shift}"),
                            components,
                            with_roi_shift(&source, 0, shift),
                        ));
                    }
                    for precision in [20, 21] {
                        table.push((
                            format!("{label} {precision}-bit SIZ"),
                            components,
                            with_component_precision(&source, 0, precision),
                        ));
                    }
                }
            }
        }
    }
    for high_throughput in [false, true] {
        for components in [1, 3] {
            table.push((
                format!("lifting mismatch HT={high_throughput} x{components}"),
                components,
                lifting_mismatch_codestream(high_throughput, 32, components),
            ));
        }
    }

    let (mut taken, mut refused) = (0, 0);
    for (label, components, bytes) in &table {
        let cpu_proves = !cpu_leaves_header_proof(bytes);
        let plan = plan_takes(bytes, *components);
        let image = crate::Image::new(bytes, &crate::DecodeSettings::default()).expect("image");
        let auto = image
            .reversible_transforms_fit_f32()
            .expect("tile headers parse");
        assert_eq!(
            (plan, auto),
            (cpu_proves, cpu_proves),
            "{label}: plan takes {plan}, automatic selection {auto}, image decoder proves {cpu_proves}"
        );
        if plan {
            taken += 1;
        } else {
            refused += 1;
        }
    }
    assert!(
        taken > 100 && refused > 100,
        "{taken} taken, {refused} refused"
    );
}

/// Headers whose lifting passes the `f32` range but stays within `i32`,
/// such as T.803 file7's or one of 24-bit coefficients, lift in `i32`;
/// samples near 2^30, whose sums of two pass `i32`, don't.
#[test]
fn i32_bound_admits_headers_past_the_f32_range() {
    let bands = |hl: u64, lh: u64, hh: u64| move |_| Ok(Some([hl, lh, hh]));
    let within_i32 = |low, levels, band: u64| {
        sample_bound_within(low, levels, bands(band, band, band), I32_LIFTING_LIMIT).expect("bound")
    };
    let file7 = |limit| {
        sample_bound_within(
            (1 << 18) - 1,
            5,
            bands((1 << 19) - 1, (1 << 19) - 1, (1 << 20) - 1),
            limit,
        )
        .expect("bound")
    };
    assert_eq!(file7(F32_EXACT_INTEGER_LIMIT), None);
    assert!(file7(I32_LIFTING_LIMIT).is_some());
    let wide = within_i32((1 << 24) - 1, 5, (1 << 24) - 1);
    assert!(wide.is_some_and(|bound| bound > F32_EXACT_INTEGER_LIMIT && bound < 1 << 31));
    assert!(within_i32(1 << 29, 1, 0).is_some());
    assert_eq!(within_i32(1 << 30, 1, 0), None);
    assert_eq!(within_i32(0, 1, 1 << 30), None);
    // Levels add up: 24-bit bands pass `i32` after enough of them.
    assert_eq!(within_i32((1 << 24) - 1, 32, (1 << 24) - 1), None);
}
