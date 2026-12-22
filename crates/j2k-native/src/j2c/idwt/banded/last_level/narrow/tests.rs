// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec;
use alloc::vec::Vec;

use super::super::super::super::OPENJPEG_NORMALIZED_HIGH_PASS_F32;
use super::super::super::{filter_2d_banded_from_bands, packed_band_rects, Level2d};
use super::{pack_narrow, pack_narrow_at_level, ADDEND_LIMIT, INPUT_LIMIT};
use crate::j2c::codestream::WaveletTransform;
use crate::j2c::mct::DeferredMct;
use crate::j2c::rect::IntRect;

const SHIFTS: [i16; 3] = [128, 128, 128];

/// The coefficients of each band of a level: `fill(band, index)`.
fn bands(rect: IntRect, fill: impl Fn(usize, usize) -> f32) -> [Vec<f32>; 4] {
    let rects = packed_band_rects(rect);
    core::array::from_fn(|band| {
        let len = rects[band].width() as usize * rects[band].height() as usize;
        (0..len).map(|index| fill(band, index)).collect()
    })
}

/// The `f32` path: the level reconstructed as planes, then the inverse RCT
/// and the standard RGB8 pack, with the level shifts `shifts`.
fn reference(rect: IntRect, components: &[[Vec<f32>; 4]; 3], shifts: [i16; 3]) -> Vec<u8> {
    let samples = rect.width() as usize * rect.height() as usize;
    let mut planes = components.each_ref().map(|bands| {
        let mut plane = vec![0.0; samples];
        filter_2d_banded_from_bands(
            rect,
            bands.each_ref().map(Vec::as_slice),
            &mut plane,
            &mut Vec::new(),
            WaveletTransform::Reversible53,
            OPENJPEG_NORMALIZED_HIGH_PASS_F32,
            false,
        )
        .expect("f32 level");
        plane
    });
    let [r, g, b] = &mut planes;
    DeferredMct::new(WaveletTransform::Reversible53, shifts.map(f32::from), false)
        .transform_chunk((r.as_mut_slice(), g.as_mut_slice(), b.as_mut_slice()));
    let mut output = vec![0; 3 * samples];
    crate::color::pack_rgb8(planes.each_ref().map(Vec::as_slice), &mut output);
    output
}

/// The narrow pack's output at every SIMD level, which must agree, or
/// `None` where it declines the level.
fn narrow(rect: IntRect, components: &[[Vec<f32>; 4]; 3], shifts: [i16; 3]) -> Option<Vec<u8>> {
    let levels = components.each_ref().map(|bands| {
        Level2d::new(
            rect,
            bands.each_ref().map(Vec::as_slice),
            WaveletTransform::Reversible53,
            OPENJPEG_NORMALIZED_HIGH_PASS_F32,
        )
    });
    let pack = |simd_level| {
        let mut output = vec![0xa5; 3 * rect.width() as usize * rect.height() as usize];
        pack_narrow_at_level(&levels, shifts, &mut output, simd_level)
            .expect("narrow pack")
            .then_some(output)
    };
    let mut output = vec![0xa5; 3 * rect.width() as usize * rect.height() as usize];
    let native = pack_narrow(&levels, shifts, &mut output)
        .expect("narrow pack")
        .then_some(output);
    for (index, simd_level) in crate::math::test_levels().into_iter().enumerate() {
        assert_eq!(pack(simd_level), native, "SIMD level {index}");
    }
    native
}

/// Deterministic coefficients within `limit` in magnitude.
fn noise(seed: u32, limit: i16) -> impl Fn(usize, usize) -> f32 {
    move |band, index| {
        let mut state = seed ^ (u32::try_from(band * 1_000_003 + index).expect("index") << 1) | 1;
        for _ in 0..3 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
        }
        let span = 2 * u32::from(limit.unsigned_abs()) + 1;
        f32::from(i16::try_from(state % span).expect("span") - limit)
    }
}

/// The level, its inverse RCT and the pack in 16-bit integers write the
/// bytes of the `f32` path, for random coefficients up to the limit and for
/// the patterns that grow the most, at even and odd sizes.
#[test]
fn narrow_last_level_matches_the_f32_level_rct_and_pack() {
    type Pattern = fn(usize, usize) -> f32;
    let patterns: [(&str, Pattern); 4] = [
        ("max", |_, _| f32::from(INPUT_LIMIT)),
        ("min", |_, _| -f32::from(INPUT_LIMIT)),
        ("alternating", |band, index| {
            if (band + index) % 2 == 0 {
                f32::from(INPUT_LIMIT)
            } else {
                -f32::from(INPUT_LIMIT)
            }
        }),
        ("bands", |band, _| {
            if band % 3 == 0 {
                f32::from(INPUT_LIMIT)
            } else {
                -f32::from(INPUT_LIMIT)
            }
        }),
    ];
    for (width, height) in [(64, 64), (97, 65), (96, 75), (65, 64), (127, 33), (256, 17)] {
        let rect = IntRect::from_xywh(0, 0, width, height);
        for seed in 1..=3 {
            let components =
                [0, 1, 2].map(|component| bands(rect, noise(seed * 7 + component, INPUT_LIMIT)));
            for shifts in [SHIFTS, [0; 3], [-7, 2048, 255]] {
                assert_eq!(
                    narrow(rect, &components, shifts).as_deref(),
                    Some(reference(rect, &components, shifts).as_slice()),
                    "{width}x{height} seed {seed} {shifts:?}"
                );
            }
        }
        for (name, pattern) in patterns {
            let components = [0, 1, 2].map(|component| {
                bands(rect, move |band, index| {
                    if component == 1 {
                        -pattern(band, index)
                    } else {
                        pattern(band, index)
                    }
                })
            });
            assert_eq!(
                narrow(rect, &components, SHIFTS).as_deref(),
                Some(reference(rect, &components, SHIFTS).as_slice()),
                "{width}x{height} {name}"
            );
        }
        // Small coefficients, as 8-bit images have them.
        let components = [0, 1, 2].map(|component| bands(rect, noise(99 + component, 300)));
        assert_eq!(
            narrow(rect, &components, SHIFTS).as_deref(),
            Some(reference(rect, &components, SHIFTS).as_slice()),
        );
    }
}

/// A coefficient past the limit in any band, or a level the path doesn't
/// take, leaves the level to the `f32` path.
#[test]
fn narrow_last_level_declines_large_coefficients_and_other_levels() {
    let rect = IntRect::from_xywh(0, 0, 96, 75);
    for band in 0..4 {
        for (component, value) in [(0, INPUT_LIMIT + 1), (2, -INPUT_LIMIT - 1), (1, i16::MAX)] {
            let mut components = [0, 1, 2].map(|component| bands(rect, noise(5 + component, 100)));
            let last = components[component][band].len() - 1;
            components[component][band][last] = f32::from(value);
            assert_eq!(
                narrow(rect, &components, SHIFTS),
                None,
                "band {band} {value}"
            );
        }
    }
    // Past `i16` the conversion saturates, which the limit also catches.
    let mut components = [0, 1, 2].map(|component| bands(rect, noise(5 + component, 100)));
    components[1][3][0] = 1.0e9;
    assert_eq!(narrow(rect, &components, SHIFTS), None);
    // Odd origins and large level shifts.
    let components = [0, 1, 2].map(|component| bands(rect, noise(5 + component, 100)));
    for odd in [
        IntRect::from_xywh(1, 0, 96, 75),
        IntRect::from_xywh(0, 1, 96, 75),
    ] {
        let components = [0, 1, 2].map(|component| bands(odd, noise(5 + component, 100)));
        assert_eq!(narrow(odd, &components, SHIFTS), None);
    }
    let shift = i16::try_from(ADDEND_LIMIT + 1).expect("shift");
    assert_eq!(narrow(rect, &components, [0, shift, 0]), None);
}

/// With every band within the limit, the largest operand sum and result of
/// one level of the inverse 5/3 transform (bounded as in
/// `reversible_range`), and of the inverse RCT and level shift after it,
/// fit `i16`.
#[test]
fn narrow_limit_keeps_every_value_in_i16() {
    let limit = u64::from(INPUT_LIMIT.unsigned_abs());
    let mut largest = 0;
    // One 1D level: `L - floor((H + H' + 2) / 4)` and
    // `H + floor((E + E') / 2)`.
    let mut lift = |low: u64, high: u64| {
        let even = low + high / 2 + 2;
        let output = low + high + 2;
        largest = largest.max(2 * high + 2).max(2 * even).max(output);
        output
    };
    let rows = lift(limit, limit);
    let columns = lift(rows, rows);
    let sample = columns;
    let chroma_sum = 2 * sample;
    let green = sample + chroma_sum / 4 + 1;
    let shifted = sample + green + u64::from(ADDEND_LIMIT);
    let largest = [largest, chroma_sum, green, shifted]
        .into_iter()
        .max()
        .expect("values");
    assert!(
        largest <= u64::from(i16::MAX.unsigned_abs()),
        "largest {largest}"
    );
}
