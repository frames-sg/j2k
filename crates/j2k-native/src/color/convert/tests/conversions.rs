// SPDX-License-Identifier: MIT OR Apache-2.0

//! The two conversions against their formulas, one sample at a time.

use super::support::{on_every_level, real, Random};
use crate::color::convert::{icc_from_lab, rgb_from_sycc, Error, LabAxis, LabParameters};
use std::prelude::rust_2021::*;
use std::vec;

type Planes = [Vec<f32>; 3];

fn slices(planes: &mut Planes) -> [&mut [f32]; 3] {
    planes.each_mut().map(|plane| &mut plane[..])
}

fn random_planes(random: &mut Random, len: usize, bits: u8) -> Planes {
    let top = real(2_u64.pow(bits.into()));
    [(); 3].map(|()| random.plane(len, top))
}

/// Equal bits, except that any NaN is as good as another.
#[track_caller]
fn assert_same(got: &Planes, want: &Planes, what: impl std::fmt::Debug) {
    for (plane, (got, want)) in got.iter().zip(want).enumerate() {
        assert_eq!(got.len(), want.len());
        for (i, (got, want)) in got.iter().zip(want).enumerate() {
            let same = got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan());
            assert!(
                same,
                "{what:?}: plane {plane}, sample {i}: {got:?} instead of {want:?}"
            );
        }
    }
}

/// Applies `f` to one sample of every plane at a time.
fn one_by_one(planes: &Planes, f: impl Fn([f32; 3]) -> [f32; 3]) -> Planes {
    let mut out = planes.clone();
    for i in 0..planes[0].len() {
        let result = f([planes[0][i], planes[1][i], planes[2][i]]);
        for (plane, x) in out.iter_mut().zip(result) {
            plane[i] = x;
        }
    }
    out
}

fn literal_sycc([y, cb, cr]: [f32; 3], depth: u8) -> [f32; 3] {
    let half = real(2_u64.pow(u32::from(depth) - 1));
    let top = real(2_u64.pow(depth.into()) - 1);
    let cb = cb - half;
    let cr = cr - half;
    let r = f32::mul_add(cr, 1.402, y);
    let g = f32::mul_add(cr, -0.714_136, f32::mul_add(cb, -0.344_136, y));
    let b = f32::mul_add(cb, 1.772, y);
    // Adding zero makes the sign of a zero certain.
    [r, g, b].map(|x| x.min(top).max(0.0) + 0.0)
}

#[test]
fn sycc_all_lengths() {
    let mut random = Random(1);
    for len in (0..=70).chain([127, 128, 129, 1000]) {
        for depth in [1, 8, 12, 16, 25, 38] {
            let planes = random_planes(&mut random, len, depth);
            let want = one_by_one(&planes, |x| literal_sycc(x, depth));
            on_every_level!(|simd| {
                let mut got = planes.clone();
                rgb_from_sycc(simd, slices(&mut got), depth).unwrap();
                assert_same(&got, &want, (len, depth));
            });
        }
    }
}

#[test]
fn sycc_all_depths() {
    let mut random = Random(2);
    for depth in 1..=38 {
        let planes = random_planes(&mut random, 4099, depth);
        let want = one_by_one(&planes, |x| literal_sycc(x, depth));
        on_every_level!(|simd| {
            let mut got = planes.clone();
            rgb_from_sycc(simd, slices(&mut got), depth).unwrap();
            assert_same(&got, &want, depth);
        });
    }
}

/// Neutral samples stay as they are, and the primaries have the expected signs.
#[test]
fn sycc_known_colours() {
    on_every_level!(|simd| {
        let mut planes = [
            vec![0.0, 77.0, 255.0, 100.0],
            vec![128.0, 128.0, 128.0, 228.0],
            vec![128.0; 4],
        ];
        rgb_from_sycc(simd, slices(&mut planes), 8).unwrap();
        assert_eq!(planes[0], [0.0, 77.0, 255.0, 100.0]);
        assert_eq!(planes[1][..3], [0.0, 77.0, 255.0]);
        assert!((planes[1][3] - 65.5864).abs() < 1e-4);
        assert_eq!(planes[2], [0.0, 77.0, 255.0, 255.0]);
    });
}

/// `2^k`, with everything from `2^32` on as the largest `u32`.
fn power(k: u8) -> u64 {
    2_u64.pow(k.into()).min(4_294_967_295)
}

fn literal_lab(x: [f32; 3], parameters: LabParameters, precisions: [u8; 3], depth: u8) -> [f32; 3] {
    let LabParameters { l, a, b } = parameters;
    let rl = real(l.range.unwrap_or(100).into());
    let ol = real(l.offset.unwrap_or(0).into());
    let ra = real(a.range.unwrap_or(170).into());
    let oa = real(a.offset.map_or(power(depth - 1), u64::from));
    let rb = real(b.range.unwrap_or(200).into());
    let default = (power(depth - 2) + power(depth - 3)).min(4_294_967_295);
    let ob = real(b.offset.map_or(default, u64::from));

    let full = real((2_u64.pow(depth.into()) - 1).min(4_294_967_295));
    let sl = full / 100.0;
    let s = full / 255.0;

    let n = real(2_u64.pow(precisions[0].into()) - 1);
    let low = -(rl * ol) / n;
    let high = low + rl;
    let new_l = f32::mul_add(x[0], (high - low) / n * sl, low * sl);

    let n = real(2_u64.pow(precisions[1].into()) - 1);
    let low = -(ra * oa) / n;
    let high = low + ra;
    let new_a = f32::mul_add(x[1], (high - low) / n * s, (low + 128.0) * s);

    let n = real(2_u64.pow(precisions[2].into()) - 1);
    let low = -(rb * ob) / n;
    let high = low + rb;
    let new_b = f32::mul_add(x[2], (high - low) / n * s, (low + 128.0) * s);
    [new_l, new_a, new_b]
}

fn random_axis(random: &mut Random) -> LabAxis {
    const VALUES: [u32; 9] = [0, 1, 100, 128, 170, 200, 65_535, 1 << 31, u32::MAX];
    let mut value = || match random.below(4) {
        0 => None,
        1 => Some(VALUES[random.below(9)]),
        _ => Some(u32::try_from(random.next() >> 32).unwrap() >> random.below(32)),
    };
    LabAxis {
        range: value(),
        offset: value(),
    }
}

fn random_parameters(random: &mut Random) -> LabParameters {
    LabParameters {
        l: random_axis(random),
        a: random_axis(random),
        b: random_axis(random),
    }
}

fn check_lab(planes: &Planes, parameters: LabParameters, precisions: [u8; 3], depth: u8) {
    let want = one_by_one(planes, |x| literal_lab(x, parameters, precisions, depth));
    on_every_level!(|simd| {
        let mut got = planes.clone();
        icc_from_lab(simd, slices(&mut got), parameters, precisions, depth).unwrap();
        assert_same(&got, &want, (parameters, precisions, depth));
    });
}

#[test]
fn lab_all_lengths() {
    let mut random = Random(3);
    for len in (0..=70).chain([127, 128, 129, 1000]) {
        for depth in [3, 8, 16, 38] {
            let planes = random_planes(&mut random, len, depth);
            check_lab(&planes, LabParameters::default(), [depth.max(4); 3], depth);
            let precisions = [(); 3].map(|()| random.precision(4));
            check_lab(&planes, random_parameters(&mut random), precisions, depth);
        }
    }
}

#[test]
fn lab_all_depths_and_precisions() {
    let mut random = Random(4);
    for depth in 3..=38 {
        for precision in 4..=38 {
            let planes = random_planes(&mut random, 40, precision);
            check_lab(&planes, LabParameters::default(), [precision; 3], depth);
            for _ in 0..8 {
                let precisions = [(); 3].map(|()| random.precision(4));
                check_lab(&planes, random_parameters(&mut random), precisions, depth);
            }
        }
    }
}

/// The usual encoding with 8 bits: L from 0 to 255 for 0 to 100, a and b from an offset.
#[test]
fn lab_known_values() {
    on_every_level!(|simd| {
        let mut planes = [vec![0.0, 255.0], vec![128.0, 0.0], vec![96.0, 0.0]];
        icc_from_lab(
            simd,
            slices(&mut planes),
            LabParameters::default(),
            [8; 3],
            8,
        )
        .unwrap();
        assert_eq!(planes[0], [0.0, 255.0]);
        // Both offsets stand for zero, which is 128 in the profile's encoding.
        assert!((planes[1][0] - 128.0).abs() < 1e-3 && (planes[2][0] - 128.0).abs() < 1e-3);
        assert!((planes[1][1] - (128.0 - 170.0 * 128.0 / 255.0)).abs() < 1e-3);
        assert!((planes[2][1] - (128.0 - 200.0 * 96.0 / 255.0)).abs() < 1e-3);
    });
}

/// Errors leave the planes alone.
#[test]
fn errors() {
    on_every_level!(|simd| {
        let check = |lens: [usize; 3], want, convert: &dyn Fn([&mut [f32]; 3]) -> _| {
            let mut planes = lens.map(|len| vec![1000.0; len]);
            assert_eq!(convert(slices(&mut planes)), Err(want), "{lens:?}");
            assert_eq!(planes, lens.map(|len| vec![1000.0; len]));
        };
        let defaults = LabParameters::default();
        for lens in [
            [19, 19, 20],
            [19, 20, 19],
            [20, 19, 19],
            [0, 0, 1],
            [1, 0, 0],
        ] {
            check(lens, Error::LengthMismatch, &|p| rgb_from_sycc(simd, p, 8));
            check(lens, Error::LengthMismatch, &|p| {
                icc_from_lab(simd, p, defaults, [8; 3], 8)
            });
        }
        for depth in [0, 39, 64, 65, 128, 255] {
            check([20; 3], Error::BitDepth, &|p| rgb_from_sycc(simd, p, depth));
            check([20; 3], Error::BitDepth, &|p| {
                icc_from_lab(simd, p, defaults, [8; 3], depth)
            });
        }
        for depth in [1, 2] {
            check([20; 3], Error::BitDepth, &|p| {
                icc_from_lab(simd, p, defaults, [8; 3], depth)
            });
        }
        for precision in [0, 1, 3, 39, 64, 255] {
            for plane in 0..3 {
                let mut precisions = [8; 3];
                precisions[plane] = precision;
                check([20; 3], Error::Precision, &|p| {
                    icc_from_lab(simd, p, defaults, precisions, 8)
                });
            }
        }
    });
}
