// SPDX-License-Identifier: MIT OR Apache-2.0

//! The scalar functions against the standard library. In a build with `std` some of them are the
//! methods of the standard library, so the builds without it are the ones that matter here.

use super::common::{hard_sums, numbers, same, Random};
use crate::math::lanes::{
    floor_f32, floor_half_sum_f32, log2_f32, mul_add, pow2i, round_f32, round_ties_even_then_add,
};
use std::prelude::rust_2021::*;
use std::vec;

#[track_caller]
fn assert_same(actual: f32, expected: f32, input: f32) {
    assert!(
        same(actual, expected),
        "{actual:?} instead of {expected:?} for {input:?}"
    );
}

fn check_rounding(x: f32) {
    assert_same(floor_f32(x), x.floor(), x);
    assert_same(round_f32(x), x.round(), x);
    // Adding -0 changes nothing, not even the sign of a zero.
    assert_same(round_ties_even_then_add(x, -0.0), x.round_ties_even(), x);
}

#[test]
fn rounding_with_every_exponent() {
    let mut random = Random::new();
    for exponent in 0..=0xff_u32 {
        let mut fractions = vec![0, 1, 2, 3, 0x7f_ffff, 0x7f_fffe, 0x7f_fffd];
        // One bit, all bits above it, and all bits below it: the wholes and halves are among these.
        fractions.extend((0..23).flat_map(|bit| {
            let one = 1 << bit;
            [
                one,
                one + 1,
                one - 1,
                0x7f_ffff & !(one - 1),
                0x7f_ffff & !one,
            ]
        }));
        fractions.extend((0..2000).map(|_| random.bits() & 0x7f_ffff));
        for fraction in fractions {
            let x = f32::from_bits(exponent << 23 | fraction);
            check_rounding(x);
            check_rounding(-x);
        }
    }
}

#[test]
fn rounding_of_wholes_and_halves() {
    for quarters in -40_000..=40_000_i32 {
        check_rounding(quarters as f32 / 4.0);
    }
    for x in numbers() {
        check_rounding(x);
    }
    for (x, up, even) in [(0.5, 1.0, 0.0), (1.5, 2.0, 2.0), (2.5, 3.0, 2.0)] {
        assert_same(round_f32(x), up, x);
        assert_same(round_f32(-x), -up, -x);
        assert_same(round_ties_even_then_add(x, 0.25), even + 0.25, x);
    }
}

#[test]
#[ignore = "takes ten seconds in a release build, and far longer in others"]
fn rounding_of_every_f32() {
    for bits in 0..=u32::MAX {
        check_rounding(f32::from_bits(bits));
    }
}

#[test]
fn sum_after_rounding() {
    let mut random = Random::new();
    for _ in 0..100_000 {
        let (x, addend) = (random.near_one(25), random.near_one(25));
        let expected = x.round_ties_even() + addend;
        assert_same(round_ties_even_then_add(x, addend), expected, x);
    }
}

#[test]
fn half_sums() {
    let mut random = Random::new();
    for _ in 0..100_000 {
        let (a, b) = (random.near_one(26), random.near_one(26));
        let sum = a + b;
        assert_same(floor_half_sum_f32(a, b), (sum / 2.0).floor(), a);
    }
    // The sum rounds up to 2^24. In `f64` it would not, and the result would be one less.
    assert_same(floor_half_sum_f32(16_777_216.0, -0.5), 8_388_608.0, -0.5);
    assert_same(floor_half_sum_f32(-3.0, 0.0), -2.0, -3.0);
    assert_same(floor_half_sum_f32(-0.0, -0.0), -0.0, -0.0);
}

#[test]
fn mul_add_rounds_once() {
    let check = |a: f32, b: f32, c: f32| {
        let (sum, expected) = (mul_add(a, b, c), a.mul_add(b, c));
        assert!(
            same(sum, expected),
            "{a:?} * {b:?} + {c:?}: {sum:?}, not {expected:?}"
        );
    };

    let sums = hard_sums();
    let twice = |&[a, b, c]: &[f32; 3]| (f64::from(a) * f64::from(b) + f64::from(c)) as f32;
    let hard = sums
        .iter()
        .filter(|s| !same(twice(s), s[0].mul_add(s[1], s[2])));
    assert!(hard.count() > 1000, "too few sums tell the two apart");
    for [a, b, c] in sums {
        check(a, b, c);
    }

    let numbers = numbers();
    for a in &numbers {
        for b in &numbers {
            for c in [
                0.0,
                -0.0,
                1.0,
                -a * b,
                *a,
                -b,
                f32::NEG_INFINITY,
                f32::MIN_POSITIVE,
            ] {
                check(*a, *b, c);
            }
        }
    }

    let mut random = Random::new();
    for _ in 0..1_000_000 {
        check(random.any(), random.any(), random.any());
        check(
            random.near_one(12),
            random.near_one(12),
            random.near_one(24),
        );
        // Subnormal results
        let tiny = f32::from_bits(random.bits() & 0x81ff_ffff);
        check(
            random.near_one(12) * 1e-19,
            random.near_one(12) * 1e-19,
            tiny,
        );
    }
}

#[test]
fn log2() {
    for n in -149..128 {
        assert_same(log2_f32(pow2i(n)), n as f32, pow2i(n));
    }
    let mut random = Random::new();
    for _ in 0..200_000 {
        let x = random.any().abs();
        let (actual, expected) = (log2_f32(x), x.log2());
        let distance = actual.to_bits().abs_diff(expected.to_bits());
        let allowed = u32::from(cfg!(not(feature = "std")));
        assert!(
            same(actual, expected) || distance <= allowed,
            "log2({x:?}) = {actual:?}"
        );
    }
    assert_same(log2_f32(0.0), f32::NEG_INFINITY, 0.0);
    assert_same(log2_f32(f32::INFINITY), f32::INFINITY, f32::INFINITY);
    assert!(log2_f32(-1.0).is_nan());
}

#[test]
fn powers_of_two() {
    for n in -1000..=1000 {
        let expected = 2_f64.powi(n) as f32;
        assert_eq!(pow2i(n).to_bits(), expected.to_bits(), "2^{n}");
    }
    assert_eq!(pow2i(i32::MIN).to_bits(), 0);
    assert_eq!(pow2i(i32::MAX), f32::INFINITY);
}

#[cfg(not(feature = "simd"))]
#[test]
fn min_and_max() {
    use crate::math::lanes::{max_f32, min_f32};
    for a in numbers() {
        for b in numbers() {
            assert_eq!(min_f32(a, b), a.min(b));
            assert_eq!(max_f32(a, b), a.max(b));
        }
    }
}
