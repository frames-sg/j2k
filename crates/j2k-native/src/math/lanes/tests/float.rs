// SPDX-License-Identifier: MIT OR Apache-2.0

//! `f32x8` against plain loops over arrays.

use super::common::{assert_bits, assert_same, every_level, hard_sums, numbers, panics, vectors};
use crate::math::lanes::{f32x8, simd_lift_mirror, simd_lift_predict, simd_lift_update, Simd};
use std::array::from_fn;
use std::prelude::rust_2021::*;
use std::vec;

const COUNT: [f32; 8] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
const NEXT: [f32; 8] = [8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0];

fn load<S: Simd>(simd: S, lanes: [f32; 8]) -> f32x8<S> {
    f32x8::from_slice(simd, &lanes)
}

fn stored<S: Simd>(vector: f32x8<S>) -> [f32; 8] {
    let mut lanes = [0.0; 8];
    vector.store(&mut lanes);
    lanes
}

/// Vectors with special numbers, each with one of `others` as its partner.
fn pairs() -> Vec<([f32; 8], [f32; 8])> {
    let vectors = vectors(&numbers(), 2000);
    let mut pairs = Vec::new();
    for distance in [0, 1, 2, 5, 17, 40] {
        for (i, a) in vectors.iter().enumerate() {
            let mut b = vectors[(i + distance) % vectors.len()];
            b.rotate_left(distance % 8);
            pairs.push((*a, b));
        }
    }
    pairs
}

#[test]
fn layout_is_that_of_the_vector() {
    fn check<S: Simd>(_: S) {
        assert_eq!(align_of::<f32x8<S>>(), 32);
        assert_eq!(size_of::<f32x8<S>>(), 32);
    }
    every_level!(simd => check(simd));
}

#[test]
fn loads_and_stores_keep_all_bits() {
    fn check<S: Simd>(simd: S) {
        let nans = crate::math::lanes::tests::common::NANS.map(f32::from_bits);
        for lanes in vectors(&nans, 100) {
            assert_bits(stored(load(simd, lanes)), lanes);
        }
        assert_bits(stored(f32x8::splat(simd, -0.0)), [-0.0; 8]);

        let mut longer = [9.0; 10];
        load(simd, COUNT).store(&mut longer);
        assert_eq!(longer, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 9.0, 9.0]);
    }
    every_level!(simd => check(simd));
}

#[test]
fn wrong_lengths_panic() {
    fn check<S: Simd>(simd: S) {
        for length in [0, 7, 9, 16] {
            assert!(panics(|| f32x8::from_slice(simd, &[0.0; 16][..length])));
        }
        for length in [0, 7] {
            let vector = f32x8::splat(simd, 1.0);
            assert!(panics(|| vector.store(&mut [0.0; 16][..length])));
        }
    }
    every_level!(simd => check(simd));
}

#[test]
fn arithmetic() {
    fn check<S: Simd>(simd: S) {
        for (a, b) in pairs() {
            let (x, y, scalar) = (load(simd, a), load(simd, b), b[3]);
            assert_same(stored(x + y), from_fn(|i| a[i] + b[i]));
            assert_same(stored(x - y), from_fn(|i| a[i] - b[i]));
            assert_same(stored(x * y), from_fn(|i| a[i] * b[i]));
            assert_same(stored(x + scalar), a.map(|a| a + scalar));
            assert_same(stored(x * scalar), a.map(|a| a * scalar));

            let mut z = x;
            z += y;
            assert_same(stored(z), from_fn(|i| a[i] + b[i]));
            z = x;
            z -= y;
            assert_same(stored(z), from_fn(|i| a[i] - b[i]));
            z = x;
            z *= scalar;
            assert_same(stored(z), a.map(|a| a * scalar));
            z = x;
            z /= scalar;
            assert_same(stored(z), a.map(|a| a / scalar));
        }
    }
    every_level!(simd => check(simd));
}

#[test]
fn mul_add_rounds_once() {
    fn check<S: Simd>(simd: S) {
        let check = |a: [f32; 8], b: [f32; 8], c: [f32; 8]| {
            let sum = load(simd, a).mul_add(load(simd, b), load(simd, c));
            assert_same(stored(sum), from_fn(|i| a[i].mul_add(b[i], c[i])));
        };
        for sums in hard_sums().as_chunks::<8>().0 {
            check(sums.map(|s| s[0]), sums.map(|s| s[1]), sums.map(|s| s[2]));
        }
        for (a, b) in pairs() {
            check(a, b, from_fn(|i| a[7 - i]));
            check(a, b, from_fn(|i| -(a[i] * b[i])));
        }
        let mut random = crate::math::lanes::tests::common::Random::new();
        for _ in 0..20_000 {
            let [a, b, c] = from_fn(|_| from_fn(|_| random.near_one(20)));
            check(a, b, c);
        }
    }
    every_level!(simd => check(simd));
}

#[test]
fn floor() {
    fn check<S: Simd>(simd: S) {
        for lanes in vectors(&numbers(), 10_000) {
            assert_same(stored(load(simd, lanes).floor()), lanes.map(f32::floor));
        }
        assert!(stored(f32x8::splat(simd, f32::NAN).floor())[7].is_nan());
    }
    every_level!(simd => check(simd));
}

#[test]
fn min_and_max_of_numbers() {
    fn check<S: Simd>(simd: S) {
        for (mut a, mut b) in pairs() {
            for x in a.iter_mut().chain(&mut b).filter(|x| x.is_nan()) {
                *x = 1.0;
            }
            // As numbers: the two zeros are equal, and either may come out.
            let (x, y) = (load(simd, a), load(simd, b));
            assert_eq!(stored(x.min(y)), from_fn(|i| a[i].min(b[i])));
            assert_eq!(stored(x.max(y)), from_fn(|i| a[i].max(b[i])));
        }
    }
    every_level!(simd => check(simd));
}

#[test]
fn moves_between_lanes() {
    fn slides<S: Simd, const N: usize>(a: [f32; 8], b: [f32; 8], simd: S) {
        let both = [a, b].concat();
        let slid = load(simd, a).slide::<N>(load(simd, b));
        assert_bits(stored(slid), from_fn(|i| both[i + N]));
    }
    fn check<S: Simd>(simd: S) {
        let nans = crate::math::lanes::tests::common::NANS.map(f32::from_bits);
        let mut inputs = vec![(COUNT, NEXT)];
        inputs.extend(vectors(&nans, 100).windows(2).map(|w| (w[0], w[1])));
        for (a, b) in inputs {
            slides::<S, 0>(a, b, simd);
            slides::<S, 1>(a, b, simd);
            slides::<S, 2>(a, b, simd);
            slides::<S, 3>(a, b, simd);
            slides::<S, 4>(a, b, simd);
            slides::<S, 5>(a, b, simd);
            slides::<S, 6>(a, b, simd);
            slides::<S, 7>(a, b, simd);
            slides::<S, 8>(a, b, simd);

            let (x, y) = (load(simd, a), load(simd, b));
            let zipped = [a[0], b[0], a[1], b[1], a[2], b[2], a[3], b[3]];
            assert_bits(stored(x.zip_low(y)), zipped);
            let zipped = [a[4], b[4], a[5], b[5], a[6], b[6], a[7], b[7]];
            assert_bits(stored(x.zip_high(y)), zipped);
            let (even, odd) = x.deinterleave(y);
            assert_bits(
                stored(even),
                [a[0], a[2], a[4], a[6], b[0], b[2], b[4], b[6]],
            );
            assert_bits(
                stored(odd),
                [a[1], a[3], a[5], a[7], b[1], b[3], b[5], b[7]],
            );
        }
    }
    every_level!(simd => check(simd));
}

#[test]
fn lifting_steps() {
    fn check<S: Simd>(simd: S) {
        let mut random = crate::math::lanes::tests::common::Random::new();
        for _ in 0..10_000 {
            let inputs: [[f32; 8]; 4] = from_fn(|_| from_fn(|_| random.near_one(8)));
            let [band, next, other, factor] = inputs;
            let both = [band, next].concat();
            let [x, y, z, k] = inputs.map(|lanes| load(simd, lanes));

            let predicted = from_fn(|i| (band[i] + both[i + 1]).mul_add(factor[i], other[i]));
            assert_bits(stored(simd_lift_predict(x, y, z, k)), predicted);
            let updated = from_fn(|i| (both[i + 7] + next[i]).mul_add(factor[i], other[i]));
            assert_bits(stored(simd_lift_update(x, y, z, k)), updated);
            assert_bits(stored(simd_lift_mirror(x)), from_fn(|i| band[(i + 1) % 8]));
        }
    }
    every_level!(simd => check(simd));
}
