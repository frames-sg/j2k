// SPDX-License-Identifier: MIT OR Apache-2.0

//! `i32x8` against plain loops over arrays.

use super::common::{every_level, panics, Random};
use crate::math::lanes::{f32x8, i32x8, Simd};
use std::array::from_fn;
use std::prelude::rust_2021::*;
use std::vec;

fn load<S: Simd>(simd: S, lanes: [i32; 8]) -> i32x8<S> {
    i32x8::from_bits(simd, &lanes.map(|x| f32::from_bits(x.cast_unsigned())))
}

fn stored<S: Simd>(vector: i32x8<S>) -> [i32; 8] {
    let mut lanes = [0.0; 8];
    vector.store_bits(&mut lanes);
    lanes.map(|x| x.to_bits().cast_signed())
}

fn floats<S: Simd>(vector: f32x8<S>) -> [f32; 8] {
    let mut lanes = [0.0; 8];
    vector.store(&mut lanes);
    lanes
}

/// Numbers next to overflow, next to the limits of `f32`, and random ones.
fn inputs() -> Vec<[i32; 8]> {
    let mut lanes = vec![0, 1, 2, i32::MAX, i32::MAX - 1, i32::MIN + 1, i32::MIN + 2];
    for exponent in [15, 23, 24, 25, 26, 30] {
        for offset in -4..=4 {
            lanes.push((1 << exponent) + offset);
            lanes.push(offset - (1 << exponent));
            lanes.push(3 * (1 << exponent.min(29)) + offset);
        }
    }
    lanes.extend(crate::math::lanes::tests::common::NANS.map(u32::cast_signed));
    lanes.extend([i32::MIN; 3]);
    let mut random = Random::new();
    lanes.resize_with(8 * 4000, || random.bits().cast_signed());
    lanes.as_chunks().0.to_vec()
}

#[test]
fn layout_is_that_of_the_vector() {
    fn check<S: Simd>(_: S) {
        assert_eq!(align_of::<i32x8<S>>(), 32);
        assert_eq!(size_of::<i32x8<S>>(), 32);
    }
    every_level!(simd => check(simd));
}

#[test]
fn bits_survive() {
    fn check<S: Simd>(simd: S) {
        for lanes in inputs() {
            assert_eq!(stored(load(simd, lanes)), lanes);
        }
        assert_eq!(stored(i32x8::splat(simd, -5)), [-5; 8]);

        // Only the first eight places count.
        let long = [f32::from_bits(0xff80_0001); 11];
        let mut copy = [0.5; 11];
        i32x8::from_bits(simd, &long).store_bits(&mut copy);
        assert!(copy[..8].iter().all(|x| x.to_bits() == 0xff80_0001));
        assert_eq!(copy[8..], [0.5; 3]);
    }
    every_level!(simd => check(simd));
}

#[test]
fn short_slices_panic() {
    fn check<S: Simd>(simd: S) {
        for length in [0, 1, 7] {
            assert!(panics(|| i32x8::from_bits(simd, &[0.0; 8][..length])));
            assert!(panics(|| i32x8::from_values(simd, &[0.0; 8][..length])));
            let vector = i32x8::splat(simd, 1);
            assert!(panics(|| vector.store_bits(&mut [0.0; 8][..length])));
        }
    }
    every_level!(simd => check(simd));
}

#[test]
fn conversions() {
    fn check<S: Simd>(simd: S) {
        for lanes in inputs() {
            let converted = floats(load(simd, lanes).to_f32());
            assert_eq!(converted, lanes.map(|x| x as f32));

            let whole = lanes.map(|x| x % ((1 << 24) + 1));
            let mut values = [0.5; 9];
            values[..8].copy_from_slice(&whole.map(|x| x as f32));
            assert_eq!(stored(i32x8::from_values(simd, &values)), whole);
        }
        let limit = 1 << 24;
        let limits = [limit, -limit, limit - 1, 1 - limit, 0, 0, 1, -1];
        let mut values = limits.map(|x| x as f32);
        values[5] = -0.0;
        assert_eq!(stored(i32x8::from_values(simd, &values)), limits);
    }
    every_level!(simd => check(simd));
}

#[test]
fn arithmetic_wraps() {
    fn check<S: Simd>(simd: S) {
        let inputs = inputs();
        for (i, a) in inputs.iter().enumerate() {
            for b in [i, (i + 1) % inputs.len(), 0, 1].map(|i| inputs[i]) {
                let (x, y) = (load(simd, *a), load(simd, b));
                assert_eq!(stored(x + y), from_fn(|i| a[i].wrapping_add(b[i])));
                assert_eq!(stored(x - y), from_fn(|i| a[i].wrapping_sub(b[i])));
            }
        }
    }
    every_level!(simd => check(simd));
}

#[test]
fn shifts() {
    fn check<S: Simd>(simd: S) {
        for lanes in inputs() {
            let vector = load(simd, lanes);
            assert_eq!(stored(vector.shr::<0>()), lanes);
            assert_eq!(stored(vector.shr::<1>()), lanes.map(|x| x >> 1));
            assert_eq!(stored(vector.shr::<2>()), lanes.map(|x| x >> 2));
            assert_eq!(stored(vector.shr::<13>()), lanes.map(|x| x >> 13));
            assert_eq!(stored(vector.shr::<31>()), lanes.map(|x| x >> 31));
        }
    }
    every_level!(simd => check(simd));
}

#[test]
fn moves_between_lanes() {
    fn slides<S: Simd, const N: usize>(a: [i32; 8], b: [i32; 8], simd: S) {
        let both = [a, b].concat();
        let slid = load(simd, a).slide::<N>(load(simd, b));
        assert_eq!(stored(slid), from_fn(|i| both[i + N]));
    }
    fn check<S: Simd>(simd: S) {
        for (a, b) in inputs().windows(2).map(|w| (w[0], w[1])) {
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
            assert_eq!(stored(x.zip_low(y)), zipped);
            let zipped = [a[4], b[4], a[5], b[5], a[6], b[6], a[7], b[7]];
            assert_eq!(stored(x.zip_high(y)), zipped);
        }
    }
    every_level!(simd => check(simd));
}
