// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{lift, rct_fits, sample_bound, F32_EXACT_INTEGER_LIMIT};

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
