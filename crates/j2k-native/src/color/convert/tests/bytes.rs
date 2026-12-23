// SPDX-License-Identifier: MIT OR Apache-2.0

//! Interleaved bytes against the definition, one sample at a time.

use super::support::{on_best_level, on_every_level, real, Random};
use crate::color::convert::{
    pack_1, pack_2, pack_3, pack_3_block, pack_4, pack_window, Error, Plane, Window,
};
use crate::math::Simd;
use std::prelude::rust_2021::*;
use std::vec;

/// What bytes that must not change are set to.
const UNTOUCHED: u8 = 0xA5;

/// The integer `x` as a byte.
#[expect(
    clippy::cast_possible_truncation,
    reason = "`x` is an integer from 0 to 255"
)]
#[expect(clippy::cast_sign_loss, reason = "`x` is an integer from 0 to 255")]
fn exact(x: f32) -> u8 {
    assert!((0.0..=255.0).contains(&x) && x.fract() == 0.0);
    x as u8
}

/// To the nearest integer, halves away from zero, limited to 0 to 255, zero for NaN.
fn literal_round(x: f32) -> u8 {
    if x.is_nan() {
        return 0;
    }
    exact(x.round().clamp(0.0, 255.0))
}

fn literal_byte(x: f32, precision: u8, all_eight: bool) -> u8 {
    if all_eight {
        literal_round(x)
    } else {
        let m = real(2_u64.pow(precision.into()) - 1);
        literal_round(x / m * 255.0)
    }
}

fn literal_window(planes: &[Plane<'_>], window: Window) -> Vec<u8> {
    let all_eight = planes.iter().all(|plane| plane.precision == 8);
    let mut out = Vec::new();
    for y in window.row..window.row + window.height {
        for x in window.column..window.column + window.width {
            for plane in planes {
                let sample = plane.samples[y * window.stride + x];
                out.push(literal_byte(sample, plane.precision, all_eight));
            }
        }
    }
    out
}

fn interleaved(planes: &[Vec<f32>]) -> Vec<u8> {
    (0..planes[0].len())
        .flat_map(|i| planes.iter().map(move |p| literal_round(p[i])))
        .collect()
}

/// The function for `planes.len()` planes of 8 bits.
fn pack<S: Simd>(simd: S, planes: &[Vec<f32>], out: &mut [u8]) -> Result<(), Error> {
    match planes {
        [a] => pack_1(simd, a, out),
        [a, b] => pack_2(simd, [a, b], out),
        [a, b, c] => pack_3(simd, [a, b, c], out),
        [a, b, c, d] => pack_4(simd, [a, b, c, d], out),
        _ => unreachable!(),
    }
}

/// Compares the first bytes with `want` and checks that the others are untouched.
#[track_caller]
fn assert_written(out: &[u8], want: &[u8], what: impl std::fmt::Debug) {
    assert_eq!(&out[..want.len()], want, "{what:?}");
    assert!(
        out[want.len()..].iter().all(|byte| *byte == UNTOUCHED),
        "{what:?}: too much"
    );
}

#[test]
fn whole_planes_all_lengths() {
    let mut random = Random(5);
    for count in 1..=4 {
        for len in (0..=70).chain([127, 128, 129, 1000, 4099]) {
            for spare in [0, 1, 7, 40] {
                let planes: Vec<_> = (0..count).map(|_| random.plane(len, 255.0)).collect();
                let want = interleaved(&planes);
                on_every_level!(|simd| {
                    let mut out = vec![UNTOUCHED; want.len() + spare];
                    pack(simd, &planes, &mut out).unwrap();
                    assert_written(&out, &want, (count, len));
                });
            }
        }
    }
}

/// Every value near a point where the result changes, in every plane and lane.
#[test]
fn whole_planes_near_halves() {
    let mut values = Vec::new();
    for k in -3..260_i16 {
        let half = f32::from(k) + 0.5;
        values.extend([
            half.next_down().next_down(),
            half.next_down(),
            half,
            half.next_up(),
        ]);
        values.extend([f32::from(k), f32::from(k).next_down()]);
    }
    for shift in 0..16 {
        values.rotate_left(1);
        for count in 1..=4 {
            let planes: Vec<_> = (0..count)
                .map(|plane| {
                    let mut values = values.clone();
                    values.rotate_left(100 * plane);
                    values
                })
                .collect();
            let want = interleaved(&planes);
            on_every_level!(|simd| {
                let mut out = vec![UNTOUCHED; want.len()];
                pack(simd, &planes, &mut out).unwrap();
                assert_written(&out, &want, (count, shift));
                if let [a, b, c] = &planes[..] {
                    let size = out.len() / 24 * 24;
                    out.fill(UNTOUCHED);
                    pack_blocks(simd, [a, b, c], &mut out[..size]);
                    assert_written(&out, &want[..size], ("blocks", shift));
                }
            });
        }
    }
}

/// All 2^32 values. `cargo test --release -- --ignored`
#[test]
#[ignore = "takes a while"]
fn every_number() {
    const BLOCK: usize = 1 << 16;
    let threads = 6;
    std::thread::scope(|scope| {
        for thread in 0..threads {
            scope.spawn(move || {
                for block in (thread..1 << 16).step_by(threads) {
                    let bits =
                        (block * BLOCK..(block + 1) * BLOCK).map(|i| u32::try_from(i).unwrap());
                    let values: Vec<f32> = bits.map(f32::from_bits).collect();
                    let want: Vec<u8> = values.iter().map(|x| literal_round(*x)).collect();
                    let planes = [&values[..]; 3];
                    let grey = [Plane {
                        samples: &values,
                        precision: 8,
                    }; 5];
                    let window = Window {
                        column: 0,
                        row: 0,
                        width: BLOCK,
                        height: 1,
                        stride: BLOCK,
                    };
                    let mut out = vec![0; 5 * BLOCK];
                    on_best_level!(simd => pack_3(simd, planes, &mut out)).unwrap();
                    let same = out
                        .chunks(3)
                        .zip(&want)
                        .all(|(got, want)| got == [*want; 3]);
                    assert!(same, "three planes, block {block}");
                    out.fill(UNTOUCHED);
                    on_best_level!(simd => pack_blocks(simd, planes, &mut out[..3 * BLOCK]));
                    let same = out
                        .chunks(3)
                        .zip(&want)
                        .all(|(got, want)| got == [*want; 3]);
                    assert!(same, "blocks of three planes, block {block}");
                    on_best_level!(simd => pack_1(simd, &values, &mut out)).unwrap();
                    assert!(out[..BLOCK] == want[..], "one plane, block {block}");
                    on_best_level!(simd => pack_window(simd, &grey, window, &mut out)).unwrap();
                    let same = out
                        .chunks(5)
                        .zip(&want)
                        .all(|(got, want)| got == [*want; 5]);
                    assert!(same, "five planes, block {block}");
                }
            });
        }
    });
}

/// `pack_3` in blocks of eight pixels. A rest is left out.
#[inline]
fn pack_blocks<S: Simd>(simd: S, planes: [&[f32]; 3], out: &mut [u8]) {
    for (i, out) in out.as_chunks_mut::<24>().0.iter_mut().enumerate() {
        let block: [[f32; 8]; 3] = planes.map(|plane| plane[8 * i..][..8].try_into().unwrap());
        #[cfg(feature = "simd")]
        let block = block.map(|plane| fearless_simd::SimdInto::simd_into(plane, simd));
        pack_3_block(simd, block, out);
    }
}

#[test]
fn block_of_eight_pixels() {
    let mut random = Random(6);
    let planes: Vec<_> = (0..3).map(|_| random.plane(40_000, 255.0)).collect();
    let want = interleaved(&planes);
    on_every_level!(|simd| {
        let mut out = vec![UNTOUCHED; want.len()];
        pack_blocks(simd, [&planes[0], &planes[1], &planes[2]], &mut out);
        assert_written(&out, &want, "blocks");
    });
}

fn random_window(random: &mut Random) -> Window {
    let (width, height) = (random.below(40), random.below(6));
    let column = [0, random.below(20)][random.below(2)];
    let gap = [0, random.below(20)][random.below(2)];
    Window {
        column,
        row: random.below(4),
        width,
        height,
        stride: column + width + gap,
    }
}

/// Windows of 1 to 7 planes, of 8 bits and of any precision.
#[test]
fn windows() {
    let mut random = Random(7);
    for round in 0..6000 {
        let count = 1 + random.below(7);
        let window = random_window(&mut random);
        // The last row may end with the window.
        let rows = window.row + window.height;
        let missing = window.stride - window.column - window.width;
        let len = (rows * window.stride).saturating_sub(missing) + random.below(3);
        let precisions: Vec<u8> = (0..count)
            .map(|_| match round % 3 {
                0 => 8,
                1 => random.precision(1),
                _ => [8, 8, 10][random.below(3)],
            })
            .collect();
        let samples: Vec<_> = precisions
            .iter()
            .map(|precision| random.plane(len, real(2_u64.pow((*precision).into()))))
            .collect();
        let planes: Vec<_> = samples
            .iter()
            .zip(&precisions)
            .map(|(samples, precision)| Plane {
                samples,
                precision: *precision,
            })
            .collect();
        let want = literal_window(&planes, window);
        on_every_level!(|simd| {
            let mut out = vec![UNTOUCHED; want.len() + 5];
            pack_window(simd, &planes, window, &mut out).unwrap();
            assert_written(&out, &want, (window, &precisions));
        });
    }
}

/// Every precision over its range, ties included.
#[test]
fn all_precisions() {
    let mut random = Random(8);
    for precision in 1..=38_u8 {
        let top = real(2_u64.pow(precision.into()) - 1);
        let ties = (0..=255).map(|k| (real(k) + 0.5) / 255.0 * top);
        let samples: Vec<f32> = ties.chain(random.plane(1000, top)).collect();
        // The second plane makes the 8 bits of the first a precision like any other.
        let planes = [
            Plane {
                samples: &samples,
                precision,
            },
            Plane {
                samples: &samples,
                precision: 9,
            },
        ];
        let width = samples.len();
        let window = Window {
            column: 0,
            row: 0,
            width,
            height: 1,
            stride: width,
        };
        let want = literal_window(&planes, window);
        on_every_level!(|simd| {
            let mut out = vec![UNTOUCHED; want.len()];
            pack_window(simd, &planes, window, &mut out).unwrap();
            assert_written(&out, &want, precision);
        });
    }
}

#[test]
fn most_planes() {
    let samples = [1.0, 2.0, 300.0];
    let window = Window {
        column: 1,
        row: 0,
        width: 2,
        height: 1,
        stride: 3,
    };
    let planes = vec![
        Plane {
            samples: &samples,
            precision: 8
        };
        16_385
    ];
    on_every_level!(|simd| {
        let mut out = vec![UNTOUCHED; 2 * 16_385];
        assert_eq!(
            pack_window(simd, &planes, window, &mut out),
            Err(Error::PlaneCount)
        );
        assert_eq!(
            pack_window(simd, &[], window, &mut out),
            Err(Error::PlaneCount)
        );
        assert_written(&out, &[], "nothing");
        pack_window(simd, &planes[1..], window, &mut out).unwrap();
        let want = [vec![2; 16_384], vec![255; 16_384]].concat();
        assert_written(&out, &want, "all");
    });
}

/// Windows without samples need no planes of any length, and write nothing.
#[test]
fn empty_windows() {
    let planes = [Plane {
        samples: &[],
        precision: 8,
    }];
    on_every_level!(|simd| {
        for (width, height, stride) in [
            (0, 0, 0),
            (0, 5, 0),
            (0, usize::MAX, 9),
            (7, 0, 7),
            (usize::MAX, 0, usize::MAX),
        ] {
            for row in [0, 3, usize::MAX] {
                let window = Window {
                    column: 0,
                    row,
                    width,
                    height,
                    stride,
                };
                assert_eq!(
                    pack_window(simd, &planes, window, &mut []),
                    Ok(()),
                    "{window:?}"
                );
            }
        }
    });
}

#[test]
fn errors_of_whole_planes_write_nothing() {
    on_every_level!(|simd| {
        for count in 1..=4 {
            let planes = vec![vec![7.0; 21]; count];
            let mut out = vec![UNTOUCHED; 21 * count - 1];
            assert_eq!(pack(simd, &planes, &mut out), Err(Error::OutputTooShort));
            assert_written(&out, &[], "short output");
            let mut out = vec![UNTOUCHED; 30 * count];
            for wrong in (0..count).filter(|_| count > 1) {
                for len in [0, 20, 22] {
                    let mut planes = planes.clone();
                    planes[wrong] = vec![7.0; len];
                    assert_eq!(pack(simd, &planes, &mut out), Err(Error::LengthMismatch));
                    assert_written(&out, &[], "plane of another length");
                }
            }
        }
    });
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one list of wrong windows and planes"
)]
fn errors_of_windows_write_nothing() {
    let good = Window {
        column: 2,
        row: 1,
        width: 5,
        height: 3,
        stride: 10,
    };
    let samples = [7.0; 37];
    let huge = usize::MAX;
    let windows = [
        (Window { stride: 6, ..good }, Error::InvalidWindow),
        (Window { stride: 0, ..good }, Error::InvalidWindow),
        (Window { column: 6, ..good }, Error::InvalidWindow),
        (Window { width: 9, ..good }, Error::InvalidWindow),
        (
            Window {
                width: huge,
                ..good
            },
            Error::InvalidWindow,
        ),
        (
            Window {
                column: huge,
                ..good
            },
            Error::InvalidWindow,
        ),
        (
            Window {
                column: 11,
                width: 0,
                ..good
            },
            Error::InvalidWindow,
        ),
        (Window { row: 2, ..good }, Error::PlaneTooShort),
        (Window { height: 4, ..good }, Error::PlaneTooShort),
        (Window { column: 3, ..good }, Error::PlaneTooShort),
        (Window { row: huge, ..good }, Error::PlaneTooShort),
        (
            Window {
                height: huge,
                ..good
            },
            Error::PlaneTooShort,
        ),
        (
            Window {
                row: huge,
                height: huge,
                ..good
            },
            Error::PlaneTooShort,
        ),
        (
            Window {
                stride: huge,
                ..good
            },
            Error::PlaneTooShort,
        ),
        (
            Window {
                stride: huge / 2,
                ..good
            },
            Error::PlaneTooShort,
        ),
        (
            Window {
                width: huge - 2,
                stride: huge,
                ..good
            },
            Error::PlaneTooShort,
        ),
    ];
    on_every_level!(|simd| {
        for precisions in [&[8][..], &[8; 3], &[8, 10, 8], &[8; 6]] {
            let planes: Vec<_> = precisions
                .iter()
                .map(|precision| Plane {
                    samples: &samples,
                    precision: *precision,
                })
                .collect();
            let size = 15 * planes.len();
            let mut out = vec![UNTOUCHED; size + 100];
            for (window, want) in windows {
                assert_eq!(
                    pack_window(simd, &planes, window, &mut out),
                    Err(want),
                    "{window:?}"
                );
            }
            let short = &mut out[..size - 1];
            assert_eq!(
                pack_window(simd, &planes, good, short),
                Err(Error::OutputTooShort)
            );
            for (i, precision) in [0, 39, 64, 255].into_iter().enumerate() {
                let mut planes = planes.clone();
                let wrong = i % planes.len();
                planes[wrong].precision = precision;
                assert_eq!(
                    pack_window(simd, &planes, good, &mut out),
                    Err(Error::Precision)
                );
            }
            if planes.len() > 1 {
                let mut planes = planes.clone();
                planes[1].samples = &samples[..36];
                assert_eq!(
                    pack_window(simd, &planes, good, &mut out),
                    Err(Error::LengthMismatch)
                );
            }
            assert_written(&out, &[], "errors");
            pack_window(simd, &planes, good, &mut out[..size]).unwrap();
            assert_written(&out, &literal_window(&planes, good), "no error");
        }
    });
}
