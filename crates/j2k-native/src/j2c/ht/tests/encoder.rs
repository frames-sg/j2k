// SPDX-License-Identifier: MIT OR Apache-2.0

//! The encoder against the literal one, and in round trips.
use super::support::annex_f::{self, Sample};
use super::support::blocks::{code, samples, KINDS};
use super::support::{reference, rounds, Rng};
use crate::j2c::ht::{visit_quads, Block, Decoder, Encoder, Error, Parameters};
use std::prelude::rust_2021::*;
use std::vec;

fn signed(s: &[Sample]) -> Vec<i32> {
    s.iter()
        .map(|&(m, negative)| if negative { -(m as i32) } else { m as i32 })
        .collect()
}

fn sign_magnitude(s: &[Sample]) -> Vec<u32> {
    s.iter()
        .map(|&(m, negative)| m as u32 | u32::from(negative) << 31)
        .collect()
}

/// Lines `gap` further apart than the width, with other values between them.
fn spread<T: Copy>(line: &[T], width: usize, gap: usize, other: T) -> Vec<T> {
    let mut out = vec![];
    for line in line.chunks(width) {
        out.extend_from_slice(line);
        out.extend(std::iter::repeat_n(other, gap));
    }
    out.truncate(out.len() - gap);
    out
}

/// Encodes, compares every byte with the literal encoder, and decodes again.
#[expect(
    clippy::too_many_lines,
    reason = "everything that has to hold for an encoded block"
)]
fn check(
    encoder: &mut Encoder,
    decoder: &mut Decoder,
    rng: &mut Rng,
    s: &[Sample],
    parameters: Parameters,
) {
    let Parameters {
        width: w,
        height: h,
        bitplanes,
        plane,
        passes,
        vertically_causal,
    } = parameters;
    let want = code(
        rng,
        (w, h),
        s,
        bitplanes.into(),
        plane.into(),
        0,
        passes,
        vertically_causal,
        false,
    );
    let gap = rng.below(3) as usize * 3;
    let numbers = spread(&signed(s), w, gap, i32::MIN);
    let words = spread(&sign_magnitude(s), w, gap, u32::MAX);

    // Statistics about quads: what a decoder finds in the segment.
    let mut quads = vec![];
    visit_quads(&parameters, &numbers, w + gap, |q| quads.push(q)).unwrap();
    let seen = reference::decode(&reference::Input {
        width: w,
        height: h,
        missing: want.missing,
        passes: 1,
        cleanup: &want.cleanup,
        refinement: &[],
        vertically_causal,
    });
    let seen = seen.unwrap().quads;
    assert_eq!(quads.len(), seen.len());
    for (i, (q, want)) in quads.iter().zip(&seen).enumerate() {
        let got = [
            q.significance,
            q.largest_exponent,
            q.predictor,
            q.u,
            q.known_bits,
        ];
        assert_eq!(got.map(u32::from), *want, "{parameters:?} quad {i}");
        assert_eq!(q.first_row, i < w.div_ceil(2));
    }

    // With 29 or more missing bit-planes the decoder would leave out refinement passes.
    let refined = passes > 1 && want.missing < 29;
    let got = encoder.encode(&parameters, &words, w + gap).unwrap();
    assert!(
        got.cleanup == want.cleanup,
        "{parameters:?}\n{:x?}\n{:x?}",
        got.cleanup,
        want.cleanup
    );
    let want_refinement = if refined { &want.refinement[..] } else { &[] };
    assert!(got.refinement == want_refinement, "{parameters:?}");
    assert_eq!(got.missing, want.missing);
    assert_eq!(
        got.passes,
        if want_refinement.is_empty() {
            1
        } else {
            passes
        }
    );
    if refined {
        let (refinement, sig_prop) =
            annex_f::refinement(w, h, s, plane.into(), vertically_causal, passes);
        assert_eq!((got.refinement, got.sig_prop), (&refinement[..], sig_prop));
        for end in [got.sig_prop, got.refinement.len()] {
            assert_ne!(got.refinement[..end].last(), Some(&0xFF));
        }
        let pairs = got.refinement.windows(2);
        assert!(pairs.into_iter().all(|p| p[0] != 0xFF || p[1] <= 0x8F));
    } else {
        assert_eq!(got.sig_prop, 0);
    }
    let coded = |m: u64| m >> plane != 0;
    if passes == 1 {
        assert_eq!(got.is_zero, s.iter().all(|s| !coded(s.0)));
    }

    let mut out = vec![0; w * h];
    let block = Block {
        width: w,
        height: h,
        bitplanes,
        missing: got.missing,
        passes: got.passes,
        cleanup: got.cleanup,
        refinement: got.refinement,
        vertically_causal,
    };
    decoder.decode(&block, &mut out, w).unwrap();
    for (i, (&out, &(m, negative))) in out.iter().zip(s).enumerate() {
        if coded(m) || out != 0 {
            assert_eq!(out >> 31 == 1, negative);
            // The lowest 1 is the half below the last bit-plane, unless that is number 0.
            let magnitude = out & 0x7FFF_FFFF;
            let cleanup = 30 - u32::from(got.missing);
            let lowest = if cleanup > 0 {
                magnitude.trailing_zeros() + 1
            } else {
                0
            };
            let want = (m << (31 - bitplanes)) >> lowest;
            assert_eq!(
                u64::from(magnitude >> lowest),
                want,
                "{parameters:?} sample {i}"
            );
            match got.passes {
                1 => assert_eq!(lowest, cleanup),
                2 => assert!(lowest == cleanup || lowest == cleanup - 1),
                _ => assert_eq!(lowest, cleanup - 1),
            }
        }
    }

    let copy = (got.cleanup.to_vec(), got.refinement.to_vec());
    let (missing, sig_prop) = (got.missing, got.sig_prop);
    if passes == 3 && refined {
        // The part from SigProp is as good as a segment for two passes.
        let part = &copy.1[..sig_prop];
        let two = encoder.encode(
            &Parameters {
                passes: 2,
                ..parameters
            },
            &words,
            w + gap,
        );
        let two = two.unwrap();
        let mut both = [vec![0; w * h], vec![1; w * h]];
        for (out, refinement) in both.iter_mut().zip([part, two.refinement]) {
            let block = Block {
                width: w,
                height: h,
                bitplanes,
                missing,
                passes: 2,
                cleanup: &copy.0,
                refinement,
                vertically_causal,
            };
            decoder.decode(&block, out, w).unwrap();
        }
        assert_eq!(both[0], both[1]);
    }
    let again = encoder.encode(&parameters, &numbers, w + gap).unwrap();
    assert!(again.cleanup == copy.0 && again.refinement == copy.1);
}

#[test]
fn same_bytes_as_the_literal_encoder() {
    let (rounds, mut rng) = rounds(5000, 21);
    let (mut e, mut d) = (Encoder::new(), Decoder::new());
    for round in 0..rounds {
        let (width, height) = (1 + rng.below(22) as usize, 1 + rng.below(18) as usize);
        let bitplanes = 1 + (round % 31) as u8;
        let kind = KINDS[rng.below(KINDS.len() as u64) as usize];
        let s = samples(&mut rng, kind, width, height, bitplanes.into());
        let passes = 1 + rng.below(3) as u8;
        let plane = rng.below(4) as u8 + u8::from(passes > 1);
        let (plane, passes) = if plane >= bitplanes {
            (0, 1)
        } else {
            (plane, passes)
        };
        let vertically_causal = rng.below(2) == 1;
        let p = Parameters {
            width,
            height,
            bitplanes,
            plane,
            passes,
            vertically_causal,
        };
        check(&mut e, &mut d, &mut rng, &s, p);
    }
}

#[test]
fn large_blocks() {
    let mut rng = Rng::new(22);
    let (mut e, mut d) = (Encoder::new(), Decoder::new());
    let sizes = [
        (64, 64),
        (1024, 4),
        (4, 1024),
        (1024, 1),
        (1, 1024),
        (1023, 3),
        (3, 1023),
        (128, 32),
        (32, 128),
        (819, 5),
        (5, 819),
        (61, 67),
        (2, 1024),
        (1024, 2),
    ];
    for (width, height) in sizes {
        for kind in KINDS {
            for bitplanes in [2, 9, 13, 14, 17, 27, 28, 31] {
                // Magnitudes with few bits are coded in another way if there are many bit-planes.
                let planes = if rng.below(4) == 0 {
                    bitplanes.min(14)
                } else {
                    bitplanes
                };
                let s = samples(&mut rng, kind, width, height, planes.into());
                let passes = 1 + rng.below(3) as u8;
                let plane = u8::from(passes > 1);
                let vertically_causal = rng.below(2) == 1;
                let p = Parameters {
                    width,
                    height,
                    bitplanes,
                    plane,
                    passes,
                    vertically_causal,
                };
                check(&mut e, &mut d, &mut rng, &s, p);
            }
        }
    }
}

#[test]
fn wrong_parameters() {
    let mut e = Encoder::new();
    let good = Parameters {
        width: 8,
        height: 8,
        bitplanes: 8,
        plane: 1,
        passes: 3,
        vertically_causal: false,
    };
    let s = vec![5i32; 64];
    assert!(e.encode(&good, &s, 8).is_ok());
    let mut fails = |p: Parameters, s: &[i32], stride, error| {
        assert_eq!(e.encode(&p, s, stride).unwrap_err(), error);
    };
    fails(Parameters { width: 0, ..good }, &s, 8, Error::Size);
    fails(
        Parameters {
            width: 1025,
            height: 1,
            ..good
        },
        &s,
        1025,
        Error::Size,
    );
    fails(
        Parameters {
            width: 128,
            height: 33,
            ..good
        },
        &s,
        128,
        Error::Size,
    );
    fails(good, &s, 7, Error::Buffer);
    fails(good, &s[1..], 8, Error::Buffer);
    fails(
        Parameters {
            bitplanes: 0,
            ..good
        },
        &s,
        8,
        Error::Bitplanes,
    );
    fails(
        Parameters {
            bitplanes: 32,
            ..good
        },
        &s,
        8,
        Error::Bitplanes,
    );
    fails(Parameters { plane: 8, ..good }, &s, 8, Error::Bitplanes);
    fails(Parameters { plane: 0, ..good }, &s, 8, Error::Bitplanes);
    fails(Parameters { passes: 0, ..good }, &s, 8, Error::Passes);
    fails(Parameters { passes: 4, ..good }, &s, 8, Error::Passes);
    let never = |_| panic!("called with wrong parameters");
    let wrong = Parameters { plane: 8, ..good };
    assert_eq!(visit_quads(&wrong, &s, 8, never), Err(Error::Bitplanes));
    assert_eq!(visit_quads(&good, &s[1..], 8, never), Err(Error::Buffer));
    assert_eq!(visit_quads(&good, &s, 7, never), Err(Error::Buffer));
    // Magnitudes that do not fit, at every place.
    for i in 0..64 {
        for value in [256, -256, i32::MAX, i32::MIN] {
            let mut s = s.clone();
            s[i] = value;
            fails(good, &s, 8, Error::Exponent);
            let result = visit_quads(&good, &s, 8, |_| panic!("called for a wrong sample"));
            assert_eq!(result, Err(Error::Exponent));
        }
    }
}

#[test]
fn zero_blocks() {
    let mut e = Encoder::new();
    let p = Parameters {
        width: 64,
        height: 64,
        bitplanes: 9,
        plane: 2,
        passes: 1,
        vertically_causal: false,
    };
    let mut s = vec![0i32; 4096];
    let zero = e.encode(&p, &s, 64).unwrap();
    assert!(zero.is_zero && zero.cleanup.len() < 12, "{zero:?}");
    // Not visible in the bit-planes that are coded.
    s[77] = 3;
    assert!(e.encode(&p, &s, 64).unwrap().is_zero);
    s[77] = -4;
    assert!(!e.encode(&p, &s, 64).unwrap().is_zero);
}
