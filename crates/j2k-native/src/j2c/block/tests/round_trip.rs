// SPDX-License-Identifier: MIT OR Apache-2.0

//! The encoder against the plain one, and encoder to decoder round trips.

use std::fmt::Debug;

use super::support::check::{all_passes, ORIENTATIONS};
use super::support::data::{content, CONTENTS};
use super::support::{reference, Rng};
use crate::j2c::block::{Block, BlockDecoder, BlockEncoder, Coded, Mode, Sample, Segment, Style};

struct Coder {
    encoder: BlockEncoder,
    /// Encodes the same values as plain signed numbers.
    numbers: BlockEncoder,
    decoder: BlockDecoder,
}

/// A value as a plain signed number. A magnitude of 2^63 is `i64::MIN`.
fn signed((negative, magnitude): (bool, u64)) -> i64 {
    let number = magnitude as i64;
    if negative {
        number.wrapping_neg()
    } else {
        number
    }
}

fn assert_same_segments(found: &[Segment], expected: &[(Vec<u8>, u32)], context: &str) {
    assert_eq!(found.len(), expected.len(), "{context}");
    for (found, (data, count)) in found.iter().zip(expected) {
        assert_eq!(found.data, data, "{context}");
        assert_eq!(u32::from(found.passes), *count, "{context}");
        assert_ne!(data.last(), Some(&0xFF), "{context}");
    }
}

impl Coder {
    fn new() -> Self {
        Self {
            encoder: BlockEncoder::new(),
            numbers: BlockEncoder::new(),
            decoder: BlockDecoder::new(),
        }
    }

    /// Encodes, compares the segments with those of the reference, and decodes.
    fn check<T: Sample + PartialEq + Debug>(
        &mut self,
        block: &Block,
        values: &[(bool, u64)],
        pass_limit: Option<u8>,
    ) {
        let context = || format!("{block:?} limit {pass_limit:?}");
        let (width, height) = (block.width, block.height);
        let stride = width + 2;
        let mut samples = vec![T::new(true, 77); stride * height];
        for (at, &(negative, magnitude)) in values.iter().enumerate() {
            samples[at / width * stride + at % width] = T::new(negative, magnitude);
        }
        let encoded = self
            .encoder
            .encode(block, &samples, stride, pass_limit)
            .unwrap();
        let bitplanes = reference::bitplanes_of(values);
        let limit = pass_limit.map_or(u32::MAX, u32::from);
        let passes = all_passes(bitplanes).min(limit);
        assert_eq!(u32::from(encoded.bitplanes()), bitplanes, "{}", context());
        assert_eq!(u32::from(encoded.passes()), passes, "{}", context());

        let (expected, _) = reference::encode(
            width,
            height,
            block.orientation,
            block.style,
            bitplanes,
            passes,
            values,
        );
        let segments: Vec<Segment> = encoded.segments().collect();
        assert_same_segments(&segments, &expected, &context());
        // Plain signed numbers give the same.
        let numbers: Vec<i64> = values.iter().map(|&value| signed(value)).collect();
        let result = self.numbers.encode(block, &numbers, width, pass_limit);
        let same = result.unwrap();
        assert_eq!(same.bitplanes(), encoded.bitplanes());
        assert_same_segments(&same.segments().collect::<Vec<_>>(), &expected, &context());
        if bitplanes <= 31 {
            let numbers: Vec<i32> = numbers.iter().map(|&number| number as i32).collect();
            let result = self.numbers.encode(block, &numbers, width, pass_limit);
            let same = result.unwrap();
            assert_eq!(same.bitplanes(), encoded.bitplanes());
            assert_same_segments(&same.segments().collect::<Vec<_>>(), &expected, &context());
        }

        let coded = Coded {
            bitplanes: encoded.bitplanes(),
            passes: encoded.passes(),
            segments: segments.iter().copied(),
        };
        let mut out = vec![T::default(); width * height];
        let decoded = self
            .decoder
            .decode(block, coded.clone(), Mode::Strict, &mut out, width)
            .unwrap();
        for (at, (sample, &(negative, magnitude))) in out.iter().zip(values).enumerate() {
            let lowest = decoded.lowest_plane(at % width, at / width).unwrap();
            let kept = magnitude >> lowest << lowest;
            let expected = T::new(negative && kept != 0, kept);
            assert_eq!(*sample, expected, "at {at} in {}", context());
            if passes == all_passes(bitplanes) {
                assert_eq!(kept, magnitude);
            }
        }
    }
}

#[test]
fn every_style_and_content() {
    let mut coder = Coder::new();
    let mut rng = Rng::new(11);
    for bits in 0..64 {
        for kind in CONTENTS {
            let (width, height) = [(24, 9), (13, 16), (32, 32), (5, 40)][rng.below(4) as usize];
            let block = Block {
                width,
                height,
                orientation: ORIENTATIONS[rng.below(4) as usize],
                style: Style::from_bits(bits),
            };
            let values = content(&mut rng, kind, width, height, 9);
            coder.check::<u32>(&block, &values, None);
        }
    }
}

/// Every depth in 32-bit samples, and up to 63 bit-planes in 64-bit ones.
#[test]
fn every_depth() {
    let mut coder = Coder::new();
    let mut rng = Rng::new(12);
    for bitplanes in 1..=63 {
        for kind in CONTENTS {
            for bits in [0, rng.below(64) as u8] {
                let block = Block {
                    width: 22,
                    height: 10,
                    orientation: ORIENTATIONS[rng.below(4) as usize],
                    style: Style::from_bits(bits),
                };
                let mut values = content(&mut rng, kind, 22, 10, bitplanes);
                // Make sure that the depth is reached.
                if values.iter().any(|&(_, magnitude)| magnitude != 0) {
                    values[rng.below(220) as usize] = (true, (1 << bitplanes) - 1);
                }
                if bitplanes <= 31 {
                    coder.check::<u32>(&block, &values, None);
                }
                coder.check::<u64>(&block, &values, None);
            }
        }
    }
}

#[test]
fn every_pass_limit() {
    let mut coder = Coder::new();
    let mut rng = Rng::new(13);
    for bits in 0..64 {
        let block = Block {
            width: 18,
            height: 14,
            orientation: ORIENTATIONS[usize::from(bits) % 4],
            style: Style::from_bits(bits),
        };
        let values = content(&mut rng, CONTENTS[usize::from(bits) % 5 + 1], 18, 14, 7);
        for limit in 0..=20 {
            coder.check::<u32>(&block, &values, Some(limit));
        }
    }
}

#[test]
fn large_blocks() {
    let mut coder = Coder::new();
    let mut rng = Rng::new(14);
    for (width, height) in [
        (64, 64),
        (1024, 4),
        (4, 1024),
        (128, 32),
        (100, 40),
        (1, 1024),
    ] {
        for kind in CONTENTS {
            for bits in [0, 0x3F, rng.below(64) as u8] {
                let block = Block {
                    width,
                    height,
                    orientation: ORIENTATIONS[rng.below(4) as usize],
                    style: Style::from_bits(bits),
                };
                let values = content(&mut rng, kind, width, height, 11);
                coder.check::<u32>(&block, &values, None);
            }
        }
    }
}

/// Short segments with predictable termination reach every state of the encoder
/// at the end of a segment, including those without a complete byte.
#[test]
fn predictable_termination_of_short_segments() {
    let mut coder = Coder::new();
    let mut rng = Rng::new(15);
    for round in 0..4000 {
        let (width, height) = (1 + rng.below(6) as usize, 1 + rng.below(6) as usize);
        let block = Block {
            width,
            height,
            orientation: ORIENTATIONS[round % 4],
            style: Style {
                predictable_termination: true,
                terminate_each_pass: true,
                bypass: round % 3 == 0,
                ..Style::default()
            },
        };
        let values = content(&mut rng, CONTENTS[1 + round % 5], width, height, 6);
        coder.check::<u32>(&block, &values, None);
    }
}

#[test]
fn block_of_zeros() {
    let mut encoder = BlockEncoder::new();
    let block = Block {
        width: 64,
        height: 64,
        orientation: ORIENTATIONS[0],
        style: Style::default(),
    };
    // Negative zeros have no bits either.
    for zero in [0, 0x8000_0000u32] {
        let encoded = encoder.encode(&block, &[zero; 4096], 64, None).unwrap();
        assert_eq!((encoded.bitplanes(), encoded.passes()), (0, 0));
        assert_eq!(encoded.data(), [0_u8; 0]);
        assert_eq!(encoded.segments().len(), 0);
    }
}

/// The smallest numbers have one bit-plane more than all others. That is one more
/// than the samples of the same size hold.
#[test]
fn full_range_of_signed_numbers() {
    let mut rng = Rng::new(16);
    let mut encoder = BlockEncoder::new();
    let mut decoder = BlockDecoder::new();
    for round in 0..200 {
        let (width, height) = [(1, 1), (9, 6), (17, 12), (64, 64)][(round / 8) % 4];
        let area = width * height;
        let block = Block {
            width,
            height,
            orientation: ORIENTATIONS[round % 4],
            style: Style::from_bits(if round % 2 == 0 {
                0
            } else {
                rng.below(64) as u8
            }),
        };
        let mut wide: Vec<i64> = (0..area)
            .map(|_| match rng.below(4) {
                0 => i64::MIN,
                1 => i64::MAX,
                2 => rng.next() as i64 >> rng.below(64),
                _ => 0,
            })
            .collect();
        wide[rng.below(area as u32) as usize] = i64::MIN;
        let narrow: Vec<i32> = wide.iter().map(|&number| (number >> 32) as i32).collect();

        for bitplanes in [32, 64] {
            let values: Vec<(bool, u64)> = if bitplanes == 32 {
                let split = |&number: &i32| (number < 0, number.unsigned_abs().into());
                narrow.iter().map(split).collect()
            } else {
                let split = |&number: &i64| (number < 0, number.unsigned_abs());
                wide.iter().map(split).collect()
            };
            let encoded = if bitplanes == 32 {
                encoder.encode(&block, &narrow, width, None).unwrap()
            } else {
                encoder.encode(&block, &wide, width, None).unwrap()
            };
            let passes = all_passes(bitplanes);
            assert_eq!(u32::from(encoded.bitplanes()), bitplanes);
            assert_eq!(u32::from(encoded.passes()), passes);
            let (expected, _) = reference::encode(
                width,
                height,
                block.orientation,
                block.style,
                bitplanes,
                passes,
                &values,
            );
            let segments: Vec<Segment> = encoded.segments().collect();
            assert_same_segments(&segments, &expected, &format!("{block:?} {bitplanes}"));

            let coded: Vec<(&[u8], u32)> = expected
                .iter()
                .map(|(data, count)| (&data[..], *count))
                .collect();
            let model = reference::decode(
                width,
                height,
                block.orientation,
                block.style,
                bitplanes,
                passes,
                &coded,
            );
            for (at, &(negative, magnitude)) in values.iter().enumerate() {
                assert_eq!(model.magnitude[at], magnitude);
                assert_eq!(model.negative()[at], negative);
            }
            if bitplanes == 32 {
                let coded = Coded {
                    bitplanes: 32,
                    passes: encoded.passes(),
                    segments: encoded.segments(),
                };
                let mut out = vec![0u64; area];
                decoder
                    .decode(&block, coded, Mode::Strict, &mut out, width)
                    .unwrap();
                for (sample, &(negative, magnitude)) in out.iter().zip(&values) {
                    assert_eq!(*sample, u64::new(negative, magnitude));
                }
            }
        }
    }
}

/// A raw segment that would end in 0xFF gets the byte after it as well.
#[test]
fn raw_segments_ending_in_ff() {
    let mut encoder = BlockEncoder::new();
    // Coefficients that are significant from the first bit-plane on. The raw
    // refinement pass takes one bit, a 1, for each.
    for bits in 1..=40usize {
        for (predictable, last) in [(false, 0x00), (true, 0x2A)] {
            let block = Block {
                width: bits,
                height: 1,
                orientation: ORIENTATIONS[0],
                style: Style {
                    bypass: true,
                    predictable_termination: predictable,
                    ..Style::default()
                },
            };
            let samples = vec![0x1Fi32; bits];
            let encoded = encoder.encode(&block, &samples, bits, Some(12)).unwrap();
            let raw = encoded.segments().nth(1).unwrap().data;
            // 0xFF takes 8 bits and the 0x7F after it 7.
            match bits % 15 {
                0 => assert_eq!(raw.last(), Some(&0x7F)),
                8 => assert_eq!(raw[raw.len() - 2..], [0xFF, last]),
                _ => assert_ne!(raw.last(), Some(&0xFF)),
            }
        }
    }
}
