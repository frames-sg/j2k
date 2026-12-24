// SPDX-License-Identifier: MIT OR Apache-2.0

//! The decoder against the plain one in `support::reference`, on valid,
//! truncated and arbitrary data.

use super::support::check::{all_passes, compare, cut_segments, Segments, ORIENTATIONS};
use super::support::data::{content, wavelet_like, Content, CONTENTS};
use super::support::{reference, Rng};
use crate::j2c::block::{Block, BlockDecoder, Orientation, Style};

const STYLES: std::ops::Range<u8> = 0..64;

/// Shapes at the limits, one coefficient wide or high, around word and stripe
/// boundaries.
const SHAPES: [(usize, usize); 24] = [
    (1, 1),
    (1, 4),
    (1, 5),
    (1, 64),
    (1, 1024),
    (4, 1),
    (64, 1),
    (1024, 1),
    (2, 3),
    (4, 4),
    (5, 7),
    (15, 8),
    (16, 16),
    (17, 9),
    (31, 6),
    (32, 32),
    (33, 13),
    (48, 10),
    (63, 65),
    (64, 64),
    (1024, 4),
    (4, 1024),
    (1023, 3),
    (3, 1021),
];

fn encode(block: &Block, samples: &[(bool, u64)]) -> (u32, u32, Segments) {
    let bitplanes = reference::bitplanes_of(samples);
    let passes = all_passes(bitplanes);
    let (segments, _) = reference::encode(
        block.width,
        block.height,
        block.orientation,
        block.style,
        bitplanes,
        passes,
        samples,
    );
    (bitplanes, passes, segments)
}

#[test]
fn every_style_and_orientation() {
    let mut decoder = BlockDecoder::new();
    let mut rng = Rng::new(1);
    for bits in STYLES {
        for orientation in ORIENTATIONS {
            for (at, kind) in CONTENTS.into_iter().enumerate() {
                let (width, height) = [(19, 14), (16, 12), (33, 7), (8, 18)][at % 4];
                let block = Block {
                    width,
                    height,
                    orientation,
                    style: Style::from_bits(bits),
                };
                let samples = content(&mut rng, kind, width, height, 7);
                let (bitplanes, passes, segments) = encode(&block, &samples);
                compare::<u32>(&mut decoder, &block, bitplanes, passes, &segments);
            }
        }
    }
}

#[test]
fn every_shape() {
    let mut decoder = BlockDecoder::new();
    let mut rng = Rng::new(2);
    for (width, height) in SHAPES {
        for orientation in ORIENTATIONS {
            for bits in [0x00, 0x08, 0x3F, rng.below(64) as u8] {
                let block = Block {
                    width,
                    height,
                    orientation,
                    style: Style::from_bits(bits),
                };
                for kind in [Content::Wavelet, Content::Sparse, Content::Dense] {
                    let samples = content(&mut rng, kind, width, height, 6);
                    let (bitplanes, passes, segments) = encode(&block, &samples);
                    compare::<u32>(&mut decoder, &block, bitplanes, passes, &segments);
                }
            }
        }
    }
}

#[test]
fn every_height_and_width_up_to_one_word_and_more() {
    let mut decoder = BlockDecoder::new();
    let mut rng = Rng::new(3);
    for width in 1..=34 {
        for height in 1..=9 {
            let block = Block {
                width,
                height,
                orientation: ORIENTATIONS[(width + height) % 4],
                style: Style::from_bits(rng.below(64) as u8),
            };
            let samples = content(&mut rng, Content::Wavelet, width, height, 6);
            let (bitplanes, passes, segments) = encode(&block, &samples);
            compare::<u32>(&mut decoder, &block, bitplanes, passes, &segments);
        }
    }
}

/// Stops after every number of passes, both with all segments and with only the
/// data of the passes that are decoded.
#[test]
fn every_pass_count() {
    let mut decoder = BlockDecoder::new();
    let mut rng = Rng::new(4);
    for bits in STYLES {
        let block = Block {
            width: 21,
            height: 11,
            orientation: ORIENTATIONS[usize::from(bits) % 4],
            style: Style::from_bits(bits),
        };
        let samples = content(&mut rng, Content::Wavelet, 21, 11, 8);
        let (bitplanes, passes, segments) = encode(&block, &samples);
        for wanted in 0..=passes {
            compare::<u32>(&mut decoder, &block, bitplanes, wanted, &segments);
            let (own, _) = reference::encode(
                block.width,
                block.height,
                block.orientation,
                block.style,
                bitplanes,
                wanted,
                &samples,
            );
            compare::<u32>(&mut decoder, &block, bitplanes, wanted, &own);
        }
    }
}

#[test]
fn full_size_blocks_at_every_depth() {
    let mut decoder = BlockDecoder::new();
    let mut rng = Rng::new(5);
    for bitplanes in 1..=31 {
        let block = Block {
            width: 64,
            height: 64,
            orientation: ORIENTATIONS[bitplanes as usize % 4],
            style: Style::default(),
        };
        let scale = (1u64 << bitplanes) as f64 / 90.0;
        let samples = wavelet_like(&mut rng, 64, 64, block.orientation, scale.max(0.2));
        let (planes, passes, segments) = encode(&block, &samples);
        compare::<u32>(&mut decoder, &block, planes, passes, &segments);
        compare::<u64>(&mut decoder, &block, planes, passes, &segments);
    }
}

/// D.4.1: segments that end early.
#[test]
fn truncated_segments() {
    let mut decoder = BlockDecoder::new();
    let mut rng = Rng::new(6);
    for bits in STYLES {
        let block = Block {
            width: 20,
            height: 13,
            orientation: ORIENTATIONS[usize::from(bits / 3) % 4],
            style: Style::from_bits(bits),
        };
        let samples = content(&mut rng, Content::Wavelet, 20, 13, 9);
        let (bitplanes, passes, whole) = encode(&block, &samples);
        for round in 0..12 {
            let mut segments = whole.clone();
            for (data, _) in &mut segments {
                let len = data.len() as u32;
                match round {
                    0 => data.clear(),
                    1 => data.truncate(1),
                    2 => data.truncate(data.len().saturating_sub(1)),
                    _ => data.truncate(rng.below(len + 1) as usize),
                }
            }
            compare::<u32>(&mut decoder, &block, bitplanes, passes, &segments);
        }
    }
}

/// Data that no encoder wrote.
#[test]
fn arbitrary_bytes() {
    let mut decoder = BlockDecoder::new();
    let mut rng = Rng::new(7);
    for round in 0..3000 {
        let width = 1 + rng.below(40) as usize;
        let height = 1 + rng.below(24) as usize;
        let block = Block {
            width,
            height,
            orientation: ORIENTATIONS[rng.below(4) as usize],
            style: Style::from_bits(rng.below(64) as u8),
        };
        let bitplanes = 1 + rng.below(31);
        let passes = 1 + rng.below(all_passes(bitplanes));
        let segments = cut_segments(&block, passes, || {
            let len = rng.below(120) as usize;
            match round % 4 {
                0 => rng.bytes(len),
                1 => rng.stuffing_heavy_bytes(len),
                2 => vec![0xFF; len],
                // Ones of low probability, which make long runs.
                _ => vec![0; len],
            }
        });
        compare::<u32>(&mut decoder, &block, bitplanes, passes, &segments);
    }
}

/// Full-size blocks of random data, where every coefficient becomes significant
/// early and the contexts reach unusual states.
#[test]
fn arbitrary_bytes_in_large_blocks() {
    let mut decoder = BlockDecoder::new();
    let mut rng = Rng::new(8);
    for round in 0..60 {
        let (width, height) = [(64, 64), (32, 32), (128, 32), (1024, 4), (4, 1024)][round % 5];
        let block = Block {
            width,
            height,
            orientation: ORIENTATIONS[round % 4],
            style: Style::from_bits(if round % 3 == 0 {
                0
            } else {
                rng.below(64) as u8
            }),
        };
        let bitplanes = 4 + rng.below(8);
        let passes = all_passes(bitplanes);
        let segments = cut_segments(&block, passes, || {
            let len = rng.below(3000) as usize;
            if round % 2 == 0 {
                rng.bytes(len)
            } else {
                rng.stuffing_heavy_bytes(len)
            }
        });
        compare::<u32>(&mut decoder, &block, bitplanes, passes, &segments);
    }
}

/// One wrong bit anywhere.
#[test]
fn corrupted_data() {
    let mut decoder = BlockDecoder::new();
    let mut rng = Rng::new(9);
    for bits in STYLES {
        let block = Block {
            width: 32,
            height: 16,
            orientation: Orientation::HL,
            style: Style::from_bits(bits),
        };
        let samples = content(&mut rng, Content::Wavelet, 32, 16, 8);
        let (bitplanes, passes, whole) = encode(&block, &samples);
        for _ in 0..8 {
            let mut segments = whole.clone();
            let at = rng.below(segments.len() as u32) as usize;
            let data = &mut segments[at].0;
            if !data.is_empty() {
                let at = rng.below(data.len() as u32) as usize;
                data[at] ^= 1 << rng.below(8);
            }
            compare::<u32>(&mut decoder, &block, bitplanes, passes, &segments);
        }
    }
}
