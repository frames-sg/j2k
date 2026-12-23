// SPDX-License-Identifier: MIT OR Apache-2.0

//! The decoder against the literal reference.
use super::support::annex_f;
use super::support::blocks::{
    code, compare, compare_with, random_coded, samples, Coded, Kind, KINDS,
};
use super::support::{rounds, Rng};
use crate::j2c::ht::Decoder;
use std::prelude::rust_2021::*;
use std::vec;

const SIZES: [(usize, usize); 26] = [
    (1, 1),
    (1, 2),
    (2, 1),
    (2, 2),
    (3, 3),
    (4, 4),
    (5, 4),
    (4, 5),
    (8, 8),
    (16, 16),
    (32, 32),
    (64, 64),
    (63, 65),
    (65, 63),
    (128, 32),
    (32, 128),
    (1024, 4),
    (4, 1024),
    (1024, 1),
    (1, 1024),
    (1023, 3),
    (3, 1023),
    (512, 8),
    (819, 5),
    (5, 819),
    (130, 31),
];

#[test]
fn small_sizes() {
    let mut rng = Rng::new(11);
    let mut d = Decoder::new();
    for round in 0..6 {
        for h in 1..=13 {
            for w in 1..=18 {
                let coded = random_coded(&mut rng, (w, h));
                assert!(compare(&mut d, &coded, round));
            }
        }
    }
}

#[test]
fn large_and_odd_sizes() {
    let mut rng = Rng::new(12);
    let mut d = Decoder::new();
    for round in 0..14 {
        for size in SIZES {
            assert!(compare(
                &mut d,
                &random_coded(&mut rng, size),
                round % 3 * 5
            ));
        }
    }
}

#[test]
fn every_number_of_bitplanes_and_passes() {
    let mut rng = Rng::new(13);
    let mut d = Decoder::new();
    for planes in 1..=31 {
        for kind in KINDS {
            for passes in 1..=3 {
                for causal in [false, true] {
                    let plane = u32::from(passes > 1) * (1 + rng.below(2) as u32);
                    if plane >= planes {
                        continue;
                    }
                    let size = (1 + rng.below(40) as usize, 1 + rng.below(20) as usize);
                    let s = samples(&mut rng, kind, size.0, size.1, planes);
                    let coded = code(&mut rng, size, &s, planes, plane, 0, passes, causal, false);
                    assert!(compare(&mut d, &coded, 0));
                }
            }
        }
    }
}

/// The largest magnitudes that fit, one more than that, which needs no larger exponent and is
/// decoded, and magnitudes that need up to four more bit-planes, which are an error.
#[test]
fn magnitudes_at_the_limit() {
    let mut rng = Rng::new(16);
    let mut d = Decoder::new();
    for planes in 1..=31u32 {
        for size in [(4, 4), (5, 3), (64, 4), (9, 8)] {
            let count = size.0 * size.1;
            for _ in 0..4 {
                let at = rng.below(count as u64) as usize;
                let mut s = samples(
                    &mut rng,
                    KINDS[2 + planes as usize % 4],
                    size.0,
                    size.1,
                    planes,
                );
                s[at] = ((1 << planes) - 1, rng.below(2) == 1);
                let mut coded = code(&mut rng, size, &s, planes, 0, 0, 1, false, true);
                assert!(compare(&mut d, &coded, 0));
                s[at].0 += 1;
                coded.cleanup = code(&mut rng, size, &s, planes, 0, 0, 1, false, true).cleanup;
                assert!(compare(&mut d, &coded, 0), "{planes} {size:?}");
                s[at].0 = 1 << planes | rng.next() & ((16 << planes) - 1) | 1;
                coded.cleanup = code(&mut rng, size, &s, planes, 0, 0, 1, false, true).cleanup;
                assert!(!compare(&mut d, &coded, 0), "{planes} {size:?}");
            }
        }
    }
}

/// The suffix length, for MEL and VLC.
fn suffix(cleanup: &[u8]) -> usize {
    let [.., low, high] = cleanup else { return 0 };
    usize::from(*high) << 4 | usize::from(low & 15)
}

/// Changes the suffix length without touching the data.
fn set_suffix(cleanup: &mut [u8], suffix: usize) {
    let n = cleanup.len();
    if n < 2 {
        return;
    }
    cleanup[n - 1] = (suffix >> 4) as u8;
    cleanup[n - 2] = cleanup[n - 2] & 0xF0 | (suffix & 15) as u8;
}

fn damage(rng: &mut Rng, coded: &mut Coded) {
    let refine = coded.passes > 1 && rng.below(2) == 0 && !coded.refinement.is_empty();
    let data = if refine {
        &mut coded.refinement
    } else {
        &mut coded.cleanup
    };
    let n = data.len();
    match rng.below(9) {
        0 => data.truncate(rng.below(n as u64 + 1) as usize),
        1 => {
            // Truncated in the middle, with a suffix length that is still possible.
            let from = rng.below(n as u64) as usize;
            let to = (from + 1 + rng.below(20) as usize).min(n);
            data.drain(from..to);
        }
        2 | 3 => {
            for _ in 0..=rng.below(3) {
                data[rng.below(n as u64) as usize] ^= 1 << rng.below(8);
            }
        }
        4 => {
            for _ in 0..=rng.below(8) {
                data[rng.below(n as u64) as usize] = 0xFF;
            }
        }
        5 => {
            let at = rng.below(n as u64) as usize;
            let end = (at + rng.below(30) as usize).min(n);
            data[at..end].fill([0, 0xFF, 0x7F, 0x8F, 0x90][rng.below(5) as usize]);
        }
        6 => {
            let all = coded.cleanup.len();
            let suffix = rng.below((all as u64 + 3).min(4100)) as usize;
            set_suffix(&mut coded.cleanup, suffix);
        }
        7 => coded.missing = rng.below(32) as u8,
        _ => coded.passes = rng.below(5) as u8,
    }
}

#[test]
fn damaged_blocks() {
    let (rounds, mut rng) = rounds(12_000, 14);
    let mut d = Decoder::new();
    let (mut good, mut bad) = (0, 0);
    for round in 0..rounds {
        let size = if round % 50 == 0 {
            SIZES[rng.below(SIZES.len() as u64) as usize]
        } else {
            (1 + rng.below(24) as usize, 1 + rng.below(14) as usize)
        };
        let mut coded = random_coded(&mut rng, size);
        for _ in 0..=rng.below(2) {
            if !coded.cleanup.is_empty() {
                damage(&mut rng, &mut coded);
            }
        }
        if compare(&mut d, &coded, 0) {
            good += 1;
        } else {
            bad += 1;
        }
    }
    assert!(good > 1500 && bad > 3000, "{good} {bad}");
}

/// A block with as many `MagSgn` bits as there can be: codewords leave as many of them as possible
/// to it, and the samples of a line below the block are significant as well, although no encoder
/// should do that. The last `zeros` columns of the last quads are not significant.
fn full(rng: &mut Rng, kind: Kind, size: (usize, usize), planes: u32, zeros: usize) -> Coded {
    let (width, height) = size;
    let lines = height + height % 2;
    let mut s = samples(rng, kind, width, lines, planes);
    for line in s.chunks_mut(width).skip(lines - 2) {
        line[width - zeros..].fill((0, false));
    }
    let cleanup = annex_f::cleanup(width, lines, &s, |rows| {
        *rows.iter().min_by_key(|row| row.3.count_ones()).unwrap()
    });
    let (missing, refinement) = (planes as u8 - 1, vec![]);
    Coded {
        width,
        height,
        bitplanes: planes as u8,
        missing,
        passes: 1,
        cleanup,
        refinement,
        causal: false,
    }
}

/// Blocks with the most quads and the most bits. After that the same with only the start of the
/// `MagSgn` bytes, so that most bits are read after the end.
#[test]
fn fullest_blocks() {
    let mut rng = Rng::new(18);
    let mut d = Decoder::new();
    for size in [(819, 5), (5, 819), (64, 64)] {
        for planes in [12, 13, 14, 15, 16, 25, 26, 27, 28, 31] {
            for kind in [Kind::Dense, Kind::Extreme, Kind::Ff] {
                let mut coded = full(&mut rng, kind, size, planes, 0);
                let whole = coded.cleanup.clone();
                let mag_sgn = whole.len() - suffix(&whole);
                for left in [mag_sgn, mag_sgn / 2, 100, 0] {
                    coded.cleanup.clone_from(&whole);
                    coded.cleanup.drain(left..mag_sgn);
                    let fine = compare(&mut d, &coded, 0);
                    assert_eq!(compare(&mut Decoder::new(), &coded, 0), fine);
                    // The ones after the end can make exponents too large, but not larger than
                    // those of the largest magnitudes.
                    assert!(
                        fine || left < mag_sgn && kind != Kind::Extreme,
                        "{planes} {left}"
                    );
                }
            }
        }
    }
}

/// From less than 16 KiB of `MagSgn` bits to almost the most there can be, one quad at a time. Bits
/// just after the end of a buffer must not be taken from somewhere else.
#[test]
fn around_the_length_of_a_buffer() {
    let mut d = Decoder::new();
    let mut lengths = vec![];
    for zeros in (1..90).step_by(2) {
        // The same samples each time.
        let coded = full(&mut Rng::new(19), Kind::Dense, (819, 5), 27, zeros);
        let mag_sgn = &coded.cleanup[..coded.cleanup.len() - suffix(&coded.cleanup)];
        // 8 bits for each byte, or 7 after 0xFF.
        let bits: usize = mag_sgn
            .iter()
            .map(|&byte| 8 - usize::from(byte == 0xFF))
            .sum();
        lengths.push(bits / 8);
        let want = coded.reference().ok().map(|out| out.words);
        assert!(want.is_some());
        // With this step samples are written without a detour through words.
        compare_with(&mut d, &coded, want.as_deref(), 0.5, 0);
    }
    assert!(
        lengths[0] > 16384 + 64 && lengths[44] < 16384 - 64,
        "{lengths:?}"
    );
    assert!(
        lengths.windows(2).all(|l| l[0] >= l[1] && l[0] - l[1] < 16),
        "{lengths:?}"
    );
}

/// Segments with more bytes than the buffers have room for. Bytes at the end of the `MagSgn` part
/// are not needed, and others change the samples.
#[test]
fn long_segments() {
    let (count, mut rng) = rounds(120, 17);
    let mut d = Decoder::new();
    for round in 0..count {
        let size = [(64, 64), (5, 819), (32, 32), (63, 65), (819, 5), (1024, 4)][round % 6];
        // The buffer depends on the number of bit-planes and on the length.
        let planes = [1, 12, 13, 14, 15, 16, 20, 26, 27, 28, 31][round % 11];
        let s = samples(&mut rng, KINDS[round % KINDS.len()], size.0, size.1, planes);
        let mut coded = code(&mut rng, size, &s, planes, 0, 0, 1, false, true);
        let length = coded.cleanup.len();
        let more = [8192, 8300, 16384, 16500, 22000, 33000][rng.below(6) as usize]
            - rng.below(200) as usize;
        let more = if rng.below(2) == 0 {
            more
        } else {
            more.saturating_sub(length)
        };
        let unused = round % 4 != 3;
        let at = if unused {
            length - suffix(&coded.cleanup)
        } else {
            rng.below(length as u64 - 1) as usize
        };
        let bytes: Vec<u8> = match rng.below(3) {
            0 => vec![0xFF; more],
            1 => vec![0x7F; more],
            _ => (0..more).map(|_| rng.next() as u8).collect(),
        };
        coded.cleanup.splice(at..at, bytes);
        let fine = compare(&mut d, &coded, 0);
        assert!(fine || !unused, "{size:?} {planes} {more}");
        // Also with the longest suffix.
        set_suffix(&mut coded.cleanup, 4079);
        compare(&mut Decoder::new(), &coded, 0);
    }
}

#[test]
fn random_bytes() {
    let (rounds, mut rng) = rounds(30_000, 15);
    let mut d = Decoder::new();
    let mut good = 0;
    for round in 0..rounds {
        let size = if round % 100 == 0 {
            SIZES[rng.below(SIZES.len() as u64) as usize]
        } else {
            (1 + rng.below(12) as usize, 1 + rng.below(8) as usize)
        };
        let ff = rng.below(5);
        let mut bytes = |n: usize| -> Vec<u8> {
            (0..n)
                .map(|_| match rng.below(12) {
                    x if x < ff => [0xFF, 0x7F, 0x8F][rng.below(3) as usize],
                    _ => rng.next() as u8,
                })
                .collect()
        };
        let mut cleanup = bytes(2 + round % 97 * (1 + size.0 * size.1 / 64));
        let refinement = if round % 3 == 0 {
            bytes(round % 41)
        } else {
            vec![]
        };
        let n = cleanup.len();
        if rng.below(20) != 0 {
            let suffix = 2 + rng.below(n.min(4079) as u64 - 1) as usize;
            set_suffix(&mut cleanup, suffix);
        }
        let bitplanes = 1 + rng.below(31) as u8;
        let coded = Coded {
            width: size.0,
            height: size.1,
            bitplanes,
            missing: rng.below(31) as u8,
            passes: 1 + rng.below(3) as u8,
            cleanup,
            refinement,
            causal: rng.below(2) == 1,
        };
        good += usize::from(compare(&mut d, &coded, 0));
    }
    assert!(good > 300, "{good}");
}
