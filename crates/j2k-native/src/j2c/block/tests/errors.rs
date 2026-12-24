// SPDX-License-Identifier: MIT OR Apache-2.0

//! Invalid parameters and invalid data, and what an observer is told.

use super::support::reference;
use crate::j2c::block::{
    Block, BlockDecoder, BlockEncoder, Coded, Error, Mode, Orientation, PassKind, PassObserver,
    Segment, Style,
};

const BLOCK: Block = Block {
    width: 8,
    height: 8,
    orientation: Orientation::LL,
    style: Style {
        bypass: false,
        reset_contexts: false,
        terminate_each_pass: false,
        vertically_causal: false,
        predictable_termination: false,
        segmentation_symbols: false,
    },
};

fn decode(block: &Block, bitplanes: u8, passes: u8, segments: &[(&[u8], u8)]) -> Option<Error> {
    let segments: Vec<Segment> = segments
        .iter()
        .map(|&(data, passes)| Segment { data, passes })
        .collect();
    let coded = Coded {
        bitplanes,
        passes,
        segments: segments.iter().copied(),
    };
    let mut out = vec![0u32; block.width.saturating_mul(block.height).min(1 << 21)];
    BlockDecoder::new()
        .decode(block, coded.clone(), Mode::Strict, &mut out, block.width)
        .err()
}

#[test]
fn sizes() {
    let mut encoder = BlockEncoder::new();
    for (width, height, valid) in [
        (1, 1, true),
        (1024, 4, true),
        (4, 1024, true),
        (64, 64, true),
        (0, 1, false),
        (1, 0, false),
        (1025, 1, false),
        (1, 1025, false),
        (65, 64, false),
        (1024, 1024, false),
        (usize::MAX, usize::MAX, false),
        (usize::MAX, 0, false),
    ] {
        let block = Block {
            width,
            height,
            ..BLOCK
        };
        let expected = (!valid).then_some(Error::InvalidSize);
        assert_eq!(decode(&block, 1, 1, &[(&[0], 1)]), expected);
        let samples = vec![1u32; 4096];
        let result = encoder.encode(&block, &samples, width, None);
        assert_eq!(result.err(), expected);
    }
}

#[test]
fn bitplanes_and_passes() {
    assert_eq!(decode(&BLOCK, 0, 0, &[]), None);
    assert_eq!(decode(&BLOCK, 31, 0, &[]), None);
    assert_eq!(decode(&BLOCK, 31, 91, &[(&[], 91)]), None);
    assert_eq!(decode(&BLOCK, 32, 0, &[]), Some(Error::TooManyBitplanes));
    assert_eq!(
        decode(&BLOCK, 0, 1, &[(&[], 1)]),
        Some(Error::TooManyPasses)
    );
    assert_eq!(
        decode(&BLOCK, 1, 2, &[(&[], 2)]),
        Some(Error::TooManyPasses)
    );
    assert_eq!(
        decode(&BLOCK, 31, 92, &[(&[], 92)]),
        Some(Error::TooManyPasses)
    );

    let mut wide = [0u64; 64];
    let mut decoder = BlockDecoder::new();
    for (bitplanes, passes, expected) in [
        (38, 112, None),
        (63, 187, None),
        (63, 188, Some(Error::TooManyPasses)),
        (64, 1, Some(Error::TooManyBitplanes)),
    ] {
        let coded = Coded {
            bitplanes,
            passes,
            segments: std::iter::once(Segment {
                data: &[0x12, 0x34],
                passes,
            }),
        };
        let result = decoder.decode(&BLOCK, coded.clone(), Mode::Strict, &mut wide, 8);
        assert_eq!(result.err(), expected);
    }
}

#[test]
fn segments_must_match_the_style() {
    let mismatch = Some(Error::SegmentMismatch);
    // Default style: one segment.
    assert_eq!(decode(&BLOCK, 4, 4, &[(&[], 4)]), None);
    assert_eq!(decode(&BLOCK, 4, 4, &[(&[], 10)]), None);
    assert_eq!(decode(&BLOCK, 4, 4, &[]), mismatch);
    assert_eq!(decode(&BLOCK, 4, 4, &[(&[], 3)]), mismatch);
    assert_eq!(decode(&BLOCK, 4, 4, &[(&[], 3), (&[], 1)]), mismatch);
    assert_eq!(decode(&BLOCK, 4, 4, &[(&[], 0), (&[], 4)]), mismatch);
    // More segments than needed are not looked at.
    assert_eq!(decode(&BLOCK, 4, 4, &[(&[], 4), (&[], 0)]), None);

    let every = Block {
        style: Style {
            terminate_each_pass: true,
            ..Style::default()
        },
        ..BLOCK
    };
    assert_eq!(decode(&every, 2, 3, &[(&[], 1), (&[], 1), (&[], 1)]), None);
    assert_eq!(decode(&every, 2, 3, &[(&[], 1), (&[], 2)]), mismatch);
    assert_eq!(decode(&every, 2, 1, &[(&[], 2)]), mismatch);

    let bypass = Block {
        style: Style {
            bypass: true,
            ..Style::default()
        },
        ..BLOCK
    };
    // Table D.9: 10 passes, then two raw ones, then one, and so on.
    let full: [(&[u8], u8); 5] = [(&[], 10), (&[], 2), (&[], 1), (&[], 2), (&[], 1)];
    assert_eq!(decode(&bypass, 6, 16, &full), None);
    assert_eq!(decode(&bypass, 6, 11, &[(&[], 10), (&[], 1)]), None);
    assert_eq!(
        decode(&bypass, 6, 12, &[(&[], 10), (&[], 1), (&[], 1)]),
        mismatch
    );
    assert_eq!(decode(&bypass, 6, 12, &[(&[], 12)]), mismatch);
    assert_eq!(decode(&bypass, 6, 13, &[(&[], 10), (&[], 3)]), mismatch);
    assert_eq!(decode(&bypass, 6, 4, &[(&[], 3), (&[], 1)]), mismatch);
}

#[test]
fn buffers() {
    let coded = Coded {
        bitplanes: 1,
        passes: 1,
        segments: std::iter::once(Segment {
            data: &[0],
            passes: 1,
        }),
    };
    let mut decoder = BlockDecoder::new();
    let mut encoder = BlockEncoder::new();
    for (len, stride, valid) in [
        (64, 8, true),
        (63, 8, false),
        // The last row needs no padding.
        (7 * 10 + 8, 10, true),
        (7 * 10 + 7, 10, false),
        (1000, 7, false),
        (1000, 0, false),
        (1000, usize::MAX, false),
        (1000, usize::MAX / 7, false),
    ] {
        let expected = (!valid).then_some(Error::BufferTooSmall);
        let mut samples = vec![1u32; len];
        let result = decoder.decode(&BLOCK, coded.clone(), Mode::Strict, &mut samples, stride);
        assert_eq!(result.err(), expected, "{len} {stride}");
        let result = encoder.encode(&BLOCK, &samples, stride, None);
        assert_eq!(result.err(), expected, "{len} {stride}");
    }
}

#[test]
fn wrong_segmentation_symbol() {
    let block = Block {
        style: Style {
            segmentation_symbols: true,
            ..Style::default()
        },
        ..BLOCK
    };
    // Without any data the decoder reads 1 bits.
    let segments = [Segment {
        data: &[],
        passes: 4,
    }];
    let coded = Coded {
        bitplanes: 2,
        passes: 4,
        segments: segments.iter().copied(),
    };
    let mut decoder = BlockDecoder::new();
    let mut out = [7u32; 64];
    let result = decoder.decode(&block, coded.clone(), Mode::Strict, &mut out, 8);
    let error = result.err().unwrap();
    assert_eq!(error, Error::SegmentationSymbol { pass: 0 });
    assert_eq!(out, [7; 64], "output is unchanged");
    let model = reference::decode(8, 8, block.orientation, block.style, 2, 4, &[(&[], 4)]);
    assert_eq!(model.bad_symbols[0], 0);
    let result = decoder.decode(&block, coded.clone(), Mode::Lenient, &mut out, 8);
    let wrong = result.unwrap().wrong_segmentation_symbols();
    assert_eq!(usize::from(wrong), model.bad_symbols.len());
}

/// A row of coefficients that are all significant from the first bit-plane on.
/// Then the raw significance propagation pass takes no bits, and the raw
/// refinement pass after it takes one for each coefficient.
fn decode_raw_bits(bits: usize, passes: u8, raw: &[u8], mode: Mode) -> Result<Vec<u32>, Error> {
    let block = Block {
        width: bits,
        height: 1,
        style: Style {
            bypass: true,
            ..Style::default()
        },
        ..BLOCK
    };
    let mut encoder = BlockEncoder::new();
    let encoded = encoder
        .encode(&block, &vec![0x1Fu32; bits], bits, Some(10))
        .unwrap();
    let segments = [
        encoded.segments().next().unwrap(),
        Segment {
            data: raw,
            passes: 2,
        },
    ];
    let coded = Coded {
        bitplanes: 5,
        passes,
        segments: segments.iter().copied(),
    };
    let mut out = vec![7; bits];
    let mut decoder = BlockDecoder::new();
    let result = decoder.decode(&block, coded.clone(), mode, &mut out, bits);
    match result {
        Ok(_) => Ok(out),
        Err(error) => {
            assert!(out.iter().all(|&sample| sample == 7), "output is unchanged");
            Err(error)
        }
    }
}

#[test]
fn invalid_stuffing_in_raw_segments() {
    // The data, and the number of bits up to the end of the first 0xFF byte
    // that is not followed by a stuffed zero bit.
    let cases: [(&[u8], usize); 11] = [
        (&[], usize::MAX),
        (&[0xFF], 8),
        (&[0xFF, 0x80], 8),
        (&[0xFF, 0xFF], 8),
        (&[0xFF, 0x7F], usize::MAX),
        (&[0x00, 0xFF], 16),
        (&[0x00, 0xFF, 0x90, 0x00], 16),
        (&[0x80, 0xFE, 0x90], usize::MAX),
        (&[0xFF, 0x00, 0xFF], 23),
        (&[0xFF, 0x7F, 0xFF, 0x00, 0xFF, 0x8F], 38),
        (&[1, 2, 3, 4, 5, 6, 7, 8, 9, 0xFF, 0xFF, 0x00], 80),
    ];
    let error = Err(Error::RawStuffing { pass: 10 });
    for (raw, limit) in cases {
        for bits in 1..=100 {
            let lenient = decode_raw_bits(bits, 12, raw, Mode::Lenient);
            assert!(lenient.is_ok());
            let expected = if bits >= limit {
                error.clone()
            } else {
                lenient
            };
            let strict = decode_raw_bits(bits, 12, raw, Mode::Strict);
            assert_eq!(strict, expected, "{bits} bits of {raw:02X?}");
            // Without the refinement pass no bit is taken.
            assert!(decode_raw_bits(bits, 11, raw, Mode::Strict).is_ok());
            assert!(decode_raw_bits(bits, 10, raw, Mode::Strict).is_ok());
        }
    }
    // Arithmetic segments may contain such bytes: they are markers there.
    for bad in [&[0x00, 0xFF, 0x80][..], &[0x12, 0xFF]] {
        assert_eq!(decode(&BLOCK, 5, 13, &[(bad, 13)]), None);
    }
}

#[test]
fn errors_have_messages() {
    for error in [
        Error::InvalidSize,
        Error::TooManyBitplanes,
        Error::TooManyPasses,
        Error::SegmentMismatch,
        Error::BufferTooSmall,
        Error::OutOfMemory,
        Error::SegmentationSymbol { pass: 3 },
        Error::RawStuffing { pass: 10 },
    ] {
        assert_ne!(error.to_string(), "");
    }
}

#[derive(Default)]
struct Log {
    open: bool,
    passes: Vec<(PassKind, bool)>,
}

impl PassObserver for Log {
    fn begin(&mut self) {
        assert!(!self.open);
        self.open = true;
    }

    fn end(&mut self, kind: PassKind, raw: bool) {
        assert!(self.open);
        self.open = false;
        self.passes.push((kind, raw));
    }
}

#[test]
fn observer_sees_every_pass() {
    let block = Block {
        style: Style {
            bypass: true,
            segmentation_symbols: true,
            ..Style::default()
        },
        ..BLOCK
    };
    let samples: Vec<u32> = (0..64).map(|at| at * at % 97).collect();
    let mut encoder = BlockEncoder::new();
    let encoded = encoder.encode(&block, &samples, 8, None).unwrap();
    assert_eq!(encoded.passes(), 19);
    let mut decoder = BlockDecoder::new();
    for passes in 0..=19 {
        let coded = Coded {
            bitplanes: encoded.bitplanes(),
            passes,
            segments: encoded.segments(),
        };
        let mut log = Log::default();
        let mut out = [0u32; 64];
        decoder
            .decode_observed(&block, coded, Mode::Strict, &mut out, 8, &mut log)
            .unwrap();
        // The rule of Table D.9, for passes counted from 0.
        let expected: Vec<(PassKind, bool)> = (0..passes)
            .map(|pass| match pass % 3 {
                0 => (PassKind::Cleanup, false),
                1 => (PassKind::Significance, pass >= 10),
                _ => (PassKind::Refinement, pass >= 10),
            })
            .collect();
        assert!(!log.open);
        assert_eq!(log.passes, expected);
    }
}

/// Segments may come from any iterator, and only those that are needed are taken.
#[test]
fn segments_are_taken_as_needed() {
    let block = Block {
        style: Style {
            terminate_each_pass: true,
            ..Style::default()
        },
        ..BLOCK
    };
    let samples: Vec<u32> = (0..64).map(|at| at * 5 % 23).collect();
    let mut encoder = BlockEncoder::new();
    let encoded = encoder.encode(&block, &samples, 8, None).unwrap();
    // One buffer and a list of end offsets.
    let ends: Vec<usize> = encoded
        .segments()
        .scan(0, |end, segment| {
            *end += segment.data.len();
            Some(*end)
        })
        .collect();
    let mut taken = 0;
    let mut start = 0;
    let segments = ends.iter().map(|&end| {
        taken += 1;
        let data = &encoded.data()[start..end];
        start = end;
        Segment { data, passes: 1 }
    });
    let coded = Coded {
        bitplanes: encoded.bitplanes(),
        passes: encoded.passes() - 3,
        segments,
    };
    let mut out = [0u32; 64];
    let mut decoder = BlockDecoder::new();
    let decoded = decoder
        .decode(&block, coded, Mode::Strict, &mut out, 8)
        .unwrap();
    assert_eq!(decoded.uniform_lowest_plane(), Some(1));
    assert_eq!(taken, encoded.passes() - 3);
}
