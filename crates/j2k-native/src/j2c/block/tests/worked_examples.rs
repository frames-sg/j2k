// SPDX-License-Identifier: MIT OR Apache-2.0

//! The examples printed in T.800.

use super::support::reference;
use crate::j2c::block::{
    Block, BlockDecoder, BlockEncoder, Coded, Mode, Orientation, Segment, Style,
};

/// Decodes a column of coefficients in the default style.
fn decode_column(
    height: usize,
    orientation: Orientation,
    bitplanes: u8,
    passes: u8,
    all_passes: u8,
    data: &[u8],
) -> Vec<i32> {
    let block = Block {
        width: 1,
        height,
        orientation,
        style: Style::default(),
    };
    let segments = [Segment {
        data,
        passes: all_passes,
    }];
    let coded = Coded {
        bitplanes,
        passes,
        segments: segments.iter().copied(),
    };
    let mut out = vec![0u32; height];
    BlockDecoder::new()
        .decode(&block, coded.clone(), Mode::Strict, &mut out, 1)
        .unwrap();
    out.into_iter().map(signed).collect()
}

fn signed(sample: u32) -> i32 {
    let magnitude = (sample & 0x7FFF_FFFF) as i32;
    if sample >> 31 == 1 {
        -magnitude
    } else {
        magnitude
    }
}

fn sign_magnitude(value: i32) -> u32 {
    value.unsigned_abs() | u32::from(value < 0) << 31
}

/// J.10.4: the two code-blocks of the 1 x 9 image.
#[test]
fn j10_code_blocks_decode() {
    // Table J.20: Mb = 9 with 3 missing bit-planes, 16 passes, 6 bytes.
    let first = [0x01, 0x8F, 0x0D, 0xC8, 0x75, 0x5D];
    assert_eq!(
        decode_column(5, Orientation::LL, 6, 16, 16, &first),
        [-26, -22, -30, -32, -19]
    );
    // Table J.21: Mb = 10 with 7 missing bit-planes, 7 passes, 3 bytes.
    let second = [0x0F, 0xB1, 0x76];
    assert_eq!(
        decode_column(4, Orientation::LH, 3, 7, 7, &second),
        [1, 5, 1, 0]
    );
}

/// The segments of the example end as D.4.2 describes, although its COD marker
/// does not signal predictable termination. FLUSH gives another last byte.
#[test]
fn j10_code_blocks_encode() {
    let cases: [(&[i32], Orientation, u8, &[u8]); 2] = [
        (
            &[-26, -22, -30, -32, -19],
            Orientation::LL,
            6,
            &[0x01, 0x8F, 0x0D, 0xC8, 0x75, 0x5D],
        ),
        (&[1, 5, 1, 0], Orientation::LH, 3, &[0x0F, 0xB1, 0x76]),
    ];
    let mut encoder = BlockEncoder::new();
    for (values, orientation, bitplanes, bytes) in cases {
        let samples: Vec<u32> = values.iter().copied().map(sign_magnitude).collect();
        for predictable_termination in [true, false] {
            let block = Block {
                width: 1,
                height: values.len(),
                orientation,
                style: Style {
                    predictable_termination,
                    ..Style::default()
                },
            };
            let encoded = encoder.encode(&block, &samples, 1, None).unwrap();
            assert_eq!(encoded.bitplanes(), bitplanes);
            assert_eq!(encoded.passes(), 3 * bitplanes - 2);
            if predictable_termination {
                assert_eq!(encoded.data(), bytes);
            } else {
                let same = bytes.len() - 1;
                assert_eq!(encoded.data()[..same], bytes[..same]);
            }
            let decoded = decode_column(
                values.len(),
                orientation,
                bitplanes,
                encoded.passes(),
                encoded.passes(),
                encoded.data(),
            );
            assert_eq!(decoded, values);
        }
    }
}

/// Table D.6: which pass codes which bit of the column 10, 1, 3, -7.
#[test]
fn table_d6_passes() {
    let values = [10, 1, 3, -7];
    let samples: Vec<u32> = values.iter().copied().map(sign_magnitude).collect();
    let block = Block {
        width: 1,
        height: 4,
        orientation: Orientation::LL,
        style: Style::default(),
    };
    let mut encoder = BlockEncoder::new();
    let encoded = encoder.encode(&block, &samples, 1, None).unwrap();
    assert_eq!((encoded.bitplanes(), encoded.passes()), (4, 10));

    // The values after each pass, and the lowest bit-plane reached.
    let table = [
        ([8, 0, 0, 0], [3, 3, 3, 3]),   // cleanup: 1+ 0 0 0
        ([8, 0, 0, 0], [3, 2, 3, 3]),   // significance: 0 for the second
        ([8, 0, 0, 0], [2, 2, 3, 3]),   // refinement: 0 for the first
        ([8, 0, 0, -4], [2, 2, 2, 2]),  // cleanup: 0 1-
        ([8, 0, 2, -4], [2, 1, 1, 2]),  // significance: 0 1+
        ([10, 0, 2, -6], [1, 1, 1, 1]), // refinement: 1 1
        ([10, 0, 2, -6], [1, 1, 1, 1]), // cleanup: nothing left
        ([10, 1, 2, -6], [1, 0, 1, 1]), // significance: 1+
        ([10, 1, 3, -7], [0, 0, 0, 0]), // refinement: 0 1 1
        ([10, 1, 3, -7], [0, 0, 0, 0]), // cleanup: nothing left
    ];
    let segments: Vec<Segment> = encoded.segments().collect();
    let mut decoder = BlockDecoder::new();
    for (pass, (expected, lowest)) in table.into_iter().enumerate() {
        let mut out = [0u32; 4];
        let coded = Coded {
            bitplanes: 4,
            passes: pass as u8 + 1,
            segments: segments.iter().copied(),
        };
        let decoded = decoder
            .decode(&block, coded.clone(), Mode::Strict, &mut out, 1)
            .unwrap();
        assert_eq!(out.map(signed), expected, "pass {pass}");
        let found = [0, 1, 2, 3].map(|y| decoded.lowest_plane(0, y).unwrap());
        assert_eq!(found, lowest, "pass {pass}");
    }
}

/// The plain coder in `support` must reproduce the examples too.
#[test]
fn reference_decodes_j10() {
    let cases: [(&[i64], Orientation, u32, &[u8]); 2] = [
        (
            &[-26, -22, -30, -32, -19],
            Orientation::LL,
            6,
            &[0x01, 0x8F, 0x0D, 0xC8, 0x75, 0x5D],
        ),
        (&[1, 5, 1, 0], Orientation::LH, 3, &[0x0F, 0xB1, 0x76]),
    ];
    for (values, orientation, bitplanes, data) in cases {
        let passes = 3 * bitplanes - 2;
        let model = reference::decode(
            1,
            values.len(),
            orientation,
            Style::default(),
            bitplanes,
            passes,
            &[(data, passes)],
        );
        for (at, &value) in values.iter().enumerate() {
            assert_eq!(model.magnitude[at], value.unsigned_abs());
            assert_eq!(model.negative()[at], value < 0);
        }
        // Tables J.22 and J.23 list this many decisions.
        assert_eq!(model.decisions, if values.len() == 5 { 34 } else { 16 });
    }
}
