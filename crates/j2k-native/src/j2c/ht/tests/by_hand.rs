// SPDX-License-Identifier: MIT OR Apache-2.0

//! Small blocks whose bytes were worked out by hand from T.814, and checks of the code tables.
//! T.814 itself has no worked examples.
use super::support::annex_c::{Row, TABLE_0, TABLE_1};
use super::support::blocks::at_true_places;
use crate::j2c::ht::{visit_quads, Block, Decoder, Encoder, Error, Parameters, Quad};
use std::prelude::rust_2021::*;
use std::vec;

struct Example {
    size: (usize, usize),
    bitplanes: u8,
    plane: u8,
    passes: u8,
    samples: &'static [i32],
    cleanup: &'static [u8],
    refinement: &'static [u8],
}

const EXAMPLES: [Example; 6] = [
    // One quad with rho = 1 and context 0. MEL: symbol 1 is a 0 bit. E = 1 = kappa, so u_off = 0
    // and the codeword is 0x06 with 4 bits. The four 1 bits before it make 0x6F. MagSgn has
    // one field of one bit, the sign: 0, filled up with 1 bits, is 0xFE. The MEL bit takes a
    // byte of its own, 0x00. Scup = 3 replaces the end of 6F FF by 63 00.
    Example {
        size: (1, 1),
        bitplanes: 1,
        plane: 0,
        passes: 1,
        samples: &[1],
        cleanup: &[0xFE, 0x00, 0x63, 0x00],
        refinement: &[],
    },
    // With the other sign the MagSgn byte is 0xFF, which is left out.
    Example {
        size: (1, 1),
        bitplanes: 1,
        plane: 0,
        passes: 1,
        samples: &[-1],
        cleanup: &[0x00, 0x63, 0x00],
        refinement: &[],
    },
    // Two quads in the first row. 5: E = 4, u = 3, codeword 0x3F (7 bits), v = 8 with three
    // bits, 000. -9: context 1, E = 5, u = 4, codeword 0x1F (7), v = 17 with four bits, 1000.
    // MagSgn: 0001000 and a 1 bit, 0x88. MEL: symbol 1 for the first quad, and symbol 1
    // because both residuals are greater than 2: bits 00. The residuals are coded as 1 and 2:
    // "1", "01". VLC: 1111 111, then a stuffed 0, is 0x7F. 1110 1111 is 0xF7. 100 1 01 is
    // 0x29 with two bits free, which are those of MEL. Scup = 4.
    Example {
        size: (4, 1),
        bitplanes: 4,
        plane: 0,
        passes: 1,
        samples: &[5, 0, -9, 0],
        cleanup: &[0x88, 0x29, 0xF7, 0x74, 0x00],
        refinement: &[],
    },
    // Two rows of quads. First: rho = 8, E = 4, u = 3, codeword 0x3D (6), residual "001" and
    // suffix 0, v = 11 with three bits, 110. Second: rho = 9 with context 4, because the
    // sample above on the right is significant. kappa = 4 - 1 = 3 = U, codeword 0x77 (7),
    // v = 4 and 2 with three bits each, 001 and 010. MagSgn: 11000101 is 0xA3, 0 is 0xFE.
    // VLC: 1111 1011 is 0xDF, 11 001 0 11 is 0xD3, 10111 is 0x1D, together with the MEL bit 0.
    Example {
        size: (2, 4),
        bitplanes: 3,
        plane: 0,
        passes: 1,
        samples: &[0, 0, 0, -6, 3, 0, 0, 2],
        cleanup: &[0xA3, 0xFE, 0x1D, 0xD3, 0xD4, 0x00],
        refinement: &[],
    },
    // Cleanup at bit-plane 1: magnitudes 2 and 0. E = 2, u = 1, codeword 0x3F, residual "1",
    // v = 2 with one bit, 0. SigProp: the second sample has a significant neighbour, bit 1,
    // and its sign, 1. Zeros at the end would be left out.
    Example {
        size: (2, 1),
        bitplanes: 3,
        plane: 1,
        passes: 2,
        samples: &[5, -1],
        cleanup: &[0xFE, 0x17, 0x73, 0x00],
        refinement: &[0x03],
    },
    // The same with MagRef: a 1 bit from the other end, in a byte of its own.
    Example {
        size: (2, 1),
        bitplanes: 3,
        plane: 1,
        passes: 3,
        samples: &[5, -1],
        cleanup: &[0xFE, 0x17, 0x73, 0x00],
        refinement: &[0x03, 0x01],
    },
];

#[test]
fn examples() {
    let (mut e, mut d) = (Encoder::new(), Decoder::new());
    for (i, x) in EXAMPLES.iter().enumerate() {
        let (width, height) = x.size;
        let missing = x.bitplanes - x.plane - 1;
        let block = Block {
            width,
            height,
            bitplanes: x.bitplanes,
            missing,
            passes: x.passes,
            cleanup: x.cleanup,
            refinement: x.refinement,
            vertically_causal: false,
        };
        let mut out = vec![7; width * height];
        d.decode(&block, &mut out, width).unwrap();
        // Without the half below the last bit-plane.
        let values: Vec<i32> = at_true_places(&out, x.bitplanes)
            .iter()
            .map(|&s| {
                if s >> 31 == 1 {
                    -(s & 0x7FFF_FFFF).cast_signed()
                } else {
                    s.cast_signed()
                }
            })
            .collect();
        // With two passes the lowest bit of the first sample is not known: 4 and a half of 2.
        let want = if x.passes == 2 {
            &[5, -1][..]
        } else {
            x.samples
        };
        assert_eq!(values, want, "example {i}");

        let p = Parameters {
            width,
            height,
            bitplanes: x.bitplanes,
            plane: x.plane,
            passes: x.passes,
            vertically_causal: false,
        };
        let coded = e.encode(&p, x.samples, width).unwrap();
        assert_eq!(coded.cleanup, x.cleanup, "example {i}");
        assert_eq!(coded.refinement, x.refinement, "example {i}");
        assert_eq!(coded.missing, missing);
    }
}

/// The words themselves, for the last two examples: sign, magnitude from bit 30 down, and a half.
#[test]
fn words() {
    let mut d = Decoder::new();
    let mut check = |block: Block, want: &[u32]| {
        let mut out = [7; 4];
        d.decode(&block, &mut out, block.width).unwrap();
        assert_eq!(&out[..want.len()], want, "{block:x?}");
    };
    // One of three bit-planes is missing, so the cleanup pass is at bit 29.
    let block = Block {
        width: 2,
        height: 1,
        bitplanes: 3,
        missing: 1,
        passes: 1,
        cleanup: &[0xFE, 0x17, 0x73, 0x00],
        refinement: &[0x03],
        vertically_causal: false,
    };
    // Magnitude 2 at bit 29, with a half. The segment does not matter with one pass.
    check(block, &[0x5000_0000, 0]);
    // The second sample is 1 at bit 28.
    check(Block { passes: 2, ..block }, &[0x5000_0000, 0x9800_0000]);
    // MagRef adds a 1 to the first sample, from the same byte or from one of its own, or a 0.
    check(Block { passes: 3, ..block }, &[0x5800_0000, 0x9800_0000]);
    check(
        Block {
            passes: 3,
            refinement: &[3, 1],
            ..block
        },
        &[0x5800_0000, 0x9800_0000],
    );
    check(
        Block {
            passes: 3,
            refinement: &[3, 0],
            ..block
        },
        &[0x4800_0000, 0x9800_0000],
    );
    // The number of bit-planes changes nothing, and the block moves down with `missing`.
    check(
        Block {
            bitplanes: 1,
            ..block
        },
        &[0x5000_0000, 0],
    );
    check(
        Block {
            missing: 28,
            passes: 3,
            ..block
        },
        &[11, 0x8000_0003],
    );
    // The refinement passes are left out.
    check(
        Block {
            missing: 29,
            passes: 3,
            ..block
        },
        &[5, 0],
    );
    check(
        Block {
            missing: 30,
            passes: 3,
            ..block
        },
        &[2, 0],
    );
    check(
        Block {
            passes: 3,
            refinement: &[],
            ..block
        },
        &[0x5000_0000, 0],
    );
    // A magnitude of 2 is too large by one bit-plane now, and looks like a sign.
    check(
        Block {
            missing: 0,
            ..block
        },
        &[0xA000_0000, 0],
    );
    check(Block { passes: 0, ..block }, &[0, 0]);
}

/// All errors there are, and damage that is none.
#[expect(clippy::too_many_lines, reason = "one list of damaged blocks")]
#[test]
fn violations() {
    let mut d = Decoder::new();
    let good = Block {
        width: 2,
        height: 1,
        bitplanes: 3,
        missing: 1,
        passes: 3,
        cleanup: &[0xFE, 0x17, 0x73, 0x00],
        refinement: &[0x03],
        vertically_causal: false,
    };
    let mut check = |block: Block, error| {
        let mut out = [0; 4096];
        assert_eq!(
            d.decode(&block, &mut out, block.width.max(1)).err(),
            error,
            "{block:x?}"
        );
    };
    check(good, None);
    check(Block { width: 0, ..good }, Some(Error::Size));
    check(
        Block {
            width: 65,
            height: 64,
            ..good
        },
        Some(Error::Size),
    );
    check(
        Block {
            height: 1025,
            ..good
        },
        Some(Error::Size),
    );
    check(
        Block {
            bitplanes: 0,
            ..good
        },
        Some(Error::Bitplanes),
    );
    check(
        Block {
            bitplanes: 32,
            ..good
        },
        Some(Error::Bitplanes),
    );
    check(
        Block {
            missing: 31,
            ..good
        },
        Some(Error::Bitplanes),
    );
    // U_q is 2, and at most `missing` + 2.
    check(Block { missing: 0, ..good }, None);
    check(Block { passes: 4, ..good }, Some(Error::Passes));
    check(
        Block {
            cleanup: &[],
            ..good
        },
        Some(Error::CleanupLength),
    );
    check(
        Block {
            cleanup: &[0x00],
            ..good
        },
        Some(Error::CleanupLength),
    );
    let mut long = vec![0; 65535];
    check(
        Block {
            cleanup: &long,
            ..good
        },
        Some(Error::SuffixLength),
    );
    // Scup of 1, of 5, and of 4095.
    check(
        Block {
            cleanup: &[0xFE, 0x17, 0x71, 0x00],
            ..good
        },
        Some(Error::SuffixLength),
    );
    check(
        Block {
            cleanup: &[0xFE, 0x17, 0x75, 0x00],
            ..good
        },
        Some(Error::SuffixLength),
    );
    check(
        Block {
            cleanup: &[0xFF; 5000],
            ..good
        },
        Some(Error::SuffixLength),
    );

    // The second quad of the second example has U_q = 5.
    let two = Block {
        width: 4,
        bitplanes: 4,
        missing: 3,
        passes: 1,
        cleanup: &[0x88, 0x29, 0xF7, 0x74, 0x00],
        ..good
    };
    check(two, None);
    check(Block { missing: 2, ..two }, Some(Error::Exponent));

    // More missing bit-planes than there are.
    check(Block { missing: 3, ..good }, None);
    // Too few VLC bits: the zeros after the end give a residual of 5, which does not fit.
    check(
        Block {
            cleanup: &[0xFE, 0x17, 0x72, 0x00],
            ..good
        },
        Some(Error::Exponent),
    );
    check(
        Block {
            cleanup: &[0xFE, 0x17, 0x72, 0x00],
            missing: 5,
            ..good
        },
        None,
    );
    // 0xFF at an end, and any length.
    check(
        Block {
            cleanup: &[0xFF, 0x17, 0x73, 0x00],
            ..good
        },
        None,
    );
    check(
        Block {
            refinement: &[0x03, 0xFF],
            ..good
        },
        None,
    );
    long = vec![0x55; 70_000];
    check(
        Block {
            refinement: &long,
            ..good
        },
        None,
    );
    long.extend([0x17, 0x73, 0x00]);
    check(
        Block {
            cleanup: &long,
            ..good
        },
        None,
    );
    // The third example has significant samples in both columns and in the last line.
    let four = Block {
        width: 2,
        height: 4,
        missing: 2,
        passes: 1,
        cleanup: &[0xA3, 0xFE, 0x1D, 0xD3, 0xD4, 0x00],
        ..good
    };
    check(four, None);
    check(Block { width: 1, ..four }, None);
    check(Block { height: 3, ..four }, None);
}

/// `refine` without the cleanup pass before it gives some words, but no panic.
#[test]
fn refine_alone() {
    let block = Block {
        width: 63,
        height: 65,
        bitplanes: 31,
        missing: 4,
        passes: 3,
        cleanup: &[],
        refinement: &[0xA5; 900],
        vertically_causal: false,
    };
    let mut out = [0x1234_5678; 63 * 65];
    out[..2000].fill(0);
    let mut d = Decoder::new();
    d.refine(&block, &mut out, 63).unwrap();
    // The errors are those of `decode`, except that the cleanup segment is not looked at.
    assert_eq!(d.refine(&block, &mut out[1..], 63), Err(Error::Buffer));
    assert_eq!(
        d.refine(&Block { passes: 4, ..block }, &mut out, 63),
        Err(Error::Passes)
    );
    assert_eq!(
        d.refine(
            &Block {
                missing: 31,
                ..block
            },
            &mut out,
            63
        ),
        Err(Error::Bitplanes)
    );
    // Nothing happens without refinement passes.
    let before = out;
    for passes in [0, 1] {
        d.refine(&Block { passes, ..block }, &mut out, 63).unwrap();
    }
    d.refine(
        &Block {
            missing: 29,
            ..block
        },
        &mut out,
        63,
    )
    .unwrap();
    d.refine(
        &Block {
            refinement: &[],
            ..block
        },
        &mut out,
        63,
    )
    .unwrap();
    assert_eq!(out, before);
}

/// With 29 or more missing bit-planes the encoder gives one pass, whatever it is asked for.
#[test]
fn no_refinement_for_many_missing_bitplanes() {
    let mut e = Encoder::new();
    for (plane, passes, want) in [(1, 2, 1), (1, 3, 1), (2, 2, 2), (2, 3, 3)] {
        let p = Parameters {
            width: 4,
            height: 1,
            bitplanes: 31,
            plane,
            passes,
            vertically_causal: false,
        };
        let coded = e.encode(&p, &[7, 3, 1, -7], 4).unwrap();
        assert_eq!((coded.missing, coded.passes), (30 - plane, want));
        assert_eq!(coded.refinement.is_empty(), want == 1);
        assert_eq!(coded.sig_prop == 0, want == 1);
    }
}

/// The quads of examples two, three and four above, and of a block that is empty.
#[test]
fn quads() {
    let parameters = |width, height| Parameters {
        width,
        height,
        bitplanes: 4,
        plane: 0,
        passes: 1,
        vertically_causal: false,
    };
    let visit = |width, height, samples: &[i32]| {
        let mut quads = vec![];
        visit_quads(&parameters(width, height), samples, width, |q| {
            quads.push(q);
        })
        .unwrap();
        quads
    };
    let quad = |first_row, significance, largest_exponent, predictor, u, known_bits| Quad {
        first_row,
        significance,
        largest_exponent,
        predictor,
        u,
        known_bits,
    };
    assert_eq!(visit(1, 1, &[-1]), [quad(true, 1, 1, 1, 0, 0)]);
    // Fields of U - 1 bits: three for 5 and four for -9.
    let want = [quad(true, 1, 4, 1, 3, 1), quad(true, 1, 5, 1, 4, 1)];
    assert_eq!(visit(4, 1, &[5, 0, -9, 0]), want);
    // The predictor of the second quad comes from the 6 above it, and its u_q is 0.
    let want = [quad(true, 8, 4, 1, 3, 8), quad(false, 9, 3, 3, 0, 0)];
    assert_eq!(visit(2, 4, &[0, 0, 0, -6, 3, 0, 0, 2]), want);
    assert_eq!(visit(3, 1, &[0; 3]), [quad(true, 0, 0, 1, 0, 0); 2]);
}

/// Each context of Annex C has a complete prefix code, and every quad has a codeword.
#[test]
fn annex_c() {
    for table in [&TABLE_0[..], &TABLE_1[..]] {
        for c in 0..8 {
            let rows: Vec<&Row> = table.iter().filter(|r| r.0 == c).collect();
            // Every seven bits start with exactly one codeword.
            for bits in 0..128u8 {
                let matches = rows
                    .iter()
                    .filter(|r| bits & ((1 << r.6) - 1) == r.5)
                    .count();
                assert_eq!(matches, 1, "context {c}, bits {bits:07b}");
            }
            for r in &rows {
                let (_, rho, u_off, known, one, code, length) = **r;
                assert!((1..=7).contains(&length) && code >> length == 0);
                assert!(rho < 16 && known & !rho == 0 && one & !known == 0 && u_off < 2);
                assert!(u_off == 1 || known == 0);
                assert!(rho != 0 || (u_off == 0 && c != 0));
            }
            for rho in 0..16u8 {
                for max in (0..16u8).filter(|max| max & !rho == 0) {
                    let count = rows
                        .iter()
                        .filter(|r| r.1 == rho && (r.2 == 1) == (max != 0) && max & r.3 == r.4)
                        .count();
                    assert!(
                        count > 0 || (c == 0 && rho == 0),
                        "context {c}, {rho:x} {max:x}"
                    );
                }
            }
        }
    }
    assert_eq!((TABLE_0.len(), TABLE_1.len()), (444, 358));
}
