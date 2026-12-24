// SPDX-License-Identifier: MIT OR Apache-2.0

//! Statistics about the quads of a block, as the encoder sees them. Simple, not fast.

use crate::j2c::ht::encode::{check, Parameters};
use crate::j2c::ht::tables::{known_bits, ENCODE_FIRST_ROW, ENCODE_LEFT, ENCODE_OTHER_ROWS};
use crate::j2c::ht::Error;

/// What the cleanup pass codes for a quad (7.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Quad {
    /// Whether it is in the first row of quads.
    pub(crate) first_row: bool,
    /// The significance pattern `rho_q`: bit j for sample j in the order of Figure 2, which is down
    /// the first column, then down the second one.
    pub(crate) significance: u8,
    /// The largest exponent `E_n` in the quad, 0 if no sample is significant.
    pub(crate) largest_exponent: u8,
    /// The exponent predictor `kappa_q`.
    pub(crate) predictor: u8,
    /// The unsigned residual `u_q`. The exponent bound `U_q` is `predictor + u`.
    pub(crate) u: u8,
    /// The pattern EMB^k that comes with the codeword the encoder chooses, 0 without a
    /// codeword. The `MagSgn` field of a significant sample has `U_q` bits, and one less if its bit is
    /// set here.
    pub(crate) known_bits: u8,
}

/// Calls `visit` for each quad in coding order: row by row, from left to right.
///
/// The arguments are those of `Encoder::encode`. The number of passes
/// has no influence. Samples that a quad has outside of the block are not significant.
///
/// # Errors
///
/// The same as for `Encoder::encode`, before the first call of `visit`.
pub(crate) fn visit_quads(
    parameters: &Parameters,
    samples: &[i32],
    stride: usize,
    mut visit: impl FnMut(Quad),
) -> Result<(), Error> {
    check(parameters, samples.len(), stride)?;
    let Parameters {
        width,
        height,
        bitplanes,
        plane,
        ..
    } = *parameters;
    let fits = |sample: &i32| u64::from(sample.unsigned_abs()) >> bitplanes == 0;
    if !samples
        .chunks(stride)
        .take(height)
        .all(|line| line[..width].iter().all(fits))
    {
        return Err(Error::Exponent);
    }
    // Table 1: the number of bits of 2 * magnitude - 1. Outside of the block it is 0.
    let exponent = |x: usize, y: usize| {
        if x >= width || y >= height {
            return 0;
        }
        match u64::from(samples[y * stride + x].unsigned_abs() >> plane) {
            0 => 0,
            magnitude => (2 * magnitude - 1).bit_width(),
        }
    };
    for top in (0..height).step_by(2) {
        let first_row = top == 0;
        let table = if first_row {
            &ENCODE_FIRST_ROW
        } else {
            &ENCODE_OTHER_ROWS
        };
        let mut left = 0;
        for x in (0..width).step_by(2) {
            let own = [(0, 0), (0, 1), (1, 0), (1, 1)].map(|(i, j)| exponent(x + i, top + j));
            let largest = own.into_iter().fold(0, u32::max);
            let mut rho = 0;
            let mut has_largest = 0;
            for (j, e) in own.into_iter().enumerate() {
                rho |= u32::from(e != 0) << j;
                has_largest |= u32::from(e != 0 && e == largest) << j;
            }
            let mut above = [0; 4];
            if !first_row {
                let columns = [x.wrapping_sub(1), x, x + 1, x + 2];
                above = columns.map(|column| exponent(column, top - 1));
            }
            // Formula (2), with the bits where the table has them. In the first row they come
            // from the quad to the left only.
            let near = |a: u32, b: u32| u32::from(a != 0 || b != 0);
            let context = left | near(above[0], above[1]) << 8 | near(above[2], above[3]) << 10;
            // Formulas (5) and (6)
            let mut predictor = 1;
            if rho.count_ones() > 1 {
                predictor = above.into_iter().fold(2, u32::max) - 1;
            }
            let u = largest.max(predictor) - predictor;
            // Formula (F.5): the EMB pattern is 0 if the residual is.
            let index = context | rho | if u != 0 { has_largest << 4 } else { 0 };
            let entry = table[index as usize % table.len()];
            left = entry & ENCODE_LEFT;
            visit(Quad {
                first_row,
                significance: rho as u8,
                largest_exponent: largest as u8,
                predictor: predictor as u8,
                u: u as u8,
                known_bits: known_bits(entry),
            });
        }
    }
    Ok(())
}
