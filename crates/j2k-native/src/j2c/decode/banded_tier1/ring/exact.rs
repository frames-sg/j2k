// SPDX-License-Identifier: MIT OR Apache-2.0

//! The rows a checked tile's batches keep as integers, for the exact
//! integer inverse RCT (see `reversible_exact`).

use core::ops::Range;

use crate::error::DecodingError;
use crate::j2c::decode::{reversible_exact, Result};
use crate::j2c::idwt::{LineReconstruction, SubBandRows};

/// What a batch of a tile whose inverse RCT follows checked reconstructions
/// holds besides its rows (see `reversible_exact`): for each component, the
/// bound its reconstruction gave once it reconstructed the batch, and the
/// rows that hold its integers, as their `i32` bits, because `f32` can't
/// hold their samples.
#[cfg(feature = "parallel")]
#[derive(Clone, Copy, Default)]
pub(super) struct BatchIntegers {
    pub(super) bounds: [Option<u64>; 4],
    pub(super) rows: [[u64; 8]; 4],
}

/// A component's part of a [`BatchIntegers`]: its bound and its rows that
/// hold integers.
#[cfg(feature = "parallel")]
type HeldRows<'a> = (&'a mut Option<u64>, &'a mut [u64; 8]);

#[cfg(feature = "parallel")]
impl BatchIntegers {
    /// The rows a batch's bitsets cover; batches hold at most 512 rows (see
    /// `idwt::streamed_batch_rows`).
    pub(super) const MAX_ROWS: usize = 512;

    pub(super) fn holds_integers(&self, component: usize, row: usize) -> bool {
        self.rows
            .get(component)
            .and_then(|rows| rows.get(row / 64))
            .is_some_and(|bits| bits & (1 << (row % 64)) != 0)
    }
}

/// The next rows of `line`, from row `first_y`, through `rows`, into `out`,
/// `width` samples each. With `held`, a row whose samples `f32` can't hold
/// goes into `out` as its integers' bits, and is marked there, and the
/// line's bound after the rows is recorded.
#[cfg(feature = "parallel")]
pub(super) fn reconstruct_rows_into(
    line: &mut LineReconstruction<'_>,
    rows: &mut dyn SubBandRows,
    (out, mut held): (&mut [f32], Option<HeldRows<'_>>),
    (first_y, width): (u32, usize),
) -> Result<()> {
    if let Some((_, marked)) = held.as_mut() {
        **marked = [0; 8];
    }
    for (index, chunk) in out.chunks_exact_mut(width).enumerate() {
        let row = line
            .next_row_final(rows)?
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        let expected = u32::try_from(index)
            .ok()
            .and_then(|index| first_y.checked_add(index));
        if Some(row.y) != expected || row.samples.len() != width {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        match (row.integers, held.as_mut()) {
            (Some(integers), Some((_, marked)))
                if reversible_exact::row_keeps_integers(integers) =>
            {
                let bits = marked
                    .get_mut(index / 64)
                    .ok_or(DecodingError::CodeBlockDecodeFailure)?;
                *bits |= 1 << (index % 64);
                reversible_exact::store_integer_bits(integers, chunk);
            }
            _ => chunk.copy_from_slice(row.samples),
        }
    }
    if let Some((bound, _)) = held {
        *bound = line.output_bound();
    }
    Ok(())
}

/// Whether a checked tile's batch rows `rows` take the `f32` inverse RCT as
/// they are: none of them holds integers, and the bounds of the first three
/// components show the transform exact.
#[cfg(feature = "parallel")]
pub(super) fn batch_rct_fits(
    integers: &BatchIntegers,
    rows: Range<usize>,
    components: usize,
) -> bool {
    let holds = rows
        .clone()
        .any(|row| (0..components).any(|component| integers.holds_integers(component, row)));
    !holds && reversible_exact::bounds_fit_rct(&integers.bounds)
}
