// SPDX-License-Identifier: MIT OR Apache-2.0

use core::ops::Range;

use crate::error::DecodingError;
use crate::j2c::decode::{reversible_exact, Result};
use crate::j2c::idwt::{LineReconstruction, SubBandRows};

/// Rows whose samples `f32` can't hold are stored as `i32` bits and marked in
/// `rows`, one bitset per component. `bounds` holds each component's
/// reconstruction bound (see `reversible_exact`).
#[cfg(feature = "parallel")]
#[derive(Clone, Copy, Default)]
pub(super) struct BatchIntegers {
    pub(super) bounds: [Option<u64>; 4],
    pub(super) rows: [[u64; 8]; 4],
}

#[cfg(feature = "parallel")]
type HeldRows<'a> = (&'a mut Option<u64>, &'a mut [u64; 8]);

#[cfg(feature = "parallel")]
impl BatchIntegers {
    /// `idwt::streamed_batch_rows` caps batches at 512 rows.
    pub(super) const MAX_ROWS: usize = 512;

    pub(super) fn holds_integers(&self, component: usize, row: usize) -> bool {
        self.rows
            .get(component)
            .and_then(|rows| rows.get(row / 64))
            .is_some_and(|bits| bits & (1 << (row % 64)) != 0)
    }
}

/// `held` receives the line's bound and marks the rows written to `out` as
/// integer bits.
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
            _ => row.copy_values_into(chunk, 0.0),
        }
    }
    if let Some((bound, _)) = held {
        *bound = line.output_bound();
    }
    Ok(())
}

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
