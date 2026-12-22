// SPDX-License-Identifier: MIT OR Apache-2.0

//! Row-streamed region IDWT.
//!
//! [`super::roi`] reconstructs each level's window as a whole buffer. This
//! computes the same windows with the same kernels, so the output is
//! identical, but holds each level as a ring of rows. A level produces its
//! window's rows top to bottom, pulling the LL rows it needs from the level
//! below, and the caller receives the last level's rows one at a time.
//!
//! Vertical lifting is streamed with the schedule of the banded IDWT (see
//! `banded::lift_arrivals`): when a level's row `n` arrives, step `k`
//! (1-based) runs on row `n - k` if that row has the step's parity. Each
//! step then reads its row's neighbours exactly as the previous step left
//! them, so every read sees the value the whole-window filter would see, and
//! a row is final as soon as the inputs its last step needs have arrived.
//!
//! A reversible component whose header bounds its transform within `i32`
//! lifts every level in `i32` lanes (see [`super::integer`]), its rings
//! holding `i32` bits, and hands its last level's rows over as `f32`
//! values. Another reversible component whose header bounds don't show its
//! `f32` transforms exact streams through the data check of
//! [`super::lines_exact`], which bounds each level from the rows it reads
//! and switches it to integers before it would pass the `f32` range.

use alloc::vec::Vec;
use core::mem::size_of;

use super::super::codestream::WaveletTransform;
use super::super::decode::{DecodeAllocationBudget, DecompositionStorage};
use super::super::rect::IntRect;
use super::super::reversible_range::HeaderLevels;
use super::banded::{
    horizontal_scratch_elements, lift_ring_arrivals, synthesize_band_row, Arithmetic, Lifting,
    RowGeometry, MIN_SIMD_ROW_WIDTH,
};
use super::horizontal::filter_row;
use super::integer;
use super::lines_exact::{self, LowSource};
use super::model::CoefficientSource;
use super::roi::interleave_samples_roi;
use super::vertical::{
    irreversible_row_scale, scale_one_row, scale_one_row_53, vertical_step_count, vertical_steps,
};
use crate::error::{DecodingError, ValidationError};
use crate::Result;

/// Rows each level keeps: the rows an arrival's steps read, one per lifting
/// step above the arrival, its own row and the row above the deepest step's
/// (see `banded::lift_arrivals`).
pub(crate) const fn ring_rows(transform: WaveletTransform) -> usize {
    vertical_step_count(transform) + 2
}

/// Samples the rings of one component's levels hold together, with the
/// scratch their rows' horizontal synthesis shares.
pub(crate) fn ring_samples(
    windows: impl IntoIterator<Item = IntRect>,
    transform: WaveletTransform,
) -> Result<usize> {
    let mut widest = 0;
    let rings = windows.into_iter().try_fold(0usize, |total, window| {
        widest = widest.max(window.width() as usize);
        level_ring_samples(window, transform).and_then(|samples| {
            total
                .checked_add(samples)
                .ok_or(ValidationError::ImageTooLarge.into())
        })
    })?;
    rings
        .checked_add(synthesis_scratch_samples(widest)?)
        .ok_or(ValidationError::ImageTooLarge.into())
}

/// Samples the ring of a level with this window holds.
pub(crate) fn level_ring_samples(window: IntRect, transform: WaveletTransform) -> Result<usize> {
    (window.width() as usize)
        .checked_mul(ring_rows(transform))
        .ok_or(ValidationError::ImageTooLarge.into())
}

/// Scratch for the horizontal synthesis of a row of the widest level.
pub(crate) fn synthesis_scratch_samples(widest: usize) -> Result<usize> {
    horizontal_scratch_elements(widest)
}

/// Samples a checked reconstruction of `windows` holds beside
/// [`ring_samples`]: a row of the last level, which receives its integer
/// rows rounded to `f32`.
pub(crate) fn checked_row_samples(windows: &[IntRect]) -> usize {
    windows.last().map_or(0, |window| window.width() as usize)
}

/// Requested bytes for the per-level descriptors one reconstruction owns.
pub(crate) fn reconstruction_metadata_bytes(levels: usize) -> Result<usize> {
    levels
        .checked_mul(size_of::<LevelRows<'static>>())
        .ok_or(ValidationError::ImageTooLarge.into())
}

/// Where the streamed IDWT reads the rows of a component's stored sub-bands.
pub(crate) trait SubBandRows {
    /// Make row `y` of `sub_band`, in absolute sub-band coordinates,
    /// readable through [`Self::samples`]. Each sub-band's rows are prepared
    /// in increasing order.
    fn prepare_row(&mut self, sub_band: usize, y: u32) -> Result<()>;

    /// The samples of `sub_band` that hold its last prepared row: row-major
    /// samples, the rectangle they cover and their row stride. Rows outside
    /// the rectangle read as zero.
    fn samples(&self, sub_band: usize) -> (&[f32], IntRect, u32);

    /// Reserve an exact-sample sidecar while this reader's storage is live.
    /// Readers whose storage cannot grow after reconstruction starts use the
    /// budget captured with the line plan. On-demand readers override this
    /// to charge their current live storage immediately.
    fn reserve_wide_samples(
        &mut self,
        wide: &mut Vec<i64>,
        count: usize,
        budget: &mut DecodeAllocationBudget,
    ) -> Result<bool> {
        budget.reserve_new(wide, count)?;
        Ok(false)
    }
}

/// Reads rows straight from sub-bands whose stored rectangles are decoded.
pub(crate) struct StoredRows<'s, 'a> {
    pub(crate) storage: &'s DecompositionStorage<'a>,
}

impl SubBandRows for StoredRows<'_, '_> {
    fn prepare_row(&mut self, _sub_band: usize, _y: u32) -> Result<()> {
        Ok(())
    }

    fn samples(&self, sub_band: usize) -> (&[f32], IntRect, u32) {
        let sub_band = &self.storage.sub_bands[sub_band];
        (
            &self.storage.coefficients[sub_band.coefficients.clone()],
            sub_band.storage_rect,
            sub_band.storage_rect.width(),
        )
    }
}

fn source(rows: &dyn SubBandRows, sub_band: usize) -> CoefficientSource<'_> {
    let (coefficients, rect, stride) = rows.samples(sub_band);
    CoefficientSource::new(coefficients, rect, stride)
}

/// One level of the streamed reconstruction.
struct LevelRows<'r> {
    window: IntRect,
    /// The level's sub-bands, in the order of [`super::super::build::Decomposition`].
    sub_bands: [usize; 3],
    ring: &'r mut [f32],
    /// Rows interleaved, filtered horizontally and scaled.
    fed: usize,
    /// Arrivals whose vertical steps have run: one per fed row, then the
    /// arrivals past the last row that finish the rows above it.
    arrived: usize,
    /// Whether the level's lifting runs in integers, its ring holding `i32`
    /// samples (see [`super::lines_exact`]).
    integer: bool,
    /// Whether the level lifts in `i32` lanes that the header proves exact
    /// (see [`super::integer`]); its ring holds `i32` samples too.
    lanes: bool,
    /// The largest magnitudes a checked level's rows have read: the LL and
    /// HL samples of its even rows, the LH and HH samples of its odd ones.
    read: [u64; 4],
    /// The bound `read` gives the samples of a checked level running in
    /// `f32`.
    bound: Option<u64>,
    /// The header bounds a checked level takes for its HL, LH and HH
    /// samples instead of reading them (see `HeaderLevels::bands`).
    header_bands: Option<[u64; 3]>,
}

impl LevelRows<'_> {
    fn width(&self) -> usize {
        self.window.width() as usize
    }

    fn height(&self) -> usize {
        self.window.height() as usize
    }

    fn slot(&self, row: usize) -> usize {
        row % (self.ring.len() / self.width())
    }

    fn row(&self, row: usize) -> &[f32] {
        let width = self.width();
        &self.ring[self.slot(row) * width..][..width]
    }

    fn row_mut(&mut self, row: usize) -> &mut [f32] {
        let width = self.width();
        let slot = self.slot(row);
        &mut self.ring[slot * width..][..width]
    }

    /// Rows that are final. Row `r` takes its last step at arrival `r + k`,
    /// where `k` is that step: the last of the transform's steps for the rows
    /// that step updates, the one before it for the others.
    fn done(&self, transform: WaveletTransform) -> usize {
        let height = self.height();
        if height == 1 {
            return self.fed;
        }
        let Some(last_arrival) = self.arrived.checked_sub(1) else {
            return 0;
        };
        let steps = vertical_step_count(transform);
        let (_, last_step_even) = vertical_steps(transform, self.window.y0)[steps - 1];
        let final_row = |row: usize| {
            let last_step = if row.is_multiple_of(2) == last_step_even {
                steps
            } else {
                steps - 1
            };
            row + last_step <= last_arrival
        };
        // Every row up to `steps` above the last arrival is final, and the
        // next one when its last step is the one before the transform's last.
        let mut done = (last_arrival + 1).saturating_sub(steps).min(height);
        while done < height && final_row(done) {
            done += 1;
        }
        done
    }

    /// Rows that no vertical step reads any more: row `r` is last read by
    /// the last step of row `r + 1` (row `r - 1`'s comes earlier), so it is
    /// unread once the row below it is final, and the last row once every
    /// row is.
    fn unread(&self, transform: WaveletTransform) -> usize {
        let done = self.done(transform);
        if done == self.height() {
            done
        } else {
            done.saturating_sub(1)
        }
    }

    /// The vertical steps of this level's next arrival, which must not have
    /// to wait for a row: every row is fed, or the arrival's row is.
    fn lift_next_arrival(&mut self, transform: WaveletTransform) -> Result<()> {
        let (width, arrival) = (self.width(), self.arrived);
        if self.integer && !self.lanes {
            lines_exact::lift_arrival(self.ring, width, (self.window.y0, self.height()), arrival)?;
        } else {
            let level = Lifting {
                transform,
                y0: self.window.y0 as usize,
                height: self.height(),
                integer: self.lanes,
            };
            lift_ring_arrivals(level, width, self.ring, arrival..arrival + 1);
        }
        self.arrived += 1;
        Ok(())
    }

    /// Run the rest of the tile's lifting in integers, from the exact
    /// integers below 2^24 the ring holds.
    fn switch_to_integers(&mut self) {
        lines_exact::convert_ring(self.ring);
        self.integer = true;
    }
}

/// The data check of a reversible component's streamed reconstruction (see
/// [`super::lines_exact`]).
struct Exactness {
    /// Whether the levels bound what they read and switch to integers.
    checked: bool,
    /// The first level that does: the levels before it are proven by the
    /// header.
    scan_from: usize,
    /// The coarsest level that runs in integers, with every finer one; the
    /// level count while none does.
    first_integer: usize,
    /// Levels that switched to integers, and of those, the ones that had
    /// already reconstructed rows in `f32`.
    #[cfg(test)]
    switches: (usize, usize),
}

/// What every level reads besides its own LL input, the scratch its rows'
/// horizontal synthesis shares, and the data check they share.
struct Inputs<'r> {
    rows: &'r mut dyn SubBandRows,
    ll_sub_band: usize,
    transform: WaveletTransform,
    scratch: &'r mut [f32],
    exact: &'r mut Exactness,
}

/// Reconstruct a component's active levels from its stored sub-bands, read
/// through `rows`, one row at a time, and pass each row of the last level
/// inside `copy` to `write_row`, as its absolute row and its samples from
/// `copy.x0` to `copy.x1`. `windows` are the levels' IDWT windows from the
/// ROI plan, `sub_bands` their decompositions' sub-bands, and `ring` holds
/// at least [`ring_samples`] of them. Adds the samples it reconstructs to
/// `output_samples`; rows below the last one any level needs are never
/// computed.
#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "the streamed IDWT keeps its plan, storage, scratch, and output explicit"
)]
pub(super) fn reconstruct_rows(
    rows: &mut dyn SubBandRows,
    sub_bands: &[[usize; 3]],
    windows: &[IntRect],
    ll_sub_band: usize,
    transform: WaveletTransform,
    ring: &mut [f32],
    copy: IntRect,
    write_row: &mut dyn FnMut(u32, &[f32]) -> Result<()>,
    output_samples: &mut usize,
) -> Result<()> {
    let mut lines =
        LineReconstruction::new(sub_bands, windows, ll_sub_band, transform, ring, copy)?;
    let result = (|| {
        while let Some((y, row)) = lines.next_row(rows)? {
            write_row(y, row)?;
        }
        Ok(())
    })();
    *output_samples = output_samples.saturating_add(lines.output_samples());
    result
}

/// A row of the last level that a reconstruction hands over.
pub(crate) struct StreamedRow<'a> {
    /// Its absolute row.
    pub(crate) y: u32,
    /// Its samples inside the copy rectangle, which the caller may
    /// transform in place: rounded once to `f32` where they come from
    /// integers past 2^24. A row handed over final from a level that lifts
    /// in `i32` lanes holds their bits instead (see [`Self::bits`]).
    pub(crate) samples: &'a mut [f32],
    /// The same samples as integers, once the last level of a checked
    /// reconstruction runs in integers.
    pub(crate) integers: Option<&'a [i32]>,
    /// Whether `samples` holds `i32` bits, which a later step still reads:
    /// [`Self::copy_values_into`] writes them out as values.
    pub(crate) bits: bool,
    /// Whether `samples` already holds the level shift of
    /// [`LineReconstruction::set_level_shift`].
    pub(crate) shifted: bool,
}

impl StreamedRow<'_> {
    /// Write the row's samples to `out`, of the same length, as `f32`
    /// values plus `addend`.
    pub(crate) fn copy_values_into(&self, out: &mut [f32], addend: f32) {
        if self.bits {
            integer::copy_values_from_bits(self.samples, out, addend);
        } else if addend == 0.0 {
            out.copy_from_slice(self.samples);
        } else {
            for (out, &sample) in out.iter_mut().zip(&*self.samples) {
                *out = sample + addend;
            }
        }
    }
}

/// The streamed reconstruction of a component's active levels from its
/// stored sub-bands, read through a [`SubBandRows`], handing over the last
/// level's rows inside a copy rectangle one at a time, so that several
/// components can advance together. Rows below the last one any level needs
/// are never computed.
pub(crate) struct LineReconstruction<'r> {
    levels: Vec<LevelRows<'r>>,
    /// Scratch for the horizontal synthesis of one row at a time.
    scratch: &'r mut [f32],
    /// A checked reconstruction's row for the last level's integer rows,
    /// rounded to `f32`; empty otherwise.
    out_row: &'r mut [f32],
    ll_sub_band: usize,
    transform: WaveletTransform,
    /// The rows of the last level still to return.
    rows: core::ops::Range<u32>,
    columns: core::ops::Range<usize>,
    exact: Exactness,
    /// How a last level that lifts in `i32` lanes hands over the rows
    /// [`Self::next_row_unread`] takes.
    lane_rows: LaneRows,
}

/// How [`LineReconstruction::next_row_unread`] hands over the rows of a
/// last level that lifts in `i32` lanes.
#[derive(Clone, Copy)]
enum LaneRows {
    /// As `f32` values in place, with this level shift.
    Values(Option<f32>),
    /// As their `i32` bits.
    Bits,
}

impl<'r> LineReconstruction<'r> {
    /// Actual allocator-reported bytes retained by this reconstruction's
    /// per-level descriptors.
    pub(crate) fn metadata_bytes(&self) -> Result<usize> {
        self.levels
            .capacity()
            .checked_mul(size_of::<LevelRows<'static>>())
            .ok_or(ValidationError::ImageTooLarge.into())
    }

    /// Plan the reconstruction of the levels with IDWT windows `windows`
    /// from the ROI plan and their decompositions' `sub_bands`, in `f32`
    /// throughout, with `ring` holding at least [`ring_samples`] of them.
    #[cfg(test)]
    pub(crate) fn new(
        sub_bands: &[[usize; 3]],
        windows: &[IntRect],
        ll_sub_band: usize,
        transform: WaveletTransform,
        ring: &'r mut [f32],
        copy: IntRect,
    ) -> Result<Self> {
        Self::build(
            sub_bands,
            windows,
            ll_sub_band,
            transform,
            ring,
            copy,
            (None, false),
        )
    }

    /// Plan the reconstruction, checked when `checked` gives the levels the
    /// header proves exact and the decomposition of the first window: the
    /// other 5/3 levels of a reversible component then bound what they read
    /// and switch to integers before their `f32` lifting would pass 2^24
    /// (see [`super::lines_exact`]). `ring` then holds
    /// [`checked_row_samples`] more. With `lanes`, which the header must
    /// prove (see [`super::integer`]), every level lifts in `i32` lanes
    /// instead, unchecked.
    pub(crate) fn build(
        sub_bands: &[[usize; 3]],
        windows: &[IntRect],
        ll_sub_band: usize,
        transform: WaveletTransform,
        ring: &'r mut [f32],
        copy: IntRect,
        (checked, lanes): (Option<(&HeaderLevels, usize)>, bool),
    ) -> Result<Self> {
        if windows.is_empty()
            || windows.len() != sub_bands.len()
            || ((checked.is_some() || lanes) && transform != WaveletTransform::Reversible53)
            || (checked.is_some() && lanes)
        {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        let mut levels = Vec::new();
        levels
            .try_reserve_exact(windows.len())
            .map_err(|_| DecodingError::HostAllocationFailed)?;
        let mut rest = ring;
        for (window, sub_bands) in windows.iter().zip(sub_bands) {
            let len = level_ring_samples(*window, transform)?;
            if window.is_empty() || rest.len() < len {
                return Err(DecodingError::CodeBlockDecodeFailure.into());
            }
            let (level_ring, tail) = core::mem::take(&mut rest).split_at_mut(len);
            rest = tail;
            levels.push(LevelRows {
                window: *window,
                sub_bands: *sub_bands,
                ring: level_ring,
                fed: 0,
                arrived: 0,
                integer: lanes,
                lanes,
                read: [0; 4],
                bound: Some(0),
                header_bands: None,
            });
        }
        let widest = levels.iter().map(LevelRows::width).max().unwrap_or(0);
        let scratch_len = synthesis_scratch_samples(widest)?;
        let out_len = if checked.is_some() {
            checked_row_samples(windows)
        } else {
            0
        };
        // Levels the header proves exact keep its bound and read nothing;
        // the others take its band bounds where they suffice.
        let scan_from = checked.map_or(0, |(header, first_level)| {
            let proven = usize::from(header.proven).saturating_sub(first_level);
            let first = first_level.min(header.bounds.len());
            for (index, (level, (bound, bands))) in levels
                .iter_mut()
                .zip(header.bounds[first..].iter().zip(&header.bands[first..]))
                .enumerate()
            {
                if index < proven {
                    level.bound = Some(*bound);
                } else if let Some(bands) = bands {
                    level.header_bands = Some(*bands);
                    level.read[1..].copy_from_slice(bands);
                    level.bound = lines_exact::level_bound(level.read);
                }
            }
            proven
        });
        if rest.len() < scratch_len + out_len {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        let (scratch, tail) = core::mem::take(&mut rest).split_at_mut(scratch_len);
        let (out_row, _) = tail.split_at_mut(out_len);

        let window = levels[levels.len() - 1].window;
        let (rows, columns) = if copy.is_empty() {
            (0..0, 0..0)
        } else if copy.x0 < window.x0
            || copy.x1 > window.x1
            || copy.y0 < window.y0
            || copy.y1 > window.y1
        {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        } else {
            (
                copy.y0..copy.y1,
                (copy.x0 - window.x0) as usize..(copy.x1 - window.x0) as usize,
            )
        };
        let exact = Exactness {
            checked: checked.is_some(),
            scan_from,
            first_integer: levels.len(),
            #[cfg(test)]
            switches: (0, 0),
        };
        Ok(Self {
            levels,
            scratch,
            out_row,
            ll_sub_band,
            transform,
            rows,
            columns,
            exact,
            lane_rows: LaneRows::Values(None),
        })
    }

    /// Have the rows [`Self::next_row_unread`] hands over carry the level
    /// shift `addend` where their bits become values, in the same pass;
    /// rows handed over that way say so ([`StreamedRow::shifted`]). Only a
    /// last level that lifts in `i32` lanes takes it.
    pub(crate) fn set_level_shift(&mut self, addend: f32) {
        if self.last_level_lanes() {
            self.lane_rows = LaneRows::Values(Some(addend));
        }
    }

    /// Whether the last level lifts in `i32` lanes.
    pub(crate) fn last_level_lanes(&self) -> bool {
        self.levels.last().is_some_and(|last| last.lanes)
    }

    /// Have the rows [`Self::next_row_unread`] hands over keep their `i32`
    /// bits ([`StreamedRow::bits`]), without the level shift, for a caller
    /// that takes integers. Only a last level that lifts in `i32` lanes
    /// has them: returns whether this one does.
    pub(crate) fn hand_over_bits(&mut self) -> bool {
        let lanes = self.levels.last().is_some_and(|last| last.lanes);
        if lanes {
            self.lane_rows = LaneRows::Bits;
        }
        lanes
    }

    /// The next row of the last level inside the copy rectangle, as its
    /// absolute row and its samples, or `None` after the last one. The
    /// samples stay valid until the next call.
    #[cfg(test)]
    pub(crate) fn next_row(&mut self, rows: &mut dyn SubBandRows) -> Result<Option<(u32, &[f32])>> {
        Ok(self
            .next_row_in_place(rows, Ready::Final, true)?
            .map(|row| (row.y, &*row.samples)))
    }

    /// [`Self::next_row_unread`] without the row's integers.
    #[cfg(test)]
    pub(crate) fn next_row_mut(
        &mut self,
        rows: &mut dyn SubBandRows,
    ) -> Result<Option<(u32, &mut [f32])>> {
        Ok(self.next_row_unread(rows)?.map(|row| (row.y, row.samples)))
    }

    /// [`Self::next_row`], with the row's integers when the last level runs
    /// in integers.
    pub(crate) fn next_row_final(
        &mut self,
        rows: &mut dyn SubBandRows,
    ) -> Result<Option<StreamedRow<'_>>> {
        self.next_row_in_place(rows, Ready::Final, false)
    }

    /// [`Self::next_row_final`], handed over once no vertical step reads the
    /// row any more, so that the caller may transform it in place. That
    /// takes the arrival of one more row than a final row waits for, which
    /// the ring holds; the last row needs none, since nothing reconstructs
    /// after it, so the bands a decode reads stay those final rows read.
    pub(crate) fn next_row_unread(
        &mut self,
        rows: &mut dyn SubBandRows,
    ) -> Result<Option<StreamedRow<'_>>> {
        let ready = if self.rows.len() <= 1 {
            Ready::Final
        } else {
            Ready::Unread
        };
        self.next_row_in_place(rows, ready, true)
    }

    /// The next row of the last level, handed over once it is `ready`.
    /// Only a row `unread` says no step reads again takes its values in
    /// place where its level lifts in `i32` lanes; another is handed over
    /// as bits.
    fn next_row_in_place(
        &mut self,
        rows: &mut dyn SubBandRows,
        ready: Ready,
        unread: bool,
    ) -> Result<Option<StreamedRow<'_>>> {
        let Some(y) = self.rows.next() else {
            return Ok(None);
        };
        let row = self.advance(rows, y, ready)?;
        let columns = self.columns.clone();
        let last = self
            .levels
            .last_mut()
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        if last.lanes {
            let samples = &mut last.row_mut(row)[columns];
            // No step reads an unread row again, so its bits become values
            // in place, with the level shift when the caller asked for it.
            let (bits, shifted) = match (unread, self.lane_rows) {
                (true, LaneRows::Values(shift)) => {
                    integer::values_from_bits(samples, shift.unwrap_or(0.0));
                    (false, shift.is_some())
                }
                _ => (true, false),
            };
            return Ok(Some(StreamedRow {
                y,
                samples,
                integers: None,
                bits,
                shifted,
            }));
        }
        if !last.integer {
            return Ok(Some(StreamedRow {
                y,
                samples: &mut last.row_mut(row)[columns],
                integers: None,
                bits: false,
                shifted: false,
            }));
        }
        let integers = lines_exact::integers(&last.row(row)[columns]);
        let samples = self
            .out_row
            .get_mut(..integers.len())
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        lines_exact::round_into(integers, samples);
        Ok(Some(StreamedRow {
            y,
            samples,
            integers: Some(integers),
            bits: false,
            shifted: false,
        }))
    }

    /// Advance the last level until its next row is final, as
    /// [`Self::next_row`] does, without handing the row over. A caller that
    /// takes a row of several reconstructions with [`Self::next_row_unread`]
    /// takes them all here first: their bands then decode in the order that
    /// handing the rows over final reads them.
    pub(crate) fn finish_next_row(&mut self, rows: &mut dyn SubBandRows) -> Result<()> {
        self.rows
            .clone()
            .next()
            .map_or(Ok(()), |y| self.advance(rows, y, Ready::Final).map(drop))
    }

    /// A bound on the magnitude of every row the last level of a checked
    /// reconstruction has handed over, while it runs in `f32`, or `None`.
    pub(crate) fn output_bound(&self) -> Option<u64> {
        self.levels
            .last()
            .filter(|last| self.exact.checked && !last.integer)
            .and_then(|last| last.bound)
    }

    /// The levels that switched to integers, of those, the ones that had
    /// already reconstructed rows in `f32`, and the levels that lift in
    /// `i32` lanes.
    #[cfg(test)]
    pub(crate) fn integer_switches(&self) -> (usize, usize, usize) {
        let lanes = self.levels.iter().filter(|level| level.lanes).count();
        (self.exact.switches.0, self.exact.switches.1, lanes)
    }

    /// Advance the last level until its absolute row `y` is `ready`,
    /// returning its row in the level's window.
    fn advance(&mut self, rows: &mut dyn SubBandRows, y: u32, ready: Ready) -> Result<usize> {
        let last = self.levels.len() - 1;
        let row = (y - self.levels[last].window.y0) as usize;
        let mut inputs = Inputs {
            rows,
            ll_sub_band: self.ll_sub_band,
            transform: self.transform,
            scratch: &mut *self.scratch,
            exact: &mut self.exact,
        };
        advance_until(&mut self.levels, last, row, &mut inputs, ready)?;
        Ok(row)
    }

    /// The samples reconstructed so far, over every level.
    pub(crate) fn output_samples(&self) -> usize {
        self.levels.iter().fold(0usize, |total, level| {
            total.saturating_add(level.fed.saturating_mul(level.width()))
        })
    }
}

/// How far a level's row must be along before it is handed over.
#[derive(Clone, Copy)]
enum Ready {
    /// Its last vertical step has run (see [`LevelRows::done`]).
    Final,
    /// No vertical step reads it any more (see [`LevelRows::unread`]).
    Unread,
}

/// Advance `levels[level]` until `row` of its window is final. Rows must be
/// requested in increasing order.
fn finish_row(
    levels: &mut [LevelRows<'_>],
    level: usize,
    row: usize,
    inputs: &mut Inputs<'_>,
) -> Result<()> {
    advance_until(levels, level, row, inputs, Ready::Final)
}

/// Advance `levels[level]` until `row` of its window is `ready`. Rows must
/// be requested in increasing order.
fn advance_until(
    levels: &mut [LevelRows<'_>],
    level: usize,
    row: usize,
    inputs: &mut Inputs<'_>,
    ready: Ready,
) -> Result<()> {
    let ring_rows = ring_rows(inputs.transform);
    let steps = vertical_step_count(inputs.transform);
    let transform = inputs.transform;
    let ready_rows = |level: &LevelRows<'_>| match ready {
        Ready::Final => level.done(transform),
        Ready::Unread => level.unread(transform),
    };
    while ready_rows(&levels[level]) <= row {
        let current = &levels[level];
        let height = current.height();
        if current.fed < height {
            // Refilling a slot drops the row `ring_rows` above the new one,
            // which the previous arrival's deepest step read last: the ring
            // holds a row per step and two more.
            if current.arrived != current.fed {
                return Err(DecodingError::CodeBlockDecodeFailure.into());
            }
            feed_row(levels, level, inputs)?;
            if height == 1 {
                continue;
            }
        } else if height == 1 || current.arrived >= height + steps {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        levels[level].lift_next_arrival(inputs.transform)?;
    }
    if levels[level].fed > row + ring_rows {
        // The requested row has already left the ring.
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    Ok(())
}

/// Interleave, filter horizontally and scale the next row of `levels[level]`.
#[expect(
    clippy::too_many_lines,
    reason = "one row's band reads, interleave, horizontal filter and scaling stay together for its whole-row and windowed paths"
)]
fn feed_row(levels: &mut [LevelRows<'_>], level: usize, inputs: &mut Inputs<'_>) -> Result<()> {
    let (lower, upper) = levels.split_at_mut(level);
    let current = &mut upper[0];
    let local = current.fed;
    let y = current.window.y0 + u32::try_from(local).map_err(|_| ValidationError::ImageTooLarge)?;
    let band_y = y / 2;
    let sub_bands = current.sub_bands;

    // Even rows read the LL band and the first high band, odd rows the other
    // two, each at row `band_y`.
    if y.is_multiple_of(2) {
        if lower.is_empty() {
            inputs.rows.prepare_row(inputs.ll_sub_band, band_y)?;
        }
        inputs.rows.prepare_row(sub_bands[0], band_y)?;
    } else {
        inputs.rows.prepare_row(sub_bands[1], band_y)?;
        inputs.rows.prepare_row(sub_bands[2], band_y)?;
    }

    // The LL band is the stored sub-band for the first level, otherwise the
    // level below, whose window may not reach this row.
    let ll = match lower.len().checked_sub(1) {
        None => LowSource::Float(source(inputs.rows, inputs.ll_sub_band)),
        Some(below) => {
            let below_window = lower[below].window;
            if y.is_multiple_of(2) && band_y >= below_window.y0 && band_y < below_window.y1 {
                let below_row = (band_y - below_window.y0) as usize;
                finish_row(lower, below, below_row, inputs)?;
                let rect = IntRect::from_ltrb(below_window.x0, band_y, below_window.x1, band_y + 1);
                let row = lower[below].row(below_row);
                if lower[below].integer {
                    LowSource::Integer(CoefficientSource::new(
                        lines_exact::integers(row),
                        rect,
                        below_window.width(),
                    ))
                } else {
                    LowSource::Float(CoefficientSource::new(row, rect, below_window.width()))
                }
            } else {
                LowSource::Float(CoefficientSource::new(
                    &[],
                    IntRect::from_xywh(0, 0, 0, 0),
                    0,
                ))
            }
        }
    };
    let band = |index: usize| source(inputs.rows, index);
    // The low band holds the even columns, the high band the odd ones.
    let (low, high) = if y.is_multiple_of(2) {
        (ll, band(sub_bands[0]))
    } else {
        (LowSource::Float(band(sub_bands[1])), band(sub_bands[2]))
    };
    if current.lanes {
        feed_lanes_row(current, (low, high), y, inputs.scratch);
        current.fed += 1;
        return Ok(());
    }
    check_row(current, level, (low, high), y, inputs.exact);
    let window = current.window;
    let height = current.height();
    let width = current.width();
    let slot = current.slot(local);
    let target = &mut current.ring[slot * width..][..width];
    if current.integer {
        lines_exact::feed_row(target, window, y, (low, high))?;
        current.fed += 1;
        return Ok(());
    }
    // A level runs in `f32` only while every level below it does.
    let (LowSource::Float(ll), LowSource::Float(low)) = (ll, low) else {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    };
    let low_len = (window.x1.div_ceil(2) - window.x0.div_ceil(2)) as usize;
    // Rows of one sample keep their own scaling, and narrow rows and band
    // rows their rectangles don't hold whole take the windowed path below.
    let band_rows = (height > 1 && width >= MIN_SIMD_ROW_WIDTH)
        .then(|| {
            Some((
                stored_row(low, window.x0.div_ceil(2), low_len, band_y)?,
                stored_row(high, window.x0 / 2, width - low_len, band_y)?,
            ))
        })
        .flatten();
    if let Some((low_row, high_row)) = band_rows {
        let (first, second) = if window.x0.is_multiple_of(2) {
            (low_row, high_row)
        } else {
            (high_row, low_row)
        };
        let row_scale = if inputs.transform == WaveletTransform::Irreversible97 {
            irreversible_row_scale(
                window.y0,
                local.is_multiple_of(2),
                super::OPENJPEG_NORMALIZED_HIGH_PASS_F32,
            )
        } else {
            1.0
        };
        synthesize_band_row(
            RowGeometry {
                width,
                x0: window.x0 as usize,
                transform: inputs.transform,
                high_pass: super::OPENJPEG_NORMALIZED_HIGH_PASS_F32,
                arithmetic: Arithmetic::Float,
            },
            first,
            second,
            target,
            inputs.scratch,
            row_scale,
        );
        current.fed += 1;
        return Ok(());
    }
    interleave_samples_roi(
        ll,
        band(sub_bands[0]),
        band(sub_bands[1]),
        band(sub_bands[2]),
        target,
        IntRect::from_ltrb(window.x0, y, window.x1, y + 1),
    );
    filter_row(
        target,
        width,
        window.x0 as usize,
        inputs.transform,
        super::OPENJPEG_NORMALIZED_HIGH_PASS_F32,
    );
    if height == 1 {
        if !y.is_multiple_of(2) {
            if inputs.transform == WaveletTransform::Reversible53 {
                scale_one_row_53(target);
            } else {
                scale_one_row(target, 0.5);
            }
        }
    } else if inputs.transform == WaveletTransform::Irreversible97 {
        scale_one_row(
            target,
            irreversible_row_scale(
                window.y0,
                local.is_multiple_of(2),
                super::OPENJPEG_NORMALIZED_HIGH_PASS_F32,
            ),
        );
    }
    current.fed += 1;
    Ok(())
}

/// Interleave and filter row `y`, the next row, of a level that lifts in
/// `i32` lanes into its ring as bits, from its low band row `low`, the LL
/// band or the level below on even rows, and its high band row `high`.
fn feed_lanes_row(
    current: &mut LevelRows<'_>,
    (low, high): (LowSource<'_>, CoefficientSource<'_>),
    y: u32,
    scratch: &mut [f32],
) {
    let window = current.window;
    let (width, height) = (current.width(), current.height());
    let slot = current.slot(current.fed);
    let target = &mut current.ring[slot * width..][..width];
    // The level below holds its samples as bits; bands hold coefficients.
    let (low, low_bits) = match low {
        LowSource::Float(source) => (source, false),
        LowSource::Integer(source) => (
            CoefficientSource::new(
                bytemuck::cast_slice(source.coefficients),
                source.rect,
                source.stride,
            ),
            true,
        ),
    };
    let band_y = y / 2;
    let low_len = (window.x1.div_ceil(2) - window.x0.div_ceil(2)) as usize;
    let band_rows = (height > 1 && width >= MIN_SIMD_ROW_WIDTH)
        .then(|| {
            Some((
                stored_row(low, window.x0.div_ceil(2), low_len, band_y)?,
                stored_row(high, window.x0 / 2, width - low_len, band_y)?,
            ))
        })
        .flatten();
    let Some((low_row, high_row)) = band_rows else {
        // A level of one row is at an even row (`integer::lifts_exactly`),
        // which the transform leaves as it is.
        integer::interleave_sources((low, low_bits), high, (window.x0, window.x1), y, target);
        integer::filter_row(target, window.x0 as usize);
        return;
    };
    let (first, second) = if window.x0.is_multiple_of(2) {
        (low_row, high_row)
    } else {
        (high_row, low_row)
    };
    synthesize_band_row(
        RowGeometry {
            width,
            x0: window.x0 as usize,
            transform: WaveletTransform::Reversible53,
            high_pass: super::OPENJPEG_NORMALIZED_HIGH_PASS_F32,
            arithmetic: Arithmetic::Integer { low_bits },
        },
        first,
        second,
        target,
        scratch,
        1.0,
    );
}

/// For a checked level running in `f32`, take the largest magnitudes of
/// row `y`'s inputs `low` and `high` into what it has read and bound its
/// samples again. Where the bound passes the `f32` range, this level and
/// every finer one switch to integers; a level whose level below runs in
/// integers switches too. Nothing it computed before is lost: those
/// samples are exact integers below 2^24.
fn check_row(
    current: &mut LevelRows<'_>,
    level: usize,
    (low, high): (LowSource<'_>, CoefficientSource<'_>),
    y: u32,
    exact: &mut Exactness,
) {
    if !exact.checked || level < exact.scan_from {
        return;
    }
    if level < exact.first_integer {
        match low {
            // A level that takes its band bounds from the header reads only
            // its LL rows: the low samples of its even rows.
            LowSource::Float(_) if current.header_bands.is_some() && !y.is_multiple_of(2) => {}
            LowSource::Float(low) => {
                let window = current.window;
                let low_len = (window.x1.div_ceil(2) - window.x0.div_ceil(2)) as usize;
                let band_y = y / 2;
                let maxima = [
                    lines_exact::source_row_magnitude(low, window.x0.div_ceil(2), low_len, band_y),
                    match current.header_bands {
                        Some([hl, ..]) => hl,
                        None => lines_exact::source_row_magnitude(
                            high,
                            window.x0 / 2,
                            current.width() - low_len,
                            band_y,
                        ),
                    },
                ];
                let first = if y.is_multiple_of(2) { 0 } else { 2 };
                let mut grew = false;
                for (read, largest) in current.read[first..first + 2].iter_mut().zip(maxima) {
                    grew |= largest > *read;
                    *read = (*read).max(largest);
                }
                // The bound changes only with what the level has read.
                if grew {
                    current.bound = lines_exact::level_bound(current.read);
                }
                if current.bound.is_none() {
                    exact.first_integer = level;
                }
            }
            LowSource::Integer(_) => exact.first_integer = exact.first_integer.min(level),
        }
    }
    if level >= exact.first_integer && !current.integer {
        #[cfg(test)]
        {
            exact.switches.0 += 1;
            exact.switches.1 += usize::from(current.fed > 0);
        }
        current.switch_to_integers();
    }
}

/// Zero samples for band rows that lie wholly outside their stored
/// rectangles, as sub-bands without code-blocks in a row do: as wide as the
/// band rows of a 32768-wide level. A wider zero row takes the scalar path,
/// which made the empty 9000-wide band rows of an 18000-wide image's chroma
/// 1.6 times slower to reconstruct than its luma.
static ZERO_ROW: [f32; 16384] = [0.0; 16384];

/// The `len` samples of row `band_y` of `source` from band column `band_x0`,
/// which read zero outside its rectangle as [`CoefficientSource::get`] does:
/// read in place when the rectangle holds them all, or zeros when it holds
/// none. `None` when it holds only some.
fn stored_row(
    source: CoefficientSource<'_>,
    band_x0: u32,
    len: usize,
    band_y: u32,
) -> Option<&[f32]> {
    let rect = source.rect;
    let band_x1 = u64::from(band_x0) + len as u64;
    if band_y < rect.y0 || band_y >= rect.y1 || band_x1 <= u64::from(rect.x0) || band_x0 >= rect.x1
    {
        return ZERO_ROW.get(..len);
    }
    if band_x0 < rect.x0 || band_x1 > u64::from(rect.x1) {
        return None;
    }
    let start = (band_y - rect.y0) as usize * source.stride as usize + (band_x0 - rect.x0) as usize;
    source.coefficients.get(start..start.checked_add(len)?)
}

#[cfg(test)]
mod tests {
    use super::super::filter_common::periodic_symmetric_extension_left;
    use super::*;

    /// The rows final once `fed` rows of a level have arrived when every
    /// step finishes, in order, each row whose inputs the previous step has
    /// finished: the earliest a row can be final, which the arrival schedule
    /// must match so that no row reaches the output later than that.
    fn earliest_final_rows(
        transform: WaveletTransform,
        y0: u32,
        height: usize,
        fed: usize,
    ) -> usize {
        if height == 1 {
            return fed;
        }
        let steps = vertical_step_count(transform);
        let mut finished = [0; 4];
        for (index, &(_, even_offsets)) in vertical_steps(transform, y0)[..steps].iter().enumerate()
        {
            let available = if index == 0 { fed } else { finished[index - 1] };
            while finished[index] < height {
                let row = finished[index];
                let ready = if row.is_multiple_of(2) == even_offsets {
                    let above = periodic_symmetric_extension_left(row, 1);
                    let below = if row + 1 < height {
                        row + 1
                    } else {
                        height - 2
                    };
                    row.max(above).max(below) < available
                } else {
                    row < available
                };
                if !ready {
                    break;
                }
                finished[index] += 1;
            }
        }
        finished[steps - 1]
    }

    /// The arrivals after which row `row` of a level is final, and after
    /// which no vertical step reads it: the arrival of the last step that
    /// updates it, and of the last step that updates a row whose mirrored
    /// neighbours include it.
    fn last_update_and_read(
        transform: WaveletTransform,
        y0: u32,
        height: usize,
        row: usize,
    ) -> (usize, usize) {
        let steps = vertical_step_count(transform);
        let (mut update, mut read) = (0, 0);
        for (index, &(_, even_offsets)) in vertical_steps(transform, y0)[..steps].iter().enumerate()
        {
            let arrival = |target: usize| target + index + 1;
            for target in 0..height {
                if target.is_multiple_of(2) != even_offsets {
                    continue;
                }
                let above = periodic_symmetric_extension_left(target, 1);
                let below = if target + 1 < height {
                    target + 1
                } else {
                    height - 2
                };
                if target == row {
                    update = update.max(arrival(target));
                }
                if above == row || below == row {
                    read = read.max(arrival(target));
                }
            }
        }
        (update, read.max(update))
    }

    /// After every arrival, a level's final rows are the rows whose last
    /// update has run, and its unread rows those no step will read again,
    /// each counted from the first row while every row so far qualifies.
    #[test]
    fn final_and_unread_rows_follow_the_arrivals() {
        for transform in [
            WaveletTransform::Reversible53,
            WaveletTransform::Irreversible97,
        ] {
            let steps = vertical_step_count(transform);
            for y0 in [0, 1, 4, 9] {
                for height in 2..=20 {
                    let rows: Vec<(usize, usize)> = (0..height)
                        .map(|row| last_update_and_read(transform, y0, height, row))
                        .collect();
                    let mut ring = [];
                    let mut level = LevelRows {
                        window: IntRect::from_xywh(
                            0,
                            y0,
                            1,
                            u32::try_from(height).expect("height"),
                        ),
                        sub_bands: [0; 3],
                        ring: &mut ring,
                        fed: 0,
                        arrived: 0,
                        integer: false,
                        lanes: false,
                        read: [0; 4],
                        bound: Some(0),
                        header_bands: None,
                    };
                    let mut handed_over = 0;
                    for arrived in 0..=height + steps {
                        level.fed = arrived.min(height);
                        level.arrived = arrived;
                        let prefix = |past: fn(&(usize, usize)) -> usize| {
                            rows.iter().take_while(|row| past(row) < arrived).count()
                        };
                        let label =
                            format!("{transform:?} y0={y0} height={height} arrived={arrived}");
                        assert_eq!(level.done(transform), prefix(|row| row.0), "final {label}");
                        assert_eq!(
                            level.unread(transform),
                            prefix(|row| row.1),
                            "unread {label}"
                        );
                        // Every row this arrival makes unread is still in
                        // the ring, which holds the last `ring_rows` fed.
                        assert!(
                            handed_over + ring_rows(transform) >= level.fed,
                            "ring {label}"
                        );
                        handed_over = level.unread(transform);
                    }
                }
            }
        }
    }

    /// A level hands each row over after exactly the rows the earliest
    /// schedule needs: after `fed` rows, or once every row has arrived and
    /// the arrivals past the last one ran, its final rows are those.
    #[test]
    fn rows_are_final_after_the_rows_their_steps_need() {
        for transform in [
            WaveletTransform::Reversible53,
            WaveletTransform::Irreversible97,
        ] {
            let steps = vertical_step_count(transform);
            for y0 in [0, 1, 2, 7] {
                for height in 1..=24 {
                    let mut ring = [];
                    let mut level = LevelRows {
                        window: IntRect::from_xywh(
                            0,
                            y0,
                            1,
                            u32::try_from(height).expect("height"),
                        ),
                        sub_bands: [0; 3],
                        ring: &mut ring,
                        fed: 0,
                        arrived: 0,
                        integer: false,
                        lanes: false,
                        read: [0; 4],
                        bound: Some(0),
                        header_bands: None,
                    };
                    for fed in 0..=height {
                        level.fed = fed;
                        level.arrived = if fed == height && height > 1 {
                            height + steps
                        } else {
                            fed
                        };
                        assert_eq!(
                            level.done(transform),
                            earliest_final_rows(transform, y0, height, fed),
                            "{transform:?} y0={y0} height={height} fed={fed}"
                        );
                    }
                }
            }
        }
    }
}
