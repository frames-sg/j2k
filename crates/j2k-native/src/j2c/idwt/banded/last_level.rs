// SPDX-License-Identifier: MIT OR Apache-2.0

//! The last level of an RGB8 decode, streamed straight into the pack.
//!
//! [`super::filter_2d_banded`] writes each component's last level as a whole
//! plane, which the inverse MCT and the RGB8 pack then read back. Here the
//! three components' last levels are reconstructed together with the schedule
//! of [`super::stream_strip`], each in a ring of a few rows, and a row is
//! handed to the pack as soon as no lifting step reads it any more, so the
//! level is never written to memory. Every sample goes through the same
//! expressions as the banded path, so the output is bit-identical.

use alloc::vec::Vec;
use core::ops::Range;

use super::super::super::codestream::Transformation;
use super::{
    column_strips, horizontal_scratch_elements, lift_arrivals, packed_band_rects,
    parallel_strip_layout, split_horizontal_scratch, strip_range, synthesize_level_columns,
    use_banded, vertical_steps, Level2d, RingRows, RING_ROWS, STRIP_COLUMNS, WAVEFRONT_ARRIVALS,
};
use crate::error::DecodingError;
use crate::math::{dispatch, Level, Simd};
use crate::tiles::Rect;
use crate::{
    try_resize_decode_elements, J2kDirectIdwtStep, J2kRect, J2kSingleDecompositionIdwtJob,
    J2kWaveletTransform, Result, ValidationError,
};

mod narrow;

/// A last level whose high bands remain in their component plane. The
/// first LL stays in the IDWT output; each later LL occupies the previous
/// plane's consumed coarse-coefficient prefix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LastLevel {
    rect: Rect,
    /// Where the HL, LH, and HH bands start in each plane.
    offsets: [usize; 3],
    transform: Transformation,
}

impl LastLevel {
    /// The level `rect` whose HL, LH, and HH bands have these rectangles and
    /// coefficient ranges. `None` unless each band is packed, the LL band fits
    /// in front of them, and the banded path would reconstruct the level.
    pub(crate) fn new(
        rect: Rect,
        bands: [(Rect, Range<usize>); 3],
        transform: Transformation,
    ) -> Option<Self> {
        if !use_banded(rect.width() as usize, rect.height() as usize) {
            return None;
        }
        let packed = packed_band_rects(rect);
        let mut offsets = [0; 3];
        for ((offset, packed), (band, range)) in offsets.iter_mut().zip(&packed[1..]).zip(bands) {
            if band != *packed || range.len() != band_len(band)? {
                return None;
            }
            *offset = range.start;
        }
        if band_len(packed[0])? > *offsets.iter().min()? {
            return None;
        }
        Some(Self {
            rect,
            offsets,
            transform,
        })
    }

    /// The LL band reconstructed into the previous plane's dead prefix,
    /// except for the first component, which keeps the IDWT output.
    pub(crate) fn ll_rect(&self) -> Rect {
        packed_band_rects(self.rect)[0]
    }

    fn level<'a>(&self, plane: &'a [f32], ll: &'a [f32]) -> Option<Level2d<'a>> {
        self.level_after_prefix(plane, 0, ll)
    }

    fn level_after_prefix<'a>(
        &self,
        plane: &'a [f32],
        prefix: usize,
        ll: &'a [f32],
    ) -> Option<Level2d<'a>> {
        let packed = packed_band_rects(self.rect);
        let mut bands = [ll.get(..band_len(packed[0])?)?; 4];
        for ((band, rect), offset) in bands[1..].iter_mut().zip(&packed[1..]).zip(self.offsets) {
            let offset = offset.checked_sub(prefix)?;
            *band = plane.get(offset..offset.checked_add(band_len(*rect)?)?)?;
        }
        Some(Level2d::new(
            self.rect,
            bands,
            self.transform,
            super::super::OPENJPEG_NORMALIZED_HIGH_PASS_F32,
        ))
    }
}

/// Arrivals each component takes in turn on one thread, and on the pool,
/// whose workers share the cache.
const SERIAL_BATCH_ROWS: usize = 16;
const PARALLEL_BATCH_ROWS: usize = 8;

/// Samples between ring rows beyond the row itself: rows a power-of-two
/// apart in memory share cache sets.
const RING_ROW_PAD: usize = 16;

fn band_len(rect: Rect) -> Option<usize> {
    (rect.width() as usize).checked_mul(rect.height() as usize)
}

/// Rows each component's ring holds for `batch` arrivals: the batch and
/// every row a lifting step of it may read or that waits to be emitted.
const fn ring_rows(batch: usize) -> usize {
    batch + RING_ROWS - 1
}

/// Scratch one worker needs: three rings for each column strip a level of
/// this width can have when `split`, and the horizontal bands.
fn worker_scratch_elements(width: usize, batch: usize, split: bool) -> Result<usize> {
    let strips = if split {
        (width / STRIP_COLUMNS).max(1)
    } else {
        1
    };
    strips
        .checked_mul(RING_ROW_PAD)
        .and_then(|pads| pads.checked_add(width))
        .and_then(|row| row.checked_mul(3 * ring_rows(batch)))
        .and_then(|rings| rings.checked_add(horizontal_scratch_elements(width).ok()?))
        .ok_or(ValidationError::ImageTooLarge.into())
}

/// The three components' rings of column strip `index` in `rings`, each of
/// `ring_rows` rows `stride` apart: every strip before it is `strips.0`
/// columns wide.
fn strip_rings(
    rings: &mut [f32],
    index: usize,
    strips: (usize, usize),
    stride: usize,
    ring_rows: usize,
) -> [&mut [f32]; 3] {
    let ring_len = ring_rows * stride;
    let start = index * 3 * ring_rows * (strips.0 + RING_ROW_PAD);
    let (r, rest) = rings[start..].split_at_mut(ring_len);
    let (g, rest) = rest.split_at_mut(ring_len);
    [r, g, &mut rest[..ring_len]]
}

/// Reconstruct `level` of the three components from their `planes` and the
/// first component's `first_ll` band, and pass every row to `emit` with the
/// three components' samples, which it may overwrite, and that row of
/// `output`, three bytes per sample.
///
/// With `rct_shifts`, the bands hold integers and `emit` is the inverse RCT
/// with those level shifts and the RGB8 pack: on ARM64, one thread then
/// reconstructs, transforms and packs the level in 16-bit integers when its
/// coefficients allow, with the same bytes.
#[expect(
    clippy::too_many_arguments,
    reason = "the last level keeps its bands, scratch, output and both row finishes explicit"
)]
pub(crate) fn pack_last_level(
    level: LastLevel,
    planes: [&[f32]; 3],
    first_ll: &[f32],
    scratch: [&mut [f32]; 2],
    output: &mut [u8],
    parallel: bool,
    rct_shifts: Option<[i16; 3]>,
    emit: impl Fn([&mut [f32]; 3], &mut [u8]) + Sync,
) -> Result<()> {
    let lls = [first_ll, planes[0], planes[1]];
    let levels = [0, 1, 2].map(|component| level.level(planes[component], lls[component]));
    let [Some(r), Some(g), Some(b)] = levels else {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    };
    let levels = [r, g, b];
    let pixels = crate::checked_decode_usize_product2(r.width, r.height)?;
    if output.len() != crate::checked_decode_usize_product2(pixels, 3)? {
        return Err(DecodingError::OutputBufferTooSmall.into());
    }
    // On x86-64 the `f32` path measured faster (AMD Zen 3).
    if let Some(shifts) = rct_shifts.filter(|_| cfg!(target_arch = "aarch64")) {
        if parallel_strip_layout(r.width, r.height, parallel)?.is_none()
            && narrow::pack_narrow(&levels, shifts, output)?
        {
            return Ok(());
        }
    }
    pack_rgb_levels(
        &levels,
        scratch,
        parallel,
        |pixels| output.chunks_mut(3 * pixels),
        |rows, strip, pixels| emit(rows, &mut strip[3 * pixels.start..3 * pixels.end]),
    )
}

impl LastLevel {
    /// The third plane's LL prefix is dead at final packing: component zero's LL
    /// is separate, and each subsequent LL is in the preceding plane.
    pub(crate) fn native_rgb_scratch_fits(self, parallel: bool) -> bool {
        let Some(capacity) = band_len(self.ll_rect()) else {
            return false;
        };
        let (w, h) = (self.rect.width() as usize, self.rect.height() as usize);
        [false, parallel]
            .iter()
            .all(|&parallel| rgb_pack_scratch(w, h, parallel).is_ok_and(|size| size <= capacity))
    }

    pub(crate) fn native_rgb_level<'a>(
        self,
        [r, g, b]: [&'a mut [f32]; 3],
        first_ll: &'a [f32],
        parallel: bool,
    ) -> Result<RgbOutputLevel<'a>> {
        let prefix = band_len(self.ll_rect()).ok_or(ValidationError::ImageTooLarge)?;
        let (scratch, b) = b
            .split_at_mut_checked(prefix)
            .ok_or(DecodingError::IncompletePlaneStore)?;
        let levels = [
            self.level(r, first_ll),
            self.level(g, r),
            self.level_after_prefix(b, prefix, g),
        ];
        RgbOutputLevel::new(&levels, scratch, parallel)
    }
}

/// Number of floats reserved for the final-level RGB row rings and their horizontal scratch.
pub(crate) fn retained_rgb_pack_scratch(
    steps: &[J2kDirectIdwtStep; 3],
    parallel: bool,
) -> Result<usize> {
    let rect = Rect::try_from(steps[0].rect)?;
    let bands = packed_band_rects(rect).map(J2kRect::from);
    if !use_banded(rect.width() as usize, rect.height() as usize)
        || steps.iter().any(|step| {
            step.rect != steps[0].rect
                || step.transform != J2kWaveletTransform::Reversible53
                || [step.ll, step.hl, step.lh, step.hh] != bands
        })
    {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    rgb_pack_scratch(rect.width() as usize, rect.height() as usize, parallel)
}

fn rgb_pack_scratch(width: usize, height: usize, parallel: bool) -> Result<usize> {
    match parallel_strip_layout(width, height, parallel)? {
        Some(shape) => worker_scratch_elements(width, PARALLEL_BATCH_ROWS, false)?
            .checked_mul(shape.concurrent_strips)
            .ok_or_else(|| ValidationError::ImageTooLarge.into()),
        None => worker_scratch_elements(width, SERIAL_BATCH_ROWS, true),
    }
}

/// Three packed component levels and the already-admitted scratch for their row rings.
pub(crate) struct RgbOutputLevel<'a> {
    levels: [Level2d<'a>; 3],
    scratch: &'a mut [f32],
    parallel: bool,
}

impl<'a> RgbOutputLevel<'a> {
    fn new(
        levels: &[Option<Level2d<'a>>; 3],
        scratch: &'a mut [f32],
        parallel: bool,
    ) -> Result<Self> {
        let [Some(r), Some(g), Some(b)] = *levels else {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        };
        if scratch.len() < rgb_pack_scratch(r.width, r.height, parallel)? {
            return Err(DecodingError::HostAllocationFailed.into());
        }
        Ok(Self {
            levels: [r, g, b],
            scratch,
            parallel,
        })
    }

    pub(crate) fn referenced(
        jobs: &[J2kSingleDecompositionIdwtJob<'a>; 3],
        scratch: &'a mut [f32],
        parallel: bool,
    ) -> Result<Self> {
        if jobs.iter().any(|job| job.rect != jobs[0].rect) {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        Self::new(&jobs.map(direct_gray_level), scratch, parallel)
    }

    pub(crate) fn pixels(&self) -> Result<usize> {
        let first = self.levels[0];
        crate::checked_decode_usize_product2(first.width, first.height)
    }

    pub(crate) fn pack<P: Send, I: Iterator<Item = P> + Send>(
        self,
        strips: impl FnOnce(usize) -> I,
        emit: impl Fn([&mut [f32]; 3], &mut P, Range<usize>) + Sync,
    ) -> Result<()> {
        pack_rgb_levels(
            &self.levels,
            [self.scratch, &mut []],
            self.parallel,
            strips,
            emit,
        )
    }
}

fn pack_rgb_levels<P: Send, I: Iterator<Item = P> + Send>(
    levels: &[Level2d<'_>; 3],
    scratch: [&mut [f32]; 2],
    parallel: bool,
    strips: impl FnOnce(usize) -> I,
    emit: impl Fn([&mut [f32]; 3], &mut P, Range<usize>) + Sync,
) -> Result<()> {
    let (width, height) = (levels[0].width, levels[0].height);
    let Some(layout) = parallel_strip_layout(width, height, parallel)? else {
        let required = worker_scratch_elements(width, SERIAL_BATCH_ROWS, true)?;
        let mut owned = Vec::new();
        let scratch = if let Some(buf) = scratch[0].get_mut(..required) {
            buf
        } else {
            try_resize_decode_elements(&mut owned, required, 0.0)?;
            &mut owned
        };
        let pixels = crate::checked_decode_usize_product2(width, height)?;
        let mut output = strips(pixels)
            .next()
            .ok_or(DecodingError::OutputBufferTooSmall)?;
        dispatch!(Level::new(), simd => stream_rows(
            simd, levels, 0..height, SERIAL_BATCH_ROWS, true, &mut output, scratch, &emit,
        ));
        return Ok(());
    };
    #[cfg(feature = "parallel")]
    {
        let per_worker = worker_scratch_elements(width, PARALLEL_BATCH_ROWS, false)?;
        let complete = dispatch!(Level::new(), simd => run_strips(
            simd, levels, strips(layout.strip_len), layout.strip_len / width,
            layout.concurrent_strips, per_worker, scratch, &emit,
        ));
        if !complete {
            return Err(DecodingError::HostAllocationFailed.into());
        }
    }
    #[cfg(not(feature = "parallel"))]
    let _ = (layout, scratch);
    Ok(())
}

/// Stream disjoint output strips on `workers` workers, each
/// with its own scratch. Returns `false` when a worker could not allocate it.
#[cfg(feature = "parallel")]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "the strip driver keeps geometry and reused scratch explicit"
)]
fn run_strips<S: Simd, P: Send>(
    simd: S,
    levels: &[Level2d<'_>; 3],
    output: impl Iterator<Item = P> + Send,
    strip_rows: usize,
    workers: usize,
    per_worker: usize,
    scratch: [&mut [f32]; 2],
    emit: &(impl Fn([&mut [f32]; 3], &mut P, Range<usize>) + Sync),
) -> bool {
    use core::sync::atomic::{AtomicBool, Ordering};
    use rayon::prelude::*;
    use std::sync::Mutex;

    // As in `super::run_strips`, each worker takes the next strip when it
    // finishes the last.
    let strips = Mutex::new(output.enumerate());
    let next = || strips.lock().ok().and_then(|mut strips| strips.next());
    // Coarse reconstruction has finished. Its initialized scratch can
    // serve pack workers without changing the context's retained capacity.
    let [coarse, bands] = scratch;
    let spare = Mutex::new(
        coarse
            .chunks_exact_mut(per_worker)
            .chain(bands.chunks_exact_mut(per_worker)),
    );
    let failed = AtomicBool::new(false);
    (0..workers).into_par_iter().with_max_len(1).for_each(|_| {
        let mut owned = Vec::new();
        let scratch = if let Some(scratch) = spare.lock().ok().and_then(|mut spare| spare.next()) {
            scratch
        } else {
            if try_resize_decode_elements(&mut owned, per_worker, 0.0).is_err() {
                failed.store(true, Ordering::Relaxed);
                return;
            }
            &mut owned
        };
        // Re-enter the caller's target-feature scope, as `super::run_strips`.
        #[cfg(feature = "simd")]
        simd.vectorize(
            #[inline(always)]
            || {
                while let Some((strip, mut output)) = next() {
                    let first_row = strip * strip_rows;
                    stream_rows(
                        simd,
                        levels,
                        first_row..(first_row + strip_rows).min(levels[0].height),
                        PARALLEL_BATCH_ROWS,
                        false,
                        &mut output,
                        scratch,
                        emit,
                    );
                }
            },
        );
        #[cfg(not(feature = "simd"))]
        while let Some((strip, mut output)) = next() {
            let first_row = strip * strip_rows;
            stream_rows(
                simd,
                levels,
                first_row..(first_row + strip_rows).min(levels[0].height),
                PARALLEL_BATCH_ROWS,
                false,
                &mut output,
                scratch,
                emit,
            );
        }
    });
    !failed.load(Ordering::Relaxed)
}

/// Reconstruct the level rows from `first_row` that `output` holds, of all
/// three components, with the schedule and halo rows of
/// [`super::stream_strip`], and emit each row.
///
/// Each component takes `batch` arrivals in turn, one column strip
/// ([`column_strips`]) at a time, so the few rows its lifting steps share
/// stay in cache: lifting is per column, so the strips are independent but
/// for their horizontal synthesis, which reads past their edges. At an
/// arrival, lifting step `k`
/// (1-based) updates the row `k` above it, reading that row's two
/// neighbors, so after a batch no row more than `count + 1` above its last
/// arrival is read again: those rows are emitted, and the ring refills
/// their slots from the next batch on. Rows left at the end are final.
#[expect(
    clippy::inline_always,
    reason = "the strip kernel is specialized at the architecture dispatch boundary"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the row stream keeps its geometry, batch, strip choice, and reused scratch explicit"
)]
#[inline(always)]
fn stream_rows<S: Simd, P>(
    simd: S,
    levels: &[Level2d<'_>; 3],
    output_rows: Range<usize>,
    batch: usize,
    split: bool,
    output: &mut P,
    scratch: &mut [f32],
    emit: &impl Fn([&mut [f32]; 3], &mut P, Range<usize>),
) {
    let width = levels[0].width;
    let height = levels[0].height;
    let (first_row, end) = (output_rows.start, output_rows.end);
    let (_, count) = vertical_steps(levels[0].lifting());
    let lo = first_row.saturating_sub(count);
    let hi = (end + count).min(height);
    let ring_rows = ring_rows(batch);
    // Column strips pay on one thread. On the pool, where several cores
    // stream band rows from memory at once, their shorter row segments cost
    // more than the strips save.
    let strips = if split {
        column_strips(levels[0])
    } else {
        (width, 1)
    };
    let rings_len = (0..strips.1)
        .map(|index| 3 * ring_rows * (strip_range(index, strips, width).len() + RING_ROW_PAD))
        .sum();
    let (rings, horizontal_scratch) = scratch.split_at_mut(rings_len);
    let (low, high) = split_horizontal_scratch(levels[0], horizontal_scratch);
    let mut emit_rows = |rings: &mut [f32], index: usize, rows: Range<usize>| {
        let columns = strip_range(index, strips, width);
        let stride = columns.len() + RING_ROW_PAD;
        let mut rings = strip_rings(rings, index, strips, stride, ring_rows);
        for row in rows {
            let start = row % ring_rows * stride;
            let samples = rings
                .each_mut()
                .map(|ring| &mut ring[start..][..columns.len()]);
            let first = (row - first_row) * width + columns.start;
            emit(samples, output, first..first + columns.len());
        }
    };
    let mut emitted = first_row;
    for first in (lo..hi + count).step_by(batch) {
        let arrivals = first..(first + batch).min(hi + count);
        // The batch's last arrival read its rows `count + 1` above it.
        let unread = (arrivals.end - 1).saturating_sub(count).min(end);
        // Each column strip runs the batch of all three components and
        // emits its part of the finished rows, while its rings are in cache.
        for index in 0..strips.1 {
            let columns = strip_range(index, strips, width);
            let stride = columns.len() + RING_ROW_PAD;
            let component_rings = strip_rings(rings, index, strips, stride, ring_rows);
            for (level, ring) in levels.iter().zip(component_rings) {
                let mut rows = RingRows {
                    rows: ring,
                    width: columns.len(),
                    stride,
                    slots: ring_rows,
                };
                // The ring holds every row the batch's steps read besides
                // the batch itself, so arrivals can be synthesized ahead.
                for first in arrivals.clone().step_by(WAVEFRONT_ARRIVALS) {
                    let ahead = first..(first + WAVEFRONT_ARRIVALS).min(arrivals.end);
                    for arrival in ahead.start..ahead.end.min(hi) {
                        let row = rows.row_mut(arrival);
                        synthesize_level_columns::<_, false>(
                            simd,
                            *level,
                            arrival,
                            row,
                            columns.clone(),
                            low,
                            high,
                        );
                    }
                    lift_arrivals::<_, false>(simd, level.lifting(), ahead, lo..hi, &mut rows);
                }
            }
            emit_rows(rings, index, emitted..unread.max(emitted));
        }
        emitted = emitted.max(unread);
    }
    for index in 0..strips.1 {
        emit_rows(rings, index, emitted..end);
    }
}

/// Scratch one worker needs for a single-component fused last level.
fn worker_scratch_elements_gray(width: usize, batch: usize, split: bool) -> Result<usize> {
    let strips = if split {
        (width / STRIP_COLUMNS).max(1)
    } else {
        1
    };
    strips
        .checked_mul(RING_ROW_PAD)
        .and_then(|pads| pads.checked_add(width))
        .and_then(|row| row.checked_mul(ring_rows(batch)))
        .and_then(|rings| rings.checked_add(horizontal_scratch_elements(width).ok()?))
        .ok_or(ValidationError::ImageTooLarge.into())
}

/// Row packer specialized inside the SIMD dispatch scope of
/// [`pack_last_level_gray`] so rounding and clamping vectorize with AVX2/NEON
/// instead of calling scalar `libm` outside the target-feature scope.
pub(crate) trait GrayRowEmitter: Sync {
    fn emit<S: Simd>(&self, simd: S, row: &mut [f32], out_row: &mut [u8]);
}

/// Reconstruct `level` of one grayscale component from its high-band `plane`
/// and `ll` band directly into `output` (`bytes_per_sample` bytes per sample),
/// handing each finished row to `emitter` while it stays in the L1/L2 ring.
#[expect(
    clippy::too_many_arguments,
    reason = "single-component fused last-level reconstruction keeps geometry, buffers, and packer explicit"
)]
pub(crate) fn pack_last_level_gray<E: GrayRowEmitter>(
    level: LastLevel,
    plane: &[f32],
    ll: &[f32],
    scratch: [&mut [f32]; 2],
    output: &mut [u8],
    bytes_per_sample: usize,
    parallel: bool,
    emitter: &E,
) -> Result<()> {
    let Some(level) = level.level(plane, ll) else {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    };
    pack_gray_level(
        level,
        scratch,
        output,
        bytes_per_sample,
        parallel,
        true,
        emitter,
    )
}

/// Waking the pool pays off for sufficiently large native sample buffers.
/// Tests lower the threshold so small fixtures exercise the parallel packer.
pub(crate) const fn native_pack_uses_pool(samples: usize, parallel: bool) -> bool {
    let threshold = if cfg!(test) { 1024 } else { 1 << 20 };
    parallel && samples >= threshold
}

fn gray_pack_strip_layout(
    width: usize,
    height: usize,
    parallel: bool,
) -> Result<Option<super::ParallelStripLayout>> {
    let samples = crate::checked_decode_usize_product2(width, height)?;
    parallel_strip_layout(width, height, native_pack_uses_pool(samples, parallel))
}

/// Whether a retained direct-plan level can use the production grayscale
/// row packer with its retained strip scratch.
pub(crate) fn can_pack_direct_gray_step(step: &J2kDirectIdwtStep) -> bool {
    direct_gray_pack_scratch_elements(step, false).is_ok()
}

pub(crate) fn direct_gray_pack_scratch_elements(
    step: &J2kDirectIdwtStep,
    parallel: bool,
) -> Result<usize> {
    if step.transform != J2kWaveletTransform::Reversible53 {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    let rect = Rect::try_from(step.rect)?;
    if !use_banded(rect.width() as usize, rect.height() as usize)
        || [step.ll, step.hl, step.lh, step.hh] != packed_band_rects(rect).map(J2kRect::from)
    {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    let width = rect.width() as usize;
    let height = rect.height() as usize;
    let required = match gray_pack_strip_layout(width, height, parallel)? {
        Some(layout) => worker_scratch_elements_gray(width, PARALLEL_BATCH_ROWS, false)?
            .checked_mul(layout.concurrent_strips)
            .ok_or(ValidationError::ImageTooLarge)?,
        None => worker_scratch_elements_gray(width, 8, false)?,
    };
    Ok(required)
}

/// Reconstruct a retained direct-plan level through the same last-level row
/// scheduler and emitter as ordinary native grayscale decode. `scratch[0]`
/// must be the pre-reserved full-plane owner; no allocation fallback is used.
pub(crate) fn pack_single_decomposition_gray<E: GrayRowEmitter>(
    job: J2kSingleDecompositionIdwtJob<'_>,
    scratch: [&mut [f32]; 2],
    output: &mut [u8],
    bytes_per_sample: usize,
    parallel: bool,
    emitter: &E,
) -> Result<()> {
    let Some(level) = direct_gray_level(job) else {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    };
    pack_gray_level(
        level,
        scratch,
        output,
        bytes_per_sample,
        parallel,
        false,
        emitter,
    )
}

fn direct_gray_level(job: J2kSingleDecompositionIdwtJob<'_>) -> Option<Level2d<'_>> {
    if job.transform != J2kWaveletTransform::Reversible53 {
        return None;
    }
    let rect = Rect::try_from(job.rect).ok()?;
    if !use_banded(rect.width() as usize, rect.height() as usize) {
        return None;
    }
    let bands = [job.ll, job.hl, job.lh, job.hh];
    let packed = packed_band_rects(rect);
    for (band, expected) in bands.iter().zip(packed) {
        if band.rect != expected.into() || band.coefficients.len() != band_len(expected)? {
            return None;
        }
    }
    Some(Level2d::new(
        rect,
        bands.map(|band| band.coefficients),
        Transformation::Reversible53,
        super::super::OPENJPEG_NORMALIZED_HIGH_PASS_F32,
    ))
}

fn pack_gray_level<E: GrayRowEmitter>(
    level: Level2d<'_>,
    scratch: [&mut [f32]; 2],
    output: &mut [u8],
    bytes_per_sample: usize,
    parallel: bool,
    allow_owned_scratch: bool,
    emitter: &E,
) -> Result<()> {
    let (width, height) = (level.width, level.height);
    let row_bytes = bytes_per_sample
        .checked_mul(width)
        .ok_or(ValidationError::ImageTooLarge)?;
    if output.len() != row_bytes * height {
        return Err(DecodingError::OutputBufferTooSmall.into());
    }
    let Some(layout) = gray_pack_strip_layout(width, height, parallel)? else {
        // A single-component ring of 8 arrivals + halo is ~220 KiB at 4K wide
        // (well inside L2), so streaming whole rows avoids column-strip
        // re-synthesis and strided page faults into the output buffer.
        let batch = 8;
        let required = worker_scratch_elements_gray(width, batch, false)?;
        let mut owned = Vec::new();
        let worker_scratch = if let Some(preallocated) = scratch[0].get_mut(..required) {
            preallocated
        } else if allow_owned_scratch {
            try_resize_decode_elements(&mut owned, required, 0.0)?;
            &mut owned
        } else {
            return Err(DecodingError::HostAllocationFailed.into());
        };
        dispatch!(Level::new(), simd => stream_rows_gray(
            simd, level, 0, batch, false, bytes_per_sample, output, worker_scratch, emitter,
        ));
        return Ok(());
    };
    #[cfg(feature = "parallel")]
    {
        let strip_bytes = layout.strip_len / width * row_bytes;
        let workers = layout.concurrent_strips;
        let per_worker = worker_scratch_elements_gray(width, PARALLEL_BATCH_ROWS, false)?;
        let complete = dispatch!(Level::new(), simd => run_strips_gray(
            simd, level, bytes_per_sample, output, strip_bytes, workers, per_worker, scratch,
            allow_owned_scratch, emitter,
        ));
        if !complete {
            return Err(DecodingError::HostAllocationFailed.into());
        }
    }
    #[cfg(not(feature = "parallel"))]
    let _ = (layout, scratch);
    Ok(())
}

#[cfg(feature = "parallel")]
#[expect(
    clippy::too_many_arguments,
    reason = "the strip driver keeps geometry and reused scratch explicit at the SIMD dispatch boundary"
)]
fn run_strips_gray<S: Simd, E: GrayRowEmitter>(
    simd: S,
    level: Level2d<'_>,
    bytes_per_sample: usize,
    output: &mut [u8],
    strip_bytes: usize,
    workers: usize,
    per_worker: usize,
    scratch: [&mut [f32]; 2],
    allow_owned_scratch: bool,
    emitter: &E,
) -> bool {
    use core::sync::atomic::{AtomicBool, Ordering};
    use rayon::prelude::*;
    use std::sync::Mutex;

    let row_bytes = bytes_per_sample * level.width;
    let strips = Mutex::new(output.chunks_mut(strip_bytes).enumerate());
    let next = || strips.lock().ok().and_then(|mut strips| strips.next());
    let [coarse, bands] = scratch;
    let spare = Mutex::new(
        coarse
            .chunks_exact_mut(per_worker)
            .chain(bands.chunks_exact_mut(per_worker)),
    );
    let failed = AtomicBool::new(false);
    (0..workers).into_par_iter().with_max_len(1).for_each(|_| {
        let mut owned = Vec::new();
        let scratch = if let Some(scratch) = spare.lock().ok().and_then(|mut spare| spare.next()) {
            scratch
        } else if allow_owned_scratch {
            if try_resize_decode_elements(&mut owned, per_worker, 0.0).is_err() {
                failed.store(true, Ordering::Relaxed);
                return;
            }
            &mut owned
        } else {
            failed.store(true, Ordering::Relaxed);
            return;
        };
        #[cfg(feature = "simd")]
        simd.vectorize(
            #[inline(always)]
            || {
                while let Some((strip, output)) = next() {
                    let first_row = strip * strip_bytes / row_bytes;
                    stream_rows_gray(
                        simd,
                        level,
                        first_row,
                        PARALLEL_BATCH_ROWS,
                        false,
                        bytes_per_sample,
                        output,
                        scratch,
                        emitter,
                    );
                }
            },
        );
        #[cfg(not(feature = "simd"))]
        while let Some((strip, output)) = next() {
            let first_row = strip * strip_bytes / row_bytes;
            stream_rows_gray(
                simd,
                level,
                first_row,
                PARALLEL_BATCH_ROWS,
                false,
                bytes_per_sample,
                output,
                scratch,
                emitter,
            );
        }
    });
    !failed.load(Ordering::Relaxed)
}

#[expect(
    clippy::inline_always,
    clippy::too_many_arguments,
    reason = "the single-component row stream is specialized at the SIMD dispatch boundary"
)]
#[inline(always)]
fn stream_rows_gray<S: Simd, E: GrayRowEmitter>(
    simd: S,
    level: Level2d<'_>,
    first_row: usize,
    batch: usize,
    split: bool,
    bytes_per_sample: usize,
    output: &mut [u8],
    scratch: &mut [f32],
    emitter: &E,
) {
    let width = level.width;
    let height = level.height;
    let row_bytes = bytes_per_sample * width;
    let end = first_row + output.len() / row_bytes;
    let (_, count) = vertical_steps(level.lifting());
    let lo = first_row.saturating_sub(count);
    let hi = (end + count).min(height);
    let ring_rows = ring_rows(batch);
    let strips = if split {
        column_strips(level)
    } else {
        (width, 1)
    };
    let rings_len: usize = (0..strips.1)
        .map(|index| ring_rows * (strip_range(index, strips, width).len() + RING_ROW_PAD))
        .sum();
    let (rings, horizontal_scratch) = scratch.split_at_mut(rings_len);
    let (low, high) = split_horizontal_scratch(level, horizontal_scratch);
    let strip_ring = |index: usize, stride: usize| -> Range<usize> {
        let start = index * ring_rows * (strips.0 + RING_ROW_PAD);
        start..start + ring_rows * stride
    };
    let mut row_cursor = first_row;
    for first in (lo..hi + count).step_by(batch) {
        let arrivals = first..(first + batch).min(hi + count);
        let unread = (arrivals.end - 1).saturating_sub(count).min(end);
        for index in 0..strips.1 {
            let columns = strip_range(index, strips, width);
            let stride = columns.len() + RING_ROW_PAD;
            let ring = &mut rings[strip_ring(index, stride)];
            let mut rows = RingRows {
                rows: ring,
                width: columns.len(),
                stride,
                slots: ring_rows,
            };
            for first in arrivals.clone().step_by(WAVEFRONT_ARRIVALS) {
                let ahead = first..(first + WAVEFRONT_ARRIVALS).min(arrivals.end);
                for arrival in ahead.start..ahead.end.min(hi) {
                    let row = rows.row_mut(arrival);
                    synthesize_level_columns::<_, false>(
                        simd,
                        level,
                        arrival,
                        row,
                        columns.clone(),
                        low,
                        high,
                    );
                }
                lift_arrivals::<_, false>(simd, level.lifting(), ahead, lo..hi, &mut rows);
            }
            for row in row_cursor..unread.max(row_cursor) {
                let start = row % ring_rows * stride;
                let samples = &mut ring[start..][..columns.len()];
                let out_row = &mut output[(row - first_row) * row_bytes..][..row_bytes];
                emitter.emit(
                    simd,
                    samples,
                    &mut out_row[bytes_per_sample * columns.start..bytes_per_sample * columns.end],
                );
            }
        }
        row_cursor = row_cursor.max(unread);
    }
    for index in 0..strips.1 {
        let columns = strip_range(index, strips, width);
        let stride = columns.len() + RING_ROW_PAD;
        let ring = &mut rings[strip_ring(index, stride)];
        for row in row_cursor..end {
            let start = row % ring_rows * stride;
            let samples = &mut ring[start..][..columns.len()];
            let out_row = &mut output[(row - first_row) * row_bytes..][..row_bytes];
            emitter.emit(
                simd,
                samples,
                &mut out_row[bytes_per_sample * columns.start..bytes_per_sample * columns.end],
            );
        }
    }
}
