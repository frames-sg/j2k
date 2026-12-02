// SPDX-License-Identifier: MIT OR Apache-2.0

//! Banded Tier-1 for the row-streamed region IDWT.
//!
//! The streamed IDWT reads each stored sub-band one row at a time, top to
//! bottom, and never returns to a row it has read. So Tier-1 can decode a
//! sub-band one band at a time, the code-blocks of one code-block row, just
//! before the IDWT reads the band's first row, and keep only that band.
//!
//! Every band of every sub-band is decoded once and in order, including bands
//! the IDWT never reads, so a decode visits, decodes and rejects the same
//! code-blocks as the whole-window path. Only the order differs, so when a
//! banded decode fails, Tier-1 reruns over whole windows to report the error
//! the whole-window path would.

use alloc::vec::Vec;
use core::ops::Range;

use super::subband::decode_sub_band_bitplanes;
use super::{
    decode_component_tile_bit_planes_budgeted, tier1, ComponentInfo, CpuDecodeParallelism,
    DecodeAllocationBudget, DecodeProfileTimings, DecompositionStorage, Header, Result, Tile,
    TileDecodeContext,
};
use super::{record_workspace, reversible_exact, store};
use crate::error::{DecodeError, DecodingError, ValidationError};
use crate::j2c::build;
use crate::j2c::codestream::WaveletTransform;
use crate::j2c::idwt::{ComponentLines, LinePlan, LineReconstruction, SubBandRows};
use crate::j2c::mct::DeferredMct;
use crate::j2c::rect::IntRect;
use crate::profile;
use crate::{try_zero_fill_decode_elements, ComponentPlane, ComponentRowSink};

/// Whether a tile's Tier-1 decodes in bands, given that it feeds the
/// streamed IDWT: in stored windows clipped to it, on the calling thread
/// alone, so banding costs it no parallelism, and every component has a level
/// to reconstruct. Everything here is known before the tile is laid out, so
/// `streams_rows` can require it of every tile up front.
pub(super) fn applies(
    header: &Header<'_>,
    tile: &Tile<'_>,
    parallelism: CpuDecodeParallelism,
    clip_to_idwt_windows: bool,
) -> bool {
    clip_to_idwt_windows
        && tier1_runs_serially(parallelism)
        && tile.component_infos.iter().all(|component| {
            component.num_decomposition_levels() > header.skipped_resolution_levels
        })
}

pub(super) fn tier1_runs_serially(parallelism: CpuDecodeParallelism) -> bool {
    #[cfg(feature = "parallel")]
    {
        parallelism != CpuDecodeParallelism::Auto || rayon::current_num_threads() < 2
    }
    #[cfg(not(feature = "parallel"))]
    {
        let _ = parallelism;
        true
    }
}

/// Decode component `component_idx` of a banded tile: run the streamed IDWT,
/// decoding each band of its sub-bands as the IDWT reaches it, then the bands
/// it never reached.
#[expect(
    clippy::too_many_arguments,
    reason = "the banded stage shares decode_tile's state and profiling explicitly"
)]
pub(super) fn decode_component<'a>(
    tile: &Tile<'a>,
    component_idx: usize,
    header: &Header<'_>,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'a>,
    transform: WaveletTransform,
    profile_enabled: bool,
    profile_timings: &mut DecodeProfileTimings,
) -> Result<()> {
    let stage_start = profile::profile_now(profile_enabled);
    let workspace = tier1::prepare_tier1_workspace(
        tile,
        component_idx..component_idx + 1,
        header,
        tile_ctx,
        storage,
    )?;
    let mut tier1_us = 0;
    let result = decode_bands(
        tile,
        component_idx,
        header,
        tile_ctx,
        storage,
        transform,
        profile_enabled,
        &mut tier1_us,
    );
    tier1::release_tier1_workspace(tile_ctx, storage, &workspace)?;
    let elapsed = profile::elapsed_us(stage_start);
    profile_timings.codeblock_us += tier1_us;
    profile_timings.idwt_us += elapsed.saturating_sub(tier1_us);
    result.map_err(|banded_error| {
        whole_window_error(tile, component_idx, header, tile_ctx, storage, banded_error)
    })
}

/// Decode every component of a banded tile together and hand the region's
/// rows to `target` as they are finished: each output row of every
/// component, transformed as [`store::transform_streamed_rows`] transforms
/// the planes, then the bands the IDWT never reached.
pub(super) fn decode_tile_rows<'a>(
    tile: &Tile<'a>,
    header: &Header<'_>,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'a>,
    target: RowTarget<'_, '_>,
    profile_enabled: bool,
    profile_timings: &mut DecodeProfileTimings,
) -> Result<()> {
    // `streams_rows` required every tile to band, by the same `tile_bands`
    // check that laid this one out.
    debug_assert!(storage.banded_tier1, "a streamed tile must band");
    if !storage.banded_tier1 {
        return Err(
            DecodingError::UnsupportedFeature("row streaming for a tile without bands").into(),
        );
    }
    let stage_start = profile::profile_now(profile_enabled);
    let components = tile.component_infos.len();
    let workspace = tier1::prepare_tier1_workspace(tile, 0..components, header, tile_ctx, storage)?;
    let mut tier1_us = 0;
    let result = stream_rows(
        tile,
        header,
        tile_ctx,
        storage,
        target,
        profile_enabled,
        &mut tier1_us,
    );
    tier1::release_tier1_workspace(tile_ctx, storage, &workspace)?;
    let elapsed = profile::elapsed_us(stage_start);
    profile_timings.codeblock_us += tier1_us;
    profile_timings.idwt_us += elapsed.saturating_sub(tier1_us);
    result.map_err(|banded_error| {
        whole_window_tile_error(tile, header, tile_ctx, storage, banded_error)
    })?;
    record_workspace(tile_ctx, storage, 0)
}

fn stream_rows<'a>(
    tile: &Tile<'a>,
    header: &Header<'_>,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'a>,
    target: RowTarget<'_, '_>,
    profile_enabled: bool,
    tier1_us: &mut u128,
) -> Result<()> {
    let mut bands = Vec::new();
    let active_levels = (0..tile.component_infos.len())
        .map(|component| push_component_bands(storage, header, component, &mut bands));
    let line_plans = plan_tile_lines(tile, header, tile_ctx, storage, active_levels)?;
    let band_of = band_lookup(&bands)?;
    let empty = IntRect::from_xywh(0, 0, 0, 0);
    let (copy, region) = line_plans
        .first()
        .map_or((empty, empty), |plan| (plan.copy, plan.region));
    // The index first: once the ring buffer is out of `tile_ctx`, every
    // error path below must put it back.
    let (precinct_rows, index_bytes) = index_bands(storage, tile_ctx, &bands)?;
    let (mut buffer, ring_lens) = match take_line_buffer(tile_ctx, storage, &line_plans, 0) {
        Ok(taken) => taken,
        Err(error) => {
            storage.structural_workspace_bytes -= index_bytes;
            return Err(error);
        }
    };
    let mut output = RowOutput::new(tile, target, tile_ctx, copy, region);
    let mut output_samples = 0usize;
    let result = (|| {
        let mut lines = line_reconstructions(&line_plans, &ring_lens, &mut buffer)?;
        let mut rows = BandedRows {
            header,
            component_infos: &tile.component_infos,
            tile_ctx: &mut *tile_ctx,
            storage: &mut *storage,
            bands,
            band_of,
            precinct_rows,
            profile_enabled,
            tier1_us: 0,
        };
        let result = output
            .write(&mut lines, &mut rows)
            .and_then(|()| rows.decode_remaining_bands());
        *tier1_us = rows.tier1_us;
        output_samples = lines.iter().map(LineReconstruction::output_samples).sum();
        #[cfg(test)]
        for line in &lines {
            rows.tile_ctx
                .debug_counters
                .add_integer_line_switches(line.integer_switches());
        }
        result
    })();
    storage.structural_workspace_bytes -= index_bytes;
    tile_ctx.idwt_line_rings = buffer;
    tile_ctx.streamed_samples = tile_ctx.streamed_samples.saturating_add(output.streamed);
    #[cfg(test)]
    {
        tile_ctx.debug_counters.integer_rct_rows += output.integer_rct_rows;
    }
    tile_ctx.debug_counters.idwt_output_samples = tile_ctx
        .debug_counters
        .idwt_output_samples
        .saturating_add(output_samples);
    result
}

/// Plan every component's streamed reconstruction of its active levels.
/// No plans when no component has rows to reconstruct; every component of
/// a 1x1-sampled tile reconstructs the same rows.
/// Pull each component's active levels before constructing its line plan,
/// preserving the serial caller's band-push and error order.
pub(super) fn plan_tile_lines(
    tile: &Tile<'_>,
    header: &Header<'_>,
    tile_ctx: &TileDecodeContext,
    storage: &DecompositionStorage<'_>,
    active_levels: impl ExactSizeIterator<Item = Result<usize>>,
) -> Result<Vec<LinePlan>> {
    let mut line_plans = Vec::new();
    line_plans
        .try_reserve_exact(active_levels.len())
        .map_err(|_| DecodingError::HostAllocationFailed)?;
    for (component_idx, (component_info, levels)) in
        tile.component_infos.iter().zip(active_levels).enumerate()
    {
        let check = reversible_exact::line_check(tile, component_idx);
        if let Some(plan) = LinePlan::new(
            storage,
            tile_ctx,
            component_idx,
            levels?,
            header,
            (component_info.wavelet_transform(), check.checked.as_ref()),
        )? {
            line_plans.push(plan);
        }
    }
    if line_plans.is_empty() {
        return Ok(line_plans);
    }
    if line_plans.len() != tile.component_infos.len()
        || line_plans
            .iter()
            .any(|plan| plan.copy != line_plans[0].copy || plan.region != line_plans[0].region)
    {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    Ok(line_plans)
}

/// Build every component's reconstruction in its own slice of the ring buffer.
pub(super) fn line_reconstructions<'a>(
    plans: &[LinePlan],
    ring_lens: &[usize],
    mut rings: &'a mut [f32],
) -> Result<Vec<LineReconstruction<'a>>> {
    let mut lines = Vec::new();
    lines
        .try_reserve_exact(plans.len())
        .map_err(|_| DecodingError::HostAllocationFailed)?;
    for (plan, len) in plans.iter().zip(ring_lens) {
        let (ring, tail) = core::mem::take(&mut rings).split_at_mut(*len);
        rings = tail;
        lines.push(plan.reconstruction(ring)?);
    }
    Ok(lines)
}

/// Take the context's ring buffer, grown to hold every plan's rings and
/// `scratch_len` more samples, and return it with each plan's ring length.
pub(super) fn take_line_buffer(
    tile_ctx: &mut TileDecodeContext,
    storage: &DecompositionStorage<'_>,
    line_plans: &[LinePlan],
    scratch_len: usize,
) -> Result<(Vec<f32>, Vec<usize>)> {
    let mut ring_lens = Vec::new();
    ring_lens
        .try_reserve_exact(line_plans.len())
        .map_err(|_| DecodingError::HostAllocationFailed)?;
    for plan in line_plans {
        ring_lens.push(plan.ring_len()?);
    }
    let total = ring_lens
        .iter()
        .try_fold(scratch_len, |total, len| total.checked_add(*len))
        .ok_or(ValidationError::ImageTooLarge)?;
    debug_assert!(
        total <= storage.roi_idwt_charge_elements,
        "the ROI plan charged {} IDWT samples for {total}",
        storage.roi_idwt_charge_elements
    );
    let mut buffer = core::mem::take(&mut tile_ctx.idwt_line_rings);
    let resized = if buffer.len() < total {
        try_zero_fill_decode_elements(&mut buffer, total)
    } else {
        Ok(())
    };
    tile_ctx.idwt_line_rings = buffer;
    resized?;
    record_workspace(tile_ctx, storage, 0)?;
    let mut buffer = core::mem::take(&mut tile_ctx.idwt_line_rings);
    buffer.truncate(total);
    Ok((buffer, ring_lens))
}

/// Where a streamed tile hands its rows over.
pub(super) enum RowTarget<'o, 'l> {
    /// The decode's row sink.
    Sink(&'o mut (dyn ComponentRowSink + 'l)),
    /// A tile worker's own lines of the RGB8 region the decode's sink
    /// offers (see `tile_workers::decode_region_tiles`).
    #[cfg_attr(
        not(feature = "parallel"),
        expect(dead_code, reason = "only tile workers hand a tile its own lines")
    )]
    Lines(&'o mut TileLines<'l>),
}

#[cfg(feature = "parallel")]
impl<'l> RowTarget<'_, 'l> {
    /// The same target, borrowed for a shorter time.
    pub(super) fn reborrow(&mut self) -> RowTarget<'_, 'l> {
        match self {
            Self::Sink(sink) => RowTarget::Sink(&mut **sink),
            Self::Lines(lines) => RowTarget::Lines(lines),
        }
    }
}

impl RowTarget<'_, '_> {
    /// Hand rows of component samples to the sink. Lines take only packed
    /// RGB8 rows, so they refuse samples.
    fn write_rows(&mut self, x: u32, y: u32, planes: &[ComponentPlane<'_>]) -> Result<()> {
        match self {
            Self::Sink(sink) => {
                sink.write_rows(x, y, planes);
                Ok(())
            }
            Self::Lines(_) => Err(DecodingError::CodeBlockDecodeFailure.into()),
        }
    }

    fn stopped(&self) -> bool {
        match self {
            Self::Sink(sink) => sink.stopped(),
            Self::Lines(_) => false,
        }
    }
}

/// One tile's own lines of the RGB8 region a row sink offers (see
/// `ComponentRowSink::rgb8_region`): for each row the tile reconstructs, the
/// bytes of exactly its columns, which no other tile's lines hold.
pub(super) struct TileLines<'l> {
    /// The rows and columns the tile reconstructs, relative to the region.
    pub(super) rect: IntRect,
    /// A line of `3 * rect.width()` bytes for each of `rect`'s rows.
    pub(super) lines: Vec<&'l mut [u8]>,
}

/// Where a tile's reconstructed rows go: transformed, then to the target.
pub(super) struct RowOutput<'o, 't, 'l> {
    tile: &'o Tile<'t>,
    target: RowTarget<'o, 'l>,
    round_irreversible_output: bool,
    control: crate::DecodeOperationControl,
    /// Each component's bit depth and signedness.
    depths: [(u8, bool); 4],
    /// The rows, in the coordinates of `region`, that the tile reconstructs.
    copy: IntRect,
    region: IntRect,
    /// The inverse MCT of three 8-bit components, which finishes their rows
    /// for an RGB8 destination (see [`DeferredMct::pack_rgb8_row`]).
    mct: Option<DeferredMct>,
    /// Whether the tile's inverse RCT follows reconstructions that run the
    /// data check (see `reversible_exact`), so that a row whose bounds
    /// don't show the `f32` transform exact runs it in integers.
    pub(super) checked_rct: bool,
    /// Rows whose inverse RCT ran in integers.
    #[cfg(test)]
    pub(super) integer_rct_rows: usize,
    /// Samples handed to the sink.
    pub(super) streamed: usize,
}

impl<'o, 't, 'l> RowOutput<'o, 't, 'l> {
    /// The output of `tile`'s rows `copy`, in the coordinates of `region`,
    /// to `target`.
    pub(super) fn new(
        tile: &'o Tile<'t>,
        target: RowTarget<'o, 'l>,
        tile_ctx: &TileDecodeContext,
        copy: IntRect,
        region: IntRect,
    ) -> Self {
        let depths: [(u8, bool); 4] = core::array::from_fn(|index| {
            tile_ctx
                .channel_data
                .get(index)
                .map_or((0, false), |component| {
                    (component.bit_depth, component.signed)
                })
        });
        let rgb8 =
            tile.component_infos.len() == 3 && depths[..3].iter().all(|(depth, _)| *depth == 8);
        Self {
            tile,
            target,
            round_irreversible_output: tile_ctx.round_irreversible_output,
            control: tile_ctx.operation_control.clone(),
            depths,
            copy,
            region,
            mct: (rgb8 && tile.mct).then(|| {
                DeferredMct::for_rows(&tile.component_infos, tile_ctx.round_irreversible_output)
            }),
            checked_rct: reversible_exact::line_check(tile, 0).colour,
            #[cfg(test)]
            integer_rct_rows: 0,
            streamed: 0,
        }
    }

    /// The target's RGB8 rows for `rows` rows of the tile from row `y`,
    /// when it has a destination for three 8-bit components. A tile's own
    /// lines must be the rows and columns it reconstructs, and only take
    /// three 8-bit components.
    fn rgb8_rows(&mut self, y: u32, rows: usize) -> Result<Option<Rgb8Rows<'_, 'l>>> {
        let (copy, region) = (self.copy, self.region);
        let rgb8 = self.depths.len() >= 3
            && self.tile.component_infos.len() == 3
            && self.depths[..3].iter().all(|(depth, _)| *depth == 8);
        match &mut self.target {
            RowTarget::Sink(sink) => {
                if !rgb8 {
                    return Ok(None);
                }
                let Some(out) = sink.rgb8_region(region.width(), region.height()) else {
                    return Ok(None);
                };
                let stride = region.width() as usize * 3;
                let start = (y - region.y0) as usize * stride;
                let out = out
                    .get_mut(start..start + rows * stride)
                    .ok_or(DecodingError::CodeBlockDecodeFailure)?;
                Ok(Some(Rgb8Rows {
                    lines: Rgb8Lines::Strided { out, stride },
                    x: (copy.x0 - region.x0) as usize * 3,
                }))
            }
            RowTarget::Lines(tile) => {
                let own = IntRect::from_ltrb(
                    copy.x0 - region.x0,
                    copy.y0 - region.y0,
                    copy.x1 - region.x0,
                    copy.y1 - region.y0,
                );
                // A mismatch fails the tile, and the region decodes again on
                // the serial loop.
                if !rgb8 || tile.rect != own {
                    return Err(DecodingError::CodeBlockDecodeFailure.into());
                }
                let first = (y - copy.y0) as usize;
                let lines = tile
                    .lines
                    .get_mut(first..first + rows)
                    .ok_or(DecodingError::CodeBlockDecodeFailure)?;
                Ok(Some(Rgb8Rows {
                    lines: Rgb8Lines::Lines(lines),
                    x: 0,
                }))
            }
        }
    }

    /// Advance every component's reconstruction a row at a time and finish
    /// each row in the IDWT's ring once no lifting step reads it: transformed
    /// in place and packed into the sink's RGB8 rows when it has them, the
    /// inverse MCT fused into the pack where [`DeferredMct::pack_rgb8_row`]
    /// fuses it, else handed to `write_rows`.
    pub(super) fn write(
        &mut self,
        lines: &mut [LineReconstruction<'_>],
        rows: &mut dyn SubBandRows,
    ) -> Result<()> {
        let (copy, components) = (self.copy, lines.len());
        let width = copy.width() as usize;
        if lines.is_empty() || width == 0 {
            return Ok(());
        }
        let (tile, round_irreversible_output, mct) =
            (self.tile, self.round_irreversible_output, self.mct);
        for y in copy.y0..copy.y1 {
            self.control.check()?;
            // Every component's row final before any takes the arrival that
            // frees it, so the bands decode in the order rows handed over
            // final read them, and a failing tile meets the same band first.
            for line in lines.iter_mut() {
                line.finish_next_row(rows)?;
            }
            // The bounds cover every row handed over so far, this one too.
            let mut bounds = [None; 3];
            if self.checked_rct {
                for (bound, line) in bounds.iter_mut().zip(lines.iter()) {
                    *bound = line.output_bound();
                }
            }
            let mut outputs: [&mut [f32]; 4] = Default::default();
            let mut integers: [Option<&[i32]>; 4] = Default::default();
            for ((line, output), row_integers) in lines
                .iter_mut()
                .zip(outputs.iter_mut())
                .zip(integers.iter_mut())
            {
                let row = line
                    .next_row_unread(rows)?
                    .ok_or(DecodingError::CodeBlockDecodeFailure)?;
                if row.y != y || row.samples.len() != width {
                    return Err(DecodingError::CodeBlockDecodeFailure.into());
                }
                *output = row.samples;
                *row_integers = row.integers;
            }
            let outputs = &mut outputs[..components];
            let exact = self.checked_rct
                && match &*outputs {
                    [red, green, blue, ..] => reversible_exact::streamed_rct_needs_integers(
                        [red, green, blue],
                        [integers[0], integers[1], integers[2]],
                        bounds,
                    ),
                    _ => false,
                };
            let transform_rows = |outputs: &mut [&mut [f32]]| {
                if exact {
                    store::transform_streamed_rows_exact(
                        tile,
                        round_irreversible_output,
                        outputs,
                        &integers[..components],
                    )
                } else {
                    store::transform_streamed_rows(tile, round_irreversible_output, outputs)
                }
            };
            #[cfg(test)]
            {
                self.integer_rct_rows += usize::from(exact);
            }
            if let Some(mut rgb8) = self.rgb8_rows(y, 1)? {
                let pixels = rgb8.pixels(0, width)?;
                match (mct.filter(|_| !exact), outputs) {
                    (Some(mct), [red, green, blue]) => {
                        mct.pack_rgb8_row([red, green, blue], pixels, crate::color::pack_rgb8);
                    }
                    (_, outputs) => {
                        transform_rows(outputs)?;
                        let [red, green, blue, ..] = outputs else {
                            return Err(DecodingError::CodeBlockDecodeFailure.into());
                        };
                        crate::color::pack_rgb8([red, green, blue], pixels);
                    }
                }
                self.streamed = self.streamed.saturating_add(width * components);
                continue;
            }
            transform_rows(outputs)?;
            let component_rows: [ComponentPlane<'_>; 4] =
                core::array::from_fn(|index| ComponentPlane {
                    samples: outputs.get(index).map_or(&[][..], |row| &**row),
                    dimensions: (copy.width(), 1),
                    bit_depth: self.depths[index].0,
                    signed: self.depths[index].1,
                    sampling: (1, 1),
                });
            self.target.write_rows(
                copy.x0 - self.region.x0,
                y - self.region.y0,
                &component_rows[..components],
            )?;
            self.streamed = self.streamed.saturating_add(width * components);
            if self.target.stopped() {
                return Err(DecodingError::SinkStopped.into());
            }
        }
        Ok(())
    }
}

#[cfg(feature = "parallel")]
impl RowOutput<'_, '_, '_> {
    /// [`Self::write`] through one reader per component, each on its own
    /// pool task, `batch` rows at a time. Each component's reconstruction
    /// advances `batch` rows into its own rows of `scratch`, then the rows
    /// are transformed and handed over, packed straight into the sink's RGB8
    /// destination when it has one for three 8-bit components. With room for
    /// two batches in `scratch`, a batch is transformed and packed on the
    /// pool while the next one reconstructs.
    pub(super) fn write_batches(
        &mut self,
        lines: &mut [LineReconstruction<'_>],
        readers: &mut [&mut (dyn SubBandRows + Send)],
        scratch: &mut [f32],
        batch: usize,
    ) -> Result<()> {
        let (copy, components) = (self.copy, lines.len());
        let width = copy.width() as usize;
        if lines.is_empty() || width == 0 || batch == 0 {
            return Ok(());
        }
        let batch_len = width
            .checked_mul(batch)
            .ok_or(ValidationError::ImageTooLarge)?;
        let half = batch_len
            .checked_mul(components)
            .ok_or(ValidationError::ImageTooLarge)?;
        let transform = (self.tile, self.round_irreversible_output);
        let tasks = readers.len();
        let (now, rest) = scratch.split_at_mut(half.min(scratch.len()));
        // With room for two batches, a batch is transformed and handed over
        // on the pool while the next one reconstructs in the other half of
        // `scratch`.
        let pipelined = rest.len() >= half;
        let mut halves = [now, rest];
        // A checked tile's batches keep the rows whose samples `f32` can't
        // hold as integers, for the inverse RCT.
        if self.checked_rct && batch > BatchIntegers::MAX_ROWS {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        let checked = self.checked_rct;
        let mut integers = [BatchIntegers::default(); 2];
        // The rows, from a row, of the batch in `halves[1]` left to finish.
        let mut pending = None;
        let mut y = copy.y0;
        loop {
            let rows = (copy.y1.saturating_sub(y) as usize).min(batch);
            let [now, before] = &mut halves;
            let [now_integers, before_integers] = &mut integers;
            let done = pending.take();
            if rows == 0 {
                if let Some(done) = done {
                    self.finish_batch(
                        transform,
                        (before, checked.then_some(&*before_integers)),
                        done,
                        (batch_len, components, tasks),
                        None,
                    )?;
                }
                return Ok(());
            }
            let mut parts = batch_parts(now, batch_len, rows * width, components)?;
            let mut reconstruct = || {
                reconstruct_batch(
                    lines,
                    readers,
                    &mut parts[..components],
                    (y, width),
                    checked.then_some(&mut *now_integers),
                )
            };
            match done {
                Some(done) => self.finish_batch(
                    transform,
                    (before, checked.then_some(&*before_integers)),
                    done,
                    (batch_len, components, tasks),
                    Some(&mut reconstruct),
                )?,
                None => reconstruct()?,
            }
            if pipelined {
                pending = Some((y, rows));
                halves.swap(0, 1);
                integers.swap(0, 1);
            } else {
                let [now, _] = &mut halves;
                self.finish_batch(
                    transform,
                    (now, checked.then_some(&integers[0])),
                    (y, rows),
                    (batch_len, components, tasks),
                    None,
                )?;
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "a batch holds at most the `copy.y1 - y` rows left, a u32"
            )]
            let rows = rows as u32;
            y += rows;
        }
    }

    /// Transform the `rows` rows of each component in `buffer`, `batch_len`
    /// samples apart, from row `y`, in up to `tasks` ranges, and hand them
    /// over: packed into the sink's RGB8 rows when it has them, else through
    /// `write_rows`. With `alongside`, the rows finish on the pool while
    /// `alongside` runs here.
    fn finish_batch(
        &mut self,
        transform: (&Tile<'_>, bool),
        (buffer, integers): (&mut [f32], Option<&BatchIntegers>),
        (y, rows): (u32, usize),
        (batch_len, components, tasks): (usize, usize, usize),
        alongside: Option<&mut dyn FnMut() -> Result<()>>,
    ) -> Result<()> {
        let width = self.copy.width() as usize;
        let mut parts = batch_parts(buffer, batch_len, rows * width, components)?;
        let mct = self.mct;
        let destination = self.rgb8_rows(y, rows)?;
        let packed = destination.is_some();
        let mct = mct.filter(|_| packed);
        let finished = match alongside {
            Some(alongside) => {
                let mut finished = Ok(0);
                let mut alongside_result = Ok(());
                overlap(
                    || {
                        finished = finish_rows(
                            (transform, mct, integers),
                            &mut parts[..components],
                            width,
                            destination,
                            tasks,
                        );
                    },
                    || alongside_result = alongside(),
                );
                alongside_result.and(finished)
            }
            None => finish_rows(
                (transform, mct, integers),
                &mut parts[..components],
                width,
                destination,
                tasks,
            ),
        };
        #[cfg(test)]
        if let Ok(rows) = finished {
            self.integer_rct_rows += rows;
        }
        let finished = finished.map(drop);
        let samples = rows * width * components;
        if packed {
            // The rows are in the destination once they are packed, whatever
            // failed alongside, so they count as handed over: a tile that
            // then fails must not decode them again.
            self.streamed = self.streamed.saturating_add(samples);
            return finished;
        }
        finished?;
        self.write_component_rows(&parts[..components], y, rows)?;
        self.streamed = self.streamed.saturating_add(samples);
        if self.target.stopped() {
            return Err(DecodingError::SinkStopped.into());
        }
        Ok(())
    }

    /// Hand `rows` rows of each component in `parts`, from row `y`, to the
    /// sink.
    fn write_component_rows(&mut self, parts: &[&mut [f32]], y: u32, rows: usize) -> Result<()> {
        let (copy, region) = (self.copy, self.region);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "`rows` is one batch of the copy rectangle's rows, at most its u32 height"
        )]
        let component_rows: [ComponentPlane<'_>; 4] =
            core::array::from_fn(|index| ComponentPlane {
                samples: parts.get(index).map_or(&[][..], |part| &**part),
                dimensions: (copy.width(), rows as u32),
                bit_depth: self.depths[index].0,
                signed: self.depths[index].1,
                sampling: (1, 1),
            });
        self.target.write_rows(
            copy.x0 - region.x0,
            y - region.y0,
            &component_rows[..parts.len()],
        )
    }
}

/// Each component's first `len` samples of its `batch_len` in `buffer`.
#[cfg(feature = "parallel")]
fn batch_parts(
    buffer: &mut [f32],
    batch_len: usize,
    len: usize,
    components: usize,
) -> Result<[&mut [f32]; 4]> {
    let mut parts: [&mut [f32]; 4] = Default::default();
    for (part, chunk) in parts
        .iter_mut()
        .zip(buffer.chunks_exact_mut(batch_len))
        .take(components)
    {
        *part = chunk
            .get_mut(..len)
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    }
    if parts[..components.min(4)]
        .iter()
        .any(|part| part.len() != len)
    {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    Ok(parts)
}

/// Run `spawned` on the pool while `inline` runs here, and return once both
/// have.
#[cfg(feature = "parallel")]
fn overlap(spawned: impl FnOnce() + Send, inline: impl FnOnce()) {
    rayon::in_place_scope(|scope| {
        scope.spawn(move |_| spawned());
        inline();
    });
}

/// What a batch of a tile whose inverse RCT follows checked reconstructions
/// holds besides its rows (see `reversible_exact`): for each component, the
/// bound its reconstruction gave once it reconstructed the batch, and the
/// rows that hold its integers, as their `i32` bits, because `f32` can't
/// hold their samples.
#[cfg(feature = "parallel")]
#[derive(Clone, Copy, Default)]
struct BatchIntegers {
    bounds: [Option<u64>; 4],
    rows: [[u64; 8]; 4],
}

/// A component's part of a [`BatchIntegers`]: its bound and its rows that
/// hold integers.
#[cfg(feature = "parallel")]
type HeldRows<'a> = (&'a mut Option<u64>, &'a mut [u64; 8]);

#[cfg(feature = "parallel")]
impl BatchIntegers {
    /// The rows a batch's bitsets cover; batches hold at most 512 rows (see
    /// `idwt::streamed_batch_rows`).
    const MAX_ROWS: usize = 512;

    fn holds_integers(&self, component: usize, row: usize) -> bool {
        self.rows
            .get(component)
            .and_then(|rows| rows.get(row / 64))
            .is_some_and(|bits| bits & (1 << (row % 64)) != 0)
    }
}

/// Reconstruct the next `parts[c].len() / width` rows of each component `c`,
/// from row `first_y`, into `parts[c]`, through its own reader: on the pool,
/// one component per task. With `integers`, rows whose samples `f32` can't
/// hold keep their integers there.
#[cfg(feature = "parallel")]
fn reconstruct_batch(
    lines: &mut [LineReconstruction<'_>],
    readers: &mut [&mut (dyn SubBandRows + Send)],
    parts: &mut [&mut [f32]],
    (first_y, width): (u32, usize),
    integers: Option<&mut BatchIntegers>,
) -> Result<()> {
    if readers.len() < lines.len() {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    let mut results: [Result<()>; 4] = core::array::from_fn(|_| Ok(()));
    let mut unchecked = BatchIntegers::default();
    let checked = integers.is_some();
    let integers = integers.unwrap_or(&mut unchecked);
    rayon::in_place_scope(|scope| {
        let mut tasks = lines
            .iter_mut()
            .zip(readers.iter_mut())
            .zip(parts.iter_mut())
            .zip(results.iter_mut())
            .zip(integers.bounds.iter_mut().zip(integers.rows.iter_mut()));
        let first = tasks.next();
        for ((((line, reader), part), result), held) in tasks {
            scope.spawn(move |_| {
                *result = reconstruct_rows_into(
                    line,
                    &mut **reader,
                    (part, checked.then_some(held)),
                    (first_y, width),
                );
            });
        }
        if let Some(((((line, reader), part), result), held)) = first {
            *result = reconstruct_rows_into(
                line,
                &mut **reader,
                (part, checked.then_some(held)),
                (first_y, width),
            );
        }
    });
    results.into_iter().collect()
}

/// The next rows of `line`, from row `first_y`, through `rows`, into `out`,
/// `width` samples each. With `held`, a row whose samples `f32` can't hold
/// goes into `out` as its integers' bits, and is marked there, and the
/// line's bound after the rows is recorded.
#[cfg(feature = "parallel")]
fn reconstruct_rows_into(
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

/// Output rows that take three 8-bit components packed as RGB8.
struct Rgb8Rows<'o, 'l> {
    /// One output line per reconstructed row.
    lines: Rgb8Lines<'o, 'l>,
    /// Where the reconstructed samples start in each output line, in bytes.
    x: usize,
}

/// The lines of [`Rgb8Rows`].
enum Rgb8Lines<'o, 'l> {
    /// Whole output rows, `stride` bytes each.
    Strided { out: &'o mut [u8], stride: usize },
    /// A tile worker's own lines (see [`TileLines`]).
    Lines(&'o mut [&'l mut [u8]]),
}

impl Rgb8Rows<'_, '_> {
    /// The pixels of line `index` that `width` reconstructed samples fill.
    fn pixels(&mut self, index: usize, width: usize) -> Result<&mut [u8]> {
        let line = match &mut self.lines {
            Rgb8Lines::Strided { out, stride } => index
                .checked_mul(*stride)
                .and_then(|start| out.get_mut(start..start.checked_add(*stride)?)),
            Rgb8Lines::Lines(lines) => lines.get_mut(index).map(|line| &mut **line),
        };
        line.and_then(|line| line.get_mut(self.x..self.x.checked_add(width.checked_mul(3)?)?))
            .ok_or_else(|| DecodingError::CodeBlockDecodeFailure.into())
    }

    /// The first `rows` lines, and the rest.
    #[cfg(feature = "parallel")]
    fn split_at(self, rows: usize) -> (Self, Self) {
        let x = self.x;
        let (head, tail) = match self.lines {
            Rgb8Lines::Strided { out, stride } => {
                let (head, tail) = out.split_at_mut(rows.saturating_mul(stride).min(out.len()));
                (
                    Rgb8Lines::Strided { out: head, stride },
                    Rgb8Lines::Strided { out: tail, stride },
                )
            }
            Rgb8Lines::Lines(lines) => {
                let (head, tail) = lines.split_at_mut(rows.min(lines.len()));
                (Rgb8Lines::Lines(head), Rgb8Lines::Lines(tail))
            }
        };
        (Self { lines: head, x }, Self { lines: tail, x })
    }
}

/// One range of a batch's rows: each component's rows and their output,
/// and for a checked tile, what the batch holds as integers from its row
/// `first`.
#[cfg(feature = "parallel")]
struct BatchRows<'p, 'o, 'l, 'i> {
    parts: [&'p mut [f32]; 4],
    rgb8: Option<Rgb8Rows<'o, 'l>>,
    integers: Option<(&'i BatchIntegers, usize)>,
}

/// How a batch's rows are transformed: the tile and whether irreversible
/// samples round, the RGB8 pack's MCT, and a checked tile's integers.
#[cfg(feature = "parallel")]
type BatchTransform<'t, 'i> = (
    (&'t Tile<'t>, bool),
    Option<DeferredMct>,
    Option<&'i BatchIntegers>,
);

#[cfg(feature = "parallel")]
impl BatchRows<'_, '_, '_, '_> {
    /// Transform the rows one at a time, as [`RowOutput::write`] does, then
    /// pack them into the RGB8 rows if there are any; with the `mct` of
    /// three components and RGB8 rows, each row finishes through
    /// [`DeferredMct::pack_rgb8_row`] instead. Returns the rows whose
    /// inverse RCT ran in integers.
    fn finish(
        mut self,
        ((tile, round_irreversible_output), mct): ((&Tile<'_>, bool), Option<DeferredMct>),
        components: usize,
        width: usize,
    ) -> Result<usize> {
        let rows = self.parts[0].len().checked_div(width).unwrap_or(0);
        if let Some((integers, first)) = self.integers {
            if !batch_rct_fits(integers, first..first + rows, components) {
                return self.finish_checked(
                    (tile, round_irreversible_output),
                    (integers, first),
                    components,
                    width,
                );
            }
        }
        if let (Some(mct), Some(rgb8)) = (mct, self.rgb8.as_mut()) {
            let [red, green, blue, _] = &mut self.parts;
            let samples = red
                .chunks_exact_mut(width)
                .zip(green.chunks_exact_mut(width))
                .zip(blue.chunks_exact_mut(width));
            for (index, ((red, green), blue)) in samples.enumerate() {
                let pixels = rgb8.pixels(index, width)?;
                mct.pack_rgb8_row([red, green, blue], pixels, crate::color::pack_rgb8);
            }
            return Ok(0);
        }
        for row in 0..rows {
            let mut outputs: [&mut [f32]; 4] = Default::default();
            for (output, part) in outputs.iter_mut().zip(self.parts.iter_mut()) {
                *output = part
                    .get_mut(row * width..(row + 1) * width)
                    .unwrap_or_default();
            }
            store::transform_streamed_rows(
                tile,
                round_irreversible_output,
                &mut outputs[..components],
            )?;
        }
        self.pack(width)?;
        Ok(0)
    }

    /// Pack the transformed rows into the RGB8 rows, if there are any.
    fn pack(self, width: usize) -> Result<()> {
        let Some(mut rgb8) = self.rgb8 else {
            return Ok(());
        };
        let [red, green, blue, _] = &self.parts;
        let samples = red
            .chunks_exact(width)
            .zip(green.chunks_exact(width))
            .zip(blue.chunks_exact(width));
        for (index, ((red, green), blue)) in samples.enumerate() {
            let pixels = rgb8.pixels(index, width)?;
            crate::color::pack_rgb8([red, green, blue], pixels);
        }
        Ok(())
    }

    /// [`Self::finish`] for a checked tile's rows whose bounds don't show
    /// the `f32` inverse RCT exact, or some of which hold integers: each row
    /// whose samples, or largest magnitudes, need it runs the transform in
    /// integers, then the rows are packed.
    fn finish_checked(
        mut self,
        (tile, round_irreversible_output): (&Tile<'_>, bool),
        (integers, first): (&BatchIntegers, usize),
        components: usize,
        width: usize,
    ) -> Result<usize> {
        let rows = self.parts[0].len().checked_div(width).unwrap_or(0);
        let mut exact_rows = 0;
        for row in 0..rows {
            let held: [bool; 4] =
                core::array::from_fn(|component| integers.holds_integers(component, first + row));
            let mut outputs: [&mut [f32]; 4] = Default::default();
            for (output, part) in outputs.iter_mut().zip(self.parts.iter_mut()) {
                *output = part
                    .get_mut(row * width..(row + 1) * width)
                    .unwrap_or_default();
            }
            let exact = match &outputs {
                [red, green, blue, _] => reversible_exact::streamed_rct_needs_integers(
                    [red, green, blue],
                    [
                        held[0].then(|| reversible_exact::integer_bits(red)),
                        held[1].then(|| reversible_exact::integer_bits(green)),
                        held[2].then(|| reversible_exact::integer_bits(blue)),
                    ],
                    [integers.bounds[0], integers.bounds[1], integers.bounds[2]],
                ),
            };
            store::transform_streamed_rows_held(
                tile,
                round_irreversible_output,
                &mut outputs[..components],
                (&held[..components], exact),
            )?;
            exact_rows += usize::from(exact);
        }
        self.pack(width)?;
        Ok(exact_rows)
    }
}

/// Whether a checked tile's batch rows `rows` take the `f32` inverse RCT as
/// they are: none of them holds integers, and the bounds of the first three
/// components show the transform exact.
#[cfg(feature = "parallel")]
fn batch_rct_fits(integers: &BatchIntegers, rows: Range<usize>, components: usize) -> bool {
    let holds = rows
        .clone()
        .any(|row| (0..components).any(|component| integers.holds_integers(component, row)));
    !holds && reversible_exact::bounds_fit_rct(&integers.bounds)
}

/// Transform each component's rows in `parts`, `width` samples each, and
/// pack them into `rgb8` when given, in up to `tasks` ranges of rows, all but
/// the first spawned on the pool.
#[cfg(feature = "parallel")]
fn finish_rows(
    (tile_transform, mct, integers): BatchTransform<'_, '_>,
    parts: &mut [&mut [f32]],
    width: usize,
    mut rgb8: Option<Rgb8Rows<'_, '_>>,
    tasks: usize,
) -> Result<usize> {
    let transform = (tile_transform, mct);
    let components = parts.len();
    let rows = parts
        .first()
        .map_or(0, |part| part.len().checked_div(width).unwrap_or(0));
    if components == 0 || components > 4 || rows == 0 {
        return Ok(0);
    }
    let range_rows = rows.div_ceil(tasks.clamp(1, 4));
    let mut rest: [&mut [f32]; 4] = Default::default();
    for (rest, part) in rest.iter_mut().zip(parts.iter_mut()) {
        *rest = &mut **part;
    }
    let mut ranges: [Option<BatchRows<'_, '_, '_, '_>>; 4] = Default::default();
    let mut first = 0;
    for range in &mut ranges {
        let take = range_rows.min(rest[0].len() / width);
        if take == 0 {
            break;
        }
        let mut range_parts: [&mut [f32]; 4] = Default::default();
        for (part, rest) in range_parts.iter_mut().zip(rest.iter_mut()) {
            let samples = core::mem::take(rest);
            let (head, tail) = samples.split_at_mut((take * width).min(samples.len()));
            *part = head;
            *rest = tail;
        }
        let range_rgb8 = match rgb8.take() {
            Some(rows) => {
                let (head, tail) = rows.split_at(take);
                rgb8 = Some(tail);
                Some(head)
            }
            None => None,
        };
        *range = Some(BatchRows {
            parts: range_parts,
            rgb8: range_rgb8,
            integers: integers.map(|integers| (integers, first)),
        });
        first += take;
    }
    let mut results: [Result<usize>; 4] = core::array::from_fn(|_| Ok(0));
    rayon::in_place_scope(|scope| {
        let mut jobs = ranges.into_iter().zip(results.iter_mut());
        let first = jobs.next();
        for (range, result) in jobs {
            if let Some(range) = range {
                scope.spawn(move |_| *result = range.finish(transform, components, width));
            }
        }
        if let Some((Some(range), result)) = first {
            *result = range.finish(transform, components, width);
        }
    });
    results.into_iter().sum()
}

/// When a lockstep decode fails, rerun Tier-1 over whole windows one
/// component at a time, in the order the planes path decodes them, and
/// return the first error. If the whole windows don't fit the cap, or the
/// rerun succeeds, keep the banded error.
pub(super) fn whole_window_tile_error<'a>(
    tile: &Tile<'a>,
    header: &Header<'_>,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'a>,
    banded_error: DecodeError,
) -> DecodeError {
    if matches!(
        banded_error,
        DecodeError::Decoding(DecodingError::Cancelled | DecodingError::SinkStopped)
    ) {
        return banded_error;
    }
    #[cfg(all(test, feature = "parallel"))]
    {
        let counters = &mut tile_ctx.debug_counters;
        counters.whole_window_reruns += 1;
        counters.scratches_live_in_reruns += super::subband::BlockScratch::live();
    }
    storage.coefficient_layout = build::CoefficientLayout::Component;
    if build::lay_out_whole_region_coefficients(storage).is_err() {
        return banded_error;
    }
    for component_idx in 0..tile.component_infos.len() {
        storage.stale_coefficients = true;
        if let Err(error) = decode_component_tile_bit_planes_budgeted(
            tile,
            component_idx..component_idx + 1,
            tile_ctx,
            storage,
            header,
            &mut None,
            CpuDecodeParallelism::Serial,
            false,
        ) {
            return error;
        }
    }
    banded_error
}

#[expect(
    clippy::too_many_arguments,
    reason = "the banded stage shares decode_tile's state and profiling explicitly"
)]
fn decode_bands<'a>(
    tile: &Tile<'a>,
    component_idx: usize,
    header: &Header<'_>,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'a>,
    transform: WaveletTransform,
    profile_enabled: bool,
    tier1_us: &mut u128,
) -> Result<()> {
    let mut bands = Vec::new();
    let active_levels = push_component_bands(storage, header, component_idx, &mut bands)?;
    let band_of = band_lookup(&bands)?;
    let (precinct_rows, index_bytes) = index_bands(storage, tile_ctx, &bands)?;

    tile_ctx.idwt_output.placement = crate::j2c::idwt::IdwtPlacement::Coefficients;
    tile_ctx.idwt_output.coefficients = Vec::new();
    tile_ctx.idwt_output.rect = IntRect::from_xywh(0, 0, 0, 0);
    let mut lines = match ComponentLines::prepare(
        storage,
        tile_ctx,
        component_idx,
        active_levels,
        header,
        transform,
        None,
    ) {
        Ok(lines) => lines,
        Err(error) => {
            storage.structural_workspace_bytes -= index_bytes;
            return Err(error);
        }
    };

    let mut rows = BandedRows {
        header,
        component_infos: &tile.component_infos,
        tile_ctx: &mut *tile_ctx,
        storage: &mut *storage,
        bands,
        band_of,
        precinct_rows,
        profile_enabled,
        tier1_us: 0,
    };
    let result = lines.as_mut().map_or(Ok(()), |lines| lines.run(&mut rows));
    let result = result.and_then(|()| rows.decode_remaining_bands());
    *tier1_us = rows.tier1_us;
    drop(rows);
    let result = lines.map_or(result, |lines| lines.finish(tile_ctx, result));
    storage.structural_workspace_bytes -= index_bytes;
    result
}

/// Add the bands of each active resolution's sub-bands of `component_idx`,
/// in the order the whole-window path decodes them, and return how many
/// levels the component reconstructs.
fn push_component_bands(
    storage: &DecompositionStorage<'_>,
    header: &Header<'_>,
    component_idx: usize,
    bands: &mut Vec<SubBandBands>,
) -> Result<usize> {
    let tile_decompositions = &storage.tile_decompositions[component_idx];
    let active_levels = tile_decompositions
        .decompositions
        .len()
        .checked_sub(usize::from(header.skipped_resolution_levels))
        .filter(|levels| *levels > 0)
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    bands
        .try_reserve(1 + 3 * active_levels)
        .map_err(|_| DecodingError::HostAllocationFailed)?;
    for resolution in 0..=active_levels {
        let resolution =
            u8::try_from(resolution).map_err(|_| DecodingError::CodeBlockDecodeFailure)?;
        for sub_band in tile_decompositions.sub_band_iter(resolution, &storage.decompositions) {
            let stored = storage.sub_bands[sub_band].storage_rect;
            bands.push(SubBandBands {
                sub_band,
                component: component_idx,
                resolution,
                stored,
                slot: IntRect::from_ltrb(stored.x0, stored.y0, stored.x1, stored.y0),
                last_band: None,
            });
        }
    }
    Ok(active_levels)
}

/// Build the row index of `bands` and charge it to the structural
/// workspace, returning it with its bytes, which the caller releases.
fn index_bands(
    storage: &mut DecompositionStorage<'_>,
    tile_ctx: &TileDecodeContext,
    bands: &[SubBandBands],
) -> Result<(Option<Vec<Vec<PrecinctRow>>>, usize)> {
    // The row index is optional. If building it fails, use the original scans.
    // A built index stays charged while the bands decode and allocate scratch.
    let mut index_budget = DecodeAllocationBudget::for_storage(storage)?;
    let baseline_bytes = index_budget.live_bytes();
    #[cfg(test)]
    let precinct_rows = if tile_ctx.reject_band_index {
        Err(ValidationError::ImageTooLarge.into())
    } else {
        build_precinct_rows(storage, bands, &mut index_budget)
    }
    .ok();
    #[cfg(not(test))]
    let precinct_rows = {
        let _ = tile_ctx;
        build_precinct_rows(storage, bands, &mut index_budget).ok()
    };
    let index_bytes = if precinct_rows.is_some() {
        index_budget.live_bytes() - baseline_bytes
    } else {
        0
    };
    storage.structural_workspace_bytes = storage
        .structural_workspace_bytes
        .checked_add(index_bytes)
        .ok_or(ValidationError::ImageTooLarge)?;
    Ok((precinct_rows, index_bytes))
}

/// When a banded decode fails, rerun the component's Tier-1 over whole
/// windows, the old way, and return its error, which is the one the
/// whole-window path reports. If the whole windows don't fit the cap, or the
/// rerun succeeds, keep the banded error.
pub(super) fn whole_window_error<'a>(
    tile: &Tile<'a>,
    component_idx: usize,
    header: &Header<'_>,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'a>,
    banded_error: DecodeError,
) -> DecodeError {
    if matches!(
        banded_error,
        DecodeError::Decoding(DecodingError::Cancelled | DecodingError::SinkStopped)
    ) {
        return banded_error;
    }
    if build::lay_out_whole_region_coefficients(storage).is_err() {
        return banded_error;
    }
    storage.stale_coefficients = true;
    match decode_component_tile_bit_planes_budgeted(
        tile,
        component_idx..component_idx + 1,
        tile_ctx,
        storage,
        header,
        &mut None,
        CpuDecodeParallelism::Serial,
        false,
    ) {
        Err(error) => error,
        Ok(()) => banded_error,
    }
}

/// The bands of one sub-band.
struct SubBandBands {
    sub_band: usize,
    component: usize,
    resolution: u8,
    /// The sub-band's stored rectangle.
    stored: IntRect,
    /// The stored rows of the band its coefficients hold.
    slot: IntRect,
    /// The first row of the last band decoded.
    last_band: Option<u32>,
}

/// The [`band_lookup`] entry of a sub-band id without bands.
const NO_BAND: usize = usize::MAX;

/// For every sub-band id up to the largest in `bands`, the index of its
/// first entry there, or [`NO_BAND`]: the IDWT looks its sub-bands up
/// several times a row.
fn band_lookup(bands: &[SubBandBands]) -> Result<Vec<usize>> {
    let len = bands
        .iter()
        .map(|bands| bands.sub_band + 1)
        .max()
        .unwrap_or(0);
    let mut band_of = Vec::new();
    band_of
        .try_reserve_exact(len)
        .map_err(|_| DecodingError::HostAllocationFailed)?;
    band_of.resize(len, NO_BAND);
    // From the last, so that the first entry of a sub-band wins.
    for (index, bands) in bands.iter().enumerate().rev() {
        band_of[bands.sub_band] = index;
    }
    Ok(band_of)
}

struct PrecinctRow {
    first_y: u32,
    last_y: u32,
    precincts: Range<usize>,
}

fn build_precinct_rows(
    storage: &DecompositionStorage<'_>,
    bands: &[SubBandBands],
    budget: &mut DecodeAllocationBudget,
) -> Result<Vec<Vec<PrecinctRow>>> {
    let mut indexed = Vec::new();
    budget.reserve_new(&mut indexed, bands.len())?;
    for band in bands {
        indexed.push(collect_precinct_rows(storage, band.sub_band, budget)?);
    }
    Ok(indexed)
}

fn collect_precinct_rows(
    storage: &DecompositionStorage<'_>,
    sub_band: usize,
    budget: &mut DecodeAllocationBudget,
) -> Result<Vec<PrecinctRow>> {
    let mut rows: Vec<PrecinctRow> = Vec::new();
    for index in storage.sub_bands[sub_band].precincts.clone() {
        let precinct = &storage.precincts[index];
        let blocks = &storage.code_blocks[precinct.code_blocks.clone()];
        let Some((first, last)) = blocks.first().zip(blocks.last()) else {
            continue;
        };
        if let Some(row) = rows.last_mut().filter(|row| row.first_y == first.rect.y0) {
            row.last_y = row.last_y.max(last.rect.y0);
            row.precincts.end = index + 1;
        } else {
            budget.reserve_additional(&mut rows, 1)?;
            rows.push(PrecinctRow {
                first_y: first.rect.y0,
                last_y: last.rect.y0,
                precincts: index..index + 1,
            });
        }
    }
    Ok(rows)
}

/// Decodes the bands of a component's sub-bands as the streamed IDWT asks
/// for their rows.
struct BandedRows<'r, 'a> {
    header: &'r Header<'r>,
    component_infos: &'r [ComponentInfo],
    tile_ctx: &'r mut TileDecodeContext,
    storage: &'r mut DecompositionStorage<'a>,
    bands: Vec<SubBandBands>,
    /// [`band_lookup`] of `bands`.
    band_of: Vec<usize>,
    precinct_rows: Option<Vec<Vec<PrecinctRow>>>,
    profile_enabled: bool,
    tier1_us: u128,
}

impl BandedRows<'_, '_> {
    fn position(&self, sub_band: usize) -> Result<usize> {
        self.band_of
            .get(sub_band)
            .copied()
            .filter(|&index| index != NO_BAND)
            .ok_or(DecodingError::CodeBlockDecodeFailure.into())
    }

    /// The precincts whose code-block rows can contain `y`. Build visits
    /// precincts from top to bottom, then left to right within a row.
    fn band_precincts(&self, index: usize, y: u32) -> Result<Range<usize>> {
        let rows = self
            .precinct_rows
            .as_ref()
            .and_then(|indexed| indexed.get(index))
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        let at = rows.partition_point(|row| row.last_y < y);
        rows.get(at)
            .filter(|row| row.first_y <= y)
            .map(|row| row.precincts.clone())
            .ok_or(DecodingError::CodeBlockDecodeFailure.into())
    }

    /// The rows of the sub-band's first band below `last_band`, or `None`
    /// when no code-block starts below it. A code-block row of a sub-band
    /// starts and ends on the same rows for all of its code-blocks.
    fn next_band(&self, index: usize) -> Option<Range<u32>> {
        let bands = &self.bands[index];
        let Some(indexed) = self.precinct_rows.as_ref() else {
            let sub_band = &self.storage.sub_bands[bands.sub_band];
            return self.storage.precincts[sub_band.precincts.clone()]
                .iter()
                .flat_map(|precinct| &self.storage.code_blocks[precinct.code_blocks.clone()])
                .map(|block| block.rect)
                .filter(|rect| bands.last_band.is_none_or(|last| rect.y0 > last))
                .min_by_key(|rect| rect.y0)
                .map(|rect| rect.y0..rect.y1);
        };
        let rows = &indexed[index];
        let start = bands
            .last_band
            .map_or(0, |last| rows.partition_point(|row| row.last_y <= last));
        for row in &rows[start..] {
            let mut next: Option<IntRect> = None;
            for index in row.precincts.clone() {
                let precinct = &self.storage.precincts[index];
                let blocks = &self.storage.code_blocks[precinct.code_blocks.clone()];
                let at = blocks.partition_point(|block| {
                    bands.last_band.is_some_and(|last| block.rect.y0 <= last)
                });
                if let Some(block) = blocks.get(at) {
                    if next.is_none_or(|rect| block.rect.y0 < rect.y0) {
                        next = Some(block.rect);
                    }
                }
            }
            if let Some(rect) = next {
                return Some(rect.y0..rect.y1);
            }
        }
        None
    }

    /// Decode the code-blocks that start at `rows.start` into the
    /// sub-band's coefficients, which then hold the band's stored rows.
    fn decode_band(&mut self, index: usize, rows: Range<u32>) -> Result<()> {
        #[cfg(test)]
        if let Some(left) = self.tile_ctx.fail_band_after {
            self.tile_ctx.fail_band_after = left.checked_sub(1);
            if left == 0 {
                return Err(DecodingError::CodeBlockDecodeFailure.into());
            }
        }
        let start = profile::profile_now(self.profile_enabled);
        let bands = &self.bands[index];
        let (sub_band, resolution, stored) = (bands.sub_band, bands.resolution, bands.stored);
        let component_info = self
            .component_infos
            .get(bands.component)
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        let top = rows.start.clamp(stored.y0, stored.y1);
        let bottom = rows.end.clamp(top, stored.y1);
        let slot = IntRect::from_ltrb(stored.x0, top, stored.x1, bottom);
        let original_precincts = self.storage.sub_bands[sub_band].precincts.clone();
        let band_precincts = self
            .precinct_rows
            .as_ref()
            .map(|_| self.band_precincts(index, rows.start))
            .transpose()?;
        let coefficients = self.storage.sub_bands[sub_band].coefficients.clone();
        self.storage
            .coefficients
            .get_mut(coefficients)
            .ok_or(DecodingError::CodeBlockDecodeFailure)?
            .fill(0.0);
        self.storage.sub_bands[sub_band].storage_rect = slot;
        if let Some(precincts) = band_precincts {
            self.storage.sub_bands[sub_band].precincts = precincts;
        }
        self.storage.tier1_band = Some(rows.start);
        let result = decode_sub_band_bitplanes(
            sub_band,
            resolution,
            component_info,
            self.tile_ctx,
            self.storage,
            self.header,
            &mut None,
            CpuDecodeParallelism::Serial,
            self.profile_enabled,
        );
        self.storage.tier1_band = None;
        self.storage.sub_bands[sub_band].storage_rect = stored;
        self.storage.sub_bands[sub_band].precincts = original_precincts;
        let bands = &mut self.bands[index];
        bands.slot = slot;
        bands.last_band = Some(rows.start);
        self.tier1_us += profile::elapsed_us(start);
        result
    }

    /// Decode every band the IDWT left, so that each code-block the
    /// whole-window path decodes is decoded here too.
    fn decode_remaining_bands(&mut self) -> Result<()> {
        for index in 0..self.bands.len() {
            while let Some(rows) = self.next_band(index) {
                self.decode_band(index, rows)?;
            }
        }
        Ok(())
    }
}

impl SubBandRows for BandedRows<'_, '_> {
    fn prepare_row(&mut self, sub_band: usize, y: u32) -> Result<()> {
        let index = self.position(sub_band)?;
        let stored = self.bands[index].stored;
        if y < stored.y0 || y >= stored.y1 {
            // Outside the stored rows the sub-band reads as zero.
            return Ok(());
        }
        while self.bands[index].slot.y1 <= y {
            match self.next_band(index) {
                Some(rows) if rows.start <= y => self.decode_band(index, rows)?,
                // No code-block covers the row, so it reads as zero.
                _ => {
                    let bands = &mut self.bands[index];
                    bands.slot = IntRect::from_ltrb(stored.x0, y, stored.x1, y);
                    break;
                }
            }
        }
        if y < self.bands[index].slot.y0 {
            // Rows are read in order, so a band already left can't be read
            // again.
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        Ok(())
    }

    fn samples(&self, sub_band: usize) -> (&[f32], IntRect, u32) {
        let Ok(index) = self.position(sub_band) else {
            return (&[], IntRect::from_xywh(0, 0, 0, 0), 0);
        };
        let bands = &self.bands[index];
        let coefficients = self.storage.sub_bands[sub_band].coefficients.clone();
        (
            &self.storage.coefficients[coefficients],
            bands.slot,
            bands.stored.width(),
        )
    }

    fn reserve_wide_samples(
        &mut self,
        wide: &mut Vec<i64>,
        count: usize,
        _captured: &mut DecodeAllocationBudget,
    ) -> Result<bool> {
        let mut budget = DecodeAllocationBudget::for_storage(self.storage)?;
        budget.reserve_new(wide, count)?;
        let bytes = wide
            .capacity()
            .checked_mul(core::mem::size_of::<i64>())
            .ok_or(ValidationError::ImageTooLarge)?;
        self.storage.structural_workspace_bytes = self
            .storage
            .structural_workspace_bytes
            .checked_add(bytes)
            .ok_or(ValidationError::ImageTooLarge)?;
        Ok(true)
    }
}
