// SPDX-License-Identifier: MIT OR Apache-2.0

//! Concurrent decode of the tiles of one image.
//!
//! Under [`CpuDecodeParallelism::Auto`], a full-image decode of several tiles
//! whose components are all sampled 1x1 hands the tiles to workers that live
//! only for this call. Each worker owns its Tier-1, IDWT and decomposition
//! scratch and stores into its own row slices of the component planes, so no
//! two workers write the same sample and the order tiles finish in cannot
//! change a bit. The workers split the bytes the decode cap leaves equally.
//! Any failure, a capacity error included, leaves the caller's counts as they
//! were, and the serial tile loop decodes the image again.
//!
//! A region decode whose rows stream to a sink that offers an RGB8 region
//! (see `ComponentRowSink::rgb8_region`) runs its tiles on workers the same
//! way: each worker decodes a tile as the serial loop would, with the same
//! region, and packs its rows into the tile's own lines of the sink's region.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use rayon::prelude::*;

use super::banded_tier1::TileLines;
use super::reversible_exact;
use super::store::{store_rect, TileRows};
use super::{
    decode_tile, tile_requires_exact_integer_decode, CpuDecodeParallelism, DecodeAllocationBudget,
    DecodeDebugCounters, DecodeProfileTimings, DecompositionStorage, Header, OutputRegion, Tile,
    TileDecodeContext, TileOutput, WorkspaceBytes,
};
use crate::j2c::rect::IntRect;
use crate::j2c::roi::tile_intersects_output_region;
use crate::j2c::ComponentData;
use crate::math::SimdBuffer;
use crate::{ComponentRowSink, DEFAULT_MAX_DECODE_BYTES};

#[cfg(test)]
mod tests;

/// Below this many output samples per worker, forking a worker costs more
/// than its tiles take to decode.
const MIN_SAMPLES_PER_WORKER: usize = 8 * 1024;
/// Planned bytes one worker needs per sample of the largest tile, at full
/// resolution for an image's tiles and at the decoded one for a region's,
/// plus fixed bytes per worker and, for an image's, per pool thread for
/// Tier-1 workspaces. Profiled 512x512 and larger tiles peak near 9.4 bytes
/// per sample, 64x64 tiles near 15.
const EST_BYTES_PER_TILE_SAMPLE: usize = 16;
const EST_FIXED_WORKER_BYTES: usize = 256 * 1024;
const EST_BYTES_PER_POOL_THREAD: usize = 64 * 1024;

/// Decode the tiles on workers when the decode qualifies: a region's tiles
/// into the RGB8 rows its sink offers when it streams them to `row_sink`
/// (see [`decode_region_tiles`]), else every tile into the planes (see
/// [`decode_tiles`]). Returns whether they decoded.
pub(super) fn decode(
    header: &Header<'_>,
    tiles: &[Tile<'_>],
    tile_ctx: &mut TileDecodeContext,
    retained_decode_baseline: usize,
    row_sink: &mut Option<&mut dyn ComponentRowSink>,
) -> bool {
    let decoded = match row_sink.as_deref_mut() {
        Some(sink) if tile_ctx.stream_rows => {
            decode_region_tiles(header, tiles, tile_ctx, retained_decode_baseline, sink)
        }
        _ => decode_tiles(header, tiles, tile_ctx, retained_decode_baseline),
    };
    decoded.is_some()
}

/// Decode every tile on workers, storing into `tile_ctx`'s planes and adding
/// the workers' counts to its own. Returns `None`, with those counts
/// untouched, when the image does not qualify or any tile fails.
fn decode_tiles(
    header: &Header<'_>,
    tiles: &[Tile<'_>],
    tile_ctx: &mut TileDecodeContext,
    retained_decode_baseline: usize,
) -> Option<()> {
    let threads = rayon::current_num_threads();
    let width = header.size_data.image_width() as usize;
    let height = header.size_data.image_height() as usize;
    let samples = width.checked_mul(height)?;
    let max_workers = threads
        .min(tiles.len())
        .min(samples / MIN_SAMPLES_PER_WORKER);
    if max_workers < 2 || !eligible(header, tiles, tile_ctx, samples) {
        return None;
    }
    // The job tables are charged first; the workers share what is left.
    let mut budget = DecodeAllocationBudget::from_live_bytes(retained_decode_baseline).ok()?;
    let (mut jobs, largest_tile) = plan_jobs(header, tiles, (width, height), &mut budget)?;
    let exact_rct_tiles = exact_rct_destination(tiles, &mut budget)?;
    let remaining = DEFAULT_MAX_DECODE_BYTES.checked_sub(budget.live_bytes())?;
    let worker_bytes = EST_BYTES_PER_TILE_SAMPLE
        .saturating_mul(largest_tile)
        .saturating_add(EST_FIXED_WORKER_BYTES)
        .saturating_add(EST_BYTES_PER_POOL_THREAD.saturating_mul(threads));
    // Workers the cap holds below `max_workers` run inner Auto, which can
    // outgrow a worker's share and leave the serial loop to decode the image
    // again, so such images decode serially from the start.
    if remaining / worker_bytes < max_workers {
        return None;
    }
    let workers = max_workers;
    let worker_baseline = DEFAULT_MAX_DECODE_BYTES - remaining / workers;
    // The caller's owners and the job tables stay live beside the workers.
    let shared_bytes = WorkspaceBytes {
        channels: tile_ctx.retained_channel_bytes().ok()?,
        idwt: tile_ctx.idwt_capacity_bytes().ok()?,
        tier1: tile_ctx.tier1_capacity_bytes().ok()?,
        structure: budget.live_bytes() - retained_decode_baseline,
        coefficients: 0,
    };
    let round_irreversible_output = tile_ctx.round_irreversible_output;
    #[cfg(test)]
    let force_per_sub_band = tile_ctx.force_per_sub_band;
    for plane in &mut tile_ctx.channel_data {
        split_rows(plane.container.get_mut(..samples)?, width, &mut jobs)?;
    }

    let queue = Mutex::new(jobs.into_iter());
    let failed = AtomicBool::new(false);
    let totals = (0..workers)
        .into_par_iter()
        .with_max_len(1)
        .map(|_| {
            let mut ctx = TileDecodeContext {
                #[cfg(test)]
                force_per_sub_band,
                round_irreversible_output,
                ..TileDecodeContext::default()
            };
            let mut storage = DecompositionStorage::default();
            while !failed.load(Ordering::Relaxed) {
                let Some((mut job, unclaimed)) = queue
                    .lock()
                    .ok()
                    .and_then(|mut queue| Some((queue.next()?, queue.len())))
                else {
                    break;
                };
                // With a thread for every worker and a tile for each, inner
                // fork-joins only add overhead.
                let inner = if workers < threads || unclaimed + 1 < workers {
                    CpuDecodeParallelism::Auto
                } else {
                    CpuDecodeParallelism::Serial
                };
                let decoded = tiles.get(job.index).is_some_and(|tile| {
                    decode_tile(
                        tile,
                        header,
                        &mut ctx,
                        &mut storage,
                        &mut None,
                        inner,
                        false,
                        &mut DecodeProfileTimings::default(),
                        worker_baseline,
                        TileOutput::Rows(&mut job),
                    )
                    .is_ok()
                });
                if !decoded {
                    failed.store(true, Ordering::Relaxed);
                    return None;
                }
            }
            Totals::of_with_exact(&mut ctx, &exact_rct_tiles)
        })
        .try_reduce(Totals::default, |a, b| Some(a.plus(&b)))?;
    // A poisoned queue stops the workers before every tile is claimed.
    if queue.into_inner().ok()?.len() != 0 {
        return None;
    }
    let exact_rct_tiles = exact_rct_tiles.into_inner().ok()?;

    tile_ctx.exact_rct_tiles = exact_rct_tiles;
    add_counts(&mut tile_ctx.debug_counters, &totals.counters);
    tile_ctx
        .debug_counters
        .workspace_peak
        .record(shared_bytes.plus(totals.peak));
    tile_ctx.stored_plane_samples = tile_ctx
        .stored_plane_samples
        .saturating_add(totals.stored_plane_samples);
    Some(())
}

/// Whether a full-image float decode of 1x1 sampled components stores every tile
/// through the fast path of `store` into SIMD-padded planes of at least `samples`.
fn eligible(
    header: &Header<'_>,
    tiles: &[Tile<'_>],
    tile_ctx: &TileDecodeContext,
    samples: usize,
) -> bool {
    let components = header.component_infos.len();
    tile_ctx.output_region.is_none()
        && tile_ctx.last_idwt_level_padding.is_none()
        && tile_ctx.channel_data.len() == components
        && tile_ctx
            .channel_data
            .iter()
            .all(|plane| plane.integer_container.is_none() && plane.container.len() >= samples)
        && header.component_infos.iter().all(|info| {
            info.size_info.horizontal_resolution == 1 && info.size_info.vertical_resolution == 1
        })
        && tiles.iter().all(|tile| {
            tile.component_infos.len() == components && !tile_requires_exact_integer_decode(tile)
        })
}

/// One destination for deferred exact colour transforms from every worker,
/// reserved before the remaining budget is divided among them. Ordinary
/// header-checked tiles reserve zero records.
fn exact_rct_destination(
    tiles: &[Tile<'_>],
    budget: &mut DecodeAllocationBudget,
) -> Option<Mutex<Vec<super::reversible_exact::ExactRctTile>>> {
    let capacity = tiles
        .iter()
        .filter(|tile| tile.mct && reversible_exact::tile_needs_data_check(tile))
        .count();
    let mut destination = Vec::new();
    budget.reserve_new(&mut destination, capacity).ok()?;
    Some(Mutex::new(destination))
}

/// One job per tile with its row-slice table reserved within `budget`, and
/// the samples of the largest tile.
fn plan_jobs<'p>(
    header: &Header<'_>,
    tiles: &[Tile<'_>],
    (width, height): (usize, usize),
    budget: &mut DecodeAllocationBudget,
) -> Option<(Vec<TileRows<'p>>, usize)> {
    let mut jobs = Vec::new();
    budget.reserve_new(&mut jobs, tiles.len()).ok()?;
    let mut largest_tile = 0_usize;
    for (index, tile) in tiles.iter().enumerate() {
        let rect = plan_rect(header, tile, width, height)?;
        let slices = (rect.height() as usize).checked_mul(header.component_infos.len())?;
        let mut rows = Vec::new();
        budget.reserve_new(&mut rows, slices).ok()?;
        push_reserved(&mut jobs, TileRows { index, rect, rows })?;
        let tile_samples = u64::from(tile.rect.width()) * u64::from(tile.rect.height());
        largest_tile = largest_tile.max(usize::try_from(tile_samples).ok()?);
    }
    Some((jobs, largest_tile))
}

/// The plane rectangle every component of `tile` stores, or `None` when the
/// components disagree, or it is empty or leaves the planes.
fn plan_rect(header: &Header<'_>, tile: &Tile<'_>, width: usize, height: usize) -> Option<IntRect> {
    let mut rects = header
        .component_infos
        .iter()
        .map(|info| store_rect(tile, info, header));
    let rect = rects.next()??;
    let fits = rect.x0 < rect.x1
        && rect.y0 < rect.y1
        && rect.x1 as usize <= width
        && rect.y1 as usize <= height;
    (fits && rects.all(|other| other == Some(rect))).then_some(rect)
}

/// Split one plane into the row slices of `jobs`, whose rectangles must come
/// in raster order: bands of equal rows with increasing columns, each band
/// below the one before.
fn split_rows<'p>(plane: &'p mut [f32], width: usize, jobs: &mut [TileRows<'p>]) -> Option<()> {
    let mut lines = plane.chunks_exact_mut(width).enumerate();
    let mut start = 0;
    while let Some(first) = jobs.get(start).map(|job| job.rect) {
        let len = jobs[start..]
            .iter()
            .take_while(|job| (job.rect.y0, job.rect.y1) == (first.y0, first.y1))
            .count();
        let band = &mut jobs[start..start + len];
        for y in first.y0 as usize..first.y1 as usize {
            let (_, mut line) = lines.find(|(row, _)| *row == y)?;
            let mut column = 0;
            for job in band.iter_mut() {
                let (x0, x1) = (job.rect.x0 as usize, job.rect.x1 as usize);
                let (_, rest) = line.split_at_mut_checked(x0.checked_sub(column)?)?;
                let (segment, rest) = rest.split_at_mut_checked(x1 - x0)?;
                push_reserved(&mut job.rows, segment)?;
                (line, column) = (rest, x1);
            }
        }
        start += len;
    }
    Some(())
}

/// Push into capacity reserved, and budgeted, up front.
fn push_reserved<T>(values: &mut Vec<T>, value: T) -> Option<()> {
    if values.len() == values.capacity() {
        return None;
    }
    values.push(value);
    Some(())
}

/// What the workers add to the caller's counts. They run at once, so their
/// workspace peaks add up. The tiles whose inverse RCT runs in integers
/// pass to the caller, which transforms the planes.
#[derive(Default)]
struct Totals {
    counters: DecodeDebugCounters,
    peak: WorkspaceBytes,
    stored_plane_samples: usize,
    streamed_samples: usize,
}

impl Totals {
    /// What a worker's decodes with `ctx` add.
    fn of(ctx: &mut TileDecodeContext) -> Self {
        Self {
            peak: ctx.debug_counters.workspace_peak.bytes(),
            counters: ctx.debug_counters,
            stored_plane_samples: ctx.stored_plane_samples,
            streamed_samples: ctx.streamed_samples,
        }
    }

    /// What a full-image worker adds, after moving its deferred exact colour
    /// transforms into the one pre-budgeted caller destination.
    fn of_with_exact(
        ctx: &mut TileDecodeContext,
        exact_rct_tiles: &Mutex<Vec<super::reversible_exact::ExactRctTile>>,
    ) -> Option<Self> {
        if ctx.exact_rct_tiles.is_empty() {
            return Some(Self::of(ctx));
        }
        let mut worker_tiles = core::mem::take(&mut ctx.exact_rct_tiles);
        append_reserved(exact_rct_tiles, &mut worker_tiles)?;
        Some(Self::of(ctx))
    }

    fn plus(mut self, other: &Self) -> Self {
        add_counts(&mut self.counters, &other.counters);
        add_region_counts(&mut self.counters, &other.counters);
        self.peak = self.peak.plus(other.peak);
        self.stored_plane_samples = self
            .stored_plane_samples
            .saturating_add(other.stored_plane_samples);
        self.streamed_samples = self.streamed_samples.saturating_add(other.streamed_samples);
        self
    }
}

/// Move `source` into the capacity reserved for all worker results, without
/// letting `Vec::append` grow it after worker shares have been fixed.
fn append_reserved<T>(destination: &Mutex<Vec<T>>, source: &mut Vec<T>) -> Option<()> {
    let mut destination = destination.lock().ok()?;
    if source.len() > destination.capacity().saturating_sub(destination.len()) {
        return None;
    }
    destination.append(source);
    drop(destination);
    Some(())
}

fn add_counts(into: &mut DecodeDebugCounters, from: &DecodeDebugCounters) {
    into.decoded_code_blocks += from.decoded_code_blocks;
    into.skipped_code_blocks += from.skipped_code_blocks;
    into.idwt_output_samples += from.idwt_output_samples;
    into.stored_coefficients += from.stored_coefficients;
    #[cfg(test)]
    {
        into.deferred_zeroed_coefficients += from.deferred_zeroed_coefficients;
        into.integer_idwt_components += from.integer_idwt_components;
        into.integer_rct_tiles += from.integer_rct_tiles;
        into.integer_line_levels += from.integer_line_levels;
        into.integer_line_levels_mid_image += from.integer_line_levels_mid_image;
        into.integer_rct_rows += from.integer_rct_rows;
    }
}

/// The counts a region decode's tiles add besides [`add_counts`]'s: what
/// they built, selected and streamed from the pool's bands.
fn add_region_counts(into: &mut DecodeDebugCounters, from: &DecodeDebugCounters) {
    into.built_code_blocks += from.built_code_blocks;
    into.built_layer_records += from.built_layer_records;
    into.built_precincts += from.built_precincts;
    into.selection_scanned_packets += from.selection_scanned_packets;
    into.selection_released_storage_bytes += from.selection_released_storage_bytes;
    into.pool_band_components += from.pool_band_components;
    into.pool_band_fallbacks += from.pool_band_fallbacks;
    into.pool_band_parts += from.pool_band_parts;
    #[cfg(test)]
    {
        into.packet_headers += from.packet_headers;
        into.directory_skips += from.directory_skips;
        into.ht_parallel_tasks += from.ht_parallel_tasks;
        into.pool_band_readers = into.pool_band_readers.max(from.pool_band_readers);
        into.thread_scratch_charged += from.thread_scratch_charged;
        into.thread_scratch_held += from.thread_scratch_held;
        into.whole_window_reruns += from.whole_window_reruns;
    }
}

/// Decode the tiles a region decode meets on workers, as
/// [`decode_tiles`] decodes an image's, when the region's rows stream to
/// `sink` and it offers them as an RGB8 region: each worker decodes its tile
/// for the decode's region, as the serial loop would, and packs the tile's
/// rows into the tile's own lines of that region. The workers' counts and
/// streamed samples are added to `tile_ctx`'s. Returns `None`, with those
/// untouched, when the decode does not qualify or any tile fails; rows a
/// worker packed before stay in the region, and the serial loop decodes the
/// region again, from its first tile, and reports the error it meets first.
fn decode_region_tiles(
    header: &Header<'_>,
    tiles: &[Tile<'_>],
    tile_ctx: &mut TileDecodeContext,
    retained_decode_baseline: usize,
    sink: &mut dyn ComponentRowSink,
) -> Option<()> {
    let threads = rayon::current_num_threads();
    let region = tile_ctx.output_region?;
    if threads < 2 || !region_eligible(header, tiles, tile_ctx) {
        return None;
    }
    let met = tiles
        .iter()
        .filter(|tile| tile_intersects_output_region(tile.rect, &header.size_data, region));
    let high_throughput = met.clone().all(high_throughput_tile);
    let met = met.count();
    // A worker for each tile, as many as the pool has threads.
    let workers = threads.min(met);
    if workers < 2 || !tiles_side_by_side(region, met, (threads, workers), high_throughput) {
        return None;
    }
    // The job tables are charged first; the workers share what is left.
    let mut budget = DecodeAllocationBudget::from_live_bytes(retained_decode_baseline).ok()?;
    let (mut jobs, worker_bytes) = plan_region_jobs(header, tiles, region, met, &mut budget)?;
    let remaining = DEFAULT_MAX_DECODE_BYTES.checked_sub(budget.live_bytes())?;
    // Fewer workers would lose to the pool's bands, so a cap that holds them
    // below one a tile, or a thread, decodes the region serially from the
    // start.
    if remaining / worker_bytes < workers {
        return None;
    }
    let worker_baseline = DEFAULT_MAX_DECODE_BYTES - remaining / workers;
    // The caller's owners and the job tables stay live beside the workers.
    let shared_bytes = WorkspaceBytes {
        channels: tile_ctx.retained_channel_bytes().ok()?,
        idwt: tile_ctx.idwt_capacity_bytes().ok()?,
        tier1: tile_ctx.tier1_capacity_bytes().ok()?,
        structure: budget.live_bytes() - retained_decode_baseline,
        coefficients: 0,
    };
    let out = sink.rgb8_region(region.width, region.height)?;
    split_lines(out, (region.width as usize).checked_mul(3)?, &mut jobs)?;

    let Some(totals) = run_region_workers(header, tiles, tile_ctx, jobs, workers, worker_baseline)
    else {
        #[cfg(test)]
        {
            tile_ctx.debug_counters.region_worker_fallbacks += 1;
        }
        return None;
    };
    add_counts(&mut tile_ctx.debug_counters, &totals.counters);
    add_region_counts(&mut tile_ctx.debug_counters, &totals.counters);
    tile_ctx
        .debug_counters
        .workspace_peak
        .record(shared_bytes.plus(totals.peak));
    tile_ctx.streamed_samples = tile_ctx
        .streamed_samples
        .saturating_add(totals.streamed_samples);
    #[cfg(test)]
    {
        tile_ctx.debug_counters.region_tile_workers = workers;
    }
    ltrace!(
        "region {}x{} at ({}, {}): {} tiles decoded on {} workers",
        region.width,
        region.height,
        region.x,
        region.y,
        met,
        workers
    );
    Some(())
}

/// Decode `jobs` on `workers`, each with a context of its own whose decodes
/// budget from `worker_baseline`, and return what they add. The first worker
/// to fail stops the others at their next row, and the decode returns
/// `None`.
fn run_region_workers(
    header: &Header<'_>,
    tiles: &[Tile<'_>],
    tile_ctx: &TileDecodeContext,
    jobs: Vec<RegionJob<'_>>,
    workers: usize,
    worker_baseline: usize,
) -> Option<Totals> {
    let stop = Arc::new(AtomicBool::new(false));
    let control = tile_ctx
        .operation_control
        .with_stop_flag(Arc::clone(&stop))?;
    #[cfg(test)]
    let failing_tile = FAILING_WORKER_TILE.with(core::cell::Cell::get);
    let queue = Mutex::new(jobs.into_iter());
    let next_job = || {
        if stop.load(Ordering::Relaxed) {
            return None;
        }
        queue.lock().ok()?.next()
    };
    let totals = (0..workers)
        .into_par_iter()
        .with_max_len(1)
        .map(|_| {
            let decoded = region_worker_context(tile_ctx, control.clone()).and_then(|mut ctx| {
                let mut storage = DecompositionStorage::default();
                while let Some(mut job) = next_job() {
                    let tile = tiles.get(job.index)?;
                    // Each tile decodes on its worker's thread alone: the
                    // pool's bands of several tiles at once wait on each
                    // other's threads.
                    decode_tile(
                        tile,
                        header,
                        &mut ctx,
                        &mut storage,
                        &mut None,
                        CpuDecodeParallelism::Serial,
                        false,
                        &mut DecodeProfileTimings::default(),
                        worker_baseline,
                        TileOutput::Lines(&mut job.lines),
                    )
                    .ok()?;
                    #[cfg(test)]
                    if failing_tile == Some(job.index) {
                        for line in &mut job.lines.lines {
                            line.fill(0x5a);
                        }
                        return None;
                    }
                }
                Some(Totals::of(&mut ctx))
            });
            if decoded.is_none() {
                stop.store(true, Ordering::Relaxed);
            }
            decoded
        })
        .try_reduce(Totals::default, |a, b| Some(a.plus(&b)))?;
    // A stopped or poisoned queue leaves tiles unclaimed.
    if stop.load(Ordering::Relaxed) || queue.into_inner().ok()?.len() != 0 {
        return None;
    }
    Some(totals)
}

#[cfg(test)]
std::thread_local! {
    /// Test-only: the tile whose worker, once it has packed the tile's rows,
    /// overwrites them and fails, read on the thread that starts the
    /// workers (see `tests::with_failing_worker_tile`).
    static FAILING_WORKER_TILE: core::cell::Cell<Option<usize>> =
        const { core::cell::Cell::new(None) };
}

/// Whether a region decode streams the rows of three 8-bit components from
/// every tile on the row-streamed IDWT, the rows a tile packs into its own
/// RGB8 lines (see `RowOutput::rgb8_rows`), with no cancellation flag of
/// its caller's, which the workers' own flag would replace. Fault
/// injections that count across tiles keep a test's decode on the serial
/// loop.
fn region_eligible(header: &Header<'_>, tiles: &[Tile<'_>], tile_ctx: &TileDecodeContext) -> bool {
    #[cfg(test)]
    if tile_ctx.fail_band_after.is_some()
        || tile_ctx.strand_pool_band
        || tile_ctx.tile_route_post_decode.is_some()
        || tile_ctx.reject_band_index
    {
        return false;
    }
    !tile_ctx.operation_control.has_cancellation()
        && tile_ctx.stream_rows
        && tile_ctx.line_region_idwt
        && header.component_infos.len() == 3
        && tile_ctx.channel_data.len() == 3
        && tile_ctx
            .channel_data
            .iter()
            .all(|component| component.bit_depth == 8)
        && tiles.iter().all(|tile| tile.component_infos.len() == 3)
}

/// Output samples of a tile's share of a region that keep one pool thread
/// busy on the tile's bands: classic, then HTJ2K, whose blocks decode
/// faster (see [`tiles_side_by_side`]).
const MIN_POOL_SAMPLES_PER_THREAD: (usize, usize) = (8192, 65536);

/// Whether the `met` tiles of `region`, of one coding, HTJ2K when
/// `high_throughput`, decode faster side by side on `workers`, each tile on
/// one thread, than one after another on the bands of a pool of `threads`.
/// A tile's bands keep a thread busy for each `MIN_POOL_SAMPLES_PER_THREAD`
/// samples of its share, so the workers win when the bands leave threads of
/// the pool idle and there are at least as many workers as threads the
/// bands keep busy. A cap or a pool too small for a worker each tile
/// lowers `workers`, and few tiles on a large pool leave the bands ahead.
///
/// On 1024 x 1024 tiles, a 1/4-resolution 1024 x 1024 window over 25
/// classic tiles decoded 0.89 times as fast on workers with 4 threads
/// (10,486 samples a thread), 1.03 to 1.07 times with 8 (5,243) and 1.8
/// times with 18; a full-resolution window over 2 x 2 HTJ2K tiles, 4
/// workers that the bands of 4 threads keep up with, 0.91 times as fast
/// with 2 threads and workers, as fast with 4, 0.97 to 1.21 times with 8
/// and 1.4 to 1.7 times with 18.
fn tiles_side_by_side(
    region: OutputRegion,
    met: usize,
    (threads, workers): (usize, usize),
    high_throughput: bool,
) -> bool {
    let samples = (region.width as usize).saturating_mul(region.height as usize);
    let (classic, ht) = MIN_POOL_SAMPLES_PER_THREAD;
    let per_thread = if high_throughput { ht } else { classic };
    let busy = |threads: usize| per_thread.saturating_mul(threads).saturating_mul(met);
    samples < busy(threads) && samples <= busy(workers)
}

/// Whether every component of `tile` codes its code-blocks with HTJ2K.
fn high_throughput_tile(tile: &Tile<'_>) -> bool {
    tile.component_infos.iter().all(|component| {
        component
            .coding_style
            .parameters
            .code_block_style
            .uses_high_throughput_block_coding()
    })
}

/// A worker's context for the tiles of the region decode `tile_ctx` runs,
/// under `operation_control`: its region, rounding, row-streamed IDWT and
/// component precisions, with decode scratch of its own and no planes. Its
/// decodes share their pool with the other workers'.
fn region_worker_context(
    tile_ctx: &TileDecodeContext,
    operation_control: crate::DecodeOperationControl,
) -> Option<TileDecodeContext> {
    let mut channel_data = Vec::new();
    channel_data
        .try_reserve_exact(tile_ctx.channel_data.len())
        .ok()?;
    for component in &tile_ctx.channel_data {
        channel_data.push(ComponentData {
            container: SimdBuffer::empty(),
            integer_container: None,
            bit_depth: component.bit_depth,
            signed: component.signed,
        });
    }
    Some(TileDecodeContext {
        operation_control,
        channel_data,
        output_region: tile_ctx.output_region,
        round_irreversible_output: tile_ctx.round_irreversible_output,
        defer_mct: tile_ctx.defer_mct,
        shared_pool: true,
        line_region_idwt_permitted: tile_ctx.line_region_idwt_permitted,
        line_region_idwt: tile_ctx.line_region_idwt,
        stream_rows: tile_ctx.stream_rows,
        straight_alpha_output: tile_ctx.straight_alpha_output,
        #[cfg(test)]
        force_per_sub_band: tile_ctx.force_per_sub_band,
        #[cfg(test)]
        store_whole_code_blocks: tile_ctx.store_whole_code_blocks,
        #[cfg(test)]
        whole_window_tier1: tile_ctx.whole_window_tier1,
        #[cfg(test)]
        band_parts: tile_ctx.band_parts,
        #[cfg(test)]
        band_work_cutoff: tile_ctx.band_work_cutoff,
        #[cfg(test)]
        planes_budget: tile_ctx.planes_budget,
        ..TileDecodeContext::default()
    })
}

/// A region tile's job: the tile, and its own lines of the region.
struct RegionJob<'l> {
    index: usize,
    lines: TileLines<'l>,
}

/// One job for each tile the region meets, in raster order, with its line
/// table reserved within `budget`, and the bytes a worker plans for the
/// largest tile.
fn plan_region_jobs<'l>(
    header: &Header<'_>,
    tiles: &[Tile<'_>],
    region: OutputRegion,
    met: usize,
    budget: &mut DecodeAllocationBudget,
) -> Option<(Vec<RegionJob<'l>>, usize)> {
    let mut jobs = Vec::new();
    budget.reserve_new(&mut jobs, met).ok()?;
    let bounds = IntRect::from_xywh(region.x, region.y, region.width, region.height);
    let mut largest_tile = 0_usize;
    for (index, tile) in tiles.iter().enumerate() {
        if !tile_intersects_output_region(tile.rect, &header.size_data, region) {
            continue;
        }
        let (rect, tile_samples) = region_rect(header, tile, bounds)?;
        let mut lines = Vec::new();
        budget
            .reserve_new(&mut lines, rect.height() as usize)
            .ok()?;
        push_reserved(
            &mut jobs,
            RegionJob {
                index,
                lines: TileLines { rect, lines },
            },
        )?;
        largest_tile = largest_tile.max(tile_samples);
    }
    // A worker decodes its tiles serially, so it holds no pool threads'
    // scratch; part of a tile holds no more than the whole tile at the
    // decoded resolution, while thin slices of it hold far more than their
    // own samples: the IDWT's margins and the clipped code-blocks reach well
    // beyond them. Profiled, a one-row slice of a 256 x 256 tile held 1,800
    // bytes per output sample, 7 per tile sample, and no slice, window or
    // whole tile, at any reduction, more than 5.2 per tile sample beyond the
    // fixed bytes.
    let worker_bytes = EST_BYTES_PER_TILE_SAMPLE
        .saturating_mul(largest_tile)
        .saturating_add(EST_FIXED_WORKER_BYTES);
    Some((jobs, worker_bytes))
}

/// The rows and columns of `bounds`, the region, that every component of
/// `tile` reconstructs, relative to the region, and the samples of the whole
/// tile at the decoded resolution; the rows and columns are empty when the
/// tile meets the region in the reference grid but has none of its samples.
/// `None` when the components disagree.
fn region_rect(header: &Header<'_>, tile: &Tile<'_>, bounds: IntRect) -> Option<(IntRect, usize)> {
    let mut rects = header
        .component_infos
        .iter()
        .map(|info| store_rect(tile, info, header));
    let rect = rects.next()??;
    if !rects.all(|other| other == Some(rect)) {
        return None;
    }
    let tile_samples = (rect.width() as usize).checked_mul(rect.height() as usize)?;
    if !rect.intersects(bounds) {
        return Some((IntRect::from_xywh(0, 0, 0, 0), tile_samples));
    }
    let own = rect.intersect(bounds);
    let own = IntRect::from_ltrb(
        own.x0 - bounds.x0,
        own.y0 - bounds.y0,
        own.x1 - bounds.x0,
        own.y1 - bounds.y0,
    );
    Some((own, tile_samples))
}

/// Split the region's RGB8 rows in `out`, `line_bytes` each, into the lines
/// of `jobs`. The rectangles of the jobs with samples must come in raster
/// order: bands of equal rows with increasing columns, each band below the
/// one before.
fn split_lines<'l>(out: &'l mut [u8], line_bytes: usize, jobs: &mut [RegionJob<'l>]) -> Option<()> {
    let mut rows = out.chunks_exact_mut(line_bytes).enumerate();
    let filled = |job: &RegionJob<'_>| !job.lines.rect.is_empty();
    let mut start = 0;
    while let Some(offset) = jobs[start..].iter().position(filled) {
        start += offset;
        let first = jobs[start].lines.rect;
        let len = jobs[start..]
            .iter()
            .take_while(|job| {
                !filled(job) || (job.lines.rect.y0, job.lines.rect.y1) == (first.y0, first.y1)
            })
            .count();
        let band = &mut jobs[start..start + len];
        for y in first.y0 as usize..first.y1 as usize {
            let (_, mut line) = rows.find(|(row, _)| *row == y)?;
            let mut column = 0;
            for job in band.iter_mut().filter(|job| filled(job)) {
                let x0 = (job.lines.rect.x0 as usize).checked_mul(3)?;
                let x1 = (job.lines.rect.x1 as usize).checked_mul(3)?;
                let (_, rest) = line.split_at_mut_checked(x0.checked_sub(column)?)?;
                let (segment, rest) = rest.split_at_mut_checked(x1 - x0)?;
                push_reserved(&mut job.lines.lines, segment)?;
                (line, column) = (rest, x1);
            }
        }
        start += len;
    }
    Some(())
}
