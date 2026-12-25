// SPDX-License-Identifier: MIT OR Apache-2.0

//! Each worker owns its scratch and writes disjoint samples, either plane
//! slices for full images at 1×1 sampling or lines of a region supplied by
//! `ComponentRowSink::rgb8_region`. Split the remaining budget equally. On
//! failure, discard worker counts and retry serially for deterministic error
//! reporting.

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
    DecodeDebugCounters, DecodeProfileTimings, MainHeader, TileOutput, TileRecords, TileToDecode,
    TileWorkspace, WantedOutput, WorkspaceBytes,
};
use crate::j2c::roi::tile_intersects_output_region;
use crate::j2c::work::StructureWork;
use crate::j2c::DecodedComponentPlane;
use crate::math::PaddedSamples;
use crate::measures::SampleFormat;
use crate::tiles::Rect;
use crate::{ComponentRowSink, DEFAULT_MAX_DECODE_BYTES};

#[cfg(test)]
mod tests;

const MIN_SAMPLES_PER_WORKER: usize = 8 * 1024;
/// Planned bytes one worker needs per sample of the largest tile, at full
/// resolution for an image's tiles and at the decoded one for a region's,
/// plus fixed bytes per worker and, for an image's, per pool thread for
/// Tier-1 workspaces.
const EST_BYTES_PER_TILE_SAMPLE: usize = 16;
const EST_FIXED_WORKER_BYTES: usize = 256 * 1024;
const EST_BYTES_PER_POOL_THREAD: usize = 64 * 1024;

pub(super) fn decode(
    main_header: &MainHeader<'_>,
    tiles: &[TileToDecode<'_>],
    workspace: &mut TileWorkspace,
    retained_decode_baseline: usize,
    row_sink: &mut Option<&mut dyn ComponentRowSink>,
) -> bool {
    let work = &StructureWork::for_decode(main_header, tiles);
    let decoded = match row_sink.as_deref_mut() {
        Some(sink) if workspace.stream_rows => decode_region_tiles(
            main_header,
            tiles,
            workspace,
            retained_decode_baseline,
            work,
            sink,
        ),
        _ => decode_tiles(
            main_header,
            tiles,
            workspace,
            retained_decode_baseline,
            work,
        ),
    };
    decoded.is_some()
}

/// Returns `None`, with the workspace's counts untouched, when the image does
/// not qualify or any tile fails.
fn decode_tiles(
    main_header: &MainHeader<'_>,
    tiles: &[TileToDecode<'_>],
    workspace: &mut TileWorkspace,
    retained_decode_baseline: usize,
    work: &StructureWork,
) -> Option<()> {
    let threads = rayon::current_num_threads();
    let width = main_header.grid.output_size().width as usize;
    let height = main_header.grid.output_size().height as usize;
    let samples = width.checked_mul(height)?;
    let max_workers = threads
        .min(tiles.len())
        .min(samples / MIN_SAMPLES_PER_WORKER);
    if max_workers < 2 || !eligible(main_header, tiles, workspace, samples) {
        return None;
    }
    let mut budget = DecodeAllocationBudget::from_live_bytes(retained_decode_baseline).ok()?;
    let (mut jobs, largest_tile) = plan_jobs(main_header, tiles, (width, height), &mut budget)?;
    let exact_rct_tiles = exact_rct_destination(tiles, &mut budget)?;
    let remaining = DEFAULT_MAX_DECODE_BYTES.checked_sub(budget.live_bytes())?;
    let worker_bytes = EST_BYTES_PER_TILE_SAMPLE
        .saturating_mul(largest_tile)
        .saturating_add(EST_FIXED_WORKER_BYTES)
        .saturating_add(EST_BYTES_PER_POOL_THREAD.saturating_mul(threads));
    // Fewer workers would use inner `Auto`, which can outgrow a worker's share
    // and force a second serial decode.
    if remaining / worker_bytes < max_workers {
        return None;
    }
    let workers = max_workers;
    let worker_baseline = DEFAULT_MAX_DECODE_BYTES - remaining / workers;
    // The caller's owners and the job tables stay live beside the workers.
    let shared_bytes = WorkspaceBytes {
        channels: workspace.retained_channel_bytes().ok()?,
        idwt: workspace.idwt_capacity_bytes().ok()?,
        tier1: workspace.tier1_capacity_bytes().ok()?,
        structure: budget.live_bytes() - retained_decode_baseline,
        coefficients: 0,
    };
    let round_irreversible_output = workspace.round_irreversible_output;
    #[cfg(test)]
    let force_per_sub_band = workspace.force_per_sub_band;
    for plane in &mut workspace.component_planes {
        split_rows(plane.samples_f32.get_mut(..samples)?, width, &mut jobs)?;
    }

    let queue = Mutex::new(jobs.into_iter());
    let failed = AtomicBool::new(false);
    let totals = (0..workers)
        .into_par_iter()
        .with_max_len(1)
        .map(|_| {
            let mut ctx = TileWorkspace {
                #[cfg(test)]
                force_per_sub_band,
                round_irreversible_output,
                ..TileWorkspace::default()
            };
            let mut records = TileRecords::counted_in(work);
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
                        main_header,
                        &mut ctx,
                        &mut records,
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

    workspace.exact_rct_tiles = exact_rct_tiles;
    add_counts(&mut workspace.debug_counters, &totals.counters);
    workspace
        .debug_counters
        .workspace_peak
        .record(shared_bytes.plus(totals.peak));
    workspace.stored_plane_samples = workspace
        .stored_plane_samples
        .saturating_add(totals.stored_plane_samples);
    Some(())
}

/// Whether every tile can store through the fast path of `store`.
fn eligible(
    main_header: &MainHeader<'_>,
    tiles: &[TileToDecode<'_>],
    workspace: &TileWorkspace,
    samples: usize,
) -> bool {
    let components = main_header.components.len();
    workspace.wanted_output.is_none()
        && workspace.last_idwt_level_padding.is_none()
        && workspace.component_planes.len() == components
        && workspace
            .component_planes
            .iter()
            .all(|plane| plane.samples_i64.is_none() && plane.samples_f32.len() >= samples)
        && main_header
            .components
            .iter()
            .all(|info| info.siz.separation_x.get() == 1 && info.siz.separation_y.get() == 1)
        && tiles.iter().all(|tile| {
            tile.components.len() == components && !tile_requires_exact_integer_decode(tile)
        })
}

/// Reserved before the remaining budget is divided among workers. Ordinary
/// header-checked tiles reserve no records.
fn exact_rct_destination(
    tiles: &[TileToDecode<'_>],
    budget: &mut DecodeAllocationBudget,
) -> Option<Mutex<Vec<super::reversible_exact::ExactRctTile>>> {
    let capacity = tiles
        .iter()
        .filter(|tile| {
            tile.multiple_component_transformation && reversible_exact::tile_needs_data_check(tile)
        })
        .count();
    let mut destination = Vec::new();
    budget.reserve_new(&mut destination, capacity).ok()?;
    Some(Mutex::new(destination))
}

fn plan_jobs<'p>(
    main_header: &MainHeader<'_>,
    tiles: &[TileToDecode<'_>],
    (width, height): (usize, usize),
    budget: &mut DecodeAllocationBudget,
) -> Option<(Vec<TileRows<'p>>, usize)> {
    let mut jobs = Vec::new();
    budget.reserve_new(&mut jobs, tiles.len()).ok()?;
    let mut largest_tile = 0_usize;
    for (index, tile) in tiles.iter().enumerate() {
        let rect = plan_rect(main_header, tile, width, height)?;
        let slices = (rect.height() as usize).checked_mul(main_header.components.len())?;
        let mut rows = Vec::new();
        budget.reserve_new(&mut rows, slices).ok()?;
        push_preallocated(&mut jobs, TileRows { index, rect, rows })?;
        let tile_samples = u64::from(tile.area.width()) * u64::from(tile.area.height());
        largest_tile = largest_tile.max(usize::try_from(tile_samples).ok()?);
    }
    Some((jobs, largest_tile))
}

fn plan_rect(
    main_header: &MainHeader<'_>,
    tile: &TileToDecode<'_>,
    width: usize,
    height: usize,
) -> Option<Rect> {
    let mut rects = main_header
        .components
        .iter()
        .map(|info| store_rect(tile, info, main_header));
    let rect = rects.next()??;
    let fits = rect.x.start() < rect.x.end()
        && rect.y.start() < rect.y.end()
        && rect.x.end() as usize <= width
        && rect.y.end() as usize <= height;
    (fits && rects.all(|other| other == Some(rect))).then_some(rect)
}

/// `jobs` must come in raster order, in bands of equal rows with increasing
/// columns, each band below the one before.
fn split_rows<'p>(plane: &'p mut [f32], width: usize, jobs: &mut [TileRows<'p>]) -> Option<()> {
    let mut lines = plane.chunks_exact_mut(width).enumerate();
    let mut start = 0;
    while let Some(first) = jobs.get(start).map(|job| job.rect) {
        let len = jobs[start..]
            .iter()
            .take_while(|job| {
                (job.rect.y.start(), job.rect.y.end()) == (first.y.start(), first.y.end())
            })
            .count();
        let band = &mut jobs[start..start + len];
        for y in first.y.start() as usize..first.y.end() as usize {
            let (_, mut line) = lines.find(|(row, _)| *row == y)?;
            let mut column = 0;
            for job in band.iter_mut() {
                let (x0, x1) = (job.rect.x.start() as usize, job.rect.x.end() as usize);
                let (_, rest) = line.split_at_mut_checked(x0.checked_sub(column)?)?;
                let (segment, rest) = rest.split_at_mut_checked(x1 - x0)?;
                push_preallocated(&mut job.rows, segment)?;
                (line, column) = (rest, x1);
            }
        }
        start += len;
    }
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
    fn of(ctx: &mut TileWorkspace) -> Self {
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
        ctx: &mut TileWorkspace,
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

/// Workers write disjoint tile rows. A failed attempt leaves partial output but
/// contributes no counters. Retry from the first tile in serial order to overwrite
/// those rows and report the earliest error.
fn decode_region_tiles(
    main_header: &MainHeader<'_>,
    tiles: &[TileToDecode<'_>],
    workspace: &mut TileWorkspace,
    retained_decode_baseline: usize,
    work: &StructureWork,
    sink: &mut dyn ComponentRowSink,
) -> Option<()> {
    let threads = rayon::current_num_threads();
    let region = workspace.wanted_output?;
    if threads < 2 || !region_eligible(main_header, tiles, workspace) {
        return None;
    }
    let met = tiles
        .iter()
        .filter(|tile| tile_intersects_output_region(tile.area, &main_header.grid, region));
    let high_throughput = met.clone().all(high_throughput_tile);
    let met = met.count();
    let workers = threads.min(met);
    if workers < 2 || !tiles_side_by_side(region, met, (threads, workers), high_throughput) {
        return None;
    }
    let mut budget = DecodeAllocationBudget::from_live_bytes(retained_decode_baseline).ok()?;
    let (mut jobs, worker_bytes) = plan_region_jobs(main_header, tiles, region, met, &mut budget)?;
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
        channels: workspace.retained_channel_bytes().ok()?,
        idwt: workspace.idwt_capacity_bytes().ok()?,
        tier1: workspace.tier1_capacity_bytes().ok()?,
        structure: budget.live_bytes() - retained_decode_baseline,
        coefficients: 0,
    };
    let out = sink.rgb8_region(region.size.width, region.size.height)?;
    split_lines(out, (region.size.width as usize).checked_mul(3)?, &mut jobs)?;

    let Some(totals) = run_region_workers(
        main_header,
        tiles,
        workspace,
        jobs,
        workers,
        worker_baseline,
        work,
    ) else {
        #[cfg(test)]
        {
            workspace.debug_counters.region_worker_fallbacks += 1;
        }
        return None;
    };
    add_counts(&mut workspace.debug_counters, &totals.counters);
    add_region_counts(&mut workspace.debug_counters, &totals.counters);
    workspace
        .debug_counters
        .workspace_peak
        .record(shared_bytes.plus(totals.peak));
    workspace.streamed_samples = workspace
        .streamed_samples
        .saturating_add(totals.streamed_samples);
    #[cfg(test)]
    {
        workspace.debug_counters.region_tile_workers = workers;
    }
    log_message!(trace:
        "region {}x{} at ({}, {}): {} tiles decoded on {} workers",
        region.size.width,
        region.size.height,
        region.upper_left.x,
        region.upper_left.y,
        met,
        workers
    );
    Some(())
}

/// The first worker to fail stops the others at their next row.
fn run_region_workers(
    main_header: &MainHeader<'_>,
    tiles: &[TileToDecode<'_>],
    workspace: &TileWorkspace,
    jobs: Vec<RegionJob<'_>>,
    workers: usize,
    worker_baseline: usize,
    work: &StructureWork,
) -> Option<Totals> {
    let stop = Arc::new(AtomicBool::new(false));
    let control = workspace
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
            let decoded = region_worker_context(workspace, control.clone()).and_then(|mut ctx| {
                let mut records = TileRecords::counted_in(work);
                while let Some(mut job) = next_job() {
                    let tile = tiles.get(job.index)?;
                    // Each tile decodes on its worker's thread alone: the
                    // pool's bands of several tiles at once wait on each
                    // other's threads.
                    decode_tile(
                        tile,
                        main_header,
                        &mut ctx,
                        &mut records,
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
    /// Index of the tile whose worker overwrites its packed rows and fails.
    /// Read on the thread that starts the workers.
    static FAILING_WORKER_TILE: core::cell::Cell<Option<usize>> =
        const { core::cell::Cell::new(None) };
}

/// A caller's cancellation flag is rejected because the workers' own flag
/// would replace it. Fault injections that count across tiles need the serial
/// loop.
fn region_eligible(
    main_header: &MainHeader<'_>,
    tiles: &[TileToDecode<'_>],
    workspace: &TileWorkspace,
) -> bool {
    #[cfg(test)]
    if workspace.fail_band_after.is_some()
        || workspace.strand_pool_band
        || workspace.tile_route_post_decode.is_some()
        || workspace.reject_band_index
    {
        return false;
    }
    !workspace.operation_control.has_cancellation()
        && workspace.stream_rows
        && workspace.line_region_idwt
        && main_header.components.len() == 3
        && workspace.component_planes.len() == 3
        && workspace
            .component_planes
            .iter()
            .all(|component| component.sample_format.bits == 8)
        && tiles.iter().all(|tile| tile.components.len() == 3)
}

/// Samples per pool thread for classic and HTJ2K, respectively.
const MIN_POOL_SAMPLES_PER_THREAD: (usize, usize) = (8192, 65536);

/// Side-by-side tiles help only when bands leave threads idle and the memory
/// cap admits enough workers.
fn tiles_side_by_side(
    region: WantedOutput,
    met: usize,
    (threads, workers): (usize, usize),
    high_throughput: bool,
) -> bool {
    let samples = (region.size.width as usize).saturating_mul(region.size.height as usize);
    let (classic, ht) = MIN_POOL_SAMPLES_PER_THREAD;
    let per_thread = if high_throughput { ht } else { classic };
    let busy = |threads: usize| per_thread.saturating_mul(threads).saturating_mul(met);
    samples < busy(threads) && samples <= busy(workers)
}

fn high_throughput_tile(tile: &TileToDecode<'_>) -> bool {
    tile.components.iter().all(|component| {
        component
            .coding
            .parameters
            .code_block_style
            .high_throughput()
    })
}

fn region_worker_context(
    workspace: &TileWorkspace,
    operation_control: crate::DecodeOperationControl,
) -> Option<TileWorkspace> {
    let mut channel_data = Vec::new();
    channel_data
        .try_reserve_exact(workspace.component_planes.len())
        .ok()?;
    for component in &workspace.component_planes {
        channel_data.push(DecodedComponentPlane {
            samples_f32: PaddedSamples::empty(),
            samples_i64: None,
            sample_format: SampleFormat {
                bits: component.sample_format.bits,
                signed: component.sample_format.signed,
            },
        });
    }
    Some(TileWorkspace {
        operation_control,
        component_planes: channel_data,
        wanted_output: workspace.wanted_output,
        round_irreversible_output: workspace.round_irreversible_output,
        defer_mct: workspace.defer_mct,
        shared_pool: true,
        line_region_idwt_permitted: workspace.line_region_idwt_permitted,
        line_region_idwt: workspace.line_region_idwt,
        stream_rows: workspace.stream_rows,
        straight_alpha_output: workspace.straight_alpha_output,
        #[cfg(test)]
        force_per_sub_band: workspace.force_per_sub_band,
        #[cfg(test)]
        store_whole_code_blocks: workspace.store_whole_code_blocks,
        #[cfg(test)]
        whole_window_tier1: workspace.whole_window_tier1,
        #[cfg(test)]
        band_parts: workspace.band_parts,
        #[cfg(test)]
        band_work_cutoff: workspace.band_work_cutoff,
        #[cfg(test)]
        planes_budget: workspace.planes_budget,
        ..TileWorkspace::default()
    })
}

struct RegionJob<'l> {
    index: usize,
    lines: TileLines<'l>,
}

/// One job for each tile the region meets, in raster order, with its line
/// table reserved within `budget`, and the bytes a worker plans for the
/// largest tile.
fn plan_region_jobs<'l>(
    main_header: &MainHeader<'_>,
    tiles: &[TileToDecode<'_>],
    region: WantedOutput,
    met: usize,
    budget: &mut DecodeAllocationBudget,
) -> Option<(Vec<RegionJob<'l>>, usize)> {
    let mut jobs = Vec::new();
    budget.reserve_new(&mut jobs, met).ok()?;
    let bounds = Rect::with_size(
        region.upper_left.x,
        region.upper_left.y,
        region.size.width,
        region.size.height,
    );
    let mut largest_tile = 0_usize;
    for (index, tile) in tiles.iter().enumerate() {
        if !tile_intersects_output_region(tile.area, &main_header.grid, region) {
            continue;
        }
        let (rect, tile_samples) = region_rect(main_header, tile, bounds)?;
        let mut lines = Vec::new();
        budget
            .reserve_new(&mut lines, rect.height() as usize)
            .ok()?;
        push_preallocated(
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
    // decoded resolution, while thin slices retain IDWT margins and clipped
    // code-blocks beyond their own output samples. Charge by the whole tile
    // plus fixed worker storage.
    let worker_bytes = EST_BYTES_PER_TILE_SAMPLE
        .saturating_mul(largest_tile)
        .saturating_add(EST_FIXED_WORKER_BYTES);
    Some((jobs, worker_bytes))
}

/// Returns the tile's rows and columns relative to `bounds` and the whole
/// tile's samples at the decoded resolution. The rectangle is empty when the
/// tile meets the region only in the reference grid. `None` when the
/// components disagree.
fn region_rect(
    main_header: &MainHeader<'_>,
    tile: &TileToDecode<'_>,
    bounds: Rect,
) -> Option<(Rect, usize)> {
    let mut rects = main_header
        .components
        .iter()
        .map(|info| store_rect(tile, info, main_header));
    let rect = rects.next()??;
    if !rects.all(|other| other == Some(rect)) {
        return None;
    }
    let tile_samples = (rect.width() as usize).checked_mul(rect.height() as usize)?;
    if !rect.intersects(bounds) {
        return Some((Rect::default(), tile_samples));
    }
    let own = rect.intersect(bounds);
    let own = Rect::spanning(
        own.x.start() - bounds.x.start()..own.x.end() - bounds.x.start(),
        own.y.start() - bounds.y.start()..own.y.end() - bounds.y.start(),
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
                !filled(job)
                    || (job.lines.rect.y.start(), job.lines.rect.y.end())
                        == (first.y.start(), first.y.end())
            })
            .count();
        let band = &mut jobs[start..start + len];
        for y in first.y.start() as usize..first.y.end() as usize {
            let (_, mut line) = rows.find(|(row, _)| *row == y)?;
            let mut column = 0;
            for job in band.iter_mut().filter(|job| filled(job)) {
                let x0 = (job.lines.rect.x.start() as usize).checked_mul(3)?;
                let x1 = (job.lines.rect.x.end() as usize).checked_mul(3)?;
                let (_, rest) = line.split_at_mut_checked(x0.checked_sub(column)?)?;
                let (segment, rest) = rest.split_at_mut_checked(x1 - x0)?;
                push_preallocated(&mut job.lines.lines, segment)?;
                (line, column) = (rest, x1);
            }
        }
        start += len;
    }
    Some(())
}
use crate::j2c::allocation::push_preallocated;
