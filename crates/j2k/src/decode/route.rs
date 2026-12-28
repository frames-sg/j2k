// SPDX-License-Identifier: MIT OR Apache-2.0

//! Full-image decoding normally packs full-size component planes. Streaming a
//! whole-image region avoids those planes. If streaming exceeds its budget,
//! retry only when the planes fit (see `Image::full_decode_planes_floor`).

use j2k_core::{Downscale, PixelFormat, Rect};
use j2k_native::CpuDecodeParallelism;

use super::output::u16_rows_pack_floor;
use crate::backend::Image;

pub(crate) mod tiles;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum FullImageRoute {
    Planes,
    StreamedRegion,
    StreamedTiles { tiles: Vec<Rect>, workers: usize },
}

impl FullImageRoute {
    pub(crate) fn streams(&self) -> bool {
        !matches!(self, Self::Planes)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlanesBudget {
    Default,
    /// Tests bypass routing preferences to isolate the memory threshold.
    Fixed(usize),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct RouteRequest {
    pub(crate) fmt: PixelFormat,
    pub(crate) budget: PlanesBudget,
    pub(crate) parallelism: CpuDecodeParallelism,
    pub(crate) components: u16,
    pub(crate) coded_bytes: usize,
    pub(crate) scale: Downscale,
}

/// Planning errors stay on the planes route so the decoder reports the original
/// error.
pub(crate) fn full_image_route(image: &Image<'_>, request: RouteRequest) -> FullImageRoute {
    full_image_route_beside(
        image,
        request,
        0,
        &j2k_native::DecodeOperationControl::default(),
    )
}

pub(crate) fn full_image_route_beside(
    image: &Image<'_>,
    request: RouteRequest,
    retained_capacity: usize,
    control: &j2k_native::DecodeOperationControl,
) -> FullImageRoute {
    let Some(policy) = PlanesPolicy::for_request(image, request) else {
        return FullImageRoute::Planes;
    };
    let floor = image.full_decode_planes_floor_with_operation_control(
        policy.limit(),
        retained_capacity,
        request.parallelism,
        control,
    );
    policy.route(image, request, floor)
}

/// Immediate execution can reuse tile headers read during planning.
pub(crate) fn full_image_execution_route(
    image: &mut j2k_native::TileOperation<'_, '_>,
    request: RouteRequest,
    retained_capacity: usize,
    control: &j2k_native::DecodeOperationControl,
) -> FullImageRoute {
    let Some(policy) = PlanesPolicy::for_request(image, request) else {
        return FullImageRoute::Planes;
    };
    let floor = image.plan_full_decode(
        policy.limit(),
        retained_capacity,
        request.parallelism,
        control,
    );
    policy.route(image, request, floor)
}

struct PlanesPolicy {
    pack: usize,
    budget: usize,
    prefer_rows: bool,
}

impl PlanesPolicy {
    fn for_request(image: &Image<'_>, request: RouteRequest) -> Option<Self> {
        Some(Self {
            pack: pack_floor(image, request.fmt)?,
            budget: match request.budget {
                PlanesBudget::Default => j2k_native::DEFAULT_MAX_DECODE_BYTES,
                PlanesBudget::Fixed(bytes) => bytes,
            },
            prefer_rows: request.budget == PlanesBudget::Default
                && streams_by_default(image, request),
        })
    }

    // A zero limit skips the main-header shortcut when the row route is preferred.
    fn limit(&self) -> usize {
        if self.prefer_rows {
            0
        } else {
            self.budget
        }
    }

    fn route(
        self,
        image: &Image<'_>,
        request: RouteRequest,
        floor: j2k_native::Result<Option<usize>>,
    ) -> FullImageRoute {
        if matches!(floor, Ok(Some(bytes)) if self.prefer_rows || bytes.max(self.pack) > self.budget)
        {
            streamed_route(image, request)
        } else {
            FullImageRoute::Planes
        }
    }
}

pub(crate) fn output_streams_rows(image: &Image<'_>, fmt: PixelFormat) -> bool {
    pack_floor(image, fmt).is_some()
}

/// Eight-bit packing needs no extra storage. `None` means streamed rows cannot
/// produce this format.
fn pack_floor(image: &Image<'_>, fmt: PixelFormat) -> Option<usize> {
    match fmt {
        PixelFormat::Rgb8 | PixelFormat::Rgba8 | PixelFormat::Gray8 => Some(0),
        PixelFormat::Rgb16 | PixelFormat::Rgba16 | PixelFormat::Gray16 => {
            u16_rows_pack_floor(image, fmt)
        }
        _ => None,
    }
}

/// Row buffers scale with width, planes with area. A very wide image only one
/// or two rows tall can fit the planes budget yet exhaust the streaming budget.
pub(super) fn planes_fit(
    image: &Image<'_>,
    request: RouteRequest,
    context: &j2k_native::DecoderContext<'_>,
) -> bool {
    let budget = j2k_native::DEFAULT_MAX_DECODE_BYTES;
    request.budget == PlanesBudget::Default
        && pack_floor(image, request.fmt).is_some_and(|pack_floor| {
            !matches!(
                image.full_decode_planes_floor_with_operation_control(
                    budget, context.retained_allocation_bytes().unwrap_or(usize::MAX), request.parallelism, context.operation_control(),
                ),
                Ok(Some(floor)) if floor.max(pack_floor) > budget
            )
        })
}

/// Match the native decoder's per-component synthesis cutoff.
const CLASSIC_SYNTHESIS_THREADS: usize = 12;
const SIXTEEN_BIT_HTJ2K_GRAY_STREAMS_ON_POOLS: bool = cfg!(target_arch = "x86_64");

const MIN_STREAMED_SAMPLES: u64 = 1 << 18;
const MAX_STREAMED_SAMPLES_ON_A_LARGE_POOL: u64 = 1 << 19;
const MIN_STREAMED_TILE_SAMPLES: u64 = 1 << 20;
/// HTJ2K uses the larger general cutoff to amortize row reconstruction.
const MIN_STREAMED_TILE_SAMPLES_ON_ONE_THREAD: u64 = 1 << 16;

const MIN_REDUCED_STREAMED_SAMPLES: u64 = 1 << 19;
const MIN_SMALL_REDUCED_STREAMED_SAMPLES: u64 = 1 << 16;
const MIN_SMALL_REDUCED_STREAMED_SAMPLES_ON_ONE_THREAD: u64 = 1 << 17;

const MIN_STREAMED_GRAY_SAMPLES: u64 = 2896 * 2896;
const MIN_STREAMED_GRAY_SAMPLES_ON_ONE_THREAD: u64 = 1 << 20;
const MIN_STREAMED_GRAY_SAMPLES_ON_A_LARGE_POOL: u64 = 5792 * 5792;

/// At low bitrates Tier-1 does little work, so fusing the last transform with
/// packing matters more.
const MIN_STREAMED_CODED_BITS_PER_PIXEL: u64 = 4;
const MIN_STREAMED_LOW_RATE_SAMPLES: u64 = 1 << 23;

/// At very low bitrates, synthesis readers can run out of ready bands and have
/// to decode them directly.
const MIN_LOW_RATE_BITS_PER_PIXEL_ON_A_LARGE_POOL: (u64, u64) = (4, 5);

/// Above this pool size, low-rate Tier-1 can outrun one synthesis reader.
const MAX_LOW_RATE_SHARED_READER_THREADS: usize = 6;

fn streams_by_default(image: &Image<'_>, request: RouteRequest) -> bool {
    let threads = pool_threads(request.parallelism);
    let htj2k = image.uses_high_throughput_block_coding();
    let tiled = image.tile_count() > 1;
    let mut samples = u64::from(image.width()) * u64::from(image.height());
    if threads == 1
        && matches!(request.components, 1 | 3)
        && matches!(
            request.fmt,
            PixelFormat::Rgb16 | PixelFormat::Rgba16 | PixelFormat::Gray16
        )
        && sixteen_bit_streams_on_one_thread(image, samples)
    {
        return true;
    }
    if request.components == 1 {
        let reduced = request.scale != Downscale::None;
        if htj2k {
            return SIXTEEN_BIT_HTJ2K_GRAY_STREAMS_ON_POOLS
                && request.fmt == PixelFormat::Gray16
                && !reduced
                && !tiled
                && samples >= MIN_STREAMED_SAMPLES;
        }
        if tiled && !reduced && threads == 1 {
            return average_tile_samples(image, samples)
                .is_some_and(|tile| tile >= MIN_STREAMED_TILE_SAMPLES_ON_ONE_THREAD);
        }
        return gray_streams(samples, reduced, tiled, threads);
    }
    if request.components != 3 {
        return false;
    }
    if request.scale != Downscale::None {
        return (!tiled || threads == 1) && reduced_streams(samples, request.scale, htj2k, threads);
    }
    let mut coded_bytes = request.coded_bytes;
    if tiled {
        let Ok(rects) = image.output_tile_rects() else {
            return false;
        };
        if tile_workers(&rects, threads).is_some() {
            return true;
        }
        let tile_count = rects.len().max(1);
        samples /= u64::try_from(tile_count).unwrap_or(u64::MAX);
        coded_bytes /= tile_count;
        if threads == 1 {
            return samples
                >= if htj2k {
                    MIN_STREAMED_SAMPLES
                } else {
                    MIN_STREAMED_TILE_SAMPLES_ON_ONE_THREAD
                };
        }
        if samples < MIN_STREAMED_TILE_SAMPLES {
            return false;
        }
    }
    !htj2k && full_resolution_streams(samples, coded_bytes, threads)
}

/// Streaming avoids a separate 16-bit packing pass.
fn sixteen_bit_streams_on_one_thread(image: &Image<'_>, samples: u64) -> bool {
    samples >= MIN_STREAMED_SAMPLES
        && (image.tile_count() <= 1
            || average_tile_samples(image, samples)
                .is_some_and(|tile| tile >= MIN_STREAMED_TILE_SAMPLES_ON_ONE_THREAD))
}

fn average_tile_samples(image: &Image<'_>, samples: u64) -> Option<u64> {
    let tiles = image.output_tile_rects().ok()?.len().max(1);
    Some(samples / u64::try_from(tiles).unwrap_or(u64::MAX))
}

fn gray_streams(samples: u64, reduced: bool, tiled: bool, threads: usize) -> bool {
    if threads == 1 {
        return if reduced {
            samples >= MIN_SMALL_REDUCED_STREAMED_SAMPLES_ON_ONE_THREAD
        } else {
            !tiled && samples >= MIN_STREAMED_GRAY_SAMPLES_ON_ONE_THREAD
        };
    }
    !reduced
        && !tiled
        && samples >= MIN_STREAMED_GRAY_SAMPLES
        && (threads < CLASSIC_SYNTHESIS_THREADS
            || samples >= MIN_STREAMED_GRAY_SAMPLES_ON_A_LARGE_POOL)
}

fn reduced_streams(samples: u64, scale: Downscale, htj2k: bool, threads: usize) -> bool {
    if samples >= MIN_REDUCED_STREAMED_SAMPLES {
        !htj2k || threads >= 2 || (threads == 1 && scale.denominator() >= 4)
    } else if threads == 1 {
        !htj2k && samples >= MIN_SMALL_REDUCED_STREAMED_SAMPLES_ON_ONE_THREAD
    } else {
        !htj2k
            && samples >= MIN_SMALL_REDUCED_STREAMED_SAMPLES
            && (2..CLASSIC_SYNTHESIS_THREADS).contains(&threads)
    }
}

fn full_resolution_streams(samples: u64, coded_bytes: usize, threads: usize) -> bool {
    let coded_bits = u64::try_from(coded_bytes)
        .unwrap_or(u64::MAX)
        .saturating_mul(8);
    if coded_bits < samples.saturating_mul(MIN_STREAMED_CODED_BITS_PER_PIXEL) {
        let (min_bits, per_pixels) = MIN_LOW_RATE_BITS_PER_PIXEL_ON_A_LARGE_POOL;
        return samples >= MIN_STREAMED_LOW_RATE_SAMPLES
            && match threads {
                1..=MAX_LOW_RATE_SHARED_READER_THREADS => true,
                CLASSIC_SYNTHESIS_THREADS.. => {
                    coded_bits.saturating_mul(per_pixels) >= samples.saturating_mul(min_bits)
                }
                _ => false,
            };
    }
    samples >= MIN_STREAMED_SAMPLES
        && match threads {
            0 => samples >= MIN_STREAMED_TILE_SAMPLES,
            1..CLASSIC_SYNTHESIS_THREADS => true,
            _ => samples < MAX_STREAMED_SAMPLES_ON_A_LARGE_POOL,
        }
}

fn pool_threads(parallelism: CpuDecodeParallelism) -> usize {
    match parallelism {
        CpuDecodeParallelism::Auto => j2k_native::cpu_decode_pool_threads(),
        CpuDecodeParallelism::Serial => 1,
    }
}

/// Each tile's region decode reparses every tile-part header, making total
/// setup quadratic in tile count.
const MAX_TILES_AT_ONCE: usize = 1024;

const MIN_SAMPLES_PER_TILE: usize = 256 * 256;

/// Account for idle workers in the final round.
fn tile_workers(rects: &[(u32, u32, u32, u32)], threads: usize) -> Option<usize> {
    let tiles = rects.len();
    let samples: usize = rects
        .iter()
        .map(|&(_, _, w, h)| w as usize * h as usize)
        .sum();
    let workers = threads.checked_add(1)?;
    let rounds = tiles.div_ceil(workers);
    (threads >= 2
        && (workers..=MAX_TILES_AT_ONCE).contains(&tiles)
        && samples >= tiles.saturating_mul(MIN_SAMPLES_PER_TILE)
        && tiles.saturating_mul(5) >= rounds.saturating_mul(workers).saturating_mul(4))
    .then_some(workers)
}

/// Per-worker scratch estimate excludes the tile's output rows.
const EST_STREAMED_BYTES_PER_TILE_SAMPLE: usize = 16;

fn streamed_route(image: &Image<'_>, request: RouteRequest) -> FullImageRoute {
    let Ok(rects) = image.output_tile_rects() else {
        return FullImageRoute::StreamedRegion;
    };
    let Some(workers) = tile_workers(&rects, pool_threads(request.parallelism)) else {
        return FullImageRoute::StreamedRegion;
    };
    let largest = rects
        .iter()
        .map(|&(_, _, w, h)| w as usize * h as usize)
        .max()
        .unwrap_or(0);
    let per_worker = largest
        .saturating_mul(EST_STREAMED_BYTES_PER_TILE_SAMPLE + request.fmt.bytes_per_pixel())
        .max(1);
    let workers = workers.min(j2k_native::DEFAULT_MAX_DECODE_BYTES / per_worker);
    if workers < 2 {
        return FullImageRoute::StreamedRegion;
    }
    FullImageRoute::StreamedTiles {
        tiles: rects
            .into_iter()
            .map(|(x, y, w, h)| Rect { x, y, w, h })
            .collect(),
        workers,
    }
}

#[cfg(test)]
mod tests;
