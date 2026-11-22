// SPDX-License-Identifier: MIT OR Apache-2.0

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use j2k::{
    decode_tiles_into, release_tile_batch_workspaces, CpuDecodeParallelism, J2kDecoder,
    J2kScratchPool, PixelFormat, TileBatchOptions, TileDecodeJob,
};
use j2k_compare::common::ProcessUsage;
use j2k_compare::{
    grok, openhtj2k, openjpeg, openjph, parse_positive_usize, sample_stats, usize_to_f64,
    ExternalDecodeRequest,
};
use j2k_core::{tile_batch_worker_count, Rect};

#[path = "jp2k_batch_compare/viewport.rs"]
mod viewport;
use viewport::ViewportSpec;

const DEFAULT_BATCH_SIZES: &[usize] = &[1, 16, 512, 1024];
const DEFAULT_REPEATS: usize = 3;

#[derive(Clone)]
struct TileInput {
    path: PathBuf,
    /// Shared, so the requests of a viewport run all read one input buffer.
    bytes: Arc<[u8]>,
    dimensions: (u32, u32),
    format: PixelFormat,
    /// Source region to decode; `None` decodes the whole image.
    roi: Option<Rect>,
    /// Power-of-two resolution reduction applied to the region.
    reduce: u8,
}

struct Measurement {
    decoder: &'static str,
    batch_size: usize,
    repeats: usize,
    sample_ms: Vec<f64>,
    median_ms: f64,
    mean_ms: f64,
    tiles_per_second_median: f64,
    decoded_bytes_per_repeat: usize,
    /// Process CPU time and page faults over every timed sample, or `None`
    /// where the host cannot report them.
    usage: Option<ProcessUsage>,
}

struct RunOptions {
    tile_dir: PathBuf,
    batch_sizes: Vec<usize>,
    repeats: usize,
    workers: Option<NonZeroUsize>,
    measured_decoder: Option<String>,
    /// Viewer-style region requests over the run's single input.
    viewport: Option<ViewportSpec>,
    /// Free j2k's retained batch workspaces before every timed j2k sample, so
    /// j2k allocates its scratch inside each sample as the other decoders do.
    j2k_cold: bool,
    /// External decoders left out entirely, for example `OpenJPH` on Part 1
    /// codestreams it cannot decode.
    excluded: Vec<ExternalDecoder>,
    /// A failure is a result: j2k failing ends the cell with its status, and
    /// an external decoder that errors or returns different pixels is
    /// reported as failed and left out of the timing.
    keep_going: bool,
    /// The largest byte difference from j2k's output an external decoder may
    /// show.
    max_abs_diff: u8,
    /// How batches are spread over workers for the decoders this tool
    /// schedules itself (the external decoders and j2k viewport requests).
    schedule: Schedule,
    /// Where each timed sample's output buffers come from.
    outputs: OutputBuffers,
}

/// Where the timed samples' output buffers come from, the same for every
/// decoder: one zeroed buffer per image, allocated on the calling thread.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OutputBuffers {
    /// Allocated and freed inside every timed sample, as a caller that
    /// allocates a batch's outputs for each call does.
    Fresh,
    /// Allocated once per decoder before its warm-up and decoded into by
    /// every sample, as a caller that keeps its output buffers does.
    Reused,
}

impl OutputBuffers {
    fn parse(value: &str) -> Result<Self, String> {
        match value.trim() {
            "fresh" => Ok(Self::Fresh),
            "reused" => Ok(Self::Reused),
            other => Err(format!(
                "J2K_BATCH_COMPARE_OUTPUTS must be fresh or reused, not {other:?}"
            )),
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Fresh => "fresh-zeroed-per-sample",
            Self::Reused => "reused-across-samples",
        }
    }
}

/// How this tool spreads a batch over its workers for the decoders it
/// schedules itself. j2k's batch API claims jobs dynamically on threads it
/// keeps, so `Dynamic` gives the others the same scheduling.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Schedule {
    /// Contiguous chunks of `ceil(jobs / workers)`, one per scoped thread
    /// spawned for the batch.
    Static,
    /// Workers on the global Rayon pool (sized to the thread budget) claim
    /// the next run of jobs as they finish earlier ones, as j2k's do.
    Dynamic,
}

impl Schedule {
    fn parse(value: &str) -> Result<Self, String> {
        match value.trim() {
            "static" => Ok(Self::Static),
            "dynamic" => Ok(Self::Dynamic),
            other => Err(format!(
                "J2K_BATCH_COMPARE_SCHEDULE must be static or dynamic, not {other:?}"
            )),
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Static => "static",
            Self::Dynamic => "dynamic",
        }
    }
}

/// What the startup parity check found for one external decoder.
#[derive(Clone, Debug, Eq, PartialEq)]
enum Parity {
    Excluded,
    Unavailable,
    /// The maximum absolute byte difference from j2k's output.
    Matched(u8),
    Failed(String),
}

impl std::fmt::Display for Parity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Excluded => f.write_str("excluded"),
            Self::Unavailable => f.write_str("unavailable"),
            Self::Matched(difference) => write!(f, "{difference}"),
            Self::Failed(err) => write!(f, "failed: {err}"),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ExternalDecoder {
    OpenJpeg,
    Grok,
    OpenHtj2k,
    OpenJph,
}

impl ExternalDecoder {
    const ALL: [Self; 4] = [Self::OpenJpeg, Self::Grok, Self::OpenHtj2k, Self::OpenJph];

    const fn label(self) -> &'static str {
        match self {
            Self::OpenJpeg => "openjpeg",
            Self::Grok => "grok",
            Self::OpenHtj2k => "openhtj2k",
            Self::OpenJph => "openjph",
        }
    }

    const fn display_name(self) -> &'static str {
        match self {
            Self::OpenJpeg => "OpenJPEG",
            Self::Grok => "Grok",
            Self::OpenHtj2k => "OpenHTJ2K",
            Self::OpenJph => "OpenJPH",
        }
    }

    fn is_available(self) -> bool {
        match self {
            Self::OpenJpeg => openjpeg::is_available(),
            Self::Grok => grok::is_available(),
            Self::OpenHtj2k => openhtj2k::is_available(),
            Self::OpenJph => openjph::is_available(),
        }
    }

    /// Whether the library can spread one image over several threads.
    /// `OpenJPH` decodes each image on the calling thread only.
    const fn supports_intra_image_threads(self) -> bool {
        !matches!(self, Self::OpenJph)
    }

    fn from_label(label: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|decoder| decoder.label() == label)
    }
}

/// Threads each decoder may use inside one image, given the batch length and
/// the run's thread budget. This mirrors j2k's own batch policy for an
/// explicit worker count: a lone image gets the whole budget, and images of a
/// longer batch decode serially, one per worker.
fn intra_image_threads(batch_len: usize, thread_budget: usize) -> u32 {
    if batch_len <= 1 {
        u32::try_from(thread_budget.max(1)).unwrap_or(u32::MAX)
    } else {
        1
    }
}

/// The comparators the harness schedules use the global Rayon pool, and
/// j2k's batch threads follow `RAYON_NUM_THREADS` (a one-image j2k batch
/// decodes in parallel on them); both would otherwise size themselves to
/// every core whatever the requested budget. Size both to the budget before
/// any decode, while the harness is still single-threaded, so every decoder
/// gets the same number of threads. A `RAYON_NUM_THREADS` that disagrees is
/// rejected rather than overridden.
fn size_rayon_pool(thread_budget: usize) -> Result<(), String> {
    let rayon_env = std::env::var("RAYON_NUM_THREADS").ok();
    check_rayon_env(thread_budget, rayon_env.as_deref())?;
    if rayon_env.is_none() {
        std::env::set_var("RAYON_NUM_THREADS", thread_budget.to_string());
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(thread_budget)
        .build_global()
        .map_err(|err| format!("cannot size the Rayon pool to {thread_budget} threads: {err}"))
}

/// An unset `RAYON_NUM_THREADS`, or one equal to the thread budget.
fn check_rayon_env(thread_budget: usize, rayon_env: Option<&str>) -> Result<(), String> {
    let Some(rayon) = rayon_env else {
        return Ok(());
    };
    let rayon = rayon
        .trim()
        .parse::<usize>()
        .map_err(|err| format!("invalid RAYON_NUM_THREADS: {err}"))?;
    if rayon == thread_budget {
        Ok(())
    } else {
        Err(format!(
            "RAYON_NUM_THREADS={rayon} differs from the thread budget {thread_budget}; unset it or set them equal"
        ))
    }
}

fn parse_excluded(value: &str) -> Result<Vec<ExternalDecoder>, String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|label| !label.is_empty())
        .map(|label| {
            ExternalDecoder::from_label(label)
                .ok_or_else(|| format!("unknown decoder {label:?} in J2K_BATCH_COMPARE_EXCLUDE"))
        })
        .collect()
}

fn main() {
    if let Err(err) = run() {
        eprintln!("{err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let options = parse_run_options()?;
    let pool_threads = options.workers.map_or_else(
        || std::thread::available_parallelism().map_or(1, NonZeroUsize::get),
        NonZeroUsize::get,
    );
    size_rayon_pool(pool_threads)?;
    if grok::is_available() {
        grok::initialize_with_threads(
            u32::try_from(pool_threads)
                .ok()
                .and_then(std::num::NonZeroU32::new)
                .ok_or("Grok pool thread count exceeds u32")?,
        )?;
    }
    let max_batch_size = options
        .batch_sizes
        .iter()
        .copied()
        .max()
        .ok_or_else(|| "no batch sizes requested".to_string())?;
    let load_limit = if options.viewport.is_some() {
        1
    } else {
        max_batch_size
    };
    let (tiles, skipped) = load_tiles(&options.tile_dir, load_limit)?;
    let tiles = match options.viewport {
        Some(spec) => {
            let [image] = tiles.as_slice() else {
                return Err("J2K_BATCH_COMPARE_VIEWPORT needs exactly one input".to_string());
            };
            spec.requests(image.dimensions)
                .into_iter()
                .map(|roi| TileInput {
                    roi: Some(roi),
                    reduce: spec.reduce,
                    ..image.clone()
                })
                .collect()
        }
        None => tiles,
    };
    if tiles.len() < max_batch_size {
        return Err(format!(
            "only loaded {} supported tiles from {}; need {max_batch_size}; skipped {skipped}",
            tiles.len(),
            options.tile_dir.display()
        ));
    }
    let format = tiles[0].format;
    if !tiles.iter().all(|tile| tile.format == format) {
        return Err("selected tiles do not share one output pixel format".to_string());
    }
    let native = match decode_j2k_outputs(&tiles, format, NonZeroUsize::new(1), options.schedule) {
        Ok(native) => native,
        Err(err) if options.keep_going => {
            println!("j2k_status\tfailed: {err}");
            return Ok(());
        }
        Err(err) => return Err(err),
    };
    println!("j2k_status\tok");
    let parity = reference_parity(&tiles, &native, &options)?;
    let mut options = options;
    for (decoder, status) in &parity {
        if matches!(status, Parity::Failed(_)) {
            options.excluded.push(*decoder);
        }
    }
    emit_configuration(&options, &tiles, skipped, format, &parity, pool_threads);
    emit_all_measurements(&options, &tiles)
}

fn parse_run_options() -> Result<RunOptions, String> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.is_empty() {
        return Err("usage: jp2k_batch_compare <raw-tile-dir> [batch-size ...]".to_string());
    }

    let tile_dir = PathBuf::from(&args[0]);
    if !tile_dir.is_dir() {
        return Err(format!(
            "raw tile path is not a directory: {}",
            tile_dir.display()
        ));
    }
    let batch_sizes = if args.len() > 1 {
        args[1..]
            .iter()
            .map(|value| parse_positive_usize(value, "batch size"))
            .collect::<Result<Vec<_>, _>>()?
    } else {
        DEFAULT_BATCH_SIZES.to_vec()
    };
    let repeats = std::env::var("J2K_BATCH_COMPARE_REPEATS")
        .ok()
        .map(|value| parse_positive_usize(&value, "J2K_BATCH_COMPARE_REPEATS"))
        .transpose()?
        .unwrap_or(DEFAULT_REPEATS);
    let workers = std::env::var("J2K_BATCH_COMPARE_THREADS")
        .ok()
        .map(|value| parse_positive_usize(&value, "J2K_BATCH_COMPARE_THREADS"))
        .transpose()?
        .map(|value| NonZeroUsize::new(value).expect("positive value was validated"));
    let excluded = std::env::var("J2K_BATCH_COMPARE_EXCLUDE")
        .ok()
        .map(|value| parse_excluded(&value))
        .transpose()?
        .unwrap_or_default();
    let viewport = std::env::var("J2K_BATCH_COMPARE_VIEWPORT")
        .ok()
        .map(|value| ViewportSpec::parse(&value))
        .transpose()?;
    let mut excluded = excluded;
    if viewport.is_some() && !excluded.contains(&ExternalDecoder::OpenJph) {
        // OpenJPH has no region decode; decoding the whole image and cropping
        // would not be the same task, so viewport runs leave it out.
        excluded.push(ExternalDecoder::OpenJph);
    }
    let max_abs_diff = std::env::var("J2K_BATCH_COMPARE_MAX_ABS_DIFF")
        .ok()
        .map(|value| {
            value.parse::<u8>().map_err(|error| {
                format!("invalid J2K_BATCH_COMPARE_MAX_ABS_DIFF {value:?}: {error}")
            })
        })
        .transpose()?
        .unwrap_or(1);
    let schedule = std::env::var("J2K_BATCH_COMPARE_SCHEDULE")
        .ok()
        .map(|value| Schedule::parse(&value))
        .transpose()?
        .unwrap_or(Schedule::Dynamic);
    let measured_decoder = std::env::var("J2K_BATCH_COMPARE_DECODER").ok();
    if let Some(label) = measured_decoder.as_deref() {
        if label != "j2k" {
            let decoder = ExternalDecoder::from_label(label)
                .ok_or_else(|| format!("unknown J2K_BATCH_COMPARE_DECODER {label:?}"))?;
            if !decoder.is_available() {
                return Err(format!("requested decoder {label:?} is unavailable"));
            }
            if excluded.contains(&decoder) {
                return Err(format!("requested decoder {label:?} is also excluded"));
            }
        }
    }

    Ok(RunOptions {
        tile_dir,
        batch_sizes,
        repeats,
        workers,
        measured_decoder,
        excluded,
        j2k_cold: std::env::var_os("J2K_BATCH_COMPARE_J2K_COLD").is_some(),
        viewport,
        keep_going: std::env::var_os("J2K_BATCH_COMPARE_KEEP_GOING").is_some(),
        max_abs_diff,
        schedule,
        outputs: std::env::var("J2K_BATCH_COMPARE_OUTPUTS")
            .ok()
            .map(|value| OutputBuffers::parse(&value))
            .transpose()?
            .unwrap_or(OutputBuffers::Fresh),
    })
}

/// Each external decoder's maximum byte difference from j2k's `native`
/// outputs of `tiles`, or why it was left out.
fn reference_parity(
    tiles: &[TileInput],
    native: &[Vec<u8>],
    options: &RunOptions,
) -> Result<Vec<(ExternalDecoder, Parity)>, String> {
    ExternalDecoder::ALL
        .into_iter()
        .map(|decoder| {
            if options.excluded.contains(&decoder) {
                return Ok((decoder, Parity::Excluded));
            }
            match reference_parity_result(tiles, native, decoder, options.max_abs_diff) {
                Ok(parity) => Ok((decoder, parity)),
                Err(err) if options.keep_going => Ok((decoder, Parity::Failed(err))),
                Err(err) => Err(err),
            }
        })
        .collect()
}

fn emit_configuration(
    options: &RunOptions,
    tiles: &[TileInput],
    skipped: usize,
    format: PixelFormat,
    parity: &[(ExternalDecoder, Parity)],
    pool_threads: usize,
) {
    println!(
        "tile_dir\t{}\nloaded_tiles\t{}\nskipped_unsupported\t{}\nformat\t{:?}\nworkers\t{}",
        options.tile_dir.display(),
        tiles.len(),
        skipped,
        format,
        options
            .workers
            .map_or_else(|| "auto".to_string(), |value| value.get().to_string()),
    );
    for (decoder, difference) in parity {
        let name = decoder.label();
        let (version, library) = match decoder {
            ExternalDecoder::OpenJpeg => (openjpeg::version(), openjpeg::library_path()),
            ExternalDecoder::Grok => (grok::version().to_owned(), grok::library_path()),
            ExternalDecoder::OpenHtj2k => {
                (openhtj2k::version().to_owned(), openhtj2k::library_path())
            }
            ExternalDecoder::OpenJph => (openjph::version().to_owned(), openjph::library_path()),
        };
        println!(
            "{name}_available\t{}\n{name}_version\t{version}\n{name}_library\t{library}\n{name}_max_abs_diff\t{difference}",
            decoder.is_available()
        );
    }
    let excluded = options
        .excluded
        .iter()
        .map(|decoder| decoder.label().to_string())
        .collect::<Vec<_>>();
    println!(
        "excluded_decoders\t{}",
        j2k_compare::common::join_string_labels(&excluded)
    );
    println!(
        "thread_budget\t{pool_threads}\nrayon_num_threads\t{}",
        rayon::current_num_threads()
    );
    if let Some(spec) = options.viewport {
        println!(
            "viewport\treduce={} count={} output_size={} seed={}\nopenjph_region_support\tnone-excluded-from-viewport-runs",
            spec.reduce, spec.count, spec.size, spec.seed
        );
        for (index, tile) in tiles.iter().enumerate() {
            if let Some(roi) = tile.roi {
                println!(
                    "viewport_request_{index}\tx={} y={} w={} h={}",
                    roi.x, roi.y, roi.w, roi.h
                );
            }
        }
    }
    println!("intra_image_threads_policy\tbudget-for-a-one-image-batch-else-1-per-worker");
    println!("external_schedule\t{}", options.schedule.label());
    for decoder in ExternalDecoder::ALL {
        println!(
            "{}_intra_image_threads_supported\t{}",
            decoder.label(),
            decoder.supports_intra_image_threads()
        );
    }
    if grok::is_available() {
        println!("grok_pool_threads\t{pool_threads}\ngrok_decode_threads\tintra_image_threads");
    }
    println!(
        "timing_boundary\t{}",
        match options.outputs {
            OutputBuffers::Fresh => "in-process-parse-decode-pack-allocate-free-no-file-io",
            OutputBuffers::Reused => "in-process-parse-decode-pack-no-output-allocation-no-file-io",
        }
    );
    println!("output_buffers\t{}", options.outputs.label());
    println!("sample_order\trotating-decoder-order");
    println!(
        "measured_decoder\t{}",
        options.measured_decoder.as_deref().unwrap_or("all")
    );
    println!("warmup_batches_per_decoder\t1");
    println!(
        "j2k_workspace_policy\t{}",
        if options.j2k_cold {
            "released-before-each-timed-sample"
        } else {
            "retained-between-calls"
        }
    );
    println!(
        "decoder\tbatch_size\trepeats\tmedian_ms\tmean_ms\ttiles_per_second_median\tdecoded_bytes_per_repeat\tsamples_ms\tuser_ms_per_tile\tsys_ms_per_tile\tminor_faults_per_tile\tmajor_faults_per_tile"
    );
}

fn emit_all_measurements(options: &RunOptions, tiles: &[TileInput]) -> Result<(), String> {
    for &batch_size in &options.batch_sizes {
        let inputs = &tiles[..batch_size];
        let decoders = std::iter::once(None)
            .chain(
                ExternalDecoder::ALL
                    .into_iter()
                    .filter(|d| d.is_available() && !options.excluded.contains(d))
                    .map(Some),
            )
            .filter(|decoder| {
                options
                    .measured_decoder
                    .as_deref()
                    .is_none_or(|label| decoder.map_or("j2k", ExternalDecoder::label) == label)
            })
            .collect::<Vec<_>>();
        let mut samples = vec![Vec::with_capacity(options.repeats); decoders.len()];
        let mut usage = vec![Some(ProcessUsage::default()); decoders.len()];
        let mut decoded_bytes = vec![0; decoders.len()];
        // Each decoder's own buffers, so no decoder finds another's pages
        // already faulted in.
        let mut reused = decoders
            .iter()
            .map(|_| match options.outputs {
                OutputBuffers::Reused => Some(allocate_outputs(inputs)),
                OutputBuffers::Fresh => None,
            })
            .collect::<Vec<_>>();
        for (decoder, outputs) in decoders.iter().zip(&mut reused) {
            std::hint::black_box(decode_once(
                inputs,
                options,
                *decoder,
                outputs.as_deref_mut(),
            )?);
        }
        for round in 0..options.repeats {
            for offset in 0..decoders.len() {
                let index = (round + offset) % decoders.len();
                if options.j2k_cold && decoders[index].is_none() {
                    release_tile_batch_workspaces();
                }
                let outputs = reused[index].as_deref_mut();
                let usage_before = ProcessUsage::now();
                let started = Instant::now();
                let bytes = decode_once(inputs, options, decoders[index], outputs)?;
                samples[index].push(started.elapsed().as_secs_f64() * 1000.0);
                let usage_after = ProcessUsage::now();
                usage[index] = usage[index]
                    .zip(usage_before.zip(usage_after))
                    .map(|(total, (before, after))| total.plus(after.since(before)));
                decoded_bytes[index] = std::hint::black_box(bytes);
            }
        }
        for (((decoder, samples), bytes), usage) in decoders
            .into_iter()
            .zip(samples)
            .zip(decoded_bytes)
            .zip(usage)
        {
            emit_measurement(measurement(
                decoder.map_or("j2k", ExternalDecoder::label),
                batch_size,
                options.repeats,
                samples,
                bytes,
                usage,
            )?);
        }
        for decoder in ExternalDecoder::ALL.into_iter().filter(|d| {
            options.measured_decoder.is_none() && !d.is_available() && !options.excluded.contains(d)
        }) {
            println!(
                "{}\t{batch_size}\t{}\tNA\tNA\tNA\tNA\tunavailable\tNA\tNA\tNA\tNA",
                decoder.label(),
                options.repeats
            );
        }
    }

    Ok(())
}

fn emit_measurement(row: Measurement) {
    let Measurement {
        decoder,
        batch_size,
        repeats,
        sample_ms,
        median_ms,
        mean_ms,
        tiles_per_second_median,
        decoded_bytes_per_repeat,
        usage,
    } = row;
    let samples = sample_ms
        .iter()
        .map(|value| format!("{value:.6}"))
        .collect::<Vec<_>>()
        .join(",");
    let usage = usage.map_or_else(
        || "NA\tNA\tNA\tNA".to_string(),
        |usage| {
            let tiles = usize_to_f64(repeats.saturating_mul(batch_size).max(1));
            format!(
                "{:.4}\t{:.4}\t{:.2}\t{:.3}",
                usage.user_seconds * 1000.0 / tiles,
                usage.system_seconds * 1000.0 / tiles,
                u64_to_f64(usage.minor_faults) / tiles,
                u64_to_f64(usage.major_faults) / tiles,
            )
        },
    );
    println!(
        "{decoder}\t{batch_size}\t{repeats}\t{median_ms:.6}\t{mean_ms:.6}\t{tiles_per_second_median:.3}\t{decoded_bytes_per_repeat}\t{samples}\t{usage}"
    );
}

/// Lossy but bounded conversion for per-image fault counts.
fn u64_to_f64(value: u64) -> f64 {
    f64::from(u32::try_from(value).unwrap_or(u32::MAX))
}

fn load_tiles(dir: &Path, limit: usize) -> Result<(Vec<TileInput>, usize), String> {
    let mut paths = std::fs::read_dir(dir)
        .map_err(|err| format!("read tile dir {}: {err}", dir.display()))?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|err| format!("read tile dir entry: {err}"))?;
    paths.retain(|path| {
        path.extension()
            .and_then(|value| value.to_str())
            .is_some_and(|extension| {
                matches!(
                    extension.to_ascii_lowercase().as_str(),
                    "j2k" | "j2c" | "jp2" | "jph" | "jhc"
                )
            })
    });
    paths.sort();

    let mut tiles = Vec::with_capacity(limit);
    let mut skipped = 0usize;
    for path in paths {
        if tiles.len() == limit {
            break;
        }
        let bytes =
            std::fs::read(&path).map_err(|err| format!("read {}: {err}", path.display()))?;
        let Ok(info) = J2kDecoder::inspect(&bytes) else {
            skipped += 1;
            continue;
        };
        let Some(format) = pixel_format(info.components, info.bit_depth) else {
            skipped += 1;
            continue;
        };
        tiles.push(TileInput {
            path,
            bytes: Arc::from(bytes),
            dimensions: info.dimensions,
            format,
            roi: None,
            reduce: 0,
        });
    }
    Ok((tiles, skipped))
}

fn pixel_format(components: u16, bit_depth: u8) -> Option<PixelFormat> {
    match (components, bit_depth) {
        (1, 8) => Some(PixelFormat::Gray8),
        (3, 8) => Some(PixelFormat::Rgb8),
        // 9- to 16-bit grayscale (CT, MR, mammography, radiography): every
        // decoder returns each sample's unscaled value as a u16.
        (1, 9..=16) => Some(PixelFormat::Gray16),
        _ => None,
    }
}

/// Each image's output buffer, zeroed, allocated on the calling thread in
/// input order. Every decoder's outputs come from here, so they all get
/// their memory the same way.
fn allocate_outputs(tiles: &[TileInput]) -> Vec<Vec<u8>> {
    tiles
        .iter()
        .map(|tile| vec![0_u8; output_len(tile, tile.format)])
        .collect()
}

/// Decode `tiles` with `decoder` (J2K when `None`) into `outputs`, or into
/// buffers allocated and freed inside the call when `outputs` is `None`.
/// Returns the bytes decoded.
fn decode_once(
    tiles: &[TileInput],
    options: &RunOptions,
    decoder: Option<ExternalDecoder>,
    outputs: Option<&mut [Vec<u8>]>,
) -> Result<usize, String> {
    let mut fresh;
    let outputs = if let Some(outputs) = outputs {
        outputs
    } else {
        fresh = allocate_outputs(tiles);
        fresh.as_mut_slice()
    };
    match decoder {
        Some(decoder) => {
            decode_external_into(tiles, outputs, options.workers, options.schedule, decoder)?;
        }
        None => decode_j2k_into(
            tiles,
            outputs,
            tiles[0].format,
            options.workers,
            options.schedule,
        )?,
    }
    std::hint::black_box(&*outputs);
    Ok(outputs.iter().map(Vec::len).sum())
}

fn decode_j2k_outputs(
    tiles: &[TileInput],
    format: PixelFormat,
    workers: Option<NonZeroUsize>,
    schedule: Schedule,
) -> Result<Vec<Vec<u8>>, String> {
    let mut outputs = allocate_outputs(tiles);
    decode_j2k_into(tiles, &mut outputs, format, workers, schedule)?;
    Ok(outputs)
}

fn decode_j2k_into(
    tiles: &[TileInput],
    outputs: &mut [Vec<u8>],
    format: PixelFormat,
    workers: Option<NonZeroUsize>,
    schedule: Schedule,
) -> Result<(), String> {
    if tiles.iter().any(|tile| tile.roi.is_some()) {
        return decode_j2k_viewport(tiles, outputs, format, workers, schedule);
    }
    let mut jobs = tiles
        .iter()
        .zip(outputs.iter_mut())
        .map(|(tile, out)| TileDecodeJob {
            input: &tile.bytes,
            out: out.as_mut_slice(),
            stride: stride(tile, format),
        })
        .collect::<Vec<_>>();
    decode_tiles_into(&mut jobs, format, TileBatchOptions { workers })
        .map(drop)
        .map_err(|err| format!("j2k batch decode failed: {err}"))
}

/// Region requests through j2k's large-image API, scheduled exactly like the
/// external decoders (see [`run_chunks`]), a fresh decoder (header parse) and
/// scratch pool per request, each request on one thread unless the batch is
/// a single request, which gets the whole budget.
fn decode_j2k_viewport(
    tiles: &[TileInput],
    outputs: &mut [Vec<u8>],
    format: PixelFormat,
    workers: Option<NonZeroUsize>,
    schedule: Schedule,
) -> Result<(), String> {
    let available = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
    let worker_count =
        tile_batch_worker_count(tiles.len(), TileBatchOptions { workers }, available);
    let threads = intra_image_threads(tiles.len(), workers.map_or(available, NonZeroUsize::get));
    let parallelism = if threads > 1 {
        CpuDecodeParallelism::Auto
    } else {
        CpuDecodeParallelism::Serial
    };
    run_chunks(tiles, outputs, worker_count, schedule, |tile, out| {
        let roi = tile.roi.unwrap_or_else(|| Rect::full(tile.dimensions));
        let mut view = J2kDecoder::new(&tile.bytes).map_err(|err| format!("j2k decoder: {err}"))?;
        view.set_cpu_decode_parallelism(parallelism);
        view.decode_region_scaled_pow2_into(
            &mut J2kScratchPool::new(),
            out,
            stride(tile, format),
            format,
            roi,
            tile.reduce,
        )
        .map(drop)
        .map_err(|err| format!("j2k region decode failed: {err}"))
    })
}

/// Decode every tile into its output with `decode_one` on `worker_count`
/// workers as `schedule` says. One worker, or one chunk, runs on the calling
/// thread. Returns the first failure in input order.
fn run_chunks(
    tiles: &[TileInput],
    outputs: &mut [Vec<u8>],
    worker_count: usize,
    schedule: Schedule,
    decode_one: impl Fn(&TileInput, &mut [u8]) -> Result<(), String> + Sync,
) -> Result<(), String> {
    if tiles.len() != outputs.len() {
        return Err(format!(
            "{} outputs for {} tiles",
            outputs.len(),
            tiles.len()
        ));
    }
    match schedule {
        Schedule::Static => run_static_chunks(tiles, outputs, worker_count, decode_one),
        Schedule::Dynamic => run_dynamic_chunks(tiles, outputs, worker_count, decode_one),
    }
}

/// Workers on the global Rayon pool claim the next run of tiles as they
/// finish earlier ones, a quarter of an even share of what remains, as
/// j2k's batch workers do.
fn run_dynamic_chunks(
    tiles: &[TileInput],
    outputs: &mut [Vec<u8>],
    worker_count: usize,
    decode_one: impl Fn(&TileInput, &mut [u8]) -> Result<(), String> + Sync,
) -> Result<(), String> {
    let workers = worker_count.max(1);
    if workers == 1 || tiles.len() <= 1 {
        return tiles
            .iter()
            .zip(outputs.iter_mut())
            .try_for_each(|(tile, out)| decode_one(tile, out));
    }
    let mut slots = tiles.iter().map(|_| None).collect::<Vec<_>>();
    let unclaimed = std::sync::Mutex::new((0_usize, outputs, slots.as_mut_slice()));
    let (unclaimed, decode_one) = (&unclaimed, &decode_one);
    rayon::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(move |_| loop {
                let (start, outputs, claim) = {
                    let mut unclaimed = unclaimed
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let remaining = unclaimed.2.len();
                    if remaining == 0 {
                        break;
                    }
                    let grain = (remaining / (4 * workers)).clamp(1, remaining);
                    let (outputs, rest_outputs) =
                        std::mem::take(&mut unclaimed.1).split_at_mut(grain);
                    let (claim, rest) = std::mem::take(&mut unclaimed.2).split_at_mut(grain);
                    let start = unclaimed.0;
                    *unclaimed = (start + grain, rest_outputs, rest);
                    (start, outputs, claim)
                };
                for (offset, (out, slot)) in outputs.iter_mut().zip(claim).enumerate() {
                    *slot = Some(decode_one(&tiles[start + offset], out));
                }
            });
        }
    });
    slots
        .into_iter()
        .try_for_each(|slot| slot.unwrap_or_else(|| Err("a tile was never decoded".to_string())))
}

/// Contiguous chunks of `ceil(jobs / workers)`, one per scoped thread, in
/// input order.
fn run_static_chunks(
    tiles: &[TileInput],
    outputs: &mut [Vec<u8>],
    worker_count: usize,
    decode_one: impl Fn(&TileInput, &mut [u8]) -> Result<(), String> + Sync,
) -> Result<(), String> {
    let chunk_size = tiles.len().div_ceil(worker_count.max(1)).max(1);
    if chunk_size >= tiles.len() {
        return tiles
            .iter()
            .zip(outputs.iter_mut())
            .try_for_each(|(tile, out)| decode_one(tile, out));
    }
    std::thread::scope(|scope| {
        let handles = tiles
            .chunks(chunk_size)
            .zip(outputs.chunks_mut(chunk_size))
            .map(|(chunk, outputs)| {
                let decode_one = &decode_one;
                scope.spawn(move || {
                    chunk
                        .iter()
                        .zip(outputs.iter_mut())
                        .try_for_each(|(tile, out)| decode_one(tile, out))
                })
            })
            .collect::<Vec<_>>();
        let mut first_error = Ok(());
        for handle in handles {
            match handle.join() {
                Ok(result) => {
                    if first_error.is_ok() {
                        first_error = result;
                    }
                }
                Err(payload) => std::panic::resume_unwind(payload),
            }
        }
        first_error
    })
}

fn reference_parity_result(
    tiles: &[TileInput],
    native: &[Vec<u8>],
    decoder: ExternalDecoder,
    allowed_difference: u8,
) -> Result<Parity, String> {
    if !decoder.is_available() {
        return Ok(Parity::Unavailable);
    }
    let observed = validate_reference_parity(tiles, native, decoder)?;
    if observed > allowed_difference {
        return Err(format!(
            "{} maximum absolute byte difference {observed} exceeds the configured {allowed_difference}",
            decoder.display_name()
        ));
    }
    Ok(Parity::Matched(observed))
}

fn validate_reference_parity(
    tiles: &[TileInput],
    native: &[Vec<u8>],
    decoder: ExternalDecoder,
) -> Result<u8, String> {
    tiles
        .iter()
        .zip(native)
        .try_fold(0_u8, |maximum, (tile, expected)| {
            let mut actual = vec![0_u8; output_len(tile, tile.format)];
            decode_external_tile(tile, decoder, 1, &mut actual)?;
            if actual.len() != expected.len() {
                return Err(format!(
                    "{}: {} decoded {} bytes, native decoded {}",
                    tile.path.display(),
                    decoder.label(),
                    actual.len(),
                    expected.len()
                ));
            }
            Ok(maximum.max(maximum_absolute_byte_difference(&actual, expected)))
        })
}

fn maximum_absolute_byte_difference(left: &[u8], right: &[u8]) -> u8 {
    left.iter()
        .zip(right)
        .map(|(&left, &right)| left.abs_diff(right))
        .max()
        .unwrap_or(0)
}

fn decode_external_into(
    tiles: &[TileInput],
    outputs: &mut [Vec<u8>],
    workers: Option<NonZeroUsize>,
    schedule: Schedule,
    decoder: ExternalDecoder,
) -> Result<(), String> {
    let available = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
    let worker_count =
        tile_batch_worker_count(tiles.len(), TileBatchOptions { workers }, available);
    let threads = intra_image_threads(tiles.len(), workers.map_or(available, NonZeroUsize::get));
    run_chunks(tiles, outputs, worker_count, schedule, |tile, out| {
        decode_external_tile(tile, decoder, threads, out)
    })
}

/// Decode one input into `out` with `threads` decoder-internal threads;
/// `OpenJPH` always decodes on the calling thread. Every decoder writes its
/// final pixels once into `out`, with no intermediate copy.
fn decode_external_tile(
    tile: &TileInput,
    decoder: ExternalDecoder,
    threads: u32,
    out: &mut [u8],
) -> Result<(), String> {
    let request = match tile.format {
        PixelFormat::Gray8 => ExternalDecodeRequest::gray(),
        PixelFormat::Rgb8 => ExternalDecodeRequest::rgb(),
        PixelFormat::Gray16 => ExternalDecodeRequest::gray16(),
        other => {
            return Err(format!(
                "{other:?} is not implemented for external comparator"
            ))
        }
    };
    let request = ExternalDecodeRequest {
        region: tile.roi,
        reduce: (tile.reduce > 0).then_some(u32::from(tile.reduce)),
        ..request.with_threads(threads)
    };
    let result = match decoder {
        ExternalDecoder::OpenJpeg => openjpeg::decode_request_into(&tile.bytes, request, out),
        ExternalDecoder::Grok => grok::decode_into(&tile.bytes, request, out),
        ExternalDecoder::OpenHtj2k => openhtj2k::decode_into(&tile.bytes, request, out),
        ExternalDecoder::OpenJph => openjph::decode_into(&tile.bytes, request, out),
    };
    result.map_err(|err| format!("{}: {err}", tile.path.display()))
}

fn measurement(
    decoder: &'static str,
    batch_size: usize,
    repeats: usize,
    samples: Vec<f64>,
    decoded_bytes_per_repeat: usize,
    usage: Option<ProcessUsage>,
) -> Result<Measurement, String> {
    let stats = sample_stats(&samples)?;
    Ok(Measurement {
        decoder,
        batch_size,
        repeats,
        sample_ms: samples,
        median_ms: stats.median,
        mean_ms: stats.mean,
        tiles_per_second_median: usize_to_f64(batch_size) / (stats.median / 1000.0),
        decoded_bytes_per_repeat,
        usage,
    })
}

/// Output size: the requested region (or the whole image) scaled down,
/// covering partial pixels, as every decoder here produces it.
fn out_dims(tile: &TileInput) -> (u32, u32) {
    let rect = tile.roi.unwrap_or_else(|| Rect::full(tile.dimensions));
    let denom = 1_u32 << tile.reduce;
    let span = |start: u32, len: u32| (start + len).div_ceil(denom) - start / denom;
    (span(rect.x, rect.w), span(rect.y, rect.h))
}

fn stride(tile: &TileInput, format: PixelFormat) -> usize {
    out_dims(tile).0 as usize * format.bytes_per_pixel()
}

fn output_len(tile: &TileInput, format: PixelFormat) -> usize {
    stride(tile, format) * out_dims(tile).1 as usize
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;

    use j2k::PixelFormat;

    use super::{
        allocate_outputs, check_rayon_env, intra_image_threads, maximum_absolute_byte_difference,
        parse_excluded, run_chunks, ExternalDecoder, OutputBuffers, Schedule, TileInput,
    };
    use j2k_compare::{parse_positive_usize, sample_stats};

    #[test]
    fn a_lone_image_gets_the_whole_thread_budget_and_batches_stay_serial() {
        assert_eq!(intra_image_threads(1, 10), 10);
        assert_eq!(intra_image_threads(1, 1), 1);
        assert_eq!(intra_image_threads(2, 10), 1);
        assert_eq!(intra_image_threads(32, 10), 1);
        assert_eq!(intra_image_threads(1, 0), 1);
    }

    #[test]
    fn rayon_env_may_only_repeat_the_thread_budget() {
        assert!(check_rayon_env(10, None).is_ok());
        assert!(check_rayon_env(10, Some("10")).is_ok());
        assert!(check_rayon_env(1, Some(" 1 ")).is_ok());
        assert!(check_rayon_env(10, Some("1")).is_err());
        assert!(check_rayon_env(10, Some("ten")).is_err());
    }

    #[test]
    fn excluded_decoders_parse_known_labels_and_reject_unknown_ones() {
        assert_eq!(
            parse_excluded("openjph, openhtj2k"),
            Ok(vec![ExternalDecoder::OpenJph, ExternalDecoder::OpenHtj2k])
        );
        assert_eq!(parse_excluded(""), Ok(vec![]));
        assert!(parse_excluded("kakadu").is_err());
    }

    #[test]
    fn schedule_parses_static_and_dynamic_only() {
        assert_eq!(Schedule::parse("static"), Ok(Schedule::Static));
        assert_eq!(Schedule::parse(" dynamic "), Ok(Schedule::Dynamic));
        assert!(Schedule::parse("chunks").is_err());
    }

    #[test]
    fn output_buffers_parse_fresh_and_reused_only() {
        assert_eq!(OutputBuffers::parse("fresh"), Ok(OutputBuffers::Fresh));
        assert_eq!(OutputBuffers::parse(" reused "), Ok(OutputBuffers::Reused));
        assert!(OutputBuffers::parse("pooled").is_err());
    }

    /// `count` 2 x 1 Gray8 tiles, the `n`th named `n`.
    fn numbered_tiles(count: usize) -> Vec<TileInput> {
        (0..count)
            .map(|index| TileInput {
                path: PathBuf::from(index.to_string()),
                bytes: Arc::from(Vec::new()),
                dimensions: (2, 1),
                format: PixelFormat::Gray8,
                roi: None,
                reduce: 0,
            })
            .collect()
    }

    fn tile_number(tile: &TileInput) -> u8 {
        tile.path.to_string_lossy().parse().expect("numbered tile")
    }

    #[test]
    fn every_schedule_decodes_each_tile_into_its_own_output() {
        let tiles = numbered_tiles(37);
        for schedule in [Schedule::Static, Schedule::Dynamic] {
            for workers in [1, 3, 8] {
                let mut outputs = allocate_outputs(&tiles);
                assert!(outputs.iter().all(|out| out == &[0, 0]));
                run_chunks(&tiles, &mut outputs, workers, schedule, |tile, out| {
                    out.fill(tile_number(tile));
                    Ok(())
                })
                .expect("decoded");
                for (index, out) in outputs.iter().enumerate() {
                    let index = u8::try_from(index).expect("small index");
                    assert_eq!(out, &[index, index], "{schedule:?} with {workers} workers");
                }
            }
        }
    }

    #[test]
    fn every_schedule_reports_the_first_failure_in_input_order() {
        let tiles = numbered_tiles(24);
        for schedule in [Schedule::Static, Schedule::Dynamic] {
            for workers in [1, 4] {
                let mut outputs = allocate_outputs(&tiles);
                let error =
                    run_chunks(
                        &tiles,
                        &mut outputs,
                        workers,
                        schedule,
                        |tile, _| match tile_number(tile) {
                            number @ (9 | 17) => Err(format!("tile {number}")),
                            _ => Ok(()),
                        },
                    )
                    .expect_err("tiles 9 and 17 fail");
                assert_eq!(error, "tile 9", "{schedule:?} with {workers} workers");
            }
        }
        let mut short = allocate_outputs(&tiles[..3]);
        assert!(run_chunks(&tiles, &mut short, 2, Schedule::Dynamic, |_, _| Ok(())).is_err());
    }

    #[test]
    fn only_openjph_lacks_intra_image_threads() {
        assert!(!ExternalDecoder::OpenJph.supports_intra_image_threads());
        assert!(ExternalDecoder::OpenJpeg.supports_intra_image_threads());
        assert!(ExternalDecoder::Grok.supports_intra_image_threads());
        assert!(ExternalDecoder::OpenHtj2k.supports_intra_image_threads());
    }

    #[test]
    fn openhtj2k_has_a_distinct_in_process_benchmark_label() {
        assert_eq!(ExternalDecoder::OpenHtj2k.label(), "openhtj2k",);
        assert_eq!(ExternalDecoder::OpenJph.label(), "openjph");
    }

    #[test]
    fn maximum_absolute_byte_difference_covers_both_directions() {
        assert_eq!(maximum_absolute_byte_difference(&[0, 200], &[3, 190]), 10);
        assert_eq!(maximum_absolute_byte_difference(&[9], &[2]), 7);
    }

    #[test]
    fn shared_parse_positive_usize_rejects_zero() {
        assert_eq!(parse_positive_usize("3", "threads"), Ok(3));
        assert_eq!(
            parse_positive_usize("0", "threads"),
            Err("threads must be > 0".to_string())
        );
    }

    #[test]
    fn shared_sample_stats_reports_mean_and_median() {
        let stats = sample_stats(&[9.0, 1.0, 5.0]).expect("stats");
        assert!((stats.median - 5.0).abs() < f64::EPSILON);
        assert!((stats.mean - 5.0).abs() < f64::EPSILON);
    }
}
