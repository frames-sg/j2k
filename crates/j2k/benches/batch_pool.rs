// SPDX-License-Identifier: MIT OR Apache-2.0

//! `decode_tiles_into` batches in a process whose application also uses
//! Rayon's global pool: right before each batch, right after it, or all
//! through it on another thread. Prints the median batch time and the
//! median time of the application's job for each case, next to each alone.
//!
//! The application runs one of two jobs on the global pool. `read` reads
//! every output of the batch, as post-processing of the decoded images
//! would, so it also moves the outputs through the caches. `spin` keeps
//! every global-pool thread computing on registers for 200 microseconds and
//! touches no memory, so it shows only what the pool's threads cost the
//! batch as they go idle, or the batch's threads cost the pool. Output
//! buffers are kept between batches, so the allocator plays no part.
//!
//! - `J2K_BENCH_POOL_INPUTS`: a directory of codestreams decoded as one
//!   batch (Gray8, Gray16 or RGB8 output). Default: 58 generated 512 x 512
//!   12-bit HTJ2K images.
//! - `J2K_BENCH_POOL_REPEATS`: timed batches per case. Default: 21.
//! - `J2K_BENCH_POOL_WORKERS`: the batch's worker count. Default: J2K's own
//!   policy. `RAYON_NUM_THREADS` sizes the global pool and J2K's batch
//!   threads alike.
//!
//! ```bash
//! RAYON_NUM_THREADS=16 J2K_BENCH_POOL_INPUTS=<dir> cargo bench -p j2k --bench batch_pool
//! ```

use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use j2k::{
    decode_tiles_into, encode_j2k_lossless, EncodeBackendPreference, J2kBlockCodingMode,
    J2kDecoder, J2kEncodeValidation, J2kLosslessEncodeOptions, J2kLosslessSamples, PixelFormat,
    TileBatchOptions, TileDecodeJob,
};
use rayon::prelude::*;

struct Input {
    bytes: Vec<u8>,
    width: u32,
    format: PixelFormat,
    len: usize,
}

/// What the application runs on the global pool.
#[derive(Clone, Copy)]
enum Job {
    /// Read every cache line of every output.
    Read,
    /// Compute on registers on every global-pool thread for [`SPIN`].
    Spin,
}

const SPIN: Duration = Duration::from_micros(200);

impl Job {
    const ALL: [Self; 2] = [Self::Read, Self::Spin];

    const fn name(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Spin => "spin",
        }
    }

    fn run(self, outputs: &[Vec<u8>]) {
        match self {
            Self::Read => {
                std::hint::black_box(read_outputs(outputs));
            }
            Self::Spin => spin_every_thread(),
        }
    }
}

fn main() {
    let inputs = match std::env::var_os("J2K_BENCH_POOL_INPUTS") {
        Some(dir) => load_inputs(Path::new(&dir)),
        None => generated_inputs(58, 512),
    };
    assert!(!inputs.is_empty(), "no decodable inputs");
    let repeats = env_usize("J2K_BENCH_POOL_REPEATS").unwrap_or(21);
    let options = TileBatchOptions {
        workers: env_usize("J2K_BENCH_POOL_WORKERS").and_then(NonZeroUsize::new),
    };
    let mut outputs = inputs
        .iter()
        .map(|input| vec![0_u8; input.len])
        .collect::<Vec<_>>();
    println!(
        "images\t{}\nglobal_pool_threads\t{}\nworkers\t{}\nrepeats\t{repeats}",
        inputs.len(),
        rayon::current_num_threads(),
        options
            .workers
            .map_or_else(|| "auto".to_string(), |workers| workers.to_string()),
    );
    // Warm up: J2K's pools and workspaces, the global pool, the outputs.
    decode_batch(&inputs, &mut outputs, options);
    for job in Job::ALL {
        job.run(&outputs);
    }

    println!("case\tjob\tbatch_ms\tapplication_ms");
    let alone = (0..repeats)
        .map(|_| time(|| decode_batch(&inputs, &mut outputs, options)))
        .collect::<Vec<_>>();
    report("alone", "-", Some(&alone), None);
    for job in Job::ALL {
        let job_alone = (0..repeats)
            .map(|_| time(|| job.run(&outputs)))
            .collect::<Vec<_>>();
        report("alone", job.name(), None, Some(&job_alone));
    }
    for job in Job::ALL {
        let before = (0..repeats)
            .map(|_| {
                job.run(&outputs);
                time(|| decode_batch(&inputs, &mut outputs, options))
            })
            .collect::<Vec<_>>();
        report("right before each batch", job.name(), Some(&before), None);
    }
    for job in Job::ALL {
        let after = (0..repeats)
            .map(|_| {
                decode_batch(&inputs, &mut outputs, options);
                time(|| job.run(&outputs))
            })
            .collect::<Vec<_>>();
        report("right after each batch", job.name(), None, Some(&after));
    }
    for job in Job::ALL {
        let (during, job_ms) = during_batches(job, &inputs, &mut outputs, options, repeats);
        println!(
            "all through the batches\t{}\t{:.3}\t{job_ms:.3} (mean)",
            job.name(),
            median(&during)
        );
    }
}

/// The batches while another thread runs `job` without pause, reading
/// buffers of its own; returns the batch times and the job's mean time.
fn during_batches(
    job: Job,
    inputs: &[Input],
    outputs: &mut [Vec<u8>],
    options: TileBatchOptions,
    repeats: usize,
) -> (Vec<f64>, f64) {
    let application_outputs = outputs.to_vec();
    let stop = AtomicBool::new(false);
    let jobs = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let application = scope.spawn(|| {
            let started = Instant::now();
            while !stop.load(Ordering::Relaxed) {
                job.run(&application_outputs);
                jobs.fetch_add(1, Ordering::Relaxed);
            }
            started.elapsed().as_secs_f64() * 1000.0
        });
        let during = (0..repeats)
            .map(|_| time(|| decode_batch(inputs, outputs, options)))
            .collect::<Vec<_>>();
        stop.store(true, Ordering::Relaxed);
        let elapsed = application.join().expect("application thread");
        let count = u32::try_from(jobs.load(Ordering::Relaxed).max(1)).unwrap_or(u32::MAX);
        (during, elapsed / f64::from(count))
    })
}

fn decode_batch(inputs: &[Input], outputs: &mut [Vec<u8>], options: TileBatchOptions) {
    let mut jobs = inputs
        .iter()
        .zip(outputs.iter_mut())
        .map(|(input, out)| TileDecodeJob {
            input: &input.bytes,
            out: out.as_mut_slice(),
            stride: input.width as usize * input.format.bytes_per_pixel(),
        })
        .collect::<Vec<_>>();
    let format = inputs[0].format;
    decode_tiles_into(&mut jobs, format, options).expect("batch decode");
}

/// Reads every cache line of every output on the global pool.
fn read_outputs(outputs: &[Vec<u8>]) -> u64 {
    outputs
        .par_iter()
        .map(|out| {
            out.iter()
                .step_by(64)
                .map(|&byte| u64::from(byte))
                .sum::<u64>()
        })
        .sum()
}

/// Computes on registers on every global-pool thread for [`SPIN`].
fn spin_every_thread() {
    rayon::broadcast(|_| {
        let started = Instant::now();
        let mut state = 1_u64;
        while started.elapsed() < SPIN {
            for _ in 0..64 {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
            }
        }
        std::hint::black_box(state);
    });
}

fn time(run: impl FnOnce()) -> f64 {
    let started = Instant::now();
    run();
    started.elapsed().as_secs_f64() * 1000.0
}

fn median(samples: &[f64]) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}

fn report(case: &str, job: &str, batch: Option<&[f64]>, application: Option<&[f64]>) {
    let cell = |samples: Option<&[f64]>| {
        samples.map_or_else(|| "-".to_string(), |s| format!("{:.3}", median(s)))
    };
    println!("{case}\t{job}\t{}\t{}", cell(batch), cell(application));
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok().map(|value| {
        value
            .trim()
            .parse()
            .unwrap_or_else(|error| panic!("{name}={value:?}: {error}"))
    })
}

fn load_inputs(dir: &Path) -> Vec<Input> {
    let mut paths = std::fs::read_dir(dir)
        .unwrap_or_else(|error| panic!("read {}: {error}", dir.display()))
        .map(|entry| entry.expect("directory entry").path())
        .filter(|path| {
            path.extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| {
                    matches!(
                        extension.to_ascii_lowercase().as_str(),
                        "j2k" | "j2c" | "jp2" | "jph" | "jhc"
                    )
                })
        })
        .collect::<Vec<_>>();
    paths.sort();
    let inputs = paths
        .iter()
        .map(|path| {
            let bytes = std::fs::read(path)
                .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
            let info = J2kDecoder::inspect(&bytes).expect("inspect input");
            let format = match (info.components, info.bit_depth) {
                (1, 1..=8) => PixelFormat::Gray8,
                (1, _) => PixelFormat::Gray16,
                (3, 1..=8) => PixelFormat::Rgb8,
                other => panic!(
                    "{}: unsupported components and depth {other:?}",
                    path.display()
                ),
            };
            let (width, height) = info.dimensions;
            Input {
                bytes,
                width,
                format,
                len: width as usize * height as usize * format.bytes_per_pixel(),
            }
        })
        .collect::<Vec<_>>();
    assert!(
        inputs.iter().all(|input| input.format == inputs[0].format),
        "the inputs do not share one output format"
    );
    inputs
}

/// `count` distinct `side` x `side` 12-bit images, lossless HTJ2K.
fn generated_inputs(count: usize, side: u32) -> Vec<Input> {
    let mut options = J2kLosslessEncodeOptions::default();
    options.backend = EncodeBackendPreference::CpuOnly;
    options.validation = J2kEncodeValidation::External;
    options.block_coding_mode = J2kBlockCodingMode::HighThroughput;
    (0..count)
        .map(|index| {
            let mut state = 0x9E37_79B9_u32 ^ u32::try_from(index).expect("small count");
            let pixels = (0..side * side)
                .flat_map(|pixel| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    let (x, y) = (pixel % side, pixel / side);
                    // A smooth body with noise, in 12 bits.
                    let body =
                        (x * 3 + y * 5 + 40 * u32::try_from(index).expect("small count")) % 3000;
                    let sample = u16::try_from((body + (state >> 26)) & 0x0FFF).expect("12 bits");
                    sample.to_ne_bytes()
                })
                .collect::<Vec<_>>();
            let samples =
                J2kLosslessSamples::new(&pixels, side, side, 1, 12, false).expect("samples");
            let bytes = encode_j2k_lossless(samples, &options)
                .expect("encode generated input")
                .codestream;
            Input {
                bytes,
                width: side,
                format: PixelFormat::Gray16,
                len: side as usize * side as usize * 2,
            }
        })
        .collect()
}
