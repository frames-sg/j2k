// SPDX-License-Identifier: MIT OR Apache-2.0

//! CPU reference decodes and seed selection for j2k-jpeg adapter tests.

use super::reference::{error_label, region_of, Op};
use super::{
    jpeg_case_by_id, jpeg_cases, jpeg_fixture_seed_bytes, select_cases, JpegSeed, MalformedCase,
    MalformedConfig,
};
use j2k_core::{Downscale, PixelFormat};
use j2k_jpeg::DecodeRequest;
use std::sync::Arc;

#[derive(Clone)]
pub struct Seed {
    pub name: String,
    pub bytes: Vec<u8>,
    pub fmt: PixelFormat,
    /// CPU full decode in `fmt`.
    pub expected: Option<Vec<u8>>,
    /// CPU full decode as RGB8, the batch output format.
    pub expected_rgb8: Option<Vec<u8>>,
}

pub struct SeedSet {
    pub seeds: Vec<Seed>,
    pub mutation_seeds: Vec<JpegSeed>,
}

impl SeedSet {
    ///
    /// # Panics
    ///
    /// Panics if the named seed is absent.
    pub fn get(&self, name: &str) -> &Seed {
        self.seeds
            .iter()
            .find(|seed| seed.name == name)
            .unwrap_or_else(|| panic!("no seed named {name}"))
    }
}

fn output_format(bytes: &[u8]) -> PixelFormat {
    let Ok(decoder) = j2k_jpeg::Decoder::new(bytes) else {
        return PixelFormat::Rgb8;
    };
    let info = decoder.info().to_core_info();
    match (info.components, info.bit_depth > 8) {
        (1, false) => PixelFormat::Gray8,
        (1, true) => PixelFormat::Gray16,
        (_, false) => PixelFormat::Rgb8,
        (_, true) => PixelFormat::Rgb16,
    }
}

fn cpu_decode(bytes: &[u8], fmt: PixelFormat) -> Option<Vec<u8>> {
    cpu_request(bytes, Op::Full, fmt).ok()
}

/// The CPU decode of `op` on `bytes`, or the CPU's error label.
///
/// # Errors
///
/// Returns the CPU decoder’s error label if parsing or decoding fails.
pub fn cpu_request(bytes: &[u8], op: Op, fmt: PixelFormat) -> Result<Vec<u8>, String> {
    let label =
        |error: &j2k_jpeg::JpegError| error_label(&format!("{error:?}"), &error.to_string(), &[]);
    let decoder =
        j2k_jpeg::Decoder::new(bytes).map_err(|error| format!("parse:{}", label(&error)))?;
    let request = match op {
        Op::Full => DecodeRequest::full(fmt),
        Op::Region => {
            let roi = region_of(decoder.info().dimensions);
            DecodeRequest::region(
                fmt,
                j2k_jpeg::Rect {
                    x: roi.x,
                    y: roi.y,
                    w: roi.w,
                    h: roi.h,
                },
            )
        }
        Op::Scaled => DecodeRequest::scaled(fmt, Downscale::Half),
    };
    decoder
        .decode_request(request)
        .map(|(pixels, _)| pixels)
        .map_err(|error| label(&error))
}

///
/// # Panics
///
/// Panics if a required reference fixture cannot be generated or decoded.
pub fn seed_set(rgb8_batch_reference: bool) -> Arc<SeedSet> {
    let mut seeds = Vec::new();
    let mut mutation_seeds = Vec::new();
    for (name, bytes) in jpeg_fixture_seed_bytes()
        .into_iter()
        .chain(generated_seed_bytes())
    {
        let fmt = output_format(&bytes);
        let expected = cpu_decode(&bytes, fmt);
        assert!(expected.is_some(), "seed {name} must decode on the CPU");
        mutation_seeds.push(JpegSeed::new(name.clone(), bytes.clone()));
        seeds.push(Seed {
            expected_rgb8: if rgb8_batch_reference {
                cpu_decode(&bytes, PixelFormat::Rgb8)
            } else {
                None
            },
            name,
            bytes,
            fmt,
            expected,
        });
    }
    eprintln!("malformed-input JPEG seeds: {}", seeds.len());
    Arc::new(SeedSet {
        seeds,
        mutation_seeds,
    })
}

pub fn select(config: &MalformedConfig, seeds: &SeedSet) -> Vec<MalformedCase> {
    select_cases(
        config,
        "jpeg",
        |count| jpeg_cases(&seeds.mutation_seeds, count),
        |id| jpeg_case_by_id(&seeds.mutation_seeds, id),
    )
}

/// Baseline JPEGs with more MCUs than the fixtures, with and without restart
/// intervals, in each chroma layout the fast kernels handle.
fn generated_seed_bytes() -> Vec<(String, Vec<u8>)> {
    use j2k_jpeg::JpegSubsampling::{Ybr420, Ybr422, Ybr444};
    let specs = [
        ("gen-420-64x48", Ybr420, (64, 48), None),
        ("gen-422-64x48", Ybr422, (64, 48), None),
        ("gen-444-48x40", Ybr444, (48, 40), None),
        ("gen-420-64x48-restart2", Ybr420, (64, 48), Some(2)),
        ("gen-422-48x32-restart1", Ybr422, (48, 32), Some(1)),
        ("gen-444-40x24-restart3", Ybr444, (40, 24), Some(3)),
    ];
    specs
        .into_iter()
        .map(|(name, subsampling, (width, height), restart_interval)| {
            let rgb = crate::gpu_bench_rgb8(width, height);
            let encoded = j2k_jpeg::encode_jpeg_baseline(
                j2k_jpeg::JpegSamples::Rgb8 {
                    data: &rgb,
                    width,
                    height,
                },
                j2k_jpeg::JpegEncodeOptions {
                    quality: 85,
                    subsampling,
                    restart_interval,
                    backend: j2k_jpeg::JpegBackend::Cpu,
                },
            )
            .unwrap_or_else(|error| panic!("encode seed {name}: {error}"));
            (name.to_string(), encoded.data)
        })
        .collect()
}
