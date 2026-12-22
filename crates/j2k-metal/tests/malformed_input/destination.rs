// SPDX-License-Identifier: MIT OR Apache-2.0

//! `decode_into_metal` cases: the image goes into a caller-owned Metal
//! buffer whose every other byte holds a canary pattern.
//!
//! A destination that fits the image must receive the CPU's pixels; one a
//! row or a column short, or at an offset or pitch the API refuses, must be
//! rejected. Whatever the result, a byte changed outside the destination
//! window (before or after the image, or in the padding past a row) is an
//! `OutOfBoundsWrite` finding.

use j2k_metal::{Error, MetalImageDestination, MetalImageLayout};
use j2k_test_support::malformed::CanaryWindow;

use super::{
    cpu_request, error_report, CaseReport, CpuOutput, ErrorStage, FindingKind, J2kDecoder,
    MetalBackendSession, Op, PixelFormat, SplitMix64,
};

/// Canary bytes past the last row.
const TRAILING_BYTES: usize = 64;
/// Destinations larger than this decode into a new surface instead, so a
/// mutated size field never makes the harness fill gigabytes of canaries.
const MAX_DESTINATION_BYTES: usize = 64 << 20;
/// The CPU's stand-in for a destination the API refuses for its alignment.
const MISALIGNED_LABEL: &str = "destination(misaligned offset or pitch)";

/// The destination a case decodes into, chosen from its id.
#[derive(Clone, Copy, Debug)]
pub(super) enum Shape {
    /// The image in `fmt` from byte `offset`, a multiple of 4, with
    /// `padding` bytes past each row, a whole number of samples.
    Fits {
        fmt: PixelFormat,
        offset: usize,
        padding: usize,
    },
    /// One row fewer than the image, or one column when `rows` is false.
    Short { fmt: PixelFormat, rows: bool },
    /// An offset that isn't a multiple of 4, or a pitch that isn't a whole
    /// number of 16-bit samples: refused by the API.
    Misaligned {
        fmt: PixelFormat,
        offset: usize,
        padding: usize,
    },
}

impl Shape {
    /// A destination for an image the seed decodes to `seed_fmt`: mostly
    /// fitting ones, a quarter of them in the other sample width.
    pub(super) fn pick(rng: &mut SplitMix64, seed_fmt: PixelFormat) -> Self {
        let other = match seed_fmt {
            PixelFormat::Gray8 => PixelFormat::Gray16,
            PixelFormat::Gray16 => PixelFormat::Gray8,
            PixelFormat::Rgb8 => PixelFormat::Rgb16,
            _ => PixelFormat::Rgb8,
        };
        let sample = seed_fmt.bytes_per_sample();
        match rng.below(16) {
            0..=11 => {
                let fmt = if rng.chance(1, 4) { other } else { seed_fmt };
                Self::Fits {
                    fmt,
                    offset: 4 * rng.below(17),
                    padding: fmt.bytes_per_sample() * rng.below(14),
                }
            }
            12 | 13 => Self::Short {
                fmt: seed_fmt,
                rows: rng.chance(1, 2),
            },
            _ if sample > 1 && rng.chance(1, 2) => Self::Misaligned {
                fmt: seed_fmt,
                offset: 4 * rng.below(17),
                padding: 2 * rng.below(7) + 1,
            },
            _ => Self::Misaligned {
                fmt: seed_fmt,
                offset: 4 * rng.below(16) + rng.range_inclusive(1, 3),
                padding: sample * rng.below(14),
            },
        }
    }

    const fn fmt(self) -> PixelFormat {
        match self {
            Self::Fits { fmt, .. } | Self::Short { fmt, .. } | Self::Misaligned { fmt, .. } => fmt,
        }
    }
}

/// A destination's geometry for an image of `dims`.
struct Plan {
    fmt: PixelFormat,
    /// Dimensions the layout claims.
    dims: (u32, u32),
    offset: usize,
    pitch: usize,
    window: CanaryWindow,
}

impl Plan {
    /// The geometry of `shape` for an image of `dims`, or `None` when the
    /// buffer would be larger than [`MAX_DESTINATION_BYTES`].
    fn new(shape: Shape, image_dims: (u32, u32)) -> Option<Self> {
        let fmt = shape.fmt();
        let (dims, offset, padding) = match shape {
            Shape::Fits {
                offset, padding, ..
            }
            | Shape::Misaligned {
                offset, padding, ..
            } => (image_dims, offset, padding),
            Shape::Short { rows: true, .. } => {
                ((image_dims.0, image_dims.1.saturating_sub(1)), 0, 0)
            }
            Shape::Short { rows: false, .. } => {
                ((image_dims.0.saturating_sub(1), image_dims.1), 0, 0)
            }
        };
        let row_bytes = (dims.0 as usize).checked_mul(fmt.bytes_per_pixel())?;
        let pitch = row_bytes.checked_add(padding)?;
        let rows = dims.1 as usize;
        let buffer_len = pitch
            .checked_mul(rows)?
            .checked_add(offset)?
            .checked_add(TRAILING_BYTES)?;
        if buffer_len > MAX_DESTINATION_BYTES {
            return None;
        }
        let window = CanaryWindow::new(buffer_len, offset, pitch, row_bytes, rows).ok()?;
        Some(Self {
            fmt,
            dims,
            offset,
            pitch,
            window,
        })
    }
}

/// A short error label for a destination the layout or buffer API refused.
fn refused(what: &str, error: &impl std::fmt::Display) -> CaseReport {
    CaseReport::error(
        super::short_label(what, &error.to_string()),
        ErrorStage::BeforeDevice,
        false,
        false,
    )
}

/// Whether a case of `shape` on an image of `dims` decodes into a
/// destination; `false` sends it to a new surface instead (see
/// [`MAX_DESTINATION_BYTES`]).
pub(super) fn within_harness_limit(shape: Shape, dims: (u32, u32)) -> bool {
    Plan::new(shape, dims).is_some()
}

/// Decode `decoder` into a destination of `shape` on `session`, and check
/// that nothing outside its window changed.
pub(super) fn decode(
    decoder: &mut J2kDecoder<'_>,
    session: &MetalBackendSession,
    shape: Shape,
) -> CaseReport {
    let Some(plan) = Plan::new(shape, decoder.inner().info().dimensions) else {
        return CaseReport::error(
            "harness:destination-too-large",
            ErrorStage::BeforeDevice,
            false,
            false,
        );
    };
    let layout = match MetalImageLayout::new(plan.offset, plan.dims, plan.pitch, plan.fmt) {
        Ok(layout) => layout,
        Err(error) => return refused("destination-layout", &error),
    };
    let buffer = match j2k_metal_support::checked_shared_buffer_with_bytes(
        session.device(),
        &plan.window.filled(),
    ) {
        Ok(buffer) => buffer,
        Err(error) => return refused("harness:destination-buffer", &error),
    };
    // SAFETY: the buffer is new and only this decode uses it until the decode
    // returns; it is read back only after that.
    let destination =
        match unsafe { MetalImageDestination::from_exclusive_buffer(buffer.clone(), layout) } {
            Ok(destination) => destination,
            Err(error) => return refused("destination", &error),
        };
    let result = decoder.decode_into_metal_with_session(&destination, session);
    drop(destination);
    // SAFETY: `decode_into_metal` returns once its GPU work has completed,
    // and nothing else writes the buffer.
    let contents = unsafe {
        j2k_metal_support::checked_buffer_read_vec::<u8>(&buffer, 0, plan.window.buffer_len())
    };
    let contents = match contents {
        Ok(contents) => contents,
        Err(error) => {
            return CaseReport::decoded(Err(format!("read the destination: {error}")), true)
        }
    };
    let report = match result {
        Ok(()) => CaseReport::decoded(Ok(plan.window.window_bytes(&contents)), true),
        // The destination's check against the image runs before any GPU
        // work.
        Err(error @ Error::MetalSupport { .. }) if !matches!(shape, Shape::Fits { .. }) => {
            CaseReport::error(
                super::error_kind(&error),
                ErrorStage::BeforeDevice,
                error.session_is_unusable(),
                false,
            )
        }
        Err(error) => error_report(&error),
    };
    match plan.window.writes_outside(&contents) {
        Some(detail) => report.with_finding(
            FindingKind::OutOfBoundsWrite,
            format!("decode_into_metal {shape:?}: {detail}"),
        ),
        None => report,
    }
}

/// The CPU's result for a destination of `shape`: its decode of the full
/// image in the destination's format for one that fits, its rejection of a
/// buffer of the same shortened shape, and a stand-in rejection for an
/// alignment the API refuses, which the CPU has no counterpart of.
pub(super) fn cpu_reference(bytes: &[u8], shape: Shape) -> CpuOutput {
    let fmt = shape.fmt();
    match shape {
        Shape::Fits { .. } => super::cpu_output(cpu_request(bytes, Op::Full, fmt)),
        Shape::Misaligned { .. } => CpuOutput::Rejected(MISALIGNED_LABEL.to_string()),
        Shape::Short { .. } => {
            let label = |error: &j2k::J2kError| {
                super::short_label(&format!("{error:?}"), &error.to_string())
            };
            let mut cpu = match j2k::J2kDecoder::new(bytes) {
                Ok(cpu) => cpu,
                Err(error) => return CpuOutput::Rejected(format!("parse:{}", label(&error))),
            };
            let Some(plan) = Plan::new(shape, cpu.info().dimensions) else {
                return CpuOutput::Rejected("harness:destination-too-large".to_string());
            };
            let stride = plan.dims.0 as usize * fmt.bytes_per_pixel();
            let mut out = vec![0u8; stride * plan.dims.1 as usize];
            match cpu.decode_into(&mut out, stride, fmt) {
                Ok(_) => CpuOutput::Decoded(out),
                Err(error) => CpuOutput::Rejected(label(&error)),
            }
        }
    }
}

/// Decode the known-good `bytes` into a padded destination at an offset on
/// `session`, and compare it with `expected` in `fmt`.
pub(super) fn check_known_good(
    name: &str,
    bytes: &[u8],
    fmt: PixelFormat,
    expected: &[u8],
    session: &MetalBackendSession,
) -> Result<(), String> {
    let shape = Shape::Fits {
        fmt,
        offset: 20,
        padding: 3 * fmt.bytes_per_sample(),
    };
    let mut decoder = J2kDecoder::new(bytes).map_err(|error| format!("{name}: parse: {error}"))?;
    let report = decode(&mut decoder, session, shape);
    if let Some((_, detail)) = report.findings.first() {
        return Err(format!("{name}: known-good decode_into_metal: {detail}"));
    }
    match report.output {
        Some(Ok(actual)) => match super::first_difference(&actual, expected) {
            None => Ok(()),
            Some(difference) => Err(format!("{name}: known-good decode_into_metal {difference}")),
        },
        Some(Err(detail)) => Err(format!("{name}: known-good decode_into_metal: {detail}")),
        None => Err(format!(
            "{name}: known-good decode_into_metal failed: {:?}",
            report.outcome
        )),
    }
}
