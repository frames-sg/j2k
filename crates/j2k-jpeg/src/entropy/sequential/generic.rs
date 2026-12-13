// SPDX-License-Identifier: MIT OR Apache-2.0

//! Generic baseline sequential scan entry points and typed output dispatch.

mod by_mcu;
mod driver;
mod luma;
mod row;
mod scaled;

use self::driver::{decode_scan_rows, ScanOutputMode, ScanSetup, StripeEmitter};
use super::emit::{emit_stripe, emit_stripe_luma, emit_stripe_rgb, StripeEmit};
use super::layout::uses_fancy_420_emit;
use super::{HuffmanPrimaryWidth, OutputScratch, PreparedDecodePlan, RgbOutputScratch};
use crate::backend::Backend;
use crate::entropy::huffman::{FULL_PRIMARY_ENTRIES, NARROW_PRIMARY_ENTRIES};
use crate::error::{JpegError, Warning};
use crate::info::{ColorSpace, DownscaleFactor, Rect};
use crate::internal::scratch::ScratchPool;
use crate::output::{InterleavedRgbWriter, OutputWriter};
use alloc::vec::Vec;

struct ComponentStripeEmitter<'plan, 'writer, 'scratch, W> {
    plan: &'plan PreparedDecodePlan,
    writer: &'writer mut W,
    scratch: OutputScratch<'scratch>,
}

impl<W: OutputWriter> StripeEmitter for ComponentStripeEmitter<'_, '_, '_, W> {
    #[inline]
    fn emit(&mut self, stripe: StripeEmit<'_>) -> Result<(), JpegError> {
        emit_stripe(self.plan, self.writer, &mut self.scratch, stripe)
    }
}

/// Emits plane 0 of each stripe as gray rows; the other planes are not read.
struct LumaStripeEmitter<'plan, 'writer, W> {
    plan: &'plan PreparedDecodePlan,
    writer: &'writer mut W,
}

impl<W: OutputWriter> StripeEmitter for LumaStripeEmitter<'_, '_, W> {
    #[inline]
    fn emit(&mut self, stripe: StripeEmit<'_>) -> Result<(), JpegError> {
        emit_stripe_luma(self.plan, self.writer, stripe)
    }
}

struct RgbStripeEmitter<'plan, 'writer, 'scratch, W> {
    plan: &'plan PreparedDecodePlan,
    backend: Backend,
    writer: &'writer mut W,
    scratch: RgbOutputScratch<'scratch>,
}

impl<W: OutputWriter + InterleavedRgbWriter> StripeEmitter for RgbStripeEmitter<'_, '_, '_, W> {
    #[inline]
    fn emit(&mut self, stripe: StripeEmit<'_>) -> Result<(), JpegError> {
        emit_stripe_rgb(
            self.plan,
            self.backend,
            self.writer,
            &mut self.scratch,
            stripe,
        )
    }
}

/// The MCU rows [`decode_scan_baseline_rgb`] (`interleaved_rgb`) or
/// [`decode_scan_baseline`] reads to decode `output_rect` at `downscale`.
pub(crate) fn baseline_decode_rows(
    plan: &PreparedDecodePlan,
    downscale: DownscaleFactor,
    output_rect: Rect,
    interleaved_rgb: bool,
) -> core::ops::Range<u32> {
    let mode = if interleaved_rgb {
        ScanOutputMode::InterleavedRgb
    } else {
        ScanOutputMode::ComponentRows
    };
    ScanSetup::new(plan, downscale, output_rect, mode).decode_rows()
}

pub(crate) fn decode_scan_baseline<W: OutputWriter>(
    plan: &PreparedDecodePlan,
    backend: Backend,
    scan_bytes: &[u8],
    pool: &mut ScratchPool,
    writer: &mut W,
    downscale: DownscaleFactor,
    output_rect: Rect,
) -> Result<Vec<Warning>, JpegError> {
    match plan.huffman_primary_width {
        HuffmanPrimaryWidth::Narrow8 => {
            decode_scan_baseline_with_entries::<NARROW_PRIMARY_ENTRIES, W>(
                plan,
                backend,
                scan_bytes,
                pool,
                writer,
                downscale,
                output_rect,
            )
        }
        HuffmanPrimaryWidth::Full12 => {
            decode_scan_baseline_with_entries::<FULL_PRIMARY_ENTRIES, W>(
                plan,
                backend,
                scan_bytes,
                pool,
                writer,
                downscale,
                output_rect,
            )
        }
    }
}

fn decode_scan_baseline_with_entries<const N: usize, W: OutputWriter>(
    plan: &PreparedDecodePlan,
    backend: Backend,
    scan_bytes: &[u8],
    pool: &mut ScratchPool,
    writer: &mut W,
    downscale: DownscaleFactor,
    output_rect: Rect,
) -> Result<Vec<Warning>, JpegError> {
    let setup = ScanSetup::new(plan, downscale, output_rect, ScanOutputMode::ComponentRows);
    setup.prepare_pool(plan, pool)?;
    let fancy_420 = uses_fancy_420_emit(plan, &setup.scaled);
    let ScratchPool {
        stripe_a,
        stripe_b,
        stripe_c,
        ycbcr_420_rows,
        ycbcr_generic_rows,
        rgb_generic_rows,
        ..
    } = pool;
    let scratch = match plan.color_space {
        ColorSpace::Grayscale => OutputScratch::Grayscale,
        ColorSpace::YCbCr if fancy_420 => OutputScratch::YCbCr420(ycbcr_420_rows),
        ColorSpace::YCbCr => OutputScratch::YCbCrGeneric(ycbcr_generic_rows),
        ColorSpace::Rgb | ColorSpace::Cmyk | ColorSpace::Ycck => {
            OutputScratch::RgbGeneric(rgb_generic_rows)
        }
    };
    let mut emitter = ComponentStripeEmitter {
        plan,
        writer,
        scratch,
    };
    decode_scan_rows::<N, _>(
        plan,
        backend,
        scan_bytes,
        downscale,
        setup,
        [stripe_a, stripe_b, stripe_c],
        &mut emitter,
    )
}

/// Decode the scan for a writer that takes only luma: `writer` receives the
/// rows [`decode_scan_baseline`] would pass as the Y rows of
/// `write_ycbcr_row`, through `write_gray_row`.
///
/// A YCbCr scan with a luma row kernel skips its chroma; every other scan
/// decodes as [`decode_scan_baseline`] does.
pub(crate) fn decode_scan_baseline_luma<W: OutputWriter>(
    plan: &PreparedDecodePlan,
    backend: Backend,
    scan_bytes: &[u8],
    pool: &mut ScratchPool,
    writer: &mut W,
    downscale: DownscaleFactor,
    output_rect: Rect,
) -> Result<Vec<Warning>, JpegError> {
    match plan.huffman_primary_width {
        HuffmanPrimaryWidth::Narrow8 => {
            decode_scan_baseline_luma_with_entries::<NARROW_PRIMARY_ENTRIES, W>(
                plan,
                backend,
                scan_bytes,
                pool,
                writer,
                downscale,
                output_rect,
            )
        }
        HuffmanPrimaryWidth::Full12 => {
            decode_scan_baseline_luma_with_entries::<FULL_PRIMARY_ENTRIES, W>(
                plan,
                backend,
                scan_bytes,
                pool,
                writer,
                downscale,
                output_rect,
            )
        }
    }
}

fn decode_scan_baseline_luma_with_entries<const N: usize, W: OutputWriter>(
    plan: &PreparedDecodePlan,
    backend: Backend,
    scan_bytes: &[u8],
    pool: &mut ScratchPool,
    writer: &mut W,
    downscale: DownscaleFactor,
    output_rect: Rect,
) -> Result<Vec<Warning>, JpegError> {
    let setup = ScanSetup::new(plan, downscale, output_rect, ScanOutputMode::LumaRows);
    if !setup.decodes_luma_only() {
        return decode_scan_baseline_with_entries::<N, W>(
            plan,
            backend,
            scan_bytes,
            pool,
            writer,
            downscale,
            output_rect,
        );
    }
    // The pool is sized as for a decode of every component, so a luma-only
    // decode meets the same memory limits.
    setup.prepare_pool(plan, pool)?;
    let ScratchPool {
        stripe_a,
        stripe_b,
        stripe_c,
        ..
    } = pool;
    let mut emitter = LumaStripeEmitter { plan, writer };
    decode_scan_rows::<N, _>(
        plan,
        backend,
        scan_bytes,
        downscale,
        setup,
        [stripe_a, stripe_b, stripe_c],
        &mut emitter,
    )
}

pub(crate) fn decode_scan_baseline_rgb<W: OutputWriter + InterleavedRgbWriter>(
    plan: &PreparedDecodePlan,
    backend: Backend,
    scan_bytes: &[u8],
    pool: &mut ScratchPool,
    writer: &mut W,
    downscale: DownscaleFactor,
    output_rect: Rect,
) -> Result<Vec<Warning>, JpegError> {
    match plan.huffman_primary_width {
        HuffmanPrimaryWidth::Narrow8 => {
            decode_scan_baseline_rgb_with_entries::<NARROW_PRIMARY_ENTRIES, W>(
                plan,
                backend,
                scan_bytes,
                pool,
                writer,
                downscale,
                output_rect,
            )
        }
        HuffmanPrimaryWidth::Full12 => {
            decode_scan_baseline_rgb_with_entries::<FULL_PRIMARY_ENTRIES, W>(
                plan,
                backend,
                scan_bytes,
                pool,
                writer,
                downscale,
                output_rect,
            )
        }
    }
}

fn decode_scan_baseline_rgb_with_entries<const N: usize, W: OutputWriter + InterleavedRgbWriter>(
    plan: &PreparedDecodePlan,
    backend: Backend,
    scan_bytes: &[u8],
    pool: &mut ScratchPool,
    writer: &mut W,
    downscale: DownscaleFactor,
    output_rect: Rect,
) -> Result<Vec<Warning>, JpegError> {
    let setup = ScanSetup::new(plan, downscale, output_rect, ScanOutputMode::InterleavedRgb);
    setup.prepare_pool(plan, pool)?;
    let fancy_420 = uses_fancy_420_emit(plan, &setup.scaled);
    let ScratchPool {
        stripe_a,
        stripe_b,
        stripe_c,
        ycbcr_generic_rows,
        rgb_generic_rows,
        ..
    } = pool;
    let scratch = match plan.color_space {
        ColorSpace::Grayscale => RgbOutputScratch::None,
        ColorSpace::YCbCr if fancy_420 => RgbOutputScratch::YCbCr420,
        ColorSpace::YCbCr => RgbOutputScratch::YCbCrGeneric(ycbcr_generic_rows),
        ColorSpace::Rgb | ColorSpace::Cmyk | ColorSpace::Ycck => {
            RgbOutputScratch::RgbGeneric(rgb_generic_rows)
        }
    };
    let mut emitter = RgbStripeEmitter {
        plan,
        backend,
        writer,
        scratch,
    };
    decode_scan_rows::<N, _>(
        plan,
        backend,
        scan_bytes,
        downscale,
        setup,
        [stripe_a, stripe_b, stripe_c],
        &mut emitter,
    )
}
