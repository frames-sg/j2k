// SPDX-License-Identifier: MIT OR Apache-2.0

//! Progressive coefficient rendering, upsampling, and row output.

use alloc::vec::Vec;
use core::ops::Range;

use crate::allocation::{checked_allocation_len, try_reserve_for_len_with_live_budget};
use crate::backend::Backend;
use crate::color::cmyk::four_component_row_to_rgb;
use crate::color::scaled_sampling::{ScaledComponent, ScaledSampling, Upsample};
use crate::color::upsample::{
    upsample_h1v2_fancy_row, upsample_h2v1_fancy_row, upsample_replicate_row,
};
use crate::entropy::block::clamp_i16;
use crate::entropy::ZIGZAG;
use crate::error::JpegError;
use crate::idct::downscale;
use crate::info::ColorSpace;
use crate::output::OutputWriter;

use super::allocation::{
    allocate_component_rings, checked_phase_capacity, ring_block_rows, ComponentRing,
    RING_BLOCK_ROWS,
};
use super::model::{
    PreparedProgressiveComponentPlan, PreparedProgressivePlan, ProgressiveDctBlocks,
    MAX_PROGRESSIVE_COMPONENTS,
};

/// How a decode samples its components, and which of them it writes.
#[derive(Clone, Copy)]
pub(super) struct RenderLayout<'a> {
    pub(super) scaled: &'a ScaledSampling,
    /// The output is the first output component alone, as gray rows. The
    /// other components get their rings and rows, so the decode meets the
    /// same memory limits, but none of their block rows is rendered.
    pub(super) luma_only: bool,
}

/// The output rows to write and the full output width.
pub(super) struct RenderRows {
    pub(super) rows: Range<u32>,
    pub(super) width: u32,
}

/// Renders the completed coefficients and writes output rows `rows.rows`.
///
/// Each component IDCTs its blocks at its reduced size (8, 4, 2 or 1 samples
/// per block side, as libjpeg-turbo chooses) one block row at a time, when
/// the output rows first read it, into a ring of its latest block rows. The
/// live bytes are those outside the decoder and those with the coefficients.
pub(super) fn render_progressive<W: OutputWriter>(
    plan: &PreparedProgressivePlan,
    backend: Backend,
    RenderLayout { scaled, luma_only }: RenderLayout<'_>,
    rows: RenderRows,
    coeffs: &ProgressiveDctBlocks,
    (external_live_bytes, coefficient_live_bytes): (usize, usize),
    writer: &mut W,
) -> Result<(), JpegError> {
    if coeffs.component_count() != plan.components.len() {
        return Err(JpegError::InternalInvariant {
            reason: "progressive coefficient/component count mismatch",
        });
    }
    let (mut rings, planned_image_bytes) =
        allocate_component_rings(plan, scaled, coefficient_live_bytes)?;
    // Whole-image rendering wrote rows with the component images live and
    // the coefficients released. The row phase keeps charging that, so its
    // limits and errors are unchanged.
    let image_live_bytes =
        checked_phase_capacity(external_live_bytes, planned_image_bytes, plan.scratch_bytes)?;
    let mut renderers: [Option<ComponentRenderer<'_>>; MAX_PROGRESSIVE_COMPONENTS] =
        [None, None, None, None];
    for (((index, component), ring), renderer) in plan
        .components
        .iter()
        .enumerate()
        .zip(rings.iter_mut())
        .zip(renderers.iter_mut())
    {
        let blocks = coeffs
            .component(index)
            .ok_or(JpegError::InternalInvariant {
                reason: "progressive coefficient/component count mismatch",
            })?;
        let geometry = scaled.component(index);
        let first_block_row = first_block_row_read(geometry, rows.rows.start as usize);
        *renderer = Some(ComponentRenderer {
            blocks,
            natural_quant: natural_order_quant(&component.quant),
            geometry,
            block_cols: component.block_cols as usize,
            ring_block_rows: ring_block_rows(component),
            ring,
            first_block_row,
            next_block_row: first_block_row,
        });
    }
    emit_rows(
        plan,
        backend,
        (rows, luma_only),
        renderers,
        image_live_bytes,
        writer,
    )
}

/// Quantization table (stored in zigzag order, T.81 B.2.4.1) permuted to the
/// natural order the coefficients are kept in.
pub(crate) fn natural_order_quant(quant: &[u16; 64]) -> [u16; 64] {
    let mut natural = [0u16; 64];
    for (&q, &natural_idx) in quant.iter().zip(&ZIGZAG) {
        natural[usize::from(natural_idx)] = q;
    }
    natural
}

/// Dequantize a natural-order block with a natural-order quant table; a
/// straight lane-wise loop the compiler vectorizes.
pub(crate) fn dequantize_block(coeffs: &[i32; 64], natural_quant: &[u16; 64], out: &mut [i16; 64]) {
    for ((out, &coeff), &q) in out.iter_mut().zip(coeffs).zip(natural_quant) {
        *out = clamp_i16(coeff.wrapping_mul(i32::from(q)));
    }
}

/// Copies a `size` by `size` block to column `x` of a band of `size` rows.
fn deposit_block(band: &mut [u8], stride: usize, x: usize, size: usize, block: &[u8]) {
    for row in 0..size {
        let dst = row * stride + x;
        let src = row * size;
        band[dst..dst + size].copy_from_slice(&block[src..src + size]);
    }
}

/// One component's coefficient blocks and the ring its block rows are
/// rendered into.
struct ComponentRenderer<'a> {
    blocks: &'a [[i32; 64]],
    natural_quant: [u16; 64],
    geometry: ScaledComponent,
    block_cols: usize,
    /// Block rows the ring holds.
    ring_block_rows: usize,
    ring: &'a mut ComponentRing,
    /// The first block row the output rows read; none before it is rendered.
    first_block_row: usize,
    /// The block row to render next.
    next_block_row: usize,
}

impl ComponentRenderer<'_> {
    /// Upsamples output row `y` of this component into `out`, first
    /// rendering the block rows it reads.
    fn emit_row(&mut self, backend: Backend, y: u32, out: &mut [u8]) {
        self.render_through(backend, last_sample_row_read(self.geometry, y as usize));
        upsample_component_row(backend, self, y, out);
    }

    /// Output row `y` of this component, as wide as `scratch`: the sample
    /// row itself when the component needs no upsampling, otherwise
    /// upsampled into `scratch`.
    fn output_row<'s>(&'s mut self, backend: Backend, y: u32, scratch: &'s mut [u8]) -> &'s [u8] {
        if self.geometry.upsample != Upsample::None {
            self.emit_row(backend, y, scratch);
            return scratch;
        }
        self.render_through(backend, y as usize);
        &self.row(y as usize)[..scratch.len()]
    }

    /// Renders block rows up to the one holding sample row `sample_y`.
    fn render_through(&mut self, backend: Backend, sample_y: usize) {
        let block_row = sample_y.min(self.last_row()) >> self.idct_shift();
        while self.next_block_row <= block_row {
            self.render_block_row(backend, self.next_block_row);
            self.next_block_row += 1;
        }
    }

    fn render_block_row(&mut self, backend: Backend, block_row: usize) {
        let idct_size = self.geometry.idct_size as usize;
        let stride = self.ring.stride;
        let first_row = ring_slot(block_row) * idct_size;
        let band = &mut self.ring.plane[first_row * stride..(first_row + idct_size) * stride];
        let row_start = block_row * self.block_cols;
        let row_blocks = &self.blocks[row_start..row_start + self.block_cols];
        let mut dequant = [0i16; 64];
        let mut pixels = [0u8; 64];
        let mut pixels_4x4 = [0u8; 16];
        let mut pixels_2x2 = [0u8; 4];
        for (bx, coefficients) in row_blocks.iter().enumerate() {
            dequantize_block(coefficients, &self.natural_quant, &mut dequant);
            let block: &[u8] = match idct_size {
                8 => {
                    backend.idct(&dequant, &mut pixels);
                    &pixels
                }
                4 => {
                    backend.idct_4x4(&dequant, &mut pixels_4x4);
                    &pixels_4x4
                }
                2 => {
                    backend.idct_2x2(&dequant, &mut pixels_2x2);
                    &pixels_2x2
                }
                _ => {
                    pixels[0] = downscale::idct_islow_1x1(&dequant);
                    &pixels[..1]
                }
            };
            deposit_block(band, stride, bx * idct_size, idct_size, block);
        }
    }

    fn last_row(&self) -> usize {
        self.geometry.height.saturating_sub(1) as usize
    }

    /// Block sides are 8, 4, 2 or 1 samples, so a shift divides by them.
    fn idct_shift(&self) -> u32 {
        self.geometry.idct_size.trailing_zeros()
    }

    /// Sample row `sample_y`, or the last row for rows past it.
    fn row(&self, sample_y: usize) -> &[u8] {
        let shift = self.idct_shift();
        let sample_y = sample_y.min(self.last_row());
        let block_row = sample_y >> shift;
        debug_assert!(
            block_row >= self.first_block_row
                && block_row < self.next_block_row
                && block_row + self.ring_block_rows >= self.next_block_row,
            "sample row {sample_y} is outside the rendered ring"
        );
        let ring_row = (ring_slot(block_row) << shift) | (sample_y & ((1 << shift) - 1));
        let row_start = ring_row * self.ring.stride;
        &self.ring.plane[row_start..row_start + self.geometry.width as usize]
    }
}

/// The ring slot of block row `block_row`. A ring smaller than
/// [`RING_BLOCK_ROWS`] holds every block row, each in its own slot.
fn ring_slot(block_row: usize) -> usize {
    block_row & (RING_BLOCK_ROWS - 1)
}

/// The block row holding the first sample row [`upsample_component_row`]
/// reads for output row `y`.
fn first_block_row_read(component: ScaledComponent, y: usize) -> usize {
    let sample_y = match component.upsample {
        Upsample::None | Upsample::FancyH2V1 => y,
        Upsample::FancyH2V2 | Upsample::FancyH1V2 => (y / 2).saturating_sub(1),
        Upsample::Replicate => y / component.v_ratio as usize,
    };
    sample_y.min(component.height.saturating_sub(1) as usize)
        >> component.idct_size.trailing_zeros()
}

/// The last sample row [`upsample_component_row`] reads for output row `y`.
fn last_sample_row_read(component: ScaledComponent, y: usize) -> usize {
    match component.upsample {
        Upsample::None | Upsample::FancyH2V1 => y,
        Upsample::FancyH2V2 | Upsample::FancyH1V2 => y / 2 + 1,
        Upsample::Replicate => y / component.v_ratio as usize,
    }
}

/// Upsamples the components to the (scaled) output grid row by row; with
/// `luma_only`, the first output component alone.
fn emit_rows<W: OutputWriter>(
    plan: &PreparedProgressivePlan,
    backend: Backend,
    (RenderRows { rows, width }, luma_only): (RenderRows, bool),
    renderers: [Option<ComponentRenderer<'_>>; MAX_PROGRESSIVE_COMPONENTS],
    image_live_bytes: usize,
    writer: &mut W,
) -> Result<(), JpegError> {
    let width_usize = width as usize;
    let [first_renderer, second_renderer, third_renderer, fourth_renderer] = renderers;
    if plan.components.len() == 1 {
        let renderer = first_renderer.ok_or(JpegError::InternalInvariant {
            reason: "progressive grayscale render has no component image",
        })?;
        let rows = RenderRows { rows, width };
        return emit_gray_rows(plan, backend, rows, renderer, image_live_bytes, writer);
    }

    let four_component = matches!(plan.color_space, ColorSpace::Cmyk | ColorSpace::Ycck);
    let first = component_slot(plan, 0)?;
    let second = component_slot(plan, 1)?;
    let third = component_slot(plan, 2)?;
    let fourth = if four_component {
        Some(component_slot(plan, 3)?)
    } else {
        None
    };
    let row_count = if four_component { 4 } else { 3 };
    let row_bytes = checked_allocation_len::<u8>(width_usize, row_count)?;
    checked_phase_capacity(image_live_bytes, row_bytes, plan.scratch_bytes)?;
    let mut live_bytes = image_live_bytes;
    let mut row = || -> Result<Vec<u8>, JpegError> {
        let mut row = Vec::new();
        try_reserve_for_len_with_live_budget(
            &mut row,
            width_usize,
            &mut live_bytes,
            plan.scratch_bytes,
        )?;
        row.resize(width_usize, 0u8);
        Ok(row)
    };
    let mut a = row()?;
    let mut b = row()?;
    let mut c = row()?;
    let mut k = if four_component { row()? } else { Vec::new() };

    let mut by_slot = [
        first_renderer,
        second_renderer,
        third_renderer,
        fourth_renderer,
    ];
    let mut take = |slot: usize| {
        by_slot
            .get_mut(slot)
            .and_then(Option::take)
            .ok_or(JpegError::InternalInvariant {
                reason: "progressive output component has no component image",
            })
    };
    let mut first = take(first)?;
    if luma_only {
        for y in rows {
            writer.write_gray_row(y, first.output_row(backend, y, &mut a))?;
        }
        return Ok(());
    }
    let mut second = take(second)?;
    let mut third = take(third)?;
    let mut fourth = fourth.map(take).transpose()?;
    for y in rows {
        if let Some(fourth) = fourth.as_mut() {
            // The CMYK and YCCK conversion rewrites the rows in place.
            first.emit_row(backend, y, &mut a);
            second.emit_row(backend, y, &mut b);
            third.emit_row(backend, y, &mut c);
            fourth.emit_row(backend, y, &mut k);
            four_component_row_to_rgb(
                plan.color_space == ColorSpace::Ycck,
                &mut a,
                &mut b,
                &mut c,
                &k,
            );
            writer.write_rgb_row(y, &a, &b, &c)?;
            continue;
        }
        let a_row = first.output_row(backend, y, &mut a);
        let b_row = second.output_row(backend, y, &mut b);
        let c_row = third.output_row(backend, y, &mut c);
        match plan.color_space {
            ColorSpace::YCbCr => writer.write_ycbcr_row(y, a_row, b_row, c_row)?,
            ColorSpace::Rgb => writer.write_rgb_row(y, a_row, b_row, c_row)?,
            ColorSpace::Grayscale => writer.write_gray_row(y, a_row)?,
            ColorSpace::Cmyk | ColorSpace::Ycck => {
                return Err(JpegError::InternalInvariant {
                    reason: "four-component progressive output without a fourth component",
                });
            }
        }
    }

    Ok(())
}

/// Writes the rows of a single-component image.
fn emit_gray_rows<W: OutputWriter>(
    plan: &PreparedProgressivePlan,
    backend: Backend,
    RenderRows { rows, width }: RenderRows,
    mut renderer: ComponentRenderer<'_>,
    image_live_bytes: usize,
    writer: &mut W,
) -> Result<(), JpegError> {
    let width = width as usize;
    checked_phase_capacity(image_live_bytes, width, plan.scratch_bytes)?;
    let mut live_bytes = image_live_bytes;
    let mut gray = Vec::new();
    try_reserve_for_len_with_live_budget(&mut gray, width, &mut live_bytes, plan.scratch_bytes)?;
    gray.resize(width, 0u8);
    for y in rows {
        writer.write_gray_row(y, renderer.output_row(backend, y, &mut gray))?;
    }
    Ok(())
}

fn component_slot(plan: &PreparedProgressivePlan, output_index: usize) -> Result<usize, JpegError> {
    plan.components
        .iter()
        .position(|component: &PreparedProgressiveComponentPlan| {
            component.output_index == output_index
        })
        .ok_or(JpegError::UnsupportedColorSpace {
            color_space: plan.color_space,
        })
}

/// Emits output row `y` of one component with libjpeg-turbo's upsampler for
/// it; rows past the component's last sample row replicate that row.
fn upsample_component_row(
    backend: Backend,
    renderer: &ComponentRenderer<'_>,
    y: u32,
    out: &mut [u8],
) {
    let component = renderer.geometry;
    let row = |sample_y: usize| renderer.row(sample_y);
    let y = y as usize;
    match component.upsample {
        Upsample::None => out.copy_from_slice(&row(y)[..out.len()]),
        Upsample::FancyH2V1 => upsample_h2v1_fancy_row(row(y), out.len(), out),
        Upsample::FancyH2V2 => {
            let sample_y = y / 2;
            let rows = [
                row(sample_y.saturating_sub(1)),
                row(sample_y),
                row(sample_y + 1),
            ];
            backend.upsample_h2v2_fancy_row(rows, out.len(), y % 2 == 1, out);
        }
        Upsample::FancyH1V2 => {
            let sample_y = y / 2;
            upsample_h1v2_fancy_row(
                row(sample_y.saturating_sub(1)),
                row(sample_y),
                row(sample_y + 1),
                out.len(),
                y % 2 == 1,
                out,
            );
        }
        Upsample::Replicate => {
            let samples = row(y / component.v_ratio as usize);
            upsample_replicate_row(samples, component.h_ratio as usize, out);
        }
    }
}
