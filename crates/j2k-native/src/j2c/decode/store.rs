// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;
use core::ops::Range;

use super::super::codestream::WaveletTransform;
use super::{
    bail, mct, ColorError, ComponentData, ComponentInfo, ComponentTile, DecodingError,
    DecompositionStorage, Header, HtCodeBlockDecoder, J2kStoreComponentJob, OutputRegion,
    ResolutionTile, Result, Tile, TileDecodeContext,
};
use crate::j2c::build::CoefficientLayout;
use crate::j2c::idwt::{copy_values_from_bits, values_from_bits, IdwtPlacement, LastLevel};
use crate::j2c::mct::SampleShift;
use crate::j2c::rect::IntRect;
use crate::j2c::roi::{output_grid_offset, output_region_rect};
use crate::j2c::MAX_F32_PLANE_PRECISION;
use crate::math::SIMD_WIDTH;

mod upsample;

pub(super) fn apply_sign_shift_after_mct(
    tile_ctx: &mut TileDecodeContext,
    component_infos: &[ComponentInfo],
) {
    let round_irreversible_output = tile_ctx.round_irreversible_output;
    for (channel_data, component_info) in tile_ctx
        .channel_data
        .iter_mut()
        .zip(component_infos)
        .skip(3)
    {
        if let Some(samples) = channel_data.integer_container.as_mut() {
            let addend = component_info.unsigned_level_shift_i64();
            for sample in samples {
                *sample += addend;
            }
        } else {
            let addend = component_info.unsigned_level_shift();
            SampleShift::for_component(addend, component_info, round_irreversible_output)
                .apply(&mut channel_data.container);
        }
    }
}

/// Hand an exact-integer decode's samples to the `f32` planes when every
/// component fits one, as every consumer of such images reads them.
///
/// Reversible samples too deep for the `f32` transforms decode with
/// integers, but at 24 bits and fewer the finished samples are whole numbers
/// an `f32` holds, so the conversion is exact. A corrupt stream's values
/// outside the component's range round here and clamp wherever they are
/// packed. Images with a component past 24 bits keep their integer planes.
#[expect(
    clippy::cast_precision_loss,
    reason = "finished samples of at most 24 bits are whole numbers f32 holds"
)]
pub(super) fn publish_exact_planes_as_floats(tile_ctx: &mut TileDecodeContext) -> Result<()> {
    let planes = &mut tile_ctx.channel_data;
    if planes.iter().all(|plane| plane.integer_container.is_none())
        || planes
            .iter()
            .any(|plane| plane.bit_depth > MAX_F32_PLANE_PRECISION)
    {
        return Ok(());
    }
    for plane in planes {
        let Some(integers) = plane.integer_container.take() else {
            bail!(DecodingError::IncompletePlaneStore);
        };
        if plane.container.truncated().len() != integers.len() {
            bail!(DecodingError::IncompletePlaneStore);
        }
        for (float, integer) in plane.container.iter_mut().zip(&integers) {
            *float = *integer as f32;
        }
    }
    Ok(())
}

/// The inverse MCT, and the shift of the components after the first three,
/// of each tile with an MCT, over the plane samples the tile stored, each
/// with the tile's own components. For images whose tiles differ in the MCT
/// or in their wavelets, which one transform of the whole planes would get
/// wrong.
pub(super) fn apply_inverse_mct_per_tile(
    tile_ctx: &mut TileDecodeContext,
    header: &Header<'_>,
    tiles: &[Tile<'_>],
) -> Result<()> {
    if tile_ctx
        .channel_data
        .iter()
        .any(|plane| plane.integer_container.is_some())
        || header.component_infos.iter().any(|info| {
            (
                info.size_info.horizontal_resolution,
                info.size_info.vertical_resolution,
            ) != (1, 1)
        })
    {
        bail!(DecodingError::UnsupportedFeature(
            "tiles that differ in their multi-component transform need 1x1 sampled float components"
        ));
    }
    let (plane_rect, stride) = plane_rect_and_stride(header, tile_ctx);
    let round_irreversible_output = tile_ctx.round_irreversible_output;
    // The wide samples are read here once; the decode keeps none of them.
    let exact_rct_tiles = core::mem::take(&mut tile_ctx.exact_rct_tiles);
    let [first, second, third, extra @ ..] = &mut tile_ctx.channel_data[..] else {
        // As `mct::apply_inverse` treats an MCT of fewer than three planes.
        if header.strict {
            bail!(ColorError::Mct);
        }
        return Ok(());
    };
    for tile in tiles.iter().filter(|tile| tile.mct) {
        let infos = &tile.component_infos;
        let transform = infos[0].wavelet_transform();
        if infos[1].wavelet_transform() != transform || infos[2].wavelet_transform() != transform {
            bail!(ColorError::Mct);
        }
        let rect = mct_tile_rect(tile, header, plane_rect)?;
        if rect.is_empty() {
            continue;
        }
        let exact = exact_rct_tiles.iter().find(|exact| exact.tile == tile.idx);
        let width = rect.width() as usize;
        for (index, y) in (rect.y0..rect.y1).enumerate() {
            let start = (y - plane_rect.y0) as usize * stride + (rect.x0 - plane_rect.x0) as usize;
            let row = start..start + width;
            let rows = (
                plane_row(first, &row)?,
                plane_row(second, &row)?,
                plane_row(third, &row)?,
            );
            if let Some(exact) = exact {
                let wide = index * width..(index + 1) * width;
                mct::apply_inverse_rct_rows_exact(infos, rows, exact.wide_rows(&wide)?);
            } else {
                mct::apply_inverse_rows(infos, round_irreversible_output, rows);
            }
            for (plane, info) in extra.iter_mut().zip(&infos[3..]) {
                SampleShift::for_component(
                    info.unsigned_level_shift(),
                    info,
                    round_irreversible_output,
                )
                .apply(plane_row(plane, &row)?);
            }
        }
    }
    Ok(())
}

/// The rectangle of the component planes on the reference grid, and their
/// row stride: the image, or the region a region decode holds.
pub(super) fn plane_rect_and_stride(
    header: &Header<'_>,
    tile_ctx: &TileDecodeContext,
) -> (IntRect, usize) {
    tile_ctx.output_region.map_or_else(
        || {
            let (x, y) = output_grid_offset(&header.size_data);
            let (width, height) = (
                header.size_data.image_width(),
                header.size_data.image_height(),
            );
            (IntRect::from_xywh(x, y, width, height), width as usize)
        },
        |region| {
            (
                output_region_rect(&header.size_data, region),
                region.width as usize,
            )
        },
    )
}

/// The samples of `tile` within `plane_rect` that its inverse MCT
/// transforms, those of its first component at the decoded resolution.
pub(super) fn mct_tile_rect(
    tile: &Tile<'_>,
    header: &Header<'_>,
    plane_rect: IntRect,
) -> Result<IntRect> {
    let info = &tile.component_infos[0];
    let resolution = info
        .num_resolution_levels()
        .checked_sub(1)
        .and_then(|levels| levels.checked_sub(header.skipped_resolution_levels))
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    Ok(
        ResolutionTile::new(ComponentTile::new(tile, info), resolution)
            .rect
            .intersect(plane_rect),
    )
}

/// Transform one row of each component of `tile` as a region decode's
/// planes are transformed after the streamed IDWT writes them, with the
/// tile's own components: the level shift and rounding `store` applies, and
/// with an inverse MCT, the transform of the first three components and the
/// shift after it, as in [`apply_inverse_mct_per_tile`].
#[cfg(feature = "parallel")]
pub(super) fn transform_streamed_rows(
    tile: &Tile<'_>,
    round_irreversible_output: bool,
    rows: &mut [&mut [f32]],
) -> Result<()> {
    transform_streamed_rows_shifted(tile, round_irreversible_output, rows, &[])
}

/// [`transform_streamed_rows`] for rows of which those `shifted` marks
/// already hold their level shift, which their IDWT added (see
/// `LineReconstruction::set_level_shift`): only a tile without an inverse
/// MCT has them.
pub(super) fn transform_streamed_rows_shifted(
    tile: &Tile<'_>,
    round_irreversible_output: bool,
    rows: &mut [&mut [f32]],
    shifted: &[bool],
) -> Result<()> {
    if !tile.mct {
        for (index, (row, component_info)) in rows.iter_mut().zip(&tile.component_infos).enumerate()
        {
            if shifted.get(index).copied().unwrap_or(false) {
                continue;
            }
            SampleShift::for_component(
                component_info.unsigned_level_shift(),
                component_info,
                round_irreversible_output,
            )
            .apply(row);
        }
        return Ok(());
    }
    if shifted.contains(&true) {
        bail!(DecodingError::CodeBlockDecodeFailure);
    }
    let [r, g, b, extra @ ..] = rows else {
        bail!(DecodingError::CodeBlockDecodeFailure);
    };
    super::mct::apply_inverse_rows(
        &tile.component_infos,
        round_irreversible_output,
        (&mut **r, &mut **g, &mut **b),
    );
    for (row, component_info) in extra.iter_mut().zip(&tile.component_infos[3..]) {
        SampleShift::for_component(
            component_info.unsigned_level_shift(),
            component_info,
            round_irreversible_output,
        )
        .apply(row);
    }
    Ok(())
}

/// [`transform_streamed_rows`] for a tile with an inverse RCT whose rows'
/// bounds don't show the `f32` transform exact: the transform in integers,
/// from `integers` where a component's last level runs in integers, else
/// from its row, which holds integers `f32` holds.
pub(super) fn transform_streamed_rows_exact(
    tile: &Tile<'_>,
    round_irreversible_output: bool,
    rows: &mut [&mut [f32]],
    integers: &[Option<&[i32]>],
) -> Result<()> {
    let ([r, g, b, extra @ ..], [r_wide, g_wide, b_wide, ..]) = (rows, integers) else {
        bail!(DecodingError::CodeBlockDecodeFailure);
    };
    if !tile.mct {
        bail!(DecodingError::CodeBlockDecodeFailure);
    }
    super::mct::apply_inverse_rct_rows_exact(
        &tile.component_infos,
        (&mut **r, &mut **g, &mut **b),
        [*r_wide, *g_wide, *b_wide],
    );
    for (row, component_info) in extra.iter_mut().zip(&tile.component_infos[3..]) {
        SampleShift::for_component(
            component_info.unsigned_level_shift(),
            component_info,
            round_irreversible_output,
        )
        .apply(row);
    }
    Ok(())
}

/// [`transform_streamed_rows`] for one row of each component of a checked
/// tile's batch, where the rows `held` marks hold their integers as bits
/// (see `reversible_exact::store_integer_bits`). With `exact`, the inverse
/// RCT runs in integers from them; otherwise, and for components after the
/// first three, they are rounded to `f32` first.
#[cfg(feature = "parallel")]
pub(super) fn transform_streamed_rows_held(
    tile: &Tile<'_>,
    round_irreversible_output: bool,
    rows: &mut [&mut [f32]],
    (held, exact): (&[bool], bool),
) -> Result<()> {
    if !exact {
        for (row, _) in rows.iter_mut().zip(held).filter(|(_, held)| **held) {
            super::reversible_exact::round_integer_bits(row);
        }
        return transform_streamed_rows(tile, round_irreversible_output, rows);
    }
    let ([r, g, b, extra @ ..], [r_held, g_held, b_held, extra_held @ ..]) = (rows, held) else {
        bail!(DecodingError::CodeBlockDecodeFailure);
    };
    if !tile.mct {
        bail!(DecodingError::CodeBlockDecodeFailure);
    }
    super::mct::apply_inverse_rct_rows_exact_held(
        &tile.component_infos,
        (&mut **r, &mut **g, &mut **b),
        [*r_held, *g_held, *b_held],
    );
    for ((row, component_info), held) in extra
        .iter_mut()
        .zip(&tile.component_infos[3..])
        .zip(extra_held)
    {
        if *held {
            super::reversible_exact::round_integer_bits(row);
        }
        SampleShift::for_component(
            component_info.unsigned_level_shift(),
            component_info,
            round_irreversible_output,
        )
        .apply(row);
    }
    Ok(())
}

fn plane_row<'p>(plane: &'p mut ComponentData, row: &Range<usize>) -> Result<&'p mut [f32]> {
    Ok(plane
        .container
        .get_mut(row.clone())
        .ok_or(DecodingError::CodeBlockDecodeFailure)?)
}

#[expect(
    clippy::too_many_lines,
    reason = "the ordered JPEG 2000 state machine stays cohesive to preserve marker, packet, pass, and sample order"
)]
pub(super) fn store<'a>(
    tile: &'a Tile<'a>,
    header: &Header<'_>,
    tile_ctx: &mut TileDecodeContext,
    component_info: &ComponentInfo,
    component_idx: usize,
    backend: &mut Option<&mut dyn HtCodeBlockDecoder>,
    parallel: bool,
) -> Result<()> {
    // Whether an IDWT in `i32` lanes left its samples as bits, which only
    // this store of its output reads.
    let mut bits = core::mem::take(&mut tile_ctx.idwt_output.bits);
    if tile_ctx.channel_data[component_idx]
        .integer_container
        .is_some()
    {
        if bits {
            // The lanes don't run on the integer path.
            bail!(DecodingError::CodeBlockDecodeFailure);
        }
        return store_i64(tile, header, tile_ctx, component_info, component_idx);
    }

    let round_irreversible_output = tile_ctx.round_irreversible_output && !tile.mct;
    let channel_data = &mut tile_ctx.channel_data[component_idx];
    let idwt_output = &mut tile_ctx.idwt_output;

    let component_tile = ComponentTile::new(tile, component_info);
    let resolution_tile = ResolutionTile::new(
        component_tile,
        component_info.num_resolution_levels() - 1 - header.skipped_resolution_levels,
    );

    let sign_shift = if tile.mct {
        0.0
    } else {
        component_info.unsigned_level_shift()
    };

    let (scale_x, scale_y) = (
        component_info.size_info.horizontal_resolution,
        component_info.size_info.vertical_resolution,
    );
    // The copy of whole rows below turns bits into values as it copies,
    // with the level shift; every other store takes values.
    if bits
        && (tile_ctx.output_region.is_some() || (scale_x, scale_y) != (1, 1) || backend.is_some())
    {
        values_from_bits(&mut idwt_output.coefficients, 0.0);
        bits = false;
    }

    let (image_x_offset, image_y_offset) = output_grid_offset(&header.size_data);

    if let Some(output_region) = tile_ctx.output_region {
        store_region(
            tile,
            header,
            tile_ctx,
            component_info,
            component_idx,
            output_region,
            backend,
            sign_shift,
            round_irreversible_output,
        )?;
        return Ok(());
    }

    if scale_x == 1 && scale_y == 1 {
        let source_x = image_x_offset.saturating_sub(idwt_output.rect.x0);
        let source_y = image_y_offset.saturating_sub(idwt_output.rect.y0);
        let copy_width = resolution_tile
            .rect
            .width()
            .min(idwt_output.rect.width().saturating_sub(source_x));
        let copy_height = resolution_tile
            .rect
            .height()
            .min(idwt_output.rect.height().saturating_sub(source_y));
        let output_x = resolution_tile.rect.x0.saturating_sub(image_x_offset);
        let output_y = resolution_tile.rect.y0.saturating_sub(image_y_offset);
        // A tile narrower or shorter than the reduction factor can have no
        // samples at a reduced resolution.
        if copy_width == 0 || copy_height == 0 {
            return Ok(());
        }

        let handled = if !round_irreversible_output || !component_info.has_fractional_samples() {
            if let Some(backend) = backend.as_deref_mut() {
                backend.decode_store_component(J2kStoreComponentJob {
                    input: &idwt_output.coefficients,
                    input_width: idwt_output.rect.width(),
                    source_x,
                    source_y,
                    copy_width,
                    copy_height,
                    output: &mut channel_data.container,
                    output_width: header.size_data.image_width(),
                    output_x,
                    output_y,
                    addend: sign_shift,
                })?
            } else {
                false
            }
        } else {
            false
        };

        if handled {
            return Ok(());
        }

        // If no sub-sampling, use a fast path where we copy rows of coefficients
        // at once.

        // The rect of the IDWT output corresponds to the rect of the highest
        // decomposition level of the tile, which is usually not 1:1 aligned
        // with the actual tile rectangle. We also need to account for the
        // offset of the reference grid.

        let skip_x = image_x_offset.saturating_sub(idwt_output.rect.x0) as usize;
        let skip_y = image_y_offset.saturating_sub(idwt_output.rect.y0) as usize;
        let output_x = resolution_tile.rect.x0.saturating_sub(image_x_offset) as usize;
        let output_y = resolution_tile.rect.y0.saturating_sub(image_y_offset) as usize;
        let input_width = idwt_output.rect.width() as usize;
        let input_rows = idwt_output.rect.height() as usize;
        let output_width = header.size_data.image_width() as usize;
        // The level shift is applied while copying: one pass instead of a
        // shift over the whole IDWT output followed by a copy. If the final
        // IDWT level already fused the shift into each strip, `store` only
        // needs to move or copy the shifted samples.
        let shift = if idwt_output.shift_applied {
            SampleShift::Copy
        } else {
            SampleShift::for_component(sign_shift, component_info, round_irreversible_output)
        };
        // An unshifted whole-plane copy is a buffer swap: the IDWT output
        // becomes the plane, and the plane's allocation the next IDWT output.
        // Bits become values in place first.
        if matches!(shift, SampleShift::Copy)
            && (skip_x, skip_y, output_x, output_y) == (0, 0, 0, 0)
            && input_width == output_width
        {
            if bits {
                values_from_bits(&mut idwt_output.coefficients, 0.0);
                bits = false;
            }
            if channel_data
                .container
                .swap_samples(&mut idwt_output.coefficients)
            {
                #[cfg(test)]
                {
                    tile_ctx.debug_counters.swapped_planes += 1;
                }
                tile_ctx.stored_plane_samples = tile_ctx
                    .stored_plane_samples
                    .saturating_add(channel_data.container.truncated().len());
                return Ok(());
            }
        }
        // Each row returns the samples it wrote, so a reused plane's coverage
        // is counted from what was actually stored.
        let copy_row = |input_row: &[f32], output_row: &mut [f32]| {
            let input_row = &input_row[skip_x..];
            let output_row = &mut output_row[output_x..][..input_row.len()];
            if bits {
                copy_values_from_bits(input_row, output_row, sign_shift);
            } else {
                shift.copy(input_row, output_row);
            }
            output_row.len()
        };
        #[cfg(feature = "parallel")]
        if parallel && input_width * input_rows >= PARALLEL_STORE_SAMPLES {
            use rayon::prelude::*;
            let stored = idwt_output
                .coefficients
                .par_chunks_exact(input_width)
                .skip(skip_y)
                .take(input_rows)
                .zip(
                    channel_data
                        .container
                        .par_chunks_exact_mut(output_width)
                        .skip(output_y),
                )
                .with_min_len(16)
                .map(|(input_row, output_row)| copy_row(input_row, output_row))
                .sum::<usize>();
            tile_ctx.stored_plane_samples = tile_ctx.stored_plane_samples.saturating_add(stored);
            return Ok(());
        }
        #[cfg(not(feature = "parallel"))]
        let _ = parallel;

        let stored = idwt_output
            .coefficients
            .chunks_exact(input_width)
            .skip(skip_y)
            .take(input_rows)
            .zip(
                channel_data
                    .container
                    .chunks_exact_mut(output_width)
                    .skip(output_y),
            )
            .map(|(input_row, output_row)| copy_row(input_row, output_row))
            .sum::<usize>();
        tile_ctx.stored_plane_samples = tile_ctx.stored_plane_samples.saturating_add(stored);
    } else {
        SampleShift::for_component(sign_shift, component_info, round_irreversible_output)
            .apply(&mut idwt_output.coefficients);
        let image_width = header.size_data.image_width();
        let image_height = header.size_data.image_height();

        let x_shrink_factor = header.size_data.x_shrink_factor;
        let y_shrink_factor = header.size_data.y_shrink_factor;

        let (x_offset, y_offset) = output_grid_offset(&header.size_data);

        // Coefficients use the reconstructed resolution grid, which may be
        // reduced or clipped relative to the full component tile.
        let sample_rect = resolution_tile.rect.intersect(idwt_output.rect);
        if x_shrink_factor == 1 && y_shrink_factor == 1 {
            upsample::place_subsampled(
                &upsample::SubsampledPlacement {
                    input: &idwt_output.coefficients,
                    input_stride: idwt_output.rect.width() as usize,
                    component_origin: (idwt_output.rect.x0, idwt_output.rect.y0),
                    columns: sample_rect.x0..sample_rect.x1,
                    rows: sample_rect.y0..sample_rect.y1,
                    scale: (u32::from(scale_x), u32::from(scale_y)),
                    image_size: (image_width, image_height),
                    image_offset: (x_offset, y_offset),
                },
                &mut channel_data.container,
            );
            return Ok(());
        }

        for y in sample_rect.y0..sample_rect.y1 {
            let relative_y = (y - idwt_output.rect.y0) as usize;
            let reference_grid_y = (u32::from(scale_y) * y) / y_shrink_factor;

            for x in sample_rect.x0..sample_rect.x1 {
                let relative_x = (x - idwt_output.rect.x0) as usize;
                let reference_grid_x = (u32::from(scale_x) * x) / x_shrink_factor;

                let sample = idwt_output.coefficients
                    [relative_y * idwt_output.rect.width() as usize + relative_x];

                for x_position in u32::max(reference_grid_x, x_offset)
                    ..u32::min(
                        reference_grid_x + u32::from(scale_x),
                        image_width + x_offset,
                    )
                {
                    for y_position in u32::max(reference_grid_y, y_offset)
                        ..u32::min(
                            reference_grid_y + u32::from(scale_y),
                            image_height + y_offset,
                        )
                    {
                        let pos = (y_position - y_offset) as usize * image_width as usize
                            + (x_position - x_offset) as usize;

                        channel_data.container[pos] = sample;
                    }
                }
            }
        }
    }

    Ok(())
}

/// The last IDWT level a single-component decode can leave to the native
/// sample pack, or `None` to store samples. The tile must cover the whole
/// image with one component of at most 16 bits at full resolution, ending in
/// a banded level of at least two whose sub-bands are packed as built.
fn fused_gray_last_level(
    tile: &Tile<'_>,
    header: &Header<'_>,
    tile_ctx: &TileDecodeContext,
    storage: &DecompositionStorage<'_>,
) -> Option<LastLevel> {
    let (x0, y0) = output_grid_offset(&header.size_data);
    let (width, height) = (
        header.size_data.image_width(),
        header.size_data.image_height(),
    );
    let image = IntRect::from_xywh(x0, y0, width, height);
    let info = header.component_infos.first()?;
    let channel = tile_ctx.channel_data.first()?;
    let transform = tile.component_infos.first()?.wavelet_transform();
    let decompositions = storage.tile_decompositions.first()?.decompositions.clone();
    let decompositions = &storage.decompositions[decompositions];
    let last = decompositions
        .last()
        .filter(|_| decompositions.len() >= 2)?;
    let size = &info.size_info;
    let bands = last.sub_bands.map(|band| &storage.sub_bands[band]);
    let plane_len = tile_ctx
        .deferred_plane
        .unwrap_or_else(|| channel.container.truncated().len());
    if !(1..=16).contains(&size.precision)
        || (size.horizontal_resolution, size.vertical_resolution) != (1, 1)
        || channel.integer_container.is_some()
        || plane_len != storage.coefficients.len()
        || last.rect != image
        || bands.iter().any(|band| band.storage_rect != band.rect)
    {
        return None;
    }
    let bands = bands.map(|band| (band.rect, band.coefficients.clone()));
    LastLevel::new(last.rect, bands, transform)
}

/// The last IDWT level a decode can leave to its pack, or `None` to store
/// samples: the RGB8 pack with its deferred MCT, or the native sample pack of
/// a single component (see [`fused_gray_last_level`]). For the RGB8 pack the
/// tile must cover the whole image with three 8-bit components at full
/// resolution that share one transform, each ending in a banded level of at
/// least two whose sub-bands are packed as built. Either way each coefficient
/// buffer must hold enough capacity for SIMD tail padding, so that
/// [`store_last_level_bands`] can swap one for the other.
pub(super) fn fused_last_level(
    tile: &Tile<'_>,
    header: &Header<'_>,
    tile_ctx: &TileDecodeContext,
    storage: &DecompositionStorage<'_>,
    hooked: bool,
    parallel: bool,
) -> Option<LastLevel> {
    #[cfg(test)]
    if tile_ctx.staged_rgb8_pack {
        return None;
    }
    if hooked
        || tile_ctx.output_region.is_some()
        || storage.exact_integer_decode
        || storage.roi_plan.is_some()
        || storage.coefficient_layout != CoefficientLayout::Component
        || header.skipped_resolution_levels != 0
        || storage
            .coefficients
            .len()
            .checked_next_multiple_of(SIMD_WIDTH)
            .is_none_or(|padded| storage.coefficients.capacity() < padded)
    {
        return None;
    }
    if tile_ctx.defer_native_last_level
        && !tile.mct
        && header.component_infos.len() == 1
        && tile_ctx.channel_data.len() == 1
    {
        return fused_gray_last_level(tile, header, tile_ctx, storage);
    }
    let native_rgb = tile_ctx.defer_native_last_level;
    if (!native_rgb && (!tile_ctx.defer_mct || !tile.mct))
        || header.component_infos.len() != 3
        || tile_ctx.channel_data.len() != 3
    {
        return None;
    }
    let first = &header.component_infos[0];
    if native_rgb
        && (header.size_data.num_x_tiles() != 1
            || header.size_data.num_y_tiles() != 1
            || first.wavelet_transform() != WaveletTransform::Reversible53
            || !(1..=16).contains(&first.size_info.precision)
            || (first.size_info.signed && first.size_info.precision <= 8))
    {
        return None;
    }
    let (x0, y0) = output_grid_offset(&header.size_data);
    let (width, height) = (
        header.size_data.image_width(),
        header.size_data.image_height(),
    );
    let image = IntRect::from_xywh(x0, y0, width, height);
    let transform = header.component_infos[0].wavelet_transform();
    let mut level = None;
    let components = header.component_infos.iter().zip(&tile_ctx.channel_data);
    for (idx, (info, channel)) in components.enumerate() {
        let decompositions = storage.tile_decompositions.get(idx)?.decompositions.clone();
        let decompositions = &storage.decompositions[decompositions];
        let last = decompositions
            .last()
            .filter(|_| decompositions.len() >= 2)?;
        let size = &info.size_info;
        let bands = last.sub_bands.map(|band| &storage.sub_bands[band]);
        let plane_len = match tile_ctx.deferred_plane {
            Some(samples) if idx == 2 => samples,
            _ => channel.container.truncated().len(),
        };
        if (native_rgb
            && (size.precision, size.signed) != (first.size_info.precision, first.size_info.signed))
            || (!native_rgb && size.precision != 8)
            || (size.horizontal_resolution, size.vertical_resolution) != (1, 1)
            || info.wavelet_transform() != transform
            || tile.component_infos.get(idx)?.wavelet_transform() != transform
            || channel.integer_container.is_some()
            || plane_len != storage.coefficients.len()
            || last.rect != image
            || bands.iter().any(|band| band.storage_rect != band.rect)
        {
            return None;
        }
        let bands = bands.map(|band| (band.rect, band.coefficients.clone()));
        let candidate = LastLevel::new(last.rect, bands, transform)?;
        if level.is_some_and(|level| level != candidate) {
            return None;
        }
        level = Some(candidate);
    }
    level.filter(|last| !native_rgb || last.native_rgb_scratch_fits(parallel))
}

/// Store the finest high bands in their component plane. Component zero's
/// LL stays in the IDWT output; each later component reconstructs its LL
/// straight into the previous plane's consumed coarse-coefficient prefix.
pub(super) fn store_last_level_bands(
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'_>,
    component_idx: usize,
    level: &LastLevel,
) -> Result<()> {
    let ll_rect = level.ll_rect();
    let ll_len = ll_rect.width() as usize * ll_rect.height() as usize;
    if tile_ctx.idwt_output.rect != ll_rect || tile_ctx.idwt_output.coefficients.len() != ll_len {
        bail!(DecodingError::CodeBlockDecodeFailure);
    }
    let samples = storage.coefficients.len();
    let is_last_component = component_idx + 1 == tile_ctx.channel_data.len();
    let plane = &mut tile_ctx.channel_data[component_idx].container;
    if is_last_component && tile_ctx.deferred_plane.take().is_some() {
        // The last plane was left unallocated: it takes the buffer, which
        // no later component needs.
        if !plane.adopt_samples(&mut storage.coefficients) {
            bail!(DecodingError::CodeBlockDecodeFailure);
        }
    } else {
        if !plane.swap_samples(&mut storage.coefficients) {
            bail!(DecodingError::CodeBlockDecodeFailure);
        }
        storage.coefficients.truncate(samples);
        if storage.coefficients.len() != samples {
            bail!(DecodingError::CodeBlockDecodeFailure);
        }
    }
    tile_ctx.stored_plane_samples = tile_ctx.stored_plane_samples.saturating_add(samples);
    Ok(())
}

/// Stores with at least this many samples copy rows in parallel.
/// On x86, scheduling the rows of a 1 MiB plane costs more than its copy.
#[cfg(all(feature = "parallel", target_arch = "x86_64"))]
const PARALLEL_STORE_SAMPLES: usize = 1024 * 1024;
#[cfg(all(feature = "parallel", not(target_arch = "x86_64")))]
const PARALLEL_STORE_SAMPLES: usize = 512 * 512;

/// One tile's slices of the plane rows `rect` covers, `rect.height()` per
/// component, component-major, for a tile worker to store into.
#[cfg_attr(
    not(feature = "parallel"),
    expect(
        dead_code,
        reason = "only tile workers split the planes into row slices"
    )
)]
pub(super) struct TileRows<'p> {
    /// Index of the tile in the parsed tile list.
    pub(super) index: usize,
    pub(super) rect: IntRect,
    pub(super) rows: Vec<&'p mut [f32]>,
}

/// The plane rectangle the 1x1 fast path of [`store`] writes for one
/// component of `tile`, or `None` when the decode skips more resolution
/// levels than the component has.
#[cfg(feature = "parallel")]
pub(super) fn store_rect(
    tile: &Tile<'_>,
    component_info: &ComponentInfo,
    header: &Header<'_>,
) -> Option<IntRect> {
    let resolution = component_info
        .num_resolution_levels()
        .checked_sub(1)?
        .checked_sub(header.skipped_resolution_levels)?;
    if resolution > component_info.num_decomposition_levels() {
        return None;
    }
    let rect = ResolutionTile::new(ComponentTile::new(tile, component_info), resolution).rect;
    let (x_offset, y_offset) = output_grid_offset(&header.size_data);
    Some(IntRect::from_ltrb(
        rect.x0.saturating_sub(x_offset),
        rect.y0.saturating_sub(y_offset),
        rect.x1.saturating_sub(x_offset),
        rect.y1.saturating_sub(y_offset),
    ))
}

/// Store one component of `tile` into `rows` as the 1x1 fast path of
/// [`store`] would. Fails before writing unless the IDWT output covers
/// exactly the planned rectangle.
#[cfg(feature = "parallel")]
pub(super) fn store_rows(
    rows: &mut TileRows<'_>,
    tile: &Tile<'_>,
    header: &Header<'_>,
    tile_ctx: &mut TileDecodeContext,
    component_info: &ComponentInfo,
    component_idx: usize,
    parallel: bool,
) -> Result<()> {
    let TileDecodeContext {
        idwt_output,
        round_irreversible_output,
        stored_plane_samples,
        ..
    } = tile_ctx;
    // As in `store`: whether the lanes left bits, which the copy turns into
    // values with the level shift.
    let bits = core::mem::take(&mut idwt_output.bits);
    let (image_x_offset, image_y_offset) = output_grid_offset(&header.size_data);
    let skip_x = image_x_offset.saturating_sub(idwt_output.rect.x0) as usize;
    let skip_y = image_y_offset.saturating_sub(idwt_output.rect.y0) as usize;
    let input_width = idwt_output.rect.width() as usize;
    // The IDWT rows `store` copies: those below `skip_y`, within the rect.
    let input_rows = (idwt_output.coefficients.len().checked_div(input_width))
        .unwrap_or(0)
        .saturating_sub(skip_y)
        .min(idwt_output.rect.height() as usize);
    let (width, height) = (rows.rect.width() as usize, rows.rect.height() as usize);
    let planned = idwt_output.placement == IdwtPlacement::Coefficients
        && store_rect(tile, component_info, header)
            .is_some_and(|rect| (rect.x0, rect.y0) == (rows.rect.x0, rows.rect.y0))
        && input_width.checked_sub(skip_x) == Some(width)
        && input_rows == height;
    let first = component_idx * height;
    let output = rows
        .rows
        .get_mut(first..first + height)
        .filter(|_| planned)
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    *stored_plane_samples = stored_plane_samples.saturating_add(width * height);

    let sign_shift = if tile.mct {
        0.0
    } else {
        component_info.unsigned_level_shift()
    };
    let shift = SampleShift::for_component(
        sign_shift,
        component_info,
        *round_irreversible_output && !tile.mct,
    );
    let copy_row = |output_row: &mut [f32], input_row: &[f32]| {
        if bits {
            copy_values_from_bits(&input_row[skip_x..], output_row, sign_shift);
        } else {
            shift.copy(&input_row[skip_x..], output_row);
        }
    };
    let input = &idwt_output.coefficients;
    #[cfg(feature = "parallel")]
    if parallel && width * height >= PARALLEL_STORE_SAMPLES {
        use rayon::prelude::*;
        output
            .par_iter_mut()
            .zip(input.par_chunks_exact(input_width).skip(skip_y))
            .with_min_len(16)
            .for_each(|(output_row, input_row)| copy_row(output_row, input_row));
        return Ok(());
    }
    #[cfg(not(feature = "parallel"))]
    let _ = parallel;
    output
        .iter_mut()
        .zip(input.chunks_exact(input_width).skip(skip_y))
        .for_each(|(output_row, input_row)| copy_row(output_row, input_row));
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "one integer store retains full/region geometry, shifts, and existing subsampling without duplicating copy kernels"
)]
fn store_i64<'a>(
    tile: &'a Tile<'a>,
    header: &Header<'_>,
    tile_ctx: &mut TileDecodeContext,
    component_info: &ComponentInfo,
    component_idx: usize,
) -> Result<()> {
    let channel_data = &mut tile_ctx.channel_data[component_idx];
    let idwt_output = &mut tile_ctx.idwt_output;
    let output = channel_data
        .integer_container
        .as_mut()
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;

    let component_tile = ComponentTile::new(tile, component_info);
    let resolution_tile = ResolutionTile::new(
        component_tile,
        component_info.num_resolution_levels() - 1 - header.skipped_resolution_levels,
    );

    let sign_shift = if tile.mct {
        0
    } else {
        component_info.unsigned_level_shift_i64()
    };

    let (scale_x, scale_y) = (
        component_info.size_info.horizontal_resolution,
        component_info.size_info.vertical_resolution,
    );

    let (image_x_offset, image_y_offset) = output_grid_offset(&header.size_data);

    if scale_x == 1 && scale_y == 1 {
        let plane_rect = tile_ctx.output_region.map_or_else(
            || {
                IntRect::from_xywh(
                    image_x_offset,
                    image_y_offset,
                    header.size_data.image_width(),
                    header.size_data.image_height(),
                )
            },
            |region| output_region_rect(&header.size_data, region),
        );
        let copy = resolution_tile
            .rect
            .intersect(idwt_output.rect)
            .intersect(plane_rect);
        if copy.is_empty() {
            return Ok(());
        }
        let source_x = copy.x0 - idwt_output.rect.x0;
        let source_y = copy.y0 - idwt_output.rect.y0;
        let output_x = copy.x0 - plane_rect.x0;
        let output_y = copy.y0 - plane_rect.y0;
        let input_width = idwt_output.rect.width() as usize;
        let output_width = plane_rect.width() as usize;
        let copy_width = copy.width() as usize;

        for row in 0..copy.height() as usize {
            tile_ctx.operation_control.check()?;
            let src_start = (source_y as usize + row)
                .checked_mul(input_width)
                .and_then(|offset| offset.checked_add(source_x as usize))
                .ok_or(DecodingError::CodeBlockDecodeFailure)?;
            let dst_start = (output_y as usize + row)
                .checked_mul(output_width)
                .and_then(|offset| offset.checked_add(output_x as usize))
                .ok_or(DecodingError::CodeBlockDecodeFailure)?;
            let src = idwt_output
                .coefficients_i64
                .get(src_start..)
                .and_then(|row| row.get(..copy_width))
                .ok_or(DecodingError::CodeBlockDecodeFailure)?;
            let dst = output
                .get_mut(dst_start..)
                .and_then(|row| row.get_mut(..copy_width))
                .ok_or(DecodingError::CodeBlockDecodeFailure)?;
            if sign_shift == 0 {
                dst.copy_from_slice(src);
            } else {
                for (dst, src) in dst.iter_mut().zip(src.iter().copied()) {
                    *dst = src + sign_shift;
                }
            }
        }
    } else {
        let image_width = header.size_data.image_width();
        let image_height = header.size_data.image_height();

        let x_shrink_factor = header.size_data.x_shrink_factor;
        let y_shrink_factor = header.size_data.y_shrink_factor;

        let (x_offset, y_offset) = output_grid_offset(&header.size_data);
        // Replicate each sample over its output-grid footprint, keeping only
        // the requested region's samples in its region-sized plane, as the
        // float region store does.
        let (plane_x, plane_y, plane_width, plane_height) = tile_ctx
            .output_region
            .map_or((0, 0, image_width, image_height), |region| {
                (region.x, region.y, region.width, region.height)
            });
        let (plane_right, plane_bottom) = (plane_x + plane_width, plane_y + plane_height);

        let sample_rect = resolution_tile.rect.intersect(idwt_output.rect);
        for y in sample_rect.y0..sample_rect.y1 {
            tile_ctx.operation_control.check()?;
            let relative_y = (y - idwt_output.rect.y0) as usize;
            let reference_grid_y = (u32::from(scale_y) * y) / y_shrink_factor;

            for x in sample_rect.x0..sample_rect.x1 {
                let relative_x = (x - idwt_output.rect.x0) as usize;
                let reference_grid_x = (u32::from(scale_x) * x) / x_shrink_factor;

                let sample = idwt_output
                    .coefficients_i64
                    .get(relative_y * idwt_output.rect.width() as usize + relative_x)
                    .ok_or(DecodingError::CodeBlockDecodeFailure)?
                    + sign_shift;

                for x_position in u32::max(reference_grid_x, x_offset)
                    ..u32::min(
                        reference_grid_x + u32::from(scale_x),
                        image_width + x_offset,
                    )
                {
                    let image_x = x_position - x_offset;
                    if image_x < plane_x || image_x >= plane_right {
                        continue;
                    }
                    for y_position in u32::max(reference_grid_y, y_offset)
                        ..u32::min(
                            reference_grid_y + u32::from(scale_y),
                            image_height + y_offset,
                        )
                    {
                        let image_y = y_position - y_offset;
                        if image_y < plane_y || image_y >= plane_bottom {
                            continue;
                        }
                        let pos = (image_y - plane_y) as usize * plane_width as usize
                            + (image_x - plane_x) as usize;
                        *output
                            .get_mut(pos)
                            .ok_or(DecodingError::CodeBlockDecodeFailure)? = sample;
                    }
                }
            }
        }
    }

    Ok(())
}

#[expect(
    clippy::similar_names,
    reason = "paired axis, subband, and marker names follow JPEG 2000 specification notation"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "this codec boundary keeps geometry, state buffers, and validated options explicit without allocation or indirection"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the ordered JPEG 2000 state machine stays cohesive to preserve marker, packet, pass, and sample order"
)]
fn store_region<'a>(
    tile: &'a Tile<'a>,
    header: &Header<'_>,
    tile_ctx: &mut TileDecodeContext,
    component_info: &ComponentInfo,
    component_idx: usize,
    output_region: OutputRegion,
    backend: &mut Option<&mut dyn HtCodeBlockDecoder>,
    sign_shift: f32,
    round_irreversible_output: bool,
) -> Result<()> {
    let channel_data = &mut tile_ctx.channel_data[component_idx];
    let idwt_output = &mut tile_ctx.idwt_output;

    let component_tile = ComponentTile::new(tile, component_info);
    let resolution_tile = ResolutionTile::new(
        component_tile,
        component_info.num_resolution_levels() - 1 - header.skipped_resolution_levels,
    );

    let (scale_x, scale_y) = (
        component_info.size_info.horizontal_resolution,
        component_info.size_info.vertical_resolution,
    );
    let image_width = header.size_data.image_width();
    let image_height = header.size_data.image_height();
    let x_shrink_factor = header.size_data.x_shrink_factor;
    let y_shrink_factor = header.size_data.y_shrink_factor;
    let (x_offset, y_offset) = output_grid_offset(&header.size_data);
    let region_x1 = output_region.x + output_region.width;
    let region_y1 = output_region.y + output_region.height;
    let output_width = output_region.width as usize;

    if idwt_output.placement == IdwtPlacement::ChannelPadding {
        // The IDWT wrote its last level, the window `idwt_output.rect`, into
        // this plane's padding, and the tile covers the whole region.
        let region_rect = output_region_rect(&header.size_data, output_region);
        let offset = |region: u32, window: u32| {
            region
                .checked_sub(window)
                .ok_or(DecodingError::CodeBlockDecodeFailure)
        };
        let shift =
            SampleShift::for_component(sign_shift, component_info, round_irreversible_output);
        channel_data
            .container
            .compact_from_padding(
                idwt_output.rect.width() as usize,
                (
                    offset(region_rect.x0, idwt_output.rect.x0)? as usize,
                    offset(region_rect.y0, idwt_output.rect.y0)? as usize,
                ),
                (output_width, output_region.height as usize),
                |row| shift.apply(row),
            )
            .map_err(|_| DecodingError::CodeBlockDecodeFailure)?;
        idwt_output.placement = IdwtPlacement::Coefficients;
        return Ok(());
    }

    if scale_x == 1 && scale_y == 1 {
        let region_rect = output_region_rect(&header.size_data, output_region);
        let region_rect_x0 = region_rect.x0;
        let region_rect_y0 = region_rect.y0;
        let region_rect_x1 = region_rect.x1;
        let region_rect_y1 = region_rect.y1;
        let copy_x0 = idwt_output
            .rect
            .x0
            .max(resolution_tile.rect.x0)
            .max(region_rect_x0);
        let copy_y0 = idwt_output
            .rect
            .y0
            .max(resolution_tile.rect.y0)
            .max(region_rect_y0);
        let copy_x1 = idwt_output
            .rect
            .x1
            .min(resolution_tile.rect.x1)
            .min(region_rect_x1);
        let copy_y1 = idwt_output
            .rect
            .y1
            .min(resolution_tile.rect.y1)
            .min(region_rect_y1);

        if idwt_output.placement == IdwtPlacement::ChannelPlane {
            // The row-streamed IDWT already wrote this overlap into the plane.
            let shift =
                SampleShift::for_component(sign_shift, component_info, round_irreversible_output);
            if copy_x0 < copy_x1 && copy_y0 < copy_y1 {
                let copy_width = (copy_x1 - copy_x0) as usize;
                for y in copy_y0..copy_y1 {
                    let start = (y - region_rect_y0) as usize * output_width
                        + (copy_x0 - region_rect_x0) as usize;
                    shift.apply(&mut channel_data.container[start..start + copy_width]);
                }
            }
            idwt_output.placement = IdwtPlacement::Coefficients;
            return Ok(());
        }

        let handled = if !round_irreversible_output || !component_info.has_fractional_samples() {
            if let Some(backend) = backend.as_deref_mut() {
                copy_x0 < copy_x1
                    && copy_y0 < copy_y1
                    && backend.decode_store_component(J2kStoreComponentJob {
                        input: &idwt_output.coefficients,
                        input_width: idwt_output.rect.width(),
                        source_x: copy_x0 - idwt_output.rect.x0,
                        source_y: copy_y0 - idwt_output.rect.y0,
                        copy_width: copy_x1 - copy_x0,
                        copy_height: copy_y1 - copy_y0,
                        output: &mut channel_data.container,
                        output_width: output_region.width,
                        output_x: copy_x0 - region_rect_x0,
                        output_y: copy_y0 - region_rect_y0,
                        addend: sign_shift,
                    })?
            } else {
                false
            }
        } else {
            false
        };

        if handled {
            return Ok(());
        }

        SampleShift::for_component(sign_shift, component_info, round_irreversible_output)
            .apply(&mut idwt_output.coefficients);

        if copy_x0 < copy_x1 && copy_y0 < copy_y1 {
            let input_width = idwt_output.rect.width() as usize;
            let copy_width = (copy_x1 - copy_x0) as usize;
            for y in copy_y0..copy_y1 {
                let src_start = (y - idwt_output.rect.y0) as usize * input_width
                    + (copy_x0 - idwt_output.rect.x0) as usize;
                let dst_start = (y - region_rect_y0) as usize * output_width
                    + (copy_x0 - region_rect_x0) as usize;
                channel_data.container[dst_start..dst_start + copy_width]
                    .copy_from_slice(&idwt_output.coefficients[src_start..src_start + copy_width]);
            }
        }

        return Ok(());
    }

    SampleShift::for_component(sign_shift, component_info, round_irreversible_output)
        .apply(&mut idwt_output.coefficients);

    let sample_rect = resolution_tile.rect.intersect(idwt_output.rect);
    for y in sample_rect.y0..sample_rect.y1 {
        let relative_y = (y - idwt_output.rect.y0) as usize;
        let reference_grid_y = (u32::from(scale_y) * y) / y_shrink_factor;

        for x in sample_rect.x0..sample_rect.x1 {
            let relative_x = (x - idwt_output.rect.x0) as usize;
            let reference_grid_x = (u32::from(scale_x) * x) / x_shrink_factor;

            let sample = idwt_output.coefficients
                [relative_y * idwt_output.rect.width() as usize + relative_x];

            for x_position in u32::max(reference_grid_x, x_offset)
                ..u32::min(
                    reference_grid_x + u32::from(scale_x),
                    image_width + x_offset,
                )
            {
                let image_x = x_position - x_offset;
                if image_x < output_region.x || image_x >= region_x1 {
                    continue;
                }

                for y_position in u32::max(reference_grid_y, y_offset)
                    ..u32::min(
                        reference_grid_y + u32::from(scale_y),
                        image_height + y_offset,
                    )
                {
                    let image_y = y_position - y_offset;
                    if image_y < output_region.y || image_y >= region_y1 {
                        continue;
                    }

                    let pos = (image_y - output_region.y) as usize * output_width
                        + (image_x - output_region.x) as usize;
                    channel_data.container[pos] = sample;
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::SampleShift;
    use crate::j2c::codestream::{
        CodeBlockStyle, CodingStyleComponent, CodingStyleFlags, CodingStyleParameters,
        ComponentInfo, ComponentSizeInfo, QuantizationInfo, QuantizationStyle, WaveletTransform,
    };

    /// An 8-bit component decoded with `transformation` and
    /// `quantization_style`.
    fn component(
        transformation: WaveletTransform,
        quantization_style: QuantizationStyle,
    ) -> ComponentInfo {
        ComponentInfo {
            size_info: ComponentSizeInfo {
                precision: 8,
                signed: false,
                horizontal_resolution: 1,
                vertical_resolution: 1,
            },
            coding_style: CodingStyleComponent {
                flags: CodingStyleFlags::default(),
                parameters: CodingStyleParameters {
                    num_decomposition_levels: 1,
                    num_resolution_levels: 2,
                    code_block_width: 6,
                    code_block_height: 6,
                    code_block_style: CodeBlockStyle::default(),
                    transformation,
                    precinct_exponents: alloc::vec![(15, 15); 2],
                },
            },
            quantization_info: QuantizationInfo {
                quantization_style,
                guard_bits: 2,
                step_sizes: alloc::vec![],
            },
            roi_shift: 0,
        }
    }

    #[test]
    fn integer_store_uses_region_stride_and_reference_grid_offsets() {
        use super::{ComponentData, IntRect, OutputRegion, TileDecodeContext};
        let bytes =
            include_bytes!("../../../fixtures/image_origin/openjpeg_71x53_origin5x3_53.j2k");
        let mut image = crate::Image::new(bytes, &crate::DecodeSettings::default()).unwrap();
        // Reuse the fixture's odd-origin geometry with an exact sample domain;
        // this test supplies IDWT output directly and never decodes its packets.
        image.header.component_infos[0].size_info.precision = 29;
        let tiles = crate::j2c::tile::parse(
            &mut crate::reader::BitReader::new(image.codestream),
            &image.header,
            0,
        )
        .unwrap();
        let tile = &tiles[0];
        assert!(!tile.mct);
        let component = &tile.component_infos[0];
        let mut context = TileDecodeContext {
            output_region: Some(OutputRegion::from_tuple((2, 4, 3, 2))),
            ..TileDecodeContext::default()
        };
        context.channel_data.push(ComponentData {
            container: crate::math::SimdBuffer::empty(),
            integer_container: Some(vec![-1; 6]),
            bit_depth: 29,
            signed: false,
        });
        context.idwt_output.rect = IntRect::from_xywh(6, 6, 5, 4);
        context.idwt_output.coefficients_i64 = (0..20).map(|value| (1_i64 << 26) + value).collect();
        super::store_i64(tile, &image.header, &mut context, component, 0).unwrap();
        let level_shift = (1_i64 << 28) + (1_i64 << 26);
        assert_eq!(
            context.channel_data[0].integer_container.as_ref().unwrap(),
            &[6, 7, 8, 11, 12, 13].map(|value| value + level_shift)
        );
    }

    #[test]
    fn irreversible_level_shift_rounds_in_the_centered_domain() {
        let irreversible = component(
            WaveletTransform::Irreversible97,
            QuantizationStyle::ScalarExpounded,
        );
        let mut samples = [f32::from_bits(0xc117_fffc), -9.5, -8.5];
        SampleShift::for_component(128.0, &irreversible, true).apply(&mut samples);
        assert_eq!(
            samples.map(f32::to_bits),
            [119.0, 118.0, 120.0].map(f32::to_bits)
        );

        let mut signed_samples = [-9.5, -8.5];
        SampleShift::for_component(0.0, &irreversible, true).apply(&mut signed_samples);
        assert_eq!(
            signed_samples.map(f32::to_bits),
            [-10.0, -8.0].map(f32::to_bits)
        );
    }

    /// The 5/3 filter with scalar quantization dequantizes to fractions,
    /// which integer output rounds as it rounds 9/7 output: ties to even in
    /// the centered domain, so `k + 0.5 - ulp` never becomes a tie when the
    /// shift is added. It once added the shift first and rounded half away.
    #[test]
    fn quantized_reversible_level_shift_rounds_in_the_centered_domain() {
        let quantized = component(
            WaveletTransform::Reversible53,
            QuantizationStyle::ScalarExpounded,
        );
        let mut samples = [f32::from_bits(0xc117_fffc), -9.5, -8.5];
        SampleShift::for_component(128.0, &quantized, true).apply(&mut samples);
        assert_eq!(
            samples.map(f32::to_bits),
            [119.0, 118.0, 120.0].map(f32::to_bits)
        );
    }

    #[test]
    fn component_output_preserves_irreversible_fractional_samples() {
        let irreversible = component(
            WaveletTransform::Irreversible97,
            QuantizationStyle::ScalarExpounded,
        );
        let mut samples = [f32::from_bits(0xc117_fffc), -9.5, -8.5];
        SampleShift::for_component(128.0, &irreversible, false).apply(&mut samples);
        assert_eq!(
            samples.map(f32::to_bits),
            [118.5, 118.5, 119.5].map(f32::to_bits)
        );
    }

    /// Unquantized 5/3 samples are integers, so their shift doesn't round.
    #[test]
    fn reversible_level_shift_preserves_fractional_samples() {
        let reversible = component(
            WaveletTransform::Reversible53,
            QuantizationStyle::NoQuantization,
        );
        let mut samples = [-9.5, -8.5];
        SampleShift::for_component(128.0, &reversible, true).apply(&mut samples);
        assert_eq!(samples.map(f32::to_bits), [118.5, 119.5].map(f32::to_bits));
    }
}
