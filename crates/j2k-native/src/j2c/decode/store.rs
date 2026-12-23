// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;
use core::ops::Range;

use super::super::codestream::Transformation;
use super::{
    mct, ColorError, ComponentParameters, DecodedComponentPlane, DecodingError, HtCodeBlockDecoder,
    J2kStoreComponentJob, MainHeader, ResolutionLevelView, Result, TileComponentView, TileRecords,
    TileToDecode, TileWorkspace, WantedOutput,
};
use crate::j2c::build::CoefficientLayout;
use crate::j2c::idwt::{copy_values_from_bits, values_from_bits, IdwtPlacement, LastLevel};
use crate::j2c::mct::SampleShift;
use crate::j2c::roi::{output_grid_offset, output_region_rect};
use crate::j2c::MAX_F32_PLANE_PRECISION;
use crate::math::SIMD_WIDTH;
use crate::tiles::Rect;

mod upsample;

pub(super) fn apply_sign_shift_after_mct(
    workspace: &mut TileWorkspace,
    components: &[ComponentParameters],
) {
    let round_irreversible_output = workspace.round_irreversible_output;
    for (channel_data, component_parameters) in workspace
        .component_planes
        .iter_mut()
        .zip(components)
        .skip(3)
    {
        if let Some(samples) = channel_data.samples_i64.as_mut() {
            let addend = component_parameters.level_shift_i64();
            for sample in samples {
                *sample += addend;
            }
        } else {
            let addend = component_parameters.level_shift_f32();
            SampleShift::for_component(addend, component_parameters, round_irreversible_output)
                .apply(&mut channel_data.samples_f32);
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
pub(super) fn publish_exact_planes_as_floats(workspace: &mut TileWorkspace) -> Result<()> {
    let planes = &mut workspace.component_planes;
    if planes.iter().all(|plane| plane.samples_i64.is_none())
        || planes
            .iter()
            .any(|plane| plane.sample_format.bits > MAX_F32_PLANE_PRECISION)
    {
        return Ok(());
    }
    for plane in planes {
        let Some(integers) = plane.samples_i64.take() else {
            return Err(DecodingError::IncompletePlaneStore.into());
        };
        if plane.samples_f32.without_padding().len() != integers.len() {
            return Err(DecodingError::IncompletePlaneStore.into());
        }
        for (float, integer) in plane.samples_f32.iter_mut().zip(&integers) {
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
    workspace: &mut TileWorkspace,
    main_header: &MainHeader<'_>,
    tiles: &[TileToDecode<'_>],
) -> Result<()> {
    if workspace
        .component_planes
        .iter()
        .any(|plane| plane.samples_i64.is_some())
        || main_header
            .components
            .iter()
            .any(|info| (info.siz.separation_x.get(), info.siz.separation_y.get()) != (1, 1))
    {
        return Err(DecodingError::UnsupportedFeature(
            "tiles that differ in their multi-component transform need 1x1 sampled float components"
        ).into());
    }
    let (plane_rect, stride) = plane_rect_and_stride(main_header, workspace);
    let round_irreversible_output = workspace.round_irreversible_output;
    // The wide samples are read here once; the decode keeps none of them.
    let exact_rct_tiles = core::mem::take(&mut workspace.exact_rct_tiles);
    let [first, second, third, extra @ ..] = &mut workspace.component_planes[..] else {
        // As `mct::apply_inverse` treats an MCT of fewer than three planes.
        if main_header.damage_is_error {
            return Err(ColorError::Mct.into());
        }
        return Ok(());
    };
    for tile in tiles
        .iter()
        .filter(|tile| tile.multiple_component_transformation)
    {
        let infos = &tile.components;
        let transform = infos[0].transformation();
        if infos[1].transformation() != transform || infos[2].transformation() != transform {
            return Err(ColorError::Mct.into());
        }
        let rect = mct_tile_rect(tile, main_header, plane_rect)?;
        if rect.is_empty() {
            continue;
        }
        let exact = exact_rct_tiles
            .iter()
            .find(|exact| exact.tile == tile.index);
        let width = rect.width() as usize;
        for (index, y) in (rect.y.start()..rect.y.end()).enumerate() {
            let start = (y - plane_rect.y.start()) as usize * stride
                + (rect.x.start() - plane_rect.x.start()) as usize;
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
                SampleShift::for_component(info.level_shift_f32(), info, round_irreversible_output)
                    .apply(plane_row(plane, &row)?);
            }
        }
    }
    Ok(())
}

/// The rectangle of the component planes on the reference grid, and their
/// row stride: the image, or the region a region decode holds.
pub(super) fn plane_rect_and_stride(
    main_header: &MainHeader<'_>,
    workspace: &TileWorkspace,
) -> (Rect, usize) {
    workspace.wanted_output.map_or_else(
        || {
            let (x, y) = output_grid_offset(&main_header.grid);
            let (width, height) = (
                main_header.grid.output_size().width,
                main_header.grid.output_size().height,
            );
            (Rect::with_size(x, y, width, height), width as usize)
        },
        |region| {
            (
                output_region_rect(&main_header.grid, region),
                region.size.width as usize,
            )
        },
    )
}

/// The samples of `tile` within `plane_rect` that its inverse MCT
/// transforms, those of its first component at the decoded resolution.
pub(super) fn mct_tile_rect(
    tile: &TileToDecode<'_>,
    main_header: &MainHeader<'_>,
    plane_rect: Rect,
) -> Result<Rect> {
    let info = &tile.components[0];
    let resolution = info
        .resolution_levels()
        .checked_sub(1)
        .and_then(|levels| levels.checked_sub(main_header.omitted_resolutions))
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    Ok(
        ResolutionLevelView::new(&TileComponentView::new(tile, info)?, resolution)?
            .area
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
    tile: &TileToDecode<'_>,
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
    tile: &TileToDecode<'_>,
    round_irreversible_output: bool,
    rows: &mut [&mut [f32]],
    shifted: &[bool],
) -> Result<()> {
    if !tile.multiple_component_transformation {
        for (index, (row, component_parameters)) in
            rows.iter_mut().zip(&tile.components).enumerate()
        {
            if shifted.get(index).copied().unwrap_or(false) {
                continue;
            }
            SampleShift::for_component(
                component_parameters.level_shift_f32(),
                component_parameters,
                round_irreversible_output,
            )
            .apply(row);
        }
        return Ok(());
    }
    if shifted.contains(&true) {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    let [r, g, b, extra @ ..] = rows else {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    };
    super::mct::apply_inverse_rows(
        &tile.components,
        round_irreversible_output,
        (&mut **r, &mut **g, &mut **b),
    );
    for (row, component_parameters) in extra.iter_mut().zip(&tile.components[3..]) {
        SampleShift::for_component(
            component_parameters.level_shift_f32(),
            component_parameters,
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
    tile: &TileToDecode<'_>,
    round_irreversible_output: bool,
    rows: &mut [&mut [f32]],
    integers: &[Option<&[i32]>],
) -> Result<()> {
    let ([r, g, b, extra @ ..], [r_wide, g_wide, b_wide, ..]) = (rows, integers) else {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    };
    if !tile.multiple_component_transformation {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    super::mct::apply_inverse_rct_rows_exact(
        &tile.components,
        (&mut **r, &mut **g, &mut **b),
        [*r_wide, *g_wide, *b_wide],
    );
    for (row, component_parameters) in extra.iter_mut().zip(&tile.components[3..]) {
        SampleShift::for_component(
            component_parameters.level_shift_f32(),
            component_parameters,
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
    tile: &TileToDecode<'_>,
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
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    };
    if !tile.multiple_component_transformation {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    super::mct::apply_inverse_rct_rows_exact_held(
        &tile.components,
        (&mut **r, &mut **g, &mut **b),
        [*r_held, *g_held, *b_held],
    );
    for ((row, component_parameters), held) in
        extra.iter_mut().zip(&tile.components[3..]).zip(extra_held)
    {
        if *held {
            super::reversible_exact::round_integer_bits(row);
        }
        SampleShift::for_component(
            component_parameters.level_shift_f32(),
            component_parameters,
            round_irreversible_output,
        )
        .apply(row);
    }
    Ok(())
}

fn plane_row<'p>(
    plane: &'p mut DecodedComponentPlane,
    row: &Range<usize>,
) -> Result<&'p mut [f32]> {
    Ok(plane
        .samples_f32
        .get_mut(row.clone())
        .ok_or(DecodingError::CodeBlockDecodeFailure)?)
}

#[expect(
    clippy::too_many_lines,
    reason = "the ordered JPEG 2000 state machine stays cohesive to preserve marker, packet, pass, and sample order"
)]
pub(super) fn store<'a>(
    tile: &'a TileToDecode<'a>,
    main_header: &MainHeader<'_>,
    workspace: &mut TileWorkspace,
    component: &ComponentParameters,
    component_index: usize,
    backend: &mut Option<&mut dyn HtCodeBlockDecoder>,
    parallel: bool,
) -> Result<()> {
    // Whether an IDWT in `i32` lanes left its samples as bits, which only
    // this store of its output reads.
    let mut bits = core::mem::take(&mut workspace.reconstructed.bits);
    if workspace.component_planes[component_index]
        .samples_i64
        .is_some()
    {
        if bits {
            // The lanes don't run on the integer path.
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        return store_i64(tile, main_header, workspace, component, component_index);
    }

    let round_irreversible_output =
        workspace.round_irreversible_output && !tile.multiple_component_transformation;
    let channel_data = &mut workspace.component_planes[component_index];
    let idwt_output = &mut workspace.reconstructed;

    let resolution_tile = ResolutionLevelView::new(
        &TileComponentView::new(tile, component)?,
        component.resolution_levels() - 1 - main_header.omitted_resolutions,
    )?;

    let sign_shift = if tile.multiple_component_transformation {
        0.0
    } else {
        component.level_shift_f32()
    };

    let (scale_x, scale_y) = (
        component.siz.separation_x.get(),
        component.siz.separation_y.get(),
    );
    // The copy of whole rows below turns bits into values as it copies,
    // with the level shift; every other store takes values.
    if bits
        && (workspace.wanted_output.is_some() || (scale_x, scale_y) != (1, 1) || backend.is_some())
    {
        values_from_bits(&mut idwt_output.samples_f32, 0.0);
        bits = false;
    }

    let (image_x_offset, image_y_offset) = output_grid_offset(&main_header.grid);

    if let Some(output_region) = workspace.wanted_output {
        store_region(
            tile,
            main_header,
            workspace,
            component,
            component_index,
            output_region,
            backend,
            sign_shift,
            round_irreversible_output,
        )?;
        return Ok(());
    }

    if scale_x == 1 && scale_y == 1 {
        let source_x = image_x_offset.saturating_sub(idwt_output.area.x.start());
        let source_y = image_y_offset.saturating_sub(idwt_output.area.y.start());
        let copy_width = resolution_tile
            .area
            .width()
            .min(idwt_output.area.width().saturating_sub(source_x));
        let copy_height = resolution_tile
            .area
            .height()
            .min(idwt_output.area.height().saturating_sub(source_y));
        let output_x = resolution_tile
            .area
            .x
            .start()
            .saturating_sub(image_x_offset);
        let output_y = resolution_tile
            .area
            .y
            .start()
            .saturating_sub(image_y_offset);
        // A tile narrower or shorter than the reduction factor can have no
        // samples at a reduced resolution.
        if copy_width == 0 || copy_height == 0 {
            return Ok(());
        }

        let handled = if !round_irreversible_output || !component.has_fractional_samples() {
            if let Some(backend) = backend.as_deref_mut() {
                backend.decode_store_component(J2kStoreComponentJob {
                    input: &idwt_output.samples_f32,
                    input_width: idwt_output.area.width(),
                    source_x,
                    source_y,
                    copy_width,
                    copy_height,
                    output: &mut channel_data.samples_f32,
                    output_width: main_header.grid.output_size().width,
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

        // A component with a sample for each pixel is copied in whole rows.

        // The transformed rectangle need not start where the tile does, and the
        // image need not start where the reference grid does.

        let skip_x = image_x_offset.saturating_sub(idwt_output.area.x.start()) as usize;
        let skip_y = image_y_offset.saturating_sub(idwt_output.area.y.start()) as usize;
        let output_x = resolution_tile
            .area
            .x
            .start()
            .saturating_sub(image_x_offset) as usize;
        let output_y = resolution_tile
            .area
            .y
            .start()
            .saturating_sub(image_y_offset) as usize;
        let input_width = idwt_output.area.width() as usize;
        let input_rows = idwt_output.area.height() as usize;
        let output_width = main_header.grid.output_size().width as usize;
        // The level shift is applied while copying: one pass instead of a
        // shift over the whole IDWT output followed by a copy. If the final
        // IDWT level already fused the shift into each strip, `store` only
        // needs to move or copy the shifted samples.
        let shift = if idwt_output.shift_applied {
            SampleShift::Copy
        } else {
            SampleShift::for_component(sign_shift, component, round_irreversible_output)
        };
        // An unshifted whole-plane copy is a buffer swap: the IDWT output
        // becomes the plane, and the plane's allocation the next IDWT output.
        // Bits become values in place first.
        if matches!(shift, SampleShift::Copy)
            && (skip_x, skip_y, output_x, output_y) == (0, 0, 0, 0)
            && input_width == output_width
        {
            if bits {
                values_from_bits(&mut idwt_output.samples_f32, 0.0);
                bits = false;
            }
            if channel_data
                .samples_f32
                .swap_samples(&mut idwt_output.samples_f32)
            {
                #[cfg(test)]
                {
                    workspace.debug_counters.swapped_planes += 1;
                }
                workspace.stored_plane_samples = workspace
                    .stored_plane_samples
                    .saturating_add(channel_data.samples_f32.without_padding().len());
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
                .samples_f32
                .par_chunks_exact(input_width)
                .skip(skip_y)
                .take(input_rows)
                .zip(
                    channel_data
                        .samples_f32
                        .par_chunks_exact_mut(output_width)
                        .skip(output_y),
                )
                .with_min_len(16)
                .map(|(input_row, output_row)| copy_row(input_row, output_row))
                .sum::<usize>();
            workspace.stored_plane_samples = workspace.stored_plane_samples.saturating_add(stored);
            return Ok(());
        }
        #[cfg(not(feature = "parallel"))]
        let _ = parallel;

        let stored = idwt_output
            .samples_f32
            .chunks_exact(input_width)
            .skip(skip_y)
            .take(input_rows)
            .zip(
                channel_data
                    .samples_f32
                    .chunks_exact_mut(output_width)
                    .skip(output_y),
            )
            .map(|(input_row, output_row)| copy_row(input_row, output_row))
            .sum::<usize>();
        workspace.stored_plane_samples = workspace.stored_plane_samples.saturating_add(stored);
    } else {
        SampleShift::for_component(sign_shift, component, round_irreversible_output)
            .apply(&mut idwt_output.samples_f32);
        let image_width = main_header.grid.output_size().width;
        let image_height = main_header.grid.output_size().height;

        let x_shrink_factor = main_header.grid.shared_separation.columns;
        let y_shrink_factor = main_header.grid.shared_separation.rows;

        let (x_offset, y_offset) = output_grid_offset(&main_header.grid);

        // Coefficients use the reconstructed resolution grid, which may be
        // reduced or clipped relative to the full component tile.
        let sample_rect = resolution_tile.area.intersect(idwt_output.area);
        if x_shrink_factor == 1 && y_shrink_factor == 1 {
            upsample::place_subsampled(
                &upsample::SubsampledPlacement {
                    input: &idwt_output.samples_f32,
                    input_stride: idwt_output.area.width() as usize,
                    component_origin: (idwt_output.area.x.start(), idwt_output.area.y.start()),
                    columns: sample_rect.x.start()..sample_rect.x.end(),
                    rows: sample_rect.y.start()..sample_rect.y.end(),
                    scale: (u32::from(scale_x), u32::from(scale_y)),
                    image_size: (image_width, image_height),
                    image_offset: (x_offset, y_offset),
                },
                &mut channel_data.samples_f32,
            );
            return Ok(());
        }

        let axis = |scale, offset, image| upsample::Axis::new(scale, (offset, image), 0..image);
        upsample::spread(
            (&idwt_output.samples_f32[..], idwt_output.area),
            sample_rect,
            (
                &axis((scale_x, x_shrink_factor), x_offset, image_width),
                &axis((scale_y, y_shrink_factor), y_offset, image_height),
            ),
            &mut channel_data.samples_f32,
            |sample| sample,
            || Ok(()),
        )?;
    }

    Ok(())
}

/// The last IDWT level a single-component decode can leave to the native
/// sample pack, or `None` to store samples. The tile must cover the whole
/// image with one component of at most 16 bits at full resolution, ending in
/// a banded level of at least two whose sub-bands are packed as built.
fn fused_gray_last_level(
    tile: &TileToDecode<'_>,
    main_header: &MainHeader<'_>,
    workspace: &TileWorkspace,
    records: &TileRecords<'_>,
) -> Option<LastLevel> {
    let (x0, y0) = output_grid_offset(&main_header.grid);
    let (width, height) = (
        main_header.grid.output_size().width,
        main_header.grid.output_size().height,
    );
    let image = Rect::with_size(x0, y0, width, height);
    let info = main_header.components.first()?;
    let channel = workspace.component_planes.first()?;
    let transform = tile.components.first()?.transformation();
    let decompositions = records
        .tile_components
        .first()?
        .decomposition_levels
        .clone();
    let decompositions = &records.decomposition_levels[decompositions];
    let last = decompositions
        .last()
        .filter(|_| decompositions.len() >= 2)?;
    let size = &info.siz;
    let bands = last.sub_bands.map(|band| &records.sub_bands[band]);
    let plane_len = workspace
        .deferred_plane
        .unwrap_or_else(|| channel.samples_f32.without_padding().len());
    if !(1..=16).contains(&size.depth.bits)
        || (size.separation_x.get(), size.separation_y.get()) != (1, 1)
        || channel.samples_i64.is_some()
        || plane_len != records.coefficients_f32.len()
        || last.combined_area != image
        || bands.iter().any(|band| band.stored_area != band.area)
    {
        return None;
    }
    let bands = bands.map(|band| (band.area, band.coefficients.clone()));
    LastLevel::new(last.combined_area, bands, transform)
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
    tile: &TileToDecode<'_>,
    main_header: &MainHeader<'_>,
    workspace: &TileWorkspace,
    records: &TileRecords<'_>,
    hooked: bool,
    parallel: bool,
) -> Option<LastLevel> {
    #[cfg(test)]
    if workspace.staged_rgb8_pack {
        return None;
    }
    if hooked
        || workspace.wanted_output.is_some()
        || records.decodes_integers
        || records.region_plan.is_some()
        || records.coefficient_layout != CoefficientLayout::Component
        || main_header.omitted_resolutions != 0
        || records
            .coefficients_f32
            .len()
            .checked_next_multiple_of(SIMD_WIDTH)
            .is_none_or(|padded| records.coefficients_f32.capacity() < padded)
    {
        return None;
    }
    if workspace.defer_native_last_level
        && !tile.multiple_component_transformation
        && main_header.components.len() == 1
        && workspace.component_planes.len() == 1
    {
        return fused_gray_last_level(tile, main_header, workspace, records);
    }
    let native_rgb = workspace.defer_native_last_level;
    if (!native_rgb && (!workspace.defer_mct || !tile.multiple_component_transformation))
        || main_header.components.len() != 3
        || workspace.component_planes.len() != 3
    {
        return None;
    }
    let first = &main_header.components[0];
    if native_rgb
        && (main_header.grid.tiles_across() != 1
            || main_header.grid.tiles_down() != 1
            || first.transformation() != Transformation::Reversible53
            || !(1..=16).contains(&first.siz.depth.bits)
            || (first.siz.depth.signed && first.siz.depth.bits <= 8))
    {
        return None;
    }
    let (x0, y0) = output_grid_offset(&main_header.grid);
    let (width, height) = (
        main_header.grid.output_size().width,
        main_header.grid.output_size().height,
    );
    let image = Rect::with_size(x0, y0, width, height);
    let transform = main_header.components[0].transformation();
    let mut level = None;
    let components = main_header
        .components
        .iter()
        .zip(&workspace.component_planes);
    for (idx, (info, channel)) in components.enumerate() {
        let decompositions = records
            .tile_components
            .get(idx)?
            .decomposition_levels
            .clone();
        let decompositions = &records.decomposition_levels[decompositions];
        let last = decompositions
            .last()
            .filter(|_| decompositions.len() >= 2)?;
        let size = &info.siz;
        let bands = last.sub_bands.map(|band| &records.sub_bands[band]);
        let plane_len = match workspace.deferred_plane {
            Some(samples) if idx == 2 => samples,
            _ => channel.samples_f32.without_padding().len(),
        };
        if (native_rgb
            && (size.depth.bits, size.depth.signed)
                != (first.siz.depth.bits, first.siz.depth.signed))
            || (!native_rgb && size.depth.bits != 8)
            || (size.separation_x.get(), size.separation_y.get()) != (1, 1)
            || info.transformation() != transform
            || tile.components.get(idx)?.transformation() != transform
            || channel.samples_i64.is_some()
            || plane_len != records.coefficients_f32.len()
            || last.combined_area != image
            || bands.iter().any(|band| band.stored_area != band.area)
        {
            return None;
        }
        let bands = bands.map(|band| (band.area, band.coefficients.clone()));
        let candidate = LastLevel::new(last.combined_area, bands, transform)?;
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
    workspace: &mut TileWorkspace,
    records: &mut TileRecords<'_>,
    component_index: usize,
    level: &LastLevel,
) -> Result<()> {
    let ll_rect = level.ll_rect();
    let ll_len = ll_rect.width() as usize * ll_rect.height() as usize;
    if workspace.reconstructed.area != ll_rect
        || workspace.reconstructed.samples_f32.len() != ll_len
    {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    let samples = records.coefficients_f32.len();
    let is_last_component = component_index + 1 == workspace.component_planes.len();
    let plane = &mut workspace.component_planes[component_index].samples_f32;
    if is_last_component && workspace.deferred_plane.take().is_some() {
        // The last plane was left unallocated: it takes the buffer, which
        // no later component needs.
        if !plane.adopt_samples(&mut records.coefficients_f32) {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
    } else {
        if !plane.swap_samples(&mut records.coefficients_f32) {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        records.coefficients_f32.truncate(samples);
        if records.coefficients_f32.len() != samples {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
    }
    workspace.stored_plane_samples = workspace.stored_plane_samples.saturating_add(samples);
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
    pub(super) rect: Rect,
    pub(super) rows: Vec<&'p mut [f32]>,
}

/// The plane rectangle the 1x1 fast path of [`store`] writes for one
/// component of `tile`, or `None` when the decode skips more resolution
/// levels than the component has.
#[cfg(feature = "parallel")]
pub(super) fn store_rect(
    tile: &TileToDecode<'_>,
    component_parameters: &ComponentParameters,
    main_header: &MainHeader<'_>,
) -> Option<Rect> {
    let resolution = component_parameters
        .resolution_levels()
        .checked_sub(1)?
        .checked_sub(main_header.omitted_resolutions)?;
    if resolution > component_parameters.decomposition_levels() {
        return None;
    }
    let component = TileComponentView::new(tile, component_parameters).ok()?;
    let rect = ResolutionLevelView::new(&component, resolution).ok()?.area;
    let (x_offset, y_offset) = output_grid_offset(&main_header.grid);
    Some(Rect::spanning(
        rect.x.start().saturating_sub(x_offset)..rect.x.end().saturating_sub(x_offset),
        rect.y.start().saturating_sub(y_offset)..rect.y.end().saturating_sub(y_offset),
    ))
}

/// Store one component of `tile` into `rows` as the 1x1 fast path of
/// [`store`] would. Fails before writing unless the IDWT output covers
/// exactly the planned rectangle.
#[cfg(feature = "parallel")]
pub(super) fn store_rows(
    rows: &mut TileRows<'_>,
    tile: &TileToDecode<'_>,
    main_header: &MainHeader<'_>,
    workspace: &mut TileWorkspace,
    component: &ComponentParameters,
    component_index: usize,
    parallel: bool,
) -> Result<()> {
    let TileWorkspace {
        reconstructed: idwt_output,
        round_irreversible_output,
        stored_plane_samples,
        ..
    } = workspace;
    // As in `store`: whether the lanes left bits, which the copy turns into
    // values with the level shift.
    let bits = core::mem::take(&mut idwt_output.bits);
    let (image_x_offset, image_y_offset) = output_grid_offset(&main_header.grid);
    let skip_x = image_x_offset.saturating_sub(idwt_output.area.x.start()) as usize;
    let skip_y = image_y_offset.saturating_sub(idwt_output.area.y.start()) as usize;
    let input_width = idwt_output.area.width() as usize;
    // The IDWT rows `store` copies: those below `skip_y`, within the rect.
    let input_rows = (idwt_output.samples_f32.len().checked_div(input_width))
        .unwrap_or(0)
        .saturating_sub(skip_y)
        .min(idwt_output.area.height() as usize);
    let (width, height) = (rows.rect.width() as usize, rows.rect.height() as usize);
    let planned = idwt_output.placement == IdwtPlacement::Coefficients
        && store_rect(tile, component, main_header).is_some_and(|rect| {
            (rect.x.start(), rect.y.start()) == (rows.rect.x.start(), rows.rect.y.start())
        })
        && input_width.checked_sub(skip_x) == Some(width)
        && input_rows == height;
    let first = component_index * height;
    let output = rows
        .rows
        .get_mut(first..first + height)
        .filter(|_| planned)
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    *stored_plane_samples = stored_plane_samples.saturating_add(width * height);

    let sign_shift = if tile.multiple_component_transformation {
        0.0
    } else {
        component.level_shift_f32()
    };
    let shift = SampleShift::for_component(
        sign_shift,
        component,
        *round_irreversible_output && !tile.multiple_component_transformation,
    );
    let copy_row = |output_row: &mut [f32], input_row: &[f32]| {
        if bits {
            copy_values_from_bits(&input_row[skip_x..], output_row, sign_shift);
        } else {
            shift.copy(&input_row[skip_x..], output_row);
        }
    };
    let input = &idwt_output.samples_f32;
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
    tile: &'a TileToDecode<'a>,
    main_header: &MainHeader<'_>,
    workspace: &mut TileWorkspace,
    component: &ComponentParameters,
    component_index: usize,
) -> Result<()> {
    let channel_data = &mut workspace.component_planes[component_index];
    let idwt_output = &mut workspace.reconstructed;
    let output = channel_data
        .samples_i64
        .as_mut()
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;

    let resolution_tile = ResolutionLevelView::new(
        &TileComponentView::new(tile, component)?,
        component.resolution_levels() - 1 - main_header.omitted_resolutions,
    )?;

    let sign_shift = if tile.multiple_component_transformation {
        0
    } else {
        component.level_shift_i64()
    };

    let (scale_x, scale_y) = (
        component.siz.separation_x.get(),
        component.siz.separation_y.get(),
    );

    let (image_x_offset, image_y_offset) = output_grid_offset(&main_header.grid);

    if scale_x == 1 && scale_y == 1 {
        let plane_rect = workspace.wanted_output.map_or_else(
            || {
                Rect::with_size(
                    image_x_offset,
                    image_y_offset,
                    main_header.grid.output_size().width,
                    main_header.grid.output_size().height,
                )
            },
            |region| output_region_rect(&main_header.grid, region),
        );
        let copy = resolution_tile
            .area
            .intersect(idwt_output.area)
            .intersect(plane_rect);
        if copy.is_empty() {
            return Ok(());
        }
        let source_x = copy.x.start() - idwt_output.area.x.start();
        let source_y = copy.y.start() - idwt_output.area.y.start();
        let output_x = copy.x.start() - plane_rect.x.start();
        let output_y = copy.y.start() - plane_rect.y.start();
        let input_width = idwt_output.area.width() as usize;
        let output_width = plane_rect.width() as usize;
        let copy_width = copy.width() as usize;

        for row in 0..copy.height() as usize {
            workspace.operation_control.check()?;
            let src_start = (source_y as usize + row)
                .checked_mul(input_width)
                .and_then(|offset| offset.checked_add(source_x as usize))
                .ok_or(DecodingError::CodeBlockDecodeFailure)?;
            let dst_start = (output_y as usize + row)
                .checked_mul(output_width)
                .and_then(|offset| offset.checked_add(output_x as usize))
                .ok_or(DecodingError::CodeBlockDecodeFailure)?;
            let src = idwt_output
                .samples_i64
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
        let image_width = main_header.grid.output_size().width;
        let image_height = main_header.grid.output_size().height;

        let x_shrink_factor = main_header.grid.shared_separation.columns;
        let y_shrink_factor = main_header.grid.shared_separation.rows;

        let (x_offset, y_offset) = output_grid_offset(&main_header.grid);
        // Replicate each sample over its output-grid footprint, keeping only
        // the requested region's samples in its region-sized plane, as the
        // float region store does.
        let (plane_x, plane_y, plane_width, plane_height) =
            workspace
                .wanted_output
                .map_or((0, 0, image_width, image_height), |region| {
                    (
                        region.upper_left.x,
                        region.upper_left.y,
                        region.size.width,
                        region.size.height,
                    )
                });
        upsample::spread(
            (&idwt_output.samples_i64[..], idwt_output.area),
            resolution_tile.area.intersect(idwt_output.area),
            (
                &upsample::Axis::new(
                    (scale_x, x_shrink_factor),
                    (x_offset, image_width),
                    plane_x..plane_x + plane_width,
                ),
                &upsample::Axis::new(
                    (scale_y, y_shrink_factor),
                    (y_offset, image_height),
                    plane_y..plane_y + plane_height,
                ),
            ),
            output,
            |sample| sample + sign_shift,
            || workspace.operation_control.check(),
        )?;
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
    tile: &'a TileToDecode<'a>,
    main_header: &MainHeader<'_>,
    workspace: &mut TileWorkspace,
    component: &ComponentParameters,
    component_index: usize,
    output_region: WantedOutput,
    backend: &mut Option<&mut dyn HtCodeBlockDecoder>,
    sign_shift: f32,
    round_irreversible_output: bool,
) -> Result<()> {
    let channel_data = &mut workspace.component_planes[component_index];
    let idwt_output = &mut workspace.reconstructed;

    let resolution_tile = ResolutionLevelView::new(
        &TileComponentView::new(tile, component)?,
        component.resolution_levels() - 1 - main_header.omitted_resolutions,
    )?;

    let (scale_x, scale_y) = (
        component.siz.separation_x.get(),
        component.siz.separation_y.get(),
    );
    let image_width = main_header.grid.output_size().width;
    let image_height = main_header.grid.output_size().height;
    let x_shrink_factor = main_header.grid.shared_separation.columns;
    let y_shrink_factor = main_header.grid.shared_separation.rows;
    let (x_offset, y_offset) = output_grid_offset(&main_header.grid);
    let region_x1 = output_region.upper_left.x + output_region.size.width;
    let region_y1 = output_region.upper_left.y + output_region.size.height;
    let output_width = output_region.size.width as usize;

    if idwt_output.placement == IdwtPlacement::ChannelPadding {
        // The IDWT wrote its last level, the window `reconstructed.area`, into
        // this plane's padding, and the tile covers the whole region.
        let region_rect = output_region_rect(&main_header.grid, output_region);
        let offset = |region: u32, window: u32| {
            region
                .checked_sub(window)
                .ok_or(DecodingError::CodeBlockDecodeFailure)
        };
        let shift = SampleShift::for_component(sign_shift, component, round_irreversible_output);
        channel_data
            .samples_f32
            .compact_from_padding(
                idwt_output.area.width() as usize,
                (
                    offset(region_rect.x.start(), idwt_output.area.x.start())? as usize,
                    offset(region_rect.y.start(), idwt_output.area.y.start())? as usize,
                ),
                (output_width, output_region.size.height as usize),
                |row| shift.apply(row),
            )
            .map_err(|_| DecodingError::CodeBlockDecodeFailure)?;
        idwt_output.placement = IdwtPlacement::Coefficients;
        return Ok(());
    }

    if scale_x == 1 && scale_y == 1 {
        let region_rect = output_region_rect(&main_header.grid, output_region);
        let region_rect_x0 = region_rect.x.start();
        let region_rect_y0 = region_rect.y.start();
        let region_rect_x1 = region_rect.x.end();
        let region_rect_y1 = region_rect.y.end();
        let copy_x0 = idwt_output
            .area
            .x
            .start()
            .max(resolution_tile.area.x.start())
            .max(region_rect_x0);
        let copy_y0 = idwt_output
            .area
            .y
            .start()
            .max(resolution_tile.area.y.start())
            .max(region_rect_y0);
        let copy_x1 = idwt_output
            .area
            .x
            .end()
            .min(resolution_tile.area.x.end())
            .min(region_rect_x1);
        let copy_y1 = idwt_output
            .area
            .y
            .end()
            .min(resolution_tile.area.y.end())
            .min(region_rect_y1);

        if idwt_output.placement == IdwtPlacement::ChannelPlane {
            // The row-streamed IDWT already wrote this overlap into the plane.
            let shift =
                SampleShift::for_component(sign_shift, component, round_irreversible_output);
            if copy_x0 < copy_x1 && copy_y0 < copy_y1 {
                let copy_width = (copy_x1 - copy_x0) as usize;
                for y in copy_y0..copy_y1 {
                    let start = (y - region_rect_y0) as usize * output_width
                        + (copy_x0 - region_rect_x0) as usize;
                    shift.apply(&mut channel_data.samples_f32[start..start + copy_width]);
                }
            }
            idwt_output.placement = IdwtPlacement::Coefficients;
            return Ok(());
        }

        let handled = if !round_irreversible_output || !component.has_fractional_samples() {
            if let Some(backend) = backend.as_deref_mut() {
                copy_x0 < copy_x1
                    && copy_y0 < copy_y1
                    && backend.decode_store_component(J2kStoreComponentJob {
                        input: &idwt_output.samples_f32,
                        input_width: idwt_output.area.width(),
                        source_x: copy_x0 - idwt_output.area.x.start(),
                        source_y: copy_y0 - idwt_output.area.y.start(),
                        copy_width: copy_x1 - copy_x0,
                        copy_height: copy_y1 - copy_y0,
                        output: &mut channel_data.samples_f32,
                        output_width: output_region.size.width,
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

        SampleShift::for_component(sign_shift, component, round_irreversible_output)
            .apply(&mut idwt_output.samples_f32);

        if copy_x0 < copy_x1 && copy_y0 < copy_y1 {
            let input_width = idwt_output.area.width() as usize;
            let copy_width = (copy_x1 - copy_x0) as usize;
            for y in copy_y0..copy_y1 {
                let src_start = (y - idwt_output.area.y.start()) as usize * input_width
                    + (copy_x0 - idwt_output.area.x.start()) as usize;
                let dst_start = (y - region_rect_y0) as usize * output_width
                    + (copy_x0 - region_rect_x0) as usize;
                channel_data.samples_f32[dst_start..dst_start + copy_width]
                    .copy_from_slice(&idwt_output.samples_f32[src_start..src_start + copy_width]);
            }
        }

        return Ok(());
    }

    SampleShift::for_component(sign_shift, component, round_irreversible_output)
        .apply(&mut idwt_output.samples_f32);

    upsample::spread(
        (&idwt_output.samples_f32[..], idwt_output.area),
        resolution_tile.area.intersect(idwt_output.area),
        (
            &upsample::Axis::new(
                (scale_x, x_shrink_factor),
                (x_offset, image_width),
                output_region.upper_left.x..region_x1,
            ),
            &upsample::Axis::new(
                (scale_y, y_shrink_factor),
                (y_offset, image_height),
                output_region.upper_left.y..region_y1,
            ),
        ),
        &mut channel_data.samples_f32,
        |sample| sample,
        || Ok(()),
    )?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::SampleShift;
    use crate::headers::segments::CodingStyle;
    use crate::j2c::codestream::{
        CodeBlockStyle, ComponentCoding, ComponentParameters, ComponentQuantization,
        QuantizationStyle, SizComponent, Transformation, WaveletAndBlockParameters,
    };
    use crate::measures::{SampleFormat, SizeExponents};

    /// An 8-bit component decoded with `transformation` and
    /// `quantization_style`.
    fn component(
        transformation: Transformation,
        quantization_style: QuantizationStyle,
    ) -> ComponentParameters {
        ComponentParameters {
            siz: SizComponent::of(8, false, (1, 1)),
            coding: ComponentCoding {
                style: CodingStyle::default(),
                parameters: WaveletAndBlockParameters {
                    decomposition_levels: 1,
                    code_block_exponents: SizeExponents {
                        width: 6,
                        height: 6,
                    },
                    code_block_style: CodeBlockStyle::default(),
                    transformation,
                    precinct_exponents: alloc::vec![(15, 15); 2],
                },
            },
            quantization: ComponentQuantization {
                style: quantization_style,
                guard_bits: 2,
                step_sizes: alloc::vec![],
            },
            roi_shift: 0,
        }
    }

    #[test]
    fn integer_store_uses_region_stride_and_reference_grid_offsets() {
        use super::{DecodedComponentPlane, Rect, TileWorkspace, WantedOutput};
        let bytes =
            include_bytes!("../../../fixtures/image_origin/openjpeg_71x53_origin5x3_53.j2k");
        let mut image = crate::Image::new(bytes, &crate::DecodeSettings::default()).unwrap();
        // Reuse the fixture's odd-origin geometry with an exact sample domain;
        // this test supplies IDWT output directly and never decodes its packets.
        image.main_header.components[0].siz.depth.bits = 29;
        let tiles = crate::j2c::tile::parse(
            &mut crate::reader::BitCursor::new(image.tile_part_bytes),
            &image.main_header,
            0,
        )
        .unwrap();
        let tile = &tiles[0];
        assert!(!tile.multiple_component_transformation);
        let component = &tile.components[0];
        let mut context = TileWorkspace {
            wanted_output: Some(WantedOutput::from_tuple((2, 4, 3, 2))),
            ..TileWorkspace::default()
        };
        context.component_planes.push(DecodedComponentPlane {
            samples_f32: crate::math::PaddedSamples::empty(),
            samples_i64: Some(vec![-1; 6]),
            sample_format: SampleFormat {
                bits: 29,
                signed: false,
            },
        });
        context.reconstructed.area = Rect::with_size(6, 6, 5, 4);
        context.reconstructed.samples_i64 = (0..20).map(|value| (1_i64 << 26) + value).collect();
        super::store_i64(tile, &image.main_header, &mut context, component, 0).unwrap();
        let level_shift = (1_i64 << 28) + (1_i64 << 26);
        assert_eq!(
            context.component_planes[0].samples_i64.as_ref().unwrap(),
            &[6, 7, 8, 11, 12, 13].map(|value| value + level_shift)
        );
    }

    #[test]
    fn irreversible_level_shift_rounds_in_the_centered_domain() {
        let irreversible = component(Transformation::Irreversible97, QuantizationStyle::Expounded);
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
        let quantized = component(Transformation::Reversible53, QuantizationStyle::Expounded);
        let mut samples = [f32::from_bits(0xc117_fffc), -9.5, -8.5];
        SampleShift::for_component(128.0, &quantized, true).apply(&mut samples);
        assert_eq!(
            samples.map(f32::to_bits),
            [119.0, 118.0, 120.0].map(f32::to_bits)
        );
    }

    #[test]
    fn component_output_preserves_irreversible_fractional_samples() {
        let irreversible = component(Transformation::Irreversible97, QuantizationStyle::Expounded);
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
        let reversible = component(Transformation::Reversible53, QuantizationStyle::None);
        let mut samples = [-9.5, -8.5];
        SampleShift::for_component(128.0, &reversible, true).apply(&mut samples);
        assert_eq!(samples.map(f32::to_bits), [118.5, 119.5].map(f32::to_bits));
    }
}
