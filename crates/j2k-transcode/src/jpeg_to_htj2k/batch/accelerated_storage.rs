// SPDX-License-Identifier: MIT OR Apache-2.0
// j2k-coverage: shared-accelerator-host

use super::super::native_rules::{compact_route_accepts, packet_route_accepts};
use super::{
    add_dwt97_batch_stage_timings, dct_blocks_to_8x8_f64, htj2k97_codeblock_options,
    i16_htj2k97_jobs_for_batch_group, record_accelerator_attempt, record_batch_dispatch,
    validate_component_block_grid, BatchComponentRef, DctGridI16ToHtj2k97CodeBlockBatch,
    DctGridToHtj2k97CodeBlockJob, DctToWaveletStageAccelerator, Float97BatchTile,
    Htj2k97CodeBlockOptions, IndexedParallelIterator, Instant, IntoParallelRefIterator,
    JpegToHtj2kError, JpegToHtj2kOptions, ParallelIterator, PreencodedHtj2k97CompactComponent,
    PreencodedHtj2k97Component, TranscodeTimingReport,
};
use crate::allocation::{try_extend_from_slice, try_vec_filled, try_vec_with_capacity};
use crate::PreencodedHtj2k97CompactBatchGroups;

fn exact_required_magnitude_bounds(
    accelerator: &impl DctToWaveletStageAccelerator,
    expected_count: usize,
) -> Result<Option<&[u8]>, JpegToHtj2kError> {
    let bounds = accelerator.last_htj2k97_required_magnitude_bounds();
    if bounds.is_empty() {
        return Ok(None);
    }
    if bounds.len() != expected_count {
        return Err(JpegToHtj2kError::Validation(
            "9/7 preencoded accelerator returned wrong magnitude-bound count",
        ));
    }
    Ok(Some(bounds))
}

pub(in super::super) fn store_compact_preencoded_component(
    tile: &mut Float97BatchTile,
    component_index: usize,
    batch_payload: &[u8],
    mut component: PreencodedHtj2k97CompactComponent,
) -> Result<(), JpegToHtj2kError> {
    if component_index >= tile.preencoded_compact_components.len() {
        return Err(JpegToHtj2kError::Validation(
            "compact preencoded component index out of range",
        ));
    }

    for resolution in &mut component.resolutions {
        for subband in &mut resolution.subbands {
            for block in &mut subband.code_blocks {
                if block.payload_range.start > block.payload_range.end
                    || block.payload_range.end > batch_payload.len()
                {
                    return Err(JpegToHtj2kError::Validation(
                        "compact preencoded payload range out of bounds",
                    ));
                }
                let start = tile.preencoded_compact_payload.len();
                try_extend_from_slice(
                    &mut tile.preencoded_compact_payload,
                    &batch_payload[block.payload_range.clone()],
                )?;
                let end = tile.preencoded_compact_payload.len();
                block.payload_range = start..end;
            }
        }
    }

    tile.preencoded_compact_components[component_index] = Some(component);
    Ok(())
}

pub(in super::super) fn try_store_grouped_i16_preencoded_float97_batches<
    A: DctToWaveletStageAccelerator,
>(
    groups: &[Vec<BatchComponentRef>],
    tiles: &mut [Float97BatchTile],
    options: &JpegToHtj2kOptions,
    accelerator: &mut A,
    timings: &mut TranscodeTimingReport,
) -> Result<Vec<bool>, JpegToHtj2kError> {
    let mut handled = try_vec_filled(groups.len(), false)?;
    if !accelerator.supports_htj2k97_i16_preencoded_batch()
        || options.validate_against_float_reference
        || !packet_route_accepts(&options.encode_options)
        || groups.len() <= 1
    {
        return Ok(handled);
    }

    let mut eligible_indices = try_vec_with_capacity(groups.len())?;
    for (index, group) in groups.iter().enumerate() {
        let eligible = group
            .iter()
            .all(|component_ref| tiles[component_ref.tile_index].decomposition_levels == 1);
        if eligible {
            eligible_indices.push(index);
        }
    }
    if eligible_indices.len() <= 1 {
        return Ok(handled);
    }

    let codeblock_options = htj2k97_codeblock_options(&options.encode_options);
    let total_jobs = eligible_indices
        .iter()
        .map(|&index| groups[index].len())
        .fold(0usize, usize::saturating_add);
    record_accelerator_attempt(timings, total_jobs);
    let accelerator_start = Instant::now();
    let mut jobs_by_group = try_vec_with_capacity(eligible_indices.len())?;
    for &index in &eligible_indices {
        jobs_by_group.push(i16_htj2k97_jobs_for_batch_group(&groups[index], tiles)?);
    }
    let mut batches = try_vec_with_capacity(jobs_by_group.len())?;
    for jobs in &jobs_by_group {
        batches.push(DctGridI16ToHtj2k97CodeBlockBatch { jobs });
    }

    // Compact payloads only when the native compact route accepts the
    // options; otherwise the owned preencoded hook, which every packet-input
    // option suits, keeps the HT encode on the device.
    let compact_grouped_components = if accelerator.supports_htj2k97_compact_preencoded_batch()
        && compact_route_accepts(&options.encode_options)
    {
        accelerator
            .dct_grid_i16_to_htj2k97_compact_preencoded_batch_groups(&batches, codeblock_options)
            .map_err(JpegToHtj2kError::Accelerator)?
    } else {
        None
    };
    if let Some(compact_grouped_components) = compact_grouped_components {
        add_dwt97_batch_stage_timings(timings, accelerator);
        let required_magnitude_bounds = exact_required_magnitude_bounds(accelerator, total_jobs)?;
        timings.dct_to_wavelet_accelerator_us = timings
            .dct_to_wavelet_accelerator_us
            .saturating_add(accelerator_start.elapsed().as_micros());
        store_grouped_compact_preencoded_components(
            groups,
            &eligible_indices,
            tiles,
            timings,
            compact_grouped_components,
            required_magnitude_bounds,
            &mut handled,
        )?;
        return Ok(handled);
    }

    let grouped_components = accelerator
        .dct_grid_i16_to_htj2k97_preencoded_batch_groups(&batches, codeblock_options)
        .map_err(JpegToHtj2kError::Accelerator)?;
    timings.dct_to_wavelet_accelerator_us = timings
        .dct_to_wavelet_accelerator_us
        .saturating_add(accelerator_start.elapsed().as_micros());

    if let Some(grouped_components) = grouped_components {
        add_dwt97_batch_stage_timings(timings, accelerator);
        let required_magnitude_bounds = exact_required_magnitude_bounds(accelerator, total_jobs)?;
        store_grouped_preencoded_components(
            groups,
            &eligible_indices,
            tiles,
            timings,
            grouped_components,
            required_magnitude_bounds,
            &mut handled,
        )?;
    }
    Ok(handled)
}

fn store_grouped_compact_preencoded_components(
    groups: &[Vec<BatchComponentRef>],
    eligible_indices: &[usize],
    tiles: &mut [Float97BatchTile],
    timings: &mut TranscodeTimingReport,
    compact_batch: PreencodedHtj2k97CompactBatchGroups,
    required_magnitude_bounds: Option<&[u8]>,
    handled: &mut [bool],
) -> Result<(), JpegToHtj2kError> {
    let PreencodedHtj2k97CompactBatchGroups {
        payload,
        groups: compact_groups,
    } = compact_batch;
    store_grouped_components(
        groups,
        eligible_indices,
        tiles,
        timings,
        compact_groups,
        required_magnitude_bounds,
        handled,
        [
            "9/7 grouped i16 compact preencoded accelerator returned wrong group count",
            "9/7 grouped i16 compact preencoded accelerator returned wrong component count",
        ],
        |tile, component_index, component| {
            store_compact_preencoded_component(tile, component_index, &payload, component)
        },
    )
}

fn store_grouped_preencoded_components(
    groups: &[Vec<BatchComponentRef>],
    eligible_indices: &[usize],
    tiles: &mut [Float97BatchTile],
    timings: &mut TranscodeTimingReport,
    grouped_components: Vec<Vec<PreencodedHtj2k97Component>>,
    required_magnitude_bounds: Option<&[u8]>,
    handled: &mut [bool],
) -> Result<(), JpegToHtj2kError> {
    store_grouped_components(
        groups,
        eligible_indices,
        tiles,
        timings,
        grouped_components,
        required_magnitude_bounds,
        handled,
        [
            "9/7 grouped i16 preencoded accelerator returned wrong group count",
            "9/7 grouped i16 preencoded accelerator returned wrong component count",
        ],
        |tile, component_index, component| {
            tile.preencoded_components[component_index] = Some(component);
            Ok(())
        },
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "group storage keeps index mapping, timing, bounds and typed storage policy together"
)]
fn store_grouped_components<C>(
    groups: &[Vec<BatchComponentRef>],
    eligible_indices: &[usize],
    tiles: &mut [Float97BatchTile],
    timings: &mut TranscodeTimingReport,
    grouped_components: Vec<Vec<C>>,
    required_magnitude_bounds: Option<&[u8]>,
    handled: &mut [bool],
    errors: [&'static str; 2],
    mut store: impl FnMut(&mut Float97BatchTile, usize, C) -> Result<(), JpegToHtj2kError>,
) -> Result<(), JpegToHtj2kError> {
    if grouped_components.len() != eligible_indices.len() {
        return Err(JpegToHtj2kError::Validation(errors[0]));
    }
    let mut required_magnitude_bounds = required_magnitude_bounds.unwrap_or(&[]).iter().copied();
    for (&group_index, components) in eligible_indices.iter().zip(grouped_components) {
        let group = &groups[group_index];
        store_component_batch(
            group,
            tiles,
            timings,
            components,
            &mut required_magnitude_bounds,
            errors[1],
            &mut store,
        )?;
        handled[group_index] = true;
    }
    Ok(())
}

fn store_component_batch<C>(
    group: &[BatchComponentRef],
    tiles: &mut [Float97BatchTile],
    timings: &mut TranscodeTimingReport,
    components: Vec<C>,
    required_magnitude_bounds: &mut impl Iterator<Item = u8>,
    count_error: &'static str,
    mut store: impl FnMut(&mut Float97BatchTile, usize, C) -> Result<(), JpegToHtj2kError>,
) -> Result<(), JpegToHtj2kError> {
    if components.len() != group.len() {
        return Err(JpegToHtj2kError::Validation(count_error));
    }
    timings.component_count = timings.component_count.saturating_add(group.len());
    record_batch_dispatch(timings, group.len());
    for (component_ref, component) in group.iter().copied().zip(components) {
        tiles[component_ref.tile_index]
            .include_required_ht_magnitude_bound(required_magnitude_bounds.next());
        store(
            &mut tiles[component_ref.tile_index],
            component_ref.component_index,
            component,
        )?;
    }
    Ok(())
}

pub(in super::super) fn try_store_prequantized_float97_batch_group<
    A: DctToWaveletStageAccelerator,
>(
    group: &[BatchComponentRef],
    tiles: &mut [Float97BatchTile],
    options: &JpegToHtj2kOptions,
    accelerator: &mut A,
    timings: &mut TranscodeTimingReport,
) -> Result<bool, JpegToHtj2kError> {
    // Device code blocks use the canonical quantizer, which the CPU applies
    // only on the prequantized route; other options keep float bands so the
    // native encoder quantizes every backend's output identically.
    if !(accelerator.supports_htj2k97_codeblock_batch()
        || accelerator.supports_htj2k97_i16_preencoded_batch())
        || options.validate_against_float_reference
        || !packet_route_accepts(&options.encode_options)
        || group
            .iter()
            .any(|component_ref| tiles[component_ref.tile_index].decomposition_levels != 1)
    {
        return Ok(false);
    }

    let codeblock_options = htj2k97_codeblock_options(&options.encode_options);
    if try_store_i16_preencoded_float97_batch_group(
        group,
        tiles,
        codeblock_options,
        compact_route_accepts(&options.encode_options),
        accelerator,
        timings,
    )? {
        return Ok(true);
    }
    try_store_f64_prequantized_float97_batch_group(
        group,
        tiles,
        codeblock_options,
        accelerator,
        timings,
    )
}

fn try_store_i16_preencoded_float97_batch_group<A: DctToWaveletStageAccelerator>(
    group: &[BatchComponentRef],
    tiles: &mut [Float97BatchTile],
    codeblock_options: Htj2k97CodeBlockOptions,
    compact_route: bool,
    accelerator: &mut A,
    timings: &mut TranscodeTimingReport,
) -> Result<bool, JpegToHtj2kError> {
    if !accelerator.supports_htj2k97_i16_preencoded_batch() {
        return Ok(false);
    }
    let jobs = i16_htj2k97_jobs_for_batch_group(group, tiles)?;
    record_accelerator_attempt(timings, group.len());
    let accelerator_start = Instant::now();
    let compact_preencoded_components =
        if compact_route && accelerator.supports_htj2k97_compact_preencoded_batch() {
            accelerator
                .dct_grid_i16_to_htj2k97_compact_preencoded_batch(&jobs, codeblock_options)
                .map_err(JpegToHtj2kError::Accelerator)?
        } else {
            None
        };
    if let Some(compact_batch) = compact_preencoded_components {
        add_dwt97_batch_stage_timings(timings, accelerator);
        let required_magnitude_bounds = exact_required_magnitude_bounds(accelerator, group.len())?;
        timings.dct_to_wavelet_accelerator_us = timings
            .dct_to_wavelet_accelerator_us
            .saturating_add(accelerator_start.elapsed().as_micros());
        let mut required_magnitude_bounds =
            required_magnitude_bounds.unwrap_or(&[]).iter().copied();
        store_component_batch(
            group,
            tiles,
            timings,
            compact_batch.components,
            &mut required_magnitude_bounds,
            "9/7 i16 compact preencoded accelerator returned wrong component count",
            |tile, component_index, component| {
                store_compact_preencoded_component(
                    tile,
                    component_index,
                    &compact_batch.payload,
                    component,
                )
            },
        )?;
        return Ok(true);
    }

    let preencoded_components = accelerator
        .dct_grid_i16_to_htj2k97_preencoded_batch(&jobs, codeblock_options)
        .map_err(JpegToHtj2kError::Accelerator)?;
    timings.dct_to_wavelet_accelerator_us = timings
        .dct_to_wavelet_accelerator_us
        .saturating_add(accelerator_start.elapsed().as_micros());
    let Some(components) = preencoded_components else {
        return Ok(false);
    };
    add_dwt97_batch_stage_timings(timings, accelerator);
    let required_magnitude_bounds = exact_required_magnitude_bounds(accelerator, group.len())?;
    let mut required_magnitude_bounds = required_magnitude_bounds.unwrap_or(&[]).iter().copied();
    store_component_batch(
        group,
        tiles,
        timings,
        components,
        &mut required_magnitude_bounds,
        "9/7 i16 preencoded accelerator returned wrong component count",
        |tile, component_index, component| {
            tile.preencoded_components[component_index] = Some(component);
            Ok(())
        },
    )?;
    Ok(true)
}

fn try_store_f64_prequantized_float97_batch_group<A: DctToWaveletStageAccelerator>(
    group: &[BatchComponentRef],
    tiles: &mut [Float97BatchTile],
    codeblock_options: Htj2k97CodeBlockOptions,
    accelerator: &mut A,
    timings: &mut TranscodeTimingReport,
) -> Result<bool, JpegToHtj2kError> {
    let repack_start = Instant::now();
    let mut block_results = try_vec_with_capacity(group.len())?;
    group
        .par_iter()
        .map(|component_ref| {
            dct_blocks_to_8x8_f64(
                &tiles[component_ref.tile_index].jpeg.components[component_ref.component_index]
                    .dequantized_blocks,
            )
        })
        .collect_into_vec(&mut block_results);
    let mut block_storage = try_vec_with_capacity(block_results.len())?;
    for blocks in block_results {
        block_storage.push(blocks?);
    }
    timings.jpeg_dct_repack_us = timings
        .jpeg_dct_repack_us
        .saturating_add(repack_start.elapsed().as_micros());

    let mut jobs = try_vec_with_capacity(group.len())?;
    for (component_ref, blocks) in group.iter().zip(block_storage.iter()) {
        let tile = &tiles[component_ref.tile_index];
        let component = &tile.jpeg.components[component_ref.component_index];
        let (x_rsiz, y_rsiz) = tile.component_sampling[component_ref.component_index];
        validate_component_block_grid(component)?;
        jobs.push(DctGridToHtj2k97CodeBlockJob {
            blocks,
            block_cols: component.block_cols as usize,
            block_rows: component.block_rows as usize,
            width: component.width as usize,
            height: component.height as usize,
            x_rsiz,
            y_rsiz,
        });
    }

    record_accelerator_attempt(timings, group.len());
    let accelerator_start = Instant::now();
    let preencoded_components = accelerator
        .dct_grid_to_htj2k97_preencoded_batch(&jobs, codeblock_options)
        .map_err(JpegToHtj2kError::Accelerator)?;
    if let Some(components) = preencoded_components {
        let required_magnitude_bounds = exact_required_magnitude_bounds(accelerator, group.len())?;
        add_dwt97_batch_stage_timings(timings, accelerator);
        timings.dct_to_wavelet_accelerator_us = timings
            .dct_to_wavelet_accelerator_us
            .saturating_add(accelerator_start.elapsed().as_micros());
        let mut required_magnitude_bounds =
            required_magnitude_bounds.unwrap_or(&[]).iter().copied();
        store_component_batch(
            group,
            tiles,
            timings,
            components,
            &mut required_magnitude_bounds,
            "9/7 preencoded accelerator returned wrong component count",
            |tile, component_index, component| {
                tile.preencoded_components[component_index] = Some(component);
                Ok(())
            },
        )?;
        return Ok(true);
    }

    let accelerated_components = accelerator
        .dct_grid_to_htj2k97_codeblock_batch(&jobs, codeblock_options)
        .map_err(JpegToHtj2kError::Accelerator)?;
    timings.dct_to_wavelet_accelerator_us = timings
        .dct_to_wavelet_accelerator_us
        .saturating_add(accelerator_start.elapsed().as_micros());

    let Some(components) = accelerated_components else {
        return Ok(false);
    };
    add_dwt97_batch_stage_timings(timings, accelerator);
    store_component_batch(
        group,
        tiles,
        timings,
        components,
        &mut std::iter::empty(),
        "9/7 code-block accelerator returned wrong component count",
        |tile, component_index, component| {
            tile.prequantized_components[component_index] = Some(component);
            Ok(())
        },
    )?;
    Ok(true)
}
