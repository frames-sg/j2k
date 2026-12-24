//! From the tiles of a codestream to the samples of each component: the order
//! of the stages, and what they hand on.

use alloc::vec::Vec;

use super::build::{
    CodeBlockRecord, DecompositionLevelRecord, LayerRecord, PrecinctRecord, SegmentShareRecord,
    SubBandKind, SubBandRecord,
};
use super::codestream::{ComponentParameters, MainHeader, QuantizationStyle, Transformation};
use super::ht_block_decode;
use super::roi::{roi_required_output_margin, tile_intersects_output_region};
use super::tag_tree::TagTreeNode;
use super::tile::{ParsedTiles, ResolutionLevelView, TileComponentView, TileToDecode};
use super::work::StructureWork;
use super::{bitplane, build, idwt, mct, segment, tile, DecodedComponentPlane};
use crate::error::{
    ColorError, DecodingError, DirectPlanUnsupportedReason, Result, TileError, ValidationError,
};
use crate::j2c::segment::MAX_BITPLANE_COUNT;
use crate::measures::{Dimensions, Position};
use crate::profile;
use crate::reader::BitCursor;
use crate::{
    add_roi_shift_to_bitplanes, apply_roi_maxshift_inverse_i64, checked_decode_sample_count,
    decode_j2k_code_block_scalar_with_workspace,
    decode_j2k_code_block_scalar_with_workspace_midpoint, ComponentRowSink, HtCodeBlockBatchJob,
    HtCodeBlockDecodeJob, HtCodeBlockDecoder, HtOwnedCodeBlockBatchJob, HtOwnedSubBandPlan,
    HtSubBandDecodeJob, J2kCodeBlockBatchJob, J2kCodeBlockDecodeJob, J2kCodeBlockDecodeWorkspace,
    J2kCodeBlockStyle, J2kDirectBandId, J2kDirectColorPlan, J2kDirectGrayscalePlan,
    J2kDirectGrayscaleStep, J2kDirectIdwtStep, J2kDirectStoreStep, J2kOwnedCodeBlockBatchJob,
    J2kOwnedSubBandPlan, J2kRect, J2kStoreComponentJob, J2kSubBandDecodeJob, J2kSubBandType,
    J2kWaveletTransform,
};
use core::ops::Range;

mod allocation;
mod banded_tier1;
mod direct_plan;
#[cfg(feature = "parallel")]
mod parallel_bands;
mod peak;
mod planes_floor;
mod reuse;
mod reversible_exact;
#[cfg(test)]
pub(crate) use reversible_exact::{keeping_wide_samples, with_integer_lanes};
pub(crate) use reversible_exact::{LineCheck, StreamedSamples};
mod state;
mod store;
mod subband;
#[cfg(all(test, feature = "parallel"))]
pub(crate) use self::subband::MIN_BAND_WORK;
mod subband_params;
mod tier1;
#[cfg(feature = "parallel")]
mod tile_workers;
mod workspace;
pub(crate) use self::allocation::DecodeAllocationBudget;
use self::direct_plan::collect_classic_code_block_data;
pub(crate) use self::direct_plan::{
    build_component_grid_color_plan, build_direct_color_plan, build_direct_grayscale_plan,
    BlocksInFileRequest, ReferencedLayout,
};
pub(crate) use self::peak::{record_workspace, WorkspaceBytes, WorkspacePeak};
pub(crate) use self::planes_floor::full_decode_planes_floor;
#[cfg(any(test, feature = "std"))]
pub(crate) use self::reuse::is_capacity_error;
pub(crate) use self::state::{TileComponentRecord, TileRecords, TileWorkspace};
use self::store::{
    apply_inverse_mct_per_tile, apply_sign_shift_after_mct, fused_last_level,
    publish_exact_planes_as_floats, store, store_last_level_bands,
};
#[cfg(feature = "parallel")]
use self::store::{store_rows, TileRows};
use self::subband::{
    code_block_required_by_index, count_classic_code_blocks, count_ht_code_blocks,
    decode_component_tile_bit_planes,
};
#[cfg(all(test, feature = "parallel"))]
use self::subband::{
    copy_decoded_classic_blocks_to_sub_band, copy_decoded_ht_blocks_to_sub_band,
    DecodedBlockToPlace,
};
#[cfg(test)]
pub(crate) use self::subband::{
    should_decode_classic_sub_band_in_parallel, should_decode_ht_sub_band_in_parallel,
};
pub(crate) use self::subband_params::sub_band_decode_parameters;
use self::subband_params::{
    classic_decode_job_parameters, ht_code_block_has_decodable_passes, SubBandDecodeParameters,
};
pub use self::workspace::{
    CpuDecodeParallelism, DecoderContext, DecoderWorkspace, DecoderWorkspaceStats,
};

#[cfg(test)]
pub(crate) fn decode_with_capacity_retry<'a>(
    data: &'a [u8],
    main_header: &MainHeader<'a>,
    retained_image_bytes: usize,
    ctx: &mut DecoderContext<'a>,
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    #[cfg(feature = "std")] directory: Option<
        &alloc::sync::Arc<super::segment::directory::PacketDirectory>,
    >,
) -> Result<()> {
    decode_rows_with_capacity_retry(
        data,
        main_header,
        retained_image_bytes,
        ctx,
        ht_decoder,
        &mut None,
        #[cfg(feature = "std")]
        directory,
    )
}

/// [`decode_with_capacity_retry`] that hands a region decode's samples to
/// `row_sink` as they are finished, when every tile can stream them (see
/// [`streams_rows`]). Otherwise the samples land in the component planes as
/// usual, and `ctx` records which happened.
pub(crate) fn decode_rows_with_capacity_retry<'a>(
    data: &'a [u8],
    main_header: &MainHeader<'a>,
    retained_image_bytes: usize,
    ctx: &mut DecoderContext<'a>,
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    row_sink: &mut Option<&mut dyn ComponentRowSink>,
    #[cfg(feature = "std")] directory: Option<
        &alloc::sync::Arc<super::segment::directory::PacketDirectory>,
    >,
) -> Result<()> {
    run_decode_with_capacity_retry(ctx, |ctx| {
        decode(
            data,
            main_header,
            retained_image_bytes,
            ctx,
            ht_decoder,
            row_sink,
            #[cfg(feature = "std")]
            directory,
        )
    })
}

fn run_decode_with_capacity_retry<'a>(
    ctx: &mut DecoderContext<'a>,
    mut decode: impl FnMut(&mut DecoderContext<'a>) -> Result<()>,
) -> Result<()> {
    ctx.operation_control().check()?;
    ctx.storage.release_all_allocations();
    let retained_component_bytes = ctx.tile_decode_context.retained_channel_bytes()?;
    let retained_tier1_bytes = ctx.tile_decode_context.retained_tier1_bytes()?;
    let retained_idwt_bytes = ctx.tile_decode_context.idwt_capacity_bytes()?;
    let retained_scratch_bytes = retained_tier1_bytes
        .checked_add(retained_idwt_bytes)
        .ok_or(ValidationError::ImageTooLarge)?;
    ctx.record_decode_start(
        retained_component_bytes,
        retained_tier1_bytes,
        retained_idwt_bytes,
    );

    ctx.tile_decode_context.streamed_samples = 0;
    ctx.tile_decode_context.exact_rct_tiles.clear();
    let first_result = decode(ctx);
    let result = ctx.retry_without_retained_scratch_on_capacity(
        retained_scratch_bytes,
        first_result,
        &mut decode,
    );

    ctx.release_storage_after_decode(result.is_ok());
    ctx.tile_decode_context.exact_rct_tiles = Vec::new();
    let retained_component_bytes = ctx.tile_decode_context.retained_channel_bytes()?;
    let retained_tier1_bytes = ctx.tile_decode_context.retained_tier1_bytes()?;
    let retained_idwt_bytes = ctx.tile_decode_context.idwt_capacity_bytes()?;
    ctx.record_decode_complete(
        retained_component_bytes,
        retained_tier1_bytes,
        retained_idwt_bytes,
    );
    result
}

pub(crate) fn prepare_region_tiles<'a>(
    data: &'a [u8],
    main_header: &MainHeader<'a>,
    retained_image_bytes: usize,
    ctx: &mut DecoderContext<'a>,
) -> Result<ParsedTiles<'a>> {
    // The parsed graph remains live for the complete region session. Start it
    // from a fresh lifetime-free workspace so its baseline is exact and later
    // stripe allocations can account the retained graph explicitly.
    ctx.release_reusable_allocations();
    let mut reader = BitCursor::with_stop_flag(data, ctx.operation_control().cancellation());
    let tiles = tile::parse(&mut reader, main_header, retained_image_bytes)?;
    if tiles.is_empty() {
        return Err(TileError::Invalid.into());
    }
    Ok(tiles)
}

pub(crate) fn decode_preparsed_with_capacity_retry<'a>(
    main_header: &MainHeader<'a>,
    retained_image_bytes: usize,
    tiles: &ParsedTiles<'a>,
    ctx: &mut DecoderContext<'a>,
) -> Result<()> {
    run_decode_with_capacity_retry(ctx, |ctx| {
        decode_preparsed(main_header, retained_image_bytes, tiles, ctx)
    })
}

fn decode_preparsed<'a>(
    main_header: &MainHeader<'a>,
    retained_image_bytes: usize,
    tiles: &ParsedTiles<'a>,
    ctx: &mut DecoderContext<'a>,
) -> Result<()> {
    let reused_baseline = ctx.prepare_reused_decode_baseline(retained_image_bytes)?;
    let structural_workspace_bytes = reused_baseline
        .parser_live
        .checked_add(tiles.metadata_owner_bytes())
        .ok_or(ValidationError::ImageTooLarge)?;
    if structural_workspace_bytes > crate::DEFAULT_MAX_DECODE_BYTES {
        return Err(ValidationError::ImageTooLarge.into());
    }
    let profile_enabled = profile::profile_stages_enabled();
    decode_parsed_tiles(
        main_header,
        tiles,
        structural_workspace_bytes,
        reused_baseline,
        ctx,
        &mut None,
        &mut None,
        profile_enabled,
        DecodeProfileTimings::default(),
        profile::profile_now(profile_enabled),
    )
}

fn decode<'a>(
    data: &'a [u8],
    main_header: &MainHeader<'a>,
    retained_image_bytes: usize,
    ctx: &mut DecoderContext<'a>,
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    row_sink: &mut Option<&mut dyn ComponentRowSink>,
    #[cfg(feature = "std")] directory: Option<
        &alloc::sync::Arc<super::segment::directory::PacketDirectory>,
    >,
) -> Result<()> {
    let mut reused_baseline = ctx.prepare_reused_decode_baseline(retained_image_bytes)?;
    let profile_enabled = profile::profile_stages_enabled();
    let total_start = profile::profile_now(profile_enabled);
    let mut profile_timings = DecodeProfileTimings::default();
    let stage_start = profile::profile_now(profile_enabled);
    if let Some(tiles) = &main_header.parsed_tiles {
        ctx.operation_control().check()?;
        return decode_parsed_tiles(
            main_header,
            tiles,
            reused_baseline.parser_live,
            reused_baseline,
            ctx,
            ht_decoder,
            row_sink,
            profile_enabled,
            profile_timings,
            total_start,
        );
    }
    let mut reader = BitCursor::with_stop_flag(data, ctx.operation_control().cancellation());
    let mut parsed_tiles = tile::parse(&mut reader, main_header, reused_baseline.parser_live);
    if reused_baseline.scratch_capacity == 0
        && reused_baseline.channel_capacity != 0
        && matches!(
            parsed_tiles.as_ref(),
            Err(error) if reuse::is_capacity_error(error)
        )
    {
        // Retained component buffers are an optimization, not a reason for an
        // otherwise valid decode to fail its aggregate allocation cap.
        ctx.discard_reused_channels();
        reused_baseline = reuse::ReusedDecodeBaseline {
            parser_live: retained_image_bytes,
            channel_capacity: 0,
            scratch_capacity: 0,
        };
        reader = BitCursor::with_stop_flag(data, ctx.operation_control().cancellation());
        parsed_tiles = tile::parse(&mut reader, main_header, reused_baseline.parser_live);
    }
    let tiles = parsed_tiles?;
    #[cfg(feature = "std")]
    let tiles = {
        let mut tiles = tiles;
        tiles.set_packet_directory(directory.cloned());
        tiles
    };
    profile_timings.parse_tiles_us += profile::elapsed_us(stage_start);

    decode_parsed_tiles(
        main_header,
        &tiles,
        tiles.structural_workspace_bytes(),
        reused_baseline,
        ctx,
        ht_decoder,
        row_sink,
        profile_enabled,
        profile_timings,
        total_start,
    )
}

fn finalize_deferred_last_level(
    tiles: &ParsedTiles<'_>,
    workspace: &mut TileWorkspace,
) -> Result<()> {
    // Planes holding a last level's sub-bands need the deferred MCT's pack or
    // the single-component native grayscale pack.
    let Some(level) = workspace.fused_last_level.take() else {
        return Ok(());
    };
    if workspace.defer_native_last_level
        && tiles.len() == 1
        && !tiles[0].multiple_component_transformation
        && workspace.component_planes.len() == 1
    {
        let info = &tiles[0].components[0];
        let shift = mct::SampleShift::for_component(
            info.level_shift_f32(),
            info,
            workspace.round_irreversible_output,
        );
        workspace.deferred_native_last_level = Some((level, mct::NativePackTransform::Gray(shift)));
        Ok(())
    } else if workspace.defer_native_last_level
        && tiles.len() == 1
        && workspace.component_planes.len() == 3
    {
        workspace.deferred_native_last_level = Some((
            level,
            mct::NativePackTransform::Rgb {
                mct: tiles[0].multiple_component_transformation,
            },
        ));
        Ok(())
    } else {
        Err(DecodingError::IncompletePlaneStore.into())
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "the parsed decode boundary keeps graph ownership, allocation baseline, adapter, and profiling state explicit"
)]
fn decode_parsed_tiles<'a>(
    main_header: &MainHeader<'a>,
    tiles: &ParsedTiles<'a>,
    structural_workspace_bytes: usize,
    reused_baseline: reuse::ReusedDecodeBaseline,
    ctx: &mut DecoderContext<'a>,
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    row_sink: &mut Option<&mut dyn ComponentRowSink>,
    profile_enabled: bool,
    mut profile_timings: DecodeProfileTimings,
    total_start: Option<profile::ProfileInstant>,
) -> Result<()> {
    let first_tile = tiles.first().ok_or(TileError::Invalid)?;
    ensure_tiles_share_sample_type(tiles)?;
    let (structural_workspace_bytes, reused_baseline, cpu_decode_parallelism) = choose_region_idwt(
        main_header,
        tiles,
        ctx,
        (ht_decoder.is_some(), row_sink.is_some()),
        structural_workspace_bytes,
        reused_baseline,
    )?;
    let stream_rows = ctx.tile_decode_context.stream_rows;
    // The row-streamed IDWT writes rows straight into the planes, so they
    // need no padding.
    let last_idwt_level_padding = last_idwt_level_padding(
        main_header,
        tiles,
        ctx.tile_decode_context.wanted_output,
        ht_decoder.is_some(),
    )
    .filter(|_| !ctx.tile_decode_context.line_region_idwt);
    #[cfg(test)]
    let last_idwt_level_padding =
        last_idwt_level_padding.filter(|_| !ctx.tile_decode_context.separate_last_idwt_level);
    let retained_decode_baseline = ctx.reset(
        main_header,
        first_tile,
        structural_workspace_bytes,
        reused_baseline.channel_capacity,
        ht_decoder.is_some(),
        last_idwt_level_padding,
    )?;
    let retained_decode_base_without_scratch = retained_decode_baseline
        .checked_sub(reused_baseline.scratch_capacity)
        .ok_or(ValidationError::ImageTooLarge)?;
    let (tile_ctx, storage) = (&mut ctx.tile_decode_context, &mut ctx.storage);

    // Under Auto, the tiles may decode at once on worker contexts. On any
    // failure the loop below decodes every tile again, in order.
    #[cfg(feature = "parallel")]
    let decoded_by_workers = cpu_decode_parallelism == CpuDecodeParallelism::Auto
        && ht_decoder.is_none()
        && !profile_enabled
        && tile_workers::decode(
            main_header,
            tiles,
            tile_ctx,
            retained_decode_baseline,
            row_sink,
        );
    #[cfg(not(feature = "parallel"))]
    let decoded_by_workers = false;

    tile_ctx.fused_last_level = None;
    storage.structure_work = StructureWork::for_decode(main_header, tiles);
    for tile in tiles.iter().filter(|_| !decoded_by_workers) {
        tile_ctx.operation_control.check()?;
        log_message!(trace: "decoding tile {} at {:?}", tile.index, tile.area);

        if let Some(output_region) = tile_ctx.wanted_output {
            if !tile_intersects_output_region(tile.area, &main_header.grid, output_region) {
                log_message!(trace: "tile {} has no part in the output", tile.index);
                continue;
            }
        }

        let output = match row_sink.as_deref_mut() {
            Some(sink) if stream_rows => TileOutput::Sink(sink),
            _ => TileOutput::Planes,
        };
        decode_tile(
            tile,
            main_header,
            tile_ctx,
            storage,
            ht_decoder,
            cpu_decode_parallelism,
            profile_enabled,
            &mut profile_timings,
            retained_decode_base_without_scratch,
            output,
        )?;
    }

    tile_ctx.operation_control.check()?;
    ensure_every_sample_streamed(main_header, tile_ctx)?;
    tile_ctx.ensure_unzeroed_planes_overwritten()?;

    tile_ctx.deferred_mct = None;
    tile_ctx.deferred_native_last_level = None;
    // Streamed rows were transformed on the way to the sink.
    let native_rgb_pack = tile_ctx.defer_native_last_level
        && tile_ctx.fused_last_level.is_some()
        && tile_ctx.component_planes.len() == 3;
    if tiles
        .iter()
        .any(|tile| tile.multiple_component_transformation)
        && !stream_rows
        && !native_rgb_pack
    {
        let stage_start = profile::profile_now(profile_enabled);
        let parallel = cpu_decode_parallelism == CpuDecodeParallelism::Auto;
        apply_inverse_mct(tile_ctx, main_header, tiles, ht_decoder, parallel)?;
        profile_timings.mct_us += profile::elapsed_us(stage_start);
    }
    finalize_deferred_last_level(tiles, tile_ctx)?;
    publish_exact_planes_as_floats(tile_ctx)?;

    if profile_enabled {
        emit_decode_profile_row(tile_ctx, &profile_timings, total_start);
    }

    // The returned image only borrows channel data. Parsed tile and packet
    // graphs borrow the codestream and must be released. Tier-1, IDWT and
    // decomposition owners are lifetime-free and remain available to the
    // next image.
    ctx.release_storage_after_decode(true);

    Ok(())
}

/// The planes hold integers or floats for the whole image, as the first tile
/// needs, so every tile must need the same.
fn ensure_tiles_share_sample_type(tiles: &[TileToDecode<'_>]) -> Result<()> {
    let exact_integer_decode = tile_requires_exact_integer_decode(&tiles[0]);
    if tiles
        .iter()
        .any(|tile| tile_requires_exact_integer_decode(tile) != exact_integer_decode)
    {
        return Err(DecodingError::UnsupportedFeature(
            "tiles that differ in needing exact integer decode",
        )
        .into());
    }
    Ok(())
}

/// A decode that streamed its rows has no planes: the sink must have
/// received every sample of every component, transformed, once.
fn ensure_every_sample_streamed(
    main_header: &MainHeader<'_>,
    workspace: &TileWorkspace,
) -> Result<()> {
    if !workspace.stream_rows {
        return Ok(());
    }
    let expected = workspace
        .wanted_output
        .map(WantedOutput::dimensions)
        .and_then(|(width, height)| checked_decode_sample_count(width, height).ok())
        .and_then(|samples| samples.checked_mul(main_header.components.len()))
        .ok_or(ValidationError::ImageTooLarge)?;
    if workspace.streamed_samples != expected {
        return Err(DecodingError::IncompletePlaneStore.into());
    }
    Ok(())
}

/// The inverse MCT of the decoded tiles. One transform of the whole planes
/// serves when every tile has the first tile's MCT and wavelets. Tile-part
/// COD and COC can set them per tile, and then each tile with an MCT
/// transforms its own samples.
fn apply_inverse_mct(
    workspace: &mut TileWorkspace,
    main_header: &MainHeader<'_>,
    tiles: &[TileToDecode<'_>],
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    parallel: bool,
) -> Result<()> {
    // A tile whose colour transform runs in integers transforms its own
    // samples, as tiles with their own MCT do.
    if !mct_matches_first_tile(tiles) || !workspace.exact_rct_tiles.is_empty() {
        return apply_inverse_mct_per_tile(workspace, main_header, tiles);
    }
    mct::apply_inverse(
        workspace,
        &tiles[0].components,
        main_header,
        ht_decoder,
        parallel,
    )?;
    apply_sign_shift_after_mct(workspace, &tiles[0].components);
    Ok(())
}

/// Whether every tile has the first tile's MCT and, with an MCT, its
/// wavelets, which also round the components after the first three.
fn mct_matches_first_tile(tiles: &[TileToDecode<'_>]) -> bool {
    let first = &tiles[0];
    tiles.iter().all(|tile| {
        tile.multiple_component_transformation == first.multiple_component_transformation
            && (!tile.multiple_component_transformation
                || tile
                    .components
                    .iter()
                    .zip(&first.components)
                    .all(|(component, first)| component.transformation() == first.transformation()))
    })
}

/// The padded size each component plane reserves so that a region decode can
/// write its last IDWT level straight into the plane: the region expanded by
/// the IDWT margin on every side, within the image. `None` when it cannot or
/// would not save memory. A hook may store IDWT output itself, exact-integer
/// and subsampled decodes take other paths, and when several tiles meet the
/// region no one tile owns the plane. Every plane holds its padding for the
/// whole decode while the padding replaces one component's window at a time,
/// so it pays off only when all planes' padding together is smaller than one
/// padded window.
fn last_idwt_level_padding(
    main_header: &MainHeader<'_>,
    tiles: &ParsedTiles<'_>,
    output_region: Option<WantedOutput>,
    hooked: bool,
) -> Option<(u32, u32)> {
    if !region_decode_without_hook_or_special_samples(tiles, output_region, hooked) {
        return None;
    }
    let output_region = output_region?;
    let mut covering = tiles
        .iter()
        .filter(|tile| tile_intersects_output_region(tile.area, &main_header.grid, output_region));
    let components = &covering.next()?.components;
    if covering.next().is_some() {
        return None;
    }
    let margin = components
        .iter()
        .map(|component| roi_required_output_margin(component.transformation()))
        .max()?;
    let padded = |start: u32, len: u32, bound: u32| {
        let end = start.checked_add(len)?;
        let after = bound.checked_sub(end)?;
        len.checked_add(margin.min(start))?
            .checked_add(margin.min(after))
    };
    let width = padded(
        output_region.upper_left.x,
        output_region.size.width,
        main_header.grid.output_size().width,
    )?;
    let height = padded(
        output_region.upper_left.y,
        output_region.size.height,
        main_header.grid.output_size().height,
    )?;
    let window = u64::from(width) * u64::from(height);
    let padding =
        window - u64::from(output_region.size.width) * u64::from(output_region.size.height);
    let planes = u64::try_from(components.len()).ok()?;
    (planes.checked_mul(padding)? < window).then_some((width, height))
}

/// Whether a decode is a region decode without a code-block decoder hook,
/// whose components need neither exact-integer samples nor subsampling: the
/// decodes whose region IDWT may write into `component_planes` itself.
fn region_decode_without_hook_or_special_samples(
    tiles: &ParsedTiles<'_>,
    output_region: Option<WantedOutput>,
    hooked: bool,
) -> bool {
    output_region.is_some()
        && !hooked
        && tiles.first().is_some_and(|tile| {
            tile.components.iter().all(|component| {
                !component.needs_integer_decoding()
                    && component.siz.separation_x.get() == 1
                    && component.siz.separation_y.get() == 1
            })
        })
}

/// Record in `ctx` whether a region decode runs the row-streamed IDWT and,
/// if it `wants_rows`, whether it streams them (see [`streams_rows`]). A
/// decode that streams gives up the context's retained capacity first (see
/// `release_retained_before_streaming`), and the decode goes on with the
/// returned structural bytes, baseline and parallelism.
///
/// Rows that stream only from serial bands, under `Auto` because the pool's
/// bands can't take a tile, stream serially when the region's planes would
/// pass the decode budget even in a fresh context: the planes decode would
/// be refused, so this costs no decode that succeeds today its parallelism.
fn choose_region_idwt(
    main_header: &MainHeader<'_>,
    tiles: &ParsedTiles<'_>,
    ctx: &mut DecoderContext<'_>,
    (hooked, wants_rows): (bool, bool),
    structural_workspace_bytes: usize,
    reused_baseline: reuse::ReusedDecodeBaseline,
) -> Result<(usize, reuse::ReusedDecodeBaseline, CpuDecodeParallelism)> {
    let line_region_idwt = ctx.line_region_idwt
        && ctx.tile_decode_context.line_region_idwt_permitted
        && region_decode_without_hook_or_special_samples(
            tiles,
            ctx.tile_decode_context.wanted_output,
            hooked,
        );
    ctx.tile_decode_context.line_region_idwt = line_region_idwt;
    let streams = |workspace: &TileWorkspace, parallelism| {
        wants_rows && line_region_idwt && streams_rows(main_header, tiles, workspace, parallelism)
    };
    let mut parallelism = ctx.cpu_decode_parallelism;
    let mut stream_rows = streams(&ctx.tile_decode_context, parallelism);
    if !stream_rows
        && parallelism == CpuDecodeParallelism::Auto
        && streams(&ctx.tile_decode_context, CpuDecodeParallelism::Serial)
        && planes_pass_budget(
            main_header,
            &ctx.tile_decode_context,
            structural_workspace_bytes,
            reused_baseline,
        )
    {
        parallelism = CpuDecodeParallelism::Serial;
        stream_rows = true;
    }
    ctx.tile_decode_context.stream_rows = stream_rows;
    ctx.tile_decode_context.streamed_samples = 0;
    ctx.tile_decode_context.exact_rct_tiles.clear();
    let (structural_workspace_bytes, reused_baseline) = if stream_rows {
        ctx.release_retained_before_streaming(structural_workspace_bytes, reused_baseline)?
    } else {
        (structural_workspace_bytes, reused_baseline)
    };
    Ok((structural_workspace_bytes, reused_baseline, parallelism))
}

/// Run the execution route decision on parsed headers and a fresh context.
/// No sample, code-block or transform storage is allocated by this query.
pub(crate) fn region_rows_plan(
    data: &[u8],
    main_header: &MainHeader<'_>,
    retained_image_bytes: usize,
    region: (u32, u32, u32, u32),
    parallelism: CpuDecodeParallelism,
    control: &crate::DecodeOperationControl,
) -> Result<bool> {
    let mut context = DecoderContext::default();
    context.set_output_region(Some(region));
    context.permit_line_region_idwt(true);
    context.set_cpu_decode_parallelism(if control.has_cancellation() {
        CpuDecodeParallelism::Serial
    } else {
        parallelism
    });
    let baseline = context.prepare_reused_decode_baseline(retained_image_bytes)?;
    let tiles = tile::parse(
        &mut BitCursor::with_stop_flag(data, control.cancellation()),
        main_header,
        baseline.parser_live,
    )?;
    choose_region_idwt(
        main_header,
        &tiles,
        &mut context,
        (false, true),
        tiles.structural_workspace_bytes(),
        baseline,
    )?;
    Ok(context.tile_decode_context.stream_rows)
}

/// Whether the output region's component planes would pass the decode
/// budget beside `structural_workspace_bytes` without the context's
/// retained capacity, as `reset` charges them; planes too large to count
/// pass it too.
fn planes_pass_budget(
    main_header: &MainHeader<'_>,
    workspace: &TileWorkspace,
    structural_workspace_bytes: usize,
    reused_baseline: reuse::ReusedDecodeBaseline,
) -> bool {
    let (width, height) = workspace.wanted_output.map_or(
        (
            main_header.grid.output_size().width,
            main_header.grid.output_size().height,
        ),
        WantedOutput::dimensions,
    );
    let fresh = structural_workspace_bytes
        .saturating_sub(reused_baseline.channel_capacity)
        .saturating_sub(reused_baseline.scratch_capacity);
    planes_floor::region_planes_bytes(main_header, width, height).map_or(true, |planes| {
        planes.saturating_add(fresh) > workspace.planes_budget()
    })
}

/// Whether a region decode on the row-streamed IDWT can hand its samples to
/// a row sink instead of component planes: every tile decodes its Tier-1 in
/// bands, serially (see [`tile_bands`]) or on the pool (see [`pool_bands`]),
/// so all components can advance together; the image and tiles have no
/// offsets and there are one to four components (see
/// [`image_streams_rows`]); and each tile with an inverse MCT has three
/// components or more, the first three with one wavelet, as
/// `apply_inverse_mct_per_tile` requires.
/// `ensure_every_sample_streamed` checks afterwards that the rows covered
/// the region.
fn streams_rows(
    main_header: &MainHeader<'_>,
    tiles: &ParsedTiles<'_>,
    workspace: &TileWorkspace,
    parallelism: CpuDecodeParallelism,
) -> bool {
    let components = main_header.components.len();
    image_streams_rows(main_header)
        && tiles.iter().all(|tile| {
            let infos = &tile.components;
            infos.len() == components
                // The row-streamed IDWT already excludes hooks.
                && (tile_bands(main_header, tile, workspace, false, parallelism)
                    || pool_bands(main_header, tile, workspace, false, parallelism))
                && infos
                    .iter()
                    .all(|component| !component.needs_integer_decoding())
                // Each tile's rows take its own MCT, as the planes do. A tile
                // whose MCT the planes reject decodes into them instead, so
                // the decode reports their error.
                && (!tile.multiple_component_transformation
                    || (components >= 3
                        && infos[1..3].iter().all(|component| {
                            component.transformation() == infos[0].transformation()
                        })))
        })
}

/// The conditions of [`streams_rows`] that the main header settles: the
/// image and its tiles have no offsets, and there are one to four
/// components. The plans that choose a streamed route before decoding
/// check them here too (see `Image::region_decode_streams_rows`).
pub(crate) fn image_streams_rows(main_header: &MainHeader<'_>) -> bool {
    let size = &main_header.grid;
    size.image_offset.x == 0
        && size.image_offset.y == 0
        && size.first_tile_offset.x == 0
        && size.first_tile_offset.y == 0
        && (1..=4).contains(&main_header.components.len())
}

/// The part of the output that the caller wants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WantedOutput {
    pub(crate) upper_left: Position,
    pub(crate) size: Dimensions,
}

impl WantedOutput {
    pub(crate) fn from_tuple(region: (u32, u32, u32, u32)) -> Self {
        let (x, y, width, height) = region;
        Self {
            upper_left: Position { x, y },
            size: Dimensions { width, height },
        }
    }

    fn dimensions(self) -> (u32, u32) {
        (self.size.width, self.size.height)
    }
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DecodeDebugCounters {
    #[cfg(test)]
    pub(crate) packet_headers: usize,
    #[cfg(test)]
    pub(crate) directory_skips: usize,
    pub(crate) decoded_code_blocks: usize,
    pub(crate) skipped_code_blocks: usize,
    pub(crate) idwt_output_samples: usize,
    /// Tile-components whose whole-window IDWT lifted in `i32` lanes.
    #[cfg(test)]
    pub(crate) lane_idwt_components: usize,
    /// Planes that took their IDWT output's buffer instead of a copy of it.
    #[cfg(test)]
    pub(crate) swapped_planes: usize,
    /// Levels of streamed reconstructions that lifted in `i32` lanes.
    #[cfg(test)]
    pub(crate) lane_line_levels: usize,
    /// Sub-band coefficients held in storage, summed over decoded tiles.
    pub(crate) stored_coefficients: usize,
    /// Of those, the coefficients zeroed beside packet parsing.
    #[cfg(test)]
    pub(crate) deferred_zeroed_coefficients: usize,
    /// Serial bands zeroed before their Tier-1 decode, because a code-block
    /// of theirs did not span all their rows.
    #[cfg(test)]
    pub(crate) zeroed_tier1_bands: usize,
    /// Code-blocks built, and the layer records built for them, summed over
    /// decoded tiles. Region decodes give layers only to code-blocks they read.
    pub(crate) built_code_blocks: usize,
    pub(crate) built_layer_records: usize,
    /// Precinct records built, summed over decoded tiles. Region decodes
    /// build none for precincts they never parse.
    pub(crate) built_precincts: usize,
    /// Progression positions region precinct selection walked, summed over
    /// decoded tiles.
    pub(crate) selection_scanned_packets: usize,
    /// Empty decomposition capacity discarded before region selection.
    pub(crate) selection_released_storage_bytes: usize,
    /// Components whose bands decoded on the worker pool ahead of the
    /// streamed IDWT, summed over decoded tiles.
    pub(crate) pool_band_components: usize,
    /// Components that gave up the pool for whole windows because a band
    /// was left running with no worker to finish it.
    pub(crate) pool_band_fallbacks: usize,
    /// Pool bands planned in parts, summed over decoded tiles.
    pub(crate) pool_band_parts: usize,
    /// Tile-components whose decoded coefficients took the IDWT to
    /// integers, and tiles whose inverse RCT ran in integers for them (see
    /// `reversible_exact`).
    #[cfg(test)]
    pub(crate) integer_idwt_components: usize,
    #[cfg(test)]
    pub(crate) integer_rct_tiles: usize,
    /// Levels of the streamed IDWT that switched to integers, and of those,
    /// the levels that had already reconstructed rows in `f32`, summed over
    /// components (see `idwt::lines_exact`); and rows streamed to a sink
    /// whose inverse RCT ran in integers.
    #[cfg(test)]
    pub(crate) integer_line_levels: usize,
    #[cfg(test)]
    pub(crate) integer_line_levels_mid_image: usize,
    #[cfg(test)]
    pub(crate) integer_rct_rows: usize,
    /// The bytes the decode's budget starts from after `reset`, retained
    /// capacity included.
    pub(crate) decode_baseline_bytes: usize,
    /// The largest decode workspace sampled at stage boundaries, by owner.
    pub(crate) workspace_peak: WorkspacePeak,
    pub(crate) ht_phase_stats: ht_block_decode::HtBlockDecodeStats,
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) ht_parallel_tasks: usize,
    /// Whether the last native component pack was allowed onto the pool.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) native_pack_on_pool: bool,
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) ht_task_workspace_growths: usize,
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) classic_task_workspace_growths: usize,
    /// The most readers a tile streaming its rows from pool bands
    /// reconstructed them on.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) pool_band_readers: usize,
    /// The most band slots a ring of pool bands held that did not hold its
    /// whole window, at the finest active level and at the others.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) pool_band_finest_slots: usize,
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) pool_band_other_slots: usize,
    /// The most line-buffer samples a tile streaming its rows from pool
    /// bands held beyond the IDWT samples its ROI plan charged.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) uncharged_line_samples: usize,
    /// The most samples of row batches a tile streaming from pool bands held
    /// beside its IDWT rings.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) line_batch_samples: usize,
    /// Bytes of the pool band plans recorded in the workspace peak, summed
    /// over components and tiles.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) pool_band_plan_bytes: usize,
    /// Bytes that budget charged for its threads' scratch, and the bytes
    /// that scratch held once the bands decoded, summed over tiles.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) thread_scratch_charged: usize,
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) thread_scratch_held: usize,
    /// The most block-scratch samples a thread of such a tile held.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) thread_block_samples: usize,
    /// Tiles whose failed bands decoded again over whole windows, and the
    /// pool threads' scratches still held when they did, summed.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) whole_window_reruns: usize,
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) scratches_live_in_reruns: usize,
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) parallel_coefficients: ParallelCoefficientStats,
    /// The workers a region decode's tiles decoded on, when they decoded at
    /// once (see `tile_workers::decode_region_tiles`).
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) region_tile_workers: usize,
    /// Region decodes whose tiles started on workers and decoded again on
    /// the serial loop after a worker failed.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) region_worker_fallbacks: usize,
}

#[cfg(test)]
impl DecodeDebugCounters {
    /// Count a streamed reconstruction's levels that switched to integers,
    /// those that switched after reconstructing rows in `f32`, and those
    /// that lifted in `i32` lanes.
    pub(crate) fn add_integer_line_switches(
        &mut self,
        (levels, mid_image, lanes): (usize, usize, usize),
    ) {
        self.integer_line_levels += levels;
        self.integer_line_levels_mid_image += mid_image;
        self.lane_line_levels += lanes;
    }
}

#[cfg(all(test, feature = "parallel"))]
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ParallelCoefficientStats {
    pub(crate) allocations: usize,
    pub(crate) allocated_bytes: usize,
    pub(crate) peak_live_bytes: usize,
    pub(crate) scatter_bytes: usize,
}

#[cfg(all(test, feature = "parallel"))]
impl ParallelCoefficientStats {
    fn record_allocation(&mut self, bytes: usize, peak_live_bytes: usize) {
        if bytes == 0 {
            return;
        }
        self.allocations = self.allocations.saturating_add(1);
        self.allocated_bytes = self.allocated_bytes.saturating_add(bytes);
        self.peak_live_bytes = self.peak_live_bytes.max(peak_live_bytes);
    }

    fn record_retained(&mut self, bytes: usize) {
        self.peak_live_bytes = self.peak_live_bytes.max(bytes);
    }

    fn record_scatter(&mut self, bytes: usize) {
        self.scatter_bytes = self.scatter_bytes.saturating_add(bytes);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "the tile boundary keeps ordered stages and live selection/workspace owners explicit without extra allocation or indirection"
)]
fn decode_tile<'a>(
    tile: &TileToDecode<'a>,
    main_header: &MainHeader<'_>,
    workspace: &mut TileWorkspace,
    records: &mut TileRecords<'a>,
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    cpu_decode_parallelism: CpuDecodeParallelism,
    profile_enabled: bool,
    profile_timings: &mut DecodeProfileTimings,
    retained_decode_baseline: usize,
    output: TileOutput<'_, '_>,
) -> Result<()> {
    records.reset_for_next_tile();
    let retained_decode_baseline = retained_decode_baseline
        .checked_add(workspace.retained_scratch_bytes()?)
        .ok_or(ValidationError::ImageTooLarge)?;
    if retained_decode_baseline > crate::DEFAULT_MAX_DECODE_BYTES {
        return Err(ValidationError::ImageTooLarge.into());
    }
    records.decodes_integers = tile_requires_exact_integer_decode(tile);
    if records.decodes_integers {
        validate_exact_integer_decode_tile(tile)?;
    }
    records.defer_coefficient_zeroing =
        defers_coefficient_zeroing(cpu_decode_parallelism, workspace);

    // A tile goes through all stages here, one after the other.

    // Set up the sub-bands with their precincts and code-blocks.
    let stage_start = profile::profile_now(profile_enabled);
    // Region decode builds its ROI plan first so that precincts the decode
    // will never parse get no code-blocks or tag trees.
    let selection = match workspace.wanted_output {
        Some(output_region) => build::select_region_precincts(
            tile,
            main_header,
            records,
            output_region,
            retained_decode_baseline,
        )?,
        // A decode that builds every precinct reads the packets a region
        // decode of the whole image reads.
        None => build::select_whole_image_precincts(
            tile,
            main_header,
            records,
            retained_decode_baseline,
        )?,
    };
    // The selection stays live through packet parsing, so its bytes are part
    // of the baseline every later phase budgets against until it is dropped.
    let selection_bytes = selection
        .as_ref()
        .map_or(0, build::PrecinctSelection::owned_bytes);
    workspace.debug_counters.selection_scanned_packets += selection
        .as_ref()
        .map_or(0, build::PrecinctSelection::scanned_packets);
    workspace.debug_counters.selection_released_storage_bytes += selection
        .as_ref()
        .map_or(0, build::PrecinctSelection::released_storage_bytes);
    build::build(
        tile,
        records,
        retained_decode_baseline
            .checked_add(selection_bytes)
            .ok_or(ValidationError::ImageTooLarge)?,
        workspace.wanted_output.is_some(),
        build::BuildWorkspace::DecodePixels {
            skipped_resolution_levels: main_header.omitted_resolutions,
            // A code-block decoder hook may rely on every component's
            // coefficients being live together, so it keeps the tile layout,
            // as do streamed rows, which decode the components together.
            coefficient_layout: if ht_decoder.is_some() || workspace.stream_rows {
                build::CoefficientLayout::Tile
            } else {
                build::CoefficientLayout::Component
            },
        },
        // Only a region decode builds just the selected precincts.
        workspace.wanted_output.and(selection.as_ref()),
    )?;
    if workspace.wanted_output.is_some() {
        prepare_region_storage(
            tile,
            main_header,
            workspace,
            records,
            ht_decoder.is_some(),
            cpu_decode_parallelism,
        )?;
    }
    count_built_storage(workspace, records);
    record_workspace(workspace, records, selection_bytes)?;
    profile_timings.build_us += profile::elapsed_us(stage_start);
    // Read the packets, which say where the data of each code-block are.
    let stage_start = profile::profile_now(profile_enabled);
    let packet_stats = zero_coefficients_while(records, |records| {
        segment::parse_selected(tile, main_header, records, selection.as_ref())
    })?;
    #[cfg(not(test))]
    let _ = packet_stats;
    #[cfg(test)]
    {
        workspace.debug_counters.packet_headers += packet_stats.parsed_headers;
        workspace.debug_counters.directory_skips += packet_stats.skipped_packets;
    }
    record_workspace(workspace, records, selection_bytes)?;
    drop(selection);
    records.structural_workspace_bytes = records
        .structural_workspace_bytes
        .checked_sub(selection_bytes)
        .ok_or(ValidationError::ImageTooLarge)?;
    profile_timings.segment_us += profile::elapsed_us(stage_start);
    decode_components(
        tile,
        main_header,
        workspace,
        records,
        ht_decoder,
        cpu_decode_parallelism,
        profile_enabled,
        profile_timings,
        output,
    )?;
    Ok(())
}

/// Count what `build` stored: the coefficients, zeroed or reserved for
/// zeroing beside packet parsing, and the code-blocks, layer records and
/// precincts.
fn count_built_storage(workspace: &mut TileWorkspace, records: &TileRecords<'_>) {
    let counters = &mut workspace.debug_counters;
    counters.stored_coefficients += records.coefficients_f32.len() + records.unzeroed_coefficients;
    #[cfg(test)]
    {
        counters.deferred_zeroed_coefficients += records.unzeroed_coefficients;
    }
    counters.built_code_blocks += records.code_blocks.len();
    counters.built_layer_records += records.layers.len();
    counters.built_precincts += records.precincts.len();
}

/// Whether `build` may leave the coefficients unzeroed for packet parsing,
/// which never reads them, so that another pool thread zeroes them while this
/// one parses: an `Auto` full-image decode running on a pool of two or more
/// threads. Region decodes size their coefficients after `build`.
fn defers_coefficient_zeroing(
    cpu_decode_parallelism: CpuDecodeParallelism,
    workspace: &TileWorkspace,
) -> bool {
    #[cfg(feature = "parallel")]
    let pooled = rayon::current_thread_index().is_some() && rayon::current_num_threads() > 1;
    #[cfg(not(feature = "parallel"))]
    let pooled = false;
    pooled
        && cpu_decode_parallelism == CpuDecodeParallelism::Auto
        && workspace.wanted_output.is_none()
}

/// Run `parse`, which never reads the coefficients, while another pool
/// thread zeroes those `build` only reserved. `build` reserved them, so the
/// zeroing does not allocate; it ends before this returns, also on error.
fn zero_coefficients_while<'a, R: Send>(
    records: &mut TileRecords<'a>,
    parse: impl FnOnce(&mut TileRecords<'a>) -> Result<R> + Send,
) -> Result<R> {
    let unzeroed = core::mem::take(&mut records.unzeroed_coefficients);
    if unzeroed == 0 {
        return parse(records);
    }
    let mut coefficients = core::mem::take(&mut records.coefficients_f32);
    #[cfg(feature = "parallel")]
    let parsed = rayon::join(|| parse(records), || coefficients.resize(unzeroed, 0.0)).0;
    #[cfg(not(feature = "parallel"))]
    let parsed = {
        coefficients.resize(unzeroed, 0.0);
        parse(records)
    };
    records.coefficients_f32 = coefficients;
    parsed
}

/// After `build`, choose how a region decode's IDWT and Tier-1 run and size
/// its coefficient storage to match.
fn prepare_region_storage(
    tile: &TileToDecode<'_>,
    main_header: &MainHeader<'_>,
    workspace: &TileWorkspace,
    records: &mut TileRecords<'_>,
    hooked: bool,
    cpu_decode_parallelism: CpuDecodeParallelism,
) -> Result<()> {
    if records.region_plan.is_none() {
        build::release_unused_roi_workspace(records, tile.components.len())?;
    }
    records.line_region_idwt = workspace.line_region_idwt && records.region_plan.is_some();
    records.last_idwt_level_in_channels = !records.line_region_idwt
        && idwt::last_level_fits_channels(records, workspace, main_header)?;
    // Region decode sizes coefficient storage to the code-blocks the ROI
    // plan keeps, clipped to the windows the IDWT reads unless a hook
    // writes whole code-blocks, or to the whole tile when there is no plan.
    let clip_to_idwt_windows = clips_to_idwt_windows(workspace, hooked);
    records.banded_tier1 = records.line_region_idwt
        && tile_bands(main_header, tile, workspace, hooked, cpu_decode_parallelism);
    #[cfg(feature = "parallel")]
    {
        records.parallel_bands = records.line_region_idwt
            && !records.banded_tier1
            && parallel_bands::applies(
                main_header,
                tile,
                workspace,
                hooked,
                cpu_decode_parallelism,
            );
    }
    records.lockstep_lines =
        (records.banded_tier1 || records.parallel_bands) && workspace.stream_rows;
    #[cfg(feature = "parallel")]
    {
        records.deep_band_rings = records.parallel_bands
            && records.lockstep_lines
            && parallel_bands::deep_rings(tile)
            && parallel_bands::reads_whole_rows(main_header, records);
        records.one_synthesis_reader = records.parallel_bands
            && records.lockstep_lines
            && parallel_bands::one_reader(tile, records);
        records.shallow_band_rings = parallel_bands::shallow_rings(tile, records);
        records.shared_pool_band_rings = parallel_bands::shared_rings(workspace, records);
    }
    build::allocate_deferred_coefficients(
        records,
        main_header.omitted_resolutions,
        clip_to_idwt_windows,
    )?;
    Ok(())
}

/// Whether a tile clips its stored windows to the ones the IDWT reads: a hook
/// writes whole code-blocks instead.
fn clips_to_idwt_windows(workspace: &TileWorkspace, hooked: bool) -> bool {
    #[cfg(test)]
    return !hooked && !workspace.store_whole_code_blocks;
    #[cfg(not(test))]
    {
        let _ = workspace;
        !hooked
    }
}

/// Whether `tile` decodes its Tier-1 in bands on this decode's row-streamed
/// IDWT (see [`banded_tier1::applies`]). The tile's layout and
/// [`streams_rows`], which needs every tile to band, share this check.
fn tile_bands(
    main_header: &MainHeader<'_>,
    tile: &TileToDecode<'_>,
    workspace: &TileWorkspace,
    hooked: bool,
    parallelism: CpuDecodeParallelism,
) -> bool {
    let bands = workspace.line_region_idwt
        && banded_tier1::applies(
            main_header,
            tile,
            parallelism,
            clips_to_idwt_windows(workspace, hooked),
        );
    #[cfg(test)]
    let bands = bands && !workspace.whole_window_tier1;
    bands
}

/// Whether `tile` decodes its bands on the worker pool ahead of this
/// decode's row-streamed IDWT (see [`parallel_bands::applies`]).
fn pool_bands(
    main_header: &MainHeader<'_>,
    tile: &TileToDecode<'_>,
    workspace: &TileWorkspace,
    hooked: bool,
    parallelism: CpuDecodeParallelism,
) -> bool {
    #[cfg(feature = "parallel")]
    return parallel_bands::applies(main_header, tile, workspace, hooked, parallelism);
    #[cfg(not(feature = "parallel"))]
    {
        let _ = (main_header, tile, workspace, hooked, parallelism);
        false
    }
}

/// Where a decoded tile's samples go.
enum TileOutput<'o, 'p> {
    /// The decode's component planes.
    Planes,
    /// A tile worker's own rows of the planes.
    #[cfg(feature = "parallel")]
    Rows(&'o mut TileRows<'p>),
    /// A row sink, as the streamed IDWT finishes them; see [`streams_rows`].
    Sink(&'o mut (dyn ComponentRowSink + 'p)),
    /// A tile worker's own lines of the RGB8 region a row sink offers, as
    /// the streamed IDWT finishes them (see
    /// [`tile_workers::decode_region_tiles`]).
    #[cfg(feature = "parallel")]
    Lines(&'o mut banded_tier1::TileLines<'p>),
}

impl<'o, 'p> TileOutput<'o, 'p> {
    /// Where a streamed tile's rows go, or `self` when its samples go to
    /// planes.
    fn into_row_target(self) -> core::result::Result<banded_tier1::RowTarget<'o, 'p>, Self> {
        match self {
            Self::Sink(sink) => Ok(banded_tier1::RowTarget::Sink(sink)),
            #[cfg(feature = "parallel")]
            Self::Lines(lines) => Ok(banded_tier1::RowTarget::Lines(lines)),
            output => Err(output),
        }
    }
}

/// Runs Tier-1, the IDWT and store for each component of a parsed tile.
///
/// With [`build::CoefficientLayout::Component`], every component decodes into
/// the same coefficient buffer, so each finishes all three stages before the
/// next is decoded. Otherwise Tier-1 decodes the whole tile first. With
/// [`TileOutput::Rows`], a tile worker stores into its own rows of the
/// planes, and with [`TileOutput::Sink`] or [`TileOutput::Lines`], the
/// tile's rows go to the sink or to the tile's own lines of its region.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "the per-component stages share decode_tile's state, adapter, and profiling explicitly, and the sink routes and the Tier-1, IDWT and store order stay in one place"
)]
fn decode_components<'a>(
    tile: &TileToDecode<'a>,
    main_header: &MainHeader<'_>,
    workspace: &mut TileWorkspace,
    records: &mut TileRecords<'a>,
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    cpu_decode_parallelism: CpuDecodeParallelism,
    profile_enabled: bool,
    profile_timings: &mut DecodeProfileTimings,
    output: TileOutput<'_, '_>,
) -> Result<()> {
    let mut output = match output.into_row_target() {
        Ok(target) => {
            #[cfg(feature = "parallel")]
            let target = {
                let mut target = target;
                if records.parallel_bands {
                    if parallel_bands::decode_tile_rows(
                        tile,
                        main_header,
                        workspace,
                        records,
                        target.reborrow(),
                        profile_enabled,
                        profile_timings,
                    )? {
                        return Ok(());
                    }
                    // The route declined the bands: decode them serially,
                    // which the pool's band slots also hold.
                    records.parallel_bands = false;
                    records.banded_tier1 = true;
                }
                target
            };
            return banded_tier1::decode_tile_rows(
                tile,
                main_header,
                workspace,
                records,
                target,
                profile_enabled,
                profile_timings,
            );
        }
        Err(output) => output,
    };
    let per_component = records.coefficient_layout == build::CoefficientLayout::Component;
    if !per_component {
        decode_tier1_stage(
            tile,
            0..tile.components.len(),
            main_header,
            workspace,
            records,
            ht_decoder,
            cpu_decode_parallelism,
            profile_enabled,
            profile_timings,
        )?;
    }

    // A tile whose header doesn't prove its f32 reversible transforms exact
    // checks its decoded coefficients before each whole-window IDWT, which
    // then runs as a whole: it never fuses its last level into the pack.
    // The row-streamed region IDWT checks each level as it reads its rows
    // instead, and the planes record what it wrote for the colour transform.
    let needs_check = reversible_exact::tile_needs_data_check(tile);
    let streamed_check = needs_check && records.line_region_idwt;
    let data_check = needs_check && !streamed_check && !workspace.stream_rows;
    let mut sample_bounds = reversible_exact::TileSampleBounds::default();
    // A component is transformed and stored before the next one, which then
    // uses the same buffers.
    workspace.fused_last_level = (matches!(output, TileOutput::Planes) && !data_check)
        .then(|| {
            fused_last_level(
                tile,
                main_header,
                workspace,
                records,
                ht_decoder.is_some(),
                cpu_decode_parallelism == CpuDecodeParallelism::Auto,
            )
        })
        .flatten();
    let fused = workspace.fused_last_level.is_some();
    if !fused {
        workspace.prepare_deferred_plane()?;
    }
    // A tile-part COD or COC can give the tile its own coding style.
    for (idx, component_parameters) in tile.components.iter().enumerate() {
        // `line_check` checks only the tiles that need the data check, so
        // the streamed region IDWT takes it for every tile: it says too
        // where the levels lift in `i32` lanes.
        records.line_check = if records.line_region_idwt {
            reversible_exact::line_check(tile, idx)
        } else {
            reversible_exact::LineCheck::default()
        };
        workspace.checked_line_samples = None;
        if decode_component_bands(
            tile,
            idx,
            main_header,
            workspace,
            records,
            component_parameters.transformation(),
            profile_enabled,
            profile_timings,
        )? {
            record_workspace(workspace, records, 0)?;
        } else {
            if per_component {
                // Code-blocks the decode skips leave their samples untouched, so
                // Tier-1 clears the previous component's coefficients first.
                records.stale_coefficients = idx > 0;
                decode_tier1_stage(
                    tile,
                    idx..idx + 1,
                    main_header,
                    workspace,
                    records,
                    ht_decoder,
                    cpu_decode_parallelism,
                    profile_enabled,
                    profile_timings,
                )?;
            }
            // The inverse wavelet transform. A last level left to the pack ends at its
            // LL band.
            let stage_start = profile::profile_now(profile_enabled);
            let parallel = cpu_decode_parallelism == CpuDecodeParallelism::Auto;
            // A component whose header bounds its transform within `i32`
            // lifts in lanes where this route allows them, which need no
            // data check. The store turns their bits into values.
            let lanes = reversible_exact::integer_lanes(tile, component_parameters)
                && idwt::lifts_in_lanes(
                    records,
                    workspace,
                    idx,
                    main_header,
                    (component_parameters.transformation(), ht_decoder.is_some()),
                );
            if data_check && !lanes {
                reversible_exact::apply_idwt(
                    tile,
                    idx,
                    main_header,
                    workspace,
                    records,
                    ht_decoder,
                    parallel,
                    &mut sample_bounds,
                )?;
            } else {
                let idwt_final_shift = if !tile.multiple_component_transformation
                    && workspace.wanted_output.is_none()
                    && workspace.fused_last_level.is_none()
                    && ht_decoder.is_none()
                    && matches!(output, TileOutput::Planes)
                    && component_parameters.siz.separation_x.get() == 1
                    && component_parameters.siz.separation_y.get() == 1
                {
                    mct::SampleShift::for_component(
                        component_parameters.level_shift_f32(),
                        component_parameters,
                        workspace.round_irreversible_output,
                    )
                } else {
                    mct::SampleShift::Copy
                };
                idwt::apply(
                    records,
                    workspace,
                    idx,
                    main_header,
                    component_parameters.transformation(),
                    ht_decoder,
                    parallel,
                    lanes,
                    idwt_final_shift,
                )?;
            }
            record_workspace(workspace, records, 0)?;
            profile_timings.idwt_us += profile::elapsed_us(stage_start);
        }
        if let Some(samples) = workspace.checked_line_samples.take() {
            sample_bounds.record_streamed(samples, tile, main_header, workspace, records)?;
        }
        // Copy the samples to their place in the plane. The component transform
        // needs all components, so it waits until the planes are complete. That
        // way there is only one transformed component at a time besides them.
        let stage_start = profile::profile_now(profile_enabled);
        let parallel = cpu_decode_parallelism == CpuDecodeParallelism::Auto;
        if let Some(level) = workspace.fused_last_level {
            store_last_level_bands(workspace, records, idx, &level)?;
        } else {
            match &mut output {
                #[cfg(feature = "parallel")]
                TileOutput::Rows(rows) => {
                    store_rows(
                        rows,
                        tile,
                        main_header,
                        workspace,
                        component_parameters,
                        idx,
                        parallel,
                    )?;
                }
                _ => store(
                    tile,
                    main_header,
                    workspace,
                    component_parameters,
                    idx,
                    ht_decoder,
                    parallel,
                )?,
            }
        }
        record_workspace(workspace, records, 0)?;
        profile_timings.store_us += profile::elapsed_us(stage_start);
    }
    records.line_check = reversible_exact::LineCheck::default();
    if data_check || streamed_check {
        sample_bounds.finish(tile, main_header, workspace, records)?;
    }

    Ok(())
}

/// Decode component `component_index` of a tile that decodes in bands as the
/// streamed IDWT reads them, on the pool or serially. Returns `false` when it
/// takes the whole-window path instead.
#[expect(
    clippy::too_many_arguments,
    reason = "the banded stage shares decode_tile's state and profiling explicitly"
)]
fn decode_component_bands<'a>(
    tile: &TileToDecode<'a>,
    component_index: usize,
    main_header: &MainHeader<'_>,
    workspace: &mut TileWorkspace,
    records: &mut TileRecords<'a>,
    transform: Transformation,
    profile_enabled: bool,
    profile_timings: &mut DecodeProfileTimings,
) -> Result<bool> {
    // Unless the route declines and the sub-bands hold whole windows again.
    #[cfg(feature = "parallel")]
    if records.parallel_bands {
        return parallel_bands::decode_component(
            tile,
            component_index,
            main_header,
            workspace,
            records,
            transform,
            profile_enabled,
            profile_timings,
        );
    }
    if !records.banded_tier1 {
        return Ok(false);
    }
    banded_tier1::decode_component(
        tile,
        component_index,
        main_header,
        workspace,
        records,
        transform,
        profile_enabled,
        profile_timings,
    )?;
    Ok(true)
}

/// Decode the code-blocks of `components` and sample the workspace after.
#[expect(
    clippy::too_many_arguments,
    reason = "the Tier-1 stage shares decode_tile's state, adapter, and profiling explicitly"
)]
fn decode_tier1_stage<'a>(
    tile: &TileToDecode<'a>,
    components: Range<usize>,
    main_header: &MainHeader<'_>,
    workspace: &mut TileWorkspace,
    records: &mut TileRecords<'a>,
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    cpu_decode_parallelism: CpuDecodeParallelism,
    profile_enabled: bool,
    profile_timings: &mut DecodeProfileTimings,
) -> Result<()> {
    // Decode the code-blocks to coefficients, scaled if the wavelet transform
    // is irreversible.
    let stage_start = profile::profile_now(profile_enabled);
    decode_component_tile_bit_planes_budgeted(
        tile,
        components,
        workspace,
        records,
        main_header,
        ht_decoder,
        cpu_decode_parallelism,
        profile_enabled,
    )?;
    record_workspace(workspace, records, 0)?;
    profile_timings.codeblock_us += profile::elapsed_us(stage_start);
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "this codec boundary keeps geometry, state buffers, and validated options explicit without allocation or indirection"
)]
pub(crate) fn decode_component_tile_bit_planes_budgeted<'a>(
    tile: &TileToDecode<'a>,
    components: Range<usize>,
    workspace: &mut TileWorkspace,
    records: &mut TileRecords<'a>,
    main_header: &MainHeader<'_>,
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    cpu_decode_parallelism: CpuDecodeParallelism,
    profile_enabled: bool,
) -> Result<()> {
    let tier1_workspace_bytes =
        tier1::prepare_tier1_workspace(tile, components.clone(), main_header, workspace, records)?;
    let decode_result = decode_component_tile_bit_planes(
        tile,
        components,
        workspace,
        records,
        main_header,
        ht_decoder,
        cpu_decode_parallelism,
        profile_enabled,
    );
    tier1::release_tier1_workspace(workspace, records, &tier1_workspace_bytes)?;
    decode_result
}

fn tile_requires_exact_integer_decode(tile: &TileToDecode<'_>) -> bool {
    super::reversible_range::tile_reversible_route(tile)
        == super::reversible_range::ReversibleRoute::Integer
}

/// Whether this decoder takes `tile` with integers or with its check of the
/// decoded coefficients, as `decode_tile` and `decode_components` decide:
/// whether its header leaves the `f32` transforms unproven. Tests
/// compare it with what decode plans take.
#[cfg(test)]
pub(crate) fn decodes_without_header_proof(tile: &TileToDecode<'_>) -> bool {
    tile_requires_exact_integer_decode(tile) || reversible_exact::tile_needs_data_check(tile)
}

pub(crate) fn decode_selected_wavelet_bands<'a>(
    tile: &TileToDecode<'a>,
    tile_workspace: &mut TileWorkspace,
    records: &mut TileRecords<'a>,
    main_header: &MainHeader<'_>,
    parallelism: CpuDecodeParallelism,
    selection: &j2k_types::WaveletSelection,
) -> Result<()> {
    let workspace = tier1::prepare_tier1_workspace(
        tile,
        0..tile.components.len(),
        main_header,
        tile_workspace,
        records,
    )?;
    let result = (|| {
        for (component_index, info) in tile.components.iter().enumerate() {
            if !super::wavelets::select_component(selection, component_index) {
                continue;
            }
            records.decodes_integers = info.transformation() == Transformation::Reversible53;
            for resolution in 0..info.resolution_levels() {
                let composition = &records.tile_components[component_index];
                for index in composition.sub_bands_added(resolution, &records.decomposition_levels)
                {
                    if !super::wavelets::select_band(
                        selection,
                        resolution,
                        records.sub_bands[index].kind,
                    ) {
                        continue;
                    }
                    subband::decode_sub_band_bitplanes(
                        index,
                        resolution,
                        info,
                        tile_workspace,
                        records,
                        main_header,
                        &mut None,
                        parallelism,
                        false,
                    )?;
                }
            }
        }
        Ok(())
    })();
    tier1::release_tier1_workspace(tile_workspace, records, &workspace)?;
    result
}

fn validate_exact_integer_decode_tile(tile: &TileToDecode<'_>) -> Result<()> {
    for component in &tile.components {
        if component.siz.depth.bits > j2k_types::MAX_JPEG2000_PART1_SAMPLE_BIT_DEPTH {
            return Err(DecodingError::UnsupportedFeature(
                "JPEG 2000 Part 1 component precision is limited to 38 bits",
            )
            .into());
        }
        if component.transformation() != Transformation::Reversible53 {
            return Err(DecodingError::UnsupportedFeature(
                "a tile with reversible samples deeper than 20 bits needs reversible 5/3 coding in every component"
            ).into());
        }
        if component.quantization.style != QuantizationStyle::None {
            return Err(DecodingError::UnsupportedFeature(
                "a tile with reversible samples deeper than 20 bits needs no quantization in every component"
            ).into());
        }
    }
    Ok(())
}

#[derive(Default)]
#[expect(
    clippy::struct_field_names,
    reason = "the repeated _us suffix makes every profiling unit explicit"
)]
struct DecodeProfileTimings {
    parse_tiles_us: u128,
    build_us: u128,
    segment_us: u128,
    codeblock_us: u128,
    idwt_us: u128,
    store_us: u128,
    mct_us: u128,
}

#[cold]
#[inline(never)]
fn emit_decode_profile_row(
    workspace: &TileWorkspace,
    profile_timings: &DecodeProfileTimings,
    total_start: Option<profile::ProfileInstant>,
) {
    let peak = workspace.debug_counters.workspace_peak.bytes();
    let widen = |bytes: usize| bytes as u128;
    profile::emit_profile_row(
        "decode",
        "cpu",
        &[
            ("parse_tiles_us", profile_timings.parse_tiles_us),
            ("build_us", profile_timings.build_us),
            ("segment_us", profile_timings.segment_us),
            ("codeblock_us", profile_timings.codeblock_us),
            ("ht_blocks", workspace.debug_counters.ht_phase_stats.blocks),
            (
                "ht_refinement_blocks",
                workspace.debug_counters.ht_phase_stats.refinement_blocks,
            ),
            (
                "ht_cleanup_bytes",
                workspace.debug_counters.ht_phase_stats.cleanup_bytes,
            ),
            (
                "ht_refinement_bytes",
                workspace.debug_counters.ht_phase_stats.refinement_bytes,
            ),
            (
                "ht_cleanup_us",
                workspace.debug_counters.ht_phase_stats.ht_cleanup_us,
            ),
            (
                "ht_sigprop_us",
                workspace.debug_counters.ht_phase_stats.ht_sigprop_us,
            ),
            (
                "ht_magref_us",
                workspace.debug_counters.ht_phase_stats.ht_magref_us,
            ),
            ("idwt_us", profile_timings.idwt_us),
            ("store_us", profile_timings.store_us),
            ("mct_us", profile_timings.mct_us),
            ("total_us", profile::elapsed_us(total_start)),
            ("peak_workspace_bytes", widen(peak.total())),
            ("peak_coefficient_bytes", widen(peak.coefficients)),
            ("peak_channel_bytes", widen(peak.channels)),
            ("peak_idwt_bytes", widen(peak.idwt)),
            ("peak_tier1_bytes", widen(peak.tier1)),
            ("peak_structure_bytes", widen(peak.structure)),
        ],
    );
}

#[cfg(test)]
mod tests {
    use super::{
        collect_classic_code_block_data, zero_coefficients_while, CodeBlockRecord,
        DecodeAllocationBudget, DecoderContext, LayerRecord, SegmentShareRecord, TileRecords,
    };
    use crate::error::DecodingError;
    #[cfg(feature = "parallel")]
    use crate::j2c::build::{SubBandKind, SubBandRecord};
    use crate::j2c::codestream::CodeBlockStyle;
    #[cfg(feature = "parallel")]
    use crate::measures::Dimensions;
    use crate::tiles::Rect;
    use alloc::vec;

    /// Coefficients `build` only reserved are zeroed, without allocating,
    /// by the time packet parsing returns, also when parsing fails.
    #[test]
    fn coefficients_reserved_for_parsing_are_zeroed_when_it_returns() {
        for fails in [false, true] {
            let mut records = TileRecords {
                coefficients_f32: vec![7.0; 64],
                unzeroed_coefficients: 64,
                ..TileRecords::default()
            };
            records.coefficients_f32.clear();
            let capacity = records.coefficients_f32.capacity();
            let parsed = zero_coefficients_while(&mut records, |records| {
                assert_eq!(records.coefficients_f32, Vec::<f32>::new());
                if fails {
                    Err(DecodingError::InvalidPrecinct.into())
                } else {
                    Ok(3)
                }
            });
            assert_eq!(parsed.is_err(), fails);
            assert_eq!(records.coefficients_f32, vec![0.0; 64]);
            assert_eq!(records.coefficients_f32.capacity(), capacity);
            assert_eq!(records.unzeroed_coefficients, 0);
        }
    }

    fn classic_test_style() -> CodeBlockStyle {
        CodeBlockStyle::TERMINATE_EACH_PASS
    }

    fn classic_test_code_block() -> CodeBlockRecord {
        CodeBlockRecord {
            area: Rect::with_size(0, 0, 1, 1),
            column: 0,
            row: 0,
            layers: 0..1,
            included: true,
            zero_bit_planes: 0,
            passes_to_decode: 3,
            passes_announced: 0,
            first_filled_cleanup: None,
            decoded_set: None,
            block_coder: Some(crate::measures::BlockCoder::Part1),
            lblock: 3,
            contributing_layers: 1,
        }
    }

    #[test]
    fn cross_image_release_drops_reusable_decode_capacities() {
        let mut ctx = DecoderContext::default();
        ctx.storage.coefficients_f32.reserve(64);
        ctx.storage.segment_shares.reserve(16);
        ctx.tile_decode_context.wavelet_scratch.reserve(64);
        ctx.tile_decode_context
            .classic_block
            .reserve_coefficients_for_test(64);

        ctx.release_reusable_allocations();

        assert_eq!(ctx.storage.coefficients_f32.capacity(), 0);
        assert_eq!(ctx.storage.segment_shares.capacity(), 0);
        assert_eq!(ctx.tile_decode_context.wavelet_scratch.capacity(), 0);
        assert_eq!(
            ctx.tile_decode_context
                .classic_block
                .coefficients_owner_for_test()
                .1,
            0
        );
    }

    #[test]
    fn next_tile_reset_preserves_storage_capacity_for_accounted_reuse() {
        let mut records = TileRecords::default();
        records.coefficients_f32.reserve(64);
        records.layers.reserve(16);
        let coefficient_capacity = records.coefficients_f32.capacity();
        let layer_capacity = records.layers.capacity();

        records.reset_for_next_tile();

        assert_eq!(records.coefficients_f32.capacity(), coefficient_capacity);
        assert_eq!(records.layers.capacity(), layer_capacity);
    }

    #[test]
    fn collect_classic_code_block_data_preserves_zero_length_segments() {
        let mut records = TileRecords::default();
        records
            .layers
            .push(LayerRecord::with_segments(0..3).expect("test segment range"));
        records.segment_shares.push(SegmentShareRecord {
            segment_index: 0,
            pass_count: 1,
            byte_count: 1,
            bytes: &[0xAA],
        });
        records.segment_shares.push(SegmentShareRecord {
            segment_index: 1,
            pass_count: 1,
            byte_count: 0,
            bytes: &[],
        });
        records.segment_shares.push(SegmentShareRecord {
            segment_index: 2,
            pass_count: 1,
            byte_count: 1,
            bytes: &[0xBB],
        });

        let mut budget = DecodeAllocationBudget::for_storage(&records).expect("budget baseline");
        let (combined_data, segments) = collect_classic_code_block_data(
            &classic_test_code_block(),
            &classic_test_style(),
            &records,
            &mut budget,
        )
        .expect("collect classic segments");

        assert_eq!(combined_data, vec![0xAA, 0xBB]);
        assert_eq!(segments.len(), 3);
        assert_eq!(segments[0].data_offset, 0);
        assert_eq!(segments[0].data_length, 1);
        assert_eq!(segments[0].start_coding_pass, 0);
        assert_eq!(segments[0].end_coding_pass, 1);
        assert_eq!(segments[1].data_offset, 1);
        assert_eq!(segments[1].data_length, 0);
        assert_eq!(segments[1].start_coding_pass, 1);
        assert_eq!(segments[1].end_coding_pass, 2);
        assert_eq!(segments[2].data_offset, 1);
        assert_eq!(segments[2].data_length, 1);
        assert_eq!(segments[2].start_coding_pass, 2);
        assert_eq!(segments[2].end_coding_pass, 3);
    }

    #[test]
    fn collect_classic_code_block_data_rejects_non_contiguous_segment_indices() {
        let mut records = TileRecords::default();
        records
            .layers
            .push(LayerRecord::with_segments(0..2).expect("test segment range"));
        records.segment_shares.push(SegmentShareRecord {
            segment_index: 0,
            pass_count: 1,
            byte_count: 1,
            bytes: &[0xAA],
        });
        records.segment_shares.push(SegmentShareRecord {
            segment_index: 2,
            pass_count: 2,
            byte_count: 1,
            bytes: &[0xBB],
        });

        let mut budget = DecodeAllocationBudget::for_storage(&records).expect("budget baseline");
        let error = collect_classic_code_block_data(
            &classic_test_code_block(),
            &classic_test_style(),
            &records,
            &mut budget,
        )
        .expect_err("non-contiguous segment indices must fail");

        assert_eq!(error, DecodingError::CodeBlockDecodeFailure.into());
    }

    #[cfg(feature = "parallel")]
    fn copyback_test_sub_band(width: u32, height: u32) -> (SubBandRecord, TileRecords<'static>) {
        let len = (width * height) as usize;
        let records = TileRecords {
            coefficients_f32: vec![-1.0; len],
            ..TileRecords::default()
        };
        let sub_band = SubBandRecord {
            kind: SubBandKind::LL,
            area: Rect::with_size(0, 0, width, height),
            precincts: 0..0,
            coefficients: 0..len,
            stored_area: Rect::with_size(0, 0, width, height),
        };
        (sub_band, records)
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn decoded_classic_block_copyback_covers_full_block() {
        let (sub_band, mut storage) = copyback_test_sub_band(4, 3);
        let mut coefficient_stats = super::ParallelCoefficientStats::default();
        let mut coefficients = (0..12)
            .map(|value| f32::from(u8::try_from(value).expect("test value fits u8")))
            .collect::<Vec<_>>();
        let block = super::DecodedBlockToPlace {
            destination: super::subband::BlockPlacement::whole(0, 0, 4, 3),
            size: Dimensions {
                width: 4,
                height: 3,
            },
            coefficients: &mut coefficients,
        };

        super::copy_decoded_classic_blocks_to_sub_band(
            &[block],
            &sub_band,
            &mut storage,
            &mut coefficient_stats,
        )
        .expect("full classic block copyback");

        assert_eq!(
            storage.coefficients_f32,
            (0..12)
                .map(|value| f32::from(u8::try_from(value).expect("test value fits u8")))
                .collect::<Vec<_>>()
        );
        assert_eq!(coefficient_stats.scatter_bytes, 12 * size_of::<f32>());
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn decoded_ht_block_copyback_covers_partial_edge_block() {
        let (sub_band, mut storage) = copyback_test_sub_band(5, 3);
        let mut coefficient_stats = super::ParallelCoefficientStats::default();
        let mut coefficients = vec![1.0, 2.0, 3.0, 4.0];
        let block = super::DecodedBlockToPlace {
            destination: super::subband::BlockPlacement::whole(3, 1, 2, 2),
            size: Dimensions {
                width: 2,
                height: 2,
            },
            coefficients: &mut coefficients,
        };

        super::copy_decoded_ht_blocks_to_sub_band(
            &[block],
            &sub_band,
            &mut storage,
            &mut coefficient_stats,
        )
        .expect("partial HT block copyback");

        assert_eq!(
            storage.coefficients_f32,
            vec![
                -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 2.0, -1.0, -1.0, -1.0, 3.0,
                4.0,
            ]
        );
        assert_eq!(coefficient_stats.scatter_bytes, 4 * size_of::<f32>());
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn decoded_block_copyback_rejects_out_of_bounds_blocks() {
        let (sub_band, mut storage) = copyback_test_sub_band(5, 3);
        let mut coefficient_stats = super::ParallelCoefficientStats::default();
        let mut coefficients = vec![1.0, 2.0];
        let block = super::DecodedBlockToPlace {
            destination: super::subband::BlockPlacement::whole(4, 1, 2, 1),
            size: Dimensions {
                width: 2,
                height: 1,
            },
            coefficients: &mut coefficients,
        };

        let error = super::copy_decoded_classic_blocks_to_sub_band(
            &[block],
            &sub_band,
            &mut storage,
            &mut coefficient_stats,
        )
        .expect_err("out-of-bounds block must fail");

        assert_eq!(error, DecodingError::CodeBlockDecodeFailure.into());
        assert_eq!(coefficient_stats.scatter_bytes, 0);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn auto_cpu_parallelism_enables_sub_band_parallel_branches() {
        let branches: [fn(super::CpuDecodeParallelism, usize) -> bool; 2] = [
            super::should_decode_ht_sub_band_in_parallel,
            super::should_decode_classic_sub_band_in_parallel,
        ];
        for threads in [1, 2] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                for (branch, blocks) in branches
                    .iter()
                    .flat_map(|branch| [0, 3, 4, 16, usize::MAX].map(|blocks| (branch, blocks)))
                {
                    assert_eq!(
                        branch(super::CpuDecodeParallelism::Auto, blocks),
                        threads > 1 && blocks >= 4
                    );
                }
            });
        }
    }

    #[test]
    fn serial_cpu_parallelism_disables_ht_sub_band_parallel_branch() {
        assert!(!super::should_decode_ht_sub_band_in_parallel(
            super::CpuDecodeParallelism::Serial,
            16
        ));
    }
}
