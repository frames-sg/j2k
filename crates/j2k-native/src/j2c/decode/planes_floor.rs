// SPDX-License-Identifier: MIT OR Apache-2.0

//! What a full-image decode into component planes charges the decode budget
//! at least, planned from the codestream before anything is decoded.
//!
//! The planes decode charges, in order: the parsed tiles' structural bytes
//! and every component's image-sized plane (`TileWorkspace::reset`), then
//! for each tile its code-block records, the coefficients of its largest
//! component and that component's IDWT workspace (`build`'s allocation plan,
//! with the component coefficient layout). At full resolution each charge
//! here is the same or smaller, so a decode whose floor passes the budget is
//! refused on the planes, serially or on tile workers, and a decode the
//! planes can finish never has a floor past the budget. The floor leaves out
//! what `build` counts by walking precincts (most tag-tree nodes) and every
//! later stage.
//!
//! At a reduction the floor still counts a tile's full-resolution
//! coefficients, more than `build` stores, which is only those of the
//! resolutions the decode reads. Callers choose the streamed rows from the
//! floor, so reduced decodes keep the routes, and the memory, they were
//! measured with: one whose planes fit the budget only by those
//! coefficients streams rather than running on the planes.

use core::mem::size_of;

use crate::checked_decode_sample_count;
use crate::error::{Result, ValidationError};
use crate::j2c::build::{global_code_block_count, IdwtWorkspaceTracker, RecordCounts, SubBandKind};
use crate::j2c::codestream::MainHeader;
use crate::j2c::tile::{self, ResolutionLevelView, TileToDecode};
use crate::j2c::DecodedComponentPlane;
use crate::math::{PaddedSamples, SIMD_WIDTH};
use crate::reader::BitCursor;
use crate::tiles::Rect;

/// The bytes a full-image decode of `data` into component planes charges at
/// least, when its full-image region decode could stream its rows instead:
/// the image streams as far as its main header says (the caller checks
/// `Image::region_decode_streams_rows`), and every tile has its components
/// at full sampling and an inverse MCT only over three or more components
/// whose first three share a wavelet (as `streams_rows` requires). `None`
/// when it could not, or when the header alone puts the planes, one tile's
/// coefficients and its IDWT buffers within half of `budget`, which leaves
/// the planes decode far from it unless its metadata is unusually large.
///
/// `retained_image_bytes` is what the image holds while it decodes, the
/// tile parse's baseline. Errors are the tile parse's, which the planes
/// decode reports too.
pub(crate) fn full_decode_planes_floor<'a>(
    data: &'a [u8],
    main_header: &MainHeader<'a>,
    retained_image_bytes: usize,
    budget: usize,
    planning_extra_bytes: usize,
    control: &crate::DecodeOperationControl,
    save: &mut Option<tile::ParsedTiles<'a>>,
) -> Result<Option<usize>> {
    control.check()?;
    let planes = planes_bytes(main_header)?;
    if header_estimate(main_header, planes).saturating_mul(2) <= budget {
        return Ok(None);
    }
    let mut reader = BitCursor::with_stop_flag(data, control.cancellation());
    let planning_bytes = retained_image_bytes
        .checked_add(planning_extra_bytes)
        .ok_or(ValidationError::ImageTooLarge)?;
    // Keep the parsed graph for the execution that immediately follows.
    // A standalone planning query drops the owner upon return.
    let tiles = match main_header.parsed_tiles.as_deref() {
        Some(tiles) => tiles,
        None => save.insert(tile::parse(&mut reader, main_header, planning_bytes)?),
    };
    control.check()?;
    if tiles.is_empty() {
        return Ok(None);
    }
    let skipped = main_header.omitted_resolutions;
    let mut tile_floor = 0_usize;
    for tile in tiles.iter() {
        control.check()?;
        if !tile_streams_rows(tile, main_header.components.len()) {
            return Ok(None);
        }
        tile_floor = tile_floor.max(tile_workspace_floor(tile, skipped));
    }
    Ok(Some(
        retained_image_bytes
            .saturating_add(if main_header.parsed_tiles.is_some() {
                0
            } else {
                tiles.metadata_owner_bytes()
            })
            .saturating_add(planes)
            .saturating_add(tile_floor),
    ))
}

/// What `reset` charges for every component's plane of the output image.
fn planes_bytes(main_header: &MainHeader<'_>) -> Result<usize> {
    region_planes_bytes(
        main_header,
        main_header.grid.output_size().width,
        main_header.grid.output_size().height,
    )
}

/// What `reset` charges for every component's plane of a `width` x
/// `height` output.
pub(super) fn region_planes_bytes(
    main_header: &MainHeader<'_>,
    width: u32,
    height: u32,
) -> Result<usize> {
    let samples = checked_decode_sample_count(width, height)?;
    let padded =
        PaddedSamples::<SIMD_WIDTH>::padded_len(samples).ok_or(ValidationError::ImageTooLarge)?;
    let components = main_header.components.len();
    Ok(padded
        .saturating_mul(size_of::<f32>())
        .saturating_mul(components)
        .saturating_add(components.saturating_mul(size_of::<DecodedComponentPlane>())))
}

/// The planes, plus the coefficients and twice the output-resolution
/// samples of one SIZ tile in `f32`: about what the planes decode charges
/// for its largest tile, the IDWT's output, next-level scratch and band
/// scratch included, without records or metadata.
fn header_estimate(main_header: &MainHeader<'_>, planes: usize) -> usize {
    let size = &main_header.grid;
    let full = |tile: u32, extent: u32, offset: u32| tile.min(extent.saturating_sub(offset));
    let width = full(
        size.tile_size.width,
        size.reference_grid.width,
        size.first_tile_offset.x,
    );
    let height = full(
        size.tile_size.height,
        size.reference_grid.height,
        size.first_tile_offset.y,
    );
    let reduced = |length: u32| {
        u32::try_from(u64::from(length) >> main_header.omitted_resolutions)
            .unwrap_or(u32::MAX)
            .saturating_add(2)
    };
    let full_samples = (width as usize).saturating_mul(height as usize);
    let output_samples = (reduced(width) as usize).saturating_mul(reduced(height) as usize);
    planes.saturating_add(
        full_samples
            .saturating_add(output_samples.saturating_mul(2))
            .saturating_mul(size_of::<f32>()),
    )
}

/// The tile-level conditions of `streams_rows` that `tile`'s header
/// settles.
fn tile_streams_rows(tile: &TileToDecode<'_>, components: usize) -> bool {
    let infos = &tile.components;
    infos.len() == components
        && infos.iter().all(|component| {
            component.siz.separation_x.get() == 1
                && component.siz.separation_y.get() == 1
                && !component.needs_integer_decoding()
        })
        && (!tile.multiple_component_transformation
            || (components >= 3
                && infos[1..3]
                    .iter()
                    .all(|component| component.transformation() == infos[0].transformation())))
}

/// What `build` charges for `tile` at least beside the planes: its records,
/// its largest component's `f32` coefficients at full resolution (more than
/// it stores at a reduction; see the module docs), and the largest
/// component IDWT workspace at the output resolution. A component that has no
/// valid geometry adds nothing, because `build` refuses it.
fn tile_workspace_floor(tile: &TileToDecode<'_>, skipped: u8) -> usize {
    let mut records = RecordCounts::default();
    let mut coefficients = 0_usize;
    let mut idwt = 0_usize;
    for component_tile in tile.component_tiles().flatten() {
        coefficients = coefficients.max(rect_samples(component_tile.area));
        records.tile_decompositions = records.tile_decompositions.saturating_add(1);
        let active = usize::from(
            component_tile
                .parameters
                .decomposition_levels()
                .saturating_sub(skipped),
        );
        let mut idwt_tracker =
            IdwtWorkspaceTracker::new(Some(active), component_tile.parameters.transformation());
        let mut ll_rect = Rect::default();
        for resolution_tile in component_tile.resolution_tiles() {
            if resolution_tile.number == 0 {
                ll_rect = resolution_tile.sub_band_area(SubBandKind::LL);
                add_sub_band_records(
                    &mut records,
                    &resolution_tile,
                    SubBandKind::LL,
                    tile.layer_count,
                );
                continue;
            }
            records.decompositions = records.decompositions.saturating_add(1);
            idwt_tracker.observe(resolution_tile.area);
            for sub_band_kind in [SubBandKind::HL, SubBandKind::LH, SubBandKind::HH] {
                add_sub_band_records(
                    &mut records,
                    &resolution_tile,
                    sub_band_kind,
                    tile.layer_count,
                );
            }
        }
        idwt = idwt.max(
            idwt_tracker
                .finish(ll_rect)
                .ok()
                .flatten()
                .unwrap_or(usize::MAX),
        );
    }
    let records_bytes = records.checked_bytes().unwrap_or(usize::MAX);
    records_bytes.saturating_add(
        coefficients
            .saturating_add(idwt)
            .saturating_mul(size_of::<f32>()),
    )
}

fn rect_samples(rect: Rect) -> usize {
    (rect.width() as usize).saturating_mul(rect.height() as usize)
}

/// Add one sub-band's records to the floor, counting tag-tree nodes only as
/// the two trees of each precinct need at least: a root and one leaf per
/// code-block.
fn add_sub_band_records(
    records: &mut RecordCounts,
    resolution_tile: &ResolutionLevelView,
    sub_band_kind: SubBandKind,
    layers: u8,
) {
    let precincts = usize::try_from(resolution_tile.precinct_count()).unwrap_or(usize::MAX);
    let code_blocks = global_code_block_count(
        resolution_tile,
        resolution_tile.sub_band_area(sub_band_kind),
    )
    .unwrap_or(usize::MAX);
    records.sub_bands = records.sub_bands.saturating_add(1);
    records.precincts = records.precincts.saturating_add(precincts);
    records.code_blocks = records.code_blocks.saturating_add(code_blocks);
    records.layers = records
        .layers
        .saturating_add(code_blocks.saturating_mul(usize::from(layers)));
    records.tag_tree_nodes = records
        .tag_tree_nodes
        .saturating_add(precincts.max(code_blocks).saturating_mul(2));
}
