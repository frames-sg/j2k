//! Creating tiles and parsing their constituent tile parts.

use alloc::vec::Vec;

use super::build::{PrecinctData, SubBandType};
use super::codestream::{
    markers, ComponentInfo, Header, ProgressionChange, ProgressionOrder, SizeData,
};
use super::rect::IntRect;
use crate::error::{bail, MarkerError, Result, TileError, ValidationError};
use crate::reader::BitReader;

mod cursor;
mod metadata;
mod parsed;
mod tile_part;

pub(crate) use cursor::TilePartCursor;
use metadata::{inherit_tile_metadata, TileMetadataBudget};
pub(crate) use parsed::ParsedTiles;
use tile_part::parse_tile_part;

/// Common reduction ladder after applying every tile's coding overrides.
pub(crate) fn max_reduction_levels_with_control(
    data: &[u8],
    header: &Header<'_>,
    retained_baseline_bytes: usize,
    control: &crate::DecodeOperationControl,
) -> Result<u8> {
    control.check()?;
    let mut reader = BitReader::with_cancellation(data, control.cancellation());
    let tiles = parse(&mut reader, header, retained_baseline_bytes)?;
    control.check()?;
    // Tile components already inherit defaults and apply COD/COC overrides.
    // A superseded main-header default must not shorten the effective ladder.
    tiles
        .iter()
        .flat_map(|tile| &tile.component_infos)
        .map(ComponentInfo::num_decomposition_levels)
        .min()
        .map(|maximum| maximum.min(31))
        .ok_or_else(|| ValidationError::InvalidComponentMetadata.into())
}

/// Match the bitmap region decoder after effective tile coding overrides.
/// Float bitmaps do not have the borrowed component API's precision limit.
pub(crate) fn validate_region_bitmap_layout(
    data: &[u8],
    header: &Header<'_>,
    retained_baseline_bytes: usize,
    control: &crate::DecodeOperationControl,
) -> Result<()> {
    control.check()?;
    if header
        .component_infos
        .iter()
        .all(|component| component.size_info.precision <= super::MAX_F32_PLANE_PRECISION)
    {
        return Ok(());
    }
    // Effective tile coding styles must parse within the allowance; every
    // exact-integer sampling layout then has a bounded region store.
    let mut reader = BitReader::with_cancellation(data, control.cancellation());
    parse(&mut reader, header, retained_baseline_bytes)?;
    control.check()
}

#[cfg(test)]
std::thread_local! {
    static TILE_PARSE_CALLS: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_tile_parse_calls() {
    TILE_PARSE_CALLS.set(0);
}

#[cfg(test)]
pub(crate) fn tile_parse_calls() -> u64 {
    TILE_PARSE_CALLS.get()
}

fn ceil_div_by_power_of_two(value: u32, exponent: u8) -> u32 {
    if exponent == 0 {
        value
    } else if u32::from(exponent) >= u32::BITS {
        u32::from(value != 0)
    } else {
        value.div_ceil(1_u32 << exponent)
    }
}

fn subband_coordinate(value: u32, decomposition_level: u8, high_pass: bool) -> u32 {
    let adjusted = if !high_pass || decomposition_level == 0 {
        value
    } else if u32::from(decomposition_level) > u32::BITS {
        0
    } else {
        let offset = 1_u32 << (decomposition_level - 1);
        value.saturating_sub(offset)
    };
    ceil_div_by_power_of_two(adjusted, decomposition_level)
}

/// A single tile in the image.
#[derive(Debug)]
#[expect(
    clippy::struct_field_names,
    reason = "tile_parts is the JPEG 2000 specification term for a tile's ordered parts"
)]
pub(crate) struct Tile<'a> {
    /// The index of the tile, in row-major order.
    pub(crate) idx: u32,
    /// The concatenated tile parts that contain all the information for all
    /// constituent codeblocks.
    pub(crate) tile_parts: Vec<TilePart<'a>>,
    /// Parameters for each component. In most cases, those are directly
    /// inherited from the main header. But in some cases, individual tiles
    /// might override them.
    pub(crate) component_infos: Vec<ComponentInfo>,
    /// The rectangle making up the area of the tile. `x1` and `y1` are
    /// exclusive.
    pub(crate) rect: IntRect,
    pub(crate) progression_order: ProgressionOrder,
    pub(crate) progression_changes: Vec<ProgressionChange>,
    pub(crate) num_layers: u8,
    pub(crate) mct: bool,
    /// A partial codestream ended before its EOC marker, so packets of this
    /// tile that the walk does not reach may follow in the bytes not yet
    /// present (see [`crate::DecodeSettings::partial_codestream`]).
    pub(crate) stream_truncated: bool,
    /// This tile's last tile part is the one the partial codestream ends
    /// inside: a packet that fails to parse there marks the end of the data.
    pub(crate) truncated_last_part: bool,
    #[cfg(feature = "std")]
    pub(crate) packet_directory:
        Option<alloc::sync::Arc<super::segment::directory::PacketDirectory>>,
}

/// A tile part where packet headers and packet data are interleaved.
#[derive(Debug)]
pub(crate) struct MergedTilePart<'a> {
    pub(crate) data: BitReader<'a>,
    packet_lengths: PacketLengthMetadata,
}

/// A tile part where packet headers and packet data are separated.
#[derive(Debug)]
pub(crate) struct SeparatedTilePart<'a> {
    pub(crate) headers: Vec<BitReader<'a>>,
    pub(crate) body: BitReader<'a>,
    packet_lengths: PacketLengthMetadata,
}

#[derive(Debug)]
pub(crate) enum TilePart<'a> {
    Merged(MergedTilePart<'a>),
    Separated(SeparatedTilePart<'a>),
}

#[derive(Debug, Default)]
struct PacketLengthMetadata {
    present: bool,
    lengths: Vec<u32>,
}

crate::move_only::assert_move_only!(
    Tile<'static>,
    MergedTilePart<'static>,
    SeparatedTilePart<'static>,
    TilePart<'static>,
    PacketLengthMetadata,
);

impl PacketLengthMetadata {
    fn new(present: bool, lengths: Vec<u32>) -> Self {
        Self { present, lengths }
    }
}

impl TilePart<'_> {
    #[cfg(feature = "std")]
    pub(crate) fn unindexed_inline_bounds(&self) -> Option<(usize, usize)> {
        match self {
            Self::Merged(part) if !part.packet_lengths.present => Some((
                part.data.offset(),
                part.data.offset().checked_add(part.data.tail()?.len())?,
            )),
            Self::Merged(_) | Self::Separated(_) => None,
        }
    }

    /// The number of PLT packet lengths when this tile-part's packets can be
    /// skipped whole by length: headers in-band and lengths signalled.
    pub(crate) fn skippable_packet_count(&self) -> Option<usize> {
        match self {
            Self::Merged(part) if part.packet_lengths.present => {
                Some(part.packet_lengths.lengths.len())
            }
            Self::Merged(_) | Self::Separated(_) => None,
        }
    }

    /// Bytes holding this tile-part's packet headers: the whole tile-part
    /// when headers are in-band, the PPM/PPT headers otherwise. Every packet
    /// header takes at least one byte.
    pub(crate) fn packet_header_bytes(&self) -> usize {
        let len = |reader: &crate::reader::BitReader<'_>| reader.tail().map_or(0, <[u8]>::len);
        match self {
            Self::Merged(part) => len(&part.data),
            Self::Separated(part) => part.headers.iter().map(len).sum(),
        }
    }
}

/// Reference-grid bounds of a tile, clipped to the image area.
pub(crate) fn tile_rect(size_data: &SizeData, x_coord: u32, y_coord: u32) -> IntRect {
    // See B-7, B-8, B-9 and B-10. Saturating arithmetic: the results
    // are clamped against the reference grid anyway, and a saturated
    // intermediate already exceeds every in-grid bound, so the clamp
    // still produces the mathematically correct edge for crafted
    // headers whose products overflow u32.
    let x0 = u32::max(
        size_data
            .tile_x_offset
            .saturating_add(x_coord.saturating_mul(size_data.tile_width)),
        size_data.image_area_x_offset,
    );
    let y0 = u32::max(
        size_data
            .tile_y_offset
            .saturating_add(y_coord.saturating_mul(size_data.tile_height)),
        size_data.image_area_y_offset,
    );

    // Note that `x1` and `y1` are exclusive.
    let x1 = u32::min(
        size_data.tile_x_offset.saturating_add(
            x_coord
                .saturating_add(1)
                .saturating_mul(size_data.tile_width),
        ),
        size_data.reference_grid_width,
    );
    let y1 = u32::min(
        size_data.tile_y_offset.saturating_add(
            y_coord
                .saturating_add(1)
                .saturating_mul(size_data.tile_height),
        ),
        size_data.reference_grid_height,
    );

    IntRect::from_ltrb(x0, y0, x1, y1)
}

impl Tile<'_> {
    fn new(idx: u32, header: &Header<'_>) -> Self {
        let size = &header.size_data;
        let rect = tile_rect(size, size.tile_x_coord(idx), size.tile_y_coord(idx));

        Tile {
            #[cfg(feature = "std")]
            packet_directory: None,
            idx,
            // Will be filled once we start parsing.
            tile_parts: Vec::new(),
            rect,
            // By default, each tile inherits the settings from the main
            // header. When parsing the tile parts, some of these settings
            // might be overridden.
            component_infos: Vec::new(),
            progression_order: header.global_coding_style.progression_order,
            progression_changes: Vec::new(),
            mct: header.global_coding_style.mct,
            num_layers: header.global_coding_style.num_layers,
            stream_truncated: false,
            truncated_last_part: false,
        }
    }

    pub(crate) fn check_cancelled(&self) -> Result<()> {
        if let Some(part) = self.tile_parts.first() {
            match part {
                TilePart::Merged(part) => part.data.check_cancelled()?,
                TilePart::Separated(part) => part.body.check_cancelled()?,
            }
        }
        Ok(())
    }

    pub(crate) fn component_tiles(&self) -> impl Iterator<Item = ComponentTile<'_>> {
        self.component_infos
            .iter()
            .map(|i| ComponentTile::new(self, i))
    }
}

/// A plan may borrow the tile graph retained by this operation. Its
/// allocation is then already included in the caller's live baseline.
pub(crate) enum PlanTiles<'s, 'a> {
    Borrowed(&'s ParsedTiles<'a>, usize),
    Parsed(ParsedTiles<'a>),
}

impl<'a> core::ops::Deref for PlanTiles<'_, 'a> {
    type Target = ParsedTiles<'a>;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(tiles, _) => tiles,
            Self::Parsed(tiles) => tiles,
        }
    }
}

impl PlanTiles<'_, '_> {
    pub(crate) fn structural_workspace_bytes(&self) -> usize {
        match self {
            Self::Borrowed(_, live) => *live,
            Self::Parsed(tiles) => tiles.structural_workspace_bytes(),
        }
    }
}

pub(crate) fn for_plan<'s, 'a>(
    reader: &mut BitReader<'a>,
    header: &'s Header<'a>,
    live: usize,
) -> Result<PlanTiles<'s, 'a>> {
    reader.check_cancelled()?;
    match &header.planning_tiles {
        Some(tiles) => Ok(PlanTiles::Borrowed(tiles, live)),
        None => parse(reader, header, live).map(PlanTiles::Parsed),
    }
}

/// Create the tiles and parse their constituent tile parts.
pub(crate) fn parse<'a>(
    reader: &mut BitReader<'a>,
    main_header: &Header<'a>,
    retained_image_bytes: usize,
) -> Result<ParsedTiles<'a>> {
    #[cfg(test)]
    TILE_PARSE_CALLS.set(TILE_PARSE_CALLS.get().saturating_add(1));

    reader.check_cancelled()?;
    let mut metadata_budget = TileMetadataBudget::for_image(main_header, retained_image_bytes)?;
    let num_tiles = usize::try_from(main_header.size_data.num_tiles())
        .map_err(|_| ValidationError::ImageTooLarge)?;

    let mut tiles = Vec::new();
    metadata_budget.try_reserve_retained(&mut tiles, num_tiles)?;
    for idx in 0..main_header.size_data.num_tiles() {
        reader.check_cancelled()?;
        tiles.push(Tile::new(idx, main_header));
        let tile = tiles.last_mut().ok_or(ValidationError::ImageTooLarge)?;
        inherit_tile_metadata(tile, main_header, &mut metadata_budget)?;
    }

    let mut ppm_packet_idx = 0;
    let mut stream_truncated = false;
    let mut first = true;
    while first || reader.peek_marker() == Some(markers::SOT) {
        first = false;
        let end = parse_tile_part(
            reader,
            main_header,
            &mut tiles,
            &mut ppm_packet_idx,
            &mut metadata_budget,
        )?;
        if end == TilePartEnd::Truncated {
            stream_truncated = true;
            break;
        }
    }
    // A partial codestream that stops between tile parts, or inside the
    // marker after one, may still have tile parts to come.
    if main_header.partial && !stream_truncated && reader.tail().is_none_or(|tail| tail.len() < 2) {
        stream_truncated = true;
    }

    if stream_truncated {
        // PPM headers of tile parts not yet present stay unused, and the
        // codestream has no EOC yet.
        for tile in &mut tiles {
            tile.stream_truncated = true;
        }
    } else {
        if main_header.strict && ppm_packet_idx != main_header.ppm_packets.len() {
            bail!(TileError::Invalid);
        }

        if main_header.strict && reader.read_marker()? != markers::EOC {
            bail!(MarkerError::Expected("EOC"));
        }
    }

    reader.check_cancelled()?;
    metadata_budget.validate_owner_graph(&tiles)?;
    Ok(ParsedTiles::new(
        tiles,
        metadata_budget.retained_bytes(),
        metadata_budget.retained_owner_bytes(),
        stream_truncated,
    ))
}

/// How a tile part ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TilePartEnd {
    /// The tile part is present in full.
    Complete,
    /// A partial codestream ends inside the tile part (or before its data):
    /// nothing after it is present.
    Truncated,
}

/// A tile, instantiated to a specific component.
#[derive(Debug, Copy, Clone)]
pub(crate) struct ComponentTile<'a> {
    pub(crate) tile: &'a Tile<'a>,
    /// The information of the component of the tile.
    pub(crate) component_info: &'a ComponentInfo,
    /// The rectangle of the component tile.
    pub(crate) rect: IntRect,
}

impl<'a> ComponentTile<'a> {
    #[expect(
        clippy::similar_names,
        reason = "paired axis, subband, and marker names follow JPEG 2000 specification notation"
    )]
    pub(crate) fn new(tile: &'a Tile<'a>, component_info: &'a ComponentInfo) -> Self {
        let tile_rect = tile.rect;

        let rect = if component_info.size_info.horizontal_resolution == 1
            && component_info.size_info.vertical_resolution == 1
        {
            tile_rect
        } else {
            // As described in B-12.
            let t_x0 = tile_rect
                .x0
                .div_ceil(u32::from(component_info.size_info.horizontal_resolution));
            let t_y0 = tile_rect
                .y0
                .div_ceil(u32::from(component_info.size_info.vertical_resolution));
            let t_x1 = tile_rect
                .x1
                .div_ceil(u32::from(component_info.size_info.horizontal_resolution));
            let t_y1 = tile_rect
                .y1
                .div_ceil(u32::from(component_info.size_info.vertical_resolution));

            IntRect::from_ltrb(t_x0, t_y0, t_x1, t_y1)
        };

        ComponentTile {
            tile,
            component_info,
            rect,
        }
    }

    pub(crate) fn resolution_tiles(&self) -> impl Iterator<Item = ResolutionTile<'_>> {
        (0..self
            .component_info
            .coding_style
            .parameters
            .num_resolution_levels)
            .map(|r| ResolutionTile::new(*self, r))
    }
}

/// A tile instantiated to a specific resolution of a component tile.
pub(crate) struct ResolutionTile<'a> {
    /// The resolution of the tile.
    pub(crate) resolution: u8,
    /// The decomposition level of the tile.
    pub(crate) decomposition_level: u8,
    /// The underlying component tile.
    pub(crate) component_tile: ComponentTile<'a>,
    /// The rectangle of the resolution tile.
    pub(crate) rect: IntRect,
}

impl<'a> ResolutionTile<'a> {
    pub(crate) fn new(component_tile: ComponentTile<'a>, resolution: u8) -> Self {
        assert!(
            component_tile
                .component_info
                .coding_style
                .parameters
                .num_resolution_levels
                > resolution
        );

        let rect = {
            // See formula B-14.
            let n_l = component_tile
                .component_info
                .coding_style
                .parameters
                .num_decomposition_levels;

            let scale = n_l - resolution;
            let tx0 = ceil_div_by_power_of_two(component_tile.rect.x0, scale);
            let ty0 = ceil_div_by_power_of_two(component_tile.rect.y0, scale);
            let tx1 = ceil_div_by_power_of_two(component_tile.rect.x1, scale);
            let ty1 = ceil_div_by_power_of_two(component_tile.rect.y1, scale);

            IntRect::from_ltrb(tx0, ty0, tx1, ty1)
        };

        // Decomposition level and resolution level are inversely related
        // to each other. In addition to that, there is always one more
        // resolution than decomposition levels (resolution level 0 only
        // include the LL subband of the N_L decomposition, resolution level
        // 1 includes the HL, LH and HH subbands of the N_L decomposition.
        let decomposition_level = {
            if resolution == 0 {
                component_tile
                    .component_info
                    .coding_style
                    .parameters
                    .num_decomposition_levels
            } else {
                component_tile
                    .component_info
                    .coding_style
                    .parameters
                    .num_decomposition_levels
                    - (resolution - 1)
            }
        };

        ResolutionTile {
            resolution,
            decomposition_level,
            component_tile,
            rect,
        }
    }

    #[expect(
        clippy::similar_names,
        reason = "paired axis, subband, and marker names follow JPEG 2000 specification notation"
    )]
    pub(crate) fn sub_band_rect(&self, sub_band_type: SubBandType) -> IntRect {
        // This is the only permissible sub-band type for the given resolution.
        if self.resolution == 0 {
            assert_eq!(sub_band_type, SubBandType::LowLow);
        }

        // Formula B-15.

        let high_pass_x = matches!(sub_band_type, SubBandType::HighLow | SubBandType::HighHigh);
        let high_pass_y = matches!(sub_band_type, SubBandType::LowHigh | SubBandType::HighHigh);

        let tbx_0 = subband_coordinate(
            self.component_tile.rect.x0,
            self.decomposition_level,
            high_pass_x,
        );
        let tbx_1 = subband_coordinate(
            self.component_tile.rect.x1,
            self.decomposition_level,
            high_pass_x,
        );
        let tby_0 = subband_coordinate(
            self.component_tile.rect.y0,
            self.decomposition_level,
            high_pass_y,
        );
        let tby_1 = subband_coordinate(
            self.component_tile.rect.y1,
            self.decomposition_level,
            high_pass_y,
        );

        IntRect::from_ltrb(tbx_0, tby_0, tbx_1, tby_1)
    }

    /// The exponent for determining the horizontal size of a precinct.
    ///
    /// `PPx` in the specification.
    fn precinct_exponent_x(&self) -> u8 {
        self.component_tile
            .component_info
            .coding_style
            .parameters
            .precinct_exponents[self.resolution as usize]
            .0
    }

    /// The exponent for determining the vertical size of a precinct.
    ///
    /// `PPx` in the specification.
    fn precinct_exponent_y(&self) -> u8 {
        self.component_tile
            .component_info
            .coding_style
            .parameters
            .precinct_exponents[self.resolution as usize]
            .1
    }

    fn num_precincts_x(&self) -> u32 {
        // See B-16.
        let IntRect { x0, x1, .. } = self.rect;

        if x0 == x1 {
            0
        } else {
            x1.div_ceil(2_u32.pow(u32::from(self.precinct_exponent_x())))
                - x0 / 2_u32.pow(u32::from(self.precinct_exponent_x()))
        }
    }

    fn num_precincts_y(&self) -> u32 {
        // See B-16.
        let IntRect { y0, y1, .. } = self.rect;

        if y0 == y1 {
            0
        } else {
            y1.div_ceil(2_u32.pow(u32::from(self.precinct_exponent_y())))
                - y0 / 2_u32.pow(u32::from(self.precinct_exponent_y()))
        }
    }

    pub(crate) fn num_precincts(&self) -> u64 {
        u64::from(self.num_precincts_x()) * u64::from(self.num_precincts_y())
    }

    /// Return an iterator over the data of the precincts in this resolution
    /// tile.
    pub(crate) fn precincts(&self) -> Option<impl Iterator<Item = PrecinctData>> {
        self.precinct_grid().map(PrecinctGrid::iter)
    }

    /// The validated precinct grid of this resolution tile, whose precincts
    /// [`Self::precincts`] lists in order and [`PrecinctGrid::rect_at`] finds
    /// by index.
    #[expect(
        clippy::similar_names,
        reason = "paired axis, subband, and marker names follow JPEG 2000 specification notation"
    )]
    pub(crate) fn precinct_grid(&self) -> Option<PrecinctGrid> {
        let num_precincts_y = self.num_precincts_y();
        let num_precincts_x = self.num_precincts_x();

        let mut ppx = self.precinct_exponent_x();
        let mut ppy = self.precinct_exponent_y();

        let mut y_start = (self.rect.y0 / (1 << ppy)) * (1 << ppy);
        let mut x_start = (self.rect.x0 / (1 << ppx)) * (1 << ppx);

        // It is unclear why this is necessary, but it is. The spec only
        // mentions that ppx/ppy must be decreased when calculating codeblock
        // dimensions, but not that it's necessary for precincts as well.
        if self.resolution > 0 {
            ppx = ppx.checked_sub(1)?;
            ppy = ppy.checked_sub(1)?;

            x_start /= 2;
            y_start /= 2;
        }

        let ppx_pow2 = 1_u32 << ppx;
        let ppy_pow2 = 1_u32 << ppy;

        let nl_minus_r = self
            .component_tile
            .component_info
            .num_decomposition_levels()
            - self.resolution;

        let x_stride = 1_u64.checked_shl(u32::from(
            self.precinct_exponent_x().checked_add(nl_minus_r)?,
        ))?;
        let y_stride = 1_u64.checked_shl(u32::from(
            self.precinct_exponent_y().checked_add(nl_minus_r)?,
        ))?;

        let precinct_x_step = u64::from(
            self.component_tile
                .component_info
                .size_info
                .horizontal_resolution,
        )
        .checked_mul(x_stride)?;

        let precinct_y_step = u64::from(
            self.component_tile
                .component_info
                .size_info
                .vertical_resolution,
        )
        .checked_mul(y_stride)?;
        let precinct_grid_width = 1_u32.checked_shl(u32::from(self.precinct_exponent_x()))?;
        let precinct_grid_height = 1_u32.checked_shl(u32::from(self.precinct_exponent_y()))?;

        // These variables are used to map the start coordinates of each
        // precinct _on the reference grid_. Remember that the first
        // precinct in each row/column is at the start position of the tile
        // which might not be a multiple of precinct exponent, but all subsequent
        // precincts are at a multiple of the exponent.
        let mut r_x = u64::from(self.component_tile.tile.rect.x0);
        let mut r_y = u64::from(self.component_tile.tile.rect.y0);

        // The second part of the condition in the formula in B.12.1.3. If it
        // is divisible, then we can't take the x/y position of the tile
        // as the start of the precinct, but instead have to advance to the
        // next multiple.
        if !r_x.is_multiple_of(precinct_x_step) && self.rect.x0.is_multiple_of(precinct_grid_width)
        {
            r_x = r_x.checked_next_multiple_of(precinct_x_step)?;
        }

        // Same as above.
        if !r_y.is_multiple_of(precinct_y_step) && self.rect.y0.is_multiple_of(precinct_grid_height)
        {
            r_y = r_y.checked_next_multiple_of(precinct_y_step)?;
        }

        // A precinct's reference-grid stride can exceed u32 even though its
        // only in-image position is zero (B.12). Validate the last emitted
        // position before narrowing; an unused successor need not fit.
        let positions_fit = |first: u64, step: u64, count: u32, end: u32| {
            if count == 0 {
                return Some(());
            }
            let last = if count == 1 {
                first
            } else {
                first
                    .checked_add(1)?
                    .checked_next_multiple_of(step)?
                    .checked_add(u64::from(count - 2).checked_mul(step)?)?
            };
            (last < u64::from(end)).then_some(())
        };
        positions_fit(
            r_x,
            precinct_x_step,
            num_precincts_x,
            self.component_tile.tile.rect.x1,
        )?;
        positions_fit(
            r_y,
            precinct_y_step,
            num_precincts_y,
            self.component_tile.tile.rect.y1,
        )?;

        Some(PrecinctGrid {
            num_x: num_precincts_x,
            num_y: num_precincts_y,
            ppx_pow2,
            ppy_pow2,
            x_start,
            y_start,
            first_r_x: r_x,
            first_r_y: r_y,
            x_step: precinct_x_step,
            y_step: precinct_y_step,
        })
    }

    pub(crate) fn code_block_width(&self) -> u32 {
        // See B-17.
        let xcb = self
            .component_tile
            .component_info
            .coding_style
            .parameters
            .code_block_width;

        let xcb = if self.resolution > 0 {
            u8::min(xcb, self.precinct_exponent_x() - 1)
        } else {
            u8::min(xcb, self.precinct_exponent_x())
        };

        2_u32.pow(u32::from(xcb))
    }

    pub(crate) fn code_block_height(&self) -> u32 {
        // See B-18.
        let ycb = self
            .component_tile
            .component_info
            .coding_style
            .parameters
            .code_block_height;

        let ycb = if self.resolution > 0 {
            u8::min(ycb, self.precinct_exponent_y() - 1)
        } else {
            u8::min(ycb, self.precinct_exponent_y())
        };

        2_u32.pow(u32::from(ycb))
    }
}

/// The precincts of one resolution tile: a grid of `num_x` by `num_y` cells
/// of `ppx_pow2` by `ppy_pow2` sub-band samples from `(x_start, y_start)`.
/// Each precinct's reference-grid position starts at the tile origin, aligned
/// past it when the grid is, and steps by whole precinct strides.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PrecinctGrid {
    num_x: u32,
    num_y: u32,
    ppx_pow2: u32,
    ppy_pow2: u32,
    x_start: u32,
    y_start: u32,
    first_r_x: u64,
    first_r_y: u64,
    x_step: u64,
    y_step: u64,
}

impl PrecinctGrid {
    /// Every precinct, row by row.
    pub(crate) fn iter(self) -> impl Iterator<Item = PrecinctData> {
        (0..self.num_y).flat_map(move |y| (0..self.num_x).map(move |x| self.cell(x, y)))
    }

    /// Precinct `idx`, numbered row by row as [`Self::iter`] lists them, or
    /// `None` past the last.
    #[cfg(test)]
    pub(crate) fn at(self, idx: u64) -> Option<PrecinctData> {
        let x = u32::try_from(idx % u64::from(self.num_x.max(1))).ok()?;
        let y = u32::try_from(idx / u64::from(self.num_x.max(1))).ok()?;
        (x < self.num_x && y < self.num_y).then(|| self.cell(x, y))
    }

    /// The first position, or the first aligned stride past it and whole
    /// strides from there: [`ResolutionTile::precinct_grid`] checked that
    /// every emitted position fits the tile.
    fn position(first: u64, step: u64, index: u32) -> u64 {
        if index == 0 {
            first
        } else {
            (first + 1).next_multiple_of(step) + u64::from(index - 1) * step
        }
    }

    /// How many indices [`Self::rect_at`] accepts: it answers exactly the
    /// indices below this.
    pub(crate) fn rect_count(self) -> usize {
        usize::try_from(u64::from(self.num_x) * u64::from(self.num_y)).unwrap_or(usize::MAX)
    }

    /// The rectangle of precinct `idx` alone, numbered row by row as
    /// [`Self::iter`] lists them, or `None` past the last.
    pub(crate) fn rect_at(self, idx: usize) -> Option<IntRect> {
        let columns = usize::try_from(self.num_x).ok()?;
        let x = u32::try_from(idx.checked_rem(columns)?).ok()?;
        let y = u32::try_from(idx / columns).ok()?;
        (y < self.num_y).then(|| self.cell_rect(x, y))
    }

    fn cell_rect(self, x: u32, y: u32) -> IntRect {
        let x0 = x * self.ppx_pow2 + self.x_start;
        let y0 = y * self.ppy_pow2 + self.y_start;
        // A grid cell may end at 2^32. Image/subband endpoints are at most
        // u32::MAX, so clipping here preserves every possible coefficient
        // without overflowing the cell edge.
        IntRect::from_ltrb(
            x0,
            y0,
            x0.saturating_add(self.ppx_pow2),
            y0.saturating_add(self.ppy_pow2),
        )
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "precinct_grid checked every emitted coordinate against the u32 tile endpoint"
    )]
    fn cell(self, x: u32, y: u32) -> PrecinctData {
        PrecinctData {
            r_x: Self::position(self.first_r_x, self.x_step, x) as u32,
            r_y: Self::position(self.first_r_y, self.y_step, y) as u32,
            #[cfg(test)]
            rect: self.cell_rect(x, y),
            idx: u64::from(self.num_x) * u64::from(y) + u64::from(x),
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::j2c::codestream::{
        CodeBlockStyle, CodingStyleComponent, CodingStyleDefault, CodingStyleFlags,
        CodingStyleParameters, ComponentSizeInfo, QuantizationInfo, QuantizationStyle, SizeData,
        WaveletTransform,
    };

    #[test]
    fn power_of_two_geometry_preserves_u32_boundaries() {
        assert_eq!(ceil_div_by_power_of_two(u32::MAX, 0), u32::MAX);
        assert_eq!(ceil_div_by_power_of_two(u32::MAX, 31), 2);
        assert_eq!(ceil_div_by_power_of_two(u32::MAX, 32), 1);
        assert_eq!(ceil_div_by_power_of_two(0, u8::MAX), 0);
        assert_eq!(subband_coordinate(u32::MAX, 32, true), 1);
        assert_eq!(subband_coordinate(u32::MAX, 33, true), 0);
    }

    #[test]
    fn precinct_reference_steps_may_exceed_u32() {
        for levels in [20, 31] {
            let component_info = ComponentInfo {
                size_info: ComponentSizeInfo {
                    precision: 8,
                    signed: false,
                    horizontal_resolution: 1,
                    vertical_resolution: 1,
                },
                coding_style: CodingStyleComponent {
                    flags: CodingStyleFlags::default(),
                    parameters: CodingStyleParameters {
                        num_decomposition_levels: levels,
                        num_resolution_levels: levels + 1,
                        code_block_width: 6,
                        code_block_height: 6,
                        code_block_style: CodeBlockStyle::default(),
                        transformation: WaveletTransform::Reversible53,
                        precinct_exponents: vec![(15, 15); usize::from(levels) + 1],
                    },
                },
                quantization_info: QuantizationInfo {
                    quantization_style: QuantizationStyle::NoQuantization,
                    guard_bits: 2,
                    step_sizes: vec![],
                },
                roi_shift: 0,
            };
            let tile = Tile {
                #[cfg(feature = "std")]
                packet_directory: None,
                idx: 0,
                tile_parts: vec![],
                rect: IntRect::from_ltrb(0, 0, u32::MAX, u32::MAX),
                component_infos: vec![component_info],
                progression_order: ProgressionOrder::ResolutionPositionComponentLayer,
                progression_changes: vec![],
                mct: false,
                num_layers: 1,
                stream_truncated: false,
                truncated_last_part: false,
            };
            let component = ComponentTile::new(&tile, &tile.component_infos[0]);
            let precincts = ResolutionTile::new(component, 0)
                .precincts()
                .expect("one precinct spans the lowest resolution")
                .collect::<Vec<_>>();
            assert_eq!(precincts.len(), 1);
            assert_eq!((precincts[0].r_x, precincts[0].r_y), (0, 0));
        }
    }

    #[test]
    fn first_subsampled_precinct_uses_the_next_reference_grid_position_when_aligned() {
        let component_info = ComponentInfo {
            size_info: ComponentSizeInfo {
                precision: 8,
                signed: false,
                horizontal_resolution: 4,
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
                    transformation: WaveletTransform::Reversible53,
                    precinct_exponents: vec![(0, 0), (1, 1)],
                },
            },
            quantization_info: QuantizationInfo {
                quantization_style: QuantizationStyle::NoQuantization,
                guard_bits: 2,
                step_sizes: vec![],
            },
            roi_shift: 0,
        };
        let tile = Tile {
            #[cfg(feature = "std")]
            packet_directory: None,
            idx: 0,
            tile_parts: vec![],
            rect: IntRect::from_ltrb(4, 0, 12, 12),
            component_infos: vec![component_info],
            progression_order: ProgressionOrder::ResolutionPositionComponentLayer,
            progression_changes: vec![],
            mct: false,
            num_layers: 1,
            stream_truncated: false,
            truncated_last_part: false,
        };
        let component = ComponentTile::new(&tile, &tile.component_infos[0]);
        let precincts = ResolutionTile::new(component, 0)
            .precincts()
            .expect("valid precinct geometry")
            .collect::<Vec<_>>();

        assert_eq!(precincts[0].r_x, 8);
        assert_eq!(precincts[0].r_y, 0);
    }

    /// Precincts found by index are the ones the grid lists in order, and the
    /// positions step by whole strides after the first.
    #[test]
    fn indexed_precincts_match_the_listed_order() {
        for (sampling, exponents, rect) in [
            ((1, 1), (3, 4), IntRect::from_ltrb(0, 0, 203, 157)),
            ((2, 1), (2, 3), IntRect::from_ltrb(37, 21, 290, 199)),
            ((3, 2), (4, 2), IntRect::from_ltrb(5, 9, 77, 301)),
        ] {
            let component_info = ComponentInfo {
                size_info: ComponentSizeInfo {
                    precision: 8,
                    signed: false,
                    horizontal_resolution: sampling.0,
                    vertical_resolution: sampling.1,
                },
                coding_style: CodingStyleComponent {
                    flags: CodingStyleFlags::default(),
                    parameters: CodingStyleParameters {
                        num_decomposition_levels: 3,
                        num_resolution_levels: 4,
                        code_block_width: 2,
                        code_block_height: 2,
                        code_block_style: CodeBlockStyle::default(),
                        transformation: WaveletTransform::Reversible53,
                        precinct_exponents: vec![
                            exponents,
                            (exponents.0 + 1, exponents.1 + 1),
                            (exponents.0 + 1, exponents.1 + 2),
                            (exponents.0 + 2, exponents.1 + 1),
                        ],
                    },
                },
                quantization_info: QuantizationInfo {
                    quantization_style: QuantizationStyle::NoQuantization,
                    guard_bits: 2,
                    step_sizes: vec![],
                },
                roi_shift: 0,
            };
            let tile = Tile {
                #[cfg(feature = "std")]
                packet_directory: None,
                idx: 0,
                tile_parts: vec![],
                rect,
                component_infos: vec![component_info],
                progression_order: ProgressionOrder::ResolutionPositionComponentLayer,
                progression_changes: vec![],
                mct: false,
                num_layers: 1,
                stream_truncated: false,
                truncated_last_part: false,
            };
            let component = ComponentTile::new(&tile, &tile.component_infos[0]);
            for resolution in 0..4 {
                let resolution_tile = ResolutionTile::new(component, resolution);
                let grid = resolution_tile
                    .precinct_grid()
                    .expect("valid precinct grid");
                let listed: Vec<_> = grid.iter().collect();
                assert_eq!(listed.len() as u64, resolution_tile.num_precincts());
                assert!(listed.len() > 1);
                for (index, precinct) in listed.iter().enumerate() {
                    let found = grid.at(index as u64).expect("indexed precinct");
                    assert_eq!(
                        (found.r_x, found.r_y, found.rect, found.idx),
                        (precinct.r_x, precinct.r_y, precinct.rect, precinct.idx)
                    );
                    assert_eq!(grid.rect_at(index), Some(precinct.rect));
                }
                assert!(grid.at(listed.len() as u64).is_none());
                assert!(grid.rect_at(listed.len()).is_none());
                assert_eq!(grid.rect_count(), listed.len());
            }
        }
    }

    /// Test case for the example in B.4.
    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "the complete JPEG 2000 B.4 fixture stays together so its geometry remains reviewable"
    )]
    fn test_jpeg2000_standard_example_b4() {
        let component_size_info_0 = ComponentSizeInfo {
            precision: 8,
            signed: false,
            horizontal_resolution: 1,
            vertical_resolution: 1,
        };

        let dummy_component_coding_style = || CodingStyleComponent {
            flags: CodingStyleFlags::default(),
            parameters: CodingStyleParameters {
                num_decomposition_levels: 0,
                num_resolution_levels: 0,
                code_block_width: 0,
                code_block_height: 0,
                code_block_style: CodeBlockStyle::default(),
                transformation: WaveletTransform::Irreversible97,
                precinct_exponents: vec![],
            },
        };

        let dummy_quantization_info = || QuantizationInfo {
            quantization_style: QuantizationStyle::NoQuantization,
            guard_bits: 0,
            step_sizes: vec![],
        };

        let component_info_0 = ComponentInfo {
            size_info: component_size_info_0,
            coding_style: dummy_component_coding_style(),
            quantization_info: dummy_quantization_info(),
            roi_shift: 0,
        };

        let component_size_info_1 = ComponentSizeInfo {
            precision: 8,
            signed: false,
            horizontal_resolution: 2,
            vertical_resolution: 2,
        };

        let component_info_1 = ComponentInfo {
            size_info: component_size_info_1,
            coding_style: dummy_component_coding_style(),
            quantization_info: dummy_quantization_info(),
            roi_shift: 0,
        };

        let size_data = SizeData {
            decoder_capabilities: 0,
            reference_grid_width: 1432,
            reference_grid_height: 954,
            image_area_x_offset: 152,
            image_area_y_offset: 234,
            tile_width: 396,
            tile_height: 297,
            tile_x_offset: 0,
            tile_y_offset: 0,
            component_sizes: vec![component_size_info_0, component_size_info_1],
            x_shrink_factor: 1,
            y_shrink_factor: 1,
            x_resolution_shrink_factor: 1,
            y_resolution_shrink_factor: 1,
        };

        assert_eq!(size_data.image_width(), 1280);
        assert_eq!(size_data.image_height(), 720);

        assert_eq!(size_data.num_x_tiles(), 4);
        assert_eq!(size_data.num_y_tiles(), 4);
        assert_eq!(size_data.num_tiles(), 16);

        let header = Header {
            size_data,
            // Just dummy values.
            global_coding_style: CodingStyleDefault {
                progression_order: ProgressionOrder::LayerResolutionComponentPosition,
                num_layers: 0,
                mct: false,
                component_parameters: CodingStyleComponent {
                    flags: CodingStyleFlags::default(),
                    parameters: CodingStyleParameters {
                        num_decomposition_levels: 0,
                        num_resolution_levels: 0,
                        code_block_width: 0,
                        code_block_height: 0,
                        code_block_style: CodeBlockStyle::default(),
                        transformation: WaveletTransform::Irreversible97,
                        precinct_exponents: vec![],
                    },
                },
            },
            component_infos: vec![],
            progression_changes: vec![],
            plm_packet_lengths: vec![],
            ppm_packets: vec![],
            skipped_resolution_levels: 0,
            planning_tiles: None,
            declares_part15: false,
            strict: false,
            partial: false,
        };

        let tile_0_0 = Tile::new(0, &header);
        let coords_0_0 = ComponentTile::new(&tile_0_0, &component_info_0).rect;
        assert_eq!(coords_0_0.x0, 152);
        assert_eq!(coords_0_0.y0, 234);
        assert_eq!(coords_0_0.x1, 396);
        assert_eq!(coords_0_0.y1, 297);
        assert_eq!(coords_0_0.width(), 244);
        assert_eq!(coords_0_0.height(), 63);

        let tile_1_0 = Tile::new(1, &header);
        let coords_1_0 = ComponentTile::new(&tile_1_0, &component_info_0).rect;
        assert_eq!(coords_1_0.x0, 396);
        assert_eq!(coords_1_0.y0, 234);
        assert_eq!(coords_1_0.x1, 792);
        assert_eq!(coords_1_0.y1, 297);
        assert_eq!(coords_1_0.width(), 396);
        assert_eq!(coords_1_0.height(), 63);

        let tile_0_1 = Tile::new(4, &header);
        let coords_0_1 = ComponentTile::new(&tile_0_1, &component_info_0).rect;
        assert_eq!(coords_0_1.x0, 152);
        assert_eq!(coords_0_1.y0, 297);
        assert_eq!(coords_0_1.x1, 396);
        assert_eq!(coords_0_1.y1, 594);
        assert_eq!(coords_0_1.width(), 244);
        assert_eq!(coords_0_1.height(), 297);

        let tile_1_1 = Tile::new(5, &header);
        let coords_1_1 = ComponentTile::new(&tile_1_1, &component_info_0).rect;
        assert_eq!(coords_1_1.x0, 396);
        assert_eq!(coords_1_1.y0, 297);
        assert_eq!(coords_1_1.x1, 792);
        assert_eq!(coords_1_1.y1, 594);
        assert_eq!(coords_1_1.width(), 396);
        assert_eq!(coords_1_1.height(), 297);

        let tile_3_3 = Tile::new(15, &header);
        let coords_3_3 = ComponentTile::new(&tile_3_3, &component_info_0).rect;
        assert_eq!(coords_3_3.x0, 1188);
        assert_eq!(coords_3_3.y0, 891);
        assert_eq!(coords_3_3.x1, 1432);
        assert_eq!(coords_3_3.y1, 954);
        assert_eq!(coords_3_3.width(), 244);
        assert_eq!(coords_3_3.height(), 63);

        let tile_0_0_comp1 = ComponentTile::new(&tile_0_0, &component_info_1).rect;
        assert_eq!(tile_0_0_comp1.x0, 76);
        assert_eq!(tile_0_0_comp1.y0, 117);
        assert_eq!(tile_0_0_comp1.x1, 198);
        assert_eq!(tile_0_0_comp1.y1, 149);
        assert_eq!(tile_0_0_comp1.width(), 122);
        assert_eq!(tile_0_0_comp1.height(), 32);

        let tile_1_0_comp1 = ComponentTile::new(&tile_1_0, &component_info_1).rect;
        assert_eq!(tile_1_0_comp1.x0, 198);
        assert_eq!(tile_1_0_comp1.y0, 117);
        assert_eq!(tile_1_0_comp1.x1, 396);
        assert_eq!(tile_1_0_comp1.y1, 149);
        assert_eq!(tile_1_0_comp1.width(), 198);
        assert_eq!(tile_1_0_comp1.height(), 32);

        let tile_0_1_comp1 = ComponentTile::new(&tile_0_1, &component_info_1).rect;
        assert_eq!(tile_0_1_comp1.x0, 76);
        assert_eq!(tile_0_1_comp1.y0, 149);
        assert_eq!(tile_0_1_comp1.x1, 198);
        assert_eq!(tile_0_1_comp1.y1, 297);
        assert_eq!(tile_0_1_comp1.width(), 122);
        assert_eq!(tile_0_1_comp1.height(), 148);

        let tile_1_1_comp1 = ComponentTile::new(&tile_1_1, &component_info_1).rect;
        assert_eq!(tile_1_1_comp1.x0, 198);
        assert_eq!(tile_1_1_comp1.y0, 149);
        assert_eq!(tile_1_1_comp1.x1, 396);
        assert_eq!(tile_1_1_comp1.y1, 297);
        assert_eq!(tile_1_1_comp1.width(), 198);
        assert_eq!(tile_1_1_comp1.height(), 148);

        let tile_2_1 = Tile::new(6, &header);
        let tile_2_1_comp1 = ComponentTile::new(&tile_2_1, &component_info_1).rect;
        assert_eq!(tile_2_1_comp1.x0, 396);
        assert_eq!(tile_2_1_comp1.y0, 149);
        assert_eq!(tile_2_1_comp1.x1, 594);
        assert_eq!(tile_2_1_comp1.y1, 297);
        assert_eq!(tile_2_1_comp1.width(), 198);
        assert_eq!(tile_2_1_comp1.height(), 148);

        assert_eq!(tile_1_1_comp1.width(), tile_2_1_comp1.width());
        assert_eq!(tile_1_1_comp1.height(), tile_2_1_comp1.height());
    }
}
