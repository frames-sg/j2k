use alloc::vec::Vec;

use super::build::SubBandKind;
use super::codestream::{
    markers, ComponentParameters, MainHeader, ProgressionChange, ProgressionOrder,
};
use crate::error::{DecodeError, DecodingError, MarkerError, Result, TileError, ValidationError};
use crate::headers::segments::Sot;
use crate::measures::SizeExponents;
use crate::reader::BitCursor;
use crate::tiles::{
    self, CellSize, CodeBlockGrid, Component, GeometryError, Orientation, Rect, Resolution,
};

mod cursor;
mod metadata;
mod parsed;
mod tile_part;

pub(crate) use cursor::TilePartCursor;
use metadata::{inherit_tile_metadata, TileMetadataBudget};
pub(crate) use parsed::ParsedTiles;
use tile_part::parse_tile_part;

pub(crate) fn max_reduction_levels_with_control(
    data: &[u8],
    main_header: &MainHeader<'_>,
    retained_baseline_bytes: usize,
    control: &crate::DecodeOperationControl,
) -> Result<u8> {
    control.check()?;
    let mut reader = BitCursor::with_stop_flag(data, control.cancellation());
    let tiles = parse_incomplete(&mut reader, main_header, retained_baseline_bytes)?;
    control.check()?;
    // Tile components already inherit defaults and apply COD/COC overrides.
    // A superseded main-header default must not shorten the effective ladder.
    tiles
        .iter()
        .flat_map(|tile| &tile.components)
        .map(ComponentParameters::decomposition_levels)
        .min()
        .map(|maximum| maximum.min(31))
        .ok_or_else(|| ValidationError::InvalidComponentMetadata.into())
}

/// Float bitmaps do not have the borrowed component API's precision limit.
pub(crate) fn validate_region_bitmap_layout(
    data: &[u8],
    main_header: &MainHeader<'_>,
    retained_baseline_bytes: usize,
    control: &crate::DecodeOperationControl,
) -> Result<()> {
    control.check()?;
    if main_header
        .components
        .iter()
        .all(|component| component.siz.depth.bits <= super::MAX_F32_PLANE_PRECISION)
    {
        return Ok(());
    }
    // Effective tile coding styles must parse within the allowance; every
    // exact-integer sampling layout then has a bounded region store.
    let mut reader = BitCursor::with_stop_flag(data, control.cancellation());
    parse(&mut reader, main_header, retained_baseline_bytes)?;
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

#[derive(Debug)]
pub(crate) struct TileToDecode<'a> {
    /// `Isot`, which counts the tiles row by row.
    pub(crate) index: u32,
    pub(crate) tile_parts: Vec<TilePartPackets<'a>>,
    pub(super) sequence: TilePartSequence,
    /// Main-header parameters with this tile's overrides applied.
    pub(crate) components: Vec<ComponentParameters>,
    /// What the tile covers on the reference grid.
    pub(crate) area: Rect,
    pub(crate) progression_order: ProgressionOrder,
    pub(crate) progression_changes: Vec<ProgressionChange>,
    pub(crate) layer_count: u8,
    pub(crate) multiple_component_transformation: bool,
    /// This tile's last tile part is the one the partial codestream ends
    /// inside: a packet that fails to parse there marks the end of the data.
    pub(crate) last_part_truncated: bool,
    #[cfg(feature = "std")]
    pub(crate) packet_index: Option<alloc::sync::Arc<super::segment::directory::PacketDirectory>>,
}

#[derive(Debug, Default)]
pub(super) struct TilePartSequence {
    declared_count: u8,
    broken: bool,
}

impl TilePartSequence {
    fn accept(&mut self, expected: usize, sot: Sot) -> bool {
        if self.declared_count == 0 {
            self.declared_count = sot.part_count;
        }
        // WHY: Packet ordinals are implicit, so the walk cannot resume after a gap.
        self.broken |= usize::from(sot.part) != expected
            || sot.part == u8::MAX
            || (self.declared_count != 0 && sot.part >= self.declared_count)
            || (sot.part_count != 0 && sot.part_count != self.declared_count);
        !self.broken
    }
}

#[derive(Debug)]
pub(crate) struct InlineHeaderPackets<'a> {
    pub(crate) packets: BitCursor<'a>,
    plt_lengths: PltPacketLengths,
}

#[derive(Debug)]
pub(crate) struct PackedHeaderPackets<'a> {
    pub(crate) headers: Vec<BitCursor<'a>>,
    pub(crate) bodies: BitCursor<'a>,
    plt_lengths: PltPacketLengths,
}

#[derive(Debug)]
pub(crate) enum TilePartPackets<'a> {
    InlineHeaders(InlineHeaderPackets<'a>),
    PackedHeaders(PackedHeaderPackets<'a>),
}

#[derive(Debug, Default)]
struct PltPacketLengths {
    /// Whether there was a PLT at all, even an empty one.
    plt_present: bool,
    lengths: Vec<u32>,
}

j2k_types::assert_move_only!(
    TileToDecode<'static>,
    InlineHeaderPackets<'static>,
    PackedHeaderPackets<'static>,
    TilePartPackets<'static>,
    PltPacketLengths,
);

impl PltPacketLengths {
    fn new(plt_present: bool, lengths: Vec<u32>) -> Self {
        Self {
            plt_present,
            lengths,
        }
    }
}

impl TilePartPackets<'_> {
    #[cfg(feature = "std")]
    pub(crate) fn unindexed_inline_bounds(&self) -> Option<(usize, usize)> {
        match self {
            Self::InlineHeaders(part) if !part.plt_lengths.plt_present => Some((
                part.packets.byte_position(),
                part.packets
                    .byte_position()
                    .checked_add(part.packets.remaining_bytes()?.len())?,
            )),
            Self::InlineHeaders(_) | Self::PackedHeaders(_) => None,
        }
    }

    pub(crate) fn skippable_packet_count(&self) -> Option<usize> {
        match self {
            Self::InlineHeaders(part) if part.plt_lengths.plt_present => {
                Some(part.plt_lengths.lengths.len())
            }
            Self::InlineHeaders(_) | Self::PackedHeaders(_) => None,
        }
    }

    /// Counts the whole tile-part when headers are in-band. Every packet
    /// header takes at least one byte.
    pub(crate) fn packet_header_bytes(&self) -> usize {
        let len =
            |reader: &crate::reader::BitCursor<'_>| reader.remaining_bytes().map_or(0, <[u8]>::len);
        match self {
            Self::InlineHeaders(part) => len(&part.packets),
            Self::PackedHeaders(part) => part.headers.iter().map(len).sum(),
        }
    }

    pub(crate) fn packet_bytes(&self) -> usize {
        let bodies = match self {
            Self::InlineHeaders(_) => 0,
            Self::PackedHeaders(part) => part.bodies.remaining_bytes().map_or(0, <[u8]>::len),
        };
        self.packet_header_bytes().saturating_add(bodies)
    }
}

impl TileToDecode<'_> {
    fn part_numbers_valid(&self) -> bool {
        let declared = usize::from(self.sequence.declared_count);
        !self.sequence.broken && (declared == 0 || declared == self.tile_parts.len())
    }

    /// Without packets, all coefficients are zero. Coalescing empty blocks avoids
    /// allocating millions of records from a header alone.
    fn merge_blocks_without_packets(&mut self) {
        let has_packets = self.tile_parts.iter().any(|part| {
            part.packet_bytes() != 0 || part.skippable_packet_count().unwrap_or(0) != 0
        });
        if has_packets {
            return;
        }
        self.layer_count = 1;
        self.progression_changes.clear();
        for component in &mut self.components {
            let parameters = &mut component.coding.parameters;
            parameters.precinct_exponents.fill((15, 15));
            parameters.code_block_exponents = SizeExponents {
                width: 6,
                height: 6,
            };
        }
    }

    /// A packet without data still has a header, in PPM or PPT if not in the
    /// tile-part (T.800 B.10.3).
    pub(crate) fn has_packet_headers(&self) -> bool {
        self.tile_parts
            .iter()
            .any(|part| part.packet_header_bytes() != 0)
    }

    /// Whether the tile has samples but no packets.
    fn lacks_every_packet(&self) -> Result<bool> {
        if self.has_packet_headers() {
            return Ok(false);
        }
        for component in self.component_tiles() {
            let area = component?.area;
            if area.width() != 0 && area.height() != 0 {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn new(idx: u32, main_header: &MainHeader<'_>) -> Option<Self> {
        let size = &main_header.grid;
        let columns = size.tiles_across();
        let rect = size.tile_area(idx.checked_rem(columns)?, idx / columns)?;

        Some(TileToDecode {
            #[cfg(feature = "std")]
            packet_index: None,
            index: idx,
            tile_parts: Vec::new(),
            sequence: TilePartSequence::default(),
            area: rect,
            components: Vec::new(),
            progression_order: main_header.coding_defaults.progression_order,
            progression_changes: Vec::new(),
            multiple_component_transformation: main_header
                .coding_defaults
                .multiple_component_transformation,
            layer_count: main_header.coding_defaults.layer_count,
            last_part_truncated: false,
        })
    }

    pub(crate) fn check_cancelled(&self) -> Result<()> {
        if let Some(part) = self.tile_parts.first() {
            match part {
                TilePartPackets::InlineHeaders(part) => part.packets.check_stop_flag()?,
                TilePartPackets::PackedHeaders(part) => part.bodies.check_stop_flag()?,
            }
        }
        Ok(())
    }

    pub(crate) fn component_tiles(&self) -> impl Iterator<Item = Result<TileComponentView<'_>>> {
        self.components
            .iter()
            .map(|i| TileComponentView::new(self, i))
    }
}

/// A borrowed tile graph is already included in the caller's live baseline.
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
    reader: &mut BitCursor<'a>,
    main_header: &'s MainHeader<'a>,
    live: usize,
) -> Result<PlanTiles<'s, 'a>> {
    reader.check_stop_flag()?;
    match &main_header.parsed_tiles {
        Some(tiles) => Ok(PlanTiles::Borrowed(tiles, live)),
        None => parse(reader, main_header, live).map(PlanTiles::Parsed),
    }
}

pub(crate) fn parse<'a>(
    reader: &mut BitCursor<'a>,
    main_header: &MainHeader<'a>,
    retained_image_bytes: usize,
) -> Result<ParsedTiles<'a>> {
    let tiles = parse_incomplete(reader, main_header, retained_image_bytes)?;
    if tiles.ppm_misaligned() {
        return Err(if main_header.truncation_allowed {
            DecodingError::IncompleteCodestream.into()
        } else {
            TileError::Invalid.into()
        });
    }
    if main_header.damage_is_error && !main_header.truncation_allowed {
        for tile in tiles.iter() {
            reader.check_stop_flag()?;
            if !tile.part_numbers_valid() {
                return Err(TileError::Invalid.into());
            }
            if tile.lacks_every_packet()? {
                return Err(DecodingError::PacketParseFailure("a tile has no packets").into());
            }
        }
    }
    Ok(tiles)
}

/// Retain the consecutive prefix of each tile for inspection and partial decoding.
pub(crate) fn parse_incomplete<'a>(
    reader: &mut BitCursor<'a>,
    main_header: &MainHeader<'a>,
    retained_image_bytes: usize,
) -> Result<ParsedTiles<'a>> {
    #[cfg(test)]
    TILE_PARSE_CALLS.set(TILE_PARSE_CALLS.get().saturating_add(1));

    reader.check_stop_flag()?;
    let mut metadata_budget = TileMetadataBudget::for_image(main_header, retained_image_bytes)?;
    let num_tiles = usize::try_from(main_header.grid.tile_count())
        .map_err(|_| ValidationError::ImageTooLarge)?;

    let mut tiles = Vec::new();
    metadata_budget.try_reserve_retained(&mut tiles, num_tiles)?;
    for idx in 0..main_header.grid.tile_count() {
        reader.check_stop_flag()?;
        tiles.push(TileToDecode::new(idx, main_header).ok_or(TileError::InvalidIndex)?);
        let tile = tiles.last_mut().ok_or(ValidationError::ImageTooLarge)?;
        inherit_tile_metadata(tile, main_header, &mut metadata_budget)?;
    }

    let mut ppm_packet_idx = 0;
    let mut end = loop {
        let end = parse_tile_part(
            reader,
            main_header,
            &mut tiles,
            &mut ppm_packet_idx,
            &mut metadata_budget,
        )?;
        if end != TilePartEnd::Complete || reader.peek_marker() != Some(markers::SOT) {
            break end;
        }
    };
    // WHY: A partial stream may stop between tile-parts or inside the next marker.
    if main_header.truncation_allowed
        && end == TilePartEnd::Complete
        && reader.remaining_bytes().is_none_or(|tail| tail.len() < 2)
    {
        end = TilePartEnd::Truncated;
    }

    if end == TilePartEnd::Complete {
        if main_header.damage_is_error && reader.take_marker()? != markers::EOC {
            return Err(MarkerError::Expected("EOC").into());
        }
        if !main_header.ppm_headers.is_empty()
            && (ppm_packet_idx != main_header.ppm_headers.len()
                || tiles.iter().any(|tile| !tile.part_numbers_valid()))
        {
            end = TilePartEnd::MisalignedPpm;
        }
    }

    for tile in &mut tiles {
        reader.check_stop_flag()?;
        tile.merge_blocks_without_packets();
    }

    reader.check_stop_flag()?;
    metadata_budget.validate_owner_graph(&tiles)?;
    Ok(ParsedTiles::new(
        tiles,
        metadata_budget.retained_bytes(),
        metadata_budget.retained_owner_bytes(),
        end,
    ))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TilePartEnd {
    Complete,
    Truncated,
    MisalignedPpm,
}

#[derive(Debug, Copy, Clone)]
pub(crate) struct TileComponentView<'a> {
    pub(crate) parameters: &'a ComponentParameters,
    pub(crate) geometry: Component,
    /// The tile on the reference grid.
    tile: Rect,
    /// The samples of the component that lie in the tile.
    pub(crate) area: Rect,
}

impl<'a> TileComponentView<'a> {
    pub(crate) fn new(tile: &TileToDecode<'_>, component: &'a ComponentParameters) -> Result<Self> {
        let parameters = &component.coding.parameters;
        let geometry = Component::new(&tiles::ComponentParameters {
            xrsiz: component.siz.separation_x.get(),
            yrsiz: component.siz.separation_y.get(),
            levels: parameters.decomposition_levels,
            xcb: parameters.code_block_exponents.width,
            ycb: parameters.code_block_exponents.height,
            precincts: &parameters.precinct_exponents,
        })?;
        let tile = tile.area;
        Ok(Self {
            parameters: component,
            geometry,
            tile,
            area: geometry.area(tile),
        })
    }

    pub(crate) fn resolution_tiles(&self) -> impl Iterator<Item = ResolutionLevelView> + use<> {
        let (geometry, tile) = (self.geometry, self.tile);
        (0..geometry.resolutions())
            .filter_map(move |level| ResolutionLevelView::find(&geometry, tile, level))
    }
}

#[derive(Debug, Copy, Clone)]
pub(crate) struct ResolutionLevelView {
    /// 0 is the lowest resolution.
    pub(crate) number: u8,
    pub(crate) area: Rect,
    geometry: Resolution,
}

impl ResolutionLevelView {
    pub(crate) fn new(component: &TileComponentView<'_>, resolution: u8) -> Result<Self> {
        Self::find(&component.geometry, component.tile, resolution)
            .ok_or_else(|| DecodingError::InvalidPrecinct.into())
    }

    fn find(component: &Component, tile: Rect, resolution: u8) -> Option<Self> {
        let geometry = component.resolution(tile, resolution)?;
        Some(Self {
            number: resolution,
            area: geometry.area(),
            geometry,
        })
    }

    /// LL exists only at the lowest level, and the other sub-bands only above
    /// it.
    pub(crate) fn sub_band_area(&self, sub_band_kind: SubBandKind) -> Rect {
        let sub_band = self.geometry.sub_band(match sub_band_kind {
            SubBandKind::LL => Orientation::Ll,
            SubBandKind::HL => Orientation::Hl,
            SubBandKind::LH => Orientation::Lh,
            SubBandKind::HH => Orientation::Hh,
        });
        debug_assert!(sub_band.is_some(), "the level has no such sub-band");
        sub_band.unwrap_or_default()
    }

    pub(crate) fn precinct_count(&self) -> u64 {
        self.geometry.precinct_count()
    }

    pub(crate) fn code_block_size(&self) -> CellSize {
        self.geometry.code_block_size()
    }

    pub(crate) fn code_blocks(&self, sub_band_rect: Rect, index: usize) -> Result<CodeBlockGrid> {
        let precinct = u64::try_from(index)
            .ok()
            .and_then(|index| self.geometry.precinct(index))
            .ok_or(DecodingError::InvalidPrecinct)?;
        Ok(CodeBlockGrid::new(
            sub_band_rect,
            precinct,
            self.code_block_size(),
        )?)
    }

    pub(crate) fn all_code_blocks(&self, sub_band_rect: Rect) -> Result<CodeBlockGrid> {
        Ok(CodeBlockGrid::new(
            sub_band_rect,
            sub_band_rect,
            self.code_block_size(),
        )?)
    }
}

pub(crate) fn code_block_area(grid: &CodeBlockGrid) -> Option<Rect> {
    let first = grid.code_block(0, 0)?;
    let last = grid.code_block(grid.columns() - 1, grid.rows() - 1)?;
    Some(Rect::spanning(
        first.x.start()..last.x.end(),
        first.y.start()..last.y.end(),
    ))
}

impl From<GeometryError> for DecodeError {
    fn from(_: GeometryError) -> Self {
        DecodingError::InvalidPrecinct.into()
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::headers::segments::CodingStyle;
    use crate::j2c::codestream::{
        markers, read_header, CodeBlockStyle, ComponentCoding, ComponentQuantization,
        QuantizationStyle, SizComponent, Transformation, WaveletAndBlockParameters,
    };

    fn component_rect(tile: &TileToDecode<'_>, component: &ComponentParameters) -> Rect {
        TileComponentView::new(tile, component)
            .expect("valid component")
            .area
    }

    #[test]
    fn precincts_cover_each_sub_band_once() {
        for (sampling, exponents, rect) in [
            ((1, 1), (3, 4), Rect::spanning(0..203, 0..157)),
            ((2, 1), (2, 3), Rect::spanning(37..290, 21..199)),
            ((3, 2), (4, 2), Rect::spanning(5..77, 9..301)),
        ] {
            let component_parameters = ComponentParameters {
                siz: SizComponent::of(8, false, (sampling.0, sampling.1)),
                coding: ComponentCoding {
                    style: CodingStyle::default(),
                    parameters: WaveletAndBlockParameters {
                        decomposition_levels: 3,
                        code_block_exponents: SizeExponents {
                            width: 2,
                            height: 2,
                        },
                        code_block_style: CodeBlockStyle::default(),
                        transformation: Transformation::Reversible53,
                        precinct_exponents: vec![
                            exponents,
                            (exponents.0 + 1, exponents.1 + 1),
                            (exponents.0 + 1, exponents.1 + 2),
                            (exponents.0 + 2, exponents.1 + 1),
                        ],
                    },
                },
                quantization: ComponentQuantization {
                    style: QuantizationStyle::None,
                    guard_bits: 2,
                    step_sizes: vec![],
                },
                roi_shift: 0,
            };
            let tile = TileToDecode {
                #[cfg(feature = "std")]
                packet_index: None,
                index: 0,
                tile_parts: vec![],
                area: rect,
                components: vec![component_parameters],
                progression_order: ProgressionOrder::Rpcl,
                progression_changes: vec![],
                multiple_component_transformation: false,
                layer_count: 1,
                sequence: TilePartSequence::default(),
                last_part_truncated: false,
            };
            let component =
                TileComponentView::new(&tile, &tile.components[0]).expect("valid component");
            let sub_bands = |resolution: u8| {
                if resolution == 0 {
                    &[SubBandKind::LL][..]
                } else {
                    &[SubBandKind::HL, SubBandKind::LH, SubBandKind::HH]
                }
            };
            for resolution in 0..4 {
                let resolution_tile =
                    ResolutionLevelView::new(&component, resolution).expect("resolution level");
                let count = usize::try_from(resolution_tile.precinct_count()).expect("small count");
                assert!(count > 1);
                for &sub_band in sub_bands(resolution) {
                    let rect = resolution_tile.sub_band_area(sub_band);
                    let mut covered = vec![0_u8; (rect.width() * rect.height()) as usize];
                    let mut blocks = 0;
                    for index in 0..count {
                        let grid = resolution_tile.code_blocks(rect, index).expect("precinct");
                        blocks += grid.count();
                        for (column, row) in (0..grid.rows())
                            .flat_map(|row| (0..grid.columns()).map(move |column| (column, row)))
                        {
                            let block = grid.code_block(column, row).unwrap();
                            for y in block.y.start()..block.y.end() {
                                for x in block.x.start()..block.x.end() {
                                    let at =
                                        (y - rect.y.start()) * rect.width() + (x - rect.x.start());
                                    covered[at as usize] += 1;
                                }
                            }
                        }
                    }
                    assert!(covered.iter().all(|&times| times == 1), "{sub_band:?}");
                    let all = resolution_tile.all_code_blocks(rect).expect("sub-band");
                    assert_eq!(blocks, all.count());
                }
                let rect = resolution_tile.sub_band_area(sub_bands(resolution)[0]);
                assert!(resolution_tile.code_blocks(rect, count).is_err());
            }
        }
    }

    /// The image, the tiles and the two components that T.800 works out in B.4.
    #[test]
    fn tiles_of_the_example_in_the_standard() {
        let mut bytes = vec![0xFF, markers::SIZ, 0, 44, 0, 0];
        for field in [1432_u32, 954, 152, 234, 396, 297, 0, 0] {
            bytes.extend(field.to_be_bytes());
        }
        // Two components of 8 bits, the second with every other sample.
        bytes.extend([0, 2, 7, 1, 1, 7, 2, 2]);
        bytes.extend([0xFF, markers::COD, 0, 12, 0, 0, 0, 1, 0, 0, 4, 4, 0, 1]);
        bytes.extend([0xFF, markers::QCD, 0, 4, 0x40, 0x40, 0xFF, markers::SOT]);
        let mut reader = BitCursor::new(&bytes);
        let main_header = read_header(&mut reader, &crate::DecodeSettings::default(), 0, None)
            .expect("the main header");

        let size = &main_header.grid;
        assert_eq!(
            (size.output_size().width, size.output_size().height),
            (1280, 720)
        );
        assert_eq!((size.tiles_across(), size.tiles_down()), (4, 4));
        assert_eq!(size.tile_count(), 16);

        for (component, columns, rows) in [
            (0, [152, 396, 792, 1188, 1432], [234, 297, 594, 891, 954]),
            (1, [76, 198, 396, 594, 716], [117, 149, 297, 446, 477]),
        ] {
            for index in 0..16 {
                let (column, row) = (index as usize % 4, index as usize / 4);
                let expected = Rect::spanning(
                    columns[column]..columns[column + 1],
                    rows[row]..rows[row + 1],
                );
                let tile = TileToDecode::new(index, &main_header).expect("tile");
                let rect = component_rect(&tile, &main_header.components[component]);
                assert_eq!(rect, expected, "tile {index}, component {component}");
            }
        }
    }
}
