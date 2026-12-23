// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec;
use alloc::vec::Vec;

use super::{MainHeader, TileMetadataBudget, TileToDecode};
use crate::headers::segments::CodingStyle;
use crate::j2c::codestream::{
    CodeBlockStyle, CodingDefaults, ComponentCoding, ComponentParameters, ComponentQuantization,
    ImageAndTileGrid, ProgressionOrder, QuantizationStyle, SizComponent, StepSize, Transformation,
    WaveletAndBlockParameters,
};
use crate::measures::{Dimensions, GridDivisor, Position, SizeExponents};

pub(super) fn header() -> MainHeader<'static> {
    let size_info = SizComponent::of(8, false, (1, 1));
    let parameters = || WaveletAndBlockParameters {
        decomposition_levels: 0,
        code_block_exponents: SizeExponents {
            width: 6,
            height: 6,
        },
        code_block_style: CodeBlockStyle::default(),
        transformation: Transformation::Reversible53,
        precinct_exponents: vec![(15, 15)],
    };
    let component = ComponentParameters {
        siz: size_info,
        coding: ComponentCoding {
            style: CodingStyle::default(),
            parameters: parameters(),
        },
        quantization: ComponentQuantization {
            style: QuantizationStyle::None,
            guard_bits: 2,
            step_sizes: vec![StepSize {
                mantissa: 0,
                exponent: 8,
            }],
        },
        roi_shift: 0,
    };

    MainHeader {
        grid: ImageAndTileGrid {
            capabilities: 0,
            reference_grid: Dimensions {
                width: 1,
                height: 1,
            },
            image_offset: Position { x: 0, y: 0 },
            tile_size: Dimensions {
                width: 1,
                height: 1,
            },
            first_tile_offset: Position { x: 0, y: 0 },
            components: vec![size_info],
            shared_separation: GridDivisor {
                columns: 1,
                rows: 1,
            },
            resolution_divisor: GridDivisor {
                columns: 1,
                rows: 1,
            },
        },
        coding_defaults: CodingDefaults {
            progression_order: ProgressionOrder::Lrcp,
            layer_count: 1,
            multiple_component_transformation: false,
            component_coding: ComponentCoding {
                style: CodingStyle::default(),
                parameters: parameters(),
            },
        },
        components: vec![component],
        progression_changes: Vec::new(),
        packet_lengths: Vec::new(),
        ppm_headers: Vec::new(),
        omitted_resolutions: 0,
        parsed_tiles: None,
        high_throughput: false,
        damage_is_error: true,
        truncation_allowed: false,
    }
}

pub(super) fn inherited_tile_state<'a>(
    main_header: &'a MainHeader<'a>,
) -> (Vec<TileToDecode<'a>>, TileMetadataBudget, usize) {
    let mut budget = TileMetadataBudget::for_image(main_header, 0).expect("tile budget");
    let mut tiles = Vec::new();
    budget
        .try_reserve_retained(&mut tiles, 1)
        .expect("outer tile owner");
    tiles.push(TileToDecode::new(0, main_header).expect("first tile"));
    super::super::metadata::inherit_tile_metadata(&mut tiles[0], main_header, &mut budget)
        .expect("inherited tile metadata");
    let retained_before = budget.retained_bytes();
    (tiles, budget, retained_before)
}

pub(super) fn tile_part_bytes(
    tile_index: u16,
    tile_part_length: u32,
    include_sod: bool,
) -> Vec<u8> {
    let mut bytes = vec![0xff, 0x90, 0x00, 0x0a];
    bytes.extend_from_slice(&tile_index.to_be_bytes());
    bytes.extend_from_slice(&tile_part_length.to_be_bytes());
    bytes.extend_from_slice(&[0x00, 0x01]);
    if include_sod {
        bytes.extend_from_slice(&[0xff, 0x93]);
    }
    bytes
}

mod reduction;
mod sot;
mod transaction;
