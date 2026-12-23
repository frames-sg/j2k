// SPDX-License-Identifier: MIT OR Apache-2.0

//! Actual-capacity accounting for retained and temporary tile metadata.

use alloc::vec::Vec;
use core::mem::size_of;

use super::{PltPacketLengths, TilePartPackets, TileToDecode};
use crate::error::{Result, ValidationError};
#[cfg(test)]
use crate::j2c::codestream::allocation::retained_header_bytes;
use crate::j2c::codestream::{
    ComponentCoding, ComponentParameters, ComponentQuantization, MainHeader, ProgressionChange,
    StepSize, WaveletAndBlockParameters,
};
use crate::measures::SizeExponents;
use crate::{try_reserve_decode_elements, DEFAULT_MAX_DECODE_BYTES};

#[derive(Debug)]
pub(super) struct TileMetadataBudget {
    retained_image_bytes: usize,
    retained_bytes: usize,
    cap: usize,
    accounting_valid: bool,
}

impl TileMetadataBudget {
    pub(super) fn for_image(
        main_header: &MainHeader<'_>,
        retained_image_bytes: usize,
    ) -> Result<Self> {
        let planned_tile_bytes = minimum_inherited_tile_bytes(main_header)?;
        let planned_live_bytes =
            checked_add_metadata_bytes(retained_image_bytes, planned_tile_bytes)?;
        validate_metadata_byte_cap(planned_live_bytes, DEFAULT_MAX_DECODE_BYTES)?;
        Self::with_cap(retained_image_bytes, DEFAULT_MAX_DECODE_BYTES)
    }

    #[cfg(test)]
    pub(super) fn for_header(main_header: &MainHeader<'_>) -> Result<Self> {
        Self::for_image(main_header, retained_header_bytes(main_header)?)
    }

    fn with_cap(retained_image_bytes: usize, cap: usize) -> Result<Self> {
        validate_metadata_byte_cap(retained_image_bytes, cap)?;
        Ok(Self {
            retained_image_bytes,
            retained_bytes: retained_image_bytes,
            cap,
            accounting_valid: true,
        })
    }

    pub(super) fn remaining_bytes(&self) -> usize {
        self.cap.saturating_sub(self.retained_bytes)
    }

    pub(super) fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }

    pub(super) fn retained_owner_bytes(&self) -> usize {
        self.retained_bytes - self.retained_image_bytes
    }

    pub(super) fn transaction(&mut self) -> TileMetadataTransaction<'_> {
        TileMetadataTransaction {
            budget: self,
            temporary_bytes: 0,
        }
    }

    pub(super) fn try_reserve_retained<T>(
        &mut self,
        values: &mut Vec<T>,
        target_len: usize,
    ) -> Result<()> {
        self.try_reserve_accounted_with(values, target_len, try_reserve_decode_elements)
    }

    fn try_reserve_accounted_with<T>(
        &mut self,
        values: &mut Vec<T>,
        target_len: usize,
        reserve: impl FnOnce(&mut Vec<T>, usize) -> Result<()>,
    ) -> Result<()> {
        self.ensure_accounting_valid()?;
        if target_len <= values.capacity() {
            return Ok(());
        }

        let live_before = self.retained_bytes;
        let old_bytes = checked_vector_bytes::<T>(values.capacity())?;
        let planned_bytes = checked_vector_bytes::<T>(target_len)?;
        validate_transient_peak(live_before, planned_bytes, self.cap)?;

        let reserve_result = reserve(values, target_len);
        let actual_bytes = checked_vector_bytes::<T>(values.capacity())?;
        self.retained_bytes = checked_replacement_bytes(live_before, old_bytes, actual_bytes)?;

        reserve_result?;
        validate_transient_peak(live_before, actual_bytes, self.cap)
    }

    fn account_existing_capacity<T>(&mut self, capacity: usize) -> Result<usize> {
        self.ensure_accounting_valid()?;
        let bytes = checked_vector_bytes::<T>(capacity)?;
        let retained_bytes = checked_add_metadata_bytes(self.retained_bytes, bytes)?;
        validate_metadata_byte_cap(retained_bytes, self.cap)?;
        self.retained_bytes = retained_bytes;
        Ok(bytes)
    }

    fn ensure_accounting_valid(&self) -> Result<()> {
        if !self.accounting_valid {
            return Err(ValidationError::ImageTooLarge.into());
        }
        Ok(())
    }

    pub(super) fn validate_owner_graph(&self, tiles: &Vec<TileToDecode<'_>>) -> Result<()> {
        self.ensure_accounting_valid()?;
        let actual = checked_add_metadata_bytes(
            self.retained_image_bytes,
            tile_owner_allocation_bytes(tiles)?,
        )?;
        validate_metadata_byte_cap(actual, self.cap)?;
        if actual != self.retained_bytes {
            return Err(ValidationError::ImageTooLarge.into());
        }
        Ok(())
    }
}

pub(super) struct TileMetadataTransaction<'a> {
    budget: &'a mut TileMetadataBudget,
    temporary_bytes: usize,
}

impl TileMetadataTransaction<'_> {
    pub(super) fn remaining_bytes(&self) -> usize {
        self.budget.remaining_bytes()
    }

    pub(super) fn try_reserve_retained<T>(
        &mut self,
        values: &mut Vec<T>,
        target_len: usize,
    ) -> Result<()> {
        self.budget.try_reserve_retained(values, target_len)
    }

    pub(super) fn try_reserve_temporary<T>(
        &mut self,
        values: &mut Vec<T>,
        target_len: usize,
    ) -> Result<()> {
        let old_bytes = checked_vector_bytes::<T>(values.capacity())?;
        let reserve_result = self.budget.try_reserve_retained(values, target_len);
        let actual_bytes = checked_vector_bytes::<T>(values.capacity())?;
        self.temporary_bytes =
            checked_replacement_bytes(self.temporary_bytes, old_bytes, actual_bytes)?;
        reserve_result
    }

    pub(super) fn track_temporary_vec<T>(&mut self, values: &Vec<T>) -> Result<()> {
        let bytes = self
            .budget
            .account_existing_capacity::<T>(values.capacity())?;
        self.temporary_bytes = checked_add_metadata_bytes(self.temporary_bytes, bytes)?;
        Ok(())
    }

    pub(super) fn try_copy_temporary<T: Copy>(&mut self, source: &[T]) -> Result<Vec<T>> {
        let mut destination = Vec::new();
        self.try_reserve_temporary(&mut destination, source.len())?;
        destination.extend_from_slice(source);
        Ok(destination)
    }

    pub(super) fn replace_coding_parameters(
        &mut self,
        destination: &mut WaveletAndBlockParameters,
        replacement: WaveletAndBlockParameters,
    ) -> Result<()> {
        self.replace_owner::<(u8, u8), _>(destination, replacement, |parameters| {
            parameters.precinct_exponents.capacity()
        })
    }

    pub(super) fn replace_quantization(
        &mut self,
        destination: &mut ComponentQuantization,
        replacement: ComponentQuantization,
    ) -> Result<()> {
        self.replace_owner::<StepSize, _>(destination, replacement, |quantization| {
            quantization.step_sizes.capacity()
        })
    }

    pub(super) fn append_temporary<T>(
        &mut self,
        destination: &mut Vec<T>,
        mut source: Vec<T>,
    ) -> Result<()> {
        let target_len = destination
            .len()
            .checked_add(source.len())
            .ok_or(ValidationError::ImageTooLarge)?;
        self.try_reserve_retained(destination, target_len)?;
        let source_bytes = checked_vector_bytes::<T>(source.capacity())?;
        let (temporary_bytes, retained_bytes) = self.checked_release(source_bytes)?;
        destination.append(&mut source);
        drop(source);
        self.temporary_bytes = temporary_bytes;
        self.budget.retained_bytes = retained_bytes;
        Ok(())
    }

    pub(super) fn retain_temporary_vec<T>(&mut self, values: &Vec<T>) -> Result<()> {
        let bytes = checked_vector_bytes::<T>(values.capacity())?;
        self.temporary_bytes = self
            .temporary_bytes
            .checked_sub(bytes)
            .ok_or(ValidationError::ImageTooLarge)?;
        Ok(())
    }

    pub(super) fn release_temporary_capacity<T>(&mut self, capacity: usize) -> Result<()> {
        let bytes = checked_vector_bytes::<T>(capacity)?;
        let (temporary_bytes, retained_bytes) = self.checked_release(bytes)?;
        self.temporary_bytes = temporary_bytes;
        self.budget.retained_bytes = retained_bytes;
        Ok(())
    }

    fn replace_owner<T, U>(
        &mut self,
        destination: &mut U,
        replacement: U,
        capacity: impl Fn(&U) -> usize,
    ) -> Result<()> {
        let old_bytes = checked_vector_bytes::<T>(capacity(destination))?;
        let replacement_bytes = checked_vector_bytes::<T>(capacity(&replacement))?;
        let temporary_bytes = self
            .temporary_bytes
            .checked_sub(replacement_bytes)
            .ok_or(ValidationError::ImageTooLarge)?;
        let retained_bytes = self
            .budget
            .retained_bytes
            .checked_sub(old_bytes)
            .ok_or(ValidationError::ImageTooLarge)?;
        *destination = replacement;
        self.temporary_bytes = temporary_bytes;
        self.budget.retained_bytes = retained_bytes;
        Ok(())
    }

    fn checked_release(&self, bytes: usize) -> Result<(usize, usize)> {
        let temporary_bytes = self
            .temporary_bytes
            .checked_sub(bytes)
            .ok_or(ValidationError::ImageTooLarge)?;
        let retained_bytes = self
            .budget
            .retained_bytes
            .checked_sub(bytes)
            .ok_or(ValidationError::ImageTooLarge)?;
        Ok((temporary_bytes, retained_bytes))
    }
}

impl Drop for TileMetadataTransaction<'_> {
    fn drop(&mut self) {
        if self.temporary_bytes == 0 {
            return;
        }
        if let Some(retained_bytes) = self.budget.retained_bytes.checked_sub(self.temporary_bytes) {
            self.budget.retained_bytes = retained_bytes;
        } else {
            self.budget.accounting_valid = false;
        }
    }
}

fn validate_metadata_byte_cap(bytes: usize, cap: usize) -> Result<()> {
    if bytes > cap {
        return Err(ValidationError::ImageTooLarge.into());
    }
    Ok(())
}

fn checked_vector_bytes<T>(len: usize) -> Result<usize> {
    size_of::<T>()
        .checked_mul(len)
        .ok_or(ValidationError::ImageTooLarge.into())
}

fn checked_add_metadata_bytes(total: usize, additional: usize) -> Result<usize> {
    total
        .checked_add(additional)
        .ok_or(ValidationError::ImageTooLarge.into())
}

fn checked_replacement_bytes(total: usize, old: usize, replacement: usize) -> Result<usize> {
    total
        .checked_sub(old)
        .and_then(|bytes| bytes.checked_add(replacement))
        .ok_or(ValidationError::ImageTooLarge.into())
}

fn validate_transient_peak(live_bytes: usize, replacement_bytes: usize, cap: usize) -> Result<()> {
    let peak = checked_add_metadata_bytes(live_bytes, replacement_bytes)?;
    validate_metadata_byte_cap(peak, cap)
}

fn include_capacity<T>(bytes: &mut usize, capacity: usize) -> Result<()> {
    *bytes = checked_add_metadata_bytes(*bytes, checked_vector_bytes::<T>(capacity)?)?;
    Ok(())
}

fn packet_length_capacity(metadata: &PltPacketLengths) -> usize {
    metadata.lengths.capacity()
}

fn minimum_inherited_tile_bytes(main_header: &MainHeader<'_>) -> Result<usize> {
    let num_tiles = usize::try_from(main_header.grid.tile_count())
        .map_err(|_| ValidationError::ImageTooLarge)?;
    let mut per_tile_bytes =
        checked_vector_bytes::<ComponentParameters>(main_header.components.len())?;
    for component in &main_header.components {
        include_capacity::<(u8, u8)>(
            &mut per_tile_bytes,
            component.coding.parameters.precinct_exponents.len(),
        )?;
        include_capacity::<StepSize>(&mut per_tile_bytes, component.quantization.step_sizes.len())?;
    }
    include_capacity::<ProgressionChange>(
        &mut per_tile_bytes,
        main_header.progression_changes.len(),
    )?;
    let nested_tile_bytes = per_tile_bytes
        .checked_mul(num_tiles)
        .ok_or(ValidationError::ImageTooLarge)?;
    checked_add_metadata_bytes(
        checked_vector_bytes::<TileToDecode<'_>>(num_tiles)?,
        nested_tile_bytes,
    )
}

fn tile_owner_allocation_bytes(tiles: &Vec<TileToDecode<'_>>) -> Result<usize> {
    let mut bytes = checked_vector_bytes::<TileToDecode<'_>>(tiles.capacity())?;
    for tile in tiles {
        include_capacity::<ComponentParameters>(&mut bytes, tile.components.capacity())?;
        for component in &tile.components {
            include_capacity::<(u8, u8)>(
                &mut bytes,
                component.coding.parameters.precinct_exponents.capacity(),
            )?;
            include_capacity::<StepSize>(&mut bytes, component.quantization.step_sizes.capacity())?;
        }
        include_capacity::<ProgressionChange>(&mut bytes, tile.progression_changes.capacity())?;
        include_capacity::<TilePartPackets<'_>>(&mut bytes, tile.tile_parts.capacity())?;
        for tile_part in &tile.tile_parts {
            match tile_part {
                TilePartPackets::InlineHeaders(part) => {
                    include_capacity::<u32>(&mut bytes, packet_length_capacity(&part.plt_lengths))?;
                }
                TilePartPackets::PackedHeaders(part) => {
                    include_capacity::<crate::reader::BitCursor<'_>>(
                        &mut bytes,
                        part.headers.capacity(),
                    )?;
                    include_capacity::<u32>(&mut bytes, packet_length_capacity(&part.plt_lengths))?;
                }
            }
        }
    }
    Ok(bytes)
}

pub(super) fn inherit_tile_metadata(
    tile: &mut TileToDecode<'_>,
    main_header: &MainHeader<'_>,
    budget: &mut TileMetadataBudget,
) -> Result<()> {
    budget.try_reserve_retained(&mut tile.components, main_header.components.len())?;
    for source in &main_header.components {
        tile.components.push(ComponentParameters {
            siz: source.siz,
            coding: ComponentCoding {
                style: source.coding.style,
                parameters: WaveletAndBlockParameters {
                    decomposition_levels: source.coding.parameters.decomposition_levels,
                    code_block_exponents: SizeExponents {
                        width: source.coding.parameters.code_block_exponents.width,
                        height: source.coding.parameters.code_block_exponents.height,
                    },
                    code_block_style: source.coding.parameters.code_block_style,
                    transformation: source.coding.parameters.transformation,
                    precinct_exponents: Vec::new(),
                },
            },
            quantization: ComponentQuantization {
                style: source.quantization.style,
                guard_bits: source.quantization.guard_bits,
                step_sizes: Vec::new(),
            },
            roi_shift: source.roi_shift,
        });
        let destination = tile
            .components
            .last_mut()
            .ok_or(ValidationError::InvalidComponentMetadata)?;
        budget.try_reserve_retained(
            &mut destination.coding.parameters.precinct_exponents,
            source.coding.parameters.precinct_exponents.len(),
        )?;
        destination
            .coding
            .parameters
            .precinct_exponents
            .extend_from_slice(&source.coding.parameters.precinct_exponents);
        budget.try_reserve_retained(
            &mut destination.quantization.step_sizes,
            source.quantization.step_sizes.len(),
        )?;
        destination
            .quantization
            .step_sizes
            .extend_from_slice(&source.quantization.step_sizes);
    }

    budget.try_reserve_retained(
        &mut tile.progression_changes,
        main_header.progression_changes.len(),
    )?;
    tile.progression_changes
        .extend(main_header.progression_changes.iter().copied());
    Ok(())
}

pub(super) fn try_clone_coding_parameters(
    source: &WaveletAndBlockParameters,
    transaction: &mut TileMetadataTransaction<'_>,
) -> Result<WaveletAndBlockParameters> {
    Ok(WaveletAndBlockParameters {
        decomposition_levels: source.decomposition_levels,
        code_block_exponents: SizeExponents {
            width: source.code_block_exponents.width,
            height: source.code_block_exponents.height,
        },
        code_block_style: source.code_block_style,
        transformation: source.transformation,
        precinct_exponents: transaction.try_copy_temporary(&source.precinct_exponents)?,
    })
}

pub(super) fn try_clone_quantization_info(
    source: &ComponentQuantization,
    transaction: &mut TileMetadataTransaction<'_>,
) -> Result<ComponentQuantization> {
    Ok(ComponentQuantization {
        style: source.style,
        guard_bits: source.guard_bits,
        step_sizes: transaction.try_copy_temporary(&source.step_sizes)?,
    })
}

#[cfg(test)]
mod accounting_tests;
#[cfg(test)]
mod ownership_tests;
#[cfg(test)]
mod tests {
    use crate::measures::{Dimensions, GridDivisor, Position};
    use alloc::vec;

    use super::*;
    use crate::error::DecodeError;
    use crate::headers::segments::CodingStyle;
    use crate::j2c::codestream::{
        CodeBlockStyle, CodingDefaults, ComponentCoding, ImageAndTileGrid, ProgressionOrder,
        QuantizationStyle, SizComponent, Transformation,
    };

    fn component_info(decomposition_levels: u8, step_size_count: usize) -> ComponentParameters {
        let num_resolution_levels = decomposition_levels + 1;
        ComponentParameters {
            siz: SizComponent::of(8, false, (1, 1)),
            coding: ComponentCoding {
                style: CodingStyle::default(),
                parameters: WaveletAndBlockParameters {
                    decomposition_levels,
                    code_block_exponents: SizeExponents {
                        width: 6,
                        height: 6,
                    },
                    code_block_style: CodeBlockStyle::default(),
                    transformation: Transformation::Reversible53,
                    precinct_exponents: vec![(15, 15); usize::from(num_resolution_levels)],
                },
            },
            quantization: ComponentQuantization {
                style: QuantizationStyle::None,
                guard_bits: 2,
                step_sizes: vec![
                    StepSize {
                        mantissa: 0,
                        exponent: 8,
                    };
                    step_size_count
                ],
            },
            roi_shift: 0,
        }
    }

    fn copy_coding_style(source: &ComponentCoding) -> ComponentCoding {
        ComponentCoding {
            style: source.style,
            parameters: WaveletAndBlockParameters {
                decomposition_levels: source.parameters.decomposition_levels,
                code_block_exponents: SizeExponents {
                    width: source.parameters.code_block_exponents.width,
                    height: source.parameters.code_block_exponents.height,
                },
                code_block_style: source.parameters.code_block_style,
                transformation: source.parameters.transformation,
                precinct_exponents: Vec::from(source.parameters.precinct_exponents.as_slice()),
            },
        }
    }

    fn copy_component(source: &ComponentParameters) -> ComponentParameters {
        ComponentParameters {
            siz: source.siz,
            coding: copy_coding_style(&source.coding),
            quantization: ComponentQuantization {
                style: source.quantization.style,
                guard_bits: source.quantization.guard_bits,
                step_sizes: Vec::from(source.quantization.step_sizes.as_slice()),
            },
            roi_shift: source.roi_shift,
        }
    }

    fn header(
        reference_grid_width: u32,
        reference_grid_height: u32,
        component_count: usize,
        component: &ComponentParameters,
    ) -> MainHeader<'static> {
        MainHeader {
            grid: ImageAndTileGrid {
                capabilities: 0,
                reference_grid: Dimensions {
                    width: reference_grid_width,
                    height: reference_grid_height,
                },
                image_offset: Position { x: 0, y: 0 },
                tile_size: Dimensions {
                    width: 1,
                    height: 1,
                },
                first_tile_offset: Position { x: 0, y: 0 },
                components: vec![component.siz; component_count],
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
                component_coding: copy_coding_style(&component.coding),
            },
            components: (0..component_count)
                .map(|_| copy_component(component))
                .collect(),
            progression_changes: Vec::new(),
            packet_lengths: Vec::new(),
            ppm_headers: Vec::new(),
            omitted_resolutions: 0,
            parsed_tiles: None,
            high_throughput: false,
            damage_is_error: false,
            truncation_allowed: false,
        }
    }

    #[test]
    fn logical_inheritance_preflight_rejects_deep_tile_amplification() {
        let component = component_info(32, 97);
        let main_header = header(32_768, 2, 16, &component);

        assert!(
            minimum_inherited_tile_bytes(&main_header).expect("logical tile graph")
                > DEFAULT_MAX_DECODE_BYTES
        );
        assert_eq!(
            TileMetadataBudget::for_header(&main_header).expect_err("deep tile graph must reject"),
            DecodeError::Validation(ValidationError::ImageTooLarge)
        );
    }

    #[test]
    fn inherited_tile_graph_matches_allocator_reported_capacities() {
        let component = component_info(2, 7);
        let main_header = header(1, 1, 2, &component);
        let baseline = retained_header_bytes(&main_header).expect("header capacity");
        let mut budget = TileMetadataBudget::for_header(&main_header).expect("tile budget");
        let mut tiles = Vec::new();

        budget
            .try_reserve_retained(&mut tiles, 1)
            .expect("outer tile owner");
        tiles.push(TileToDecode::new(0, &main_header).expect("first tile"));
        inherit_tile_metadata(&mut tiles[0], &main_header, &mut budget)
            .expect("inherited component owners");

        let actual = baseline + tile_owner_allocation_bytes(&tiles).expect("tile owner bytes");
        assert_eq!(budget.retained_bytes(), actual);
        budget
            .validate_owner_graph(&tiles)
            .expect("ledger equals owner graph");
    }
}
