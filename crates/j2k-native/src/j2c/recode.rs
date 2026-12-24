//! Coefficient-domain JPEG 2000 family recode helpers.

use alloc::vec::Vec;

use super::build::{self, DecompositionLevelRecord, SubBandRecord};
use super::codestream::{ComponentParameters, MainHeader, QuantizationStyle, Transformation};
use super::decode::{
    decode_component_tile_bit_planes_budgeted, DecodeAllocationBudget, DecoderContext, TileRecords,
};
use super::encode::allocation::{checked_add_bytes, checked_element_bytes};
use super::segment;
use super::tile::{self, TileToDecode};
use crate::error::{DecodingError, Result, TileError, ValidationError};
use crate::j2c::work::StructureWork;
use crate::reader::BitCursor;
use crate::{
    try_reserve_decode_elements, EncodeOptions, EncodeResult, J2kForwardDwt53Level,
    J2kForwardDwt53Output, PrecomputedHtj2k53Component, PrecomputedHtj2k53Image,
};

#[cfg(test)]
mod tests;

/// Reversible 5/3 source coefficients ready for HTJ2K code-block recoding.
#[derive(Debug)]
pub struct Reversible53CoefficientImage {
    /// Precomputed wavelet coefficients in the native HTJ2K encoder shape.
    pub image: PrecomputedHtj2k53Image,
    /// Source COD multi-component transform flag to preserve in output.
    pub use_mct: bool,
    /// Source code-block width exponent minus two.
    pub code_block_width_exp: u8,
    /// Source code-block height exponent minus two.
    pub code_block_height_exp: u8,
    /// Source quantization guard-bit count.
    pub guard_bits: u8,
}

impl Reversible53CoefficientImage {
    /// Encode this complete coefficient owner as HTJ2K under one retained-input budget.
    ///
    /// # Errors
    ///
    /// Returns a typed error when retained capacity arithmetic, encode
    /// planning, allocation, packetization, or codestream assembly fails.
    #[doc(hidden)]
    pub fn encode_htj2k(&self, options: &EncodeOptions) -> EncodeResult<Vec<u8>> {
        let retained_bytes = self.checked_retained_capacity_bytes()?;
        super::encode::encode_precomputed_htj2k_53_with_mct_and_retained_owner(
            &self.image,
            options,
            self.use_mct,
            self,
            retained_bytes,
        )
    }

    /// Return allocator-capacity bytes retained while this coefficient image is encoded.
    fn checked_retained_capacity_bytes(&self) -> EncodeResult<usize> {
        let mut bytes = checked_element_bytes::<PrecomputedHtj2k53Component>(
            self.image.components.capacity(),
            "reversible coefficient component capacity",
        )?;
        for component in &self.image.components {
            bytes = checked_add_bytes(
                bytes,
                checked_element_bytes::<f32>(
                    component.dwt.ll.capacity(),
                    "reversible coefficient LL capacity",
                )?,
                "reversible coefficient image capacity",
            )?;
            bytes = checked_add_bytes(
                bytes,
                checked_element_bytes::<J2kForwardDwt53Level>(
                    component.dwt.levels.capacity(),
                    "reversible coefficient level capacity",
                )?,
                "reversible coefficient image capacity",
            )?;
            for level in &component.dwt.levels {
                for band in [&level.hl, &level.lh, &level.hh] {
                    bytes = checked_add_bytes(
                        bytes,
                        checked_element_bytes::<f32>(
                            band.capacity(),
                            "reversible coefficient detail-band capacity",
                        )?,
                        "reversible coefficient image capacity",
                    )?;
                }
            }
        }
        Ok(bytes)
    }
}

pub(crate) fn extract_reversible_53_coefficients<'a>(
    data: &'a [u8],
    main_header: &MainHeader<'a>,
    retained_image_bytes: usize,
    ctx: &mut DecoderContext<'a>,
) -> Result<Reversible53CoefficientImage> {
    ctx.release_reusable_allocations();
    let result =
        extract_reversible_53_coefficients_inner(data, main_header, retained_image_bytes, ctx);
    ctx.release_reusable_allocations();
    result
}

fn extract_reversible_53_coefficients_inner<'a>(
    data: &'a [u8],
    main_header: &MainHeader<'a>,
    retained_image_bytes: usize,
    ctx: &mut DecoderContext<'a>,
) -> Result<Reversible53CoefficientImage> {
    validate_header_for_reversible_53_recode(main_header)?;

    let mut reader = BitCursor::new(data);
    let tiles = tile::parse(&mut reader, main_header, retained_image_bytes)?;
    if tiles.len() != 1 {
        return Err(DecodingError::UnsupportedFeature(
            "coefficient-domain 5/3 recode currently supports single-tile codestreams",
        )
        .into());
    }

    let tile = &tiles[0];
    validate_tile_for_reversible_53_recode(tile)?;

    ctx.tile_decode_context.component_planes.clear();
    ctx.storage.reset_for_next_tile();
    ctx.storage.structure_work = StructureWork::for_decode(main_header, &tiles);

    build::build(
        tile,
        &mut ctx.storage,
        tiles.structural_workspace_bytes(),
        false,
        build::BuildWorkspace::CoefficientsOnly,
        None,
    )?;
    segment::parse(tile, main_header, &mut ctx.storage)?;

    let mut no_ht_decoder = None;
    let cpu_decode_parallelism = ctx.cpu_decode_parallelism();
    decode_component_tile_bit_planes_budgeted(
        tile,
        0..tile.components.len(),
        &mut ctx.tile_decode_context,
        &mut ctx.storage,
        main_header,
        &mut no_ht_decoder,
        cpu_decode_parallelism,
        false,
    )?;

    let output_plan = RecodeOutputPlan::for_storage(tile, &ctx.storage)?;
    let mut budget = DecodeAllocationBudget::for_storage(&ctx.storage)?;
    output_plan.include_in(&mut budget)?;
    let image =
        precomputed_image_from_storage(main_header, tile, &ctx.storage, &output_plan, &mut budget)?;
    let first = tile.components.first().ok_or(TileError::Invalid)?;
    let header_values = &first.coding.parameters;
    Ok(Reversible53CoefficientImage {
        image,
        use_mct: tile.multiple_component_transformation,
        code_block_width_exp: header_values.code_block_exponents.width.saturating_sub(2),
        code_block_height_exp: header_values.code_block_exponents.height.saturating_sub(2),
        guard_bits: first.quantization.guard_bits,
    })
}

struct RecodeOutputPlan {
    components: usize,
    levels: usize,
    coefficients: usize,
}

impl RecodeOutputPlan {
    fn for_storage(tile: &TileToDecode<'_>, records: &TileRecords<'_>) -> Result<Self> {
        let level_count =
            records
                .tile_components
                .iter()
                .try_fold(0usize, |count, decomposition| {
                    count
                        .checked_add(decomposition.decomposition_levels.len())
                        .ok_or(ValidationError::ImageTooLarge)
                })?;
        Ok(Self {
            components: tile.components.len(),
            levels: level_count,
            coefficients: records.coefficients_f32.len(),
        })
    }

    fn include_in(&self, budget: &mut DecodeAllocationBudget) -> Result<()> {
        budget.include_elements::<PrecomputedHtj2k53Component>(self.components)?;
        budget.include_elements::<J2kForwardDwt53Level>(self.levels)?;
        budget.include_elements::<f32>(self.coefficients)
    }
}

fn validate_header_for_reversible_53_recode(main_header: &MainHeader<'_>) -> Result<()> {
    if main_header.omitted_resolutions != 0 {
        return Err(DecodingError::UnsupportedFeature(
            "coefficient-domain 5/3 recode requires full-resolution decode settings",
        )
        .into());
    }
    if main_header.grid.tile_count() != 1 {
        return Err(DecodingError::UnsupportedFeature(
            "coefficient-domain 5/3 recode currently supports single-tile codestreams",
        )
        .into());
    }
    if main_header.grid.image_offset.x != 0
        || main_header.grid.image_offset.y != 0
        || main_header.grid.first_tile_offset.x != 0
        || main_header.grid.first_tile_offset.y != 0
    {
        return Err(DecodingError::UnsupportedFeature(
            "coefficient-domain 5/3 recode currently requires zero image and tile origins",
        )
        .into());
    }
    Ok(())
}

fn validate_tile_for_reversible_53_recode(tile: &TileToDecode<'_>) -> Result<()> {
    if !matches!(tile.components.len(), 1 | 3) {
        return Err(DecodingError::UnsupportedFeature(
            "coefficient-domain 5/3 recode supports only grayscale or RGB codestreams",
        )
        .into());
    }
    if tile.multiple_component_transformation && tile.components.len() != 3 {
        return Err(DecodingError::UnsupportedFeature(
            "reversible color transform requires three components",
        )
        .into());
    }

    let first = tile.components.first().ok_or(TileError::Invalid)?;
    let first_params = &first.coding.parameters;
    let first_bit_depth = first.siz.depth.bits;
    let first_guard_bits = first.quantization.guard_bits;

    for component in &tile.components {
        validate_component_for_reversible_53_recode(component)?;
        if component.siz.depth.bits != first_bit_depth {
            return Err(DecodingError::UnsupportedFeature(
                "coefficient-domain 5/3 recode requires equal component bit depths",
            )
            .into());
        }
        if component.quantization.guard_bits != first_guard_bits {
            return Err(DecodingError::UnsupportedFeature(
                "coefficient-domain 5/3 recode requires equal component guard bits",
            )
            .into());
        }
        let header_values = &component.coding.parameters;
        if header_values.decomposition_levels != first_params.decomposition_levels
            || header_values.code_block_exponents.width != first_params.code_block_exponents.width
            || header_values.code_block_exponents.height != first_params.code_block_exponents.height
        {
            return Err(DecodingError::UnsupportedFeature(
                "coefficient-domain 5/3 recode requires matching component coding geometry",
            )
            .into());
        }
    }

    Ok(())
}

fn validate_component_for_reversible_53_recode(component: &ComponentParameters) -> Result<()> {
    if component.transformation() != Transformation::Reversible53 {
        return Err(DecodingError::UnsupportedFeature(
            "coefficient-domain lossless recode currently supports only reversible 5/3 sources",
        )
        .into());
    }
    if component.decomposition_levels() == 0 {
        return Err(DecodingError::UnsupportedFeature(
            "coefficient-domain 5/3 recode requires at least one decomposition level",
        )
        .into());
    }
    if component.quantization.style != QuantizationStyle::None {
        return Err(DecodingError::UnsupportedFeature(
            "coefficient-domain 5/3 recode requires no-quantization QCD/QCC",
        )
        .into());
    }
    if component
        .coding
        .parameters
        .code_block_style
        .high_throughput()
    {
        return Err(
            DecodingError::UnsupportedFeature("source already uses HT block coding").into(),
        );
    }
    Ok(())
}

fn precomputed_image_from_storage(
    main_header: &MainHeader<'_>,
    tile: &TileToDecode<'_>,
    records: &TileRecords<'_>,
    output_plan: &RecodeOutputPlan,
    budget: &mut DecodeAllocationBudget,
) -> Result<PrecomputedHtj2k53Image> {
    let mut components = Vec::new();
    try_reserve_decode_elements(&mut components, output_plan.components)?;
    budget.include_capacity_overage::<PrecomputedHtj2k53Component>(
        output_plan.components,
        components.capacity(),
    )?;
    for (component_index, component_parameters) in tile.components.iter().enumerate() {
        let tile_decomposition = records
            .tile_components
            .get(component_index)
            .ok_or(TileError::Invalid)?;
        components.push(PrecomputedHtj2k53Component {
            x_rsiz: component_parameters.siz.separation_x.get(),
            y_rsiz: component_parameters.siz.separation_y.get(),
            dwt: component_dwt_from_storage(tile_decomposition, records, budget)?,
        });
    }

    let first = tile.components.first().ok_or(TileError::Invalid)?;
    Ok(PrecomputedHtj2k53Image {
        width: main_header.grid.output_size().width,
        height: main_header.grid.output_size().height,
        bit_depth: first.siz.depth.bits,
        signed: false,
        components,
    })
}

fn component_dwt_from_storage(
    tile_decomposition: &super::decode::TileComponentRecord,
    records: &TileRecords<'_>,
    budget: &mut DecodeAllocationBudget,
) -> Result<J2kForwardDwt53Output> {
    let ll = records
        .sub_bands
        .get(tile_decomposition.ll_sub_band)
        .ok_or(TileError::Invalid)?;

    let level_count = tile_decomposition.decomposition_levels.len();
    let mut levels = Vec::new();
    try_reserve_decode_elements(&mut levels, level_count)?;
    budget.include_capacity_overage::<J2kForwardDwt53Level>(level_count, levels.capacity())?;
    for idx in tile_decomposition.decomposition_levels.clone() {
        let decomposition = records
            .decomposition_levels
            .get(idx)
            .ok_or(TileError::Invalid)?;
        levels.push(level_from_decomposition(decomposition, records, budget)?);
    }

    Ok(J2kForwardDwt53Output {
        ll: subband_coefficients(ll, records, budget)?,
        ll_width: ll.area.width(),
        ll_height: ll.area.height(),
        levels,
    })
}

fn level_from_decomposition(
    decomposition: &DecompositionLevelRecord,
    records: &TileRecords<'_>,
    budget: &mut DecodeAllocationBudget,
) -> Result<J2kForwardDwt53Level> {
    let hl = records
        .sub_bands
        .get(decomposition.sub_bands[0])
        .ok_or(TileError::Invalid)?;
    let lh = records
        .sub_bands
        .get(decomposition.sub_bands[1])
        .ok_or(TileError::Invalid)?;
    let hh = records
        .sub_bands
        .get(decomposition.sub_bands[2])
        .ok_or(TileError::Invalid)?;
    Ok(J2kForwardDwt53Level {
        hl: subband_coefficients(hl, records, budget)?,
        lh: subband_coefficients(lh, records, budget)?,
        hh: subband_coefficients(hh, records, budget)?,
        width: decomposition.combined_area.width(),
        height: decomposition.combined_area.height(),
        low_width: lh.area.width(),
        low_height: hl.area.height(),
        high_width: hl.area.width(),
        high_height: lh.area.height(),
    })
}

fn subband_coefficients(
    subband: &SubBandRecord,
    records: &TileRecords<'_>,
    budget: &mut DecodeAllocationBudget,
) -> Result<Vec<f32>> {
    let coefficients = records
        .coefficients_f32
        .get(subband.coefficients.clone())
        .ok_or(TileError::Invalid)?;
    let mut copied = Vec::new();
    try_reserve_decode_elements(&mut copied, coefficients.len())?;
    budget.include_capacity_overage::<f32>(coefficients.len(), copied.capacity())?;
    copied.extend_from_slice(coefficients);
    Ok(copied)
}
