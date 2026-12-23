// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared validation rules used before coefficient images are materialized.

use j2k_types::encode_geometry::{
    code_block_dimension, code_block_dimensions, CodeBlockGeometryError,
};

/// Stable classification and message for a rejected encode rule.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncodeRuleError {
    /// Malformed or internally inconsistent options.
    InvalidInput(&'static str),
    /// Well-formed options outside the implemented encoder routes.
    Unsupported(&'static str),
}

impl EncodeRuleError {
    /// Stable rejection text.
    #[doc(hidden)]
    #[must_use]
    pub const fn reason(self) -> &'static str {
        match self {
            Self::InvalidInput(what) | Self::Unsupported(what) => what,
        }
    }
}

/// Borrowed option subset governed by codec-wide encode rules.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct EncodeRuleOptions<'a> {
    /// Quantization guard bits.
    pub guard_bits: u8,
    /// Number of quality layers.
    pub num_layers: u8,
    /// Cumulative byte targets, empty when rate control is disabled.
    pub quality_layer_byte_targets: &'a [u64],
    /// Whether main-header packet headers are requested.
    pub write_ppm: bool,
    /// Whether tile-part packet headers are requested.
    pub write_ppt: bool,
    /// Explicit tile dimensions.
    pub tile_size: Option<(u32, u32)>,
    /// Maximum packets per tile-part.
    pub tile_part_packet_limit: Option<u16>,
}

/// Validate options shared by raw and precomputed coefficient routes.
#[doc(hidden)]
pub fn validate_common_encode_rules(options: EncodeRuleOptions<'_>) -> Result<(), EncodeRuleError> {
    use EncodeRuleError::{InvalidInput, Unsupported};
    if options.guard_bits > j2k_types::MAX_QUANTIZATION_GUARD_BITS {
        return Err(InvalidInput(
            "guard bits exceed the JPEG 2000 quantization marker field",
        ));
    }
    if options.num_layers == 0 {
        return Err(InvalidInput("quality layer count must be non-zero"));
    }
    if options.num_layers > 32 {
        return Err(Unsupported("quality layer count exceeds the encoder limit"));
    }
    if options.write_ppm && options.write_ppt {
        return Err(InvalidInput(
            "PPM and PPT packet header markers are mutually exclusive",
        ));
    }
    if options.tile_part_packet_limit == Some(0) {
        return Err(InvalidInput("tile-part packet limit must be non-zero"));
    }
    if !options.quality_layer_byte_targets.is_empty()
        && options.quality_layer_byte_targets.len() != usize::from(options.num_layers)
    {
        return Err(InvalidInput(
            "quality layer byte target count must match quality layer count",
        ));
    }
    if options
        .tile_size
        .is_some_and(|(width, height)| width == 0 || height == 0)
    {
        return Err(InvalidInput("invalid tile dimensions"));
    }
    Ok(())
}

/// Validate cumulative targets before rate-control workspace construction.
#[doc(hidden)]
pub fn validate_quality_layer_targets(targets: &[u64]) -> Result<(), EncodeRuleError> {
    if targets.windows(2).any(|pair| pair[0] > pair[1]) {
        Err(EncodeRuleError::InvalidInput(
            "quality layer byte targets must be cumulative and monotonic",
        ))
    } else {
        Ok(())
    }
}

/// Return validated Part 1 code-block dimensions.
#[doc(hidden)]
pub fn validate_code_block_geometry(
    width_exp: u8,
    height_exp: u8,
) -> Result<j2k_types::encode_geometry::EncodeCodeBlockDimensions, &'static str> {
    code_block_dimension(width_exp)
        .map_err(|_| "code-block width exponent exceeds supported range")?;
    code_block_dimension(height_exp)
        .map_err(|_| "code-block height exponent exceeds supported range")?;
    code_block_dimensions(width_exp, height_exp).map_err(|error| match error {
        CodeBlockGeometryError::AreaTooLarge => {
            "code-block dimensions exceed JPEG 2000 Part 1 area limit"
        }
        _ => "code-block exponent exceeds supported range",
    })
}

/// Check that requested sampling restates the coefficient image's sampling.
#[doc(hidden)]
pub fn validate_component_sampling(
    requested: Option<&[(u8, u8)]>,
    image: &[(u8, u8)],
) -> Result<(), EncodeRuleError> {
    if requested.is_some_and(|requested| requested != image) {
        Err(EncodeRuleError::InvalidInput(
            "component sampling differs from the coefficient image's sampling",
        ))
    } else {
        Ok(())
    }
}

/// Validate the explicit-tile rule for a precomputed coefficient image.
#[doc(hidden)]
pub fn validate_precomputed_tile(
    tile_size: Option<(u32, u32)>,
    dimensions: (u32, u32),
    sampling: &[(u8, u8)],
) -> Result<(), EncodeRuleError> {
    let Some((tile_width, tile_height)) = tile_size else {
        return Ok(());
    };
    if sampling.iter().any(|&factors| factors != (1, 1)) {
        return Err(EncodeRuleError::Unsupported(
            "multi-tile encode with component sampling is not implemented",
        ));
    }
    if tile_width < dimensions.0 || tile_height < dimensions.1 {
        return Err(EncodeRuleError::Unsupported(
            "precomputed DWT encode requires a single whole-image tile",
        ));
    }
    Ok(())
}

/// Validate precinct exponents for the code-block and decomposition geometry.
#[doc(hidden)]
pub fn validate_precinct_exponents(
    precincts: &[(u8, u8)],
    levels: u8,
    code_block_exponents: (u8, u8),
) -> Result<(), &'static str> {
    if precincts.is_empty() {
        return Ok(());
    }
    if precincts.len() != usize::from(levels) + 1 {
        return Err("precinct exponent count must match resolution level count");
    }
    if precincts.iter().any(|&(x, y)| x > 15 || y > 15) {
        return Err("precinct exponents must fit in COD marker nybbles");
    }
    for (resolution, &(x, y)) in precincts.iter().enumerate() {
        let offset = 2 + u8::from(resolution != 0);
        if x < code_block_exponents.0.saturating_add(offset)
            || y < code_block_exponents.1.saturating_add(offset)
        {
            return Err("precinct exponents must not reduce encoder code-block dimensions");
        }
    }
    Ok(())
}

/// Whether packet-input 9/7 routes accept the route-selection options.
#[doc(hidden)]
#[must_use]
pub fn packet_route_accepts(
    layer_count: u8,
    targets: &[u64],
    tile_size: Option<(u32, u32)>,
) -> bool {
    layer_count == 1 && targets.is_empty() && tile_size.is_none()
}

/// Whether compact preencoded input accepts markers and tile-part options.
#[doc(hidden)]
#[must_use]
pub fn compact_route_accepts(
    packet_route: bool,
    writes_packet_markers: bool,
    limit: Option<u16>,
) -> bool {
    packet_route && !writes_packet_markers && limit.is_none()
}
