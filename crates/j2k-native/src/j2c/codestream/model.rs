// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;

use super::super::build::SubBandKind;
use crate::error::{DecodeError, Result, ValidationError};
use crate::headers::segments::SubBand;
pub(crate) use crate::headers::segments::{
    CodeBlockStyle, CodingStyle, ProgressionChange, ProgressionOrder, QuantizationStyle, StepSize,
    Transformation,
};
use crate::measures::SizeExponents;

mod size;
pub(crate) use size::{ImageAndTileGrid, SizComponent};

#[derive(Debug)]
pub(crate) struct MainHeader<'a> {
    /// Temporary owner shared by a single planning and execution operation.
    pub(crate) parsed_tiles: Option<alloc::boxed::Box<super::super::ParsedTiles<'a>>>,
    pub(crate) grid: ImageAndTileGrid,
    pub(crate) coding_defaults: CodingDefaults,
    /// One for each component, with COC, QCC and RGN applied.
    pub(crate) components: Vec<ComponentParameters>,
    pub(crate) progression_changes: Vec<ProgressionChange>,
    /// From PLM.
    pub(crate) packet_lengths: Vec<u32>,
    pub(crate) ppm_headers: Vec<PpmHeaderStretch<'a>>,
    pub(crate) omitted_resolutions: u8,
    pub(crate) high_throughput: bool,
    pub(crate) damage_is_error: bool,
    /// Whether the codestream may be cut off after its main header; see
    /// [`crate::DecodeSettings::partial_codestream`].
    pub(crate) truncation_allowed: bool,
}

/// `length_offset` locates the `L` field of the PLM or PPM segment where
/// reading stopped.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SegmentFailure {
    pub(crate) length_offset: usize,
    pub(crate) error: DecodeError,
}

#[derive(Debug)]
pub(crate) struct PpmPayload<'a> {
    /// The offset of the segment's `Lppm` in the codestream.
    pub(crate) length_offset: usize,
    /// `Zppm`.
    pub(crate) index: u8,
    pub(crate) bytes: &'a [u8],
}

#[derive(Debug, Clone)]
pub(crate) struct PpmHeaderStretch<'a> {
    pub(crate) bytes: &'a [u8],
    pub(crate) ends_tile_part: bool,
}

#[derive(Debug)]
pub(crate) struct PacketLengthSegment {
    /// `Zplt`.
    pub(crate) index: u8,
    pub(crate) packet_lengths: Vec<u32>,
}

#[derive(Debug)]
pub(crate) struct ComponentParameters {
    pub(crate) siz: SizComponent,
    pub(crate) coding: ComponentCoding,
    pub(crate) quantization: ComponentQuantization,
    /// Region-of-interest shift from RGN, 0 without one.
    pub(crate) roi_shift: u8,
}

/// DC level shift (T.800 G.1.2). Precision reaches 38 bits, so the shift needs
/// more than 32.
pub(crate) const fn unsigned_level_shift_for_precision(precision: u8) -> i64 {
    1_i64 << (precision - 1)
}

impl ComponentParameters {
    /// (exponent, mantissa) for a sub-band (T.800 E.1.1.1).
    pub(crate) fn step_size(
        &self,
        sub_band_kind: SubBandKind,
        resolution: u8,
    ) -> Result<(u16, u16)> {
        let band = match sub_band_kind {
            SubBandKind::LL if resolution == 0 => SubBand::Ll,
            SubBandKind::LL => return Err(ValidationError::MissingStepSize.into()),
            SubBandKind::HL => SubBand::Hl(resolution),
            SubBandKind::LH => SubBand::Lh(resolution),
            SubBandKind::HH => SubBand::Hh(resolution),
        };
        let ComponentQuantization {
            style: quantization_style,
            step_sizes,
            ..
        } = &self.quantization;
        let levels = self.decomposition_levels();
        let step = quantization_style.step(band, levels, |index| step_sizes.get(index).copied())?;
        Ok((u16::from(step.exponent), step.mantissa))
    }

    pub(crate) fn transformation(&self) -> Transformation {
        self.coding.parameters.transformation
    }

    /// Scalar quantization can introduce fractions even with 5/3. Integer output
    /// rounds ties to even before the level shift.
    pub(crate) fn has_fractional_samples(&self) -> bool {
        self.transformation() == Transformation::Irreversible97
            || self.quantization.style != QuantizationStyle::None
    }

    /// The DC level shift a decode adds back to this component's samples
    /// (T.800 G.1.2): 2^(precision - 1) for unsigned samples, 0 for signed.
    /// Precision reaches 38 bits, so the shift needs more than 32.
    pub(crate) fn level_shift_i64(&self) -> i64 {
        if self.siz.depth.signed {
            0
        } else {
            unsigned_level_shift_for_precision(self.siz.depth.bits)
        }
    }

    /// [`Self::level_shift_i64`] in the `f32` domain, where the power
    /// of two is exact.
    #[expect(
        clippy::cast_precision_loss,
        reason = "a power of two at most 2^37 is exact in f32"
    )]
    pub(crate) fn level_shift_f32(&self) -> f32 {
        self.level_shift_i64() as f32
    }

    /// Use integers when reversible samples or sub-band coefficients may not
    /// be exact in `f32`.
    pub(crate) fn needs_integer_decoding(&self) -> bool {
        super::super::reversible_range::is_reversible(self)
            && (crate::j2c::reversible_coding_needs_integers(self.siz.depth.bits)
                || !super::super::reversible_range::coefficients_fit_f32(self)
                || forced_exact_integer_decode())
    }

    pub(crate) fn resolution_levels(&self) -> u8 {
        self.decomposition_levels() + 1
    }

    pub(crate) fn decomposition_levels(&self) -> u8 {
        self.coding.parameters.decomposition_levels
    }

    pub(crate) fn code_block_style(&self) -> CodeBlockStyle {
        self.coding.parameters.code_block_style
    }
}

#[cfg(test)]
std::thread_local! {
    /// Integer reference for tests of the `f32` route.
    pub(crate) static FORCE_EXACT_INTEGER_DECODE: core::cell::Cell<bool> =
        const { core::cell::Cell::new(false) };
}

#[cfg(test)]
fn forced_exact_integer_decode() -> bool {
    FORCE_EXACT_INTEGER_DECODE.with(core::cell::Cell::get)
}

#[cfg(not(test))]
const fn forced_exact_integer_decode() -> bool {
    false
}

impl From<Transformation> for crate::J2kWaveletTransform {
    fn from(transform: Transformation) -> Self {
        match transform {
            Transformation::Reversible53 => Self::Reversible53,
            Transformation::Irreversible97 => Self::Irreversible97,
        }
    }
}

impl From<crate::J2kWaveletTransform> for Transformation {
    fn from(transform: crate::J2kWaveletTransform) -> Self {
        match transform {
            crate::J2kWaveletTransform::Reversible53 => Self::Reversible53,
            crate::J2kWaveletTransform::Irreversible97 => Self::Irreversible97,
        }
    }
}

pub(crate) fn every_component_is_reversible<'c>(
    mut components: impl Iterator<Item = &'c WaveletAndBlockParameters>,
) -> bool {
    components.all(|parameters| parameters.transformation == Transformation::Reversible53)
}

/// The contents of QCD or QCC.
#[derive(Debug)]
pub(crate) struct ComponentQuantization {
    pub(crate) style: QuantizationStyle,
    pub(crate) guard_bits: u8,
    /// One for each sub-band, or only that of LL if the others derive from it.
    pub(crate) step_sizes: Vec<StepSize>,
}

/// What COD says for all components.
#[derive(Debug)]
pub(crate) struct CodingDefaults {
    pub(crate) progression_order: ProgressionOrder,
    pub(crate) layer_count: u8,
    pub(crate) multiple_component_transformation: bool,
    pub(crate) component_coding: ComponentCoding,
}

#[derive(Debug)]
pub(crate) struct ComponentCoding {
    /// `Scod` or `Scoc`.
    pub(crate) style: CodingStyle,
    pub(crate) parameters: WaveletAndBlockParameters,
}

/// `SPcod` or `SPcoc`.
#[derive(Debug)]
pub(crate) struct WaveletAndBlockParameters {
    pub(crate) decomposition_levels: u8,
    /// The true exponents, 2 to 10, not the offsets that COD holds.
    pub(crate) code_block_exponents: SizeExponents,
    pub(crate) code_block_style: CodeBlockStyle,
    pub(crate) transformation: Transformation,
    /// (`PPx`, `PPy`) of each resolution level, the lowest first.
    pub(crate) precinct_exponents: Vec<(u8, u8)>,
}

j2k_types::assert_move_only!(
    PpmPayload<'static>,
    PacketLengthSegment,
    ComponentParameters,
    ComponentQuantization,
    CodingDefaults,
    ComponentCoding,
    WaveletAndBlockParameters,
);
