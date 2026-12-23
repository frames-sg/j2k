// SPDX-License-Identifier: MIT OR Apache-2.0

//! QCD and QCC, quantization (T.800 clauses A.6.4, A.6.5 and E.1.1.1).

use super::{component_index, parse, Parsed, SegmentError};
use crate::headers::reader::Reader;
use crate::headers::view::View;

/// Quantization default (Table A.27).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Qcd<'a> {
    /// `Sqcd` and `SPqcd`.
    pub(crate) quantization: Quantization<'a>,
}

impl<'a> Qcd<'a> {
    /// Reads the segment. `Lqcd` gives the number of step sizes.
    ///
    /// # Errors
    ///
    /// [`SegmentError::Qcd`] if `Lqcd` is too small, the data end early or the
    /// style is not known.
    pub(crate) fn parse(bytes: &'a [u8]) -> Result<Parsed<Self>, SegmentError> {
        parse(bytes, SegmentError::Qcd, |reader| {
            let after_length = usize::from(reader.u16()?).checked_sub(2)?;
            let quantization = Quantization::read(reader, after_length)?;
            Some(Self { quantization })
        })
    }
}

/// Quantization of one component (Table A.31).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Qcc<'a> {
    /// `Cqcc`: the component, which exists.
    pub(crate) component: u16,
    /// `Sqcc` and `SPqcc`.
    pub(crate) quantization: Quantization<'a>,
}

impl<'a> Qcc<'a> {
    /// Reads the segment of an image with `component_count` (`Csiz`)
    /// components. `Lqcc` gives the number of step sizes.
    ///
    /// # Errors
    ///
    /// [`SegmentError::Qcc`] if `Lqcc` is too small, the data end early, or
    /// the component or the style is not known.
    pub(crate) fn parse(
        bytes: &'a [u8],
        component_count: u16,
    ) -> Result<Parsed<Self>, SegmentError> {
        parse(bytes, SegmentError::Qcc, |reader| {
            let length = usize::from(reader.u16()?);
            let component = component_index(reader, component_count)?;
            let after_index = length.checked_sub(reader.used())?;
            Some(Self {
                component,
                quantization: Quantization::read(reader, after_index)?,
            })
        })
    }
}

/// How step sizes are given (Table A.28).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum QuantizationStyle {
    /// 0: no quantization, an exponent for each sub-band.
    None = 0,
    /// 1: scalar derived, one step size for the LL band.
    Derived = 1,
    /// 2: scalar expounded, a step size for each sub-band.
    Expounded = 2,
}

impl QuantizationStyle {
    /// Checks that `step_count` step sizes are enough for all sub-bands of a
    /// component with `levels` decomposition levels.
    ///
    /// # Errors
    ///
    /// [`NoSteps`](SegmentError::NoSteps) if there are none at all,
    /// [`TooFewSteps`](SegmentError::TooFewSteps) if there are less than
    /// 3 * `levels` + 1 and they are not derived.
    pub(crate) fn check_levels(self, step_count: usize, levels: u8) -> Result<(), SegmentError> {
        let wanted = match self {
            Self::Derived => 1,
            Self::None | Self::Expounded => 3 * usize::from(levels) + 1,
        };
        match step_count {
            0 => Err(SegmentError::NoSteps),
            count if count < wanted => Err(SegmentError::TooFewSteps),
            _ => Ok(()),
        }
    }

    /// The step size of `band` in a component with `levels` decomposition
    /// levels. `levels` matters only for derived step sizes.
    ///
    /// `signalled` gives the step size at an index of the segment's list, if
    /// there is one. It is asked at most once, so the lookup takes constant
    /// time. The list can be the segment's own or a copy:
    ///
    /// # Errors
    ///
    /// [`MissingStep`](SegmentError::MissingStep) if the list has no step size
    /// for the band, or if the step sizes are derived and the band does not
    /// exist; [`DerivedExponent`](SegmentError::DerivedExponent) if the step
    /// sizes are derived and the signalled exponent is less than `levels`.
    pub(crate) fn step(
        self,
        band: SubBand,
        levels: u8,
        signalled: impl FnOnce(usize) -> Option<StepSize>,
    ) -> Result<StepSize, SegmentError> {
        let index = match self {
            Self::Derived => Some(0),
            Self::None | Self::Expounded => band.index(),
        };
        let step = index.and_then(signalled).ok_or(SegmentError::MissingStep)?;
        match self {
            Self::Derived => step.derive(band, levels),
            Self::None | Self::Expounded => Ok(step),
        }
    }
}

/// The step size of a sub-band: an exponent (Table A.29) or an exponent and a
/// mantissa (Table A.30).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct StepSize {
    /// The exponent, 0 to 31.
    pub(crate) exponent: u8,
    /// The mantissa, 0 to 2047; 0 without quantization.
    pub(crate) mantissa: u16,
}

impl StepSize {
    const fn from_byte(byte: u8) -> Self {
        Self {
            exponent: byte >> 3,
            mantissa: 0,
        }
    }

    const fn from_pair([high, low]: [u8; 2]) -> Self {
        Self {
            exponent: high >> 3,
            mantissa: u16::from_be_bytes([high & 0x07, low]),
        }
    }

    /// Equation (E-5): the step size of `band` if this is the one of the LL
    /// band after `levels` decompositions.
    fn derive(self, band: SubBand, levels: u8) -> Result<Self, SegmentError> {
        let decompositions = band
            .decompositions(levels)
            .ok_or(SegmentError::MissingStep)?;
        let exponent = self
            .exponent
            .checked_sub(levels)
            .ok_or(SegmentError::DerivedExponent)?
            .saturating_add(decompositions);
        Ok(Self {
            exponent,
            mantissa: self.mantissa,
        })
    }
}

/// A sub-band. The number is the resolution level that it belongs to, from 1
/// up (`r` in clause B.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SubBand {
    /// The LL band, the whole of resolution level 0.
    Ll,
    /// Horizontal high-pass.
    Hl(u8),
    /// Vertical high-pass.
    Lh(u8),
    /// High-pass in both directions.
    Hh(u8),
}

impl SubBand {
    /// The place of the sub-band in the order of clause F.3.1: LL, then HL, LH
    /// and HH of each resolution level. `None` for a high-pass band of level 0.
    fn index(self) -> Option<usize> {
        let (resolution, place) = match self {
            Self::Ll => return Some(0),
            Self::Hl(resolution) => (resolution, 1),
            Self::Lh(resolution) => (resolution, 2),
            Self::Hh(resolution) => (resolution, 3),
        };
        let below = resolution.checked_sub(1)?;
        Some(3 * usize::from(below) + place)
    }

    /// `nb` of Equation (E-5) and Table F.1: the decompositions between the
    /// image and this sub-band, of `levels` in all. `None` if there is no such
    /// sub-band.
    fn decompositions(self, levels: u8) -> Option<u8> {
        match self {
            Self::Ll => Some(levels),
            Self::Hl(resolution) | Self::Lh(resolution) | Self::Hh(resolution) => {
                let below = resolution.checked_sub(1)?;
                levels.checked_sub(below).filter(|&count| count > 0)
            }
        }
    }
}

/// The step sizes of a component and how they are given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Quantization<'a> {
    style: QuantizationStyle,
    guard_bits: u8,
    steps: StepSizes<'a>,
}

impl<'a> Quantization<'a> {
    /// Reads `Sqcd` or `Sqcc` and the step sizes. `length` is what the length
    /// field leaves for them.
    fn read(reader: &mut Reader<'a>, length: usize) -> Option<Self> {
        let steps_length = length.checked_sub(1)?;
        let byte = reader.u8()?;
        let (style, steps) = match byte & 0x1F {
            0 => {
                let exponents = reader.take(steps_length)?;
                (QuantizationStyle::None, Steps::Exponents(exponents))
            }
            1 => {
                let one = pairs(reader, 1)?;
                (QuantizationStyle::Derived, Steps::Pairs(one))
            }
            2 => {
                let all = pairs(reader, steps_length / 2)?;
                (QuantizationStyle::Expounded, Steps::Pairs(all))
            }
            _ => return None,
        };
        Some(Self {
            style,
            guard_bits: byte >> 5,
            steps: StepSizes { steps },
        })
    }

    /// How the step sizes are given.
    #[must_use]
    pub(crate) const fn style(&self) -> QuantizationStyle {
        self.style
    }

    /// The number of guard bits, 0 to 7.
    #[must_use]
    pub(crate) const fn guard_bits(&self) -> u8 {
        self.guard_bits
    }

    /// The step sizes as the segment gives them. There may be none.
    #[must_use]
    pub(crate) const fn steps(&self) -> StepSizes<'a> {
        self.steps
    }
}

/// Takes `count` 16-bit step sizes.
fn pairs<'a>(reader: &mut Reader<'a>, count: usize) -> Option<&'a [[u8; 2]]> {
    let (pairs, _) = reader.take(count.checked_mul(2)?)?.as_chunks();
    Some(pairs)
}

/// The step sizes of a [`Quantization`] in the order of clause F.3.1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StepSizes<'a> {
    steps: Steps<'a>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Steps<'a> {
    Exponents(&'a [u8]),
    Pairs(&'a [[u8; 2]]),
}

impl View for StepSizes<'_> {
    type Item = StepSize;

    fn len(&self) -> usize {
        match self.steps {
            Steps::Exponents(bytes) => bytes.len(),
            Steps::Pairs(pairs) => pairs.len(),
        }
    }

    fn get(&self, index: usize) -> Option<StepSize> {
        match self.steps {
            Steps::Exponents(bytes) => bytes.get(index).copied().map(StepSize::from_byte),
            Steps::Pairs(pairs) => pairs.get(index).copied().map(StepSize::from_pair),
        }
    }
}
