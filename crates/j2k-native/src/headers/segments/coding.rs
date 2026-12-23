// SPDX-License-Identifier: MIT OR Apache-2.0

//! Coding style: the segments COD (T.800 A.6.1) and COC (A.6.2).

use core::ops::BitOr;

use super::progression::{layer_count, progression_order, ProgressionOrder};
use super::{component_index, parse, Parsed, SegmentError};
use crate::headers::reader::Reader;
use crate::headers::view::View;

/// The most decomposition levels (Table A.15).
const MAX_LEVELS: u8 = 32;

/// The largest code-block exponent and the largest sum of both (Table A.18).
const MAX_CODE_BLOCK_EXPONENT: u8 = 10;
const MAX_CODE_BLOCK_EXPONENT_SUM: u8 = 12;

/// Coding style default (Table A.12).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Cod<'a> {
    /// `Scod`.
    pub(crate) style: CodingStyle,
    /// The progression order of `SGcod`.
    pub(crate) progression: ProgressionOrder,
    /// The number of layers of `SGcod`, 1 to 255.
    pub(crate) layers: u8,
    /// Whether components 0 to 2 went through the component transformation
    /// (Table A.17). Only the value 1 says so.
    pub(crate) component_transformation: bool,
    /// `SPcod`.
    pub(crate) parameters: CodingParameters<'a>,
}

impl<'a> Cod<'a> {
    /// Reads the segment. `Lcod` is not looked at.
    ///
    /// # Errors
    ///
    /// [`SegmentError::Cod`] if the data end early or a field is not valid.
    pub(crate) fn parse(bytes: &'a [u8]) -> Result<Parsed<Self>, SegmentError> {
        parse(bytes, SegmentError::Cod, |reader| {
            let _length = reader.u16()?;
            let style = CodingStyle(reader.u8()?);
            Some(Self {
                style,
                progression: progression_order(reader)?,
                layers: reader.array().and_then(layer_count)?,
                component_transformation: reader.u8()? == 1,
                parameters: CodingParameters::read(reader, style)?,
            })
        })
    }
}

/// Coding style of one component (Table A.22).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Coc<'a> {
    /// `Ccoc`: the component, which exists.
    pub(crate) component: u16,
    /// `Scoc`. Only [`precincts`](CodingStyle::precincts) has a meaning here.
    pub(crate) style: CodingStyle,
    /// `SPcoc`.
    pub(crate) parameters: CodingParameters<'a>,
}

impl<'a> Coc<'a> {
    /// Reads the segment of an image with `component_count` (`Csiz`)
    /// components. `Lcoc` is not looked at.
    ///
    /// # Errors
    ///
    /// [`SegmentError::Coc`] if the data end early or a field is not valid.
    pub(crate) fn parse(
        bytes: &'a [u8],
        component_count: u16,
    ) -> Result<Parsed<Self>, SegmentError> {
        parse(bytes, SegmentError::Coc, |reader| {
            let _length = reader.u16()?;
            let component = component_index(reader, component_count)?;
            let style = CodingStyle(reader.u8()?);
            Some(Self {
                component,
                style,
                parameters: CodingParameters::read(reader, style)?,
            })
        })
    }
}

/// The byte `Scod` or `Scoc` (Tables A.13 and A.23). All bits are kept.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct CodingStyle(pub u8);

impl CodingStyle {
    /// Bit 0: the segment gives precinct sizes.
    #[must_use]
    pub(crate) const fn precincts(self) -> bool {
        self.0 & 1 != 0
    }

    /// Bit 1: SOP marker segments may be used.
    #[must_use]
    pub(crate) const fn start_of_packet(self) -> bool {
        self.0 & 2 != 0
    }

    /// Bit 2: EPH markers are used.
    #[must_use]
    pub(crate) const fn end_of_packet_header(self) -> bool {
        self.0 & 4 != 0
    }
}

/// `SPcod` or `SPcoc` (Table A.15).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CodingParameters<'a> {
    /// The number of decomposition levels, 0 to 32.
    pub(crate) levels: u8,
    /// `xcb`: a code-block is at most 2^`xcb` samples wide. 2 to 10.
    pub(crate) code_block_width_exponent: u8,
    /// `ycb`: a code-block is at most 2^`ycb` samples high. 2 to 10, and at
    /// most 12 with `xcb`.
    pub(crate) code_block_height_exponent: u8,
    /// How the code-blocks are coded.
    pub(crate) code_block_style: CodeBlockStyle,
    /// The wavelet transformation.
    pub(crate) transformation: Transformation,
    /// The precinct sizes, one for each of the `levels` + 1 resolution levels.
    pub(crate) precincts: Precincts<'a>,
}

impl<'a> CodingParameters<'a> {
    fn read(reader: &mut Reader<'a>, style: CodingStyle) -> Option<Self> {
        let levels = reader.u8().filter(|&levels| levels <= MAX_LEVELS)?;
        let width = code_block_exponent(reader)?;
        let height = code_block_exponent(reader)?;
        if width + height > MAX_CODE_BLOCK_EXPONENT_SUM {
            return None;
        }
        Some(Self {
            levels,
            code_block_width_exponent: width,
            code_block_height_exponent: height,
            code_block_style: CodeBlockStyle(reader.u8()?),
            transformation: Transformation::from_byte(reader.u8()?)?,
            precincts: Precincts::read(reader, levels, style.precincts())?,
        })
    }
}

/// Table A.18, but with all eight bits taken as the value.
fn code_block_exponent(reader: &mut Reader<'_>) -> Option<u8> {
    let exponent = reader.u8()?.checked_add(2)?;
    (exponent <= MAX_CODE_BLOCK_EXPONENT).then_some(exponent)
}

/// The code-block style byte (Table A.19). Bits 6 and 7 come from other parts
/// of the standard. All values are accepted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct CodeBlockStyle(pub u8);

impl CodeBlockStyle {
    pub(crate) const BYPASS: Self = Self(1);
    pub(crate) const RESET: Self = Self(1 << 1);
    pub(crate) const TERMINATE_EACH_PASS: Self = Self(1 << 2);
    pub(crate) const VERTICALLY_CAUSAL: Self = Self(1 << 3);
    pub(crate) const SEGMENTATION_SYMBOLS: Self = Self(1 << 5);
    #[cfg(test)]
    pub(crate) const HIGH_THROUGHPUT: Self = Self(1 << 6);
    #[cfg(test)]
    pub(crate) const MIXED: Self = Self(1 << 7);

    /// Whether the passes of a Part 1 code-block form one codeword segment,
    /// which takes neither bypass nor a termination of each pass (D.4).
    pub(crate) const fn one_codeword_segment(self) -> bool {
        !self.bypass() && !self.terminate_each_pass()
    }

    const fn bit(self, number: u8) -> bool {
        self.0 & (1 << number) != 0
    }

    /// Bit 0: selective arithmetic coding bypass.
    #[must_use]
    pub(crate) const fn bypass(self) -> bool {
        self.bit(0)
    }

    /// Bit 1: context probabilities are reset after each coding pass.
    #[must_use]
    pub(crate) const fn reset(self) -> bool {
        self.bit(1)
    }

    /// Bit 2: every coding pass is terminated.
    #[must_use]
    pub(crate) const fn terminate_each_pass(self) -> bool {
        self.bit(2)
    }

    /// Bit 3: contexts are vertically causal.
    #[must_use]
    pub(crate) const fn vertically_causal(self) -> bool {
        self.bit(3)
    }

    /// Bit 4: termination is predictable.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn predictable_termination(self) -> bool {
        self.bit(4)
    }

    /// Bit 5: segmentation symbols are used.
    #[must_use]
    pub(crate) const fn segmentation_symbols(self) -> bool {
        self.bit(5)
    }

    /// Bit 6: high-throughput code-blocks.
    #[must_use]
    pub(crate) const fn high_throughput(self) -> bool {
        self.bit(6)
    }

    /// Bit 7: high-throughput and other code-blocks are mixed.
    #[must_use]
    pub(crate) const fn mixed(self) -> bool {
        self.bit(7)
    }
}

impl BitOr for CodeBlockStyle {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// The wavelet transformation (Table A.20).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Transformation {
    /// 0: the 9-7 irreversible filter.
    Irreversible97 = 0,
    /// 1: the 5-3 reversible filter.
    Reversible53 = 1,
}

impl Transformation {
    const fn from_byte(byte: u8) -> Option<Self> {
        match byte {
            0 => Some(Self::Irreversible97),
            1 => Some(Self::Reversible53),
            _ => None,
        }
    }
}

/// The size of the precincts of one resolution level (Table A.21).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Precinct {
    /// `PPx`: a precinct is 2^`PPx` samples wide.
    pub(crate) width_exponent: u8,
    /// `PPy`: a precinct is 2^`PPy` samples high.
    pub(crate) height_exponent: u8,
}

impl Precinct {
    /// The size when the segment gives none (Table A.13).
    pub(crate) const MAXIMUM: Self = Self {
        width_exponent: 15,
        height_exponent: 15,
    };

    const fn from_byte(byte: u8) -> Self {
        Self {
            width_exponent: byte & 0x0F,
            height_exponent: byte >> 4,
        }
    }

    /// Whether the size can be used above resolution level 0.
    const fn is_divisible(self) -> bool {
        self.width_exponent > 0 && self.height_exponent > 0
    }
}

/// The precinct sizes by resolution level, from level 0 (the LL band) up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Precincts<'a> {
    /// The bytes of the segment, if it gives sizes: one for each level.
    signalled: Option<&'a [u8]>,
    count: usize,
}

impl<'a> Precincts<'a> {
    fn read(reader: &mut Reader<'a>, levels: u8, signalled: bool) -> Option<Self> {
        let count = usize::from(levels) + 1;
        if !signalled {
            return Some(Self {
                signalled: None,
                count,
            });
        }
        let bytes = reader.take(count)?;
        let mut above_level_0 = bytes.iter().skip(1);
        above_level_0
            .all(|&byte| Precinct::from_byte(byte).is_divisible())
            .then_some(Self {
                signalled: Some(bytes),
                count,
            })
    }
}

impl View for Precincts<'_> {
    type Item = Precinct;

    fn len(&self) -> usize {
        self.count
    }

    fn get(&self, resolution: usize) -> Option<Precinct> {
        match self.signalled {
            Some(bytes) => bytes.get(resolution).copied().map(Precinct::from_byte),
            None => (resolution < self.count).then_some(Precinct::MAXIMUM),
        }
    }
}
