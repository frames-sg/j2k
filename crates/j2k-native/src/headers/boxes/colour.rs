// SPDX-License-Identifier: MIT OR Apache-2.0

//! The Colour Specification box (T.800 clause I.5.3.3) and the one field of an
//! ICC profile that matters here.

use super::BoxError;
use crate::headers::reader::Reader;

/// Colour Specification box (Table I.11).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ColourSpecification<'a> {
    /// `PREC`: the precedence. T.800 lets readers ignore it.
    pub(crate) precedence: i8,
    /// `APPROX`: how close the colours are. T.800 lets readers ignore it.
    pub(crate) approximation: u8,
    /// `METH` and the fields that it asks for.
    pub(crate) method: ColourMethod<'a>,
}

impl<'a> ColourSpecification<'a> {
    /// Reads the contents of the box.
    ///
    /// # Errors
    ///
    /// [`BoxError::ColourSpecification`] if a field is cut off or the
    /// enumerated colour space is not known at all.
    pub(crate) fn parse(contents: &'a [u8]) -> Result<Self, BoxError> {
        Self::read(&mut Reader::new(contents)).ok_or(BoxError::ColourSpecification)
    }

    fn read(reader: &mut Reader<'a>) -> Option<Self> {
        let method = reader.u8()?;
        let precedence = i8::from_be_bytes(reader.array()?);
        let approximation = reader.u8()?;
        let method = match method {
            1 => ColourMethod::Enumerated(EnumeratedColour::read(reader)?),
            2 => ColourMethod::Icc(IccProfile(reader.rest())),
            other => ColourMethod::Unknown(other),
        };
        Some(Self {
            precedence,
            approximation,
            method,
        })
    }
}

/// How the colour space is given (Table I.9).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ColourMethod<'a> {
    /// 1: by a number.
    Enumerated(EnumeratedColour),
    /// 2: by an ICC profile, which is the rest of the box and may be empty.
    Icc(IccProfile<'a>),
    /// Any other `METH`. The box is to be ignored.
    Unknown(u8),
}

/// `EnumCS`: Table I.10 of T.800 and those of T.801 Annex M.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EnumeratedColour {
    /// 12.
    Cmyk,
    /// 14, with the parameters of the space.
    CieLab(CieLab),
    /// 16.
    Srgb,
    /// 17.
    Greyscale,
    /// 18.
    Sycc,
    /// 20.
    ESrgb,
    /// 21.
    RommRgb,
    /// A number that T.801 defines but that this codec does not support.
    Unsupported(u32),
}

impl EnumeratedColour {
    fn read(reader: &mut Reader<'_>) -> Option<Self> {
        match reader.u32()? {
            12 => Some(Self::Cmyk),
            14 => Some(Self::CieLab(CieLab::read(reader))),
            16 => Some(Self::Srgb),
            17 => Some(Self::Greyscale),
            18 => Some(Self::Sycc),
            20 => Some(Self::ESrgb),
            21 => Some(Self::RommRgb),
            number @ (0 | 1 | 3 | 4 | 9 | 11 | 13 | 15 | 19 | 22..=26) => {
                Some(Self::Unsupported(number))
            }
            _ => None,
        }
    }

    /// `EnumCS`, the number that stands for the colour space.
    #[must_use]
    pub(crate) const fn number(self) -> u32 {
        match self {
            Self::Cmyk => 12,
            Self::CieLab(_) => 14,
            Self::Srgb => 16,
            Self::Greyscale => 17,
            Self::Sycc => 18,
            Self::ESrgb => 20,
            Self::RommRgb => 21,
            Self::Unsupported(number) => number,
        }
    }
}

/// The parameters of the `CIELab` space (T.801 Annex M). A box can end after
/// any of them; the ones that are not completely there are `None`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CieLab {
    /// `RL`: the range of L*.
    pub(crate) range_l: Option<u32>,
    /// `OL`: the offset of L*.
    pub(crate) offset_l: Option<u32>,
    /// `RA`: the range of a*.
    pub(crate) range_a: Option<u32>,
    /// `OA`: the offset of a*.
    pub(crate) offset_a: Option<u32>,
    /// `RB`: the range of b*.
    pub(crate) range_b: Option<u32>,
    /// `OB`: the offset of b*.
    pub(crate) offset_b: Option<u32>,
    /// `IL`: the illuminant.
    pub(crate) illuminant: Option<u32>,
}

impl CieLab {
    fn read(reader: &mut Reader<'_>) -> Self {
        // A field that does not fit is not consumed, but nothing shorter
        // follows, so all later ones are absent too.
        Self {
            range_l: reader.u32(),
            offset_l: reader.u32(),
            range_a: reader.u32(),
            offset_a: reader.u32(),
            range_b: reader.u32(),
            offset_b: reader.u32(),
            illuminant: reader.u32(),
        }
    }
}

/// An ICC profile, not checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IccProfile<'a>(pub &'a [u8]);

impl IccProfile<'_> {
    /// The number of components of the colour space that the profile header
    /// names in bytes 16 to 19. `None` if the profile is shorter or the colour
    /// space is another one.
    #[must_use]
    pub(crate) fn component_count(&self) -> Option<u8> {
        let signature: &[u8; 4] = self.0.get(16..)?.first_chunk()?;
        match signature {
            b"GRAY" | b"1CLR" => Some(1),
            b"XYZ " | b"Lab " | b"Luv " | b"YCbr" | b"Yxy " | b"LMS " | b"RGB " | b"HSV "
            | b"HLS " | b"CMY " | b"3CLR" => Some(3),
            b"CMYK" | b"4CLR" => Some(4),
            _ => None,
        }
    }
}
