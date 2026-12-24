// SPDX-License-Identifier: MIT OR Apache-2.0

//! The Colour Specification box (T.800 I.5.3.3) as the decoder keeps it.

use alloc::vec::Vec;

use crate::error::{FormatError, Result};
use crate::headers::boxes::{ColourMethod, ColourSpecification};
use crate::jp2::allocation::Jp2AllocationBudget;
use crate::jp2::Jp2BoxContents;
use crate::DecodeError;

pub(crate) use crate::headers::boxes::{CieLab, EnumeratedColour};

/// One Colour Specification box.
#[derive(Debug)]
pub(crate) struct KeptColourSpecification {
    /// `METH`.
    pub(crate) method: u8,
    /// `EnumCS`, if the method is enumerated.
    pub(crate) enumerated_space: Option<u32>,
    pub(crate) colour_space: ColourSpace,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ColourSpace {
    Enumerated(EnumeratedColour),
    Icc(Vec<u8>),
    Unknown,
}

/// Append the colour specification of the box, for which `boxes` has room. An
/// unsupported colour space is an error only in the first one, which decides
/// about the colours; the others are kept as metadata.
pub(super) fn parse(
    boxes: &mut Jp2BoxContents,
    contents: &[u8],
    budget: &mut Jp2AllocationBudget,
) -> Result<()> {
    let specifications = &mut boxes.colour_specifications;
    let (method, enumerated_value, color_space) = match ColourSpecification::parse(contents)?.method
    {
        ColourMethod::Enumerated(EnumeratedColour::Unsupported(_)) if specifications.is_empty() => {
            return Err(FormatError::Unsupported.into());
        }
        ColourMethod::Enumerated(colour) => {
            (1, Some(colour.number()), ColourSpace::Enumerated(colour))
        }
        ColourMethod::Icc(profile) => {
            let copy = budget.try_copy_bytes(profile.0, "JP2 ICC profile")?;
            (2, None, ColourSpace::Icc(copy))
        }
        ColourMethod::Unknown(method) => (method, None, ColourSpace::Unknown),
    };
    if specifications.len() == specifications.capacity() {
        return Err(DecodeError::AllocationTooLarge {
            what: "JP2 COLR metadata plan",
            requested: usize::MAX,
            cap: crate::DEFAULT_MAX_DECODE_BYTES,
        });
    }
    specifications.push(KeptColourSpecification {
        method,
        enumerated_space: enumerated_value,
        colour_space: color_space,
    });
    Ok(())
}
