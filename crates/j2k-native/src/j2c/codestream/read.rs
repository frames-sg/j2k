// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::error::{DecodeError, MarkerError, Result, TileError, ValidationError};
use crate::headers::segments::{Parsed, SegmentError};
use crate::reader::BitCursor;

/// Starts at the length field. Advances by the bytes `parse` used and leaves
/// `reader` in place on error.
pub(crate) fn read_segment<'a, T>(
    reader: &mut BitCursor<'a>,
    parse: impl FnOnce(&'a [u8]) -> core::result::Result<Parsed<T>, SegmentError>,
) -> Result<T> {
    let Parsed { segment, used } = parse(reader.remaining_bytes().unwrap_or_default())?;
    reader.pass_over(used).ok_or(SegmentError::Uninterpreted)?;
    Ok(segment)
}

impl From<SegmentError> for DecodeError {
    fn from(error: SegmentError) -> Self {
        let marker = match error {
            SegmentError::Dimensions => return ValidationError::InvalidDimensions.into(),
            SegmentError::Components => return ValidationError::InvalidComponentMetadata.into(),
            SegmentError::TooManyComponents => return ValidationError::TooManyChannels.into(),
            SegmentError::TileOffsets => return TileError::InvalidOffsets.into(),
            SegmentError::TooManyTiles => return ValidationError::TooManyTiles.into(),
            SegmentError::NoSteps => return ValidationError::MissingPrecinctExponents.into(),
            SegmentError::TooFewSteps => return ValidationError::InsufficientExponents.into(),
            SegmentError::MissingStep => return ValidationError::MissingStepSize.into(),
            SegmentError::DerivedExponent => return ValidationError::InvalidExponents.into(),
            SegmentError::Uninterpreted => return MarkerError::Invalid.into(),
            SegmentError::Sot => "SOT",
            SegmentError::Truncated => "SIZ",
            SegmentError::Cod => "COD",
            SegmentError::Coc => "COC",
            SegmentError::Qcd => "QCD",
            SegmentError::Qcc => "QCC",
            SegmentError::Rgn => "RGN",
            SegmentError::Poc => "POC",
            SegmentError::Ppm => "PPM",
            SegmentError::Crg => "CRG",
        };
        MarkerError::ParseFailure(marker).into()
    }
}
