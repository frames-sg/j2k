// SPDX-License-Identifier: MIT OR Apache-2.0

//! The boxes of the JP2 file format (T.800 Annex I).
//!
//! [`BoxReader`] walks through the boxes of a file or of a superbox. The other
//! types read the contents of one box, that is, [`Jp2Box::contents`].

mod channels;
mod colour;
mod file_type;
mod image_header;
mod palette;
mod structure;

pub(crate) use channels::{
    Association, ChannelDefinition, ChannelDefinitions, ChannelKind, ChannelMapping,
    ChannelMappings, MappingKind,
};
pub(crate) use colour::{CieLab, ColourMethod, ColourSpecification, EnumeratedColour, IccProfile};
pub(crate) use file_type::{check_signature, FileFormat};
pub(crate) use image_header::{BitsPerComponent, ImageHeader};
pub(crate) use palette::Palette;
pub(crate) use structure::{BoxReader, BoxType, Jp2Box};

/// What is wrong with a box.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum BoxError {
    /// The data end inside a box.
    CutOff {
        /// What is not completely there.
        part: BoxPart,
        /// Where the box starts for `LBox` and `TBox`, otherwise where the
        /// part starts.
        offset: usize,
    },
    /// `LBox` is one of the reserved values 2 to 7.
    ReservedLength,
    /// `XLBox` is below 16, the size of the box header.
    ExtendedLength,
    /// `XLBox` does not fit a `usize`.
    LengthTooLarge,
    /// JPEG 2000 Signature box: the contents are not `0D 0A 87 0A`.
    Signature,
    /// File Type box: shorter than 8 bytes.
    FileType,
    /// Image Header box: any fault.
    ImageHeader,
    /// Bits Per Component box: any fault.
    BitsPerComponent,
    /// Colour Specification box: any fault.
    ColourSpecification,
    /// Palette box: any fault.
    Palette,
    /// Component Mapping box: any fault.
    ComponentMapping,
    /// Channel Definition box: any fault.
    ChannelDefinition,
}

/// The parts of a box (Figure I.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum BoxPart {
    /// `LBox`, the length.
    Length,
    /// `TBox`, the type.
    Type,
    /// `XLBox`, the extended length.
    ExtendedLength,
    /// `DBox`, the contents.
    Contents,
}
