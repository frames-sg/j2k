// SPDX-License-Identifier: MIT OR Apache-2.0

//! JP2 boxes (T.800 Annex I). Types other than [`BoxReader`] parse
//! [`Jp2Box::contents`].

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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum BoxError {
    CutOff {
        part: BoxPart,
        /// Where the box starts for `LBox` and `TBox`, otherwise where the
        /// part starts.
        offset: usize,
    },
    ReservedLength,
    ExtendedLength,
    LengthTooLarge,
    Signature,
    FileType,
    ImageHeader,
    BitsPerComponent,
    ColourSpecification,
    Palette,
    ComponentMapping,
    ChannelDefinition,
}

/// The parts of a box (Figure I.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum BoxPart {
    Length,
    Type,
    ExtendedLength,
    Contents,
}
