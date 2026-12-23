//! The headers of a codestream (T.800 Annex A).

pub(crate) mod allocation;
mod auxiliary;
mod coding;
mod header;
pub(crate) mod markers;
mod model;
mod progression;
mod quantization;
mod read;
mod size;
mod validation;

#[cfg(test)]
pub(crate) use auxiliary::decode_packet_lengths;
pub(crate) use auxiliary::{
    declared_segment, marker_segment_payload, plt_marker, rgn_marker, skip_marker_segment,
};
pub(crate) use coding::{coc_marker, cod_marker};
pub(crate) use header::{
    apply_reduction_to_size, read_header, read_main_header_segments, MainHeaderPosition,
    MainHeaderSegments, MainHeaderUse,
};
#[cfg(test)]
pub(crate) use model::FORCE_EXACT_INTEGER_DECODE;
pub(crate) use model::{every_component_is_reversible, unsigned_level_shift_for_precision};
pub(crate) use model::{
    CodeBlockStyle, CodingDefaults, ComponentCoding, ComponentParameters, ComponentQuantization,
    ImageAndTileGrid, MainHeader, PacketLengthSegment, PpmHeaderStretch, PpmPayload,
    ProgressionChange, ProgressionOrder, QuantizationStyle, SegmentFailure, SizComponent, StepSize,
    Transformation, WaveletAndBlockParameters,
};
pub(crate) use progression::poc_marker;
pub(crate) use quantization::{qcc_marker, qcd_marker};
pub(crate) use read::read_segment;

#[cfg(test)]
mod tests;
