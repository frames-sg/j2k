//! Read and decode a JPEG2000 codestream, as described in Annex A.

pub(crate) mod allocation;
mod auxiliary;
mod coding;
mod header;
pub(crate) mod markers;
mod model;
mod progression;
mod quantization;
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
pub(crate) use model::{
    component_index_bytes, every_component_is_reversible, unsigned_level_shift_for_precision,
};
pub(crate) use model::{
    CodeBlockStyle, CodingStyleComponent, CodingStyleDefault, CodingStyleFlags,
    CodingStyleParameters, ComponentInfo, ComponentSizeInfo, Header, PacketLengthMarker,
    PpmMarkerData, PpmPacket, ProgressionChange, ProgressionOrder, QuantizationInfo,
    QuantizationStyle, RgnMarkerData, SegmentFailure, SizeData, StepSize, WaveletTransform,
};
pub(crate) use progression::poc_marker;
pub(crate) use quantization::{qcc_marker, qcd_marker};

#[cfg(test)]
mod tests;
