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
pub(crate) use coding::{coc_marker, cod_marker, code_block_exponents_are_valid, MAX_LAYER_COUNT};
pub(crate) use header::{apply_reduction_to_size, read_header};
#[cfg(test)]
pub(crate) use model::FORCE_EXACT_INTEGER_DECODE;
pub(crate) use model::{component_index_bytes, unsigned_level_shift_for_precision};
pub(crate) use model::{
    CodeBlockStyle, CodingStyleComponent, CodingStyleDefault, CodingStyleFlags,
    CodingStyleParameters, ComponentInfo, ComponentSizeInfo, Header, PacketLengthMarker,
    PpmMarkerData, PpmPacket, ProgressionChange, ProgressionOrder, QuantizationInfo,
    QuantizationStyle, RgnMarkerData, SizeData, StepSize, WaveletTransform,
};
pub(crate) use progression::poc_marker;
pub(crate) use quantization::{qcc_marker, qcd_marker};

#[cfg(test)]
mod tests;
