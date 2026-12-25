// SPDX-License-Identifier: MIT OR Apache-2.0

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum EncoderIut {
    Cpu,
    Cuda,
    Metal,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum EncoderMode {
    Lossless,
    Lossy,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum EncoderOperation {
    Encode,
    Recode,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum EncoderBlockCoding {
    Classic,
    HighThroughput,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum EncoderReferenceDecoder {
    #[default]
    OpenJpeg,
    /// Pinned `OpenHTJ2K` interoperability decoder for HT features `OpenJPEG` rejects.
    OpenHtj2k,
}

impl EncoderReferenceDecoder {
    #[expect(
        clippy::trivially_copy_pass_by_ref,
        reason = "serde skip_serializing_if requires a borrowed field predicate"
    )]
    fn is_openjpeg(value: &Self) -> bool {
        *value == Self::OpenJpeg
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum EncoderPayload {
    Codestream,
    Jp2,
    Jph,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum EncoderPairwiseScope {
    Part1,
    Part15,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum EncoderProgression {
    Lrcp,
    Rlcp,
    Rpcl,
    Pcrl,
    Cprl,
}

/// Marker listed in T.803 Table F.1.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum EncoderMarker {
    Soc,
    Cap,
    Prf,
    Cpf,
    Sot,
    Sod,
    Eoc,
    Siz,
    Cod,
    Coc,
    Rgn,
    Qcd,
    Qcc,
    Poc,
    Tlm,
    Plm,
    Plt,
    Ppm,
    Ppt,
    Sop,
    Eph,
    Crg,
    Com,
}

pub(super) const TABLE_F1_MARKERS: [EncoderMarker; 23] = [
    EncoderMarker::Soc,
    EncoderMarker::Cap,
    EncoderMarker::Prf,
    EncoderMarker::Cpf,
    EncoderMarker::Sot,
    EncoderMarker::Sod,
    EncoderMarker::Eoc,
    EncoderMarker::Siz,
    EncoderMarker::Cod,
    EncoderMarker::Coc,
    EncoderMarker::Rgn,
    EncoderMarker::Qcd,
    EncoderMarker::Qcc,
    EncoderMarker::Poc,
    EncoderMarker::Tlm,
    EncoderMarker::Plm,
    EncoderMarker::Plt,
    EncoderMarker::Ppm,
    EncoderMarker::Ppt,
    EncoderMarker::Sop,
    EncoderMarker::Eph,
    EncoderMarker::Crg,
    EncoderMarker::Com,
];

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum EncoderInputKind {
    #[default]
    Interleaved,
    ComponentPlanes,
    TypedComponentPlanes,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum EncoderPattern {
    #[default]
    Gradient,
    Checkerboard,
    DeterministicNoise,
    Impulse,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "kind", content = "value", rename_all = "kebab-case")]
pub(crate) enum EncoderRateTarget {
    BitsPerPixel(f64),
    Bytes(u64),
    PsnrDb(f64),
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct EncoderRoi {
    pub(crate) component: u16,
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) shift: u8,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EncoderCase {
    pub id: String,
    pub iuts: Vec<EncoderIut>,
    #[serde(default, skip_serializing_if = "EncoderReferenceDecoder::is_openjpeg")]
    pub reference_decoder: EncoderReferenceDecoder,
    pub mode: EncoderMode,
    pub operation: EncoderOperation,
    pub block_coding: EncoderBlockCoding,
    pub payload: EncoderPayload,
    #[serde(default)]
    pub source_payload: Option<EncoderPayload>,
    #[serde(default)]
    pub(crate) input: EncoderInputKind,
    pub width: u32,
    pub height: u32,
    pub components: u16,
    pub bit_depth: u8,
    pub signed: bool,
    #[serde(default)]
    pub(crate) pattern: EncoderPattern,
    #[serde(default)]
    pub(crate) sampling: Vec<[u8; 2]>,
    #[serde(default)]
    pub(crate) component_bit_depths: Vec<u8>,
    #[serde(default)]
    pub(crate) component_signedness: Vec<bool>,
    pub progression: EncoderProgression,
    pub decomposition_levels: u8,
    #[serde(default = "one_quality_layer")]
    pub(crate) lossless_quality_layers: u8,
    #[serde(default)]
    pub(crate) lossy_rate_target: Option<EncoderRateTarget>,
    #[serde(default)]
    pub(crate) lossy_quality_layers: Vec<EncoderRateTarget>,
    #[serde(default)]
    pub(crate) minimum_psnr_db: Option<f64>,
    #[serde(default)]
    pub(crate) maximum_rate_overshoot_percent: Option<f64>,
    #[serde(default)]
    pub(crate) tile_size: Option<[u32; 2]>,
    #[serde(default)]
    pub(crate) tile_part_packet_limit: Option<u16>,
    #[serde(default)]
    pub(crate) precinct_exponents: Vec<[u8; 2]>,
    #[serde(default)]
    pub(crate) roi: Option<EncoderRoi>,
    #[serde(default)]
    pub markers: Vec<EncoderMarker>,
    #[serde(default)]
    pub(crate) pairwise_scope: Option<EncoderPairwiseScope>,
}

const fn one_quality_layer() -> u8 {
    1
}
