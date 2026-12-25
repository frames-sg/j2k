// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AutoRoutingManifest {
    pub schema_version: u32,
    pub corpus: String,
    pub source_url: String,
    pub cases: Vec<AutoRoutingManifestCase>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AutoRoutingManifestCase {
    pub id: String,
    pub path: String,
    pub kind: AutoRoutingWorkloadKind,
    pub codec: Option<AutoRoutingCodec>,
    pub container: Option<AutoRoutingContainer>,
    pub pixel_format: AutoRoutingPixelFormat,
    pub sha256: String,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum AutoRoutingCodec {
    #[serde(rename = "jpeg-2000-part-1")]
    Jpeg2000Part1,
    #[serde(rename = "htj2k-part-15")]
    Htj2kPart15,
}

impl AutoRoutingCodec {
    #[must_use]
    pub const fn is_high_throughput(self) -> bool {
        matches!(self, Self::Htj2kPart15)
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum AutoRoutingContainer {
    Codestream,
    Jp2,
    Jph,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum AutoRoutingWorkloadKind {
    Decode,
    Encode,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum AutoRoutingPixelFormat {
    Gray8,
    Rgb8,
}

#[derive(Clone, Debug)]
pub struct AutoRoutingWorkload {
    pub id: String,
    pub path: PathBuf,
    pub kind: AutoRoutingWorkloadKind,
    pub codec: AutoRoutingCodec,
    pub container: AutoRoutingContainer,
    pub pixel_format: AutoRoutingPixelFormat,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct AutoRoutingWorkloadSet {
    pub manifest: AutoRoutingManifest,
    pub manifest_sha256: String,
    pub workloads: Vec<AutoRoutingWorkload>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AutoRoutingPnm {
    pub id: String,
    pub codec: AutoRoutingCodec,
    pub pixels: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub components: u16,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum AutoRoutingBackend {
    Cuda,
    Metal,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AutoRoutingPlatform {
    pub os: String,
    pub arch: String,
    pub hardware: String,
    pub driver: String,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum AutoRoutingOperation {
    FullDecode,
    RoiDecode,
    ScaledDecode,
    BatchDecode,
    LosslessEncode,
    LossyEncode,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum AutoRoutingExecution {
    Cpu,
    Hybrid,
    DeviceNative,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AutoRoutingRoute {
    pub criterion_id: String,
    pub execution: AutoRoutingExecution,
    pub output_sha256: String,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AutoRoutingCell {
    pub id: String,
    pub operation: AutoRoutingOperation,
    pub source: String,
    pub workload: String,
    pub cpu: AutoRoutingRoute,
    pub hybrid: AutoRoutingRoute,
    pub strict_device_supported: bool,
    pub strict_device: Option<AutoRoutingRoute>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AutoRoutingEvidence {
    pub schema_version: u32,
    pub candidate_sha: String,
    pub backend: AutoRoutingBackend,
    pub platform: AutoRoutingPlatform,
    pub external_manifest_sha256: String,
    pub external_case_count: usize,
    pub cells: Vec<AutoRoutingCell>,
}
