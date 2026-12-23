// SPDX-License-Identifier: MIT OR Apache-2.0

//! Retained-capacity accounting for reusable encode parameters.

use crate::j2c::encode::precomputed::allocation::{
    encode_params_retained_bytes_with_labels, EncodeParamsRetentionLabels,
};
use crate::j2c::encode::CodestreamHeaderValues;
use crate::EncodeResult;

pub(in crate::j2c::encode) fn encode_params_retained_bytes(
    header_values: &CodestreamHeaderValues,
) -> EncodeResult<usize> {
    encode_params_retained_bytes_with_labels(
        header_values,
        &EncodeParamsRetentionLabels {
            component_samples: "tile component metadata",
            quantization_owners: "tile component quantization vectors",
            quantization_values: "tile component quantization",
            sampling: "tile component sampling",
            roi_shifts: "tile marker ROI shifts",
            precincts: "tile precinct exponents",
        },
    )
}
