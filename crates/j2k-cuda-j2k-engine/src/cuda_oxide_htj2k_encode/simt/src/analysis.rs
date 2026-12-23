// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{J2kHtEncodeJob, J2kHtEncodeMultiInputJob, J2kHtEncodeParams};

#[inline(always)]
pub(super) fn params_from_job(job: J2kHtEncodeJob) -> J2kHtEncodeParams {
    J2kHtEncodeParams {
        width: job.width,
        height: job.height,
        coefficient_stride: job.coefficient_stride,
        total_bitplanes: job.total_bitplanes,
        output_capacity: job.output_capacity,
        target_coding_passes: job.target_coding_passes,
    }
}

#[inline(always)]
pub(super) fn params_from_multi_job(job: J2kHtEncodeMultiInputJob) -> J2kHtEncodeParams {
    J2kHtEncodeParams {
        width: job.width,
        height: job.height,
        coefficient_stride: job.coefficient_stride,
        total_bitplanes: job.total_bitplanes,
        output_capacity: job.output_capacity,
        target_coding_passes: job.target_coding_passes,
    }
}
