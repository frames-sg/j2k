// SPDX-License-Identifier: MIT OR Apache-2.0

//! Replication of a subsampled component plane onto a larger grid.

use crate::{
    bytes::expand_sampled_plane_job_as_bytes,
    error::CudaError,
    execution::{CudaExecutionStats, CudaPooledKernelOutput},
    memory::{checked_image_words, pooled_device_buffer, CudaBufferPool, CudaDeviceBuffer},
};

use super::super::types::CudaJ2kExpandSampledPlaneJob;
use super::validation::validate_store_buffer_context;

pub(super) const EXPAND_SAMPLING_INVALID: &str =
    "J2K sampled-plane expansion needs sampling factors of at least one";
pub(super) const EXPAND_OUTPUT_EMPTY: &str = "J2K sampled-plane expansion needs a non-empty output";
pub(super) const EXPAND_POOL_CONTEXT_MISMATCH: &str =
    "J2K sampled-plane expansion pool must belong to the launch context";

/// The output plane of a validated expansion.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ExpandSampledPlaneLayout {
    pub(super) output_samples: usize,
    pub(super) output_bytes: usize,
}

fn invalid(message: &'static str) -> CudaError {
    CudaError::InvalidArgument {
        message: message.to_string(),
    }
}

/// Check that the kernel's 32-bit positions and indices cannot wrap and that
/// it reads only inside an input plane of `input_bytes`.
pub(super) fn validate_expand_sampled_plane(
    input_bytes: usize,
    job: &CudaJ2kExpandSampledPlaneJob,
) -> Result<ExpandSampledPlaneLayout, CudaError> {
    if job.sampling_x == 0 || job.sampling_y == 0 {
        return Err(invalid(EXPAND_SAMPLING_INVALID));
    }
    if job.output_width == 0 || job.output_height == 0 {
        return Err(invalid(EXPAND_OUTPUT_EMPTY));
    }
    let too_large = |width, height| CudaError::ImageTooLarge {
        width,
        height,
        channels: 1,
    };
    let output_samples = checked_image_words(job.output_width, job.output_height, 1)?;
    let input_samples = checked_image_words(job.input_width, job.input_height, 1)?;
    if u32::try_from(output_samples).is_err()
        || job.output_width.checked_add(job.offset_x).is_none()
        || job.output_height.checked_add(job.offset_y).is_none()
    {
        return Err(too_large(job.output_width, job.output_height));
    }
    if u32::try_from(input_samples).is_err() {
        return Err(too_large(job.input_width, job.input_height));
    }
    let required_bytes = input_samples
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or(CudaError::LengthTooLarge { len: usize::MAX })?;
    if required_bytes > input_bytes {
        return Err(CudaError::LengthTooLarge {
            len: required_bytes,
        });
    }
    let output_bytes = output_samples
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or(CudaError::LengthTooLarge { len: usize::MAX })?;
    Ok(ExpandSampledPlaneLayout {
        output_samples,
        output_bytes,
    })
}

impl crate::J2kCudaEngine<'_> {
    /// Replicate a subsampled device f32 component plane onto the grid `job`
    /// describes, into a plane taken from `pool`.
    #[doc(hidden)]
    pub fn j2k_expand_sampled_plane_device_with_pool(
        &self,
        input: &CudaDeviceBuffer,
        job: CudaJ2kExpandSampledPlaneJob,
        pool: &CudaBufferPool,
    ) -> Result<CudaPooledKernelOutput, CudaError> {
        validate_store_buffer_context(self.context, [input])?;
        if !pool.is_owned_by(self.context) {
            return Err(invalid(EXPAND_POOL_CONTEXT_MISMATCH));
        }
        let layout = validate_expand_sampled_plane(input.byte_len(), &job)?;
        let output = pool.take(layout.output_bytes)?;
        let job_buffer = self.upload(expand_sampled_plane_job_as_bytes(&job))?;
        self.launch_j2k_expand_sampled_plane(
            input,
            pooled_device_buffer(&output)?,
            &job_buffer,
            layout.output_samples,
        )?;
        Ok(CudaPooledKernelOutput {
            buffer: output,
            execution: CudaExecutionStats::new(1, 0, 1, false),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{
        validate_expand_sampled_plane, ExpandSampledPlaneLayout, EXPAND_OUTPUT_EMPTY,
        EXPAND_SAMPLING_INVALID,
    };
    use crate::{CudaError, CudaJ2kExpandSampledPlaneJob};

    /// A 3x2 plane replicated by (2, 2) onto a 5x4 grid.
    fn job() -> CudaJ2kExpandSampledPlaneJob {
        CudaJ2kExpandSampledPlaneJob {
            input_width: 3,
            input_height: 2,
            input_x: 0,
            input_y: 0,
            output_width: 5,
            output_height: 4,
            offset_x: 0,
            offset_y: 0,
            sampling_x: 2,
            sampling_y: 2,
            fill: 0.0,
        }
    }

    fn invalid_message(result: Result<ExpandSampledPlaneLayout, CudaError>) -> String {
        match result {
            Err(CudaError::InvalidArgument { message }) => message,
            other => panic!("expected an invalid argument, got {other:?}"),
        }
    }

    #[test]
    fn a_valid_expansion_reports_its_output_plane() {
        assert_eq!(
            validate_expand_sampled_plane(24, &job()).expect("valid expansion"),
            ExpandSampledPlaneLayout {
                output_samples: 20,
                output_bytes: 80,
            }
        );
        // An empty input plane is valid: every output sample takes the fill.
        let empty_input = CudaJ2kExpandSampledPlaneJob {
            input_width: 0,
            ..job()
        };
        assert!(validate_expand_sampled_plane(0, &empty_input).is_ok());
    }

    #[test]
    fn sampling_factors_and_the_output_must_not_be_zero() {
        for zero_sampling in [
            CudaJ2kExpandSampledPlaneJob {
                sampling_x: 0,
                ..job()
            },
            CudaJ2kExpandSampledPlaneJob {
                sampling_y: 0,
                ..job()
            },
        ] {
            assert_eq!(
                invalid_message(validate_expand_sampled_plane(24, &zero_sampling)),
                EXPAND_SAMPLING_INVALID
            );
        }
        for empty_output in [
            CudaJ2kExpandSampledPlaneJob {
                output_width: 0,
                ..job()
            },
            CudaJ2kExpandSampledPlaneJob {
                output_height: 0,
                ..job()
            },
        ] {
            assert_eq!(
                invalid_message(validate_expand_sampled_plane(24, &empty_output)),
                EXPAND_OUTPUT_EMPTY
            );
        }
    }

    #[test]
    fn the_input_plane_must_hold_the_samples_the_job_names() {
        assert!(matches!(
            validate_expand_sampled_plane(23, &job()),
            Err(CudaError::LengthTooLarge { len: 24 })
        ));
    }

    #[test]
    fn positions_and_indices_must_fit_32_bits() {
        for wraps in [
            // Output sample count.
            CudaJ2kExpandSampledPlaneJob {
                output_width: 1 << 16,
                output_height: 1 << 16,
                ..job()
            },
            // Reference-grid position of the last column and of the last row.
            CudaJ2kExpandSampledPlaneJob {
                offset_x: u32::MAX - 4,
                ..job()
            },
            CudaJ2kExpandSampledPlaneJob {
                offset_y: u32::MAX - 3,
                ..job()
            },
            // Input sample index.
            CudaJ2kExpandSampledPlaneJob {
                input_width: 1 << 16,
                input_height: 1 << 16,
                ..job()
            },
        ] {
            assert!(matches!(
                validate_expand_sampled_plane(usize::MAX, &wraps),
                Err(CudaError::ImageTooLarge { .. })
            ));
        }
        // The largest offsets that keep every position in range.
        let edge = CudaJ2kExpandSampledPlaneJob {
            offset_x: u32::MAX - 5,
            offset_y: u32::MAX - 4,
            ..job()
        };
        assert!(validate_expand_sampled_plane(24, &edge).is_ok());
    }
}
