// SPDX-License-Identifier: MIT OR Apache-2.0

//! Decode JPEG 2000 and HTJ2K to NVIDIA GPU memory.
//!
//! CPU requests return host buffers. `Auto` selects CUDA for workloads listed
//! by its routing policy. Explicit CUDA requests support 5/3 and 9/7 within
//! the image and code-block limits. They fail on unsupported inputs. Use the
//! CPU staging APIs to upload a CPU decode.
//!
//! Encoding from CUDA buffers requires HTJ2K and external validation.

#![deny(missing_docs)]
#![warn(unreachable_pub)]
mod allocation;
mod batch;
mod codec;
mod decoder;
#[cfg(any(feature = "cuda-runtime", test))]
mod direct_plan;
mod encode;
mod error;
mod generated;
mod profile;
mod routing;
mod runtime;
mod session;
mod surface;

pub use batch::{
    CudaBatchDecodeResult, CudaBatchDecoder, CudaBatchError, CudaBatchGroup, CudaBatchGroupError,
};
#[cfg(feature = "cuda-runtime")]
pub use batch::{
    CudaExternalBatchGroup, CudaExternalBatchTryFinish, CudaResidentBatchBuffer,
    SubmittedCudaExternalBatch, SubmittedCudaResidentBatch,
};
pub use codec::Codec;
pub use decoder::J2kDecoder;
#[cfg(feature = "cuda-runtime")]
pub(crate) use direct_plan::{
    CudaHtj2kBandId, CudaHtj2kCodeBlock, CudaHtj2kDecodePlan, CudaHtj2kIdwtStep, CudaHtj2kRect,
    CudaHtj2kStoreStep, CudaHtj2kTransform,
};
pub use encode::{
    encode_j2k_lossless_with_cuda, encode_j2k_lossless_with_cuda_and_profile,
    CudaEncodeFallbackReason, CudaEncodeStageAccelerator, CudaEncodeStageTimings,
    CudaLosslessEncodeResult, CudaLosslessEncoder,
};
#[cfg(feature = "cuda-runtime")]
pub use encode::{
    encode_lossless_from_cuda_buffer, encode_lossless_from_cuda_buffer_to_cuda_buffer,
    encode_lossless_from_cuda_buffer_to_cuda_buffer_with_report,
    encode_lossless_from_cuda_buffer_with_report, encode_lossless_from_cuda_buffers,
    encode_lossless_from_cuda_buffers_to_cuda_buffers,
    encode_lossless_from_cuda_buffers_to_cuda_buffers_with_report,
    encode_lossless_from_cuda_buffers_with_report, submit_lossless_from_cuda_buffer,
    submit_lossless_from_cuda_buffers, CudaEncodedJ2k, CudaEncodedJ2kMetadata,
    CudaLosslessBufferEncodeOutcome, CudaLosslessEncodeOutcome, CudaLosslessEncodeResidency,
    CudaLosslessEncodeTile, CudaResidentCodestreamBuffer, SubmittedJ2kLosslessCudaEncode,
    SubmittedJ2kLosslessCudaEncodeBatch,
};
pub use error::{Error, NativeBackendError};
pub use j2k::{J2kContext, J2kScratchPool};
pub use profile::{
    CudaHtj2kDecodeProfileDetail, CudaHtj2kEncodeProfileReport, CudaHtj2kProfileReport,
};
pub use session::CudaSession;
#[cfg(feature = "cuda-runtime")]
pub use session::{CudaDecodePoolDiagnostics, CudaDecodePoolSnapshot, CudaSessionDiagnostics};
pub use surface::{CudaSurface, CudaSurfaceStats, Surface, SurfaceResidency};
