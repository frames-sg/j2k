// SPDX-License-Identifier: MIT OR Apache-2.0

//! Decode JPEG into CUDA memory or encode JPEG from device buffers.
//!
//! CPU and single-image `Auto` requests return host buffers. Explicit CUDA
//! requests fail if the device or the requested operation is unavailable.

#![warn(unreachable_pub)]
mod allocation;
mod batch;
mod codec;
mod decoder;
mod encode;
mod error;
mod owned_decode;
mod profile;
mod runtime;
mod session;
mod surface;

#[doc(hidden)]
pub use batch::{CudaJpegBatch, CudaJpegBatchIntoIter};
pub use codec::Codec;
#[cfg(feature = "cuda-runtime")]
pub use codec::CudaJpegDecodeOutputTile;
pub use decoder::Decoder;
pub use encode::{
    encode_jpeg_baseline_batch_from_cuda_buffers, encode_jpeg_baseline_from_cuda_buffer,
    encode_jpeg_lossless_from_cuda_buffer, JpegBaselineCudaEncodeTile, JpegLosslessCudaEncodeTile,
};
pub use error::Error;
pub use j2k_jpeg::{DecoderContext, ScratchPool};
#[cfg(feature = "cuda-runtime")]
pub use owned_decode::CudaJpegChunkedEntropyReport;
#[cfg(feature = "cuda-runtime")]
pub use session::CudaJpegHostMemoryDiagnostics;
pub use session::CudaSession;
#[cfg(feature = "cuda-runtime")]
pub use surface::CudaJpegDecodeProfile;
pub use surface::{CudaJpegDecodePath, CudaSurface, CudaSurfaceStats, Surface};
