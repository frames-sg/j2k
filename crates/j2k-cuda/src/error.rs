// SPDX-License-Identifier: MIT OR Apache-2.0

mod native_source;

use j2k::J2kError;
use j2k_core::{
    adapter_error_is_buffer_error, adapter_error_is_not_implemented, adapter_error_is_truncated,
    adapter_error_is_unsupported, AdapterErrorKind, AdapterErrorParts, BackendRequest, BufferError,
    CodecError,
};
use j2k_native::DecodeError as NativeDecodeError;

pub use native_source::NativeBackendError;

#[cfg(feature = "cuda-runtime")]
// Mirrors STATUS_FAILED in classic decode and HT_STATUS_FAIL in HT decode.
const TIER1_STATUS_FAIL: u32 = 1;

/// Error returned by the CUDA JPEG 2000 adapter.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// CPU JPEG 2000 decode failed.
    #[error(transparent)]
    Decode(#[from] J2kError),
    /// Native decoder failure produced while preparing CUDA-resident work.
    #[error("{context}: {source}")]
    NativeDecode {
        /// Stable adapter operation context.
        context: &'static str,
        /// Concrete native decoder failure.
        #[source]
        source: NativeBackendError,
    },
    /// Caller-owned output buffers were invalid.
    #[error(transparent)]
    Buffer(#[from] BufferError),
    /// A host-side allocation needed by the adapter could not be reserved.
    #[error("host allocation failed for {what}: {bytes} bytes")]
    HostAllocationFailed {
        /// Requested allocation size in bytes.
        bytes: usize,
        /// Logical allocation purpose.
        what: &'static str,
    },
    /// Allocator-reported host capacity exceeds the codec phase budget.
    #[error(
        "host allocation capacity for {what} is too large: requested {requested} bytes, cap {cap} bytes"
    )]
    HostAllocationTooLarge {
        /// Aggregate allocator-reported byte capacity.
        requested: usize,
        /// Maximum permitted simultaneously live host bytes.
        cap: usize,
        /// Logical phase or owner graph.
        what: &'static str,
    },
    /// Bounded HTJ2K GPU job planning rejected one source job.
    #[error(transparent)]
    HtJobChunkPlan(#[from] j2k_core::HtGpuJobChunkPlanError),
    /// Backend request is unsupported by this adapter.
    #[error("backend request {request:?} is not supported by j2k-cuda")]
    UnsupportedBackend {
        /// Requested backend.
        request: BackendRequest,
    },
    /// CUDA request is unsupported by the strict CUDA adapter contract.
    #[error("unsupported CUDA request: {reason}")]
    UnsupportedCudaRequest {
        /// Human-readable rejection reason.
        reason: &'static str,
    },
    /// CUDA runtime or device is unavailable.
    #[error("CUDA is unavailable on this host")]
    CudaUnavailable,
    #[cfg(feature = "cuda-runtime")]
    /// CUDA runtime returned an error.
    #[error("CUDA runtime error: {source}")]
    CudaRuntime {
        /// Typed runtime failure, including nested completion or resource-release errors.
        #[source]
        source: j2k_cuda_runtime::CudaError,
    },
    #[cfg(feature = "cuda-runtime")]
    /// A classic JPEG 2000 or HTJ2K tier-1 descriptor failed during GPU execution.
    #[error(
        "CUDA tier-1 source {source_index} job {original_job_index} failed during device execution: {source}"
    )]
    CudaTier1JobFailed {
        /// Original caller input index that owns the failed job.
        source_index: usize,
        /// Stable job index before pass-bucket ordering and chunk splitting.
        original_job_index: usize,
        /// Indexed CUDA kernel failure.
        #[source]
        source: j2k_cuda_runtime::CudaError,
    },
    #[cfg(feature = "cuda-runtime")]
    /// A CUDA operation failed and the required resource cleanup also failed.
    #[error("CUDA operation failed ({primary}); CUDA cleanup also failed ({cleanup})")]
    CudaCleanupFailed {
        /// Error returned by the original operation.
        primary: Box<Self>,
        /// Error returned while synchronizing or releasing queued resources.
        cleanup: Box<Self>,
    },
}

impl From<j2k_core::HostPhaseError> for Error {
    fn from(error: j2k_core::HostPhaseError) -> Self {
        match error {
            j2k_core::HostPhaseError::AllocationFailed {
                requested_bytes,
                what,
            } => Self::HostAllocationFailed {
                bytes: requested_bytes,
                what,
            },
            j2k_core::HostPhaseError::LimitExceeded {
                requested_bytes,
                cap_bytes,
                what,
            } => Self::HostAllocationTooLarge {
                requested: requested_bytes,
                cap: cap_bytes,
                what,
            },
        }
    }
}

impl Error {
    pub(crate) const fn capability_rejected(rejection: j2k_core::CapabilityRejection) -> Self {
        Self::UnsupportedCudaRequest {
            reason: rejection.reason(),
        }
    }

    #[cfg(feature = "cuda-runtime")]
    pub(crate) fn is_host_planning_limit(&self) -> bool {
        matches!(self, Self::HostAllocationTooLarge { .. })
            || matches!(
                self,
                Self::NativeDecode { source, .. } if source.is_allocation_limit()
            )
    }

    /// Whether this error can leave submitted CUDA work referencing an
    /// external allocation whose completion was not established.
    #[cfg(feature = "cuda-runtime")]
    #[doc(hidden)]
    pub fn completion_is_uncertain(&self) -> bool {
        match self {
            Self::CudaRuntime { source } | Self::CudaTier1JobFailed { source, .. } => {
                source.completion_is_uncertain()
            }
            Self::CudaCleanupFailed { primary, cleanup } => {
                primary.completion_is_uncertain() || cleanup.completion_is_uncertain()
            }
            _ => false,
        }
    }

    /// Whether the persistent CUDA session cannot safely execute later groups.
    #[doc(hidden)]
    #[must_use]
    pub fn session_is_unusable(&self) -> bool {
        match self {
            Self::CudaUnavailable => true,
            #[cfg(feature = "cuda-runtime")]
            Self::CudaRuntime { source } | Self::CudaTier1JobFailed { source, .. } => {
                source.session_is_unusable()
            }
            #[cfg(feature = "cuda-runtime")]
            Self::CudaCleanupFailed { primary, cleanup } => {
                primary.session_is_unusable() || cleanup.session_is_unusable()
            }
            _ => false,
        }
    }
}

#[cfg(feature = "cuda-runtime")]
pub(crate) fn combine_cuda_cleanup_errors(primary_error: Error, cleanup_error: Error) -> Error {
    Error::CudaCleanupFailed {
        primary: Box::new(primary_error),
        cleanup: Box::new(cleanup_error),
    }
}

#[doc(hidden)]
impl AdapterErrorParts for Error {
    fn source_codec_error(&self) -> Option<&dyn CodecError> {
        match self {
            Self::Decode(inner) => Some(inner),
            _ => None,
        }
    }

    fn adapter_error_kind(&self) -> AdapterErrorKind {
        match self {
            Self::Buffer(_) => AdapterErrorKind::Buffer,
            Self::UnsupportedBackend { .. }
            | Self::UnsupportedCudaRequest { .. }
            | Self::CudaUnavailable => AdapterErrorKind::Unsupported,
            Self::Decode(_)
            | Self::NativeDecode { .. }
            | Self::HostAllocationFailed { .. }
            | Self::HostAllocationTooLarge { .. }
            | Self::HtJobChunkPlan(_) => AdapterErrorKind::Other,
            #[cfg(feature = "cuda-runtime")]
            Self::CudaTier1JobFailed {
                source:
                    j2k_cuda_runtime::CudaError::KernelJobStatus {
                        code: TIER1_STATUS_FAIL,
                        ..
                    },
                ..
            } => AdapterErrorKind::Decode,
            #[cfg(feature = "cuda-runtime")]
            Self::CudaRuntime { .. }
            | Self::CudaTier1JobFailed { .. }
            | Self::CudaCleanupFailed { .. } => AdapterErrorKind::Other,
        }
    }
}

#[doc(hidden)]
impl CodecError for Error {
    fn is_truncated(&self) -> bool {
        matches!(
            self,
            Self::NativeDecode { source, .. } if source.is_decode_truncated()
        ) || adapter_error_is_truncated(self)
    }

    fn is_not_implemented(&self) -> bool {
        adapter_error_is_not_implemented(self)
    }

    fn is_unsupported(&self) -> bool {
        matches!(
            self,
            Self::NativeDecode { source, .. } if source.is_unsupported()
        ) || adapter_error_is_unsupported(self)
    }

    fn is_buffer_error(&self) -> bool {
        adapter_error_is_buffer_error(self)
    }
}

/// What `j2k_native` plan builders refuse a reversible stream with when its
/// header doesn't prove the `f32` 5/3 and colour transforms exact: the CPU
/// decoder then decodes it with integers, or checks its decoded
/// coefficients, and the device transforms would return other samples.
const NATIVE_PLAN_TRANSFORMS_NOT_EXACT: &str =
    "reversible transform values may exceed 2^24; the f32 plan transforms are not exact for this stream";

/// Whether `error` is a native plan builder's refusal of a stream whose
/// `f32` reversible transforms its header doesn't prove exact.
pub(crate) fn is_native_transforms_not_exact(error: &NativeDecodeError) -> bool {
    matches!(
        error,
        NativeDecodeError::Decoding(j2k_native::DecodingError::UnsupportedFeature(what))
            if *what == NATIVE_PLAN_TRANSFORMS_NOT_EXACT
    )
}

const TRANSFORMS_NOT_EXACT: &str = "J2K CUDA decode: reversible transform values may exceed 2^24; the device transforms are not exact for this stream";

/// Only automatic selection can route this specific plan refusal to the
/// integer-capable CPU decoder. Other CUDA errors still reach the caller.
pub(crate) fn needs_integer_decode<T>(result: &Result<T, Error>) -> bool {
    matches!(result, Err(Error::UnsupportedCudaRequest { reason }) if *reason == TRANSFORMS_NOT_EXACT)
}

/// The capability rejection of an explicit CUDA decode of a reversible
/// stream whose header doesn't prove the device's `f32` transforms exact.
pub(crate) fn reversible_transforms_rejection() -> Error {
    Error::capability_rejected(j2k_core::CapabilityRejection::unsupported_bit_depth(
        TRANSFORMS_NOT_EXACT,
    ))
}

#[cfg_attr(
    not(any(test, feature = "cuda-runtime")),
    expect(
        dead_code,
        reason = "native decode translation is used by CUDA decode and its tests"
    )
)]
pub(crate) fn native_decode_error(error: NativeDecodeError) -> Error {
    // A plan builder's refusal of a stream whose `f32` reversible transforms
    // its header doesn't prove exact is the capability rejection an explicit
    // CUDA decode of it returns, from every route.
    if is_native_transforms_not_exact(&error) {
        return reversible_transforms_rejection();
    }
    Error::NativeDecode {
        context: "native JPEG 2000 backend failed",
        source: NativeBackendError::decode(error),
    }
}

#[cfg(test)]
mod tests {
    use j2k_core::CodecError;
    #[cfg(feature = "cuda-runtime")]
    use j2k_core::{AdapterErrorKind, AdapterErrorParts};
    use j2k_native::{
        DecodeError as NativeDecodeError, DecodingError as NativeDecodingError,
        DirectPlanUnsupportedReason as NativeDirectPlanUnsupportedReason,
    };

    #[cfg(feature = "cuda-runtime")]
    use super::combine_cuda_cleanup_errors;
    use super::{native_decode_error, Error, NativeBackendError};
    #[cfg(feature = "cuda-runtime")]
    use j2k_cuda_runtime::CudaError;

    #[cfg(feature = "cuda-runtime")]
    fn runtime_error(message: &str) -> Error {
        Error::CudaRuntime {
            source: CudaError::StatePoisoned {
                message: message.to_string(),
            },
        }
    }

    #[test]
    fn host_allocation_failure_is_an_operational_error_not_buffer_misuse() {
        let error = Error::HostAllocationFailed {
            bytes: 4096,
            what: "test staging",
        };
        assert!(!error.is_buffer_error());
        assert!(!error.is_unsupported());
        assert!(error.to_string().contains("4096"));
    }

    #[test]
    fn host_capacity_failure_preserves_actual_phase_budget() {
        let error = Error::HostAllocationTooLarge {
            requested: 17,
            cap: 16,
            what: "test phase",
        };
        assert!(!error.is_buffer_error());
        assert!(!error.is_unsupported());
        assert!(error.to_string().contains("17"));
        assert!(error.to_string().contains("16"));
    }

    #[test]
    fn native_decode_unsupported_error_keeps_codec_classification() {
        let error = native_decode_error(NativeDecodeError::Decoding(
            NativeDecodingError::UnsupportedFeature("test feature"),
        ));

        assert!(error.is_unsupported());
        assert!(!error.is_truncated());
        assert!(!error.is_not_implemented());
    }

    /// A native plan builder refuses a stream whose header doesn't prove the
    /// `f32` reversible transforms exact; every CUDA route maps that refusal
    /// to this crate's capability rejection, which no route takes as a
    /// reason to decode elsewhere. Runs without a device.
    #[test]
    fn native_plan_refusal_of_inexact_transforms_is_a_capability_rejection() {
        let bytes = j2k_test_support::lifting_mismatch_codestream(true, 32, 1);
        let image =
            j2k_native::Image::new(&bytes, &j2k_native::DecodeSettings::default()).expect("parse");
        let Err(native) = image
            .build_direct_grayscale_plan_with_context(&mut j2k_native::DecoderContext::default())
        else {
            panic!("the plan builder takes a stream whose transforms aren't proven");
        };
        assert!(super::is_native_transforms_not_exact(&native), "{native:?}");
        let error = native_decode_error(native);
        assert!(
            matches!(
                error,
                Error::UnsupportedCudaRequest { reason }
                    if reason.contains("reversible transform values may exceed 2^24")
            ),
            "{error:?}"
        );
        assert!(error.is_unsupported());
        // An ordinary refusal keeps its native classification.
        let other = native_decode_error(NativeDecodeError::Decoding(
            NativeDecodingError::UnsupportedFeature("test feature"),
        ));
        assert!(matches!(other, Error::NativeDecode { .. }), "{other:?}");
    }

    #[test]
    fn native_decode_direct_plan_error_keeps_codec_classification() {
        let error = native_decode_error(NativeDecodeError::Decoding(
            NativeDecodingError::DirectPlanUnsupported(
                NativeDirectPlanUnsupportedReason::ColorSingleTileCodestream,
            ),
        ));

        assert!(error.is_unsupported());
        assert!(!error.is_truncated());
        assert!(!error.is_not_implemented());
    }

    #[test]
    fn native_decode_unexpected_eof_keeps_codec_classification() {
        let error = native_decode_error(NativeDecodeError::Decoding(
            NativeDecodingError::UnexpectedEof,
        ));

        assert!(error.is_truncated());
        assert!(!error.is_unsupported());
    }

    #[test]
    fn native_decode_resource_errors_preserve_typed_sources() {
        let sources = [
            NativeDecodeError::AllocationTooLarge {
                what: "CUDA decode fixture",
                requested: 9,
                cap: 8,
            },
            NativeDecodeError::HostAllocationFailed {
                what: "CUDA decode fixture",
                bytes: 7,
            },
        ];

        for source in sources {
            let error = native_decode_error(source);
            assert!(matches!(
                &error,
                Error::NativeDecode {
                    context: "native JPEG 2000 backend failed",
                    source: stored,
                } if stored == &NativeBackendError::decode(source)
            ));
            let opaque = core::error::Error::source(&error).expect("opaque adapter source");
            assert!(opaque.downcast_ref::<NativeBackendError>().is_some());
            let concrete = opaque.source().expect("concrete native decode source");
            assert_eq!(concrete.downcast_ref::<NativeDecodeError>(), Some(&source));
            assert!(!error.is_buffer_error());
            assert!(!error.is_unsupported());
        }
    }

    #[cfg(feature = "cuda-runtime")]
    #[test]
    fn cuda_cleanup_failure_preserves_both_runtime_diagnostics() {
        let combined = combine_cuda_cleanup_errors(
            runtime_error("primary launch failure"),
            runtime_error("follow-up synchronization failure"),
        );

        assert!(matches!(&combined, Error::CudaCleanupFailed { .. }));
        let rendered = combined.to_string();
        assert!(rendered.contains("primary launch failure"));
        assert!(rendered.contains("follow-up synchronization failure"));
        assert!(!combined.is_unsupported());
    }

    #[cfg(feature = "cuda-runtime")]
    #[test]
    fn cuda_cleanup_failure_preserves_non_runtime_primary_and_blocks_fallback() {
        let combined = combine_cuda_cleanup_errors(
            Error::UnsupportedCudaRequest {
                reason: "invalid prepared store",
            },
            runtime_error("synchronization failure"),
        );

        assert!(matches!(&combined, Error::CudaCleanupFailed { .. }));
        let rendered = combined.to_string();
        assert!(rendered.contains("invalid prepared store"));
        assert!(rendered.contains("synchronization failure"));
        assert!(!combined.is_unsupported());
    }

    #[cfg(feature = "cuda-runtime")]
    #[test]
    fn tier1_job_failure_has_decode_class_without_reclassifying_runtime_or_cleanup() {
        let source = CudaError::KernelJobStatus {
            kernel: "test_tier1",
            job_index: 3,
            code: 1,
            detail: 5,
        };
        let error = Error::CudaTier1JobFailed {
            source_index: 7,
            original_job_index: 3,
            source,
        };
        assert_eq!(error.adapter_error_kind(), AdapterErrorKind::Decode);
        assert!(matches!(
            &error,
            Error::CudaTier1JobFailed {
                source_index: 7,
                original_job_index: 3,
                source: CudaError::KernelJobStatus {
                    code: 1,
                    detail: 5,
                    ..
                }
            }
        ));

        let raw_runtime = Error::CudaRuntime {
            source: CudaError::KernelJobStatus {
                kernel: "test_tier1",
                job_index: 3,
                code: 1,
                detail: 5,
            },
        };
        assert_eq!(raw_runtime.adapter_error_kind(), AdapterErrorKind::Other);
        let cleanup = combine_cuda_cleanup_errors(error, runtime_error("cleanup failed"));
        assert_eq!(cleanup.adapter_error_kind(), AdapterErrorKind::Other);

        let unsupported = Error::CudaTier1JobFailed {
            source_index: 7,
            original_job_index: 3,
            source: CudaError::KernelJobStatus {
                kernel: "test_tier1",
                job_index: 3,
                code: 2,
                detail: 9,
            },
        };
        assert_eq!(unsupported.adapter_error_kind(), AdapterErrorKind::Other);

        let release_failure = Error::CudaTier1JobFailed {
            source_index: 7,
            original_job_index: 3,
            source: CudaError::ResourceReleaseFailed {
                primary: Box::new(CudaError::KernelJobStatus {
                    kernel: "test_tier1",
                    job_index: 3,
                    code: 1,
                    detail: 5,
                }),
                release: Box::new(CudaError::StatePoisoned {
                    message: "release failed".to_string(),
                }),
            },
        };
        assert_eq!(
            release_failure.adapter_error_kind(),
            AdapterErrorKind::Other
        );
    }
}
