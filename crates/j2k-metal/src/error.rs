// SPDX-License-Identifier: MIT OR Apache-2.0

mod native_source;

#[cfg(target_os = "macos")]
use j2k::BackendError;
use j2k::{BackendErrorKind, J2kError};
use j2k_core::{
    adapter_error_is_buffer_error, adapter_error_is_not_implemented, adapter_error_is_truncated,
    adapter_error_is_unsupported, AdapterErrorKind, AdapterErrorParts, BackendRequest,
    BatchInfrastructureError, BufferError, CodecError,
};
use j2k_metal_support::MetalSupportError;
#[cfg(any(test, target_os = "macos"))]
use j2k_native::{DecodeError as NativeDecodeError, EncodeError as NativeEncodeError};

pub use native_source::NativeBackendError;

#[derive(Debug, Clone, thiserror::Error)]
/// Errors returned by the Metal J2K backend.
pub enum Error {
    /// Error returned while decoding through the shared facade contract.
    #[error(transparent)]
    Decode(#[from] J2kError),
    /// Native decoder failure produced while preparing Metal-resident work.
    #[error("{context}: {source}")]
    NativeDecode {
        /// Stable adapter operation context.
        context: &'static str,
        /// Concrete native decoder failure.
        #[source]
        source: NativeBackendError,
    },
    /// Native J2K encode helper failed after the Metal path produced inputs.
    #[error("native J2K encode error during {operation}: {source}")]
    NativeEncode {
        /// Stable Metal adapter operation that crossed into native encoding.
        operation: &'static str,
        /// Concrete native encode failure.
        #[source]
        source: NativeBackendError,
    },
    /// Output buffer validation failed.
    #[error(transparent)]
    Buffer(#[from] BufferError),
    /// CPU batch allocation, scheduling, or result collection failed independently of one tile.
    #[error("{0}")]
    BatchInfrastructure(
        #[from]
        #[source]
        BatchInfrastructureError,
    ),
    /// The requested backend is unsupported by this crate.
    #[error("backend request {request:?} is not supported by j2k-metal")]
    UnsupportedBackend {
        /// Backend requested by the caller.
        request: BackendRequest,
    },
    /// A Metal-specific request is structurally unsupported.
    #[error("unsupported J2K Metal request: {reason}")]
    UnsupportedMetalRequest {
        /// Static reason describing the rejected request.
        reason: &'static str,
    },
    /// Metal is not available on the current host.
    #[error("Metal is unavailable on this host")]
    MetalUnavailable,
    /// Metal runtime creation or device setup failed.
    #[error("Metal runtime error: {message}")]
    MetalRuntime {
        /// Runtime error message.
        message: String,
    },
    /// A shared Metal support operation failed with its typed source preserved.
    #[error("{message}")]
    MetalSupport {
        /// Existing adapter diagnostic, including its operation context.
        message: String,
        /// Typed shared Metal support failure.
        #[source]
        source: MetalSupportError,
    },
    /// Prepared-plan cache storage could not reserve required host memory.
    #[error("Metal kernel error: {context}: allocation failed: {source}")]
    PreparedPlanCacheAllocation {
        /// Cache operation that failed.
        context: &'static str,
        /// Original host reservation failure.
        #[source]
        source: std::collections::TryReserveError,
    },
    /// Prepared-plan cache bookkeeping violated an internal invariant.
    #[error("Metal kernel error: {context}: cache invariant failed: {reason}")]
    PreparedPlanCacheInvariant {
        /// Cache operation that failed.
        context: &'static str,
        /// Static invariant diagnostic from the cache owner.
        reason: &'static str,
    },
    /// Metal kernel launch, validation, or completion failed.
    #[error("Metal kernel error: {message}")]
    MetalKernel {
        /// Kernel error message.
        message: String,
    },
    /// Metal kernel failure with structured retry classification.
    #[error("Metal kernel error: {message}")]
    MetalKernelRetryable {
        /// Kernel error message.
        message: String,
        /// Retry class assigned at the error construction site.
        retry_class: MetalKernelRetryClass,
    },
    /// Metal direct decode path could not handle a request and should fall back.
    #[error("Metal kernel error: {message}")]
    MetalDirectFallback {
        /// User-visible fallback message.
        message: String,
        /// Structured fallback reason assigned at the error construction site.
        reason: MetalDirectFallbackReason,
    },
    /// Shared Metal backend state was poisoned by a prior panic.
    #[error("Metal state `{state}` is poisoned")]
    MetalStatePoisoned {
        /// Name of the poisoned state.
        state: &'static str,
    },
    /// Internal Metal state contradicted its checked ownership/accounting ledger.
    #[error("Metal state `{state}` invariant failed: {reason}")]
    MetalStateInvariant {
        /// Name of the affected state owner.
        state: &'static str,
        /// Static invariant that was violated.
        reason: &'static str,
    },
}

/// Structured fallback class for Metal direct decode routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MetalDirectFallbackReason {
    /// Direct-plan construction or a pre-execution capability check rejected the request.
    UnsupportedPlan,
    /// A dispatched Metal kernel rejected its input.
    UnsupportedRuntimeInput,
}

/// Conservative retry class for Metal kernel failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MetalKernelRetryClass {
    /// Retry a resident classic J2K batch with a conservative capacity path.
    ResidentClassicBatch,
    /// Retry a resident HTJ2K batch with a conservative capacity path.
    ResidentHtBatch,
    /// Retry either resident classic or HTJ2K batches.
    ResidentClassicOrHtBatch,
}

impl MetalKernelRetryClass {
    #[cfg(target_os = "macos")]
    fn applies_to(self, requested: Self) -> bool {
        self == requested
            || matches!(
                (self, requested),
                (
                    Self::ResidentClassicOrHtBatch,
                    Self::ResidentClassicBatch | Self::ResidentHtBatch
                )
            )
    }
}

impl Error {
    pub(crate) const fn capability_rejected(rejection: j2k_core::CapabilityRejection) -> Self {
        Self::UnsupportedMetalRequest {
            reason: rejection.reason(),
        }
    }

    /// Whether this failure invalidates retained Metal session state or an
    /// operation-wide ownership boundary.
    #[doc(hidden)]
    #[must_use]
    pub fn session_is_unusable(&self) -> bool {
        matches!(
            self,
            Self::BatchInfrastructure(_)
                | Self::PreparedPlanCacheAllocation { .. }
                | Self::PreparedPlanCacheInvariant { .. }
                | Self::MetalUnavailable
                | Self::MetalRuntime { .. }
                | Self::MetalStatePoisoned { .. }
                | Self::MetalStateInvariant { .. }
        )
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn is_conservative_retry_candidate(&self, requested: MetalKernelRetryClass) -> bool {
        match self {
            Self::MetalKernelRetryable { retry_class, .. } => retry_class.applies_to(requested),
            _ => false,
        }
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
            Self::Decode(J2kError::Backend(error)) if error.kind() == BackendErrorKind::Decode => {
                AdapterErrorKind::Decode
            }
            Self::UnsupportedBackend { .. }
            | Self::UnsupportedMetalRequest { .. }
            | Self::MetalUnavailable
            | Self::MetalDirectFallback { .. } => AdapterErrorKind::Unsupported,
            Self::Decode(_)
            | Self::NativeDecode { .. }
            | Self::NativeEncode { .. }
            | Self::BatchInfrastructure(_)
            | Self::MetalRuntime { .. }
            | Self::MetalSupport { .. }
            | Self::PreparedPlanCacheAllocation { .. }
            | Self::PreparedPlanCacheInvariant { .. }
            | Self::MetalKernel { .. }
            | Self::MetalKernelRetryable { .. }
            | Self::MetalStatePoisoned { .. }
            | Self::MetalStateInvariant { .. } => AdapterErrorKind::Other,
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
        ) || matches!(
            self,
            Self::NativeEncode { source, .. } if source.is_unsupported()
        ) || adapter_error_is_unsupported(self)
    }

    fn is_buffer_error(&self) -> bool {
        adapter_error_is_buffer_error(self)
    }
}

/// A native decode failure as the adapter reports it. A plan builder's
/// refusal of a stream whose `f32` reversible transforms its header doesn't
/// prove exact is the capability rejection an explicit Metal decode of it
/// returns, from every route.
#[cfg(any(test, target_os = "macos"))]
pub(crate) fn native_decode_error(error: NativeDecodeError) -> Error {
    if crate::routing::is_native_transforms_not_exact(&error) {
        return crate::routing::reversible_transforms_rejection();
    }
    Error::NativeDecode {
        context: "native JPEG 2000 backend failed",
        source: NativeBackendError::decode(error),
    }
}

#[cfg(any(test, target_os = "macos"))]
pub(crate) fn native_encode_error(operation: &'static str, source: NativeEncodeError) -> Error {
    Error::NativeEncode {
        operation,
        source: NativeBackendError::encode(source),
    }
}

#[cfg(any(test, target_os = "macos"))]
pub(crate) fn metal_kernel_support_error(
    message: impl Into<String>,
    source: MetalSupportError,
) -> Error {
    Error::MetalSupport {
        message: format!("Metal kernel error: {}", message.into()),
        source,
    }
}

#[cfg(any(test, target_os = "macos"))]
pub(crate) fn metal_runtime_support_error(source: &MetalSupportError) -> Error {
    if source.is_unavailable() {
        Error::MetalUnavailable
    } else {
        Error::MetalSupport {
            message: format!("Metal runtime error: {source}"),
            source: source.clone(),
        }
    }
}

#[cfg(target_os = "macos")]
pub(crate) fn adapter_backend_error(message: impl Into<String>) -> J2kError {
    J2kError::Backend(BackendError::new(BackendErrorKind::Other, message))
}

#[cfg(target_os = "macos")]
pub(crate) fn adapter_decode_error(message: impl Into<String>) -> J2kError {
    J2kError::Backend(BackendError::decode(message))
}

#[cfg(test)]
mod tests {
    use j2k::{BackendError, BackendErrorKind, J2kError};
    use j2k_core::{AdapterErrorKind, AdapterErrorParts, CodecError};
    use j2k_metal_support::MetalSupportError;
    use j2k_native::{
        DecodeError as NativeDecodeError, DecodingError as NativeDecodingError,
        DirectPlanUnsupportedReason as NativeDirectPlanUnsupportedReason,
        EncodeError as NativeEncodeError,
    };

    use super::{
        metal_kernel_support_error, metal_runtime_support_error, native_decode_error,
        native_encode_error, Error, NativeBackendError,
    };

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
    /// `f32` reversible transforms exact; every Metal route maps that refusal
    /// to the capability rejection, which no route takes as a reason to try
    /// another. Runs without a device.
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
        assert!(
            crate::routing::is_native_transforms_not_exact(&native),
            "{native:?}"
        );
        let error = native_decode_error(native);
        assert!(
            matches!(
                error,
                Error::UnsupportedMetalRequest { reason }
                    if reason.contains("reversible transform values may exceed 2^24")
            ),
            "{error:?}"
        );
        assert!(error.is_unsupported());
    }

    #[test]
    fn native_encode_crossing_preserves_operation_and_concrete_source() {
        let error = native_encode_error(
            "classic Tier-1 token pack",
            NativeEncodeError::ArithmeticOverflow {
                what: "test token length",
            },
        );

        assert!(error.to_string().contains("classic Tier-1 token pack"));
        assert!(matches!(
            &error,
            Error::NativeEncode { operation, source }
                if *operation == "classic Tier-1 token pack"
                    && source == &NativeBackendError::encode(
                        NativeEncodeError::ArithmeticOverflow {
                            what: "test token length",
                        }
                    )
        ));
        let cloned = error.clone();
        let opaque = std::error::Error::source(&cloned).expect("opaque adapter source");
        assert!(opaque.downcast_ref::<NativeBackendError>().is_some());
        let concrete = opaque.source().expect("concrete native encode source");
        let original = std::error::Error::source(&error).unwrap().source().unwrap();
        assert!(core::ptr::eq(concrete, original));
        assert!(matches!(
            concrete.downcast_ref::<NativeEncodeError>(),
            Some(NativeEncodeError::ArithmeticOverflow {
                what: "test token length"
            })
        ));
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
                what: "Metal decode fixture",
                requested: 9,
                cap: 8,
            },
            NativeDecodeError::HostAllocationFailed {
                what: "Metal decode fixture",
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

    #[test]
    fn metal_support_error_keeps_display_source_and_other_classification() {
        let source = MetalSupportError::BufferAlignment {
            offset_bytes: 1,
            align: 4,
        };
        let error = metal_kernel_support_error(
            format!("J2K Metal status readback buffer access invalid: {source}"),
            source.clone(),
        );

        assert_eq!(
            error.to_string(),
            "Metal kernel error: J2K Metal status readback buffer access invalid: Metal buffer range offset 1 is not aligned to 4 bytes"
        );
        assert!(matches!(
            &error,
            Error::MetalSupport { source: stored, .. } if stored == &source
        ));
        let chained = std::error::Error::source(&error).expect("typed Metal support source");
        assert!(chained.downcast_ref::<MetalSupportError>().is_some());
        assert!(!error.is_unsupported());
        assert!(!error.is_buffer_error());
    }

    #[test]
    fn runtime_unavailability_keeps_existing_unsupported_route() {
        let error = metal_runtime_support_error(&MetalSupportError::MetalUnavailable);

        assert!(matches!(error, Error::MetalUnavailable));
        assert!(error.is_unsupported());
    }

    #[test]
    fn facade_decode_class_is_selective_for_backend_decode_failures() {
        let decode = Error::Decode(J2kError::Backend(BackendError::decode("Tier-1 failed")));
        assert_eq!(decode.adapter_error_kind(), AdapterErrorKind::Decode);

        let other = Error::Decode(J2kError::Backend(BackendError::new(
            BackendErrorKind::Other,
            "device setup failed",
        )));
        assert_eq!(other.adapter_error_kind(), AdapterErrorKind::Other);
    }

    #[test]
    fn persistent_session_classification_is_owned_by_metal_error() {
        assert!(Error::MetalUnavailable.session_is_unusable());
        assert!(Error::MetalRuntime {
            message: "test runtime failure".to_string(),
        }
        .session_is_unusable());
        assert!(Error::MetalStateInvariant {
            state: "test state",
            reason: "test invariant",
        }
        .session_is_unusable());
        assert!(!Error::UnsupportedMetalRequest {
            reason: "test unsupported request",
        }
        .session_is_unusable());
        assert!(!Error::MetalKernel {
            message: "test group status".to_string(),
        }
        .session_is_unusable());
    }
}
