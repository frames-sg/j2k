// SPDX-License-Identifier: MIT OR Apache-2.0

use j2k_cuda_runtime::CudaError;

fn require_ptx(enabled: bool, built: bool, kernel: &str, feature: &str) -> Result<(), CudaError> {
    if !enabled {
        return Err(CudaError::InvalidArgument {
            message: format!(
                "CUDA Oxide PTX was not built for {kernel}; enable j2k-cuda-j2k-engine/{feature} or an adapter feature that implies it"
            ),
        });
    }
    if !built {
        return Err(CudaError::InvalidArgument {
            message: format!(
                "cuda-oxide {kernel} PTX was not built; set J2K_REQUIRE_CUDA_OXIDE_BUILD on a Linux cuda-oxide host to require it"
            ),
        });
    }
    Ok(())
}

pub(crate) fn ensure_htj2k_encode_ptx_built() -> Result<(), CudaError> {
    require_ptx(
        cfg!(feature = "cuda-oxide-htj2k-encode"),
        cfg!(j2k_cuda_oxide_htj2k_encode_built),
        "HTJ2K encode",
        "cuda-oxide-htj2k-encode",
    )
}

pub(crate) fn ensure_j2k_encode_ptx_built() -> Result<(), CudaError> {
    require_ptx(
        cfg!(feature = "cuda-oxide-j2k-encode"),
        cfg!(j2k_cuda_oxide_j2k_encode_built),
        "J2K encode",
        "cuda-oxide-j2k-encode",
    )
}

pub(crate) fn ensure_j2k_classic_decode_ptx_built() -> Result<(), CudaError> {
    require_ptx(
        cfg!(feature = "cuda-oxide-j2k-classic-decode"),
        cfg!(j2k_cuda_oxide_j2k_classic_decode_built),
        "classic J2K decode",
        "cuda-oxide-j2k-classic-decode",
    )
}

pub(crate) fn ensure_htj2k_decode_ptx_built() -> Result<(), CudaError> {
    require_ptx(
        cfg!(feature = "cuda-oxide-htj2k-decode"),
        cfg!(j2k_cuda_oxide_htj2k_decode_built),
        "HTJ2K decode",
        "cuda-oxide-htj2k-decode",
    )
}

pub(crate) fn ensure_j2k_dequantize_ptx_built() -> Result<(), CudaError> {
    require_ptx(
        cfg!(feature = "cuda-oxide-j2k-dequantize"),
        cfg!(j2k_cuda_oxide_j2k_dequantize_built),
        "J2K dequantize",
        "cuda-oxide-j2k-dequantize",
    )
}

pub(crate) fn ensure_j2k_decode_store_ptx_built() -> Result<(), CudaError> {
    require_ptx(
        cfg!(feature = "cuda-oxide-j2k-decode-store"),
        cfg!(j2k_cuda_oxide_j2k_decode_store_built),
        "J2K decode store",
        "cuda-oxide-j2k-decode-store",
    )
}

pub(crate) fn ensure_j2k_idwt_ptx_built() -> Result<(), CudaError> {
    require_ptx(
        cfg!(feature = "cuda-oxide-j2k-idwt"),
        cfg!(j2k_cuda_oxide_j2k_idwt_built),
        "J2K IDWT",
        "cuda-oxide-j2k-idwt",
    )
}

#[cfg(all(
    test,
    feature = "cuda-oxide-htj2k-decode",
    not(j2k_cuda_oxide_htj2k_decode_built)
))]
mod tests {
    #[test]
    fn missing_htj2k_decode_build_error_mentions_strict_gate() {
        let error = super::ensure_htj2k_decode_ptx_built().expect_err("missing HTJ2K PTX");
        let message = error.to_string();
        assert!(message.contains("cuda-oxide HTJ2K decode PTX was not built"));
        assert!(message.contains("J2K_REQUIRE_CUDA_OXIDE_BUILD"));
    }

    #[cfg(all(
        feature = "cuda-oxide-htj2k-encode",
        not(j2k_cuda_oxide_htj2k_encode_built)
    ))]
    #[test]
    fn missing_htj2k_encode_build_error_mentions_strict_gate() {
        let error = super::ensure_htj2k_encode_ptx_built().expect_err("missing HTJ2K PTX");
        let message = error.to_string();
        assert!(message.contains("cuda-oxide HTJ2K encode PTX was not built"));
        assert!(message.contains("J2K_REQUIRE_CUDA_OXIDE_BUILD"));
    }
}
