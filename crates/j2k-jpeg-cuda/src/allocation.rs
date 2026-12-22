// SPDX-License-Identifier: MIT OR Apache-2.0

#[cfg(feature = "cuda-runtime")]
use crate::Error;
pub(crate) use j2k_core::HostPhaseBudget;

/// Check the adapter phase that temporarily retains both parameter ABI vectors.
#[cfg(feature = "cuda-runtime")]
pub(crate) fn checked_cuda_parameter_conversion_bytes<NeutralParams, CudaParams>(
    neutral_param_capacity: usize,
    cuda_param_capacity: usize,
) -> Result<usize, Error> {
    let mut budget = HostPhaseBudget::new("CUDA JPEG parameter conversion");
    let neutral_params = element_bytes::<NeutralParams>(neutral_param_capacity);
    let cuda_params = element_bytes::<CudaParams>(cuda_param_capacity);
    budget.account_bytes(neutral_params)?;
    budget.account_bytes(cuda_params)?;
    Ok(neutral_params.saturating_add(cuda_params))
}

#[cfg(feature = "cuda-runtime")]
fn element_bytes<T>(count: usize) -> usize {
    count.saturating_mul(core::mem::size_of::<T>())
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "cuda-runtime")]
    use super::checked_cuda_parameter_conversion_bytes;
    use super::HostPhaseBudget;
    #[cfg(feature = "cuda-runtime")]
    use crate::Error;
    #[cfg(feature = "cuda-runtime")]
    use j2k_core::DEFAULT_MAX_HOST_ALLOCATION_BYTES;

    #[test]
    fn logically_oversized_capacity_is_rejected_before_allocation() {
        let error = HostPhaseBudget::new("test buffer")
            .try_vec_with_capacity::<u32>(usize::MAX)
            .unwrap_err();
        assert!(matches!(
            error,
            j2k_core::HostPhaseError::LimitExceeded {
                requested_bytes: usize::MAX,
                cap_bytes: j2k_core::DEFAULT_MAX_HOST_ALLOCATION_BYTES,
                what: "test buffer"
            }
        ));
    }

    #[test]
    fn actual_capacity_phase_budget_uses_allocator_reported_bytes() {
        let first = j2k_core::try_host_vec_with_capacity::<u8>(8).unwrap();
        let second = j2k_core::try_host_vec_with_capacity::<u8>(8).unwrap();
        let actual = first.capacity().saturating_add(second.capacity());
        let mut exact = HostPhaseBudget::with_cap("test phase", actual);
        exact.account_vec(&first).unwrap();
        exact.account_vec(&second).unwrap();
        assert_eq!(exact.live_bytes(), actual);

        let mut one_under = HostPhaseBudget::with_cap("test phase", actual.saturating_sub(1));
        one_under.account_vec(&first).unwrap();
        assert!(matches!(
            one_under.account_vec(&second),
            Err(j2k_core::HostPhaseError::LimitExceeded {
                requested_bytes: requested,
                cap_bytes: cap,
                what: "test phase",
            }) if requested == actual && cap == actual.saturating_sub(1)
        ));
    }

    #[cfg(feature = "cuda-runtime")]
    #[test]
    fn cuda_parameter_conversion_has_an_exact_cap_boundary() {
        assert_eq!(
            checked_cuda_parameter_conversion_bytes::<u8, u8>(
                DEFAULT_MAX_HOST_ALLOCATION_BYTES - 1,
                1,
            )
            .expect("exact cap is valid"),
            DEFAULT_MAX_HOST_ALLOCATION_BYTES
        );
        assert!(matches!(
            checked_cuda_parameter_conversion_bytes::<u8, u8>(
                DEFAULT_MAX_HOST_ALLOCATION_BYTES,
                1,
            ),
            Err(Error::HostAllocationTooLarge {
                requested,
                cap: DEFAULT_MAX_HOST_ALLOCATION_BYTES,
                what: "CUDA JPEG parameter conversion",
            }) if requested == DEFAULT_MAX_HOST_ALLOCATION_BYTES + 1
        ));
    }

    #[cfg(feature = "cuda-runtime")]
    #[test]
    fn cuda_parameter_conversion_counts_both_allocations_and_saturates() {
        type NeutralParams = [u8; 84];
        type CudaParams = [u8; 84];

        assert!(matches!(
            checked_cuda_parameter_conversion_bytes::<NeutralParams, CudaParams>(
                usize::MAX,
                usize::MAX,
            ),
            Err(Error::HostAllocationTooLarge {
                requested: usize::MAX,
                cap: DEFAULT_MAX_HOST_ALLOCATION_BYTES,
                what: "CUDA JPEG parameter conversion",
            })
        ));
    }
}
