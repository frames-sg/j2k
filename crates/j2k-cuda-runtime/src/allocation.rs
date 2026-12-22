// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::error::CudaError;
use j2k_core::HostAllocationError;

mod phase;
pub(crate) use self::phase::HostPhaseBudget;

const CUDA_HOST_VECTOR: &str = "CUDA host vector capacity";

#[cfg(test)]
pub(crate) fn host_element_bytes<T>(element_count: usize) -> usize {
    element_count.saturating_mul(core::mem::size_of::<T>())
}

pub(crate) fn try_vec_with_capacity<T>(capacity: usize) -> Result<Vec<T>, CudaError> {
    Ok(HostPhaseBudget::new(CUDA_HOST_VECTOR).try_vec_with_capacity(capacity)?)
}

#[cfg(test)]
pub(crate) fn try_vec_filled<T: Clone>(len: usize, value: T) -> Result<Vec<T>, CudaError> {
    Ok(HostPhaseBudget::new(CUDA_HOST_VECTOR).try_vec_filled(len, value)?)
}

#[cfg(test)]
pub(crate) fn try_vec_defaulted<T: Clone + Default>(len: usize) -> Result<Vec<T>, CudaError> {
    try_vec_filled(len, T::default())
}

#[cfg(test)]
pub(crate) fn try_vec_from_slice<T: Copy>(source: &[T]) -> Result<Vec<T>, CudaError> {
    Ok(HostPhaseBudget::new(CUDA_HOST_VECTOR).try_vec_from_slice(source)?)
}

/// Grow `values` by `additional` while its whole capacity stays under the
/// host cap, checked before the allocator is asked and on what it returns.
pub(crate) fn try_vec_reserve<T>(values: &mut Vec<T>, additional: usize) -> Result<(), CudaError> {
    let existing = j2k_core::host_capacity_bytes::<T>(values.capacity());
    HostPhaseBudget::with_live_bytes(CUDA_HOST_VECTOR, existing)?
        .try_vec_reserve(values, additional)?;
    Ok(())
}

pub(crate) fn host_allocation_error<T>(element_count: usize) -> CudaError {
    cuda_allocation_error(HostAllocationError::for_elements::<T>(element_count))
}

fn cuda_allocation_error(error: HostAllocationError) -> CudaError {
    CudaError::HostAllocationFailed {
        bytes: error.requested_bytes(),
    }
}

#[cfg(test)]
mod tests;
