// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::Error;
use j2k_core::{BatchAllocationBudget, BatchAllocationRequest};

/// A fallible metadata vector under the cap the Metal batch helpers apply:
/// the requested bytes are checked before allocating and the allocator's
/// capacity after. An allocator failure keeps its `TryReserveError`.
pub(crate) fn try_vec<T>(capacity: usize, what: &'static str) -> Result<Vec<T>, Error> {
    let mut budget = BatchAllocationBudget::new(what);
    budget
        .preflight(&[BatchAllocationRequest::of::<T>(capacity)])
        .map_err(j2k_metal::Error::from)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|source| Error::Allocation {
            what,
            requested: capacity,
            source,
        })?;
    budget
        .account_capacity::<T>(values.capacity())
        .map_err(j2k_metal::Error::from)?;
    Ok(values)
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
pub(crate) fn try_clone_slice<T: Clone>(values: &[T], what: &'static str) -> Result<Vec<T>, Error> {
    let mut cloned = try_vec(values.len(), what)?;
    cloned.extend_from_slice(values);
    Ok(cloned)
}

#[cfg(test)]
mod tests {
    use super::try_vec;
    use crate::Error;
    use j2k_core::{BatchInfrastructureError, DEFAULT_MAX_HOST_ALLOCATION_BYTES};

    #[test]
    fn metadata_over_the_metal_batch_cap_is_refused_before_allocating() {
        let over = DEFAULT_MAX_HOST_ALLOCATION_BYTES + 1;
        let error = try_vec::<u8>(over, "MPSGraph cap test").expect_err("one byte over the cap");
        assert!(
            matches!(
                error,
                Error::Metal(j2k_metal::Error::BatchInfrastructure(
                    BatchInfrastructureError::AllocationTooLarge {
                        what: "MPSGraph cap test",
                        requested,
                        cap: DEFAULT_MAX_HOST_ALLOCATION_BYTES,
                    }
                )) if requested == over
            ),
            "{error:?}"
        );
        let values = try_vec::<u64>(4, "MPSGraph cap test").expect("small vector");
        assert!(values.capacity() >= 4 && values.is_empty());
    }

    #[test]
    fn impossible_capacity_preserves_allocation_context() {
        let error = try_vec::<u8>(usize::MAX, "MPSGraph allocation test")
            .expect_err("impossible capacity must fail before allocation");

        // The cap refuses it before the allocator is asked.
        assert!(matches!(
            error,
            Error::Metal(j2k_metal::Error::BatchInfrastructure(
                BatchInfrastructureError::AllocationTooLarge {
                    what: "MPSGraph allocation test",
                    requested: usize::MAX,
                    ..
                }
            ))
        ));
    }
}
