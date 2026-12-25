// SPDX-License-Identifier: MIT OR Apache-2.0

//! Aggregate fallible allocations owned by facade recode paths.

use alloc::vec::Vec;

use crate::allocation::AllocationBudget;
use crate::J2kError;

pub(super) fn copy_bytes(
    source: &[u8],
    retained_bytes: usize,
    what: &'static str,
) -> Result<Vec<u8>, J2kError> {
    let mut budget = AllocationBudget::for_recode(retained_bytes)?;
    let mut output = budget.try_vec(source.len(), what)?;
    output.extend_from_slice(source);
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::allocation::checked_retained_bytes;
    use j2k_core::{BufferError, DEFAULT_MAX_HOST_ALLOCATION_BYTES};

    #[test]
    fn recode_copy_includes_retained_owners() {
        let cap = DEFAULT_MAX_HOST_ALLOCATION_BYTES;
        assert_eq!(copy_bytes(&[1, 2], cap - 2, "copy").unwrap(), [1, 2]);
        assert!(matches!(
            copy_bytes(&[1, 2], cap - 1, "copy"),
            Err(J2kError::Buffer(BufferError::AllocationTooLarge { requested, what: "copy", .. })) if requested == cap + 1
        ));
        assert!(matches!(
            copy_bytes(&[], cap + 1, "copy"),
            Err(J2kError::Buffer(BufferError::AllocationTooLarge {
                what: "HTJ2K recode retained owners",
                ..
            }))
        ));
    }

    #[test]
    fn owned_source_and_output_are_aggregate_checked() {
        assert_eq!(
            checked_retained_bytes(
                DEFAULT_MAX_HOST_ALLOCATION_BYTES - 2,
                2,
                "test recode owners"
            )
            .expect("exact boundary"),
            DEFAULT_MAX_HOST_ALLOCATION_BYTES
        );
        assert!(matches!(
            checked_retained_bytes(
                DEFAULT_MAX_HOST_ALLOCATION_BYTES - 2,
                3,
                "test recode owners"
            ),
            Err(J2kError::Buffer(BufferError::AllocationTooLarge { .. }))
        ));
    }
}
