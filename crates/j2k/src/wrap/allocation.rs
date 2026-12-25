// SPDX-License-Identifier: MIT OR Apache-2.0

//! Fallible aggregate allocation for a single-pass JP2/JPH writer.

use alloc::vec::Vec;

use crate::allocation::checked_retained_bytes;
use crate::J2kError;
use j2k_core::{try_host_vec_with_capacity, BufferError};

pub(super) fn allocate_output(
    output_len: usize,
    retained_bytes: usize,
) -> Result<Vec<u8>, J2kError> {
    checked_retained_bytes(
        retained_bytes,
        output_len,
        "JP2/JPH writer aggregate output",
    )?;
    let output = try_host_vec_with_capacity(output_len).map_err(|error| {
        J2kError::Buffer(BufferError::HostAllocationFailed {
            bytes: error.requested_bytes(),
            what: "JP2/JPH output",
        })
    })?;
    checked_retained_bytes(
        retained_bytes,
        output.capacity(),
        "JP2/JPH writer actual aggregate output",
    )?;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use j2k_core::DEFAULT_MAX_HOST_ALLOCATION_BYTES;

    #[test]
    fn parsed_metadata_source_and_output_share_one_exact_boundary() {
        let parsed_metadata = 3;
        let owned_codestream = 2;
        let output = DEFAULT_MAX_HOST_ALLOCATION_BYTES - parsed_metadata - owned_codestream;
        let retained = checked_retained_bytes(
            parsed_metadata,
            owned_codestream,
            "test parsed and source owners",
        )
        .expect("retained owners");
        assert_eq!(
            checked_retained_bytes(retained, output, "test wrapper peak").expect("exact cap"),
            DEFAULT_MAX_HOST_ALLOCATION_BYTES
        );
        assert!(matches!(
            checked_retained_bytes(retained, output + 1, "test wrapper peak"),
            Err(J2kError::Buffer(BufferError::AllocationTooLarge { .. }))
        ));
    }
}
