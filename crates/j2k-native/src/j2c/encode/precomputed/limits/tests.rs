// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use crate::{CpuOnlyJ2kEncodeStageAccelerator, EncodeError};

fn encode_at_cap(cap: usize) -> crate::EncodeResult<Vec<u8>> {
    encode_precomputed_htj2k_53_with_accelerator_and_max_host_bytes(
        &super::super::test_precomputed_53_image(),
        &super::super::test_precomputed_53_options(),
        &mut CpuOnlyJ2kEncodeStageAccelerator,
        cap,
    )
}

#[test]
fn lowered_public_cap_accepts_measured_exact_peak_and_rejects_one_less() {
    let mut low = 0usize;
    let mut high = 1_048_576usize;
    assert!(encode_at_cap(high).is_ok());
    while low < high {
        let midpoint = low + (high - low) / 2;
        if encode_at_cap(midpoint).is_ok() {
            high = midpoint;
        } else {
            low = midpoint + 1;
        }
    }

    let exact = encode_at_cap(low).expect("measured exact lowered-cap encode");
    assert!(low > 0);
    assert!(matches!(
        encode_at_cap(low - 1),
        Err(EncodeError::AllocationTooLarge { .. })
    ));
    assert_eq!(
        exact,
        crate::encode_precomputed_htj2k_53(
            &super::super::test_precomputed_53_image(),
            &super::super::test_precomputed_53_options()
        )
        .expect("default-cap encode")
    );
}

#[test]
fn requested_cap_above_process_ceiling_is_clamped() {
    let above = encode_at_cap(usize::MAX).expect("above-ceiling request is clamped");
    let process = encode_at_cap(crate::DEFAULT_MAX_CODEC_BYTES).expect("process-cap encode");
    assert_eq!(above, process);
}
