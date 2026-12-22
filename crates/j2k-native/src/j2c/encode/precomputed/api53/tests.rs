// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use crate::EncodeError;

struct FailingHtBatchAccelerator;

impl J2kEncodeStageAccelerator for FailingHtBatchAccelerator {
    fn encode_ht_code_blocks(
        &mut self,
        _jobs: &[crate::J2kHtCodeBlockEncodeJob<'_>],
    ) -> crate::J2kEncodeStageResult<Option<Vec<crate::EncodedHtJ2kCodeBlock>>> {
        Err(crate::J2kEncodeStageError::internal_invariant(
            "injected precomputed 5/3 Tier-1 failure",
        ))
    }
}

#[test]
fn public_precomputed_53_keeps_invalid_input_and_accelerator_categories() {
    let mut invalid = super::super::test_precomputed_53_image();
    invalid.width = 0;
    assert_eq!(
        encode_precomputed_htj2k_53(&invalid, &super::super::test_precomputed_53_options()),
        Err(EncodeError::InvalidInput {
            what: "invalid dimensions",
        })
    );

    let error = encode_precomputed_htj2k_53_with_accelerator(
        &super::super::test_precomputed_53_image(),
        &super::super::test_precomputed_53_options(),
        &mut FailingHtBatchAccelerator,
    )
    .expect_err("accelerator failure must remain typed");
    assert_eq!(
        error,
        EncodeError::Accelerator {
            operation: "HT Tier-1 code-block batch encode",
            source: crate::J2kEncodeStageError::internal_invariant(
                "injected precomputed 5/3 Tier-1 failure",
            ),
        }
    );

    let mut invalid_dwt = super::super::test_precomputed_53_image();
    invalid_dwt.components[0].dwt.ll.clear();
    assert_eq!(
        encode_precomputed_htj2k_53(&invalid_dwt, &super::super::test_precomputed_53_options()),
        Err(EncodeError::InvalidInput {
            what: "accelerated DWT output length mismatch",
        })
    );
}

/// Precomputed 5/3 shares the 9/7 rule: a caller's `component_sampling` must
/// equal the coefficient image's sampling and is never overwritten.
#[test]
fn precomputed_53_rejects_requested_sampling_that_differs_from_the_image() {
    for (requested, accepted) in [
        (None, true),
        (Some(vec![(1, 1)]), true),
        (Some(vec![(2, 1)]), false),
        (Some(vec![(1, 1), (1, 1)]), false),
    ] {
        let options = EncodeOptions {
            component_sampling: requested.clone(),
            ..super::super::test_precomputed_53_options()
        };
        let outcome =
            encode_precomputed_htj2k_53(&super::super::test_precomputed_53_image(), &options)
                .map(drop);
        if accepted {
            assert_eq!(outcome, Ok(()), "{requested:?}");
        } else {
            assert_eq!(
                outcome,
                Err(EncodeError::InvalidInput {
                    what: "component sampling differs from the coefficient image's sampling",
                }),
                "{requested:?}"
            );
        }
    }
}
