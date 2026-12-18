// SPDX-License-Identifier: MIT OR Apache-2.0

//! `j2k_test_support`'s lifting mismatch construction encoded by this
//! crate. The support crate builds it without this crate, so that this
//! crate's tests keep the features they are built with.

use j2k_test_support::lifting_mismatch_image;

use crate::{
    encode_precomputed_htj2k_53_with_mct, encode_precomputed_j2k_53_with_mct, EncodeOptions,
};

/// The constructed stream whose `f32` inverse 5/3 transform differs from
/// the integer one at one sample, every coefficient an integer `f32` holds
/// (see [`j2k_test_support::lifting_mismatch_image`]).
pub(crate) fn lifting_mismatch_codestream(
    high_throughput: bool,
    size: u32,
    components: u16,
) -> Vec<u8> {
    let image = lifting_mismatch_image(high_throughput, size, components);
    let options = EncodeOptions {
        num_decomposition_levels: image.levels,
        reversible: true,
        use_ht_block_coding: image.high_throughput,
        use_mct: image.mct,
        guard_bits: image.guard_bits,
        validate_high_throughput_codestream: false,
        ..EncodeOptions::default()
    };
    if image.high_throughput {
        encode_precomputed_htj2k_53_with_mct(&image.precomputed, &options, image.mct)
    } else {
        encode_precomputed_j2k_53_with_mct(&image.precomputed, &options, image.mct)
    }
    .expect("encode the lifting mismatch construction")
}
