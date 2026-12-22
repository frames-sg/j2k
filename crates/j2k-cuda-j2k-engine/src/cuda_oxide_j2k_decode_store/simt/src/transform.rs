// SPDX-License-Identifier: MIT OR Apache-2.0

//! Inverse JPEG 2000 color transform for final-store kernels.

use crate::{fused_mul_add_f32, sample::floor_f32};
use j2k_codec_math::mct::{ICT_INV_B_CB, ICT_INV_G_CB, ICT_INV_G_CR, ICT_INV_R_CR, RCT_QUARTER};

#[inline(always)]
pub(crate) fn inverse_mct_sample(
    src0: f32,
    src1: f32,
    src2: f32,
    irreversible97: u32,
) -> (f32, f32, f32) {
    if irreversible97 != 0 {
        (
            fused_mul_add_f32(src2, ICT_INV_R_CR, src0),
            fused_mul_add_f32(
                src2,
                ICT_INV_G_CR,
                fused_mul_add_f32(src1, ICT_INV_G_CB, src0),
            ),
            fused_mul_add_f32(src1, ICT_INV_B_CB, src0),
        )
    } else {
        let green = src0 - floor_f32((src2 + src1) * RCT_QUARTER);
        (src2 + green, green, src1 + green)
    }
}
