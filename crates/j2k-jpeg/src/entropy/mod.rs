// SPDX-License-Identifier: MIT OR Apache-2.0

pub(crate) mod block;
pub(crate) mod huffman;
pub(crate) mod progressive;
pub(crate) mod sequential;

#[expect(
    clippy::inline_always,
    reason = "measured entropy hot paths require cross-helper inlining"
)]
#[inline(always)]
pub(crate) fn invalid_huffman_symbol() -> crate::error::JpegError {
    crate::error::JpegError::HuffmanDecode {
        mcu: 0,
        reason: crate::error::HuffmanFailure::InvalidSymbol,
    }
}

/// T.81 §A.3.6 zigzag order. Stream coefficient `k` belongs at row-major index
/// `ZIGZAG[k]`.
pub(crate) const ZIGZAG: [u8; 64] = j2k_codec_math::jpeg::ZIGZAG;
