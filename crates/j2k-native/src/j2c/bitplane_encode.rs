// SPDX-License-Identifier: MIT OR Apache-2.0

//! Encoding of classic (Part 1) code-blocks for the codec: the checks and
//! memory plan of a block, and the segment list and distortions that rate
//! control works with. The coding passes themselves are in [`super::block`].

use alloc::vec::Vec;

use super::block::{Block, BlockEncoder, Encoded, Error, Orientation, Style};
use super::build::SubBandKind;
use super::codestream::CodeBlockStyle;
use super::coefficient_view::{CoefficientBlockView, SignedCoefficient};
use super::encode::allocation::try_untracked_vec;
#[cfg(target_arch = "x86_64")]
use crate::math::{dispatch, Level};
use crate::measures::HtSegmentLengths;
use crate::{EncodeError, EncodeResult};

mod allocation;
mod distortion;
mod tokens;

pub(crate) use self::allocation::classic_worker_allocation;
use self::distortion::segment_distortion_delta_view;
pub(crate) use self::tokens::try_pack_classic_selective_bypass_tier1_tokens;
#[cfg(test)]
pub(crate) use self::tokens::{
    pack_classic_selective_bypass_tier1_tokens, ClassicTier1TokenSegment,
};

/// An encoded code-block.
#[derive(Debug)]
pub(crate) struct EncodedBlock {
    /// The compressed bitstream data.
    pub(crate) bytes: Vec<u8>,
    /// Number of coding passes actually generated.
    pub(crate) pass_count: u8,
    /// Bit-planes above the highest one that has a 1.
    pub(crate) zero_bit_planes: u8,
    pub(crate) ht_lengths: HtSegmentLengths,
    /// Significance-propagation prefix length within the HT refinement segment.
    pub(crate) sig_prop_length: u32,
    /// Magnitude-refinement suffix length within the HT refinement segment.
    pub(crate) mag_ref_length: u32,
    /// Per-pass squared-error reductions used by HT post-compression rate control.
    pub(crate) error_reductions: [f64; 3],
}

/// One codeword segment of [`EncodedPart1Block`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct EncodedPart1Segment {
    /// Of its first byte in the block's bytes.
    pub(crate) byte_offset: u32,
    pub(crate) byte_count: u32,
    pub(crate) first_pass: u8,
    /// The pass after its last one.
    pub(crate) end_pass: u8,
    /// By how much it lowers the squared error.
    pub(crate) error_reduction: f64,
    /// False for raw bits (selective arithmetic coding bypass).
    pub(crate) arithmetic_coded: bool,
}

/// An encoded Part 1 code-block with its codeword segments.
#[derive(Debug)]
pub(crate) struct EncodedPart1Block {
    pub(crate) bytes: Vec<u8>,
    pub(crate) segments: Vec<EncodedPart1Segment>,
    pub(crate) pass_count: u8,
    pub(crate) zero_bit_planes: u8,
}

/// What a worker keeps from block to block.
#[derive(Default)]
pub(crate) struct ClassicEncodeWorkspace {
    encoder: BlockEncoder,
}

fn block_style(style: CodeBlockStyle) -> Style {
    Style {
        bypass: style.bypass(),
        reset_contexts: style.reset(),
        terminate_each_pass: style.terminate_each_pass(),
        vertically_causal: style.vertically_causal(),
        predictable_termination: false,
        segmentation_symbols: style.segmentation_symbols(),
    }
}

/// Encode every coding pass of a block that has at most `total_bitplanes`
/// magnitude bit-planes.
fn encode<'w, T: SignedCoefficient>(
    coefficients: CoefficientBlockView<'_, T>,
    sub_band_kind: SubBandKind,
    total_bitplanes: u8,
    style: Style,
    workspace: &'w mut ClassicEncodeWorkspace,
) -> EncodeResult<Encoded<'w>> {
    let plan =
        classic_worker_allocation(coefficients.width(), coefficients.height(), total_bitplanes)?;
    let block = Block {
        width: coefficients.width(),
        height: coefficients.height(),
        orientation: match sub_band_kind {
            SubBandKind::LL => Orientation::LL,
            SubBandKind::HL => Orientation::HL,
            SubBandKind::LH => Orientation::LH,
            SubBandKind::HH => Orientation::HH,
        },
        style,
    };
    let (samples, stride) = coefficients.strided();
    let coder = &mut workspace.encoder;
    // As for the decoder, x86-64 needs LZCNT and BMI2 for speed.
    #[cfg(target_arch = "x86_64")]
    let encoded = dispatch!(Level::new(), simd => {
        let _ = simd;
        coder.encode(&block, samples, stride, None)
    });
    #[cfg(not(target_arch = "x86_64"))]
    let encoded = coder.encode(&block, samples, stride, None);
    let encoded = encoded.map_err(|error| match error {
        Error::OutOfMemory => EncodeError::HostAllocationFailed {
            what: "classic Tier-1 encoder workspace",
            bytes: plan.scratch_bytes,
        },
        _ => EncodeError::InternalInvariant {
            what: "classic Tier-1 encoder rejected a checked code-block",
        },
    })?;
    if encoded.bitplanes() > total_bitplanes {
        return Err(EncodeError::InvalidInput {
            what: "classic code-block magnitude exceeds configured bitplane count",
        });
    }
    if encoded.data().len() > plan.payload_bytes {
        return Err(EncodeError::InternalInvariant {
            what: "classic Tier-1 payload exceeded its checked bound",
        });
    }
    Ok(encoded)
}

fn copy_payload(data: &[u8]) -> EncodeResult<Vec<u8>> {
    let mut copy = try_untracked_vec(data.len(), "classic Tier-1 payload")?;
    copy.extend_from_slice(data);
    Ok(copy)
}

/// Encode one block in the default style, as one codeword segment.
/// `total_bitplanes` is `Mb` of its sub-band (T.800 E.1).
pub(crate) fn try_encode_code_block_view<T: SignedCoefficient>(
    coefficients: CoefficientBlockView<'_, T>,
    sub_band_kind: SubBandKind,
    total_bitplanes: u8,
    workspace: &mut ClassicEncodeWorkspace,
) -> EncodeResult<EncodedBlock> {
    let encoded = encode(
        coefficients,
        sub_band_kind,
        total_bitplanes,
        Style::default(),
        workspace,
    )?;
    Ok(EncodedBlock {
        bytes: copy_payload(encoded.data())?,
        pass_count: encoded.passes(),
        zero_bit_planes: total_bitplanes - encoded.bitplanes(),
        ht_lengths: HtSegmentLengths {
            cleanup: 0,
            refinement: 0,
        },
        sig_prop_length: 0,
        mag_ref_length: 0,
        error_reductions: [0.0; 3],
    })
}

/// [`try_encode_code_block_view`] for `width * height` coefficients without
/// gaps, for a worker that codes many blocks with one `workspace`.
pub(crate) fn try_encode_code_block_in_workspace<T: SignedCoefficient>(
    coefficients: &[T],
    width: u32,
    height: u32,
    sub_band_kind: SubBandKind,
    total_bitplanes: u8,
    workspace: &mut ClassicEncodeWorkspace,
) -> EncodeResult<EncodedBlock> {
    let coefficients =
        CoefficientBlockView::try_contiguous(coefficients, width as usize, height as usize)?;
    try_encode_code_block_view(coefficients, sub_band_kind, total_bitplanes, workspace)
}

/// [`try_encode_code_block_in_workspace`] for a single block.
pub(crate) fn try_encode_code_block<T: SignedCoefficient>(
    coefficients: &[T],
    width: u32,
    height: u32,
    sub_band_kind: SubBandKind,
    total_bitplanes: u8,
) -> EncodeResult<EncodedBlock> {
    try_encode_code_block_in_workspace(
        coefficients,
        width,
        height,
        sub_band_kind,
        total_bitplanes,
        &mut ClassicEncodeWorkspace::default(),
    )
}

/// Encode one block in any `style`, with the list of its codeword segments
/// and how much each one reduces the distortion.
pub(crate) fn try_encode_code_block_segments<T: SignedCoefficient>(
    coefficients: &[T],
    width: u32,
    height: u32,
    sub_band_kind: SubBandKind,
    total_bitplanes: u8,
    style: CodeBlockStyle,
) -> EncodeResult<EncodedPart1Block> {
    let coefficients =
        CoefficientBlockView::try_contiguous(coefficients, width as usize, height as usize)?;
    // The segment of a block that is never terminated early has always been
    // weighted by the sub-band's bit-planes, others by the block's own.
    let weigh_by_sub_band = style.one_codeword_segment();
    let style = block_style(style);
    let mut workspace = ClassicEncodeWorkspace::default();
    let encoded = encode(
        coefficients,
        sub_band_kind,
        total_bitplanes,
        style,
        &mut workspace,
    )?;
    let weighted_bitplanes = if weigh_by_sub_band {
        total_bitplanes
    } else {
        encoded.bitplanes()
    };
    let mut segments =
        try_untracked_vec(encoded.segments().len(), "classic Tier-1 segment metadata")?;
    let (mut data_offset, mut start_coding_pass) = (0, 0);
    for segment in encoded.segments() {
        let end_coding_pass = start_coding_pass + segment.passes;
        let data_length =
            u32::try_from(segment.data.len()).map_err(|_| EncodeError::InternalInvariant {
                what: "classic Tier-1 segment length exceeds u32",
            })?;
        segments.push(EncodedPart1Segment {
            byte_offset: data_offset,
            byte_count: data_length,
            first_pass: start_coding_pass,
            end_pass: end_coding_pass,
            error_reduction: segment_distortion_delta_view(
                coefficients,
                start_coding_pass,
                end_coding_pass,
                weighted_bitplanes,
            ),
            arithmetic_coded: !style.is_raw(start_coding_pass.into()),
        });
        data_offset += data_length;
        start_coding_pass = end_coding_pass;
    }
    Ok(EncodedPart1Block {
        bytes: copy_payload(encoded.data())?,
        segments,
        pass_count: encoded.passes(),
        zero_bit_planes: total_bitplanes - encoded.bitplanes(),
    })
}

#[cfg(test)]
pub(crate) fn encode_code_block_segments_with_style<T: SignedCoefficient>(
    coefficients: &[T],
    width: u32,
    height: u32,
    sub_band_kind: SubBandKind,
    total_bitplanes: u8,
    style: CodeBlockStyle,
) -> EncodedPart1Block {
    try_encode_code_block_segments(
        coefficients,
        width,
        height,
        sub_band_kind,
        total_bitplanes,
        style,
    )
    .expect("test classic segmented encode")
}

#[cfg(test)]
mod tests;
