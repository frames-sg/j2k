// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{PacketCodeBlock, PacketContents, PacketIdentity, PacketSubBand};
use crate::measures::BlockCoder;
use crate::{
    J2kPacketizationBlockCodingMode, J2kPacketizationCodeBlock, J2kPacketizationPacketDescriptor,
    J2kPacketizationResolution, J2kPacketizationSubband,
};

pub(super) trait PacketCodeBlockAccess: Sync {
    fn bytes(&self) -> &[u8];
    fn cleanup_length(&self) -> u32;
    fn refinement_length(&self) -> u32;
    fn pass_count(&self) -> u8;
    fn segment_lengths(&self) -> &[u32];
    fn zero_bit_planes(&self) -> u8;
    fn included_before(&self) -> bool;
    fn lblock(&self) -> u32;
    fn block_coder(&self) -> BlockCoder;
}

pub(super) trait PacketSubBandAccess: Sync {
    type CodeBlock: PacketCodeBlockAccess;

    fn code_blocks(&self) -> &[Self::CodeBlock];
    fn blocks_across(&self) -> u32;
    fn blocks_down(&self) -> u32;
}

pub(super) trait PacketContentsAccess: Sync {
    type SubBand: PacketSubBandAccess;

    fn sub_bands(&self) -> &[Self::SubBand];
}

pub(super) trait PacketIdentityAccess: Sync {
    fn output_index(&self) -> u32;
    fn state_index(&self) -> u32;
    fn layer(&self) -> u8;
}

impl PacketCodeBlockAccess for PacketCodeBlock {
    fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    fn cleanup_length(&self) -> u32 {
        self.ht_lengths.cleanup
    }

    fn refinement_length(&self) -> u32 {
        self.ht_lengths.refinement
    }

    fn pass_count(&self) -> u8 {
        self.pass_count
    }

    fn segment_lengths(&self) -> &[u32] {
        &self.segment_lengths
    }

    fn zero_bit_planes(&self) -> u8 {
        self.zero_bit_planes
    }

    fn included_before(&self) -> bool {
        self.included_before
    }

    fn lblock(&self) -> u32 {
        self.lblock
    }

    fn block_coder(&self) -> BlockCoder {
        self.block_coder
    }
}

impl PacketSubBandAccess for PacketSubBand {
    type CodeBlock = PacketCodeBlock;

    fn code_blocks(&self) -> &[PacketCodeBlock] {
        &self.code_blocks
    }

    fn blocks_across(&self) -> u32 {
        self.blocks_across
    }

    fn blocks_down(&self) -> u32 {
        self.blocks_down
    }
}

impl PacketContentsAccess for PacketContents {
    type SubBand = PacketSubBand;

    fn sub_bands(&self) -> &[PacketSubBand] {
        &self.sub_bands
    }
}

impl PacketIdentityAccess for PacketIdentity {
    fn output_index(&self) -> u32 {
        self.output_index
    }

    fn state_index(&self) -> u32 {
        self.state_index
    }

    fn layer(&self) -> u8 {
        self.layer
    }
}

impl PacketCodeBlockAccess for J2kPacketizationCodeBlock<'_> {
    fn bytes(&self) -> &[u8] {
        self.data
    }

    fn cleanup_length(&self) -> u32 {
        self.ht_cleanup_length
    }

    fn refinement_length(&self) -> u32 {
        self.ht_refinement_length
    }

    fn pass_count(&self) -> u8 {
        self.num_coding_passes
    }

    fn segment_lengths(&self) -> &[u32] {
        &[]
    }

    fn zero_bit_planes(&self) -> u8 {
        self.num_zero_bitplanes
    }

    fn included_before(&self) -> bool {
        self.previously_included
    }

    fn lblock(&self) -> u32 {
        self.l_block
    }

    fn block_coder(&self) -> BlockCoder {
        match self.block_coding_mode {
            J2kPacketizationBlockCodingMode::Classic => BlockCoder::Part1,
            J2kPacketizationBlockCodingMode::HighThroughput => BlockCoder::HighThroughput,
        }
    }
}

impl<'a> PacketSubBandAccess for J2kPacketizationSubband<'a> {
    type CodeBlock = J2kPacketizationCodeBlock<'a>;

    fn code_blocks(&self) -> &[J2kPacketizationCodeBlock<'a>] {
        &self.code_blocks
    }

    fn blocks_across(&self) -> u32 {
        self.num_cbs_x
    }

    fn blocks_down(&self) -> u32 {
        self.num_cbs_y
    }
}

impl<'a> PacketContentsAccess for J2kPacketizationResolution<'a> {
    type SubBand = J2kPacketizationSubband<'a>;

    fn sub_bands(&self) -> &[J2kPacketizationSubband<'a>] {
        &self.subbands
    }
}

impl PacketIdentityAccess for J2kPacketizationPacketDescriptor {
    fn output_index(&self) -> u32 {
        self.packet_index
    }

    fn state_index(&self) -> u32 {
        self.state_index
    }

    fn layer(&self) -> u8 {
        self.layer
    }
}
