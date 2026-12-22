// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::batch_allocation::BatchMetadataRequest;

use super::{
    split_u64_words, Error, J2kPacketDescriptor, J2kPacketResolution, J2kPacketStateBlock,
    J2kPacketSubband,
};

pub(super) struct PacketLayout<'a, B> {
    pub(super) resolutions: &'a [J2kPacketResolution],
    pub(super) subbands: &'a [J2kPacketSubband],
    pub(super) blocks: &'a [B],
}

#[derive(Clone, Copy)]
pub(super) enum PacketSource<'a> {
    Host,
    Resident(&'a str),
}

impl PacketSource<'_> {
    fn error(&self, reason: &str) -> Error {
        let (prefix, path) = match self {
            Self::Host => ("", ""),
            Self::Resident(prefix) => (*prefix, "resident "),
        };
        Error::MetalKernel {
            message: format!("{prefix}Tier-2 Metal {path}packet {reason}"),
        }
    }
}

pub(super) struct PacketDescriptors {
    pub(super) descriptors: Vec<J2kPacketDescriptor>,
    pub(super) state_blocks: Vec<J2kPacketStateBlock>,
}

impl<B> PacketLayout<'_, B> {
    pub(super) fn build_descriptors(
        &self,
        input: &[j2k_native::J2kPacketizationPacketDescriptor],
        budget: &mut crate::batch_allocation::BatchMetadataBudget,
        unique_states: usize,
        state_capacity: usize,
        source: PacketSource<'_>,
        initial_state: impl Fn(&B) -> J2kPacketStateBlock,
    ) -> Result<PacketDescriptors, Error> {
        let labels = match source {
            PacketSource::Host => [
                "J2K Metal Tier-2 packet state offsets",
                "J2K Metal Tier-2 packet state blocks",
                "J2K Metal Tier-2 packet descriptors",
            ],
            PacketSource::Resident(_) => [
                "J2K Metal resident single packet state offsets",
                "J2K Metal resident single packet state blocks",
                "J2K Metal resident single packet descriptors",
            ],
        };
        let mut offsets = budget.try_vec(unique_states, labels[0])?;
        let mut state_blocks = budget.try_vec(state_capacity, labels[1])?;
        let mut descriptors = budget.try_vec(input.len(), labels[2])?;
        for descriptor in input {
            let packet = usize::try_from(descriptor.packet_index)
                .map_err(|_| source.error("descriptor packet index exceeds usize"))?;
            let resolution = self
                .resolutions
                .get(packet)
                .ok_or_else(|| source.error("descriptor packet index out of range"))?;
            let first = usize::try_from(resolution.subband_offset)
                .map_err(|_| source.error("descriptor subband offset exceeds usize"))?;
            let count = usize::try_from(resolution.subband_count)
                .map_err(|_| source.error("descriptor subband count exceeds usize"))?;
            let end = first
                .checked_add(count)
                .ok_or_else(|| source.error("descriptor subband range overflow"))?;
            let bands = self
                .subbands
                .get(first..end)
                .ok_or_else(|| source.error("descriptor subband range out of bounds"))?;
            let mut block_count = 0usize;
            for band in bands {
                let count = usize::try_from(band.block_count)
                    .map_err(|_| source.error("descriptor block count exceeds usize"))?;
                block_count = block_count
                    .checked_add(count)
                    .ok_or_else(|| source.error("descriptor block count overflow"))?;
            }
            let state_block_offset = if let Some(&(_, offset, previous_count)) = offsets
                .iter()
                .find(|(index, _, _)| *index == descriptor.state_index)
            {
                if previous_count != block_count {
                    return Err(source.error("descriptor state layout mismatch"));
                }
                offset
            } else {
                let offset = u32::try_from(state_blocks.len())
                    .map_err(|_| source.error("state block offset exceeds u32"))?;
                for band in bands {
                    let start = usize::try_from(band.block_offset)
                        .map_err(|_| source.error("state block offset exceeds usize"))?;
                    let count = usize::try_from(band.block_count)
                        .map_err(|_| source.error("state block count exceeds usize"))?;
                    let end = start
                        .checked_add(count)
                        .ok_or_else(|| source.error("state block range overflow"))?;
                    let blocks = self
                        .blocks
                        .get(start..end)
                        .ok_or_else(|| source.error("state block range out of bounds"))?;
                    state_blocks.extend(blocks.iter().map(&initial_state));
                }
                offsets.push((descriptor.state_index, offset, block_count));
                offset
            };
            let (precinct_lo, precinct_hi) = split_u64_words(descriptor.precinct);
            descriptors.push(J2kPacketDescriptor {
                packet_index: descriptor.packet_index,
                state_index: descriptor.state_index,
                layer: u32::from(descriptor.layer),
                resolution: descriptor.resolution,
                component: u32::from(descriptor.component),
                precinct_lo,
                precinct_hi,
                state_block_offset,
            });
        }
        Ok(PacketDescriptors {
            descriptors,
            state_blocks,
        })
    }
}

pub(super) struct PacketAllocationCounts {
    pub(super) resolutions: usize,
    pub(super) subbands: usize,
    pub(super) blocks: usize,
    pub(super) payload_bytes: usize,
    pub(super) unique_states: usize,
    pub(super) state_blocks: usize,
    pub(super) descriptors: usize,
}

impl PacketAllocationCounts {
    pub(super) fn new(
        resolutions: usize,
        subbands: usize,
        blocks: usize,
        payload_bytes: usize,
        descriptors: &[j2k_native::J2kPacketizationPacketDescriptor],
        source: PacketSource<'_>,
        block_count: impl Fn(u32) -> Result<usize, Error>,
    ) -> Result<Self, Error> {
        let labels = match source {
            PacketSource::Host => (
                "J2K Metal Tier-2 packet states",
                "J2K Metal Tier-2 packet state blocks",
            ),
            PacketSource::Resident(_) => (
                "J2K Metal resident single packet states",
                "J2K Metal resident single state blocks",
            ),
        };
        let mut unique_states = 0usize;
        let mut state_blocks = 0usize;
        for (index, descriptor) in descriptors.iter().enumerate() {
            if descriptors[..index]
                .iter()
                .any(|previous| previous.state_index == descriptor.state_index)
            {
                continue;
            }
            unique_states =
                crate::batch_allocation::checked_count_sum([unique_states, 1], labels.0)?;
            state_blocks = crate::batch_allocation::checked_count_sum(
                [state_blocks, block_count(descriptor.packet_index)?],
                labels.1,
            )?;
        }
        Ok(Self {
            resolutions,
            subbands,
            blocks,
            payload_bytes,
            unique_states,
            state_blocks,
            descriptors: descriptors.len(),
        })
    }

    pub(super) fn requests<Block>(&self) -> [BatchMetadataRequest; 7] {
        [
            BatchMetadataRequest::of::<J2kPacketResolution>(self.resolutions),
            BatchMetadataRequest::of::<J2kPacketSubband>(self.subbands),
            BatchMetadataRequest::of::<Block>(self.blocks),
            BatchMetadataRequest::of::<u8>(self.payload_bytes),
            BatchMetadataRequest::of::<(u32, u32, usize)>(self.unique_states),
            BatchMetadataRequest::of::<J2kPacketStateBlock>(self.state_blocks),
            BatchMetadataRequest::of::<J2kPacketDescriptor>(self.descriptors),
        ]
    }
}
