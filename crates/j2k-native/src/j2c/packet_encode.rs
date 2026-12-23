//! Forms the packets of a codestream (T.800 Annex B).
//!
//! The facade keeps packet data contracts separate from state planning,
//! checked header coding, retained-input accounting, and final assembly.

use alloc::vec::Vec;

mod accelerator_ownership;

/// A code-block's share of one packet.
#[derive(Debug)]
pub(crate) struct PacketCodeBlock {
    pub(crate) bytes: Vec<u8>,
    pub(crate) ht_lengths: HtSegmentLengths,
    /// Bytes of the refinement segment that belong to the `SigProp` pass.
    pub(crate) sig_prop_length: u32,
    /// Bytes of the refinement segment that belong to the `MagRef` pass.
    pub(crate) mag_ref_length: u32,
    /// By how much cleanup, `SigProp` and `MagRef` each lower the squared error.
    pub(crate) error_reductions: [f64; 3],
    /// Passes in this packet only.
    pub(crate) pass_count: u8,
    /// Of the Part 1 codeword segments in this packet.
    pub(crate) segment_lengths: Vec<u32>,
    pub(crate) zero_bit_planes: u8,
    /// Whether an earlier packet included the block.
    pub(crate) included_before: bool,
    /// Lblock as it is before this packet.
    pub(crate) lblock: u32,
    pub(crate) block_coder: BlockCoder,
}

/// The code-blocks of one sub-band in one precinct, for one packet.
#[derive(Debug)]
pub(crate) struct PacketSubBand {
    /// In raster order.
    pub(crate) code_blocks: Vec<PacketCodeBlock>,
    pub(crate) blocks_across: u32,
    pub(crate) blocks_down: u32,
}

/// All that goes into one packet.
#[derive(Debug)]
pub(crate) struct PacketContents {
    pub(crate) sub_bands: Vec<PacketSubBand>,
}

/// Which packet it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PacketIdentity {
    /// Its place in the output, counted in packets.
    pub(crate) output_index: u32,
    /// The precinct state (tag trees, Lblock) that it continues.
    pub(crate) state_index: u32,
    pub(crate) layer: u8,
    pub(crate) resolution: u32,
    pub(crate) component: u16,
    pub(crate) precinct: u64,
}

/// The packets of a tile, written.
pub(crate) struct WrittenTilePackets {
    pub(crate) bytes: Vec<u8>,
    /// One for each packet, for PLT and PLM.
    pub(crate) packet_lengths: Vec<u32>,
    /// One for each packet if headers are kept apart, for PPM and PPT.
    pub(crate) separate_headers: Vec<Vec<u8>>,
    /// The magnitude bound that CAP needs for this tile.
    pub(crate) ht_magnitude_bound: Option<u8>,
}

/// What the packet writer puts around packet headers.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct PacketFraming {
    pub(crate) sop: bool,
    pub(crate) eph: bool,
    /// Whether headers are kept apart from the bodies.
    pub(crate) headers_apart: bool,
}

mod form;
mod header;
mod ownership;
mod state;
mod view;

pub(crate) use accelerator_ownership::{
    packet_metadata_retained_bytes, packetized_tile_retained_bytes,
};
pub(crate) use form::{
    form_borrowed_packetization_scalar,
    form_tile_bitstream_with_public_descriptors_and_retained_baseline,
};
pub(crate) use ownership::owned_packet_retained_bytes_for_public_descriptors;

#[cfg(test)]
use form::{
    form_packet, form_tile_bitstream, form_tile_bitstream_for_progression,
    form_tile_bitstream_with_descriptors,
};

use crate::measures::{BlockCoder, HtSegmentLengths};
#[cfg(test)]
use crate::packet_math::bits_for_ht_cleanup_length;
#[cfg(test)]
use crate::writer::StuffedBitWriter;
#[cfg(test)]
use header::{
    encode_classic_segment_lengths, encode_length, encode_num_coding_passes,
    encode_num_ht_coding_passes, ht_segment_lengths,
};

#[cfg(test)]
mod tests;
