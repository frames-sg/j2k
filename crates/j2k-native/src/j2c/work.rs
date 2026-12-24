// SPDX-License-Identifier: MIT OR Apache-2.0

//! A limit on the packet structure a decode builds over all its tiles.
//!
//! One tile's precincts, code-blocks, layers and tag trees are held to the
//! decode memory cap, but they are released before the next tile. A header of
//! a hundred bytes can declare tens of thousands of tiles that each fill the
//! cap, so their sum is limited as well, by what the file and the output are
//! worth.

use alloc::sync::Arc;
use core::sync::atomic::{AtomicUsize, Ordering};

use super::codestream::MainHeader;
use super::tile::TileToDecode;
use crate::error::{DecodeError, Result};
use crate::measures::Dimensions;

/// Structure any decode may build, in KiB.
const BASE_KIB: u64 = 1 << 20;
/// Structure each byte of packet data allows for, in KiB. An ordinary packet
/// header takes well under this for each of its bytes.
const KIB_PER_PACKET_BYTE: u64 = 1;
/// Output samples that allow for one KiB of structure each time.
const OUTPUT_SAMPLES_PER_KIB: u64 = 64;
/// Samples of the image at full resolution that allow for one KiB of
/// structure each time. Code-blocks of 32 x 32 samples need a quarter of it,
/// so a thumbnail of a large blank image, which has next to no packet data,
/// stays within the limit.
const IMAGE_SAMPLES_PER_KIB: u64 = 1024;
/// The most that the size of the image allows for, in KiB: a header can declare
/// any size.
const MAX_IMAGE_KIB: u64 = 8 << 20;

/// What one step of a packet walk counts as, in bytes of structure.
const BYTES_PER_STEP: usize = 4;

/// The structure built so far in one decode, shared by its workers.
#[derive(Clone, Debug)]
pub(crate) struct StructureWork {
    built_kib: Arc<AtomicUsize>,
    limit_kib: usize,
}

impl Default for StructureWork {
    /// No limit beyond the memory cap, for a decode of a single tile.
    fn default() -> Self {
        Self {
            built_kib: Arc::new(AtomicUsize::new(0)),
            limit_kib: usize::MAX,
        }
    }
}

impl StructureWork {
    /// The limit for one decode of `tiles`.
    pub(crate) fn for_decode(main_header: &MainHeader<'_>, tiles: &[TileToDecode<'_>]) -> Self {
        let packet_bytes = tiles
            .iter()
            .flat_map(|tile| &tile.tile_parts)
            .fold(0_u64, |sum, part| {
                sum.saturating_add(part.packet_bytes() as u64)
            });
        let components = tiles.first().map_or(1, |tile| tile.components.len() as u64);
        let samples = |size: Dimensions| {
            u64::from(size.width)
                .saturating_mul(u64::from(size.height))
                .saturating_mul(components)
        };
        let grid = &main_header.grid;
        let limit = BASE_KIB
            .saturating_add(packet_bytes.saturating_mul(KIB_PER_PACKET_BYTE))
            .saturating_add(samples(grid.output_size()) / OUTPUT_SAMPLES_PER_KIB)
            .saturating_add(
                (samples(grid.image_area_size()) / IMAGE_SAMPLES_PER_KIB).min(MAX_IMAGE_KIB),
            );
        Self {
            built_kib: Arc::new(AtomicUsize::new(0)),
            limit_kib: usize::try_from(limit).unwrap_or(usize::MAX),
        }
    }

    /// Count `steps` of a packet walk that give no packet, before it starts.
    ///
    /// # Errors
    /// Returns `AllocationTooLarge` once the decode has passed its limit.
    pub(crate) fn charge_steps(&self, steps: u64) -> Result<()> {
        let steps = usize::try_from(steps).unwrap_or(usize::MAX);
        self.charge(steps.saturating_mul(BYTES_PER_STEP))
    }

    /// Count `bytes` of structure, before it is built.
    ///
    /// # Errors
    /// Returns `AllocationTooLarge` once the decode has passed its limit.
    pub(crate) fn charge(&self, bytes: usize) -> Result<()> {
        let kib = bytes.div_ceil(1024);
        // Each worker stops at its first refusal, so the sum can't wrap around.
        let before = self.built_kib.fetch_add(kib, Ordering::Relaxed);
        let built = before.saturating_add(kib);
        if built > self.limit_kib {
            return Err(DecodeError::AllocationTooLarge {
                what: "JPEG 2000 packet structure of all tiles",
                requested: built.saturating_mul(1024),
                cap: self.limit_kib.saturating_mul(1024),
            });
        }
        Ok(())
    }
}
