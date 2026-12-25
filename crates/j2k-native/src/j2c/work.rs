// SPDX-License-Identifier: MIT OR Apache-2.0

//! Per-tile memory limits cannot bound total work because each tile releases its
//! storage. Charge packet structures across the entire decode.

use alloc::sync::Arc;
use core::sync::atomic::{AtomicUsize, Ordering};

use super::codestream::MainHeader;
use super::tile::TileToDecode;
use crate::error::{DecodeError, Result};
use crate::measures::Dimensions;

const BASE_KIB: u64 = 1 << 20;
/// An ordinary packet header needs much less than 1 KiB of metadata per byte.
const KIB_PER_PACKET_BYTE: u64 = 1;
const OUTPUT_SAMPLES_PER_KIB: u64 = 64;
/// A blank thumbnail has almost no packet data. Allow for full-resolution
/// code-block metadata even when the output is small.
const IMAGE_SAMPLES_PER_KIB: u64 = 1024;
/// The header alone controls the declared image size.
const MAX_IMAGE_KIB: u64 = 8 << 20;

const BYTES_PER_STEP: usize = 4;

#[derive(Clone, Debug)]
pub(crate) struct StructureWork {
    built_kib: Arc<AtomicUsize>,
    limit_kib: usize,
}

impl Default for StructureWork {
    /// Single-tile decodes need only the memory cap.
    fn default() -> Self {
        Self {
            built_kib: Arc::new(AtomicUsize::new(0)),
            limit_kib: usize::MAX,
        }
    }
}

impl StructureWork {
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

    /// Empty progression ranges can consume work without emitting packets.
    pub(crate) fn charge_steps(&self, steps: u64) -> Result<()> {
        let steps = usize::try_from(steps).unwrap_or(usize::MAX);
        self.charge(steps.saturating_mul(BYTES_PER_STEP))
    }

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
