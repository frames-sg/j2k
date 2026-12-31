// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;
use core::ops::Deref;

use super::{TilePartEnd, TileToDecode};

#[derive(Debug)]
pub(crate) struct ParsedTiles<'a> {
    tiles: Vec<TileToDecode<'a>>,
    structural_workspace_bytes: usize,
    metadata_owner_bytes: usize,
    end: TilePartEnd,
}

impl<'a> ParsedTiles<'a> {
    #[cfg(feature = "std")]
    pub(crate) fn build_packet_directory(
        &self,
        header: &super::MainHeader<'_>,
        retained_live_bytes: usize,
        max_directory_bytes: usize,
    ) -> Option<super::super::segment::directory::PacketDirectory> {
        // A directory covers every packet of the tile, which a codestream
        // that has not arrived in full may not hold.
        if self.tiles.len() != 1 || max_directory_bytes == 0 || self.end != TilePartEnd::Complete {
            return None;
        }
        super::super::segment::directory::PacketDirectory::prepare(
            &self.tiles[0],
            header,
            retained_live_bytes,
            max_directory_bytes,
        )
        .ok()
        .flatten()
    }

    #[cfg(feature = "std")]
    pub(crate) fn set_packet_directory(
        &mut self,
        directory: Option<alloc::sync::Arc<super::super::segment::directory::PacketDirectory>>,
    ) {
        if self.tiles.len() == 1 {
            self.tiles[0].packet_index = directory;
        }
    }

    pub(super) fn new(
        tiles: Vec<TileToDecode<'a>>,
        structural_workspace_bytes: usize,
        metadata_owner_bytes: usize,
        end: TilePartEnd,
    ) -> Self {
        Self {
            tiles,
            structural_workspace_bytes,
            metadata_owner_bytes,
            end,
        }
    }

    pub(in crate::j2c) fn ppm_misaligned(&self) -> bool {
        self.end == TilePartEnd::MisalignedPpm
    }

    pub(crate) fn structural_workspace_bytes(&self) -> usize {
        self.structural_workspace_bytes
    }

    pub(crate) fn metadata_owner_bytes(&self) -> usize {
        self.metadata_owner_bytes
    }
}

impl<'a> Deref for ParsedTiles<'a> {
    type Target = [TileToDecode<'a>];

    fn deref(&self) -> &[TileToDecode<'a>] {
        self.tiles.as_slice()
    }
}
