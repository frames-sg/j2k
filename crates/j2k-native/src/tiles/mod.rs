// SPDX-License-Identifier: MIT OR Apache-2.0

//! T.800 (06/2019), Annex B. Rectangles include the upper left and exclude the
//! lower right. Constant-time counts let callers reject enormous precinct grids
//! before iterating or allocating. Callers supply all scratch storage.

mod cells;
mod code_block;
mod component;
pub(crate) mod header;
mod order;
mod rect;
mod resolution;
mod tile;

pub(crate) use cells::CellSize;
pub(crate) use code_block::CodeBlockGrid;
pub(crate) use component::{Component, ComponentParameters, GeometryError};
#[cfg(test)]
pub(crate) use header::{
    read_code_block, read_length, CodeBlockPlace, CodeBlockState, HeaderBits, HeaderError, TagTree,
    LBLOCK_START,
};
pub(crate) use order::{
    ChangeMemory, ChangedOrder, Cursor, OrderError, Packet, PacketOrder, Progression,
    ProgressionChange, Volume,
};
pub(crate) use rect::Rect;
#[cfg(test)]
pub(crate) use rect::Span;
pub(crate) use resolution::{Orientation, Resolution};
#[cfg(test)]
pub(crate) use tile::MAX_COMPONENTS;
pub(crate) use tile::{Tile, TileError};

#[cfg(test)]
mod tests;
