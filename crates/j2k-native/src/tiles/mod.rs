// SPDX-License-Identifier: MIT OR Apache-2.0

//! Tile geometry, packet orders and packet header fields of JPEG 2000, after
//! ITU-T T.800 (06/2019), Annex B.
//!
//! The module has three parts, which can be used on their own:
//!
//! - **Geometry** (B.3, B.5 to B.7): a [`Component`] holds the coding
//!   parameters of one component. [`Component::area`] and
//!   [`Component::resolution`] give the tile-component and its resolution
//!   levels; a [`Resolution`] gives its sub-bands and precincts, and
//!   [`CodeBlockGrid`] the code-blocks of a precinct in a sub-band.
//! - **Packet orders** (B.12): [`PacketOrder`] lists the packets of a [`Tile`]
//!   in one of the five progressions, [`ChangedOrder`] follows a list of
//!   progression order changes (A.6.6).
//! - **Packet header fields** (B.10): `read_code_block` and
//!   `read_length`, or the single fields in [`header`].
//!
//! Coordinates are `u32`. A rectangle contains its upper left corner and not
//! its lower right one. All counts and lookups take constant time, so a caller
//! can refuse a tile with 2^60 precincts before doing any work for it.
//!
//! Nothing here allocates. Where it needs memory it says how many
//! elements, and the caller lends a slice.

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
