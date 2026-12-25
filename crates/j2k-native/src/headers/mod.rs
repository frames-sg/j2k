// SPDX-License-Identifier: MIT OR Apache-2.0

//! JPEG 2000 marker segments and JP2 boxes follow T.800 (06/2019), Annexes A and
//! I. Parsers must handle arbitrary input without allocation or panic. A [`View`]
//! borrows a fully validated sequence from the input.

pub(crate) mod boxes;
mod depth;
mod reader;
pub(crate) mod segments;
mod view;
pub(crate) mod writing;

pub(crate) use depth::BitDepth;
pub(crate) use view::View;

#[cfg(test)]
mod tests;
