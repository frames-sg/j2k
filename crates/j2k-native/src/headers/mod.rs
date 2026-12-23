// SPDX-License-Identifier: MIT OR Apache-2.0

//! Reads the headers of JPEG 2000 files: the marker segments of the main
//! header ([`segments`]) and the boxes of the JP2 format ([`boxes`]). Also
//! writes the marker segments that an encoder needs ([`writing`]).
//!
//! The formats are those of ITU-T T.800 (06/2019), Annexes A and I, with the
//! tolerance for real files that the documentation of each type states. Field
//! names of the standard are given in the documentation as `Xsiz` or `METH`.
//!
//! Nothing here allocates, and no input makes a function panic. Whatever a
//! segment or box repeats comes back as a [`View`]: a small `Copy` value that
//! points into the input, has been checked completely, knows its length and
//! can be iterated.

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
