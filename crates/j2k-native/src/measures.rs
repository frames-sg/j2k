// SPDX-License-Identifier: MIT OR Apache-2.0

//! Small groups of numbers that always travel together.

/// A width with its height.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Dimensions {
    pub(crate) width: u32,
    pub(crate) height: u32,
}

impl Dimensions {
    pub(crate) const fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }
}

/// A point on the reference grid or in a plane.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Position {
    pub(crate) x: u32,
    pub(crate) y: u32,
}

/// How many columns and rows become one column and one row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GridDivisor {
    pub(crate) columns: u32,
    pub(crate) rows: u32,
}

/// A width and a height given as exponents of two.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SizeExponents {
    pub(crate) width: u8,
    pub(crate) height: u8,
}

/// Lengths in bytes of the two codeword segments of an HT set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HtSegmentLengths {
    pub(crate) cleanup: u32,
    pub(crate) refinement: u32,
}

/// Bit depth and signedness of the samples of a component or an image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SampleFormat {
    pub(crate) bits: u8,
    pub(crate) signed: bool,
}

/// The two block coders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlockCoder {
    /// The coder of T.800 Annexes C and D.
    Part1,
    /// The HT block coder of T.814.
    HighThroughput,
}
