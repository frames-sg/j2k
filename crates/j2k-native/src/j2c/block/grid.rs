// SPDX-License-Identifier: MIT OR Apache-2.0

//! The state of all coefficients of a block, in words of 16 columns by one
//! stripe.

use alloc::vec::Vec;

use crate::j2c::block::contexts::{Around, Signs};
use crate::j2c::block::Error;

/// Limits of A.6.1, Table A.18: 2^10 on each side and 2^12 for the area.
const MAX_SIDE: usize = 1024;
const MAX_AREA: usize = 4096;
/// Columns in a word.
pub(crate) const COLUMNS: usize = 16;
/// Rows in a stripe (D.1).
pub(crate) const ROWS: usize = 4;

/// State of the coefficients of one word.
#[derive(Clone, Copy, Default)]
pub(crate) struct Cell {
    pub(crate) signs: Signs,
    /// Coded in the significance propagation pass of the current bit-plane.
    pub(crate) visited: u64,
    /// Refined at least once.
    pub(crate) refined: u64,
}

/// Stands for the words of the next stripe with vertically causal contexts.
static EMPTY_ROW: [Cell; 3] = [Cell {
    signs: Signs {
        significant: 0,
        negative: 0,
    },
    visited: 0,
    refined: 0,
}; 3];

/// Size of a block in coefficients and in words.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Shape {
    pub(crate) width: usize,
    pub(crate) height: usize,
}

impl Shape {
    pub(crate) fn new(width: usize, height: usize) -> Result<Self, Error> {
        let sides = 1..=MAX_SIDE;
        if !sides.contains(&width) || !sides.contains(&height) || width * height > MAX_AREA {
            return Err(Error::InvalidSize);
        }
        Ok(Self { width, height })
    }

    /// Checks that rows `stride` samples apart fit into a buffer of `len`.
    pub(crate) fn check_buffer(self, len: usize, stride: usize) -> Result<(), Error> {
        let needed = stride
            .checked_mul(self.height - 1)
            .and_then(|start| start.checked_add(self.width));
        match needed {
            Some(needed) if stride >= self.width && needed <= len => Ok(()),
            _ => Err(Error::BufferTooSmall),
        }
    }

    /// Words in a stripe.
    pub(crate) fn columns(self) -> usize {
        self.width.div_ceil(COLUMNS)
    }

    pub(crate) fn stripes(self) -> usize {
        self.height.div_ceil(ROWS)
    }

    /// Words in the block.
    pub(crate) fn words(self) -> usize {
        self.columns() * self.stripes()
    }

    /// Words in `bitplanes` bit-planes, unless there are more than `limit`.
    pub(crate) fn plane_words(self, bitplanes: u8, limit: u8) -> Result<usize, Error> {
        if bitplanes > limit {
            return Err(Error::TooManyBitplanes);
        }
        Ok(self.words() * usize::from(bitplanes))
    }

    /// The bits of a word that belong to the block.
    #[inline]
    pub(crate) fn valid(self, stripe: usize, column: usize) -> u64 {
        let columns = (self.width - column * COLUMNS).min(COLUMNS);
        let rows = (self.height - stripe * ROWS).min(ROWS);
        // One set bit for each row, repeated for each column.
        let row_bits = 0x1111_1111_1111_1111 * ((1 << rows) - 1);
        row_bits & (u64::MAX >> (64 - 4 * columns))
    }
}

/// The words of a block with a border of empty words around them.
#[derive(Default)]
pub(crate) struct Grid {
    pub(crate) shape: Shape,
    cells: Vec<Cell>,
}

/// A point on the reference grid or in a plane.
pub(crate) struct Position<'a> {
    pub(crate) cell: &'a mut Cell,
    /// The words around it in their latest state.
    pub(crate) around: Around,
    /// The bits that belong to the block.
    pub(crate) valid: u64,
    /// Number of the word within the block.
    pub(crate) index: usize,
}

impl Grid {
    pub(crate) const EMPTY: Self = Self {
        shape: Shape {
            width: 0,
            height: 0,
        },
        cells: Vec::new(),
    };

    fn len(shape: Shape) -> usize {
        (shape.columns() + 2) * (shape.stripes() + 2)
    }

    /// Bytes that a block of this shape needs.
    pub(crate) fn bytes(shape: Shape) -> usize {
        Self::len(shape) * size_of::<Cell>()
    }

    pub(crate) fn allocated_bytes(&self) -> usize {
        self.cells.capacity() * size_of::<Cell>()
    }

    /// Makes room for a block, dropping the state.
    pub(crate) fn reserve(&mut self, shape: Shape) -> Result<(), Error> {
        self.cells.clear();
        self.cells.try_reserve_exact(Self::len(shape))?;
        Ok(())
    }

    /// Prepares for a block in which nothing is significant.
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    pub(crate) fn reset(&mut self, shape: Shape) -> Result<(), Error> {
        self.reserve(shape)?;
        self.cells.resize(Self::len(shape), Cell::default());
        self.shape = shape;
        Ok(())
    }

    /// The state of one word.
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    #[cfg_attr(not(target_arch = "x86_64"), inline)]
    pub(crate) fn cell(&self, index: usize) -> Option<&Cell> {
        let columns = self.shape.columns();
        let (stripe, column) = (index / columns, index % columns);
        self.cells.get((stripe + 1) * (columns + 2) + column + 1)
    }
}

/// Goes through the words of a grid in scan order.
///
/// This is not a function that takes a closure, because closures cannot be marked
/// to be inlined always.
pub(crate) struct Scan {
    shape: Shape,
    /// Report the words of the next stripe as insignificant (D.7).
    causal: bool,
    stripe: usize,
    column: usize,
    index: usize,
}

impl Scan {
    #[inline(always)]
    pub(crate) fn new(grid: &Grid, causal: bool) -> Self {
        Self {
            shape: grid.shape,
            causal,
            stripe: 0,
            column: 0,
            index: 0,
        }
    }

    /// The next word. Ends after the last one; no other lookup fails, because
    /// `Grid::reset` makes room for all words and their border.
    #[inline(always)]
    pub(crate) fn next<'a>(&mut self, grid: &'a mut Grid) -> Option<Position<'a>> {
        let columns = self.shape.columns();
        if self.column == columns {
            self.column = 0;
            self.stripe += 1;
        }
        if self.stripe == self.shape.stripes() {
            return None;
        }
        let stride = columns + 2;
        let start = self.stripe * stride + self.column;
        let cells = grid.cells.get_mut(start..start + 2 * stride + 3)?;
        let (above, rest) = cells.split_at_mut(stride);
        let (middle, below) = rest.split_at_mut(stride);
        let below = if self.causal { &EMPTY_ROW } else { &*below };
        let [a, b, c] = above.first_chunk()?;
        let [d, cell, f] = middle.first_chunk_mut()?;
        let [g, h, i] = below.first_chunk()?;
        let position = Position {
            around: [
                [a.signs, b.signs, c.signs],
                [d.signs, Signs::default(), f.signs],
                [g.signs, h.signs, i.signs],
            ],
            cell,
            valid: self.shape.valid(self.stripe, self.column),
            index: self.index,
        };
        self.column += 1;
        self.index += 1;
        Some(position)
    }
}
