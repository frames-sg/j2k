// SPDX-License-Identifier: MIT OR Apache-2.0

//! The three coding passes of D.3, shared by the decoder and the encoder.
//!
//! A pass visits the block word by word. Within a word, the coefficients that
//! the pass codes form a bit set, so all others cost nothing. Only the word
//! itself changes while it is coded, and its state stays in local variables. The
//! state of the coder is moved into a local variable, too: a parameter of that size
//! is passed by address and would be written to memory after each symbol.
//!
//! On x86-64, everything on the hot path is inlined into the caller. A caller that
//! is compiled for more instruction set extensions than the rest of the program
//! then gets passes compiled for them too. On other targets each pass is a
//! function of its own, which was measured to be faster.

use core::marker::PhantomData;

use crate::j2c::block::contexts::{
    Around, Band, DiagonalHighPass, HorizontalHighPass, NeighbourSigns, Neighbours, Signs,
    VerticalHighPass, TOP_ROW,
};
use crate::j2c::block::grid::{Grid, Scan};
use crate::j2c::block::style::PassKind;
use crate::j2c::block::Orientation;

/// Where symbols come from or go to. `at` is the bit of a coefficient within the
/// current word.
pub(crate) trait Symbols {
    /// Whether context labels have to be determined.
    const USES_CONTEXTS: bool;

    /// Called before the symbols of word number `index`.
    fn begin_word(&mut self, index: usize);

    /// Whether the coefficient becomes significant (C1 in Table D.11).
    fn significance(&mut self, context: usize, at: u32) -> bool;

    /// The sign bit (C2). `rule` returns the context and the `XORbit`.
    fn sign(&mut self, rule: impl FnOnce() -> (usize, u32), at: u32) -> u64;

    /// The magnitude bits (C3) of all coefficients in `todo`, which is not
    /// empty. `later` marks those that have been refined before, `near` those of
    /// the others that have significant neighbours.
    fn refinement(&mut self, todo: u64, near: u64, later: u64) -> u64;
}

/// The symbols that only cleanup passes have.
pub(crate) trait RunSymbols: Symbols {
    /// Run-length symbols (C4) for `columns` columns at most, the first of which
    /// starts at `at`. Returns how many columns were found to be zero. If the
    /// next one was found not to be, also returns the row of its first 1 bit
    /// (C5). Codes at least one column.
    fn zero_columns(&mut self, columns: u32, at: u32) -> (u32, Option<u32>);
}

/// The coefficients after `at` in scan order.
#[inline(always)]
fn after(at: u32) -> u64 {
    (u64::MAX - 1) << at
}

/// A word whose coefficients become significant one by one.
struct Word<B> {
    signs: Signs,
    outside: Neighbours,
    outside_signs: NeighbourSigns,
    neighbours: Neighbours,
    band: PhantomData<B>,
}

impl<B: Band> Word<B> {
    #[inline(always)]
    fn new(signs: Signs, around: &Around) -> Self {
        let outside = Neighbours::outside(around);
        Self {
            signs,
            outside,
            outside_signs: NeighbourSigns::outside(around),
            neighbours: outside.with(signs.significant),
            band: PhantomData,
        }
    }

    /// Codes the sign of the coefficient at `at` and makes it significant.
    #[inline(always)]
    fn add(&mut self, symbols: &mut impl Symbols, at: u32) {
        let negative = symbols.sign(|| self.outside_signs.rule(self.signs, at), at);
        self.signs.negative |= negative << at;
        self.signs.significant |= 1 << at;
        self.neighbours = self.outside.with(self.signs.significant);
    }
}

/// D.3.1. Stores the bits found to be 1 in `plane`.
#[cfg_attr(target_arch = "x86_64", inline(always))]
#[cfg_attr(not(target_arch = "x86_64"), inline(never))]
pub(crate) fn significance_pass<B: Band, S: Symbols>(
    grid: &mut Grid,
    causal: bool,
    plane: &mut [u64],
    symbols: S,
) -> S {
    let mut symbols = symbols;
    let mut scan = Scan::new(grid, causal);
    while let Some(position) = scan.next(grid) {
        let mut word = Word::<B>::new(position.cell.signs, &position.around);
        let before = word.signs.significant;
        let mut todo = word.neighbours.any() & !before & position.valid;
        position.cell.visited = todo;
        if todo == 0 {
            continue;
        }
        symbols.begin_word(position.index);
        let mut labels = B::labels(&word.neighbours);
        while todo != 0 {
            let at = todo.trailing_zeros();
            todo &= todo - 1;
            let context = if S::USES_CONTEXTS { labels.at(at) } else { 0 };
            if symbols.significance(context, at) {
                word.add(&mut symbols, at);
                labels = B::labels(&word.neighbours);
                // Coefficients after this one may have got their first
                // significant neighbour.
                todo = word.neighbours.any() & !word.signs.significant & position.valid & after(at);
                position.cell.visited |= todo;
            }
        }
        position.cell.signs = word.signs;
        if let Some(bits) = plane.get_mut(position.index) {
            *bits = word.signs.significant & !before;
        }
    }
    symbols
}

/// D.3.3. Adds the bits found to be 1 to `plane`.
#[cfg_attr(target_arch = "x86_64", inline(always))]
#[cfg_attr(not(target_arch = "x86_64"), inline(never))]
pub(crate) fn refinement_pass<S: Symbols>(
    grid: &mut Grid,
    causal: bool,
    plane: &mut [u64],
    symbols: S,
) -> S {
    let mut symbols = symbols;
    let mut scan = Scan::new(grid, causal);
    while let Some(position) = scan.next(grid) {
        let cell = position.cell;
        let todo = cell.signs.significant & !cell.visited;
        if todo == 0 {
            continue;
        }
        symbols.begin_word(position.index);
        let later = cell.refined;
        let near = Neighbours::outside(&position.around)
            .with(cell.signs.significant)
            .any()
            & !later;
        cell.refined |= todo;
        let ones = symbols.refinement(todo, near, later);
        if let Some(bits) = plane.get_mut(position.index) {
            *bits |= ones;
        }
    }
    symbols
}

/// D.3.4 and Table D.5. Adds the bits found to be 1 to `plane`.
#[cfg_attr(target_arch = "x86_64", inline(always))]
#[cfg_attr(not(target_arch = "x86_64"), inline(never))]
pub(crate) fn cleanup_pass<B: Band, S: RunSymbols>(
    grid: &mut Grid,
    causal: bool,
    plane: &mut [u64],
    symbols: S,
) -> S {
    let mut symbols = symbols;
    let mut scan = Scan::new(grid, causal);
    while let Some(position) = scan.next(grid) {
        let before = position.cell.signs.significant;
        let mut todo = position.valid & !before & !position.cell.visited;
        if todo == 0 {
            continue;
        }
        symbols.begin_word(position.index);
        let mut word = Word::<B>::new(position.cell.signs, &position.around);
        let mut labels = B::labels(&word.neighbours);
        let mut runs = run_columns(&word, position.valid);
        while todo != 0 {
            let mut at = todo.trailing_zeros();
            if runs >> at & 1 != 0 {
                // Fill the columns up to count how many follow each other.
                let columns = (!((runs >> at) * 0xF)).trailing_zeros() / 4;
                let (zero, first) = symbols.zero_columns(columns, at);
                at += 4 * zero;
                let Some(row) = first else {
                    todo = if at < u64::BITS {
                        todo & u64::MAX << at
                    } else {
                        0
                    };
                    continue;
                };
                at += row;
            } else {
                todo &= todo - 1;
                if !symbols.significance(labels.at(at), at) {
                    continue;
                }
            }
            word.add(&mut symbols, at);
            labels = B::labels(&word.neighbours);
            runs = run_columns(&word, position.valid);
            todo &= after(at);
        }
        position.cell.signs = word.signs;
        if let Some(bits) = plane.get_mut(position.index) {
            *bits |= word.signs.significant & !before;
        }
    }
    symbols
}

/// The first rows of the columns that take a run-length symbol: four
/// coefficients, all insignificant with label 0. None of these can have been
/// visited in the significance propagation pass, which takes another label.
/// Columns with fewer than four rows are left out by `valid`.
#[inline(always)]
fn run_columns<B: Band>(word: &Word<B>, valid: u64) -> u64 {
    let quiet = !(word.signs.significant | word.neighbours.any()) & valid;
    let pairs = quiet & quiet >> 1;
    pairs & pairs >> 2 & TOP_ROW
}

/// A pass that uses the arithmetic coder. Each combination of pass and sub-band
/// is compiled separately.
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub(crate) fn arithmetic_pass<S: RunSymbols>(
    kind: PassKind,
    orientation: Orientation,
    grid: &mut Grid,
    causal: bool,
    plane: &mut [u64],
    symbols: S,
) -> S {
    use Orientation::{HH, HL, LH, LL};
    // Direct calls, which can be inlined.
    match (kind, orientation) {
        (PassKind::Significance, LL | LH) => {
            significance_pass::<VerticalHighPass, S>(grid, causal, plane, symbols)
        }
        (PassKind::Significance, HL) => {
            significance_pass::<HorizontalHighPass, S>(grid, causal, plane, symbols)
        }
        (PassKind::Significance, HH) => {
            significance_pass::<DiagonalHighPass, S>(grid, causal, plane, symbols)
        }
        (PassKind::Refinement, _) => refinement_pass(grid, causal, plane, symbols),
        (PassKind::Cleanup, LL | LH) => {
            cleanup_pass::<VerticalHighPass, S>(grid, causal, plane, symbols)
        }
        (PassKind::Cleanup, HL) => {
            cleanup_pass::<HorizontalHighPass, S>(grid, causal, plane, symbols)
        }
        (PassKind::Cleanup, HH) => {
            cleanup_pass::<DiagonalHighPass, S>(grid, causal, plane, symbols)
        }
    }
}

/// A pass that bypasses the arithmetic coder.
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub(crate) fn raw_pass<S: Symbols>(
    kind: PassKind,
    grid: &mut Grid,
    causal: bool,
    plane: &mut [u64],
    symbols: S,
) -> S {
    if kind == PassKind::Significance {
        // Any sub-band will do, because labels are not used.
        significance_pass::<VerticalHighPass, S>(grid, causal, plane, symbols)
    } else {
        refinement_pass(grid, causal, plane, symbols)
    }
}
