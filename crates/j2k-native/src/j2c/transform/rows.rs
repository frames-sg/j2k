// SPDX-License-Identifier: MIT OR Apache-2.0

//! Arithmetic on whole rows: the same operation on every position of several rows.

use crate::j2c::transform::lanes::{F32s, Lanes, Real};
use crate::j2c::transform::lifting::{Predict, Step, UndoPredict, UndoUpdate, Update, Weighted};
use crate::j2c::transform::{same_length, Error, Sample};
use crate::math::Simd;

/// Samples in one round of the main loop, a multiple of every vector length.
const BLOCK: usize = 16;

type Block<T> = [T; BLOCK];

/// Visits the blocks of `N` rows together.
///
/// Nested `zip`s have a single counter, so no block needs a range check. That is why this
/// is written out for every number of rows instead of indexing them.
pub(crate) trait Zip<const N: usize> {
    fn blocks<T>(rows: [&[T]; N]) -> impl Iterator<Item = [&Block<T>; N]>;
    fn blocks_mut<T>(rows: [&mut [T]; N]) -> impl Iterator<Item = [&mut Block<T>; N]>;
}

/// Carries [`Zip`] for `N` rows.
pub(crate) struct Count<const N: usize>;

macro_rules! zip_rows {
    ($blocks:ident $all:tt $first:ident $($more:ident)*) => {
        zip_rows!(@ $blocks $all ($first.$blocks().0.into_iter()) ($first) $($more)*)
    };
    (@ $blocks:ident $all:tt ($zipped:expr) ($pattern:pat) $next:ident $($more:ident)*) => {
        zip_rows!(@ $blocks $all ($zipped.zip($next.$blocks().0)) (($pattern, $next)) $($more)*)
    };
    (@ $blocks:ident [$($all:ident)*] ($zipped:expr) ($pattern:pat)) => {
        $zipped.map(#[inline(always)] |$pattern| [$($all),*])
    };
}

macro_rules! zip {
    ($($n:literal: $($row:ident)*;)*) => {
        $(impl Zip<$n> for Count<$n> {
            #[inline(always)]
            fn blocks<T>(rows: [&[T]; $n]) -> impl Iterator<Item = [&Block<T>; $n]> {
                let [$($row),*] = rows;
                zip_rows!(as_chunks [$($row)*] $($row)*)
            }
            #[inline(always)]
            fn blocks_mut<T>(
                rows: [&mut [T]; $n],
            ) -> impl Iterator<Item = [&mut Block<T>; $n]> {
                let [$($row),*] = rows;
                zip_rows!(as_chunks_mut [$($row)*] $($row)*)
            }
        })*
    };
}

zip! {
    1: a;
    2: a b;
    3: a b c;
    4: a b c d;
    6: a b c d e f;
}

impl Zip<0> for Count<0> {
    #[inline(always)]
    fn blocks<T>(_: [&[T]; 0]) -> impl Iterator<Item = [&Block<T>; 0]> {
        core::iter::repeat([])
    }
    #[inline(always)]
    fn blocks_mut<T>(_: [&mut [T]; 0]) -> impl Iterator<Item = [&mut Block<T>; 0]> {
        core::iter::repeat_with(
            #[inline(always)]
            || [],
        )
    }
}

/// Applies `f` to every position of `W` rows that change and `R` rows that do not.
/// The caller has checked that all rows have the same length.
// Without optimization every intermediate vector has its own place on the stack, and
// inlining this everywhere would need hundreds of kilobytes.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn for_each<L: Lanes, const W: usize, const R: usize>(
    token: L::Token,
    mut changed: [&mut [L::Sample]; W],
    read: [&[L::Sample]; R],
    f: impl Fn([L; W], [L; R]) -> [L; W],
) where
    Count<W>: Zip<W>,
    Count<R>: Zip<R>,
{
    let len = changed[0].len();
    if len < L::LEN {
        let mut padded_changed = [[L::Sample::default(); BLOCK]; W];
        let mut padded_read = [[L::Sample::default(); BLOCK]; R];
        for (to, from) in padded_changed.iter_mut().zip(&changed) {
            to[..len].copy_from_slice(from);
        }
        for (to, from) in padded_read.iter_mut().zip(&read) {
            to[..len].copy_from_slice(from);
        }
        let out = f(
            load(token, &padded_changed, 0),
            load(token, &padded_read, 0),
        );
        store(&mut padded_changed, 0, out);
        for (to, from) in changed.iter_mut().zip(&padded_changed) {
            to.copy_from_slice(&from[..len]);
        }
        return;
    }
    // The last vector overlaps the one before it unless the length is a multiple of
    // `LEN`. It is computed first, while its samples are unchanged, and stored last.
    let last = len - L::LEN;
    let mut end = [L::splat(token, L::Sample::default()); W];
    if len % L::LEN != 0 {
        end = f(load(token, &changed, last), load(token, &read, last));
    }
    // Blocks of a fixed size, so that the loop over the vectors of a block is unrolled.
    let blocks = Count::<W>::blocks_mut(changed.each_mut().map(
        #[inline(always)]
        |row| &mut **row,
    ));
    for (mut changed, read) in blocks.zip(Count::<R>::blocks(read)) {
        for at in (0..BLOCK).step_by(L::LEN) {
            let out = f(load(token, &changed, at), load(token, &read, at));
            store(&mut changed, at, out);
        }
    }
    let mut at = len - len % BLOCK;
    while at <= last {
        let out = f(load(token, &changed, at), load(token, &read, at));
        store(&mut changed, at, out);
        at += L::LEN;
    }
    if at < len {
        store(&mut changed, last, end);
    }
}

/// The vectors at `at` in every row.
#[inline(always)]
fn load<L: Lanes, Row: AsRef<[L::Sample]>, const N: usize>(
    token: L::Token,
    rows: &[Row; N],
    at: usize,
) -> [L; N] {
    let mut vectors = [L::splat(token, L::Sample::default()); N];
    for (vector, row) in vectors.iter_mut().zip(rows) {
        *vector = L::load(token, &row.as_ref()[at..at + L::LEN]);
    }
    vectors
}

#[inline(always)]
fn store<L: Lanes, Row: AsMut<[L::Sample]>, const N: usize>(
    rows: &mut [Row; N],
    at: usize,
    vectors: [L; N],
) {
    for (row, vector) in rows.iter_mut().zip(vectors) {
        vector.store(&mut row.as_mut()[at..at + L::LEN]);
    }
}

/// One lifting step on a row, from the rows above and below it.
#[inline(always)]
pub(crate) fn one_step<L: Lanes>(
    token: L::Token,
    step: impl Step<L>,
    row: &mut [L::Sample],
    above: &[L::Sample],
    below: &[L::Sample],
) {
    for_each::<L, 1, 2>(
        token,
        [row],
        [above, below],
        #[inline(always)]
        |[row], [above, below]| [step.apply(row, above.add(below))],
    );
}

/// Two lifting steps. The first one changes the lower row, the second one the upper row.
#[inline(always)]
pub(crate) fn two_steps<L: Lanes>(
    token: L::Token,
    x: impl Step<L>,
    y: impl Step<L>,
    above: &[L::Sample],
    rows: [&mut [L::Sample]; 2],
    below: &[L::Sample],
) {
    for_each::<L, 2, 2>(
        token,
        rows,
        [above, below],
        #[inline(always)]
        |[upper, lower], [above, below]| {
            let lower = x.apply(lower, upper.add(below));
            [y.apply(upper, above.add(lower)), lower]
        },
    );
}

/// Four lifting steps, from the lowest of the four rows to the highest.
#[inline(always)]
pub(crate) fn four_steps<L: Lanes>(
    token: L::Token,
    steps: [impl Step<L>; 4],
    above: &[L::Sample],
    rows: [&mut [L::Sample]; 4],
    below: &[L::Sample],
) {
    for_each::<L, 4, 2>(
        token,
        rows,
        [above, below],
        #[inline(always)]
        |[a, b, c, d], [above, below]| {
            let d = steps[0].apply(d, c.add(below));
            let c = steps[1].apply(c, b.add(d));
            let b = steps[2].apply(b, a.add(c));
            [steps[3].apply(a, above.add(b)), b, c, d]
        },
    );
}

/// [`four_steps`] on the first four rows, then on the last four.
#[inline(always)]
pub(crate) fn four_steps_twice<L: Lanes>(
    token: L::Token,
    steps: [impl Step<L>; 4],
    above: &[L::Sample],
    rows: [&mut [L::Sample]; 6],
    below: &[L::Sample],
) {
    for_each::<L, 6, 2>(
        token,
        rows,
        [above, below],
        #[inline(always)]
        |[a, b, c, d, e, f], [above, below]| {
            let d = steps[0].apply(d, c.add(e));
            let c = steps[1].apply(c, b.add(d));
            let b = steps[2].apply(b, a.add(c));
            let a = steps[3].apply(a, above.add(b));
            let f = steps[0].apply(f, e.add(below));
            let e = steps[1].apply(e, d.add(f));
            let d = steps[2].apply(d, c.add(e));
            [a, b, steps[3].apply(c, b.add(d)), d, e, f]
        },
    );
}

/// One inverse 5-3 step on a low-pass row, from the high-pass rows above and below it:
/// Equation (F-5) for all columns.
#[inline(always)]
pub(crate) fn inverse_low_row_53<S: Simd, T: Sample>(
    simd: S,
    row: &mut [T],
    above: &[T],
    below: &[T],
) -> Result<(), Error> {
    same_length(row.len(), &[above.len(), below.len()])?;
    one_step::<T::Lanes<S>>(simd, UndoUpdate, row, above, below);
    Ok(())
}

/// One inverse 5-3 step on a high-pass row, from the finished low-pass rows above and
/// below it: Equation (F-6).
#[inline(always)]
pub(crate) fn inverse_high_row_53<S: Simd, T: Sample>(
    simd: S,
    row: &mut [T],
    above: &[T],
    below: &[T],
) -> Result<(), Error> {
    same_length(row.len(), &[above.len(), below.len()])?;
    one_step::<T::Lanes<S>>(simd, UndoPredict, row, above, below);
    Ok(())
}

/// One forward 5-3 step on an odd row, from the even rows above and below it: Equation
/// (F-9).
#[inline(always)]
pub(crate) fn forward_high_row_53<S: Simd, T: Sample>(
    simd: S,
    row: &mut [T],
    above: &[T],
    below: &[T],
) -> Result<(), Error> {
    same_length(row.len(), &[above.len(), below.len()])?;
    one_step::<T::Lanes<S>>(simd, Predict, row, above, below);
    Ok(())
}

/// One forward 5-3 step on an even row, from the finished high-pass rows above and below
/// it: Equation (F-10).
#[inline(always)]
pub(crate) fn forward_low_row_53<S: Simd, T: Sample>(
    simd: S,
    row: &mut [T],
    above: &[T],
    below: &[T],
) -> Result<(), Error> {
    same_length(row.len(), &[above.len(), below.len()])?;
    one_step::<T::Lanes<S>>(simd, Update, row, above, below);
    Ok(())
}

/// One 9-7 step on a row, from the rows above and below it: `row + factor * (above +
/// below)`, steps 3 to 6 of Equation (F-7) or 1 to 4 of Equation (F-11). The factors are
/// `INVERSE_97` and `FORWARD_97`.
#[inline(always)]
pub(crate) fn lift_row_97<S: Simd>(
    simd: S,
    row: &mut [f32],
    above: &[f32],
    below: &[f32],
    factor: f32,
) -> Result<(), Error> {
    same_length(row.len(), &[above.len(), below.len()])?;
    one_step::<F32s<S>>(simd, Weighted(F32s::splat(simd, factor)), row, above, below);
    Ok(())
}

/// Multiplies a row by `factor`: steps 1 and 2 of Equation (F-7), 5 and 6 of (F-11).
#[inline(always)]
pub(crate) fn scale_row<S: Simd>(simd: S, row: &mut [f32], factor: f32) {
    let factor = F32s::<S>::splat(simd, factor);
    for_each::<F32s<S>, 1, 0>(
        simd,
        [row],
        [],
        #[inline(always)]
        |[x], []| [x.mul(factor)],
    );
}
