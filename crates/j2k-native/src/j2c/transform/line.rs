// SPDX-License-Identifier: MIT OR Apache-2.0

//! One line at a time: the `1D_SR` procedure (F.3.6), the `1D_SD` procedure (F.4.6),
//! and one row of the `2D_INTERLEAVE` procedure (F.3.3).

use crate::j2c::transform::lanes::{F32s, Lanes, Reversible};
use crate::j2c::transform::level::weighted;
use crate::j2c::transform::lifting::{
    Chain, FirstThenSecond, Gain, NoGain, Pair, Predict, Scaled, SecondThenFirst, UndoPredict,
    UndoUpdate, Update,
};
use crate::j2c::transform::rows::for_each;
use crate::j2c::transform::track::{load_rows, run, store_line, InPlace, Merge, Track};
use crate::j2c::transform::{same_length, Error, Parity, Sample};
use crate::j2c::transform::{ALPHA, BETA, DELTA, GAMMA, KAPPA};
use crate::math::Simd;

/// Factors of the inverse 9-7 lifting steps in order, steps 3 to 6 of Equation (F-7).
pub(crate) const INVERSE_97: [f32; 4] = [-DELTA, -GAMMA, -BETA, -ALPHA];

/// The filters along a line of two samples or more.
#[inline(always)]
fn run_inverse_53<S: Simd, T: Sample>(
    simd: S,
    first: Parity,
    track: &mut impl Track<T::Lanes<S>>,
    len: usize,
) {
    match first {
        Parity::Even => run(simd, FirstThenSecond(UndoUpdate, UndoPredict), track, len),
        Parity::Odd => run(simd, SecondThenFirst(UndoUpdate, UndoPredict), track, len),
    }
}

#[inline(always)]
fn run_forward_53<S: Simd, T: Sample>(
    simd: S,
    first: Parity,
    track: &mut impl Track<T::Lanes<S>>,
    len: usize,
) {
    match first {
        Parity::Even => run(simd, SecondThenFirst(Predict, Update), track, len),
        Parity::Odd => run(simd, FirstThenSecond(Predict, Update), track, len),
    }
}

#[inline(always)]
fn run_inverse_97<S: Simd>(
    simd: S,
    first: Parity,
    high_gain: f32,
    after: impl Gain<F32s<S>>,
    track: &mut impl Track<F32s<S>>,
    len: usize,
) {
    let [a, b, c, d] = weighted(simd, INVERSE_97);
    let low = F32s::splat(simd, KAPPA);
    let high = F32s::splat(simd, high_gain);
    match first {
        Parity::Even => {
            let filter = Chain(FirstThenSecond(a, b), FirstThenSecond(c, d));
            run(
                simd,
                Scaled {
                    before: Pair(low, high),
                    filter,
                    after,
                },
                track,
                len,
            );
        }
        Parity::Odd => {
            let filter = Chain(SecondThenFirst(a, b), SecondThenFirst(c, d));
            run(
                simd,
                Scaled {
                    before: Pair(high, low),
                    filter,
                    after,
                },
                track,
                len,
            );
        }
    }
}

/// What the 5-3 filter does to a line of one sample (F.3.6, F.4.6), or to a row that
/// stands for many of them.
#[derive(Clone, Copy)]
pub(crate) enum Lone {
    /// Inverse.
    Halve,
    /// Forward.
    Double,
}

/// Applies [`Lone`] to every sample if the coordinate is odd.
#[inline(always)]
pub(crate) fn lone_53<S: Simd, T: Sample>(simd: S, first: Parity, row: &mut [T], lone: Lone) {
    if first == Parity::Odd {
        for_each::<T::Lanes<S>, 1, 0>(
            simd,
            [row],
            [],
            #[inline(always)]
            |[x], []| match lone {
                Lone::Double => [x.add(x)],
                Lone::Halve => [x.half_of_integer()],
            },
        );
    }
}

/// Halves every sample if the coordinate is odd.
#[inline(always)]
pub(crate) fn halve_lone_97(first: Parity, row: &mut [f32]) {
    if first == Parity::Odd {
        for x in row {
            *x *= 0.5;
        }
    }
}

/// The two rows of separate samples in the order in which their samples take turns.
#[inline(always)]
fn in_turn<T>(first: Parity, low: T, high: T) -> (T, T) {
    match first {
        Parity::Even => (low, high),
        Parity::Odd => (high, low),
    }
}

/// Checks that a line can be made of these many low-pass and high-pass samples.
#[inline(always)]
fn check_split(first: Parity, low: usize, high: usize, len: usize) -> Result<(), Error> {
    let (a, b) = in_turn(first, low, high);
    same_length(a, &[len.div_ceil(2)])?;
    same_length(b, &[len / 2])
}

/// Inverse 5-3 filter in place, for a line with its low-pass samples at even and its
/// high-pass samples at odd coordinates (F.3.8.1). `first` is the first coordinate.
#[inline(always)]
pub(crate) fn inverse_line_53<S: Simd, T: Sample>(simd: S, first: Parity, line: &mut [T]) {
    match line.len() {
        0 => {}
        1 => lone_53(simd, first, line, Lone::Halve),
        len => run_inverse_53::<S, T>(simd, first, &mut InPlace(line), len),
    }
}

/// Forward 5-3 filter in place (F.4.8.1). Undone by [`inverse_line_53`].
#[inline(always)]
pub(crate) fn forward_line_53<S: Simd, T: Sample>(simd: S, first: Parity, line: &mut [T]) {
    match line.len() {
        0 => {}
        1 => lone_53(simd, first, line, Lone::Double),
        len => run_forward_53::<S, T>(simd, first, &mut InPlace(line), len),
    }
}

/// Inverse 9-7 filter in place (F.3.8.2). Low-pass samples are first multiplied by
/// [`KAPPA`] and high-pass samples by `high_gain`, which is 1 / K in the standard.
#[inline(always)]
pub(crate) fn inverse_line_97<S: Simd>(simd: S, first: Parity, line: &mut [f32], high_gain: f32) {
    match line.len() {
        0 => {}
        1 => halve_lone_97(first, line),
        len => run_inverse_97(simd, first, high_gain, NoGain, &mut InPlace(line), len),
    }
}

/// Makes one line of a low-pass and a high-pass row: one row of Figure F.8.
#[inline(always)]
pub(crate) fn interleave<S: Simd, T: Sample>(
    simd: S,
    first: Parity,
    low: &[T],
    high: &[T],
    line: &mut [T],
) -> Result<(), Error> {
    check_split(first, low.len(), high.len(), line.len())?;
    let (a, b) = in_turn(first, low, high);
    let n = T::Lanes::<S>::LEN;
    let pairs = b.len();
    if let ([.., last_a], [.., last_line]) = (&a[pairs..], &mut line[2 * pairs..]) {
        *last_line = *last_a;
    }
    let (a, line) = (&a[..pairs], &mut line[..2 * pairs]);
    if pairs < n {
        for ((to, a), b) in line.as_chunks_mut::<2>().0.iter_mut().zip(a).zip(b) {
            to[0] = *a;
            to[1] = *b;
        }
        return Ok(());
    }
    for ((to, a), b) in line
        .chunks_exact_mut(2 * n)
        .zip(a.chunks_exact(n))
        .zip(b.chunks_exact(n))
    {
        store_line(load_rows::<T::Lanes<S>>(simd, a, b), to);
    }
    if pairs % n != 0 {
        let at = pairs - n;
        store_line(
            load_rows::<T::Lanes<S>>(simd, &a[at..], &b[at..]),
            &mut line[2 * at..],
        );
    }
    Ok(())
}

/// [`interleave`] and [`inverse_line_53`] in one pass.
#[inline(always)]
pub(crate) fn inverse_row_53<S: Simd, T: Sample>(
    simd: S,
    first: Parity,
    low: &[T],
    high: &[T],
    line: &mut [T],
) -> Result<(), Error> {
    check_split(first, low.len(), high.len(), line.len())?;
    let (a, b) = in_turn(first, low, high);
    match line.len() {
        0 => {}
        1 => {
            line[0] = a[0];
            lone_53(simd, first, line, Lone::Halve);
        }
        len => run_inverse_53::<S, T>(simd, first, &mut Merge { a, b, line }, len),
    }
    Ok(())
}

/// [`interleave`] and [`inverse_line_97`] in one pass.
///
/// `row_gain` multiplies every sample at the end. In a two-dimensional transformation
/// this can be the scaling step of the vertical filter, which is then free of charge:
/// [`KAPPA`] or `high_gain`. `None` leaves it out.
#[inline(always)]
pub(crate) fn inverse_row_97<S: Simd>(
    simd: S,
    first: Parity,
    low: &[f32],
    high: &[f32],
    line: &mut [f32],
    high_gain: f32,
    row_gain: Option<f32>,
) -> Result<(), Error> {
    check_split(first, low.len(), high.len(), line.len())?;
    let (a, b) = in_turn(first, low, high);
    match (line.len(), row_gain) {
        (0, _) => {}
        (1, _) => {
            line[0] = a[0];
            halve_lone_97(first, line);
            line[0] *= row_gain.unwrap_or(1.0);
        }
        (len, None) => {
            run_inverse_97(
                simd,
                first,
                high_gain,
                NoGain,
                &mut Merge { a, b, line },
                len,
            );
        }
        (len, Some(gain)) => {
            let gain = F32s::splat(simd, gain);
            let gain = Pair(gain, gain);
            run_inverse_97(simd, first, high_gain, gain, &mut Merge { a, b, line }, len);
        }
    }
    Ok(())
}
