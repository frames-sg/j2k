// SPDX-License-Identifier: MIT OR Apache-2.0

//! One level of a two-dimensional array put together: the `2D_SR` procedure (F.3.2).

use crate::j2c::transform::lanes::{F32s, Lanes};
use crate::j2c::transform::lifting::{UndoPredict, UndoUpdate, Weighted};
use crate::j2c::transform::line::{
    halve_lone_97, inverse_row_53, inverse_row_97, lone_53, Lone, INVERSE_97,
};
use crate::j2c::transform::rows;
use crate::j2c::transform::{Error, Parity, Sample, KAPPA};
use crate::math::Simd;

/// The coordinates `u0 <= u < u1`, `v0 <= v < v1` of the array that a level is made of,
/// as in Figures F.8 and F.28.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Area {
    /// First column.
    pub u0: u32,
    /// Column after the last one.
    pub u1: u32,
    /// First row.
    pub v0: u32,
    /// Row after the last one.
    pub v1: u32,
}

impl Area {
    /// Width and height of the array.
    pub(crate) const fn size(self) -> (usize, usize) {
        (
            (self.u1.saturating_sub(self.u0)) as usize,
            (self.v1.saturating_sub(self.v0)) as usize,
        )
    }

    /// Width and height of the LL sub-band.
    pub(crate) const fn ll_size(self) -> (usize, usize) {
        (low_count(self.u0, self.u1), low_count(self.v0, self.v1))
    }

    /// Width and height of the HL sub-band: high-pass across, low-pass down.
    pub(crate) const fn hl_size(self) -> (usize, usize) {
        (high_count(self.u0, self.u1), low_count(self.v0, self.v1))
    }

    /// Width and height of the LH sub-band: low-pass across, high-pass down.
    pub(crate) const fn lh_size(self) -> (usize, usize) {
        (low_count(self.u0, self.u1), high_count(self.v0, self.v1))
    }

    /// Width and height of the HH sub-band.
    pub(crate) const fn hh_size(self) -> (usize, usize) {
        (high_count(self.u0, self.u1), high_count(self.v0, self.v1))
    }
}

/// Even numbers from `start` up to `end`.
const fn low_count(start: u32, end: u32) -> usize {
    (end.div_ceil(2)).saturating_sub(start.div_ceil(2)) as usize
}

/// Odd numbers from `start` up to `end`.
const fn high_count(start: u32, end: u32) -> usize {
    (end / 2).saturating_sub(start / 2) as usize
}

/// The samples of a sub-band, row by row.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Band<'a, T> {
    /// Row `v` starts at `v * stride`. May be empty if the sub-band is.
    pub(crate) samples: &'a [T],
    /// Distance between rows, at least the width of the sub-band.
    pub(crate) stride: usize,
}

/// The four sub-bands that a level is reconstructed from.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Bands<'a, T> {
    /// Low-pass in both directions.
    pub(crate) ll: Band<'a, T>,
    /// High-pass across, low-pass down.
    pub(crate) hl: Band<'a, T>,
    /// Low-pass across, high-pass down.
    pub(crate) lh: Band<'a, T>,
    /// High-pass in both directions.
    pub(crate) hh: Band<'a, T>,
}

impl<'a, T> Band<'a, T> {
    /// Row `v`, or nothing if the sub-band is empty.
    #[inline(always)]
    fn row(&self, v: usize, width: usize) -> &'a [T] {
        if width == 0 {
            &[]
        } else {
            &self.samples[v * self.stride..][..width]
        }
    }
}

/// The interleaved array.
struct Plane<'a, T> {
    samples: &'a mut [T],
    stride: usize,
    width: usize,
    height: usize,
}

impl<T> Plane<'_, T> {
    #[inline(always)]
    fn row(&mut self, v: usize) -> &mut [T] {
        &mut self.samples[v * self.stride..][..self.width]
    }

    /// Row `v` with its two neighbours. Outside the array they are mirrored (F.3.7).
    #[inline(always)]
    fn with_neighbours(&mut self, v: usize) -> (&mut [T], &[T], &[T]) {
        let (stride, width) = (self.stride, self.width);
        let (before, rest) = self.samples.split_at_mut(v * stride);
        let above = if v > 0 {
            Some(&before[(v - 1) * stride..][..width])
        } else {
            None
        };
        let (row, below) = if v + 1 < self.height {
            let (row, after) = rest.split_at_mut(stride);
            (row, Some(&after[..width]))
        } else {
            (rest, None)
        };
        let row = &mut row[..width];
        match (above, below) {
            (Some(above), Some(below)) => (row, above, below),
            (Some(only), None) | (None, Some(only)) => (row, only, only),
            (None, None) => (row, &[], &[]),
        }
    }

    /// `N` rows from `v` on.
    #[inline(always)]
    fn rows<const N: usize>(&mut self, v: usize) -> [&mut [T]; N] {
        let width = self.width;
        let mut rows = self.samples[v * self.stride..].chunks_mut(self.stride);
        core::array::from_fn(|_| match rows.next() {
            Some(row) => &mut row[..width],
            None => &mut [],
        })
    }
}

/// A filter, as the two-dimensional procedures use it.
trait Wavelet<T: Sample>: Copy {
    /// Number of lifting steps, two or four.
    const STEPS: usize;
    /// Lifting step `step`, counted from 0, on row `v`.
    fn step(self, plane: &mut Plane<'_, T>, step: usize, v: usize);
    /// All steps: step 0 on row `v + STEPS - 1`, and so on up to the last one on row `v`.
    fn steps(self, plane: &mut Plane<'_, T>, v: usize);
    /// [`Wavelet::steps`] at `v`, then at `v + 2`.
    fn steps_twice(self, plane: &mut Plane<'_, T>, v: usize);
    /// What the vertical filter does to an array of a single row (F.3.6, F.4.6).
    fn lone_row(self, first: Parity, row: &mut [T]);
}

/// A filter that puts sub-bands together. The lengths of the rows always fit, because the
/// sizes have been checked for the whole level.
trait Inverse<T: Sample>: Wavelet<T> {
    /// A row of the array from its low-pass and high-pass samples: horizontal filter,
    /// then the vertical scaling for a row of the parity `row`, if there is one.
    fn row(self, first: Parity, low: &[T], high: &[T], line: &mut [T], row: Option<Parity>);
}

#[derive(Clone, Copy)]
struct Inverse53<S>(S);
#[derive(Clone, Copy)]
struct Inverse97<S> {
    simd: S,
    high_gain: f32,
}

/// The parts of [`Wavelet`] that depend on the steps only.
macro_rules! two_steps {
    ($x:expr, $y:expr) => {
        const STEPS: usize = 2;

        #[inline(always)]
        fn step(self, plane: &mut Plane<'_, T>, step: usize, v: usize) {
            let (row, above, below) = plane.with_neighbours(v);
            if step == 0 {
                rows::one_step::<T::Lanes<S>>(self.0, $x, row, above, below);
            } else {
                rows::one_step::<T::Lanes<S>>(self.0, $y, row, above, below);
            }
        }

        #[inline(always)]
        fn steps(self, plane: &mut Plane<'_, T>, v: usize) {
            let [above, upper, lower, below] = plane.rows(v - 1);
            rows::two_steps::<T::Lanes<S>>(self.0, $x, $y, above, [upper, lower], below);
        }

        #[inline(always)]
        fn steps_twice(self, plane: &mut Plane<'_, T>, v: usize) {
            self.steps(plane, v);
            self.steps(plane, v + 2);
        }
    };
}

macro_rules! four_steps {
    ($simd:tt, $factors:ident) => {
        const STEPS: usize = 4;

        #[inline(always)]
        fn step(self, plane: &mut Plane<'_, f32>, step: usize, v: usize) {
            let (row, above, below) = plane.with_neighbours(v);
            let step = weighted(self.$simd, $factors)[step];
            rows::one_step::<F32s<S>>(self.$simd, step, row, above, below);
        }

        #[inline(always)]
        fn steps(self, plane: &mut Plane<'_, f32>, v: usize) {
            let steps = weighted(self.$simd, $factors);
            let [above, a, b, c, d, below] = plane.rows(v - 1);
            rows::four_steps::<F32s<S>>(self.$simd, steps, above, [a, b, c, d], below);
        }

        #[inline(always)]
        fn steps_twice(self, plane: &mut Plane<'_, f32>, v: usize) {
            let steps = weighted(self.$simd, $factors);
            let [above, a, b, c, d, e, f, below] = plane.rows(v - 1);
            let changed = [a, b, c, d, e, f];
            rows::four_steps_twice::<F32s<S>>(self.$simd, steps, above, changed, below);
        }
    };
}

#[inline(always)]
pub(super) fn weighted<S: Simd>(simd: S, factors: [f32; 4]) -> [Weighted<F32s<S>>; 4] {
    // On x86, `map` would stay a call for each factor.
    let [a, b, c, d] = factors;
    [
        Weighted(F32s::splat(simd, a)),
        Weighted(F32s::splat(simd, b)),
        Weighted(F32s::splat(simd, c)),
        Weighted(F32s::splat(simd, d)),
    ]
}

impl<S: Simd, T: Sample> Wavelet<T> for Inverse53<S> {
    two_steps!(UndoUpdate, UndoPredict);

    #[inline(always)]
    fn lone_row(self, first: Parity, row: &mut [T]) {
        lone_53(self.0, first, row, Lone::Halve);
    }
}

impl<S: Simd, T: Sample> Inverse<T> for Inverse53<S> {
    #[inline(always)]
    fn row(self, first: Parity, low: &[T], high: &[T], line: &mut [T], _: Option<Parity>) {
        let result = inverse_row_53(self.0, first, low, high, line);
        debug_assert!(result.is_ok());
    }
}

impl<S: Simd> Wavelet<f32> for Inverse97<S> {
    four_steps!(simd, INVERSE_97);

    #[inline(always)]
    fn lone_row(self, first: Parity, row: &mut [f32]) {
        halve_lone_97(first, row);
    }
}

impl<S: Simd> Inverse<f32> for Inverse97<S> {
    #[inline(always)]
    fn row(self, first: Parity, low: &[f32], high: &[f32], line: &mut [f32], row: Option<Parity>) {
        let gain = row.map(|row| match row {
            Parity::Even => KAPPA,
            Parity::Odd => self.high_gain,
        });
        let result = inverse_row_97(self.simd, first, low, high, line, self.high_gain, gain);
        debug_assert!(result.is_ok());
    }
}

/// Runs the lifting steps down the array in one sweep.
///
/// `first` is the first row that step 0 changes. When row `t` has come in, step 0 can
/// change row `t - 1`, then step 1 row `t - 2` and so on, so only a few rows are in use
/// at a time. `bring(plane, v)` is called before row `v` is needed for the first time, in
/// order.
#[inline(always)]
fn sweep<T: Sample, W: Wavelet<T>>(
    plane: &mut Plane<'_, T>,
    first: usize,
    wavelet: W,
    mut bring: impl FnMut(&mut Plane<'_, T>, usize),
) {
    let height = plane.height;
    let mut brought = 0;
    let mut t = first + 1;
    while t < height + W::STEPS {
        // Away from the borders all steps are done together, and two rounds at once.
        let inside = t > W::STEPS && t < height;
        let twice = inside && t + 2 < height;
        let last = if twice { t + 2 } else { t };
        while brought <= last && brought < height {
            bring(plane, brought);
            brought += 1;
        }
        if twice {
            wavelet.steps_twice(plane, t - W::STEPS);
        } else if inside {
            wavelet.steps(plane, t - W::STEPS);
        } else {
            for step in 0..W::STEPS {
                if t > step && t - 1 - step < height {
                    wavelet.step(plane, step, t - 1 - step);
                }
            }
        }
        t = last + 2;
    }
}

/// Sizes of the sub-bands, checked against the buffers.
struct Layout {
    width: usize,
    height: usize,
    low_width: usize,
    high_width: usize,
    across: Parity,
    down: Parity,
}

/// Checks everything. `None` means that there is nothing to do. The buffers are given as
/// length and stride: the array first, then LL, HL, LH and HH.
fn layout(area: Area, buffers: [(usize, usize); 5]) -> Result<Option<Layout>, Error> {
    if area.u1 < area.u0 || area.v1 < area.v0 {
        return Err(Error::InvalidArea);
    }
    let sizes = [
        area.size(),
        area.ll_size(),
        area.hl_size(),
        area.lh_size(),
        area.hh_size(),
    ];
    for ((len, stride), (width, height)) in buffers.into_iter().zip(sizes) {
        if width == 0 || height == 0 {
            continue;
        }
        if stride < width {
            return Err(Error::InvalidStride);
        }
        let needed = (height - 1)
            .checked_mul(stride)
            .and_then(|start| start.checked_add(width));
        if needed.is_none_or(|needed| needed > len) {
            return Err(Error::BufferTooSmall);
        }
    }
    let (width, height) = area.size();
    if width == 0 || height == 0 {
        return Ok(None);
    }
    Ok(Some(Layout {
        width,
        height,
        low_width: low_count(area.u0, area.u1),
        high_width: high_count(area.u0, area.u1),
        across: Parity::of(area.u0),
        down: Parity::of(area.v0),
    }))
}

impl Layout {
    /// Parity of row `v` of the array. The scaling step of the vertical filter is left out
    /// if there is only one row.
    #[inline(always)]
    fn scaled(&self, v: usize) -> Option<Parity> {
        if self.height > 1 {
            Some(self.down.after(v))
        } else {
            None
        }
    }
}

/// One row of `2D_INTERLEAVE` and `HOR_SR`. The rows of the two parities take turns, so row
/// `v` is number `v / 2` of its own.
#[inline(always)]
fn row_from_bands<T: Sample>(
    wavelet: impl Inverse<T>,
    layout: &Layout,
    bands: &Bands<'_, T>,
    plane: &mut Plane<'_, T>,
    v: usize,
) {
    let (low, high) = match layout.down.after(v) {
        Parity::Even => (&bands.ll, &bands.hl),
        Parity::Odd => (&bands.lh, &bands.hh),
    };
    let low = low.row(v / 2, layout.low_width);
    let high = high.row(v / 2, layout.high_width);
    wavelet.row(layout.across, low, high, plane.row(v), layout.scaled(v));
}

/// The `2D_SR` procedure.
#[inline(always)]
fn reconstruct<T: Sample>(
    wavelet: impl Inverse<T>,
    area: Area,
    bands: &Bands<'_, T>,
    samples: &mut [T],
    stride: usize,
) -> Result<(), Error> {
    let buffers = [
        (samples.len(), stride),
        (bands.ll.samples.len(), bands.ll.stride),
        (bands.hl.samples.len(), bands.hl.stride),
        (bands.lh.samples.len(), bands.lh.stride),
        (bands.hh.samples.len(), bands.hh.stride),
    ];
    let Some(layout) = layout(area, buffers)? else {
        return Ok(());
    };
    let mut plane = Plane {
        samples,
        stride,
        width: layout.width,
        height: layout.height,
    };
    if layout.height == 1 {
        row_from_bands(wavelet, &layout, bands, &mut plane, 0);
        wavelet.lone_row(layout.down, plane.row(0));
        return Ok(());
    }
    // The first step changes the low-pass rows.
    let first = usize::from(layout.down == Parity::Odd);
    sweep(
        &mut plane,
        first,
        wavelet,
        #[inline(always)]
        |plane, v| row_from_bands(wavelet, &layout, bands, plane, v),
    );
    Ok(())
}

/// Reconstructs one level with the 5-3 filter: `2D_INTERLEAVE`, `HOR_SR`,
/// `VER_SR` (F.3.2).
///
/// `plane` receives the array, with `stride` samples from one row to the next. Its old
/// contents do not matter, samples between the rows are left alone, and no other memory
/// is needed.
#[inline(always)]
pub(crate) fn inverse_level_53<S: Simd, T: Sample>(
    simd: S,
    area: Area,
    bands: &Bands<'_, T>,
    plane: &mut [T],
    stride: usize,
) -> Result<(), Error> {
    reconstruct(Inverse53(simd), area, bands, plane, stride)
}

/// Reconstructs one level with the 9-7 filter. See [`inverse_level_53`] for the buffers
/// and [`inverse_line_97`](crate::j2c::transform::inverse_line_97) for `high_gain`, which is used in both
/// directions.
#[inline(always)]
pub(crate) fn inverse_level_97<S: Simd>(
    simd: S,
    area: Area,
    bands: &Bands<'_, f32>,
    high_gain: f32,
    plane: &mut [f32],
    stride: usize,
) -> Result<(), Error> {
    reconstruct(Inverse97 { simd, high_gain }, area, bands, plane, stride)
}
