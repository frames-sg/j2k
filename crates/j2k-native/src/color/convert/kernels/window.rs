// SPDX-License-Identifier: MIT OR Apache-2.0

//! Interleaved bytes from a window of any number of planes of any precision.

use crate::color::convert::kernels::bytes::to_byte;
use crate::color::convert::kernels::pack::{pack_1, pack_2, pack_3, pack_4};
use crate::color::convert::kernels::planes::largest;
use crate::color::convert::Error;
use crate::math::Simd;
use core::ops::Range;

/// The most components that a codestream can have (Rec. ITU-T T.800, Table A.9).
const MOST_PLANES: usize = 16_384;

/// One plane of an image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Plane<'a> {
    /// The samples, row by row.
    pub(crate) samples: &'a [f32],
    /// The precision in bits, 1 to 38.
    pub(crate) precision: u8,
}

impl<'a> Plane<'a> {
    #[inline(always)]
    fn part(&self, range: &Range<usize>) -> &'a [f32] {
        &self.samples[range.clone()]
    }
}

/// The part of the planes that is wanted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Window {
    /// The first column.
    pub(crate) column: usize,
    /// The first row.
    pub(crate) row: usize,
    /// The number of columns.
    pub(crate) width: usize,
    /// The number of rows.
    pub(crate) height: usize,
    /// Samples from one row of a plane to the next.
    pub(crate) stride: usize,
}

impl Window {
    fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// The index after the last sample of the window in a plane, or `None` if there is no such
    /// number.
    fn end(self) -> Option<usize> {
        if self.is_empty() {
            return Some(0);
        }
        let last_row = self.row.checked_add(self.height - 1)?;
        last_row
            .checked_mul(self.stride)?
            .checked_add(self.column + self.width)
    }

    /// The index of the first sample.
    fn start(self) -> usize {
        self.row * self.stride + self.column
    }

    /// The same samples in as few rows as possible.
    fn joined(self) -> Self {
        if self.width == self.stride {
            let width = self.width * self.height;
            Self {
                column: self.start(),
                row: 0,
                width,
                height: 1,
                stride: width,
            }
        } else {
            self
        }
    }
}

/// Writes the samples of a window as bytes: row by row, and for each pixel all planes in order.
///
/// If all precisions are 8, a byte is the rounded sample. Otherwise the range of every plane is
/// scaled to 0 to 255 first. Bytes of `out` beyond the needed ones are left as they are.
///
/// # Errors
///
/// Nothing is written if there is an error:
///
/// - [`Error::PlaneCount`] if there are no planes or more than 16384,
/// - [`Error::Precision`] if a precision is not in 1 to 38,
/// - [`Error::LengthMismatch`] if the planes are not equally long,
/// - [`Error::InvalidWindow`] if a row of the window is not within a row of the planes,
/// - [`Error::PlaneTooShort`] or [`Error::OutputTooShort`].
#[inline(always)]
pub(crate) fn pack_window<S: Simd>(
    simd: S,
    planes: &[Plane<'_>],
    window: Window,
    out: &mut [u8],
) -> Result<(), Error> {
    let size = needed_bytes(planes, window)?;
    let out = out.get_mut(..size).ok_or(Error::OutputTooShort)?;
    if window.is_empty() {
        return Ok(());
    }
    let window = window.joined();
    if planes.iter().any(|plane| plane.precision != 8) {
        scaled(planes, window, out)
    } else {
        rounded(simd, planes, window, out)
    }
}

/// Checks everything but the length of the output, which it returns.
fn needed_bytes(planes: &[Plane<'_>], window: Window) -> Result<usize, Error> {
    if !(1..=MOST_PLANES).contains(&planes.len()) {
        return Err(Error::PlaneCount);
    }
    for plane in planes {
        largest(plane.precision, Error::Precision)?;
    }
    let len = planes[0].samples.len();
    if planes.iter().any(|plane| plane.samples.len() != len) {
        return Err(Error::LengthMismatch);
    }
    if window
        .column
        .checked_add(window.width)
        .is_none_or(|end| end > window.stride)
    {
        return Err(Error::InvalidWindow);
    }
    if window.end().is_none_or(|end| end > len) {
        return Err(Error::PlaneTooShort);
    }
    let pixels = window
        .width
        .checked_mul(window.height)
        .ok_or(Error::OutputTooShort)?;
    pixels
        .checked_mul(planes.len())
        .ok_or(Error::OutputTooShort)
}

/// Calls `f` with the place of every row in the planes and with its bytes.
#[inline(always)]
fn for_each_row(
    count: usize,
    window: Window,
    out: &mut [u8],
    mut f: impl FnMut(Range<usize>, &mut [u8]) -> Result<(), Error>,
) -> Result<(), Error> {
    for (row, to) in out.chunks_exact_mut(count * window.width).enumerate() {
        let start = window.start() + row * window.stride;
        f(start..start + window.width, to)?;
    }
    Ok(())
}

/// All precisions are 8.
#[inline(always)]
fn rounded<S: Simd>(
    simd: S,
    planes: &[Plane<'_>],
    window: Window,
    out: &mut [u8],
) -> Result<(), Error> {
    for_each_row(
        planes.len(),
        window,
        out,
        #[inline(always)]
        |row, to| {
            let row = &row;
            match planes {
                [a] => pack_1(simd, a.part(row), to),
                [a, b] => pack_2(simd, [a, b].map(|plane| plane.part(row)), to),
                [a, b, c] => pack_3(simd, [a, b, c].map(|plane| plane.part(row)), to),
                [a, b, c, d] => pack_4(simd, [a, b, c, d].map(|plane| plane.part(row)), to),
                _ => every_plane(planes, row, to, |_| Ok(to_byte)),
            }
        },
    )
}

/// At least one precision is not 8.
#[inline(always)]
fn scaled(planes: &[Plane<'_>], window: Window, out: &mut [u8]) -> Result<(), Error> {
    for_each_row(
        planes.len(),
        window,
        out,
        #[inline(always)]
        |row, to| {
            every_plane(
                planes,
                &row,
                to,
                #[inline(always)]
                |plane| {
                    let top = largest(plane.precision, Error::Precision)?;
                    Ok(
                        #[inline(always)]
                        move |x: f32| to_byte(x / top * 255.0),
                    )
                },
            )
        },
    )
}

/// Writes the bytes of a row, one plane after the other. `conversion` returns the function that
/// a plane needs.
#[inline(always)]
fn every_plane<F: Fn(f32) -> u8>(
    planes: &[Plane<'_>],
    row: &Range<usize>,
    out: &mut [u8],
    conversion: impl Fn(&Plane<'_>) -> Result<F, Error>,
) -> Result<(), Error> {
    for (i, plane) in planes.iter().enumerate() {
        let convert = conversion(plane)?;
        let to = out[i..].iter_mut().step_by(planes.len());
        for (to, x) in to.zip(plane.part(row)) {
            *to = convert(*x);
        }
    }
    Ok(())
}
