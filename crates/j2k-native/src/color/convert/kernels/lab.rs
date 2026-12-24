// SPDX-License-Identifier: MIT OR Apache-2.0

//! From `CIELab` samples to the scale that an ICC profile expects.

use crate::color::convert::kernels::planes::{largest, real, replace};
use crate::color::convert::kernels::vector::Reals;
use crate::color::convert::Error;
use crate::math::Simd;

/// How the samples of one of the three planes stand for a range of numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) struct LabAxis {
    /// The size of the range: RL, RA or RB.
    pub(crate) range: Option<u32>,
    /// The sample that stands for zero: OL, OA or OB.
    pub(crate) offset: Option<u32>,
}

/// The parameters of the enumerated colour space 14 (Rec. ITU-T T.801, M.11.7.4). Those that are
/// absent have default values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) struct LabParameters {
    /// Lightness.
    pub(crate) l: LabAxis,
    /// From green to red.
    pub(crate) a: LabAxis,
    /// From blue to yellow.
    pub(crate) b: LabAxis,
}

/// Converts L, a and b in place, so that the range of the bit depth covers 0 to 100 for L and
/// -128 to 127 for a and b.
///
/// `precisions` are those of the planes, `depth` is the bit depth of the image.
///
/// # Errors
///
/// [`Error::Precision`] if a precision is not in 4 to 38, [`Error::BitDepth`] if `depth` is not
/// in 3 to 38, [`Error::LengthMismatch`] if the planes are not equally long. The planes are
/// unchanged then.
#[inline(always)]
pub(crate) fn icc_from_lab<S: Simd>(
    simd: S,
    planes: [&mut [f32]; 3],
    parameters: LabParameters,
    precisions: [u8; 3],
    depth: u8,
) -> Result<(), Error> {
    let steps = steps(parameters, precisions, depth)?;
    let factor = |plane: usize| Reals::splat(simd, steps[plane].factor);
    let start = |plane: usize| Reals::splat(simd, steps[plane].start);
    let (factors, starts) = (
        [factor(0), factor(1), factor(2)],
        [start(0), start(1), start(2)],
    );
    replace(
        simd,
        planes,
        #[inline(always)]
        |[l, a, b]| {
            [
                l.times_plus(factors[0], starts[0]),
                a.times_plus(factors[1], starts[1]),
                b.times_plus(factors[2], starts[2]),
            ]
        },
    )
}

/// A sample `x` becomes `x * factor + start`.
#[derive(Clone, Copy)]
struct Step {
    factor: f32,
    start: f32,
}

fn steps(parameters: LabParameters, precisions: [u8; 3], depth: u8) -> Result<[Step; 3], Error> {
    if precisions.iter().any(|precision| *precision < 4) {
        return Err(Error::Precision);
    }
    if depth < 3 {
        return Err(Error::BitDepth);
    }
    let full = largest(depth, Error::BitDepth)?.min(real(u32::MAX.into()));
    let middle = power(depth - 1);
    let three_eighths = power(depth - 2).saturating_add(power(depth - 3));

    let LabParameters { l, a, b } = parameters;
    let l = Span::new(l, (100, 0), precisions[0])?;
    let a = Span::new(a, (170, middle), precisions[1])?;
    let b = Span::new(b, (200, three_eighths), precisions[2])?;
    // L from 0 to 100, a and b from -128 to 127.
    let (of_l, of_ab) = (full / 100.0, full / 255.0);
    Ok([
        Step {
            factor: l.per_level() * of_l,
            start: l.low * of_l,
        },
        Step {
            factor: a.per_level() * of_ab,
            start: (a.low + 128.0) * of_ab,
        },
        Step {
            factor: b.per_level() * of_ab,
            start: (b.low + 128.0) * of_ab,
        },
    ])
}

/// `2^exponent`, or the largest number if that is too large.
fn power(exponent: u8) -> u32 {
    1_u32.checked_shl(exponent.into()).unwrap_or(u32::MAX)
}

/// The numbers that the smallest and the largest sample stand for.
struct Span {
    low: f32,
    high: f32,
    /// The largest sample.
    levels: f32,
}

impl Span {
    /// `default` has the range and the offset if they are absent.
    fn new(axis: LabAxis, default: (u32, u32), precision: u8) -> Result<Self, Error> {
        let levels = largest(precision, Error::Precision)?;
        let range = real(axis.range.unwrap_or(default.0).into());
        let offset = real(axis.offset.unwrap_or(default.1).into());
        let low = -(range * offset) / levels;
        Ok(Self {
            low,
            high: low + range,
            levels,
        })
    }

    fn per_level(&self) -> f32 {
        (self.high - self.low) / self.levels
    }
}
