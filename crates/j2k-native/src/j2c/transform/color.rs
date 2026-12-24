// SPDX-License-Identifier: MIT OR Apache-2.0

//! Multiple component transformations, Annex G.

use crate::j2c::transform::lanes::{F32s, Lanes, Real, Reversible};
use crate::j2c::transform::rows::for_each;
use crate::j2c::transform::{same_length, Error, Sample};
use crate::math::Simd;

/// Coefficients of the inverse ICT, Equations (G-12) to (G-14).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct InverseIct {
    /// Factor of the third component in the first output.
    pub(crate) red_from_cr: f32,
    /// Factor of the second component in the second output.
    pub(crate) green_from_cb: f32,
    /// Factor of the third component in the second output.
    pub(crate) green_from_cr: f32,
    /// Factor of the second component in the third output.
    pub(crate) blue_from_cb: f32,
}

/// Coefficients of the forward ICT, Equations (G-9) to (G-11). Every output has the
/// factors of the first, second and third input.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ForwardIct {
    /// First output, Equation (G-9).
    pub(crate) y: [f32; 3],
    /// Second output, Equation (G-10).
    pub(crate) cb: [f32; 3],
    /// Third output, Equation (G-11).
    pub(crate) cr: [f32; 3],
}

/// Inverse RCT (G.2.2) and level shift (G.1.2) of three components in place.
///
/// `shift[i]` is added to component `i` at the end.
#[inline(always)]
pub(crate) fn inverse_rct<S: Simd, T: Sample>(
    simd: S,
    components: [&mut [T]; 3],
    shift: [T; 3],
) -> Result<(), Error> {
    let [c0, c1, c2] = components;
    same_length(c0.len(), &[c1.len(), c2.len()])?;
    let [shift_r, shift_g, shift_b] = splat_all::<T::Lanes<S>, 3>(simd, shift);
    for_each::<T::Lanes<S>, 3, 0>(
        simd,
        [c0, c1, c2],
        [],
        #[inline(always)]
        |[y, cb, cr], []| {
            let g = y.sub(cr.add(cb).quarter());
            [
                cr.add(g).add(shift_r),
                g.add(shift_g),
                cb.add(g).add(shift_b),
            ]
        },
    );
    Ok(())
}

/// Forward RCT (G.2.1) of three components in place.
#[inline(always)]
pub(crate) fn forward_rct<S: Simd, T: Sample>(
    simd: S,
    components: [&mut [T]; 3],
) -> Result<(), Error> {
    let [c0, c1, c2] = components;
    same_length(c0.len(), &[c1.len(), c2.len()])?;
    for_each::<T::Lanes<S>, 3, 0>(
        simd,
        [c0, c1, c2],
        [],
        #[inline(always)]
        |[r, g, b], []| {
            // Doubling is exact, so `g + g` is `2 * g`.
            [r.add(g.add(g)).add(b).quarter(), b.sub(g), r.sub(g)]
        },
    );
    Ok(())
}

/// Inverse ICT (G.3.2) and level shift (G.1.2) of three components in place.
///
/// `shift[i]` is added to component `i` at the end.
#[inline(always)]
pub(crate) fn inverse_ict<S: Simd>(
    simd: S,
    components: [&mut [f32]; 3],
    coefficients: InverseIct,
    shift: [f32; 3],
) -> Result<(), Error> {
    let [c0, c1, c2] = components;
    same_length(c0.len(), &[c1.len(), c2.len()])?;
    let [shift_r, shift_g, shift_b] = splat_all::<F32s<S>, 3>(simd, shift);
    let InverseIct {
        red_from_cr,
        green_from_cb,
        green_from_cr,
        blue_from_cb,
    } = coefficients;
    let [red_from_cr, green_from_cb, green_from_cr, blue_from_cb] = splat_all::<F32s<S>, 4>(
        simd,
        [red_from_cr, green_from_cb, green_from_cr, blue_from_cb],
    );
    for_each::<F32s<S>, 3, 0>(
        simd,
        [c0, c1, c2],
        [],
        #[inline(always)]
        |[y, cb, cr], []| {
            let r = cr.mul_add(red_from_cr, y);
            let g = cr.mul_add(green_from_cr, cb.mul_add(green_from_cb, y));
            let b = cb.mul_add(blue_from_cb, y);
            [r.add(shift_r), g.add(shift_g), b.add(shift_b)]
        },
    );
    Ok(())
}

/// Forward ICT (G.3.1) of three components in place.
#[inline(always)]
pub(crate) fn forward_ict<S: Simd>(
    simd: S,
    components: [&mut [f32]; 3],
    coefficients: ForwardIct,
) -> Result<(), Error> {
    let [c0, c1, c2] = components;
    same_length(c0.len(), &[c1.len(), c2.len()])?;
    let y = splat_all::<F32s<S>, 3>(simd, coefficients.y);
    let cb = splat_all::<F32s<S>, 3>(simd, coefficients.cb);
    let cr = splat_all::<F32s<S>, 3>(simd, coefficients.cr);
    for_each::<F32s<S>, 3, 0>(
        simd,
        [c0, c1, c2],
        [],
        #[inline(always)]
        |rgb, []| {
            [
                weighted_sum(y, rgb),
                weighted_sum(cb, rgb),
                weighted_sum(cr, rgb),
            ]
        },
    );
    Ok(())
}

/// The second product is rounded, then the first and the third are added with one
/// rounding each.
#[inline(always)]
fn weighted_sum<L: Real>([of_r, of_g, of_b]: [L; 3], [r, g, b]: [L; 3]) -> L {
    of_b.mul_add(b, of_r.mul_add(r, of_g.mul(g)))
}

#[inline(always)]
fn splat_all<L: Lanes, const N: usize>(token: L::Token, values: [L::Sample; N]) -> [L; N] {
    let mut vectors = [L::splat(token, L::Sample::default()); N];
    for (vector, value) in vectors.iter_mut().zip(values) {
        *vector = L::splat(token, value);
    }
    vectors
}
