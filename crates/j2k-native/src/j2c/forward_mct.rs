//! The encoder's component transforms, the reverse of those in `mct`: RCT for
//! lossless and ICT for lossy images.

use alloc::vec::Vec;

use super::transform::{self, ForwardIct};
use crate::math::{dispatch, floor_f32, mul_add, Level};
use j2k_codec_math::mct;

/// The reversible transform of the first three components, in place (T.800 G.2.1).
///
/// They become `(R + 2G + B) / 4` rounded down, `B - G` and `R - G`.
pub(crate) fn forward_rct<T: transform::Sample>(components: &mut [Vec<T>]) {
    let [first, second, third, ..] = components else {
        debug_assert!(false, "a component transform needs three components");
        return;
    };
    let planes = [&mut first[..], &mut second[..], &mut third[..]];
    let transformed = dispatch!(Level::new(), simd => transform::forward_rct(simd, planes));
    debug_assert!(transformed.is_ok(), "the components have one size");
}

/// The forward RCT of one (R, G, B) sample triple.
#[expect(clippy::inline_always, reason = "runs once per pixel")]
#[inline(always)]
pub(crate) fn rct_pixel(r: f32, g: f32, b: f32) -> [f32; 3] {
    [
        floor_f32((r + 2.0 * g + b) * mct::RCT_QUARTER),
        b - g,
        r - g,
    ]
}

/// The irreversible transform of the first three components, in place (T.800
/// G.3.1). The factors are in `j2k_codec_math::mct`.
pub(crate) fn forward_ict(components: &mut [Vec<f32>]) {
    let [first, second, third, ..] = components else {
        debug_assert!(false, "a component transform needs three components");
        return;
    };
    let planes = [&mut first[..], &mut second[..], &mut third[..]];
    let transformed =
        dispatch!(Level::new(), simd => transform::forward_ict(simd, planes, FORWARD_ICT));
    debug_assert!(transformed.is_ok(), "the components have one size");
}

const FORWARD_ICT: ForwardIct = ForwardIct {
    y: [mct::ICT_FWD_Y_R, mct::ICT_FWD_Y_G, mct::ICT_FWD_Y_B],
    cb: [mct::ICT_FWD_CB_R, mct::ICT_FWD_CB_G, mct::ICT_FWD_CB_B],
    cr: [mct::ICT_FWD_CR_R, mct::ICT_FWD_CR_G, mct::ICT_FWD_CR_B],
};

/// The forward ICT of one (R, G, B) sample triple.
#[expect(clippy::inline_always, reason = "runs once per pixel")]
#[inline(always)]
pub(crate) fn ict_pixel(r: f32, g: f32, b: f32) -> [f32; 3] {
    let y = mul_add(
        mct::ICT_FWD_Y_B,
        b,
        mul_add(mct::ICT_FWD_Y_R, r, mct::ICT_FWD_Y_G * g),
    );
    let cb = mul_add(
        mct::ICT_FWD_CB_B,
        b,
        mul_add(mct::ICT_FWD_CB_R, r, mct::ICT_FWD_CB_G * g),
    );
    let cr = mul_add(
        mct::ICT_FWD_CR_B,
        b,
        mul_add(mct::ICT_FWD_CR_R, r, mct::ICT_FWD_CR_G * g),
    );
    [y, cb, cr]
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    /// What a transform makes of one pixel.
    fn transformed(forward: impl Fn(&mut [Vec<f32>]), pixel: [f32; 3]) -> [f32; 3] {
        let mut planes = pixel.map(|sample| vec![sample]);
        forward(&mut planes);
        planes.map(|plane| plane[0])
    }

    const PIXELS: [[f32; 3]; 6] = [
        [128.0, 64.0, 200.0],
        [200.0, 100.0, 50.0],
        [100.0, 150.0, 200.0],
        [0.0, 255.0, 1.0],
        [-128.0, 127.0, -3.0],
        [255.0, 0.0, 255.0],
    ];

    #[test]
    fn rct_has_the_values_of_the_equations() {
        // (100 + 2 * 150 + 200) / 4, 200 - 150, 100 - 150
        let pixel = transformed(forward_rct, [100.0, 150.0, 200.0]);
        assert_eq!(pixel, [150.0, 50.0, -50.0]);
        // -129 / 4 is rounded down.
        let pixel = transformed(forward_rct, [0.0, -64.0, -1.0]);
        assert_eq!(pixel, [-33.0, 63.0, 64.0]);
    }

    #[test]
    fn inverse_rct_gives_the_colours_back() {
        for colours in PIXELS {
            // Equations G-6 to G-8
            let [y, u, v] = transformed(forward_rct, colours);
            let green = y - ((u + v) / 4.0).floor();
            assert_eq!([v + green, green, u + green], colours);
        }
    }

    #[test]
    fn gray_has_no_colour_differences() {
        for gray in [-128.0, 0.0, 1.0, 128.0, 4095.0] {
            for forward in [forward_rct::<f32>, forward_ict] {
                let [y, cb, cr] = transformed(forward, [gray; 3]);
                // The factors of the ICT have five digits.
                let tolerance = 0.001 + gray.abs() * 0.000_02;
                assert!((y - gray).abs() < tolerance, "{gray}: {y}");
                assert!(cb.abs() < tolerance, "{gray}: {cb}");
                assert!(cr.abs() < tolerance, "{gray}: {cr}");
            }
        }
    }

    #[test]
    fn forward_ict_uses_target_independent_fused_rounding() {
        let mut comps = vec![vec![32.0, 35.0], vec![-7.0, -5.0], vec![-75.0, -74.0]];

        forward_ict(&mut comps);

        assert_eq!(
            [
                comps[0][0].to_bits(),
                comps[0][1].to_bits(),
                comps[1][0].to_bits(),
                comps[1][1].to_bits(),
                comps[2][0].to_bits(),
                comps[2][1].to_bits(),
            ],
            [
                0xc045_d2f3,
                0xbf67_efa2,
                0xc222_5321,
                0xc224_fff3,
                0x41c8_3b8e,
                0x41cc_e214,
            ]
        );
    }

    #[test]
    fn inverse_ict_gives_the_colours_back() {
        for colours in PIXELS {
            // Equations G-12 to G-14
            let [y, cb, cr] = transformed(forward_ict, colours);
            let back = [
                y + mct::ICT_INV_R_CR * cr,
                y - mct::ICT_INV_G_CB.abs() * cb - mct::ICT_INV_G_CR.abs() * cr,
                y + mct::ICT_INV_B_CB * cb,
            ];
            for (sample, colour) in back.into_iter().zip(colours) {
                assert!((sample - colour).abs() < 0.1, "{colours:?} became {back:?}");
            }
        }
    }
}
