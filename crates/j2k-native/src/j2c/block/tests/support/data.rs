// SPDX-License-Identifier: MIT OR Apache-2.0

//! Synthetic code-blocks.

use super::Rng;
use crate::j2c::block::Orientation;

pub(crate) type Sample = (bool, u64);

/// Blocks with the statistics of wavelet coefficients: Laplacian values whose
/// scale varies smoothly over the block, along the edges that the sub-band
/// responds to. `scale` sets the overall size of the values.
pub(crate) fn wavelet_like(
    rng: &mut Rng,
    width: usize,
    height: usize,
    orientation: Orientation,
    scale: f64,
) -> Vec<Sample> {
    // Vertical edges show up in HL, horizontal ones in LH.
    let (reach_x, reach_y) = match orientation {
        Orientation::LL => (6, 6),
        Orientation::HL => (1, 8),
        Orientation::LH => (8, 1),
        Orientation::HH => (3, 3),
    };
    let activity = smooth_noise(rng, width, height, reach_x, reach_y);
    let trend = smooth_noise(rng, width, height, 5, 5);
    (0..width * height)
        .map(|at| {
            // Log-normal local scale: most of the block is quiet.
            let local = scale * (1.6 * activity[at]).exp();
            let laplacian = -(1.0 - rng.unit()).ln() * local;
            let mut value = if rng.chance(1, 2) {
                -laplacian
            } else {
                laplacian
            };
            if orientation == Orientation::LL {
                value += trend[at] * scale * 6.0;
            }
            (value < 0.0, value.abs() as u64)
        })
        .map(|(negative, magnitude)| (negative && magnitude != 0, magnitude.min(0x7FFF_FFFF)))
        .collect()
}

/// White noise averaged over a box, scaled to unit variance.
fn smooth_noise(rng: &mut Rng, width: usize, height: usize, rx: usize, ry: usize) -> Vec<f64> {
    let (outer_w, outer_h) = (width + 2 * rx, height + 2 * ry);
    let noise: Vec<f64> = (0..outer_w * outer_h)
        .map(|_| (0..4).map(|_| rng.unit() - 0.5).sum::<f64>() * 3f64.sqrt())
        .collect();
    let gain = 1.0 / (((2 * rx + 1) * (2 * ry + 1)) as f64).sqrt();
    let mut out = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let mut sum = 0.0;
            for row in y..=y + 2 * ry {
                sum += noise[row * outer_w + x..][..=2 * rx].iter().sum::<f64>();
            }
            out.push(sum * gain);
        }
    }
    out
}

/// Kinds of test content.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Content {
    Zero,
    Sparse,
    Dense,
    Smooth,
    Wavelet,
    Extreme,
}

pub(crate) const CONTENTS: [Content; 6] = [
    Content::Zero,
    Content::Sparse,
    Content::Dense,
    Content::Smooth,
    Content::Wavelet,
    Content::Extreme,
];

/// A block whose magnitudes have at most `bitplanes` bits.
pub(crate) fn content(
    rng: &mut Rng,
    kind: Content,
    width: usize,
    height: usize,
    bitplanes: u32,
) -> Vec<Sample> {
    let limit = (1u64 << bitplanes) - 1;
    let area = width * height;
    let mut samples: Vec<Sample> = match kind {
        Content::Zero => vec![(false, 0); area],
        Content::Sparse => (0..area)
            .map(|_| {
                let magnitude = if rng.chance(1, 40) {
                    rng.next() & limit
                } else {
                    0
                };
                (rng.chance(1, 2), magnitude)
            })
            .collect(),
        Content::Dense => (0..area)
            .map(|_| (rng.chance(1, 2), rng.next() & limit))
            .collect(),
        Content::Smooth => {
            let phase = rng.unit() * 6.0;
            (0..area)
                .map(|at| {
                    let (x, y) = ((at % width) as f64, (at / width) as f64);
                    let wave = (x * 0.11 + phase).sin() * (y * 0.07 + phase).cos();
                    (wave < 0.0, ((wave.abs() * limit as f64) as u64).min(limit))
                })
                .collect()
        }
        Content::Wavelet => {
            let scale = (limit as f64 / 60.0).max(0.4);
            wavelet_like(rng, width, height, Orientation::HL, scale)
                .into_iter()
                .map(|(negative, magnitude)| (negative, magnitude.min(limit)))
                .collect()
        }
        Content::Extreme => (0..area)
            .map(|_| (rng.chance(1, 8), if rng.chance(1, 9) { 0 } else { limit }))
            .collect(),
    };
    for (negative, magnitude) in &mut samples {
        *negative &= *magnitude != 0;
    }
    samples
}
