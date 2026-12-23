// SPDX-License-Identifier: MIT OR Apache-2.0

use j2k_core::{try_host_vec_from_slice, try_host_vec_with_capacity};

use super::{
    error::allocation_error,
    shared::{high_len, low_len, WaveletKind, ALPHA, BETA, DELTA, GAMMA, INV_KAPPA, KAPPA},
    SparseWeightRowsError,
};

pub(super) struct DwtOneDimensional {
    pub(super) low: Vec<f64>,
    pub(super) high: Vec<f64>,
}

pub(super) fn try_linearized_from_sample_slice(
    samples: &[f64],
    wavelet: WaveletKind,
) -> Result<DwtOneDimensional, SparseWeightRowsError> {
    let low = try_host_vec_with_capacity(low_len(samples.len())).map_err(allocation_error)?;
    let high = try_host_vec_with_capacity(high_len(samples.len())).map_err(allocation_error)?;
    match wavelet {
        WaveletKind::Reversible53 => Ok(linearized_53_with_buffers(samples, low, high)),
        WaveletKind::Irreversible97 => {
            let lifted = try_host_vec_from_slice(samples).map_err(allocation_error)?;
            Ok(linearized_97_with_buffers(lifted, low, high))
        }
    }
}

fn linearized_53_with_buffers(
    samples: &[f64],
    mut low: Vec<f64>,
    mut high: Vec<f64>,
) -> DwtOneDimensional {
    for odd_idx in (1..samples.len()).step_by(2) {
        let left = samples[odd_idx - 1];
        let right = samples.get(odd_idx + 1).copied().unwrap_or(left);
        high.push(samples[odd_idx] - f64::midpoint(left, right));
    }

    for even_idx in (0..samples.len()).step_by(2) {
        let current = samples[even_idx];
        let even_output_idx = even_idx / 2;
        let left_high = even_output_idx.checked_sub(1).and_then(|idx| high.get(idx));
        let right_high = high.get(even_output_idx);
        let update = match (left_high, right_high) {
            (Some(left), Some(right)) => (*left + *right) * 0.25,
            (None, Some(right)) => *right * 0.5,
            (Some(left), None) => *left * 0.5,
            (None, None) => 0.0,
        };
        low.push(current + update);
    }

    DwtOneDimensional { low, high }
}

fn linearized_97_with_buffers(
    mut lifted: Vec<f64>,
    mut low: Vec<f64>,
    mut high: Vec<f64>,
) -> DwtOneDimensional {
    forward_lift_97(&mut lifted);
    for (index, value) in lifted.into_iter().enumerate() {
        if index.is_multiple_of(2) {
            low.push(value);
        } else {
            high.push(value);
        }
    }
    DwtOneDimensional { low, high }
}

/// T.800 F.4.8.2, in place: low values at even places, high values at odd ones.
fn forward_lift_97(line: &mut [f64]) {
    if line.len() < 2 {
        return;
    }
    for (first, factor) in [(1, ALPHA), (0, BETA), (1, GAMMA), (0, DELTA)] {
        lifting_step(line, first, factor);
    }
    for (i, value) in line.iter_mut().enumerate() {
        *value *= if i.is_multiple_of(2) {
            INV_KAPPA
        } else {
            KAPPA
        };
    }
}

/// Adds `factor` times the sum of both neighbors to every second value, from `first` on.
/// At an end of the line, symmetric extension makes both neighbors the same one.
fn lifting_step(line: &mut [f64], first: usize, factor: f64) {
    for i in (first..line.len()).step_by(2) {
        let left = if i > 0 { line[i - 1] } else { line[i + 1] };
        let right = if i + 1 < line.len() {
            line[i + 1]
        } else {
            line[i - 1]
        };
        line[i] += factor * (left + right);
    }
}
