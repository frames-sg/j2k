// SPDX-License-Identifier: MIT OR Apache-2.0

//! Statistics about the quads of a code-block, for tuning.

use super::{MAGNITUDE_TOO_LARGE, TOO_MANY_BITPLANES};
use crate::j2c::coefficient_view::{validate_tier1_code_block_geometry, CoefficientBlockView};
use crate::j2c::ht;
use crate::{EncodeResult, HtCleanupEncodeDistribution};
use j2k_types::MAX_HTJ2K_CODED_BITPLANES;

/// Count what the cleanup pass of all bit-planes codes. A block of zeros has
/// nothing to count.
pub(crate) fn collect_encode_distribution(
    coefficients: &[i32],
    width: u32,
    height: u32,
    total_bitplanes: u8,
) -> EncodeResult<HtCleanupEncodeDistribution> {
    if total_bitplanes > MAX_HTJ2K_CODED_BITPLANES {
        return Err(TOO_MANY_BITPLANES);
    }
    let (width, height) = (width as usize, height as usize);
    validate_tier1_code_block_geometry(width, height)?;
    CoefficientBlockView::try_contiguous(coefficients, width, height)?;
    let mut distribution = HtCleanupEncodeDistribution::default();
    if coefficients.iter().all(|&sample| sample == 0) {
        return Ok(distribution);
    }
    if total_bitplanes == 0 {
        return Err(MAGNITUDE_TOO_LARGE);
    }
    let parameters = ht::Parameters {
        width,
        height,
        bitplanes: total_bitplanes,
        plane: 0,
        passes: 1,
        vertically_causal: false,
    };
    ht::visit_quads(&parameters, coefficients, width, |quad| {
        count(&mut distribution, quad);
    })?;
    Ok(distribution)
}

fn count(distribution: &mut HtCleanupEncodeDistribution, quad: ht::Quad) {
    let rho = usize::from(quad.significance);
    distribution.total_quads += 1;
    distribution.rho_counts[rho] += 1;
    if quad.first_row {
        distribution.initial_quads += 1;
        distribution.initial_rho_counts[rho] += 1;
    } else {
        distribution.non_initial_quads += 1;
        distribution.non_initial_rho_counts[rho] += 1;
        distribution.non_initial_u_q_counts[bucket(quad.u)] += 1;
        distribution.non_initial_e_qmax_counts[bucket(quad.largest_exponent)] += 1;
        distribution.non_initial_kappa_counts[bucket(quad.predictor)] += 1;
        distribution.non_initial_rho_u_q_counts[rho][bucket(quad.u)] += 1;
    }
    if rho == 0 {
        return;
    }
    distribution.mag_sign_calls += 1;
    distribution.mag_sign_rho_counts[rho] += 1;
    let bound = quad.predictor + quad.u;
    for sample in (0..4).filter(|sample| quad.significance >> sample & 1 != 0) {
        let bits = bound.saturating_sub(quad.known_bits >> sample & 1);
        distribution.mag_sign_sample_bit_counts[bucket(bits)] += 1;
        distribution.mag_sign_encoded_samples += 1;
    }
}

/// The place in a histogram of 32 values. The last one also has all above.
fn bucket(value: u8) -> usize {
    usize::from(value.min(31))
}

#[cfg(test)]
mod tests;
