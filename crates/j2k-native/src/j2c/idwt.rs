//! Performing the inverse discrete wavelet transform, as specified in Annex F.

use alloc::vec::Vec;

pub(crate) use super::rect::IntRect;
use crate::{try_zero_fill_decode_elements, Result};

mod banded;
mod direct;
mod filter_common;
mod horizontal;
mod integer;
mod interleave;
mod interleave_i64;
mod lines;
mod lines_exact;
mod model;
mod orchestrate;
mod roi;
mod vertical;
pub(crate) mod window;

#[cfg(feature = "parallel")]
pub(crate) use banded::native_pack_uses_pool;
pub(crate) use banded::{
    banded_scratch_elements_for_execution, can_pack_direct_gray_step,
    direct_gray_pack_scratch_elements, pack_last_level, pack_last_level_gray,
    pack_single_decomposition_gray, retained_rgb_pack_scratch, GrayRowEmitter, LastLevel,
    RgbOutputLevel,
};
pub(in crate::j2c) use banded::{lift_rows, scale_samples};
pub(crate) use direct::{
    apply_codestream_pyramid, apply_codestream_single_decomposition_idwt_job,
    apply_single_decomposition_idwt_job, gray_pyramid_pair_scratch_elements,
    CodestreamPyramidLevel,
};
#[cfg(test)]
pub(crate) use horizontal::test_irreversible_filter_97i;
pub(crate) use integer::{copy_values_from_bits, values_from_bits};
pub(crate) use lines::{LineReconstruction, StreamedRow, SubBandRows};
pub(crate) use lines_exact::{largest_integer_magnitude, largest_magnitude, past_f32};
#[cfg(all(test, feature = "parallel"))]
pub(crate) use model::idwt_buffer_size;
pub(crate) use model::{IDWTOutput, IdwtPlacement};
pub(crate) use orchestrate::{apply, lifts_in_lanes, planned_workspace_elements};
#[cfg(feature = "parallel")]
pub(crate) use roi::streamed_batch_rows;
pub(crate) use roi::{last_level_fits_channels, roi_idwt_peak_elements, ComponentLines, LinePlan};

// Decoded high-pass sub-bands include JPEG 2000's orientation gain. OpenJPEG's
// synthesis constant is therefore halved at this internal codestream boundary.
const OPENJPEG_NORMALIZED_HIGH_PASS_F32: f32 =
    j2k_codec_math::dwt::IDWT97_OPENJPEG_TWO_INV_KAPPA_F32 * 0.5;

#[cfg(test)]
std::thread_local! {
    static ZERO_INITIALIZED_SAMPLES: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_zero_initialized_samples() {
    ZERO_INITIALIZED_SAMPLES.set(0);
}

/// IDWT level and band-scratch samples zero-initialized on this thread since
/// the last reset.
#[cfg(test)]
pub(crate) fn zero_initialized_samples() -> usize {
    ZERO_INITIALIZED_SAMPLES.get()
}

/// Make the first `len` samples of an IDWT level or band-scratch buffer
/// addressable; callers use `buffer[..len]`.
///
/// The buffer never shrinks. Every level and band writes all `len` samples
/// before reading any of them, so samples a previous level or component left
/// behind need no zeroing; only newly grown samples are initialized.
fn try_grow_level_buffer(buffer: &mut Vec<f32>, len: usize) -> Result<()> {
    if buffer.len() >= len {
        return Ok(());
    }
    #[cfg(test)]
    ZERO_INITIALIZED_SAMPLES.set(ZERO_INITIALIZED_SAMPLES.get() + len - buffer.len());
    if buffer.capacity() < len {
        // Nothing left behind is read, so a buffer that must grow is replaced
        // by a zeroed one rather than copied into a larger allocation.
        buffer.clear();
    }
    try_zero_fill_decode_elements(buffer, len)
}

#[cfg(test)]
mod tests;
