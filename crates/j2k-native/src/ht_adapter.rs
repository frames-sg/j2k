// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::measures::Dimensions;
use crate::{j2c, HtCodeBlockDecodeJob, HtUvlcTableEntry, Result};

/// Adapter HTJ2K SigProp benchmark state for backend experimentation.
#[doc(hidden)]
pub struct HtSigPropBenchmarkState(j2c::ht_block_decode::HtSigPropBenchmarkState);

impl HtSigPropBenchmarkState {
    /// Coefficient buffer length required by `decode_ht_sigprop_benchmark_state`.
    #[must_use]
    pub fn output_len(&self) -> usize {
        self.0.output_len()
    }
}

/// Adapter helper that precomputes cleanup-derived SigProp inputs for benchmarks.
#[doc(hidden)]
pub fn prepare_ht_sigprop_benchmark_state(
    job: HtCodeBlockDecodeJob<'_>,
) -> Result<HtSigPropBenchmarkState> {
    let block = j2c::ht_block_decode::HtBlockToDecode {
        segments: j2c::ht_block_decode::HtCodeBlockSegments::from_combined_payload(
            job.data,
            job.cleanup_length,
            job.refinement_length,
        )?,
        size: Dimensions {
            width: job.width,
            height: job.height,
        },
        zero_bit_planes: job.missing_bit_planes,
        magnitude_bit_planes: job.num_bitplanes,
        pass_count: job.number_of_coding_passes,
        vertically_causal: job.stripe_causal,
        damage_is_error: job.strict,
    };
    let state = j2c::ht_block_decode::HtSigPropBenchmarkState::new(&block)?;
    Ok(HtSigPropBenchmarkState(state))
}

/// Adapter helper that runs only the HTJ2K significance-propagation phase.
#[doc(hidden)]
pub fn decode_ht_sigprop_benchmark_state(
    state: &mut HtSigPropBenchmarkState,
    output: &mut [u32],
) -> Result<()> {
    state.0.decode(output)
}

/// Adapter HTJ2K VLC table 0 for backend experimentation.
#[doc(hidden)]
#[must_use]
pub fn ht_vlc_table0() -> &'static [u16; 1024] {
    &j2c::ht_tables::VLC_TABLE0
}

/// Adapter HTJ2K VLC table 1 for backend experimentation.
#[doc(hidden)]
#[must_use]
pub fn ht_vlc_table1() -> &'static [u16; 1024] {
    &j2c::ht_tables::VLC_TABLE1
}

/// Adapter HTJ2K UVLC table 0 for backend experimentation.
#[doc(hidden)]
#[must_use]
pub fn ht_uvlc_table0() -> &'static [u16; 320] {
    &j2c::ht_tables::UVLC_TABLE0
}

/// Adapter HTJ2K UVLC table 1 for backend experimentation.
#[doc(hidden)]
#[must_use]
pub fn ht_uvlc_table1() -> &'static [u16; 256] {
    &j2c::ht_tables::UVLC_TABLE1
}

/// Adapter HTJ2K cleanup encoder VLC table 0 for backend experimentation.
#[doc(hidden)]
#[must_use]
pub fn ht_vlc_encode_table0() -> &'static [u16; 2048] {
    &j2c::ht_tables::HT_VLC_ENCODE_TABLE0
}

/// Adapter HTJ2K cleanup encoder VLC table 1 for backend experimentation.
#[doc(hidden)]
#[must_use]
pub fn ht_vlc_encode_table1() -> &'static [u16; 2048] {
    &j2c::ht_tables::HT_VLC_ENCODE_TABLE1
}

/// Adapter HTJ2K cleanup encoder UVLC table for backend experimentation.
#[doc(hidden)]
#[must_use]
pub fn ht_uvlc_encode_table() -> &'static [HtUvlcTableEntry; 75] {
    &j2c::ht_tables::HT_UVLC_ENCODE_TABLE
}

/// Adapter HTJ2K cleanup encoder UVLC table packed for byte-addressed backends.
#[doc(hidden)]
#[must_use]
pub fn ht_uvlc_encode_table_bytes() -> &'static [u8] {
    &j2c::ht_tables::HT_UVLC_ENCODE_TABLE_BYTES
}

#[cfg(test)]
mod tests;
