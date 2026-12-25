// SPDX-License-Identifier: MIT OR Apache-2.0

mod descriptors;
mod params;
mod pipelines;

#[cfg(test)]
pub(super) use descriptors::FastTextureRepairCtx;
pub(super) use descriptors::{
    FastRegionScaledMetal, FastScratchKeys, FastSubsampledMetal, FastSubsampledPacket,
};
pub(super) use params::{
    entropy_checkpoints_buffer, entropy_decode_thread_count, fast444_params, fast444_region_params,
    fast444_scaled_params, fast444_scaled_region_params, fast_subsampled_full_mcu_scaled_window,
    fast_subsampled_full_mcu_window, fast_subsampled_params, fast_subsampled_region_params,
    fast_subsampled_scaled_params, fast_subsampled_scaled_region_params,
    fast_subsampled_windowed_pack_params_for_dims, region_restarts, restart_offsets_buffer,
};

#[cfg(test)]
pub(super) use params::{mcu_range_for_rect, restart_work_for_mcu_range};
