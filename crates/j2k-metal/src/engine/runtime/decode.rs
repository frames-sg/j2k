// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::metal_types::{Buffer, ComputePipelineState, Device};
use j2k_metal_support::{checked_shared_buffer_with_slice, MetalPipelineLoader, MetalSupportError};
use j2k_native::{ht_uvlc_table0, ht_uvlc_table1, ht_vlc_table0, ht_vlc_table1};
use objc2_metal::MTLDevice;

pub(in crate::engine) struct DecodeKernels {
    pub(in crate::engine) max_threadgroup_memory_length: usize,
    pub(in crate::engine) expand_sampled_plane: ComputePipelineState,
    pub(in crate::engine) pack_gray8: ComputePipelineState,
    pub(in crate::engine) pack_rgb8: ComputePipelineState,
    pub(in crate::engine) pack_mct_rgb8: ComputePipelineState,
    pub(in crate::engine) pack_mct_rgb8_batched: ComputePipelineState,
    pub(in crate::engine) pack_rgb_opaque_rgba8: ComputePipelineState,
    pub(in crate::engine) pack_rgba8: ComputePipelineState,
    pub(in crate::engine) pack_gray16: ComputePipelineState,
    pub(in crate::engine) pack_rgb16: ComputePipelineState,
    pub(in crate::engine) pack_u8_repeated_gray: ComputePipelineState,
    pub(in crate::engine) pack_u16_repeated_gray: ComputePipelineState,
    pub(in crate::engine) classic_cleanup_plain_batched: ComputePipelineState,
    pub(in crate::engine) classic_cleanup_plain_dense_batched: ComputePipelineState,
    pub(in crate::engine) classic_cleanup_batched: ComputePipelineState,
    pub(in crate::engine) classic_cleanup_plain_repeated_batched: ComputePipelineState,
    pub(in crate::engine) classic_cleanup_plain_shared_batched: ComputePipelineState,
    pub(in crate::engine) classic_cleanup_repeated_batched: ComputePipelineState,
    pub(in crate::engine) classic_store_repeated_batched: ComputePipelineState,
    pub(in crate::engine) classic_store_shared_repeated_batched: ComputePipelineState,
    pub(in crate::engine) idwt_interleave: ComputePipelineState,
    pub(in crate::engine) idwt_reversible53_horizontal: ComputePipelineState,
    pub(in crate::engine) idwt_reversible53_interleave_horizontal_fused: ComputePipelineState,
    pub(in crate::engine) idwt_reversible53_vertical: ComputePipelineState,
    pub(in crate::engine) idwt_reversible53_vertical_fused: ComputePipelineState,
    pub(in crate::engine) idwt_reversible53_fused_2d: ComputePipelineState,
    pub(in crate::engine) idwt_irreversible97_fused_2d: ComputePipelineState,
    pub(in crate::engine) idwt53_stacked_mct_rgb8: ComputePipelineState,
    pub(in crate::engine) idwt53_stacked_mct_rgb8_i16: ComputePipelineState,
    /// Last-level 5/3 and 9/7 tile kernels for three components writing MCT
    /// RGB8, for dense high-pass sub-bands and for sub-bands with cell maps.
    pub(in crate::engine) idwt53_mct_rgb8: [ComputePipelineState; 2],
    pub(in crate::engine) idwt97_mct_rgb8: [ComputePipelineState; 2],
    pub(in crate::engine) idwt_reversible53_fused_2d_batched: ComputePipelineState,
    /// Indexed by `GrayStoreKind`.
    pub(in crate::engine) idwt53_gray_store: [ComputePipelineState; 4],
    pub(in crate::engine) idwt97_gray_store: [ComputePipelineState; 4],
    /// Indexed by `GrayStoreKind`, for `Gray8`, `Gray16` and `GrayI16` groups
    /// only.
    pub(in crate::engine) idwt53_stacked_gray_store: [ComputePipelineState; 3],
    pub(in crate::engine) idwt97_stacked_gray_store: [ComputePipelineState; 3],
    pub(in crate::engine) idwt_irreversible97_fused_2d_batched: ComputePipelineState,
    pub(in crate::engine) idwt_interleave_batched: ComputePipelineState,
    pub(in crate::engine) idwt_irreversible97_interleave_horizontal_scale: ComputePipelineState,
    pub(in crate::engine) idwt_irreversible97_interleave_horizontal_scale_batched:
        ComputePipelineState,
    pub(in crate::engine) idwt_irreversible97_interleave_horizontal_fused: ComputePipelineState,
    pub(in crate::engine) idwt_irreversible97_interleave_horizontal_fused_batched:
        ComputePipelineState,
    pub(in crate::engine) idwt_reversible53_horizontal_batched: ComputePipelineState,
    pub(in crate::engine) idwt_reversible53_interleave_horizontal_fused_batched:
        ComputePipelineState,
    pub(in crate::engine) idwt_reversible53_vertical_batched: ComputePipelineState,
    pub(in crate::engine) idwt_reversible53_vertical_fused_batched: ComputePipelineState,
    #[cfg(test)]
    pub(in crate::engine) idwt_irreversible97_horizontal_scale: ComputePipelineState,
    pub(in crate::engine) idwt_irreversible97_horizontal_lift_fused: ComputePipelineState,
    pub(in crate::engine) idwt_irreversible97_vertical_fused: ComputePipelineState,
    pub(in crate::engine) inverse_mct: ComputePipelineState,
    pub(in crate::engine) store_component: ComputePipelineState,
    pub(in crate::engine) store_component_repeated: ComputePipelineState,
    pub(in crate::engine) store_component_repeated_gray_u8: ComputePipelineState,
    pub(in crate::engine) store_component_repeated_gray_u16: ComputePipelineState,
    pub(in crate::engine) store_component_repeated_gray_i16: ComputePipelineState,
    pub(in crate::engine) store_component_repeated_gray_u8_contiguous: ComputePipelineState,
    pub(in crate::engine) store_component_repeated_gray_u16_contiguous: ComputePipelineState,
    pub(in crate::engine) store_component_gray_u8: ComputePipelineState,
    pub(in crate::engine) store_component_gray_u16: ComputePipelineState,
    pub(in crate::engine) store_component_gray_i16: ComputePipelineState,
    pub(in crate::engine) store_component_gray_i8_widened_u16: ComputePipelineState,
    pub(in crate::engine) store_native_rgb_batch_u8: ComputePipelineState,
    pub(in crate::engine) store_native_rgb_batch_u16: ComputePipelineState,
    pub(in crate::engine) store_native_rgb_batch_i16: ComputePipelineState,
    pub(in crate::engine) store_native_rgba_batch_u8: ComputePipelineState,
    pub(in crate::engine) store_native_rgba_batch_u16: ComputePipelineState,
    pub(in crate::engine) store_native_rgba_batch_i16: ComputePipelineState,
    pub(in crate::engine) ht_cleanup: ComputePipelineState,
    pub(in crate::engine) ht_cleanup_cleanup_only: ComputePipelineState,
    pub(in crate::engine) ht_cleanup_batched: ComputePipelineState,
    pub(in crate::engine) ht_cleanup_batched_cleanup_only: ComputePipelineState,
    pub(in crate::engine) ht_cleanup_batched_sigprop: ComputePipelineState,
    pub(in crate::engine) ht_cleanup_batched_magref: ComputePipelineState,
    pub(in crate::engine) ht_cleanup_repeated_batched_cleanup_only: ComputePipelineState,
    pub(in crate::engine) ht_cleanup_repeated_batched_sigprop: ComputePipelineState,
    pub(in crate::engine) ht_cleanup_repeated_batched_magref: ComputePipelineState,
    pub(in crate::engine) ht_cleanup_vlc_batched: ComputePipelineState,
    pub(in crate::engine) ht_cleanup_vlc_batched_i16: ComputePipelineState,
    pub(in crate::engine) ht_cleanup_vlc_repeated_batched: ComputePipelineState,
    pub(in crate::engine) ht_cleanup_magsgn_batched: ComputePipelineState,
    pub(in crate::engine) ht_cleanup_magsgn_batched_i16: ComputePipelineState,
    pub(in crate::engine) ht_cleanup_magsgn_repeated_batched: ComputePipelineState,
    pub(in crate::engine) ht_vlc_table0: Buffer,
    pub(in crate::engine) ht_vlc_table1: Buffer,
    pub(in crate::engine) ht_uvlc_table0: Buffer,
    pub(in crate::engine) ht_uvlc_table1: Buffer,
}

impl DecodeKernels {
    #[expect(
        clippy::too_many_lines,
        reason = "one field per compiled decode kernel; splitting the table hides no logic"
    )]
    pub(super) fn new(device: &Device) -> Result<Self, MetalSupportError> {
        let source = super::super::shader_source::decode_shader_source();
        let loader = MetalPipelineLoader::new(device, &source)?;
        Ok(Self {
            max_threadgroup_memory_length: device.maxThreadgroupMemoryLength(),
            expand_sampled_plane: loader.pipeline("j2k_expand_sampled_plane")?,
            pack_gray8: loader.pipeline("j2k_pack_gray8")?,
            pack_rgb8: loader.pipeline("j2k_pack_rgb8")?,
            pack_mct_rgb8: loader.pipeline("j2k_pack_mct_rgb8")?,
            pack_mct_rgb8_batched: loader.pipeline("j2k_pack_mct_rgb8_batched")?,
            pack_rgb_opaque_rgba8: loader.pipeline("j2k_pack_rgb_opaque_rgba8")?,
            pack_rgba8: loader.pipeline("j2k_pack_rgba8")?,
            pack_gray16: loader.pipeline("j2k_pack_gray16")?,
            pack_rgb16: loader.pipeline("j2k_pack_rgb16")?,
            pack_u8_repeated_gray: loader.pipeline("j2k_pack_u8_repeated_gray")?,
            pack_u16_repeated_gray: loader.pipeline("j2k_pack_u16_repeated_gray")?,
            classic_cleanup_plain_batched: loader
                .pipeline("j2k_decode_classic_cleanup_plain_batched")?,
            classic_cleanup_plain_dense_batched: loader
                .pipeline("j2k_decode_classic_cleanup_plain_dense_batched")?,
            classic_cleanup_batched: loader.pipeline("j2k_decode_classic_cleanup_batched")?,
            classic_cleanup_plain_repeated_batched: loader
                .pipeline("j2k_decode_classic_cleanup_plain_repeated_batched")?,
            classic_cleanup_plain_shared_batched: loader
                .pipeline("j2k_decode_classic_cleanup_plain_shared_batched")?,
            classic_cleanup_repeated_batched: loader
                .pipeline("j2k_decode_classic_cleanup_repeated_batched")?,
            classic_store_repeated_batched: loader
                .pipeline("j2k_store_classic_repeated_batched")?,
            classic_store_shared_repeated_batched: loader
                .pipeline("j2k_store_classic_shared_repeated_batched")?,
            idwt_interleave: loader.pipeline("j2k_idwt_interleave")?,
            idwt_reversible53_horizontal: loader
                .pipeline("j2k_idwt_reversible53_horizontal_pass")?,
            idwt_reversible53_interleave_horizontal_fused: loader
                .pipeline("j2k_idwt_reversible53_interleave_horizontal_fused")?,
            idwt_reversible53_vertical: loader.pipeline("j2k_idwt_reversible53_vertical_pass")?,
            idwt_reversible53_vertical_fused: loader
                .pipeline("j2k_idwt_reversible53_vertical_fused")?,
            idwt_reversible53_fused_2d: loader.pipeline("j2k_idwt_reversible53_fused_2d")?,
            idwt_irreversible97_fused_2d: loader.pipeline("j2k_idwt_irreversible97_fused_2d")?,
            idwt53_stacked_mct_rgb8: loader.pipeline("j2k_idwt53_stacked_mct_rgb8")?,
            idwt53_stacked_mct_rgb8_i16: loader.pipeline("j2k_idwt53_stacked_mct_rgb8_i16")?,
            idwt53_mct_rgb8: [
                loader.pipeline("j2k_idwt_reversible53_fused_2d_mct_rgb8")?,
                loader.pipeline("j2k_idwt_reversible53_fused_2d_mct_rgb8_sparse")?,
            ],
            idwt97_mct_rgb8: [
                loader.pipeline("j2k_idwt_irreversible97_fused_2d_mct_rgb8")?,
                loader.pipeline("j2k_idwt_irreversible97_fused_2d_mct_rgb8_sparse")?,
            ],
            idwt_reversible53_fused_2d_batched: loader
                .pipeline("j2k_idwt_reversible53_fused_2d_batched")?,
            idwt53_gray_store: [
                loader.pipeline("j2k_idwt_reversible53_fused_2d_store_u8")?,
                loader.pipeline("j2k_idwt_reversible53_fused_2d_store_u16")?,
                loader.pipeline("j2k_idwt_reversible53_fused_2d_store_i16")?,
                loader.pipeline("j2k_idwt_reversible53_fused_2d_store_i8_widened_u16")?,
            ],
            idwt97_gray_store: [
                loader.pipeline("j2k_idwt_irreversible97_fused_2d_store_u8")?,
                loader.pipeline("j2k_idwt_irreversible97_fused_2d_store_u16")?,
                loader.pipeline("j2k_idwt_irreversible97_fused_2d_store_i16")?,
                loader.pipeline("j2k_idwt_irreversible97_fused_2d_store_i8_widened_u16")?,
            ],
            idwt53_stacked_gray_store: [
                loader.pipeline("j2k_idwt_reversible53_fused_2d_batched_gray_store_u8")?,
                loader.pipeline("j2k_idwt_reversible53_fused_2d_batched_gray_store_u16")?,
                loader.pipeline("j2k_idwt_reversible53_fused_2d_batched_gray_store_i16")?,
            ],
            idwt97_stacked_gray_store: [
                loader.pipeline("j2k_idwt_irreversible97_fused_2d_batched_gray_store_u8")?,
                loader.pipeline("j2k_idwt_irreversible97_fused_2d_batched_gray_store_u16")?,
                loader.pipeline("j2k_idwt_irreversible97_fused_2d_batched_gray_store_i16")?,
            ],
            idwt_irreversible97_fused_2d_batched: loader
                .pipeline("j2k_idwt_irreversible97_fused_2d_batched")?,
            idwt_interleave_batched: loader.pipeline("j2k_idwt_interleave_batched")?,
            idwt_irreversible97_interleave_horizontal_scale: loader
                .pipeline("j2k_idwt_irreversible97_interleave_horizontal_scale")?,
            idwt_irreversible97_interleave_horizontal_scale_batched: loader
                .pipeline("j2k_idwt_irreversible97_interleave_horizontal_scale_batched")?,
            idwt_irreversible97_interleave_horizontal_fused: loader
                .pipeline("j2k_idwt_irreversible97_interleave_horizontal_fused")?,
            idwt_irreversible97_interleave_horizontal_fused_batched: loader
                .pipeline("j2k_idwt_irreversible97_interleave_horizontal_fused_batched")?,
            idwt_reversible53_horizontal_batched: loader
                .pipeline("j2k_idwt_reversible53_horizontal_pass_batched")?,
            idwt_reversible53_interleave_horizontal_fused_batched: loader
                .pipeline("j2k_idwt_reversible53_interleave_horizontal_fused_batched")?,
            idwt_reversible53_vertical_batched: loader
                .pipeline("j2k_idwt_reversible53_vertical_pass_batched")?,
            idwt_reversible53_vertical_fused_batched: loader
                .pipeline("j2k_idwt_reversible53_vertical_fused_batched")?,
            #[cfg(test)]
            idwt_irreversible97_horizontal_scale: loader
                .pipeline("j2k_idwt_irreversible97_horizontal_scale")?,
            idwt_irreversible97_horizontal_lift_fused: loader
                .pipeline("j2k_idwt_irreversible97_horizontal_lift_fused")?,
            idwt_irreversible97_vertical_fused: loader
                .pipeline("j2k_idwt_irreversible97_vertical_fused")?,
            inverse_mct: loader.pipeline("j2k_inverse_mct")?,
            store_component: loader.pipeline("j2k_store_component")?,
            store_component_repeated: loader.pipeline("j2k_store_component_repeated")?,
            store_component_repeated_gray_u8: loader
                .pipeline("j2k_store_component_repeated_gray_u8")?,
            store_component_repeated_gray_u16: loader
                .pipeline("j2k_store_component_repeated_gray_u16")?,
            store_component_repeated_gray_i16: loader
                .pipeline("j2k_store_component_repeated_gray_i16")?,
            store_component_repeated_gray_u8_contiguous: loader
                .pipeline("j2k_store_component_repeated_gray_u8_contiguous")?,
            store_component_repeated_gray_u16_contiguous: loader
                .pipeline("j2k_store_component_repeated_gray_u16_contiguous")?,
            store_component_gray_u8: loader.pipeline("j2k_store_component_gray_u8")?,
            store_component_gray_u16: loader.pipeline("j2k_store_component_gray_u16")?,
            store_component_gray_i16: loader.pipeline("j2k_store_component_gray_i16")?,
            store_component_gray_i8_widened_u16: loader
                .pipeline("j2k_store_component_gray_i8_widened_u16")?,
            store_native_rgb_batch_u8: loader.pipeline("j2k_store_native_rgb_batch_u8")?,
            store_native_rgb_batch_u16: loader.pipeline("j2k_store_native_rgb_batch_u16")?,
            store_native_rgb_batch_i16: loader.pipeline("j2k_store_native_rgb_batch_i16")?,
            store_native_rgba_batch_u8: loader.pipeline("j2k_store_native_rgba_batch_u8")?,
            store_native_rgba_batch_u16: loader.pipeline("j2k_store_native_rgba_batch_u16")?,
            store_native_rgba_batch_i16: loader.pipeline("j2k_store_native_rgba_batch_i16")?,
            ht_cleanup: loader.pipeline("j2k_decode_ht_cleanup")?,
            ht_cleanup_cleanup_only: loader.pipeline("j2k_decode_ht_cleanup_cleanup_only")?,
            ht_cleanup_batched: loader.pipeline("j2k_decode_ht_cleanup_batched")?,
            ht_cleanup_batched_cleanup_only: loader
                .pipeline("j2k_decode_ht_cleanup_batched_cleanup_only")?,
            ht_cleanup_batched_sigprop: loader.pipeline("j2k_decode_ht_cleanup_batched_sigprop")?,
            ht_cleanup_batched_magref: loader.pipeline("j2k_decode_ht_cleanup_batched_magref")?,
            ht_cleanup_repeated_batched_cleanup_only: loader
                .pipeline("j2k_decode_ht_cleanup_repeated_batched_cleanup_only")?,
            ht_cleanup_repeated_batched_sigprop: loader
                .pipeline("j2k_decode_ht_cleanup_repeated_batched_sigprop")?,
            ht_cleanup_repeated_batched_magref: loader
                .pipeline("j2k_decode_ht_cleanup_repeated_batched_magref")?,
            ht_cleanup_vlc_batched: loader.pipeline("j2k_decode_ht_cleanup_vlc_batched")?,
            ht_cleanup_vlc_batched_i16: loader.pipeline("j2k_decode_ht_cleanup_vlc_batched_i16")?,
            ht_cleanup_vlc_repeated_batched: loader
                .pipeline("j2k_decode_ht_cleanup_vlc_repeated_batched")?,
            ht_cleanup_magsgn_batched: loader.pipeline("j2k_decode_ht_cleanup_magsgn_batched")?,
            ht_cleanup_magsgn_batched_i16: loader
                .pipeline("j2k_decode_ht_cleanup_magsgn_batched_i16")?,
            ht_cleanup_magsgn_repeated_batched: loader
                .pipeline("j2k_decode_ht_cleanup_magsgn_repeated_batched")?,
            ht_vlc_table0: checked_shared_buffer_with_slice(device, ht_vlc_table0())?,
            ht_vlc_table1: checked_shared_buffer_with_slice(device, ht_vlc_table1())?,
            ht_uvlc_table0: checked_shared_buffer_with_slice(device, ht_uvlc_table0())?,
            ht_uvlc_table1: checked_shared_buffer_with_slice(device, ht_uvlc_table1())?,
        })
    }
}
