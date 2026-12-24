// SPDX-License-Identifier: MIT OR Apache-2.0

use super::entropy_decode::EntropyDispatch;
use super::fast_packets::region_restarts;
use super::{
    fast444_params, fast444_region_params, fast444_scaled_params, fast444_scaled_region_params,
    Error, JpegFast444PacketV1, JpegFast444Params, JpegFast444ScaledParams, MetalRuntime,
};
use crate::metal_types::ComputePipelineState;
use j2k_core::Downscale;
use j2k_jpeg::Rect;

pub(super) struct Fast444Plan<'a, P> {
    params: P,
    pipeline: &'a ComputePipelineState,
    restart_offsets: &'a [u32],
    plane_len: usize,
    pub(super) output_dims: (u32, u32),
}

impl<P> Fast444Plan<'_, P> {
    pub(super) fn dispatch(&self, shared_luma: bool) -> EntropyDispatch<'_, P> {
        EntropyDispatch {
            pipeline: self.pipeline,
            params: &self.params,
            restart_offsets: self.restart_offsets,
            luma_len: self.plane_len,
            chroma_len: self.plane_len,
            shared_luma,
        }
    }
}

impl<'a> Fast444Plan<'a, JpegFast444Params> {
    pub(super) fn full(
        runtime: &'a MetalRuntime,
        packet: &'a JpegFast444PacketV1,
    ) -> Result<Self, Error> {
        let params = fast444_params(packet)?;
        Ok(Self {
            plane_len: params.width as usize * params.height as usize,
            params,
            pipeline: &runtime.pipelines.fast444_decode,
            restart_offsets: &packet.restart_offsets,
            output_dims: packet.dimensions,
        })
    }

    pub(super) fn region(
        runtime: &'a MetalRuntime,
        packet: &'a JpegFast444PacketV1,
        roi: Rect,
    ) -> Result<Self, Error> {
        let mut params = fast444_region_params(packet, roi)?;
        let restarts = region_restarts(packet, roi, (8, 8))?;
        params.restart_start_mcu = restarts.start_mcu;
        params.restart_offset_count = restarts.count;
        params.entropy_len = restarts.entropy_len;
        Ok(Self {
            plane_len: params.width as usize * params.height as usize,
            params,
            pipeline: &runtime.pipelines.fast444_region_decode,
            restart_offsets: restarts.offsets,
            output_dims: (roi.w, roi.h),
        })
    }
}

impl<'a> Fast444Plan<'a, JpegFast444ScaledParams> {
    pub(super) fn scaled(
        runtime: &'a MetalRuntime,
        packet: &'a JpegFast444PacketV1,
        scale: Downscale,
    ) -> Option<Self> {
        let params = fast444_scaled_params(packet, scale)?;
        Some(Self {
            plane_len: params.scaled_width as usize * params.scaled_height as usize,
            output_dims: (params.scaled_width, params.scaled_height),
            params,
            pipeline: &runtime.pipelines.fast444_scaled_decode,
            restart_offsets: &packet.restart_offsets,
        })
    }

    pub(super) fn scaled_region(
        runtime: &'a MetalRuntime,
        packet: &'a JpegFast444PacketV1,
        scale: Downscale,
        roi: Rect,
    ) -> Result<Option<Self>, Error> {
        let Some(mut params) = fast444_scaled_region_params(packet, scale, roi) else {
            return Ok(None);
        };
        let restarts = region_restarts(
            packet,
            roi,
            (8u32 >> params.scale_shift, 8u32 >> params.scale_shift),
        )?;
        params.restart_start_mcu = restarts.start_mcu;
        params.restart_offset_count = restarts.count;
        params.entropy_len = restarts.entropy_len;
        Ok(Some(Self {
            plane_len: params.scaled_width as usize * params.scaled_height as usize,
            params,
            pipeline: &runtime.pipelines.fast444_scaled_region_decode,
            restart_offsets: restarts.offsets,
            output_dims: (roi.w, roi.h),
        }))
    }
}
