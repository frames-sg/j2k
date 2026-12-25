// SPDX-License-Identifier: MIT OR Apache-2.0

#[cfg(test)]
use crate::metal_types::prelude::*;

use super::super::{
    checked_u32, fast420_batch_timing_enabled, BatchedFastPacket, ComputePipelineState, Error,
    JpegFast420PacketV1, JpegFast422PacketV1, JpegFast444PacketV1, MetalRuntime, PixelFormat,
    PlaneMode,
};
#[cfg(test)]
use super::super::{
    dispatch_1d_pipeline, new_compute_command_encoder, JpegFast420TextureBatchParams,
    FAST420_TEXTURE_BOUNDARY_META_WORDS, FAST420_TEXTURE_BOUNDARY_SAMPLE_BYTES,
    FAST420_TEXTURE_VERTICAL_META_WORDS, FAST420_TEXTURE_VERTICAL_SAMPLE_BYTES,
    FAST422_TEXTURE_BOUNDARY_META_WORDS, FAST422_TEXTURE_BOUNDARY_SAMPLE_BYTES,
};
use super::descriptors::{FastRegionScaledMetal, FastScratchKeys, FastSubsampledMetal};
#[cfg(test)]
use super::descriptors::{FastTextureRepairCtx, FastVerticalRepairSpec};

#[cfg(target_os = "macos")]
impl FastSubsampledMetal for JpegFast420PacketV1 {
    const REGION_SCALED_KEYS: FastScratchKeys = FastScratchKeys {
        y: "fast420_region_scaled_y",
        cb: "fast420_region_scaled_cb",
        cr: "fast420_region_scaled_cr",
        entropy: "fast420_region_scaled_entropy",
        entropy_offsets: "fast420_region_scaled_entropy_offsets",
        entropy_lens: "fast420_region_scaled_entropy_lens",
        entropy_checkpoints: "fast420_region_scaled_entropy_checkpoints",
        status: "fast420_region_scaled_status",
    };
    const REGION_SCALED_TEXTURE_KEYS: FastScratchKeys = FastScratchKeys {
        y: "fast420_region_scaled_texture_y",
        cb: "fast420_region_scaled_texture_cb",
        cr: "fast420_region_scaled_texture_cr",
        entropy: "fast420_region_scaled_texture_entropy",
        entropy_offsets: "fast420_region_scaled_texture_entropy_offsets",
        entropy_lens: "fast420_region_scaled_texture_entropy_lens",
        entropy_checkpoints: "fast420_region_scaled_texture_entropy_checkpoints",
        status: "fast420_region_scaled_texture_status",
    };

    const FULL_BATCH_KEYS: FastScratchKeys = FastScratchKeys {
        y: "fast420_full_y",
        cb: "fast420_full_cb",
        cr: "fast420_full_cr",
        entropy: "fast420_full_entropy",
        entropy_offsets: "fast420_full_entropy_offsets",
        entropy_lens: "fast420_full_entropy_lens",
        entropy_checkpoints: "fast420_full_entropy_checkpoints",
        status: "fast420_full_status",
    };
    const TEXTURE_KEYS: FastScratchKeys = FastScratchKeys {
        y: "fast420_texture_y",
        cb: "fast420_texture_cb",
        cr: "fast420_texture_cr",
        entropy: "fast420_texture_entropy",
        entropy_offsets: "fast420_texture_entropy_offsets",
        entropy_lens: "fast420_texture_entropy_lens",
        entropy_checkpoints: "fast420_texture_entropy_checkpoints",
        status: "fast420_texture_status",
    };
    const FULL_RGB_BATCH_TIMING_TAG: &'static str = "metal_fast420_batch";
    #[cfg(test)]
    const TEXTURE_BOUNDARY_META_WORDS: usize = FAST420_TEXTURE_BOUNDARY_META_WORDS;
    #[cfg(test)]
    const TEXTURE_BOUNDARY_SAMPLE_BYTES: usize = FAST420_TEXTURE_BOUNDARY_SAMPLE_BYTES;
    #[cfg(test)]
    const TEXTURE_BOUNDARY_META_KEY: &'static str = "fast420_texture_boundary_meta";
    #[cfg(test)]
    const TEXTURE_BOUNDARY_SAMPLES_KEY: &'static str = "fast420_texture_boundary_samples";
    #[cfg(test)]
    const TEXTURE_VERTICAL_REPAIR: Option<FastVerticalRepairSpec> = Some(FastVerticalRepairSpec {
        meta_words: FAST420_TEXTURE_VERTICAL_META_WORDS,
        sample_bytes: FAST420_TEXTURE_VERTICAL_SAMPLE_BYTES,
        meta_key: "fast420_texture_vertical_meta",
        samples_key: "fast420_texture_vertical_samples",
    });
    #[cfg(test)]
    const USE_FAST444_TEXTURE_PARAMS: bool = false;

    fn from_batched<'a>(packet: &BatchedFastPacket<'a>) -> Option<&'a Self> {
        match packet {
            BatchedFastPacket::Fast420(packet) => Some(packet),
            _ => None,
        }
    }
    fn to_batched(&self) -> BatchedFastPacket<'_> {
        BatchedFastPacket::Fast420(self)
    }
    fn decode_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.fast420_decode
    }
    fn region_decode_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.fast420_region_decode
    }
    fn scaled_decode_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.fast420_scaled_decode
    }
    fn scaled_region_decode_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.fast420_scaled_region_decode
    }
    fn pack_pipeline_for_format(
        runtime: &MetalRuntime,
        fmt: PixelFormat,
    ) -> Option<&ComputePipelineState> {
        Some(runtime.pipelines.pack_420_for_format(fmt))
    }
    fn pack_windowed_pipeline_for_format(
        runtime: &MetalRuntime,
        fmt: PixelFormat,
    ) -> &ComputePipelineState {
        runtime.pipelines.pack_420_windowed_for_format(fmt)
    }
    fn scaled_region_batch_decode_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.fast420_scaled_region_batch_decode
    }
    fn pack_windowed_rgba_texture_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.pack_420_windowed_rgba_texture
    }
    fn full_rgb_batch_decode_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.fast420_batch_decode
    }
    fn pack_full_rgb_batch_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.pack_420_rgb_batch
    }
    fn pack_rgba_texture_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.pack_420_rgba_texture
    }
    #[cfg(test)]
    fn rgba_texture_batch_decode_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.direct_texture.fast420_decode
    }
    #[cfg(test)]
    fn rgba_texture_boundary_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.direct_texture.fast420_boundary
    }
    fn full_rgb_batch_timing_enabled() -> bool {
        fast420_batch_timing_enabled()
    }
    fn texture_mcu_dispatch_threads(total_mcus: usize) -> Result<Option<u32>, Error> {
        checked_u32(total_mcus, "fast420 texture batch MCU count").map(Some)
    }
    #[cfg(test)]
    fn texture_repair_record_count(
        tile_count: usize,
        total_mcus: usize,
        _total_decode_threads: u32,
    ) -> Result<usize, Error> {
        tile_count
            .checked_mul(total_mcus)
            .ok_or_else(|| Error::MetalKernel {
                message: "JPEG Metal fast420 texture repair record count overflowed".to_string(),
            })
    }
    #[cfg(test)]
    fn horizontal_repair_threads(
        first: &Self,
        _segment_count_u32: u32,
        mcu_threads: Option<u32>,
    ) -> Option<u32> {
        mcu_threads.filter(|_| first.mcus_per_row > 1)
    }
    #[cfg(test)]
    fn encode_extra_texture_repair_passes(
        runtime: &MetalRuntime,
        ctx: &FastTextureRepairCtx<'_>,
    ) -> Result<(), Error> {
        let (vertical_meta_buffer, vertical_samples_buffer) =
            ctx.vertical_buffers.ok_or_else(|| Error::MetalKernel {
                message: "JPEG Metal fast420 texture vertical repair scratch was missing"
                    .to_string(),
            })?;
        let Some(mcu_threads) = ctx.mcu_threads else {
            return Err(Error::MetalKernel {
                message: "JPEG Metal fast420 texture MCU dispatch width was missing".to_string(),
            });
        };
        if ctx.decode_params.mcu_rows > 1 {
            for index in 0..ctx.tile_count {
                let texture =
                    ctx.output
                        .texture_trusted(index)
                        .ok_or_else(|| Error::MetalKernel {
                            message: "JPEG Metal batch texture output slot was missing".to_string(),
                        })?;
                let decode_params = JpegFast420TextureBatchParams {
                    tile_index: checked_u32(index, ctx.tile_index_ctx)?,
                    ..ctx.decode_params
                };
                let boundary_encoder = new_compute_command_encoder(ctx.command_buffer)?;
                boundary_encoder.setComputePipelineState(
                    &runtime.pipelines.direct_texture.fast420_vertical_boundary,
                );
                boundary_encoder.bind_buffer(0, Some(vertical_meta_buffer), 0);
                boundary_encoder.bind_buffer(1, Some(vertical_samples_buffer), 0);
                boundary_encoder.bind_bytes::<JpegFast420TextureBatchParams>(2, &decode_params);
                boundary_encoder.bind_texture(0, Some(texture));
                dispatch_1d_pipeline(
                    &boundary_encoder,
                    &runtime.pipelines.direct_texture.fast420_vertical_boundary,
                    mcu_threads,
                );
                boundary_encoder.endEncoding();
            }
        }
        if ctx.decode_params.mcus_per_row > 1 && ctx.decode_params.mcu_rows > 1 {
            for index in 0..ctx.tile_count {
                let texture =
                    ctx.output
                        .texture_trusted(index)
                        .ok_or_else(|| Error::MetalKernel {
                            message: "JPEG Metal batch texture output slot was missing".to_string(),
                        })?;
                let decode_params = JpegFast420TextureBatchParams {
                    tile_index: checked_u32(index, ctx.tile_index_ctx)?,
                    ..ctx.decode_params
                };
                let corner_encoder = new_compute_command_encoder(ctx.command_buffer)?;
                corner_encoder
                    .setComputePipelineState(&runtime.pipelines.direct_texture.fast420_corner);
                corner_encoder.bind_buffer(0, Some(ctx.boundary_meta_buffer), 0);
                corner_encoder.bind_buffer(1, Some(vertical_meta_buffer), 0);
                corner_encoder.bind_buffer(2, Some(vertical_samples_buffer), 0);
                corner_encoder.bind_bytes::<JpegFast420TextureBatchParams>(3, &decode_params);
                corner_encoder.bind_texture(0, Some(texture));
                dispatch_1d_pipeline(
                    &corner_encoder,
                    &runtime.pipelines.direct_texture.fast420_corner,
                    mcu_threads,
                );
                corner_encoder.endEncoding();
            }
        }
        Ok(())
    }
    #[cfg(test)]
    fn split_coeff_idct_pipelines(
        runtime: &MetalRuntime,
    ) -> Option<(&ComputePipelineState, &ComputePipelineState)> {
        Some((
            &runtime.pipelines.fast420_batch_coeffs_decode,
            &runtime.pipelines.fast420_batch_idct_deposit,
        ))
    }
    #[cfg(test)]
    const SPLIT_TEXTURE_SCRATCH_KEYS: (&'static str, &'static str) = (
        "fast420_texture_coeff_blocks",
        "fast420_texture_dc_only_flags",
    );
}

#[cfg(target_os = "macos")]
impl FastSubsampledMetal for JpegFast422PacketV1 {
    const REGION_SCALED_KEYS: FastScratchKeys = FastScratchKeys {
        y: "fast422_region_scaled_y",
        cb: "fast422_region_scaled_cb",
        cr: "fast422_region_scaled_cr",
        entropy: "fast422_region_scaled_entropy",
        entropy_offsets: "fast422_region_scaled_entropy_offsets",
        entropy_lens: "fast422_region_scaled_entropy_lens",
        entropy_checkpoints: "fast422_region_scaled_entropy_checkpoints",
        status: "fast422_region_scaled_status",
    };
    const REGION_SCALED_TEXTURE_KEYS: FastScratchKeys = FastScratchKeys {
        y: "fast422_region_scaled_texture_y",
        cb: "fast422_region_scaled_texture_cb",
        cr: "fast422_region_scaled_texture_cr",
        entropy: "fast422_region_scaled_texture_entropy",
        entropy_offsets: "fast422_region_scaled_texture_entropy_offsets",
        entropy_lens: "fast422_region_scaled_texture_entropy_lens",
        entropy_checkpoints: "fast422_region_scaled_texture_entropy_checkpoints",
        status: "fast422_region_scaled_texture_status",
    };

    const FULL_BATCH_KEYS: FastScratchKeys = FastScratchKeys {
        y: "fast422_full_y",
        cb: "fast422_full_cb",
        cr: "fast422_full_cr",
        entropy: "fast422_full_entropy",
        entropy_offsets: "fast422_full_entropy_offsets",
        entropy_lens: "fast422_full_entropy_lens",
        entropy_checkpoints: "fast422_full_entropy_checkpoints",
        status: "fast422_full_status",
    };
    const TEXTURE_KEYS: FastScratchKeys = FastScratchKeys {
        y: "fast422_texture_y",
        cb: "fast422_texture_cb",
        cr: "fast422_texture_cr",
        entropy: "fast422_texture_entropy",
        entropy_offsets: "fast422_texture_entropy_offsets",
        entropy_lens: "fast422_texture_entropy_lens",
        entropy_checkpoints: "fast422_texture_entropy_checkpoints",
        status: "fast422_texture_status",
    };
    const FULL_RGB_BATCH_TIMING_TAG: &'static str = "metal_fast422_batch";
    #[cfg(test)]
    const TEXTURE_BOUNDARY_META_WORDS: usize = FAST422_TEXTURE_BOUNDARY_META_WORDS;
    #[cfg(test)]
    const TEXTURE_BOUNDARY_SAMPLE_BYTES: usize = FAST422_TEXTURE_BOUNDARY_SAMPLE_BYTES;
    #[cfg(test)]
    const TEXTURE_BOUNDARY_META_KEY: &'static str = "fast422_texture_boundary_meta";
    #[cfg(test)]
    const TEXTURE_BOUNDARY_SAMPLES_KEY: &'static str = "fast422_texture_boundary_samples";
    #[cfg(test)]
    const TEXTURE_VERTICAL_REPAIR: Option<FastVerticalRepairSpec> = None;
    #[cfg(test)]
    const USE_FAST444_TEXTURE_PARAMS: bool = false;

    fn from_batched<'a>(packet: &BatchedFastPacket<'a>) -> Option<&'a Self> {
        match packet {
            BatchedFastPacket::Fast422(packet) => Some(packet),
            _ => None,
        }
    }
    fn to_batched(&self) -> BatchedFastPacket<'_> {
        BatchedFastPacket::Fast422(self)
    }
    fn decode_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.fast422_decode
    }
    fn region_decode_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.fast422_region_decode
    }
    fn scaled_decode_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.fast422_scaled_decode
    }
    fn scaled_region_decode_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.fast422_scaled_region_decode
    }
    fn pack_pipeline_for_format(
        runtime: &MetalRuntime,
        fmt: PixelFormat,
    ) -> Option<&ComputePipelineState> {
        runtime.pipelines.pack_422_for_format(fmt)
    }
    fn pack_windowed_pipeline_for_format(
        runtime: &MetalRuntime,
        fmt: PixelFormat,
    ) -> &ComputePipelineState {
        runtime.pipelines.pack_422_windowed_for_format(fmt)
    }
    fn scaled_region_batch_decode_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.fast422_scaled_region_batch_decode
    }
    fn pack_windowed_rgba_texture_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.pack_422_windowed_rgba_texture
    }
    fn full_rgb_batch_decode_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.fast422_batch_decode
    }
    fn pack_full_rgb_batch_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.pack_422_rgb_batch
    }
    fn pack_rgba_texture_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.pack_422_rgba_texture
    }
    #[cfg(test)]
    fn rgba_texture_batch_decode_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.direct_texture.fast422_decode
    }
    #[cfg(test)]
    fn rgba_texture_boundary_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.direct_texture.fast422_boundary
    }
    fn full_rgb_batch_timing_enabled() -> bool {
        false
    }
    fn texture_mcu_dispatch_threads(_total_mcus: usize) -> Result<Option<u32>, Error> {
        Ok(None)
    }
    #[cfg(test)]
    fn texture_repair_record_count(
        _tile_count: usize,
        _total_mcus: usize,
        total_decode_threads: u32,
    ) -> Result<usize, Error> {
        Ok(total_decode_threads as usize)
    }
    #[cfg(test)]
    fn horizontal_repair_threads(
        _first: &Self,
        segment_count_u32: u32,
        _mcu_threads: Option<u32>,
    ) -> Option<u32> {
        (segment_count_u32 > 1).then_some(segment_count_u32)
    }
    #[cfg(test)]
    fn encode_extra_texture_repair_passes(
        _runtime: &MetalRuntime,
        _ctx: &FastTextureRepairCtx<'_>,
    ) -> Result<(), Error> {
        Ok(())
    }
    #[cfg(test)]
    fn split_coeff_idct_pipelines(
        _runtime: &MetalRuntime,
    ) -> Option<(&ComputePipelineState, &ComputePipelineState)> {
        None
    }
    #[cfg(test)]
    const SPLIT_TEXTURE_SCRATCH_KEYS: (&'static str, &'static str) = (
        "fast422_texture_coeff_blocks",
        "fast422_texture_dc_only_flags",
    );
}

#[cfg(target_os = "macos")]
impl FastSubsampledMetal for JpegFast444PacketV1 {
    const REGION_SCALED_KEYS: FastScratchKeys = FastScratchKeys {
        y: "fast444_region_scaled_y",
        cb: "fast444_region_scaled_cb",
        cr: "fast444_region_scaled_cr",
        entropy: "fast444_region_scaled_entropy",
        entropy_offsets: "fast444_region_scaled_entropy_offsets",
        entropy_lens: "fast444_region_scaled_entropy_lens",
        entropy_checkpoints: "fast444_region_scaled_entropy_checkpoints",
        status: "fast444_region_scaled_status",
    };
    const REGION_SCALED_TEXTURE_KEYS: FastScratchKeys = FastScratchKeys {
        y: "fast444_region_scaled_texture_y",
        cb: "fast444_region_scaled_texture_cb",
        cr: "fast444_region_scaled_texture_cr",
        entropy: "fast444_region_scaled_texture_entropy",
        entropy_offsets: "fast444_region_scaled_texture_entropy_offsets",
        entropy_lens: "fast444_region_scaled_texture_entropy_lens",
        entropy_checkpoints: "fast444_region_scaled_texture_entropy_checkpoints",
        status: "fast444_region_scaled_texture_status",
    };

    const FULL_BATCH_KEYS: FastScratchKeys = FastScratchKeys {
        y: "fast444_full_y",
        cb: "fast444_full_cb",
        cr: "fast444_full_cr",
        entropy: "fast444_full_entropy",
        entropy_offsets: "fast444_full_entropy_offsets",
        entropy_lens: "fast444_full_entropy_lens",
        entropy_checkpoints: "fast444_full_entropy_checkpoints",
        status: "fast444_full_status",
    };
    const TEXTURE_KEYS: FastScratchKeys = FastScratchKeys {
        y: "fast444_texture_y",
        cb: "fast444_texture_cb",
        cr: "fast444_texture_cr",
        entropy: "fast444_texture_entropy",
        entropy_offsets: "fast444_texture_entropy_offsets",
        entropy_lens: "fast444_texture_entropy_lens",
        entropy_checkpoints: "fast444_texture_entropy_checkpoints",
        status: "fast444_texture_status",
    };
    const FULL_RGB_BATCH_TIMING_TAG: &'static str = "metal_fast444_batch";
    #[cfg(test)]
    const TEXTURE_BOUNDARY_META_WORDS: usize = 0;
    #[cfg(test)]
    const TEXTURE_BOUNDARY_SAMPLE_BYTES: usize = 0;
    #[cfg(test)]
    const TEXTURE_BOUNDARY_META_KEY: &'static str = "fast444_texture_boundary_meta";
    #[cfg(test)]
    const TEXTURE_BOUNDARY_SAMPLES_KEY: &'static str = "fast444_texture_boundary_samples";
    #[cfg(test)]
    const TEXTURE_VERTICAL_REPAIR: Option<FastVerticalRepairSpec> = None;
    #[cfg(test)]
    const USE_FAST444_TEXTURE_PARAMS: bool = true;

    fn from_batched<'a>(packet: &BatchedFastPacket<'a>) -> Option<&'a Self> {
        match packet {
            BatchedFastPacket::Fast444(packet, _) => Some(packet),
            _ => None,
        }
    }
    fn to_batched(&self) -> BatchedFastPacket<'_> {
        BatchedFastPacket::Fast444(self, PlaneMode::YCbCr)
    }
    fn texture_plane_mode_from_batched(packet: &BatchedFastPacket<'_>) -> Option<PlaneMode> {
        match packet {
            BatchedFastPacket::Fast444(_, mode) => Some(*mode),
            _ => None,
        }
    }
    fn decode_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.fast444_decode
    }
    fn region_decode_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.fast444_region_decode
    }
    fn scaled_decode_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.fast444_scaled_decode
    }
    fn scaled_region_decode_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.fast444_scaled_region_decode
    }
    fn pack_pipeline_for_format(
        runtime: &MetalRuntime,
        fmt: PixelFormat,
    ) -> Option<&ComputePipelineState> {
        match fmt {
            PixelFormat::Rgb8 => Some(&runtime.pipelines.pack_444_rgb_batch),
            PixelFormat::Rgba8 => Some(&runtime.pipelines.pack_444_rgba_texture),
            _ => None,
        }
    }
    fn pack_windowed_pipeline_for_format(
        runtime: &MetalRuntime,
        fmt: PixelFormat,
    ) -> &ComputePipelineState {
        match fmt {
            PixelFormat::Rgba8 => &runtime.pipelines.pack_444_rgba_texture,
            _ => &runtime.pipelines.pack_444_rgb_batch,
        }
    }
    fn scaled_region_batch_decode_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.fast444_scaled_region_batch_decode
    }
    fn pack_windowed_rgba_texture_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.pack_444_rgba_texture
    }
    fn full_rgb_batch_decode_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.fast444_batch_decode
    }
    fn pack_full_rgb_batch_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.pack_444_rgb_batch
    }
    fn pack_rgba_texture_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.pack_444_rgba_texture
    }
    #[cfg(test)]
    fn rgba_texture_batch_decode_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.direct_texture.fast444_decode
    }
    #[cfg(test)]
    fn rgba_texture_boundary_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.direct_texture.fast444_decode
    }
    fn full_rgb_batch_timing_enabled() -> bool {
        false
    }
    fn texture_mcu_dispatch_threads(_total_mcus: usize) -> Result<Option<u32>, Error> {
        Ok(None)
    }
    #[cfg(test)]
    fn texture_repair_record_count(
        _tile_count: usize,
        _total_mcus: usize,
        _total_decode_threads: u32,
    ) -> Result<usize, Error> {
        Ok(0)
    }
    #[cfg(test)]
    fn horizontal_repair_threads(
        _first: &Self,
        _segment_count_u32: u32,
        _mcu_threads: Option<u32>,
    ) -> Option<u32> {
        None
    }
    #[cfg(test)]
    fn encode_extra_texture_repair_passes(
        _runtime: &MetalRuntime,
        _ctx: &FastTextureRepairCtx<'_>,
    ) -> Result<(), Error> {
        Ok(())
    }
    #[cfg(test)]
    fn split_coeff_idct_pipelines(
        _runtime: &MetalRuntime,
    ) -> Option<(&ComputePipelineState, &ComputePipelineState)> {
        None
    }
    #[cfg(test)]
    const SPLIT_TEXTURE_SCRATCH_KEYS: (&'static str, &'static str) = (
        "fast444_texture_coeff_blocks",
        "fast444_texture_dc_only_flags",
    );
}

#[cfg(target_os = "macos")]
impl FastRegionScaledMetal for JpegFast420PacketV1 {
    const REGION_SCALED_KEYS: FastScratchKeys = <Self as FastSubsampledMetal>::REGION_SCALED_KEYS;

    fn from_region_scaled_batched<'a>(
        packet: &BatchedFastPacket<'a>,
    ) -> Option<(&'a Self, PlaneMode)> {
        match packet {
            BatchedFastPacket::Fast420(packet) => Some((packet, PlaneMode::YCbCr)),
            _ => None,
        }
    }
    fn to_region_scaled_batched(&self, _mode: PlaneMode) -> BatchedFastPacket<'_> {
        BatchedFastPacket::Fast420(self)
    }
    fn scaled_region_batch_decode_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.fast420_scaled_region_batch_decode
    }
    fn pack_windowed_rgb_batch_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.pack_420_windowed_rgb_batch
    }
}

#[cfg(target_os = "macos")]
impl FastRegionScaledMetal for JpegFast422PacketV1 {
    const REGION_SCALED_KEYS: FastScratchKeys = <Self as FastSubsampledMetal>::REGION_SCALED_KEYS;

    fn from_region_scaled_batched<'a>(
        packet: &BatchedFastPacket<'a>,
    ) -> Option<(&'a Self, PlaneMode)> {
        match packet {
            BatchedFastPacket::Fast422(packet) => Some((packet, PlaneMode::YCbCr)),
            _ => None,
        }
    }
    fn to_region_scaled_batched(&self, _mode: PlaneMode) -> BatchedFastPacket<'_> {
        BatchedFastPacket::Fast422(self)
    }
    fn scaled_region_batch_decode_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.fast422_scaled_region_batch_decode
    }
    fn pack_windowed_rgb_batch_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.pack_422_windowed_rgb_batch
    }
}

#[cfg(target_os = "macos")]
impl FastRegionScaledMetal for JpegFast444PacketV1 {
    const REGION_SCALED_KEYS: FastScratchKeys = <Self as FastSubsampledMetal>::REGION_SCALED_KEYS;

    fn from_region_scaled_batched<'a>(
        packet: &BatchedFastPacket<'a>,
    ) -> Option<(&'a Self, PlaneMode)> {
        match packet {
            BatchedFastPacket::Fast444(packet, mode) => Some((packet, *mode)),
            _ => None,
        }
    }
    fn to_region_scaled_batched(&self, mode: PlaneMode) -> BatchedFastPacket<'_> {
        BatchedFastPacket::Fast444(self, mode)
    }
    fn scaled_region_batch_decode_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.fast444_scaled_region_batch_decode
    }
    fn pack_windowed_rgb_batch_pipeline(runtime: &MetalRuntime) -> &ComputePipelineState {
        &runtime.pipelines.pack_444_rgb_batch
    }
}
