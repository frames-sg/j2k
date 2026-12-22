// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    batch, batched_fast_packets, commit_and_wait_jpeg, encode_fast444_batch_item,
    encode_fast444_region_batch_item, encode_fast444_scaled_batch_item,
    encode_fast444_scaled_region_batch_item, encode_fast_subsampled_op_batch_item,
    fast_batch_decode_mode, fast_decode_status_error, first_decode_error_status,
    new_command_buffer, try_decode_fast420_region_scaled_rgb_batch_to_surfaces_with_output,
    try_decode_fast420_region_scaled_rgba_batch_to_textures,
    try_decode_fast422_region_scaled_rgb_batch_to_surfaces_with_output,
    try_decode_fast422_region_scaled_rgba_batch_to_textures,
    try_decode_fast444_full_rgb_batch_to_surfaces_with_output,
    try_decode_fast444_full_rgba_batch_to_textures,
    try_decode_fast444_region_scaled_rgba_batch_to_textures,
    try_decode_fast_subsampled_full_rgb_batch_to_surfaces,
    try_decode_fast_subsampled_full_rgba_batch_to_textures,
    try_decode_fast_subsampled_region_scaled_rgb_batch_to_surfaces_with_output,
    try_decode_repeated_region_scaled_batch_to_surfaces, with_runtime, with_runtime_for_session,
    BatchDeviceBufferCache, BatchedFastPacket, Error, Fast444ScaledRegionBatchItemRequest,
    FastSubsampledMetal, FastSubsampledOpBatchItemRequest, JpegFast420PacketV1,
    JpegFast422PacketV1, JpegFast444PacketV1, MetalRuntime, Surface, REGION_SCALED_BATCH_CHUNK,
};

#[cfg(target_os = "macos")]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the default-session entry point is exercised only by crate tests"
    )
)]
pub(crate) fn decode_full_batch_to_surfaces(
    requests: &[batch::QueuedRequest],
) -> Result<Option<Vec<Result<Surface, Error>>>, Error> {
    let Some(packets) = batched_fast_packets(requests)? else {
        return Ok(None);
    };

    with_runtime(|runtime| decode_full_batch_to_surfaces_with_runtime(runtime, requests, &packets))
}

#[cfg(target_os = "macos")]
pub(crate) fn decode_full_batch_to_surfaces_with_session(
    requests: &[batch::QueuedRequest],
    session: &crate::MetalBackendSession,
) -> Result<Option<Vec<Result<Surface, Error>>>, Error> {
    let Some(packets) = batched_fast_packets(requests)? else {
        return Ok(None);
    };

    with_runtime_for_session(session, |runtime| {
        decode_full_batch_to_surfaces_with_runtime(runtime, requests, &packets)
    })
}

#[cfg(target_os = "macos")]
pub(crate) fn decode_full_batch_to_surfaces_with_session_state(
    requests: &[batch::QueuedRequest],
    session: &mut crate::session::SessionState,
) -> Result<Option<Vec<Result<Surface, Error>>>, Error> {
    let Some(packets) = batched_fast_packets(requests)? else {
        return Ok(None);
    };

    let backend_session = session.backend_session()?;
    with_runtime_for_session(backend_session, |runtime| {
        decode_full_batch_to_surfaces_with_runtime(runtime, requests, &packets)
    })
}

fn decode_into_locked_output<'a, T>(
    requests: &[batch::QueuedRequest],
    session: &crate::MetalBackendSession,
    lock: impl FnOnce() -> Result<std::sync::MutexGuard<'a, ()>, Error>,
    fast: impl FnOnce(
        &MetalRuntime,
        &[BatchedFastPacket<'_>],
    ) -> Result<Option<Vec<Result<T, Error>>>, Error>,
    hybrid: impl FnOnce(&MetalRuntime) -> Result<Vec<Result<T, Error>>, Error>,
) -> Result<Vec<Result<T, Error>>, Error> {
    let packets = batched_fast_packets(requests)?;
    let _access = lock()?;
    with_runtime_for_session(session, |runtime| {
        if let Some(packets) = packets {
            if let Some(results) = fast(runtime, &packets)? {
                return Ok(results);
            }
        }
        hybrid(runtime)
    })
}

type FastBatchResult<T> = Result<Option<Vec<Result<T, Error>>>, Error>;

type RgbKernel = fn(
    &MetalRuntime,
    &[batch::QueuedRequest],
    &[BatchedFastPacket<'_>],
    Option<&crate::MetalBatchOutputBuffer>,
) -> FastBatchResult<Surface>;
type TextureKernel = fn(
    &MetalRuntime,
    &[batch::QueuedRequest],
    &[BatchedFastPacket<'_>],
    &crate::MetalBatchTextureOutput,
) -> FastBatchResult<crate::MetalTextureTile>;

struct BatchKernels<K> {
    full_420: K,
    full_422: K,
    full_444: K,
    region_scaled_420: K,
    region_scaled_422: K,
    region_scaled_444: K,
}

impl<K: Copy> BatchKernels<K> {
    fn full(&self) -> [K; 3] {
        [self.full_420, self.full_422, self.full_444]
    }

    fn region_scaled(&self) -> [K; 3] {
        [
            self.region_scaled_444,
            self.region_scaled_420,
            self.region_scaled_422,
        ]
    }
}

fn try_batch_kernels<K, T>(
    order: [K; 3],
    mut dispatch: impl FnMut(K) -> FastBatchResult<T>,
) -> FastBatchResult<T> {
    for kernel in order {
        if let Some(results) = dispatch(kernel)? {
            return Ok(Some(results));
        }
    }
    Ok(None)
}

const RGB_KERNELS: BatchKernels<RgbKernel> = BatchKernels {
    full_420: try_decode_fast_subsampled_full_rgb_batch_to_surfaces::<JpegFast420PacketV1>,
    full_422: try_decode_fast_subsampled_full_rgb_batch_to_surfaces::<JpegFast422PacketV1>,
    full_444: try_decode_fast444_full_rgb_batch_to_surfaces_with_output,
    region_scaled_420: try_decode_fast420_region_scaled_rgb_batch_to_surfaces_with_output,
    region_scaled_422: try_decode_fast422_region_scaled_rgb_batch_to_surfaces_with_output,
    region_scaled_444: try_decode_fast_subsampled_region_scaled_rgb_batch_to_surfaces_with_output::<
        JpegFast444PacketV1,
    >,
};

fn try_full_texture_batch<P: FastSubsampledMetal>(
    runtime: &MetalRuntime,
    requests: &[batch::QueuedRequest],
    packets: &[BatchedFastPacket<'_>],
    output: &crate::MetalBatchTextureOutput,
) -> FastBatchResult<crate::MetalTextureTile> {
    try_decode_fast_subsampled_full_rgba_batch_to_textures::<P>(
        runtime,
        requests,
        packets,
        output,
        fast_batch_decode_mode(),
    )
}

const TEXTURE_KERNELS: BatchKernels<TextureKernel> = BatchKernels {
    full_420: try_full_texture_batch::<JpegFast420PacketV1>,
    full_422: try_full_texture_batch::<JpegFast422PacketV1>,
    full_444: try_decode_fast444_full_rgba_batch_to_textures,
    region_scaled_420: try_decode_fast420_region_scaled_rgba_batch_to_textures,
    region_scaled_422: try_decode_fast422_region_scaled_rgba_batch_to_textures,
    region_scaled_444: try_decode_fast444_region_scaled_rgba_batch_to_textures,
};

pub(crate) fn decode_full_rgb8_batch_into_output_with_session(
    requests: &[batch::QueuedRequest],
    output: &crate::MetalBatchOutputBuffer,
    session: &crate::MetalBackendSession,
) -> Result<Vec<Result<Surface, Error>>, Error> {
    decode_into_buffer(requests, output, session, RGB_KERNELS.full())
}

pub(crate) fn decode_region_scaled_rgb8_batch_into_output_with_session(
    requests: &[batch::QueuedRequest],
    output: &crate::MetalBatchOutputBuffer,
    session: &crate::MetalBackendSession,
) -> Result<Vec<Result<Surface, Error>>, Error> {
    decode_into_buffer(requests, output, session, RGB_KERNELS.region_scaled())
}

fn decode_into_buffer(
    requests: &[batch::QueuedRequest],
    output: &crate::MetalBatchOutputBuffer,
    session: &crate::MetalBackendSession,
    order: [RgbKernel; 3],
) -> Result<Vec<Result<Surface, Error>>, Error> {
    decode_into_locked_output(
        requests,
        session,
        || output.lock_for_safe_access(),
        |runtime, packets| {
            try_batch_kernels(order, |kernel| {
                kernel(runtime, requests, packets, Some(output))
            })
        },
        |runtime| super::hybrid::decode_hybrid_rgb8_batch_into_output(runtime, requests, output),
    )
}

pub(crate) fn decode_full_rgb8_batch_into_textures_with_session(
    requests: &[batch::QueuedRequest],
    output: &crate::MetalBatchTextureOutput,
    session: &crate::MetalBackendSession,
) -> Result<Vec<Result<crate::MetalTextureTile, Error>>, Error> {
    decode_into_textures(requests, output, session, TEXTURE_KERNELS.full())
}

pub(crate) fn decode_region_scaled_rgb8_batch_into_textures_with_session(
    requests: &[batch::QueuedRequest],
    output: &crate::MetalBatchTextureOutput,
    session: &crate::MetalBackendSession,
) -> Result<Vec<Result<crate::MetalTextureTile, Error>>, Error> {
    decode_into_textures(requests, output, session, TEXTURE_KERNELS.region_scaled())
}

fn decode_into_textures(
    requests: &[batch::QueuedRequest],
    output: &crate::MetalBatchTextureOutput,
    session: &crate::MetalBackendSession,
    order: [TextureKernel; 3],
) -> Result<Vec<Result<crate::MetalTextureTile, Error>>, Error> {
    decode_into_locked_output(
        requests,
        session,
        || output.lock_for_safe_access(),
        |runtime, packets| {
            try_batch_kernels(order, |kernel| kernel(runtime, requests, packets, output))
        },
        |runtime| super::hybrid::decode_hybrid_rgb8_batch_into_textures(runtime, requests, output),
    )
}

#[cfg(target_os = "macos")]
#[expect(
    clippy::too_many_lines,
    reason = "the fallback batch encoder keeps command submission, retained resources, and result ordering in one lifetime scope"
)]
fn decode_full_batch_to_surfaces_with_runtime(
    runtime: &MetalRuntime,
    requests: &[batch::QueuedRequest],
    packets: &[BatchedFastPacket<'_>],
) -> Result<Option<Vec<Result<Surface, Error>>>, Error> {
    let dispatch = |kernel: RgbKernel| kernel(runtime, requests, packets, None);
    if let Some(results) = try_batch_kernels(RGB_KERNELS.full(), dispatch)? {
        return Ok(Some(results));
    }
    if let Some(results) =
        try_decode_repeated_region_scaled_batch_to_surfaces(runtime, requests, packets)?
    {
        return Ok(Some(results));
    }
    if let Some(results) = try_batch_kernels(RGB_KERNELS.region_scaled(), dispatch)? {
        return Ok(Some(results));
    }

    let mut result_budget = crate::plan_owner_ledger::batch_execution_budget(
        "JPEG Metal fallback batch result collection",
        requests,
    )?;
    let mut results =
        result_budget.try_vec(requests.len(), "JPEG Metal fallback batch result slots")?;
    let has_region_scaled = requests
        .iter()
        .any(|request| matches!(request.op, batch::BatchOp::RegionScaled { .. }));
    let chunk_size = if has_region_scaled {
        REGION_SCALED_BATCH_CHUNK
    } else {
        requests.len().max(1)
    };
    for chunk_start in (0..requests.len()).step_by(chunk_size) {
        let chunk_end = (chunk_start + chunk_size).min(requests.len());
        let command_buffer = new_command_buffer(&runtime.queue)?;
        let mut chunk_budget = crate::plan_owner_ledger::batch_execution_budget(
            "JPEG Metal fallback encoded batch chunk",
            requests,
        )?;
        let mut encoded = chunk_budget.try_vec(
            chunk_end - chunk_start,
            "JPEG Metal encoded batch chunk items",
        )?;
        let mut device_buffer_cache = BatchDeviceBufferCache::default();
        for index in chunk_start..chunk_end {
            let request = &requests[index];
            let packet = &packets[index];
            let item = match packet {
                BatchedFastPacket::Fast420(packet) => {
                    encode_fast_subsampled_op_batch_item(FastSubsampledOpBatchItemRequest {
                        runtime,
                        command_buffer: &command_buffer,
                        device_buffer_cache: &mut device_buffer_cache,
                        packet: *packet,
                        fmt: request.fmt,
                        op: request.op,
                    })?
                }
                BatchedFastPacket::Fast422(packet) => {
                    encode_fast_subsampled_op_batch_item(FastSubsampledOpBatchItemRequest {
                        runtime,
                        command_buffer: &command_buffer,
                        device_buffer_cache: &mut device_buffer_cache,
                        packet: *packet,
                        fmt: request.fmt,
                        op: request.op,
                    })?
                }
                BatchedFastPacket::Fast444(packet, mode) => match request.op {
                    batch::BatchOp::Full => encode_fast444_batch_item(
                        runtime,
                        &command_buffer,
                        packet,
                        *mode,
                        request.fmt,
                    )?,
                    batch::BatchOp::Region(roi) => encode_fast444_region_batch_item(
                        runtime,
                        &command_buffer,
                        packet,
                        *mode,
                        request.fmt,
                        roi,
                    )?,
                    batch::BatchOp::Scaled(scale) => encode_fast444_scaled_batch_item(
                        runtime,
                        &command_buffer,
                        packet,
                        *mode,
                        request.fmt,
                        scale,
                    )?,
                    batch::BatchOp::RegionScaled { roi, scale } => {
                        encode_fast444_scaled_region_batch_item(
                            Fast444ScaledRegionBatchItemRequest {
                                runtime,
                                command_buffer: &command_buffer,
                                device_buffer_cache: &mut device_buffer_cache,
                                packet,
                                mode: *mode,
                                fmt: request.fmt,
                                roi,
                                scale,
                            },
                        )?
                    }
                },
            };
            encoded.push(item);
        }

        commit_and_wait_jpeg(&command_buffer)?;

        for item in encoded {
            if let Some(status) =
                first_decode_error_status(&item.status_buffer, item.decode_threads)?
            {
                results.push(Err(fast_decode_status_error(status)));
            } else {
                results.push(Ok(item.surface));
            }
        }
    }
    Ok(Some(results))
}
