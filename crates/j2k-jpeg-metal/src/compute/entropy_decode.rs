// SPDX-License-Identifier: MIT OR Apache-2.0

//! Entropy decoding and buffer retention for fast JPEG packets.
use super::{
    bind_fast_decode_entropy_inputs, decode_status_buffer, dispatch_1d_pipeline,
    entropy_checkpoints_buffer, entropy_decode_thread_count, fast_packet_huffman_tables,
    new_compute_command_encoder, new_decode_plane_buffer, new_private_buffer,
    new_shared_buffer_with_data, restart_offsets_buffer, BatchDeviceBufferCache, BatchedDecodeItem,
    CommandBufferRef, Error, FastDecodeEntropyInputs, FastSubsampledPacket, MetalRuntime, Surface,
};
use crate::buffers::MetalBatchScratch;
use crate::compute::single_decode::scratch::{self, EntropyPacketBuffers};
use crate::metal_types::{prelude::*, Buffer, ComputePipelineState};
use j2k_core::accelerator::GpuAbi;

pub(super) enum BufferSource<'a> {
    New,
    Scratch(&'a mut MetalBatchScratch),
    PacketCache(&'a mut BatchDeviceBufferCache),
}

pub(super) struct EntropyDispatch<'a, Params> {
    pub(super) pipeline: &'a ComputePipelineState,
    pub(super) params: &'a Params,
    pub(super) restart_offsets: &'a [u32],
    pub(super) luma_len: usize,
    pub(super) chroma_len: usize,
    pub(super) shared_luma: bool,
}

pub(super) struct DecodedPlanes {
    pub(super) planes: [Buffer; 3],
    packet: EntropyPacketBuffers,
    status: Buffer,
    threads: u32,
}

impl DecodedPlanes {
    pub(super) fn finish(self, surface: Surface) -> BatchedDecodeItem {
        let [y, cb, cr] = self.planes;
        BatchedDecodeItem {
            surface,
            status_buffer: self.status.clone(),
            decode_threads: self.threads,
            _decode_resources: [
                y,
                cb,
                cr,
                self.packet.entropy,
                self.packet.restart_offsets,
                self.packet.checkpoints,
                self.status,
            ],
        }
    }
}

pub(super) fn encode_entropy<P: FastSubsampledPacket, Params: GpuAbi>(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    packet: &P,
    dispatch: &EntropyDispatch<'_, Params>,
    source: BufferSource<'_>,
) -> Result<DecodedPlanes, Error> {
    let decoded = DecodedPlanes::allocate(runtime, packet, dispatch, source)?;
    decoded.encode(command_buffer, packet, dispatch)?;
    Ok(decoded)
}

impl DecodedPlanes {
    pub(super) fn allocate<P: FastSubsampledPacket, Params: GpuAbi>(
        runtime: &MetalRuntime,
        packet: &P,
        dispatch: &EntropyDispatch<'_, Params>,
        mut source: BufferSource<'_>,
    ) -> Result<Self, Error> {
        let device = &runtime.device;
        let planes = match source {
            BufferSource::Scratch(ref mut scratch) => [
                if dispatch.shared_luma {
                    new_decode_plane_buffer(device, dispatch.luma_len, true)?
                } else {
                    scratch.private_buffer(device, "single_decode_y", dispatch.luma_len)?
                },
                scratch.private_buffer(device, "single_decode_cb", dispatch.chroma_len)?,
                scratch.private_buffer(device, "single_decode_cr", dispatch.chroma_len)?,
            ],
            _ => [
                new_decode_plane_buffer(device, dispatch.luma_len, dispatch.shared_luma)?,
                new_private_buffer(device, dispatch.chroma_len)?,
                new_private_buffer(device, dispatch.chroma_len)?,
            ],
        };
        let threads = entropy_decode_thread_count(
            packet.restart_interval_mcus(),
            dispatch.restart_offsets.len(),
            packet.entropy_checkpoints().len(),
        );
        let (status, packet_buffers) = match source {
            BufferSource::New => (
                decode_status_buffer(device, threads)?,
                EntropyPacketBuffers {
                    entropy: new_shared_buffer_with_data(device, packet.entropy_bytes())?,
                    restart_offsets: restart_offsets_buffer(device, dispatch.restart_offsets)?,
                    checkpoints: entropy_checkpoints_buffer(device, packet.entropy_checkpoints())?,
                },
            ),
            BufferSource::Scratch(scratch) => {
                let buffers = scratch::packet_buffers(
                    scratch,
                    device,
                    packet.entropy_bytes(),
                    dispatch.restart_offsets,
                    packet.entropy_checkpoints(),
                )?;
                (scratch::status_buffer(scratch, device, threads)?, buffers)
            }
            BufferSource::PacketCache(cache) => {
                let status = decode_status_buffer(device, threads)?;
                let restart_offsets = restart_offsets_buffer(device, dispatch.restart_offsets)?;
                let (entropy, checkpoints) = cache.packet_buffers(
                    runtime,
                    packet.entropy_bytes(),
                    packet.entropy_checkpoints(),
                )?;
                (
                    status,
                    EntropyPacketBuffers {
                        entropy,
                        restart_offsets,
                        checkpoints,
                    },
                )
            }
        };
        Ok(Self {
            planes,
            packet: packet_buffers,
            status,
            threads,
        })
    }

    pub(super) fn encode<P: FastSubsampledPacket, Params: GpuAbi>(
        &self,
        command_buffer: &CommandBufferRef,
        packet: &P,
        dispatch: &EntropyDispatch<'_, Params>,
    ) -> Result<(), Error> {
        let (dc, ac) = fast_packet_huffman_tables(packet);
        let encoder = new_compute_command_encoder(command_buffer)?;
        encoder.setComputePipelineState(dispatch.pipeline);
        bind_fast_decode_entropy_inputs(
            &encoder,
            &FastDecodeEntropyInputs {
                entropy_buffer: &self.packet.entropy,
                planes: self.planes.each_ref(),
                params: dispatch.params,
                quants: [packet.y_quant(), packet.cb_quant(), packet.cr_quant()],
                dc_tables: &dc,
                ac_tables: &ac,
                slot14_buffer: &self.packet.restart_offsets,
                slot15_buffer: &self.status,
                slot16_buffer: &self.packet.checkpoints,
            },
        );
        dispatch_1d_pipeline(&encoder, dispatch.pipeline, self.threads);
        encoder.endEncoding();
        Ok(())
    }

    pub(super) fn checked_planes(
        self,
        map_status: impl FnOnce(super::JpegDecodeStatus) -> Result<Error, Error>,
    ) -> Result<([Buffer; 3], Buffer), Error> {
        if let Some(status) = super::first_decode_error_status(&self.status, self.threads)? {
            return Err(map_status(status)?);
        }
        Ok((self.planes, self.status))
    }
}
