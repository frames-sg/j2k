// SPDX-License-Identifier: MIT OR Apache-2.0

use core::{ffi::c_void, ptr::NonNull};
use std::{ops::Range, sync::Arc};

use objc2_metal::{MTLArgumentBuffersTier, MTLGPUFamily, MTLResourceOptions};

use super::{
    adjusted_job, allocate_packed_metal_ht_chunk, HtBatchInput, HtPayloadSource, MetalHtChunkPlan,
    PackedMetalHtChunkJobs, MAX_METAL_HT_PAYLOAD_BYTES_PER_CHUNK, PARALLEL_PAYLOAD_BYTES,
    PAYLOAD_MISMATCH,
};
use crate::batch_allocation::BatchMetadataBudget;
use crate::engine::{Error, HtInputAllocator};
use crate::metal_types::prelude::*;
use crate::metal_types::{Buffer, Device};

unsafe extern "C" {
    fn j2k_metal_input_page_size(bytes: *const c_void, length: usize) -> usize;
}

pub(super) struct MappedInput {
    pub(super) buffer: Buffer,
    pub(super) owner_bytes: usize,
}

struct Region<'a> {
    input: &'a Arc<[u8]>,
    pages: Range<usize>,
    head: usize,
    tail: usize,
    scratch: usize,
    address: u64,
}

impl<'a> Region<'a> {
    fn new(input: &'a Arc<[u8]>) -> Option<Self> {
        // SAFETY: The query takes the address and length of a live allocation.
        let page = unsafe { j2k_metal_input_page_size(input.as_ptr().cast(), input.len()) };
        if !page.is_power_of_two() {
            return None;
        }
        let first = input.as_ptr().align_offset(page);
        let count = input.len().checked_sub(first)? / page;
        (count != 0).then(|| Self {
            input,
            pages: first..first + count * page,
            head: 0,
            tail: input.len(),
            scratch: 0,
            address: 0,
        })
    }

    fn include(&mut self, ranges: &[j2k_native::HtCodeBlockPayloadRanges]) -> Result<bool, Error> {
        // WHY: The kernels need contiguous blocks, so a block crossing either
        // end of the mapped pages is copied whole. Copying the headers in
        // between keeps each end a single range.
        for range in ranges {
            if range.refinement.is_some() {
                return Ok(false);
            }
            let start = range.cleanup.offset;
            let end = range.cleanup.end().ok_or(PAYLOAD_MISMATCH)?;
            if start < self.pages.start {
                self.head = self.head.max(end);
            } else if end > self.pages.end {
                self.tail = self.tail.min(start);
            }
        }
        Ok(true)
    }

    fn layout(regions: &mut [Self], jobs: usize) -> Result<usize, Error> {
        let mut size = jobs.checked_mul(size_of::<u64>()).ok_or(PAYLOAD_MISMATCH)?;
        for r in regions {
            r.scratch = size;
            size = size
                .checked_add(r.head + (r.input.len() - r.tail))
                .ok_or(PAYLOAD_MISMATCH)?;
        }
        Ok(size)
    }

    fn map(&mut self, device: &Device) -> Option<MappedInput> {
        let bytes = &self.input[self.pages.clone()];
        let owner = self.input.clone();
        let release = block2::RcBlock::new(move |_: NonNull<c_void>, _: usize| {
            let _ = &owner;
        });
        // SAFETY: `pages` holds whole pages inside a single VM region. The
        // deallocator captures only an Arc<[u8]>, so it is sendable and keeps
        // the immutable input alive until the last Metal reference drops. The
        // encoder declares read access and the cleanup kernels take const data.
        let buffer = unsafe {
            device.newBufferWithBytesNoCopy_length_options_deallocator(
                NonNull::from(bytes).cast(),
                bytes.len(),
                MTLResourceOptions::StorageModeShared,
                Some(&release),
            )
        }?;
        self.address = buffer.gpuAddress();
        if self.address == 0 {
            return None;
        }
        Some(MappedInput {
            buffer,
            owner_bytes: self.input.len() + 2 * size_of::<usize>(),
        })
    }

    fn pointer(&self, start: usize, len: usize, base: u64) -> Result<u64, Error> {
        let end = start.checked_add(len).ok_or(PAYLOAD_MISMATCH)?;
        let (origin, offset) = if end <= self.head {
            (base, self.scratch + start)
        } else if start >= self.tail && end <= self.input.len() {
            (base, self.scratch + self.head + (start - self.tail))
        } else if start >= self.pages.start && end <= self.pages.end {
            (self.address, start - self.pages.start)
        } else {
            return Err(PAYLOAD_MISMATCH);
        };
        origin.checked_add(offset as u64).ok_or(PAYLOAD_MISMATCH)
    }
}

pub(super) struct MappedChunk {
    pub(super) packed: PackedMetalHtChunkJobs,
    pub(super) coded: Buffer,
    pub(super) pages: Vec<MappedInput>,
}

impl MetalHtChunkPlan<'_> {
    pub(super) fn mapped(
        &self,
        batches: &[HtBatchInput<'_>],
        inputs: HtInputAllocator<'_>,
    ) -> Result<Option<MappedChunk>, Error> {
        // WHY: A lone input may take the repeated kernels, which cannot read
        // per-job addresses. The upper bound limits the resource list and the
        // identity comparisons.
        if !(2..=96).contains(&batches.len()) || self.chunk_count() != 1 {
            return Ok(None);
        }
        let Some(device) = inputs.mapping_device() else {
            return Ok(None);
        };
        let (chunk, entries) = self.chunk(0)?;
        if chunk.bucket() != j2k_core::HtGpuJobPassBucket::CleanupOnly
            || chunk.payload_bytes() < PARALLEL_PAYLOAD_BYTES
            || !objc2::available!(macos = 13.0)
            || !device.supportsFamily(MTLGPUFamily::Apple7)
            || device.argumentBuffersSupport() != MTLArgumentBuffersTier::Tier2
        {
            return Ok(None);
        }
        let mut budget = BatchMetadataBudget::new("HTJ2K Metal mapped chunk");
        let mut regions: Vec<Region<'_>> = budget.try_vec(batches.len(), "HT input regions")?;
        let mut slots = budget.try_vec(batches.len(), "HT region indices")?;
        let mut total = 0usize;
        for (i, batch) in batches.iter().enumerate() {
            let HtPayloadSource::Referenced { input, ranges } = batch.payload else {
                return Ok(None);
            };
            if batch.source_index != i || ranges.is_empty() {
                return Ok(None);
            }
            let idx = if let Some(index) = regions.iter().position(|r| Arc::ptr_eq(r.input, input))
            {
                index
            } else {
                total = total.saturating_add(input.len());
                if total > MAX_METAL_HT_PAYLOAD_BYTES_PER_CHUNK
                    || total > chunk.payload_bytes().saturating_mul(2)
                {
                    return Ok(None);
                }
                let Some(region) = Region::new(input) else {
                    return Ok(None);
                };
                regions.push(region);
                regions.len() - 1
            };
            slots.push(idx);
            if !regions[idx].include(ranges)? {
                return Ok(None);
            }
        }
        let staging = Region::layout(&mut regions, entries.len())?;
        if staging > chunk.payload_bytes() / 4 {
            return Ok(None);
        }
        let mut pages = budget.try_vec(regions.len(), "HT mapped buffers")?;
        for r in &mut regions {
            let Some(page) = r.map(device) else {
                return Ok(None);
            };
            pages.push(page);
        }
        let coded = inputs.shared_buffer(staging)?;
        let base = coded.gpuAddress();
        if base == 0 {
            return Ok(None);
        }
        let mut packed = allocate_packed_metal_ht_chunk(0, entries.len(), budget)?;
        // SAFETY: This new buffer is CPU-exclusive until all addresses and
        // boundary bytes have been initialized and checked.
        unsafe {
            j2k_metal_support::with_checked_buffer_slice_mut::<u8, _>(&coded, 0, staging, |data| {
                for r in &regions {
                    let tail = r.scratch + r.head;
                    data[r.scratch..tail].copy_from_slice(&r.input[..r.head]);
                    data[tail..tail + (r.input.len() - r.tail)].copy_from_slice(&r.input[r.tail..]);
                }
                for (bytes, entry) in data.as_chunks_mut::<8>().0.iter_mut().zip(entries) {
                    let job = self.job(*entry)?;
                    let r = &regions[slots[job.source_index]];
                    let start = r
                        .input
                        .len()
                        .checked_sub(job.cleanup_tail.len())
                        .ok_or(PAYLOAD_MISMATCH)?;
                    let pointer = r.pointer(start, job.job.coded_len as usize, base)?;
                    *bytes = pointer.to_ne_bytes();
                    packed.jobs.push(adjusted_job(job, 0)?);
                    packed.source_indices.push(job.source_index);
                }
                Ok::<_, Error>(())
            })
        }
        .map_err(|_| PAYLOAD_MISMATCH)??;
        Ok(Some(MappedChunk {
            packed: PackedMetalHtChunkJobs {
                bucket: chunk.bucket(),
                jobs: packed.jobs,
                source_indices: packed.source_indices,
            },
            coded,
            pages,
        }))
    }
}
