// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Mutex;

use j2k_core::accelerator::GpuAbi;
use j2k_metal_support::{checked_buffer_write, checked_heap_shared_buffer, checked_shared_heap};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLDevice as _, MTLHeap};

use crate::error::metal_kernel_support_error;
use crate::metal_types::{Buffer, Device};
use crate::Error;

use super::new_shared_buffer;

/// Writing into a new buffer faults in fresh pages on the CPU and maps them
/// for the GPU. Heap memory stays mapped after its buffers are released, and
/// Metal reuses a buffer's memory only after every reference to it, including
/// a command buffer's or a caller's, is gone, so reuse needs no completion
/// tracking here.
pub(in crate::engine) struct ReusableHeap {
    heap: Mutex<Option<Retained<ProtocolObject<dyn MTLHeap>>>>,
    min_bytes: usize,
    max_bytes: usize,
}

impl ReusableHeap {
    pub(in crate::engine) const fn new(min_bytes: usize, max_bytes: usize) -> Self {
        Self {
            heap: Mutex::new(None),
            min_bytes,
            max_bytes,
        }
    }

    /// Live buffers keep a replaced heap alive. When live buffers fill a heap
    /// that is already large enough, the request gets its own buffer so the
    /// heap does not churn.
    pub(in crate::engine) fn allocate(
        &self,
        device: &Device,
        bytes: usize,
    ) -> Result<Buffer, Error> {
        self.allocate_with_room(device, bytes, 2, false)
    }

    /// As [`Self::allocate`], but a heap it grows has room for only one such
    /// buffer, for large buffers that one decode at a time uses.
    pub(in crate::engine) fn allocate_single(
        &self,
        device: &Device,
        bytes: usize,
    ) -> Result<Buffer, Error> {
        self.allocate_with_room(device, bytes, 1, false)
    }

    fn allocate_with_room(
        &self,
        device: &Device,
        bytes: usize,
        copies: usize,
        cached_inputs: bool,
    ) -> Result<Buffer, Error> {
        let bytes = bytes.max(1);
        let mut heap = self.heap.lock().map_err(|_| Error::MetalStatePoisoned {
            state: "J2K Metal reusable heap",
        })?;
        let Some(mut size) = self.heap_size_for(device, bytes, copies) else {
            return new_shared_buffer(device, bytes);
        };
        if let Some(current) = heap.as_ref() {
            if let Some(buffer) = heap_buffer(current, bytes)? {
                return Ok(buffer);
            }
            if current.size() >= size {
                // WHY: Doubling keeps all live HT heaps below twice the per-heap cap.
                let previous = current.size();
                let Some(next) = previous
                    .checked_mul(2)
                    .filter(|&n| cached_inputs && n <= self.limit(device))
                else {
                    return new_shared_buffer(device, bytes);
                };
                size = next;
            }
        }
        let grown = checked_shared_heap(device, size).map_err(|source| {
            metal_kernel_support_error("J2K Metal reusable heap allocation failed", source)
        })?;
        let buffer = heap_buffer(&grown, bytes)?;
        *heap = Some(grown);
        drop(heap);
        match buffer {
            Some(buffer) => Ok(buffer),
            None => new_shared_buffer(device, bytes),
        }
    }

    fn limit(&self, device: &Device) -> usize {
        self.max_bytes
            .min(device.maxBufferLength())
            .min(j2k_core::DEFAULT_MAX_HOST_ALLOCATION_BYTES)
    }

    fn heap_size_for(&self, device: &Device, bytes: usize, copies: usize) -> Option<usize> {
        let limit = self.limit(device);
        [bytes.checked_mul(copies), Some(bytes)]
            .into_iter()
            .flatten()
            .filter_map(usize::checked_next_power_of_two)
            .map(|size| size.max(self.min_bytes))
            .find(|size| *size <= limit)
    }
}

fn heap_buffer(heap: &ProtocolObject<dyn MTLHeap>, bytes: usize) -> Result<Option<Buffer>, Error> {
    checked_heap_shared_buffer(heap, bytes).map_err(|source| {
        metal_kernel_support_error("J2K Metal reusable heap buffer allocation failed", source)
    })
}

#[derive(Clone, Copy)]
pub(in crate::engine) struct HtInputAllocator<'a> {
    device: &'a Device,
    pub(in crate::engine) map_inputs: bool,
    heap: Option<&'a ReusableHeap>,
}

impl<'a> HtInputAllocator<'a> {
    pub(in crate::engine) const fn new(device: &'a Device, heap: &'a ReusableHeap) -> Self {
        Self {
            device,
            heap: Some(heap),
            map_inputs: false,
        }
    }

    #[cfg(test)]
    pub(in crate::engine) const fn plain(device: &'a Device) -> Self {
        Self {
            device,
            heap: None,
            map_inputs: false,
        }
    }

    pub(in crate::engine) fn mapping_device(self) -> Option<&'a Device> {
        self.map_inputs.then_some(self.device)
    }

    pub(in crate::engine) fn shared_buffer(self, bytes: usize) -> Result<Buffer, Error> {
        match self.heap {
            Some(heap) => heap.allocate_with_room(self.device, bytes, 2, true),
            None => new_shared_buffer(self.device, bytes),
        }
    }

    pub(in crate::engine) fn copied_slice<T: GpuAbi>(self, values: &[T]) -> Result<Buffer, Error> {
        let buffer = self.shared_buffer(core::mem::size_of_val(values))?;
        // SAFETY: the buffer was just allocated and no command buffer has
        // referenced it yet.
        unsafe { checked_buffer_write(&buffer, 0, values) }.map_err(|source| {
            metal_kernel_support_error("J2K Metal HT input upload failed", source)
        })?;
        Ok(buffer)
    }
}

#[cfg(test)]
mod tests {
    use objc2::rc::Retained;
    use objc2_metal::{MTLBuffer as _, MTLHeap as _, MTLResource as _};

    use super::{HtInputAllocator, ReusableHeap};

    const MIN_HEAP_BYTES: usize = 4 << 20;
    const MAX_HEAP_BYTES: usize = 256 << 20;
    use crate::metal_types::Buffer;

    fn heap_of(buffer: &Buffer) -> Option<usize> {
        buffer
            .heap()
            .map(|heap| Retained::as_ptr(&heap).cast::<u8>() as usize)
    }

    #[test]
    fn inputs_share_one_heap_that_grows_and_falls_back_when_full() {
        if !j2k_test_support::metal_runtime_gate(module_path!()) {
            return;
        }
        let device = j2k_metal_support::system_default_device().expect("required Metal device");
        let heap = ReusableHeap::new(MIN_HEAP_BYTES, MAX_HEAP_BYTES);
        let first = heap.allocate(&device, 1 << 20).expect("first input");
        let first_heap = heap_of(&first).expect("served from the heap");
        drop(first);
        let reused = heap.allocate(&device, 1 << 20).expect("reused input");
        assert_eq!(
            heap_of(&reused),
            Some(first_heap),
            "released memory is reused"
        );

        let large = heap.allocate(&device, MIN_HEAP_BYTES).expect("large input");
        let grown = heap_of(&large).expect("served from a grown heap");
        assert_ne!(grown, first_heap);

        let mut live = vec![large];
        let overflow = loop {
            let buffer = heap.allocate(&device, MIN_HEAP_BYTES / 2).expect("input");
            if heap_of(&buffer).is_none() {
                break buffer;
            }
            assert_eq!(heap_of(&buffer), Some(grown), "a full heap is not replaced");
            live.push(buffer);
        };
        assert!(overflow.length() >= MIN_HEAP_BYTES / 2);

        let oversized = heap
            .allocate(&device, MAX_HEAP_BYTES + 1)
            .expect("oversized input");
        assert_eq!(
            heap_of(&oversized),
            None,
            "requests over the cap never use a heap"
        );
        drop(live);
    }

    #[test]
    fn live_cached_inputs_bound_heap_growth_and_preserve_earlier_buffers() {
        if !j2k_test_support::metal_runtime_gate(module_path!()) {
            return;
        }
        let device = j2k_metal_support::system_default_device().expect("required Metal device");
        let cap = 4 * MIN_HEAP_BYTES;
        let heap = ReusableHeap::new(MIN_HEAP_BYTES, cap);
        let inputs = HtInputAllocator::new(&device, &heap);
        let block = vec![0x53_u8; MIN_HEAP_BYTES / 2];
        let first = inputs.copied_slice(&block).expect("first cached input");
        let mut retained = std::collections::BTreeMap::new();
        let mut live = vec![first];
        loop {
            let next = inputs.shared_buffer(block.len()).expect("cached input");
            let Some(id) = heap_of(&next) else {
                break;
            };
            retained.insert(id, next.heap().expect("input heap").size());
            live.push(next);
            assert!(live.len() * block.len() < 2 * cap);
        }
        assert_eq!(retained.values().max(), Some(&cap));
        assert!(retained.values().sum::<usize>() < 2 * cap);
        // SAFETY: No command buffer has referenced these immutable inputs.
        let read =
            unsafe { j2k_metal_support::checked_buffer_read_vec::<u8>(&live[0], 0, block.len()) }
                .expect("read first input");
        assert_eq!(read, block);
    }

    #[test]
    fn heaps_stay_within_the_host_allocation_limit() {
        if !j2k_test_support::metal_runtime_gate(module_path!()) {
            return;
        }
        let device = j2k_metal_support::system_default_device().expect("required Metal device");
        let cap = j2k_core::DEFAULT_MAX_HOST_ALLOCATION_BYTES;
        let heap = ReusableHeap::new(64 << 20, usize::MAX);
        assert_eq!(heap.heap_size_for(&device, 100 << 20, 2), Some(256 << 20));
        assert_eq!(heap.heap_size_for(&device, 100 << 20, 1), Some(128 << 20));
        assert_eq!(heap.heap_size_for(&device, 464 << 20, 2), Some(cap));
        assert_eq!(heap.heap_size_for(&device, cap + 1, 2), None);
        let output = heap.allocate(&device, 464 << 20).expect("large output");
        assert!(heap_of(&output).is_some());
    }

    #[test]
    fn copied_inputs_hold_their_values() {
        if !j2k_test_support::metal_runtime_gate(module_path!()) {
            return;
        }
        let device = j2k_metal_support::system_default_device().expect("required Metal device");
        let heap = ReusableHeap::new(MIN_HEAP_BYTES, MAX_HEAP_BYTES);
        let values: Vec<u32> = (0..1000).map(|value| value * 7 + 3).collect();
        let buffer = HtInputAllocator::new(&device, &heap)
            .copied_slice(&values)
            .expect("copied input");
        assert!(heap_of(&buffer).is_some());
        // SAFETY: no command buffer has referenced this buffer.
        let read = unsafe { j2k_metal_support::checked_buffer_read_vec::<u32>(&buffer, 0, 1000) }
            .expect("read input");
        assert_eq!(read, values);
    }
}
