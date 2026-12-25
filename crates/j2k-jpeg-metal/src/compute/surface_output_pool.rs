// SPDX-License-Identifier: MIT OR Apache-2.0

//! A batch shares one buffer across surfaces. Reuse it only when the pool owns the
//! last reference, since live surfaces and pending commands retain it. Clear the
//! entire allocation so unwritten pixels cannot expose a previous batch.

use std::sync::Mutex;

use objc2::runtime::NSObjectProtocol as _;
use objc2_metal::MTLBuffer as _;

use crate::buffers::{checked_fill_buffer_u8, new_shared_buffer};
use crate::metal_types::{Buffer, DeviceRef};
use crate::Error;

/// Two slots let a caller keep one batch's surfaces while decoding the next.
const SURFACE_OUTPUT_POOL_SLOTS: usize = 2;
const SURFACE_OUTPUT_POOL_MIN_BUFFER_BYTES: usize = 1024 * 1024;
const SURFACE_OUTPUT_POOL_MAX_BUFFER_BYTES: usize = 64 * 1024 * 1024;

#[derive(Default)]
pub(super) struct SurfaceOutputPool {
    slots: Mutex<Vec<Buffer>>,
}

impl SurfaceOutputPool {
    /// Returns a zero-filled shared buffer of at least `bytes`, reusing a
    /// pooled buffer that nothing else references.
    pub(super) fn acquire(&self, device: &DeviceRef, bytes: usize) -> Result<Buffer, Error> {
        if !(SURFACE_OUTPUT_POOL_MIN_BUFFER_BYTES..=SURFACE_OUTPUT_POOL_MAX_BUFFER_BYTES)
            .contains(&bytes)
        {
            return new_shared_buffer(device, bytes);
        }
        let mut slots = self.slots.lock().map_err(|_| Error::MetalStatePoisoned {
            state: "JPEG Metal surface output pool",
        })?;
        // The count is read under the pool lock. New references to a pooled
        // buffer come only from this pool or from cloning a surface that
        // already holds one, so a count of one cannot rise concurrently.
        let is_free = |buffer: &Buffer| buffer.retainCount() == 1;
        if let Some(buffer) = slots
            .iter()
            .find(|buffer| is_free(buffer) && buffer.length() >= bytes)
        {
            // The whole allocation is cleared, not only the `bytes` this
            // caller asked for: the surface it builds exposes the buffer.
            // No command buffer references a free buffer, so the CPU write
            // cannot race a GPU one.
            checked_fill_buffer_u8(
                buffer,
                buffer.length(),
                0,
                "JPEG Metal surface output pool clear",
            )?;
            return Ok(buffer.clone());
        }
        let buffer = new_shared_buffer(device, bytes)?;
        if slots.len() < SURFACE_OUTPUT_POOL_SLOTS {
            slots.push(buffer.clone());
        } else if let Some(slot) = slots.iter_mut().find(|buffer| is_free(buffer)) {
            *slot = buffer.clone();
        }
        drop(slots);
        Ok(buffer)
    }

    /// Forgets every pooled buffer. Surfaces keep their own references, so a
    /// buffer still in use is freed only when its last surface drops.
    pub(super) fn release(&self) -> Result<(), Error> {
        self.slots
            .lock()
            .map_err(|_| Error::MetalStatePoisoned {
                state: "JPEG Metal surface output pool",
            })?
            .clear();
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn pooled_count_for_test(&self) -> usize {
        self.slots.lock().map_or(0, |slots| slots.len())
    }
}
