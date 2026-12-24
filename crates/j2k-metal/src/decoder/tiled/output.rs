// SPDX-License-Identifier: MIT OR Apache-2.0

//! The output a tiled image's groups are copied into, one group at a time.

use std::cell::Cell;

use objc2_metal::MTLDevice as _;

use j2k_core::PixelFormat;
use j2k_metal_support::MetalImageDestination;

use super::accounting_error;
use super::groups::TileRect;
use crate::metal_types::{Buffer, Device};
use crate::{Error, MetalBackendSession, Surface};

#[cfg(test)]
std::thread_local! {
    static BAND_BYTES_FOR_TEST: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// Overrides the most bytes one output band may hold on this thread.
#[cfg(test)]
pub(crate) fn set_output_band_bytes_for_test(bytes: Option<usize>) {
    BAND_BYTES_FOR_TEST.with(|cell| cell.set(bytes));
}

/// Most bytes one output buffer may hold: what one Metal allocation may.
fn band_byte_cap(device: &Device) -> usize {
    #[cfg(test)]
    if let Some(bytes) = BAND_BYTES_FOR_TEST.with(std::cell::Cell::get) {
        return bytes;
    }
    device
        .maxBufferLength()
        .min(j2k_core::DEFAULT_MAX_HOST_ALLOCATION_BYTES)
}

/// Most bytes a whole output may hold: what Metal recommends the device's
/// working set stays within.
fn output_byte_cap(device: &Device) -> usize {
    usize::try_from(device.recommendedMaxWorkingSetSize()).unwrap_or(usize::MAX)
}

fn too_large(requested: usize, cap: usize) -> Error {
    crate::error::metal_kernel_support_error(
        "J2K Metal tiled decode output",
        j2k_metal_support::MetalSupportError::BufferAllocationTooLarge { requested, cap },
    )
}

/// Where the groups' rows go.
enum Rows<'d> {
    /// Codec-owned bands of `band_rows` rows (the last may hold fewer), one
    /// buffer each; one band unless the output is larger than one
    /// allocation.
    Bands {
        buffers: Vec<Buffer>,
        band_rows: u32,
    },
    /// The caller's destination, whose layout fits the output.
    Destination(&'d MetalImageDestination),
}

/// The output of `dimensions` in `fmt` that a tiled decode copies its
/// groups' surfaces into. RGBA8 output takes RGB8 surfaces and makes them
/// opaque.
pub(super) struct TiledOutput<'d> {
    dimensions: (u32, u32),
    fmt: PixelFormat,
    pitch_bytes: usize,
    rows: Rows<'d>,
    /// Whether a group may have written rows.
    written: Cell<bool>,
}

impl<'d> TiledOutput<'d> {
    /// A new codec-owned output, in bands when it is larger than one Metal
    /// allocation.
    pub(super) fn allocate(
        device: &Device,
        dimensions: (u32, u32),
        fmt: PixelFormat,
    ) -> Result<Self, Error> {
        let pitch_bytes = (dimensions.0 as usize)
            .checked_mul(fmt.bytes_per_pixel())
            .ok_or_else(|| accounting_error("output pitch overflows usize"))?;
        let total = pitch_bytes
            .checked_mul(dimensions.1 as usize)
            .ok_or_else(|| accounting_error("output size overflows usize"))?;
        let output_cap = output_byte_cap(device);
        if total > output_cap {
            return Err(too_large(total, output_cap));
        }
        let band_cap = band_byte_cap(device);
        let band_rows = u32::try_from(band_cap / pitch_bytes.max(1))
            .unwrap_or(u32::MAX)
            .min(dimensions.1.max(1));
        if band_rows == 0 {
            return Err(too_large(pitch_bytes, band_cap));
        }
        let band_count = dimensions.1.div_ceil(band_rows).max(1);
        let mut buffers =
            crate::batch_allocation::try_vec(band_count as usize, "J2K Metal tiled output bands")?;
        for band in 0..band_count {
            let rows = band_rows.min(dimensions.1 - band * band_rows).max(1);
            let bytes = pitch_bytes * rows as usize;
            buffers.push(
                j2k_metal_support::checked_shared_buffer(device, bytes).map_err(|source| {
                    crate::error::metal_kernel_support_error(
                        "J2K Metal tiled decode output allocation",
                        source,
                    )
                })?,
            );
        }
        Ok(Self {
            dimensions,
            fmt,
            pitch_bytes,
            rows: Rows::Bands { buffers, band_rows },
            written: Cell::new(false),
        })
    }

    /// The caller's `destination`, already validated for an image of
    /// `dimensions` in `fmt`.
    pub(super) fn destination(
        destination: &'d MetalImageDestination,
        dimensions: (u32, u32),
        fmt: PixelFormat,
    ) -> Self {
        Self {
            dimensions,
            fmt,
            pitch_bytes: destination.layout().pitch_bytes(),
            rows: Rows::Destination(destination),
            written: Cell::new(false),
        }
    }

    /// `result`, after zeroing the caller's destination when the decode did
    /// not finish and a group has already written to it.
    pub(super) fn fail_closed(
        &self,
        session: Option<&MetalBackendSession>,
        result: Result<bool, Error>,
    ) -> Result<bool, Error> {
        let Rows::Destination(destination) = self.rows else {
            return result;
        };
        if !self.written.get() || matches!(result, Ok(true)) {
            return result;
        }
        let runtime = match session {
            Some(session) => session.runtime()?,
            None => crate::engine::current_runtime()?,
        };
        if result.is_err() {
            return crate::engine::fail_destination_closed(&runtime, destination, result);
        }
        crate::engine::clear_destination(&runtime, destination)?;
        Ok(false)
    }

    /// Copies a completed group `surface` to its place `rect` in the output,
    /// in a pass per band its rows reach.
    pub(super) fn write_group(
        &self,
        session: Option<&MetalBackendSession>,
        surface: &Surface,
        rect: TileRect,
    ) -> Result<(), Error> {
        let (x, y, width, height) = rect;
        if j2k_core::DeviceSurface::dimensions(surface) != (width, height)
            || x.checked_add(width)
                .is_none_or(|end| end > self.dimensions.0)
            || y.checked_add(height)
                .is_none_or(|end| end > self.dimensions.1)
        {
            return Err(accounting_error(
                "a group surface does not fit its rectangle of the output",
            ));
        }
        self.written.set(true);
        let opaque_rgba8 = self.fmt == PixelFormat::Rgba8;
        let column_bytes = (x as usize) * self.fmt.bytes_per_pixel();
        let (band_rows, base_offset) = match &self.rows {
            Rows::Bands { band_rows, .. } => (*band_rows, 0),
            Rows::Destination(destination) => {
                (self.dimensions.1, destination.layout().byte_offset())
            }
        };
        let mut row = y;
        while row < y + height {
            let band = row / band_rows;
            let band_start = band * band_rows;
            let end = band_start
                .saturating_add(band_rows)
                .min(self.dimensions.1)
                .min(y + height);
            let buffer = match &self.rows {
                Rows::Bands { buffers, .. } => {
                    buffers
                        .get(band as usize)
                        .map(|buffer| &**buffer)
                        .ok_or_else(|| accounting_error("a group row lies past the output bands"))?
                }
                // SAFETY: `decode_into_metal` validated the destination for
                // this image, the copy writes only rows of its layout, and the
                // decode waits for every copy before it returns.
                Rows::Destination(destination) => unsafe { destination.raw_buffer() },
            };
            let window = crate::engine::SurfaceWindow {
                buffer,
                offset_bytes: base_offset
                    + ((row - band_start) as usize) * self.pitch_bytes
                    + column_bytes,
                pitch_bytes: self.pitch_bytes,
                opaque_rgba8,
            };
            let rows = (row - y)..(end - y);
            match session {
                Some(session) => crate::engine::with_runtime_for_session(session, |_| {
                    crate::engine::copy_surface_rows_into_window(surface, rows, &window)
                })?,
                None => crate::engine::copy_surface_rows_into_window(surface, rows, &window)?,
            }
            row = end;
        }
        Ok(())
    }

    /// The codec-owned output as a surface once every group is written, or
    /// `None` for the caller's destination.
    pub(super) fn finish(self) -> Result<Option<Surface>, Error> {
        let Rows::Bands {
            mut buffers,
            band_rows,
        } = self.rows
        else {
            return Ok(None);
        };
        if buffers.len() == 1 {
            if let Some(buffer) = buffers.pop() {
                return Surface::from_metal_buffer(buffer, self.dimensions, self.fmt).map(Some);
            }
        }
        Surface::from_metal_bands(buffers, self.dimensions, self.fmt, band_rows).map(Some)
    }
}
