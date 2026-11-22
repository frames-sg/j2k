// SPDX-License-Identifier: MIT OR Apache-2.0

//! The output a tiled image's groups are copied into, one group at a time.

use objc2_metal::MTLDevice as _;

use j2k_core::PixelFormat;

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

/// A codec-owned output of `dimensions` in `fmt`: one buffer, or bands of
/// whole rows when it is larger than one Metal allocation.
pub(super) struct TiledOutput {
    dimensions: (u32, u32),
    fmt: PixelFormat,
    pitch_bytes: usize,
    band_rows: u32,
    bands: Vec<Buffer>,
}

impl TiledOutput {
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
        let mut bands =
            crate::batch_allocation::try_vec(band_count as usize, "J2K Metal tiled output bands")?;
        for band in 0..band_count {
            let rows = band_rows.min(dimensions.1 - band * band_rows).max(1);
            let bytes = pitch_bytes * rows as usize;
            bands.push(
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
            band_rows,
            bands,
        })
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
        let column_bytes = (x as usize) * self.fmt.bytes_per_pixel();
        let mut row = y;
        while row < y + height {
            let band = row / self.band_rows;
            let band_start = band * self.band_rows;
            let band_end = band_start
                .saturating_add(self.band_rows)
                .min(self.dimensions.1);
            let end = band_end.min(y + height);
            let buffer = self
                .bands
                .get(band as usize)
                .ok_or_else(|| accounting_error("a group row lies past the output bands"))?;
            let window = crate::engine::SurfaceWindow {
                buffer,
                offset_bytes: ((row - band_start) as usize) * self.pitch_bytes + column_bytes,
                pitch_bytes: self.pitch_bytes,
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

    /// The output as a surface, once every group has been written.
    pub(super) fn into_surface(mut self) -> Result<Surface, Error> {
        if self.bands.len() == 1 {
            if let Some(buffer) = self.bands.pop() {
                return Surface::from_metal_buffer(buffer, self.dimensions, self.fmt);
            }
        }
        Surface::from_metal_bands(self.bands, self.dimensions, self.fmt, self.band_rows)
    }
}
