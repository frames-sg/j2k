// SPDX-License-Identifier: MIT OR Apache-2.0

//! Surfaces whose rows span several Metal buffers.
//!
//! One Metal allocation holds at most 512 MiB (less where the device's
//! `maxBufferLength` is smaller), so an image larger than that is kept as
//! consecutive bands of whole rows, each in its own buffer.

use std::sync::Arc;

use j2k_core::{BufferError, PixelFormat};
use j2k_metal_support::{MetalImageLayout, ResidentMetalImage};

use super::Surface;
use crate::engine::completed_metal_buffer_bytes;
use crate::error::metal_kernel_support_error;
use crate::metal_types::Buffer;
use crate::Error;

/// The row bands of a surface, top to bottom. Every band has the surface's
/// width, pitch and format, and every band but the last the same row count.
#[derive(Clone)]
pub(crate) struct MetalBands {
    bands: Arc<[ResidentMetalImage]>,
}

impl MetalBands {
    pub(super) fn bands(&self) -> &[ResidentMetalImage] {
        &self.bands
    }
}

fn band_error(source: j2k_metal_support::MetalSupportError) -> Error {
    metal_kernel_support_error("J2K Metal surface row band", source)
}

/// The bytes of a completed band, or the error a surface's readback reports.
fn band_bytes(band: &ResidentMetalImage) -> Result<&[u8], Error> {
    // SAFETY: A banded `Surface` is returned only after the decode that wrote
    // its bands completed, and safe APIs expose the bands as immutable.
    unsafe { completed_metal_buffer_bytes(band.raw_buffer(), band.byte_offset(), band.byte_len()) }
        .map_err(|source| {
            metal_kernel_support_error("J2K Metal surface band is not host-readable", source)
        })
}

impl Surface {
    /// A surface of `dimensions` in `fmt` whose rows are split across
    /// `buffers`, `band_rows` rows each (the last may hold fewer).
    ///
    /// The buffers' producer must not have exposed them, and the surface
    /// must not be handed out before that producer completes.
    pub(crate) fn from_metal_bands(
        buffers: Vec<Buffer>,
        dimensions: (u32, u32),
        fmt: PixelFormat,
        band_rows: u32,
    ) -> Result<Self, Error> {
        let pitch_bytes = (dimensions.0 as usize)
            .checked_mul(fmt.bytes_per_pixel())
            .ok_or_else(|| Error::MetalKernel {
                message: "J2K Metal surface pitch overflows usize".to_string(),
            })?;
        let mut bands = crate::batch_allocation::try_vec(buffers.len(), "J2K Metal surface bands")?;
        let mut first_row = 0u32;
        for buffer in buffers {
            let rows = band_rows.min(dimensions.1.saturating_sub(first_row));
            if rows == 0 {
                return Err(Error::MetalStateInvariant {
                    state: "J2K Metal banded surface",
                    reason: "a band holds no rows",
                });
            }
            let layout = MetalImageLayout::new(0, (dimensions.0, rows), pitch_bytes, fmt)
                .map_err(band_error)?;
            // SAFETY: as for `Surface::from_metal_buffer_with_offset`: the
            // buffer is exclusively owned by a producer that completes before
            // the surface is returned.
            let band = unsafe { ResidentMetalImage::from_exclusive_pending_buffer(buffer, layout) }
                .map_err(band_error)?;
            bands.push(band);
            first_row += rows;
        }
        if first_row != dimensions.1 {
            return Err(Error::MetalStateInvariant {
                state: "J2K Metal banded surface",
                reason: "the bands do not cover the surface rows",
            });
        }
        Ok(Self {
            backend: j2k_core::BackendKind::Metal,
            residency: j2k_core::SurfaceResidency::MetalResidentDecode,
            dimensions,
            fmt,
            pitch_bytes,
            byte_offset: 0,
            storage: super::Storage::MetalBands(MetalBands {
                bands: Arc::from(bands),
            }),
        })
    }

    /// Copies the rows of every band into one host allocation, which the
    /// host allocation cap bounds as it bounds a CPU surface.
    pub(super) fn banded_bytes(&self, bands: &MetalBands) -> Result<Vec<u8>, Error> {
        let len = j2k_core::DeviceSurface::byte_len(self);
        if len > j2k_core::DEFAULT_MAX_HOST_ALLOCATION_BYTES {
            return Err(Error::Buffer(BufferError::AllocationTooLarge {
                requested: len,
                cap: j2k_core::DEFAULT_MAX_HOST_ALLOCATION_BYTES,
                what: "J2K Metal banded surface readback; read it with download_into",
            }));
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(len)
            .map_err(|_| BufferError::HostAllocationFailed {
                bytes: len,
                what: "J2K Metal banded surface readback",
            })?;
        for band in bands.bands() {
            bytes.extend_from_slice(band_bytes(band)?);
        }
        Ok(bytes)
    }

    /// Copies every band into its rows of the caller's strided `out`.
    pub(super) fn download_bands_into(
        &self,
        bands: &MetalBands,
        out: &mut [u8],
        stride: usize,
    ) -> Result<(), Error> {
        j2k_core::validate_strided_output_buffer(self.dimensions, out.len(), stride, self.fmt)?;
        let mut first_row = 0usize;
        for band in bands.bands() {
            let start = first_row
                .checked_mul(stride)
                .filter(|start| *start <= out.len())
                .ok_or(BufferError::SizeOverflow {
                    what: "J2K Metal banded surface row offset",
                })?;
            j2k_core::copy_tight_pixels_to_strided_output(
                band_bytes(band)?,
                band.dimensions(),
                self.fmt,
                &mut out[start..],
                stride,
            )?;
            first_row += band.dimensions().1 as usize;
        }
        Ok(())
    }
}
