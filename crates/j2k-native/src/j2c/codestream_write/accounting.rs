// SPDX-License-Identifier: MIT OR Apache-2.0

//! Checked sizing for a scratch-free single-tile codestream writer.

use alloc::vec::Vec;

use super::main_header::main_header_len;
use super::packet_markers::{
    plm_marker_bytes, plt_marker_bytes, ppm_marker_bytes, ppt_marker_bytes,
};
use super::{CodestreamHeaderValues, TilePartData};
use crate::j2c::encode::allocation::{checked_add_bytes, checked_element_bytes};
use crate::{EncodeError, EncodeResult};

/// Completed codestream and the simultaneous writer-owned allocation peak.
#[derive(Debug)]
pub(crate) struct AccountedCodestream {
    pub(crate) codestream: Vec<u8>,
    pub(crate) writer_peak_bytes: usize,
}

pub(super) fn single_tile_output_len(
    header_values: &CodestreamHeaderValues,
    tile_data_len: usize,
    quantization_step_sizes: &[(u16, u16)],
) -> EncodeResult<usize> {
    u32::try_from(tile_data_len)
        .ok()
        .and_then(|length| length.checked_add(14))
        .ok_or(EncodeError::InvalidInput {
            what: "tile-part length exceeds u32",
        })?;
    let mut bytes = main_header_len(header_values, quantization_step_sizes)?;
    if header_values.markers.tlm {
        bytes = checked_add_bytes(bytes, 12, "codestream TLM marker bytes")?;
    }
    bytes = checked_add_bytes(bytes, 14, "codestream single tile-part bytes")?;
    bytes = checked_add_bytes(bytes, tile_data_len, "codestream tile payload bytes")?;
    checked_add_bytes(bytes, 2, "codestream EOC marker bytes")
}

pub(super) fn codestream_tiles_output_len(
    header_values: &CodestreamHeaderValues,
    tiles: &[TilePartData<'_>],
    quantization_step_sizes: &[(u16, u16)],
) -> EncodeResult<usize> {
    if !(header_values.markers.plt
        || header_values.markers.plm
        || header_values.markers.ppm
        || header_values.markers.ppt)
    {
        if let [tile] = tiles {
            return single_tile_output_len(header_values, tile.data.len(), quantization_step_sizes);
        }
    }
    let mut bytes = main_header_len(header_values, quantization_step_sizes)?;
    if header_values.markers.plm {
        bytes = checked_add_bytes(
            bytes,
            plm_marker_bytes(tiles)?,
            "codestream PLM marker bytes",
        )?;
    }
    if header_values.markers.ppm {
        bytes = checked_add_bytes(
            bytes,
            ppm_marker_bytes(tiles)?,
            "codestream PPM marker bytes",
        )?;
    }
    if header_values.markers.tlm {
        bytes = checked_add_bytes(
            bytes,
            checked_element_bytes::<[u8; 12]>(tiles.len(), "codestream TLM marker bytes")?,
            "codestream TLM marker bytes",
        )?;
    }
    for tile in tiles {
        bytes = checked_add_bytes(
            bytes,
            usize::try_from(tile_part_len(header_values, tile)?).map_err(|_| {
                EncodeError::ArithmeticOverflow {
                    what: "codestream tile-part bytes",
                }
            })?,
            "codestream tile-part bytes",
        )?;
    }
    checked_add_bytes(bytes, 2, "codestream EOC marker bytes")
}

pub(super) fn tile_part_len(
    header_values: &CodestreamHeaderValues,
    tile: &TilePartData<'_>,
) -> EncodeResult<u32> {
    let mut bytes = 14usize;
    if header_values.markers.plt {
        bytes = checked_add_bytes(
            bytes,
            plt_marker_bytes(tile.packet_lengths)?,
            "tile PLT bytes",
        )?;
    }
    if header_values.markers.ppt {
        bytes = checked_add_bytes(
            bytes,
            ppt_marker_bytes(tile.packet_headers)?,
            "tile PPT bytes",
        )?;
    }
    bytes = checked_add_bytes(bytes, tile.data.len(), "tile-part payload bytes")?;
    u32::try_from(bytes).map_err(|_| EncodeError::InvalidInput {
        what: "tile-part length exceeds u32",
    })
}

#[cfg(test)]
#[path = "accounting/tests.rs"]
mod tests;
