// SPDX-License-Identifier: MIT OR Apache-2.0

use j2k_native::{DecodeSettings, Image};

pub(super) fn sot_tile_part_fields(codestream: &[u8]) -> Vec<(u16, u8, u8)> {
    codestream
        .windows(2)
        .enumerate()
        .filter_map(|(offset, marker)| {
            if marker != [0xFF, 0x90] || offset + 12 > codestream.len() {
                return None;
            }
            let tile_index = u16::from_be_bytes([codestream[offset + 4], codestream[offset + 5]]);
            let tile_part_index = codestream[offset + 10];
            let num_tile_parts = codestream[offset + 11];
            Some((tile_index, tile_part_index, num_tile_parts))
        })
        .collect()
}

pub(super) fn sot_tile_part_lengths(codestream: &[u8]) -> Vec<(u16, u32)> {
    let mut offset = 0usize;
    let mut fields = Vec::new();
    while offset + 12 <= codestream.len() {
        if codestream[offset] == 0xff && codestream[offset + 1] == 0x90 {
            let tile_index = u16::from_be_bytes([codestream[offset + 4], codestream[offset + 5]]);
            let tile_part_length = u32::from_be_bytes([
                codestream[offset + 6],
                codestream[offset + 7],
                codestream[offset + 8],
                codestream[offset + 9],
            ]);
            fields.push((tile_index, tile_part_length));
            offset += 12;
        } else {
            offset += 1;
        }
    }
    fields
}

pub(super) fn tlm_tile_part_lengths(codestream: &[u8]) -> Vec<(u16, u32)> {
    let mut offset = 0usize;
    let mut fields = Vec::new();
    while offset + 12 <= codestream.len() {
        if codestream[offset] == 0xff && codestream[offset + 1] == 0x55 {
            let marker_len =
                u16::from_be_bytes([codestream[offset + 2], codestream[offset + 3]]) as usize;
            assert_eq!(marker_len, 10);
            assert_eq!(codestream[offset + 5], 0x60);
            let tile_index = u16::from_be_bytes([codestream[offset + 6], codestream[offset + 7]]);
            let tile_part_length = u32::from_be_bytes([
                codestream[offset + 8],
                codestream[offset + 9],
                codestream[offset + 10],
                codestream[offset + 11],
            ]);
            fields.push((tile_index, tile_part_length));
            offset += 2 + marker_len;
        } else {
            offset += 1;
        }
    }
    fields
}

pub(super) fn masked_u8(value: usize) -> u8 {
    u8::try_from(value & 0xff).expect("masked fixture byte fits u8")
}

pub(super) fn decode_native(codestream: &[u8]) -> j2k_native::RawBitmap {
    Image::new(codestream, &DecodeSettings::default())
        .expect("encoded codestream should parse")
        .decode_native()
        .expect("encoded codestream should decode")
}

pub(super) fn marker_offset(codestream: &[u8], marker: u8) -> Option<usize> {
    codestream
        .windows(2)
        .position(|window| window == [0xFF, marker])
}
