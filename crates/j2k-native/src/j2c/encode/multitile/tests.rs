// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;

use super::*;
use crate::j2c::codestream::{markers, read_header};
use crate::j2c::encode::single_tile::encode_single_tile_packets_impl;
use crate::j2c::encode::tile_parts::consume_packetized_tile_into_tile_parts;
use crate::j2c::encode::{
    NativeEncodePipelineError, NativeEncodePipelineResult, NativeEncodeRetainedInput,
};
use crate::measures::BlockCoder;
use crate::reader::BitCursor;
use crate::{CpuOnlyJ2kEncodeStageAccelerator, DecodeSettings, EncodeError};

fn pixels(width: u32, height: u32) -> Vec<u8> {
    (0..width * height)
        .map(|index| u8::try_from((index * 37 + index / 3) & 0xff).expect("masked sample"))
        .collect()
}

#[test]
fn isolated_child_returns_direct_packet_owners_with_separated_headers() {
    const WIDTH: u32 = 8;
    const HEIGHT: u32 = 8;
    let pixels = pixels(WIDTH, HEIGHT);
    let options = EncodeOptions {
        num_decomposition_levels: 1,
        reversible: true,
        write_plt: true,
        write_ppm: true,
        ..EncodeOptions::default()
    };
    let session = NativeEncodeSession::try_new(NativeEncodeRetainedInput::none())
        .expect("direct packet session");
    let mut accelerator = CpuOnlyJ2kEncodeStageAccelerator;
    let packetized = encode_single_tile_packets_impl(
        &pixels,
        WIDTH,
        HEIGHT,
        1,
        8,
        false,
        &options,
        BlockCoder::Part1,
        &[],
        &[],
        &session,
        &mut accelerator,
        (0, 0),
    )
    .expect("direct packetized tile");

    assert_ne!(packetized.packet_lengths, [] as [u32; 0]);
    assert_eq!(
        packetized.separate_headers.len(),
        packetized.packet_lengths.len()
    );
    let packet_bytes = packetized
        .packet_lengths
        .iter()
        .map(|&length| usize::try_from(length).expect("packet length fits usize"))
        .sum::<usize>();
    assert_eq!(packet_bytes, packetized.bytes.len());
    assert_ne!(packetized.bytes.get(..2), Some(&[0xff, 0x4f][..]));
    assert_ne!(
        packetized
            .bytes
            .get(packetized.bytes.len().saturating_sub(2)..),
        Some(&[0xff, 0xd9][..])
    );

    let data_ptr = packetized.bytes.as_ptr();
    let first_header_ptr = packetized.separate_headers[0].as_ptr();
    let parts = consume_packetized_tile_into_tile_parts(7, packetized, None, 0, &session)
        .expect("move direct packet owners into one parent tile-part");
    assert_eq!(parts.len(), 1);
    assert_eq!(parts[0].data.as_ptr(), data_ptr);
    assert_eq!(parts[0].packet_headers[0].as_ptr(), first_header_ptr);
}

#[test]
fn direct_packet_owners_match_single_tile_marker_serialization() {
    const WIDTH: u32 = 8;
    const HEIGHT: u32 = 8;
    let pixels = pixels(WIDTH, HEIGHT);
    let options = EncodeOptions {
        num_decomposition_levels: 1,
        reversible: true,
        write_plm: true,
        write_ppm: true,
        ..EncodeOptions::default()
    };

    let direct_session = NativeEncodeSession::try_new(NativeEncodeRetainedInput::none())
        .expect("direct packet session");
    let mut direct_accelerator = CpuOnlyJ2kEncodeStageAccelerator;
    let packetized = encode_single_tile_packets_impl(
        &pixels,
        WIDTH,
        HEIGHT,
        1,
        8,
        false,
        &options,
        BlockCoder::Part1,
        &[],
        &[],
        &direct_session,
        &mut direct_accelerator,
        (0, 0),
    )
    .expect("direct packetized tile");

    let serialized_session = NativeEncodeSession::try_new(NativeEncodeRetainedInput::none())
        .expect("single-tile serialization session");
    let mut serialized_accelerator = CpuOnlyJ2kEncodeStageAccelerator;
    let codestream = crate::j2c::encode::single_tile::encode_as_one_tile(
        &pixels,
        WIDTH,
        HEIGHT,
        1,
        8,
        false,
        &options,
        BlockCoder::Part1,
        &[],
        &[],
        &serialized_session,
        &mut serialized_accelerator,
    )
    .expect("single-tile marker serialization oracle");

    let mut reader = BitCursor::new(&codestream);
    assert_eq!(reader.take_marker().expect("SOC marker"), markers::SOC);
    let main_header = read_header(&mut reader, &DecodeSettings::default(), 0, None)
        .expect("serialized single-tile header");
    assert_eq!(main_header.packet_lengths, packetized.packet_lengths);
    assert_eq!(main_header.ppm_headers.len(), 1);
    assert!(main_header.ppm_headers[0].ends_tile_part);
    assert!(main_header.ppm_headers[0]
        .bytes
        .iter()
        .copied()
        .eq(packetized
            .separate_headers
            .iter()
            .flat_map(|main_header| main_header.iter().copied())));

    let sod = codestream
        .windows(2)
        .position(|marker| marker == [0xff, markers::SOD])
        .expect("serialized tile SOD");
    let eoc = codestream
        .windows(2)
        .rposition(|marker| marker == [0xff, markers::EOC])
        .expect("serialized tile EOC");
    assert_eq!(&codestream[sod + 2..eoc], packetized.bytes);
}

fn encode_two_tiles_with_cap(cap: usize) -> NativeEncodePipelineResult<Vec<u8>> {
    const WIDTH: u32 = 8;
    const HEIGHT: u32 = 4;
    let pixels = pixels(WIDTH, HEIGHT);
    let options = EncodeOptions {
        num_decomposition_levels: 1,
        reversible: true,
        tile_size: Some((4, 4)),
        tile_part_packet_limit: Some(1),
        write_ppt: true,
        ..EncodeOptions::default()
    };
    let session = NativeEncodeSession::try_with_cap(NativeEncodeRetainedInput::none(), cap)?;
    let mut accelerator = CpuOnlyJ2kEncodeStageAccelerator;
    encode_multitile_impl(
        &MultiTileEncodeRequest {
            pixels: &pixels,
            width: WIDTH,
            height: HEIGHT,
            num_components: 1,
            bit_depth: 8,
            signed: false,
            options: &options,
            block_coding_mode: BlockCoder::Part1,
            roi_regions: &[],
            component_sample_info: &[],
            session: &session,
            tile_width: 4,
            tile_height: 4,
        },
        &mut accelerator,
    )
}

fn cap_result(cap: usize) -> Result<bool, NativeEncodePipelineError> {
    match encode_two_tiles_with_cap(cap) {
        Ok(_) => Ok(true),
        Err(NativeEncodePipelineError::Typed(EncodeError::AllocationTooLarge { .. })) => Ok(false),
        Err(error) => Err(error),
    }
}

#[test]
fn direct_multitile_handoff_accepts_exact_peak_and_rejects_one_byte_less() {
    let mut upper = 1_024usize;
    while !cap_result(upper).expect("only the configured cap may reject discovery") {
        upper = upper.checked_mul(2).expect("small fixture peak fits usize");
    }
    let mut lower = 0usize;
    while lower + 1 < upper {
        let middle = lower + (upper - lower) / 2;
        if cap_result(middle).expect("only the configured cap may reject search") {
            upper = middle;
        } else {
            lower = middle;
        }
    }

    encode_two_tiles_with_cap(upper).expect("exact multi-tile peak");
    let error = encode_two_tiles_with_cap(upper - 1)
        .expect_err("one byte below the direct multi-tile peak must fail");
    assert!(matches!(
        error,
        NativeEncodePipelineError::Typed(EncodeError::AllocationTooLarge {
            requested,
            cap,
            ..
        }) if requested == upper && cap == upper - 1
    ));
}

#[test]
fn multi_tile_encode_preserves_samples_across_wavelet_and_block_boundaries() {
    let grids = [
        (30, 30, (15, 15), 1),
        (40, 40, (18, 18), 2),
        (301, 203, (64, 48), 1),
        (301, 203, (48, 48), 1),
        (301, 203, (96, 96), 0),
        (301, 203, (64, 64), 1),
        (301, 203, (64, 64), 5),
        (40, 40, (20, 20), 2),
        (96, 96, (48, 48), 1),
    ];
    for (width, height, tile, levels) in grids {
        for use_ht_block_coding in [false, true] {
            let options = EncodeOptions {
                reversible: true,
                num_decomposition_levels: levels,
                tile_size: Some(tile),
                use_ht_block_coding,
                ..EncodeOptions::default()
            };
            let pixels: Vec<u8> = (0..width * height * 3)
                .map(|index| u8::try_from(index * 7 % 251).expect("masked sample"))
                .collect();
            let codestream = crate::encode(&pixels, width, height, 3, 8, false, &options)
                .unwrap_or_else(|error| panic!("{width}x{height}, tile={tile:?}, levels={levels}, HT={use_ht_block_coding}: {error}"));
            let decoded = crate::Image::new(&codestream, &DecodeSettings::default())
                .and_then(|image| image.decode())
                .expect("decode multi-tile codestream");
            assert_eq!(
                decoded, pixels,
                "{width}x{height}, tiles={tile:?}, levels={levels}, HT={use_ht_block_coding}"
            );
        }
    }
}

#[test]
fn multi_tile_lossless_encode_accounts_for_high_contrast_in_any_tile() {
    // A two-pixel checkerboard makes the 5/3 low pass exceed the nominal
    // bitplane count. Only one tile needs the extra precision.
    let (width, height, tile) = (64_u32, 64_u32, 32_u32);
    for busy_tile in [(0_u32, 0_u32), (1, 0), (1, 1)] {
        let pixels: Vec<u8> = (0..height)
            .flat_map(|y| {
                (0..width).map(move |x| {
                    let lit = (x / tile, y / tile) == busy_tile && ((x / 2) ^ (y / 2)) & 1 == 0;
                    if lit {
                        255
                    } else {
                        0
                    }
                })
            })
            .collect();
        for use_ht_block_coding in [false, true] {
            let label = format!("busy tile={busy_tile:?}, HT={use_ht_block_coding}");
            let options = |tile_size| EncodeOptions {
                reversible: true,
                num_decomposition_levels: 1,
                use_ht_block_coding,
                tile_size,
                ..EncodeOptions::default()
            };
            let whole = crate::encode(&pixels, width, height, 1, 8, false, &options(None))
                .expect("a single-tile encode raises its exponents");
            let decoded = crate::Image::new(&whole, &DecodeSettings::default())
                .and_then(|image| image.decode())
                .expect("decode the single-tile codestream");
            assert_eq!(decoded, pixels, "{label}");

            let mut layout = options(Some((tile, tile)));
            if busy_tile == (1, 1) {
                layout.write_tlm = true;
                layout.write_plt = true;
                layout.tile_part_packet_limit = Some(1);
            }
            let tiled = crate::encode(&pixels, width, height, 1, 8, false, &layout)
                .unwrap_or_else(|error| panic!("{label}: {error}"));
            // Some readers ignore tile quantization overrides. The shared
            // main header must cover even the last tile.
            let mut reader = BitCursor::new(&tiled);
            assert_eq!(reader.take_marker().unwrap(), markers::SOC);
            let main_header =
                read_header(&mut reader, &DecodeSettings::default(), 0, None).unwrap();
            assert_eq!(
                main_header.components[0].quantization.guard_bits, 2,
                "{label}"
            );
            let decoded = crate::Image::new(&tiled, &DecodeSettings::default())
                .and_then(|image| image.decode())
                .unwrap_or_else(|error| panic!("{label}: {error}"));
            assert_eq!(decoded, pixels, "{label}");
        }
    }
}

#[test]
fn high_bit_multi_tile_encode_preserves_misaligned_tile_grids() {
    let samples: Vec<u8> = (0..30_u32 * 30)
        .flat_map(|index| ((index * 1_000_003) & ((1 << 29) - 1)).to_le_bytes())
        .collect();
    let plane = [crate::EncodeTypedComponentPlane {
        data: &samples,
        x_rsiz: 1,
        y_rsiz: 1,
        bit_depth: 29,
        signed: false,
    }];
    let options = |tile| EncodeOptions {
        reversible: true,
        num_decomposition_levels: 1,
        tile_size: Some(tile),
        ..EncodeOptions::default()
    };
    for tile in [(15, 15), (16, 16)] {
        let codestream = crate::encode_typed_component_planes_53(&plane, 30, 30, &options(tile))
            .expect("aligned high-bit multi-tile encode");
        let decoded = crate::Image::new(&codestream, &DecodeSettings::default())
            .and_then(|image| image.decode_native())
            .expect("decode aligned high-bit multi-tile codestream");
        assert_eq!(decoded.data, samples);
    }
}
