// SPDX-License-Identifier: MIT OR Apache-2.0

//! Puts a codestream together: the main header, then each tile-part with its
//! own header (T.800 Annex A).

use alloc::vec::Vec;

use super::codestream::markers;
use super::encode::EncodeProgressionOrder;

mod accounting;
pub(crate) use self::accounting::AccountedCodestream;
use self::accounting::{codestream_tiles_output_len, tile_part_len};
mod main_header;
use self::main_header::{main_header, tile_part_length, tile_part_start};
mod packet_markers;
pub(crate) use self::packet_markers::ppt_marker_bytes;
use self::packet_markers::{
    write_plm_markers, write_plt_markers, write_ppm_markers, write_ppt_markers,
};
#[cfg(test)]
use self::packet_markers::{PACKET_HEADER_MARKER_PAYLOAD_LIMIT, PPM_PACKET_HEADER_LIMIT};
use super::encode::allocation::host_allocation_failed;
use crate::headers::writing::{Delimiter, Segment};
use crate::measures::{BlockCoder, Dimensions, SampleFormat, SizeExponents};
use crate::{EncodeError, EncodeResult};

/// Which of the optional markers the encoder writes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "every marker can be asked for by itself"
)]
pub(crate) struct OptionalMarkers {
    pub(crate) tlm: bool,
    pub(crate) plt: bool,
    pub(crate) plm: bool,
    pub(crate) ppm: bool,
    pub(crate) ppt: bool,
    pub(crate) sop: bool,
    pub(crate) eph: bool,
}

/// What the headers of the codestream to write say.
#[derive(Debug)]
pub(crate) struct CodestreamHeaderValues {
    pub(crate) image_size: Dimensions,
    pub(crate) tile_size: Dimensions,
    pub(crate) component_count: u16,
    /// Of all components, unless `component_formats` is filled.
    pub(crate) sample_format: SampleFormat,
    /// One for each component if they differ, else empty.
    pub(crate) component_formats: Vec<SampleFormat>,
    /// (exponent, mantissa) of each sub-band, for each component.
    pub(crate) step_sizes: Vec<Vec<(u16, u16)>>,
    pub(crate) decomposition_levels: u8,
    /// Whether the 5-3 transformation is used.
    pub(crate) reversible: bool,
    /// Code-block size as COD writes it: xcb - 2 and ycb - 2.
    pub(crate) block_exponent_offsets: SizeExponents,
    pub(crate) layer_count: u8,
    pub(crate) multiple_component_transformation: bool,
    pub(crate) guard_bits: u8,
    pub(crate) block_coder: BlockCoder,
    /// Magnitude bound for CAP, if CAP is needed.
    pub(crate) ht_magnitude_bound: Option<u8>,
    pub(crate) progression_order: EncodeProgressionOrder,
    pub(crate) markers: OptionalMarkers,
    /// Whether every coding pass ends its codeword segment.
    pub(crate) terminate_every_pass: bool,
    /// (`XRsiz`, `YRsiz`) of each component.
    pub(crate) sample_separations: Vec<(u8, u8)>,
    /// Region-of-interest shift of each component.
    pub(crate) roi_shifts: Vec<u8>,
    /// (`PPx`, `PPy`) of each resolution level, the lowest first.
    pub(crate) precinct_exponents: Vec<(u8, u8)>,
}

j2k_types::assert_move_only!(CodestreamHeaderValues);

impl Default for CodestreamHeaderValues {
    fn default() -> Self {
        Self {
            image_size: Dimensions {
                width: 0,
                height: 0,
            },
            tile_size: Dimensions {
                width: 0,
                height: 0,
            },
            component_count: 1,
            sample_format: SampleFormat {
                bits: 8,
                signed: false,
            },
            component_formats: Vec::new(),
            step_sizes: Vec::new(),
            decomposition_levels: 5,
            reversible: true,
            block_exponent_offsets: SizeExponents {
                width: 4,
                height: 4,
            },
            layer_count: 1,
            multiple_component_transformation: false,
            guard_bits: 1,
            block_coder: BlockCoder::Part1,
            ht_magnitude_bound: None,
            progression_order: EncodeProgressionOrder::Lrcp,
            markers: OptionalMarkers::default(),
            terminate_every_pass: false,
            sample_separations: Vec::new(),
            roi_shifts: Vec::new(),
            precinct_exponents: Vec::new(),
        }
    }
}

impl CodestreamHeaderValues {
    fn sample_info_for_component(&self, component_index: u16) -> SampleFormat {
        self.component_formats
            .get(usize::from(component_index))
            .copied()
            .unwrap_or(SampleFormat {
                bits: self.sample_format.bits,
                signed: self.sample_format.signed,
            })
    }

    fn max_component_bit_depth(&self) -> u8 {
        (0..self.component_count)
            .map(|component_index| self.sample_info_for_component(component_index).bits)
            .max()
            .unwrap_or(self.sample_format.bits)
    }
}

pub(crate) struct TilePartData<'a> {
    pub(crate) tile_index: u16,
    pub(crate) tile_part_index: u8,
    pub(crate) num_tile_parts: u8,
    pub(crate) data: &'a [u8],
    pub(crate) packet_lengths: &'a [u32],
    pub(crate) packet_headers: &'a [Vec<u8>],
}

/// Write one tile while reporting the peak of writer-owned heap capacities.
/// Borrowed parameters, quantization values, and tile bytes are intentionally
/// excluded so the calling encode session can count each retained owner once.
/// The peak check runs before reservation and again with allocator-returned
/// capacity before marker writing starts.
pub(crate) fn write_codestream_accounted_with_peak_check(
    header_values: &CodestreamHeaderValues,
    tile_data: &[u8],
    quantization_step_sizes: &[(u16, u16)],
    check_writer_peak: impl FnMut(usize) -> EncodeResult<()>,
) -> EncodeResult<AccountedCodestream> {
    let tile = TilePartData {
        tile_index: 0,
        tile_part_index: 0,
        num_tile_parts: 1,
        data: tile_data,
        packet_lengths: &[],
        packet_headers: &[],
    };
    write_codestream_tiles_accounted_with_peak_check(
        header_values,
        &[tile],
        quantization_step_sizes,
        check_writer_peak,
    )
}

/// A codestream of one tile without packet lengths, for tests that compare
/// other ways to it.
#[cfg(test)]
pub(crate) fn single_tile_codestream(
    header_values: &CodestreamHeaderValues,
    tile_data: &[u8],
    quantization_step_sizes: &[(u16, u16)],
) -> EncodeResult<Vec<u8>> {
    write_codestream_accounted_with_peak_check(
        header_values,
        tile_data,
        quantization_step_sizes,
        |_| Ok(()),
    )
    .map(|written| written.codestream)
}

/// Write any number of tile-parts under one pre-allocation and
/// allocator-returned writer peak contract.
pub(crate) fn write_codestream_tiles_accounted_with_peak_check(
    header_values: &CodestreamHeaderValues,
    tiles: &[TilePartData<'_>],
    quantization_step_sizes: &[(u16, u16)],
    mut check_writer_peak: impl FnMut(usize) -> EncodeResult<()>,
) -> EncodeResult<AccountedCodestream> {
    let output_len = codestream_tiles_output_len(header_values, tiles, quantization_step_sizes)?;
    check_writer_peak(output_len)?;
    #[cfg(feature = "parallel")]
    if tiles.len() == 1
        && tiles[0].data.len() >= (4 << 20)
        && rayon::current_num_threads() > 1
        && crate::fresh_decode_buffers_come_zeroed()
    {
        return write_single_tile_codestream_parallel(
            header_values,
            tiles,
            quantization_step_sizes,
            output_len,
            check_writer_peak,
        );
    }
    let mut out = Vec::new();
    out.try_reserve_exact(output_len)
        .map_err(|_| host_allocation_failed("codestream output", output_len))?;
    let output_capacity = out.capacity();
    check_writer_peak(output_capacity)?;

    write_main_header(&mut out, header_values, tiles, quantization_step_sizes)?;
    for tile in tiles {
        write_tile_part_header(&mut out, header_values, tile)?;
        out.extend_from_slice(tile.data);
    }
    Delimiter::EndOfCodestream.write(|part| out.extend_from_slice(part))?;
    if out.len() != output_len || out.capacity() != output_capacity {
        return Err(EncodeError::InternalInvariant {
            what: "accounted codestream length changed after exact preflight",
        });
    }
    Ok(AccountedCodestream {
        codestream: out,
        writer_peak_bytes: output_capacity,
    })
}

#[cfg(feature = "parallel")]
fn write_single_tile_codestream_parallel(
    header_values: &CodestreamHeaderValues,
    tiles: &[TilePartData<'_>],
    quantization_step_sizes: &[(u16, u16)],
    output_len: usize,
    mut check_writer_peak: impl FnMut(usize) -> EncodeResult<()>,
) -> EncodeResult<AccountedCodestream> {
    use rayon::prelude::*;

    let tile = &tiles[0];
    let prefix_len = output_len - tile.data.len() - 2;
    let mut main_header = Vec::new();
    main_header
        .try_reserve_exact(prefix_len)
        .map_err(|_| host_allocation_failed("codestream header", prefix_len))?;
    write_main_header(
        &mut main_header,
        header_values,
        tiles,
        quantization_step_sizes,
    )?;
    write_tile_part_header(&mut main_header, header_values, tile)?;
    if main_header.len() != prefix_len {
        return Err(EncodeError::InternalInvariant {
            what: "accounted codestream length changed after exact preflight",
        });
    }
    let mut out = bytemuck::allocation::try_zeroed_vec::<u8>(output_len)
        .map_err(|()| host_allocation_failed("codestream output", output_len))?;
    let output_capacity = out.capacity();
    check_writer_peak(output_capacity)?;
    out[..prefix_len].copy_from_slice(&main_header);
    let body = &mut out[prefix_len..prefix_len + tile.data.len()];
    let chunk = tile
        .data
        .len()
        .div_ceil(rayon::current_num_threads().max(1))
        .max(256 * 1024);
    body.par_chunks_mut(chunk)
        .zip(tile.data.par_chunks(chunk))
        .for_each(|(dst, src)| dst.copy_from_slice(src));
    let mut end = &mut out[output_len - 2..];
    Delimiter::EndOfCodestream.write(|part| {
        let (now, later) = core::mem::take(&mut end).split_at_mut(part.len());
        now.copy_from_slice(part);
        end = later;
    })?;
    Ok(AccountedCodestream {
        codestream: out,
        writer_peak_bytes: output_capacity,
    })
}

/// Write everything before the first tile-part.
fn write_main_header(
    out: &mut Vec<u8>,
    header_values: &CodestreamHeaderValues,
    tiles: &[TilePartData<'_>],
    quantization_step_sizes: &[(u16, u16)],
) -> EncodeResult<()> {
    main_header(header_values, quantization_step_sizes, &mut |part| {
        out.extend_from_slice(part);
    })?;
    if header_values.markers.plm {
        write_plm_markers(out, tiles)?;
    }
    if header_values.markers.ppm {
        write_ppm_markers(out, tiles)?;
    }
    if header_values.markers.tlm {
        for tile in tiles {
            let length = tile_part_len(header_values, tile)?;
            tile_part_length(tile, length, |part| out.extend_from_slice(part))?;
        }
    }
    Ok(())
}

/// Write everything of a tile-part before its data.
fn write_tile_part_header(
    out: &mut Vec<u8>,
    header_values: &CodestreamHeaderValues,
    tile: &TilePartData<'_>,
) -> EncodeResult<()> {
    let length = tile_part_len(header_values, tile)?;
    tile_part_start(tile, length, |part| out.extend_from_slice(part))?;
    if header_values.markers.plt {
        write_plt_markers(out, tile.packet_lengths)?;
    }
    if header_values.markers.ppt {
        write_ppt_markers(out, tile.packet_headers)?;
    }
    Ok(Delimiter::StartOfData.write(|part| out.extend_from_slice(part))?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::headers::writing::WriteError;
    use alloc::{vec, vec::Vec};

    fn find_marker_offset(codestream: &[u8], marker: u8) -> Option<usize> {
        marker_offsets(codestream, marker).first().copied()
    }

    /// What the first segment of `marker` has after its length.
    fn segment(codestream: &[u8], marker: u8) -> &[u8] {
        let offset = find_marker_offset(codestream, marker).expect("the segment");
        let end = offset + 2 + usize::from(marker_length(codestream, offset));
        &codestream[offset + 4..end]
    }

    #[test]
    fn codestreams_have_what_the_parameters_say() {
        for (size, components, levels, use_mct) in [(8_u32, 1_u16, 1_u8, false), (16, 3, 2, true)] {
            let header_values = CodestreamHeaderValues {
                image_size: Dimensions {
                    width: size,
                    height: size,
                },
                component_count: components,
                sample_format: SampleFormat {
                    bits: 8,
                    signed: false,
                },
                decomposition_levels: levels,
                reversible: true,
                multiple_component_transformation: use_mct,
                layer_count: 1,
                ..Default::default()
            };
            let steps = vec![(9, 0); 3 * usize::from(levels) + 1];
            let codestream =
                single_tile_codestream(&header_values, &[0; 50], &steps).expect("valid parameters");

            assert!(codestream.starts_with(&[0xFF, markers::SOC, 0xFF, markers::SIZ]));
            assert!(codestream.ends_with(&[0xFF, markers::EOC]));
            let siz = segment(&codestream, markers::SIZ);
            assert_eq!(siz.len(), 36 + 3 * usize::from(components));
            assert_eq!(siz[..2], [0, 0], "Rsiz");
            assert_eq!(siz[2..6], size.to_be_bytes());
            assert_eq!(siz[6..10], size.to_be_bytes());
            assert_eq!(siz[34..36], components.to_be_bytes());
            assert!(siz[36..].chunks(3).all(|component| component == [7, 1, 1]));
            let cod = segment(&codestream, markers::COD);
            assert_eq!(cod[2..4], [0, 1], "layers");
            assert_eq!(cod[4..6], [u8::from(use_mct), levels]);
            assert_eq!(cod[8..10], [0, 1], "Part 1 blocks, 5/3 wavelet");
            assert_eq!(segment(&codestream, markers::QCD).len(), 1 + steps.len());
        }
    }

    #[test]
    fn reversible_quantization_errors_are_returned() {
        let header_values = CodestreamHeaderValues {
            image_size: Dimensions {
                width: 1,
                height: 1,
            },
            reversible: true,
            ..Default::default()
        };

        assert_eq!(
            single_tile_codestream(&header_values, &[], &[(32, 0)]),
            Err(WriteError::StepExponent.into())
        );

        let oversized_steps = vec![(1, 0); usize::from(u16::MAX)];
        assert_eq!(
            single_tile_codestream(&header_values, &[], &oversized_steps),
            Err(WriteError::TooLong.into())
        );
    }

    #[test]
    fn component_quantization_errors_are_returned() {
        let header_values = CodestreamHeaderValues {
            image_size: Dimensions {
                width: 1,
                height: 1,
            },
            reversible: true,
            step_sizes: vec![vec![(32, 0)]],
            ..Default::default()
        };

        assert_eq!(
            single_tile_codestream(&header_values, &[], &[(1, 0)]),
            Err(WriteError::StepExponent.into())
        );
    }

    #[test]
    fn write_siz_marker_uses_per_component_sample_info() {
        let header_values = CodestreamHeaderValues {
            image_size: Dimensions {
                width: 4,
                height: 4,
            },
            component_count: 3,
            sample_format: SampleFormat {
                bits: 8,
                signed: false,
            },
            component_formats: vec![
                SampleFormat {
                    bits: 8,
                    signed: false,
                },
                SampleFormat {
                    bits: 12,
                    signed: true,
                },
                SampleFormat {
                    bits: 38,
                    signed: false,
                },
            ],
            sample_separations: vec![(1, 1), (2, 1), (1, 2)],
            decomposition_levels: 0,
            reversible: true,
            layer_count: 1,
            ..Default::default()
        };

        let codestream =
            single_tile_codestream(&header_values, &[0], &[(8, 0)]).expect("valid test codestream");
        let siz_offset = find_marker_offset(&codestream, markers::SIZ).expect("SIZ marker");
        let component_base = siz_offset + 40;
        assert_eq!(
            &codestream[component_base..component_base + 9],
            &[7, 1, 1, 0x8B, 2, 1, 37, 1, 2,]
        );
    }

    #[test]
    fn write_qcc_marker_for_component_quantization_override() {
        let header_values = CodestreamHeaderValues {
            image_size: Dimensions {
                width: 4,
                height: 4,
            },
            component_count: 2,
            sample_format: SampleFormat {
                bits: 8,
                signed: false,
            },
            step_sizes: vec![Vec::new(), vec![(12, 0), (11, 0)]],
            decomposition_levels: 0,
            reversible: true,
            layer_count: 1,
            ..Default::default()
        };

        let codestream = single_tile_codestream(&header_values, &[0], &[(8, 0), (7, 0)])
            .expect("valid test codestream");
        let qcc_offset = find_marker_offset(&codestream, markers::QCC).expect("QCC marker");
        assert_eq!(
            &codestream[qcc_offset..qcc_offset + 8],
            &[0xFF, markers::QCC, 0x00, 0x06, 0x01, 0x20, 0x60, 0x58]
        );
    }

    #[test]
    fn written_qcc_marker_overrides_component_quantization_on_parse() {
        let header_values = CodestreamHeaderValues {
            image_size: Dimensions {
                width: 4,
                height: 4,
            },
            component_count: 2,
            sample_format: SampleFormat {
                bits: 8,
                signed: false,
            },
            step_sizes: vec![Vec::new(), vec![(12, 0)]],
            decomposition_levels: 0,
            reversible: true,
            layer_count: 1,
            ..Default::default()
        };

        let codestream =
            single_tile_codestream(&header_values, &[0], &[(8, 0)]).expect("valid test codestream");
        let parsed = crate::j2c::open_codestream(&codestream, &crate::DecodeSettings::default())
            .expect("parse written codestream");
        assert_eq!(
            parsed.main_header.components[0].quantization.step_sizes[0].exponent,
            8
        );
        assert_eq!(
            parsed.main_header.components[1].quantization.step_sizes[0].exponent,
            12
        );
    }

    #[test]
    fn ppm_marker_writer_splits_at_packet_header_boundaries() {
        let headers = vec![
            vec![0x11; PPM_PACKET_HEADER_LIMIT],
            vec![0x22; 1],
            vec![0x33; 4],
        ];
        let mut out = Vec::new();
        let tile = TilePartData {
            tile_index: 0,
            tile_part_index: 0,
            num_tile_parts: 1,
            data: &[],
            packet_lengths: &[],
            packet_headers: &headers,
        };

        write_ppm_markers(&mut out, &[tile]).expect("valid PPM markers");

        let offsets = marker_offsets(&out, markers::PPM);
        assert_eq!(offsets.len(), 2);
        assert_eq!(marker_length(&out, offsets[0]), u16::MAX);
        assert_eq!(out[offsets[0] + 4], 0);
        assert_eq!(out[offsets[1] + 4], 1);
        assert_eq!(marker_length(&out, offsets[1]), 8);
        assert_eq!(
            &out[offsets[0] + 5..offsets[0] + 9],
            &u32::try_from(PPM_PACKET_HEADER_LIMIT + 5)
                .unwrap()
                .to_be_bytes()
        );
        assert_eq!(
            &out[offsets[1] + 5..offsets[1] + 10],
            &[0x22, 0x33, 0x33, 0x33, 0x33]
        );
    }

    #[test]
    fn ppt_segments_end_with_a_completed_packet_header() {
        // The second header would still fit the first segment in part.
        let headers = vec![
            vec![0x44; PACKET_HEADER_MARKER_PAYLOAD_LIMIT - 3],
            vec![0x55; 4],
            vec![0x66; PACKET_HEADER_MARKER_PAYLOAD_LIMIT - 4],
            vec![0x77; 1],
        ];
        let mut out = Vec::new();

        write_ppt_markers(&mut out, &headers).expect("valid PPT markers");

        let mut expected = Vec::new();
        for (index, (length, held)) in [
            (u16::MAX - 3, &headers[..1]),
            (u16::MAX, &headers[1..3]),
            (4, &headers[3..]),
        ]
        .into_iter()
        .enumerate()
        {
            expected.extend_from_slice(&[0xFF, markers::PPT]);
            expected.extend_from_slice(&length.to_be_bytes());
            expected.push(u8::try_from(index).expect("small index"));
            expected.extend(held.iter().flatten());
        }
        assert!(out == expected, "segments split between headers");
        assert_eq!(ppt_marker_bytes(&headers).expect("PPT size"), out.len());
    }

    #[test]
    fn ppt_refuses_headers_that_its_segments_cannot_hold() {
        let too_long = vec![vec![0x44; PACKET_HEADER_MARKER_PAYLOAD_LIMIT + 1]];
        // Two of these never fit one segment, so each takes one of its own.
        let half = vec![0x44; PACKET_HEADER_MARKER_PAYLOAD_LIMIT / 2 + 1];
        let too_many = vec![half.clone(); 257];
        for headers in [&too_long, &too_many] {
            let mut out = Vec::new();
            assert!(matches!(
                write_ppt_markers(&mut out, headers),
                Err(EncodeError::Unsupported { .. })
            ));
            assert_eq!(out, [0_u8; 0]);
        }
        write_ppt_markers(&mut Vec::new(), &vec![half; 256]).expect("256 segments");
    }

    #[test]
    fn htj2k_codestreams_say_so_in_three_segments() {
        let header_values = CodestreamHeaderValues {
            image_size: Dimensions {
                width: 3,
                height: 5,
            },
            component_count: 1,
            sample_format: SampleFormat {
                bits: 12,
                signed: false,
            },
            decomposition_levels: 1,
            reversible: true,
            layer_count: 1,
            block_coder: BlockCoder::HighThroughput,
            ..Default::default()
        };
        let steps = [(12, 0), (13, 0), (13, 0), (14, 0)];
        let codestream =
            single_tile_codestream(&header_values, &[0], &steps).expect("valid parameters");

        let rsiz = crate::j2c::capabilities::HTJ2K_RSIZ_MASK.to_be_bytes();
        assert_eq!(segment(&codestream, markers::SIZ)[..2], rsiz);
        // Part 15 and its capability word
        assert_eq!(segment(&codestream, markers::CAP), [0, 2, 0, 0, 0, 3]);
        assert_eq!(segment(&codestream, markers::COD)[8], 0x40);
        // A profile is optional.
        assert_eq!(find_marker_offset(&codestream, markers::CPF), None);
    }

    fn marker_offsets(codestream: &[u8], marker: u8) -> Vec<usize> {
        codestream
            .windows(2)
            .enumerate()
            .filter_map(|(idx, window)| (window == [0xFF, marker]).then_some(idx))
            .collect()
    }

    fn marker_length(codestream: &[u8], offset: usize) -> u16 {
        u16::from_be_bytes([codestream[offset + 2], codestream[offset + 3]])
    }
}
