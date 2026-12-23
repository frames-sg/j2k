// SPDX-License-Identifier: MIT OR Apache-2.0

//! The marker segments that the encoder's parameters ask for.

use core::num::{NonZeroU32, NonZeroU8};

use super::{CodestreamHeaderValues, TilePartData};
use crate::headers::segments::{
    CodeBlockStyle, CodingStyle, Component, Precinct, ProgressionOrder, QuantizationStyle, Rect,
    Sot, Transformation,
};
use crate::headers::writing::{
    Cap, Cod, ComponentIndex, Delimiter, Qcc, Qcd, Quantization, Rgn, Segment, Siz, Step, Tlm,
    WriteError,
};
use crate::headers::BitDepth;
use crate::j2c::capabilities::{encode_magnitude_bound, HTJ2K_PCAP_MASK, HTJ2K_RSIZ_MASK};
use crate::j2c::encode::EncodeProgressionOrder;
use crate::measures::BlockCoder;
use crate::{EncodeError, EncodeResult};

/// Pass the main header to `out`, from SOC to the last RGN. PLM, PPM and TLM
/// follow it.
pub(super) fn main_header(
    header_values: &CodestreamHeaderValues,
    step_sizes: &[(u16, u16)],
    out: &mut impl FnMut(&[u8]),
) -> EncodeResult<()> {
    let component_count = header_values.component_count;
    let component = |index| ComponentIndex {
        index,
        component_count,
    };
    Delimiter::StartOfCodestream.write(&mut *out)?;
    let components = (0..component_count).map(|index| component_size(header_values, index));
    // `Siz` takes the components as they are, so look for a fault first.
    components.clone().try_for_each(|size| size.map(drop))?;
    size(header_values, components.flatten())?.write(&mut *out)?;
    if header_values.block_coder == BlockCoder::HighThroughput {
        let capabilities = Cap {
            parts: HTJ2K_PCAP_MASK,
            words: [ht_capability_word(header_values)],
        };
        capabilities.write(&mut *out)?;
    }
    coding_style(header_values).write(&mut *out)?;
    let default = Qcd {
        quantization: quantization(header_values, step_sizes),
    };
    default.write(&mut *out)?;
    for (index, steps) in (0..component_count).zip(&header_values.step_sizes) {
        if !steps.is_empty() {
            let own = Qcc {
                component: component(index),
                quantization: quantization(header_values, steps),
            };
            own.write(&mut *out)?;
        }
    }
    for (index, &shift) in (0..component_count).zip(&header_values.roi_shifts) {
        if shift != 0 {
            let region = Rgn {
                component: component(index),
                shift,
            };
            region.write(&mut *out)?;
        }
    }
    Ok(())
}

/// The bytes that [`main_header`] gives.
pub(super) fn main_header_len(
    header_values: &CodestreamHeaderValues,
    step_sizes: &[(u16, u16)],
) -> EncodeResult<usize> {
    let mut len = 0;
    main_header(header_values, step_sizes, &mut |part| len += part.len())?;
    Ok(len)
}

/// Pass the TLM of a tile-part of `length` bytes to `out`.
pub(super) fn tile_part_length(
    tile: &TilePartData<'_>,
    length: u32,
    out: impl FnMut(&[u8]),
) -> EncodeResult<()> {
    let tile = tile.tile_index;
    Ok(Tlm { tile, length }.write(out)?)
}

/// Pass the SOT of a tile-part of `length` bytes to `out`.
pub(super) fn tile_part_start(
    tile: &TilePartData<'_>,
    length: u32,
    out: impl FnMut(&[u8]),
) -> EncodeResult<()> {
    let start = Sot {
        tile: tile.tile_index,
        length,
        part: tile.tile_part_index,
        part_count: tile.num_tile_parts,
    };
    Ok(start.write(out)?)
}

fn size<I>(header_values: &CodestreamHeaderValues, components: I) -> EncodeResult<Siz<I>> {
    // A tile without a size of its own is the whole image.
    let tile_size = |tile: u32, image: u32| {
        NonZeroU32::new(if tile == 0 { image } else { tile }).ok_or(EncodeError::InvalidInput {
            what: "image width and height must not be zero",
        })
    };
    Ok(Siz {
        capabilities: match header_values.block_coder {
            BlockCoder::Part1 => 0,
            BlockCoder::HighThroughput => HTJ2K_RSIZ_MASK,
        },
        image_area: Rect {
            x0: 0,
            y0: 0,
            x1: header_values.image_size.width,
            y1: header_values.image_size.height,
        },
        tile_size: (
            tile_size(
                header_values.tile_size.width,
                header_values.image_size.width,
            )?,
            tile_size(
                header_values.tile_size.height,
                header_values.image_size.height,
            )?,
        ),
        tile_origin: (0, 0),
        components,
    })
}

fn component_size(header_values: &CodestreamHeaderValues, index: u16) -> EncodeResult<Component> {
    let sample = header_values.sample_info_for_component(index);
    let (x, y) = header_values
        .sample_separations
        .get(usize::from(index))
        .copied()
        .unwrap_or((1, 1));
    let separation = |value| {
        NonZeroU8::new(value).ok_or(EncodeError::InvalidInput {
            what: "component sampling factors must not be zero",
        })
    };
    Ok(Component {
        depth: BitDepth {
            bits: sample.bits,
            signed: sample.signed,
        },
        separation_x: separation(x)?,
        separation_y: separation(y)?,
    })
}

fn coding_style(
    header_values: &CodestreamHeaderValues,
) -> Cod<impl Iterator<Item = Precinct> + Clone + '_> {
    let high_throughput = match header_values.block_coder {
        BlockCoder::Part1 => 0,
        BlockCoder::HighThroughput => 0x40,
    };
    Cod {
        style: CodingStyle(
            u8::from(header_values.markers.sop) << 1 | u8::from(header_values.markers.eph) << 2,
        ),
        progression: header_values.progression_order.into(),
        layers: header_values.layer_count.into(),
        component_transformation: header_values.multiple_component_transformation,
        levels: header_values.decomposition_levels,
        code_block_width_exponent: header_values.block_exponent_offsets.width.saturating_add(2),
        code_block_height_exponent: header_values
            .block_exponent_offsets
            .height
            .saturating_add(2),
        code_block_style: CodeBlockStyle(
            u8::from(header_values.terminate_every_pass) << 2 | high_throughput,
        ),
        transformation: if header_values.reversible {
            Transformation::Reversible53
        } else {
            Transformation::Irreversible97
        },
        precincts: header_values.precinct_exponents.iter().map(
            |&(width_exponent, height_exponent)| Precinct {
                width_exponent,
                height_exponent,
            },
        ),
    }
}

/// `step_sizes` as pairs of exponent and mantissa.
fn quantization<'a>(
    header_values: &CodestreamHeaderValues,
    step_sizes: &'a [(u16, u16)],
) -> Quantization<impl Iterator<Item = Step> + Clone + 'a> {
    Quantization {
        style: if header_values.reversible {
            QuantizationStyle::None
        } else {
            QuantizationStyle::Expounded
        },
        guard_bits: header_values.guard_bits,
        steps: step_sizes
            .iter()
            .map(|&(exponent, mantissa)| Step { exponent, mantissa }),
    }
}

/// `Ccap15` (T.814 A.3.3).
fn ht_capability_word(header_values: &CodestreamHeaderValues) -> u16 {
    const REGION_OF_INTEREST: u16 = 1 << 12;
    const IRREVERSIBLE: u16 = 1 << 5;

    let shift = header_values.roi_shifts.iter().copied().max();
    let shift = shift.unwrap_or(0);
    let bound = header_values.ht_magnitude_bound.unwrap_or_else(|| {
        let depth = header_values.max_component_bit_depth();
        depth.saturating_sub(1).saturating_add(shift)
    });
    let mut word = encode_magnitude_bound(bound);
    if shift != 0 {
        word |= REGION_OF_INTEREST;
    }
    if !header_values.reversible {
        word |= IRREVERSIBLE;
    }
    word
}

impl From<WriteError> for EncodeError {
    fn from(error: WriteError) -> Self {
        Self::InvalidInput {
            what: match error {
                WriteError::TooLong => "marker segment is longer than 65,535 bytes",
                WriteError::TooManyComponents => "image has more than 16,384 components",
                WriteError::Depth => "sample depth is not in 1 to 38 bits",
                WriteError::CapabilityWords => "capability words do not match the capabilities",
                WriteError::CodeBlockExponent => "code-block side is shorter than 4 samples",
                WriteError::PrecinctExponent => "precinct exponent exceeds 15",
                WriteError::GuardBits => "number of guard bits exceeds 7",
                WriteError::StepExponent => "quantization exponent exceeds five bits",
                WriteError::DerivedSteps => "derived quantization needs exactly one step size",
                WriteError::ComponentIndex => "component index exceeds the number of components",
            },
        }
    }
}

impl From<EncodeProgressionOrder> for ProgressionOrder {
    fn from(order: EncodeProgressionOrder) -> Self {
        match order {
            EncodeProgressionOrder::Lrcp => Self::Lrcp,
            EncodeProgressionOrder::Rlcp => Self::Rlcp,
            EncodeProgressionOrder::Rpcl => Self::Rpcl,
            EncodeProgressionOrder::Pcrl => Self::Pcrl,
            EncodeProgressionOrder::Cprl => Self::Cprl,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::measures::{Dimensions, SampleFormat};
    use alloc::vec;

    use super::*;

    #[test]
    fn precinct_sizes_that_do_not_fit_cod_are_an_error() {
        let header_values = CodestreamHeaderValues {
            image_size: Dimensions {
                width: 1,
                height: 1,
            },
            precinct_exponents: vec![(0, 0); usize::from(u16::MAX) - 11],
            ..Default::default()
        };
        let error = main_header_len(&header_values, &[(8, 0)]).expect_err("COD is too long");
        assert_eq!(error, WriteError::TooLong.into());
    }

    #[test]
    fn ht_capability_word_has_the_bit_planes_and_the_wavelet() {
        for (bit_depth, reversible, word) in [(11, true, 0x02), (12, true, 0x03), (12, false, 0x23)]
        {
            let header_values = CodestreamHeaderValues {
                sample_format: SampleFormat {
                    bits: bit_depth,
                    signed: false,
                },
                reversible,
                block_coder: BlockCoder::HighThroughput,
                ..Default::default()
            };
            assert_eq!(
                ht_capability_word(&header_values),
                word,
                "{bit_depth} {reversible}"
            );
        }
    }

    #[test]
    fn ht_capability_word_uses_max_component_precision() {
        let header_values = CodestreamHeaderValues {
            component_count: 2,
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
            ],
            reversible: true,
            block_coder: BlockCoder::HighThroughput,
            ..Default::default()
        };
        assert_eq!(ht_capability_word(&header_values), 0x0003);
    }
}
