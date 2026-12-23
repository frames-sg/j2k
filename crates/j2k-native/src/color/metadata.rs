// SPDX-License-Identifier: MIT OR Apache-2.0

//! Container color metadata and channel-order resolution.

use alloc::vec::Vec;

use super::convert::{self, Definitions, Enumerated, Space, Specification};
use super::icc::try_clone_color_profile;
use super::ColorSpace;
use crate::headers::boxes::IccProfile;
use crate::image::DecodeOwnerBudget;
use crate::j2c::{DecodedComponentPlane, MainHeader};
use crate::jp2::cdef::{Association, ChannelDefinitionTable, ChannelKind};
use crate::jp2::colr::{self, EnumeratedColour};
use crate::jp2::Jp2BoxContents;
use crate::{
    try_reserve_decode_elements, try_resize_decode_elements, DecodeSettings, FormatError, Result,
    ValidationError, DEFAULT_MAX_DECODE_BYTES,
};

const BITS_PER_ASSOCIATION_WORD: usize = 64;

/// The color interpretation of an image's codestream components.
pub(crate) struct ResolvedColor {
    pub(crate) color_space: ColorSpace,
    pub(crate) has_alpha: bool,
    /// Whether one of the documented lenient metadata recoveries was used.
    pub(crate) used_lenient_metadata_recovery: bool,
    /// Trailing codestream components beyond the color (and alpha) channels
    /// that no channel definition describes. ISO/IEC 15444-1 I.5.3.6 leaves
    /// such components to the application; decoded output omits them.
    pub(crate) ignored_components: usize,
}

/// Resolve the color space and alpha channel of `boxes` over `header`'s
/// components. `declared_color` is whether `boxes` carry the file's own
/// color specification rather than one synthesized for a raw codestream.
pub(crate) fn resolve_alpha_and_color_space(
    boxes: &Jp2BoxContents,
    main_header: &MainHeader<'_>,
    settings: &DecodeSettings,
    retained_baseline_bytes: usize,
    declared_color: bool,
) -> Result<ResolvedColor> {
    let specification = boxes
        .primary_color_specification()
        .map(|specification| &specification.colour_space);
    let palette = boxes.palette.as_ref().map(|palette| convert::Palette {
        columns: count(palette.column_depths.len()),
        resolve: settings.resolve_palette_indices,
    });
    let retained_bytes = if palette.is_some_and(|palette| !palette.resolve) {
        0
    } else {
        crate::image::retained_container_metadata_bytes(main_header, boxes)?
            .checked_add(retained_baseline_bytes)
            .filter(|&bytes| bytes <= DEFAULT_MAX_DECODE_BYTES)
            .ok_or(ValidationError::ImageTooLarge)?
    };
    let decision = convert::decide(&convert::Header {
        components: count(main_header.components.len()),
        palette,
        specification: summary_of_specification(specification),
        declared: declared_color,
        definitions: summary_of_definitions(boxes.channel_definitions.as_ref()),
        lenient: !settings.strict,
    })
    .map_err(|_| FormatError::Unsupported)?;

    let copy = |profile| try_clone_color_profile(profile, retained_bytes);
    let color_space = match decision.space {
        Space::Gray => ColorSpace::Gray,
        Space::Rgb => ColorSpace::RGB,
        Space::Cmyk => ColorSpace::CMYK,
        Space::Romm => ColorSpace::Icc {
            profile: copy(include_bytes!("../../assets/ProPhoto-v2-micro.icc"))?,
            num_channels: decision.space.channels(),
        },
        Space::Lab => ColorSpace::Icc {
            profile: copy(include_bytes!("../../assets/LAB.icc"))?,
            num_channels: decision.space.channels(),
        },
        Space::Icc { channels } => {
            let Some(colr::ColourSpace::Icc(profile)) = specification else {
                return Err(FormatError::Unsupported.into());
            };
            ColorSpace::Icc {
                profile: copy(profile)?,
                num_channels: channels.into(),
            }
        }
        Space::Unknown { channels } => ColorSpace::Unknown {
            num_channels: channels,
        },
    };
    Ok(ResolvedColor {
        color_space,
        has_alpha: decision.alpha,
        used_lenient_metadata_recovery: decision.recovered,
        ignored_components: usize::try_from(decision.ignored)
            .map_err(|_| ValidationError::TooManyChannels)?,
    })
}

/// A number of channels. More than `u32::MAX` can't be told apart.
fn count(channels: usize) -> u32 {
    u32::try_from(channels).unwrap_or(u32::MAX)
}

fn summary_of_specification(specification: Option<&colr::ColourSpace>) -> Specification {
    match specification {
        None | Some(colr::ColourSpace::Unknown) => Specification::Unknown,
        Some(colr::ColourSpace::Icc(profile)) => Specification::Icc {
            channels: IccProfile(profile).component_count(),
        },
        Some(colr::ColourSpace::Enumerated(colour)) => Specification::Enumerated(match colour {
            EnumeratedColour::Greyscale => Enumerated::Greyscale,
            EnumeratedColour::Srgb => Enumerated::Srgb,
            EnumeratedColour::ESrgb => Enumerated::Esrgb,
            EnumeratedColour::Sycc => Enumerated::Sycc,
            EnumeratedColour::Cmyk => Enumerated::Cmyk,
            EnumeratedColour::CieLab(_) => Enumerated::Cielab,
            EnumeratedColour::RommRgb => Enumerated::RommRgb,
            EnumeratedColour::Unsupported(_) => Enumerated::Unsupported,
        }),
    }
}

fn summary_of_definitions(definitions: Option<&ChannelDefinitionTable>) -> Definitions {
    let Some(definitions) = definitions else {
        return Definitions::Absent;
    };
    let is_opacity = |kind| {
        matches!(
            kind,
            ChannelKind::Opacity | ChannelKind::PremultipliedOpacity
        )
    };
    if definitions
        .definitions
        .iter()
        .any(|definition| is_opacity(definition.kind))
    {
        Definitions::WithOpacity
    } else {
        Definitions::WithoutOpacity
    }
}

pub(crate) fn validate_and_reorder_channels(
    cdef: &ChannelDefinitionTable,
    components: &mut Vec<DecodedComponentPlane>,
    retained_image_bytes: usize,
) -> Result<()> {
    let component_count = components.len();
    if cdef.definitions.len() != component_count {
        return Err(ValidationError::InvalidChannelDefinition.into());
    }

    let word_count = component_count.div_ceil(BITS_PER_ASSOCIATION_WORD);
    let mut validation_budget =
        DecodeOwnerBudget::for_components(retained_image_bytes, components, components.capacity())?;
    validation_budget.include_elements::<u64>(word_count)?;
    let mut seen = Vec::new();
    try_resize_decode_elements(&mut seen, word_count, 0_u64)?;
    validation_budget.include_capacity_overage::<u64>(word_count, seen.capacity())?;
    for definition in &cdef.definitions {
        let index = usize::from(definition.channel);
        if index >= component_count {
            return Err(ValidationError::InvalidChannelDefinition.into());
        }
        let word = index / BITS_PER_ASSOCIATION_WORD;
        let mask = 1_u64 << (index % BITS_PER_ASSOCIATION_WORD);
        if seen[word] & mask != 0 {
            return Err(ValidationError::InvalidChannelDefinition.into());
        }
        seen[word] |= mask;
    }
    seen.fill(0);
    for definition in &cdef.definitions {
        if let Association::Colour(association) = definition.association {
            let index = usize::from(association.get() - 1);
            if index >= component_count {
                return Err(ValidationError::InvalidChannelDefinition.into());
            }
            let word = index / BITS_PER_ASSOCIATION_WORD;
            let mask = 1_u64 << (index % BITS_PER_ASSOCIATION_WORD);
            if seen[word] & mask != 0 {
                return Err(ValidationError::InvalidChannelDefinition.into());
            }
            seen[word] |= mask;
        }
    }
    drop(seen);

    let mut reorder_budget =
        DecodeOwnerBudget::for_components(retained_image_bytes, components, components.capacity())?;
    reorder_budget.include_elements::<usize>(component_count)?;
    reorder_budget.include_elements::<usize>(component_count)?;
    let mut source_order = Vec::new();
    let mut destination_by_source = Vec::new();
    try_reserve_decode_elements(&mut source_order, component_count)?;
    reorder_budget.include_capacity_overage::<usize>(component_count, source_order.capacity())?;
    try_resize_decode_elements(&mut destination_by_source, component_count, 0_usize)?;
    reorder_budget
        .include_capacity_overage::<usize>(component_count, destination_by_source.capacity())?;
    source_order.extend(0..component_count);
    source_order.sort_unstable_by_key(|&entry_idx| {
        let definition = &cdef.definitions[entry_idx];
        (
            channel_association_sort_key(definition.association),
            definition.channel,
        )
    });
    for entry_idx in &mut source_order {
        *entry_idx = usize::from(cdef.definitions[*entry_idx].channel);
    }
    for (destination, &source) in source_order.iter().enumerate() {
        destination_by_source[source] = destination;
    }
    drop(source_order);

    for source in 0..component_count {
        while destination_by_source[source] != source {
            let destination = destination_by_source[source];
            components.swap(source, destination);
            destination_by_source.swap(source, destination);
        }
    }
    Ok(())
}

/// Undo premultiplied alpha in source code values.
///
/// `components` hold the colour channels followed by one whole-image alpha,
/// all unsigned on one sampling grid. Each colour sample is divided by the
/// normalized opacity and clamped to its own range; with `sycc`, chroma is
/// associated about its mid-range zero. At zero opacity the straight colour
/// is zero, which for sYCC chroma is the mid-range value.
pub(crate) fn unassociate_alpha(
    components: &mut [DecodedComponentPlane],
    sycc: bool,
) -> Result<()> {
    let Some((alpha, colour)) = components.split_last_mut() else {
        return Err(ValidationError::InvalidChannelDefinition.into());
    };
    if alpha.sample_format.signed
        || colour.iter().any(|component| {
            component.sample_format.signed || component.samples_f32.len() != alpha.samples_f32.len()
        })
    {
        return Err(crate::DecodingError::UnsupportedFeature(
            "premultiplied alpha unassociation requires unsigned samples on one sampling grid",
        )
        .into());
    }
    let alpha_max = component_max(alpha.sample_format.bits);
    for (index, component) in colour.iter_mut().enumerate() {
        let max = component_max(component.sample_format.bits);
        // The same chroma offset the sYCC conversion subtracts.
        let zero = if sycc && index > 0 {
            component_max(component.sample_format.bits.saturating_sub(1)) + 1.0
        } else {
            0.0
        };
        for (sample, &opacity) in component
            .samples_f32
            .iter_mut()
            .zip(alpha.samples_f32.iter())
        {
            // Scale before dividing by the raw opacity, so that exact
            // half-way quotients stay exact in f32 and round as expected.
            *sample = if opacity > 0.0 {
                ((*sample - zero) * alpha_max / opacity + zero).clamp(0.0, max)
            } else {
                zero
            };
        }
        // Exact integer shadows hold the associated values; drop them.
        component.samples_i64 = None;
    }
    Ok(())
}

#[expect(
    clippy::cast_precision_loss,
    reason = "JPEG 2000 colour samples are converted in f32 like the colour transforms"
)]
fn component_max(bit_depth: u8) -> f32 {
    ((1_u64 << u32::from(bit_depth.min(63))) - 1) as f32
}

const fn channel_association_sort_key(association: Association) -> u16 {
    match association {
        Association::Colour(index) => index.get(),
        Association::WholeImage | Association::Unspecified => u16::MAX,
    }
}

#[cfg(test)]
mod tests {
    use crate::measures::SampleFormat;
    use alloc::{vec, vec::Vec};
    use core::mem::size_of;

    use super::validate_and_reorder_channels;
    use crate::image::DecodeOwnerBudget;
    use crate::j2c::DecodedComponentPlane;
    use crate::jp2::cdef::{Association, ChannelDefinition, ChannelDefinitionTable, ChannelKind};
    use crate::math::{PaddedSamples, SIMD_WIDTH};

    fn component(value: f32) -> DecodedComponentPlane {
        DecodedComponentPlane {
            samples_f32: PaddedSamples::<SIMD_WIDTH>::new(vec![value]),
            samples_i64: None,
            sample_format: SampleFormat {
                bits: 8,
                signed: false,
            },
        }
    }

    fn colour(number: u16) -> Association {
        Association::Colour(number.try_into().expect("colours count from 1"))
    }

    #[test]
    fn unassociation_divides_by_opacity_and_keeps_sycc_chroma_about_its_midpoint() {
        let first = |component: &DecodedComponentPlane| component.samples_f32.without_padding()[0];
        // Opacity 128 of 255; scaling before dividing keeps half-way values
        // exact, and over-range colour clamps to the component's range.
        let mut rgba = vec![
            component(64.0),
            component(32.0),
            component(200.0),
            component(128.0),
        ];
        super::unassociate_alpha(&mut rgba, false).unwrap();
        assert_eq!(
            rgba[..3].iter().map(first).collect::<Vec<_>>(),
            [127.5, 63.75, 255.0]
        );
        assert!(rgba[0].samples_i64.is_none());
        let mut ycc = vec![
            component(1.0),
            component(128.0),
            component(127.0),
            component(2.0),
        ];
        super::unassociate_alpha(&mut ycc, true).unwrap();
        assert_eq!(
            ycc[..3].iter().map(first).collect::<Vec<_>>(),
            [127.5, 128.0, 0.5]
        );
        // At zero opacity the straight colour is zero: black in sYCC.
        let mut clear = vec![
            component(9.0),
            component(100.0),
            component(50.0),
            component(0.0),
        ];
        super::unassociate_alpha(&mut clear, true).unwrap();
        assert_eq!(
            clear[..3].iter().map(first).collect::<Vec<_>>(),
            [0.0, 128.0, 128.0]
        );
        let mut signed = vec![component(1.0), component(2.0)];
        signed[0].sample_format.signed = true;
        assert!(super::unassociate_alpha(&mut signed, false).is_err());
    }

    #[test]
    fn channel_reorder_moves_component_owners_without_cloning_payloads() {
        let mut components = vec![component(10.0), component(20.0), component(30.0)];
        let pointers = [
            components[0].samples_f32.without_padding().as_ptr(),
            components[1].samples_f32.without_padding().as_ptr(),
            components[2].samples_f32.without_padding().as_ptr(),
        ];
        let cdef = ChannelDefinitionTable {
            definitions: vec![
                ChannelDefinition {
                    channel: 0,
                    kind: ChannelKind::Colour,
                    association: colour(2),
                },
                ChannelDefinition {
                    channel: 1,
                    kind: ChannelKind::Colour,
                    association: colour(3),
                },
                ChannelDefinition {
                    channel: 2,
                    kind: ChannelKind::Colour,
                    association: colour(1),
                },
            ],
        };

        validate_and_reorder_channels(&cdef, &mut components, 0).expect("valid channel mapping");
        assert_eq!(
            components[0].samples_f32.without_padding()[0].to_bits(),
            30.0_f32.to_bits()
        );
        assert_eq!(
            components[1].samples_f32.without_padding()[0].to_bits(),
            10.0_f32.to_bits()
        );
        assert_eq!(
            components[2].samples_f32.without_padding()[0].to_bits(),
            20.0_f32.to_bits()
        );
        assert_eq!(
            components[0].samples_f32.without_padding().as_ptr(),
            pointers[2]
        );
        assert_eq!(
            components[1].samples_f32.without_padding().as_ptr(),
            pointers[0]
        );
        assert_eq!(
            components[2].samples_f32.without_padding().as_ptr(),
            pointers[1]
        );
    }

    #[test]
    fn channel_reorder_uses_channel_indices_when_cdef_entries_are_reversed() {
        let mut components = vec![component(10.0), component(20.0), component(30.0)];
        let cdef = ChannelDefinitionTable {
            definitions: vec![
                ChannelDefinition {
                    channel: 2,
                    kind: ChannelKind::Colour,
                    association: colour(1),
                },
                ChannelDefinition {
                    channel: 1,
                    kind: ChannelKind::Colour,
                    association: colour(2),
                },
                ChannelDefinition {
                    channel: 0,
                    kind: ChannelKind::Colour,
                    association: colour(3),
                },
            ],
        };

        validate_and_reorder_channels(&cdef, &mut components, 0).expect("valid channel mapping");
        let values = components
            .iter()
            .map(|component| component.samples_f32.without_padding()[0])
            .collect::<Vec<_>>();
        assert_eq!(values, [30.0, 20.0, 10.0]);
    }

    #[test]
    fn shared_decode_budget_uses_simd_and_integer_capacities() {
        let mut integer = Vec::new();
        integer.try_reserve_exact(5).expect("test integer capacity");
        integer.push(1_i64);
        let components = vec![DecodedComponentPlane {
            samples_f32: PaddedSamples::<SIMD_WIDTH>::new(vec![1.0]),
            samples_i64: Some(integer),
            sample_format: SampleFormat {
                bits: 16,
                signed: false,
            },
        }];
        let budget = DecodeOwnerBudget::for_components(0, &components, components.capacity())
            .expect("small budget");
        assert!(
            budget.bytes()
                > size_of::<DecodedComponentPlane>() + size_of::<f32>() + size_of::<i64>()
        );
    }
}
