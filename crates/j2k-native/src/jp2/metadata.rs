// SPDX-License-Identifier: MIT OR Apache-2.0

//! Native and public JP2/JPH metadata models and conversions.

use alloc::vec::Vec;

use crate::error::Result;
use crate::headers::boxes::ImageHeader;
use crate::headers::BitDepth;
use crate::j2c::DecodedComponentPlane;

use super::allocation;
use super::cdef::{Association, ChannelDefinition, ChannelDefinitionTable, ChannelKind};
use super::cmap::{ChannelMapping, ComponentMappingTable, MappingKind};
use super::colr::{ColourSpace as NativeColorSpace, KeptColourSpecification};
use super::pclr::PaletteTable;

/// All that the boxes of a file say.
#[derive(Debug, Default)]
pub(crate) struct Jp2BoxContents {
    /// Original file type for an opened container. A raw image has synthetic boxes.
    pub(crate) file_kind: Option<super::Jp2FileKind>,
    pub(crate) image_header: Option<ImageHeader>,
    pub(crate) bits_per_component: Vec<BitDepth>,
    pub(crate) colour_specifications: Vec<KeptColourSpecification>,
    pub(crate) channel_definitions: Option<ChannelDefinitionTable>,
    pub(crate) palette: Option<PaletteTable>,
    pub(crate) component_mapping: Option<ComponentMappingTable>,
    /// The decoder synthesized this mapping for a palette without a CMAP box.
    pub(crate) mapping_implied: bool,
}

/// Borrowed box fields needed to classify a decoder's output layout.
#[doc(hidden)]
pub struct Jp2OutputMetadata<'a>(&'a Jp2BoxContents);

impl crate::Image<'_> {
    /// File brand and layout metadata, excluding a raw image's synthetic boxes.
    #[doc(hidden)]
    #[must_use]
    pub fn jp2_output_metadata(&self) -> Option<(super::Jp2FileKind, Jp2OutputMetadata<'_>)> {
        self.box_contents
            .file_kind
            .map(|kind| (kind, Jp2OutputMetadata(&self.box_contents)))
    }
}

impl Jp2OutputMetadata<'_> {
    /// Each COLR box in file order, with its value if it uses an enumeration.
    pub fn color_specifications(&self) -> impl Iterator<Item = Option<u32>> + '_ {
        self.0
            .colour_specifications
            .iter()
            .map(|spec| spec.enumerated_space)
    }

    /// Whether output needs palette, component mapping or ICC handling.
    #[must_use]
    pub fn has_mapping_or_profile(&self) -> bool {
        self.0.palette.is_some()
            || self.0.component_mapping.is_some()
            || self
                .0
                .colour_specifications
                .iter()
                .any(|spec| matches!(spec.colour_space, NativeColorSpace::Icc(_)))
    }

    /// Channel definitions in file order, without copying the CDEF box.
    pub fn channel_definitions(
        &self,
    ) -> impl ExactSizeIterator<Item = Jp2ChannelDefinition> + DoubleEndedIterator + '_ {
        self.0
            .channel_definitions
            .as_ref()
            .map_or(&[][..], |c| c.definitions.as_slice())
            .iter()
            .map(public_channel_definition)
    }
}

impl Jp2BoxContents {
    pub(crate) fn try_with_synthetic_color_specification(
        header: &crate::j2c::MainHeader<'_>,
        color_specification: KeptColourSpecification,
        retained_baseline_bytes: usize,
    ) -> Result<Self> {
        let mut retained_header_bytes =
            crate::j2c::codestream::allocation::retained_header_bytes(header)?;
        allocation::checked_add_bytes(
            &mut retained_header_bytes,
            retained_baseline_bytes,
            "retained raw-codestream parse owners",
        )?;
        let mut budget = allocation::Jp2AllocationBudget::from_live_bytes(retained_header_bytes)?;
        let mut color_specifications =
            budget.try_vec(1, "synthetic raw-codestream color specification")?;
        color_specifications.push(color_specification);
        Ok(Self {
            colour_specifications: color_specifications,
            ..Self::default()
        })
    }

    pub(crate) fn primary_color_specification(&self) -> Option<&KeptColourSpecification> {
        self.colour_specifications.first()
    }

    pub(crate) fn allocated_bytes(&self) -> Result<usize> {
        use allocation::{capacity_bytes, checked_add_bytes};

        let mut bytes =
            capacity_bytes::<BitDepth>(self.bits_per_component.capacity(), "JP2 BPCC metadata")?;
        checked_add_bytes(
            &mut bytes,
            capacity_bytes::<KeptColourSpecification>(
                self.colour_specifications.capacity(),
                "JP2 COLR metadata",
            )?,
            "JP2 metadata",
        )?;
        for color_spec in &self.colour_specifications {
            if let NativeColorSpace::Icc(profile) = &color_spec.colour_space {
                checked_add_bytes(&mut bytes, profile.capacity(), "JP2 ICC metadata")?;
            }
        }
        if let Some(palette) = &self.palette {
            checked_add_bytes(
                &mut bytes,
                capacity_bytes::<BitDepth>(
                    palette.column_depths.capacity(),
                    "JP2 palette columns",
                )?,
                "JP2 metadata",
            )?;
            checked_add_bytes(
                &mut bytes,
                capacity_bytes::<Vec<u64>>(palette.entries.capacity(), "JP2 palette rows")?,
                "JP2 metadata",
            )?;
            for row in &palette.entries {
                checked_add_bytes(
                    &mut bytes,
                    capacity_bytes::<u64>(row.capacity(), "JP2 palette entries")?,
                    "JP2 metadata",
                )?;
            }
        }
        if let Some(mapping) = &self.component_mapping {
            checked_add_bytes(
                &mut bytes,
                capacity_bytes::<ChannelMapping>(
                    mapping.mappings.capacity(),
                    "JP2 component mappings",
                )?,
                "JP2 metadata",
            )?;
        }
        if let Some(definition) = &self.channel_definitions {
            checked_add_bytes(
                &mut bytes,
                capacity_bytes::<ChannelDefinition>(
                    definition.definitions.capacity(),
                    "JP2 channel definitions",
                )?,
                "JP2 metadata",
            )?;
        }
        Ok(bytes)
    }
}

/// Parsed JP2/JPH image header metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Jp2ImageHeaderMetadata {
    /// Width from the Image Header box.
    pub width: u32,
    /// Height from the Image Header box.
    pub height: u32,
    /// Component count from the Image Header box.
    pub components: u16,
    /// Explicit bits-per-component descriptor, or `None` when BPCC is required.
    pub bits_per_component: Option<Jp2ComponentMetadata>,
}

/// Parsed component precision metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Jp2ComponentMetadata {
    /// Significant bits in this component.
    pub bit_depth: u8,
    /// Whether this component stores signed sample values.
    pub signed: bool,
}

/// JP2/JPH file-wrapper metadata parsed from the JP2 Header box.
#[derive(Debug, PartialEq, Eq)]
pub struct Jp2FileMetadata {
    /// Bits-per-component box entries, when BPCC is present.
    pub bits_per_component: Vec<Jp2ComponentMetadata>,
    /// Colour Specification boxes in file order.
    pub color_specs: Vec<Jp2ColorSpec>,
    /// Palette box metadata, when PCLR is present.
    pub palette: Option<Jp2PaletteMetadata>,
    /// Component Mapping box entries in file order.
    pub component_mappings: Vec<Jp2ComponentMapping>,
    /// Channel Definition box entries in file order.
    pub channel_definitions: Vec<Jp2ChannelDefinition>,
    /// Whether a Palette box is present.
    pub has_palette: bool,
    /// Whether a Component Mapping box is present.
    pub has_component_mapping: bool,
    /// Whether a Channel Definition box is present.
    pub has_channel_definition: bool,
}

/// Parsed JP2/JPH Colour Specification box.
#[derive(Debug, PartialEq, Eq)]
pub enum Jp2ColorSpec {
    /// Enumerated color space value from a method-1 COLR box.
    Enumerated {
        /// Raw JP2 enumerated color-space value.
        value: u32,
    },
    /// ICC profile bytes from a method-2 COLR box.
    IccProfile {
        /// ICC profile byte payload.
        profile: Vec<u8>,
    },
    /// Unknown or currently unsupported COLR method.
    Unknown {
        /// Raw COLR method byte.
        method: u8,
    },
}

/// Parsed JP2/JPH Palette box.
#[derive(Debug, PartialEq, Eq)]
pub struct Jp2PaletteMetadata {
    /// Palette column descriptors in box order.
    pub columns: Vec<Jp2PaletteColumn>,
    /// Palette entries in row-major order: entry, then column.
    pub entries: Vec<Vec<u64>>,
}

/// Parsed JP2/JPH Palette column descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Jp2PaletteColumn {
    /// Significant bits in this palette column.
    pub bit_depth: u8,
    /// Whether this palette column stores signed values.
    pub signed: bool,
}

/// Parsed JP2/JPH Component Mapping box entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Jp2ComponentMapping {
    /// Source codestream component index.
    pub component_index: u16,
    /// Mapping operation for this output channel.
    pub mapping_type: Jp2ComponentMappingType,
}

/// JP2/JPH Component Mapping operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Jp2ComponentMappingType {
    /// Directly map the codestream component.
    Direct,
    /// Map the codestream component through a palette column.
    Palette {
        /// Palette column index.
        column: u8,
    },
    /// Unknown mapping type preserved for inspection.
    Unknown {
        /// Raw mapping type value.
        value: u8,
        /// Raw palette-column byte carried by the entry.
        column: u8,
    },
}

/// Parsed JP2/JPH Channel Definition box entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Jp2ChannelDefinition {
    /// Output channel index.
    pub channel_index: u16,
    /// Channel type.
    pub channel_type: Jp2ChannelType,
    /// Channel association.
    pub association: Jp2ChannelAssociation,
}

impl Jp2ChannelDefinition {
    /// Raw CDEF channel-type value, including application-defined values.
    #[must_use]
    pub const fn channel_type_raw(&self) -> u16 {
        match self.channel_type {
            Jp2ChannelType::Color => 0,
            Jp2ChannelType::Opacity => 1,
            Jp2ChannelType::PremultipliedOpacity => 2,
            Jp2ChannelType::Unspecified => u16::MAX,
            Jp2ChannelType::Unknown { value } => value,
        }
    }

    /// Raw CDEF channel-association value, including application-defined values.
    #[must_use]
    pub const fn association_raw(&self) -> u16 {
        match self.association {
            Jp2ChannelAssociation::WholeImage => 0,
            Jp2ChannelAssociation::Color { index } => index,
            Jp2ChannelAssociation::Unspecified => u16::MAX,
        }
    }
}

/// JP2/JPH channel type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Jp2ChannelType {
    /// Color channel.
    Color,
    /// Opacity channel.
    Opacity,
    /// Premultiplied opacity channel.
    PremultipliedOpacity,
    /// Channel type is unspecified.
    Unspecified,
    /// Unknown raw channel type.
    Unknown {
        /// Raw channel type value.
        value: u16,
    },
}

/// JP2/JPH channel association.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Jp2ChannelAssociation {
    /// Applies to the whole image.
    WholeImage,
    /// Associated with a one-based color channel index from CDEF.
    Color {
        /// One-based color channel index.
        index: u16,
    },
    /// Association is unspecified.
    Unspecified,
}

pub(crate) struct DecodedImage<'components, 'boxes> {
    /// The raw decoded JPEG2000 codestream components.
    pub(crate) decoded_components: &'components mut Vec<DecodedComponentPlane>,
    /// What the boxes of the file say, or what stands in for them if there is
    /// only a codestream.
    pub(crate) boxes: &'boxes Jp2BoxContents,
}

impl crate::Image<'_> {
    /// Copy the file metadata retained by this image without reading the
    /// container again. Raw codestreams have no file metadata.
    ///
    /// # Errors
    /// Returns cancellation or an allocation error if the image and its
    /// exported metadata do not fit the operation's working allowance.
    #[doc(hidden)]
    pub fn jp2_file_metadata(
        &self,
        control: &crate::DecodeOperationControl,
    ) -> Result<Option<(super::Jp2FileKind, Jp2FileMetadata)>> {
        control.check()?;
        let Some(kind) = self.box_contents.file_kind else {
            return Ok(None);
        };
        let live = control.baseline(self.retained_planning_bytes()?)?;
        let mut budget = allocation::Jp2AllocationBudget::from_live_bytes(live)?;
        let metadata = self.box_contents.copy_file_metadata(control, &mut budget)?;
        control.check()?;
        Ok(Some((kind, metadata)))
    }
}

impl Jp2BoxContents {
    fn copy_file_metadata(
        &self,
        control: &crate::DecodeOperationControl,
        budget: &mut allocation::Jp2AllocationBudget,
    ) -> Result<Jp2FileMetadata> {
        let mut bits_per_component =
            budget.try_vec(self.bits_per_component.len(), "public JP2 BPCC metadata")?;
        bits_per_component.extend(
            self.bits_per_component
                .iter()
                .copied()
                .map(public_component_metadata),
        );

        let mut color_specs =
            budget.try_vec(self.colour_specifications.len(), "public JP2 COLR metadata")?;
        for spec in &self.colour_specifications {
            control.check()?;
            color_specs.push(match &spec.colour_space {
                NativeColorSpace::Enumerated(_) => Jp2ColorSpec::Enumerated {
                    value: spec.enumerated_space.unwrap_or(0),
                },
                NativeColorSpace::Icc(profile) => Jp2ColorSpec::IccProfile {
                    profile: budget.try_copy_bytes(profile, "public JP2 ICC profile")?,
                },
                NativeColorSpace::Unknown => Jp2ColorSpec::Unknown {
                    method: spec.method,
                },
            });
        }

        let palette = if let Some(source) = &self.palette {
            let mut columns =
                budget.try_vec(source.column_depths.len(), "public JP2 palette columns")?;
            columns.extend(source.column_depths.iter().map(|column| Jp2PaletteColumn {
                bit_depth: column.bits,
                signed: column.signed,
            }));
            let mut entries = budget.try_vec(source.entries.len(), "public JP2 palette rows")?;
            for row in &source.entries {
                control.check()?;
                let mut copied = budget.try_vec(row.len(), "public JP2 palette entries")?;
                copied.extend_from_slice(row);
                entries.push(copied);
            }
            Some(Jp2PaletteMetadata { columns, entries })
        } else {
            None
        };

        // Report only the boxes present in the file, including an explicit
        // mapping that happens to match the decoder's default.
        let mapping = self
            .component_mapping
            .as_ref()
            .filter(|_| !self.mapping_implied);
        let mut component_mappings = Vec::new();
        if let Some(mapping) = mapping {
            component_mappings =
                budget.try_vec(mapping.mappings.len(), "public JP2 component mappings")?;
            component_mappings.extend(
                mapping
                    .mappings
                    .iter()
                    .copied()
                    .map(public_component_mapping),
            );
        }
        let mut channel_definitions = Vec::new();
        if let Some(definition) = &self.channel_definitions {
            let channels = &definition.definitions;
            channel_definitions =
                budget.try_vec(channels.len(), "public JP2 channel definitions")?;
            channel_definitions.extend(channels.iter().map(public_channel_definition));
        }
        Ok(Jp2FileMetadata {
            bits_per_component,
            color_specs,
            palette,
            component_mappings,
            channel_definitions,
            has_palette: self.palette.is_some(),
            has_component_mapping: mapping.is_some(),
            has_channel_definition: self.channel_definitions.is_some(),
        })
    }
}

pub(super) fn public_image_header(header: ImageHeader) -> Jp2ImageHeaderMetadata {
    Jp2ImageHeaderMetadata {
        width: header.width,
        height: header.height,
        components: header.component_count,
        bits_per_component: header.depth.map(public_component_metadata),
    }
}

pub(super) fn public_metadata_from_boxes(boxes: Jp2BoxContents) -> Result<Jp2FileMetadata> {
    let mut budget = allocation::Jp2AllocationBudget::from_live_bytes(boxes.allocated_bytes()?)?;
    let has_palette = boxes.palette.is_some();
    let has_component_mapping = boxes.component_mapping.is_some();
    let has_channel_definition = boxes.channel_definitions.is_some();
    let Jp2BoxContents {
        image_header: _,
        file_kind: _,
        bits_per_component,
        colour_specifications: color_specifications,
        channel_definitions: channel_definition,
        palette,
        component_mapping,
        mapping_implied: _,
    } = boxes;

    Ok(Jp2FileMetadata {
        bits_per_component: public_component_metadata_list(bits_per_component, &mut budget)?,
        color_specs: public_color_specs(color_specifications, &mut budget)?,
        palette: public_palette_metadata(palette, &mut budget)?,
        component_mappings: public_component_mappings(component_mapping, &mut budget)?,
        channel_definitions: public_channel_definitions(channel_definition, &mut budget)?,
        has_palette,
        has_component_mapping,
        has_channel_definition,
    })
}

fn public_component_metadata(component: BitDepth) -> Jp2ComponentMetadata {
    Jp2ComponentMetadata {
        bit_depth: component.bits,
        signed: component.signed,
    }
}

fn public_component_metadata_list(
    components: Vec<BitDepth>,
    budget: &mut allocation::Jp2AllocationBudget,
) -> Result<Vec<Jp2ComponentMetadata>> {
    let source_capacity = components.capacity();
    let mut public = budget.try_vec(components.len(), "public JP2 BPCC metadata")?;
    for component in components {
        public.push(public_component_metadata(component));
    }
    budget.release_capacity::<BitDepth>(source_capacity)?;
    Ok(public)
}

fn public_color_specs(
    color_specs: Vec<KeptColourSpecification>,
    budget: &mut allocation::Jp2AllocationBudget,
) -> Result<Vec<Jp2ColorSpec>> {
    let source_capacity = color_specs.capacity();
    let mut public = budget.try_vec(color_specs.len(), "public JP2 COLR metadata")?;
    for color_spec in color_specs {
        public.push(public_color_spec(color_spec));
    }
    budget.release_capacity::<KeptColourSpecification>(source_capacity)?;
    Ok(public)
}

fn public_color_spec(color_spec: KeptColourSpecification) -> Jp2ColorSpec {
    match color_spec.colour_space {
        NativeColorSpace::Enumerated(_) => Jp2ColorSpec::Enumerated {
            value: color_spec.enumerated_space.unwrap_or(0),
        },
        NativeColorSpace::Icc(profile) => Jp2ColorSpec::IccProfile { profile },
        NativeColorSpace::Unknown => Jp2ColorSpec::Unknown {
            method: color_spec.method,
        },
    }
}

fn public_palette_metadata(
    palette: Option<PaletteTable>,
    budget: &mut allocation::Jp2AllocationBudget,
) -> Result<Option<Jp2PaletteMetadata>> {
    let Some(PaletteTable {
        entries,
        column_depths: columns,
    }) = palette
    else {
        return Ok(None);
    };
    let source_capacity = columns.capacity();
    let mut public_columns = budget.try_vec(columns.len(), "public JP2 palette columns")?;
    for column in columns {
        public_columns.push(Jp2PaletteColumn {
            bit_depth: column.bits,
            signed: column.signed,
        });
    }
    budget.release_capacity::<BitDepth>(source_capacity)?;
    Ok(Some(Jp2PaletteMetadata {
        columns: public_columns,
        entries,
    }))
}

fn public_component_mappings(
    mapping: Option<ComponentMappingTable>,
    budget: &mut allocation::Jp2AllocationBudget,
) -> Result<Vec<Jp2ComponentMapping>> {
    let Some(mapping) = mapping else {
        return Ok(Vec::new());
    };
    let source_capacity = mapping.mappings.capacity();
    let mut public = budget.try_vec(mapping.mappings.len(), "public JP2 component mappings")?;
    for entry in mapping.mappings {
        public.push(public_component_mapping(entry));
    }
    budget.release_capacity::<ChannelMapping>(source_capacity)?;
    Ok(public)
}

fn public_component_mapping(mapping: ChannelMapping) -> Jp2ComponentMapping {
    let column = mapping.palette_column;
    Jp2ComponentMapping {
        component_index: mapping.component,
        mapping_type: match mapping.kind {
            MappingKind::Direct => Jp2ComponentMappingType::Direct,
            MappingKind::Palette => Jp2ComponentMappingType::Palette { column },
            MappingKind::Unknown(value) => Jp2ComponentMappingType::Unknown { value, column },
        },
    }
}

fn public_channel_definitions(
    definition: Option<ChannelDefinitionTable>,
    budget: &mut allocation::Jp2AllocationBudget,
) -> Result<Vec<Jp2ChannelDefinition>> {
    let Some(definition) = definition else {
        return Ok(Vec::new());
    };
    let source_capacity = definition.definitions.capacity();
    let mut public = budget.try_vec(
        definition.definitions.len(),
        "public JP2 channel definitions",
    )?;
    for definition in definition.definitions {
        public.push(public_channel_definition(&definition));
    }
    budget.release_capacity::<ChannelDefinition>(source_capacity)?;
    Ok(public)
}

fn public_channel_definition(definition: &ChannelDefinition) -> Jp2ChannelDefinition {
    Jp2ChannelDefinition {
        channel_index: definition.channel,
        channel_type: match definition.kind {
            ChannelKind::Colour => Jp2ChannelType::Color,
            ChannelKind::Opacity => Jp2ChannelType::Opacity,
            ChannelKind::PremultipliedOpacity => Jp2ChannelType::PremultipliedOpacity,
            ChannelKind::Unspecified => Jp2ChannelType::Unspecified,
            ChannelKind::Unknown(value) => Jp2ChannelType::Unknown { value },
        },
        association: match definition.association {
            Association::WholeImage => Jp2ChannelAssociation::WholeImage,
            Association::Colour(index) => Jp2ChannelAssociation::Color { index: index.get() },
            Association::Unspecified => Jp2ChannelAssociation::Unspecified,
        },
    }
}
