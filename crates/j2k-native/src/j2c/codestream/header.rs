// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;

use super::super::DecodeSettings;
use super::auxiliary::{com_marker, crg_marker, plm_segment, ppm_marker, tlm_marker, PlmSegment};
use super::markers;
use super::size::size_marker;
use super::validation::validate;
use super::{
    coc_marker, cod_marker, marker_segment_payload, poc_marker, qcc_marker, qcd_marker, rgn_marker,
    CodingStyleComponent, CodingStyleDefault, ComponentSizeInfo, Header, PpmMarkerData,
    ProgressionChange, QuantizationInfo, SizeData,
};
use crate::error::{bail, DecodingError, MarkerError, Result, ValidationError};
use crate::j2c::capabilities::CapabilityMarkerState;
use crate::reader::BitReader;

mod allocation;
mod components;
mod ppm;
mod reduction;

use allocation::{
    try_collect_plm_packet_lengths, try_extend_progression_changes, try_none_vec,
    HeaderMarkerBudget,
};
use components::build_component_infos;
use ppm::try_flatten_ppm_packets;
pub(crate) use reduction::apply_reduction_to_size;
use reduction::apply_resolution_reduction;

pub(crate) fn read_header<'a>(
    reader: &mut BitReader<'a>,
    settings: &DecodeSettings,
    retained_baseline_bytes: usize,
    exact_reduction_levels: Option<u8>,
) -> Result<Header<'a>> {
    read_main_header_segments(reader, retained_baseline_bytes)?.into_header(
        reader,
        settings,
        exact_reduction_levels,
    )
}

/// The main-header marker segments from SIZ up to the first SOT, each read
/// by its decoder parser, before the checks that need COD and QCD.
struct MainHeaderSegments<'a> {
    size_data: SizeData,
    cod: Option<CodingStyleDefault>,
    qcd: Option<QuantizationInfo>,
    cod_components: Vec<Option<CodingStyleComponent>>,
    qcd_components: Vec<Option<QuantizationInfo>>,
    rgn_components: Vec<Option<u8>>,
    progression_changes: Vec<ProgressionChange>,
    plm_segments: Vec<PlmSegment<'a>>,
    ppm_markers: Vec<PpmMarkerData<'a>>,
    capabilities: CapabilityMarkerState<'a>,
    marker_budget: HeaderMarkerBudget,
}

#[expect(
    clippy::too_many_lines,
    reason = "the ordered JPEG 2000 state machine stays cohesive to preserve marker, packet, pass, and sample order"
)]
fn read_main_header_segments<'a>(
    reader: &mut BitReader<'a>,
    retained_baseline_bytes: usize,
) -> Result<MainHeaderSegments<'a>> {
    if reader.read_marker()? != markers::SIZ {
        bail!(MarkerError::Expected("SIZ"));
    }

    let mut marker_budget = HeaderMarkerBudget::with_retained_baseline(retained_baseline_bytes)?;
    let size_data = size_marker(reader, marker_budget.remaining_bytes())?;
    marker_budget.account_capacity::<ComponentSizeInfo>(size_data.component_sizes.capacity())?;

    let mut cod = None;
    let mut qcd = None;

    let num_components = u16::try_from(size_data.component_sizes.len())
        .map_err(|_| ValidationError::TooManyChannels)?;
    // Allocate each override table only at its first marker.
    let mut cod_components: Vec<Option<CodingStyleComponent>> = Vec::new();
    let mut qcd_components: Vec<Option<QuantizationInfo>> = Vec::new();
    let mut rgn_components: Vec<Option<u8>> = Vec::new();
    let mut progression_changes = Vec::new();
    let mut plm_segments = Vec::new();
    let mut ppm_markers = Vec::new();
    let mut capabilities = CapabilityMarkerState::default();
    loop {
        // Leave the first tile-part marker for the tile parser.
        if matches!(reader.peek_bytes(2), Some([0xff, markers::SOT])) {
            reader.check_cancelled()?;
            break;
        }
        match reader.read_marker()? {
            markers::CAP => {
                let payload =
                    marker_segment_payload(reader).ok_or(MarkerError::ParseFailure("CAP"))?;
                capabilities
                    .record_cap(payload)
                    .map_err(|error| MarkerError::ParseFailure(error.marker_label()))?;
            }
            markers::CPF => {
                let payload =
                    marker_segment_payload(reader).ok_or(MarkerError::ParseFailure("CPF"))?;
                capabilities
                    .record_cpf(payload)
                    .map_err(|error| MarkerError::ParseFailure(error.marker_label()))?;
            }
            markers::COD => {
                let replacement = cod_marker(reader)?;
                let old_count = cod.as_ref().map_or(0, |current: &CodingStyleDefault| {
                    current
                        .component_parameters
                        .parameters
                        .precinct_exponents
                        .capacity()
                });
                let new_count = replacement
                    .component_parameters
                    .parameters
                    .precinct_exponents
                    .capacity();
                marker_budget.account_capacity::<(u8, u8)>(new_count)?;
                cod = Some(replacement);
                marker_budget.release_capacity::<(u8, u8)>(old_count)?;
            }
            markers::COC => {
                let (component_index, coc) = coc_marker(reader, num_components)?;
                if cod_components.is_empty() {
                    cod_components = try_none_vec(usize::from(num_components), &mut marker_budget)?;
                }
                let slot = cod_components
                    .get_mut(component_index as usize)
                    .ok_or(MarkerError::ParseFailure("COC"))?;
                let old_count = slot.as_ref().map_or(0, |current| {
                    current.parameters.precinct_exponents.capacity()
                });
                marker_budget
                    .account_capacity::<(u8, u8)>(coc.parameters.precinct_exponents.capacity())?;
                *slot = Some(coc);
                marker_budget.release_capacity::<(u8, u8)>(old_count)?;
            }
            markers::QCD => {
                let replacement = qcd_marker(reader)?;
                let old_count = qcd.as_ref().map_or(0, |current: &super::QuantizationInfo| {
                    current.step_sizes.capacity()
                });
                marker_budget
                    .account_capacity::<super::StepSize>(replacement.step_sizes.capacity())?;
                qcd = Some(replacement);
                marker_budget.release_capacity::<super::StepSize>(old_count)?;
            }
            markers::QCC => {
                let (component_index, qcc) = qcc_marker(reader, num_components)?;
                if qcd_components.is_empty() {
                    qcd_components = try_none_vec(usize::from(num_components), &mut marker_budget)?;
                }
                let slot = qcd_components
                    .get_mut(component_index as usize)
                    .ok_or(MarkerError::ParseFailure("QCC"))?;
                let old_count = slot
                    .as_ref()
                    .map_or(0, |current| current.step_sizes.capacity());
                marker_budget.account_capacity::<super::StepSize>(qcc.step_sizes.capacity())?;
                *slot = Some(qcc);
                marker_budget.release_capacity::<super::StepSize>(old_count)?;
            }
            markers::POC => {
                // POC may precede COD. Its entries carry their own layer bounds.
                let changes =
                    poc_marker(reader, num_components, marker_budget.remaining_bytes() / 2)?;
                try_extend_progression_changes(
                    &mut progression_changes,
                    changes,
                    &mut marker_budget,
                )?;
            }
            markers::RGN => {
                let rgn =
                    rgn_marker(reader, num_components).ok_or(MarkerError::ParseFailure("RGN"))?;
                if rgn.style != 0 {
                    bail!(DecodingError::UnsupportedFeature("explicit ROI coding"));
                }
                if rgn_components.is_empty() {
                    rgn_components = try_none_vec(usize::from(num_components), &mut marker_budget)?;
                }
                *rgn_components
                    .get_mut(rgn.component_index as usize)
                    .ok_or(MarkerError::ParseFailure("RGN"))? = Some(rgn.shift);
            }
            markers::TLM => {
                tlm_marker(reader).ok_or(MarkerError::ParseFailure("TLM"))?;
            }
            markers::PLM => {
                marker_budget.try_reserve_segment(&mut plm_segments, "PLM")?;
                plm_segments.push(plm_segment(reader)?);
            }
            markers::COM => {
                com_marker(reader).ok_or(MarkerError::ParseFailure("COM"))?;
            }
            markers::PPM => {
                marker_budget.try_reserve_segment(&mut ppm_markers, "PPM")?;
                ppm_markers.push(ppm_marker(reader)?);
            }
            markers::CRG => {
                crg_marker(reader, num_components).ok_or(MarkerError::ParseFailure("CRG"))?;
            }
            // Reserved markers have no segment parameters.
            0x30..=0x3F => {}
            _ => {
                bail!(MarkerError::Unsupported);
            }
        }
    }

    Ok(MainHeaderSegments {
        size_data,
        cod,
        qcd,
        cod_components,
        qcd_components,
        rgn_components,
        progression_changes,
        plm_segments,
        ppm_markers,
        capabilities,
        marker_budget,
    })
}

impl<'a> MainHeaderSegments<'a> {
    fn into_header(
        self,
        tile_parts: &BitReader<'_>,
        settings: &DecodeSettings,
        exact_reduction_levels: Option<u8>,
    ) -> Result<Header<'a>> {
        let Self {
            mut size_data,
            cod,
            qcd,
            cod_components,
            qcd_components,
            rgn_components,
            progression_changes,
            plm_segments,
            ppm_markers,
            capabilities,
            mut marker_budget,
        } = self;
        let cod = cod.ok_or(MarkerError::Missing("COD"))?;
        let qcd = qcd.ok_or(MarkerError::Missing("QCD"))?;
        capabilities
            .validate_rsiz(size_data.decoder_capabilities)
            .map_err(|error| MarkerError::ParseFailure(error.marker_label()))?;

        let component_infos = build_component_infos(
            &size_data.component_sizes,
            &cod_components,
            &qcd_components,
            &rgn_components,
            &cod,
            &qcd,
            &mut marker_budget,
        )?;

        let skipped_resolution_levels = apply_resolution_reduction(
            &mut size_data,
            &component_infos,
            settings,
            exact_reduction_levels,
        )?;

        let header = Header {
            planning_tiles: None,
            declares_part15: capabilities.high_throughput(),
            size_data,
            global_coding_style: cod,
            component_infos,
            progression_changes,
            plm_packet_lengths: try_collect_plm_packet_lengths(
                plm_segments,
                tile_parts,
                &mut marker_budget,
            )?,
            ppm_packets: try_flatten_ppm_packets(ppm_markers, &mut marker_budget)?,
            skipped_resolution_levels,
            strict: settings.strict,
            partial: settings.partial_codestream,
        };

        validate(&header)?;

        Ok(header)
    }
}
