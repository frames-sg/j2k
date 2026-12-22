// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;

use super::super::DecodeSettings;
use super::auxiliary::{
    com_marker, count_plm_packet_lengths, crg_marker, plm_segment, ppm_marker, tlm_marker,
    PlmSegment,
};
use super::markers;
use super::progression::check_poc_marker;
use super::size::size_marker;
use super::validation::{check_step_sizes, validate};
use super::{
    coc_marker, cod_marker, marker_segment_payload, poc_marker, qcc_marker, qcd_marker, rgn_marker,
    CodingStyleComponent, CodingStyleDefault, CodingStyleParameters, ComponentSizeInfo, Header,
    PpmMarkerData, ProgressionChange, QuantizationInfo, SegmentFailure, SizeData,
};
use crate::error::{bail, DecodeError, DecodingError, MarkerError, Result, ValidationError};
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
use components::{build_component_infos, component_coding_source};
use ppm::{check_ppm_markers, try_flatten_ppm_packets};
pub(crate) use reduction::apply_reduction_to_size;
use reduction::apply_resolution_reduction;

pub(crate) fn read_header<'a>(
    reader: &mut BitReader<'a>,
    settings: &DecodeSettings,
    retained_baseline_bytes: usize,
    exact_reduction_levels: Option<u8>,
) -> Result<Header<'a>> {
    read_main_header_segments(
        reader,
        retained_baseline_bytes,
        &mut MainHeaderPosition::default(),
        MainHeaderUse::Decode,
    )?
    .into_header(reader, settings, exact_reduction_levels)
}

/// What a main-header walk is for, and so what it keeps of the segments it
/// reads. Both read and reject the same segments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MainHeaderUse {
    /// Decoding, which keeps every segment it needs.
    Decode,
    /// Inspection, which keeps SIZ, COD, COC, QCD, QCC and RGN, bounded by
    /// the component count, and the PLM and PPM segments, at most 256 of
    /// each, as slices of the input, which it checks without building
    /// decoding's indexes of their contents. It reads POC segments without
    /// keeping them.
    Inspect,
}

/// Zplm and Zppm are one byte, so a main header holds at most 256 PLM and
/// 256 PPM segments (ITU-T T.800 A.7.2, A.7.4). A 257th of either is a
/// malformed header.
const MAX_SEGMENTS_OF_A_SERIES: usize = 256;

/// Where a main-header walk is: the marker it is at, once read, and that
/// marker's offset. After a failed walk it names the segment that failed.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MainHeaderPosition {
    pub(crate) marker: Option<u8>,
    pub(crate) marker_offset: usize,
}

impl MainHeaderPosition {
    fn enter(&mut self, reader: &BitReader<'_>) {
        self.marker = None;
        self.marker_offset = reader.offset();
    }
}

/// The main-header marker segments from SIZ up to the first SOT, each read
/// by its decoder parser, before the checks that need COD and QCD.
pub(crate) struct MainHeaderSegments<'a> {
    pub(crate) size_data: SizeData,
    pub(crate) cod: Option<CodingStyleDefault>,
    qcd: Option<QuantizationInfo>,
    cod_components: Vec<Option<CodingStyleComponent>>,
    qcd_components: Vec<Option<QuantizationInfo>>,
    rgn_components: Vec<Option<u8>>,
    progression_changes: Vec<ProgressionChange>,
    plm_segments: Vec<PlmSegment<'a>>,
    ppm_markers: Vec<PpmMarkerData<'a>>,
    pub(crate) capabilities: CapabilityMarkerState<'a>,
    marker_budget: HeaderMarkerBudget,
    /// The `Lqcd` offset of the last QCD.
    qcd_offset: usize,
    /// For inspection, the `Lqcc` offset of each component's last QCC.
    qcc_offsets: Vec<Option<usize>>,
}

/// Read the main header that starts at `reader`, just after SOC, up to its
/// first SOT, for `purpose`. SIZ must come first (ITU-T T.800 A.5); the
/// other segments may come in any order (A.4.1). SIZ, COD, COC, QCD and QCC
/// are read by their fields; the other segments by their lengths, as each
/// parser does.
#[expect(
    clippy::too_many_lines,
    reason = "the ordered JPEG 2000 state machine stays cohesive to preserve marker, packet, pass, and sample order"
)]
pub(crate) fn read_main_header_segments<'a>(
    reader: &mut BitReader<'a>,
    retained_baseline_bytes: usize,
    position: &mut MainHeaderPosition,
    purpose: MainHeaderUse,
) -> Result<MainHeaderSegments<'a>> {
    position.enter(reader);
    if reader.read_marker()? != markers::SIZ {
        bail!(MarkerError::Expected("SIZ"));
    }
    position.marker = Some(markers::SIZ);

    let mut marker_budget = HeaderMarkerBudget::with_retained_baseline(retained_baseline_bytes)?;
    let size_data = size_marker(reader, marker_budget.remaining_bytes())?;
    marker_budget.account_capacity::<ComponentSizeInfo>(size_data.component_sizes.capacity())?;

    let mut cod = None;
    let mut qcd = None;

    let num_components = u16::try_from(size_data.component_sizes.len())
        .map_err(|_| ValidationError::TooManyChannels)?;
    let mut cod_components: Vec<Option<CodingStyleComponent>> =
        try_none_vec(usize::from(num_components), &mut marker_budget)?;
    let mut qcd_components: Vec<Option<QuantizationInfo>> =
        try_none_vec(usize::from(num_components), &mut marker_budget)?;
    let mut rgn_components: Vec<Option<u8>> =
        try_none_vec(usize::from(num_components), &mut marker_budget)?;
    let mut qcc_offsets: Vec<Option<usize>> = match purpose {
        MainHeaderUse::Decode => Vec::new(),
        MainHeaderUse::Inspect => try_none_vec(usize::from(num_components), &mut marker_budget)?,
    };
    let mut qcd_offset = 0;
    let mut progression_changes = Vec::new();
    let mut plm_segments = Vec::new();
    let mut ppm_markers = Vec::new();
    let mut capabilities = CapabilityMarkerState::default();
    loop {
        reader.check_cancelled()?;
        position.enter(reader);
        let marker = reader.peek_marker().ok_or(MarkerError::Invalid)?;
        position.marker = Some(marker);
        match marker {
            markers::SOT => break,
            markers::CAP => {
                reader.read_marker()?;
                let payload =
                    marker_segment_payload(reader).ok_or(MarkerError::ParseFailure("CAP"))?;
                capabilities
                    .record_cap(payload)
                    .map_err(|error| MarkerError::ParseFailure(error.marker_label()))?;
            }
            markers::CPF => {
                reader.read_marker()?;
                let payload =
                    marker_segment_payload(reader).ok_or(MarkerError::ParseFailure("CPF"))?;
                capabilities
                    .record_cpf(payload)
                    .map_err(|error| MarkerError::ParseFailure(error.marker_label()))?;
            }
            markers::COD => {
                reader.read_marker()?;
                let replacement = cod_marker(reader)?;
                let old_count = cod
                    .as_ref()
                    .map_or(0, |current: &super::CodingStyleDefault| {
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
                reader.read_marker()?;
                let (component_index, coc) = coc_marker(reader, num_components)?;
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
                reader.read_marker()?;
                qcd_offset = reader.offset();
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
                reader.read_marker()?;
                let qcc_offset = reader.offset();
                let (component_index, qcc) = qcc_marker(reader, num_components)?;
                if let Some(slot) = qcc_offsets.get_mut(usize::from(component_index)) {
                    *slot = Some(qcc_offset);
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
                reader.read_marker()?;
                if purpose == MainHeaderUse::Inspect {
                    check_poc_marker(reader, num_components)?;
                    continue;
                }
                let changes =
                    poc_marker(reader, num_components, marker_budget.remaining_bytes() / 2)?;
                try_extend_progression_changes(
                    &mut progression_changes,
                    changes,
                    &mut marker_budget,
                )?;
            }
            markers::RGN => {
                reader.read_marker()?;
                let rgn =
                    rgn_marker(reader, num_components).ok_or(MarkerError::ParseFailure("RGN"))?;
                if rgn.style != 0 {
                    bail!(DecodingError::UnsupportedFeature("explicit ROI coding"));
                }
                *rgn_components
                    .get_mut(rgn.component_index as usize)
                    .ok_or(MarkerError::ParseFailure("RGN"))? = Some(rgn.shift);
            }
            markers::TLM => {
                reader.read_marker()?;
                tlm_marker(reader).ok_or(MarkerError::ParseFailure("TLM"))?;
            }
            markers::PLM => {
                reader.read_marker()?;
                // Read with the other PLM segments once the header ends: a
                // tile-part's lengths may continue into the next one.
                if plm_segments.len() == MAX_SEGMENTS_OF_A_SERIES {
                    bail!(MarkerError::ParseFailure("PLM"));
                }
                marker_budget.try_reserve_one_more(&mut plm_segments, MAX_SEGMENTS_OF_A_SERIES)?;
                plm_segments.push(plm_segment(reader)?);
            }
            markers::COM => {
                reader.read_marker()?;
                com_marker(reader).ok_or(MarkerError::ParseFailure("COM"))?;
            }
            markers::PPM => {
                reader.read_marker()?;
                if ppm_markers.len() == MAX_SEGMENTS_OF_A_SERIES {
                    bail!(MarkerError::ParseFailure("PPM"));
                }
                marker_budget.try_reserve_one_more(&mut ppm_markers, MAX_SEGMENTS_OF_A_SERIES)?;
                ppm_markers.push(ppm_marker(reader)?);
            }
            markers::CRG => {
                reader.read_marker()?;
                crg_marker(reader, num_components).ok_or(MarkerError::ParseFailure("CRG"))?;
            }
            (0x30..=0x3F) => {
                // "All markers with the marker code between 0xFF30 and 0xFF3F
                // have no marker segment parameters. They shall be skipped by
                // the decoder."
                reader.read_marker()?;
                // skip_marker_segment(reader);
            }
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
        qcd_offset,
        qcc_offsets,
    })
}

impl<'a> MainHeaderSegments<'a> {
    /// Whether the codestream is HTJ2K (ITU-T T.814): its main header
    /// declares Part 15 in CAP (`Pcap15`), or its COD or one of its COCs
    /// selects HT block coding (code-block style bit 0x40). Tile-part
    /// headers do not count. Inspection, JP2/JPH validation and the file a
    /// codestream is wrapped in all use this rule.
    pub(crate) fn is_htj2k(&self) -> bool {
        self.capabilities.declares_part15()
            || self
                .cod
                .iter()
                .map(|cod| &cod.component_parameters)
                .chain(self.cod_components.iter().flatten())
                .any(|style| {
                    style
                        .parameters
                        .code_block_style
                        .uses_high_throughput_block_coding()
                })
    }

    /// The coding parameters each component uses: those of its COC, or else
    /// of COD. `None` without COD.
    pub(crate) fn component_coding_parameters(
        &self,
    ) -> Option<impl Iterator<Item = &CodingStyleParameters>> {
        let cod = self.cod.as_ref()?;
        Some(
            self.cod_components
                .iter()
                .map(move |coc| &component_coding_source(coc.as_ref(), cod).parameters),
        )
    }

    /// Check the PLM segments as [`Self::into_header`] does, without
    /// building the packet-length index. `tile_parts` is at the first SOT.
    pub(crate) fn check_plm(
        &mut self,
        tile_parts: &BitReader<'_>,
    ) -> core::result::Result<(), SegmentFailure> {
        count_plm_packet_lengths(&mut self.plm_segments, tile_parts).map(drop)
    }

    /// Check the PPM segments as [`Self::into_header`] does, without
    /// building the packet index.
    pub(crate) fn check_ppm(&mut self) -> core::result::Result<(), SegmentFailure> {
        check_ppm_markers(&mut self.ppm_markers)
    }

    /// With COD and QCD present, check that every component's quantization
    /// has the step sizes its coding style needs, as [`Self::into_header`]
    /// does, without building the component table. On failure, the `Lqcd`
    /// or `Lqcc` offset of the segment the component's quantization comes
    /// from, recorded by an inspection walk.
    pub(crate) fn check_step_sizes(&self) -> core::result::Result<(), (usize, DecodeError)> {
        let (Some(cod), Some(qcd)) = (self.cod.as_ref(), self.qcd.as_ref()) else {
            return Ok(());
        };
        let components = self.cod_components.iter().zip(&self.qcd_components);
        for (index, (coc, qcc)) in components.enumerate() {
            let levels = component_coding_source(coc.as_ref(), cod)
                .parameters
                .num_resolution_levels;
            check_step_sizes(levels, qcc.as_ref().unwrap_or(qcd)).map_err(|error| {
                let qcc_offset = qcc
                    .as_ref()
                    .and_then(|_| self.qcc_offsets.get(index).copied().flatten());
                (qcc_offset.unwrap_or(self.qcd_offset), error)
            })?;
        }
        Ok(())
    }

    /// The header a decode uses: COD and QCD must be present, and every
    /// component's coding style and quantization must agree.
    fn into_header(
        self,
        tile_parts: &BitReader<'_>,
        settings: &DecodeSettings,
        exact_reduction_levels: Option<u8>,
    ) -> Result<Header<'a>> {
        let htj2k = self.is_htj2k();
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
            qcd_offset: _,
            qcc_offsets: _,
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
            htj2k,
            strict: settings.strict,
            partial: settings.partial_codestream,
        };

        validate(&header)?;

        Ok(header)
    }
}
