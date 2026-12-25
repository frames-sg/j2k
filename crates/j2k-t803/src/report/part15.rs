// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{collections::BTreeSet, fmt::Write as _};

use serde::{Deserialize, Serialize};

use crate::Part15CaseMetadata;

use super::{
    markdown_cell, report_error, report_status_name, CaseReport, CaseStatus, ReportError,
    ReportStatus,
};

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum HtCodeBlockSetMode {
    HtOnly,
    HtDeclared,
    Mixed,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Part15EvidenceClassification {
    Formal,
    Extended,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "the booleans preserve independently auditable CAP, COD, and transform facts"
)]
pub struct Part15CodestreamEvidence {
    pub pcap: u32,
    pub ccap15: u16,
    pub mode: HtCodeBlockSetMode,
    pub multiple_ht_sets: bool,
    pub roi: bool,
    pub heterogeneous: bool,
    pub ht_irreversible: bool,
    pub bmagb: u8,
    pub quality_layers: u8,
    pub default_ht_block_coding: bool,
    pub default_mixed_block_coding: bool,
    pub corresponding_profile_words: Vec<u16>,
    pub reversible: bool,
    pub component_count: u16,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Part15CaseEvidence {
    pub classification: Part15EvidenceClassification,
    pub selection: Part15CaseMetadata,
    pub codestream: Part15CodestreamEvidence,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum NativeHtCoverageAxis {
    CleanupOnly,
    Refinement,
    HtOnly,
    Mixed,
    Reversible,
    Irreversible,
    Grayscale,
    Color,
    Multilayer,
    MinimumBmagb,
    MaximumBmagb,
}

const REQUIRED_NATIVE_HT_AXES: [NativeHtCoverageAxis; 11] = [
    NativeHtCoverageAxis::CleanupOnly,
    NativeHtCoverageAxis::Refinement,
    NativeHtCoverageAxis::HtOnly,
    NativeHtCoverageAxis::Mixed,
    NativeHtCoverageAxis::Reversible,
    NativeHtCoverageAxis::Irreversible,
    NativeHtCoverageAxis::Grayscale,
    NativeHtCoverageAxis::Color,
    NativeHtCoverageAxis::Multilayer,
    NativeHtCoverageAxis::MinimumBmagb,
    NativeHtCoverageAxis::MaximumBmagb,
];

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NativeHtCoverageCase {
    pub axis: NativeHtCoverageAxis,
    pub case_id: String,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NativeHtCoverageEvidence {
    pub selected_bmagb_min: u8,
    pub selected_bmagb_max: u8,
    pub observed_bmagb: Vec<u8>,
    pub coverage: Vec<NativeHtCoverageCase>,
    pub missing_axes: Vec<NativeHtCoverageAxis>,
    pub status: ReportStatus,
}

pub(super) fn derive_native_ht_coverage(cases: &[CaseReport]) -> Option<NativeHtCoverageEvidence> {
    let selected_bmagb = cases
        .iter()
        .filter_map(|case| case.part15.as_ref().map(|part15| part15.selection.bmagb))
        .collect::<BTreeSet<_>>();
    let (&selected_bmagb_min, &selected_bmagb_max) =
        (selected_bmagb.first()?, selected_bmagb.last()?);
    let mut observed_bmagb = BTreeSet::new();
    let mut coverage = Vec::new();

    for case in cases {
        let (Some(part15), Some(execution)) = (&case.part15, case.accelerator_execution.as_ref())
        else {
            continue;
        };
        if case.status != CaseStatus::Pass || execution.ht_tier1_dispatches == 0 {
            continue;
        }
        let bmagb = part15.selection.bmagb;
        observed_bmagb.insert(bmagb);
        let mut record = |axis, applies| {
            if applies
                && !coverage
                    .iter()
                    .any(|covered: &NativeHtCoverageCase| covered.axis == axis)
            {
                coverage.push(NativeHtCoverageCase {
                    axis,
                    case_id: case.id.clone(),
                });
            }
        };
        record(
            NativeHtCoverageAxis::CleanupOnly,
            execution.ht_refinement_dispatches == 0,
        );
        record(
            NativeHtCoverageAxis::Refinement,
            execution.ht_refinement_dispatches > 0,
        );
        record(
            NativeHtCoverageAxis::HtOnly,
            part15.codestream.mode == HtCodeBlockSetMode::HtOnly,
        );
        record(
            NativeHtCoverageAxis::Mixed,
            part15.codestream.mode == HtCodeBlockSetMode::Mixed,
        );
        record(
            NativeHtCoverageAxis::Reversible,
            part15.codestream.reversible,
        );
        record(
            NativeHtCoverageAxis::Irreversible,
            !part15.codestream.reversible,
        );
        record(
            NativeHtCoverageAxis::Grayscale,
            part15.codestream.component_count == 1,
        );
        record(
            NativeHtCoverageAxis::Color,
            part15.codestream.component_count >= 3,
        );
        record(
            NativeHtCoverageAxis::Multilayer,
            part15.codestream.quality_layers > 1,
        );
        record(
            NativeHtCoverageAxis::MinimumBmagb,
            bmagb == selected_bmagb_min,
        );
        record(
            NativeHtCoverageAxis::MaximumBmagb,
            bmagb == selected_bmagb_max,
        );
    }
    coverage.sort_by_key(|covered| covered.axis);
    let covered = coverage
        .iter()
        .map(|covered| covered.axis)
        .collect::<BTreeSet<_>>();
    let missing_axes = REQUIRED_NATIVE_HT_AXES
        .into_iter()
        .filter(|axis| !covered.contains(axis))
        .collect::<Vec<_>>();
    Some(NativeHtCoverageEvidence {
        selected_bmagb_min,
        selected_bmagb_max,
        observed_bmagb: observed_bmagb.into_iter().collect(),
        coverage,
        status: if missing_axes.is_empty() {
            ReportStatus::Pass
        } else {
            ReportStatus::Fail
        },
        missing_axes,
    })
}

pub(super) fn validate_part15_case(
    id: &str,
    evidence: &Part15CaseEvidence,
) -> Result<(), ReportError> {
    if evidence.classification != Part15EvidenceClassification::Formal
        || evidence.selection.bmagb != evidence.codestream.bmagb
        || evidence.selection.bmagb > evidence.selection.mmagb
        || !(8..=74).contains(&evidence.codestream.bmagb)
        || evidence.codestream.quality_layers == 0
        || evidence.codestream.component_count == 0
    {
        return report_error(format!(
            "{id} has invalid Part 15 selection or codestream evidence"
        ));
    }
    Ok(())
}

pub(super) fn validate_native_ht_coverage(
    cases: &[CaseReport],
    actual: Option<&NativeHtCoverageEvidence>,
) -> Result<(), ReportError> {
    let Some(actual) = actual else {
        return Ok(());
    };
    let expected = derive_native_ht_coverage(cases);
    if Some(actual) != expected.as_ref() {
        return report_error("native HT coverage does not match per-case evidence");
    }
    Ok(())
}

pub(super) fn push_native_ht_coverage_markdown(
    coverage: Option<&NativeHtCoverageEvidence>,
    markdown: &mut String,
) {
    let Some(coverage) = coverage else {
        return;
    };
    let covered = coverage
        .coverage
        .iter()
        .map(|covered| {
            format!(
                "{}={}",
                coverage_axis_name(covered.axis),
                markdown_cell(&covered.case_id)
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    let missing = coverage
        .missing_axes
        .iter()
        .map(|axis| coverage_axis_name(*axis))
        .collect::<Vec<_>>()
        .join(", ");
    let _ = write!(
        markdown,
        "\n## Native HT Tier-1 coverage\n\n- Selected BMAGB range: {} through {}.\n- Accelerator-observed BMAGB values: {:?}.\n- Covered axes: {}.\n- Missing axes: {}.\n- Coverage status: {}.\n",
        coverage.selected_bmagb_min,
        coverage.selected_bmagb_max,
        coverage.observed_bmagb,
        covered,
        if missing.is_empty() { "none" } else { &missing },
        report_status_name(coverage.status),
    );
}

const fn coverage_axis_name(axis: NativeHtCoverageAxis) -> &'static str {
    match axis {
        NativeHtCoverageAxis::CleanupOnly => "cleanup-only",
        NativeHtCoverageAxis::Refinement => "refinement",
        NativeHtCoverageAxis::HtOnly => "ht-only",
        NativeHtCoverageAxis::Mixed => "mixed",
        NativeHtCoverageAxis::Reversible => "reversible",
        NativeHtCoverageAxis::Irreversible => "irreversible",
        NativeHtCoverageAxis::Grayscale => "grayscale",
        NativeHtCoverageAxis::Color => "color",
        NativeHtCoverageAxis::Multilayer => "multilayer",
        NativeHtCoverageAxis::MinimumBmagb => "minimum-bmagb",
        NativeHtCoverageAxis::MaximumBmagb => "maximum-bmagb",
    }
}

#[cfg(test)]
mod tests;
