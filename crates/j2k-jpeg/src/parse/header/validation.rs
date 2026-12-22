// SPDX-License-Identifier: MIT OR Apache-2.0

//! SOF/SOS validation shared by the header and progressive-script walkers.

use crate::error::JpegError;
use crate::info::SofKind;
use crate::parse::scan::ParsedScan;
use crate::parse::sof::ParsedSof;

/// Validates the spectral and approximation fields of a sequential DCT scan:
/// T.81 B.2.3 fixes them at Ss=0, Se=63, Ah=Al=0 for every sequential DCT
/// frame, 8-bit or 12-bit, one scan or split across several. Progressive and
/// lossless scans have their own rules.
pub(super) fn validate_scan_parameters(
    sof_kind: SofKind,
    scan: &ParsedScan,
    offset: usize,
) -> Result<(), JpegError> {
    if matches!(
        sof_kind,
        SofKind::Baseline8 | SofKind::Extended8 | SofKind::Extended12
    ) && (scan.ss != 0 || scan.se != 63 || scan.ah != 0 || scan.al != 0)
    {
        return Err(invalid_scan_parameters(scan, offset));
    }
    Ok(())
}

fn invalid_scan_parameters(scan: &ParsedScan, offset: usize) -> JpegError {
    JpegError::InvalidScanParameters {
        offset,
        ss: scan.ss,
        se: scan.se,
        ah: scan.ah,
        al: scan.al,
    }
}

/// Reads a DRI payload (T.81 B.2.4.4): exactly two bytes holding the
/// restart interval in MCUs, where zero means restart markers are off.
/// `marker_offset` locates a wrong-length segment in the error.
pub(crate) fn parse_dri_payload(
    payload: &[u8],
    marker_offset: usize,
) -> Result<Option<u16>, JpegError> {
    let &[high, low] = payload else {
        return Err(JpegError::InvalidSegmentLength {
            offset: marker_offset,
            marker: 0xdd,
            length: u16::try_from(payload.len().saturating_add(2)).unwrap_or(u16::MAX),
        });
    };
    let interval = u16::from_be_bytes([high, low]);
    Ok((interval != 0).then_some(interval))
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "validated sequential scan component counts fit the JPEG SOS byte field"
)]
pub(super) fn validate_sequential_scan_components(
    sof: &ParsedSof,
    scan: &ParsedScan,
    offset: usize,
) -> Result<(), JpegError> {
    // Progressive scans have their own rules. Every other frame codes each
    // component at most once per scan (T.81 B.2.3), as libjpeg-turbo
    // requires: a 12-bit or lossless scan that names a component twice
    // leaves another one uncoded.
    if matches!(sof.sof_kind, SofKind::Progressive8 | SofKind::Progressive12) {
        return Ok(());
    }

    validate_known_unique_components(sof, scan, offset)?;
    if scan.components.len() != sof.component_ids.len() {
        return Err(JpegError::InvalidSequentialComponentSet {
            offset,
            expected: sof.component_ids.len() as u8,
            found: scan.components.len() as u8,
        });
    }
    Ok(())
}

/// Whether `scan` opens a split (multi-scan) frame: a sequential or lossless
/// SOF whose first scan codes fewer components than the frame, the rest
/// following in later scans.
pub(super) fn is_split_frame_scan(sof: &ParsedSof, scan: &ParsedScan) -> bool {
    matches!(
        sof.sof_kind,
        SofKind::Baseline8 | SofKind::Extended8 | SofKind::Extended12 | SofKind::Lossless
    ) && scan.components.len() < sof.component_ids.len()
}

/// Validates one scan of a split frame over known, unique components:
/// sequential scans follow [`validate_scan_parameters`]; lossless scans
/// select predictor 1..=7 with a point transform below the precision.
pub(super) fn validate_split_scan(
    sof: &ParsedSof,
    scan: &ParsedScan,
    offset: usize,
) -> Result<(), JpegError> {
    let invalid_lossless = sof.sof_kind == SofKind::Lossless
        && (!(1..=7).contains(&scan.ss)
            || scan.se != 0
            || scan.ah != 0
            || scan.al >= sof.bit_depth);
    if scan.components.is_empty() || invalid_lossless {
        return Err(invalid_scan_parameters(scan, offset));
    }
    validate_scan_parameters(sof.sof_kind, scan, offset)?;
    validate_known_unique_components(sof, scan, offset)
}

pub(super) fn validate_progressive_scan_components(
    sof: &ParsedSof,
    scan: &ParsedScan,
    offset: usize,
) -> Result<(), JpegError> {
    if !matches!(sof.sof_kind, SofKind::Progressive8 | SofKind::Progressive12) {
        return Ok(());
    }
    if scan.components.is_empty()
        || scan.ss > scan.se
        || scan.se > 63
        || scan.ah > 13
        || scan.al > 13
        || (scan.ah != 0 && scan.ah != scan.al + 1)
        || (scan.ss == 0 && scan.se != 0)
        || (scan.ss > 0 && scan.components.len() != 1)
    {
        return Err(JpegError::InvalidScanParameters {
            offset,
            ss: scan.ss,
            se: scan.se,
            ah: scan.ah,
            al: scan.al,
        });
    }
    validate_known_unique_components(sof, scan, offset)
}

fn validate_known_unique_components(
    sof: &ParsedSof,
    scan: &ParsedScan,
    offset: usize,
) -> Result<(), JpegError> {
    for (index, component) in scan.components.iter().enumerate() {
        let component_offset = offset + 1 + index * 2;
        if !sof.component_ids.contains(&component.id) {
            return Err(JpegError::UnknownScanComponent {
                offset: component_offset,
                component: component.id,
            });
        }
        if scan.components.as_slice()[..index]
            .iter()
            .any(|seen| seen.id == component.id)
        {
            return Err(JpegError::DuplicateScanComponent {
                offset: component_offset,
                component: component.id,
            });
        }
    }
    Ok(())
}
