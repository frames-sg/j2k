// SPDX-License-Identifier: MIT OR Apache-2.0

//! Progressive and split sequential post-SOS marker walk and compact
//! scan-script capture.

mod application;
mod pending;
mod script;

#[cfg(test)]
mod eof_tests;
#[cfg(test)]
mod terminal_tests;

use alloc::vec::Vec;

use self::application::application_warning;
use self::pending::PendingProgressiveScan;
use self::script::ProgressiveScriptState;

use super::markers::marker_payload;
use super::types::ParsedProgressiveScan;
use super::validation::{
    parse_dri_payload, validate_progressive_scan_components, validate_scan_parameters,
    validate_split_scan,
};
use crate::error::{JpegError, Warning};
use crate::info::SofKind;
use crate::parse::allocation::ParsedMetadataBudget;
use crate::parse::markers::{check_header_marker, next_marker_after_entropy, MarkerPlace};
use crate::parse::scan::{parse_scan_header, ParsedScan};
use crate::parse::sof::ParsedSof;
use crate::parse::tables::{
    parse_dht, parse_dqt, HuffmanTables, ProgressiveTableState, QuantTables,
};

/// Which scan grammar the collected scans follow.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ScanCollectionMode {
    /// Progressive spectral selection and successive approximation.
    Progressive,
    /// A sequential or lossless frame whose components are split across
    /// scans, each component coded exactly once.
    Split,
}

pub(super) struct ProgressiveScanCollection<'a> {
    pub(super) mode: ScanCollectionMode,
    pub(super) bytes: &'a [u8],
    pub(super) first_scan: ParsedScan,
    pub(super) first_marker_offset: usize,
    pub(super) first_entropy_offset: usize,
    pub(super) huffman_tables: &'a mut HuffmanTables,
    pub(super) quant_tables: &'a mut QuantTables,
    /// The restart interval in force for the first scan. A DRI between
    /// scans sets the interval of the scans after it only.
    pub(super) restart_interval: Option<u16>,
    pub(super) sof: &'a ParsedSof,
    pub(super) warnings: &'a mut Vec<Warning>,
    pub(super) allocation_budget: &'a mut ParsedMetadataBudget,
}

/// Checks a frame's first scan as the walk between scans checks each later
/// scan: a progressive scan's place in the coefficient script (T.81
/// G.1.1.1.2), a split scan's components. It allocates nothing, so the
/// inspection walk, which stops after the first scan header, runs it too.
pub(super) fn check_first_scan(
    mode: ScanCollectionMode,
    sof: &ParsedSof,
    scan: &ParsedScan,
    marker_offset: usize,
) -> Result<(), JpegError> {
    record_first_scan(mode, sof, scan, marker_offset).map(|_| ())
}

/// The scan-script state after a frame's first scan, which
/// [`check_first_scan`] describes.
fn record_first_scan<'a>(
    mode: ScanCollectionMode,
    sof: &'a ParsedSof,
    scan: &ParsedScan,
    marker_offset: usize,
) -> Result<(ProgressiveScriptState<'a>, [bool; MAX_SPLIT_COMPONENTS]), JpegError> {
    let mut script = ProgressiveScriptState::new(sof);
    let mut covered = [false; MAX_SPLIT_COMPONENTS];
    match mode {
        ScanCollectionMode::Progressive => script.record_scan(marker_offset, scan)?,
        ScanCollectionMode::Split => {
            record_split_coverage(sof, scan, marker_offset + 4, &mut covered)?;
        }
    }
    Ok((script, covered))
}

pub(super) fn collect_progressive_scans(
    request: ProgressiveScanCollection<'_>,
) -> Result<Vec<ParsedProgressiveScan>, JpegError> {
    ProgressiveCollector::new(request)?.collect()
}

struct ProgressiveCollector<'a> {
    mode: ScanCollectionMode,
    bytes: &'a [u8],
    huffman_tables: &'a mut HuffmanTables,
    quant_tables: &'a mut QuantTables,
    restart_interval: Option<u16>,
    sof: &'a ParsedSof,
    warnings: &'a mut Vec<Warning>,
    allocation_budget: &'a mut ParsedMetadataBudget,
    scans: Vec<ParsedProgressiveScan>,
    pending: Option<PendingProgressiveScan>,
    /// Where the next marker lies: straight after a scan's data, or after
    /// another segment.
    place: MarkerPlace,
    position: usize,
    script: ProgressiveScriptState<'a>,
    /// Split frame coverage: frame components coded so far, and the
    /// first scan header offset for an incomplete-coverage error.
    covered: [bool; MAX_SPLIT_COMPONENTS],
    first_scan_offset: usize,
}

const MAX_SPLIT_COMPONENTS: usize = 4;

impl<'a> ProgressiveCollector<'a> {
    fn new(request: ProgressiveScanCollection<'a>) -> Result<Self, JpegError> {
        let (script, covered) = record_first_scan(
            request.mode,
            request.sof,
            &request.first_scan,
            request.first_marker_offset,
        )?;
        let pending = PendingProgressiveScan::new(
            request.first_scan,
            request.first_entropy_offset,
            ProgressiveTableState::capture(request.huffman_tables, request.quant_tables),
            request.restart_interval,
        );
        Ok(Self {
            mode: request.mode,
            bytes: request.bytes,
            huffman_tables: request.huffman_tables,
            quant_tables: request.quant_tables,
            restart_interval: request.restart_interval,
            sof: request.sof,
            warnings: request.warnings,
            allocation_budget: request.allocation_budget,
            scans: Vec::new(),
            pending: Some(pending),
            place: MarkerPlace::BetweenScans,
            position: request.first_entropy_offset,
            script,
            covered,
            first_scan_offset: request.first_marker_offset + 4,
        })
    }

    /// Validates the scans ending at `marker_offset`: every component has its
    /// initial DC scan (progressive) or is coded once (split frame).
    fn finish_terminal(&self, marker_offset: usize) -> Result<(), JpegError> {
        match self.mode {
            ScanCollectionMode::Progressive => self.script.finish_terminal(marker_offset),
            ScanCollectionMode::Split => {
                let expected = self.sof.component_ids.len();
                let found = self.covered[..expected]
                    .iter()
                    .filter(|&&seen| seen)
                    .count();
                if found == expected {
                    return Ok(());
                }
                Err(JpegError::InvalidSequentialComponentSet {
                    offset: self.first_scan_offset,
                    expected: u8::try_from(expected).unwrap_or(u8::MAX),
                    found: u8::try_from(found).unwrap_or(u8::MAX),
                })
            }
        }
    }

    fn collect(mut self) -> Result<Vec<ParsedProgressiveScan>, JpegError> {
        while let Some((marker_offset, code)) = self.next_marker()? {
            self.finish_pending(marker_offset, code)?;
            if self.handle_marker(marker_offset, code)? == MarkerFlow::Finish {
                return Ok(self.scans);
            }
        }
        let eof = self.bytes.len();
        self.finish_pending(eof, 0)?;
        self.finish_terminal(eof)?;
        self.push_warning(Warning::MissingEoi)?;
        Ok(self.scans)
    }

    fn push_warning(&mut self, warning: Warning) -> Result<(), JpegError> {
        self.allocation_budget.try_push(self.warnings, warning)
    }

    /// The offset and code of the next marker that isn't a restart marker,
    /// or `None` at the end of the input.
    ///
    /// An input that ends inside a marker's fill bytes is truncated, except
    /// in a lossless frame: the end of its last scan is judged from where
    /// the scan's data ends, as a single scan's is, and there the fill bytes
    /// of a marker that never came mean the input has no EOI.
    fn next_marker(&self) -> Result<Option<(usize, u8)>, JpegError> {
        match next_marker_after_entropy(self.bytes, self.position) {
            Err(JpegError::Truncated { .. }) if self.sof.sof_kind == SofKind::Lossless => Ok(None),
            next => next,
        }
    }

    fn finish_pending(
        &mut self,
        terminal_offset: usize,
        terminal_code: u8,
    ) -> Result<(), JpegError> {
        if let Some(scan) = self.pending.take() {
            self.place = MarkerPlace::AfterScanData;
            self.allocation_budget
                .try_push(&mut self.scans, scan.finish(terminal_offset, terminal_code))?;
        }
        Ok(())
    }

    fn handle_marker(&mut self, marker_offset: usize, code: u8) -> Result<MarkerFlow, JpegError> {
        check_header_marker(code, marker_offset, self.place)?;
        // Comments, application metadata and TEM keep the scan tail open.
        if !matches!(code, 0x01 | 0xe0..=0xef | 0xfe) {
            self.place = MarkerPlace::BetweenScans;
        }
        match code {
            0x01 => {
                self.position = marker_offset + 2;
                Ok(MarkerFlow::Continue)
            }
            0xd9 => {
                self.finish_terminal(marker_offset)?;
                Ok(MarkerFlow::Finish)
            }
            0xdb => {
                let (payload, next) = marker_payload(self.bytes, marker_offset, code)?;
                parse_dqt(
                    payload,
                    marker_offset + 4,
                    self.quant_tables,
                    self.allocation_budget,
                )?;
                self.position = next;
                Ok(MarkerFlow::Continue)
            }
            0xc4 => {
                let (payload, next) = marker_payload(self.bytes, marker_offset, code)?;
                parse_dht(
                    payload,
                    marker_offset + 4,
                    self.huffman_tables,
                    self.allocation_budget,
                )?;
                self.position = next;
                Ok(MarkerFlow::Continue)
            }
            0xdd => self.handle_restart_interval(marker_offset, code),
            0xda => self.handle_scan(marker_offset, code),
            0xe0..=0xef | 0xfe => self.handle_app_or_comment(marker_offset, code),
            0xdc => self.handle_number_of_lines(marker_offset, code),
            _ => Err(JpegError::InvalidMarker {
                offset: marker_offset,
                marker: code,
            }),
        }
    }

    fn handle_restart_interval(
        &mut self,
        marker_offset: usize,
        code: u8,
    ) -> Result<MarkerFlow, JpegError> {
        let (payload, next) = marker_payload(self.bytes, marker_offset, code)?;
        self.restart_interval = parse_dri_payload(payload, marker_offset)?;
        self.position = next;
        Ok(MarkerFlow::Continue)
    }

    fn handle_scan(&mut self, marker_offset: usize, code: u8) -> Result<MarkerFlow, JpegError> {
        let (payload, entropy_offset) = marker_payload(self.bytes, marker_offset, code)?;
        let scan = parse_scan_header(payload, marker_offset + 4)?;
        validate_scan_parameters(self.sof.sof_kind, &scan, marker_offset + 4)?;
        match self.mode {
            ScanCollectionMode::Progressive => {
                validate_progressive_scan_components(self.sof, &scan, marker_offset + 4)?;
                self.script.record_scan(marker_offset, &scan)?;
            }
            ScanCollectionMode::Split => {
                validate_split_scan(self.sof, &scan, marker_offset + 4)?;
                record_split_coverage(self.sof, &scan, marker_offset + 4, &mut self.covered)?;
            }
        }
        self.pending = Some(PendingProgressiveScan::new(
            scan,
            entropy_offset,
            ProgressiveTableState::capture(self.huffman_tables, self.quant_tables),
            self.restart_interval,
        ));
        self.position = entropy_offset;
        Ok(MarkerFlow::Continue)
    }

    /// DNL after a scan (T.81 B.2.5) redefines a zero frame height, which
    /// this crate rejects in SOF, so it changes nothing here. As after the
    /// scan of a one-scan frame, it is skipped and reported as
    /// [`Warning::ExtraneousData`] in the place of the next marker: a
    /// recovery that strict decoding refuses. Lossless decoding judges what
    /// follows each scan's data itself, through `APPn` and COM segments and
    /// DNL included, as it does for a single scan, so the walk only skips it
    /// there.
    fn handle_number_of_lines(
        &mut self,
        marker_offset: usize,
        code: u8,
    ) -> Result<MarkerFlow, JpegError> {
        let (payload, next) = marker_payload(self.bytes, marker_offset, code)?;
        if payload.len() != 2 {
            return Err(JpegError::InvalidSegmentLength {
                offset: marker_offset,
                marker: code,
                length: u16::try_from(payload.len().saturating_add(2)).unwrap_or(u16::MAX),
            });
        }
        if self.sof.sof_kind != SofKind::Lossless {
            self.push_warning(Warning::ExtraneousData {
                bytes: 0,
                marker: Some(code),
            })?;
        }
        self.position = next;
        Ok(MarkerFlow::Continue)
    }

    fn handle_app_or_comment(
        &mut self,
        marker_offset: usize,
        code: u8,
    ) -> Result<MarkerFlow, JpegError> {
        let (warning, next) = application_warning(self.bytes, marker_offset, code)?;
        if let Some(warning) = warning {
            self.push_warning(warning)?;
        }
        self.position = next;
        Ok(MarkerFlow::Continue)
    }
}

/// Marks the frame components `scan` codes; a component already coded by an
/// earlier scan of a split frame is a duplicate.
fn record_split_coverage(
    sof: &ParsedSof,
    scan: &ParsedScan,
    offset: usize,
    covered: &mut [bool; MAX_SPLIT_COMPONENTS],
) -> Result<(), JpegError> {
    for (slot, component) in scan.components.iter().enumerate() {
        let index = sof
            .component_ids
            .iter()
            .position(|&id| id == component.id)
            .filter(|&index| index < MAX_SPLIT_COMPONENTS)
            .ok_or(JpegError::UnknownScanComponent {
                offset: offset + 1 + slot * 2,
                component: component.id,
            })?;
        if covered[index] {
            return Err(JpegError::DuplicateScanComponent {
                offset: offset + 1 + slot * 2,
                component: component.id,
            });
        }
        covered[index] = true;
    }
    Ok(())
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum MarkerFlow {
    Continue,
    Finish,
}
