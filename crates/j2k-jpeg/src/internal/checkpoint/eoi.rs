// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single-pass scan validation and temporary missing-EOI ownership.

use alloc::borrow::Cow;
use alloc::vec::Vec;

use super::allocation::{checked_live_bytes, element_capacity_bytes, host_allocation_error};
use crate::error::{JpegError, MarkerKind};
use crate::parse::markers::{may_follow_last_mcu, next_entropy_marker, EntropyMarker};

/// Where a validated scan's bytes end for the packet walks.
#[derive(Debug, Clone, Copy)]
enum ScanBytesEnd {
    /// Just past an EOI marker's code.
    Eoi(usize),
    /// At the first fill byte of another marker that may follow a scan's
    /// last MCU; whether it may is judged once the MCUs are walked.
    Marker(usize),
    /// The input ends without a marker that ends the scan.
    Missing,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ValidatedScanBytes<'a> {
    bytes: &'a [u8],
    end: ScanBytesEnd,
}

impl<'a> ValidatedScanBytes<'a> {
    /// The scan's entropy-coded bytes: through its EOI marker, or up to the
    /// marker or end of input that ends it.
    pub(crate) fn payload(&self) -> &'a [u8] {
        match self.end {
            ScanBytesEnd::Eoi(end) | ScanBytesEnd::Marker(end) => &self.bytes[..end],
            ScanBytesEnd::Missing => self.bytes,
        }
    }

    /// The bytes from the scan's start to the end of the input, which the
    /// end of the scan is judged in (see `scan_end_warnings`), as CPU decode
    /// judges it.
    pub(crate) const fn source(&self) -> &'a [u8] {
        self.bytes
    }

    /// The bytes a walk over the scan's MCUs reads: the bytes CPU decode
    /// reads, so it meets the same markers, except that a scan whose input
    /// ends without a marker is copied with EOI appended.
    pub(crate) fn walk_bytes_with_live_budget(
        &self,
        initial_live_bytes: usize,
        allocation_cap: usize,
    ) -> Result<Cow<'a, [u8]>, JpegError> {
        match self.end {
            ScanBytesEnd::Eoi(end) => Ok(Cow::Borrowed(&self.bytes[..end])),
            ScanBytesEnd::Marker(_) => Ok(Cow::Borrowed(self.bytes)),
            ScanBytesEnd::Missing => {
                self.terminated_with_live_budget(initial_live_bytes, allocation_cap)
            }
        }
    }

    /// The bytes [`Self::walk_bytes_with_live_budget`] copies.
    pub(crate) fn walk_copy_len(&self, allocation_cap: usize) -> Result<usize, JpegError> {
        match self.end {
            ScanBytesEnd::Eoi(_) | ScanBytesEnd::Marker(_) => Ok(0),
            ScanBytesEnd::Missing => self.terminated_copy_len(allocation_cap),
        }
    }

    pub(crate) fn terminated_copy_len(&self, allocation_cap: usize) -> Result<usize, JpegError> {
        if matches!(self.end, ScanBytesEnd::Eoi(_)) {
            return Ok(0);
        }
        self.payload()
            .len()
            .checked_add(self.missing_eoi_suffix().len())
            .ok_or(JpegError::MemoryCapExceeded {
                requested: usize::MAX,
                cap: allocation_cap,
            })
    }

    /// The payload ending in EOI: borrowed when it does, else a copy with
    /// EOI appended.
    pub(crate) fn terminated_with_live_budget(
        &self,
        initial_live_bytes: usize,
        allocation_cap: usize,
    ) -> Result<Cow<'a, [u8]>, JpegError> {
        if let ScanBytesEnd::Eoi(eoi_end) = self.end {
            return Ok(Cow::Borrowed(&self.bytes[..eoi_end]));
        }

        let suffix = self.missing_eoi_suffix();
        let requested = self.terminated_copy_len(allocation_cap)?;
        checked_live_bytes([initial_live_bytes, requested], allocation_cap)?;
        let mut reader_bytes = Vec::new();
        reader_bytes
            .try_reserve_exact(requested)
            .map_err(|_| host_allocation_error(requested))?;
        let actual_bytes = element_capacity_bytes::<u8>(reader_bytes.capacity(), allocation_cap)?;
        checked_live_bytes([initial_live_bytes, actual_bytes], allocation_cap)?;
        reader_bytes.extend_from_slice(self.payload());
        reader_bytes.extend_from_slice(suffix);
        Ok(Cow::Owned(reader_bytes))
    }

    fn missing_eoi_suffix(&self) -> &'static [u8] {
        if self.payload().last() == Some(&0xff) {
            &[0xd9]
        } else {
            &[0xff, 0xd9]
        }
    }
}

/// The restart markers a scan of `total_mcus` MCUs with `restart_interval`
/// holds: one after each interval but the last.
pub(crate) fn expected_restart_markers(total_mcus: u32, restart_interval: Option<u16>) -> u32 {
    match restart_interval {
        Some(interval) if interval > 0 => total_mcus.saturating_sub(1) / u32::from(interval),
        _ => 0,
    }
}

/// Find where a scan's bytes end: at EOI, or at the first marker that may
/// follow its last MCU instead (a restart marker past the `restart_markers`
/// it holds, an APP or COM segment, or DNL; see `scan_end_warnings`), or at
/// the end of the input.
/// Any other marker is an error, as it is for CPU decode wherever it lies.
pub(crate) fn validate_scan_bytes(
    scan_bytes: &[u8],
    restart_markers: u32,
    marker_offset_base: usize,
) -> Result<ValidatedScanBytes<'_>, JpegError> {
    let mut index = 0usize;
    let mut restarts_seen = 0u32;
    // Any number of 0xFF fill bytes may precede a marker (T.81 B.1.1.2);
    // DICOM encoders pad fragments with one before EOI. A scan that ends
    // inside such a run has no EOI.
    while let Some(EntropyMarker::Marker {
        fill_start,
        code_pos,
        code,
    }) = next_entropy_marker(scan_bytes, index)
    {
        match code {
            0xd0..=0xd7 if restarts_seen < restart_markers => {
                restarts_seen += 1;
                index = code_pos + 1;
            }
            0xd9 => {
                return Ok(ValidatedScanBytes {
                    bytes: scan_bytes,
                    end: ScanBytesEnd::Eoi(code_pos + 1),
                });
            }
            code if may_follow_last_mcu(code) => {
                return Ok(ValidatedScanBytes {
                    bytes: scan_bytes,
                    end: ScanBytesEnd::Marker(fill_start),
                });
            }
            found => {
                let offset = marker_offset_base.checked_add(code_pos - 1).ok_or(
                    JpegError::MemoryCapExceeded {
                        requested: usize::MAX,
                        cap: j2k_core::DEFAULT_MAX_HOST_ALLOCATION_BYTES,
                    },
                )?;
                return Err(JpegError::UnexpectedMarker {
                    offset,
                    expected: MarkerKind::Eoi,
                    found,
                });
            }
        }
    }

    Ok(ValidatedScanBytes {
        bytes: scan_bytes,
        end: ScanBytesEnd::Missing,
    })
}

#[cfg(test)]
pub(super) fn terminated_scan_bytes(scan_bytes: &[u8]) -> Result<Cow<'_, [u8]>, JpegError> {
    terminated_scan_bytes_with_cap(scan_bytes, j2k_core::DEFAULT_MAX_HOST_ALLOCATION_BYTES)
}

#[cfg(test)]
pub(super) fn terminated_scan_bytes_with_cap(
    scan_bytes: &[u8],
    allocation_cap: usize,
) -> Result<Cow<'_, [u8]>, JpegError> {
    validate_scan_bytes(scan_bytes, u32::MAX, 0)?.terminated_with_live_budget(0, allocation_cap)
}
