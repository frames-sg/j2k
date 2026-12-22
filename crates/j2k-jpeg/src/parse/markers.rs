// SPDX-License-Identifier: MIT OR Apache-2.0

//! Low-level marker-walker. Handles the raw byte-stream structure:
//! SOI → sequence of `FFxx` markers with length-prefixed payloads, including
//! one or more SOS segments (each followed by entropy-coded scan data) →
//! terminating EOI.
//!
//! The walker treats EOI as the only terminator and returns SOS as a regular
//! length-prefixed marker. After a caller parses the SOS payload the entropy
//! decoder (`BitReader`) consumes the compressed scan bytes and surfaces the
//! next non-RST marker; progressive streams resume marker enumeration there.

use crate::error::{JpegError, MarkerKind};
use memchr::memchr;

/// One parsed marker plus a borrow of its payload bytes. For stand-alone
/// markers (SOI, EOI, `RSTn`, TEM) the payload slice is empty.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Marker<'a> {
    pub(crate) code: u8,
    pub(crate) offset: usize,
    pub(crate) payload: &'a [u8],
}

/// Cursor over a JPEG byte stream that yields marker segments.
pub(crate) struct MarkerWalker<'a> {
    bytes: &'a [u8],
    pos: usize,
    soi_seen: bool,
}

/// The next marker found in entropy-coded data by [`next_entropy_marker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EntropyMarker {
    /// A marker other than `FF 00` stuffing. `code` sits at `code_pos`;
    /// `fill_start` is the first `0xFF` of its prefix, so any fill bytes
    /// (T.81 B.1.1.2) lie in `fill_start..code_pos - 1`.
    Marker {
        fill_start: usize,
        code_pos: usize,
        code: u8,
    },
    /// The input ends inside the run of `0xFF` bytes that starts at
    /// `fill_start`.
    Unterminated { fill_start: usize },
}

/// Bytes [`skip_stuffed_blocks`] checks at a time.
const STUFFED_BLOCK_BYTES: usize = 128;

/// Find the next marker at or after `pos` in entropy-coded data, skipping
/// `FF 00` stuffing (including fill bytes before the `00`). Returns `None`
/// when no `0xFF` remains. Every entropy-segment marker walk (scan
/// boundaries, restart indexes and seeks, EOI validation) uses this one
/// scanner: whole blocks holding only stuffing are skipped first, then
/// memchr finds the next `0xFF`.
pub(crate) fn next_entropy_marker(bytes: &[u8], mut pos: usize) -> Option<EntropyMarker> {
    while pos < bytes.len() {
        pos = skip_stuffed_blocks(bytes, pos);
        let fill_start = pos + memchr(0xFF, &bytes[pos..])?;
        let mut code_pos = fill_start + 1;
        while code_pos < bytes.len() && bytes[code_pos] == 0xFF {
            code_pos += 1;
        }
        let Some(&code) = bytes.get(code_pos) else {
            return Some(EntropyMarker::Unterminated { fill_start });
        };
        if code != 0x00 {
            return Some(EntropyMarker::Marker {
                fill_start,
                code_pos,
                code,
            });
        }
        pos = code_pos + 1;
    }
    None
}

/// Advance `pos` past whole [`STUFFED_BLOCK_BYTES`] blocks in which every
/// `0xFF` is followed by `0x00`. Such a block holds stuffing and no marker
/// or fill byte, so [`next_entropy_marker`] finds the same marker from the
/// returned position. Entropy data has a stuffed `0xFF` every few hundred
/// bytes, and checking whole blocks avoids a memchr call for each one.
fn skip_stuffed_blocks(bytes: &[u8], pos: usize) -> usize {
    #[cfg(target_arch = "x86_64")]
    if !cfg!(feature = "scalar-only") {
        if let Some(avx2) = crate::simd::x86::ExactAvx2::detect() {
            return skip_stuffed_blocks_avx2(avx2, bytes, pos);
        }
    }
    skip_stuffed_blocks_portable(bytes, pos)
}

#[cfg(target_arch = "x86_64")]
crate::simd::x86::exact_avx2_kernel! {
    /// [`skip_stuffed_blocks_portable`] compiled for AVX2, which checks a
    /// block in half as many vector operations as baseline SSE2.
    fn skip_stuffed_blocks_avx2(avx2: ExactAvx2, bytes: &[u8], pos: usize) -> usize {
        skip_stuffed_blocks_portable(bytes, pos)
    }
}

#[expect(
    clippy::inline_always,
    reason = "the AVX2 kernel compiles this loop for AVX2 only when it is inlined there"
)]
#[inline(always)]
fn skip_stuffed_blocks_portable(bytes: &[u8], mut pos: usize) -> usize {
    while let Some(window) = pos
        .checked_add(STUFFED_BLOCK_BYTES + 1)
        .and_then(|end| bytes.get(pos..end))
        .and_then(|window| <&[u8; STUFFED_BLOCK_BYTES + 1]>::try_from(window).ok())
    {
        if block_may_hold_marker(window) {
            break;
        }
        pos += STUFFED_BLOCK_BYTES;
    }
    pos
}

/// Whether a `0xFF` among the first [`STUFFED_BLOCK_BYTES`] bytes of
/// `window` is followed by anything but `0x00`.
#[expect(
    clippy::inline_always,
    clippy::needless_bitwise_bool,
    reason = "a branch-free check inlined into its loop vectorizes"
)]
#[inline(always)]
fn block_may_hold_marker(window: &[u8; STUFFED_BLOCK_BYTES + 1]) -> bool {
    window[..STUFFED_BLOCK_BYTES]
        .iter()
        .zip(&window[1..])
        .fold(false, |found, (&byte, &next)| {
            found | ((byte == 0xFF) & (next != 0x00))
        })
}

/// Whether `code` is a standalone marker, one with no length field after it
/// (T.81 B.1.1.3): SOI, EOI, `RSTm`, and TEM. Every marker reader frames
/// segments by this.
pub(crate) const fn is_standalone_marker(code: u8) -> bool {
    matches!(code, 0x01 | 0xD0..=0xD9)
}

/// Where a header walk meets a marker.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MarkerPlace {
    /// Before the first scan: the frame header and its tables.
    BeforeFirstScan,
    /// Straight after a scan's entropy-coded data, or after TEM markers or
    /// `APPn`, COM, or DNL segments that follow it there. This is where DNL
    /// may appear. After the last scan of a one-scan or lossless frame,
    /// what may stand in place of EOI is judged with the scan's end instead
    /// (`may_follow_last_mcu`), and there TEM is an unexpected marker.
    AfterScanData,
    /// After another segment between scans, up to the next scan or EOI.
    BetweenScans,
}

/// Checks that marker `code` at `offset` may appear at `place` in a JPEG
/// header: the one table the header walk, the walk between scans, and TIFF
/// tile preparation read.
///
/// DQT, DHT, DRI, SOS, `APPn`, COM, and EOI may appear anywhere, and so may
/// TEM, a standalone marker T.81 reserves for arithmetic coding, which
/// these walks skip, as libjpeg-turbo does; SOF only before the first scan;
/// DNL only straight after a scan's data (T.81 B.2.5), where the end of a
/// one-scan frame accepts it too. A second SOI is
/// [`JpegError::DuplicateMarker`]. Anything else is
/// [`JpegError::InvalidMarker`]: `RSTm` before the first scan, DAC, `JPGn`,
/// and reserved codes.
///
/// One exception: in place of EOI after the last MCU of a one-scan frame,
/// or of a lossless frame's last scan, TEM is
/// [`JpegError::UnexpectedMarker`], under both policies. That place is
/// judged with the scan's end (`may_follow_last_mcu`), which the scan-tail
/// table the GPU routes share pins.
///
/// The walk between scans reads past restart markers. One straight after a
/// scan's data is judged with that scan's end. One after a table segment,
/// or after a TEM that ends a DCT scan's data, belongs to no scan and is
/// skipped unjudged, as libjpeg-turbo skips it.
pub(crate) fn check_header_marker(
    code: u8,
    offset: usize,
    place: MarkerPlace,
) -> Result<(), JpegError> {
    let allowed = match code {
        0x01 | 0xC4 | 0xD9 | 0xDA | 0xDB | 0xDD | 0xE0..=0xEF | 0xFE => true,
        0xDC => place == MarkerPlace::AfterScanData,
        code => place == MarkerPlace::BeforeFirstScan && crate::segment::is_sof_marker(code),
    };
    if allowed {
        Ok(())
    } else if code == 0xD8 {
        Err(JpegError::DuplicateMarker {
            offset,
            marker: MarkerKind::Soi,
        })
    } else {
        Err(JpegError::InvalidMarker {
            offset,
            marker: code,
        })
    }
}

/// Whether `code` may follow a scan's last MCU in a stream lenient decoding
/// accepts: EOI, or the markers libjpeg-turbo reads there (restart markers,
/// APP and COM segments, and DNL). CPU decode, checkpoints, and the restart
/// index judge the end of a scan by this.
pub(crate) const fn may_follow_last_mcu(code: u8) -> bool {
    matches!(code, 0xd0..=0xd7 | 0xd9 | 0xdc | 0xe0..=0xef | 0xfe)
}

/// How the entropy-coded data of a scan ends, as [`scan_data_end`] finds it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScanDataEnd {
    /// A marker other than a restart marker follows the data. The data ends
    /// at `data_end`, the first of any `0xFF` fill bytes before the marker
    /// (T.81 B.1.1.2); the marker's own `0xFF` is at `marker_offset`.
    Marker {
        data_end: usize,
        marker_offset: usize,
        code: u8,
    },
    /// The input ends first, after the data or inside a run of fill bytes
    /// that starts at `data_end`: the scan has no EOI.
    EndOfInput { data_end: usize },
}

/// Where the entropy-coded data that starts at `pos` ends, read past its
/// restart markers the way decoding reads a scan.
pub(crate) fn scan_data_end(bytes: &[u8], mut pos: usize) -> ScanDataEnd {
    loop {
        match next_entropy_marker(bytes, pos) {
            None => {
                return ScanDataEnd::EndOfInput {
                    data_end: bytes.len(),
                }
            }
            Some(EntropyMarker::Unterminated { fill_start }) => {
                return ScanDataEnd::EndOfInput {
                    data_end: fill_start,
                };
            }
            Some(EntropyMarker::Marker {
                code_pos,
                code: 0xD0..=0xD7,
                ..
            }) => pos = code_pos + 1,
            Some(EntropyMarker::Marker {
                fill_start,
                code_pos,
                code,
            }) => {
                return ScanDataEnd::Marker {
                    data_end: fill_start,
                    marker_offset: code_pos - 1,
                    code,
                };
            }
        }
    }
}

/// [`scan_data_end`] for the walk between the scans of a progressive or
/// split frame: the `(offset, code)` of the marker after the data, `None`
/// when the input ends straight after it, and [`JpegError::Truncated`] when
/// it ends inside fill bytes.
pub(crate) fn next_marker_after_entropy(
    bytes: &[u8],
    pos: usize,
) -> Result<Option<(usize, u8)>, JpegError> {
    match scan_data_end(bytes, pos) {
        ScanDataEnd::Marker {
            marker_offset,
            code,
            ..
        } => Ok(Some((marker_offset, code))),
        ScanDataEnd::EndOfInput { data_end } if data_end == bytes.len() => Ok(None),
        ScanDataEnd::EndOfInput { .. } => Err(JpegError::Truncated {
            offset: bytes.len(),
            expected: 1,
        }),
    }
}

/// Checks the restart markers in a scan's entropy-coded `data`, which ends
/// where the scan does, from `RST0` in order (T.81 B.2.1), and calls `visit`
/// with each one's code position in `data` and code. Stops at the first
/// other marker or at the end. Returns how many there are and where the
/// data before that marker ends. `base` is `data`'s offset in the input,
/// for error offsets.
pub(crate) fn walk_restart_markers(
    data: &[u8],
    base: usize,
    mut visit: impl FnMut(usize, u8) -> Result<(), JpegError>,
) -> Result<(u32, usize), JpegError> {
    let mut count = 0u32;
    let mut expected = 0xD0u8;
    let mut pos = 0;
    loop {
        match next_entropy_marker(data, pos) {
            Some(EntropyMarker::Marker {
                code_pos,
                code: code @ 0xD0..=0xD7,
                ..
            }) => {
                if code != expected {
                    return Err(JpegError::RestartMismatch {
                        offset: base + code_pos - 1,
                        expected: expected & 0x07,
                        found: code,
                    });
                }
                visit(code_pos, code)?;
                count = count.saturating_add(1);
                expected = if expected == 0xD7 { 0xD0 } else { expected + 1 };
                pos = code_pos + 1;
            }
            Some(
                EntropyMarker::Marker { fill_start, .. }
                | EntropyMarker::Unterminated { fill_start },
            ) => return Ok((count, fill_start)),
            None => return Ok((count, data.len())),
        }
    }
}

/// Checks that `bytes` opens with SOI (`FF D8`, T.81 B.2.1), as every JPEG
/// stream must; no fill bytes may precede it.
pub(crate) fn check_soi(bytes: &[u8]) -> Result<(), JpegError> {
    match bytes {
        [0xFF, 0xD8, ..] => Ok(()),
        [_, found, ..] => Err(JpegError::UnexpectedMarker {
            offset: 0,
            expected: MarkerKind::Soi,
            found: *found,
        }),
        short => Err(JpegError::Truncated {
            offset: 0,
            expected: 2 - short.len(),
        }),
    }
}

impl<'a> MarkerWalker<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            pos: 0,
            soi_seen: false,
        }
    }

    /// Read and consume the SOI marker (`FFD8`). Must be called before
    /// `next_marker`.
    pub(crate) fn read_soi(&mut self) -> Result<(), JpegError> {
        check_soi(self.bytes)?;
        self.pos = 2;
        self.soi_seen = true;
        Ok(())
    }

    /// Read the next marker. Returns `None` only when EOI is reached. SOS is
    /// returned as a normal length-prefixed marker — the entropy decoder is
    /// responsible for consuming the scan bytes that follow before the next
    /// marker can be read.
    ///
    /// Every marker must be preceded by at least one `0xFF` byte. If the next
    /// byte is not `0xFF`, the walker returns `JpegError::InvalidMarker`
    /// pointing at the unexpected byte — there is no "fall through to marker
    /// code" path, which prevents a stray `0x00` or random byte from being
    /// misinterpreted as a legal marker.
    pub(crate) fn next_marker(&mut self) -> Result<Option<Marker<'a>>, JpegError> {
        debug_assert!(self.soi_seen, "read_soi must be called before next_marker");

        // Require at least one 0xFF byte before the marker code. Consume any
        // additional 0xFF fill bytes per T.81 §B.1.1.2.
        if self.pos >= self.bytes.len() {
            return Err(JpegError::Truncated {
                offset: self.pos,
                expected: 2,
            });
        }
        if self.bytes[self.pos] != 0xFF {
            return Err(JpegError::InvalidMarker {
                offset: self.pos,
                marker: self.bytes[self.pos],
            });
        }
        while self.pos < self.bytes.len() && self.bytes[self.pos] == 0xFF {
            self.pos += 1;
        }
        if self.pos >= self.bytes.len() {
            return Err(JpegError::Truncated {
                offset: self.pos,
                expected: 1,
            });
        }
        let code = self.bytes[self.pos];
        let marker_offset = self.pos - 1; // safe: we consumed ≥1 0xFF
        self.pos += 1;

        match code {
            // `FF 00` is stuffing, not a marker; it has no place outside
            // entropy-coded data.
            0x00 => {
                return Err(JpegError::InvalidMarker {
                    offset: marker_offset,
                    marker: code,
                });
            }
            // EOI: end of image — terminates header walk.
            0xD9 => {
                return Ok(None);
            }
            // Other standalone markers have no payload.
            code if is_standalone_marker(code) => {
                return Ok(Some(Marker {
                    code,
                    offset: marker_offset,
                    payload: &[],
                }));
            }
            _ => {}
        }

        // Length-prefixed marker (including SOS).
        if self.pos + 2 > self.bytes.len() {
            return Err(JpegError::Truncated {
                offset: self.pos,
                expected: self.pos + 2 - self.bytes.len(),
            });
        }
        let length = u16::from_be_bytes([self.bytes[self.pos], self.bytes[self.pos + 1]]);
        if length < 2 {
            return Err(JpegError::InvalidSegmentLength {
                offset: self.pos,
                marker: code,
                length,
            });
        }
        let payload_len = (length as usize) - 2;
        if self.pos + 2 + payload_len > self.bytes.len() {
            return Err(JpegError::Truncated {
                offset: self.pos + 2,
                expected: self.pos + 2 + payload_len - self.bytes.len(),
            });
        }
        let payload = &self.bytes[self.pos + 2..self.pos + 2 + payload_len];
        self.pos += 2 + payload_len;
        Ok(Some(Marker {
            code,
            offset: marker_offset,
            payload,
        }))
    }

    /// Byte offset of the leading 0xFF of the most recently returned marker.
    /// Valid after `next_marker()` returned `None` (EOI) or `Some(Marker)`.
    pub(crate) fn position(&self) -> usize {
        self.pos
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn walker(bytes: &[u8]) -> MarkerWalker<'_> {
        let mut w = MarkerWalker::new(bytes);
        w.read_soi().unwrap();
        w
    }

    #[test]
    fn read_soi_accepts_valid_header() {
        let mut w = MarkerWalker::new(&[0xFF, 0xD8, 0xFF, 0xD9]);
        w.read_soi().unwrap();
    }

    #[test]
    fn read_soi_rejects_wrong_bytes() {
        let mut w = MarkerWalker::new(&[0x00, 0x00]);
        let err = w.read_soi().unwrap_err();
        assert!(matches!(
            err,
            JpegError::UnexpectedMarker {
                expected: MarkerKind::Soi,
                ..
            }
        ));
    }

    #[test]
    fn read_soi_rejects_truncated_input() {
        let mut w = MarkerWalker::new(&[0xFF]);
        let err = w.read_soi().unwrap_err();
        assert!(matches!(err, JpegError::Truncated { .. }));
    }

    #[test]
    fn next_marker_returns_none_at_eoi() {
        let mut w = walker(&[0xFF, 0xD8, 0xFF, 0xD9]);
        assert!(w.next_marker().unwrap().is_none());
    }

    #[test]
    fn next_marker_returns_sos_as_regular_marker() {
        // SOI + SOS len=12 + 10-byte payload + scan body + EOI
        let bytes = &[
            0xFF, 0xD8, 0xFF, 0xDA, 0x00, 0x0C, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0, 0x00, 0xFF,
            0xD9,
        ];
        let mut w = walker(bytes);
        let m = w.next_marker().unwrap().unwrap();
        assert_eq!(m.code, 0xDA);
        assert_eq!(m.payload.len(), 10);
    }

    #[test]
    fn next_marker_returns_payload_for_length_prefixed_marker() {
        // SOI + DQT (FFDB) len=5 with 3 payload bytes (len field counts itself) + EOI
        let bytes = &[
            0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x05, 0xAA, 0xBB, 0xCC, 0xFF, 0xD9,
        ];
        let mut w = walker(bytes);
        let m = w.next_marker().unwrap().unwrap();
        assert_eq!(m.code, 0xDB);
        assert_eq!(m.payload, &[0xAA, 0xBB, 0xCC]);
        assert!(w.next_marker().unwrap().is_none());
    }

    #[test]
    fn next_marker_rejects_length_less_than_two() {
        // SOI + DQT with length=1 (invalid)
        let bytes = &[0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x01];
        let mut w = walker(bytes);
        let err = w.next_marker().unwrap_err();
        assert!(matches!(
            err,
            JpegError::InvalidSegmentLength { length: 1, .. }
        ));
    }

    #[test]
    fn next_marker_rejects_truncated_payload() {
        // SOI + APP0 with length=100 but only 3 bytes of payload available
        let bytes = &[0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x64, 0xAA, 0xBB, 0xCC];
        let mut w = walker(bytes);
        let err = w.next_marker().unwrap_err();
        assert!(matches!(err, JpegError::Truncated { .. }));
    }

    #[test]
    fn next_marker_skips_fill_bytes() {
        // SOI + extra FFs before DQT
        let bytes = &[
            0xFF, 0xD8, 0xFF, 0xFF, 0xFF, 0xDB, 0x00, 0x03, 0xAA, 0xFF, 0xD9,
        ];
        let mut w = walker(bytes);
        let m = w.next_marker().unwrap().unwrap();
        assert_eq!(m.code, 0xDB);
        assert_eq!(m.payload, &[0xAA]);
    }

    #[test]
    fn next_marker_handles_standalone_rst() {
        let bytes = &[0xFF, 0xD8, 0xFF, 0xD0, 0xFF, 0xD9];
        let mut w = walker(bytes);
        let m = w.next_marker().unwrap().unwrap();
        assert_eq!(m.code, 0xD0);
        assert_eq!(m.payload, [] as [u8; 0]);
    }

    #[test]
    fn entropy_marker_scan_skips_stuffed_bytes_and_restart_markers() {
        let bytes = &[0x11, 0xFF, 0x00, 0x22, 0xFF, 0xD3, 0x33, 0xFF, 0xD9];

        assert_eq!(next_marker_after_entropy(bytes, 0), Ok(Some((7, 0xD9))));
    }

    #[test]
    fn entropy_marker_scan_skips_fill_bytes_before_marker() {
        let bytes = &[0x11, 0xFF, 0xFF, 0xFF, 0xDA];

        assert_eq!(next_marker_after_entropy(bytes, 0), Ok(Some((3, 0xDA))));
    }

    #[test]
    fn shared_entropy_scanner_reports_marker_fill_and_unterminated_runs() {
        // Stuffing, stuffing after fill bytes, a filled RST3, then a scan
        // that ends inside a 0xFF run.
        let bytes = &[
            0x12, 0xFF, 0x00, 0x34, 0xFF, 0xFF, 0x00, 0xFF, 0xFF, 0xD3, 0x56, 0xFF,
        ];
        assert_eq!(
            next_entropy_marker(bytes, 0),
            Some(EntropyMarker::Marker {
                fill_start: 7,
                code_pos: 9,
                code: 0xD3,
            })
        );
        assert_eq!(
            next_entropy_marker(bytes, 10),
            Some(EntropyMarker::Unterminated { fill_start: 11 })
        );
        assert_eq!(next_entropy_marker(&bytes[..7], 0), None);
        assert_eq!(next_entropy_marker(bytes, bytes.len()), None);
    }

    /// The entropy marker scan one byte at a time: the first run of `0xFF`
    /// bytes at or after `pos` that `0x00` stuffing doesn't end.
    fn reference_entropy_marker(bytes: &[u8], mut pos: usize) -> Option<EntropyMarker> {
        while pos < bytes.len() {
            if bytes[pos] != 0xFF {
                pos += 1;
                continue;
            }
            let fill_start = pos;
            let mut code_pos = pos + 1;
            while bytes.get(code_pos) == Some(&0xFF) {
                code_pos += 1;
            }
            match bytes.get(code_pos) {
                None => return Some(EntropyMarker::Unterminated { fill_start }),
                Some(0x00) => pos = code_pos + 1,
                Some(&code) => {
                    return Some(EntropyMarker::Marker {
                        fill_start,
                        code_pos,
                        code,
                    })
                }
            }
        }
        None
    }

    /// Entropy-like bytes with a stuffed `FF 00` every `stride` bytes.
    fn stuffed_entropy(len: usize, stride: usize) -> Vec<u8> {
        let mut bytes: Vec<u8> = (1..=0xFE).cycle().take(len).collect();
        for at in (stride..len.saturating_sub(1)).step_by(stride) {
            bytes[at] = 0xFF;
            bytes[at + 1] = 0x00;
        }
        bytes
    }

    #[test]
    fn entropy_marker_scan_finds_markers_at_every_block_offset() {
        // Markers, fill runs, and stuffing at every position across several
        // skipped blocks, including the first and last byte of a block.
        let len = 3 * STUFFED_BLOCK_BYTES + 7;
        for at in 0..len - 1 {
            for (code, fill) in [(0xD3, 0), (0xD9, 0), (0xDA, 2), (0x00, 2)] {
                let mut bytes = stuffed_entropy(len, 37);
                let end = (at + fill + 2).min(len);
                bytes[at..end].fill(0xFF);
                if let Some(byte) = bytes.get_mut(at + fill + 1) {
                    *byte = code;
                }
                for start in [0, 1, at.saturating_sub(1), at] {
                    assert_eq!(
                        next_entropy_marker(&bytes, start),
                        reference_entropy_marker(&bytes, start),
                        "marker {code:#04x} with {fill} fill bytes at {at}, scan from {start}"
                    );
                }
            }
        }
    }

    type SkipFn = fn(&[u8], usize) -> usize;

    /// Every block skip this CPU can run, the dispatching one first.
    fn skip_variants() -> Vec<(&'static str, SkipFn)> {
        let scalar: [(&'static str, SkipFn); 2] = [
            ("dispatch", skip_stuffed_blocks),
            ("portable", skip_stuffed_blocks_portable),
        ];
        #[cfg(target_arch = "x86_64")]
        let avx2: Option<(&'static str, SkipFn)> =
            crate::simd::x86::ExactAvx2::detect().map(|_| -> (&'static str, SkipFn) {
                ("avx2", |bytes, pos| {
                    crate::simd::x86::ExactAvx2::detect()
                        .map_or(pos, |avx2| skip_stuffed_blocks_avx2(avx2, bytes, pos))
                })
            });
        #[cfg(not(target_arch = "x86_64"))]
        let avx2: Option<(&'static str, SkipFn)> = None;
        scalar.into_iter().chain(avx2).collect()
    }

    #[test]
    fn stuffed_block_skip_stops_before_every_marker() {
        let bytes = stuffed_entropy(4 * STUFFED_BLOCK_BYTES, 29);
        for (name, skip) in skip_variants() {
            assert_eq!(
                skip(&bytes, 0),
                3 * STUFFED_BLOCK_BYTES,
                "{name}: stuffing-only blocks are skipped up to the last whole window"
            );
        }
        for at in 0..bytes.len() - 1 {
            let mut marked = bytes.clone();
            marked[at] = 0xFF;
            marked[at + 1] = 0xD0;
            let expected = reference_entropy_marker(&marked, 0);
            for (name, skip) in skip_variants() {
                let skipped = skip(&marked, 0);
                assert!(
                    skipped <= at,
                    "{name}: skipped to {skipped} past a marker at {at}"
                );
                assert_eq!(reference_entropy_marker(&marked, skipped), expected);
            }
        }
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig {
            cases: 2048,
            ..proptest::prelude::ProptestConfig::default()
        })]

        #[test]
        fn entropy_marker_scan_matches_byte_reference(
            bytes in proptest::collection::vec(
                proptest::prop_oneof![
                    4 => proptest::prelude::any::<u8>(),
                    2 => proptest::prelude::Just(0xFF_u8),
                    2 => proptest::prelude::Just(0x00_u8),
                    1 => 0xD0_u8..=0xDA,
                ],
                0..4 * STUFFED_BLOCK_BYTES,
            ),
            start in 0..4 * STUFFED_BLOCK_BYTES,
        ) {
            proptest::prop_assert_eq!(
                next_entropy_marker(&bytes, start),
                reference_entropy_marker(&bytes, start)
            );
            let skipped = skip_stuffed_blocks_portable(&bytes, start);
            for (_, skip) in skip_variants() {
                proptest::prop_assert_eq!(skip(&bytes, start), skipped);
            }
            proptest::prop_assert_eq!(
                reference_entropy_marker(&bytes, skipped.max(start)),
                reference_entropy_marker(&bytes, start)
            );
        }
    }

    #[test]
    fn entropy_marker_scan_rejects_trailing_fill() {
        let bytes = &[0x11, 0x22, 0xFF, 0xFF];

        assert!(matches!(
            next_marker_after_entropy(bytes, 0),
            Err(JpegError::Truncated {
                offset: 4,
                expected: 1
            })
        ));
    }

    #[test]
    fn next_marker_rejects_non_ff_byte_in_marker_position() {
        // After SOI, the parser expects 0xFF. A stray 0x00 must be an error,
        // not silently promoted to a marker code with negative offset.
        let bytes = &[0xFF, 0xD8, 0x00, 0xC0, 0xFF, 0xD9];
        let mut w = walker(bytes);
        let err = w.next_marker().unwrap_err();
        assert!(matches!(
            err,
            JpegError::InvalidMarker {
                marker: 0x00,
                offset: 2
            }
        ));
    }

    #[test]
    fn next_marker_rejects_random_byte_between_markers() {
        let bytes = &[0xFF, 0xD8, 0xAA, 0xC0, 0xFF, 0xD9];
        let mut w = walker(bytes);
        let err = w.next_marker().unwrap_err();
        assert!(matches!(err, JpegError::InvalidMarker { marker: 0xAA, .. }));
    }
}
