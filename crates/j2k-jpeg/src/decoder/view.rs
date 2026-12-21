// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::error::JpegError;
use crate::info::{ColorSpace, DecodeOptions, Info, RestartIndex, SofKind};
use crate::parse::header::{parse_header, parse_header_with_external_live, ParsedHeader};
use j2k_core::{CompressedPayloadKind, PassthroughCandidate};

use super::core_traits::jpeg_passthrough_syntax;
use super::{find_component_index, restart_index_for_stream, DecodeIntegrity};

/// A parsed borrowed view of a JPEG stream.
#[derive(Debug)]
pub struct JpegView<'a> {
    pub(super) bytes: &'a [u8],
    pub(super) header: ParsedHeader,
    pub(super) info: Info,
    pub(super) options: DecodeOptions,
}

impl<'a> JpegView<'a> {
    /// Parse the stream into a borrowed view that can later build a decoder.
    ///
    /// # Errors
    ///
    /// Returns an error when the JPEG header is malformed or unsupported.
    pub fn parse(input: &'a [u8]) -> Result<Self, JpegError> {
        Self::parse_with_options(input, DecodeOptions::default())
    }

    /// Parse while charging an already-live owner baseline to parser metadata.
    ///
    /// # Errors
    ///
    /// Returns an error when the aggregate host budget is exceeded or the JPEG
    /// header is malformed or unsupported.
    #[doc(hidden)]
    pub fn parse_with_external_live(
        input: &'a [u8],
        external_live_bytes: usize,
    ) -> Result<Self, JpegError> {
        Self::parse_with_options_and_external_live(
            input,
            DecodeOptions::default(),
            external_live_bytes,
        )
    }

    /// Parse the stream with explicit decode options.
    ///
    /// # Errors
    ///
    /// Returns an error when the JPEG header is malformed or unsupported.
    pub fn parse_with_options(input: &'a [u8], options: DecodeOptions) -> Result<Self, JpegError> {
        let header = parse_header(input)?;
        Ok(Self::from_header(input, header, options))
    }

    pub(super) fn parse_with_options_and_external_live(
        input: &'a [u8],
        options: DecodeOptions,
        external_live_bytes: usize,
    ) -> Result<Self, JpegError> {
        let header = parse_header_with_external_live(input, external_live_bytes)?;
        Ok(Self::from_header(input, header, options))
    }

    fn from_header(input: &'a [u8], header: ParsedHeader, options: DecodeOptions) -> Self {
        let mut info = header.info();
        options.apply_to_info(&mut info);
        Self {
            bytes: input,
            header,
            info,
            options,
        }
    }

    /// Header-derived metadata for the parsed stream.
    #[must_use]
    pub fn info(&self) -> &Info {
        &self.info
    }

    /// Original compressed bytes backing this view.
    #[must_use]
    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Heap allocations retained alongside other admitted headers in a batch.
    #[doc(hidden)]
    pub fn retained_header_bytes(&self) -> Result<usize, JpegError> {
        self.header.retained_allocation_bytes()
    }

    pub(crate) fn parsed_header(&self) -> &ParsedHeader {
        &self.header
    }

    /// Return a byte-preserving passthrough candidate for the parsed JPEG
    /// process, including progressive and lossless SV1 streams.
    #[must_use]
    pub fn passthrough_candidate(&self) -> Option<PassthroughCandidate<'a>> {
        jpeg_passthrough_syntax(self).map(|transfer_syntax| {
            PassthroughCandidate::new(
                self.bytes,
                transfer_syntax,
                CompressedPayloadKind::JpegInterchange,
                self.info.to_core_info(),
            )
        })
    }

    /// Return the lossless JPEG predictor selection value from SOS.
    ///
    /// Returns `None` for DCT-based JPEG processes.
    #[must_use]
    pub fn lossless_predictor(&self) -> Option<u8> {
        if self.info.sof_kind != SofKind::Lossless {
            return None;
        }
        self.header.scan.as_ref().map(|scan| scan.ss)
    }

    /// Whether every scan of a split (multi-scan) lossless frame selects
    /// `predictor`; true for single-scan frames.
    pub(crate) fn split_lossless_scans_use_predictor(&self, predictor: u8) -> bool {
        self.header
            .progressive_scans
            .iter()
            .all(|parsed| parsed.scan.ss == predictor)
    }

    /// Build a restart index for a single 8-bit sequential scan.
    ///
    /// Offsets are absolute positions in the JPEG input. Without a nonzero
    /// restart interval this returns `Ok(None)`. Once all required restart
    /// markers are present, the index accepts the same trailing metadata
    /// and missing EOI as decoding. It reads markers only, so it cannot
    /// identify stray entropy bytes in the last interval.
    ///
    /// # Errors
    ///
    /// Returns [`JpegError::RestartMismatch`] if a different marker appears
    /// at a restart boundary, or [`JpegError::UnexpectedEoi`] if the input
    /// ends before that boundary. The view's strictness setting determines
    /// whether a stray restart or DNL after the last interval is accepted.
    /// Other frame types with a restart interval are unsupported.
    pub fn restart_index(&self) -> Result<Option<RestartIndex>, JpegError> {
        restart_index_for_stream(
            self.bytes,
            self.header.sos_offset,
            &self.info,
            self.info.restart_interval,
            DecodeIntegrity::sequential(self.options, self.info.sampling.len()),
        )
    }

    pub(crate) fn has_lossless_subsampled_color_capability_shape(&self) -> bool {
        if self.info.sof_kind != SofKind::Lossless
            || !matches!(self.info.color_space, ColorSpace::Rgb | ColorSpace::YCbCr)
            || self.info.sampling.len() != 3
            || !self
                .info
                .sampling
                .components()
                .iter()
                .any(|&(h, v)| h != 1 || v != 1)
            || (self.header.scan_count != 1 && self.header.progressive_scans.is_empty())
        {
            return false;
        }

        let Some(scan) = self.header.scan.as_ref() else {
            return false;
        };
        let split = !self.header.progressive_scans.is_empty();
        if !(1..=7).contains(&scan.ss)
            || scan.se != 0
            || scan.ah != 0
            || scan.al >= self.info.bit_depth
            || (scan.components.len() != 3 && !split)
        {
            return false;
        }

        scan.components.iter().all(|scan_component| {
            find_component_index(&self.header.component_ids, scan_component.id).is_some()
                && self
                    .header
                    .huffman_tables
                    .active_dc(scan_component.dc_table)
                    .is_some()
        })
    }
}
