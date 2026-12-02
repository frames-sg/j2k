// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{JpegPlanCacheError, SharedJpegFastPacket, SharedJpegInput};
use crate::adapter::device_plan::DeviceBatchSummary;
use crate::adapter::fast_packet::FastPacketError;
use crate::adapter::fast_packet::JpegFastPacketFamily;
use crate::decoder::Decoder;
use crate::{ColorSpace, JpegError, Warning};

#[derive(Clone, Debug)]
#[doc(hidden)]
/// Result of the inspect-once fast-packet capability decision.
pub enum JpegFastPacketState {
    /// The input was inspected successfully but has no supported packet family.
    Unsupported,
    /// Exactly one validated fast-packet family is ready for an adapter.
    Ready(SharedJpegFastPacket),
    /// The input has a supported packet family, but its entropy-coded data
    /// is malformed, so no packet exists. CPU decode reports this damage for
    /// requests that read it and decodes requests that stop before it, so
    /// adapters with a CPU entropy route decode the input there; adapters
    /// that need a packet return this error.
    MalformedEntropy(FastPacketError),
    /// The packet is built, but its scan's last MCU is followed by data CPU
    /// decode accepts only as a recovery (`warning`, a
    /// [`Warning::ExtraneousData`]): strict decoding rejects requests that
    /// read the end of the scan, and lenient decoding decodes them. Adapters
    /// with a CPU entropy route decode the input there, as for
    /// [`Self::MalformedEntropy`], so [`JpegCachedPlan::fast_packet`] is
    /// `None`; adapters that need a packet take it from
    /// [`JpegCachedPlan::packet_for_decoder`], which applies the decoder's
    /// policy.
    NeedsRecovery {
        /// The packet a lenient decoder may decode.
        packet: SharedJpegFastPacket,
        /// What follows the scan's last MCU.
        warning: Warning,
    },
}

#[derive(Clone, Debug)]
#[doc(hidden)]
/// One inspect-once accelerator plan cached for one complete JPEG input.
pub struct JpegCachedPlan {
    input: SharedJpegInput,
    summary: DeviceBatchSummary,
    color_space: ColorSpace,
    packet_state: JpegFastPacketState,
}

impl JpegCachedPlan {
    /// Construct one inspected plan, validating any ready packet family.
    ///
    /// # Errors
    ///
    /// Returns an invariant error if a ready packet contradicts the device
    /// batch summary. Parse, header, allocation, and internal errors must be
    /// returned by callers before constructing a cached plan; they are not
    /// cached as [`JpegFastPacketState::Unsupported`] or
    /// [`JpegFastPacketState::MalformedEntropy`].
    pub fn try_new(
        input: SharedJpegInput,
        summary: DeviceBatchSummary,
        color_space: ColorSpace,
        packet_state: JpegFastPacketState,
    ) -> Result<Self, JpegPlanCacheError> {
        let family_count = usize::from(summary.matches_fast_420)
            + usize::from(summary.matches_fast_422)
            + usize::from(summary.matches_fast_444);
        match &packet_state {
            JpegFastPacketState::Unsupported
            | JpegFastPacketState::MalformedEntropy(_)
            | JpegFastPacketState::NeedsRecovery { .. }
                if family_count != 0 =>
            {
                return Err(JpegPlanCacheError::Invariant(
                    "unsupported JPEG packet has a fast-family device batch summary",
                ));
            }
            JpegFastPacketState::Ready(packet) => {
                let (matches, color_matches) = match packet.as_packet().family() {
                    JpegFastPacketFamily::Fast420 => {
                        (summary.matches_fast_420, color_space == ColorSpace::YCbCr)
                    }
                    JpegFastPacketFamily::Fast422 => {
                        (summary.matches_fast_422, color_space == ColorSpace::YCbCr)
                    }
                    JpegFastPacketFamily::Fast444 => (
                        summary.matches_fast_444,
                        matches!(color_space, ColorSpace::YCbCr | ColorSpace::Rgb),
                    ),
                };
                if family_count != 1 || !matches || !color_matches {
                    return Err(JpegPlanCacheError::Invariant(
                        "ready JPEG packet must match exactly one device family and color mode",
                    ));
                }
            }
            JpegFastPacketState::Unsupported
            | JpegFastPacketState::MalformedEntropy(_)
            | JpegFastPacketState::NeedsRecovery { .. } => {}
        }
        Ok(Self {
            input,
            summary,
            color_space,
            packet_state,
        })
    }

    /// Shared complete input bytes.
    #[must_use]
    pub const fn input(&self) -> &SharedJpegInput {
        &self.input
    }

    /// Inspect-once device batch summary.
    #[must_use]
    pub const fn batch_summary(&self) -> DeviceBatchSummary {
        self.summary
    }

    /// Inspect-once JPEG color interpretation used by adapter plane routing.
    #[must_use]
    pub const fn color_space(&self) -> ColorSpace {
        self.color_space
    }

    /// Explicit supported/unsupported packet state.
    #[must_use]
    pub const fn packet_state(&self) -> &JpegFastPacketState {
        &self.packet_state
    }

    /// Borrow the ready shared packet, if this is a supported family whose
    /// packet any decoder may decode.
    #[must_use]
    pub const fn fast_packet(&self) -> Option<&SharedJpegFastPacket> {
        match &self.packet_state {
            JpegFastPacketState::Unsupported
            | JpegFastPacketState::MalformedEntropy(_)
            | JpegFastPacketState::NeedsRecovery { .. } => None,
            JpegFastPacketState::Ready(packet) => Some(packet),
        }
    }

    /// The packet `decoder`, a decoder of this plan's input, may decode a
    /// whole image from, for adapters that decode only through packets:
    /// `None` when the input has no supported family, and the packet's error
    /// when its entropy-coded data is malformed. A packet whose scan end
    /// needs a recovery is the decoder's to accept: a strict decoder gets
    /// [`crate::JpegError::RecoveryRequired`], as CPU decode of the whole
    /// image returns. `None` for `decoder` judges by the default, strict
    /// options.
    ///
    /// # Errors
    ///
    /// Returns the malformed-entropy or recovery error described above.
    pub fn packet_for_decoder(
        &self,
        decoder: Option<&Decoder<'_>>,
    ) -> Result<Option<&SharedJpegFastPacket>, FastPacketError> {
        match &self.packet_state {
            JpegFastPacketState::Unsupported => Ok(None),
            JpegFastPacketState::Ready(packet) => Ok(Some(packet)),
            JpegFastPacketState::MalformedEntropy(error) => Err(error.clone()),
            JpegFastPacketState::NeedsRecovery { packet, warning } => {
                let warnings = core::slice::from_ref(warning);
                match decoder {
                    Some(decoder) => decoder.validate_completed_warnings(warnings)?,
                    None => {
                        return Err(JpegError::RecoveryRequired {
                            warning: warning.clone(),
                        }
                        .into());
                    }
                };
                Ok(Some(packet))
            }
        }
    }

    pub(super) fn retained_cache_bytes(&self) -> Result<usize, JpegPlanCacheError> {
        let input_bytes = self.input.retained_cache_bytes()?;
        let packet_bytes = match &self.packet_state {
            JpegFastPacketState::Unsupported | JpegFastPacketState::MalformedEntropy(_) => 0,
            JpegFastPacketState::Ready(packet)
            | JpegFastPacketState::NeedsRecovery { packet, .. } => packet.retained_cache_bytes()?,
        };
        input_bytes
            .checked_add(packet_bytes)
            .ok_or(JpegPlanCacheError::Invariant(
                "cached JPEG plan retained-byte count overflow",
            ))
    }
}
