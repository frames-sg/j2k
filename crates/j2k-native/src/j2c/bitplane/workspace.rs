// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;
use core::ops::Range;

use super::super::block::{
    Block, BlockDecoder, Coded, Error, Mode, Orientation, PassObserver, Segment, Style,
};
use super::super::build::SubBandKind;
use super::super::codestream::CodeBlockStyle;
use super::reconstruction::MidpointReconstructor;
use super::{Coefficient, BITPLANE_BIT_SIZE};
use crate::error::{DecodingError, Result, ValidationError};
#[cfg(target_arch = "x86_64")]
use crate::math::{dispatch, Level};
use crate::measures::Dimensions;
use crate::{checked_decode_usize_product2, include_decode_elements, try_resize_decode_elements};

#[expect(clippy::cast_possible_truncation, reason = "63 fits")]
const MAX_BITPLANES: u8 = BITPLANE_BIT_SIZE as u8;

/// T.800 Table A.18.
const MAX_BLOCK_AREA: u32 = 4096;

#[derive(Clone, Copy)]
pub(crate) struct Part1BlockToDecode {
    pub(crate) size: Dimensions,
    /// T.800 B.10.5.
    pub(crate) zero_bit_planes: u8,
    pub(crate) pass_count: u8,
    /// Includes any ROI shift.
    pub(crate) magnitude_bit_planes: u8,
    pub(crate) sub_band_kind: SubBandKind,
    pub(crate) style: CodeBlockStyle,
    pub(crate) damage_is_error: bool,
}

impl Part1BlockToDecode {
    pub(super) const fn block_style(&self) -> Style {
        Style {
            bypass: self.style.bypass(),
            reset_contexts: self.style.reset(),
            terminate_each_pass: self.style.terminate_each_pass(),
            vertically_causal: self.style.vertically_causal(),
            // Only says how an encoder ended the segments.
            predictable_termination: false,
            segmentation_symbols: self.style.segmentation_symbols(),
        }
    }
}

/// T.800 D.1.
const STRIPE_ROWS: usize = 4;

/// Holds the last block as bit-planes and converts them to coefficients one
/// stripe at a time, which avoids a second copy of the block.
#[derive(Default)]
pub(crate) struct ClassicBlockWorkspace {
    decoder: BlockDecoder,
    /// The coefficients of one stripe, row by row without gaps.
    stripe: Vec<Coefficient>,
    /// Size of the last block; without rows if there is none.
    width: usize,
    height: usize,
    /// Whether the last block had nothing to decode, so all of it is zero.
    blank: bool,
    bitplanes: u8,
}

/// The maximum width and height can come from different blocks, so their
/// product can exceed the area that one block may have.
fn sizes_to_prepare(width: u32, height: u32) -> [(usize, usize); 2] {
    let wide = (width, height.min(MAX_BLOCK_AREA / width.max(1)));
    let tall = (width.min(MAX_BLOCK_AREA / height.max(1)), height);
    [wide, tall].map(|(width, height)| (width as usize, height as usize))
}

pub(crate) fn classic_decode_workspace_bytes(width: u32, height: u32) -> Result<usize> {
    let mut bytes = 0;
    coefficient_count(width, height)?;
    include_decode_elements::<Coefficient>(&mut bytes, stripe_len(width as usize, height)?)?;
    let decoder = sizes_to_prepare(width, height)
        .into_iter()
        .filter_map(|(width, height)| BlockDecoder::workspace_bytes(width, height, MAX_BITPLANES))
        .max()
        .unwrap_or(0);
    include_decode_elements::<u8>(&mut bytes, decoder)?;
    Ok(bytes)
}

fn coefficient_count(width: u32, height: u32) -> Result<usize> {
    checked_decode_usize_product2(width as usize, height as usize)
}

fn stripe_len(width: usize, height: u32) -> Result<usize> {
    checked_decode_usize_product2(width, (height as usize).min(STRIPE_ROWS))
}

impl ClassicBlockWorkspace {
    pub(crate) const fn empty() -> Self {
        Self {
            decoder: BlockDecoder::new(),
            stripe: Vec::new(),
            width: 0,
            height: 0,
            blank: true,
            bitplanes: 0,
        }
    }

    pub(crate) fn prepare(&mut self, width: u32, height: u32) -> Result<()> {
        self.discard();
        coefficient_count(width, height)?;
        self.stripe.clear();
        try_resize_decode_elements(&mut self.stripe, stripe_len(width as usize, height)?, 0)?;
        for (width, height) in sizes_to_prepare(width, height) {
            if width != 0 && height != 0 {
                self.decoder
                    .prepare(width, height, MAX_BITPLANES)
                    .map_err(decoding_error)?;
            }
        }
        Ok(())
    }

    pub(crate) fn allocated_bytes(&self) -> Result<usize> {
        let mut bytes = self.decoder.allocated_bytes();
        crate::j2c::allocation::include_elements::<Coefficient>(
            &mut bytes,
            self.stripe.capacity(),
        )?;
        Ok(bytes)
    }

    /// [`Self::decode`] must follow before there are rows.
    pub(super) fn start(&mut self, header: &Part1BlockToDecode) -> Result<()> {
        let bitplanes = header
            .magnitude_bit_planes
            .checked_sub(header.zero_bit_planes);
        self.discard();
        self.bitplanes = bitplanes.unwrap_or(0);
        if header.damage_is_error && bitplanes.is_none() {
            Err(DecodingError::InvalidBitplaneCount.into())
        } else if header.damage_is_error && header.pass_count > self.max_passes() {
            Err(DecodingError::TooManyCodingPasses.into())
        } else {
            coefficient_count(header.size.width, header.size.height).map(|_| ())
        }
    }

    pub(super) fn discard(&mut self) {
        self.width = 0;
        self.height = 0;
    }

    /// Coding passes that the block's bit-planes have: a cleanup pass for the
    /// first and three passes for each other one (T.800 D.3).
    fn max_passes(&self) -> u8 {
        (u32::from(self.bitplanes) * 3)
            .saturating_sub(2)
            .try_into()
            .unwrap_or(u8::MAX)
    }

    pub(super) fn has_passes(&self, header: &Part1BlockToDecode) -> bool {
        header.pass_count != 0
            && self.bitplanes != 0
            && header.size.width != 0
            && header.size.height != 0
    }

    /// Decode the block that [`Self::start`] prepared for. Passes beyond the
    /// last bit-plane are left out; a strict decode has rejected them.
    pub(super) fn decode<'a>(
        &mut self,
        header: &Part1BlockToDecode,
        segments: impl Iterator<Item = Segment<'a>>,
        observer: &mut impl PassObserver,
    ) -> Result<()> {
        self.blank = !self.has_passes(header);
        if self.blank {
            self.width = header.size.width as usize;
            self.height = header.size.height as usize;
            return Ok(());
        }
        let block = Block {
            width: header.size.width as usize,
            height: header.size.height as usize,
            orientation: match header.sub_band_kind {
                SubBandKind::LL => Orientation::LL,
                SubBandKind::HL => Orientation::HL,
                SubBandKind::LH => Orientation::LH,
                SubBandKind::HH => Orientation::HH,
            },
            style: header.block_style(),
        };
        let coded = Coded {
            bitplanes: self.bitplanes,
            passes: header.pass_count.min(self.max_passes()),
            segments: segments.filter(|segment| segment.passes != 0),
        };
        let mode = if header.damage_is_error {
            Mode::Strict
        } else {
            Mode::Lenient
        };
        let decoder = &mut self.decoder;
        // On x86-64 the decoder is compiled into the runtime dispatch, so
        // that it can use LZCNT and BMI2, which its shifts and bit scans
        // need for speed. ARM64 has their counterparts in its baseline.
        #[cfg(target_arch = "x86_64")]
        let result = dispatch!(Level::new(), simd => {
            let _ = simd;
            decoder.decode_planes(&block, coded, mode, observer)
        });
        #[cfg(not(target_arch = "x86_64"))]
        let result = decoder.decode_planes(&block, coded, mode, observer);
        result.map_err(decoding_error)?;
        self.width = block.width;
        self.height = block.height;
        Ok(())
    }

    pub(crate) fn try_for_each_row(
        &mut self,
        rows: Range<usize>,
        mut each: impl FnMut(usize, &[Coefficient]) -> Result<()>,
    ) -> Result<()> {
        let rows = rows.start..rows.end.min(self.height);
        if self.width == 0 || rows.is_empty() {
            return Ok(());
        }
        let Self {
            decoder,
            stripe: samples,
            width,
            ..
        } = self;
        let width = *width;
        let len = checked_decode_usize_product2(width, STRIPE_ROWS.min(self.height))?;
        if samples.len() < len {
            try_resize_decode_elements(samples, len, 0)?;
        }
        let samples = &mut samples[..len];
        if self.blank {
            samples.fill(0);
        }
        for stripe in rows.start / STRIPE_ROWS..rows.end.div_ceil(STRIPE_ROWS) {
            if !self.blank {
                #[cfg(target_arch = "x86_64")]
                dispatch!(Level::new(), simd => {
                    let _ = simd;
                    decoder.write_stripe(stripe, samples, width);
                });
                #[cfg(not(target_arch = "x86_64"))]
                decoder.write_stripe(stripe, samples, width);
            }
            let first = stripe * STRIPE_ROWS;
            for (row, coefficients) in (first..rows.end).zip(samples.chunks_exact(width)) {
                if row >= rows.start {
                    each(row, coefficients)?;
                }
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn coefficients_for_test(&mut self) -> Vec<Coefficient> {
        let mut block = Vec::new();
        self.try_for_each_row(0..usize::MAX, |_, row| {
            block.extend_from_slice(row);
            Ok(())
        })
        .expect("test allocation");
        block
    }

    pub(crate) fn midpoint_reconstructor(
        &self,
        number_of_coding_passes: u8,
        roi_shift: u8,
    ) -> MidpointReconstructor {
        MidpointReconstructor::new(self.bitplanes, number_of_coding_passes, roi_shift)
    }

    #[cfg(test)]
    pub(crate) fn reserve_coefficients_for_test(&mut self, additional: usize) {
        self.stripe.reserve(additional);
    }

    #[cfg(test)]
    pub(crate) fn coefficients_owner_for_test(&self) -> (*const Coefficient, usize) {
        (self.stripe.as_ptr(), self.stripe.capacity())
    }
}

fn decoding_error(error: Error) -> crate::error::DecodeError {
    match error {
        Error::OutOfMemory => DecodingError::HostAllocationFailed.into(),
        Error::InvalidSize => ValidationError::ImageTooLarge.into(),
        _ => DecodingError::CodeBlockDecodeFailure.into(),
    }
}
