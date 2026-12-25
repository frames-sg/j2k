// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;

use super::super::build::SubBandRecord;
use super::super::decode::TileRecords;
use crate::tiles::Rect;
use crate::{checked_decode_usize_product2, Result, ValidationError};

pub(crate) fn level_buffer_sizes(rect: Rect) -> Result<(usize, usize)> {
    let width = rect.width() as usize;
    let height = rect.height() as usize;
    let min = checked_decode_usize_product2(width, height)?;

    // Different sub-bands can be shifted by one sample, so include the
    // maximum padding that the interleave stage can require.
    let padded_width = width.checked_add(1).ok_or(ValidationError::ImageTooLarge)?;
    let padded_height = height
        .checked_add(1)
        .ok_or(ValidationError::ImageTooLarge)?;
    let max = checked_decode_usize_product2(padded_width, padded_height)?;
    Ok((min, max))
}

pub(crate) struct ReconstructedComponent {
    pub(crate) samples_f32: Vec<f32>,
    pub(crate) samples_i64: Vec<i64>,
    /// The highest reconstructed level can extend beyond the tile. Copy only
    /// the overlap.
    pub(crate) area: Rect,
    pub(crate) placement: IdwtPlacement,
    /// Skip the store's full-plane shift if reconstruction already applied
    /// `SampleShift`.
    pub(crate) shift_applied: bool,
    /// `samples_f32` holds unshifted `i32` bit patterns when set. The store
    /// converts and level-shifts them.
    pub(crate) bits: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum IdwtPlacement {
    /// The reconstructed component's sample buffer covers `area`.
    #[default]
    Coefficients,
    /// The store compacts `area` from channel padding in place.
    ChannelPadding,
    /// The store applies the level shift in place only where `area` overlaps
    /// the tile and region.
    ChannelPlane,
}

impl ReconstructedComponent {
    #[cfg(feature = "parallel")]
    pub(crate) fn forget_samples(&mut self) {
        self.placement = IdwtPlacement::Coefficients;
        self.samples_f32 = Vec::new();
        self.area = Rect::default();
    }
}

impl Default for ReconstructedComponent {
    fn default() -> Self {
        Self {
            samples_f32: Vec::new(),
            samples_i64: Vec::new(),
            area: Rect::spanning(0..u32::MAX, 0..u32::MAX),
            placement: IdwtPlacement::Coefficients,
            shift_applied: false,
            bits: false,
        }
    }
}

pub(super) struct ReconstructedLevel {
    pub(super) area: Rect,
}

#[derive(Clone, Copy)]
pub(super) struct CoefficientSource<'a, T = f32> {
    pub(super) coefficients: &'a [T],
    pub(super) rect: Rect,
    pub(super) stride: u32,
}

impl<'a, T: Copy + Default> CoefficientSource<'a, T> {
    pub(super) fn new(coefficients: &'a [T], rect: Rect, stride: u32) -> Self {
        Self {
            coefficients,
            rect,
            stride,
        }
    }

    pub(super) fn from_sub_band(sub_band: &'a SubBandRecord, coefficients: &'a [T]) -> Self {
        Self {
            coefficients: &coefficients[sub_band.coefficients.clone()],
            rect: sub_band.stored_area,
            stride: sub_band.stored_area.width(),
        }
    }

    pub(super) fn get(self, x: u32, y: u32) -> T {
        if x < self.rect.x.start()
            || x >= self.rect.x.end()
            || y < self.rect.y.start()
            || y >= self.rect.y.end()
        {
            return T::default();
        }
        let local_x = (x - self.rect.x.start()) as usize;
        let local_y = (y - self.rect.y.start()) as usize;
        self.coefficients[local_y * self.stride as usize + local_x]
    }
}

#[derive(Clone, Copy)]
pub(super) struct IntegerSubBandSamples<'a> {
    pub(super) samples: &'a [i64],
}

impl<'a> IntegerSubBandSamples<'a> {
    pub(super) fn from_sub_band(sub_band: &'a SubBandRecord, records: &'a TileRecords<'_>) -> Self {
        IntegerSubBandSamples {
            samples: &records.coefficients_i64[sub_band.coefficients.clone()],
        }
    }

    pub(super) fn from_output(samples: &'a [i64], _rect: Rect) -> Self {
        IntegerSubBandSamples { samples }
    }
}

#[derive(Clone, Copy)]
pub(super) struct SubBandSamples<'a> {
    pub(super) area: Rect,
    pub(super) samples: &'a [f32],
}

impl<'a> SubBandSamples<'a> {
    pub(super) fn from_sub_band(sub_band: &'a SubBandRecord, records: &'a TileRecords<'_>) -> Self {
        SubBandSamples {
            area: sub_band.area,
            samples: &records.coefficients_f32[sub_band.coefficients.clone()],
        }
    }

    pub(super) fn from_output(samples: &'a [f32], area: Rect) -> Self {
        SubBandSamples { area, samples }
    }
}
