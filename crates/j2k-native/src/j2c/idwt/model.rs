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

/// A component after the transform.
pub(crate) struct ReconstructedComponent {
    /// Its samples, row by row.
    pub(crate) samples_f32: Vec<f32>,
    /// The buffer that will hold exact reversible integer coefficients.
    pub(crate) samples_i64: Vec<i64>,
    /// What the samples cover: the rectangle of the highest level that was
    /// reconstructed. It can be larger than the tile, so whoever copies them has
    /// to pick the part of the tile.
    pub(crate) area: Rect,
    /// Where the region IDWT left the last level.
    pub(crate) placement: IdwtPlacement,
    /// Whether the final level already applied the tile component's
    /// `SampleShift` in place so `store` can skip a second full-plane pass.
    pub(crate) shift_applied: bool,
    /// Whether `coefficients` hold the `i32` bits of an IDWT in lanes (see
    /// `super::integer`), without the level shift, which the store adds as
    /// it turns them into values.
    pub(crate) bits: bool,
}

/// Where [`ReconstructedComponent`] holds the last level for `store`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum IdwtPlacement {
    /// In `coefficients`, covering `rect`.
    #[default]
    Coefficients,
    /// In the padding of the component's `component_planes` plane, as the window
    /// `rect`, for `store` to compact in place.
    ChannelPadding,
    /// Already in the component's `component_planes` plane, without its level
    /// shift: `rect` is the last window, and `store` shifts its overlap with
    /// the tile and region in place.
    ChannelPlane,
}

impl ReconstructedComponent {
    /// Give the `f32` samples' memory back, as before any level was written.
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

/// What one level of the inverse transformation leaves behind.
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

/// A sub-band that one level of the inverse transformation reads.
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
