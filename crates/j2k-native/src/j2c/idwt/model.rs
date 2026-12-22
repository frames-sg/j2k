// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;

use super::super::build::SubBand;
use super::super::decode::DecompositionStorage;
use super::super::rect::IntRect;
use crate::{checked_decode_usize_product2, Result, ValidationError};

pub(crate) fn idwt_buffer_size(rect: IntRect) -> Result<(usize, usize)> {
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

/// The output from performing the IDWT operation.
pub(crate) struct IDWTOutput {
    /// The buffer that will hold the final coefficients.
    pub(crate) coefficients: Vec<f32>,
    /// The buffer that will hold exact reversible integer coefficients.
    pub(crate) coefficients_i64: Vec<i64>,
    /// The rect that the coefficients belong to. This will be equivalent
    /// to the rectangle that forms the smallest decomposition level. It does
    /// not have to be equivalent to the original size of the tile, as the
    /// sub-bands that form a tile aren't necessarily aligned to it. Therefore,
    /// the samples need to be trimmed to the tile rectangle afterward.
    pub(crate) rect: IntRect,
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

/// Where [`IDWTOutput`] holds the last level for `store`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum IdwtPlacement {
    /// In `coefficients`, covering `rect`.
    #[default]
    Coefficients,
    /// In the padding of the component's `channel_data` plane, as the window
    /// `rect`, for `store` to compact in place.
    ChannelPadding,
    /// Already in the component's `channel_data` plane, without its level
    /// shift: `rect` is the last window, and `store` shifts its overlap with
    /// the tile and region in place.
    ChannelPlane,
}

impl Default for IDWTOutput {
    fn default() -> Self {
        Self {
            coefficients: Vec::new(),
            coefficients_i64: Vec::new(),
            rect: IntRect::from_ltrb(0, 0, u32::MAX, u32::MAX),
            placement: IdwtPlacement::Coefficients,
            shift_applied: false,
            bits: false,
        }
    }
}

pub(super) struct IDWTTempOutput {
    pub(super) rect: IntRect,
}

#[derive(Clone, Copy)]
pub(super) enum InputSource {
    SubBand,
    Scratch,
    Output,
}

#[derive(Clone, Copy)]
pub(super) struct CoefficientSource<'a, T = f32> {
    pub(super) coefficients: &'a [T],
    pub(super) rect: IntRect,
    pub(super) stride: u32,
}

impl<'a, T: Copy + Default> CoefficientSource<'a, T> {
    pub(super) fn new(coefficients: &'a [T], rect: IntRect, stride: u32) -> Self {
        Self {
            coefficients,
            rect,
            stride,
        }
    }

    pub(super) fn from_sub_band(sub_band: &'a SubBand, coefficients: &'a [T]) -> Self {
        Self {
            coefficients: &coefficients[sub_band.coefficients.clone()],
            rect: sub_band.storage_rect,
            stride: sub_band.storage_rect.width(),
        }
    }

    pub(super) fn get(self, x: u32, y: u32) -> T {
        if x < self.rect.x0 || x >= self.rect.x1 || y < self.rect.y0 || y >= self.rect.y1 {
            return T::default();
        }
        let local_x = (x - self.rect.x0) as usize;
        let local_y = (y - self.rect.y0) as usize;
        self.coefficients[local_y * self.stride as usize + local_x]
    }
}

#[derive(Clone, Copy)]
pub(super) struct IDWTInputI64<'a> {
    pub(super) coefficients: &'a [i64],
}

impl<'a> IDWTInputI64<'a> {
    pub(super) fn from_sub_band(
        sub_band: &'a SubBand,
        storage: &'a DecompositionStorage<'_>,
    ) -> Self {
        IDWTInputI64 {
            coefficients: &storage.coefficients_i64[sub_band.coefficients.clone()],
        }
    }

    pub(super) fn from_output(coefficients: &'a [i64], _rect: IntRect) -> Self {
        IDWTInputI64 { coefficients }
    }
}

#[derive(Clone, Copy)]
pub(super) struct IDWTInput<'a> {
    pub(super) rect: IntRect,
    pub(super) coefficients: &'a [f32],
}

impl<'a> IDWTInput<'a> {
    pub(super) fn from_sub_band(
        sub_band: &'a SubBand,
        storage: &'a DecompositionStorage<'_>,
    ) -> Self {
        IDWTInput {
            rect: sub_band.rect,
            coefficients: &storage.coefficients[sub_band.coefficients.clone()],
        }
    }

    pub(super) fn from_output(coefficients: &'a [f32], rect: IntRect) -> Self {
        IDWTInput { rect, coefficients }
    }
}
