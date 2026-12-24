// SPDX-License-Identifier: MIT OR Apache-2.0

//! The decoded components as interleaved 8-bit samples.

use alloc::vec::Vec;

use super::convert::{self, Plane, Window};
use crate::error::ColorError;
use crate::j2c::mct::DeferredMct;
use crate::j2c::DecodedComponentPlane;
use crate::jp2::DecodedImage;
use crate::math::{dispatch, Level};
use crate::{try_reserve_decode_elements, DecodeError, DecodingError, Result, ValidationError};

/// The most components packed without a list on the heap.
const FEW: usize = 4;

/// Fail unless `buf` has a byte for every sample of `image`.
pub(crate) fn validate_interleaved_output_buffer(
    image: &DecodedImage<'_, '_>,
    buf: &[u8],
) -> Result<()> {
    let components = &*image.decoded_components;
    let Some(first) = components.first() else {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    };
    let samples = first.samples_f32.without_padding().len();
    let needed = samples
        .checked_mul(components.len())
        .ok_or(ValidationError::ImageTooLarge)?;
    if buf.len() < needed {
        return Err(DecodingError::OutputBufferTooSmall.into());
    }
    Ok(())
}

/// Pack all samples of `image` into `buf`. If the decode left its inverse
/// component transform to the pack, 8-bit RGB runs both in one pass, and other
/// outputs transform first.
pub(crate) fn interleave_and_convert_after_mct(
    image: &mut DecodedImage<'_, '_>,
    buf: &mut [u8],
    mct: Option<DeferredMct>,
    first_ll: &[f32],
    scratch: [&mut [f32]; 2],
    parallel: bool,
) -> Result<()> {
    let Some(mct) = mct else {
        return interleave_and_convert(image, buf);
    };
    let components = &mut *image.decoded_components;
    let rgb8 = components.len() == 3 && components.iter().all(|one| one.sample_format.bits == 8);
    if rgb8 {
        let len = shortest(components);
        let Some(output) = len.checked_mul(3).and_then(|bytes| buf.get_mut(..bytes)) else {
            return Err(DecodingError::OutputBufferTooSmall.into());
        };
        let Some(planes) = components.first_chunk_mut::<3>() else {
            return Err(ColorError::Mct.into());
        };
        let planes = planes
            .each_mut()
            .map(|component| &mut component.samples_f32[..len]);
        return mct.pack_rgb8(planes, first_ll, scratch, output, parallel, pack_rgb8);
    }
    let Some([first, second, third]) = components.first_chunk_mut() else {
        return Err(ColorError::Mct.into());
    };
    let planes = (
        &mut first.samples_f32[..],
        &mut second.samples_f32[..],
        &mut third.samples_f32[..],
    );
    mct.apply(planes, parallel)?;
    interleave_and_convert(image, buf)
}

/// Pack all samples of `image` into the start of `buf`.
pub(crate) fn interleave_and_convert(
    image: &mut DecodedImage<'_, '_>,
    buf: &mut [u8],
) -> Result<()> {
    let samples = image
        .decoded_components
        .first()
        .map_or(0, |component| component.samples_f32.without_padding().len());
    let whole = Window {
        column: 0,
        row: 0,
        width: samples,
        height: 1,
        stride: samples,
    };
    pack(image.decoded_components, whole, buf)
}

/// Pack the region `roi` (x, y, width, height) of an image of `image_width`
/// columns into the start of `buf`.
pub(crate) fn interleave_and_convert_region(
    image: &mut DecodedImage<'_, '_>,
    image_width: usize,
    roi: (u32, u32, u32, u32),
    buf: &mut [u8],
) -> Result<()> {
    let (column, row, width, height) = roi;
    let window = Window {
        column: column as usize,
        row: row as usize,
        width: width as usize,
        height: height as usize,
        stride: image_width,
    };
    pack(image.decoded_components, window, buf)
}

fn pack(components: &[DecodedComponentPlane], window: Window, buf: &mut [u8]) -> Result<()> {
    let len = shortest(components);
    let planes = components.iter().map(|component| Plane {
        samples: &component.samples_f32[..len],
        precision: component.sample_format.bits,
    });
    let mut few = [Plane {
        samples: &[],
        precision: 8,
    }; FEW];
    let mut many = Vec::new();
    let planes = if let Some(few) = few.get_mut(..components.len()) {
        few.iter_mut().zip(planes).for_each(|(to, from)| *to = from);
        &*few
    } else {
        try_reserve_decode_elements(&mut many, components.len())?;
        many.extend(planes);
        &many
    };
    dispatch!(Level::new(), simd => convert::pack_window(simd, planes, window, buf))?;
    Ok(())
}

/// The samples that every component has.
fn shortest(components: &[DecodedComponentPlane]) -> usize {
    let lengths = components
        .iter()
        .map(|component| component.samples_f32.without_padding().len());
    lengths.min().unwrap_or(0)
}

/// Pack 8-bit RGB planes as interleaved bytes, rounded and saturated. Packs as
/// many pixels as all planes and `output` have.
pub fn pack_rgb8(planes: [&[f32]; 3], output: &mut [u8]) {
    let len = planes
        .iter()
        .map(|plane| plane.len())
        .fold(output.len() / 3, usize::min);
    let planes = planes.map(|plane| &plane[..len]);
    let packed = dispatch!(Level::new(), simd => convert::pack_3(simd, planes, output));
    debug_assert_eq!(packed, Ok(()), "the lengths agree");
}

impl From<convert::Error> for DecodeError {
    fn from(error: convert::Error) -> Self {
        match error {
            convert::Error::OutputTooShort => DecodingError::OutputBufferTooSmall,
            _ => DecodingError::CodeBlockDecodeFailure,
        }
        .into()
    }
}
