// SPDX-License-Identifier: MIT OR Apache-2.0

//! Row-window reconstruction over retained direct-plan coefficient bands.

use crate::error::{bail, DecodingError, ValidationError};
use crate::j2c::idwt::window::WindowedLinePlan;
use crate::j2c::idwt::{IntRect, LineReconstruction, SubBandRows};
use crate::{J2kDirectBandId, J2kDirectGrayscalePlan, J2kDirectStoreStep, Result};

use super::{DirectComponentBandScratch, DirectComponentPlane, DirectWorkspaceBudget};

struct DirectBandRows<'a> {
    bands: &'a DirectComponentBandScratch,
    ids: alloc::vec::Vec<J2kDirectBandId>,
}

impl SubBandRows for DirectBandRows<'_> {
    fn prepare_row(&mut self, _sub_band: usize, _y: u32) -> Result<()> {
        Ok(())
    }

    fn samples(&self, sub_band: usize) -> (&[f32], IntRect, u32) {
        let Some(id) = self.ids.get(sub_band) else {
            return (&[], IntRect::from_ltrb(0, 0, 0, 0), 0);
        };
        let Some(band) = self.bands.active().iter().find(|band| band.band_id == *id) else {
            return (&[], IntRect::from_ltrb(0, 0, 0, 0), 0);
        };
        let rect = IntRect::try_from(band.rect).unwrap_or_else(|_| IntRect::from_ltrb(0, 0, 0, 0));
        (&band.coefficients, rect, band.rect.width())
    }
}

/// One component of the tile window validated by `WindowedImagePlan`.
struct WindowComponent<'a> {
    reconstruction: LineReconstruction<'a>,
    rows: DirectBandRows<'a>,
    store: J2kDirectStoreStep,
    copy: IntRect,
    metadata_bytes: usize,
}

impl<'a> WindowComponent<'a> {
    fn new(
        component: &J2kDirectGrayscalePlan,
        bands: &'a DirectComponentBandScratch,
        workspace: &'a mut DirectComponentPlane,
    ) -> Result<Self> {
        let (plan, store) = WindowedLinePlan::from_direct_steps(component)?
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        let reconstruction = plan.reconstruction(&mut workspace.samples)?;
        let metadata_bytes = plan
            .metadata_bytes()?
            .checked_add(reconstruction.metadata_bytes()?)
            .ok_or(ValidationError::ImageTooLarge)?;
        let copy = plan.copy_rect();
        let ids = plan
            .into_direct_band_ids()
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        Ok(Self {
            reconstruction,
            rows: DirectBandRows { bands, ids },
            store,
            copy,
            metadata_bytes,
        })
    }
}

fn write_rows<const N: usize>(
    mut components: [WindowComponent<'_>; N],
    budget: DirectWorkspaceBudget,
    mut write: impl FnMut(usize, usize, [&mut [f32]; N], f32) -> Result<()>,
) -> Result<()> {
    let metadata_bytes = components.iter().try_fold(0usize, |sum, component| {
        sum.checked_add(component.metadata_bytes)
            .ok_or(ValidationError::ImageTooLarge)
    })?;
    budget.validate_workspace(metadata_bytes)?;
    let store = components[0].store;
    let copy = components[0].copy;
    let pixels = crate::checked_decode_usize_product2(
        store.output_width as usize,
        store.output_height as usize,
    )?;
    for y in copy.y0..copy.y1 {
        // RGB transforms its three rows in place. Finish every component
        // before waiting for the lifting steps to release the first row.
        if N > 1 {
            for component in &mut components {
                component
                    .reconstruction
                    .finish_next_row(&mut component.rows)?;
            }
        }
        let mut samples: [&mut [f32]; N] = core::array::from_fn(|_| &mut [][..]);
        for (component, target) in components.iter_mut().zip(&mut samples) {
            let row = if N == 1 {
                component
                    .reconstruction
                    .next_row_final(&mut component.rows)?
            } else {
                component
                    .reconstruction
                    .next_row_unread(&mut component.rows)?
            }
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
            if row.y != y || row.samples.len() != copy.width() as usize {
                bail!(DecodingError::CodeBlockDecodeFailure);
            }
            *target = row.samples;
        }
        let dest_y = store
            .output_y
            .checked_add(y - copy.y0)
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        let first = (dest_y as usize)
            .checked_mul(store.output_width as usize)
            .and_then(|offset| offset.checked_add(store.output_x as usize))
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        write(pixels, first, samples, store.addend)?;
    }
    Ok(())
}

pub(super) fn reconstruct_windowed_gray(
    component: &J2kDirectGrayscalePlan,
    bands: &DirectComponentBandScratch,
    workspace: &mut DirectComponentPlane,
    output: &mut [u8],
    budget: DirectWorkspaceBudget,
) -> Result<()> {
    write_rows(
        [WindowComponent::new(component, bands, workspace)?],
        budget,
        |pixels, first, [row], addend| {
            crate::image::pack_direct_gray_window_row(
                output,
                pixels,
                first,
                row,
                component.bit_depth,
                component.signed,
                addend,
            )
        },
    )
}

pub(super) fn reconstruct_windowed_rgb(
    components: [&J2kDirectGrayscalePlan; 3],
    bands: [&DirectComponentBandScratch; 3],
    [red, green, blue]: [&mut DirectComponentPlane; 3],
    format: crate::image::NativeRgbFormat,
    output: &mut [u8],
    budget: DirectWorkspaceBudget,
) -> Result<()> {
    let windows = [
        WindowComponent::new(components[0], bands[0], red)?,
        WindowComponent::new(components[1], bands[1], green)?,
        WindowComponent::new(components[2], bands[2], blue)?,
    ];
    write_rows(windows, budget, |pixels, first, rows, _| {
        format.pack_window_row(output, pixels, first, rows)
    })
}
