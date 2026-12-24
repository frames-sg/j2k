// SPDX-License-Identifier: MIT OR Apache-2.0

//! Geometry and workspace ownership for row-streamed window reconstruction.

use alloc::vec::Vec;
use core::mem::size_of;

use super::super::codestream::Transformation;
use super::super::reversible_range::HeaderLevels;
use super::lines::{
    checked_row_samples, level_ring_samples, reconstruction_metadata_bytes, ring_samples,
    synthesis_scratch_samples, LineReconstruction,
};
use crate::error::{DecodingError, ValidationError};
use crate::tiles::Rect;
use crate::{
    J2kDirectBandId, J2kDirectGrayscalePlan, J2kDirectGrayscaleStep, J2kDirectStoreStep,
    J2kReferencedImageGeometry, J2kReferencedTilePlan, J2kWaveletTransform, Result,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WindowedImageKind {
    Gray,
    Rgb,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WindowedImageFormat {
    Gray { bit_depth: u8, signed: bool },
    Rgb { bit_depth: u8, signed: bool },
}

pub(crate) enum WindowedTileComponents<'a> {
    Gray(&'a J2kDirectGrayscalePlan),
    Rgb([&'a J2kDirectGrayscalePlan; 3]),
}

pub(crate) struct WindowedTile<'a> {
    pub(crate) tile: &'a J2kReferencedTilePlan,
    pub(crate) components: WindowedTileComponents<'a>,
    pub(crate) stores: [J2kDirectStoreStep; 3],
}

/// Allocation-free validation of a dense, ordered multi-tile cropped output.
pub(crate) struct WindowedImagePlan<'a> {
    geometry: J2kReferencedImageGeometry<'a>,
    kind: WindowedImageKind,
    output_dimensions: (u32, u32),
    payload_record_count: usize,
}

impl<'a> WindowedImagePlan<'a> {
    /// Validate reversible Gray or RGB tile geometry and dense destination
    /// coverage. Returns `None` when any tile has no active IDWT level.
    pub(crate) fn new(geometry: J2kReferencedImageGeometry<'a>) -> Result<Option<Self>> {
        let output = geometry.output_rect();
        let output_dimensions = (output.width(), output.height());
        let full = geometry.full_dimensions();
        if geometry.is_empty()
            || output_dimensions.0 == 0
            || output_dimensions.1 == 0
            || output.x1 > full.0
            || output.y1 > full.1
        {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        let kind = if geometry.is_grayscale() {
            WindowedImageKind::Gray
        } else if geometry.is_color() {
            WindowedImageKind::Rgb
        } else {
            return Ok(None);
        };
        if geometry.uniform_wavelet_transform() != Some(J2kWaveletTransform::Reversible53) {
            return Ok(None);
        }

        let mut previous_tile = None;
        let mut format = None;
        let mut payload_record_count = 0usize;
        let mut row_y0 = 0u32;
        let mut row_y1 = 0u32;
        let mut next_x = 0u32;
        for (index, tile) in geometry.tiles().iter().enumerate() {
            if previous_tile.is_some_and(|previous| tile.tile_index() <= previous)
                || tile.payload_records().first_record != payload_record_count
            {
                return Err(DecodingError::CodeBlockDecodeFailure.into());
            }
            previous_tile = Some(tile.tile_index());
            payload_record_count = tile
                .payload_records()
                .end_record()
                .ok_or(DecodingError::CodeBlockDecodeFailure)?;
            validate_tile_rects(
                tile,
                output,
                output_dimensions,
                index,
                &mut row_y0,
                &mut row_y1,
                &mut next_x,
            )?;
            let tile_format = tile_format(tile, kind)?;
            if format.is_some_and(|existing| existing != tile_format) {
                return Ok(None);
            }
            format = Some(tile_format);
            if validated_tile(tile, kind, output_dimensions)?.is_none() {
                return Ok(None);
            }
        }
        if next_x != output_dimensions.0 || row_y1 != output_dimensions.1 {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        Ok(Some(Self {
            geometry,
            kind,
            output_dimensions,
            payload_record_count,
        }))
    }

    pub(crate) const fn payload_record_count(&self) -> usize {
        self.payload_record_count
    }

    pub(crate) fn tiles(&self) -> WindowedTileIter<'a> {
        WindowedTileIter {
            tiles: self.geometry.tiles().iter(),
            kind: self.kind,
            output_dimensions: self.output_dimensions,
        }
    }
}

pub(crate) struct WindowedTileIter<'a> {
    tiles: core::slice::Iter<'a, J2kReferencedTilePlan>,
    kind: WindowedImageKind,
    output_dimensions: (u32, u32),
}

impl<'a> Iterator for WindowedTileIter<'a> {
    type Item = Result<WindowedTile<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        self.tiles.next().map(|tile| {
            validated_tile(tile, self.kind, self.output_dimensions)
                .and_then(|tile| tile.ok_or_else(|| DecodingError::CodeBlockDecodeFailure.into()))
        })
    }
}

fn validate_tile_rects(
    tile: &J2kReferencedTilePlan,
    output: crate::J2kRect,
    dimensions: (u32, u32),
    index: usize,
    row_y0: &mut u32,
    row_y1: &mut u32,
    next_x: &mut u32,
) -> Result<()> {
    let decoded = tile.decoded_rect();
    let destination = tile.destination_rect();
    if destination.width() == 0
        || destination.height() == 0
        || destination.x1 > dimensions.0
        || destination.y1 > dimensions.1
        || output.x0.checked_add(destination.x0) != Some(decoded.x0)
        || output.y0.checked_add(destination.y0) != Some(decoded.y0)
        || output.x0.checked_add(destination.x1) != Some(decoded.x1)
        || output.y0.checked_add(destination.y1) != Some(decoded.y1)
    {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    if index == 0 {
        if destination.x0 != 0 || destination.y0 != 0 {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        *row_y0 = 0;
        *row_y1 = destination.y1;
        *next_x = destination.x1;
        return Ok(());
    }
    if destination.y0 == *row_y0 {
        if destination.y1 != *row_y1 || destination.x0 != *next_x {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
    } else {
        if *next_x != dimensions.0 || destination.x0 != 0 || destination.y0 != *row_y1 {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        *row_y0 = destination.y0;
        *row_y1 = destination.y1;
    }
    *next_x = destination.x1;
    Ok(())
}

fn validated_tile(
    tile: &J2kReferencedTilePlan,
    kind: WindowedImageKind,
    output_dimensions: (u32, u32),
) -> Result<Option<WindowedTile<'_>>> {
    let (components, stores) = match kind {
        WindowedImageKind::Gray => {
            let component = tile
                .grayscale_geometry()
                .ok_or(DecodingError::CodeBlockDecodeFailure)?;
            let Some(store) = WindowedLinePlan::direct_store(component)? else {
                return Ok(None);
            };
            (WindowedTileComponents::Gray(component), [store; 3])
        }
        WindowedImageKind::Rgb => {
            let color = tile
                .color_geometry()
                .ok_or(DecodingError::CodeBlockDecodeFailure)?;
            let [component0, component1, component2] = color.component_plans.as_slice() else {
                return Err(DecodingError::CodeBlockDecodeFailure.into());
            };
            let rgb_components = [component0, component1, component2];
            let (Some(store0), Some(store1), Some(store2)) = (
                WindowedLinePlan::direct_store(component0)?,
                WindowedLinePlan::direct_store(component1)?,
                WindowedLinePlan::direct_store(component2)?,
            ) else {
                return Ok(None);
            };
            let rgb_stores = [store0, store1, store2];
            if !matching_store_geometry(rgb_stores) {
                return Err(DecodingError::CodeBlockDecodeFailure.into());
            }
            (WindowedTileComponents::Rgb(rgb_components), rgb_stores)
        }
    };
    let destination = tile.destination_rect();
    let store = stores[0];
    if (store.output_width, store.output_height) != output_dimensions
        || store.output_x != destination.x0
        || store.output_y != destination.y0
        || store.copy_width != destination.width()
        || store.copy_height != destination.height()
    {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    Ok(Some(WindowedTile {
        tile,
        components,
        stores,
    }))
}

fn tile_format(
    tile: &J2kReferencedTilePlan,
    kind: WindowedImageKind,
) -> Result<WindowedImageFormat> {
    let format = match kind {
        WindowedImageKind::Gray => {
            let component = tile
                .grayscale_geometry()
                .ok_or(DecodingError::CodeBlockDecodeFailure)?;
            WindowedImageFormat::Gray {
                bit_depth: component.bit_depth,
                signed: component.signed,
            }
        }
        WindowedImageKind::Rgb => {
            let color = tile
                .color_geometry()
                .ok_or(DecodingError::CodeBlockDecodeFailure)?;
            let [component0, component1, component2] = color.component_plans.as_slice() else {
                return Err(DecodingError::CodeBlockDecodeFailure.into());
            };
            let [bit_depth, bit_depth1, bit_depth2] = color.bit_depths;
            if bit_depth1 != bit_depth
                || bit_depth2 != bit_depth
                || color.transform != J2kWaveletTransform::Reversible53
                || [component0, component1, component2]
                    .iter()
                    .any(|component| {
                        component.bit_depth != bit_depth || component.signed != component0.signed
                    })
            {
                return Err(DecodingError::CodeBlockDecodeFailure.into());
            }
            WindowedImageFormat::Rgb {
                bit_depth,
                signed: component0.signed,
            }
        }
    };
    let (bit_depth, signed) = match format {
        WindowedImageFormat::Gray { bit_depth, signed }
        | WindowedImageFormat::Rgb { bit_depth, signed } => (bit_depth, signed),
    };
    if !((!signed && (1..=16).contains(&bit_depth)) || (signed && (9..=16).contains(&bit_depth))) {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    Ok(format)
}

fn matching_store_geometry(stores: [J2kDirectStoreStep; 3]) -> bool {
    let first = stores[0];
    stores[1..].iter().all(|store| {
        store.input_rect == first.input_rect
            && store.source_x == first.source_x
            && store.source_y == first.source_y
            && store.copy_width == first.copy_width
            && store.copy_height == first.copy_height
            && store.output_width == first.output_width
            && store.output_height == first.output_height
            && store.output_x == first.output_x
            && store.output_y == first.output_y
    })
}

pub(crate) struct WindowScratchSize {
    pub(crate) samples: usize,
    pub(crate) metadata_bytes: usize,
}

/// The geometry-independent owner of one component's cropped row IDWT.
///
/// `windows` already include the synthesis halo chosen by the ROI planner.
/// Band slots address the caller's [`super::SubBandRows`] implementation; the
/// first LL slot is read only by the coarsest level, and each later level uses
/// the previous level's reconstructed output as its LL input.
pub(crate) struct WindowedLinePlan {
    windows: Vec<Rect>,
    sub_bands: Vec<[usize; 3]>,
    ll_sub_band: usize,
    transform: Transformation,
    copy: Rect,
    /// With the data check (see `decode::reversible_exact`), the levels the
    /// header proves exact, and the decomposition of the first window.
    checked: Option<(HeaderLevels, usize)>,
    /// Whether the levels lift in `i32` lanes (see `super::integer`),
    /// unchecked.
    lanes: bool,
    direct_band_ids: Option<Vec<J2kDirectBandId>>,
}

impl WindowedLinePlan {
    /// Own a validated explicit window plan whose band slots are already
    /// mapped into the caller's [`super::SubBandRows`] implementation. Its
    /// levels run the data check, or lift in `i32` lanes, as `(checked,
    /// lanes)` say; never both.
    pub(crate) fn new(
        windows: Vec<Rect>,
        sub_bands: Vec<[usize; 3]>,
        ll_sub_band: usize,
        transform: Transformation,
        copy: Rect,
        (checked, lanes): (Option<(&HeaderLevels, usize)>, bool),
    ) -> Result<Self> {
        Self::validate(
            &windows,
            &sub_bands,
            transform,
            copy,
            (checked.is_some(), lanes),
        )?;
        Ok(Self {
            windows,
            sub_bands,
            ll_sub_band,
            transform,
            copy,
            checked: checked.map(|(levels, first)| (*levels, first)),
            lanes,
            direct_band_ids: None,
        })
    }

    /// Build the window plan and band-slot mapping from a retained direct
    /// component plan. Returns `None` when the plan has no IDWT level.
    ///
    /// The returned store places the crop in the output. The band identifiers
    /// are in the slot order read through [`super::SubBandRows`].
    pub(crate) fn from_direct_steps(
        plan: &J2kDirectGrayscalePlan,
    ) -> Result<Option<(Self, J2kDirectStoreStep)>> {
        let Some(summary) = direct_summary(plan)? else {
            return Ok(None);
        };
        let level_count = summary.level_count;
        let mut windows = Vec::new();
        let mut sub_bands = Vec::new();
        let mut band_ids = Vec::new();
        windows
            .try_reserve_exact(level_count)
            .map_err(|_| DecodingError::HostAllocationFailed)?;
        sub_bands
            .try_reserve_exact(level_count)
            .map_err(|_| DecodingError::HostAllocationFailed)?;
        let band_count = level_count
            .checked_mul(3)
            .and_then(|count| count.checked_add(1))
            .ok_or(ValidationError::ImageTooLarge)?;
        band_ids
            .try_reserve_exact(band_count)
            .map_err(|_| DecodingError::HostAllocationFailed)?;

        for step in &plan.steps {
            let J2kDirectGrayscaleStep::Idwt(idwt) = step else {
                continue;
            };
            if band_ids.is_empty() {
                band_ids.push(idwt.ll_band_id);
            }
            let first = band_ids.len();
            band_ids.extend([idwt.hl_band_id, idwt.lh_band_id, idwt.hh_band_id]);
            sub_bands.push([first, first + 1, first + 2]);
            windows.push(Rect::try_from(idwt.rect)?);
        }
        let mut windowed = Self::new(
            windows,
            sub_bands,
            0,
            summary.transform,
            summary.copy,
            (None, false),
        )?;
        windowed.direct_band_ids = Some(band_ids);
        Ok(Some((windowed, summary.store)))
    }

    /// Size the retained f32 row storage and the live geometry and reconstruction descriptors.
    pub(crate) fn direct_scratch_size(
        plan: &J2kDirectGrayscalePlan,
    ) -> Result<Option<WindowScratchSize>> {
        let Some(summary) = direct_summary(plan)? else {
            return Ok(None);
        };
        let mut workspace_elements = 0usize;
        let mut widest = 0usize;
        for step in &plan.steps {
            let J2kDirectGrayscaleStep::Idwt(idwt) = step else {
                continue;
            };
            let window = Rect::try_from(idwt.rect)?;
            widest = widest.max(window.width() as usize);
            workspace_elements = workspace_elements
                .checked_add(level_ring_samples(window, summary.transform)?)
                .ok_or(ValidationError::ImageTooLarge)?;
        }
        workspace_elements = workspace_elements
            .checked_add(synthesis_scratch_samples(widest)?)
            .ok_or(ValidationError::ImageTooLarge)?;
        Ok(Some(WindowScratchSize {
            samples: workspace_elements,
            metadata_bytes: requested_direct_metadata_bytes(summary.level_count)?,
        }))
    }

    /// Validated final store for a direct plan with active IDWT levels.
    pub(crate) fn direct_store(
        plan: &J2kDirectGrayscalePlan,
    ) -> Result<Option<J2kDirectStoreStep>> {
        Ok(direct_summary(plan)?.map(|summary| summary.store))
    }

    /// Exact f32 elements required beside decoded band storage.
    pub(crate) fn workspace_elements(&self) -> Result<usize> {
        let rings = ring_samples(self.windows.iter().copied(), self.transform)?;
        if self.checked.is_none() {
            return Ok(rings);
        }
        rings
            .checked_add(checked_row_samples(&self.windows))
            .ok_or(ValidationError::ImageTooLarge.into())
    }

    /// Bytes retained by this plan's owned geometry and direct-band mapping.
    pub(crate) fn metadata_bytes(&self) -> Result<usize> {
        self.windows
            .capacity()
            .checked_mul(size_of::<Rect>())
            .and_then(|bytes| {
                self.sub_bands
                    .capacity()
                    .checked_mul(size_of::<[usize; 3]>())
                    .and_then(|sub_bands| bytes.checked_add(sub_bands))
            })
            .and_then(|bytes| {
                self.direct_band_ids.as_ref().map_or(Some(bytes), |ids| {
                    ids.capacity()
                        .checked_mul(size_of::<J2kDirectBandId>())
                        .and_then(|ids| bytes.checked_add(ids))
                })
            })
            .ok_or(ValidationError::ImageTooLarge.into())
    }

    /// Direct-plan band identifiers in the slot order read by reconstruction.
    pub(crate) fn into_direct_band_ids(self) -> Option<Vec<J2kDirectBandId>> {
        self.direct_band_ids
    }

    /// Start reconstruction in an exactly admitted workspace.
    pub(crate) fn reconstruction<'r>(
        &self,
        workspace: &'r mut [f32],
    ) -> Result<LineReconstruction<'r>> {
        if workspace.len() < self.workspace_elements()? {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        LineReconstruction::build(
            &self.sub_bands,
            &self.windows,
            self.ll_sub_band,
            self.transform,
            workspace,
            self.copy,
            (
                self.checked
                    .as_ref()
                    .map(|(levels, first)| (levels, *first)),
                self.lanes,
            ),
        )
    }

    /// Whether the reconstruction runs the data check.
    pub(crate) const fn is_checked(&self) -> bool {
        self.checked.is_some()
    }

    pub(crate) fn output_window(&self) -> Rect {
        self.windows[self.windows.len() - 1]
    }

    /// Absolute source rectangle whose rows reconstruction returns.
    pub(crate) const fn copy_rect(&self) -> Rect {
        self.copy
    }

    fn validate(
        windows: &[Rect],
        sub_bands: &[[usize; 3]],
        transform: Transformation,
        copy: Rect,
        (checked, lanes): (bool, bool),
    ) -> Result<()> {
        if windows.is_empty()
            || windows.len() != sub_bands.len()
            || windows.iter().any(|window| window.is_empty())
            || ((checked || lanes) && transform != Transformation::Reversible53)
            || (checked && lanes)
        {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        let output = windows[windows.len() - 1];
        if copy.x.start() < output.x.start()
            || copy.y.start() < output.y.start()
            || copy.x.end() > output.x.end()
            || copy.y.end() > output.y.end()
        {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        Ok(())
    }
}

fn requested_direct_metadata_bytes(level_count: usize) -> Result<usize> {
    let band_count = level_count
        .checked_mul(3)
        .and_then(|count| count.checked_add(1))
        .ok_or(ValidationError::ImageTooLarge)?;
    let reconstruction = reconstruction_metadata_bytes(level_count)?;
    level_count
        .checked_mul(size_of::<Rect>())
        .and_then(|bytes| {
            level_count
                .checked_mul(size_of::<[usize; 3]>())
                .and_then(|sub_bands| bytes.checked_add(sub_bands))
        })
        .and_then(|bytes| {
            band_count
                .checked_mul(size_of::<J2kDirectBandId>())
                .and_then(|ids| bytes.checked_add(ids))
        })
        .and_then(|bytes| bytes.checked_add(reconstruction))
        .ok_or(ValidationError::ImageTooLarge.into())
}

struct DirectSummary {
    level_count: usize,
    transform: Transformation,
    store: J2kDirectStoreStep,
    copy: Rect,
}

fn direct_summary(plan: &J2kDirectGrayscalePlan) -> Result<Option<DirectSummary>> {
    let mut level_count = 0usize;
    let mut transform = None;
    let mut previous_output = None;
    let mut last_window = None;
    let mut store = None;
    for step in &plan.steps {
        let idwt = match step {
            J2kDirectGrayscaleStep::ClassicSubBand(_) | J2kDirectGrayscaleStep::HtSubBand(_) => {
                if previous_output.is_some() || store.is_some() {
                    return Err(DecodingError::CodeBlockDecodeFailure.into());
                }
                continue;
            }
            J2kDirectGrayscaleStep::Store(next) => {
                if store.replace(*next).is_some() {
                    return Err(DecodingError::CodeBlockDecodeFailure.into());
                }
                continue;
            }
            J2kDirectGrayscaleStep::Idwt(idwt) => {
                if store.is_some() {
                    return Err(DecodingError::CodeBlockDecodeFailure.into());
                }
                idwt
            }
        };
        if previous_output.is_some_and(|previous| idwt.ll_band_id != previous) {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        let current_transform = wavelet_transform(idwt.transform);
        if transform.is_some_and(|existing| existing != current_transform) {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        transform = Some(current_transform);
        previous_output = Some(idwt.output_band_id);
        last_window = Some(Rect::try_from(idwt.rect)?);
        level_count = level_count
            .checked_add(1)
            .ok_or(ValidationError::ImageTooLarge)?;
    }
    if level_count == 0 {
        return store
            .map(|_| None)
            .ok_or_else(|| DecodingError::CodeBlockDecodeFailure.into());
    }
    let store = store.ok_or(DecodingError::CodeBlockDecodeFailure)?;
    if Some(store.input_band_id) != previous_output {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    let input = Rect::try_from(store.input_rect)?;
    if last_window != Some(input)
        || plan.dimensions != (store.output_width, store.output_height)
        || store
            .output_x
            .checked_add(store.copy_width)
            .is_none_or(|x1| x1 > store.output_width)
        || store
            .output_y
            .checked_add(store.copy_height)
            .is_none_or(|y1| y1 > store.output_height)
    {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    let x0 = input
        .x
        .start()
        .checked_add(store.source_x)
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    let y0 = input
        .y
        .start()
        .checked_add(store.source_y)
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    let copy = Rect::spanning(
        x0..x0
            .checked_add(store.copy_width)
            .ok_or(DecodingError::CodeBlockDecodeFailure)?,
        y0..y0
            .checked_add(store.copy_height)
            .ok_or(DecodingError::CodeBlockDecodeFailure)?,
    );
    if copy.x.end() > input.x.end() || copy.y.end() > input.y.end() {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    Ok(Some(DirectSummary {
        level_count,
        transform: transform.ok_or(DecodingError::CodeBlockDecodeFailure)?,
        store,
        copy,
    }))
}

fn wavelet_transform(transform: J2kWaveletTransform) -> Transformation {
    match transform {
        J2kWaveletTransform::Reversible53 => Transformation::Reversible53,
        J2kWaveletTransform::Irreversible97 => Transformation::Irreversible97,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        J2kDirectIdwtStep, J2kRect, J2kReferencedClassicPlan, J2kReferencedPayloadRecordSpan,
        J2kReferencedTileGeometry, J2kReferencedTilePlan,
    };

    fn rect(x0: u32, y0: u32, x1: u32, y1: u32) -> J2kRect {
        J2kRect { x0, y0, x1, y1 }
    }

    fn idwt(
        output_band_id: u32,
        ll_band_id: u32,
        high_band_id: u32,
        output: J2kRect,
    ) -> J2kDirectGrayscaleStep {
        J2kDirectGrayscaleStep::Idwt(J2kDirectIdwtStep {
            output_band_id,
            rect: output,
            transform: J2kWaveletTransform::Reversible53,
            ll_band_id,
            ll: rect(
                0,
                0,
                output.width().div_ceil(2),
                output.height().div_ceil(2),
            ),
            hl_band_id: high_band_id,
            hl: rect(0, 0, output.width() / 2, output.height().div_ceil(2)),
            lh_band_id: high_band_id + 1,
            lh: rect(0, 0, output.width().div_ceil(2), output.height() / 2),
            hh_band_id: high_band_id + 2,
            hh: rect(0, 0, output.width() / 2, output.height() / 2),
        })
    }

    fn direct_plan() -> J2kDirectGrayscalePlan {
        J2kDirectGrayscalePlan {
            dimensions: (5, 3),
            bit_depth: 16,
            signed: false,
            steps: alloc::vec![
                idwt(20, 10, 11, rect(2, 3, 7, 7)),
                idwt(30, 20, 21, rect(4, 6, 11, 11)),
                J2kDirectGrayscaleStep::Store(J2kDirectStoreStep {
                    input_band_id: 30,
                    input_rect: rect(4, 6, 11, 11),
                    source_x: 1,
                    source_y: 1,
                    copy_width: 5,
                    copy_height: 3,
                    output_width: 5,
                    output_height: 3,
                    output_x: 0,
                    output_y: 0,
                    addend: 0.0,
                }),
            ],
        }
    }

    fn tile_plan(
        tile_index: usize,
        destination: J2kRect,
        output: J2kRect,
    ) -> J2kReferencedTilePlan {
        let mut component = direct_plan();
        component.dimensions = (output.width(), output.height());
        let store = component
            .steps
            .iter_mut()
            .find_map(|step| match step {
                J2kDirectGrayscaleStep::Store(store) => Some(store),
                _ => None,
            })
            .expect("store");
        store.copy_width = destination.width();
        store.copy_height = destination.height();
        store.output_width = output.width();
        store.output_height = output.height();
        store.output_x = destination.x0;
        store.output_y = destination.y0;
        J2kReferencedTilePlan::new(
            tile_index,
            rect(
                output.x0 + destination.x0,
                output.y0 + destination.y0,
                output.x0 + destination.x1,
                output.y0 + destination.y1,
            ),
            destination,
            J2kReferencedPayloadRecordSpan {
                first_record: 0,
                record_count: 0,
            },
            Vec::new(),
            Vec::new(),
            J2kWaveletTransform::Reversible53,
            J2kReferencedTileGeometry::Grayscale(component),
        )
    }

    fn tiled_geometry(second: J2kRect) -> J2kReferencedClassicPlan {
        let output = rect(10, 20, 20, 26);
        J2kReferencedClassicPlan::grayscale(
            alloc::vec![
                tile_plan(0, rect(0, 0, 5, 3), output),
                tile_plan(1, second, output),
                tile_plan(4, rect(0, 3, 5, 6), output),
                tile_plan(5, rect(5, 3, 10, 6), output),
            ],
            (40, 40),
            output,
            Vec::new(),
            Vec::new(),
        )
    }

    #[test]
    fn direct_steps_define_slots_copy_and_exact_workspace() {
        let direct = direct_plan();
        let preflight = WindowedLinePlan::direct_scratch_size(&direct)
            .expect("preflight")
            .expect("IDWT preflight");
        let (plan, store) = WindowedLinePlan::from_direct_steps(&direct)
            .expect("window plan")
            .expect("IDWT plan");
        assert_eq!(
            plan.direct_band_ids.as_deref(),
            Some(&[10, 11, 12, 13, 21, 22, 23][..])
        );
        assert_eq!(store.input_band_id, 30);
        assert_eq!(plan.output_window(), Rect::spanning(4..11, 6..11));
        assert_eq!(plan.copy_rect(), Rect::spanning(5..10, 7..10));
        assert!(plan.metadata_bytes().expect("metadata bytes") > 0);
        let elements = plan.workspace_elements().expect("workspace elements");
        let actual_plan_metadata = plan.metadata_bytes().expect("metadata bytes");
        assert!(
            actual_plan_metadata
                + reconstruction_metadata_bytes(2).expect("reconstruction metadata")
                >= preflight.metadata_bytes
        );
        let mut workspace = alloc::vec![0.0; elements];
        let reconstruction = plan.reconstruction(&mut workspace).expect("reconstruction");
        let actual_reconstruction_metadata = reconstruction
            .metadata_bytes()
            .expect("actual reconstruction metadata");
        assert!(
            actual_reconstruction_metadata
                >= reconstruction_metadata_bytes(2).expect("reconstruction metadata")
        );
        assert_eq!(elements, preflight.samples);
        assert!(actual_plan_metadata + actual_reconstruction_metadata >= preflight.metadata_bytes);
        assert!(plan
            .reconstruction(&mut alloc::vec![0.0; elements - 1])
            .is_err());
    }

    #[test]
    fn direct_steps_reject_a_broken_ll_chain() {
        let mut plan = direct_plan();
        let J2kDirectGrayscaleStep::Idwt(second) = &mut plan.steps[1] else {
            panic!("second IDWT step")
        };
        second.ll_band_id = 99;
        assert!(WindowedLinePlan::from_direct_steps(&plan).is_err());
    }

    #[test]
    fn direct_steps_without_idwt_use_the_ll_copy_path() {
        let plan = J2kDirectGrayscalePlan {
            dimensions: (3, 2),
            bit_depth: 16,
            signed: false,
            steps: alloc::vec![J2kDirectGrayscaleStep::Store(J2kDirectStoreStep {
                input_band_id: 1,
                input_rect: rect(2, 4, 5, 6),
                source_x: 0,
                source_y: 0,
                copy_width: 3,
                copy_height: 2,
                output_width: 3,
                output_height: 2,
                output_x: 0,
                output_y: 0,
                addend: 0.0,
            })],
        };
        assert!(WindowedLinePlan::direct_scratch_size(&plan)
            .expect("preflight")
            .is_none());
        assert!(WindowedLinePlan::from_direct_steps(&plan)
            .expect("window plan")
            .is_none());
    }

    #[test]
    fn tiled_geometry_is_dense_ordered_and_allocation_free() {
        let plan = tiled_geometry(rect(5, 0, 10, 3));
        let validated = WindowedImagePlan::new(plan.image_geometry())
            .expect("validate tiles")
            .expect("windowed tiles");
        assert_eq!(validated.payload_record_count(), 0);
        assert_eq!(
            validated.tiles().collect::<Result<Vec<_>>>().unwrap().len(),
            4
        );
    }

    #[test]
    fn tiled_geometry_rejects_a_destination_gap() {
        let plan = tiled_geometry(rect(6, 0, 10, 3));
        assert!(WindowedImagePlan::new(plan.image_geometry()).is_err());
    }
}
