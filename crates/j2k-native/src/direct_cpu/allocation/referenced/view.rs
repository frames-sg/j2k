// SPDX-License-Identifier: MIT OR Apache-2.0

use super::super::{
    bitplane, checked_area, component_band_count, component_banded_idwt_scratch_bytes,
    component_plane_len, ht_block_decode, observe_max_dimensions, DecodingError,
    J2kDirectGrayscalePlan, J2kDirectGrayscaleStep, J2kReferencedClassicPlan,
    J2kReferencedHtj2kPlan, Result, ValidationError,
};
use crate::direct_cpu::plan_view::ReferencedPlanView;

#[derive(Clone, Copy)]
pub(super) struct NativeGrayScratchLayout {
    pub(super) entropy_bands: usize,
    pub(super) pyramid_samples: usize,
    pub(super) level_scratch_samples: usize,
    pub(super) band_scratch_samples: usize,
}

#[derive(Clone, Copy)]
pub(super) struct NativeWindowScratchLayout {
    pub(super) entropy_bands: usize,
    pub(super) workspace_samples: usize,
    pub(super) metadata_bytes: usize,
}

#[derive(Clone, Copy)]
pub(super) enum NativeScratchLayout {
    Gray(NativeGrayScratchLayout),
    Rgb {
        components: [NativeGrayScratchLayout; 3],
        pack_scratch_samples: usize,
    },
    Windowed {
        components: [NativeWindowScratchLayout; 3],
        component_count: usize,
    },
}

impl NativeScratchLayout {
    pub(super) const fn component_count(&self) -> usize {
        match self {
            Self::Gray(_) => 1,
            Self::Rgb { .. } => 3,
            Self::Windowed {
                component_count, ..
            } => *component_count,
        }
    }

    pub(super) const fn plane_count(&self) -> usize {
        match self {
            Self::Gray(_) => 1,
            Self::Rgb { .. } => 4,
            Self::Windowed {
                component_count, ..
            } => *component_count,
        }
    }

    pub(super) const fn plane_samples(&self, index: usize) -> Option<usize> {
        match self {
            Self::Gray(component) if index == 0 => Some(component.pyramid_samples),
            Self::Rgb {
                components,
                pack_scratch_samples,
            } => match index {
                0..=2 => Some(components[index].pyramid_samples),
                3 => Some(*pack_scratch_samples),
                _ => None,
            },
            Self::Gray(_) => None,
            Self::Windowed {
                components,
                component_count,
            } => {
                if index < *component_count {
                    Some(components[index].workspace_samples)
                } else {
                    None
                }
            }
        }
    }

    pub(super) const fn band_count(&self, component: usize) -> Option<usize> {
        match self {
            Self::Gray(layout) if component == 0 => Some(layout.entropy_bands + 2),
            Self::Rgb { components, .. } if component < 3 => {
                Some(components[component].entropy_bands + 2)
            }
            Self::Windowed {
                components,
                component_count,
            } if component < *component_count => Some(components[component].entropy_bands),
            _ => None,
        }
    }

    pub(super) const fn metadata_bytes(&self) -> usize {
        match self {
            Self::Windowed {
                components,
                component_count,
            } => {
                let mut total = 0usize;
                let mut index = 0usize;
                while index < *component_count {
                    total = total.saturating_add(components[index].metadata_bytes);
                    index += 1;
                }
                total
            }
            Self::Gray(_) | Self::Rgb { .. } => 0,
        }
    }
}

/// One owner shape used by accounting, retained-buffer normalization, and
/// reservation. Keeping target lookup here makes all three phases size the
/// same component, band, and plane owners.
#[derive(Clone, Copy)]
pub(super) struct ReferencedScratchLayout<'a> {
    plan: ReferencedPlanView<'a>,
    native: Option<&'a NativeScratchLayout>,
}

impl<'a> ReferencedScratchLayout<'a> {
    pub(super) const fn new(
        plan: ReferencedPlanView<'a>,
        native: Option<&'a NativeScratchLayout>,
    ) -> Self {
        Self { plan, native }
    }

    pub(super) fn component_count(self) -> usize {
        self.native.map_or_else(
            || self.plan.component_count(),
            NativeScratchLayout::component_count,
        )
    }

    pub(super) fn plane_count(self) -> usize {
        self.native
            .map_or_else(|| self.component_count(), NativeScratchLayout::plane_count)
    }

    #[inline]
    pub(super) fn band_count(self, component_index: usize) -> Result<usize> {
        self.native.map_or_else(
            || referenced_component_band_count(self.plan, component_index),
            |native| {
                native
                    .band_count(component_index)
                    .ok_or_else(|| DecodingError::CodeBlockDecodeFailure.into())
            },
        )
    }

    #[inline]
    pub(super) fn band_samples(self, component_index: usize, band_index: usize) -> Result<usize> {
        match self.native {
            Some(NativeScratchLayout::Windowed { .. }) => {
                native_window_band_target(self.plan, component_index, band_index)
            }
            Some(native) => native_band_target(
                self.plan.component_plan(0, component_index)?,
                native,
                component_index,
                band_index,
            ),
            None => referenced_band_target(self.plan, component_index, band_index),
        }
    }

    #[inline]
    pub(super) fn plane_samples(self, plane_index: usize) -> Result<usize> {
        match self.native {
            Some(native) => native
                .plane_samples(plane_index)
                .ok_or_else(|| DecodingError::CodeBlockDecodeFailure.into()),
            None => referenced_component_plane_len(self.plan, plane_index),
        }
    }

    pub(super) const fn is_native(self) -> bool {
        self.native.is_some()
    }

    /// A full native component keeps its last two band buffers as IDWT scratch.
    pub(super) const fn is_pyramid_scratch(self, band: usize, band_count: usize) -> bool {
        self.is_native() && !self.is_windowed() && band >= band_count.saturating_sub(2)
    }

    pub(super) const fn is_windowed(self) -> bool {
        matches!(self.native, Some(NativeScratchLayout::Windowed { .. }))
    }
}

pub(super) fn native_window_scratch_layout(
    plan: ReferencedPlanView<'_>,
) -> Result<Option<NativeScratchLayout>> {
    let component_count = plan.component_count();
    if component_count == 0 || component_count > 3 || plan.tile_count() == 0 {
        return Ok(None);
    }
    let empty = NativeWindowScratchLayout {
        entropy_bands: 0,
        workspace_samples: 0,
        metadata_bytes: 0,
    };
    let mut layouts = [empty; 3];
    for (component_index, current) in layouts.iter_mut().enumerate().take(component_count) {
        for tile_index in 0..plan.tile_count() {
            let component = plan.component_plan(tile_index, component_index)?;
            let Some(size) =
                crate::j2c::idwt::window::WindowedLinePlan::direct_scratch_size(component)?
            else {
                return Ok(None);
            };
            let mut entropy_bands = 0usize;
            for_each_entropy_band_target(component, |_, _| {
                entropy_bands = entropy_bands
                    .checked_add(1)
                    .ok_or(ValidationError::ImageTooLarge)?;
                Ok(())
            })?;
            current.entropy_bands = current.entropy_bands.max(entropy_bands);
            current.workspace_samples = current.workspace_samples.max(size.samples);
            current.metadata_bytes = current.metadata_bytes.max(size.metadata_bytes);
        }
    }
    Ok(Some(NativeScratchLayout::Windowed {
        components: layouts,
        component_count,
    }))
}

pub(super) fn native_window_band_target(
    plan: ReferencedPlanView<'_>,
    component_index: usize,
    band_index: usize,
) -> Result<usize> {
    let mut maximum = None;
    for tile_index in 0..plan.tile_count() {
        let component = plan.component_plan(tile_index, component_index)?;
        for_each_entropy_band_target(component, |index, len| {
            if index == band_index {
                maximum = Some(maximum.map_or(len, |current: usize| current.max(len)));
            }
            Ok(())
        })?;
    }
    maximum.ok_or_else(|| DecodingError::CodeBlockDecodeFailure.into())
}

pub(super) fn native_gray_scratch_layout(
    component: &J2kDirectGrayscalePlan,
    finish: crate::direct_cpu::component::NativeGrayFinish<'_>,
    parallel: bool,
) -> Result<NativeScratchLayout> {
    native_component_scratch_layout(component, finish, parallel).map(NativeScratchLayout::Gray)
}

#[expect(
    clippy::similar_names,
    reason = "three RGB component plans and their shared layout use indexed names"
)]
pub(super) fn native_rgb_scratch_layout(
    rgb: crate::direct_cpu::ReferencedNativeRgb<'_>,
    parallel: bool,
) -> Result<NativeScratchLayout> {
    let [component0, component1, component2] = rgb.color.component_plans.as_slice() else {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    };
    let components = [component0, component1, component2];
    let mut layouts =
        [native_component_scratch_layout(components[0], rgb.finishes[0], parallel)?; 3];
    for index in 1..3 {
        layouts[index] =
            native_component_scratch_layout(components[index], rgb.finishes[index], parallel)?;
    }
    let steps = rgb.finishes.map(|finish| *finish.idwt);
    let pack_scratch_samples = crate::image::direct_rgb_pack_scratch_elements(&steps, parallel)?;
    Ok(NativeScratchLayout::Rgb {
        components: layouts,
        pack_scratch_samples,
    })
}

fn native_component_scratch_layout(
    component: &J2kDirectGrayscalePlan,
    finish: crate::direct_cpu::component::NativeGrayFinish<'_>,
    parallel: bool,
) -> Result<NativeGrayScratchLayout> {
    let mut entropy_bands = 0usize;
    for_each_entropy_band_target(component, |_, _| {
        entropy_bands = entropy_bands
            .checked_add(1)
            .ok_or(ValidationError::ImageTooLarge)?;
        Ok(())
    })?;
    let pyramid_samples = checked_area(finish.idwt.ll.width(), finish.idwt.ll.height())?;
    let pack_scratch = crate::j2c::idwt::direct_gray_pack_scratch_elements(finish.idwt, parallel)?;
    let band_scratch_bytes = component_banded_idwt_scratch_bytes(component, parallel)?;
    let mut band_scratch_samples = band_scratch_bytes
        .checked_div(core::mem::size_of::<f32>())
        .ok_or(ValidationError::ImageTooLarge)?;
    let mut inner = None;
    let mut outer = None;
    for step in finish.prefix.iter().filter_map(|step| match step {
        J2kDirectGrayscaleStep::Idwt(step) => Some(step),
        _ => None,
    }) {
        inner = outer;
        outer = Some(step.rect);
    }
    if let (Some(inner), Some(outer)) = (inner, outer) {
        if let Some(pair) =
            crate::j2c::idwt::gray_pyramid_pair_scratch_elements(inner, outer, parallel)?
        {
            band_scratch_samples = band_scratch_samples.max(pair);
        }
    }
    Ok(NativeGrayScratchLayout {
        entropy_bands,
        pyramid_samples,
        level_scratch_samples: pyramid_samples.max(pack_scratch),
        band_scratch_samples,
    })
}

pub(super) fn native_band_target(
    component: &J2kDirectGrayscalePlan,
    layout: &NativeScratchLayout,
    component_index: usize,
    band_index: usize,
) -> Result<usize> {
    let mut target = None;
    for_each_entropy_band_target(component, |index, len| {
        if index == band_index {
            target = Some(len);
        }
        Ok(())
    })?;
    if let Some(target) = target {
        return Ok(target);
    }
    match layout {
        NativeScratchLayout::Gray(component) if component_index == 0 => {
            match band_index.checked_sub(component.entropy_bands) {
                Some(0) => Ok(component.level_scratch_samples),
                Some(1) => Ok(component.band_scratch_samples),
                _ => Err(DecodingError::CodeBlockDecodeFailure.into()),
            }
        }
        NativeScratchLayout::Rgb { components, .. } if component_index < 3 => {
            let component = &components[component_index];
            match band_index.checked_sub(component.entropy_bands) {
                Some(0) => Ok(component.level_scratch_samples),
                Some(1) => Ok(component.band_scratch_samples),
                _ => Err(DecodingError::CodeBlockDecodeFailure.into()),
            }
        }
        NativeScratchLayout::Windowed { .. } => Err(DecodingError::CodeBlockDecodeFailure.into()),
        NativeScratchLayout::Gray(_) | NativeScratchLayout::Rgb { .. } => {
            Err(DecodingError::CodeBlockDecodeFailure.into())
        }
    }
}

pub(super) fn validate_referenced_shape(plan: ReferencedPlanView<'_>) -> Result<()> {
    if plan.tile_count() == 0 || plan.output_dimensions().0 == 0 || plan.output_dimensions().1 == 0
    {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    for tile_index in 0..plan.tile_count() {
        for component_index in 0..plan.component_count() {
            let component = plan.component_plan(tile_index, component_index)?;
            if component.dimensions != plan.output_dimensions() {
                return Err(DecodingError::CodeBlockDecodeFailure.into());
            }
        }
    }
    Ok(())
}

pub(super) fn referenced_component_band_count(
    plan: ReferencedPlanView<'_>,
    component_index: usize,
) -> Result<usize> {
    let mut maximum = 0usize;
    for tile_index in 0..plan.tile_count() {
        maximum = maximum.max(component_band_count(
            plan.component_plan(tile_index, component_index)?,
        )?);
    }
    Ok(maximum)
}

pub(super) fn referenced_band_target(
    plan: ReferencedPlanView<'_>,
    component_index: usize,
    band_index: usize,
) -> Result<usize> {
    let mut maximum = None;
    for tile_index in 0..plan.tile_count() {
        let component = plan.component_plan(tile_index, component_index)?;
        for_each_staged_band_target(component, |current_index, target_len| {
            if current_index == band_index {
                maximum =
                    Some(maximum.map_or(target_len, |current: usize| current.max(target_len)));
            }
            Ok(())
        })?;
    }
    maximum.ok_or_else(|| DecodingError::CodeBlockDecodeFailure.into())
}

pub(super) fn referenced_component_plane_len(
    plan: ReferencedPlanView<'_>,
    component_index: usize,
) -> Result<usize> {
    let expected = checked_area(plan.output_dimensions().0, plan.output_dimensions().1)?;
    for tile_index in 0..plan.tile_count() {
        let current = component_plane_len(plan.component_plan(tile_index, component_index)?)?;
        if current != expected {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
    }
    Ok(expected)
}

fn for_each_staged_band_target(
    plan: &J2kDirectGrayscalePlan,
    mut visit: impl FnMut(usize, usize) -> Result<()>,
) -> Result<()> {
    let mut band_index = 0usize;
    for entropy_phase in [true, false] {
        let mut previous_entropy_band = None;
        for step in &plan.steps {
            let (target_len, entropy_band) = match (entropy_phase, step) {
                (true, J2kDirectGrayscaleStep::ClassicSubBand(sub_band)) => (
                    Some(checked_area(sub_band.width, sub_band.height)?),
                    Some(sub_band.band_id),
                ),
                (true, J2kDirectGrayscaleStep::HtSubBand(sub_band)) => (
                    Some(checked_area(sub_band.width, sub_band.height)?),
                    Some(sub_band.band_id),
                ),
                (false, J2kDirectGrayscaleStep::Idwt(step)) => (
                    Some(checked_area(step.rect.width(), step.rect.height())?),
                    None,
                ),
                _ => (None, None),
            };
            if entropy_band.is_some() && entropy_band == previous_entropy_band {
                continue;
            }
            if let Some(target_len) = target_len {
                visit(band_index, target_len)?;
                band_index = band_index
                    .checked_add(1)
                    .ok_or(ValidationError::ImageTooLarge)?;
            }
            previous_entropy_band = entropy_band;
        }
    }
    Ok(())
}

fn for_each_entropy_band_target(
    plan: &J2kDirectGrayscalePlan,
    mut visit: impl FnMut(usize, usize) -> Result<()>,
) -> Result<()> {
    let mut band_index = 0usize;
    let mut previous_entropy_band = None;
    for step in &plan.steps {
        let (target_len, entropy_band) = match step {
            J2kDirectGrayscaleStep::ClassicSubBand(sub_band) => (
                Some(checked_area(sub_band.width, sub_band.height)?),
                Some(sub_band.band_id),
            ),
            J2kDirectGrayscaleStep::HtSubBand(sub_band) => (
                Some(checked_area(sub_band.width, sub_band.height)?),
                Some(sub_band.band_id),
            ),
            J2kDirectGrayscaleStep::Idwt(_) | J2kDirectGrayscaleStep::Store(_) => (None, None),
        };
        if entropy_band.is_some() && entropy_band == previous_entropy_band {
            continue;
        }
        if let Some(target_len) = target_len {
            visit(band_index, target_len)?;
            band_index = band_index
                .checked_add(1)
                .ok_or(ValidationError::ImageTooLarge)?;
        }
        previous_entropy_band = entropy_band;
    }
    Ok(())
}

pub(super) fn referenced_temporary_workspace_bytes(
    plan: ReferencedPlanView<'_>,
    parallel: bool,
) -> Result<usize> {
    let classic = max_referenced_dimensions(plan, false).map_or(Ok(0), |(width, height)| {
        bitplane::classic_decode_workspace_bytes(width, height)
    })?;
    let ht = max_referenced_dimensions(plan, true).map_or(Ok(0), |(width, height)| {
        ht_block_decode::ht_decode_workspace_bytes(width, height)
    })?;
    let mut idwt = 0usize;
    for tile_index in 0..plan.tile_count() {
        for component_index in 0..plan.component_count() {
            idwt = idwt.max(component_banded_idwt_scratch_bytes(
                plan.component_plan(tile_index, component_index)?,
                parallel,
            )?);
        }
    }
    let ht_dispatch = referenced_parallel_ht_dispatch_bytes(plan, parallel)?;
    let classic_dispatch = referenced_parallel_classic_dispatch_bytes(plan, parallel)?;
    Ok(classic
        .max(ht)
        .max(idwt)
        .max(ht_dispatch)
        .max(classic_dispatch))
}

pub(super) fn referenced_entropy_temporary_workspace_bytes(
    plan: ReferencedPlanView<'_>,
    parallel: bool,
) -> Result<usize> {
    let classic = max_referenced_dimensions(plan, false).map_or(Ok(0), |(width, height)| {
        bitplane::classic_decode_workspace_bytes(width, height)
    })?;
    let ht = max_referenced_dimensions(plan, true).map_or(Ok(0), |(width, height)| {
        ht_block_decode::ht_decode_workspace_bytes(width, height)
    })?;
    let ht_dispatch = referenced_parallel_ht_dispatch_bytes(plan, parallel)?;
    let classic_dispatch = referenced_parallel_classic_dispatch_bytes(plan, parallel)?;
    Ok(classic.max(ht).max(ht_dispatch).max(classic_dispatch))
}

/// Row-dispatch bytes of parallel referenced classic execution. Classic
/// blocks inside HTJ2K plans always decode serially.
#[cfg(feature = "parallel")]
fn referenced_parallel_classic_dispatch_bytes(
    plan: ReferencedPlanView<'_>,
    parallel: bool,
) -> Result<usize> {
    let worker_count = rayon::current_num_threads();
    if !matches!(plan, ReferencedPlanView::Classic(_)) || !parallel || worker_count <= 1 {
        return Ok(0);
    }
    let mut maximum_jobs = 0usize;
    for tile_index in 0..plan.tile_count() {
        for component_index in 0..plan.component_count() {
            for step in &plan.component_plan(tile_index, component_index)?.steps {
                if let J2kDirectGrayscaleStep::ClassicSubBand(sub_band) = step {
                    maximum_jobs = maximum_jobs.max(sub_band.jobs.len());
                }
            }
        }
    }
    if maximum_jobs == 0 {
        return Ok(0);
    }
    super::super::super::referenced_classic::parallel_classic_decode_transient_bytes(
        maximum_jobs,
        maximum_jobs,
        worker_count,
    )
}

#[cfg(not(feature = "parallel"))]
#[expect(
    clippy::unnecessary_wraps,
    reason = "the no-parallel stub preserves the fallible parallel planning signature"
)]
fn referenced_parallel_classic_dispatch_bytes(
    _plan: ReferencedPlanView<'_>,
    _parallel: bool,
) -> Result<usize> {
    Ok(0)
}

#[cfg(feature = "parallel")]
fn referenced_parallel_ht_dispatch_bytes(
    plan: ReferencedPlanView<'_>,
    parallel: bool,
) -> Result<usize> {
    let worker_count = rayon::current_num_threads();
    if !parallel || worker_count <= 1 {
        return Ok(0);
    }
    let mut maximum_jobs = 0usize;
    for tile_index in 0..plan.tile_count() {
        for component_index in 0..plan.component_count() {
            for step in &plan.component_plan(tile_index, component_index)?.steps {
                if let J2kDirectGrayscaleStep::HtSubBand(sub_band) = step {
                    maximum_jobs = maximum_jobs.max(sub_band.jobs.len());
                }
            }
        }
    }
    if maximum_jobs == 0 {
        return Ok(0);
    }
    super::super::super::referenced::parallel_ht_decode_transient_bytes(
        maximum_jobs,
        maximum_jobs,
        worker_count,
    )
}

#[cfg(not(feature = "parallel"))]
#[expect(
    clippy::unnecessary_wraps,
    reason = "the no-parallel stub preserves the fallible parallel planning signature"
)]
fn referenced_parallel_ht_dispatch_bytes(
    _plan: ReferencedPlanView<'_>,
    _parallel: bool,
) -> Result<usize> {
    Ok(0)
}

pub(super) fn max_referenced_payload_bytes(plan: &J2kReferencedHtj2kPlan) -> Result<usize> {
    let ht = plan
        .payloads()
        .iter()
        .try_fold(0usize, |maximum, payload| -> Result<usize> {
            payload
                .cleanup
                .length
                .checked_add(payload.refinement.map_or(0, |range| range.length))
                .map(|length| maximum.max(length))
                .ok_or(ValidationError::ImageTooLarge.into())
        })?;
    Ok(plan
        .tiles()
        .iter()
        .flat_map(crate::J2kReferencedTilePlan::classic_payloads)
        .map(|payload| payload.combined_length)
        .fold(ht, usize::max))
}

pub(super) fn max_referenced_classic_payload_bytes(plan: &J2kReferencedClassicPlan) -> usize {
    plan.payloads()
        .iter()
        .map(|payload| payload.combined_length)
        .max()
        .unwrap_or(0)
}

pub(in super::super::super) fn max_referenced_classic_dimensions(
    plan: &J2kReferencedClassicPlan,
) -> Option<(u32, u32)> {
    max_referenced_dimensions(ReferencedPlanView::Classic(plan), false)
}

/// Largest classic payload split over several input fragments (a
/// multi-layer codestream), which a parallel task joins into its own buffer;
/// zero when every payload is one input slice.
pub(super) fn max_referenced_classic_fragmented_payload_bytes(
    plan: &J2kReferencedClassicPlan,
) -> usize {
    plan.payloads()
        .iter()
        .filter(|payload| payload.range_count > 1)
        .map(|payload| payload.combined_length)
        .max()
        .unwrap_or(0)
}

/// Most runs of code-block rows (consecutive jobs sharing `output_y`) in any
/// classic sub-band. Runs are never fewer than the distinct rows one
/// parallel dispatch decodes at once; an unreadable plan is unbounded.
pub(super) fn max_referenced_classic_rows(plan: &J2kReferencedClassicPlan) -> usize {
    let view = ReferencedPlanView::Classic(plan);
    let mut maximum = 0usize;
    for tile_index in 0..view.tile_count() {
        for component_index in 0..view.component_count() {
            let Ok(component) = view.component_plan(tile_index, component_index) else {
                return usize::MAX;
            };
            for step in &component.steps {
                if let J2kDirectGrayscaleStep::ClassicSubBand(sub_band) = step {
                    let breaks = sub_band
                        .jobs
                        .windows(2)
                        .filter(|pair| pair[0].output_y != pair[1].output_y)
                        .count();
                    let rows = if sub_band.jobs.is_empty() {
                        0
                    } else {
                        breaks + 1
                    };
                    maximum = maximum.max(rows);
                }
            }
        }
    }
    maximum
}

pub(in super::super::super) fn max_referenced_ht_dimensions(
    plan: &J2kReferencedHtj2kPlan,
) -> Option<(u32, u32)> {
    max_referenced_dimensions(ReferencedPlanView::Htj2k(plan), true)
}

pub(super) fn max_referenced_dimensions(
    plan: ReferencedPlanView<'_>,
    ht: bool,
) -> Option<(u32, u32)> {
    let mut dimensions = None;
    for tile_index in 0..plan.tile_count() {
        for component_index in 0..plan.component_count() {
            let component = plan.component_plan(tile_index, component_index).ok()?;
            for step in &component.steps {
                match (ht, step) {
                    (true, J2kDirectGrayscaleStep::HtSubBand(sub_band)) => {
                        for job in &sub_band.jobs {
                            observe_max_dimensions(&mut dimensions, job.width, job.height);
                        }
                    }
                    (false, J2kDirectGrayscaleStep::ClassicSubBand(sub_band)) => {
                        for job in &sub_band.jobs {
                            observe_max_dimensions(&mut dimensions, job.width, job.height);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    dimensions
}
