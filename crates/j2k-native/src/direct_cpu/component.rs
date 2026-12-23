use super::{
    code_block, idwt, try_resize_decode_elements, DecodingError, DirectComponentBandScratch,
    DirectComponentPlane, DirectCpuBand, DirectWorkspaceBudget, HtCodeBlockDecodeWorkspace,
    HtOwnedSubBandPlan, J2kCodeBlockDecodeWorkspace, J2kDirectBandId, J2kDirectGrayscalePlan,
    J2kDirectGrayscaleStep, J2kDirectIdwtStep, J2kDirectStoreStep, J2kIdwtBand,
    J2kOwnedSubBandPlan, J2kRect, J2kSingleDecompositionIdwtJob, Range, Result, Vec,
};
use crate::j2c::mct::SampleShift;

#[derive(Clone, Copy)]
pub(super) struct NativeGrayFinish<'a> {
    pub(super) prefix: &'a [J2kDirectGrayscaleStep],
    pub(super) idwt: &'a J2kDirectIdwtStep,
    pub(super) store: &'a J2kDirectStoreStep,
}

pub(super) fn native_gray_finish(
    plan: &J2kDirectGrayscalePlan,
    signed: bool,
) -> Option<NativeGrayFinish<'_>> {
    let [prefix @ .., J2kDirectGrayscaleStep::Idwt(idwt), J2kDirectGrayscaleStep::Store(store)] =
        plan.steps.as_slice()
    else {
        return None;
    };
    let mut previous_idwt: Option<&J2kDirectIdwtStep> = None;
    for step in prefix
        .iter()
        .filter_map(|step| match step {
            J2kDirectGrayscaleStep::Idwt(step) => Some(step),
            _ => None,
        })
        .chain(core::iter::once(idwt))
    {
        if let Some(previous) = previous_idwt {
            if step.ll_band_id != previous.output_band_id || step.ll != previous.rect {
                return None;
            }
        }
        previous_idwt = Some(step);
    }
    if !(1..=16).contains(&plan.bit_depth)
        || (signed && plan.bit_depth <= 8)
        || plan.signed != signed
        || prefix.iter().any(|step| match step {
            J2kDirectGrayscaleStep::ClassicSubBand(band) => band.irreversible_midpoint,
            J2kDirectGrayscaleStep::HtSubBand(band) => band.irreversible_midpoint,
            J2kDirectGrayscaleStep::Idwt(step) => {
                step.transform != crate::J2kWaveletTransform::Reversible53
            }
            J2kDirectGrayscaleStep::Store(_) => true,
        })
        || has_quantized_steps(plan)
        || !idwt::can_pack_direct_gray_step(idwt)
        || store.input_band_id != idwt.output_band_id
        || store.input_rect != idwt.rect
        || store.source_x != 0
        || store.source_y != 0
        || store.copy_width != idwt.rect.width()
        || store.copy_height != idwt.rect.height()
        || (store.output_width, store.output_height) != plan.dimensions
        || (store.output_x, store.output_y) != (0, 0)
        || (store.copy_width, store.copy_height) != plan.dimensions
    {
        return None;
    }
    Some(NativeGrayFinish {
        prefix,
        idwt,
        store,
    })
}

pub(super) enum SubBand<'a> {
    Classic(&'a J2kOwnedSubBandPlan),
    Ht(&'a HtOwnedSubBandPlan),
}

pub(super) struct ComponentStore<'a> {
    pub(super) plane: &'a mut DirectComponentPlane,
    pub(super) initialized: &'a mut bool,
    pub(super) round_before_shift: bool,
    pub(super) parallel: bool,
}

/// Read coefficient bands in plan order. A plane destination reconstructs and
/// stores them here; a native writer consumes them afterward in its fused pass.
#[inline]
pub(super) fn execute_component_steps(
    plan: &J2kDirectGrayscalePlan,
    bands: &mut DirectComponentBandScratch,
    mut output: Option<ComponentStore<'_>>,
    mut read_band: impl FnMut(SubBand<'_>, &mut DirectComponentBandScratch) -> Result<()>,
) -> Result<()> {
    let mut stored = false;
    for step in &plan.steps {
        match step {
            J2kDirectGrayscaleStep::ClassicSubBand(band) => {
                read_band(SubBand::Classic(band), bands)?;
            }
            J2kDirectGrayscaleStep::HtSubBand(band) => read_band(SubBand::Ht(band), bands)?,
            J2kDirectGrayscaleStep::Idwt(step) => {
                if let Some(out) = &output {
                    execute_idwt_step(step, bands, out.parallel)?;
                }
            }
            J2kDirectGrayscaleStep::Store(store) => {
                if let Some(out) = &mut output {
                    store_component(
                        store,
                        bands.active(),
                        out.plane,
                        out.initialized,
                        out.round_before_shift,
                    )?;
                    stored = true;
                }
            }
        }
    }
    if output.is_some() && !stored {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    Ok(())
}

pub(super) fn execute_owned_component(
    plan: &J2kDirectGrayscalePlan,
    bands: &mut DirectComponentBandScratch,
    plane: &mut DirectComponentPlane,
    budget: DirectWorkspaceBudget,
    round_before_shift: bool,
) -> Result<()> {
    bands.reset();
    let output = ComponentStore {
        plane,
        initialized: &mut false,
        round_before_shift,
        parallel: false,
    };
    execute_component_steps(plan, bands, Some(output), |band, bands| match band {
        SubBand::Classic(band) => execute_classic_sub_band(band, bands, budget),
        SubBand::Ht(band) => execute_ht_sub_band(band, bands, budget),
    })
}

fn execute_classic_sub_band(
    plan: &J2kOwnedSubBandPlan,
    bands: &mut DirectComponentBandScratch,
    workspace_budget: DirectWorkspaceBudget,
) -> Result<()> {
    let (output, sub_band_width) =
        prepare_sub_band_output(bands, plan.band_id, plan.rect, plan.width, plan.height)?;
    let mut workspace = J2kCodeBlockDecodeWorkspace::default();
    if let Some((width, height)) = max_classic_job_dimensions(plan) {
        workspace.prepare(width, height)?;
        workspace_budget.validate_workspace(workspace.allocated_bytes()?)?;
    }

    for job in &plan.jobs {
        let output_range = checked_sub_band_job_output_range(&SubBandJobOutputRange {
            output_x: job.output_x,
            output_y: job.output_y,
            output_stride: job.output_stride,
            width: job.width,
            height: job.height,
            sub_band_width,
            plan_width: plan.width,
            plan_height: plan.height,
            output_len: output.len(),
        })?;

        code_block::decode_classic(
            job,
            &job.data,
            plan.irreversible_midpoint,
            &mut output[output_range],
            &mut workspace,
        )?;
    }
    Ok(())
}

fn execute_ht_sub_band(
    plan: &HtOwnedSubBandPlan,
    bands: &mut DirectComponentBandScratch,
    workspace_budget: DirectWorkspaceBudget,
) -> Result<()> {
    let (output, sub_band_width) =
        prepare_sub_band_output(bands, plan.band_id, plan.rect, plan.width, plan.height)?;
    let mut workspace = HtCodeBlockDecodeWorkspace::default();
    if let Some((width, height)) = max_ht_job_dimensions(plan) {
        workspace.prepare(width, height)?;
        workspace_budget.validate_workspace(workspace.allocated_bytes()?)?;
    }

    for job in &plan.jobs {
        let output_range = checked_sub_band_job_output_range(&SubBandJobOutputRange {
            output_x: job.output_x,
            output_y: job.output_y,
            output_stride: job.output_stride,
            width: job.width,
            height: job.height,
            sub_band_width,
            plan_width: plan.width,
            plan_height: plan.height,
            output_len: output.len(),
        })?;

        code_block::decode_ht(
            job,
            &job.data,
            plan.irreversible_midpoint,
            &mut output[output_range],
            &mut workspace,
        )?;
    }
    Ok(())
}

fn max_classic_job_dimensions(plan: &J2kOwnedSubBandPlan) -> Option<(u32, u32)> {
    plan.jobs.iter().fold(None, |dimensions, job| {
        Some(
            dimensions.map_or((job.width, job.height), |(width, height)| {
                (width.max(job.width), height.max(job.height))
            }),
        )
    })
}

fn max_ht_job_dimensions(plan: &HtOwnedSubBandPlan) -> Option<(u32, u32)> {
    plan.jobs.iter().fold(None, |dimensions, job| {
        Some(
            dimensions.map_or((job.width, job.height), |(width, height)| {
                (width.max(job.width), height.max(job.height))
            }),
        )
    })
}

pub(super) fn prepare_sub_band_output(
    bands: &mut DirectComponentBandScratch,
    band_id: J2kDirectBandId,
    rect: J2kRect,
    width: u32,
    height: u32,
) -> Result<(&mut [f32], usize)> {
    let required_len = checked_area(width, height)?;
    let band_index = bands.prepare_band(band_id, rect, required_len)?;
    let output = bands.bands[band_index].coefficients.as_mut_slice();
    let sub_band_width =
        usize::try_from(width).map_err(|_| DecodingError::CodeBlockDecodeFailure)?;
    Ok((output, sub_band_width))
}

pub(super) fn execute_idwt_step(
    step: &J2kDirectIdwtStep,
    bands: &mut DirectComponentBandScratch,
    parallel: bool,
) -> Result<()> {
    let output_index = bands.prepare_band(step.output_band_id, step.rect, 0)?;
    let (input_bands, output_bands) = bands.bands.split_at_mut(output_index);
    let output = &mut output_bands[0].coefficients;
    let job = idwt_job(step, input_bands)?;
    idwt::apply_codestream_single_decomposition_idwt_job(job, output, parallel)
}

fn idwt_job<'a>(
    step: &J2kDirectIdwtStep,
    bands: &'a [DirectCpuBand],
) -> Result<J2kSingleDecompositionIdwtJob<'a>> {
    Ok(J2kSingleDecompositionIdwtJob {
        rect: step.rect,
        transform: step.transform,
        ll: find_idwt_band(bands, step.ll_band_id)?,
        hl: find_idwt_band(bands, step.hl_band_id)?,
        lh: find_idwt_band(bands, step.lh_band_id)?,
        hh: find_idwt_band(bands, step.hh_band_id)?,
    })
}

pub(super) fn pack_native_gray_finish(
    finish: &NativeGrayFinish<'_>,
    bands: &mut DirectComponentBandScratch,
    plane_scratch: &mut DirectComponentPlane,
    output: &mut [u8],
    bit_depth: u8,
    signed: bool,
    parallel: bool,
) -> Result<()> {
    let active_len = bands.active_len;
    let (active, spare) = bands.bands.split_at_mut(active_len);
    let [level_scratch, band_scratch, ..] = spare else {
        return Err(DecodingError::HostAllocationFailed.into());
    };

    let job = reconstruct_native_finish_job(
        finish,
        active,
        level_scratch,
        band_scratch,
        plane_scratch,
        parallel,
    )?;
    let pack_scratch = idwt::direct_gray_pack_scratch_elements(finish.idwt, parallel)?;
    crate::try_resize_decode_elements(&mut level_scratch.coefficients, pack_scratch, 0.0)?;
    crate::image::pack_direct_gray_native(
        job,
        SampleShift::new(finish.store.addend, false),
        [
            level_scratch.coefficients.as_mut_slice(),
            band_scratch.coefficients.as_mut_slice(),
        ],
        output,
        bit_depth,
        signed,
        parallel,
    )
}

pub(super) fn reconstruct_native_finish_job<'a>(
    finish: &NativeGrayFinish<'_>,
    active: &'a [DirectCpuBand],
    level_scratch: &mut DirectCpuBand,
    band_scratch: &mut DirectCpuBand,
    plane_scratch: &'a mut DirectComponentPlane,
    parallel: bool,
) -> Result<J2kSingleDecompositionIdwtJob<'a>> {
    let mut levels = [idwt::CodestreamPyramidLevel::EMPTY; 32];
    let mut level_count = 0;
    let mut initial_ll = None;
    for step in finish.prefix {
        let J2kDirectGrayscaleStep::Idwt(step) = step else {
            continue;
        };
        let slot = levels
            .get_mut(level_count)
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        if initial_ll.is_none() {
            initial_ll = Some(find_idwt_band(active, step.ll_band_id)?);
        }
        *slot = idwt::CodestreamPyramidLevel {
            rect: step.rect,
            high: [
                find_idwt_band(active, step.hl_band_id)?,
                find_idwt_band(active, step.lh_band_id)?,
                find_idwt_band(active, step.hh_band_id)?,
            ],
        };
        level_count += 1;
    }
    let initial_ll = match initial_ll {
        Some(initial_ll) => initial_ll,
        None => find_idwt_band(active, finish.idwt.ll_band_id)?,
    };
    idwt::apply_codestream_pyramid(
        initial_ll,
        &levels[..level_count],
        &mut plane_scratch.samples,
        &mut level_scratch.coefficients,
        &mut band_scratch.coefficients,
        parallel,
        || Ok(()),
    )?;

    let final_ll = J2kIdwtBand {
        rect: finish.idwt.ll,
        coefficients: &plane_scratch.samples,
    };
    Ok(J2kSingleDecompositionIdwtJob {
        rect: finish.idwt.rect,
        transform: finish.idwt.transform,
        ll: final_ll,
        hl: find_idwt_band(active, finish.idwt.hl_band_id)?,
        lh: find_idwt_band(active, finish.idwt.lh_band_id)?,
        hh: find_idwt_band(active, finish.idwt.hh_band_id)?,
    })
}

pub(super) fn reconstruct_native_finish<'a>(
    finish: &NativeGrayFinish<'_>,
    bands: &'a mut DirectComponentBandScratch,
    plane_scratch: &'a mut DirectComponentPlane,
    parallel: bool,
) -> Result<J2kSingleDecompositionIdwtJob<'a>> {
    let active_len = bands.active_len;
    let (active, spare) = bands.bands.split_at_mut(active_len);
    let [level_scratch, band_scratch, ..] = spare else {
        return Err(DecodingError::HostAllocationFailed.into());
    };
    reconstruct_native_finish_job(
        finish,
        active,
        level_scratch,
        band_scratch,
        plane_scratch,
        parallel,
    )
}

fn find_idwt_band(bands: &[DirectCpuBand], band_id: J2kDirectBandId) -> Result<J2kIdwtBand<'_>> {
    let band = find_band(bands, band_id)?;
    Ok(J2kIdwtBand {
        rect: band.rect,
        coefficients: &band.coefficients,
    })
}

/// Whether a component's store rounds irreversible samples for integer
/// output. RGB components under MCT are rounded by the inverse transform
/// instead; every other component, including alpha, rounds at its store.
pub(super) const fn rounds_at_store(mct: bool, component_index: usize) -> bool {
    !(mct && component_index < 3)
}

/// Whether the planes of `plans`, decoded with `transform`, can hold
/// fractional samples: those of the 9/7 filter, and those of 5/3 bands whose
/// scalar quantization step isn't one. Integer output rounds them before the
/// level shift, as the image decoder does
/// (`ComponentParameters::has_fractional_samples`).
pub(super) fn plans_have_fractional_samples(
    transform: crate::J2kWaveletTransform,
    plans: &[J2kDirectGrayscalePlan],
) -> bool {
    transform == crate::J2kWaveletTransform::Irreversible97 || plans.iter().any(has_quantized_steps)
}

/// Whether a code block of `plan` dequantizes with a step other than one, so
/// that even 5/3 samples can be fractional.
pub(super) fn has_quantized_steps(plan: &J2kDirectGrayscalePlan) -> bool {
    let unit_step = |step: f32| step.to_bits() == 1.0_f32.to_bits();
    plan.steps.iter().any(|step| match step {
        J2kDirectGrayscaleStep::ClassicSubBand(band) => band
            .jobs
            .iter()
            .any(|job| !unit_step(job.dequantization_step)),
        J2kDirectGrayscaleStep::HtSubBand(band) => band
            .jobs
            .iter()
            .any(|job| !unit_step(job.dequantization_step)),
        J2kDirectGrayscaleStep::Idwt(_) | J2kDirectGrayscaleStep::Store(_) => false,
    })
}

pub(super) fn store_component(
    store: &J2kDirectStoreStep,
    bands: &[DirectCpuBand],
    plane: &mut DirectComponentPlane,
    output_written: &mut bool,
    round_irreversible_output: bool,
) -> Result<()> {
    let input = find_band(bands, store.input_band_id)?;
    if !*output_written {
        plane.width = store.output_width;
        plane.height = store.output_height;
        let required_len = checked_area(store.output_width, store.output_height)?;
        resize_and_zero(&mut plane.samples, required_len)?;
        *output_written = true;
    }
    if plane.width != store.output_width
        || plane.height != store.output_height
        || plane.samples.len() != checked_area(store.output_width, store.output_height)?
    {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }

    validate_store_bounds(store, input, plane)?;
    let shift = SampleShift::new(store.addend, round_irreversible_output);
    let input_width = input.rect.width() as usize;
    let output_width = plane.width as usize;
    let copy_width = store.copy_width as usize;
    for row in 0..store.copy_height as usize {
        let src_start = (store.source_y as usize + row)
            .checked_mul(input_width)
            .and_then(|base| base.checked_add(store.source_x as usize))
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        let dst_start = (store.output_y as usize + row)
            .checked_mul(output_width)
            .and_then(|base| base.checked_add(store.output_x as usize))
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        shift.copy(
            &input.coefficients[src_start..src_start + copy_width],
            &mut plane.samples[dst_start..dst_start + copy_width],
        );
    }
    Ok(())
}

fn find_band(bands: &[DirectCpuBand], band_id: J2kDirectBandId) -> Result<&DirectCpuBand> {
    bands
        .iter()
        .find(|band| band.band_id == band_id)
        .ok_or_else(|| DecodingError::CodeBlockDecodeFailure.into())
}

fn validate_store_bounds(
    store: &J2kDirectStoreStep,
    input: &DirectCpuBand,
    output: &DirectComponentPlane,
) -> Result<()> {
    if store
        .source_x
        .checked_add(store.copy_width)
        .is_none_or(|x| x > input.rect.width())
        || store
            .source_y
            .checked_add(store.copy_height)
            .is_none_or(|y| y > input.rect.height())
        || store
            .output_x
            .checked_add(store.copy_width)
            .is_none_or(|x| x > output.width)
        || store
            .output_y
            .checked_add(store.copy_height)
            .is_none_or(|y| y > output.height)
    {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    Ok(())
}

pub(super) fn checked_area(width: u32, height: u32) -> Result<usize> {
    let height = usize::try_from(height).map_err(|_| DecodingError::CodeBlockDecodeFailure)?;
    usize::try_from(width)
        .ok()
        .and_then(|width| width.checked_mul(height))
        .ok_or_else(|| DecodingError::CodeBlockDecodeFailure.into())
}

fn checked_block_base(output_x: u32, output_y: u32, stride: usize) -> Result<usize> {
    let output_x = usize::try_from(output_x).map_err(|_| DecodingError::CodeBlockDecodeFailure)?;
    usize::try_from(output_y)
        .ok()
        .and_then(|y| y.checked_mul(stride))
        .and_then(|base| base.checked_add(output_x))
        .ok_or_else(|| DecodingError::CodeBlockDecodeFailure.into())
}

pub(super) struct SubBandJobOutputRange {
    pub(super) output_x: u32,
    pub(super) output_y: u32,
    pub(super) output_stride: usize,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) sub_band_width: usize,
    pub(super) plan_width: u32,
    pub(super) plan_height: u32,
    pub(super) output_len: usize,
}

pub(super) fn checked_sub_band_job_output_range(
    bounds: &SubBandJobOutputRange,
) -> Result<Range<usize>> {
    let base_idx = checked_block_base(bounds.output_x, bounds.output_y, bounds.sub_band_width)?;
    let block_len = checked_block_output_len(bounds.output_stride, bounds.width, bounds.height)?;
    let end_idx = base_idx
        .checked_add(block_len)
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    if end_idx > bounds.output_len
        || bounds
            .output_x
            .checked_add(bounds.width)
            .is_none_or(|x| x > bounds.plan_width)
        || bounds
            .output_y
            .checked_add(bounds.height)
            .is_none_or(|y| y > bounds.plan_height)
    {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    Ok(base_idx..end_idx)
}

fn checked_block_output_len(stride: usize, width: u32, height: u32) -> Result<usize> {
    if height == 0 {
        return Ok(0);
    }
    let height = usize::try_from(height).map_err(|_| DecodingError::CodeBlockDecodeFailure)?;
    let width = usize::try_from(width).map_err(|_| DecodingError::CodeBlockDecodeFailure)?;
    stride
        .checked_mul(height - 1)
        .and_then(|prefix| prefix.checked_add(width))
        .ok_or_else(|| DecodingError::CodeBlockDecodeFailure.into())
}

pub(super) fn resize_and_zero(buffer: &mut Vec<f32>, len: usize) -> Result<()> {
    try_resize_decode_elements(buffer, len, 0.0)?;
    buffer.fill(0.0);
    Ok(())
}
