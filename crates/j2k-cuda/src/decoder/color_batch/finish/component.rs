// SPDX-License-Identifier: MIT OR Apache-2.0

use j2k_cuda_j2k_engine::{CudaJ2kExpandSampledPlaneJob, J2kCudaEngine};

use super::super::{
    cuda_error, finish_cuda_component_decode, pooled_cuda_buffer, run_color_component_idwt_batches,
    validate_color_stores, CudaBufferPool, CudaComponentDecodeWork, CudaDecodedComponent,
    CudaHtj2kColorDecodePlans, CudaQueuedIdwtBatch, Error, HostPhaseBudget,
    CUDA_HTJ2K_KERNELS_NOT_READY,
};
use crate::decoder::plan::sampled_dimensions;
use crate::decoder::CUDA_HTJ2K_PLAN_INVARIANT_FAILED;
use crate::direct_plan::{CudaHtj2kRect, CudaHtj2kStoreStep};

pub(super) struct PreparedColorComponents {
    pub(super) components: [CudaDecodedComponent; 3],
    pub(super) dispatches: usize,
    pub(super) decode_dispatches: usize,
}

pub(super) fn run_pending_color_idwt(
    context: &j2k_cuda_runtime::CudaContext,
    color: &CudaHtj2kColorDecodePlans,
    component_work: &mut [CudaComponentDecodeWork],
    pool: &CudaBufferPool,
    collect_stage_timings: bool,
    host_budget: &mut HostPhaseBudget,
) -> Result<Option<CudaQueuedIdwtBatch>, Error> {
    let mut batch_components = host_budget.try_vec_with_capacity(color.components.len())?;
    for component in &color.components {
        batch_components.push(component);
    }
    run_color_component_idwt_batches(
        context,
        &batch_components,
        component_work,
        pool,
        collect_stage_timings,
        host_budget.live_bytes(),
        false,
    )
}

/// Replicate a component decoded on its own sampling grid onto the image
/// grid, as the CPU decoder does before its store, and point the component's
/// store at the replicated plane.
fn expand_sampled_component(
    context: &j2k_cuda_runtime::CudaContext,
    pool: &CudaBufferPool,
    component: &mut CudaDecodedComponent,
    sampling: (u8, u8),
    dimensions: (u32, u32),
) -> Result<(), Error> {
    let store = component.store;
    let plane = (
        store.input_rect.x1.saturating_sub(store.input_rect.x0),
        store.input_rect.y1.saturating_sub(store.input_rect.y0),
    );
    // A component-grid plan stores each whole plane, and the plane has the
    // size its sampling gives it in an origin-zero image.
    if plane != sampled_dimensions(dimensions, sampling)
        || (store.source_x, store.source_y) != (0, 0)
        || (store.output_x, store.output_y) != (0, 0)
        || (store.copy_width, store.copy_height) != plane
        || (store.output_width, store.output_height) != plane
    {
        return Err(Error::capability_rejected(
            j2k_core::CapabilityRejection::geometry_mismatch(CUDA_HTJ2K_PLAN_INVARIANT_FAILED),
        ));
    }
    let expanded = J2kCudaEngine::new(context)
        .j2k_expand_sampled_plane_device_with_pool(
            pooled_cuda_buffer(&component.buffer)?,
            CudaJ2kExpandSampledPlaneJob {
                input_width: plane.0,
                input_height: plane.1,
                input_x: 0,
                input_y: 0,
                output_width: dimensions.0,
                output_height: dimensions.1,
                offset_x: 0,
                offset_y: 0,
                sampling_x: u32::from(sampling.0),
                sampling_y: u32::from(sampling.1),
                // Every sample of an origin-zero image is covered.
                fill: 0.0,
            },
            pool,
        )
        .map_err(cuda_error)?;
    let (buffer, execution) = expanded.into_parts();
    component.buffer = buffer;
    component.store = CudaHtj2kStoreStep {
        input_rect: CudaHtj2kRect {
            x0: 0,
            y0: 0,
            x1: dimensions.0,
            y1: dimensions.1,
        },
        copy_width: dimensions.0,
        copy_height: dimensions.1,
        output_width: dimensions.0,
        output_height: dimensions.1,
        ..store
    };
    component.dispatches = component
        .dispatches
        .saturating_add(execution.kernel_dispatches());
    component.decode_dispatches = component
        .decode_dispatches
        .saturating_add(execution.decode_kernel_dispatches());
    Ok(())
}

pub(super) fn finish_color_components(
    context: &j2k_cuda_runtime::CudaContext,
    pool: &CudaBufferPool,
    component_work: Vec<CudaComponentDecodeWork>,
    color: &mut CudaHtj2kColorDecodePlans,
) -> Result<PreparedColorComponents, Error> {
    let [work0, work1, work2]: [CudaComponentDecodeWork; 3] =
        component_work.try_into().map_err(|_| {
            Error::capability_rejected(j2k_core::CapabilityRejection::missing_prepared_plan(
                CUDA_HTJ2K_KERNELS_NOT_READY,
            ))
        })?;
    let mut components = [
        finish_cuda_component_decode(work0)?,
        finish_cuda_component_decode(work1)?,
        finish_cuda_component_decode(work2)?,
    ];
    for (component, &sampling) in components.iter_mut().zip(&color.sampling) {
        if sampling != (1, 1) {
            expand_sampled_component(context, pool, component, sampling, color.dimensions)?;
        }
    }
    let stores = [
        &components[0].store,
        &components[1].store,
        &components[2].store,
    ];
    validate_color_stores(stores, color.dimensions)?;

    let dispatches = components
        .iter()
        .map(|component| component.dispatches)
        .sum::<usize>();
    let decode_dispatches = components
        .iter()
        .map(|component| component.decode_dispatches)
        .sum::<usize>();
    for component in &components {
        component.timings.add_to_report(&mut color.report);
    }
    Ok(PreparedColorComponents {
        components,
        dispatches,
        decode_dispatches,
    })
}
