// SPDX-License-Identifier: MIT OR Apache-2.0

use super::super::{
    fill_without_allocation, normalize_outer_owner, try_reserve_decode_elements, ClassicTaskShape,
    DirectComponentBandScratch, DirectComponentPlane, DirectCpuBand, J2kDirectCpuScratch, Result,
    Vec,
};
use super::view::{validate_referenced_shape, NativeScratchLayout, ReferencedScratchLayout};
use crate::direct_cpu::plan_view::ReferencedPlanView;

pub(super) fn normalize_referenced_scratch(
    plan: ReferencedPlanView<'_>,
    compressed_payload_bytes: usize,
    retain_classic_workspace: bool,
    retain_ht_workspace: bool,
    retain_classic_task_workspaces: bool,
    native_gray: Option<NativeScratchLayout>,
    scratch: &mut J2kDirectCpuScratch,
) -> Result<()> {
    validate_referenced_shape(plan)?;
    let layout = ReferencedScratchLayout::new(plan, native_gray.as_ref());
    let component_count = layout.component_count();
    let plane_count = layout.plane_count();
    normalize_outer_owner(&mut scratch.component_band_sets, component_count);
    normalize_outer_owner(&mut scratch.component_planes, plane_count);
    fill_without_allocation(
        &mut scratch.component_band_sets,
        component_count,
        DirectComponentBandScratch::default,
    );
    fill_without_allocation(
        &mut scratch.component_planes,
        plane_count,
        DirectComponentPlane::default,
    );

    for component_index in 0..component_count {
        let band_count = layout.band_count(component_index)?;
        if let Some(component) = scratch.component_band_sets.get_mut(component_index) {
            if layout.is_native() && component.bands.capacity() > band_count.saturating_mul(2) {
                component.bands = Vec::new();
            }
            normalize_outer_owner(&mut component.bands, band_count);
            fill_without_allocation(&mut component.bands, band_count, DirectCpuBand::empty);
            for band_index in 0..band_count {
                let target_len = layout.band_samples(component_index, band_index)?;
                if let Some(band) = component.bands.get_mut(band_index) {
                    if !layout.is_pyramid_scratch(band_index, band_count) {
                        band.coefficients.clear();
                    }
                    if band.coefficients.capacity() < target_len
                        || (layout.is_native()
                            && band.coefficients.capacity() > target_len.saturating_mul(2))
                    {
                        band.coefficients = Vec::new();
                    }
                }
            }
            component.active_len = 0;
        }

        let plane_len = layout.plane_samples(component_index)?;
        if let Some(plane) = scratch.component_planes.get_mut(component_index) {
            if !layout.is_native() {
                plane.samples.clear();
            }
            if plane.samples.capacity() < plane_len
                || (layout.is_native() && plane.samples.capacity() > plane_len.saturating_mul(2))
            {
                plane.samples = Vec::new();
            }
        }
    }
    for plane_index in component_count..plane_count {
        let plane_len = layout.plane_samples(plane_index)?;
        if let Some(plane) = scratch.component_planes.get_mut(plane_index) {
            if plane.samples.capacity() < plane_len
                || plane.samples.capacity() > plane_len.saturating_mul(2)
            {
                plane.samples = Vec::new();
            }
        }
    }
    scratch.compressed_payload.clear();
    if scratch.compressed_payload.capacity() < compressed_payload_bytes {
        scratch.compressed_payload = Vec::new();
    }
    if !retain_classic_workspace {
        scratch.classic_workspace = crate::J2kCodeBlockDecodeWorkspace::default();
    }
    if !retain_ht_workspace {
        scratch.ht_workspace = crate::HtCodeBlockDecodeWorkspace::default();
        scratch.ht_task_workspaces = Vec::new();
    }
    if !retain_classic_task_workspaces {
        scratch.classic_task_workspaces = Vec::new();
    }
    scratch.staged_state = None;
    Ok(())
}

pub(super) fn reserve_referenced_scratch(
    plan: ReferencedPlanView<'_>,
    compressed_payload_bytes: usize,
    retained_classic_workspace_dimensions: Option<(u32, u32)>,
    retained_ht_workspace_dimensions: Option<(u32, u32)>,
    classic_tasks: Option<ClassicTaskShape>,
    native_gray: Option<NativeScratchLayout>,
    scratch: &mut J2kDirectCpuScratch,
) -> Result<()> {
    let layout = ReferencedScratchLayout::new(plan, native_gray.as_ref());
    let component_count = layout.component_count();
    let plane_count = layout.plane_count();
    try_reserve_decode_elements(&mut scratch.component_band_sets, component_count)?;
    try_reserve_decode_elements(&mut scratch.component_planes, plane_count)?;
    while scratch.component_band_sets.len() < component_count {
        scratch
            .component_band_sets
            .push(DirectComponentBandScratch::default());
    }
    while scratch.component_planes.len() < plane_count {
        scratch
            .component_planes
            .push(DirectComponentPlane::default());
    }
    for component_index in 0..component_count {
        let band_count = layout.band_count(component_index)?;
        let component = &mut scratch.component_band_sets[component_index];
        try_reserve_decode_elements(&mut component.bands, band_count)?;
        while component.bands.len() < band_count {
            component.bands.push(DirectCpuBand::empty());
        }
        for band_index in 0..band_count {
            let target = layout.band_samples(component_index, band_index)?;
            if layout.is_pyramid_scratch(band_index, band_count) {
                crate::try_resize_decode_elements(
                    &mut component.bands[band_index].coefficients,
                    target,
                    0.0,
                )?;
            } else {
                try_reserve_decode_elements(&mut component.bands[band_index].coefficients, target)?;
            }
        }
        let plane_target = layout.plane_samples(component_index)?;
        if layout.is_windowed() {
            crate::try_resize_decode_elements(
                &mut scratch.component_planes[component_index].samples,
                plane_target,
                0.0,
            )?;
        } else {
            try_reserve_decode_elements(
                &mut scratch.component_planes[component_index].samples,
                plane_target,
            )?;
        }
    }
    for plane_index in component_count..plane_count {
        let target = layout.plane_samples(plane_index)?;
        crate::try_resize_decode_elements(
            &mut scratch.component_planes[plane_index].samples,
            target,
            0.0,
        )?;
    }
    try_reserve_decode_elements(&mut scratch.compressed_payload, compressed_payload_bytes)?;
    if let Some((width, height)) = retained_classic_workspace_dimensions {
        scratch.classic_workspace.prepare(width, height)?;
    }
    if let Some((width, height)) = retained_ht_workspace_dimensions {
        scratch.ht_workspace.prepare(width, height)?;
    }
    super::super::reserve_ht_task_workspaces(retained_ht_workspace_dimensions, scratch)?;
    super::super::reserve_classic_task_workspaces(classic_tasks, scratch)
}
