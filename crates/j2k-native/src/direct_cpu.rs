use alloc::vec::Vec;
use core::ops::Range;

use crate::error::{bail, DecodingError, Result};
use crate::j2c::idwt;
use crate::math::{dispatch, Level};
use crate::{
    try_resize_decode_elements, HtCodeBlockDecodeWorkspace, HtOwnedSubBandPlan,
    J2kCodeBlockDecodeWorkspace, J2kDirectBandId, J2kDirectColorPlan, J2kDirectGrayscalePlan,
    J2kDirectGrayscaleStep, J2kDirectIdwtStep, J2kDirectStoreStep, J2kIdwtBand,
    J2kOwnedSubBandPlan, J2kRect, J2kReferencedImageGeometry, J2kSingleDecompositionIdwtJob,
    J2kWaveletTransform,
};

mod allocation;
mod code_block;
mod native_output;
mod plan_view;
use allocation::{
    planned_referenced_classic_execution_bytes,
    planned_referenced_classic_native_output_execution_bytes,
    planned_referenced_htj2k_execution_bytes,
    planned_referenced_htj2k_native_output_execution_bytes, prepare_direct_scratch,
    DirectWorkspaceBudget,
};
mod color;
use color::apply_inverse_mct_region;
pub use color::{execute_direct_color_plan_rgb8_into, execute_direct_color_plan_rgba8_into};
mod component;
use component::{
    checked_area, checked_sub_band_job_output_range, execute_owned_component, native_gray_finish,
    plans_have_fractional_samples, prepare_sub_band_output, resize_and_zero, rounds_at_store,
    NativeGrayFinish, SubBandJobOutputRange,
};
mod referenced;
pub use referenced::{
    execute_referenced_htj2k_native, execute_referenced_htj2k_plan,
    execute_referenced_htj2k_plan_from_payloads, J2kDirectDecodedComponents, J2kDirectDecodedPlane,
};
mod referenced_staged;
pub use referenced_staged::{
    execute_referenced_classic_entropy_job, execute_referenced_htj2k_entropy_job,
    finish_referenced_classic_staged, finish_referenced_classic_tile_staged,
    finish_referenced_htj2k_staged, finish_referenced_htj2k_tile_staged,
    prepare_referenced_classic_entropy_workspace, prepare_referenced_classic_staged,
    prepare_referenced_classic_tile_staged, prepare_referenced_htj2k_entropy_workspace,
    prepare_referenced_htj2k_staged, prepare_referenced_htj2k_tile_staged, J2kDirectCodeBlockIndex,
    J2kDirectCpuEntropyWorkspace,
};
mod referenced_classic;
pub use referenced_classic::{
    execute_referenced_classic_native, execute_referenced_classic_plan,
    execute_referenced_classic_plan_from_payloads,
};
mod windowed;

#[derive(Clone, Copy)]
struct ReferencedNativeGray<'a> {
    component: &'a J2kDirectGrayscalePlan,
    finish: NativeGrayFinish<'a>,
}

#[derive(Clone, Copy)]
struct ReferencedNativeRgb<'a> {
    color: &'a J2kDirectColorPlan,
    finishes: [NativeGrayFinish<'a>; 3],
    bit_depth: u8,
    signed: bool,
}

fn full_reversible_tile(
    geometry: J2kReferencedImageGeometry<'_>,
) -> Option<&crate::J2kReferencedTilePlan> {
    let [tile] = geometry.tiles() else {
        return None;
    };
    let dimensions = geometry.full_dimensions();
    let full = J2kRect {
        x0: 0,
        y0: 0,
        x1: dimensions.0,
        y1: dimensions.1,
    };
    (geometry.output_rect() == full
        && tile.destination_rect() == full
        && tile.wavelet_transform() == J2kWaveletTransform::Reversible53)
        .then_some(tile)
}

fn referenced_native_gray(
    geometry: J2kReferencedImageGeometry<'_>,
    signed: bool,
) -> Option<ReferencedNativeGray<'_>> {
    let component = full_reversible_tile(geometry)?.grayscale_geometry()?;
    if component.dimensions != geometry.full_dimensions() {
        return None;
    }
    Some(ReferencedNativeGray {
        component,
        finish: native_gray_finish(component, signed)?,
    })
}

fn referenced_native_rgb(
    geometry: J2kReferencedImageGeometry<'_>,
    signed: bool,
) -> Option<ReferencedNativeRgb<'_>> {
    let color = full_reversible_tile(geometry)?.color_geometry()?;
    let [component0, component1, component2] = color.component_plans.as_slice() else {
        return None;
    };
    let bit_depth = color.bit_depths[0];
    let dimensions = geometry.full_dimensions();
    let finishes = [
        native_gray_finish(component0, signed)?,
        native_gray_finish(component1, signed)?,
        native_gray_finish(component2, signed)?,
    ];
    let expected_addend = canonical_rgb_store_addend(bit_depth, signed, color.mct);
    if color.transform != J2kWaveletTransform::Reversible53
        || color.bit_depths != [bit_depth; 3]
        || [component0, component1, component2]
            .iter()
            .any(|component| component.dimensions != dimensions || component.bit_depth != bit_depth)
        || finishes
            .iter()
            .any(|finish| finish.store.addend.to_bits() != expected_addend.to_bits())
    {
        return None;
    }
    Some(ReferencedNativeRgb {
        color,
        finishes,
        bit_depth,
        signed,
    })
}

fn canonical_rgb_store_addend(bit_depth: u8, signed: bool, mct: bool) -> f32 {
    if signed || mct {
        0.0
    } else {
        f32::from(
            1_u16
                .checked_shl(u32::from(bit_depth.saturating_sub(1)))
                .unwrap_or(0),
        )
    }
}

fn ensure_payload_cursor_exhausted(next: usize, payload_count: usize) -> Result<()> {
    if next == payload_count {
        Ok(())
    } else {
        Err(crate::DecodingError::CodeBlockDecodeFailure.into())
    }
}

/// Planned peak bytes one execution of `plan` allocates into empty
/// [`J2kDirectCpuScratch`], including the retained plan, computed without
/// allocating. `parallel` selects the extra owners of parallel execution
/// ([`J2kDirectCpuScratch::set_parallel_decode`]).
///
/// # Errors
///
/// Returns [`ValidationError::ImageTooLarge`](crate::ValidationError) when
/// the execution exceeds the per-decode memory bound execution enforces, or
/// another error when the plan is malformed.
#[doc(hidden)]
pub fn referenced_htj2k_plan_execution_bytes(
    plan: &crate::J2kReferencedHtj2kPlan,
    parallel: bool,
) -> Result<usize> {
    planned_referenced_htj2k_execution_bytes(plan, parallel)
}

/// Classic counterpart of [`referenced_htj2k_plan_execution_bytes`].
///
/// # Errors
///
/// Returns [`ValidationError::ImageTooLarge`](crate::ValidationError) when
/// the execution exceeds the per-decode memory bound execution enforces, or
/// another error when the plan is malformed.
#[doc(hidden)]
pub fn referenced_classic_plan_execution_bytes(
    plan: &crate::J2kReferencedClassicPlan,
    parallel: bool,
) -> Result<usize> {
    planned_referenced_classic_execution_bytes(plan, parallel)
}

/// Planned peak of any supported shared native Gray/RGB output path, or
/// `None` when the referenced plan retains its general execution route.
#[doc(hidden)]
pub fn referenced_classic_native_output_execution_bytes(
    plan: &crate::J2kReferencedClassicPlan,
    signed: bool,
    parallel: bool,
) -> Result<Option<usize>> {
    planned_referenced_classic_native_output_execution_bytes(plan, signed, parallel)
}

/// Planned peak of any supported shared native Gray/RGB output path, or
/// `None` when the referenced plan retains its general execution route.
#[doc(hidden)]
pub fn referenced_htj2k_native_output_execution_bytes(
    plan: &crate::J2kReferencedHtj2kPlan,
    signed: bool,
    parallel: bool,
) -> Result<Option<usize>> {
    planned_referenced_htj2k_native_output_execution_bytes(plan, signed, parallel)
}

/// Adapter reusable scratch for executing direct J2K RGB plans on the CPU.
#[derive(Debug, Default)]
pub struct J2kDirectCpuScratch {
    component_band_sets: Vec<DirectComponentBandScratch>,
    component_planes: Vec<DirectComponentPlane>,
    compressed_payload: Vec<u8>,
    classic_workspace: J2kCodeBlockDecodeWorkspace,
    ht_workspace: HtCodeBlockDecodeWorkspace,
    /// Extra HT workspaces for parallel referenced execution, one per
    /// additional Rayon worker.
    ht_task_workspaces: Vec<HtCodeBlockDecodeWorkspace>,
    /// Extra classic workspaces for parallel referenced classic execution,
    /// one per additional Rayon worker.
    classic_task_workspaces: Vec<ClassicTaskWorkspace>,
    /// Whether referenced execution may spread work over the Rayon pool.
    parallel: bool,
    staged_state: Option<StagedDirectState>,
}

/// One extra Rayon worker's state for parallel referenced classic execution:
/// its code-block workspace and the buffer it joins a code block's payload
/// fragments into when a multi-layer codestream splits them.
#[derive(Debug, Default)]
struct ClassicTaskWorkspace {
    decode: J2kCodeBlockDecodeWorkspace,
    payload: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StagedDirectRoute {
    Classic,
    Htj2k,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StagedDirectState {
    route: StagedDirectRoute,
    next_tile: usize,
    active_tile: Option<usize>,
    tile_count: usize,
}

impl J2kDirectCpuScratch {
    /// Create empty direct-plan CPU scratch.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            component_band_sets: Vec::new(),
            component_planes: Vec::new(),
            compressed_payload: Vec::new(),
            classic_workspace: J2kCodeBlockDecodeWorkspace::empty(),
            ht_workspace: HtCodeBlockDecodeWorkspace::empty(),
            ht_task_workspaces: Vec::new(),
            classic_task_workspaces: Vec::new(),
            parallel: false,
            staged_state: None,
        }
    }

    /// Let referenced plan execution decode code-block rows and wavelet bands
    /// on the shared Rayon pool. Off by default; batch workers enable it when
    /// fewer workers than host threads are running.
    #[doc(hidden)]
    pub fn set_parallel_decode(&mut self, parallel: bool) {
        self.parallel = parallel;
    }

    /// Release retained scratch allocations. The parallel-decode setting is
    /// kept.
    pub fn clear(&mut self) {
        let parallel = self.parallel;
        *self = Self::new();
        self.parallel = parallel;
    }

    /// Bytes retained by the parse-free HT code-block workspace.
    #[doc(hidden)]
    #[must_use]
    pub fn retained_ht_workspace_bytes(&self) -> usize {
        self.ht_task_workspaces
            .iter()
            .try_fold(
                self.ht_workspace.allocated_bytes().ok(),
                |bytes, workspace| Some(bytes?.checked_add(workspace.allocated_bytes().ok()?)),
            )
            .flatten()
            .unwrap_or(usize::MAX)
    }

    /// Bytes retained by the parse-free classic code-block workspace.
    #[doc(hidden)]
    #[must_use]
    pub fn retained_classic_workspace_bytes(&self) -> usize {
        self.classic_task_workspaces
            .iter()
            .try_fold(
                self.classic_workspace.allocated_bytes().ok(),
                |bytes, task| Some(bytes?.checked_add(task.decode.allocated_bytes().ok()?)),
            )
            .flatten()
            .unwrap_or(usize::MAX)
    }

    /// Length and capacity of each extra classic task's payload buffer.
    #[cfg(test)]
    fn classic_task_payloads(&self) -> Vec<(usize, usize)> {
        self.classic_task_workspaces
            .iter()
            .map(|task| (task.payload.len(), task.payload.capacity()))
            .collect()
    }

    /// Number of coefficient/IDWT buffer owners retained by this scratch.
    ///
    /// Referenced multi-tile execution retains the maximum live tile shape,
    /// not the sum of every tile's bands.
    #[doc(hidden)]
    #[must_use]
    pub fn retained_band_owner_count(&self) -> usize {
        self.component_band_sets
            .iter()
            .map(|component| component.bands.len())
            .sum()
    }

    /// Prepare retained scratch for `plan` and report the actual-capacity peak
    /// allocation for one execution, including the retained plan and temporary
    /// scalar code-block workspace.
    ///
    /// This is an adapter accounting hook used to admit concurrent direct CPU
    /// executions without treating every small ROI as a worst-case full-frame
    /// native decode.
    #[doc(hidden)]
    pub fn prepare_execution_allocation_bytes(
        &mut self,
        plan: &J2kDirectColorPlan,
    ) -> Result<usize> {
        prepare_direct_scratch(plan, self).map(DirectWorkspaceBudget::peak_bytes)
    }

    #[cfg(test)]
    fn allocation_profile_for_tests(&self) -> DirectScratchAllocationProfile {
        let band_buffers = self
            .component_band_sets
            .iter()
            .map(|component| component.bands.len())
            .sum();
        let band_sample_len = self
            .component_band_sets
            .iter()
            .flat_map(|component| component.bands.iter())
            .map(|band| band.coefficients.len())
            .sum();
        let band_sample_capacity = self
            .component_band_sets
            .iter()
            .flat_map(|component| component.bands.iter())
            .map(|band| band.coefficients.capacity())
            .sum();
        let component_sample_len = self
            .component_planes
            .iter()
            .map(|plane| plane.samples.len())
            .sum();
        let component_sample_capacity = self
            .component_planes
            .iter()
            .map(|plane| plane.samples.capacity())
            .sum();
        DirectScratchAllocationProfile {
            component_band_sets: self.component_band_sets.len(),
            component_planes: self.component_planes.len(),
            band_buffers,
            band_sample_len,
            band_sample_capacity,
            component_sample_len,
            component_sample_capacity,
            compressed_payload_capacity: self.compressed_payload.capacity(),
            classic_workspace_bytes: self.retained_classic_workspace_bytes(),
            ht_workspace_bytes: self.retained_ht_workspace_bytes(),
        }
    }
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DirectScratchAllocationProfile {
    component_band_sets: usize,
    component_planes: usize,
    band_buffers: usize,
    band_sample_len: usize,
    band_sample_capacity: usize,
    component_sample_len: usize,
    component_sample_capacity: usize,
    compressed_payload_capacity: usize,
    classic_workspace_bytes: usize,
    ht_workspace_bytes: usize,
}

#[derive(Debug, Default)]
struct DirectComponentBandScratch {
    bands: Vec<DirectCpuBand>,
    active_len: usize,
}

impl DirectComponentBandScratch {
    fn reset(&mut self) {
        self.active_len = 0;
    }

    fn active(&self) -> &[DirectCpuBand] {
        &self.bands[..self.active_len]
    }

    fn prepare_band(
        &mut self,
        band_id: J2kDirectBandId,
        rect: J2kRect,
        len: usize,
    ) -> Result<usize> {
        if let Some(index) = self.active_len.checked_sub(1) {
            let band = &self.bands[index];
            if band.band_id == band_id {
                if band.rect != rect || band.coefficients.len() != len {
                    return Err(DecodingError::CodeBlockDecodeFailure.into());
                }
                return Ok(index);
            }
        }
        let index = self.active_len;
        if index == self.bands.len() {
            return Err(DecodingError::HostAllocationFailed.into());
        }
        let band = &mut self.bands[index];
        band.band_id = band_id;
        band.rect = rect;
        resize_and_zero(&mut band.coefficients, len)?;
        self.active_len += 1;
        Ok(index)
    }
}

#[derive(Debug)]
struct DirectCpuBand {
    band_id: J2kDirectBandId,
    rect: J2kRect,
    coefficients: Vec<f32>,
}

impl DirectCpuBand {
    const fn empty() -> Self {
        Self {
            band_id: 0,
            rect: J2kRect {
                x0: 0,
                y0: 0,
                x1: 0,
                y1: 0,
            },
            coefficients: Vec::new(),
        }
    }
}

#[derive(Debug, Default)]
struct DirectComponentPlane {
    width: u32,
    height: u32,
    samples: Vec<f32>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{encode, encode_htj2k, DecodeSettings, DecoderContext, EncodeOptions, Image};
    use alloc::vec;

    const EMPTY_DIRECT_CPU_SCRATCH: J2kDirectCpuScratch = J2kDirectCpuScratch::new();

    #[test]
    fn direct_cpu_scratch_constructor_remains_const() {
        let scratch = EMPTY_DIRECT_CPU_SCRATCH;
        assert_eq!(
            scratch.allocation_profile_for_tests(),
            DirectScratchAllocationProfile {
                component_band_sets: 0,
                component_planes: 0,
                band_buffers: 0,
                band_sample_len: 0,
                band_sample_capacity: 0,
                component_sample_len: 0,
                component_sample_capacity: 0,
                compressed_payload_capacity: 0,
                classic_workspace_bytes: 0,
                ht_workspace_bytes: 0,
            }
        );
    }

    #[test]
    fn consecutive_entropy_steps_reuse_one_coefficient_band() {
        let mut bands = DirectComponentBandScratch {
            bands: vec![DirectCpuBand::empty()],
            active_len: 0,
        };
        let rect = J2kRect {
            x0: 0,
            y0: 0,
            x1: 2,
            y1: 2,
        };
        let first = bands
            .prepare_band(7, rect, 4)
            .expect("first entropy step prepares the band");
        bands.bands[first]
            .coefficients
            .copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);

        let second = bands
            .prepare_band(7, rect, 4)
            .expect("second entropy step reuses the band");

        assert_eq!(second, first);
        assert_eq!(bands.active_len, 1);
        assert_eq!(bands.bands[second].coefficients, [1.0, 2.0, 3.0, 4.0]);
    }

    fn direct_htj2k_rgb_plan() -> (J2kDirectColorPlan, J2kRect) {
        let pixels = (0..16 * 16 * 3)
            .map(|idx| {
                u8::try_from((idx * 13 + idx / 3) & 0xff)
                    .expect("test pattern is masked to one byte")
            })
            .collect::<Vec<_>>();
        let options = EncodeOptions {
            reversible: true,
            num_decomposition_levels: 2,
            ..EncodeOptions::default()
        };
        let bytes = encode_htj2k(&pixels, 16, 16, 3, 8, false, &options).expect("encode HTJ2K RGB");
        let image = Image::new(
            &bytes,
            &DecodeSettings {
                target_resolution: Some((4, 4)),
                ..DecodeSettings::default()
            },
        )
        .expect("scaled image");
        let output_region = J2kRect {
            x0: 1,
            y0: 1,
            x1: 3,
            y1: 3,
        };
        let mut context = DecoderContext::default();
        let plan = image
            .build_direct_color_plan_region_with_context(&mut context, (1, 1, 2, 2))
            .expect("direct color plan");
        (plan, output_region)
    }

    #[test]
    fn direct_cpu_scratch_retains_component_buffers_between_executions() {
        let (plan, output_region) = direct_htj2k_rgb_plan();
        let stride = output_region.width() as usize * 3;
        let mut out = vec![0_u8; stride * output_region.height() as usize];
        let mut scratch = J2kDirectCpuScratch::new();

        execute_direct_color_plan_rgb8_into(&plan, output_region, &mut scratch, &mut out, stride)
            .expect("first direct execute");
        let first = scratch.allocation_profile_for_tests();

        execute_direct_color_plan_rgb8_into(&plan, output_region, &mut scratch, &mut out, stride)
            .expect("second direct execute");
        let second = scratch.allocation_profile_for_tests();

        assert_eq!(first.component_band_sets, 3);
        assert_eq!(first.component_planes, 3);
        assert_eq!(second.component_band_sets, first.component_band_sets);
        assert_eq!(second.component_planes, first.component_planes);
        assert_eq!(second.band_buffers, first.band_buffers);
        assert_eq!(
            second.component_sample_capacity,
            first.component_sample_capacity
        );
        assert_eq!(second.band_sample_capacity, first.band_sample_capacity);
        assert!(second.band_sample_capacity >= second.band_sample_len);
        assert!(second.component_sample_capacity >= second.component_sample_len);
    }

    #[test]
    fn direct_cpu_scratch_clear_releases_every_retained_owner() {
        let (plan, output_region) = direct_htj2k_rgb_plan();
        let stride = output_region.width() as usize * 3;
        let mut out = vec![0_u8; stride * output_region.height() as usize];
        let mut scratch = J2kDirectCpuScratch::new();
        execute_direct_color_plan_rgb8_into(&plan, output_region, &mut scratch, &mut out, stride)
            .expect("populate direct scratch");

        scratch.clear();

        assert_eq!(
            scratch.allocation_profile_for_tests(),
            DirectScratchAllocationProfile {
                component_band_sets: 0,
                component_planes: 0,
                band_buffers: 0,
                band_sample_len: 0,
                band_sample_capacity: 0,
                component_sample_len: 0,
                component_sample_capacity: 0,
                compressed_payload_capacity: 0,
                classic_workspace_bytes: 0,
                ht_workspace_bytes: 0,
            }
        );
        assert_eq!(scratch.component_band_sets.capacity(), 0);
        assert_eq!(scratch.component_planes.capacity(), 0);
    }

    fn gray12_source(width: u32, height: u32, signed: bool) -> Vec<u8> {
        let mut source = Vec::with_capacity(width as usize * height as usize * 2);
        for index in 0..width * height {
            let value = (index.wrapping_mul(73) ^ index.rotate_left(7)) & 0x0fff;
            if signed {
                let sample = value as i16 - 2048;
                source.extend_from_slice(&sample.to_le_bytes());
            } else {
                source.extend_from_slice(&(value as u16).to_le_bytes());
            }
        }
        source
    }

    fn rgb12_source(width: u32, height: u32) -> Vec<u8> {
        let mut source = Vec::with_capacity(width as usize * height as usize * 6);
        for pixel in 0..width * height {
            for component in 0..3 {
                let sample =
                    (pixel.wrapping_mul(73) + component * 977 + pixel.rotate_left(component + 1))
                        & 0x0fff;
                source.extend_from_slice(&(sample as u16).to_le_bytes());
            }
        }
        source
    }

    fn planar_rgb16(source: &[u8]) -> Vec<u8> {
        let pixels = source.len() / 6;
        let mut planar = vec![0_u8; source.len()];
        for pixel in 0..pixels {
            for component in 0..3 {
                let src = 6 * pixel + 2 * component;
                let dst = 2 * (component * pixels + pixel);
                planar[dst..dst + 2].copy_from_slice(&source[src..src + 2]);
            }
        }
        planar
    }

    fn crop_rgb16(source: &[u8], width: usize, region: (usize, usize, usize, usize)) -> Vec<u8> {
        let (x, y, w, h) = region;
        let mut cropped = Vec::with_capacity(w * h * 6);
        for row in y..y + h {
            let start = 6 * (row * width + x);
            cropped.extend_from_slice(&source[start..start + 6 * w]);
        }
        cropped
    }

    fn declare_ht_over_classic_blocks(mut codestream: Vec<u8>) -> Vec<u8> {
        let cod = codestream
            .windows(2)
            .position(|marker| marker == [0xff, 0x52])
            .expect("classic fixture COD marker");
        // CAP: Pcap selects Part 15 and Ccap15 selects HtDeclared, while the
        // unchanged COD keeps the actual code blocks classic.
        codestream.splice(
            cod..cod,
            [0xff, 0x50, 0x00, 0x08, 0x00, 0x02, 0x00, 0x00, 0x80, 0x00],
        );
        codestream
    }

    #[test]
    fn referenced_ht_general_executes_multitile_ht_and_tile_local_classic_payloads() {
        let (width, height) = (67_u32, 53_u32);
        let source = (0..width * height)
            .map(|index| {
                let (x, y) = (index % width, index / width);
                u8::try_from((x * 17 + y * 29 + (x ^ y) * 3) & 0xff)
                    .expect("fixture sample is masked")
            })
            .collect::<Vec<_>>();
        let options = EncodeOptions {
            reversible: true,
            num_decomposition_levels: 2,
            tile_size: Some((32, 28)),
            ..EncodeOptions::default()
        };
        let pure_ht = encode_htj2k(&source, width, height, 1, 8, false, &options)
            .expect("encode multi-tile HT fixture");
        let declared = declare_ht_over_classic_blocks(
            encode(&source, width, height, 1, 8, false, &options)
                .expect("encode multi-tile classic fixture"),
        );

        for (label, encoded, tile_local_classic) in [
            ("HT blocks", pure_ht, false),
            ("HtDeclared classic blocks", declared, true),
        ] {
            let image = Image::new(&encoded, &DecodeSettings::default()).expect(label);
            let plan = image
                .build_referenced_htj2k_plan_region_with_context(
                    &mut DecoderContext::default(),
                    (0, 0, width, height),
                )
                .expect("multi-tile HT referenced plan");
            assert!(plan.tiles().len() > 1, "{label}: one tile");
            if tile_local_classic {
                assert!(plan.payloads().is_empty(), "{label}: global HT records");
                assert!(
                    plan.tiles()
                        .iter()
                        .filter(|tile| !tile.classic_payloads().is_empty())
                        .count()
                        > 1,
                    "{label}: classic payloads did not span tiles"
                );
                assert!(
                    plan.tiles().iter().all(|tile| {
                        !tile.classic_payloads().is_empty() && !tile.classic_ranges().is_empty()
                    }),
                    "{label}: a tile has no local classic cursor"
                );
            } else {
                assert!(!plan.payloads().is_empty(), "{label}: no HT records");
                assert!(
                    plan.tiles()
                        .iter()
                        .filter(|tile| tile.payload_records().record_count > 0)
                        .count()
                        > 1,
                    "{label}: HT records did not span tiles"
                );
                assert!(
                    plan.tiles()
                        .iter()
                        .all(|tile| tile.classic_payloads().is_empty()),
                    "{label}: unexpected classic records"
                );
            }

            let mut scratch = J2kDirectCpuScratch::new();
            let decoded = execute_referenced_htj2k_plan(&plan, &encoded, false, &mut scratch)
                .expect("execute multi-tile HT referenced plan");
            let actual = decoded.plane(0).expect("grayscale plane").samples();
            assert_eq!(actual.len(), source.len(), "{label}: output length");
            for (index, (&actual, &expected)) in actual.iter().zip(&source).enumerate() {
                assert_eq!(actual, f32::from(expected), "{label}: sample {index}");
            }
        }
    }

    fn assert_ht_gray_case(
        image: &Image<'_>,
        encoded: &[u8],
        source: &[u8],
        dimensions: (u32, u32),
        signed: bool,
    ) {
        let plan = image
            .build_referenced_htj2k_plan_region_with_context(
                &mut DecoderContext::default(),
                (0, 0, dimensions.0, dimensions.1),
            )
            .expect("HT referenced plan");
        for parallel in [false, true] {
            let specialized =
                referenced_htj2k_native_output_execution_bytes(&plan, signed, parallel)
                    .expect("HT native gray peak")
                    .expect("HT native gray eligibility");
            assert!(specialized <= referenced_htj2k_plan_execution_bytes(&plan, parallel).unwrap());
        }
        let mut output = vec![0_u8; source.len()];
        let mut scratch = J2kDirectCpuScratch::new();
        let mut first_profile = None;
        for pass in 0..2 {
            assert!(execute_referenced_htj2k_native(
                &plan,
                encoded,
                signed,
                false,
                &mut output,
                &mut scratch,
            )
            .expect("HT native gray execute"));
            assert_eq!(output, source, "signed={signed} HT pass={pass}");
            let profile = scratch.allocation_profile_for_tests();
            if let Some(first) = first_profile {
                assert_eq!(profile, first);
            } else {
                first_profile = Some(profile);
            }
            output.fill(0);
        }
        assert!(
            first_profile.unwrap().component_sample_capacity
                < dimensions.0 as usize * dimensions.1 as usize
        );
    }

    fn assert_classic_gray_case(
        image: &Image<'_>,
        encoded: &[u8],
        source: &[u8],
        dimensions: (u32, u32),
        signed: bool,
    ) {
        let plan = image
            .build_referenced_classic_plan_region_with_context(
                &mut DecoderContext::default(),
                (0, 0, dimensions.0, dimensions.1),
            )
            .expect("classic referenced plan");
        for parallel in [false, true] {
            let specialized =
                referenced_classic_native_output_execution_bytes(&plan, signed, parallel)
                    .expect("classic native gray peak")
                    .expect("classic native gray eligibility");
            assert!(
                specialized <= referenced_classic_plan_execution_bytes(&plan, parallel).unwrap()
            );
        }
        let mut output = vec![0_u8; source.len()];
        let mut scratch = J2kDirectCpuScratch::new();
        let mut first_profile = None;
        for pass in 0..2 {
            assert!(execute_referenced_classic_native(
                &plan,
                encoded,
                signed,
                false,
                &mut output,
                &mut scratch,
            )
            .expect("classic native gray execute"));
            assert_eq!(output, source, "signed={signed} classic pass={pass}");
            let profile = scratch.allocation_profile_for_tests();
            if let Some(first) = first_profile {
                assert_eq!(profile, first);
            } else {
                first_profile = Some(profile);
            }
            output.fill(0);
        }
        assert!(
            first_profile.unwrap().component_sample_capacity
                < dimensions.0 as usize * dimensions.1 as usize
        );
    }

    fn assert_rgb_full_case(
        image: &Image<'_>,
        encoded: &[u8],
        source: &[u8],
        dimensions: (u32, u32),
        ht: bool,
        planar: bool,
    ) {
        let mut output = vec![0_u8; source.len()];
        if ht {
            let plan = image
                .build_referenced_htj2k_plan_region_with_context(
                    &mut DecoderContext::default(),
                    (0, 0, dimensions.0, dimensions.1),
                )
                .expect("HT RGB plan");
            let specialized = referenced_htj2k_native_output_execution_bytes(&plan, false, false)
                .expect("HT RGB peak")
                .expect("HT RGB eligibility");
            assert!(specialized <= referenced_htj2k_plan_execution_bytes(&plan, false).unwrap());
            assert!(execute_referenced_htj2k_native(
                &plan,
                encoded,
                false,
                planar,
                &mut output,
                &mut J2kDirectCpuScratch::new(),
            )
            .expect("HT RGB native execute"));
        } else {
            let plan = image
                .build_referenced_classic_plan_region_with_context(
                    &mut DecoderContext::default(),
                    (0, 0, dimensions.0, dimensions.1),
                )
                .expect("classic RGB plan");
            let specialized = referenced_classic_native_output_execution_bytes(&plan, false, false)
                .expect("classic RGB peak")
                .expect("classic RGB eligibility");
            assert!(specialized <= referenced_classic_plan_execution_bytes(&plan, false).unwrap());
            assert!(execute_referenced_classic_native(
                &plan,
                encoded,
                false,
                planar,
                &mut output,
                &mut J2kDirectCpuScratch::new(),
            )
            .expect("classic RGB native execute"));
        }
        assert_eq!(
            output,
            if planar {
                planar_rgb16(source)
            } else {
                source.to_vec()
            },
            "ht={ht} planar={planar}",
        );
    }

    #[test]
    fn referenced_gray_native_reuses_production_pyramid_for_classic_and_ht() {
        let (width, height) = (257, 193);
        let options = EncodeOptions {
            reversible: true,
            num_decomposition_levels: 3,
            ..EncodeOptions::default()
        };
        for signed in [false, true] {
            let source = gray12_source(width, height, signed);
            for ht in [false, true] {
                let encoded = if ht {
                    encode_htj2k(&source, width, height, 1, 12, signed, &options)
                } else {
                    encode(&source, width, height, 1, 12, signed, &options)
                }
                .expect("encode reversible grayscale");
                let image = Image::new(&encoded, &DecodeSettings::default()).expect("image");
                if ht {
                    assert_ht_gray_case(&image, &encoded, &source, (width, height), signed);
                } else {
                    assert_classic_gray_case(&image, &encoded, &source, (width, height), signed);
                }
            }
        }

        let source = gray12_source(width, height, false);
        let one_level = EncodeOptions {
            reversible: true,
            num_decomposition_levels: 1,
            ..EncodeOptions::default()
        };
        let encoded = encode_htj2k(&source, width, height, 1, 12, false, &one_level)
            .expect("encode one-level HT grayscale");
        let image = Image::new(&encoded, &DecodeSettings::default()).expect("one-level image");
        let plan = image
            .build_referenced_htj2k_plan_region_with_context(
                &mut DecoderContext::default(),
                (0, 0, width, height),
            )
            .expect("one-level HT referenced plan");
        let mut output = vec![0_u8; source.len()];
        assert!(execute_referenced_htj2k_native(
            &plan,
            &encoded,
            false,
            false,
            &mut output,
            &mut J2kDirectCpuScratch::new(),
        )
        .expect("one-level native gray execute"));
        assert_eq!(output, source);

        let encoded = encode_htj2k(&source, width, height, 1, 12, false, &options)
            .expect("encode reduced HT grayscale");
        let image = Image::new_with_reduction(&encoded, &DecodeSettings::default(), 1)
            .expect("reduced image");
        let reduced_dimensions = (image.width(), image.height());
        let oracle = image
            .decode_native_components()
            .expect("ordinary reduced native decode");
        let expected = oracle.planes()[0].data();
        let plan = image
            .build_referenced_htj2k_plan_region_with_context(
                &mut DecoderContext::default(),
                (0, 0, reduced_dimensions.0, reduced_dimensions.1),
            )
            .expect("reduced HT referenced plan");
        assert_eq!(plan.full_dimensions(), reduced_dimensions);
        assert!(
            referenced_htj2k_native_output_execution_bytes(&plan, false, false)
                .expect("reduced native gray peak")
                .is_some()
        );
        let mut output = vec![0_u8; expected.len()];
        assert!(execute_referenced_htj2k_native(
            &plan,
            &encoded,
            false,
            false,
            &mut output,
            &mut J2kDirectCpuScratch::new(),
        )
        .expect("reduced native gray execute"));
        assert_eq!(output, expected);
    }

    #[test]
    fn referenced_rgb_native_preserves_full_reversible_samples_and_layouts() {
        let (width, height) = (129, 97);
        let source = rgb12_source(width, height);
        let options = EncodeOptions {
            reversible: true,
            num_decomposition_levels: 2,
            use_mct: true,
            ..EncodeOptions::default()
        };
        for ht in [false, true] {
            let encoded = if ht {
                encode_htj2k(&source, width, height, 3, 12, false, &options)
            } else {
                encode(&source, width, height, 3, 12, false, &options)
            }
            .expect("encode reversible RGB");
            let image = Image::new(&encoded, &DecodeSettings::default()).expect("RGB image");
            for planar in [false, true] {
                assert_rgb_full_case(&image, &encoded, &source, (width, height), ht, planar);
            }
        }

        let encoded = encode(&source, width, height, 3, 12, false, &options)
            .expect("encode cropped classic RGB");
        let image = Image::new(&encoded, &DecodeSettings::default()).expect("cropped RGB image");
        let region = (13, 9, 77, 61);
        let plan = image
            .build_referenced_classic_plan_region_with_context(
                &mut DecoderContext::default(),
                region,
            )
            .expect("cropped classic RGB plan");
        let expected = crop_rgb16(
            &source,
            width as usize,
            (
                region.0 as usize,
                region.1 as usize,
                region.2 as usize,
                region.3 as usize,
            ),
        );
        for planar in [false, true] {
            let mut output = vec![0_u8; expected.len()];
            assert!(execute_referenced_classic_native(
                &plan,
                &encoded,
                false,
                planar,
                &mut output,
                &mut J2kDirectCpuScratch::new(),
            )
            .expect("cropped classic RGB native execute"));
            assert_eq!(
                output,
                if planar {
                    planar_rgb16(&expected)
                } else {
                    expected.clone()
                }
            );
        }
    }

    #[test]
    fn prepared_direct_execution_reports_its_actual_peak_allocation() {
        let (plan, _) = direct_htj2k_rgb_plan();
        let plan_bytes = plan.retained_allocation_bytes().expect("plan bytes");
        let mut scratch = J2kDirectCpuScratch::new();

        let peak = scratch
            .prepare_execution_allocation_bytes(&plan)
            .expect("prepare direct execution");

        assert!(peak >= plan_bytes);
        assert!(peak <= crate::DEFAULT_MAX_DECODE_BYTES);
        assert_eq!(
            scratch
                .prepare_execution_allocation_bytes(&plan)
                .expect("re-prepare retained direct execution"),
            peak
        );
    }

    #[test]
    fn direct_cpu_rejects_aggregate_planes_before_allocating_scratch() {
        let (mut plan, _) = direct_htj2k_rgb_plan();
        for component in &mut plan.component_plans {
            for step in &mut component.steps {
                if let J2kDirectGrayscaleStep::Store(store) = step {
                    store.output_width = 60_000;
                    store.output_height = 60_000;
                }
            }
        }
        let mut scratch = J2kDirectCpuScratch::new();

        assert_eq!(
            prepare_direct_scratch(&plan, &mut scratch),
            Err(crate::DecodeError::Validation(
                crate::ValidationError::ImageTooLarge
            ))
        );
        assert_eq!(scratch.component_band_sets.capacity(), 0);
        assert_eq!(scratch.component_planes.capacity(), 0);
    }
}
