// SPDX-License-Identifier: MIT OR Apache-2.0

//! Capacity-accounted reuse of decoded component owners across image calls.

use alloc::vec::Vec;
use core::mem::size_of;

use super::{DecodedComponentPlane, DecoderContext, MainHeader, TileToDecode, TileWorkspace};
use crate::error::{DecodeError, DecodingError, Result, ValidationError};
use crate::math::{PaddedSamples, SIMD_WIDTH};
use crate::measures::SampleFormat;
use crate::{
    checked_decode_sample_count, try_reserve_decode_elements, try_resize_decode_elements,
    DEFAULT_MAX_DECODE_BYTES,
};

const CONTEXT_ALLOCATION_WHAT: &str = "native decoder context retained components";

#[derive(Clone, Copy)]
pub(super) struct ReusedDecodeBaseline {
    pub(super) parser_live: usize,
    pub(super) channel_capacity: usize,
    pub(super) scratch_capacity: usize,
}

impl DecoderContext<'_> {
    pub(super) fn prepare_reused_decode_baseline(
        &mut self,
        retained_image_bytes: usize,
    ) -> Result<ReusedDecodeBaseline> {
        self.prepare_reused_decode_baseline_with_cap(retained_image_bytes, DEFAULT_MAX_DECODE_BYTES)
    }

    fn prepare_reused_decode_baseline_with_cap(
        &mut self,
        retained_image_bytes: usize,
        cap: usize,
    ) -> Result<ReusedDecodeBaseline> {
        // Parsed graphs borrow the previous input and are never reused.
        // Component, Tier-1, IDWT and decomposition owners are lifetime-free
        // and their exact capacities can be carried explicitly across
        // unrelated inputs: the decomposition owners wait in the tile context,
        // charged as retained scratch, until `reset` hands them to storage.
        self.storage.release_all_allocations();

        let retained_channel_bytes = match self.tile_decode_context.retained_channel_bytes() {
            Ok(bytes) => bytes,
            Err(error) if is_capacity_error(&error) => {
                self.tile_decode_context.release_channel_allocations();
                0
            }
            Err(error) => return Err(error),
        };
        let retained_scratch_bytes = self.tile_decode_context.retained_scratch_bytes()?;
        let retained_workspace_bytes =
            checked_combined_context_bytes(retained_channel_bytes, retained_scratch_bytes, cap)?;
        match checked_combined_context_bytes(retained_image_bytes, retained_workspace_bytes, cap) {
            Ok(parser_live) => Ok(ReusedDecodeBaseline {
                parser_live,
                channel_capacity: retained_channel_bytes,
                scratch_capacity: retained_scratch_bytes,
            }),
            Err(error) if retained_scratch_bytes != 0 => Err(error),
            Err(_) if retained_channel_bytes != 0 => {
                // Reuse is optional. A stale cache must never make a decode
                // fail when the same request fits with a fresh context.
                self.tile_decode_context.release_channel_allocations();
                Ok(ReusedDecodeBaseline {
                    parser_live: checked_combined_context_bytes(retained_image_bytes, 0, cap)?,
                    channel_capacity: 0,
                    scratch_capacity: 0,
                })
            }
            Err(error) => Err(error),
        }
    }

    pub(super) fn retry_without_retained_scratch_on_capacity<T>(
        &mut self,
        retained_scratch_bytes: usize,
        first_result: Result<T>,
        retry: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        // A decode that streams rows gave up its retained scratch before the
        // first row (`release_retained_before_streaming`), so once rows have
        // reached the sink a fresh context fails the same way, and a rerun
        // would only send them again.
        if retained_scratch_bytes == 0 || self.tile_decode_context.streamed_samples > 0 {
            return first_result;
        }
        match first_result {
            Err(error) if is_capacity_error(&error) => {
                // A retained cache is never allowed to turn a request that
                // fits a fresh decoder into a resource-cap failure.
                self.storage.release_all_allocations();
                self.tile_decode_context.release_tile_scratch_allocations();
                self.record_scratch_capacity_retry();
                retry(self)
            }
            result => result,
        }
    }

    /// After a decode: release the parsed graphs, which borrow the input,
    /// and keep the decomposition buffers of a decode that `succeeded` for
    /// the next one, unless this operation runs without them (see
    /// [`Self::without_kept_buffers_on_capacity`]). A failed decode keeps
    /// none.
    pub(super) fn release_storage_after_decode(&mut self, succeeded: bool) {
        if succeeded && self.keep_decomposition_buffers {
            self.storage
                .release_into(&mut self.tile_decode_context.decomposition_owners);
        } else {
            self.storage.release_all_allocations();
            core::mem::take(&mut self.tile_decode_context.decomposition_owners);
        }
    }

    /// Run `operation`: a decode and what it then builds beside the decoded
    /// planes. The decode keeps its decomposition buffers for the next one,
    /// charged as retained scratch, so a later step near the memory limit can
    /// be refused for them alone; a failed decode keeps none. Then they are
    /// released and the operation runs once more without keeping them:
    /// buffers kept for reuse never refuse a request that fits without them.
    pub(crate) fn without_kept_buffers_on_capacity<T>(
        &mut self,
        mut operation: impl FnMut(&mut Self) -> Result<T>,
    ) -> Result<T> {
        match operation(self) {
            Err(error)
                if is_capacity_error(&error)
                    && !matches!(
                        self.tile_decode_context
                            .decomposition_owners
                            .capacity_bytes(),
                        Ok(0)
                    ) =>
            {
                core::mem::take(&mut self.tile_decode_context.decomposition_owners);
                let keep = core::mem::replace(&mut self.keep_decomposition_buffers, false);
                let retried = operation(self);
                self.keep_decomposition_buffers = keep;
                retried
            }
            result => result,
        }
    }

    /// A decode that streams rows can't be rerun once a row has reached the
    /// sink, so before the first row it gives up the retained scratch, and the
    /// retained component planes it never uses. From then on its budget is a
    /// fresh context's, and a capacity failure is one a fresh context hits
    /// too. Returns the structural bytes and baseline without them.
    pub(super) fn release_retained_before_streaming(
        &mut self,
        structural_workspace_bytes: usize,
        baseline: ReusedDecodeBaseline,
    ) -> Result<(usize, ReusedDecodeBaseline)> {
        let retained = baseline
            .channel_capacity
            .checked_add(baseline.scratch_capacity)
            .ok_or(ValidationError::ImageTooLarge)?;
        self.tile_decode_context.release_channel_allocations();
        self.tile_decode_context.release_tile_scratch_allocations();
        let without = |bytes: usize| {
            bytes
                .checked_sub(retained)
                .ok_or(DecodeError::from(ValidationError::ImageTooLarge))
        };
        Ok((
            without(structural_workspace_bytes)?,
            ReusedDecodeBaseline {
                parser_live: without(baseline.parser_live)?,
                channel_capacity: 0,
                scratch_capacity: 0,
            },
        ))
    }

    pub(super) fn discard_reused_channels(&mut self) {
        self.tile_decode_context.release_channel_allocations();
    }

    pub(super) fn reset(
        &mut self,
        main_header: &MainHeader<'_>,
        initial_tile: &TileToDecode<'_>,
        retained_baseline_bytes: usize,
        retained_channel_bytes: usize,
        store_backend: bool,
        last_idwt_level_padding: Option<(u32, u32)>,
    ) -> Result<usize> {
        let retained_decode_baseline = self.tile_decode_context.reset(
            main_header,
            initial_tile,
            retained_baseline_bytes,
            retained_channel_bytes,
            store_backend,
            last_idwt_level_padding,
        )?;
        self.storage.reset_for_next_tile();
        // The baseline charged the kept decomposition buffers as retained
        // scratch; from here the build charges them by capacity instead.
        self.storage
            .adopt(&mut self.tile_decode_context.decomposition_owners);
        self.tile_decode_context
            .debug_counters
            .decode_baseline_bytes = retained_decode_baseline;
        Ok(retained_decode_baseline)
    }
}

impl TileWorkspace {
    /// The decode budget the component planes are charged against.
    pub(super) fn planes_budget(&self) -> usize {
        #[cfg(test)]
        return self.planes_budget.unwrap_or(DEFAULT_MAX_DECODE_BYTES);
        #[cfg(not(test))]
        {
            let _ = self;
            DEFAULT_MAX_DECODE_BYTES
        }
    }

    pub(crate) fn retained_channel_bytes(&self) -> Result<usize> {
        retained_channel_bytes_with_cap(&self.component_planes, DEFAULT_MAX_DECODE_BYTES)
    }

    pub(super) fn release_channel_allocations(&mut self) {
        self.component_planes = Vec::new();
    }

    /// Planes reset without zeroing must have been written in full by
    /// `store`; otherwise samples of a previous image would reach the output.
    pub(super) fn ensure_unzeroed_planes_overwritten(&self) -> Result<()> {
        if self.unzeroed_plane_samples != 0
            && self.stored_plane_samples != self.unzeroed_plane_samples
        {
            return Err(DecodingError::IncompletePlaneStore.into());
        }
        Ok(())
    }

    /// With `last_idwt_level_padding`, each component plane also reserves room
    /// for that many samples, so the region IDWT can write its last level
    /// straight into the plane.
    fn reset(
        &mut self,
        main_header: &MainHeader<'_>,
        initial_tile: &TileToDecode<'_>,
        retained_baseline_bytes: usize,
        retained_channel_bytes: usize,
        store_backend: bool,
        last_idwt_level_padding: Option<(u32, u32)>,
    ) -> Result<usize> {
        self.debug_counters = super::DecodeDebugCounters::default();
        self.last_idwt_level_padding = last_idwt_level_padding;

        let (output_width, output_height) = self.wanted_output.map_or(
            (
                main_header.grid.output_size().width,
                main_header.grid.output_size().height,
            ),
            super::WantedOutput::dimensions,
        );
        // A decode that streams its rows to a sink keeps no planes.
        let sample_count = if self.stream_rows {
            0
        } else {
            checked_decode_sample_count(output_width, output_height)?
        };
        let capacity_samples = match last_idwt_level_padding {
            Some((width, height)) => checked_decode_sample_count(width, height)?,
            None => sample_count,
        };
        let exact_integer_decode = initial_tile
            .components
            .iter()
            .any(super::ComponentParameters::needs_integer_decoding);
        let store_overwrites_planes = store_overwrites_every_plane_sample(
            main_header,
            self.wanted_output.is_none(),
            exact_integer_decode,
            store_backend,
        );
        self.unzeroed_plane_samples = if store_overwrites_planes {
            sample_count
                .checked_mul(initial_tile.components.len())
                .ok_or(ValidationError::ImageTooLarge)?
        } else {
            0
        };
        self.stored_plane_samples = 0;
        // A fused RGB8 or single-component grayscale decode moves the last
        // component's coefficients into its plane, so a fresh plane allocated
        // now would only be freed unused: leave it to that move, or to
        // `prepare_deferred_plane`.
        let defer_last_plane = store_overwrites_planes
            && main_header.grid.tiles_across() == 1
            && main_header.grid.tiles_down() == 1
            && ((self.defer_mct
                && initial_tile.multiple_component_transformation
                && initial_tile.components.len() == 3)
                || (self.defer_native_last_level
                    && !initial_tile.multiple_component_transformation
                    && initial_tile.components.len() == 1));

        let actual_retained = self.retained_channel_bytes()?;
        if actual_retained != retained_channel_bytes {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        let fresh_baseline = retained_baseline_bytes
            .checked_sub(retained_channel_bytes)
            .ok_or_else(allocation_overflow)?;
        let cap = self.planes_budget();
        let mut budget = ContextCapacityBudget::with_cap(retained_baseline_bytes, cap)?;
        let reused = reset_channel_data(
            &mut self.component_planes,
            &initial_tile.components,
            (sample_count, capacity_samples),
            exact_integer_decode,
            (store_overwrites_planes, defer_last_plane),
            &mut budget,
        );
        let (deferred, bytes) = match reused {
            Ok(deferred) => (deferred, budget.bytes()),
            Err(error) if retained_channel_bytes != 0 && is_capacity_error(&error) => {
                self.release_channel_allocations();
                let mut fresh_budget = ContextCapacityBudget::with_cap(fresh_baseline, cap)?;
                let deferred = reset_channel_data(
                    &mut self.component_planes,
                    &initial_tile.components,
                    (sample_count, capacity_samples),
                    exact_integer_decode,
                    (store_overwrites_planes, defer_last_plane),
                    &mut fresh_budget,
                )?;
                (deferred, fresh_budget.bytes())
            }
            Err(error) => return Err(error),
        };
        self.deferred_plane = deferred.then_some(sample_count);
        Ok(bytes)
    }

    /// Allocate the last component's plane, zeroed, when `reset` deferred it
    /// and the decode stores samples into it. Its bytes were charged then.
    pub(super) fn prepare_deferred_plane(&mut self) -> Result<()> {
        let Some(samples) = self.deferred_plane.take() else {
            return Ok(());
        };
        let component = self
            .component_planes
            .last_mut()
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        component.samples_f32 = PaddedSamples::try_zeros_with_capacity(samples, samples)
            .map_err(|_| DecodingError::HostAllocationFailed)?;
        Ok(())
    }
}

/// Whether `store` writes every sample of every image-sized component plane,
/// so a retained plane needs no zeroing before the decode: a full-image CPU
/// decode (no output region, no store backend, no exact-integer sidecar) at
/// full resolution where every component is sampled 1x1. The tiles then
/// partition the image and each tile stores its whole rectangle. Resolution
/// reduction with odd image offsets and mixed subsampling leave edge samples
/// unwritten, so those keep the zero initialization.
fn store_overwrites_every_plane_sample(
    main_header: &MainHeader<'_>,
    full_image: bool,
    exact_integer_decode: bool,
    store_backend: bool,
) -> bool {
    full_image
        && !exact_integer_decode
        && !store_backend
        && main_header.omitted_resolutions == 0
        && main_header
            .grid
            .components
            .iter()
            .all(|size| size.separation_x.get() == 1 && size.separation_y.get() == 1)
}

/// Prepare one plane of `sample_count` samples per component, whose
/// float allocation holds at least `capacity_samples`. Planes are zeroed
/// unless `store_overwrites_planes`. With `defer_last_plane`, a last plane
/// that needs a fresh allocation is only charged; returns whether it was.
fn reset_channel_data(
    components: &mut Vec<DecodedComponentPlane>,
    component_list: &[super::ComponentParameters],
    (sample_count, capacity_samples): (usize, usize),
    exact_integer_decode: bool,
    (store_overwrites_planes, defer_last_plane): (bool, bool),
    budget: &mut ContextCapacityBudget,
) -> Result<bool> {
    let component_count = component_list.len();
    if components.capacity() < component_count {
        let released = retained_channel_bytes_with_cap(components, DEFAULT_MAX_DECODE_BYTES)?;
        *components = Vec::new();
        budget.release_bytes(released)?;
        budget.include_elements::<DecodedComponentPlane>(component_count)?;
        try_reserve_decode_elements(components, component_count)?;
        if let Err(error) = budget.include_capacity_overage::<DecodedComponentPlane>(
            component_count,
            components.capacity(),
        ) {
            *components = Vec::new();
            return Err(error);
        }
    } else if components.len() > component_count {
        for component in &components[component_count..] {
            budget.release_bytes(component_nested_bytes(component)?)?;
        }
        components.truncate(component_count);
    }

    while components.len() < component_count {
        let info = &component_list[components.len()];
        components.push(DecodedComponentPlane {
            samples_f32: PaddedSamples::empty(),
            samples_i64: None,
            sample_format: SampleFormat {
                bits: info.siz.depth.bits,
                signed: info.siz.depth.signed,
            },
        });
    }

    if !exact_integer_decode {
        // Release every now-unneeded exact sidecar before growing any SIMD
        // owner. A high-bit-depth image followed by a larger low-bit-depth
        // image should not discard otherwise reusable component allocations
        // merely because soon-to-be-released i64 capacity occupied the cap.
        for component in components.iter_mut() {
            if let Some(values) = component.samples_i64.take() {
                budget.release_elements::<i64>(values.capacity())?;
            }
        }
    }

    let mut deferred = false;
    let last = component_count.saturating_sub(1);
    for (idx, (component, info)) in components.iter_mut().zip(component_list).enumerate() {
        deferred |= reset_simd_samples(
            component,
            sample_count,
            capacity_samples,
            store_overwrites_planes,
            defer_last_plane && idx == last,
            budget,
        )?;
        if exact_integer_decode {
            reset_integer_samples(component, sample_count, budget)?;
        }
        component.sample_format.bits = info.siz.depth.bits;
        component.sample_format.signed = info.siz.depth.signed;
    }
    Ok(deferred)
}

/// Reset one component plane. A retained plane that `store` will overwrite in
/// full skips zeroing; see [`store_overwrites_every_plane_sample`]. With
/// `defer`, a plane that needs a fresh allocation is charged but left empty;
/// returns whether it was.
fn reset_simd_samples(
    component: &mut DecodedComponentPlane,
    sample_count: usize,
    capacity_samples: usize,
    store_overwrites_planes: bool,
    defer: bool,
    budget: &mut ContextCapacityBudget,
) -> Result<bool> {
    let planned_capacity =
        PaddedSamples::<SIMD_WIDTH>::padded_len(capacity_samples.max(sample_count))
            .ok_or(ValidationError::ImageTooLarge)?;
    if component.samples_f32.capacity() >= planned_capacity {
        let reset = if store_overwrites_planes {
            component.samples_f32.try_reset_for_overwrite(sample_count)
        } else {
            component.samples_f32.try_reset_zeros(sample_count)
        };
        reset.map_err(|_| DecodingError::HostAllocationFailed)?;
        return Ok(false);
    }

    let released_capacity = component.samples_f32.capacity();
    component.samples_f32 = PaddedSamples::empty();
    budget.release_elements::<f32>(released_capacity)?;
    budget.include_elements::<f32>(planned_capacity)?;
    if defer {
        return Ok(true);
    }
    let prepared = PaddedSamples::try_zeros_with_capacity(sample_count, capacity_samples)
        .map_err(|_| DecodingError::HostAllocationFailed)?;
    budget.include_capacity_overage::<f32>(planned_capacity, prepared.capacity())?;
    component.samples_f32 = prepared;
    Ok(false)
}

fn reset_integer_samples(
    component: &mut DecodedComponentPlane,
    sample_count: usize,
    budget: &mut ContextCapacityBudget,
) -> Result<()> {
    if let Some(values) = component.samples_i64.as_mut() {
        if values.capacity() >= sample_count {
            try_resize_decode_elements(values, sample_count, 0_i64)?;
            values.fill(0);
            return Ok(());
        }
    }

    if let Some(values) = component.samples_i64.take() {
        budget.release_elements::<i64>(values.capacity())?;
    }
    budget.include_elements::<i64>(sample_count)?;
    let mut values = Vec::new();
    try_resize_decode_elements(&mut values, sample_count, 0_i64)?;
    budget.include_capacity_overage::<i64>(sample_count, values.capacity())?;
    component.samples_i64 = Some(values);
    Ok(())
}

fn retained_channel_bytes_with_cap(
    components: &Vec<DecodedComponentPlane>,
    cap: usize,
) -> Result<usize> {
    let mut budget = ContextCapacityBudget::with_cap(0, cap)?;
    budget.include_elements::<DecodedComponentPlane>(components.capacity())?;
    for component in components {
        budget.include_bytes(component_nested_bytes(component)?)?;
    }
    Ok(budget.bytes())
}

fn component_nested_bytes(component: &DecodedComponentPlane) -> Result<usize> {
    let float_bytes = component
        .samples_f32
        .capacity()
        .checked_mul(size_of::<f32>())
        .ok_or_else(allocation_overflow)?;
    let integer_bytes = component.samples_i64.as_ref().map_or(Ok(0), |values| {
        values
            .capacity()
            .checked_mul(size_of::<i64>())
            .ok_or_else(allocation_overflow)
    })?;
    float_bytes
        .checked_add(integer_bytes)
        .ok_or_else(allocation_overflow)
}

fn checked_combined_context_bytes(left: usize, right: usize, cap: usize) -> Result<usize> {
    let requested = left.checked_add(right).ok_or_else(allocation_overflow)?;
    if requested > cap {
        return Err(DecodeError::AllocationTooLarge {
            what: CONTEXT_ALLOCATION_WHAT,
            requested,
            cap,
        });
    }
    Ok(requested)
}

pub(crate) fn is_capacity_error(error: &DecodeError) -> bool {
    matches!(
        error,
        DecodeError::AllocationTooLarge { .. }
            | DecodeError::Validation(ValidationError::ImageTooLarge)
    )
}

fn allocation_overflow() -> DecodeError {
    DecodeError::AllocationTooLarge {
        what: CONTEXT_ALLOCATION_WHAT,
        requested: usize::MAX,
        cap: DEFAULT_MAX_DECODE_BYTES,
    }
}

struct ContextCapacityBudget {
    bytes: usize,
    cap: usize,
}

impl ContextCapacityBudget {
    const fn with_cap(bytes: usize, cap: usize) -> Result<Self> {
        if bytes > cap {
            return Err(DecodeError::AllocationTooLarge {
                what: CONTEXT_ALLOCATION_WHAT,
                requested: bytes,
                cap,
            });
        }
        Ok(Self { bytes, cap })
    }

    fn include_elements<T>(&mut self, count: usize) -> Result<()> {
        let bytes = count
            .checked_mul(size_of::<T>())
            .ok_or_else(allocation_overflow)?;
        self.include_bytes(bytes)
    }

    fn include_capacity_overage<T>(
        &mut self,
        planned_count: usize,
        actual_capacity: usize,
    ) -> Result<()> {
        if actual_capacity > planned_count {
            self.include_elements::<T>(actual_capacity - planned_count)?;
        }
        Ok(())
    }

    fn include_bytes(&mut self, additional: usize) -> Result<()> {
        let requested = self
            .bytes
            .checked_add(additional)
            .ok_or_else(allocation_overflow)?;
        if requested > self.cap {
            return Err(DecodeError::AllocationTooLarge {
                what: CONTEXT_ALLOCATION_WHAT,
                requested,
                cap: self.cap,
            });
        }
        self.bytes = requested;
        Ok(())
    }

    fn release_elements<T>(&mut self, count: usize) -> Result<()> {
        let bytes = count
            .checked_mul(size_of::<T>())
            .ok_or_else(allocation_overflow)?;
        self.release_bytes(bytes)
    }

    fn release_bytes(&mut self, released: usize) -> Result<()> {
        self.bytes = self
            .bytes
            .checked_sub(released)
            .ok_or_else(allocation_overflow)?;
        Ok(())
    }

    const fn bytes(&self) -> usize {
        self.bytes
    }
}

#[cfg(test)]
mod ownership_tests;

#[cfg(test)]
mod tests {
    use super::{
        checked_combined_context_bytes, reset_integer_samples, reset_simd_samples,
        ContextCapacityBudget, TileWorkspace,
    };
    use crate::error::{DecodeError, DecodingError};
    use crate::j2c::DecodedComponentPlane;
    use crate::math::{PaddedSamples, SIMD_WIDTH};
    use crate::measures::SampleFormat;
    use alloc::{vec, vec::Vec};
    use core::mem::size_of;

    #[test]
    fn planes_left_unzeroed_must_be_stored_in_full() {
        let mut context = TileWorkspace::default();
        context
            .ensure_unzeroed_planes_overwritten()
            .expect("zeroed planes need no full store");

        context.unzeroed_plane_samples = 3 * 64;
        context.stored_plane_samples = 3 * 64 - 1;
        let error = context
            .ensure_unzeroed_planes_overwritten()
            .expect_err("a partly stored plane must fail");
        assert!(matches!(
            error,
            DecodeError::Decoding(DecodingError::IncompletePlaneStore)
        ));
        assert!(error.to_string().contains("not fully written"), "{error}");

        context.stored_plane_samples = 3 * 64;
        context
            .ensure_unzeroed_planes_overwritten()
            .expect("fully stored planes");
    }

    #[test]
    fn retained_context_baseline_accepts_exact_cap_and_rejects_one_over() {
        assert_eq!(
            checked_combined_context_bytes(5, 3, 8).expect("exact context boundary"),
            8
        );
        assert!(matches!(
            checked_combined_context_bytes(5, 4, 8),
            Err(DecodeError::AllocationTooLarge {
                requested: 9,
                cap: 8,
                ..
            })
        ));
    }

    #[test]
    fn retained_scratch_exact_cap_and_scratch_free_retry_are_deterministic() {
        let mut context = super::DecoderContext::default();
        context
            .tile_decode_context
            .wavelet_scratch
            .try_reserve_exact(8)
            .expect("reserve deterministic retained scratch");
        let scratch_bytes = context
            .tile_decode_context
            .retained_scratch_bytes()
            .expect("scratch capacity bytes");
        assert!(scratch_bytes > 0);

        let exact = context
            .prepare_reused_decode_baseline_with_cap(0, scratch_bytes)
            .expect("retained scratch fits exact cap");
        assert_eq!(exact.parser_live, scratch_bytes);
        assert_eq!(exact.scratch_capacity, scratch_bytes);
        let first_result = context.prepare_reused_decode_baseline_with_cap(0, scratch_bytes - 1);
        assert!(matches!(
            first_result,
            Err(DecodeError::AllocationTooLarge { .. })
        ));

        let retried = context
            .retry_without_retained_scratch_on_capacity(scratch_bytes, first_result, |context| {
                context.prepare_reused_decode_baseline_with_cap(0, 0)
            })
            .expect("scratch-free retry fits");
        assert_eq!(retried.parser_live, 0);
        assert_eq!(retried.scratch_capacity, 0);
        assert_eq!(
            context.tile_decode_context.idwt_capacity_bytes().unwrap(),
            0
        );
        assert_eq!(context.workspace_stats().scratch_capacity_retries(), 1);
    }

    #[test]
    fn kept_decomposition_buffers_are_retained_scratch_and_go_with_the_retry() {
        let mut context = super::DecoderContext::default();
        context
            .tile_decode_context
            .decomposition_owners
            .keep_coefficients_for_test(8);
        let scratch_bytes = context
            .tile_decode_context
            .retained_scratch_bytes()
            .expect("scratch capacity bytes");
        assert!(scratch_bytes >= 8 * core::mem::size_of::<f32>());
        assert_eq!(
            context.tile_decode_context.retained_tier1_bytes().unwrap(),
            scratch_bytes
        );

        let exact = context
            .prepare_reused_decode_baseline_with_cap(0, scratch_bytes)
            .expect("kept buffers fit the exact cap");
        assert_eq!(exact.parser_live, scratch_bytes);
        assert_eq!(exact.scratch_capacity, scratch_bytes);
        let first_result = context.prepare_reused_decode_baseline_with_cap(0, scratch_bytes - 1);
        assert!(matches!(
            first_result,
            Err(DecodeError::AllocationTooLarge { .. })
        ));
        let retried = context
            .retry_without_retained_scratch_on_capacity(scratch_bytes, first_result, |context| {
                context.prepare_reused_decode_baseline_with_cap(0, 0)
            })
            .expect("a fresh context fits");
        assert_eq!(retried.scratch_capacity, 0);
        assert_eq!(
            context
                .tile_decode_context
                .retained_scratch_bytes()
                .unwrap(),
            0,
            "the retry released the kept buffers"
        );
    }

    #[test]
    fn capacity_failure_after_streamed_rows_is_not_retried() {
        let mut context = super::DecoderContext::default();
        context
            .tile_decode_context
            .wavelet_scratch
            .try_reserve_exact(8)
            .expect("reserve deterministic retained scratch");
        let scratch_bytes = context
            .tile_decode_context
            .retained_scratch_bytes()
            .expect("scratch capacity bytes");
        context.tile_decode_context.streamed_samples = 1;
        let first_result = context.prepare_reused_decode_baseline_with_cap(0, scratch_bytes - 1);
        let result =
            context.retry_without_retained_scratch_on_capacity(scratch_bytes, first_result, |_| {
                panic!("a decode that reached the sink must not rerun")
            });
        assert!(matches!(
            result,
            Err(DecodeError::AllocationTooLarge { .. })
        ));
        assert_eq!(context.workspace_stats().scratch_capacity_retries(), 0);
    }

    #[test]
    fn context_budget_release_replaces_old_owner_without_double_counting() {
        let mut budget = ContextCapacityBudget::with_cap(8, 8).expect("full old owner");
        budget.release_bytes(5).expect("release old capacity");
        budget.include_bytes(5).expect("replacement fits exact cap");
        assert_eq!(budget.bytes(), 8);
        assert!(matches!(
            budget.include_bytes(1),
            Err(DecodeError::AllocationTooLarge {
                requested: 9,
                cap: 8,
                ..
            })
        ));
    }

    #[test]
    fn reused_sample_owners_keep_addresses_and_clear_stale_values() {
        let mut integers = Vec::with_capacity(24);
        integers.resize(17, 19_i64);
        let mut component = DecodedComponentPlane {
            samples_f32: PaddedSamples::<SIMD_WIDTH>::new(vec![7.0; 17]),
            samples_i64: Some(integers),
            sample_format: SampleFormat {
                bits: 29,
                signed: false,
            },
        };
        let sample_ptr = component.samples_f32.as_ptr();
        let sample_capacity = component.samples_f32.capacity();
        let (integer_ptr, integer_capacity) = component
            .samples_i64
            .as_ref()
            .map(|values| (values.as_ptr(), values.capacity()))
            .expect("integer owner");
        let owner_bytes = sample_capacity * size_of::<f32>() + integer_capacity * size_of::<i64>();
        let mut budget = ContextCapacityBudget::with_cap(owner_bytes, owner_bytes)
            .expect("existing owners fit exact test cap");

        reset_simd_samples(&mut component, 3, 3, false, false, &mut budget)
            .expect("reuse SIMD owner");
        reset_integer_samples(&mut component, 3, &mut budget).expect("reuse integer owner");

        assert_eq!(component.samples_f32.as_ptr(), sample_ptr);
        assert_eq!(component.samples_f32.capacity(), sample_capacity);
        assert_eq!(component.samples_f32.without_padding(), [0.0; 3]);
        let integers = component.samples_i64.as_ref().expect("integer owner");
        assert_eq!(integers.as_ptr(), integer_ptr);
        assert_eq!(integers.capacity(), integer_capacity);
        assert_eq!(integers, &[0_i64; 3]);
        assert_eq!(budget.bytes(), owner_bytes);

        component.samples_f32.fill(23.0);
        component
            .samples_i64
            .as_mut()
            .expect("integer owner")
            .fill(29);
        reset_simd_samples(&mut component, 17, 17, false, false, &mut budget)
            .expect("regrow SIMD owner");
        reset_integer_samples(&mut component, 17, &mut budget).expect("regrow integer owner");

        assert_eq!(component.samples_f32.as_ptr(), sample_ptr);
        assert!(component.samples_f32.iter().all(|sample| *sample == 0.0));
        let integers = component.samples_i64.as_ref().expect("integer owner");
        assert_eq!(integers.as_ptr(), integer_ptr);
        assert_eq!(integers, &[0_i64; 17]);
        assert_eq!(budget.bytes(), owner_bytes);
    }
}
