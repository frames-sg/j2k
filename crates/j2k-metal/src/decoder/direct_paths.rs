// SPDX-License-Identifier: MIT OR Apache-2.0

#[cfg(target_os = "macos")]
use objc2_metal::MTLDevice as _;

#[cfg(target_os = "macos")]
use std::sync::Arc;

#[cfg(target_os = "macos")]
use crate::metal_types::Device;
#[cfg(target_os = "macos")]
use j2k_core::{BackendRequest, PixelFormat, DEFAULT_MAX_HOST_ALLOCATION_BYTES};
#[cfg(target_os = "macos")]
use j2k_native::{DecodeSettings as NativeDecodeSettings, Image as NativeImage};

#[cfg(target_os = "macos")]
use super::plan_source::{plan_result, PlanSource};
use super::J2kDecoder;
#[cfg(target_os = "macos")]
use crate::direct;
#[cfg(target_os = "macos")]
use crate::error::{adapter_backend_error, native_decode_error};
#[cfg(target_os = "macos")]
use crate::session::direct_plan_cache::{
    cached_session_direct_color_plan, cached_session_direct_gray_plan, direct_gray_plan_cache_key,
    direct_plan_cache_key, store_session_direct_color_plan, store_session_direct_gray_plan,
};
#[cfg(target_os = "macos")]
use crate::{Error, MetalBackendSession, MetalDirectFallbackReason, Surface};

macro_rules! define_ensure_prepared_direct_plan {
    (
        with_session: $with_session:ident,
        plain: $plain:ident,
        prepare_fresh: $prepare_fresh:ident,
        prepared_field: $prepared_field:ident,
        prepared_device_field: $prepared_device_field:ident,
        prepared_ty: $prepared_ty:path,
        cache_key: $cache_key:ident,
        cached: $cached:ident,
        store: $store:ident,
        build_prepared: $build_prepared:path
    ) => {
        #[cfg(target_os = "macos")]
        pub(super) fn $with_session(
            &mut self,
            fmt: PixelFormat,
            session: &MetalBackendSession,
        ) -> Result<Option<Arc<$prepared_ty>>, Error> {
            let device_registry_id = session.device().registryID();
            if self.$prepared_field.is_some()
                && self.$prepared_device_field != Some(device_registry_id)
            {
                self.$prepared_field = None;
                self.$prepared_device_field = None;
            }
            if self.$prepared_field.is_none() {
                let cache_key = $cache_key(self.bytes, fmt);
                if let Some(prepared) = $cached(session, cache_key)? {
                    self.$prepared_field = Some(prepared);
                    self.$prepared_device_field = Some(device_registry_id);
                }
            }
            self.$prepare_fresh(Some((session, fmt)), device_registry_id)
        }

        #[cfg(target_os = "macos")]
        pub(super) fn $plain(&mut self) -> Result<Option<Arc<$prepared_ty>>, Error> {
            let device_registry_id = crate::engine::current_runtime_device_registry_id()?;
            if self.$prepared_field.is_some()
                && self.$prepared_device_field != Some(device_registry_id)
            {
                self.$prepared_field = None;
                self.$prepared_device_field = None;
            }
            self.$prepare_fresh(None, device_registry_id)
        }

        #[cfg(target_os = "macos")]
        fn $prepare_fresh(
            &mut self,
            session_cache: Option<(&MetalBackendSession, PixelFormat)>,
            device_registry_id: u64,
        ) -> Result<Option<Arc<$prepared_ty>>, Error> {
            if self.$prepared_field.is_none() {
                let bytes = self.bytes;
                let single_tile = !self.is_multi_tile();
                let mut source = PlanSource::full(
                    &mut self.inner,
                    bytes,
                    &mut self.strict_fallback,
                    &mut self.native_context,
                )?;
                let prepared = if let Some((session, _)) = &session_cache {
                    crate::engine::with_runtime_for_session(session, |_| {
                        $build_prepared(&mut source, bytes, single_tile)
                    })?
                } else {
                    $build_prepared(&mut source, bytes, single_tile)?
                };
                let Some(prepared) = prepared.map(Arc::new) else {
                    return Ok(None);
                };
                if let Some((session, fmt)) = session_cache {
                    let cache_key = $cache_key(self.bytes, fmt);
                    $store(session, cache_key, prepared.clone())?;
                }
                self.$prepared_field = Some(prepared);
                self.$prepared_device_field = Some(device_registry_id);
            }
            Ok(self.$prepared_field.clone())
        }
    };
}

/// A strict image for native hooks and requests that cannot borrow the CPU image.
#[cfg(target_os = "macos")]
pub(super) fn strict_image<'s, 'a>(
    bytes: &'a [u8],
    fallback: &'s mut Option<(j2k_core::Downscale, NativeImage<'a>)>,
) -> Result<&'s NativeImage<'a>, Error> {
    strict_image_at_scale(bytes, fallback, j2k_core::Downscale::None).map(|image| &*image)
}

/// Keep at most one separately parsed image. A different reduction must
/// release the old owner before opening a new one.
#[cfg(target_os = "macos")]
pub(super) fn strict_image_at_scale<'s, 'a>(
    bytes: &'a [u8],
    fallback: &'s mut Option<(j2k_core::Downscale, NativeImage<'a>)>,
    scale: j2k_core::Downscale,
) -> Result<&'s mut NativeImage<'a>, Error> {
    if fallback.as_ref().is_none_or(|(level, _)| *level != scale) {
        *fallback = None;
        let levels = u8::try_from(scale.denominator().trailing_zeros()).unwrap_or(u8::MAX);
        let image =
            NativeImage::new_with_reduction(bytes, &NativeDecodeSettings::default(), levels)
                .map_err(native_decode_error)?;
        *fallback = Some((scale, image));
    }
    fallback.as_mut().map(|(_, image)| image).ok_or_else(|| {
        Error::Decode(adapter_backend_error(
            "native image cache missing".to_string(),
        ))
    })
}

impl J2kDecoder<'_> {
    define_ensure_prepared_direct_plan! {
        with_session: ensure_prepared_direct_gray_plan_with_session,
        plain: ensure_prepared_direct_gray_plan,
        prepare_fresh: prepare_fresh_direct_gray_plan,
        prepared_field: native_prepared_direct_gray_plan,
        prepared_device_field: native_prepared_direct_gray_device_registry_id,
        prepared_ty: crate::engine::PreparedDirectGrayscalePlan,
        cache_key: direct_gray_plan_cache_key,
        cached: cached_session_direct_gray_plan,
        store: store_session_direct_gray_plan,
        build_prepared: build_prepared_direct_gray_plan
    }

    define_ensure_prepared_direct_plan! {
        with_session: ensure_prepared_direct_color_plan_with_session,
        plain: ensure_prepared_direct_color_plan,
        prepare_fresh: prepare_fresh_direct_color_plan,
        prepared_field: native_prepared_direct_color_plan,
        prepared_device_field: native_prepared_direct_color_device_registry_id,
        prepared_ty: crate::engine::PreparedDirectColorPlan,
        cache_key: direct_plan_cache_key,
        cached: cached_session_direct_color_plan,
        store: store_session_direct_color_plan,
        build_prepared: build_prepared_direct_color_plan
    }

    #[cfg(target_os = "macos")]
    pub(super) fn decode_direct_to_surface(
        &mut self,
        fmt: PixelFormat,
    ) -> Result<Option<Surface>, Error> {
        if self.is_multi_tile() {
            return self
                .decode_tiled_direct_to_surface(super::tiled::TiledRequest::full(fmt), None);
        }
        if matches!(fmt, PixelFormat::Gray8 | PixelFormat::Gray16) {
            let Some(plan) = self.ensure_prepared_direct_gray_plan()? else {
                return Ok(None);
            };
            return Ok(Some(crate::engine::execute_prepared_direct_grayscale_plan(
                &plan, fmt,
            )?));
        }

        if matches!(
            fmt,
            PixelFormat::Rgb8 | PixelFormat::Rgba8 | PixelFormat::Rgb16
        ) {
            let Some(plan) = self.ensure_prepared_direct_color_plan()? else {
                return Ok(None);
            };
            return match crate::engine::execute_prepared_direct_color_plan(plan, fmt) {
                Ok(surface) => Ok(Some(surface)),
                Err(error) if is_direct_runtime_fallback_error(&error) => Ok(None),
                Err(error) => Err(error),
            };
        }

        Ok(None)
    }

    #[cfg(target_os = "macos")]
    pub(super) fn decode_direct_to_surface_with_session(
        &mut self,
        fmt: PixelFormat,
        session: &MetalBackendSession,
    ) -> Result<Option<Surface>, Error> {
        if self.is_multi_tile() {
            return self.decode_tiled_direct_to_surface(
                super::tiled::TiledRequest::full(fmt),
                Some(session),
            );
        }
        if matches!(fmt, PixelFormat::Gray8 | PixelFormat::Gray16) {
            let Some(plan) = self.ensure_prepared_direct_gray_plan_with_session(fmt, session)?
            else {
                return Ok(None);
            };
            return Ok(Some(
                crate::engine::execute_prepared_direct_grayscale_plan_with_device(
                    &plan,
                    fmt,
                    session.device_handle(),
                )?,
            ));
        }

        if matches!(
            fmt,
            PixelFormat::Rgb8 | PixelFormat::Rgba8 | PixelFormat::Rgb16
        ) {
            let Some(plan) = self.ensure_prepared_direct_color_plan_with_session(fmt, session)?
            else {
                return Ok(None);
            };
            return match crate::engine::execute_prepared_direct_color_plan_with_device(
                plan,
                fmt,
                session.device_handle(),
            ) {
                Ok(surface) => Ok(Some(surface)),
                Err(error) if is_direct_runtime_fallback_error(&error) => Ok(None),
                Err(error) => Err(error),
            };
        }

        Ok(None)
    }

    #[cfg(target_os = "macos")]
    fn try_sampled_color(&mut self, fmt: PixelFormat) -> Result<Option<Surface>, Error> {
        let plans = std::iter::once_with(|| {
            let plan = if let Some(mut source) =
                self.inner.cached_device_source(j2k_core::Downscale::None)
            {
                plan_result(source.sampled_color())?
            } else {
                let image = strict_image(self.bytes, &mut self.strict_fallback)?;
                image.build_component_grid_color_plan_with_context(&mut self.native_context)
            };
            crate::engine::prepare_sampled_plan(plan)
        });
        match crate::engine::decode_component_grid_color_batch(plans, fmt, None) {
            Ok(mut surfaces) => surfaces
                .pop()
                .ok_or_else(adapter_missing_sampled_surface)
                .map(Some),
            Err(Error::MetalDirectFallback {
                reason: MetalDirectFallbackReason::UnsupportedPlan,
                ..
            }) => Ok(None),
            Err(error) => Err(error),
        }
    }

    #[cfg(target_os = "macos")]
    pub(super) fn decode_full_to_metal_surface(
        &mut self,
        fmt: PixelFormat,
    ) -> Result<Surface, Error> {
        if let Some(surface) = self.try_sampled_color(fmt)? {
            return Ok(surface);
        }
        let image = strict_image(self.bytes, &mut self.strict_fallback)?;
        let native_context = &mut self.native_context;
        crate::engine::decode_image_to_surface(image, native_context, fmt)
    }

    #[cfg(target_os = "macos")]
    pub(super) fn decode_full_to_metal_surface_with_device(
        &mut self,
        fmt: PixelFormat,
        device: &Device,
    ) -> Result<Surface, Error> {
        if let Some(surface) = self.try_sampled_color(fmt)? {
            return Ok(surface);
        }
        let image = strict_image(self.bytes, &mut self.strict_fallback)?;
        let native_context = &mut self.native_context;
        crate::engine::decode_image_to_surface_with_device(image, native_context, fmt, device)
    }

    #[cfg(target_os = "macos")]
    fn decode_repeated_cpu_to_surfaces(
        &mut self,
        fmt: PixelFormat,
        count: usize,
    ) -> Result<Vec<Surface>, Error> {
        let mut budget = crate::batch_allocation::BatchMetadataBudget::new(
            "J2K Metal repeated CPU surface collection",
        );
        let mut surfaces = budget.try_vec(count, "J2K Metal repeated CPU surfaces")?;
        for _ in 0..count {
            surfaces.push(self.decode_to_cpu_surface(fmt)?);
        }
        Ok(surfaces)
    }

    #[cfg(target_os = "macos")]
    #[doc(hidden)]
    pub fn decode_repeated_grayscale_direct_to_device(
        &mut self,
        fmt: PixelFormat,
        count: usize,
    ) -> Result<Vec<Surface>, Error> {
        self.decode_repeated_grayscale_direct_to_device_routed(fmt, count, None)
    }

    #[cfg(target_os = "macos")]
    #[doc(hidden)]
    pub fn decode_repeated_grayscale_direct_to_device_with_session(
        &mut self,
        fmt: PixelFormat,
        count: usize,
        session: &MetalBackendSession,
    ) -> Result<Vec<Surface>, Error> {
        self.decode_repeated_grayscale_direct_to_device_routed(fmt, count, Some(session))
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn decode_repeated_grayscale_direct_to_device_routed(
        &mut self,
        fmt: PixelFormat,
        count: usize,
        session: Option<&MetalBackendSession>,
    ) -> Result<Vec<Surface>, Error> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let plan = match session {
            Some(session) => self.ensure_prepared_direct_gray_plan_with_session(fmt, session)?,
            None => self.ensure_prepared_direct_gray_plan()?,
        };
        let Some(plan) = plan else {
            // A multi-tile image takes no plan here; one whose transforms
            // aren't proven exact takes no Metal route at all.
            if self.transforms_not_proven_exact() {
                return Err(crate::routing::reversible_transforms_rejection());
            }
            return Err(Error::MetalDirectFallback {
                message: format!(
                    "explicit J2K MetalDirect repeated batch does not support {fmt:?}"
                ),
                reason: MetalDirectFallbackReason::UnsupportedPlan,
            });
        };
        match session {
            Some(session) => crate::engine::with_runtime_for_session(session, |_| {
                crate::engine::execute_repeated_prepared_direct_grayscale_plan(&plan, fmt, count)
            }),
            None => {
                crate::engine::execute_repeated_prepared_direct_grayscale_plan(&plan, fmt, count)
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[doc(hidden)]
    pub fn decode_repeated_color_direct_to_device(
        &mut self,
        fmt: PixelFormat,
        count: usize,
    ) -> Result<Vec<Surface>, Error> {
        self.decode_repeated_color_direct_to_device_routed(fmt, count, None)
    }

    #[cfg(target_os = "macos")]
    #[doc(hidden)]
    pub fn decode_repeated_color_direct_to_device_with_session(
        &mut self,
        fmt: PixelFormat,
        count: usize,
        session: &MetalBackendSession,
    ) -> Result<Vec<Surface>, Error> {
        self.decode_repeated_color_direct_to_device_routed(fmt, count, Some(session))
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn decode_repeated_color_direct_to_device_routed(
        &mut self,
        fmt: PixelFormat,
        count: usize,
        session: Option<&MetalBackendSession>,
    ) -> Result<Vec<Surface>, Error> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let surface = match session {
            Some(session) => self.decode_request_to_device_with_session(
                crate::MetalDecodeRequest::full(fmt, BackendRequest::Metal),
                session,
            )?,
            None => self.decode_op_to_surface_impl(super::MetalDecodeRequest::full(
                fmt,
                BackendRequest::Metal,
            ))?,
        };
        let mut budget = crate::batch_allocation::BatchMetadataBudget::new(
            "J2K Metal repeated color surface collection",
        );
        Ok(budget.try_filled(count, surface, "J2K Metal repeated color surfaces")?)
    }

    #[cfg(target_os = "macos")]
    #[doc(hidden)]
    pub fn decode_repeated_grayscale_auto_to_device(
        &mut self,
        fmt: PixelFormat,
        count: usize,
    ) -> Result<Vec<Surface>, Error> {
        self.decode_repeated_grayscale_auto_to_device_routed(fmt, count, None)
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn decode_repeated_grayscale_auto_to_device_routed(
        &mut self,
        fmt: PixelFormat,
        count: usize,
        session: Option<&MetalBackendSession>,
    ) -> Result<Vec<Surface>, Error> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let dims = self.inner.info().dimensions;
        let Some((transfer_syntax, payload_kind)) = self.routing_info else {
            return self.decode_repeated_cpu_to_surfaces(fmt, count);
        };
        if !crate::routing::auto_repeated_decode_uses_metal(
            dims,
            fmt,
            count,
            transfer_syntax,
            payload_kind,
        ) {
            return self.decode_repeated_cpu_to_surfaces(fmt, count);
        }
        match self.decode_repeated_grayscale_direct_to_device_routed(fmt, count, session) {
            Err(Error::MetalDirectFallback {
                reason: MetalDirectFallbackReason::UnsupportedPlan,
                ..
            }) => self.decode_repeated_cpu_to_surfaces(fmt, count),
            Err(error) if crate::routing::needs_integer_decode(&error) => {
                self.decode_repeated_cpu_to_surfaces(fmt, count)
            }
            result => result,
        }
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn decode_repeated_color_auto_to_device_routed(
        &mut self,
        fmt: PixelFormat,
        count: usize,
        session: Option<&MetalBackendSession>,
    ) -> Result<Vec<Surface>, Error> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let Some((transfer_syntax, payload_kind)) = self.routing_info else {
            return self.decode_repeated_cpu_to_surfaces(fmt, count);
        };
        if !crate::routing::auto_repeated_decode_uses_metal(
            self.inner.info().dimensions,
            fmt,
            count,
            transfer_syntax,
            payload_kind,
        ) {
            return self.decode_repeated_cpu_to_surfaces(fmt, count);
        }
        match self.decode_repeated_color_direct_to_device_routed(fmt, count, session) {
            Err(Error::MetalDirectFallback {
                reason: MetalDirectFallbackReason::UnsupportedPlan,
                ..
            }) => self.decode_repeated_cpu_to_surfaces(fmt, count),
            Err(error) if crate::routing::needs_integer_decode(&error) => {
                self.decode_repeated_cpu_to_surfaces(fmt, count)
            }
            result => result,
        }
    }
}

#[cfg(target_os = "macos")]
pub(crate) fn is_direct_runtime_fallback_error(error: &Error) -> bool {
    matches!(
        error,
        Error::MetalDirectFallback {
            reason: MetalDirectFallbackReason::UnsupportedPlan,
            ..
        }
    )
}

/// One input's prepared plan, or `None` when it cannot take the direct route.
#[cfg(target_os = "macos")]
pub(super) type PreparedPlanOutcome<P> = Result<Option<Arc<P>>, Error>;

/// The prepared plans of a batch's inputs.
#[cfg(target_os = "macos")]
pub(super) enum BatchPlans<P> {
    /// Every input's plan, in input order.
    Ready(Vec<Arc<P>>),
    /// An input cannot take the direct route.
    Unsupported,
}

/// Most inputs whose plans are prepared at once.
#[cfg(target_os = "macos")]
const MAX_PARALLEL_PLANS: usize = 16;

/// Most input bytes planned at once, which bounds the planning memory in use
/// at one time. An input larger than this is planned on its own.
#[cfg(target_os = "macos")]
const MAX_PARALLEL_PLAN_INPUT_BYTES: usize = 64 * 1024 * 1024;

/// Most earlier inputs of one length and edge fingerprint that an input is
/// compared with in full when looking for an identical one.
#[cfg(target_os = "macos")]
const MAX_IDENTITY_COMPARISONS: usize = 4;

/// Looks up or builds the prepared plan of every input, stopping where a
/// serial loop over the inputs would: at the first input, in input order,
/// that fails or has no plan.
///
/// Identical inputs are planned once. The others are planned on the Rayon
/// pool in input order, at most [`MAX_PARALLEL_PLANS`] inputs and
/// [`MAX_PARALLEL_PLAN_INPUT_BYTES`] at a time; once an input fails, no
/// later input starts, so later inputs are planned (and cached) only if they
/// had already started.
///
/// With a session, plans come from and go to its cache. Without one, the
/// workers run on the calling thread's runtime instead of initializing
/// default sessions of their own, and when the calling thread has no
/// runtime the inputs are prepared serially on it so that the error is the
/// one the serial loop reports.
#[cfg(target_os = "macos")]
pub(super) fn prepare_batch_plans<P: Send + Sync>(
    inputs: &[Arc<[u8]>],
    session: Option<&MetalBackendSession>,
    what: &'static str,
    prepare: impl Fn(&mut J2kDecoder<'_>, Option<&MetalBackendSession>) -> PreparedPlanOutcome<P> + Sync,
) -> Result<BatchPlans<P>, Error> {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use rayon::prelude::*;

    let prepare_input = |input: &[u8], session| -> PreparedPlanOutcome<P> {
        let mut decoder = J2kDecoder::new(input)?;
        prepare(&mut decoder, session)
    };
    let mut budget = crate::batch_allocation::BatchMetadataBudget::new(what);
    let mut plans = budget.try_vec::<Arc<P>>(inputs.len(), what)?;
    let caller_runtime = if session.is_some() {
        None
    } else if let Ok(runtime) = crate::engine::current_runtime() {
        Some(runtime)
    } else {
        for input in inputs {
            let Some(plan) = prepare_input(input, None)? else {
                return Ok(BatchPlans::Unsupported);
            };
            plans.push(plan);
        }
        return Ok(BatchPlans::Ready(plans));
    };
    let prepare_index = |index: usize| match &caller_runtime {
        Some(runtime) => {
            crate::engine::with_runtime_arc(runtime, |_| prepare_input(&inputs[index], None))
        }
        None => prepare_input(&inputs[index], session),
    };

    let first_identical = first_identical_inputs(inputs, &mut budget, what)?;
    let mut distinct = budget.try_vec::<usize>(inputs.len(), what)?;
    distinct.extend(
        first_identical
            .iter()
            .enumerate()
            .filter(|(index, first)| index == *first)
            .map(|(index, _)| index),
    );
    let mut distinct_plans = budget.try_filled::<Option<Arc<P>>>(inputs.len(), None, what)?;
    let chunk_len = rayon::current_num_threads().clamp(1, MAX_PARALLEL_PLANS);
    let mut outcomes = budget.try_vec::<Option<PreparedPlanOutcome<P>>>(chunk_len, what)?;
    let mut start = 0;
    while start < distinct.len() {
        let len = parallel_plan_chunk_len(
            distinct[start..].iter().map(|&index| inputs[index].len()),
            chunk_len,
            MAX_PARALLEL_PLAN_INPUT_BYTES,
        );
        let chunk = &distinct[start..start + len];
        start += len;
        if let [index] = chunk {
            outcomes.clear();
            outcomes.push(Some(prepare_index(*index)));
        } else {
            let first_stop = AtomicUsize::new(usize::MAX);
            chunk
                .par_iter()
                .map(|&index| {
                    if index > first_stop.load(Ordering::Relaxed) {
                        return None;
                    }
                    let outcome = prepare_index(index);
                    if !matches!(outcome, Ok(Some(_))) {
                        first_stop.fetch_min(index, Ordering::Relaxed);
                    }
                    Some(outcome)
                })
                // `outcomes` holds `chunk_len` slots, so this reuses them.
                .collect_into_vec(&mut outcomes);
        }
        for (&index, outcome) in chunk.iter().zip(outcomes.iter_mut().map(Option::take)) {
            // An input is skipped only after an earlier one stopped the
            // loop, which returns before reaching it.
            let outcome = outcome.ok_or(Error::MetalStateInvariant {
                state: "J2K Metal batch planning",
                reason: "an input was skipped before any earlier input failed",
            })?;
            let Some(plan) = outcome? else {
                return Ok(BatchPlans::Unsupported);
            };
            distinct_plans[index] = Some(plan);
        }
    }
    for &first in &first_identical {
        let plan = distinct_plans[first]
            .clone()
            .ok_or(Error::MetalStateInvariant {
                state: "J2K Metal batch planning",
                reason: "an input's identical first input has no plan",
            })?;
        plans.push(plan);
    }
    Ok(BatchPlans::Ready(plans))
}

/// How many of the next inputs, given their lengths, to plan at once: at
/// most `max_inputs` and `max_bytes` in total, and always at least one.
#[cfg(target_os = "macos")]
pub(super) fn parallel_plan_chunk_len(
    lens: impl Iterator<Item = usize>,
    max_inputs: usize,
    max_bytes: usize,
) -> usize {
    let mut count = 0;
    let mut bytes = 0_usize;
    for len in lens.take(max_inputs.max(1)) {
        bytes = bytes.saturating_add(len);
        if count > 0 && bytes > max_bytes {
            break;
        }
        count += 1;
    }
    count
}

/// For each input, the index of the first input with the same bytes, or its
/// own index. An input is compared in full with at most
/// [`MAX_IDENTITY_COMPARISONS`] earlier inputs of its length and edge
/// fingerprint, so crafted inputs cannot make this quadratic in their size;
/// past that, identical inputs are planned separately.
#[cfg(target_os = "macos")]
fn first_identical_inputs(
    inputs: &[Arc<[u8]>],
    budget: &mut crate::batch_allocation::BatchMetadataBudget,
    what: &'static str,
) -> Result<Vec<usize>, Error> {
    let mut first = budget.try_vec::<usize>(inputs.len(), what)?;
    first.extend(0..inputs.len());
    let mut order = budget.try_vec::<(usize, u64, usize)>(inputs.len(), what)?;
    order.extend(
        inputs
            .iter()
            .enumerate()
            .map(|(index, input)| (input.len(), edge_fingerprint(input), index)),
    );
    // Sorting by index last keeps each run of equal lengths and fingerprints
    // in input order, so the first input of a group is its representative.
    order.sort_unstable();
    for run in order.chunk_by(|left, right| (left.0, left.1) == (right.0, right.1)) {
        let mut representatives = [0_usize; MAX_IDENTITY_COMPARISONS];
        let mut representative_count = 0;
        for &(_, _, index) in run {
            let input = &inputs[index];
            let identical = representatives[..representative_count]
                .iter()
                .copied()
                .find(|&earlier| Arc::ptr_eq(&inputs[earlier], input) || inputs[earlier] == *input);
            match identical {
                Some(earlier) => first[index] = earlier,
                None if representative_count < MAX_IDENTITY_COMPARISONS => {
                    representatives[representative_count] = index;
                    representative_count += 1;
                }
                None => {}
            }
        }
    }
    Ok(first)
}

/// Hash of an input's first and last bytes, which tells most distinct
/// codestreams of one length apart without reading them whole.
#[cfg(target_os = "macos")]
fn edge_fingerprint(input: &[u8]) -> u64 {
    use std::hash::{DefaultHasher, Hasher};

    const EDGE_BYTES: usize = 256;
    let mut hasher = DefaultHasher::new();
    hasher.write(&input[..input.len().min(EDGE_BYTES)]);
    hasher.write(&input[input.len().saturating_sub(EDGE_BYTES)..]);
    hasher.finish()
}

#[cfg(target_os = "macos")]
pub(crate) fn decode_full_grayscale_batch_direct_to_device_routed(
    inputs: &[Arc<[u8]>],
    fmt: PixelFormat,
    session: Option<&MetalBackendSession>,
) -> Result<Vec<Surface>, Error> {
    if inputs.is_empty() {
        return Ok(Vec::new());
    }
    if !matches!(fmt, PixelFormat::Gray8 | PixelFormat::Gray16) {
        return Err(Error::MetalKernel {
            message: format!("J2K MetalDirect full grayscale batch does not support {fmt:?}"),
        });
    }

    let plans = match prepare_batch_plans(
        inputs,
        session,
        "J2K Metal direct grayscale batch plan",
        |decoder, session| match session {
            Some(session) => decoder.ensure_prepared_direct_gray_plan_with_session(fmt, session),
            None => decoder.ensure_prepared_direct_gray_plan(),
        },
    )? {
        BatchPlans::Ready(plans) => plans,
        BatchPlans::Unsupported => {
            return Err(Error::MetalDirectFallback {
                message: format!(
                    "explicit J2K MetalDirect batch currently supports full grayscale Gray8/Gray16 only; fmt={fmt:?}"
                ),
                reason: MetalDirectFallbackReason::UnsupportedPlan,
            });
        }
    };
    match session {
        Some(session) => crate::engine::with_runtime_for_session(session, |_| {
            crate::engine::execute_prepared_direct_grayscale_plan_batch(&plans, fmt)
        }),
        None => crate::engine::execute_prepared_direct_grayscale_plan_batch(&plans, fmt),
    }
}

#[cfg(target_os = "macos")]
pub(crate) fn decode_full_color_batch_direct_to_device_routed(
    inputs: &[Arc<[u8]>],
    fmt: PixelFormat,
    session: Option<&MetalBackendSession>,
) -> Result<Vec<Surface>, Error> {
    if inputs.is_empty() {
        return Ok(Vec::new());
    }
    if !matches!(
        fmt,
        PixelFormat::Rgb8 | PixelFormat::Rgba8 | PixelFormat::Rgb16
    ) {
        return Err(Error::MetalKernel {
            message: format!("J2K MetalDirect full color batch does not support {fmt:?}"),
        });
    }

    let plans = match prepare_batch_plans(
        inputs,
        session,
        "J2K Metal direct color batch plan",
        |decoder, session| match session {
            Some(session) => decoder.ensure_prepared_direct_color_plan_with_session(fmt, session),
            None => decoder.ensure_prepared_direct_color_plan(),
        },
    )? {
        BatchPlans::Ready(plans) => plans,
        BatchPlans::Unsupported => {
            let plans = inputs.iter().map(|input| {
                crate::engine::prepare_component_grid_color_plan(
                    input.as_ref(),
                    &NativeDecodeSettings::default(),
                )
            });
            return crate::engine::decode_component_grid_color_batch(plans, fmt, session);
        }
    };
    match session {
        Some(session) => crate::engine::with_runtime_for_session(session, |_| {
            crate::engine::execute_prepared_direct_color_plan_batch(&plans, fmt)
        }),
        None => crate::engine::execute_prepared_direct_color_plan_batch(&plans, fmt),
    }
}

#[cfg(target_os = "macos")]
fn adapter_missing_sampled_surface() -> Error {
    Error::MetalStateInvariant {
        state: "sampled full-image decode",
        reason: "one input produced no surface",
    }
}

#[cfg(target_os = "macos")]
pub(super) const fn referenced_payload_copy_is_bounded(input_len: usize) -> bool {
    input_len <= DEFAULT_MAX_HOST_ALLOCATION_BYTES
}

/// Builds the whole image's referenced HTJ2K plan on this thread while a pool
/// worker makes the codestream copy its payload ranges point into, so the
/// copy no longer waits for the packet headers to be parsed. The copy is
/// returned whether or not the plan builds.
#[cfg(target_os = "macos")]
pub(super) fn build_referenced_plan_copying_codestream(
    source: &mut PlanSource<'_, '_>,
    bytes: &[u8],
) -> Result<
    (
        j2k_native::Result<j2k_native::J2kReferencedHtj2kPlan>,
        Arc<[u8]>,
    ),
    Error,
> {
    let (width, height) = source.dimensions();
    let mut shared = None;
    let plan = rayon::in_place_scope(|scope| {
        scope.spawn(|_| shared = Some(Arc::from(bytes)));
        source.referenced_ht((0, 0, width, height))
    })?;
    Ok((plan, shared.unwrap_or_else(|| Arc::from(bytes))))
}

/// Builds and prepares the direct grayscale plan, or `None` when the image
/// cannot take the direct route.
///
/// HTJ2K code-block payloads stay ranges into one shared copy of the
/// codestream, so neither planning nor preparation copies them block by
/// block; the execution upload reads them straight from that copy. Other
/// codestreams, and HTJ2K images the referenced plan does not support, use
/// the owned plan.
#[cfg(target_os = "macos")]
fn build_prepared_direct_gray_plan<'a>(
    source: &mut PlanSource<'_, 'a>,
    bytes: &'a [u8],
    single_tile: bool,
) -> Result<Option<crate::engine::PreparedDirectGrayscalePlan>, Error> {
    // The single-image executor owns one final surface, while a flattened
    // multi-tile plan has one final store per tile.
    if single_tile && referenced_payload_copy_is_bounded(bytes.len()) && source.uses_ht_blocks() {
        let (plan, shared) = build_referenced_plan_copying_codestream(source, bytes)?;
        match plan {
            Ok(plan) => {
                return crate::engine::prepare_referenced_htj2k_grayscale_plan(&plan, &shared)
                    .map(Some);
            }
            Err(error)
                if matches!(
                    error.classify(),
                    j2k_native::DecodeErrorClass::Unsupported { .. }
                ) => {}
            Err(error) => return Err(native_decode_error(error)),
        }
    }
    let plan = source.grayscale(None)?;
    match plan {
        Ok(plan) => crate::engine::prepare_direct_grayscale_plan(&plan).map(Some),
        Err(error) if direct::is_unsupported_direct_plan_error(&error) => Ok(None),
        Err(error) => Err(native_decode_error(error)),
    }
}

/// Builds and prepares the direct RGB plan, or `None` when the image cannot
/// take the direct route. HTJ2K payloads are referenced as for
/// [`build_prepared_direct_gray_plan`].
#[cfg(target_os = "macos")]
fn build_prepared_direct_color_plan<'a>(
    source: &mut PlanSource<'_, 'a>,
    bytes: &'a [u8],
    single_tile: bool,
) -> Result<Option<crate::engine::PreparedDirectColorPlan>, Error> {
    // The referenced builder returns an RGBA plan for images with alpha,
    // which the owned builder below rejects. Keep multi-tile images on the
    // existing stitched route for the same reason as grayscale above.
    let rgb = source.opaque_rgb();
    if single_tile
        && referenced_payload_copy_is_bounded(bytes.len())
        && rgb
        && source.uses_ht_blocks()
    {
        let (plan, shared) = build_referenced_plan_copying_codestream(source, bytes)?;
        match plan {
            Ok(plan) => {
                return crate::engine::prepare_referenced_htj2k_color_plan(&plan, &shared)
                    .map(Some);
            }
            Err(error)
                if matches!(
                    error.classify(),
                    j2k_native::DecodeErrorClass::Unsupported { .. }
                ) => {}
            Err(error) => return Err(native_decode_error(error)),
        }
    }
    let plan = source.color(None)?;
    match plan {
        Ok(plan) => crate::engine::prepare_direct_color_plan(&plan).map(Some),
        Err(error) if direct::is_unsupported_direct_plan_error(&error) => Ok(None),
        Err(error) => Err(native_decode_error(error)),
    }
}
