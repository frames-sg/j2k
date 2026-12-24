// SPDX-License-Identifier: MIT OR Apache-2.0

//! Persistent shared-contract Metal batch decoder.

use j2k::PreparedImageOperation;

#[cfg(target_os = "macos")]
use super::{
    resident::ResidentGroupView, IndexedBatchError, MetalImageDestination, PixelFormat,
    PreparedColorPlanCache, PreparedGrayPlanCache, SubmittedMetalPreparedBatch,
};
use super::{
    BatchDecodeOptions, EncodedImage, Error, MetalBackendSession, MetalBatchDecodeResult,
    MetalBatchGroup, MetalBatchGroupError, PreparedBatch, PreparedBatchGroup, PreparedImage,
};

/// Persistent Metal batch decoder.
///
/// The decoder retains one backend session across calls, including its Metal
/// runtime, command queue, pipelines, lookup tables, scratch pools, and prepared
/// direct-plan caches. Inputs queued in one call are grouped by the existing
/// distinct/repeated HTJ2K batch scheduler.
pub struct MetalBatchDecoder {
    pub(super) backend: MetalBackendSession,
    pub(super) options: BatchDecodeOptions,
    submission_count: u64,
    #[cfg(target_os = "macos")]
    pub(super) prepared_gray_plans: PreparedGrayPlanCache,
    #[cfg(target_os = "macos")]
    pub(super) prepared_color_plans: PreparedColorPlanCache,
}

impl core::fmt::Debug for MetalBatchDecoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut debug = f.debug_struct("MetalBatchDecoder");
        debug.field("backend", &self.backend);
        debug.field("options", &self.options);
        debug.field("submissions", &self.submission_count);
        #[cfg(target_os = "macos")]
        debug.field("prepared_gray_plans", &self.prepared_gray_plans.len());
        #[cfg(target_os = "macos")]
        debug.field("prepared_color_plans", &self.prepared_color_plans.len());
        debug.finish_non_exhaustive()
    }
}

impl MetalBatchDecoder {
    /// Create a persistent decoder using the system default Metal device.
    pub fn system_default() -> Result<Self, Error> {
        Self::system_default_with_options(BatchDecodeOptions::default())
    }

    /// Create a persistent decoder with retained shared batch policy.
    pub fn system_default_with_options(options: BatchDecodeOptions) -> Result<Self, Error> {
        let backend = MetalBackendSession::system_default()?;
        #[cfg(target_os = "macos")]
        {
            Ok(Self::with_backend_session_and_options(backend, options))
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = backend;
            let _ = options;
            Err(Error::MetalUnavailable)
        }
    }

    /// Create a persistent decoder from an existing backend session.
    #[cfg(target_os = "macos")]
    pub fn with_backend_session(backend: MetalBackendSession) -> Self {
        Self::with_backend_session_and_options(backend, BatchDecodeOptions::default())
    }

    /// Create a persistent decoder from an existing backend session and
    /// retain its shared batch policy.
    #[cfg(target_os = "macos")]
    pub fn with_backend_session_and_options(
        backend: MetalBackendSession,
        options: BatchDecodeOptions,
    ) -> Self {
        Self {
            backend,
            options,
            submission_count: 0,
            prepared_gray_plans: PreparedGrayPlanCache::new(
                super::plan_cache::PREPARED_BATCH_PLAN_CACHE_CAP,
            ),
            prepared_color_plans: PreparedColorPlanCache::new(
                super::plan_cache::PREPARED_BATCH_PLAN_CACHE_CAP,
            ),
        }
    }

    /// Shared preparation and output policy retained by this session.
    #[must_use]
    pub const fn options(&self) -> BatchDecodeOptions {
        self.options
    }

    /// Backend session retained by this decoder.
    #[cfg(target_os = "macos")]
    pub fn backend_session(&self) -> &MetalBackendSession {
        &self.backend
    }

    /// Number of grouped codec submissions completed by the retained session.
    pub fn submissions(&self) -> Result<u64, Error> {
        Ok(self.submission_count)
    }

    #[cfg(target_os = "macos")]
    pub(super) fn record_submission(&mut self) {
        self.submission_count = self.submission_count.saturating_add(1);
    }

    /// Parse, validate, and group shared codec inputs for repeated Metal decode.
    pub fn prepare(&self, inputs: Vec<EncodedImage>) -> Result<PreparedBatch, Error> {
        j2k::prepare_batch(inputs, self.options).map_err(Error::from)
    }

    /// Regroup caller-supplied prepared images under this session's retained
    /// settings and output policy without reparsing their encoded bytes.
    pub fn prepare_prepared_images(
        &self,
        images: Vec<PreparedImage>,
    ) -> Result<PreparedBatch, Error> {
        j2k::prepare_batch_from_images(images, self.options).map_err(Error::from)
    }

    /// Prepare and decode owned codec inputs into Metal-resident groups.
    pub fn decode_batch(
        &mut self,
        inputs: Vec<EncodedImage>,
    ) -> Result<MetalBatchDecodeResult, Error> {
        let prepared = self.prepare(inputs)?;
        self.decode_prepared(&prepared)
    }

    /// Regroup and decode caller-supplied prepared images without reparsing
    /// their encoded bytes.
    pub fn decode_prepared_images(
        &mut self,
        images: Vec<PreparedImage>,
    ) -> Result<MetalBatchDecodeResult, Error> {
        let prepared = self.prepare_prepared_images(images)?;
        self.decode_prepared(&prepared)
    }

    /// Decode a reusable shared codec batch without consuming its inputs or plans.
    pub fn decode_prepared(
        &mut self,
        prepared: &PreparedBatch,
    ) -> Result<MetalBatchDecodeResult, Error> {
        #[cfg(target_os = "macos")]
        {
            self.submit_prepared(prepared)?.wait()
        }
        #[cfg(not(target_os = "macos"))]
        {
            let mut budget = crate::batch_allocation::BatchMetadataBudget::new(
                "J2K persistent Metal prepared batch output",
            );
            let mut groups = budget.try_vec(
                prepared.groups().len(),
                "J2K persistent Metal prepared output groups",
            )?;
            let mut group_errors = budget.try_vec(
                prepared.groups().len(),
                "J2K persistent Metal prepared group execution failures",
            )?;
            let mut errors = budget.try_vec(
                prepared.errors().len(),
                "J2K persistent Metal prepared indexed errors",
            )?;
            errors.extend_from_slice(prepared.errors());
            for group in prepared.groups() {
                match self.decode_prepared_group_with_options(group, prepared.options()) {
                    Ok(decoded) => groups.push(decoded),
                    Err(source) if source.session_is_unusable() => return Err(source),
                    Err(source) => group_errors.push(MetalBatchGroupError::new(group, source)),
                }
            }
            Ok(MetalBatchDecodeResult {
                groups,
                errors,
                group_errors,
            })
        }
    }

    /// Commit every representable shared prepared group to codec-owned Metal
    /// output storage without waiting on the CPU.
    ///
    /// Compatible classic RGB groups decode their Tier-1 code blocks in one
    /// shared dispatch before each group's transforms and store.
    ///
    /// A group with a tiled image keeps each command buffer to the device
    /// budget a single tiled image's decode keeps to. When its images don't
    /// fit it together, the group decodes before this returns: a few images
    /// at a time, and a tiled image larger than the budget a group of its
    /// tiles at a time.
    ///
    /// Indexed preflight failures are retained in the returned guard. A
    /// non-fatal group submission failure is retained alongside other pending
    /// groups; a session-fatal failure aborts submission after safely retiring
    /// any groups already committed.
    #[cfg(target_os = "macos")]
    pub fn submit_prepared(
        &mut self,
        prepared: &PreparedBatch,
    ) -> Result<SubmittedMetalPreparedBatch, Error> {
        self.submit_prepared_with_automatic_cpu_tier1(prepared, true)
    }

    #[cfg(target_os = "macos")]
    pub(super) fn decode_prepared_without_automatic_cpu_tier1(
        &mut self,
        prepared: &PreparedBatch,
    ) -> Result<MetalBatchDecodeResult, Error> {
        self.submit_prepared_with_automatic_cpu_tier1(prepared, false)?
            .wait()
    }

    #[cfg(target_os = "macos")]
    fn submit_prepared_with_automatic_cpu_tier1(
        &mut self,
        prepared: &PreparedBatch,
        allow_automatic_cpu_tier1: bool,
    ) -> Result<SubmittedMetalPreparedBatch, Error> {
        let groups = prepared.groups();
        self.submit_group_views(
            groups.len(),
            groups.iter().map(ResidentGroupView::from),
            prepared.errors(),
            prepared.options(),
            allow_automatic_cpu_tier1,
        )
    }

    /// Decode regions at exact wavelet reductions of existing prepared
    /// sources into Metal-resident groups.
    ///
    /// Output geometry, native sample values and grouping match
    /// [`j2k::CpuBatchDecoder::decode_operations`], and source indices refer to
    /// positions in `operations`. Shapes the prepared Metal route cannot
    /// describe, such as subsampled components below full resolution, fail
    /// per group with a capability error.
    ///
    /// A [`j2k::J2kDecodeControl`]'s output limit applies to each operation's
    /// output, and its cancellation token is checked during preparation, before
    /// each group's Metal storage is allocated and before its command buffers
    /// are committed; committed GPU work runs to completion. Operations share a
    /// group only with operations carrying the same token, so a cancelled group
    /// fails only its own operations. A working-memory limit fails the
    /// operation as unsupported: Metal working memory is not accounted against
    /// a host allowance.
    ///
    /// # Errors
    /// Returns [`Error`] when operation metadata cannot be allocated or the
    /// Metal session becomes unusable; other failures are reported per
    /// operation or group in the result.
    pub fn decode_operations(
        &mut self,
        operations: &[PreparedImageOperation<'_>],
    ) -> Result<MetalBatchDecodeResult, Error> {
        #[cfg(target_os = "macos")]
        {
            self.submit_operations(operations)?.wait()
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (self, operations);
            Err(Error::MetalUnavailable)
        }
    }

    /// Commit exact operations to codec-owned Metal output storage without
    /// waiting on the CPU. See [`Self::decode_operations`].
    ///
    /// # Errors
    /// As [`Self::decode_operations`].
    #[cfg(target_os = "macos")]
    pub fn submit_operations(
        &mut self,
        operations: &[PreparedImageOperation<'_>],
    ) -> Result<SubmittedMetalPreparedBatch, Error> {
        let prepared = j2k::prepare_device_operations(operations, self.options)?;
        let groups = prepared.groups();
        self.submit_group_views(
            groups.len(),
            groups.iter().map(ResidentGroupView::from),
            prepared.errors(),
            self.options,
            true,
        )
    }

    /// Prepare and commit homogeneous groups, keeping indexed preparation
    /// errors and per-group failures in group order.
    #[cfg(target_os = "macos")]
    fn submit_group_views<'g>(
        &mut self,
        group_count: usize,
        groups: impl Iterator<Item = ResidentGroupView<'g>>,
        preparation_errors: &[IndexedBatchError],
        options: BatchDecodeOptions,
        allow_automatic_cpu_tier1: bool,
    ) -> Result<SubmittedMetalPreparedBatch, Error> {
        let mut budget = crate::batch_allocation::BatchMetadataBudget::new(
            "J2K submitted shared prepared Metal batch",
        );
        let mut pending_groups =
            budget.try_vec(group_count, "J2K submitted shared prepared Metal groups")?;
        let mut errors = budget.try_vec(
            preparation_errors.len(),
            "J2K submitted shared prepared indexed errors",
        )?;
        errors.extend_from_slice(preparation_errors);
        let mut indexed_group_errors = budget.try_vec(
            group_count,
            "J2K submitted shared prepared indexed group errors",
        )?;
        let mut residents =
            budget.try_vec(group_count, "J2K submitted shared prepared resident groups")?;
        let mut resident_indices = budget.try_vec(
            group_count,
            "J2K submitted shared prepared resident group indices",
        )?;

        for (index, group) in groups.enumerate() {
            match group
                .check_cancelled()
                .and_then(|()| self.prepare_resident_group_view(group, options))
            {
                Ok(resident) => {
                    residents.push(resident);
                    resident_indices.push(index);
                }
                Err(source) if source.session_is_unusable() => return Err(source),
                Err(source) => {
                    indexed_group_errors.push((
                        index,
                        MetalBatchGroupError::for_sources(group.source_indices, source),
                    ));
                }
            }
        }
        // Cancellation observed after allocation still stops the group before
        // its command buffers are committed.
        let mut committed = budget.try_vec(residents.len(), "J2K committed resident groups")?;
        let mut committed_indices =
            budget.try_vec(residents.len(), "J2K committed resident group indices")?;
        for (index, resident) in resident_indices.into_iter().zip(residents) {
            match resident.group.check_cancelled() {
                Ok(()) => {
                    committed.push(resident);
                    committed_indices.push(index);
                }
                Err(source) => indexed_group_errors.push((
                    index,
                    MetalBatchGroupError::for_sources(resident.group.source_indices, source),
                )),
            }
        }
        let (residents, resident_indices) = (committed, committed_indices);
        let (submitted, _) =
            self.submit_resident_groups(residents, Vec::new(), allow_automatic_cpu_tier1)?;
        for (index, result) in resident_indices.into_iter().zip(submitted) {
            match result {
                Ok(pending) => pending_groups.push(pending),
                Err(error) => indexed_group_errors.push((index, error)),
            }
        }
        indexed_group_errors.sort_by_key(|(index, _)| *index);
        let mut group_errors =
            budget.try_vec(group_count, "J2K submitted shared prepared group errors")?;
        group_errors.extend(indexed_group_errors.into_iter().map(|(_, error)| error));
        Ok(SubmittedMetalPreparedBatch {
            pending_groups,
            errors,
            group_errors,
        })
    }

    /// Prepare and commit one shared encoded batch to codec-owned Metal output
    /// storage without waiting on the CPU.
    #[cfg(target_os = "macos")]
    pub fn submit_batch(
        &mut self,
        inputs: Vec<EncodedImage>,
    ) -> Result<SubmittedMetalPreparedBatch, Error> {
        let prepared = self.prepare(inputs)?;
        self.submit_prepared(&prepared)
    }

    /// Decode one homogeneous shared codec group using the preparation policy captured by the group.
    pub fn decode_prepared_group(
        &mut self,
        group: &PreparedBatchGroup,
    ) -> Result<MetalBatchGroup, Error> {
        self.decode_prepared_group_with_options(group, group.options())
    }
    /// Validate a caller-owned destination before a direct final-store encode.
    ///
    /// This establishes the checked external-write handoff used by framework
    /// adapters. Validation does not submit work or expose the raw buffer.
    #[cfg(target_os = "macos")]
    pub fn validate_destination(
        &self,
        destination: &MetalImageDestination,
        dimensions: (u32, u32),
        pixel_format: PixelFormat,
    ) -> Result<(), Error> {
        destination
            .validate_device(self.backend_session().device())
            .and_then(|()| destination.validate_image(dimensions, pixel_format))
            .and_then(|()| destination.layout().validate_u32_sample_indices())
            .map_err(|source| {
                crate::error::metal_kernel_support_error(
                    "J2K Metal external decode destination validation failed",
                    source,
                )
            })
    }
}

impl j2k::BatchDecoder for MetalBatchDecoder {
    type Output = MetalBatchDecodeResult;
    type Error = Error;

    fn options(&self) -> BatchDecodeOptions {
        self.options
    }

    fn decode_prepared(&mut self, prepared: &PreparedBatch) -> Result<Self::Output, Self::Error> {
        Self::decode_prepared(self, prepared)
    }
}
