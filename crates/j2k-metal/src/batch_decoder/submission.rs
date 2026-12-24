// SPDX-License-Identifier: MIT OR Apache-2.0

//! Metal submission ownership, allocation, and completion.

use super::resident::ResidentGroupView;
use super::{
    validate_group_contract, BatchColor, BatchDecodeOptions, BatchGroupInfo, BatchLayout, Buffer,
    DeviceSubmission, Error, IndexedBatchError, J2kDecodeWarning, MetalBatchDecodeResult,
    MetalBatchGroup, MetalBatchGroupCompletion, MetalBatchGroupError, MetalImageDestination,
    MetalImageLayout, MetalResidentBatch, PixelFormat, PreparedBatchGroup, Rect,
    ResidentMetalImage, Surface,
};

/// Pending direct decode of one prepared group into caller-owned Metal storage.
///
/// This guard retains the exclusive destination and all codec scratch owners
/// until completion. [`Self::wait`] reports codec-status failures that can name
/// their original source. Command-buffer failures remain group-level at the batch boundary.
/// Dropping the guard safely retires committed work before releasing the destination,
/// so the decoder session remains reusable.
///
/// # Destination contents after a failure
///
/// A group succeeds or fails as a whole. When the submission fails, the pixel
/// bytes of every image in the group are zero once [`Self::wait`] has returned
/// its error or the guard has been dropped, including images that decoded;
/// bytes outside the image rows are never written. The destination never
/// holds samples of a decode that did not succeed.
///
/// Work ordered behind the decode on the GPU, through
/// [`Self::enqueue_consumer_wait`] or a consumer queue named at submission,
/// reads the destination before the host has validated the decode. When an
/// entropy-decoding kernel rejects a code block, the decode's own command
/// buffer zeroes the group's pixels before that work runs. A command buffer
/// that fails outright gives no such ordering, so results of consumer work
/// must be discarded whenever the submission reports an error.
#[cfg(target_os = "macos")]
pub struct SubmittedMetalGroupDecodeInto {
    pub(super) submission: crate::engine::SubmittedDirectDestination,
    pub(super) destination: MetalImageDestination,
    pub(super) completion: MetalBatchGroupCompletion,
}

#[cfg(target_os = "macos")]
impl core::fmt::Debug for SubmittedMetalGroupDecodeInto {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SubmittedMetalGroupDecodeInto")
            .field("pending", &true)
            .finish_non_exhaustive()
    }
}

#[cfg(target_os = "macos")]
impl SubmittedMetalGroupDecodeInto {
    /// Enqueue a GPU-side wait on a same-device consumer command queue.
    ///
    /// The wait command is committed before this method returns, so commands
    /// subsequently submitted to `consumer_queue` cannot observe the decoded
    /// destination before the codec producer signals completion. This method
    /// performs no CPU wait.
    pub fn enqueue_consumer_wait(
        &mut self,
        consumer_queue: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLCommandQueue>,
    ) -> Result<(), Error> {
        self.submission.enqueue_consumer_wait(consumer_queue)
    }

    /// Images whose Tier-1 code blocks this submission decoded on the CPU.
    #[cfg(test)]
    pub(crate) fn cpu_tier1_images_for_test(&self) -> usize {
        self.submission
            .submitted_dispatch_report_for_test()
            .map_or(0, |report| report.cpu_tier1_images)
    }

    /// Wait for GPU completion, validate group status, and release exclusive
    /// access to the destination.
    ///
    /// An error leaves the pixel bytes of every image in the group zero.
    pub fn wait(self) -> Result<MetalBatchGroupCompletion, Error> {
        let Self {
            submission,
            destination,
            completion,
        } = self;
        let result = submission.wait();
        drop(destination);
        result?;
        Ok(completion)
    }
}

#[cfg(target_os = "macos")]
impl DeviceSubmission for SubmittedMetalGroupDecodeInto {
    type Output = MetalBatchGroupCompletion;
    type Error = Error;

    fn wait(self) -> Result<Self::Output, Self::Error> {
        Self::wait(self)
    }
}

/// Pending shared-contract decode into codec-owned Metal-resident groups.
///
/// Every group is committed before this guard is returned. [`Self::wait`]
/// retires all groups, preserves indexed preparation failures and non-fatal
/// group failures, then exposes completed resident surfaces. Dropping the
/// guard also retires every committed command buffer before releasing its
/// output allocation.
#[cfg(target_os = "macos")]
pub struct SubmittedMetalPreparedBatch {
    pub(super) pending_groups: Vec<SubmittedMetalResidentGroup>,
    pub(super) errors: Vec<IndexedBatchError>,
    pub(super) group_errors: Vec<MetalBatchGroupError>,
}

#[cfg(target_os = "macos")]
impl core::fmt::Debug for SubmittedMetalPreparedBatch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SubmittedMetalPreparedBatch")
            .field("pending_groups", &self.pending_groups.len())
            .field("errors", &self.errors.len())
            .field("group_errors", &self.group_errors.len())
            .finish_non_exhaustive()
    }
}

#[cfg(target_os = "macos")]
impl SubmittedMetalPreparedBatch {
    /// Number of successfully committed resident groups awaiting completion.
    #[must_use]
    pub fn len(&self) -> usize {
        self.pending_groups.len()
    }

    /// Whether no resident group was committed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pending_groups.is_empty()
    }

    /// Retire every group and collect the shared codec batch result.
    pub fn wait(mut self) -> Result<MetalBatchDecodeResult, Error> {
        let mut budget = crate::batch_allocation::BatchMetadataBudget::new(
            "J2K submitted prepared Metal batch completion",
        );
        let mut groups = budget.try_vec(
            self.pending_groups.len(),
            "J2K submitted prepared Metal output groups",
        )?;
        let mut first_fatal = None;
        for pending in self.pending_groups.drain(..) {
            match pending.wait() {
                Ok(group) => groups.push(group),
                Err((_, source)) if source.session_is_unusable() => {
                    if first_fatal.is_none() {
                        first_fatal = Some(source);
                    }
                }
                Err((source_indices, source)) => self.group_errors.push(MetalBatchGroupError {
                    source_indices,
                    source,
                }),
            }
        }
        if let Some(source) = first_fatal {
            return Err(*source);
        }
        Ok(MetalBatchDecodeResult {
            groups,
            errors: core::mem::take(&mut self.errors),
            group_errors: core::mem::take(&mut self.group_errors),
        })
    }
}

#[cfg(target_os = "macos")]
impl DeviceSubmission for SubmittedMetalPreparedBatch {
    type Output = MetalBatchDecodeResult;
    type Error = Error;

    fn wait(self) -> Result<Self::Output, Self::Error> {
        Self::wait(self)
    }
}

#[cfg(target_os = "macos")]
pub(super) struct SubmittedMetalResidentGroup {
    pub(super) metadata: MetalResidentGroupMetadata,
    pub(super) submission: crate::engine::SubmittedDirectDestination,
    pub(super) destination: MetalImageDestination,
    pub(super) output: Buffer,
    pub(super) layout: MetalImageLayout,
}

#[cfg(target_os = "macos")]
pub(super) struct MetalResidentGroupMetadata {
    info: BatchGroupInfo,
    source_indices: Vec<usize>,
    decoded_rects: Vec<Rect>,
    warnings: Vec<Vec<J2kDecodeWarning>>,
}

#[cfg(target_os = "macos")]
impl MetalResidentGroupMetadata {
    pub(super) fn from_prepared(
        group: &PreparedBatchGroup,
        options: BatchDecodeOptions,
    ) -> Result<Self, Error> {
        Self::from_view(group.into(), options)
    }

    pub(super) fn from_view(
        group: ResidentGroupView<'_>,
        _options: BatchDecodeOptions,
    ) -> Result<Self, Error> {
        let MetalBatchGroupCompletion {
            decoded_rects,
            warnings,
        } = MetalBatchGroupCompletion::from_view(group)?;
        let mut budget =
            crate::batch_allocation::BatchMetadataBudget::new("J2K Metal resident group metadata");
        let mut source_indices = budget.try_vec(
            group.source_indices.len(),
            "J2K Metal resident source indices",
        )?;
        source_indices.extend_from_slice(group.source_indices);
        Ok(Self {
            info: group.info.clone(),
            source_indices,
            decoded_rects,
            warnings,
        })
    }
}

#[cfg(target_os = "macos")]
pub(super) struct CodecOwnedMetalGroupDestination {
    pub(super) destination: MetalImageDestination,
    pub(super) output: Buffer,
    pub(super) layout: MetalImageLayout,
}

#[cfg(target_os = "macos")]
pub(super) fn validate_codec_owned_resident_group(
    group: ResidentGroupView<'_>,
) -> Result<PixelFormat, Error> {
    let format = validate_group_contract(group.info)?;
    if group.is_empty() {
        return Err(Error::MetalStateInvariant {
            state: "J2K submitted codec-owned Metal group",
            reason: "prepared homogeneous group contains no images",
        });
    }
    Ok(format)
}

#[cfg(target_os = "macos")]
pub(super) fn allocate_codec_owned_group_destination(
    session: &crate::MetalBackendSession,
    group: ResidentGroupView<'_>,
    fmt: PixelFormat,
) -> Result<CodecOwnedMetalGroupDestination, Error> {
    allocate_codec_owned_destination(session, group.info.dimensions, group.len(), fmt)
}

/// A dense group output for the caller, from the session runtime's output
/// heap when it has room.
pub(super) fn allocate_codec_owned_destination(
    session: &crate::MetalBackendSession,
    dimensions: (u32, u32),
    image_count: usize,
    fmt: PixelFormat,
) -> Result<CodecOwnedMetalGroupDestination, Error> {
    let row_bytes = usize::try_from(dimensions.0)
        .ok()
        .and_then(|width| width.checked_mul(fmt.bytes_per_pixel()))
        .ok_or_else(|| Error::MetalKernel {
            message: "J2K submitted codec-owned Metal row size overflow".to_string(),
        })?;
    let image_bytes = row_bytes
        .checked_mul(dimensions.1 as usize)
        .ok_or_else(|| Error::MetalKernel {
            message: "J2K submitted codec-owned Metal image size overflow".to_string(),
        })?;
    let total_bytes = image_bytes
        .checked_mul(image_count)
        .ok_or_else(|| Error::MetalKernel {
            message: "J2K submitted codec-owned Metal group size overflow".to_string(),
        })?;
    let output = session.runtime()?.new_output_buffer(total_bytes)?;
    let layout =
        MetalImageLayout::new_batch(0, dimensions, row_bytes, fmt, image_count, image_bytes)
            .map_err(|source| {
                crate::error::metal_kernel_support_error(
                    "J2K submitted codec-owned Metal group layout failed",
                    source,
                )
            })?;
    // SAFETY: `output` is a newly allocated codec-owned buffer (heap memory is
    // reused only after every reference to an earlier buffer is released) and
    // remains exclusively retained by the pending group until GPU completion.
    let destination =
        unsafe { MetalImageDestination::from_exclusive_buffer(output.clone(), layout) }.map_err(
            |source| {
                crate::error::metal_kernel_support_error(
                    "J2K submitted codec-owned Metal destination failed",
                    source,
                )
            },
        )?;
    Ok(CodecOwnedMetalGroupDestination {
        destination,
        output,
        layout,
    })
}

#[cfg(target_os = "macos")]
fn completed_codec_owned_resident_batch(
    output: Buffer,
    layout: MetalImageLayout,
    expose_surface_views: bool,
) -> Result<(MetalResidentBatch, Vec<Surface>), Error> {
    // SAFETY: the producer submission completed successfully, its exclusive
    // destination was dropped, and `output` is the last raw writable owner.
    let storage =
        unsafe { ResidentMetalImage::from_completed_buffer(output, layout) }.map_err(|source| {
            crate::error::metal_kernel_support_error(
                "J2K submitted codec-owned resident batch",
                source,
            )
        })?;
    let mut surfaces = Vec::new();
    if expose_surface_views {
        surfaces
            .try_reserve_exact(layout.image_count())
            .map_err(|source| Error::PreparedPlanCacheAllocation {
                context: "J2K submitted codec-owned Metal surface views",
                source,
            })?;
        for index in 0..layout.image_count() {
            let relative_offset =
                layout
                    .image_offset_bytes(index)
                    .ok_or_else(|| Error::MetalKernel {
                        message: "J2K submitted codec-owned Metal surface offset overflow"
                            .to_string(),
                    })?;
            let offset = layout
                .byte_offset()
                .checked_add(relative_offset)
                .ok_or_else(|| Error::MetalKernel {
                    message: "J2K submitted codec-owned Metal surface offset overflow".to_string(),
                })?;
            let view_layout = MetalImageLayout::new(
                offset,
                layout.dimensions(),
                layout.pitch_bytes(),
                layout.pixel_format(),
            )
            .map_err(|source| {
                crate::error::metal_kernel_support_error(
                    "J2K submitted codec-owned Metal surface layout",
                    source,
                )
            })?;
            let view = storage.view(view_layout).map_err(|source| {
                crate::error::metal_kernel_support_error(
                    "J2K submitted codec-owned Metal surface view",
                    source,
                )
            })?;
            surfaces.push(Surface::from_resident_metal_image(view));
        }
    }
    Ok((MetalResidentBatch { storage }, surfaces))
}

#[cfg(target_os = "macos")]
impl SubmittedMetalResidentGroup {
    pub(super) fn wait(self) -> Result<MetalBatchGroup, (Vec<usize>, Box<Error>)> {
        let Self {
            metadata,
            submission,
            destination,
            output,
            layout,
        } = self;
        let dispatch_report = match submission.wait() {
            Ok(report) => report,
            Err(source) => return Err((metadata.source_indices, Box::new(source))),
        };
        drop(destination);
        metadata.complete(output, layout, dispatch_report)
    }
}

impl MetalResidentGroupMetadata {
    /// Expose storage only after every writer completed and its exclusive
    /// destination was released by the caller.
    pub(super) fn complete(
        mut self,
        output: Buffer,
        layout: MetalImageLayout,
        dispatch_report: crate::MetalDecodeDispatchReport,
    ) -> Result<MetalBatchGroup, (Vec<usize>, Box<Error>)> {
        let expose_surface_views =
            self.info.color == BatchColor::Gray || self.info.layout == BatchLayout::Nhwc;
        let (resident_batch, surfaces) =
            completed_codec_owned_resident_batch(output, layout, expose_surface_views)
                .map_err(|source| (core::mem::take(&mut self.source_indices), Box::new(source)))?;
        Ok(MetalBatchGroup {
            info: self.info,
            source_indices: self.source_indices,
            decoded_rects: self.decoded_rects,
            warnings: self.warnings,
            surfaces,
            dispatch_report,
            resident_batch,
        })
    }
}
