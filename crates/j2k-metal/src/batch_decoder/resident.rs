// SPDX-License-Identifier: MIT OR Apache-2.0

#[cfg(target_os = "macos")]
use std::sync::Arc;

#[cfg(target_os = "macos")]
use j2k::{BatchGroupInfo, PreparedDeviceOperation, PreparedDeviceOperationGroup};

#[cfg(target_os = "macos")]
use super::{
    allocate_codec_owned_group_destination, submission::CodecOwnedMetalGroupDestination,
    validate_codec_owned_resident_group, BatchColor, DecodeRequest, MetalBatchGroupError,
    MetalResidentGroupMetadata, PixelFormat, PreparedImage, SubmittedMetalResidentGroup,
};
use super::{BatchDecodeOptions, Error, MetalBatchDecoder, MetalBatchGroup, PreparedBatchGroup};

#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
pub(super) struct ResidentGroupView<'g> {
    pub(super) info: &'g BatchGroupInfo,
    pub(super) source_indices: &'g [usize],
    images: GroupImages<'g>,
    operations: Option<&'g PreparedDeviceOperationGroup>,
}

#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
enum GroupImages<'g> {
    Prepared(&'g [PreparedImage]),
    Operations(&'g [PreparedDeviceOperation]),
}

#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
pub(super) enum GroupImage<'g> {
    Prepared(&'g PreparedImage),
    Operation(&'g PreparedDeviceOperation),
}

#[cfg(target_os = "macos")]
impl<'g> From<&'g PreparedBatchGroup> for ResidentGroupView<'g> {
    fn from(group: &'g PreparedBatchGroup) -> Self {
        Self {
            info: group.info(),
            source_indices: group.source_indices(),
            images: GroupImages::Prepared(group.images()),
            operations: None,
        }
    }
}

#[cfg(target_os = "macos")]
impl<'g> From<&'g PreparedDeviceOperationGroup> for ResidentGroupView<'g> {
    fn from(group: &'g PreparedDeviceOperationGroup) -> Self {
        Self {
            info: group.info(),
            source_indices: group.source_indices(),
            images: GroupImages::Operations(group.operations()),
            operations: Some(group),
        }
    }
}

#[cfg(target_os = "macos")]
impl<'g> ResidentGroupView<'g> {
    pub(super) fn check_cancelled(self) -> Result<(), Error> {
        self.operations
            .map_or(Ok(()), PreparedDeviceOperationGroup::check_cancelled)
            .map_err(Error::Decode)
    }

    pub(super) const fn len(self) -> usize {
        match self.images {
            GroupImages::Prepared(images) => images.len(),
            GroupImages::Operations(operations) => operations.len(),
        }
    }

    pub(super) const fn is_empty(self) -> bool {
        self.len() == 0
    }

    pub(super) fn images(self) -> impl Iterator<Item = GroupImage<'g>> {
        let (prepared, operations) = match self.images {
            GroupImages::Prepared(images) => (images, &[][..]),
            GroupImages::Operations(operations) => (&[][..], operations),
        };
        prepared
            .iter()
            .map(GroupImage::Prepared)
            .chain(operations.iter().map(GroupImage::Operation))
    }
}

#[cfg(target_os = "macos")]
impl<'g> GroupImage<'g> {
    pub(super) fn bytes(self) -> &'g Arc<[u8]> {
        match self {
            Self::Prepared(image) => image.bytes(),
            Self::Operation(operation) => operation.bytes(),
        }
    }

    pub(super) fn htj2k_plan(self) -> Option<&'g j2k::PreparedHtj2kPlan> {
        match self {
            Self::Prepared(image) => image.htj2k_plan(),
            Self::Operation(operation) => operation.htj2k_plan(),
        }
    }

    pub(super) fn classic_plan(self) -> Option<&'g j2k::PreparedClassicPlan> {
        match self {
            Self::Prepared(image) => image.classic_plan(),
            Self::Operation(operation) => operation.classic_plan(),
        }
    }

    /// Decoded rectangle in the coordinates of the decoded level.
    pub(super) fn output_rect(self) -> j2k_core::Rect {
        match self {
            Self::Prepared(image) => image.plan().output_rect(),
            Self::Operation(operation) => operation.output_rect(),
        }
    }

    pub(super) fn used_lenient_metadata_recovery(self) -> bool {
        match self {
            Self::Prepared(image) => image.used_lenient_metadata_recovery(),
            Self::Operation(operation) => operation.used_lenient_metadata_recovery(),
        }
    }

    /// Referenced plans for partial stores keep whole-level coefficient and
    /// IDWT windows unless pruned, which exceeds Metal's buffer cap on large
    /// full-resolution images.
    pub(super) fn stores_a_region(self) -> bool {
        match self {
            Self::Prepared(image) => matches!(
                image.request(),
                DecodeRequest::Region { .. } | DecodeRequest::RegionReduced { .. }
            ),
            Self::Operation(operation) => !operation.covers_reduced_image(),
        }
    }

    pub(super) fn is_full_resolution_image(self) -> bool {
        match self {
            Self::Prepared(image) => image.request() == DecodeRequest::Full,
            Self::Operation(operation) => {
                operation.covers_reduced_image() && operation.reduction_levels() == 0
            }
        }
    }

    pub(super) fn has_component_subsampling(self) -> bool {
        match self {
            Self::Prepared(image) => image.support().has_component_subsampling(),
            Self::Operation(operation) => operation.support().has_component_subsampling(),
        }
    }

    pub(super) fn decode_settings(self) -> j2k::DecodeSettings {
        match self {
            Self::Prepared(image) => image.decode_settings(),
            Self::Operation(operation) => operation.decode_settings(),
        }
    }

    pub(super) fn native_settings(self) -> j2k_native::DecodeSettings {
        j2k_native::DecodeSettings {
            strict: self.decode_settings().is_strict(),
            ..j2k_native::DecodeSettings::strict()
        }
    }

    pub(super) fn reduction_levels(self) -> u8 {
        match self {
            Self::Prepared(image) => {
                u8::try_from(image.plan().scale().denominator().trailing_zeros()).unwrap_or(u8::MAX)
            }
            Self::Operation(operation) => operation.reduction_levels(),
        }
    }

    pub(super) fn is_multi_tile(self) -> bool {
        match (self.htj2k_plan(), self.classic_plan()) {
            (Some(plan), _) => plan.geometry().tiles().len() > 1,
            (None, Some(plan)) => plan.geometry().tiles().len() > 1,
            (None, None) => false,
        }
    }

    /// Exact operations never share a key with their source's own prepared
    /// plan.
    pub(super) fn plan_cache_key(
        self,
        fmt: PixelFormat,
        color: bool,
    ) -> crate::session::PreparedPlanCacheKey<'g> {
        match self {
            Self::Prepared(image) if color => crate::session::PreparedPlanCacheKey::prepared_color(
                image.bytes(),
                image.request(),
                fmt,
            ),
            Self::Prepared(image) => crate::session::PreparedPlanCacheKey::prepared_gray(
                image.bytes(),
                image.request(),
                fmt,
            ),
            Self::Operation(operation) => crate::session::PreparedPlanCacheKey::prepared_operation(
                operation.bytes(),
                operation.source_region(),
                operation.reduction_levels(),
                fmt,
                color,
            ),
        }
    }
}

#[cfg(target_os = "macos")]
pub(super) enum GroupPlans {
    Gray(Vec<Arc<crate::engine::PreparedDirectGrayscalePlan>>),
    Color(Vec<Arc<crate::engine::PreparedDirectColorPlan>>),
    Budgeted(super::budget::BudgetedGroup),
}

#[cfg(target_os = "macos")]
pub(super) struct PreparedResidentGroup<'g> {
    pub(super) group: ResidentGroupView<'g>,
    fmt: PixelFormat,
    plans: GroupPlans,
    allocation: CodecOwnedMetalGroupDestination,
    metadata: MetalResidentGroupMetadata,
    automatic_cpu_workers: Option<std::num::NonZeroUsize>,
}

/// Submitted resident groups in input order, and the results of the extra
/// color submissions that shared their Tier-1 dispatch.
#[cfg(target_os = "macos")]
pub(super) type ResidentSubmissions = (
    Vec<Result<SubmittedMetalResidentGroup, MetalBatchGroupError>>,
    Vec<Result<crate::engine::SubmittedDirectDestination, Error>>,
);

impl MetalBatchDecoder {
    pub(super) fn decode_prepared_group_with_options(
        &mut self,
        group: &PreparedBatchGroup,
        options: BatchDecodeOptions,
    ) -> Result<MetalBatchGroup, Error> {
        #[cfg(target_os = "macos")]
        {
            let pending = self.submit_prepared_resident_group(group, options)?;
            pending.wait().map_err(|(_, source)| *source)
        }

        #[cfg(not(target_os = "macos"))]
        {
            let _ = self;
            let _ = group;
            let _ = options;
            Err(Error::MetalUnavailable)
        }
    }

    #[cfg(target_os = "macos")]
    pub(super) fn submit_prepared_resident_group(
        &mut self,
        group: &PreparedBatchGroup,
        options: BatchDecodeOptions,
    ) -> Result<SubmittedMetalResidentGroup, Error> {
        let prepared = self.prepare_resident_group(group, options)?;
        let prepared = crate::batch_allocation::try_vec_from_array(
            [prepared],
            "J2K submitted codec-owned Metal group",
        )?;
        let (mut submitted, _) = self.submit_resident_groups(prepared, Vec::new(), true)?;
        submitted
            .pop()
            .ok_or(Error::MetalStateInvariant {
                state: "J2K submitted codec-owned Metal group",
                reason: "single-group submission returned no result",
            })?
            .map_err(|error| error.into_parts().1)
    }

    #[cfg(target_os = "macos")]
    pub(super) fn prepare_resident_group<'g>(
        &mut self,
        group: &'g PreparedBatchGroup,
        options: BatchDecodeOptions,
    ) -> Result<PreparedResidentGroup<'g>, Error> {
        self.prepare_resident_group_view(group.into(), options)
    }

    #[cfg(target_os = "macos")]
    pub(super) fn prepare_resident_group_view<'g>(
        &mut self,
        group: ResidentGroupView<'g>,
        options: BatchDecodeOptions,
    ) -> Result<PreparedResidentGroup<'g>, Error> {
        let fmt = validate_codec_owned_resident_group(group)?;
        let allocation =
            allocate_codec_owned_group_destination(self.backend_session(), group, fmt)?;
        let plans = self.prepared_group_plans(group, fmt, true)?;
        Ok(PreparedResidentGroup {
            group,
            fmt,
            plans,
            allocation,
            metadata: MetalResidentGroupMetadata::from_view(group, options)?,
            automatic_cpu_workers: super::automatic_cpu_tier1_workers(options),
        })
    }

    #[cfg(target_os = "macos")]
    pub(super) fn prepared_group_plans(
        &mut self,
        group: ResidentGroupView<'_>,
        fmt: PixelFormat,
        asynchronous: bool,
    ) -> Result<GroupPlans, Error> {
        match group.info.color {
            BatchColor::Gray => self.budgeted_gray_group_plans(group, fmt, asynchronous),
            BatchColor::Rgb | BatchColor::Rgba => self.budgeted_color_group_plans(group, fmt),
            _ => Err(Error::capability_rejected(
                j2k_core::CapabilityRejection::unsupported_format(
                    "J2K Metal prepared group received an unknown color contract",
                ),
            )),
        }
    }

    /// Compatible color groups, including `extra`, share one classic Tier-1
    /// dispatch. Budgeted groups decode first, before any other group's
    /// command buffer holds its memory. A session-fatal failure returns `Err`
    /// after retiring every committed group.
    #[cfg(target_os = "macos")]
    pub(super) fn submit_resident_groups(
        &mut self,
        groups: Vec<PreparedResidentGroup<'_>>,
        extra: Vec<crate::engine::ColorGroupSubmission<'_>>,
        allow_automatic_cpu_tier1: bool,
    ) -> Result<ResidentSubmissions, Error> {
        let runtime = self.backend_session().runtime()?;
        let extra_count = extra.len();
        let mut budget =
            crate::batch_allocation::BatchMetadataBudget::new("J2K submitted resident groups");
        let budgeted = self.decode_budgeted_resident_groups(&groups, allow_automatic_cpu_tier1)?;
        let mut color = budget.try_vec(
            extra_count.saturating_add(groups.len()),
            "J2K submitted resident color groups",
        )?;
        color.extend(extra);
        for prepared in &groups {
            if let GroupPlans::Color(plans) = &prepared.plans {
                color.push(crate::engine::ColorGroupSubmission {
                    plans,
                    fmt: prepared.fmt,
                    layout: prepared.group.info.layout,
                    destination: &prepared.allocation.destination,
                    source_indices: Some(prepared.group.source_indices),
                    consumer_ordering:
                        crate::engine::DirectDestinationConsumerOrdering::HostCompletionOnly,
                    automatic_cpu_workers: prepared
                        .automatic_cpu_workers
                        .filter(|_| allow_automatic_cpu_tier1),
                });
            }
        }
        let mut color_results =
            crate::engine::submit_prepared_direct_color_plan_batches_into_groups(&runtime, color)?
                .into_iter();
        let mut extra_results = budget.try_vec(extra_count, "J2K submitted extra color groups")?;
        extra_results.extend(color_results.by_ref().take(extra_count));

        let mut submitted = budget.try_vec(groups.len(), "J2K submitted resident group results")?;
        for (prepared, budgeted) in groups.into_iter().zip(budgeted) {
            let submission = match &prepared.plans {
                GroupPlans::Budgeted(_) => budgeted.unwrap_or(Err(Error::MetalStateInvariant {
                    state: "J2K submitted resident budgeted groups",
                    reason: "a budgeted group was not decoded",
                })),
                GroupPlans::Color(_) => {
                    color_results
                        .next()
                        .unwrap_or(Err(Error::MetalStateInvariant {
                            state: "J2K submitted resident color groups",
                            reason: "multi-group submission returned fewer results than groups",
                        }))
                }
                GroupPlans::Gray(plans) => {
                    crate::engine::submit_prepared_direct_grayscale_plan_batch_into_group(
                        runtime.clone(),
                        plans,
                        prepared.fmt,
                        &prepared.allocation.destination,
                        Some(prepared.group.source_indices),
                        crate::engine::DirectDestinationConsumerOrdering::HostCompletionOnly,
                    )
                }
            };
            match submission {
                Ok(submission) => {
                    self.record_submission();
                    submitted.push(Ok(SubmittedMetalResidentGroup {
                        metadata: prepared.metadata,
                        submission,
                        destination: prepared.allocation.destination,
                        output: prepared.allocation.output,
                        layout: prepared.allocation.layout,
                    }));
                }
                Err(source) if source.session_is_unusable() => return Err(source),
                Err(source) => {
                    submitted.push(Err(MetalBatchGroupError::for_sources(
                        prepared.group.source_indices,
                        source,
                    )));
                }
            }
        }
        Ok((submitted, extra_results))
    }

    /// Decodes the budgeted groups of `groups`, a run at a time, returning
    /// each one's completed submission at its position. A session-fatal
    /// failure returns `Err`; nothing is left in flight.
    #[cfg(target_os = "macos")]
    fn decode_budgeted_resident_groups(
        &self,
        groups: &[PreparedResidentGroup<'_>],
        allow_automatic_cpu_tier1: bool,
    ) -> Result<Vec<Option<Result<crate::engine::SubmittedDirectDestination, Error>>>, Error> {
        let mut budgeted =
            crate::batch_allocation::try_vec(groups.len(), "J2K decoded budgeted resident groups")?;
        for prepared in groups {
            let GroupPlans::Budgeted(plans) = &prepared.plans else {
                budgeted.push(None);
                continue;
            };
            let target = super::budget::BudgetedTarget {
                fmt: prepared.fmt,
                destination: &prepared.allocation.destination,
                consumer_ordering:
                    crate::engine::DirectDestinationConsumerOrdering::HostCompletionOnly,
                automatic_cpu_workers: prepared
                    .automatic_cpu_workers
                    .filter(|_| allow_automatic_cpu_tier1),
            };
            match self.decode_budgeted_group(prepared.group, plans, target) {
                Err(source) if source.session_is_unusable() => return Err(source),
                result => budgeted.push(Some(result)),
            }
        }
        Ok(budgeted)
    }
}
