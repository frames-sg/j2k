// SPDX-License-Identifier: MIT OR Apache-2.0

use super::super::{
    checked_element_sum, CudaBufferPool, CudaContext, CudaHtj2k97DeviceCodeblockBands,
    CudaHtj2kCompactEncodedCodeBlock, CudaHtj2kEncodeResources, CudaHtj2kEncodedCodeBlock,
    CudaTranscodeError, Htj2k97CodeBlockOptions, ResidentCompactPreencodedGroups,
    ResidentPreencodedGroups,
};
use super::magnitude::{required_magnitude_bounds_for_groups, required_magnitude_bounds_for_plans};
use super::output::{
    assemble_compact_preencoded_components_with_budget, assemble_preencoded_components_with_budget,
    split_resident_compact_subband_blocks, split_resident_subband_blocks, Htj2k97ComponentJob,
};
use super::planning::{
    build_resident_subband_group_plans, resident_group_block_count, resident_group_targets,
    resident_subband_encode_plans, resident_targets, ResidentDeviceGroup, ResidentMetadataBudget,
    ResidentSubbandEncodePlan, ResidentSubbandGroupPlans,
};
use super::{CompactResidentSubbands, ResidentSubbands};
use j2k_cuda_j2k_engine::{CudaHtj2kCompactEncodedCodeBlocks, CudaHtj2kEncodedCodeBlocks};

trait ResidentEncodedBlock {
    fn magnitude_detail(&self) -> u32;
}

impl ResidentEncodedBlock for CudaHtj2kEncodedCodeBlock {
    fn magnitude_detail(&self) -> u32 {
        self.status().detail
    }
}

impl ResidentEncodedBlock for CudaHtj2kCompactEncodedCodeBlock {
    fn magnitude_detail(&self) -> u32 {
        self.status().detail
    }
}

trait ResidentEncodedBatch {
    type Block: ResidentEncodedBlock;
    type Payload;

    fn code_blocks(&self) -> &[Self::Block];
    fn timings(&self) -> j2k_cuda_j2k_engine::CudaHtj2kEncodeStageTimings;
    fn dispatches(&self) -> usize;
    fn into_parts(self) -> (Self::Payload, Vec<Self::Block>);
    fn account_payload(
        payload: &Self::Payload,
        budget: &mut ResidentMetadataBudget,
    ) -> Result<(), CudaTranscodeError>;
}

impl ResidentEncodedBatch for CudaHtj2kEncodedCodeBlocks {
    type Block = CudaHtj2kEncodedCodeBlock;
    type Payload = ();

    fn code_blocks(&self) -> &[Self::Block] {
        self.code_blocks()
    }
    fn timings(&self) -> j2k_cuda_j2k_engine::CudaHtj2kEncodeStageTimings {
        self.stage_timings()
    }
    fn dispatches(&self) -> usize {
        self.execution().kernel_dispatches()
    }
    fn into_parts(self) -> (Self::Payload, Vec<Self::Block>) {
        ((), self.into_code_blocks())
    }
    fn account_payload(
        _payload: &Self::Payload,
        _: &mut ResidentMetadataBudget,
    ) -> Result<(), CudaTranscodeError> {
        Ok(())
    }
}

type PreparedEncoded<E> = (
    <E as ResidentEncodedBatch>::Payload,
    std::vec::IntoIter<<E as ResidentEncodedBatch>::Block>,
    Vec<u8>,
    j2k_cuda_j2k_engine::CudaHtj2kEncodeStageTimings,
    usize,
);

type PreparedGroupEncoded<E> = (
    <E as ResidentEncodedBatch>::Payload,
    std::vec::IntoIter<<E as ResidentEncodedBatch>::Block>,
    Vec<Vec<u8>>,
    j2k_cuda_j2k_engine::CudaHtj2kEncodeStageTimings,
    usize,
);

type CompletedEncoded<E, S> = (
    <E as ResidentEncodedBatch>::Payload,
    [Vec<S>; 4],
    Vec<u8>,
    j2k_cuda_j2k_engine::CudaHtj2kEncodeStageTimings,
    usize,
);

type CompletedGroupEncoded<E, C> = (
    <E as ResidentEncodedBatch>::Payload,
    Vec<(usize, Vec<C>, Vec<u8>)>,
    j2k_cuda_j2k_engine::CudaHtj2kEncodeStageTimings,
    usize,
);

#[derive(Clone, Copy)]
struct EncodedCompletionLabels {
    count_phase: &'static str,
    block_count_mismatch: &'static str,
    output_count_mismatch: &'static str,
}

#[derive(Clone, Copy)]
struct GroupCompletionLabels {
    output_phase: &'static str,
    block_count_mismatch: &'static str,
    output_count_mismatch: &'static str,
}

impl ResidentEncodedBatch for CudaHtj2kCompactEncodedCodeBlocks {
    type Block = CudaHtj2kCompactEncodedCodeBlock;
    type Payload = Vec<u8>;

    fn code_blocks(&self) -> &[Self::Block] {
        self.code_blocks()
    }
    fn timings(&self) -> j2k_cuda_j2k_engine::CudaHtj2kEncodeStageTimings {
        self.stage_timings()
    }
    fn dispatches(&self) -> usize {
        self.execution().kernel_dispatches()
    }
    fn into_parts(self) -> (Self::Payload, Vec<Self::Block>) {
        self.into_payload_and_code_blocks()
    }
    fn account_payload(
        payload: &Self::Payload,
        budget: &mut ResidentMetadataBudget,
    ) -> Result<(), CudaTranscodeError> {
        budget.account_vec(payload)?;
        Ok(())
    }
}

fn prepare_encoded_subbands<E: ResidentEncodedBatch>(
    encoded: E,
    plans: &[super::planning::ResidentSubbandEncodePlan<'_>; 4],
    item_count: usize,
    budget: &mut ResidentMetadataBudget,
    count_phase: &'static str,
    mismatch: &'static str,
) -> Result<PreparedEncoded<E>, CudaTranscodeError> {
    let expected = checked_element_sum(
        &[
            plans[0].jobs.len(),
            plans[1].jobs.len(),
            plans[2].jobs.len(),
            plans[3].jobs.len(),
        ],
        count_phase,
    )?;
    if encoded.code_blocks().len() != expected {
        return Err(CudaTranscodeError::Kernel(mismatch));
    }
    let required_magnitude_bounds = required_magnitude_bounds_for_plans(
        item_count,
        plans,
        encoded
            .code_blocks()
            .iter()
            .map(ResidentEncodedBlock::magnitude_detail),
        budget,
    )?;
    let timings = encoded.timings();
    let dispatches = encoded.dispatches();
    let (payload, blocks) = encoded.into_parts();
    E::account_payload(&payload, budget)?;
    budget.account_vec(&blocks)?;
    Ok((
        payload,
        blocks.into_iter(),
        required_magnitude_bounds,
        timings,
        dispatches,
    ))
}

fn prepare_group_encoded<E, J>(
    encoded: E,
    groups: &[ResidentSubbandGroupPlans<'_, J>],
    budget: &mut ResidentMetadataBudget,
    mismatch: &'static str,
) -> Result<PreparedGroupEncoded<E>, CudaTranscodeError>
where
    E: ResidentEncodedBatch,
{
    if encoded.code_blocks().len() != resident_group_block_count(groups)? {
        return Err(CudaTranscodeError::Kernel(mismatch));
    }
    let required_magnitude_bounds = required_magnitude_bounds_for_groups(
        groups,
        encoded
            .code_blocks()
            .iter()
            .map(ResidentEncodedBlock::magnitude_detail),
        budget,
    )?;
    let timings = encoded.timings();
    let dispatches = encoded.dispatches();
    let (payload, blocks) = encoded.into_parts();
    E::account_payload(&payload, budget)?;
    budget.account_vec(&blocks)?;
    Ok((
        payload,
        blocks.into_iter(),
        required_magnitude_bounds,
        timings,
        dispatches,
    ))
}

fn complete_encoded_subbands<E, S>(
    encoded: E,
    plans: &[ResidentSubbandEncodePlan<'_>; 4],
    item_count: usize,
    budget: &mut ResidentMetadataBudget,
    split: impl Fn(
        &ResidentSubbandEncodePlan<'_>,
        usize,
        &mut std::vec::IntoIter<E::Block>,
        &mut ResidentMetadataBudget,
    ) -> Result<Vec<S>, CudaTranscodeError>,
    labels: EncodedCompletionLabels,
) -> Result<CompletedEncoded<E, S>, CudaTranscodeError>
where
    E: ResidentEncodedBatch,
{
    let (payload, mut encoded_blocks, required_magnitude_bounds, timings, dispatches) =
        prepare_encoded_subbands(
            encoded,
            plans,
            item_count,
            budget,
            labels.count_phase,
            labels.block_count_mismatch,
        )?;
    let subbands = [
        split(&plans[0], item_count, &mut encoded_blocks, budget)?,
        split(&plans[1], item_count, &mut encoded_blocks, budget)?,
        split(&plans[2], item_count, &mut encoded_blocks, budget)?,
        split(&plans[3], item_count, &mut encoded_blocks, budget)?,
    ];
    if encoded_blocks.next().is_some() {
        return Err(CudaTranscodeError::Kernel(labels.output_count_mismatch));
    }
    Ok((
        payload,
        subbands,
        required_magnitude_bounds,
        timings,
        dispatches,
    ))
}

fn complete_group_encoded<E, J, S, C>(
    encoded: E,
    group_plans: &[ResidentSubbandGroupPlans<'_, J>],
    budget: &mut ResidentMetadataBudget,
    split: impl Fn(
        &ResidentSubbandEncodePlan<'_>,
        usize,
        &mut std::vec::IntoIter<E::Block>,
        &mut ResidentMetadataBudget,
    ) -> Result<Vec<S>, CudaTranscodeError>,
    assemble: impl Fn(
        &[J],
        Vec<S>,
        Vec<S>,
        Vec<S>,
        Vec<S>,
        &mut ResidentMetadataBudget,
    ) -> Result<Vec<C>, CudaTranscodeError>,
    labels: GroupCompletionLabels,
) -> Result<CompletedGroupEncoded<E, C>, CudaTranscodeError>
where
    E: ResidentEncodedBatch,
    J: Htj2k97ComponentJob,
{
    let (payload, mut encoded_blocks, required_magnitude_bounds, timings, dispatches) =
        prepare_group_encoded(encoded, group_plans, budget, labels.block_count_mismatch)?;
    let mut outputs = budget.try_vec_with_capacity_named(group_plans.len(), labels.output_phase)?;
    for (group, required_magnitude_bounds) in group_plans.iter().zip(required_magnitude_bounds) {
        let item_count = group.jobs.len();
        let ll = split(&group.ll, item_count, &mut encoded_blocks, budget)?;
        let hl = split(&group.hl, item_count, &mut encoded_blocks, budget)?;
        let lh = split(&group.lh, item_count, &mut encoded_blocks, budget)?;
        let hh = split(&group.hh, item_count, &mut encoded_blocks, budget)?;
        let components = assemble(group.jobs, ll, hl, lh, hh, budget)?;
        outputs.push((group.group_index, components, required_magnitude_bounds));
    }
    if encoded_blocks.next().is_some() {
        return Err(CudaTranscodeError::Kernel(labels.output_count_mismatch));
    }
    Ok((payload, outputs, timings, dispatches))
}

pub(in crate::cuda) fn encode_resident_subbands(
    context: &CudaContext,
    resources: &CudaHtj2kEncodeResources,
    pool: &CudaBufferPool,
    bands: &CudaHtj2k97DeviceCodeblockBands,
    item_count: usize,
    options: Htj2k97CodeBlockOptions,
) -> Result<ResidentSubbands, CudaTranscodeError> {
    let mut budget = ResidentMetadataBudget::new("CUDA resident aggregate metadata");
    let plans = resident_subband_encode_plans(bands, item_count, options, &mut budget)?;
    let targets = resident_targets(&plans, &mut budget)?;
    let encoded = j2k_cuda_j2k_engine::J2kCudaEngine::new(context)
        .encode_htj2k_codeblocks_multi_resident_with_resources_and_pool_and_live_host_bytes(
            &targets,
            resources,
            pool,
            budget.live_bytes(),
        )
        .map_err(|error| {
            CudaTranscodeError::runtime("CUDA resident multi-input HTJ2K encode", error)
        })?;
    let ((), [ll, hl, lh, hh], required_magnitude_bounds, ht_timings, dispatches) =
        complete_encoded_subbands(
            encoded,
            &plans,
            item_count,
            &mut budget,
            split_resident_subband_blocks,
            EncodedCompletionLabels {
                count_phase: "CUDA resident encoded code-block count",
                block_count_mismatch:
                    "CUDA resident multi-input HTJ2K encode returned wrong block count",
                output_count_mismatch: "CUDA resident multi-input HTJ2K output count mismatch",
            },
        )?;

    Ok((
        ll,
        hl,
        lh,
        hh,
        required_magnitude_bounds,
        ht_timings,
        dispatches,
    ))
}

pub(in crate::cuda) fn encode_resident_compact_subbands(
    context: &CudaContext,
    resources: &CudaHtj2kEncodeResources,
    pool: &CudaBufferPool,
    bands: &CudaHtj2k97DeviceCodeblockBands,
    item_count: usize,
    options: Htj2k97CodeBlockOptions,
) -> Result<CompactResidentSubbands, CudaTranscodeError> {
    let mut budget = ResidentMetadataBudget::new("CUDA compact resident aggregate metadata");
    let plans = resident_subband_encode_plans(bands, item_count, options, &mut budget)?;
    let targets = resident_targets(&plans, &mut budget)?;
    let encoded = j2k_cuda_j2k_engine::J2kCudaEngine::new(context)
        .encode_htj2k_codeblocks_multi_resident_compact_with_resources_and_pool_and_live_host_bytes(
            &targets,
            resources,
            pool,
            budget.live_bytes(),
        )
        .map_err(|error| {
            CudaTranscodeError::runtime("CUDA resident compact multi-input HTJ2K encode", error)
        })?;
    let (payload, [ll, hl, lh, hh], required_magnitude_bounds, ht_timings, dispatches) =
        complete_encoded_subbands(
            encoded,
            &plans,
            item_count,
            &mut budget,
            split_resident_compact_subband_blocks,
            EncodedCompletionLabels {
                count_phase: "CUDA compact resident encoded code-block count",
                block_count_mismatch:
                    "CUDA resident compact multi-input HTJ2K encode returned wrong block count",
                output_count_mismatch:
                    "CUDA resident compact multi-input HTJ2K output count mismatch",
            },
        )?;

    Ok((
        payload,
        ll,
        hl,
        lh,
        hh,
        required_magnitude_bounds,
        ht_timings,
        dispatches,
    ))
}

pub(in crate::cuda) fn device_band_groups_to_preencoded_components<J: Htj2k97ComponentJob>(
    context: &CudaContext,
    resources: &CudaHtj2kEncodeResources,
    pool: &CudaBufferPool,
    groups: &[ResidentDeviceGroup<'_, J>],
    options: Htj2k97CodeBlockOptions,
    live_metadata_bytes: usize,
) -> Result<ResidentPreencodedGroups, CudaTranscodeError> {
    let (group_plans, mut budget) =
        build_resident_subband_group_plans(groups, options, live_metadata_bytes)?;
    let targets = resident_group_targets(&group_plans, &mut budget)?;
    let encoded = j2k_cuda_j2k_engine::J2kCudaEngine::new(context)
        .encode_htj2k_codeblocks_multi_resident_with_resources_and_pool_and_live_host_bytes(
            &targets,
            resources,
            pool,
            budget.live_bytes(),
        )
        .map_err(|error| {
            CudaTranscodeError::runtime("CUDA grouped resident multi-input HTJ2K encode", error)
        })?;
    let ((), outputs, ht_timings, dispatches) = complete_group_encoded(
        encoded,
        &group_plans,
        &mut budget,
        split_resident_subband_blocks,
        assemble_preencoded_components_with_budget,
        GroupCompletionLabels {
            output_phase: "CUDA grouped resident encoded outputs",
            block_count_mismatch:
                "CUDA grouped resident multi-input HTJ2K encode returned wrong block count",
            output_count_mismatch: "CUDA grouped resident multi-input HTJ2K output count mismatch",
        },
    )?;
    Ok((outputs, ht_timings, dispatches))
}

pub(in crate::cuda) fn device_band_groups_to_compact_preencoded_components<
    J: Htj2k97ComponentJob,
>(
    context: &CudaContext,
    resources: &CudaHtj2kEncodeResources,
    pool: &CudaBufferPool,
    groups: &[ResidentDeviceGroup<'_, J>],
    options: Htj2k97CodeBlockOptions,
    live_metadata_bytes: usize,
) -> Result<ResidentCompactPreencodedGroups, CudaTranscodeError> {
    let (group_plans, mut budget) =
        build_resident_subband_group_plans(groups, options, live_metadata_bytes)?;
    let targets = resident_group_targets(&group_plans, &mut budget)?;
    let encoded = j2k_cuda_j2k_engine::J2kCudaEngine::new(context)
        .encode_htj2k_codeblocks_multi_resident_compact_with_resources_and_pool_and_live_host_bytes(
            &targets,
            resources,
            pool,
            budget.live_bytes(),
        )
        .map_err(|error| {
            CudaTranscodeError::runtime(
                "CUDA grouped resident compact multi-input HTJ2K encode",
                error,
            )
        })?;
    complete_group_encoded(
        encoded,
        &group_plans,
        &mut budget,
        split_resident_compact_subband_blocks,
        assemble_compact_preencoded_components_with_budget,
        GroupCompletionLabels {
            output_phase: "CUDA grouped compact resident encoded outputs",
            block_count_mismatch:
                "CUDA grouped resident compact multi-input HTJ2K encode returned wrong block count",
            output_count_mismatch:
                "CUDA grouped resident compact multi-input HTJ2K output count mismatch",
        },
    )
}
