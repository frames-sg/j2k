// SPDX-License-Identifier: MIT OR Apache-2.0

use super::super::{
    checked_element_product, checked_host_byte_sum, checked_host_bytes,
    CudaHtj2kCompactEncodedCodeBlock, CudaHtj2kEncodedCodeBlock, CudaTranscodeError,
    DctGridI16ToHtj2k97CodeBlockJob, DctGridToHtj2k97CodeBlockJob, EncodedHtJ2kCodeBlock,
    PreencodedHtj2k97CodeBlock, PreencodedHtj2k97CompactCodeBlock,
    PreencodedHtj2k97CompactComponent, PreencodedHtj2k97CompactResolution,
    PreencodedHtj2k97CompactSubband, PreencodedHtj2k97Component, PreencodedHtj2k97Resolution,
    PreencodedHtj2k97Subband,
};
use super::planning::{
    reserve_component_assembly_budget, ResidentMetadataBudget, ResidentSubbandEncodePlan,
};
use super::to_u32;

pub(in crate::cuda) trait Htj2k97ComponentJob {
    fn x_rsiz(&self) -> u8;
    fn y_rsiz(&self) -> u8;
}

impl Htj2k97ComponentJob for DctGridToHtj2k97CodeBlockJob<'_> {
    fn x_rsiz(&self) -> u8 {
        self.x_rsiz
    }

    fn y_rsiz(&self) -> u8 {
        self.y_rsiz
    }
}

impl Htj2k97ComponentJob for DctGridI16ToHtj2k97CodeBlockJob<'_> {
    fn x_rsiz(&self) -> u8 {
        self.x_rsiz
    }

    fn y_rsiz(&self) -> u8 {
        self.y_rsiz
    }
}

pub(in crate::cuda) fn assemble_preencoded_components<J: Htj2k97ComponentJob>(
    jobs: &[J],
    base_resolution_bands: Vec<PreencodedHtj2k97Subband>,
    horizontal_detail_bands: Vec<PreencodedHtj2k97Subband>,
    vertical_detail_bands: Vec<PreencodedHtj2k97Subband>,
    diagonal_detail_bands: Vec<PreencodedHtj2k97Subband>,
) -> Result<Vec<PreencodedHtj2k97Component>, CudaTranscodeError> {
    let mut budget = ResidentMetadataBudget::new("CUDA resident aggregate metadata");
    account_preencoded_subband_sources(
        &mut budget,
        [
            &base_resolution_bands,
            &horizontal_detail_bands,
            &vertical_detail_bands,
            &diagonal_detail_bands,
        ],
    )?;
    assemble_preencoded_components_with_budget(
        jobs,
        base_resolution_bands,
        horizontal_detail_bands,
        vertical_detail_bands,
        diagonal_detail_bands,
        &mut budget,
    )
}

macro_rules! define_component_assembly {
    (
        $function:ident, $component:ident, $resolution:ident, $subband:ident,
        $count_error:literal, $budget_phase:literal, $components_phase:literal,
        $low_phase:literal, $high_phase:literal, $resolutions_phase:literal
    ) => {
        pub(super) fn $function<J: Htj2k97ComponentJob>(
            jobs: &[J],
            base_resolution_bands: Vec<$subband>,
            horizontal_detail_bands: Vec<$subband>,
            vertical_detail_bands: Vec<$subband>,
            diagonal_detail_bands: Vec<$subband>,
            budget: &mut ResidentMetadataBudget,
        ) -> Result<Vec<$component>, CudaTranscodeError> {
            if [
                base_resolution_bands.len(),
                horizontal_detail_bands.len(),
                vertical_detail_bands.len(),
                diagonal_detail_bands.len(),
            ]
            .into_iter()
            .any(|count| count != jobs.len())
            {
                return Err(CudaTranscodeError::Kernel($count_error));
            }
            reserve_component_assembly_budget::<$component, $resolution, $subband>(
                budget,
                jobs.len(),
                $budget_phase,
            )?;
            let mut components =
                budget.try_vec_with_capacity_named(jobs.len(), $components_phase)?;
            for ((((job, base), horizontal), vertical), diagonal) in jobs
                .iter()
                .zip(base_resolution_bands)
                .zip(horizontal_detail_bands)
                .zip(vertical_detail_bands)
                .zip(diagonal_detail_bands)
            {
                let low_resolution = $resolution {
                    subbands: budget.try_vec_from_array_named([base], $low_phase)?,
                };
                let high_resolution = $resolution {
                    subbands: budget
                        .try_vec_from_array_named([horizontal, vertical, diagonal], $high_phase)?,
                };
                components.push($component {
                    x_rsiz: job.x_rsiz(),
                    y_rsiz: job.y_rsiz(),
                    resolutions: budget.try_vec_from_array_named(
                        [low_resolution, high_resolution],
                        $resolutions_phase,
                    )?,
                });
            }
            Ok(components)
        }
    };
}

define_component_assembly!(
    assemble_preencoded_components_with_budget,
    PreencodedHtj2k97Component,
    PreencodedHtj2k97Resolution,
    PreencodedHtj2k97Subband,
    "CUDA resident HTJ2K component assembly count mismatch",
    "CUDA resident component assembly metadata",
    "CUDA resident preencoded components",
    "CUDA resident LL resolution subbands",
    "CUDA resident high-frequency resolution subbands",
    "CUDA resident component resolutions"
);

pub(in crate::cuda) fn assemble_compact_preencoded_components<J: Htj2k97ComponentJob>(
    jobs: &[J],
    payload: &Vec<u8>,
    base_resolution_bands: Vec<PreencodedHtj2k97CompactSubband>,
    horizontal_detail_bands: Vec<PreencodedHtj2k97CompactSubband>,
    vertical_detail_bands: Vec<PreencodedHtj2k97CompactSubband>,
    diagonal_detail_bands: Vec<PreencodedHtj2k97CompactSubband>,
) -> Result<Vec<PreencodedHtj2k97CompactComponent>, CudaTranscodeError> {
    let mut budget = ResidentMetadataBudget::new("CUDA compact resident aggregate metadata");
    budget.account_vec(payload)?;
    account_compact_subband_sources(
        &mut budget,
        [
            &base_resolution_bands,
            &horizontal_detail_bands,
            &vertical_detail_bands,
            &diagonal_detail_bands,
        ],
    )?;
    assemble_compact_preencoded_components_with_budget(
        jobs,
        base_resolution_bands,
        horizontal_detail_bands,
        vertical_detail_bands,
        diagonal_detail_bands,
        &mut budget,
    )
}

define_component_assembly!(
    assemble_compact_preencoded_components_with_budget,
    PreencodedHtj2k97CompactComponent,
    PreencodedHtj2k97CompactResolution,
    PreencodedHtj2k97CompactSubband,
    "CUDA resident HTJ2K compact component assembly count mismatch",
    "CUDA compact resident component assembly metadata",
    "CUDA resident compact preencoded components",
    "CUDA compact resident LL resolution subbands",
    "CUDA compact resident high-frequency resolution subbands",
    "CUDA compact resident component resolutions"
);

pub(super) fn split_resident_subband_blocks(
    plan: &ResidentSubbandEncodePlan<'_>,
    item_count: usize,
    encoded_blocks: &mut impl Iterator<Item = CudaHtj2kEncodedCodeBlock>,
    budget: &mut ResidentMetadataBudget,
) -> Result<Vec<PreencodedHtj2k97Subband>, CudaTranscodeError> {
    split_resident_blocks(
        plan,
        item_count,
        encoded_blocks,
        budget,
        SplitLabels::standard(),
        |encoded, width, height, budget| {
            let (data, cleanup_length, refinement_length, num_coding_passes, num_zero_bitplanes) =
                encoded.into_parts();
            budget.account_vec(&data)?;
            Ok(PreencodedHtj2k97CodeBlock {
                width,
                height,
                encoded: EncodedHtJ2kCodeBlock {
                    data,
                    cleanup_length,
                    refinement_length,
                    num_coding_passes,
                    num_zero_bitplanes,
                },
            })
        },
        |plan, code_blocks, x, y| PreencodedHtj2k97Subband {
            sub_band_type: plan.sub_band_type,
            num_cbs_x: x,
            num_cbs_y: y,
            total_bitplanes: plan.total_bitplanes,
            code_blocks,
        },
    )
}

pub(super) fn split_resident_compact_subband_blocks(
    plan: &ResidentSubbandEncodePlan<'_>,
    item_count: usize,
    encoded_blocks: &mut impl Iterator<Item = CudaHtj2kCompactEncodedCodeBlock>,
    budget: &mut ResidentMetadataBudget,
) -> Result<Vec<PreencodedHtj2k97CompactSubband>, CudaTranscodeError> {
    split_resident_blocks(
        plan,
        item_count,
        encoded_blocks,
        budget,
        SplitLabels::compact(),
        |encoded, width, height, _| {
            let (
                payload_range,
                cleanup_length,
                refinement_length,
                num_coding_passes,
                num_zero_bitplanes,
            ) = encoded.into_parts();
            Ok(PreencodedHtj2k97CompactCodeBlock {
                width,
                height,
                payload_range,
                cleanup_length,
                refinement_length,
                num_coding_passes,
                num_zero_bitplanes,
            })
        },
        |plan, code_blocks, x, y| PreencodedHtj2k97CompactSubband {
            sub_band_type: plan.sub_band_type,
            num_cbs_x: x,
            num_cbs_y: y,
            total_bitplanes: plan.total_bitplanes,
            code_blocks,
        },
    )
}

#[derive(Clone, Copy)]
struct SplitLabels {
    count_overflow: &'static str,
    metadata: &'static str,
    subbands: &'static str,
    shape_mismatch: &'static str,
    output_mismatch: &'static str,
}

impl SplitLabels {
    const fn standard() -> Self {
        Self {
            count_overflow: "CUDA resident HTJ2K code-block count overflow",
            metadata: "CUDA resident HTJ2K code-block metadata",
            subbands: "CUDA resident HTJ2K subbands",
            shape_mismatch: "CUDA resident HTJ2K shape count mismatch",
            output_mismatch: "CUDA resident HTJ2K output count mismatch",
        }
    }

    const fn compact() -> Self {
        Self {
            count_overflow: "CUDA resident HTJ2K compact code-block count overflow",
            metadata: "CUDA compact resident HTJ2K code-block metadata",
            subbands: "CUDA compact resident HTJ2K subbands",
            shape_mismatch: "CUDA resident HTJ2K compact shape count mismatch",
            output_mismatch: "CUDA resident HTJ2K compact output count mismatch",
        }
    }
}

fn split_resident_blocks<Input, Block, Subband>(
    plan: &ResidentSubbandEncodePlan<'_>,
    item_count: usize,
    encoded_blocks: &mut impl Iterator<Item = Input>,
    budget: &mut ResidentMetadataBudget,
    labels: SplitLabels,
    convert: impl Fn(Input, u32, u32, &mut ResidentMetadataBudget) -> Result<Block, CudaTranscodeError>,
    make_subband: impl Fn(&ResidentSubbandEncodePlan<'_>, Vec<Block>, u32, u32) -> Subband,
) -> Result<Vec<Subband>, CudaTranscodeError> {
    let blocks_per_item = plan
        .num_cbs_x
        .checked_mul(plan.num_cbs_y)
        .ok_or(CudaTranscodeError::Kernel(labels.count_overflow))?;
    preflight_split_metadata::<Subband, Block>(
        budget,
        item_count,
        blocks_per_item,
        labels.metadata,
    )?;
    let mut shape_index = 0usize;
    let mut subbands = budget.try_vec_with_capacity_named(item_count, labels.subbands)?;
    for _ in 0..item_count {
        let mut blocks = budget.try_vec_with_capacity_named(blocks_per_item, labels.metadata)?;
        for _ in 0..blocks_per_item {
            let (width, height) = *plan
                .shapes
                .get(shape_index)
                .ok_or(CudaTranscodeError::Kernel(labels.shape_mismatch))?;
            shape_index = shape_index.saturating_add(1);
            let encoded = encoded_blocks
                .next()
                .ok_or(CudaTranscodeError::Kernel(labels.output_mismatch))?;
            blocks.push(convert(encoded, width, height, budget)?);
        }
        subbands.push(make_subband(
            plan,
            blocks,
            to_u32(plan.num_cbs_x)?,
            to_u32(plan.num_cbs_y)?,
        ));
    }
    if shape_index != plan.shapes.len() {
        return Err(CudaTranscodeError::Kernel(labels.shape_mismatch));
    }
    Ok(subbands)
}

fn account_preencoded_subband_sources(
    budget: &mut ResidentMetadataBudget,
    sources: [&Vec<PreencodedHtj2k97Subband>; 4],
) -> Result<(), CudaTranscodeError> {
    for subbands in sources {
        budget.account_vec(subbands)?;
        for subband in subbands {
            budget.account_vec(&subband.code_blocks)?;
            for block in &subband.code_blocks {
                budget.account_vec(&block.encoded.data)?;
            }
        }
    }
    Ok(())
}

fn preflight_split_metadata<Subband, CodeBlock>(
    budget: &ResidentMetadataBudget,
    item_count: usize,
    blocks_per_item: usize,
    what: &'static str,
) -> Result<(), CudaTranscodeError> {
    let block_count = checked_element_product(&[item_count, blocks_per_item], what)?;
    let additional = checked_host_byte_sum(
        &[
            checked_host_bytes::<Subband>(item_count, what)?,
            checked_host_bytes::<CodeBlock>(block_count, what)?,
        ],
        what,
    )?;
    Ok(budget.preflight_bytes(additional)?)
}

fn account_compact_subband_sources(
    budget: &mut ResidentMetadataBudget,
    sources: [&Vec<PreencodedHtj2k97CompactSubband>; 4],
) -> Result<(), CudaTranscodeError> {
    for subbands in sources {
        budget.account_vec(subbands)?;
        for subband in subbands {
            budget.account_vec(&subband.code_blocks)?;
        }
    }
    Ok(())
}
