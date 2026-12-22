// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::metal_types::{CommandBuffer, CommandBufferRef};

use super::super::resident_tier1::{
    J2kResidentClassicTier1DensityReadback, J2kResidentClassicTier1PassPlanReadback,
    J2kResidentClassicTier1SplitTokenBuffers, J2kResidentClassicTier1SymbolPlanReadback,
    J2kResidentClassicTier1TokenEmitReadback,
};
use super::classic_labels::CLASSIC_RESIDENT_PACKETIZATION_LABEL;
use super::{
    dispatch_classic_tier1_arithmetic_pack_profile, dispatch_classic_tier1_density_profile,
    dispatch_classic_tier1_pass_plan_profile, dispatch_classic_tier1_raw_pack_profile,
    dispatch_classic_tier1_split_token_emit_profile, dispatch_classic_tier1_symbol_plan_profile,
    dispatch_classic_tier1_token_emit_profile, finish_resident_encode_split_command_buffer_timed,
    metal_profile_classic_tier1_arithmetic_pack_enabled,
    metal_profile_classic_tier1_density_enabled, metal_profile_classic_tier1_pass_plan_enabled,
    metal_profile_classic_tier1_raw_pack_enabled,
    metal_profile_classic_tier1_split_token_emit_enabled,
    metal_profile_classic_tier1_symbol_plan_enabled,
    metal_profile_classic_tier1_token_emit_enabled, Buffer, Duration, Error,
    J2kClassicEncodeBatchJob, J2kResidentEncodeGpuStage, J2kResidentEncodeGpuStageCommandBuffer,
    MetalRuntime, CLASSIC_TIER1_ARITHMETIC_PACK_LABEL, CLASSIC_TIER1_DENSITY_LABEL,
    CLASSIC_TIER1_PASS_PLAN_LABEL, CLASSIC_TIER1_RAW_PACK_LABEL,
    CLASSIC_TIER1_SPLIT_TOKEN_EMIT_LABEL, CLASSIC_TIER1_SYMBOL_PLAN_LABEL,
    CLASSIC_TIER1_TOKEN_EMIT_LABEL,
};

#[derive(Clone, Copy)]
pub(super) struct ClassicProfileStages {
    pub(super) token_pack_next_label: &'static str,
    after_density: &'static str,
    after_raw_pack: &'static str,
    after_arithmetic_pack: &'static str,
    after_symbol_plan: &'static str,
    after_pass_plan: &'static str,
    after_token_emit: &'static str,
}

pub(super) fn classic_profile_stages_from_env() -> ClassicProfileStages {
    let density = metal_profile_classic_tier1_density_enabled();
    let raw = metal_profile_classic_tier1_raw_pack_enabled();
    let arithmetic = metal_profile_classic_tier1_arithmetic_pack_enabled();
    let pass = metal_profile_classic_tier1_pass_plan_enabled();
    let symbol = metal_profile_classic_tier1_symbol_plan_enabled();
    let token = metal_profile_classic_tier1_token_emit_enabled();
    let split = metal_profile_classic_tier1_split_token_emit_enabled();
    let after_token_emit = if split {
        CLASSIC_TIER1_SPLIT_TOKEN_EMIT_LABEL
    } else {
        CLASSIC_RESIDENT_PACKETIZATION_LABEL
    };
    let after_pass_plan = if token {
        CLASSIC_TIER1_TOKEN_EMIT_LABEL
    } else {
        after_token_emit
    };
    let after_symbol_plan = if pass {
        CLASSIC_TIER1_PASS_PLAN_LABEL
    } else {
        after_pass_plan
    };
    // Pass-plan is labelled on the transition from symbol-plan.
    let after_arithmetic_pack = if symbol {
        CLASSIC_TIER1_SYMBOL_PLAN_LABEL
    } else {
        after_pass_plan
    };
    let after_raw_pack = if arithmetic {
        CLASSIC_TIER1_ARITHMETIC_PACK_LABEL
    } else {
        after_arithmetic_pack
    };
    let after_density = if raw {
        CLASSIC_TIER1_RAW_PACK_LABEL
    } else {
        after_raw_pack
    };
    let token_pack_next_label = if density {
        CLASSIC_TIER1_DENSITY_LABEL
    } else {
        after_density
    };
    ClassicProfileStages {
        token_pack_next_label,
        after_density,
        after_raw_pack,
        after_arithmetic_pack,
        after_symbol_plan,
        after_pass_plan,
        after_token_emit,
    }
}

pub(super) struct ClassicTier1ProfileResult {
    pub(super) command_buffer: CommandBuffer,
    pub(super) classic_tier1_density_readback: Option<J2kResidentClassicTier1DensityReadback>,
    pub(super) classic_tier1_raw_pack_buffer: Option<Buffer>,
    pub(super) classic_tier1_arithmetic_pack_buffer: Option<Buffer>,
    pub(super) classic_tier1_symbol_plan_readback:
        Option<J2kResidentClassicTier1SymbolPlanReadback>,
    pub(super) classic_tier1_pass_plan_readback: Option<J2kResidentClassicTier1PassPlanReadback>,
    pub(super) classic_tier1_token_emit_readback: Option<J2kResidentClassicTier1TokenEmitReadback>,
    pub(super) classic_tier1_split_token_emit_readback:
        Option<J2kResidentClassicTier1SplitTokenBuffers>,
}

pub(super) struct ClassicTier1ProfileRequest<'a> {
    pub(super) runtime: &'a MetalRuntime,
    pub(super) command_buffer: CommandBuffer,
    pub(super) coefficient_buffer: &'a Buffer,
    pub(super) tier1_job_buffer: &'a Buffer,
    pub(super) tier1_jobs: &'a [J2kClassicEncodeBatchJob],
    pub(super) tier1_job_count: u32,
    pub(super) tier1_output_capacity_total: usize,
    pub(super) classic_gpu_token_pack_readback: Option<J2kResidentClassicTier1TokenEmitReadback>,
    pub(super) profile_stages: bool,
    pub(super) stages: ClassicProfileStages,
    pub(super) gpu_stage_command_buffers: &'a mut Vec<J2kResidentEncodeGpuStageCommandBuffer>,
    pub(super) classic_command_buffer_commit_duration: &'a mut Duration,
}

impl ClassicTier1ProfileRequest<'_> {
    fn run_stage<T>(
        mut self,
        stage: J2kResidentEncodeGpuStage,
        next_label: &'static str,
        dispatch: impl FnOnce(
            &MetalRuntime,
            &CommandBufferRef,
            &Buffer,
            &Buffer,
            &[J2kClassicEncodeBatchJob],
        ) -> Result<Option<T>, Error>,
    ) -> Result<(Self, Option<T>), Error> {
        if self.tier1_job_count == 0 {
            return Ok((self, None));
        }
        let output = dispatch(
            self.runtime,
            &self.command_buffer,
            self.coefficient_buffer,
            self.tier1_job_buffer,
            self.tier1_jobs,
        )?;
        if output.is_some() {
            self.command_buffer = finish_resident_encode_split_command_buffer_timed(
                self.command_buffer,
                self.runtime,
                stage,
                next_label,
                self.gpu_stage_command_buffers,
                self.profile_stages,
                self.classic_command_buffer_commit_duration,
            )?;
        }
        Ok((self, output))
    }
}

pub(super) fn dispatch_classic_tier1_profiles(
    request: ClassicTier1ProfileRequest<'_>,
) -> Result<ClassicTier1ProfileResult, Error> {
    use J2kResidentEncodeGpuStage as Stage;
    let stages = request.stages;
    let capacity = request.tier1_output_capacity_total;
    let (request, classic_tier1_density_readback) = request.run_stage(
        Stage::ClassicTier1Density,
        stages.after_density,
        dispatch_classic_tier1_density_profile,
    )?;
    let (request, classic_tier1_raw_pack_buffer) = request.run_stage(
        Stage::ClassicTier1RawPack,
        stages.after_raw_pack,
        |runtime, command, coefficients, jobs_buffer, jobs| {
            dispatch_classic_tier1_raw_pack_profile(
                runtime,
                command,
                coefficients,
                jobs_buffer,
                jobs,
                capacity,
            )
        },
    )?;
    let (request, classic_tier1_arithmetic_pack_buffer) = request.run_stage(
        Stage::ClassicTier1ArithmeticPack,
        stages.after_arithmetic_pack,
        |runtime, command, coefficients, jobs_buffer, jobs| {
            dispatch_classic_tier1_arithmetic_pack_profile(
                runtime,
                command,
                coefficients,
                jobs_buffer,
                jobs,
                capacity,
            )
        },
    )?;
    let (request, classic_tier1_symbol_plan_readback) = request.run_stage(
        Stage::ClassicTier1SymbolPlan,
        stages.after_symbol_plan,
        dispatch_classic_tier1_symbol_plan_profile,
    )?;
    let (mut request, classic_tier1_pass_plan_readback) = request.run_stage(
        Stage::ClassicTier1PassPlan,
        stages.after_pass_plan,
        dispatch_classic_tier1_pass_plan_profile,
    )?;
    let (request, classic_tier1_token_emit_readback) =
        if let Some(readback) = request.classic_gpu_token_pack_readback.take() {
            (request, Some(readback))
        } else {
            request.run_stage(
                Stage::ClassicTier1TokenEmit,
                stages.after_token_emit,
                dispatch_classic_tier1_token_emit_profile,
            )?
        };
    let (request, classic_tier1_split_token_emit_readback) = request.run_stage(
        Stage::ClassicTier1SplitTokenEmit,
        CLASSIC_RESIDENT_PACKETIZATION_LABEL,
        dispatch_classic_tier1_split_token_emit_profile,
    )?;
    Ok(ClassicTier1ProfileResult {
        command_buffer: request.command_buffer,
        classic_tier1_density_readback,
        classic_tier1_raw_pack_buffer,
        classic_tier1_arithmetic_pack_buffer,
        classic_tier1_symbol_plan_readback,
        classic_tier1_pass_plan_readback,
        classic_tier1_token_emit_readback,
        classic_tier1_split_token_emit_readback,
    })
}
