// SPDX-License-Identifier: MIT OR Apache-2.0

//! Owned-batch lifecycle for reusable native worker state.

use j2k_core::{BatchInfrastructureError, PixelFormat, ScratchPool};

use super::BatchWorker;
use crate::batch::{J2kBatchResultSlot, TileDecodeJob};
use crate::{CpuDecodeParallelism, DecodeSettings, J2kDecoder};

impl BatchWorker {
    pub(crate) fn new_owned(batch_size: usize) -> Self {
        Self::new(super::inner_parallelism_for_batch(batch_size), None)
    }

    /// A panic can interrupt a workspace update. Discard the whole worker;
    /// the scheduler configures its replacement before the next batch.
    pub(in crate::batch) fn reset_after_panic(&mut self) {
        *self = Self::new(CpuDecodeParallelism::Serial, None);
    }

    /// Prepare retained facade context and row scratch for one independent
    /// owned batch job. Nested native parallelism stays disabled unless the
    /// scheduler admitted fewer workers than the host has threads.
    pub(crate) fn prepare_owned_decode(&mut self) -> CpuDecodeParallelism {
        self.ctx
            .set_cpu_decode_parallelism(self.owned_inner_parallelism);
        self.pool.reset();
        self.ctx.cpu_decode_parallelism()
    }

    /// Parallelism of this worker's next decodes, on every route: owned
    /// batch images, offset plans and the free batch functions' tiles.
    pub(crate) fn set_owned_inner_parallelism(&mut self, parallelism: CpuDecodeParallelism) {
        let parallelism = if self.inner_parallel_allowed {
            parallelism
        } else {
            CpuDecodeParallelism::Serial
        };
        self.owned_inner_parallelism = parallelism;
        self.ctx.set_cpu_decode_parallelism(parallelism);
    }

    /// Mark the current claim as one that parallelizes only because it comes
    /// late in the batch (see `J2kDecoder::late_claim_decodes_alone`).
    pub(crate) fn set_tail_claim(&mut self, tail: bool) {
        self.tail_claim = tail;
    }

    /// The leased pool this worker's parallel region decodes run on while it
    /// runs on a spawned thread (see `BatchThreads::inner_pool`).
    pub(crate) fn set_inner_pool(&mut self, pool: Option<std::sync::Arc<rayon::ThreadPool>>) {
        self.inner_pool = pool;
    }

    /// Whether the batch this worker runs in may parallelize inside an
    /// image (see `BatchThreads`); when not, the worker decodes serially
    /// whatever parallelism it is given until this is set again.
    pub(crate) fn allow_inner_parallelism(&mut self, allowed: bool) {
        self.inner_parallel_allowed = allowed;
        if !allowed {
            self.set_owned_inner_parallelism(CpuDecodeParallelism::Serial);
        }
    }

    /// Full-tile jobs for a retained session worker. The native decode
    /// workspace stays with this worker across tiles and calls instead of
    /// being reallocated for every tile.
    pub(crate) fn decode_retained_tile_jobs(
        &mut self,
        jobs: &mut [TileDecodeJob<'_, '_>],
        results: &mut [J2kBatchResultSlot],
        fmt: PixelFormat,
        settings: DecodeSettings,
    ) -> Result<(), BatchInfrastructureError> {
        super::ensure_disjoint_result_slots(jobs.len(), results.len())?;
        let parallelism = self.prepare_owned_decode();
        let tail_claim = self.tail_claim;
        for (job, slot) in jobs.iter_mut().zip(results) {
            let outcome =
                J2kDecoder::new_with_settings(job.input, settings).and_then(|mut decoder| {
                    let parallelism = if tail_claim
                        && parallelism == CpuDecodeParallelism::Auto
                        && decoder.late_claim_decodes_alone(fmt)?
                    {
                        CpuDecodeParallelism::Serial
                    } else {
                        parallelism
                    };
                    decoder.set_cpu_decode_parallelism(parallelism);
                    decoder.decode_into_with_workspace(
                        &mut self.native_workspace,
                        job.out,
                        job.stride,
                        fmt,
                    )
                });
            *slot = Some(super::heap_free_decode_result(outcome));
        }
        Ok(())
    }

    pub(crate) fn take_native_workspace(&mut self) -> j2k_native::DecoderWorkspace {
        core::mem::take(&mut self.native_workspace)
    }

    pub(crate) fn restore_native_workspace(&mut self, workspace: j2k_native::DecoderWorkspace) {
        self.native_workspace = workspace;
    }

    pub(crate) fn retained_native_workspace_bytes(&mut self) -> j2k_native::Result<usize> {
        let context = j2k_native::DecoderContext::from_workspace(self.take_native_workspace());
        let bytes = context.retained_allocation_bytes();
        self.restore_native_workspace(context.into_workspace());
        bytes
    }

    /// Drop optional idle owners before applying a new operation's hard limit.
    pub(crate) fn release_owned_allocations(&mut self) {
        let mut context = j2k_native::DecoderContext::from_workspace(self.take_native_workspace());
        context.release_reusable_allocations();
        self.restore_native_workspace(context.into_workspace());
        self.pool = crate::J2kScratchPool::new();
        self.direct = super::DirectWorkerState::default();
        self.prepared_plan_scratch = j2k_native::J2kDirectCpuScratch::new();
        #[cfg(test)]
        {
            self.prepared_entropy_workspace = j2k_native::J2kDirectCpuEntropyWorkspace::default();
        }
    }

    pub(crate) fn build_prepared_htj2k_plan(
        &mut self,
        image: &j2k_native::Image<'_>,
        output_region: (u32, u32, u32, u32),
        control: j2k_native::DecodeOperationControl,
    ) -> j2k_native::Result<j2k_native::J2kReferencedHtj2kPlan> {
        self.record_preparation_call();
        let workspace = self.take_native_workspace();
        let mut context = j2k_native::DecoderContext::from_workspace(workspace);
        context.set_cpu_decode_parallelism(j2k_native::CpuDecodeParallelism::Serial);
        let result = context.with_operation_control(control, |context| {
            image.build_referenced_htj2k_plan_region_with_context(context, output_region)
        });
        self.restore_native_workspace(context.into_workspace());
        result
    }

    pub(crate) fn build_prepared_classic_plan(
        &mut self,
        image: &j2k_native::Image<'_>,
        output_region: (u32, u32, u32, u32),
        control: j2k_native::DecodeOperationControl,
    ) -> j2k_native::Result<j2k_native::J2kReferencedClassicPlan> {
        self.record_preparation_call();
        let workspace = self.take_native_workspace();
        let mut context = j2k_native::DecoderContext::from_workspace(workspace);
        context.set_cpu_decode_parallelism(j2k_native::CpuDecodeParallelism::Serial);
        let result = context.with_operation_control(control, |context| {
            image.build_referenced_classic_plan_region_with_context(context, output_region)
        });
        self.restore_native_workspace(context.into_workspace());
        result
    }

    fn record_preparation_call(&mut self) {
        if self.preparation_calls != 0 {
            self.preparation_worker_reuses = self.preparation_worker_reuses.saturating_add(1);
        }
        self.preparation_calls = self.preparation_calls.saturating_add(1);
    }

    pub(crate) const fn preparation_calls(&self) -> u64 {
        self.preparation_calls
    }

    pub(crate) const fn preparation_worker_reuses(&self) -> u64 {
        self.preparation_worker_reuses
    }

    pub(crate) fn native_workspace_stats(&self) -> j2k_native::DecoderWorkspaceStats {
        self.native_workspace.stats()
    }

    /// Row-scratch capacity the worker's pool keeps between decodes.
    pub(crate) fn retained_row_scratch_bytes(&self) -> usize {
        self.pool.bytes_allocated()
    }

    pub(crate) fn execute_prepared_htj2k_plan<'scratch>(
        &'scratch mut self,
        plan: &j2k_native::J2kReferencedHtj2kPlan,
        encoded_input: &[u8],
        signed: bool,
    ) -> j2k_native::Result<j2k_native::J2kDirectDecodedComponents<'scratch>> {
        self.prepared_plan_decode_calls = self.prepared_plan_decode_calls.saturating_add(1);
        self.prepare_plan_parallelism();
        j2k_native::execute_referenced_htj2k_plan(
            plan,
            encoded_input,
            signed,
            &mut self.prepared_plan_scratch,
        )
    }

    pub(crate) fn execute_prepared_classic_plan<'scratch>(
        &'scratch mut self,
        plan: &j2k_native::J2kReferencedClassicPlan,
        encoded_input: &[u8],
        signed: bool,
    ) -> j2k_native::Result<j2k_native::J2kDirectDecodedComponents<'scratch>> {
        self.prepared_plan_decode_calls = self.prepared_plan_decode_calls.saturating_add(1);
        self.prepare_plan_parallelism();
        j2k_native::execute_referenced_classic_plan(
            plan,
            encoded_input,
            signed,
            &mut self.prepared_plan_scratch,
        )
    }

    pub(crate) fn execute_prepared_htj2k_native(
        &mut self,
        plan: &j2k_native::J2kReferencedHtj2kPlan,
        encoded_input: &[u8],
        signed: bool,
        planar: bool,
        output: &mut [u8],
    ) -> j2k_native::Result<bool> {
        self.execute_prepared_native_plan(|scratch| {
            j2k_native::execute_referenced_htj2k_native(
                plan,
                encoded_input,
                signed,
                planar,
                output,
                scratch,
            )
        })
    }

    pub(crate) fn execute_prepared_classic_native(
        &mut self,
        plan: &j2k_native::J2kReferencedClassicPlan,
        encoded_input: &[u8],
        signed: bool,
        planar: bool,
        output: &mut [u8],
    ) -> j2k_native::Result<bool> {
        self.execute_prepared_native_plan(|scratch| {
            j2k_native::execute_referenced_classic_native(
                plan,
                encoded_input,
                signed,
                planar,
                output,
                scratch,
            )
        })
    }

    fn execute_prepared_native_plan(
        &mut self,
        execute: impl FnOnce(&mut j2k_native::J2kDirectCpuScratch) -> j2k_native::Result<bool>,
    ) -> j2k_native::Result<bool> {
        self.prepare_plan_parallelism();
        let used = execute(&mut self.prepared_plan_scratch)?;
        if used {
            self.prepared_plan_decode_calls = self.prepared_plan_decode_calls.saturating_add(1);
            self.native_output_plan_decode_calls =
                self.native_output_plan_decode_calls.saturating_add(1);
        }
        Ok(used)
    }

    /// Nested parallelism of the next offset-plan execution: only where the
    /// owned scheduler allowed it for this worker's decodes.
    fn prepare_plan_parallelism(&mut self) {
        let parallel = self.owned_inner_parallelism == CpuDecodeParallelism::Auto;
        #[cfg(test)]
        {
            self.parallel_plan_decode_calls += u64::from(parallel);
        }
        self.prepared_plan_scratch.set_parallel_decode(parallel);
    }

    /// Offset-plan executions with nested parallelism so far.
    #[cfg(test)]
    pub(crate) const fn parallel_plan_decode_calls(&self) -> u64 {
        self.parallel_plan_decode_calls
    }

    pub(crate) const fn prepared_plan_decode_calls(&self) -> u64 {
        self.prepared_plan_decode_calls
    }

    pub(crate) const fn native_output_plan_decode_calls(&self) -> u64 {
        self.native_output_plan_decode_calls
    }

    pub(crate) fn prepared_plan_ht_workspace_bytes(&self) -> usize {
        let bytes = self.prepared_plan_scratch.retained_ht_workspace_bytes();
        #[cfg(test)]
        let bytes = bytes.saturating_add(self.prepared_entropy_workspace.retained_ht_bytes());
        bytes
    }

    pub(crate) fn prepared_plan_classic_workspace_bytes(&self) -> usize {
        let bytes = self
            .prepared_plan_scratch
            .retained_classic_workspace_bytes();
        #[cfg(test)]
        let bytes = bytes.saturating_add(self.prepared_entropy_workspace.retained_classic_bytes());
        bytes
    }
}

#[cfg(test)]
impl BatchWorker {
    pub(crate) fn prepare_staged_htj2k_plan(
        &mut self,
        plan: &j2k_native::J2kReferencedHtj2kPlan,
        image_scratch: &mut j2k_native::J2kDirectCpuScratch,
    ) -> j2k_native::Result<()> {
        self.prepared_plan_decode_calls = self.prepared_plan_decode_calls.saturating_add(1);
        j2k_native::prepare_referenced_htj2k_staged(
            plan,
            image_scratch,
            &mut self.prepared_entropy_workspace,
        )
    }

    pub(crate) fn prepare_staged_classic_plan(
        &mut self,
        plan: &j2k_native::J2kReferencedClassicPlan,
        image_scratch: &mut j2k_native::J2kDirectCpuScratch,
    ) -> j2k_native::Result<()> {
        self.prepared_plan_decode_calls = self.prepared_plan_decode_calls.saturating_add(1);
        j2k_native::prepare_referenced_classic_staged(
            plan,
            image_scratch,
            &mut self.prepared_entropy_workspace,
        )
    }

    pub(crate) fn execute_staged_htj2k_job(
        &mut self,
        plan: &j2k_native::J2kReferencedHtj2kPlan,
        index: j2k_native::J2kDirectCodeBlockIndex,
        payload_arena: &[u8],
        payload: j2k_native::HtCodeBlockPayloadRanges,
        image_scratch: &mut j2k_native::J2kDirectCpuScratch,
    ) -> j2k_native::Result<()> {
        j2k_native::execute_referenced_htj2k_entropy_job(
            plan,
            index,
            payload_arena,
            payload,
            image_scratch,
            &mut self.prepared_entropy_workspace,
        )
    }

    pub(crate) fn prepare_staged_htj2k_entropy_workspace(
        &mut self,
        plan: &j2k_native::J2kReferencedHtj2kPlan,
    ) -> j2k_native::Result<()> {
        j2k_native::prepare_referenced_htj2k_entropy_workspace(
            plan,
            &mut self.prepared_entropy_workspace,
        )
    }

    pub(crate) fn prepare_staged_classic_entropy_workspace(
        &mut self,
        plan: &j2k_native::J2kReferencedClassicPlan,
    ) -> j2k_native::Result<()> {
        j2k_native::prepare_referenced_classic_entropy_workspace(
            plan,
            &mut self.prepared_entropy_workspace,
        )
    }

    pub(crate) fn execute_staged_classic_job(
        &mut self,
        plan: &j2k_native::J2kReferencedClassicPlan,
        index: j2k_native::J2kDirectCodeBlockIndex,
        payload_arena: &[u8],
        payload: j2k_native::J2kCodestreamRange,
        image_scratch: &mut j2k_native::J2kDirectCpuScratch,
    ) -> j2k_native::Result<()> {
        j2k_native::execute_referenced_classic_entropy_job(
            plan,
            index,
            payload_arena,
            payload,
            image_scratch,
            &mut self.prepared_entropy_workspace,
        )
    }
}
