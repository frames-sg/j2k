// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

macro_rules! test_atomic_counter {
    ($counter:ident, $reset:ident, $load:ident) => {
        static $counter: AtomicUsize = AtomicUsize::new(0);

        pub(crate) fn $reset() {
            $counter.store(0, Ordering::Relaxed);
        }

        pub(crate) fn $load() -> usize {
            $counter.load(Ordering::Relaxed)
        }
    };
}

test_atomic_counter!(
    HT_BATCH_COEFFICIENT_COPY_BLITS,
    reset_ht_batch_coefficient_copy_blits_for_test,
    ht_batch_coefficient_copy_blits_for_test
);
test_atomic_counter!(
    HYBRID_STACKED_COMPONENT_BATCHES,
    reset_hybrid_stacked_component_batches_for_test,
    hybrid_stacked_component_batches_for_test
);
test_atomic_counter!(
    HYBRID_REPEATED_OUTPUT_BLITS,
    reset_hybrid_repeated_output_blits_for_test,
    hybrid_repeated_output_blits_for_test
);
test_atomic_counter!(
    HYBRID_CPU_DECODE_WORKER_INITS,
    reset_hybrid_cpu_decode_worker_inits_for_test,
    hybrid_cpu_decode_worker_inits_for_test
);
test_atomic_counter!(
    HYBRID_CPU_DECODE_INPUTS,
    reset_hybrid_cpu_decode_inputs_for_test,
    hybrid_cpu_decode_inputs_for_test
);
test_atomic_counter!(
    FLATTENED_HYBRID_CPU_DECODE_BATCHES,
    reset_flattened_hybrid_cpu_decode_batches_for_test,
    flattened_hybrid_cpu_decode_batches_for_test
);
std::thread_local! {
    static STACKED_COMPONENT_BATCHES: Cell<usize> = const { Cell::new(0) };
    static RESIDENT_GPU_TIMESTAMP_QUERIES: Cell<usize> = const { Cell::new(0) };
    static RESIDENT_CODESTREAM_COMMAND_BUFFER_WAITS: Cell<usize> = const { Cell::new(0) };
    static DIRECT_TIER1_INPUT_BUFFER_PREPARES: Cell<usize> = const { Cell::new(0) };
    static DIRECT_TIER1_INPUT_BUFFER_RUNTIME: Cell<usize> = const { Cell::new(0) };
    static HYBRID_CPU_DECODE_INPUTS_FOR_THREAD: Cell<usize> = const { Cell::new(0) };
    static LOSSLESS_DEINTERLEAVE_RCT_FUSED_DISPATCHES: Cell<usize> = const { Cell::new(0) };
    static CLASSIC_GPU_TOKEN_PACK_DISPATCHES: Cell<usize> = const { Cell::new(0) };
    static CLASSIC_SPLIT_MQ_BYTE_GPU_TOKEN_PACK_DISPATCHES: Cell<usize> = const { Cell::new(0) };
    static HT_IMMUTABLE_PAYLOAD_UPLOADS: Cell<usize> = const { Cell::new(0) };
    static HT_IMMUTABLE_JOB_UPLOADS: Cell<usize> = const { Cell::new(0) };
    static METAL_COMMAND_BUFFERS: Cell<usize> = const { Cell::new(0) };
    static RETIRED_TIER1_STATUS_CHECKS: Cell<usize> = const { Cell::new(0) };
    static PEAK_DIRECT_COMMAND_BUFFER_BYTES: Cell<usize> = const { Cell::new(0) };
    static METAL_COMPUTE_ENCODERS: Cell<usize> = const { Cell::new(0) };
    static DIRECT_DESTINATION_EVENT_ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    static DIRECT_DESTINATION_EVENT_SIGNALS: Cell<usize> = const { Cell::new(0) };
    static DIRECT_DESTINATION_EVENT_WAITS: Cell<usize> = const { Cell::new(0) };
    static SHARED_CLASSIC_TIER1_PASSES: Cell<usize> = const { Cell::new(0) };
    static FUSED_IDWT_STORES: Cell<usize> = const { Cell::new(0) };
    static CLASSIC_TIER1_RUNS: Cell<usize> = const { Cell::new(0) };
    /// Per-buffer byte limit for classic Tier-1 runs; zero keeps the device's.
    static CLASSIC_TIER1_BUFFER_LIMIT: Cell<usize> = const { Cell::new(0) };
}

pub(crate) fn reset_classic_tier1_runs_for_test() {
    CLASSIC_TIER1_RUNS.with(|count| count.set(0));
}

pub(crate) fn classic_tier1_runs_for_test() -> usize {
    CLASSIC_TIER1_RUNS.with(Cell::get)
}

pub(crate) fn record_classic_tier1_run() {
    CLASSIC_TIER1_RUNS.with(|count| count.set(count.get().saturating_add(1)));
}

/// Overrides this thread's classic Tier-1 buffer limit; zero restores it.
pub(crate) fn set_classic_tier1_buffer_limit_for_test(limit: usize) {
    CLASSIC_TIER1_BUFFER_LIMIT.with(|slot| slot.set(limit));
}

pub(crate) fn classic_tier1_buffer_limit_for_test() -> Option<usize> {
    let limit = CLASSIC_TIER1_BUFFER_LIMIT.with(Cell::get);
    (limit != 0).then_some(limit)
}

pub(crate) fn reset_shared_classic_tier1_passes_for_test() {
    SHARED_CLASSIC_TIER1_PASSES.with(|count| count.set(0));
}

pub(crate) fn shared_classic_tier1_passes_for_test() -> usize {
    SHARED_CLASSIC_TIER1_PASSES.with(Cell::get)
}

pub(crate) fn record_shared_classic_tier1_pass() {
    SHARED_CLASSIC_TIER1_PASSES.with(|count| count.set(count.get().saturating_add(1)));
}

pub(crate) fn reset_direct_destination_event_bridge_for_test() {
    DIRECT_DESTINATION_EVENT_ALLOCATIONS.with(|count| count.set(0));
    DIRECT_DESTINATION_EVENT_SIGNALS.with(|count| count.set(0));
    DIRECT_DESTINATION_EVENT_WAITS.with(|count| count.set(0));
}

pub(crate) fn direct_destination_event_bridge_for_test() -> (usize, usize, usize) {
    (
        DIRECT_DESTINATION_EVENT_ALLOCATIONS.with(Cell::get),
        DIRECT_DESTINATION_EVENT_SIGNALS.with(Cell::get),
        DIRECT_DESTINATION_EVENT_WAITS.with(Cell::get),
    )
}

pub(crate) fn record_direct_destination_event_allocation() {
    DIRECT_DESTINATION_EVENT_ALLOCATIONS.with(|count| count.set(count.get().saturating_add(1)));
}

pub(crate) fn record_direct_destination_event_signal() {
    DIRECT_DESTINATION_EVENT_SIGNALS.with(|count| count.set(count.get().saturating_add(1)));
}

pub(crate) fn record_direct_destination_event_wait() {
    DIRECT_DESTINATION_EVENT_WAITS.with(|count| count.set(count.get().saturating_add(1)));
}

pub(crate) fn reset_fused_idwt_stores_for_test() {
    FUSED_IDWT_STORES.with(|count| count.set(0));
}

pub(crate) fn fused_idwt_stores_for_test() -> usize {
    FUSED_IDWT_STORES.with(Cell::get)
}

pub(crate) fn record_fused_idwt_store() {
    FUSED_IDWT_STORES.with(|count| count.set(count.get().saturating_add(1)));
}

pub(crate) fn reset_metal_command_buffers_for_test() {
    METAL_COMMAND_BUFFERS.with(|count| count.set(0));
}

pub(crate) fn metal_command_buffers_for_test() -> usize {
    METAL_COMMAND_BUFFERS.with(Cell::get)
}

pub(crate) fn record_metal_command_buffer() {
    METAL_COMMAND_BUFFERS.with(|count| count.set(count.get().saturating_add(1)));
}

/// Resets the count of direct-route Tier-1 status checks retired on this
/// thread, one per Tier-1 dispatch group a direct decode completed.
pub(crate) fn reset_retired_tier1_status_checks_for_test() {
    RETIRED_TIER1_STATUS_CHECKS.with(|count| count.set(0));
}

pub(crate) fn retired_tier1_status_checks_for_test() -> usize {
    RETIRED_TIER1_STATUS_CHECKS.with(Cell::get)
}

pub(crate) fn record_retired_tier1_status_check() {
    RETIRED_TIER1_STATUS_CHECKS.with(|count| count.set(count.get().saturating_add(1)));
}

/// Resets the largest device byte count a direct decode command buffer on
/// this thread held when it was committed.
pub(crate) fn reset_peak_direct_command_buffer_bytes_for_test() {
    PEAK_DIRECT_COMMAND_BUFFER_BYTES.with(|peak| peak.set(0));
}

pub(crate) fn peak_direct_command_buffer_bytes_for_test() -> usize {
    PEAK_DIRECT_COMMAND_BUFFER_BYTES.with(Cell::get)
}

/// Records the device bytes a direct decode command buffer holds: every
/// distinct buffer it retains, scratch it returns to the pool, and Tier-1
/// status, counted once each.
pub(crate) fn record_direct_command_buffer_bytes<'a>(
    buffers: impl IntoIterator<Item = &'a crate::metal_types::Buffer>,
) {
    use crate::metal_types::prelude::*;

    let mut seen = std::collections::HashSet::new();
    let bytes = buffers
        .into_iter()
        .filter(|buffer| seen.insert(objc2::rc::Retained::as_ptr(buffer)))
        .map(|buffer| buffer.length())
        .sum::<usize>();
    PEAK_DIRECT_COMMAND_BUFFER_BYTES.with(|peak| peak.set(peak.get().max(bytes)));
}

pub(crate) fn reset_metal_compute_encoders_for_test() {
    METAL_COMPUTE_ENCODERS.with(|count| count.set(0));
}

pub(crate) fn metal_compute_encoders_for_test() -> usize {
    METAL_COMPUTE_ENCODERS.with(Cell::get)
}

pub(crate) fn record_metal_compute_encoder() {
    METAL_COMPUTE_ENCODERS.with(|count| count.set(count.get().saturating_add(1)));
}

pub(crate) fn reset_ht_immutable_payload_uploads_for_test() {
    HT_IMMUTABLE_PAYLOAD_UPLOADS.with(|uploads| uploads.set(0));
}

pub(crate) fn ht_immutable_payload_uploads_for_test() -> usize {
    HT_IMMUTABLE_PAYLOAD_UPLOADS.with(Cell::get)
}

pub(crate) fn reset_ht_immutable_job_uploads_for_test() {
    HT_IMMUTABLE_JOB_UPLOADS.with(|uploads| uploads.set(0));
}

pub(crate) fn ht_immutable_job_uploads_for_test() -> usize {
    HT_IMMUTABLE_JOB_UPLOADS.with(Cell::get)
}

pub(crate) fn reset_stacked_component_batches_for_test() {
    STACKED_COMPONENT_BATCHES.with(|counter| counter.set(0));
}

pub(crate) fn stacked_component_batches_for_test() -> usize {
    STACKED_COMPONENT_BATCHES.with(Cell::get)
}

pub(crate) fn record_stacked_component_batch() {
    STACKED_COMPONENT_BATCHES.with(|counter| counter.set(counter.get().saturating_add(1)));
}

pub(crate) fn reset_resident_gpu_timestamp_queries_for_test() {
    RESIDENT_GPU_TIMESTAMP_QUERIES.with(|queries| queries.set(0));
}

pub(crate) fn resident_gpu_timestamp_queries_for_test() -> usize {
    RESIDENT_GPU_TIMESTAMP_QUERIES.with(Cell::get)
}

pub(crate) fn record_resident_gpu_timestamp_query() {
    RESIDENT_GPU_TIMESTAMP_QUERIES.with(|queries| queries.set(queries.get() + 1));
}

pub(crate) fn reset_resident_codestream_command_buffer_waits_for_test() {
    RESIDENT_CODESTREAM_COMMAND_BUFFER_WAITS.with(|waits| waits.set(0));
}

pub(crate) fn resident_codestream_command_buffer_waits_for_test() -> usize {
    RESIDENT_CODESTREAM_COMMAND_BUFFER_WAITS.with(Cell::get)
}

pub(crate) fn record_resident_codestream_command_buffer_wait() {
    RESIDENT_CODESTREAM_COMMAND_BUFFER_WAITS.with(|waits| waits.set(waits.get() + 1));
}

pub(crate) fn reset_direct_tier1_input_buffer_prepares_for_test() {
    DIRECT_TIER1_INPUT_BUFFER_PREPARES.with(|counter| counter.set(0));
    DIRECT_TIER1_INPUT_BUFFER_RUNTIME.with(|identity| identity.set(0));
}

pub(crate) fn direct_tier1_input_buffer_prepares_for_test() -> usize {
    DIRECT_TIER1_INPUT_BUFFER_PREPARES.with(Cell::get)
}

pub(crate) fn direct_tier1_input_buffer_runtime_for_test() -> usize {
    DIRECT_TIER1_INPUT_BUFFER_RUNTIME.with(Cell::get)
}

pub(crate) fn record_direct_tier1_input_buffer_prepare(_runtime: &super::MetalRuntime) {
    DIRECT_TIER1_INPUT_BUFFER_PREPARES.with(|counter| counter.set(counter.get() + 1));
}

pub(crate) fn record_direct_tier1_input_buffer_runtime(runtime: &super::MetalRuntime) {
    DIRECT_TIER1_INPUT_BUFFER_RUNTIME.with(|identity| {
        identity.set(std::ptr::from_ref(runtime).addr());
    });
}

pub(crate) fn reset_thread_hybrid_cpu_decode_inputs_for_test() {
    HYBRID_CPU_DECODE_INPUTS_FOR_THREAD.with(|counter| counter.set(0));
}

pub(crate) fn thread_hybrid_cpu_decode_inputs_for_test() -> usize {
    HYBRID_CPU_DECODE_INPUTS_FOR_THREAD.with(Cell::get)
}

pub(crate) fn reset_lossless_deinterleave_rct_fused_dispatches_for_test() {
    LOSSLESS_DEINTERLEAVE_RCT_FUSED_DISPATCHES.with(|dispatches| dispatches.set(0));
}

pub(crate) fn lossless_deinterleave_rct_fused_dispatches_for_test() -> usize {
    LOSSLESS_DEINTERLEAVE_RCT_FUSED_DISPATCHES.with(Cell::get)
}

pub(crate) fn record_lossless_deinterleave_rct_fused_dispatch() {
    LOSSLESS_DEINTERLEAVE_RCT_FUSED_DISPATCHES
        .with(|dispatches| dispatches.set(dispatches.get().saturating_add(1)));
}

pub(crate) fn reset_classic_gpu_token_pack_dispatches_for_test() {
    CLASSIC_GPU_TOKEN_PACK_DISPATCHES.with(|dispatches| dispatches.set(0));
}

pub(crate) fn classic_gpu_token_pack_dispatches_for_test() -> usize {
    CLASSIC_GPU_TOKEN_PACK_DISPATCHES.with(Cell::get)
}

pub(crate) fn record_classic_gpu_token_pack_dispatch() {
    CLASSIC_GPU_TOKEN_PACK_DISPATCHES
        .with(|dispatches| dispatches.set(dispatches.get().saturating_add(1)));
}

pub(crate) fn reset_classic_split_mq_byte_gpu_token_pack_dispatches_for_test() {
    CLASSIC_SPLIT_MQ_BYTE_GPU_TOKEN_PACK_DISPATCHES.with(|dispatches| dispatches.set(0));
}

pub(crate) fn classic_split_mq_byte_gpu_token_pack_dispatches_for_test() -> usize {
    CLASSIC_SPLIT_MQ_BYTE_GPU_TOKEN_PACK_DISPATCHES.with(Cell::get)
}

pub(crate) fn record_classic_split_mq_byte_gpu_token_pack_dispatch() {
    CLASSIC_SPLIT_MQ_BYTE_GPU_TOKEN_PACK_DISPATCHES
        .with(|dispatches| dispatches.set(dispatches.get().saturating_add(1)));
}

pub(crate) fn record_ht_batch_coefficient_copy_blit() {
    HT_BATCH_COEFFICIENT_COPY_BLITS.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn record_hybrid_stacked_component_batch() {
    HYBRID_STACKED_COMPONENT_BATCHES.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn record_hybrid_repeated_output_blit() {
    HYBRID_REPEATED_OUTPUT_BLITS.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn record_hybrid_cpu_decode_worker_init() {
    HYBRID_CPU_DECODE_WORKER_INITS.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn record_hybrid_cpu_decode_inputs(count: usize) {
    HYBRID_CPU_DECODE_INPUTS.fetch_add(count, Ordering::Relaxed);
    HYBRID_CPU_DECODE_INPUTS_FOR_THREAD
        .with(|counter| counter.set(counter.get().saturating_add(count)));
}

pub(crate) fn record_flattened_hybrid_cpu_decode_batch() {
    FLATTENED_HYBRID_CPU_DECODE_BATCHES.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn record_ht_immutable_payload_upload() {
    HT_IMMUTABLE_PAYLOAD_UPLOADS.with(|uploads| uploads.set(uploads.get().saturating_add(1)));
}

pub(crate) fn record_ht_immutable_job_upload() {
    HT_IMMUTABLE_JOB_UPLOADS.with(|uploads| uploads.set(uploads.get().saturating_add(1)));
}

std::thread_local! {
    static IDWT97_STAGE_SEQUENCES: Cell<usize> = const { Cell::new(0) };
    static IDWT97_LOGICAL_REQUESTED_POSITIONS: Cell<usize> = const { Cell::new(0) };
    static IDWT97_STAGE_DISPATCHES: Cell<usize> = const { Cell::new(0) };
    static IDWT_HOST_OVERWRITTEN_OUTPUT_UPLOAD_BYTES: Cell<usize> = const { Cell::new(0) };
    static IDWT_HOST_TEMPORARY_READBACK_VEC_ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    static IDWT_HOST_TEMPORARY_READBACK_VEC_BYTES: Cell<usize> = const { Cell::new(0) };
}

pub(crate) fn reset_idwt_host_transfer_counters_for_test() {
    IDWT_HOST_OVERWRITTEN_OUTPUT_UPLOAD_BYTES.set(0);
    IDWT_HOST_TEMPORARY_READBACK_VEC_ALLOCATIONS.set(0);
    IDWT_HOST_TEMPORARY_READBACK_VEC_BYTES.set(0);
}

pub(crate) fn idwt_host_transfer_counters_for_test() -> (usize, usize, usize) {
    (
        IDWT_HOST_OVERWRITTEN_OUTPUT_UPLOAD_BYTES.get(),
        IDWT_HOST_TEMPORARY_READBACK_VEC_ALLOCATIONS.get(),
        IDWT_HOST_TEMPORARY_READBACK_VEC_BYTES.get(),
    )
}

pub(crate) fn record_idwt_host_temporary_readback_vec(bytes: usize) {
    IDWT_HOST_TEMPORARY_READBACK_VEC_ALLOCATIONS.set(
        IDWT_HOST_TEMPORARY_READBACK_VEC_ALLOCATIONS
            .get()
            .saturating_add(1),
    );
    IDWT_HOST_TEMPORARY_READBACK_VEC_BYTES.set(
        IDWT_HOST_TEMPORARY_READBACK_VEC_BYTES
            .get()
            .saturating_add(bytes),
    );
}

pub(crate) fn reset_idwt97_stage_sequences_for_test() {
    IDWT97_STAGE_SEQUENCES.set(0);
}

pub(crate) fn idwt97_stage_sequences_for_test() -> usize {
    IDWT97_STAGE_SEQUENCES.get()
}

pub(crate) fn record_idwt97_stage_sequence() {
    IDWT97_STAGE_SEQUENCES.set(IDWT97_STAGE_SEQUENCES.get() + 1);
}

pub(crate) fn reset_idwt97_logical_dispatches_for_test() {
    IDWT97_LOGICAL_REQUESTED_POSITIONS.set(0);
    IDWT97_STAGE_DISPATCHES.set(0);
}

pub(crate) fn idwt97_logical_dispatches_for_test() -> (usize, usize) {
    (
        IDWT97_LOGICAL_REQUESTED_POSITIONS.get(),
        IDWT97_STAGE_DISPATCHES.get(),
    )
}

pub(crate) fn record_idwt97_logical_dispatch(grid: (u32, u32, u32)) {
    let positions = (grid.0 as usize)
        .saturating_mul(grid.1 as usize)
        .saturating_mul(grid.2 as usize);
    IDWT97_LOGICAL_REQUESTED_POSITIONS.set(
        IDWT97_LOGICAL_REQUESTED_POSITIONS
            .get()
            .saturating_add(positions),
    );
    IDWT97_STAGE_DISPATCHES.set(IDWT97_STAGE_DISPATCHES.get().saturating_add(1));
}

#[cfg(test)]
static FUSED_2D_IDWT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Images per stacked grayscale submission, overriding the allocation-sized
/// runs when nonzero.
#[cfg(test)]
static STACKED_RUN_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
pub(crate) fn set_stacked_run_len_for_test(len: usize) {
    STACKED_RUN_LEN.store(len, Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn stacked_run_len_for_test() -> Option<usize> {
    let len = STACKED_RUN_LEN.load(Ordering::Relaxed);
    (len != 0).then_some(len)
}

/// Turns the single-pass 5/3 and 9/7 tile kernels off, so
/// `single_image_step_profile` can time the two-pass kernels they replace.
#[cfg(test)]
pub(crate) fn set_fused_2d_idwt_for_test(enabled: bool) {
    FUSED_2D_IDWT.store(enabled, Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn fused_2d_idwt_for_test() -> bool {
    FUSED_2D_IDWT.load(Ordering::Relaxed)
}

/// Step kinds of the single-image grayscale route that
/// `single_image_step_profile` can encode repeatedly.
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(crate) enum SingleStepKind {
    Tier1 = 0,
    Idwt = 1,
    Store = 2,
    /// The HT coefficient arena zero fill inside each Tier-1 group.
    HtZero = 3,
    /// The cooperative HT MEL/VLC kernel inside each Tier-1 group.
    HtVlc = 4,
}

#[cfg(test)]
static SINGLE_STEP_REPEATS: [std::sync::atomic::AtomicU8; 5] = [
    std::sync::atomic::AtomicU8::new(1),
    std::sync::atomic::AtomicU8::new(1),
    std::sync::atomic::AtomicU8::new(1),
    std::sync::atomic::AtomicU8::new(1),
    std::sync::atomic::AtomicU8::new(1),
];

/// Encode every single-image grayscale step of `kind` `repeats` times, so the
/// GPU-time difference attributes that step's cost. Outputs are unchanged:
/// the repeated dispatches recompute the same values.
#[cfg(test)]
pub(crate) fn set_single_step_repeats_for_test(kind: SingleStepKind, repeats: u8) {
    SINGLE_STEP_REPEATS[kind as usize].store(repeats.max(1), Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn single_step_repeats_for_test(kind: SingleStepKind) -> u8 {
    SINGLE_STEP_REPEATS[kind as usize].load(Ordering::Relaxed)
}

/// Last decode stage whose GPU dispatches are encoded, for attributing GPU time
/// by truncation (`decode_stage_profile`). Stages keep their buffers and host
/// bookkeeping; only the dispatches of later stages are skipped, so outputs
/// are meaningless below `Full`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum DecodeStageLimit {
    /// Zero-fill and the HT cleanup MEL/VLC kernel (it writes job status).
    HtVlc,
    /// Adds the HT cleanup `MagSgn` kernel.
    Tier1,
    /// Adds the inverse wavelet transform.
    Idwt,
    /// Adds the inverse color transform and final store.
    Full,
}

static DECODE_STAGE_LIMIT: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(DecodeStageLimit::Full as u8);

pub(crate) fn set_decode_stage_limit_for_test(limit: DecodeStageLimit) {
    DECODE_STAGE_LIMIT.store(limit as u8, Ordering::Relaxed);
}

pub(crate) fn decode_stage_enabled(stage: DecodeStageLimit) -> bool {
    DECODE_STAGE_LIMIT.load(Ordering::Relaxed) >= stage as u8
}

std::thread_local! {
    /// `Some` while `decode_stage_profile` captures direct-destination command
    /// buffers; capture is off otherwise so no test retains their resources.
    static DIRECT_DESTINATION_COMMAND_BUFFERS: std::cell::RefCell<Option<Vec<crate::metal_types::CommandBuffer>>> =
        const { std::cell::RefCell::new(None) };
}

pub(crate) fn record_direct_destination_command_buffer(
    command_buffer: &crate::metal_types::CommandBuffer,
) {
    DIRECT_DESTINATION_COMMAND_BUFFERS.with(|buffers| {
        if let Some(buffers) = buffers.borrow_mut().as_mut() {
            buffers.push(command_buffer.clone());
        }
    });
}

pub(crate) fn begin_direct_destination_capture_for_test() {
    DIRECT_DESTINATION_COMMAND_BUFFERS.with(|buffers| *buffers.borrow_mut() = Some(Vec::new()));
}

pub(crate) fn end_direct_destination_capture_for_test() -> Vec<crate::metal_types::CommandBuffer> {
    DIRECT_DESTINATION_COMMAND_BUFFERS
        .with(|buffers| buffers.borrow_mut().take().unwrap_or_default())
}

/// Forces the per-image 9/7 IDWT route for batches, for same-process A/B
/// probes.
static PER_IMAGE_IDWT_FORCED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

pub(crate) fn force_per_image_idwt_for_test(forced: bool) {
    PER_IMAGE_IDWT_FORCED.store(forced, Ordering::Relaxed);
}

pub(crate) fn per_image_idwt_forced() -> bool {
    PER_IMAGE_IDWT_FORCED.load(Ordering::Relaxed)
}
