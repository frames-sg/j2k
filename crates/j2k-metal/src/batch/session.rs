// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{
    cell::{Cell, RefCell},
    sync::{Arc, Condvar, Mutex, MutexGuard},
    time::{Duration, Instant},
};

use j2k_core::{BackendRequest, DeviceSubmission, PixelFormat};
use j2k_metal_support::{CompletionSlot, CompletionSlots};

use crate::{profile, Error, MetalBackendSession, MetalSession, Surface};

use super::execute::process_batch;
use super::heuristics::group_metal_requests;
use super::request::{batch_scheduler_invariant, BatchOp, QueuedRequest};

/// How long a Rayon worker waits, with no other work to run, for another
/// thread's flush to store its request before decoding it on its own.
const WORKER_FLUSH_WAIT: Duration = Duration::from_millis(100);
/// How long such a worker blocks before looking for other work again.
const WORKER_WAIT_SLICE: Duration = Duration::from_millis(1);
/// Most waits on one worker thread that run other Rayon work while they
/// wait. Each can start further tasks on top of itself, so deeper waits only
/// block, which keeps the nesting bounded.
const MAX_YIELDING_WAITS: usize = 4;

thread_local! {
    /// Flushes running on this thread, as (session, flush number).
    static RUNNING_FLUSHES: RefCell<Vec<(usize, u64)>> = const { RefCell::new(Vec::new()) };
    /// Waits on this thread that are running other Rayon work.
    static YIELDING_WAITS: Cell<usize> = const { Cell::new(0) };
}

/// Queued requests and their results.
///
/// A flush decodes requests without holding the session lock: it marks the
/// queued requests it takes with its number, decodes copies of them, and
/// then stores the results and removes them from the queue under the lock.
#[derive(Default)]
pub(crate) struct SessionState {
    pub(crate) submissions: u64,
    pub(super) queued: Vec<QueuedRequest>,
    pub(super) completed: CompletionSlots<Result<Surface, Error>>,
    next_flush: u64,
}

#[derive(Clone)]
pub(crate) struct SharedSession {
    state: Arc<Mutex<SessionState>>,
    /// Signalled whenever a flush stores its results.
    flushed: Arc<Condvar>,
    backend: Option<MetalBackendSession>,
}

impl Default for SharedSession {
    fn default() -> Self {
        Self {
            state: Arc::new(Mutex::new(SessionState::default())),
            flushed: Arc::new(Condvar::new()),
            backend: None,
        }
    }
}

impl SharedSession {
    #[cfg(target_os = "macos")]
    pub(crate) fn with_backend_session(backend: MetalBackendSession) -> Self {
        Self {
            backend: Some(backend),
            ..Self::default()
        }
    }

    pub(crate) fn lock(&self) -> Result<MutexGuard<'_, SessionState>, Error> {
        self.state.lock().map_err(|_| session_poisoned())
    }

    fn wait_for_flush<'a>(
        &self,
        state: MutexGuard<'a, SessionState>,
    ) -> Result<MutexGuard<'a, SessionState>, Error> {
        self.flushed.wait(state).map_err(|_| session_poisoned())
    }

    /// Identifies this session's shared state among the flushes running on
    /// a thread.
    fn id(&self) -> usize {
        Arc::as_ptr(&self.state).addr()
    }

    /// Whether `flush` of this session is running on this thread, beneath
    /// the caller.
    fn flush_runs_on_this_thread(&self, flush: u64) -> bool {
        let id = self.id();
        RUNNING_FLUSHES.with(|running| running.borrow().contains(&(id, flush)))
    }

    pub(crate) fn backend_session(&self) -> Option<&MetalBackendSession> {
        self.backend.as_ref()
    }
}

/// Pending surface decode submitted through [`MetalSession`](crate::MetalSession).
pub struct MetalSubmission {
    session: SharedSession,
    pub(super) slot: Option<usize>,
}

#[doc(hidden)]
impl DeviceSubmission for MetalSubmission {
    type Output = Surface;
    type Error = Error;

    /// Returns this request's surface, decoding every queued request first
    /// if it has not been decoded yet.
    ///
    /// Decoding runs without the session lock, so other threads, and Rayon
    /// tasks the decode's own parallel work runs on this thread, can queue,
    /// drop and wait on submissions meanwhile. A thread waiting for a
    /// request another flush has taken waits until that flush stores it.
    /// On a Rayon worker that flush may be suspended beneath the waiting
    /// task on the same thread, so the worker decodes the request on its own
    /// at once when the flush runs on its thread, and otherwise runs other
    /// work or waits briefly, decoding on its own only after
    /// [`WORKER_FLUSH_WAIT`] without the result.
    fn wait(mut self) -> Result<Self::Output, Self::Error> {
        let slot = self.slot.take().ok_or(Error::MetalStateInvariant {
            state: "J2K Metal submission",
            reason: "submission slot was already consumed",
        })?;
        let shared = &self.session;
        let on_worker = rayon::current_thread_index().is_some();
        let mut worker_wait = WorkerWait::default();
        let mut state = shared.lock()?;
        loop {
            if state.completed.get(slot).is_some_and(Option::is_some) {
                return take_surface(&mut state, slot);
            }
            let Some(position) = state
                .queued
                .iter()
                .position(|request| request.output_slot == slot)
            else {
                return take_surface(&mut state, slot);
            };
            let Some(taken_by) = state.queued[position].flush else {
                let Some((flush, requests)) = take_for_flush(&mut state) else {
                    continue;
                };
                drop(state);
                let mut guard = FlushGuard::start(shared, flush);
                let outcome = decode_flushed(requests, shared.backend_session());
                // Locked after `guard` so that, should storing the results
                // unwind, the lock is released before the guard takes it.
                let mut locked = shared.lock()?;
                finish_flush(&mut locked, flush, outcome);
                guard.finished = true;
                drop(locked);
                shared.flushed.notify_all();
                state = shared.lock()?;
                continue;
            };
            if !on_worker {
                state = shared.wait_for_flush(state)?;
            } else if shared.flush_runs_on_this_thread(taken_by) || worker_wait.gave_up() {
                // The flush releases the slot whatever happens to this
                // decode, so the slot cannot outlive the submission.
                state.queued[position].abandoned = true;
                let request = state.queued[position].clone();
                drop(state);
                return decode_taken_request_alone(shared, request);
            } else {
                state = worker_wait.wait(shared, state)?;
            }
        }
    }
}

/// A Rayon worker's wait for another thread's flush: it runs other pool
/// work while there is some and otherwise blocks briefly, adding up the time
/// it spent blocked.
#[derive(Default)]
struct WorkerWait {
    blocked: Duration,
}

impl WorkerWait {
    fn gave_up(&self) -> bool {
        let gave_up = self.blocked >= worker_flush_wait();
        #[cfg(all(test, target_os = "macos"))]
        if gave_up {
            test_hooks::WORKER_GAVE_UP.set(test_hooks::WORKER_GAVE_UP.get() + 1);
        }
        gave_up
    }

    fn wait<'a>(
        &mut self,
        shared: &'a SharedSession,
        state: MutexGuard<'a, SessionState>,
    ) -> Result<MutexGuard<'a, SessionState>, Error> {
        let depth = YIELDING_WAITS.get();
        if depth < MAX_YIELDING_WAITS {
            drop(state);
            YIELDING_WAITS.set(depth + 1);
            let restore = YieldingWaitGuard(depth);
            let ran_other_work = matches!(rayon::yield_now(), Some(rayon::Yield::Executed));
            drop(restore);
            let state = shared.lock()?;
            if ran_other_work {
                return Ok(state);
            }
            return self.block(shared, state);
        }
        self.block(shared, state)
    }

    fn block<'a>(
        &mut self,
        shared: &'a SharedSession,
        state: MutexGuard<'a, SessionState>,
    ) -> Result<MutexGuard<'a, SessionState>, Error> {
        let started = Instant::now();
        let (state, _) = shared
            .flushed
            .wait_timeout(state, WORKER_WAIT_SLICE)
            .map_err(|_| session_poisoned())?;
        self.blocked += started.elapsed();
        Ok(state)
    }
}

/// Restores the count of yielding waits on this thread, also on unwind.
struct YieldingWaitGuard(usize);

impl Drop for YieldingWaitGuard {
    fn drop(&mut self) {
        YIELDING_WAITS.set(self.0);
    }
}

#[cfg(not(all(test, target_os = "macos")))]
const fn worker_flush_wait() -> Duration {
    WORKER_FLUSH_WAIT
}

#[cfg(all(test, target_os = "macos"))]
fn worker_flush_wait() -> Duration {
    test_hooks::WORKER_FLUSH_WAIT_OVERRIDE
        .get()
        .unwrap_or(WORKER_FLUSH_WAIT)
}

impl Drop for MetalSubmission {
    fn drop(&mut self) {
        let Some(slot) = self.slot.take() else {
            return;
        };
        let Ok(mut session) = self.session.lock() else {
            return;
        };
        let SessionState {
            queued, completed, ..
        } = &mut *session;
        if let Some(request) = queued
            .iter_mut()
            .find(|request| request.output_slot == slot && request.flush.is_some())
        {
            // The flush that took it releases the slot when it finishes.
            request.abandoned = true;
            return;
        }
        completed.cancel(queued, slot, |request| request.output_slot);
    }
}

pub(crate) fn queue_tile_request(
    session: &mut MetalSession,
    input: &[u8],
    fmt: PixelFormat,
    backend: BackendRequest,
    op: BatchOp,
) -> Result<MetalSubmission, Error> {
    queue_tile_request_shared(session, Arc::<[u8]>::from(input), fmt, backend, op)
}

pub(crate) fn queue_tile_request_shared(
    session: &mut MetalSession,
    input: Arc<[u8]>,
    fmt: PixelFormat,
    backend: BackendRequest,
    op: BatchOp,
) -> Result<MetalSubmission, Error> {
    queue_tile_request_shared_with_retained(session, input, fmt, backend, op, 0)
}

pub(crate) fn queue_tile_request_shared_with_retained(
    session: &mut MetalSession,
    input: Arc<[u8]>,
    fmt: PixelFormat,
    backend: BackendRequest,
    op: BatchOp,
    retained_submission_capacity: usize,
) -> Result<MetalSubmission, Error> {
    let mut state = session.shared.lock()?;
    reserve_queue_metadata(&mut state, retained_submission_capacity)?;
    let slot = state
        .completed
        .allocate()
        .ok_or_else(|| batch_scheduler_invariant("completion slot capacity was not reserved"))?;
    state
        .queued
        .push(QueuedRequest::new(input, fmt, backend, op, slot));
    drop(state);
    Ok(MetalSubmission {
        session: session.shared.clone(),
        slot: Some(slot),
    })
}

fn reserve_queue_metadata(
    state: &mut SessionState,
    retained_submission_capacity: usize,
) -> Result<(), Error> {
    use crate::batch_allocation::{BatchMetadataBudget, BatchMetadataRequest};

    let grows_queued = state.queued.len() == state.queued.capacity();
    let grows_completed =
        !state.completed.can_reuse() && state.completed.len() == state.completed.capacity();
    let next_capacity = |len: usize, capacity: usize| {
        len.checked_add(1)
            .and_then(|required| capacity.checked_mul(2).map(|doubled| doubled.max(required)))
            .ok_or(j2k_core::BatchInfrastructureError::AllocationTooLarge {
                what: "J2K Metal queued request state",
                requested: usize::MAX,
                cap: j2k_core::DEFAULT_MAX_HOST_ALLOCATION_BYTES,
            })
    };
    let queued_capacity = if grows_queued {
        next_capacity(state.queued.len(), state.queued.capacity())?
    } else {
        0
    };
    let completed_capacity = if grows_completed {
        next_capacity(state.completed.len(), state.completed.capacity())?
    } else {
        0
    };
    let mut budget = BatchMetadataBudget::new("J2K Metal queued request state");
    budget.account_capacity::<MetalSubmission>(retained_submission_capacity)?;
    budget.account_capacity::<QueuedRequest>(state.queued.capacity())?;
    budget
        .account_capacity::<CompletionSlot<Result<Surface, Error>>>(state.completed.capacity())?;
    // Old storage stays live until both replacements fit, including their
    // allocator-reported capacities. A refusal leaves the session untouched.
    budget.preflight(&[
        BatchMetadataRequest::of::<QueuedRequest>(queued_capacity),
        BatchMetadataRequest::of::<CompletionSlot<Result<Surface, Error>>>(completed_capacity),
    ])?;
    let queued = grows_queued
        .then(|| budget.try_vec::<QueuedRequest>(queued_capacity, "J2K Metal queued requests"))
        .transpose()?;
    let completed = grows_completed
        .then(|| {
            budget.try_vec::<CompletionSlot<Result<Surface, Error>>>(
                completed_capacity,
                "J2K Metal queued completion slots",
            )
        })
        .transpose()?;

    if let Some(completed) = completed {
        if !state.completed.replace_storage(completed) {
            return Err(batch_scheduler_invariant(
                "replacement completion capacity is too small",
            ));
        }
    }
    if let Some(mut queued) = queued {
        queued.append(&mut state.queued);
        state.queued = queued;
    }
    Ok(())
}

/// Marks every queued request no flush has taken as taken by a new flush and
/// returns that flush's number with copies of the requests. When the copies
/// cannot be allocated, the requests complete with that error instead and
/// this returns `None`.
fn take_for_flush(state: &mut SessionState) -> Option<(u64, Vec<QueuedRequest>)> {
    let pending = state
        .queued
        .iter()
        .filter(|request| request.flush.is_none())
        .count();
    let mut budget =
        crate::batch_allocation::BatchMetadataBudget::new("J2K Metal flushed requests");
    let mut requests = match budget.try_vec(pending, "J2K Metal flushed request copies") {
        Ok(requests) => requests,
        Err(error) => {
            let error = Error::from(error);
            let SessionState {
                queued, completed, ..
            } = state;
            queued.retain(|request| {
                if request.flush.is_some() {
                    return true;
                }
                if let Some(result) = completed.get_mut(request.output_slot) {
                    *result = Some(Err(error.clone()));
                }
                false
            });
            return None;
        }
    };
    let flush = state.next_flush;
    state.next_flush = state.next_flush.wrapping_add(1);
    for request in state
        .queued
        .iter_mut()
        .filter(|request| request.flush.is_none())
    {
        request.flush = Some(flush);
        requests.push(request.clone());
    }
    Some((flush, requests))
}

/// Stores a finished flush's results and removes its requests from the
/// queue, releasing the slots of abandoned ones.
fn finish_flush(state: &mut SessionState, flush: u64, outcome: Result<BatchCompletions, Error>) {
    let mut outcome = outcome;
    if let Ok(completions) = &outcome {
        state.submissions = state.submissions.saturating_add(completions.submissions);
    }
    let SessionState {
        queued, completed, ..
    } = state;
    queued.retain(|request| {
        if request.flush != Some(flush) {
            return true;
        }
        let slot = request.output_slot;
        if request.abandoned {
            completed.release(slot);
            return false;
        }
        let result = match &mut outcome {
            Ok(completions) => completions.completed.take(slot),
            Err(error) => Err(error.clone()),
        };
        if let Some(entry) = completed.get_mut(slot) {
            if entry.is_none() {
                *entry = Some(result);
            }
        }
        false
    });
}

/// Marks a flush as running on this thread while it decodes, and completes
/// its requests with an error if it unwinds before storing its results, so
/// threads waiting for them do not wait forever.
struct FlushGuard<'a> {
    session: &'a SharedSession,
    flush: u64,
    finished: bool,
}

impl<'a> FlushGuard<'a> {
    fn start(session: &'a SharedSession, flush: u64) -> Self {
        let id = session.id();
        RUNNING_FLUSHES.with(|running| running.borrow_mut().push((id, flush)));
        Self {
            session,
            flush,
            finished: false,
        }
    }
}

impl Drop for FlushGuard<'_> {
    fn drop(&mut self) {
        let entry = (self.session.id(), self.flush);
        let _ = RUNNING_FLUSHES.try_with(|running| {
            let mut running = running.borrow_mut();
            if let Some(position) = running.iter().rposition(|running| *running == entry) {
                running.remove(position);
            }
        });
        if self.finished {
            return;
        }
        if let Ok(mut state) = self.session.lock() {
            finish_flush(
                &mut state,
                self.flush,
                Err(Error::MetalStateInvariant {
                    state: "J2K Metal batch flush",
                    reason: "the flush ended without storing its results",
                }),
            );
        }
        self.session.flushed.notify_all();
    }
}

/// Decodes `request` on its own and returns that result. The flush that
/// took the request has already been told to release its slot.
fn decode_taken_request_alone(
    shared: &SharedSession,
    request: QueuedRequest,
) -> Result<Surface, Error> {
    let slot = request.output_slot;
    #[cfg(all(test, target_os = "macos"))]
    test_hooks::inject_alone_fault()?;
    let mut requests =
        crate::batch_allocation::BatchMetadataBudget::new("J2K Metal flushed requests")
            .try_vec(1, "J2K Metal request decoded alone")?;
    requests.push(request);
    let mut completions = decode_flushed(requests, shared.backend_session())?;
    let mut state = shared.lock()?;
    state.submissions = state.submissions.saturating_add(completions.submissions);
    drop(state);
    completions.completed.take(slot)
}

/// Groups and decodes flushed requests without the session lock.
fn decode_flushed(
    requests: Vec<QueuedRequest>,
    backend: Option<&MetalBackendSession>,
) -> Result<BatchCompletions, Error> {
    let mut completions = BatchCompletions::try_for_requests(&requests)?;
    let profile_enabled = profile::metal_profile_stages_enabled();
    let request_count = requests.len();
    let group_started = profile::profile_now(profile_enabled);
    let batches = group_metal_requests(requests)?;
    if profile_enabled {
        profile::emit_metal_batch_profile_row(
            "decode",
            &profile::MetalBatchProfileRow {
                slice: "decode_batch",
                stage: "group",
                pipeline: "metal_cpu_hybrid",
                processor: "scheduler",
                route: "all",
                backend: profile::MetalBatchProfileValue::Mixed,
                fmt: profile::MetalBatchProfileValue::Mixed,
                request_count,
                output_count: batches.len(),
                elapsed_us: profile::elapsed_us(group_started),
                outcome: "grouped",
            },
        );
    }

    for batch in batches {
        process_batch(&mut completions, batch, backend);
    }
    Ok(completions)
}

/// The results of one flush's requests and the device submissions it made.
pub(super) struct BatchCompletions {
    pub(super) submissions: u64,
    pub(super) completed: FlushedOutputs,
}

impl BatchCompletions {
    pub(super) fn try_for_requests(requests: &[QueuedRequest]) -> Result<Self, Error> {
        let mut budget =
            crate::batch_allocation::BatchMetadataBudget::new("J2K Metal flushed outputs");
        let mut slots = budget.try_vec(requests.len(), "J2K Metal flushed output slots")?;
        slots.extend(requests.iter().map(|request| request.output_slot));
        slots.sort_unstable();
        let results = budget.try_filled(requests.len(), None, "J2K Metal flushed results")?;
        Ok(Self {
            submissions: 0,
            completed: FlushedOutputs { slots, results },
        })
    }
}

/// One flush's results, indexed by output slot like the session's
/// completion slots.
pub(super) struct FlushedOutputs {
    /// Output slots in ascending order.
    slots: Vec<usize>,
    results: Vec<Option<Result<Surface, Error>>>,
}

impl FlushedOutputs {
    fn position(&self, slot: usize) -> Option<usize> {
        self.slots.binary_search(&slot).ok()
    }

    pub(super) fn get(&self, slot: usize) -> Option<&Option<Result<Surface, Error>>> {
        self.position(slot).map(|position| &self.results[position])
    }

    #[cfg(test)]
    pub(super) fn iter(&self) -> impl Iterator<Item = &Option<Result<Surface, Error>>> {
        self.results.iter()
    }

    /// Stores `slot`'s result. Every request a flush decodes has its output
    /// slot here; if one didn't, nothing is stored and that slot's waiter
    /// gets the missing-surface error from [`Self::take`].
    pub(super) fn set(&mut self, slot: usize, result: Result<Surface, Error>) {
        if let Some(position) = self.position(slot) {
            self.results[position] = Some(result);
        }
    }

    /// Takes `slot`'s result, or an error if the flush produced none.
    fn take(&mut self, slot: usize) -> Result<Surface, Error> {
        self.position(slot)
            .and_then(|position| self.results[position].take())
            .unwrap_or_else(|| {
                Err(Error::MetalKernel {
                    message: format!("missing flushed J2K Metal surface for slot {slot}"),
                })
            })
    }
}

const fn session_poisoned() -> Error {
    Error::MetalStatePoisoned {
        state: "J2K Metal session",
    }
}

fn take_surface(session: &mut SessionState, slot: usize) -> Result<Surface, Error> {
    session
        .completed
        .release(slot)
        .flatten()
        .ok_or_else(|| Error::MetalKernel {
            message: format!("missing queued J2K Metal surface for slot {slot}"),
        })?
}

/// Seams the scheduler tests use to observe and steer a worker's wait.
#[cfg(all(test, target_os = "macos"))]
mod test_hooks {
    use std::{cell::Cell, time::Duration};

    use crate::Error;

    /// A failure to inject into the next request a worker decodes alone.
    #[derive(Clone, Copy, Debug)]
    pub(super) enum AloneFault {
        Error,
        Panic,
    }

    thread_local! {
        pub(super) static WORKER_GAVE_UP: Cell<usize> = const { Cell::new(0) };
        pub(super) static WORKER_FLUSH_WAIT_OVERRIDE: Cell<Option<Duration>> =
            const { Cell::new(None) };
        pub(super) static ALONE_FAULT: Cell<Option<AloneFault>> = const { Cell::new(None) };
    }

    pub(super) fn inject_alone_fault() -> Result<(), Error> {
        match ALONE_FAULT.take() {
            None => Ok(()),
            Some(AloneFault::Error) => Err(Error::MetalStateInvariant {
                state: "J2K Metal scheduler test",
                reason: "injected failure before decoding alone",
            }),
            Some(AloneFault::Panic) => panic!("injected panic while decoding alone"),
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use std::time::Duration;

    use j2k_core::BackendKind;

    use super::*;

    #[test]
    fn a_result_for_a_slot_the_flush_did_not_take_reaches_no_waiter() {
        let mut outputs = FlushedOutputs {
            slots: vec![2, 5],
            results: vec![None, None],
        };
        let decode_error = || Error::MetalKernel {
            message: "decode failed".to_string(),
        };
        outputs.set(5, Err(decode_error()));
        outputs.set(3, Err(decode_error()));

        let taken = outputs
            .take(5)
            .map(|_| ())
            .expect_err("slot 5 holds its result");
        assert_eq!(taken.to_string(), decode_error().to_string());
        let missing = outputs
            .take(3)
            .map(|_| ())
            .expect_err("slot 3 was not taken");
        assert!(missing.to_string().contains("slot 3"), "{missing}");
        let empty = outputs
            .take(2)
            .map(|_| ())
            .expect_err("slot 2 has no result");
        assert!(empty.to_string().contains("slot 2"), "{empty}");
    }

    /// A small grayscale HTJ2K codestream and its pixels.
    fn cpu_codestream(seed: u8) -> (Arc<[u8]>, Vec<u8>) {
        let pixels = (0..64_u8)
            .map(|index| index.wrapping_mul(seed))
            .collect::<Vec<_>>();
        let bytes = j2k_native::encode_htj2k(
            &pixels,
            8,
            8,
            1,
            8,
            false,
            &j2k_native::EncodeOptions {
                reversible: true,
                num_decomposition_levels: 1,
                ..j2k_native::EncodeOptions::default()
            },
        )
        .expect("encode scheduler fixture");
        (Arc::from(bytes), pixels)
    }

    fn queue_cpu(session: &mut MetalSession, input: Arc<[u8]>) -> MetalSubmission {
        queue_tile_request_shared(
            session,
            input,
            PixelFormat::Gray8,
            BackendRequest::Cpu,
            BatchOp::Full,
        )
        .expect("queue CPU request")
    }

    /// Takes every queued request for a flush the test finishes itself.
    fn start_flush(shared: &SharedSession) -> (u64, Vec<QueuedRequest>) {
        take_for_flush(&mut shared.lock().expect("session state")).expect("flush copies")
    }

    fn finish(shared: &SharedSession, flush: u64, requests: Vec<QueuedRequest>) {
        let outcome = decode_flushed(requests, None);
        finish_flush(&mut shared.lock().expect("session state"), flush, outcome);
        shared.flushed.notify_all();
    }

    fn surface_bytes(surface: &Surface) -> Vec<u8> {
        surface.as_bytes().expect("surface bytes").into_owned()
    }

    #[test]
    fn dropping_a_submission_while_a_flush_decodes_it_releases_its_slot_after_the_flush() {
        let mut session = MetalSession::default();
        let (kept_input, kept_pixels) = cpu_codestream(3);
        let kept = queue_cpu(&mut session, kept_input);
        let dropped = queue_cpu(&mut session, cpu_codestream(5).0);
        let dropped_slot = dropped.slot.expect("dropped slot");
        let (flush, requests) = start_flush(&session.shared);

        drop(dropped);
        {
            let state = session.shared.lock().expect("session state");
            assert_eq!(
                state.queued.len(),
                2,
                "taken requests stay queued until their flush ends"
            );
            assert!(state
                .queued
                .iter()
                .any(|request| request.output_slot == dropped_slot && request.abandoned));
            assert!(
                state.completed.get(dropped_slot).is_some(),
                "the slot stays reserved for the flush"
            );
        }

        finish(&session.shared, flush, requests);
        {
            let state = session.shared.lock().expect("session state");
            assert!(state.queued.is_empty());
            assert!(
                state.completed.get(dropped_slot).is_none(),
                "the flush released the abandoned slot"
            );
        }
        let surface = kept.wait().expect("kept request");
        assert_eq!(surface.backend, BackendKind::Cpu);
        assert_eq!(surface_bytes(&surface), kept_pixels);
        assert!(session
            .shared
            .lock()
            .expect("session state")
            .completed
            .is_empty());
    }

    #[test]
    fn a_plain_thread_waits_for_the_flush_that_took_its_request() {
        let mut session = MetalSession::default();
        let (input, pixels) = cpu_codestream(7);
        let submission = queue_cpu(&mut session, input);
        let (flush, requests) = start_flush(&session.shared);
        let waiter = std::thread::spawn(move || submission.wait());
        std::thread::sleep(Duration::from_millis(100));
        assert!(
            !waiter.is_finished(),
            "the waiter blocks until the flush stores its result"
        );

        finish(&session.shared, flush, requests);
        let surface = waiter
            .join()
            .expect("waiter thread")
            .expect("decoded by the flush");
        assert_eq!(surface_bytes(&surface), pixels);
        assert_eq!(
            session.submissions().expect("submission count"),
            1,
            "the request was decoded once"
        );
    }

    /// Runs `work` on a one-thread Rayon pool whose worker waits up to
    /// `flush_wait` for another thread's flush, with `beneath` marked as a
    /// flush running beneath `work` on that worker. Returns the outcome and
    /// how often the worker gave up waiting.
    fn on_worker<T: Send>(
        shared: &SharedSession,
        beneath: Option<u64>,
        flush_wait: Duration,
        work: impl FnOnce() -> T + Send,
    ) -> (std::thread::Result<T>, usize) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("Rayon pool");
        pool.install(|| {
            test_hooks::WORKER_FLUSH_WAIT_OVERRIDE.set(Some(flush_wait));
            test_hooks::WORKER_GAVE_UP.set(0);
            let entry = beneath.map(|flush| (shared.id(), flush));
            if let Some(entry) = entry {
                RUNNING_FLUSHES.with(|running| running.borrow_mut().push(entry));
            }
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work));
            if entry.is_some() {
                RUNNING_FLUSHES.with(|running| running.borrow_mut().pop());
            }
            (outcome, test_hooks::WORKER_GAVE_UP.get())
        })
    }

    fn is_abandoned(shared: &SharedSession, slot: usize) -> bool {
        shared
            .lock()
            .expect("session state")
            .queued
            .iter()
            .any(|request| request.output_slot == slot && request.abandoned)
    }

    const LONG_WAIT: Duration = Duration::from_secs(30);

    #[test]
    fn a_rayon_worker_above_the_flush_that_took_its_request_decodes_it_at_once() {
        let mut session = MetalSession::default();
        let (input, pixels) = cpu_codestream(9);
        let submission = queue_cpu(&mut session, input);
        let slot = submission.slot.expect("slot");
        let (flush, requests) = start_flush(&session.shared);

        // The flush is suspended beneath the waiting task, so waiting for it
        // would never end.
        let (outcome, gave_up) = on_worker(&session.shared, Some(flush), LONG_WAIT, || {
            submission.wait()
        });
        let surface = outcome.expect("no unwind").expect("decoded on its own");
        assert_eq!(surface_bytes(&surface), pixels);
        assert_eq!(gave_up, 0, "decoded at once, not after waiting");
        assert!(is_abandoned(&session.shared, slot));

        finish(&session.shared, flush, requests);
        let state = session.shared.lock().expect("session state");
        assert!(state.queued.is_empty());
        assert!(
            state.completed.is_empty(),
            "the flush released the slot of the request decoded on its own"
        );
        assert_eq!(state.submissions, 2, "both decodes are counted");
    }

    #[test]
    fn a_rayon_worker_waits_for_a_flush_running_on_another_thread() {
        let mut session = MetalSession::default();
        let (input, pixels) = cpu_codestream(13);
        let submission = queue_cpu(&mut session, input);
        let (flush, requests) = start_flush(&session.shared);
        let shared = session.shared.clone();
        let finisher = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            finish(&shared, flush, requests);
        });

        let (outcome, gave_up) = on_worker(&session.shared, None, LONG_WAIT, || submission.wait());
        finisher.join().expect("finishing thread");
        let surface = outcome.expect("no unwind").expect("decoded by the flush");
        assert_eq!(surface_bytes(&surface), pixels);
        assert_eq!(gave_up, 0);
        let state = session.shared.lock().expect("session state");
        assert_eq!(state.submissions, 1, "the request was decoded once");
        assert!(state.completed.is_empty());
    }

    #[test]
    fn a_rayon_worker_stops_waiting_for_a_flush_that_does_not_finish() {
        let mut session = MetalSession::default();
        let (input, pixels) = cpu_codestream(17);
        let submission = queue_cpu(&mut session, input);
        let slot = submission.slot.expect("slot");
        let (flush, requests) = start_flush(&session.shared);

        // The flush may be suspended under this worker by work the worker
        // ran, which nothing can tell apart from a slow flush.
        let (outcome, gave_up) =
            on_worker(&session.shared, None, Duration::from_millis(20), || {
                submission.wait()
            });
        let surface = outcome.expect("no unwind").expect("decoded on its own");
        assert_eq!(surface_bytes(&surface), pixels);
        assert_eq!(gave_up, 1);
        assert!(is_abandoned(&session.shared, slot));

        finish(&session.shared, flush, requests);
        assert!(session
            .shared
            .lock()
            .expect("session state")
            .completed
            .is_empty());
    }

    #[test]
    fn a_failed_or_unwound_decode_on_a_worker_leaves_its_slot_to_the_flush() {
        for fault in [test_hooks::AloneFault::Error, test_hooks::AloneFault::Panic] {
            let mut session = MetalSession::default();
            let submission = queue_cpu(&mut session, cpu_codestream(19).0);
            let slot = submission.slot.expect("slot");
            let (flush, requests) = start_flush(&session.shared);

            let (outcome, _) = on_worker(&session.shared, Some(flush), LONG_WAIT, || {
                test_hooks::ALONE_FAULT.set(Some(fault));
                submission.wait()
            });
            match (fault, outcome) {
                (test_hooks::AloneFault::Error, Ok(Err(error))) => assert!(matches!(
                    error,
                    Error::MetalStateInvariant {
                        state: "J2K Metal scheduler test",
                        ..
                    }
                )),
                (test_hooks::AloneFault::Panic, Err(_)) => {}
                (fault, _) => panic!("{fault:?} was not reported"),
            }
            assert!(is_abandoned(&session.shared, slot), "{fault:?}");

            finish(&session.shared, flush, requests);
            let state = session.shared.lock().expect("session state");
            assert!(state.queued.is_empty(), "{fault:?}");
            assert!(
                state.completed.is_empty(),
                "{fault:?}: the flush released the slot instead of storing an unowned surface"
            );
        }
    }

    #[test]
    fn a_flush_that_unwinds_completes_its_requests_with_an_error() {
        let mut session = MetalSession::default();
        let submission = queue_cpu(&mut session, cpu_codestream(11).0);
        let (flush, _requests) = start_flush(&session.shared);
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = FlushGuard {
                session: &session.shared,
                flush,
                finished: false,
            };
            panic!("flush unwinds before storing its results");
        }));
        assert!(unwound.is_err());

        let error = submission
            .wait()
            .err()
            .expect("the unwound flush's requests fail");
        assert!(matches!(
            error,
            Error::MetalStateInvariant {
                state: "J2K Metal batch flush",
                ..
            }
        ));
        assert!(session
            .shared
            .lock()
            .expect("session state")
            .completed
            .is_empty());
    }

    #[test]
    fn abandoned_metal_completion_releases_its_device_buffer() {
        if !j2k_test_support::metal_runtime_gate(module_path!()) {
            return;
        }
        let device = j2k_metal_support::system_default_device().expect("required Metal device");
        let shared = SharedSession::default();
        let (submission, weak) = objc2::rc::autoreleasepool(|_| {
            let buffer = j2k_metal_support::checked_shared_buffer(&device, 64)
                .expect("Metal completion buffer");
            let weak = objc2::rc::Weak::from_retained(&buffer);
            let surface = Surface::from_metal_buffer(buffer, (8, 8), PixelFormat::Gray8)
                .expect("completed Metal surface");
            let mut state = shared.lock().expect("completion state");
            state
                .completed
                .try_reserve_slot("test Metal completion")
                .expect("reserve completion");
            let slot = state.completed.allocate().expect("active completion");
            state.completed[slot] = Some(Ok(surface));
            (
                MetalSubmission {
                    session: shared.clone(),
                    slot: Some(slot),
                },
                weak,
            )
        });
        assert!(weak.load().is_some());
        drop(submission);
        assert!(shared
            .lock()
            .expect("released Metal state")
            .completed
            .is_empty());
        assert!(
            weak.load().is_none(),
            "the abandoned completion was the device buffer's last owner"
        );
    }
}
