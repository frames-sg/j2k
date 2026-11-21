// SPDX-License-Identifier: MIT OR Apache-2.0

//! Runs a [`MalformedTarget`] on its own thread so a call that never returns
//! can be abandoned: the caller waits with a deadline, and on timeout drops
//! the worker and builds a fresh target on a new thread.

use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    sync::mpsc::{self, Receiver, RecvTimeoutError, Sender},
    thread::JoinHandle,
    time::{Duration, Instant},
};

use super::{harness::TargetFactory, CaseReport, DeviceMemory, MalformedCase};

/// Work sent to the target thread.
pub(super) enum Request {
    Decode(MalformedCase),
    Compare(MalformedCase, CaseReport),
    Health,
    Rebuild,
}

/// The target thread's answer to one [`Request`].
pub(super) enum Reply {
    /// A decode or comparison report, with the session's device memory after
    /// a decode.
    Report(CaseReport, Option<DeviceMemory>),
    /// A health check or rebuild result, with the session's device memory.
    Checked(Result<(), String>, Option<DeviceMemory>),
}

/// Why a request produced no reply.
pub(super) enum Stall {
    /// The request was still running at the deadline.
    Timeout(Duration),
    /// The target thread is gone.
    Gone,
}

/// The caller's handle on one target thread.
pub(super) struct Worker {
    requests: Option<Sender<Request>>,
    /// `Err` carries a panic message or a failed target build.
    replies: Receiver<Result<Reply, String>>,
    thread: Option<JoinHandle<()>>,
}

impl Worker {
    /// Start a thread, build the target there, and wait for it.
    pub(super) fn spawn(factory: &TargetFactory, timeout: Duration) -> Result<Self, String> {
        let (request_tx, request_rx) = mpsc::channel();
        let (reply_tx, reply_rx) = mpsc::channel();
        let factory = TargetFactory::clone(factory);
        let thread = std::thread::Builder::new()
            .name("j2k-malformed-target".to_string())
            .spawn(move || serve(&factory, &request_rx, &reply_tx))
            .map_err(|error| format!("spawn target thread: {error}"))?;
        let worker = Self {
            requests: Some(request_tx),
            replies: reply_rx,
            thread: Some(thread),
        };
        match worker.replies.recv_timeout(timeout) {
            Ok(Ok(_)) => Ok(worker),
            Ok(Err(detail)) => Err(format!("build target: {detail}")),
            Err(RecvTimeoutError::Timeout) => {
                worker.abandon();
                Err(format!(
                    "building the target took longer than {}s",
                    timeout.as_secs()
                ))
            }
            Err(RecvTimeoutError::Disconnected) => {
                Err("target thread exited while building the target".to_string())
            }
        }
    }

    /// Send `request` and wait up to `timeout` for the reply.
    pub(super) fn call(
        &self,
        request: Request,
        timeout: Duration,
    ) -> Result<Result<Reply, String>, Stall> {
        let started = Instant::now();
        let sent = self
            .requests
            .as_ref()
            .is_some_and(|requests| requests.send(request).is_ok());
        if !sent {
            return Err(Stall::Gone);
        }
        match self.replies.recv_timeout(timeout) {
            Ok(reply) => Ok(reply),
            Err(RecvTimeoutError::Timeout) => Err(Stall::Timeout(started.elapsed())),
            Err(RecvTimeoutError::Disconnected) => Err(Stall::Gone),
        }
    }

    /// Detach the thread without waiting. A stuck call keeps running until it
    /// returns, when its reply has nowhere to go and the thread exits.
    pub(super) fn abandon(mut self) {
        self.requests = None;
        drop(self.thread.take());
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // Closing the request channel ends the thread's loop; it then drops
        // the target, releasing its session, before the join returns.
        self.requests = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn serve(
    factory: &TargetFactory,
    requests: &Receiver<Request>,
    replies: &Sender<Result<Reply, String>>,
) {
    let mut target = match guarded(|| factory()) {
        Ok(Ok(target)) => target,
        Ok(Err(detail)) | Err(detail) => {
            let _ = replies.send(Err(detail));
            return;
        }
    };
    if replies.send(Ok(Reply::Checked(Ok(()), None))).is_err() {
        return;
    }
    for request in requests {
        let reply = match request {
            Request::Decode(case) => guarded(|| {
                let report = target.decode(&case);
                Reply::Report(report, target.device_memory())
            }),
            Request::Compare(case, report) => {
                guarded(|| Reply::Report(target.compare_with_cpu(&case, report), None))
            }
            Request::Health => guarded(|| {
                let health = target.health_check();
                Reply::Checked(health, target.device_memory())
            }),
            Request::Rebuild => {
                // Release the old session before creating the new one.
                drop(target);
                match guarded(|| factory()) {
                    Ok(Ok(fresh)) => {
                        target = fresh;
                        Ok(Reply::Checked(Ok(()), None))
                    }
                    Ok(Err(detail)) | Err(detail) => {
                        let _ = replies.send(Err(detail));
                        return;
                    }
                }
            }
        };
        if replies.send(reply).is_err() {
            return;
        }
    }
}

fn guarded<T>(call: impl FnOnce() -> T) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(call)).map_err(|payload| panic_message(payload.as_ref()))
}

pub(super) fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|message| (*message).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "non-string panic payload".to_string())
}
