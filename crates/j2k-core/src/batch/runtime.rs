// SPDX-License-Identifier: MIT OR Apache-2.0

use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

use super::BatchInfrastructureError;

/// Threads used by retained codec batch pools.
#[doc(hidden)]
pub fn batch_pool_threads() -> usize {
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| {
        std::env::var("RAYON_NUM_THREADS")
            .ok()
            .and_then(|threads| threads.trim().parse::<usize>().ok())
            .filter(|&threads| threads > 0)
            .unwrap_or_else(|| {
                std::thread::available_parallelism().map_or(1, core::num::NonZeroUsize::get)
            })
    })
}

#[cfg(feature = "parallel")]
mod retained_pools {
    use alloc::{format, vec::Vec};
    use std::sync::MutexGuard;

    use super::{batch_pool_threads, Mutex, PoisonError};

    /// One codec's process-local set of retained Rayon pools.
    #[doc(hidden)]
    pub struct RetainedBatchPools {
        state: Mutex<PoolState>,
        thread_prefix: &'static str,
        maximum: usize,
    }

    struct PoolState {
        pid: u32,
        idle: Vec<rayon::ThreadPool>,
        live: usize,
    }

    impl RetainedBatchPools {
        /// Define a distinct retained pool set for one codec.
        #[doc(hidden)]
        #[must_use]
        pub const fn new(thread_prefix: &'static str, maximum: usize) -> Self {
            Self {
                state: Mutex::new(PoolState {
                    pid: 0,
                    idle: Vec::new(),
                    live: 0,
                }),
                thread_prefix,
                maximum,
            }
        }

        fn lock_for(&self, pid: u32) -> MutexGuard<'_, PoolState> {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            if state.pid != pid {
                // An idle parent's Rayon threads do not exist in the child.
                for pool in core::mem::take(&mut state.idle) {
                    core::mem::forget(pool);
                }
                state.pid = pid;
                state.live = 0;
            }
            state
        }

        /// Lease an idle pool or build one up to this set's limit.
        #[doc(hidden)]
        pub fn checkout(&'static self) -> Option<RetainedBatchPoolLease> {
            self.checkout_for(std::process::id())
        }

        pub(super) fn checkout_for(&'static self, pid: u32) -> Option<RetainedBatchPoolLease> {
            let mut state = self.lock_for(pid);
            if let Some(pool) = state.idle.pop() {
                return Some(RetainedBatchPoolLease {
                    pool: Some(pool),
                    pid,
                    pools: Some(self),
                });
            }
            if state.live >= self.maximum {
                return None;
            }
            state.live += 1;
            drop(state);
            let prefix = self.thread_prefix;
            let Ok(pool) = rayon::ThreadPoolBuilder::new()
                .num_threads(batch_pool_threads())
                .thread_name(move |index| format!("{prefix}-{index}"))
                .build()
            else {
                let mut state = self.lock_for(pid);
                state.live = state.live.saturating_sub(1);
                drop(state);
                return None;
            };
            Some(RetainedBatchPoolLease {
                pool: Some(pool),
                pid,
                pools: Some(self),
            })
        }

        fn checkin(&self, pool: rayon::ThreadPool, pid: u32) {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            if state.pid != pid {
                drop(state);
                core::mem::forget(pool);
                return;
            }
            if state.idle.try_reserve(1).is_ok() {
                state.idle.push(pool);
                return;
            }
            state.live = state.live.saturating_sub(1);
        }

        #[cfg(test)]
        pub(super) fn live(&self) -> usize {
            self.state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .live
        }
    }

    /// A retained pool returned to its owning set on drop.
    #[doc(hidden)]
    pub struct RetainedBatchPoolLease {
        pool: Option<rayon::ThreadPool>,
        pid: u32,
        pools: Option<&'static RetainedBatchPools>,
    }

    impl RetainedBatchPoolLease {
        /// Wrap a caller-created pool without retaining it after this lease.
        #[doc(hidden)]
        #[must_use]
        pub fn from_pool(pool: rayon::ThreadPool) -> Self {
            Self {
                pool: Some(pool),
                pid: std::process::id(),
                pools: None,
            }
        }

        /// The leased pool.
        #[doc(hidden)]
        #[must_use]
        pub fn pool(&self) -> Option<&rayon::ThreadPool> {
            self.pool.as_ref()
        }
    }

    impl Drop for RetainedBatchPoolLease {
        fn drop(&mut self) {
            if let (Some(pool), Some(pools)) = (self.pool.take(), self.pools) {
                pools.checkin(pool, self.pid);
            }
        }
    }
}
#[cfg(feature = "parallel")]
pub use retained_pools::{RetainedBatchPoolLease, RetainedBatchPools};

/// Without the `parallel` feature there are no retained pools: checkout always
/// reports none, so callers run batch jobs inline on their own thread.
#[cfg(not(feature = "parallel"))]
mod retained_pools {
    /// Placeholder for a codec's retained pool set.
    #[doc(hidden)]
    pub struct RetainedBatchPools {
        _thread_prefix: &'static str,
        _maximum: usize,
    }

    impl RetainedBatchPools {
        /// Define a distinct retained pool set for one codec.
        #[doc(hidden)]
        #[must_use]
        pub const fn new(thread_prefix: &'static str, maximum: usize) -> Self {
            Self {
                _thread_prefix: thread_prefix,
                _maximum: maximum,
            }
        }

        /// No pool exists without `parallel`, so nothing is ever leased.
        #[doc(hidden)]
        pub fn checkout(&'static self) -> Option<RetainedBatchPoolLease> {
            None
        }
    }

    /// Placeholder for a leased pool; no lease ever holds a pool.
    #[doc(hidden)]
    pub struct RetainedBatchPoolLease;
}
#[cfg(not(feature = "parallel"))]
pub use retained_pools::{RetainedBatchPoolLease, RetainedBatchPools};

/// One consecutive claim from a dynamic batch queue.
#[doc(hidden)]
pub struct DynamicBatchClaim<'a, J, R> {
    pub start: usize,
    pub jobs: &'a mut [J],
    pub results: &'a mut [R],
    pub unclaimed: usize,
    pub index: usize,
}

struct Unclaimed<'a, J, R> {
    jobs: &'a mut [J],
    results: &'a mut [R],
    start: usize,
    claims: usize,
}

/// Ordered work queue shared by one batch's workers.
#[doc(hidden)]
pub struct DynamicBatchJobs<'a, J, R> {
    unclaimed: Mutex<Unclaimed<'a, J, R>>,
    workers: usize,
    stop: AtomicBool,
    failure: Mutex<Option<(usize, BatchInfrastructureError)>>,
}

impl<'a, J, R> DynamicBatchJobs<'a, J, R> {
    /// Construct a queue over equally sized job and result slices.
    #[doc(hidden)]
    pub fn new(
        jobs: &'a mut [J],
        results: &'a mut [R],
        workers: usize,
    ) -> Result<Self, BatchInfrastructureError> {
        if jobs.len() != results.len() {
            return Err(BatchInfrastructureError::MissingResult {
                index: results.len().min(jobs.len()),
            });
        }
        Ok(Self {
            unclaimed: Mutex::new(Unclaimed {
                jobs,
                results,
                start: 0,
                claims: 0,
            }),
            workers: workers.max(1),
            stop: AtomicBool::new(false),
            failure: Mutex::new(None),
        })
    }

    /// Whether a worker starting now can still claim work.
    #[doc(hidden)]
    pub fn has_unclaimed(&self) -> bool {
        !self.stop.load(Ordering::Acquire)
            && !self
                .unclaimed
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .jobs
                .is_empty()
    }

    /// Claim the next dynamically sized consecutive run.
    #[doc(hidden)]
    pub fn claim(&self) -> Option<DynamicBatchClaim<'a, J, R>> {
        if self.stop.load(Ordering::Acquire) {
            return None;
        }
        let mut unclaimed = self
            .unclaimed
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let remaining = unclaimed.jobs.len().min(unclaimed.results.len());
        if remaining == 0 {
            return None;
        }
        let grain = (remaining / self.workers.saturating_mul(4)).clamp(1, remaining);
        let (jobs, rest_jobs) = core::mem::take(&mut unclaimed.jobs).split_at_mut(grain);
        let (results, rest_results) = core::mem::take(&mut unclaimed.results).split_at_mut(grain);
        unclaimed.jobs = rest_jobs;
        unclaimed.results = rest_results;
        let start = unclaimed.start;
        unclaimed.start = start + grain;
        let index = unclaimed.claims;
        unclaimed.claims += 1;
        drop(unclaimed);
        Some(DynamicBatchClaim {
            start,
            jobs,
            results,
            unclaimed: remaining - grain,
            index,
        })
    }

    /// Stop new claims and retain the earliest failure, with panic priority.
    #[doc(hidden)]
    pub fn fail(&self, start: usize, error: BatchInfrastructureError) {
        self.stop.store(true, Ordering::Release);
        let panicked = matches!(error, BatchInfrastructureError::WorkerPanicked { .. });
        let mut failure = self.failure.lock().unwrap_or_else(PoisonError::into_inner);
        let replace = match failure.as_ref() {
            None => true,
            Some((first, kept)) => {
                let kept_panicked = matches!(kept, BatchInfrastructureError::WorkerPanicked { .. });
                (panicked && !kept_panicked) || (panicked == kept_panicked && start < *first)
            }
        };
        if replace {
            *failure = Some((start, error));
        }
    }

    /// Return the retained failure or ensure every job was claimed.
    #[doc(hidden)]
    pub fn finish(self) -> Result<(), BatchInfrastructureError> {
        if let Some((_, error)) = self
            .failure
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner)
        {
            return Err(error);
        }
        let unclaimed = self
            .unclaimed
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner);
        if unclaimed.jobs.is_empty() {
            Ok(())
        } else {
            Err(BatchInfrastructureError::MissingResult {
                index: unclaimed.start,
            })
        }
    }
}

#[cfg(all(test, feature = "parallel"))]
mod tests {
    use super::*;
    use alloc::vec::Vec;
    use std::boxed::Box;

    fn pools() -> &'static RetainedBatchPools {
        Box::leak(Box::new(RetainedBatchPools::new("j2k-core-test", 4)))
    }

    #[test]
    fn concurrent_checkouts_obey_the_limit_and_reuse_returned_pools() {
        let pools = pools();
        let barrier = std::sync::Barrier::new(12);
        let leases = std::thread::scope(|scope| {
            let handles = (0..12)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        pools.checkout()
                    })
                })
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("checkout thread"))
                .collect::<Vec<_>>()
        });
        assert_eq!(leases.iter().filter(|lease| lease.is_some()).count(), 4);
        assert_eq!(pools.live(), 4);
        drop(leases);
        assert_eq!(pools.live(), 4);
        assert!(pools.checkout().is_some());
    }

    #[test]
    fn process_change_discards_stale_pools_and_leases() {
        let pools = pools();
        let parent = pools.checkout_for(1).expect("parent pool");
        drop(parent);
        let held_at_fork = pools.checkout_for(1).expect("idle parent pool");
        let child = pools.checkout_for(2).expect("child pool");
        assert_eq!(pools.live(), 1);
        drop(held_at_fork);
        drop(child);
        let _again = pools.checkout_for(2).expect("child pool again");
        assert_eq!(pools.live(), 1);
    }
}
