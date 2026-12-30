// SPDX-License-Identifier: MIT OR Apache-2.0

use core::num::NonZeroUsize;
use std::thread;

use super::retained::{run_retained_jobs, RetainedInner};
use super::{BatchWorker, TileBatchOptions};

#[test]
fn preparation_and_decode_stay_on_the_caller_even_with_explicit_workers() {
    let caller = thread::current().id();
    let mut workers = std::array::from_fn::<_, 4, _>(|_| BatchWorker::new_owned(4));
    let options = TileBatchOptions::new(NonZeroUsize::new(workers.len()));
    for inner in [
        RetainedInner::Never,
        RetainedInner::Planned,
        RetainedInner::PlannedWithTail,
    ] {
        let mut jobs = [(); 9];
        let mut results = [None; 9];
        run_retained_jobs(
            &mut workers,
            &mut jobs,
            &mut results,
            options,
            inner,
            |_, _, slots| {
                slots.fill(Some(thread::current().id()));
                Ok(())
            },
        )
        .expect("run batch");
        assert_eq!(results, [Some(caller); 9]);
    }
}
