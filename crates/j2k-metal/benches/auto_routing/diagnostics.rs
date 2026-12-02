// SPDX-License-Identifier: MIT OR Apache-2.0

//! Diagnostic groups, which are not written to the routing evidence and run
//! after it is written. A diagnostic that cannot run is skipped with the
//! reason on stderr; none of them stops the benchmark.

use std::{
    cell::RefCell,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

use criterion::{BatchSize, Criterion};
use j2k_core::{BackendRequest, PixelFormat};
use j2k_metal::{MetalBackendSession, MetalDecodeRequest};
use j2k_test_support::{
    auto_routing_cold_variant, load_auto_routing_siblings, validate_auto_routing_decode_identity,
    AutoRoutingWorkload,
};

use crate::decode::{decode_batch_once, decode_bytes_once, DecodeCase, BATCH_SIZE};

const BACKENDS: [(&str, BackendRequest); 2] = [
    ("cpu", BackendRequest::Cpu),
    ("hybrid", BackendRequest::Metal),
];

/// Runs every diagnostic group for one decode workload on `session`.
pub(crate) fn bench_decode_diagnostics(
    criterion: &mut Criterion,
    workload: &AutoRoutingWorkload,
    session: &MetalBackendSession,
) {
    let case = match DecodeCase::try_new(workload) {
        Ok(case) => case,
        Err(error) => {
            skip(&workload.id, "decode diagnostics", &error);
            return;
        }
    };
    if let Err(error) = bench_session_batch(criterion, &case, session) {
        skip(case.id, "session batch", &error);
    }
    if let Err(error) = bench_cold_full(criterion, &case, session) {
        skip(case.id, "cold full decode", &error);
    }
    match DistinctBatch::from_siblings(workload, &case, session) {
        Ok(batch) => {
            if let Err(error) = bench_distinct_batch(criterion, &batch, session) {
                skip(case.id, "distinct batch", &error);
            }
        }
        Err(error) => skip(case.id, "distinct batch", &error),
    }
}

fn skip(id: &str, diagnostic: &str, reason: &str) {
    eprintln!("auto-routing-diag: {id}: {diagnostic} skipped: {reason}");
}

/// The first failure of a timed call, reported after its group instead of
/// panicking inside the measurement.
#[derive(Default)]
struct TimedFailure(RefCell<Option<String>>);

impl TimedFailure {
    fn record(&self, result: Result<Vec<u8>, String>) -> Option<Vec<u8>> {
        result
            .map_err(|error| {
                self.0.borrow_mut().get_or_insert(error);
            })
            .ok()
    }

    fn report(&self, group: &str, name: &str) {
        if let Some(error) = self.0.borrow_mut().take() {
            eprintln!("auto-routing-diag: {group}/{name}: a timed decode failed, so its timing is not valid: {error}");
        }
    }
}

fn check_parity(label: &str, expected: &[u8], actual: &[u8]) -> Result<(), String> {
    if expected == actual {
        return Ok(());
    }
    let first_difference = expected
        .iter()
        .zip(actual)
        .position(|(expected, actual)| expected != actual);
    Err(format!(
        "{label} differs: lengths {} and {}, first difference at {first_difference:?}",
        expected.len(),
        actual.len()
    ))
}

/// The routing evidence's repeated batch on a `MetalTileBatch` with the
/// bench session, so plans come from its cache instead of being rebuilt.
fn bench_session_batch(
    criterion: &mut Criterion,
    case: &DecodeCase<'_>,
    session: &MetalBackendSession,
) -> Result<(), String> {
    let inputs = [Arc::clone(&case.shared)];
    let cpu = decode_batch_once(&inputs, case.fmt, BackendRequest::Cpu, Some(session))?;
    let hybrid = decode_batch_once(&inputs, case.fmt, BackendRequest::Metal, Some(session))?;
    check_parity("hybrid Metal session batch", &cpu, &hybrid)?;

    let group_id = format!("auto-routing-diag_session-batch-decode_{}", case.id);
    let mut group = criterion.benchmark_group(&group_id);
    for (name, backend) in BACKENDS {
        let failure = TimedFailure::default();
        group.bench_function(name, |bencher| {
            bencher.iter(|| {
                failure.record(decode_batch_once(&inputs, case.fmt, backend, Some(session)))
            });
        });
        failure.report(&group_id, name);
    }
    group.finish();
    Ok(())
}

static COLD_VARIANT: AtomicU64 = AtomicU64::new(0);

/// `input` with a COM marker segment holding a process-unique number, so its
/// plan is in no cache yet.
fn cold_variant(input: &[u8]) -> Result<Vec<u8>, String> {
    auto_routing_cold_variant(input, COLD_VARIANT.fetch_add(1, Ordering::Relaxed))
}

/// Full decodes whose prepared plan is never cached yet: every iteration
/// decodes a variant no earlier call has seen, built outside the timed
/// routine, so the session's plan cache misses, builds, inserts and, once
/// full, evicts.
fn bench_cold_full(
    criterion: &mut Criterion,
    case: &DecodeCase<'_>,
    session: &MetalBackendSession,
) -> Result<(), String> {
    let request = |backend| MetalDecodeRequest::full(case.fmt, backend);
    let original = decode_bytes_once(case.bytes, request(BackendRequest::Cpu), session)?;
    let variant = cold_variant(case.bytes)?;
    let cpu = decode_bytes_once(&variant, request(BackendRequest::Cpu), session)?;
    check_parity("CPU cold variant", &original, &cpu)?;
    let hybrid = decode_bytes_once(&variant, request(BackendRequest::Metal), session)?;
    check_parity("hybrid Metal cold variant", &cpu, &hybrid)?;

    let group_id = format!("auto-routing-diag_cold-full-decode_{}", case.id);
    let mut group = criterion.benchmark_group(&group_id);
    for (name, backend) in BACKENDS {
        let failure = TimedFailure::default();
        group.bench_function(name, |bencher| {
            bencher.iter_batched_ref(
                // A variant of the same input always builds; an empty input
                // would make the timed decode fail and be reported.
                || cold_variant(case.bytes).unwrap_or_default(),
                |bytes| failure.record(decode_bytes_once(bytes, request(backend), session)),
                BatchSize::PerIteration,
            );
        });
        failure.report(&group_id, name);
    }
    group.finish();
    Ok(())
}

/// `BATCH_SIZE` distinct inputs: the manifest case followed by sibling
/// files in its directory that decode like it.
struct DistinctBatch {
    id: String,
    fmt: PixelFormat,
    inputs: Vec<Arc<[u8]>>,
}

impl DistinctBatch {
    /// Siblings are not pinned by the manifest, so this takes only those
    /// with the case's coding system, container, dimensions, components,
    /// bit depth and colour space that decode alone on the CPU and on Metal
    /// to the same pixels, and says why it skipped the others.
    fn from_siblings(
        workload: &AutoRoutingWorkload,
        case: &DecodeCase<'_>,
        session: &MetalBackendSession,
    ) -> Result<Self, String> {
        let siblings = load_auto_routing_siblings(workload, BATCH_SIZE - 1, |_, bytes| {
            sibling_matches_case(workload, case, session, bytes)
        })?;
        for reason in &siblings.skipped {
            eprintln!("auto-routing-diag: {}: sibling skipped: {reason}", case.id);
        }
        if siblings.inputs.len() + 1 < BATCH_SIZE {
            return Err(format!(
                "{} usable sibling inputs; a distinct batch needs {}",
                siblings.inputs.len(),
                BATCH_SIZE - 1
            ));
        }
        let mut inputs = vec![Arc::clone(&case.shared)];
        for (path, bytes) in siblings.inputs {
            eprintln!(
                "auto-routing-diag: {} distinct input {}",
                case.id,
                path.display()
            );
            inputs.push(Arc::from(bytes));
        }
        Ok(Self {
            id: case.id.to_string(),
            fmt: case.fmt,
            inputs,
        })
    }
}

fn sibling_matches_case(
    workload: &AutoRoutingWorkload,
    case: &DecodeCase<'_>,
    session: &MetalBackendSession,
    bytes: &[u8],
) -> Result<(), String> {
    let support = j2k::J2kDecoder::inspect_support(bytes).map_err(|error| error.to_string())?;
    validate_auto_routing_decode_identity(workload, support.transfer_syntax, support.payload_kind)?;
    let info = j2k::J2kDecoder::inspect(bytes).map_err(|error| error.to_string())?;
    let shape = |info: &j2k_core::Info| {
        (
            info.dimensions,
            info.components,
            info.bit_depth,
            info.colorspace,
        )
    };
    if shape(&info) != shape(&case.info) {
        return Err(format!(
            "{:?} differs from the case's {:?}",
            shape(&info),
            shape(&case.info)
        ));
    }
    let request = |backend| MetalDecodeRequest::full(case.fmt, backend);
    let cpu = decode_bytes_once(bytes, request(BackendRequest::Cpu), session)?;
    let hybrid = decode_bytes_once(bytes, request(BackendRequest::Metal), session)?;
    check_parity("hybrid Metal decode", &cpu, &hybrid)
}

/// Times the distinct inputs through one session-backed `MetalTileBatch`,
/// first with their plans cached and then, for Metal, as new codestreams.
fn bench_distinct_batch(
    criterion: &mut Criterion,
    batch: &DistinctBatch,
    session: &MetalBackendSession,
) -> Result<(), String> {
    let decode = |inputs: &[Arc<[u8]>], backend| {
        decode_batch_once(inputs, batch.fmt, backend, Some(session))
    };
    let cpu = decode(&batch.inputs, BackendRequest::Cpu)?;
    let hybrid = decode(&batch.inputs, BackendRequest::Metal)?;
    check_parity("hybrid Metal distinct batch", &cpu, &hybrid)?;

    let group_id = format!("auto-routing-diag_distinct-batch-decode_{}", batch.id);
    let mut group = criterion.benchmark_group(&group_id);
    for (name, backend) in BACKENDS {
        let failure = TimedFailure::default();
        group.bench_function(name, |bencher| {
            bencher.iter(|| failure.record(decode(&batch.inputs, backend)));
        });
        failure.report(&group_id, name);
    }
    group.finish();

    // The same batch with every codestream new to the session, as for tiles
    // decoded once: each iteration plans all of them.
    let cold_inputs = || -> Vec<Arc<[u8]>> {
        batch
            .inputs
            .iter()
            .map(|input| Arc::from(cold_variant(input).unwrap_or_default()))
            .collect()
    };
    let cold_hybrid = decode(&cold_inputs(), BackendRequest::Metal)?;
    check_parity("hybrid Metal cold distinct batch", &cpu, &cold_hybrid)?;
    let group_id = format!("auto-routing-diag_cold-distinct-batch-decode_{}", batch.id);
    let mut group = criterion.benchmark_group(&group_id);
    let failure = TimedFailure::default();
    group.bench_function("hybrid", |bencher| {
        bencher.iter_batched_ref(
            cold_inputs,
            |inputs| failure.record(decode(inputs, BackendRequest::Metal)),
            BatchSize::PerIteration,
        );
    });
    failure.report(&group_id, "hybrid");
    group.finish();
    Ok(())
}
