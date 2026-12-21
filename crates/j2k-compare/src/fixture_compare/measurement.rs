// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    active_decoders, batch_input_copy_count, decode_batch, decode_mixed_batch, measurement_row,
    mixed_measurement_row, mixed_skip_reason, mixed_skip_row, sample_stats, skip_reason, skip_row,
    usize_to_f64, ActiveMeasurement, BatchInputs, BenchmarkMode, FixtureCase, Instant, Measurement,
    MixedFixtureBatch, NonZeroUsize,
};

pub(super) fn measure_case_batch_rows(
    benchmark_mode: BenchmarkMode,
    case: &FixtureCase,
    repeats: usize,
    batch_size: usize,
    workers: Option<NonZeroUsize>,
    case_index: usize,
    batch_index: usize,
) -> Result<Vec<String>, String> {
    let mut rows = Vec::new();
    let mut active = Vec::new();
    for decoder in active_decoders() {
        if let Some(reason) = skip_reason(benchmark_mode, decoder, case) {
            rows.push(skip_row(
                benchmark_mode,
                decoder,
                case,
                repeats,
                batch_size,
                reason,
            ));
        } else {
            active.push(ActiveMeasurement {
                decoder,
                batch_inputs: BatchInputs::new(
                    &case.bytes,
                    batch_size,
                    batch_input_copy_count(batch_size),
                ),
                samples_us: Vec::with_capacity(repeats),
                decoded_bytes_per_repeat: None,
            });
        }
    }

    let measured = measure_active(
        active,
        repeats,
        batch_size,
        case_index + batch_index,
        &case.name,
        "missing decoded length for measured decoder",
        |decoder, inputs| decode_batch(benchmark_mode, case, decoder, inputs, workers),
    )?;
    rows.extend(
        measured
            .iter()
            .map(|result| measurement_row(benchmark_mode, case, result)),
    );
    Ok(rows)
}

pub(super) fn measure_mixed_batch_rows(
    benchmark_mode: BenchmarkMode,
    mixed_batch: &MixedFixtureBatch,
    repeats: usize,
    batch_size: usize,
    workers: Option<NonZeroUsize>,
    mixed_index: usize,
    batch_index: usize,
) -> Result<Vec<String>, String> {
    let mut rows = Vec::new();
    let mut active = Vec::new();
    for decoder in active_decoders() {
        if let Some(reason) = mixed_skip_reason(benchmark_mode, decoder, mixed_batch) {
            rows.push(mixed_skip_row(
                benchmark_mode,
                decoder,
                mixed_batch,
                repeats,
                batch_size,
                reason,
            ));
        } else {
            active.push(ActiveMeasurement {
                batch_inputs: (),
                decoder,
                samples_us: Vec::with_capacity(repeats),
                decoded_bytes_per_repeat: None,
            });
        }
    }

    let measured = measure_active(
        active,
        repeats,
        batch_size,
        mixed_index + batch_index,
        &mixed_batch.name,
        "missing decoded length for mixed decoder",
        |decoder, ()| decode_mixed_batch(benchmark_mode, mixed_batch, decoder, batch_size, workers),
    )?;
    rows.extend(
        measured
            .iter()
            .map(|result| mixed_measurement_row(benchmark_mode, mixed_batch, result)),
    );
    Ok(rows)
}

fn measure_active<I>(
    mut active: Vec<ActiveMeasurement<I>>,
    repeats: usize,
    batch_size: usize,
    rotation: usize,
    name: &str,
    missing_length: &'static str,
    decode: impl Fn(super::DecoderKind, &I) -> Result<Vec<u8>, String>,
) -> Result<Vec<Measurement>, String> {
    if active.is_empty() {
        return Ok(Vec::new());
    }
    for repeat in 0..repeats {
        let offset = (rotation + repeat) % active.len();
        for step in 0..active.len() {
            let index = (offset + step) % active.len();
            let state = &mut active[index];
            let started = Instant::now();
            let output = decode(state.decoder, &state.batch_inputs)?;
            let elapsed_us = started.elapsed().as_secs_f64() * 1_000_000.0;
            std::hint::black_box(&output);
            let len = output.len();
            if let Some(expected) = state.decoded_bytes_per_repeat {
                if len != expected {
                    return Err(format!("{name} {} decoded length changed between repeats: {len} vs {expected} bytes", state.decoder.label()));
                }
            } else {
                state.decoded_bytes_per_repeat = Some(len);
            }
            state.samples_us.push(elapsed_us);
        }
    }
    active
        .into_iter()
        .map(|state| {
            let stats = sample_stats(&state.samples_us)?;
            Ok(Measurement {
                decoder: state.decoder,
                repeats,
                batch_size,
                median_us: stats.median,
                mean_us: stats.mean,
                tiles_per_second_median: usize_to_f64(batch_size) / (stats.median / 1_000_000.0),
                decoded_bytes_per_repeat: state
                    .decoded_bytes_per_repeat
                    .ok_or_else(|| missing_length.to_string())?,
                samples_us: state.samples_us,
            })
        })
        .collect()
}
