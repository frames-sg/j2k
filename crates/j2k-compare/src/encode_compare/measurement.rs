// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    command_template, fs, measurement_row, mixed_case_at, mixed_measurement_row, mixed_skip_row,
    run_encoder_once, sample_stats, skip_row, usize_to_f64, validate_case_encoder,
    EncodeMeasurementState, EncoderKind, EncoderTool, ImageCase, Instant, Measurement,
    MixedImageBatch, Path,
};

#[derive(Clone, Copy)]
enum EncodeInputs<'a> {
    Single(&'a ImageCase),
    Mixed(&'a MixedImageBatch),
}

pub(super) fn measure_case_rows(
    case: &ImageCase,
    tools: &[EncoderTool],
    repeats: usize,
    batch_size: usize,
    work_dir: &Path,
) -> Result<Vec<String>, String> {
    measure_rows(
        EncodeInputs::Single(case),
        tools,
        repeats,
        batch_size,
        work_dir,
    )
}

pub(super) fn measure_mixed_rows(
    mixed_batch: &MixedImageBatch,
    tools: &[EncoderTool],
    repeats: usize,
    batch_size: usize,
    work_dir: &Path,
) -> Result<Vec<String>, String> {
    measure_rows(
        EncodeInputs::Mixed(mixed_batch),
        tools,
        repeats,
        batch_size,
        work_dir,
    )
}

fn measure_rows(
    inputs: EncodeInputs<'_>,
    tools: &[EncoderTool],
    repeats: usize,
    batch_size: usize,
    work_dir: &Path,
) -> Result<Vec<String>, String> {
    let mut states = Vec::new();
    for tool in tools.iter().filter(|tool| tool.available) {
        if let EncodeInputs::Single(case) = inputs {
            validate_case_encoder(case, tool, work_dir)?;
        }
        states.push(EncodeMeasurementState {
            tool,
            encoded_bytes_per_repeat: None,
            samples_us: Vec::with_capacity(repeats),
        });
    }
    measure_states(inputs, &mut states, repeats, batch_size, work_dir)?;
    let mut rows = Vec::new();
    for tool in tools {
        let template = command_template(tool.kind);
        if !tool.available {
            let reason = "encoder-tool-unavailable";
            rows.push(match inputs {
                EncodeInputs::Single(case) => {
                    skip_row(tool.kind, case, repeats, batch_size, reason, template)
                }
                EncodeInputs::Mixed(batch) => {
                    mixed_skip_row(tool.kind, batch, repeats, batch_size, reason, template)
                }
            });
            continue;
        }
        let state = states
            .iter()
            .find(|state| state.tool.kind == tool.kind)
            .ok_or_else(|| format!("missing measurement for {}", tool.kind.label()))?;
        let result = measurement(
            repeats,
            batch_size,
            state.samples_us.clone(),
            state.encoded_bytes_per_repeat,
        )?;
        rows.push(match inputs {
            EncodeInputs::Single(case) => measurement_row(tool.kind, case, &result, template),
            EncodeInputs::Mixed(batch) => {
                mixed_measurement_row(tool.kind, batch, &result, template)
            }
        });
    }
    Ok(rows)
}

fn measure_states(
    inputs: EncodeInputs<'_>,
    states: &mut [EncodeMeasurementState<'_>],
    repeats: usize,
    batch_size: usize,
    work_dir: &Path,
) -> Result<(), String> {
    if states.is_empty() {
        return Ok(());
    }
    let (name, prefix) = match inputs {
        EncodeInputs::Single(case) => (&case.name, ""),
        EncodeInputs::Mixed(batch) => (&batch.name, "mixed_"),
    };
    for repeat in 0..repeats {
        let offset = repeat % states.len();
        for step in 0..states.len() {
            let index = (offset + step) % states.len();
            let state = &mut states[index];
            let (sample_us, encoded_bytes) = measure_encoder_once(
                inputs,
                state.tool,
                batch_size,
                work_dir,
                &format!("{prefix}r{repeat}_e{step}"),
            )?;
            state.samples_us.push(sample_us);
            record_encoded_bytes(
                &mut state.encoded_bytes_per_repeat,
                encoded_bytes,
                state.tool.kind,
                name,
            )?;
        }
    }
    Ok(())
}

fn measure_encoder_once(
    inputs: EncodeInputs<'_>,
    tool: &EncoderTool,
    batch_size: usize,
    work_dir: &Path,
    suffix: &str,
) -> Result<(f64, usize), String> {
    let started = Instant::now();
    let mut encoded_bytes = 0_usize;
    for index in 0..batch_size {
        let case = match inputs {
            EncodeInputs::Single(case) => case,
            EncodeInputs::Mixed(batch) => mixed_case_at(batch, index),
        };
        let output = run_encoder_once(case, tool, work_dir, &format!("{suffix}_b{index}"))?;
        encoded_bytes = encoded_bytes
            .checked_add(encoded_file_len(&output)?)
            .ok_or_else(|| "encoded byte count overflow".to_string())?;
        std::hint::black_box(&output);
    }
    Ok((started.elapsed().as_secs_f64() * 1_000_000.0, encoded_bytes))
}

fn encoded_file_len(path: &Path) -> Result<usize, String> {
    let len = fs::metadata(path)
        .map_err(|error| format!("metadata {}: {error}", path.display()))?
        .len();
    usize::try_from(len)
        .map_err(|_| format!("encoded file {} exceeds platform usize", path.display()))
}

pub(super) fn record_encoded_bytes(
    expected: &mut Option<usize>,
    actual: usize,
    encoder: EncoderKind,
    case_name: &str,
) -> Result<(), String> {
    if let Some(expected) = *expected {
        if actual != expected {
            return Err(format!(
                "{} {} encoded byte count changed: {} vs {expected}",
                encoder.label(),
                case_name,
                actual
            ));
        }
    } else {
        *expected = Some(actual);
    }
    Ok(())
}

pub(super) fn measurement(
    repeats: usize,
    batch_size: usize,
    samples_us: Vec<f64>,
    encoded_bytes_per_repeat: Option<usize>,
) -> Result<Measurement, String> {
    let stats = sample_stats(&samples_us)?;
    Ok(Measurement {
        repeats,
        batch_size,
        median_us: stats.median,
        mean_us: stats.mean,
        images_per_second_median: usize_to_f64(batch_size) / (stats.median / 1_000_000.0),
        encoded_bytes_per_repeat: encoded_bytes_per_repeat
            .ok_or_else(|| "missing encoded byte count".to_string())?,
        samples_us,
    })
}
