// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared operation selection and CPU result formatting for adapter tests.

use super::{CpuOutput, MalformedCase, SplitMix64};
use j2k_core::Rect;

#[derive(Clone, Copy)]
pub enum Op {
    Full,
    Region,
    Scaled,
}

pub fn op_for(case: &MalformedCase) -> Op {
    let mut rng = SplitMix64::from_id(&format!("{}#op", case.id));
    match rng.below(8) {
        0 | 1 => Op::Region,
        2 => Op::Scaled,
        _ => Op::Full,
    }
}

pub fn cpu_output(result: Result<Vec<u8>, String>) -> CpuOutput {
    match result {
        Ok(bytes) => CpuOutput::Decoded(bytes),
        Err(label) => CpuOutput::Rejected(label),
    }
}

/// The region a region case decodes: the middle half of each axis.
pub const fn region_of(dims: (u32, u32)) -> Rect {
    Rect {
        x: dims.0 / 4,
        y: dims.1 / 4,
        w: if dims.0 / 2 > 0 { dims.0 / 2 } else { 1 },
        h: if dims.1 / 2 > 0 { dims.1 / 2 } else { 1 },
    }
}

/// `Variant(message prefix)` from an error's `Debug` and `Display` forms.
pub fn error_label(debug: &str, message: &str, preserved_words: &[&str]) -> String {
    let variant = debug
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .next()
        .unwrap_or("Unknown");
    let detail = message
        .split(['(', '`'])
        .next()
        .unwrap_or_default()
        .split_whitespace()
        .map(|word| {
            if word.chars().any(|c| c.is_ascii_digit()) && !preserved_words.contains(&word) {
                "N"
            } else {
                word
            }
        })
        .collect::<Vec<_>>()
        .join(" ");
    format!("{variant}({detail})")
}
