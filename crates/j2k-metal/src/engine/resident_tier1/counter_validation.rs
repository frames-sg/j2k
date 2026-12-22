// SPDX-License-Identifier: MIT OR Apache-2.0

mod record;
mod validate;

pub(in crate::engine) use self::record::{
    record_classic_tier1_density_counters, record_classic_tier1_pass_plan_counters,
    record_classic_tier1_symbol_plan_counters,
};
pub(in crate::engine) use self::validate::{
    compare_classic_tier1_symbol_plan_and_pass_plan_counters,
    compare_classic_tier1_symbol_plan_and_split_token_emit_counters,
    compare_classic_tier1_symbol_plan_and_token_emit_counters, profile_classic_tier1_token_pack,
    record_classic_tier1_token_emit_counters, validate_classic_tier1_split_token_emit_counters,
};

/// Convert the shader's counter to the host's reporting type.
fn counter_value(value: u32, field: &str) -> Result<usize, crate::Error> {
    usize::try_from(value).map_err(|_| crate::Error::MetalKernel {
        message: format!("J2K Metal classic Tier-1 {field} exceeds usize"),
    })
}
