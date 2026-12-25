// SPDX-License-Identifier: MIT OR Apache-2.0

#[cfg(target_arch = "aarch64")]
pub(crate) mod neon_memory;

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86;

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86_memory;
