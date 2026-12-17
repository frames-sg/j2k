// SPDX-License-Identifier: MIT OR Apache-2.0

//! JPEG header parsing and compact progressive-script ownership.

mod markers;
mod progressive;
mod types;
mod validation;
mod walk;

pub(crate) use markers::count_scan_markers;
pub(crate) use types::ParsedHeader;
pub(crate) use validation::parse_dri_payload;
pub(crate) use walk::{parse_header, parse_header_with_external_live, parse_info};

#[cfg(test)]
pub(crate) use types::ParsedProgressiveScan;

#[cfg(test)]
mod tests;
