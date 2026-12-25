// SPDX-License-Identifier: MIT OR Apache-2.0

//! Decoding progressive and split frames requires following markers beyond the
//! first SOS to collect later scans.

pub(crate) mod adobe_app14;
pub(crate) mod allocation;
pub(crate) mod header;
pub(crate) mod markers;
pub(crate) mod scan;
pub(crate) mod sof;
pub(crate) mod tables;
