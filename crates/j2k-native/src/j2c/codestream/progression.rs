// SPDX-License-Identifier: MIT OR Apache-2.0

//! POC (T.800 A.6.6) as the decoder keeps it.

use alloc::vec::Vec;
use core::mem::size_of;

use super::read::read_segment;
use super::ProgressionChange;
use crate::error::{Result, ValidationError};
use crate::headers::segments::{Poc, ProgressionChanges};
use crate::headers::View;
use crate::reader::BitCursor;
use crate::try_reserve_decode_elements;

/// Read POC of an image with `csiz` components. Its progression changes may
/// take `max_owned_bytes`.
pub(crate) fn poc_marker(
    reader: &mut BitCursor<'_>,
    csiz: u16,
    max_owned_bytes: usize,
) -> Result<Vec<ProgressionChange>> {
    let read = check_poc_marker(reader, csiz)?;
    if read.len() > max_owned_bytes / size_of::<ProgressionChange>() {
        return Err(ValidationError::ImageTooLarge.into());
    }
    let mut changes = Vec::new();
    try_reserve_decode_elements(&mut changes, read.len())?;
    changes.extend(read.iter());
    Ok(changes)
}

/// Read POC as [`poc_marker`] does, but leave its changes in the codestream.
pub(crate) fn check_poc_marker<'a>(
    reader: &mut BitCursor<'a>,
    csiz: u16,
) -> Result<ProgressionChanges<'a>> {
    Ok(read_segment(reader, |bytes| Poc::parse(bytes, csiz))?.changes)
}
