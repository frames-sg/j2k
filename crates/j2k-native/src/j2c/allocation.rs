// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared checked allocation primitives for codestream decode state.

use alloc::vec::Vec;
use core::mem::size_of;

use crate::error::{Result, ValidationError};

pub(super) fn include_elements<T>(bytes: &mut usize, count: usize) -> Result<()> {
    let additional = count
        .checked_mul(size_of::<T>())
        .ok_or(ValidationError::ImageTooLarge)?;
    *bytes = bytes
        .checked_add(additional)
        .ok_or(ValidationError::ImageTooLarge)?;
    Ok(())
}

/// Push into capacity reserved and budgeted before the operation began.
pub(super) fn push_preallocated<T>(values: &mut Vec<T>, value: T) -> Option<()> {
    if values.len() == values.capacity() {
        return None;
    }
    values.push(value);
    Some(())
}
