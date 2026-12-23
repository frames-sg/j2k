// SPDX-License-Identifier: MIT OR Apache-2.0

//! Aggregate allocation accounting for main-header marker metadata.

use alloc::vec::Vec;
use core::mem::size_of;

use super::super::auxiliary::{count_plm_packet_lengths, visit_plm_packet_lengths, PlmSegment};
use super::super::{
    CodingDefaults, ComponentCoding, ComponentParameters, ComponentQuantization, ProgressionChange,
    SizComponent, StepSize,
};
use crate::error::{DecodeError, Result, ValidationError};
use crate::reader::BitCursor;
use crate::{try_reserve_decode_elements, DEFAULT_MAX_DECODE_BYTES};

const HEADER_ALLOCATION_WHAT: &str = "native codestream header metadata";

const fn allocation_too_large(requested: usize) -> DecodeError {
    DecodeError::AllocationTooLarge {
        what: HEADER_ALLOCATION_WHAT,
        requested,
        cap: DEFAULT_MAX_DECODE_BYTES,
    }
}

const fn allocation_overflow() -> DecodeError {
    allocation_too_large(usize::MAX)
}

pub(super) fn try_none_vec<T>(
    len: usize,
    budget: &mut HeaderMarkerBudget,
) -> Result<Vec<Option<T>>> {
    let mut values = Vec::new();
    budget.try_reserve_len(&mut values, len)?;
    values.resize_with(len, || None);
    Ok(values)
}

#[derive(Debug)]
pub(super) struct HeaderMarkerBudget {
    owned_bytes: usize,
}

impl Default for HeaderMarkerBudget {
    fn default() -> Self {
        Self {
            owned_bytes: size_of::<super::super::MainHeader<'static>>(),
        }
    }
}

impl HeaderMarkerBudget {
    pub(super) fn with_retained_baseline(retained_baseline_bytes: usize) -> Result<Self> {
        let owned_bytes = retained_baseline_bytes
            .checked_add(size_of::<super::super::MainHeader<'static>>())
            .ok_or_else(allocation_overflow)?;
        if owned_bytes > DEFAULT_MAX_DECODE_BYTES {
            return Err(allocation_too_large(owned_bytes));
        }
        Ok(Self { owned_bytes })
    }

    pub(super) fn remaining_bytes(&self) -> usize {
        DEFAULT_MAX_DECODE_BYTES - self.owned_bytes
    }

    pub(super) fn try_reserve_next<T>(&mut self, values: &mut Vec<T>) -> Result<()> {
        let target_len = values
            .len()
            .checked_add(1)
            .ok_or_else(allocation_overflow)?;
        self.try_reserve_len(values, target_len)
    }

    pub(super) fn try_reserve_len<T>(
        &mut self,
        values: &mut Vec<T>,
        target_len: usize,
    ) -> Result<()> {
        if target_len <= values.capacity() {
            return Ok(());
        }
        let retained_bytes = checked_element_bytes::<T>(values.capacity())?;
        let replacement_bytes = checked_element_bytes::<T>(target_len)?;
        self.ensure_additional(replacement_bytes)?;
        try_reserve_decode_elements(values, target_len)?;
        let actual_bytes = checked_element_bytes::<T>(values.capacity())?;
        let retained_released = self
            .owned_bytes
            .checked_sub(retained_bytes)
            .ok_or(ValidationError::ImageTooLarge)?;
        self.owned_bytes = retained_released
            .checked_add(actual_bytes)
            .ok_or_else(allocation_overflow)?;
        if self.owned_bytes > DEFAULT_MAX_DECODE_BYTES {
            return Err(allocation_too_large(self.owned_bytes));
        }
        Ok(())
    }

    /// Make room for one more element in `values`, doubling its capacity
    /// when it is full, up to `max_len` elements.
    pub(super) fn try_reserve_one_more<T>(
        &mut self,
        values: &mut Vec<T>,
        max_len: usize,
    ) -> Result<()> {
        let len = values.len();
        if len < values.capacity() {
            return Ok(());
        }
        let next_len = len.checked_add(1).ok_or_else(allocation_overflow)?;
        self.try_reserve_len(values, len.saturating_mul(2).min(max_len).max(next_len))
    }

    pub(super) fn account_capacity<T>(&mut self, capacity: usize) -> Result<()> {
        let additional = checked_element_bytes::<T>(capacity)?;
        self.ensure_additional(additional)?;
        self.owned_bytes += additional;
        Ok(())
    }

    pub(super) fn account_capacity_overage<T>(
        &mut self,
        planned_count: usize,
        actual_capacity: usize,
    ) -> Result<()> {
        if actual_capacity > planned_count {
            self.account_capacity::<T>(actual_capacity - planned_count)?;
        }
        Ok(())
    }

    pub(super) fn release_capacity<T>(&mut self, capacity: usize) -> Result<()> {
        let released = checked_element_bytes::<T>(capacity)?;
        self.owned_bytes = self
            .owned_bytes
            .checked_sub(released)
            .ok_or(ValidationError::ImageTooLarge)?;
        Ok(())
    }

    pub(super) fn account_elements<T>(&mut self, count: usize) -> Result<()> {
        let additional = count
            .checked_mul(size_of::<T>())
            .ok_or_else(allocation_overflow)?;
        let owned_bytes = self
            .owned_bytes
            .checked_add(additional)
            .ok_or_else(allocation_overflow)?;
        if owned_bytes > DEFAULT_MAX_DECODE_BYTES {
            return Err(allocation_too_large(owned_bytes));
        }
        self.owned_bytes = owned_bytes;
        Ok(())
    }

    fn ensure_additional(&self, additional: usize) -> Result<()> {
        let peak = self
            .owned_bytes
            .checked_add(additional)
            .ok_or_else(allocation_overflow)?;
        if peak > DEFAULT_MAX_DECODE_BYTES {
            return Err(allocation_too_large(peak));
        }
        Ok(())
    }
}

fn checked_element_bytes<T>(count: usize) -> Result<usize> {
    count
        .checked_mul(size_of::<T>())
        .ok_or_else(allocation_overflow)
}

pub(super) fn account_component_metadata_peak(
    siz_components: &[SizComponent],
    coding_overrides: &[Option<ComponentCoding>],
    quantization_overrides: &[Option<ComponentQuantization>],
    coding_default: &CodingDefaults,
    quantization_default: &ComponentQuantization,
    budget: &mut HeaderMarkerBudget,
) -> Result<()> {
    let component_count = siz_components.len();
    budget.account_elements::<ComponentParameters>(component_count)?;
    for idx in 0..component_count {
        let coding = coding_overrides[idx]
            .as_ref()
            .unwrap_or(&coding_default.component_coding);
        let quantization = quantization_overrides[idx]
            .as_ref()
            .unwrap_or(quantization_default);
        budget.account_elements::<(u8, u8)>(coding.parameters.precinct_exponents.len())?;
        budget.account_elements::<StepSize>(quantization.step_sizes.len())?;
    }
    Ok(())
}

pub(super) fn try_extend_progression_changes(
    destination: &mut Vec<ProgressionChange>,
    source: Vec<ProgressionChange>,
    budget: &mut HeaderMarkerBudget,
) -> Result<()> {
    let source_len = source.len();
    let source_capacity = source.capacity();
    let target_len = destination
        .len()
        .checked_add(source_len)
        .ok_or_else(allocation_overflow)?;
    budget.account_capacity::<ProgressionChange>(source_capacity)?;
    budget.try_reserve_len(destination, target_len)?;
    destination.extend(source);
    budget.release_capacity::<ProgressionChange>(source_capacity)?;
    Ok(())
}

/// The packet lengths the main header's PLM segments list, in order (see
/// [`count_plm_packet_lengths`]).
pub(super) fn try_collect_plm_packet_lengths(
    mut segments: Vec<PlmSegment<'_>>,
    tile_parts: &BitCursor<'_>,
    budget: &mut HeaderMarkerBudget,
) -> Result<Vec<u32>> {
    let segment_capacity = segments.capacity();
    let packet_count =
        count_plm_packet_lengths(&mut segments, tile_parts).map_err(|failure| failure.error)?;
    let mut packet_lengths = Vec::new();
    budget.try_reserve_len(&mut packet_lengths, packet_count)?;
    let mut beyond_count = false;
    visit_plm_packet_lengths(&segments, |length| {
        if packet_lengths.len() < packet_count {
            packet_lengths.push(length);
        } else {
            beyond_count = true;
        }
    })?;
    // The count walked the same lengths, so this holds; were it not to, the
    // index would outgrow what the budget allowed for.
    if beyond_count || packet_lengths.len() != packet_count {
        return Err(ValidationError::ImageTooLarge.into());
    }
    drop(segments);
    budget.release_capacity::<PlmSegment<'_>>(segment_capacity)?;
    Ok(packet_lengths)
}

#[cfg(test)]
mod tests;
