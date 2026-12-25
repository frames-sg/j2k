// SPDX-License-Identifier: MIT OR Apache-2.0

use core::mem::size_of;

use alloc::vec::Vec;
use j2k_core::{try_host_vec_with_capacity, BufferError, DEFAULT_MAX_HOST_ALLOCATION_BYTES};

use crate::J2kError;

pub(crate) fn element_bytes<T>(count: usize, what: &'static str) -> Result<usize, J2kError> {
    count
        .checked_mul(size_of::<T>())
        .ok_or(J2kError::Buffer(BufferError::SizeOverflow { what }))
}

pub(crate) fn checked_retained_bytes(
    first: usize,
    second: usize,
    what: &'static str,
) -> Result<usize, J2kError> {
    let retained = first
        .checked_add(second)
        .ok_or(J2kError::Buffer(BufferError::SizeOverflow { what }))?;
    if retained > DEFAULT_MAX_HOST_ALLOCATION_BYTES {
        return Err(J2kError::Buffer(BufferError::AllocationTooLarge {
            requested: retained,
            cap: DEFAULT_MAX_HOST_ALLOCATION_BYTES,
            what,
        }));
    }
    Ok(retained)
}

pub(crate) fn checked_add_bytes(
    total: &mut usize,
    additional: usize,
    what: &'static str,
) -> Result<(), J2kError> {
    *total = checked_retained_bytes(*total, additional, what)?;
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AllocationBudget {
    live_bytes: usize,
}

impl AllocationBudget {
    pub(crate) fn for_inspection(live_bytes: usize) -> Result<Self, J2kError> {
        Self::new(live_bytes, "JPEG 2000 inspection metadata")
    }

    pub(crate) fn for_recode(live_bytes: usize) -> Result<Self, J2kError> {
        Self::new(live_bytes, "HTJ2K recode retained owners")
    }

    fn new(live_bytes: usize, what: &'static str) -> Result<Self, J2kError> {
        checked_retained_bytes(live_bytes, 0, what)?;
        Ok(Self { live_bytes })
    }

    pub(crate) fn include_bytes(
        &mut self,
        bytes: usize,
        what: &'static str,
    ) -> Result<(), J2kError> {
        checked_add_bytes(&mut self.live_bytes, bytes, what)
    }

    pub(crate) fn try_vec<T>(
        &mut self,
        count: usize,
        what: &'static str,
    ) -> Result<Vec<T>, J2kError> {
        let requested_bytes = element_bytes::<T>(count, what)?;
        checked_retained_bytes(self.live_bytes, requested_bytes, what)?;
        let values = try_host_vec_with_capacity(count).map_err(|error| {
            J2kError::Buffer(BufferError::HostAllocationFailed {
                bytes: error.requested_bytes(),
                what,
            })
        })?;
        let actual_bytes = element_bytes::<T>(values.capacity(), what)?;
        self.include_bytes(actual_bytes, what)?;
        Ok(values)
    }

    pub(crate) fn release_capacity<T>(&mut self, capacity: usize) -> Result<(), J2kError> {
        let bytes = element_bytes::<T>(capacity, "released JPEG 2000 metadata")?;
        self.live_bytes =
            self.live_bytes
                .checked_sub(bytes)
                .ok_or(J2kError::InternalInvariant {
                    what: "inspection allocation accounting underflow",
                })?;
        Ok(())
    }

    pub(crate) const fn live_bytes(self) -> usize {
        self.live_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inspection_charges_actual_capacity_and_releases_it_once() {
        let mut budget = AllocationBudget::for_inspection(0).unwrap();
        let values = budget.try_vec::<u16>(3, "components").unwrap();
        let capacity = values.capacity();
        assert_eq!(budget.live_bytes(), capacity * size_of::<u16>());
        drop(values);
        budget.release_capacity::<u16>(capacity).unwrap();
        assert_eq!(budget.live_bytes(), 0);
        assert!(matches!(
            budget.release_capacity::<u16>(capacity),
            Err(J2kError::InternalInvariant { .. })
        ));
    }

    #[test]
    fn inspection_accepts_the_exact_cap_and_rejects_one_over() {
        let cap = DEFAULT_MAX_HOST_ALLOCATION_BYTES;
        assert_eq!(
            AllocationBudget::for_inspection(cap).unwrap().live_bytes(),
            cap
        );
        assert!(matches!(
            AllocationBudget::for_inspection(cap + 1),
            Err(J2kError::Buffer(BufferError::AllocationTooLarge {
                requested, cap: limit, what: "JPEG 2000 inspection metadata",
            })) if requested == cap + 1 && limit == cap
        ));
    }

    #[test]
    fn aggregate_arithmetic_overflow_is_typed() {
        let mut budget = AllocationBudget::for_inspection(1).unwrap();
        assert!(matches!(
            budget.try_vec::<u8>(usize::MAX, "test inspection metadata"),
            Err(J2kError::Buffer(BufferError::SizeOverflow { .. }))
        ));
        assert_eq!(budget.live_bytes(), 1);
    }
}
