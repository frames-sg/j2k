// SPDX-License-Identifier: MIT OR Apache-2.0

use super::destination_groups::{plan_dense_destination_regions, DenseDestinationRegion};
use crate::{
    allocation::HostPhaseBudget,
    context::CudaContext,
    error::CudaError,
    kernels::j2k_store_batch_launch_geometry,
    memory::{CudaDeviceBufferRange, CudaExternalDeviceBufferViewMut},
};

#[derive(Clone, Copy)]
pub(super) struct ExternalDestinationRules {
    pub(super) alignment: usize,
    pub(super) context_error: &'static str,
    pub(super) alignment_error: &'static str,
    pub(super) incomplete_coverage_error: Option<&'static str>,
}

pub(super) fn validate_external_destination(
    context: &CudaContext,
    destination: &CudaExternalDeviceBufferViewMut<'_>,
    plan: &StoreBatchPlan,
    rules: ExternalDestinationRules,
) -> Result<u64, CudaError> {
    if !context.is_same_context(destination.context()) {
        return Err(CudaError::InvalidArgument {
            message: rules.context_error.to_string(),
        });
    }
    if destination.byte_len() < plan.total_bytes {
        return Err(CudaError::OutputTooSmall {
            required: plan.total_bytes,
            have: destination.byte_len(),
        });
    }
    if !destination
        .device_ptr()
        .is_multiple_of(rules.alignment as u64)
    {
        return Err(CudaError::InvalidArgument {
            message: rules.alignment_error.to_string(),
        });
    }
    if plan.requires_zero_fill {
        if let Some(message) = rules.incomplete_coverage_error {
            return Err(CudaError::InvalidArgument {
                message: message.to_string(),
            });
        }
    }
    Ok(destination.device_ptr())
}

#[derive(Clone, Copy)]
pub(super) enum NativeSampleStorage {
    U8,
    U16,
    I16,
}

impl NativeSampleStorage {
    pub(super) const fn bytes_per_sample(self) -> usize {
        match self {
            Self::U8 => std::mem::size_of::<u8>(),
            Self::U16 => std::mem::size_of::<u16>(),
            Self::I16 => std::mem::size_of::<i16>(),
        }
    }

    pub(super) const fn max_precision(self) -> u32 {
        match self {
            Self::U8 => 8,
            Self::U16 | Self::I16 => 16,
        }
    }
}

struct StoreBatchItemPlan {
    range_index: usize,
    active: bool,
}

pub(super) struct StoreBatchPlan {
    items: Vec<StoreBatchItemPlan>,
    pub(super) ranges: Vec<CudaDeviceBufferRange>,
    pub(super) total_bytes: usize,
    pub(super) max_pixels: usize,
    pub(super) active_count: usize,
    pub(super) requires_zero_fill: bool,
}

impl StoreBatchPlan {
    pub(super) fn build<'a, T>(
        targets: &'a [T],
        channels: usize,
        bytes_per_sample: usize,
        mut budget: HostPhaseBudget,
        incomplete_coverage_error: Option<&'static str>,
        mut validate: impl FnMut(
            &'a T,
            Option<&'a T>,
        ) -> Result<(DenseDestinationRegion, usize), CudaError>,
    ) -> Result<Self, CudaError> {
        let mut regions = budget.try_vec_with_capacity(targets.len())?;
        let mut active = budget.try_vec_with_capacity(targets.len())?;
        let mut max_pixels = 0usize;
        let mut active_count = 0usize;
        let mut previous = None;
        for target in targets {
            let (region, pixels) = validate(target, previous)?;
            previous = Some(target);
            regions.push(region);
            active.push(pixels != 0);
            if pixels != 0 {
                active_count = active_count
                    .checked_add(1)
                    .ok_or(CudaError::LengthTooLarge { len: usize::MAX })?;
                max_pixels = max_pixels.max(pixels);
            }
        }
        let destinations =
            plan_dense_destination_regions(&regions, channels, bytes_per_sample, &mut budget)?;
        if destinations.requires_zero_fill {
            if let Some(message) = incomplete_coverage_error {
                return Err(CudaError::InvalidArgument {
                    message: message.to_string(),
                });
            }
        }
        let mut items = budget.try_vec_with_capacity(targets.len())?;
        items.extend(
            destinations
                .item_range_indices
                .iter()
                .copied()
                .zip(active)
                .map(|(range_index, active)| StoreBatchItemPlan {
                    range_index,
                    active,
                }),
        );
        if active_count != 0 && j2k_store_batch_launch_geometry(max_pixels, active_count).is_none()
        {
            return Err(CudaError::LengthTooLarge { len: active_count });
        }
        Ok(Self {
            items,
            ranges: destinations.ranges,
            total_bytes: destinations.total_bytes,
            max_pixels,
            active_count,
            requires_zero_fill: destinations.requires_zero_fill,
        })
    }

    pub(super) fn active_targets<'a, T>(
        &'a self,
        targets: &'a [T],
        output_base: u64,
    ) -> impl Iterator<Item = Result<(&'a T, u64), CudaError>> + 'a {
        targets
            .iter()
            .zip(&self.items)
            .filter(|(_, item)| item.active)
            .map(move |(target, item)| {
                let range = self.ranges[item.range_index];
                let offset = u64::try_from(range.offset)
                    .map_err(|_| CudaError::LengthTooLarge { len: range.offset })?;
                let output = output_base
                    .checked_add(offset)
                    .ok_or(CudaError::LengthTooLarge { len: usize::MAX })?;
                Ok((target, output))
            })
    }
}
