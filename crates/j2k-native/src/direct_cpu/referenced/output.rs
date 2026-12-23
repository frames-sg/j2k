// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::direct_cpu::plan_view::ReferencedPlanView;
use crate::error::{DecodingError, Result};
use crate::J2kReferencedTilePlan;

use super::super::{DirectComponentPlane, J2kDirectCpuScratch};

/// One decoded component plane borrowed from retained direct CPU scratch.
#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
pub struct J2kDirectDecodedPlane<'a> {
    pub(in crate::direct_cpu) dimensions: (u32, u32),
    pub(in crate::direct_cpu) bit_depth: u8,
    pub(in crate::direct_cpu) samples: &'a [f32],
}

impl<'a> J2kDirectDecodedPlane<'a> {
    /// Full reduced-resolution plane dimensions.
    #[must_use]
    pub const fn dimensions(self) -> (u32, u32) {
        self.dimensions
    }

    /// Declared component precision.
    #[must_use]
    pub const fn bit_depth(self) -> u8 {
        self.bit_depth
    }

    /// Row-major reconstructed samples.
    #[must_use]
    pub const fn samples(self) -> &'a [f32] {
        self.samples
    }
}

/// Gray, RGB, or RGBA decoded planes borrowed from retained direct CPU scratch.
#[doc(hidden)]
#[derive(Debug)]
pub struct J2kDirectDecodedComponents<'a> {
    pub(in crate::direct_cpu) dimensions: (u32, u32),
    pub(in crate::direct_cpu) planes: [Option<J2kDirectDecodedPlane<'a>>; 4],
    pub(in crate::direct_cpu) component_count: usize,
}

impl J2kDirectDecodedComponents<'_> {
    /// Full reduced-resolution plane dimensions.
    #[must_use]
    pub const fn dimensions(&self) -> (u32, u32) {
        self.dimensions
    }

    /// Number of decoded planes: one for Gray, three for RGB, or four for RGBA.
    #[must_use]
    pub const fn component_count(&self) -> usize {
        self.component_count
    }

    /// Return one decoded component plane.
    #[must_use]
    pub fn plane(&self, index: usize) -> Option<J2kDirectDecodedPlane<'_>> {
        self.planes.get(index).copied().flatten()
    }
}

pub(in crate::direct_cpu) fn decoded_components<'scratch>(
    plan: ReferencedPlanView<'_>,
    scratch: &'scratch J2kDirectCpuScratch,
) -> Result<J2kDirectDecodedComponents<'scratch>> {
    let dimensions = plan.output_dimensions();
    let component_count = plan.component_count();
    let tiles = plan.geometry().tiles();
    let (first, rest) = tiles
        .split_first()
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    let bit_depths = output_bit_depths(first, component_count, dimensions)?;
    for tile in rest {
        if output_bit_depths(tile, component_count, dimensions)? != bit_depths {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
    }
    if scratch.component_planes.len() < component_count {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    let mut planes = [None, None, None, None];
    for component in 0..component_count {
        planes[component] = Some(decoded_plane(
            &scratch.component_planes[component],
            dimensions,
            bit_depths[component],
        )?);
    }
    Ok(J2kDirectDecodedComponents {
        dimensions,
        planes,
        component_count,
    })
}

fn output_bit_depths(
    tile: &J2kReferencedTilePlan,
    count: usize,
    dimensions: (u32, u32),
) -> Result<&[u8]> {
    let depths = match count {
        1 => tile
            .grayscale_geometry()
            .filter(|g| g.dimensions == dimensions)
            .map(|g| core::slice::from_ref(&g.bit_depth)),
        3 => tile
            .color_geometry()
            .filter(|g| g.dimensions == dimensions && g.component_plans.len() == count)
            .map(|g| g.bit_depths.as_slice()),
        4 => tile
            .rgba_geometry()
            .filter(|g| g.dimensions == dimensions && g.component_plans.len() == count)
            .map(|g| g.bit_depths.as_slice()),
        _ => None,
    };
    depths.ok_or_else(|| DecodingError::CodeBlockDecodeFailure.into())
}

fn decoded_plane(
    plane: &DirectComponentPlane,
    dimensions: (u32, u32),
    bit_depth: u8,
) -> Result<J2kDirectDecodedPlane<'_>> {
    if (plane.width, plane.height) != dimensions
        || plane.samples.len() != super::super::checked_area(dimensions.0, dimensions.1)?
    {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    Ok(J2kDirectDecodedPlane {
        dimensions,
        bit_depth,
        samples: &plane.samples,
    })
}
