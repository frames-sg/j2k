// SPDX-License-Identifier: MIT OR Apache-2.0

//! SIZ (T.800 A.5.1), with its components in memory the decode pays for.

use alloc::vec::Vec;
use core::mem::size_of;

use super::read::read_segment;
use super::{ImageAndTileGrid, SizComponent};
use crate::error::{Result, ValidationError};
use crate::headers::segments::SizStart;
use crate::headers::View;
use crate::measures::{Dimensions, GridDivisor, Position};
use crate::reader::BitCursor;
use crate::try_reserve_decode_elements;

/// Read SIZ. Its components may take `max_component_bytes`, which is checked
/// before any of them is read.
pub(super) fn size_marker(
    reader: &mut BitCursor<'_>,
    max_component_bytes: usize,
) -> Result<ImageAndTileGrid> {
    let start = SizStart::parse(reader.remaining_bytes().unwrap_or_default())?;
    let mut components = Vec::new();
    let count = usize::from(start.component_count());
    let affordable = max_component_bytes / size_of::<SizComponent>();
    if count > affordable {
        return Err(ValidationError::ImageTooLarge.into());
    }
    try_reserve_decode_elements(&mut components, count)?;
    if components.capacity() > affordable {
        return Err(ValidationError::ImageTooLarge.into());
    }

    let siz = read_segment(reader, |_| start.finish())?;
    components.extend(siz.components().iter());

    let (area, (tile_width, tile_height)) = (siz.image_area(), siz.tile_size());
    let first_tile = siz.tile_origin();
    let grid = ImageAndTileGrid {
        capabilities: siz.capabilities(),
        reference_grid: Dimensions {
            width: area.x1,
            height: area.y1,
        },
        image_offset: Position {
            x: area.x0,
            y: area.y0,
        },
        tile_size: Dimensions {
            width: tile_width.get(),
            height: tile_height.get(),
        },
        first_tile_offset: Position {
            x: first_tile.0,
            y: first_tile.1,
        },
        shared_separation: shared_separation(&components),
        components,
        resolution_divisor: GridDivisor {
            columns: 1,
            rows: 1,
        },
    };
    // When all components share one separation, the image is their grid. It
    // has no samples if the image area holds no multiple of the separation.
    if grid.checked_output_size()?.is_empty() {
        return Err(ValidationError::InvalidDimensions.into());
    }
    Ok(grid)
}

/// The sample separation (`XRsiz`, `YRsiz`) that all components have, or 1 if
/// they differ. Components that are all subsampled alike make an image that is
/// smaller than the reference grid, so the output shrinks with them.
fn shared_separation(components: &[SizComponent]) -> GridDivisor {
    let of = |component: &SizComponent| GridDivisor {
        columns: component.separation_x.get().into(),
        rows: component.separation_y.get().into(),
    };
    let first = components.first().map(of);
    first
        .filter(|&first| components.iter().all(|component| of(component) == first))
        .unwrap_or(GridDivisor {
            columns: 1,
            rows: 1,
        })
}
