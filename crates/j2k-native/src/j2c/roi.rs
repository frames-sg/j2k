use alloc::vec::Vec;

use super::build::DecompositionLevelRecord;
use super::codestream::{ComponentParameters, ImageAndTileGrid, MainHeader, Transformation};
use super::decode::{DecodeAllocationBudget, TileRecords, WantedOutput};
use super::tile::{ResolutionLevelView, TileComponentView, TileToDecode};
use crate::tiles::Rect;
use crate::{direct_roi::absolute_idwt_windows, J2kRequiredBandRegion, Result};
use core::mem::size_of;

/// `output_region` is in final image coordinates. Tile bounds are projected
/// into the same component- and resolution-shrunk grid with outward rounding,
/// which may retain a boundary tile but never drops a contributor.
pub(crate) fn tile_intersects_output_region(
    tile_rect: Rect,
    grid: &ImageAndTileGrid,
    output_region: WantedOutput,
) -> bool {
    let x_shrink = grid
        .shared_separation
        .columns
        .saturating_mul(grid.resolution_divisor.columns)
        .max(1);
    let y_shrink = grid
        .shared_separation
        .rows
        .saturating_mul(grid.resolution_divisor.rows)
        .max(1);
    let region = output_region_rect(grid, output_region);
    let projected = Rect::spanning(
        tile_rect.x.start() / x_shrink..tile_rect.x.end().div_ceil(x_shrink),
        tile_rect.y.start() / y_shrink..tile_rect.y.end().div_ceil(y_shrink),
    );
    if projected.intersects(region) {
        return true;
    }
    if grid.shared_separation.columns != 1 || grid.shared_separation.rows != 1 {
        return false;
    }

    // WHY: A sample in a preceding tile can reach into the region. At the
    // image edge the first sample can instead lie in the next tile.
    let needed = |start: u32, end: u32, origin: u32, step: u32| {
        let first = origin.div_ceil(step);
        (start / step).max(first)..end.div_ceil(step).max(first.saturating_add(1))
    };
    grid.components.iter().any(|component| {
        let sx = u32::from(component.separation_x.get());
        let sy = u32::from(component.separation_y.get());
        if (sx, sy) == (1, 1) {
            return false;
        }
        let (x0, y0) = output_grid_offset(grid);
        let samples = Rect::spanning(
            needed(region.x.start(), region.x.end(), x0, sx),
            needed(region.y.start(), region.y.end(), y0, sy),
        );
        let tile = Rect {
            x: tile_rect.x.thinned(u64::from(sx) * u64::from(x_shrink)),
            y: tile_rect.y.thinned(u64::from(sy) * u64::from(y_shrink)),
        };
        !tile.is_empty() && tile.intersects(samples)
    })
}

pub(crate) fn output_region_rect(grid: &ImageAndTileGrid, output_region: WantedOutput) -> Rect {
    let (x_offset, y_offset) = output_grid_offset(grid);
    let x0 = output_region.upper_left.x.saturating_add(x_offset);
    let y0 = output_region.upper_left.y.saturating_add(y_offset);
    Rect::spanning(
        x0..x0.saturating_add(output_region.size.width),
        y0..y0.saturating_add(output_region.size.height),
    )
}

pub(crate) fn output_grid_offset(grid: &ImageAndTileGrid) -> (u32, u32) {
    let x_shrink_factor = grid
        .output_divisor()
        .map(|divisor| divisor.columns)
        .expect("validated JPEG 2000 horizontal shrink factors");
    let y_shrink_factor = grid
        .output_divisor()
        .map(|divisor| divisor.rows)
        .expect("validated JPEG 2000 vertical shrink factors");
    (
        grid.image_offset.x.div_ceil(x_shrink_factor),
        grid.image_offset.y.div_ceil(y_shrink_factor),
    )
}

#[derive(Debug)]
#[expect(
    clippy::struct_field_names,
    reason = "the repeated _windows suffix distinguishes the three ROI planning stages"
)]
pub(crate) struct RoiPlan {
    sub_band_windows: Vec<Option<Rect>>,
    idwt_windows: Vec<Option<Rect>>,
    final_windows: Vec<Option<Rect>>,
}

j2k_types::assert_move_only!(RoiPlan);

impl RoiPlan {
    /// The shared window planner operates on unit-sampled component grids.
    pub(crate) fn supports_components(components: &[ComponentParameters]) -> bool {
        components.iter().all(|component| {
            component.siz.separation_x.get() == 1 && component.siz.separation_y.get() == 1
        })
    }

    pub(crate) fn build(
        tile: &TileToDecode<'_>,
        main_header: &MainHeader<'_>,
        records: &TileRecords<'_>,
        output_region: WantedOutput,
        budget: &mut DecodeAllocationBudget,
    ) -> Result<Option<Self>> {
        if !Self::supports_components(&tile.components) {
            return Ok(None);
        }

        let mut sub_band_windows = Vec::new();
        budget.resize_new(&mut sub_band_windows, records.sub_bands.len(), None)?;
        let mut idwt_windows = Vec::new();
        budget.resize_new(&mut idwt_windows, records.decomposition_levels.len(), None)?;
        let mut final_windows = Vec::new();
        budget.resize_new(&mut final_windows, tile.components.len(), None)?;
        let mut plan = Self {
            sub_band_windows,
            idwt_windows,
            final_windows,
        };

        for (component_idx, component_parameters) in tile.components.iter().enumerate() {
            let resolution_tile = ResolutionLevelView::new(
                &TileComponentView::new(tile, component_parameters)?,
                component_parameters.resolution_levels() - 1 - main_header.omitted_resolutions,
            )?;

            let region = output_region_rect(&main_header.grid, output_region);
            let final_window = resolution_tile.area.intersect(region);
            if final_window.is_empty() {
                continue;
            }
            plan.final_windows[component_idx] = Some(final_window);

            let tile_decompositions = &records.tile_components[component_idx];
            let decompositions =
                &records.decomposition_levels[tile_decompositions.decomposition_levels.clone()];
            let active_len = decompositions
                .len()
                .saturating_sub(main_header.omitted_resolutions as usize);

            if active_len == 0 {
                plan.add_sub_band_window(tile_decompositions.ll_sub_band, final_window);
                continue;
            }

            let margin = roi_required_output_margin(component_parameters.transformation());
            let mut required_output = final_window;
            for local_decomposition_idx in (0..active_len).rev() {
                let decomposition_idx =
                    tile_decompositions.decomposition_levels.start + local_decomposition_idx;
                let decomposition = &decompositions[local_decomposition_idx];
                let expanded = required_output.expanded_within(margin, decomposition.combined_area);
                plan.add_idwt_window(decomposition_idx, expanded);

                let ll_window = plan.add_idwt_input_windows(decomposition, expanded, records);
                if local_decomposition_idx == 0 {
                    plan.add_sub_band_window(tile_decompositions.ll_sub_band, ll_window);
                } else {
                    required_output = ll_window;
                }
            }
        }

        Ok(Some(plan))
    }

    pub(crate) fn owned_bytes(&self) -> Result<usize> {
        self.sub_band_windows
            .capacity()
            .checked_add(self.idwt_windows.capacity())
            .and_then(|count| count.checked_add(self.final_windows.capacity()))
            .and_then(|count| count.checked_mul(size_of::<Option<Rect>>()))
            .ok_or(crate::ValidationError::ImageTooLarge.into())
    }

    pub(crate) fn code_block_required(&self, sub_band_index: usize, rect: Rect) -> bool {
        self.sub_band_windows
            .get(sub_band_index)
            .and_then(|window| *window)
            .is_some_and(|window| window.intersects(rect))
    }

    pub(crate) fn sub_band_window(&self, sub_band_index: usize) -> Option<Rect> {
        self.sub_band_windows
            .get(sub_band_index)
            .and_then(|window| *window)
    }

    pub(crate) fn idwt_window(&self, decomposition_idx: usize) -> Option<Rect> {
        self.idwt_windows
            .get(decomposition_idx)
            .and_then(|window| *window)
    }

    pub(crate) fn final_window(&self, component_index: usize) -> Option<Rect> {
        self.final_windows
            .get(component_index)
            .and_then(|window| *window)
    }

    fn add_sub_band_window(&mut self, sub_band_index: usize, window: Rect) {
        add_window(&mut self.sub_band_windows[sub_band_index], window);
    }

    fn add_idwt_window(&mut self, decomposition_idx: usize, window: Rect) {
        add_window(&mut self.idwt_windows[decomposition_idx], window);
    }

    fn add_idwt_input_windows(
        &mut self,
        decomposition: &DecompositionLevelRecord,
        output_window: Rect,
        records: &TileRecords<'_>,
    ) -> Rect {
        let hl = &records.sub_bands[decomposition.sub_bands[0]];
        let lh = &records.sub_bands[decomposition.sub_bands[1]];
        let hh = &records.sub_bands[decomposition.sub_bands[2]];

        let windows = absolute_idwt_windows(
            required_region_of_rect(output_window),
            decomposition.combined_area.into(),
            [
                low_band_rect(decomposition.combined_area).into(),
                hl.area.into(),
                lh.area.into(),
                hh.area.into(),
            ],
        );
        for (index, window) in decomposition
            .sub_bands
            .iter()
            .zip([windows.hl, windows.lh, windows.hh])
        {
            self.add_sub_band_window(*index, rect_of_required_region(window));
        }
        rect_of_required_region(windows.ll)
    }
}

fn add_window(slot: &mut Option<Rect>, window: Rect) {
    if window.is_empty() {
        return;
    }
    *slot = Some(slot.map_or(window, |existing| existing.union(window)));
}

fn low_band_rect(output_rect: Rect) -> Rect {
    Rect::spanning(
        output_rect.x.start().div_ceil(2)..output_rect.x.end().div_ceil(2),
        output_rect.y.start().div_ceil(2)..output_rect.y.end().div_ceil(2),
    )
}

pub(crate) fn roi_required_output_margin(transform: Transformation) -> u32 {
    crate::idwt_required_output_margin(transform.into())
}

fn required_region_of_rect(rect: Rect) -> J2kRequiredBandRegion {
    J2kRequiredBandRegion {
        x0: rect.x.start(),
        y0: rect.y.start(),
        x1: rect.x.end(),
        y1: rect.y.end(),
    }
}

fn rect_of_required_region(region: J2kRequiredBandRegion) -> Rect {
    Rect::spanning(region.x0..region.x1, region.y0..region.y1)
}

#[cfg(test)]
mod tests {
    use super::{tile_intersects_output_region, ImageAndTileGrid, Rect, WantedOutput};
    use crate::j2c::codestream::SizComponent;
    use crate::measures::{Dimensions, GridDivisor, Position};

    fn size_data(
        image_offset: (u32, u32),
        component_shrink: (u32, u32),
        resolution_shrink: (u32, u32),
    ) -> ImageAndTileGrid {
        ImageAndTileGrid {
            capabilities: 0,
            reference_grid: Dimensions {
                width: 515,
                height: 389,
            },
            image_offset: Position {
                x: image_offset.0,
                y: image_offset.1,
            },
            tile_size: Dimensions {
                width: 128,
                height: 128,
            },
            first_tile_offset: Position { x: 1, y: 1 },
            components: vec![SizComponent::of(8, false, (1, 1))],
            shared_separation: GridDivisor {
                columns: component_shrink.0,
                rows: component_shrink.1,
            },
            resolution_divisor: GridDivisor {
                columns: resolution_shrink.0,
                rows: resolution_shrink.1,
            },
        }
    }

    #[test]
    fn tile_intersection_handles_nonzero_image_and_tile_origins() {
        let grid = size_data((3, 5), (1, 1), (4, 2));
        let first_tile = Rect::spanning(3..129, 5..129);
        let next_tile = Rect::spanning(129..257, 5..129);
        let top_left = WantedOutput {
            upper_left: Position { x: 0, y: 0 },
            size: Dimensions {
                width: 8,
                height: 8,
            },
        };

        assert!(tile_intersects_output_region(first_tile, &grid, top_left));
        assert!(!tile_intersects_output_region(next_tile, &grid, top_left));
    }

    #[test]
    fn tile_intersection_combines_component_and_resolution_shrink() {
        let grid = size_data((3, 5), (2, 2), (2, 4));
        let tile = Rect::spanning(129..257, 129..257);

        assert!(tile_intersects_output_region(
            tile,
            &grid,
            WantedOutput {
                upper_left: Position { x: 31, y: 15 },
                size: Dimensions {
                    width: 2,
                    height: 2
                },
            }
        ));
        assert!(!tile_intersects_output_region(
            tile,
            &grid,
            WantedOutput {
                upper_left: Position { x: 0, y: 0 },
                size: Dimensions {
                    width: 8,
                    height: 8
                },
            }
        ));
    }
}
