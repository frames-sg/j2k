// SPDX-License-Identifier: MIT OR Apache-2.0

//! Splitting a tiled image into rectangles of whole tiles that each fit a
//! device-memory budget.

use std::ops::Range;

use crate::Error;

/// A tile's output rectangle `(x, y, width, height)`, as
/// `j2k_native::Image::output_tile_rects` reports it.
pub(super) type TileRect = (u32, u32, u32, u32);

/// The image's tiles by row, in raster order.
pub(super) struct TileGrid<'t> {
    rows: Vec<&'t [TileRect]>,
}

/// A rectangle of whole tiles that one plan and one command buffer decode:
/// either whole tile rows, or a run of tiles within one row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct TileGroup {
    rows: Range<usize>,
    columns: Range<usize>,
}

impl TileGroup {
    /// The group's two halves, by rows when it has several and by tiles
    /// otherwise, or `None` for a single tile.
    pub(super) fn split(&self) -> Option<(Self, Self)> {
        let halves = |range: &Range<usize>| {
            let middle = range.start + range.len() / 2;
            (range.start..middle, middle..range.end)
        };
        if self.rows.len() > 1 {
            let (first, second) = halves(&self.rows);
            return Some((
                Self {
                    rows: first,
                    columns: self.columns.clone(),
                },
                Self {
                    rows: second,
                    columns: self.columns.clone(),
                },
            ));
        }
        if self.columns.len() < 2 {
            return None;
        }
        let (first, second) = halves(&self.columns);
        Some((
            Self {
                rows: self.rows.clone(),
                columns: first,
            },
            Self {
                rows: self.rows.clone(),
                columns: second,
            },
        ))
    }
}

/// Consecutive whole rows being gathered into one group, and their cost.
struct Band {
    rows: Range<usize>,
    cost: usize,
}

impl<'t> TileGrid<'t> {
    /// The grid of `tiles`, which must be in raster order.
    pub(super) fn new(tiles: &'t [TileRect]) -> Result<Self, Error> {
        let same_row = |left: &TileRect, right: &TileRect| left.1 == right.1;
        let row_count = tiles.chunk_by(same_row).count();
        let mut rows = crate::batch_allocation::try_vec(row_count, "J2K Metal tile grid rows")?;
        rows.extend(tiles.chunk_by(same_row));
        Ok(Self { rows })
    }

    pub(super) fn tile_count(&self) -> usize {
        self.rows.iter().map(|row| row.len()).sum()
    }

    /// The group's output rectangle `(x, y, width, height)`.
    pub(super) fn rect(&self, group: &TileGroup) -> TileRect {
        let first_row = self.rows.get(group.rows.start).copied().unwrap_or_default();
        let columns = first_row.get(group.columns.clone()).unwrap_or_default();
        let (Some(&(x, y, _, _)), Some(&(last_x, _, last_width, _))) =
            (columns.first(), columns.last())
        else {
            return (0, 0, 0, 0);
        };
        let height = self
            .rows
            .get(group.rows.clone())
            .unwrap_or_default()
            .iter()
            .filter_map(|row| row.first())
            .map(|&(_, _, _, height)| height)
            .sum();
        (x, y, last_x + last_width - x, height)
    }

    /// Groups the tiles into rectangles whose summed `cost` stays within
    /// `budget`: as many whole rows as fit, or, for a row that doesn't fit
    /// by itself, as many consecutive tiles of it as fit. A tile whose own
    /// cost is over the budget is a group of its own. The groups are in
    /// raster order, in a vector with room to split every group down to
    /// single tiles.
    pub(super) fn groups(
        &self,
        cost: impl Fn(&TileRect) -> usize,
        budget: usize,
    ) -> Result<Vec<TileGroup>, Error> {
        let mut groups =
            crate::batch_allocation::try_vec(self.tile_count(), "J2K Metal tile groups")?;
        let mut band: Option<Band> = None;
        for (index, row) in self.rows.iter().copied().enumerate() {
            let row_cost = row.iter().map(&cost).fold(0usize, usize::saturating_add);
            if row_cost > budget {
                self.push_band(&mut groups, band.take());
                push_row_runs(&mut groups, index, row, &cost, budget);
                continue;
            }
            let joins = band.as_ref().is_some_and(|band| {
                band.cost.saturating_add(row_cost) <= budget
                    && self
                        .rows
                        .get(band.rows.start)
                        .is_some_and(|first| same_columns(first, row))
            });
            band = match band.take() {
                Some(band) if joins => Some(Band {
                    rows: band.rows.start..index + 1,
                    cost: band.cost + row_cost,
                }),
                previous => {
                    self.push_band(&mut groups, previous);
                    Some(Band {
                        rows: index..index + 1,
                        cost: row_cost,
                    })
                }
            };
        }
        self.push_band(&mut groups, band);
        Ok(groups)
    }

    fn push_band(&self, groups: &mut Vec<TileGroup>, band: Option<Band>) {
        if let Some(band) = band {
            let columns = self.rows.get(band.rows.start).map_or(0, |row| row.len());
            groups.push(TileGroup {
                rows: band.rows,
                columns: 0..columns,
            });
        }
    }
}

fn push_row_runs(
    groups: &mut Vec<TileGroup>,
    row_index: usize,
    row: &[TileRect],
    cost: &impl Fn(&TileRect) -> usize,
    budget: usize,
) {
    let mut start = 0;
    let mut run_cost = 0usize;
    for (column, tile) in row.iter().enumerate() {
        let tile_cost = cost(tile);
        if column > start && run_cost.saturating_add(tile_cost) > budget {
            groups.push(TileGroup {
                rows: row_index..row_index + 1,
                columns: start..column,
            });
            start = column;
            run_cost = 0;
        }
        run_cost = run_cost.saturating_add(tile_cost);
    }
    if start < row.len() {
        groups.push(TileGroup {
            rows: row_index..row_index + 1,
            columns: start..row.len(),
        });
    }
}

fn same_columns(left: &[TileRect], right: &[TileRect]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| (left.0, left.2) == (right.0, right.2))
}

#[cfg(test)]
mod tests {
    use super::{TileGrid, TileRect};

    /// The output rectangles of a `width` x `height` image in `tile` tiles.
    fn grid(width: u32, height: u32, tile: u32) -> Vec<TileRect> {
        let mut tiles = Vec::new();
        for y in (0..height).step_by(tile as usize) {
            for x in (0..width).step_by(tile as usize) {
                tiles.push((x, y, tile.min(width - x), tile.min(height - y)));
            }
        }
        tiles
    }

    fn area(tile: &TileRect) -> usize {
        tile.2 as usize * tile.3 as usize
    }

    fn rects(tiles: &[TileRect], budget: usize) -> Vec<TileRect> {
        let grid = TileGrid::new(tiles).expect("tile grid");
        let groups = grid.groups(area, budget).expect("tile groups");
        groups.iter().map(|group| grid.rect(group)).collect()
    }

    #[test]
    fn whole_rows_join_while_they_fit() {
        let tiles = grid(200, 136, 64);
        assert_eq!(
            rects(&tiles, 200 * 64 * 2),
            [(0, 0, 200, 128), (0, 128, 200, 8)]
        );
    }

    #[test]
    fn a_row_over_the_budget_splits_into_runs() {
        let tiles = grid(200, 136, 64);
        assert_eq!(
            rects(&tiles, 64 * 64 * 2),
            [
                (0, 0, 128, 64),
                (128, 0, 72, 64),
                (0, 64, 128, 64),
                (128, 64, 72, 64),
                (0, 128, 200, 8),
            ]
        );
    }

    #[test]
    fn a_tile_over_the_budget_is_its_own_group() {
        let tiles = grid(128, 64, 64);
        let grid = TileGrid::new(&tiles).expect("tile grid");
        let groups = grid.groups(area, 10).expect("tile groups");
        let rects: Vec<_> = groups.iter().map(|group| grid.rect(group)).collect();
        assert_eq!(rects, [(0, 0, 64, 64), (64, 0, 64, 64)]);
        assert!(groups.iter().all(|group| group.split().is_none()));
    }

    #[test]
    fn a_group_splits_by_rows_then_by_tiles() {
        let tiles = grid(200, 136, 64);
        let grid = TileGrid::new(&tiles).expect("tile grid");
        let all = grid.groups(area, usize::MAX).expect("tile groups");
        assert_eq!(all.len(), 1);
        assert_eq!(grid.rect(&all[0]), (0, 0, 200, 136));
        let (top, bottom) = all[0].split().expect("three rows split");
        assert_eq!(
            (grid.rect(&top), grid.rect(&bottom)),
            ((0, 0, 200, 64), (0, 64, 200, 72))
        );
        let (left, right) = top.split().expect("four tiles split");
        assert_eq!(
            (grid.rect(&left), grid.rect(&right)),
            ((0, 0, 128, 64), (128, 0, 72, 64))
        );
    }
}
