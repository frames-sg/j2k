// SPDX-License-Identifier: MIT OR Apache-2.0

//! Tiles and samples against counting single points on small grids.

use std::ops::Range;
use std::prelude::rust_2021::*;
use std::vec;

use crate::headers::segments::{Rect, Siz};
use crate::headers::View;

/// One direction of a small grid: image, tile start, tile size.
#[derive(Clone, Debug)]
struct Line {
    image: Range<u32>,
    tile_start: u32,
    tile_size: u32,
}

impl Line {
    /// All valid lines with an image that ends at `limit` or before.
    fn all(limit: u32) -> Vec<Self> {
        let mut lines = Vec::new();
        for end in 1..=limit {
            for start in 0..end {
                for tile_start in 0..=start {
                    for tile_size in start - tile_start + 1..=limit + 1 {
                        lines.push(Self {
                            image: start..end,
                            tile_start,
                            tile_size,
                        });
                    }
                }
            }
        }
        lines
    }

    /// The image points of each tile, found by walking along the line.
    fn tiles(&self) -> Vec<Vec<u32>> {
        let mut tiles = vec![Vec::new()];
        let mut left_in_tile = self.tile_size;
        for point in self.tile_start..self.image.end {
            if left_in_tile == 0 {
                tiles.push(Vec::new());
                left_in_tile = self.tile_size;
            }
            left_in_tile -= 1;
            if self.image.contains(&point) {
                tiles.last_mut().unwrap().push(point);
            }
        }
        tiles
    }
}

fn siz_bytes(x: &Line, y: &Line, separation: [u8; 2]) -> Vec<u8> {
    let mut bytes = vec![0; 4];
    for (x, y) in [
        (x.image.end, y.image.end),
        (x.image.start, y.image.start),
        (x.tile_size, y.tile_size),
        (x.tile_start, y.tile_start),
    ] {
        bytes.extend(x.to_be_bytes());
        bytes.extend(y.to_be_bytes());
    }
    bytes.extend([0, 1, 7, separation[0], separation[1]]);
    bytes
}

/// Checks that `found` holds exactly the points of `expected`.
fn assert_points(found: Range<u32>, expected: &[u32]) {
    assert_eq!(found.collect::<Vec<_>>(), expected);
}

/// The numbers of the samples that lie on one of the points.
fn samples_on(points: &[u32], separation: u8) -> Vec<u32> {
    let on_point = |sample: &u32| points.contains(&(sample * u32::from(separation)));
    (0..100).filter(on_point).collect()
}

fn check(x: &Line, y: &Line, separation: [u8; 2]) {
    let bytes = siz_bytes(x, y, separation);
    let siz = Siz::parse(&bytes).unwrap().segment;
    let component = siz.components().get(0).unwrap();
    let (columns, rows) = (x.tiles(), y.tiles());
    assert_eq!(siz.tiles_across() as usize, columns.len(), "{x:?}");
    assert_eq!(siz.tiles_down() as usize, rows.len(), "{y:?}");
    let mut index = 0;
    for row in &rows {
        for column in &columns {
            let tile = siz.tile(index).unwrap();
            assert_points(tile.x0..tile.x1, column);
            assert_points(tile.y0..tile.y1, row);
            assert_eq!(tile.width() as usize, column.len());
            assert_eq!(tile.height() as usize, row.len());
            let samples = component.samples(tile);
            assert_points(samples.x0..samples.x1, &samples_on(column, separation[0]));
            assert_points(samples.y0..samples.y1, &samples_on(row, separation[1]));
            index += 1;
        }
    }
    assert_eq!(siz.tile_count(), index);
    assert_eq!(siz.tile(index), None);
}

#[test]
fn every_line_up_to_7_points() {
    let limit = if cfg!(miri) { 3 } else { 7 };
    let other = Line {
        image: 2..5,
        tile_start: 1,
        tile_size: 2,
    };
    for line in Line::all(limit) {
        for separation in 1..=4 {
            check(&line, &other, [separation, 1]);
            check(&other, &line, [3, separation]);
        }
    }
}

#[test]
fn every_grid_up_to_4_by_4_points() {
    let limit = if cfg!(miri) { 2 } else { 4 };
    let lines = Line::all(limit);
    for x in &lines {
        for y in &lines {
            check(x, y, [2, 3]);
        }
    }
}

#[test]
fn example_of_clause_b_4() {
    // 1432 by 954 with the offset (152, 234), tiles of 396 by 297.
    let x = Line {
        image: 152..1432,
        tile_start: 0,
        tile_size: 396,
    };
    let y = Line {
        image: 234..954,
        tile_start: 0,
        tile_size: 297,
    };
    let bytes = siz_bytes(&x, &y, [2, 2]);
    let siz = Siz::parse(&bytes).unwrap().segment;
    let component = siz.components().get(0).unwrap();
    assert_eq!((siz.tiles_across(), siz.tiles_down()), (4, 4));
    let rect = |x0, y0, x1, y1| Rect { x0, y0, x1, y1 };
    assert_eq!(siz.tile(0), Some(rect(152, 234, 396, 297)));
    assert_eq!(siz.tile(5), Some(rect(396, 297, 792, 594)));
    assert_eq!(siz.tile(15), Some(rect(1188, 891, 1432, 954)));
    assert_eq!(siz.tile(16), None);
    let samples = |index| component.samples(siz.tile(index).unwrap());
    assert_eq!(samples(0), rect(76, 117, 198, 149));
    assert_eq!(samples(5), rect(198, 149, 396, 297));
    assert_eq!(samples(15), rect(594, 446, 716, 477));
    assert_eq!(component.samples(siz.image_area()), rect(76, 117, 716, 477));
}

#[test]
fn the_far_end_of_the_grid() {
    const MAX: u32 = u32::MAX;
    let line = |image, tile_start, tile_size| Line {
        image,
        tile_start,
        tile_size,
    };
    let short = line(0..1, 0, 1);
    let tile = |x: &Line, index| {
        let bytes = siz_bytes(x, &short, [1, 1]);
        let siz = Siz::parse(&bytes).unwrap().segment;
        siz.tile(index).map(|tile| tile.x0..tile.x1)
    };
    let one = line(MAX - 1..MAX, 0, MAX);
    assert_eq!(tile(&one, 0), Some(MAX - 1..MAX));
    assert_eq!(tile(&one, 1), None);
    let past_the_end = line(MAX - 1..MAX, MAX - 2, MAX);
    assert_eq!(tile(&past_the_end, 0), Some(MAX - 1..MAX));
    let two = line(0..MAX, 0, MAX - 1);
    assert_eq!(tile(&two, 0), Some(0..MAX - 1));
    assert_eq!(tile(&two, 1), Some(MAX - 1..MAX));
    assert_eq!(tile(&two, 2), None);
    assert_eq!(tile(&two, MAX), None);
}
