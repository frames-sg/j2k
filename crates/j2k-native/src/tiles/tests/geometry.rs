// SPDX-License-Identifier: MIT OR Apache-2.0

//! The geometry against a version that looks at every sample.
//!
//! A sample belongs to a component if its reference grid point is a multiple of
//! the subsampling (B.2). Every second sample of a level goes to the next lower
//! resolution level and the low-pass sub-band, the others to the high-pass one
//! (B.5 and Annex F). Precincts and code-blocks are the cells of partitions
//! anchored at 0 (B.6, B.7). Nothing here divides and rounds a corner.

use crate::tiles::tests::common::{random_area, Parameters, Random};
use crate::tiles::{CodeBlockGrid, Orientation, Rect, Span};
use std::collections::BTreeSet;
use std::prelude::rust_2021::*;

/// The samples in a rectangle.
fn samples(area: Rect) -> BTreeSet<(u32, u32)> {
    (area.y.start()..area.y.end())
        .flat_map(|y| (area.x.start()..area.x.end()).map(move |x| (y, x)))
        .collect()
}

/// The coordinates kept from `tile` by keeping each `spacing`-th, from
/// `offset` on, and numbering them from there.
fn kept(tile: &[u32], spacing: u32, offset: u32) -> Vec<u32> {
    let belongs = |v: &&u32| **v % spacing == offset;
    tile.iter().filter(belongs).map(|v| v / spacing).collect()
}

fn product(columns: &[u32], rows: &[u32]) -> BTreeSet<(u32, u32)> {
    let row = |&y: &u32| columns.iter().map(move |&x| (y, x));
    rows.iter().flat_map(row).collect()
}

/// The samples of a tile-component on both axes.
struct Samples {
    x: Vec<u32>,
    y: Vec<u32>,
}

impl Samples {
    fn of_component(tile: Rect, parameters: &Parameters) -> Self {
        let points = |span: Span| (span.start()..span.end()).collect::<Vec<_>>();
        Self {
            x: kept(&points(tile.x), parameters.xrsiz.into(), 0),
            y: kept(&points(tile.y), parameters.yrsiz.into(), 0),
        }
    }

    fn resolution(&self, n: u8) -> BTreeSet<(u32, u32)> {
        product(&kept(&self.x, 1 << n, 0), &kept(&self.y, 1 << n, 0))
    }

    fn sub_band(&self, level: u8, orientation: Orientation) -> BTreeSet<(u32, u32)> {
        let half = (1 << level) / 2;
        let (x, y) = match orientation {
            Orientation::Ll => (0, 0),
            Orientation::Hl => (half, 0),
            Orientation::Lh => (0, half),
            Orientation::Hh => (half, half),
        };
        product(&kept(&self.x, 1 << level, x), &kept(&self.y, 1 << level, y))
    }
}

fn cell(sample: (u32, u32), x_exponent: u8, y_exponent: u8) -> (u32, u32) {
    (sample.0 >> y_exponent, sample.1 >> x_exponent)
}

fn check_component(tile: Rect, parameters: &Parameters) {
    let component = parameters.component();
    let samples_of = Samples::of_component(tile, parameters);
    assert_eq!(
        samples(component.area(tile)),
        product(&samples_of.x, &samples_of.y)
    );
    for r in 0..=parameters.levels {
        check_resolution(tile, parameters, &samples_of, r);
    }
    assert_eq!(component.resolution(tile, parameters.levels + 1), None);
}

fn check_resolution(tile: Rect, parameters: &Parameters, samples_of: &Samples, r: u8) {
    let resolution = parameters.component().resolution(tile, r).unwrap();
    let expected = samples_of.resolution(parameters.levels - r);
    assert_eq!(samples(resolution.area()), expected);

    // Precincts: the cells with samples, in raster order.
    let (ppx, ppy) = parameters.precincts[usize::from(r)];
    let cells: BTreeSet<_> = expected.iter().map(|&s| cell(s, ppx, ppy)).collect();
    let across: BTreeSet<_> = cells.iter().map(|&(_, x)| x).collect();
    let down: BTreeSet<_> = cells.iter().map(|&(y, _)| y).collect();
    assert_eq!(resolution.precinct_count(), cells.len() as u64);
    if !cells.is_empty() {
        assert_eq!(resolution.precincts_wide() as usize, across.len());
        assert_eq!(resolution.precincts_high() as usize, down.len());
    }

    let half = u8::from(r > 0);
    for &orientation in resolution.orientations() {
        let band = samples_of.sub_band(resolution.decomposition_level(), orientation);
        assert_eq!(samples(resolution.sub_band(orientation).unwrap()), band);
        let mut found = 0;
        for (k, &number) in (0..).zip(&cells) {
            let belongs = |s: &&(u32, u32)| cell(**s, ppx - half, ppy - half) == number;
            let inside: BTreeSet<_> = band.iter().filter(belongs).copied().collect();
            found += inside.len();
            check_precinct(&resolution, orientation, k, &inside, parameters);
        }
        assert_eq!(found, band.len(), "every sample is in one precinct");
    }
    assert_eq!(resolution.precinct(resolution.precinct_count()), None);
}

/// `inside` has the samples of the sub-band that belong to precinct `k`.
fn check_precinct(
    resolution: &crate::tiles::Resolution,
    orientation: Orientation,
    k: u64,
    inside: &BTreeSet<(u32, u32)>,
    parameters: &Parameters,
) {
    let band = resolution.sub_band(orientation).unwrap();
    let precinct = resolution.precinct(k).unwrap();
    let mut common = samples(band);
    common.retain(|&(y, x)| {
        (precinct.x.start()..precinct.x.end()).contains(&x)
            && (precinct.y.start()..precinct.y.end()).contains(&y)
    });
    assert_eq!(&common, inside);

    let size = resolution.code_block_size();
    let whole = |span: Span, xcb: u8| span.len().min(1 << xcb);
    assert_eq!(size.width(), whole(precinct.x, parameters.xcb));
    assert_eq!(size.height(), whole(precinct.y, parameters.ycb));

    let blocks: BTreeSet<_> = inside
        .iter()
        .map(|&s| cell(s, size.x_exponent(), size.y_exponent()))
        .collect();
    let grid = CodeBlockGrid::new(band, precinct, size).unwrap();
    assert_eq!(grid.count(), blocks.len() as u64);
    for (index, &(y, x)) in (0..).zip(&blocks) {
        let (row, column) = (index / grid.columns(), index % grid.columns());
        let belongs = |s: &&(u32, u32)| cell(**s, size.x_exponent(), size.y_exponent()) == (y, x);
        let expected: BTreeSet<_> = inside.iter().filter(belongs).copied().collect();
        assert_eq!(samples(grid.code_block(column, row).unwrap()), expected);
        let (left, top) = grid.corner();
        assert_eq!(x * size.width(), left + column * size.width());
        assert_eq!(y * size.height(), top + row * size.height());
    }
    assert_eq!(grid.code_block(grid.columns(), 0), None);
    assert_eq!(grid.code_block(0, grid.rows()), None);
}

/// Up to 32 by 32 points, all parameters random.
#[test]
fn random_small_tiles() {
    let mut random = Random(1);
    for _ in 0..3000 {
        let end = random.between(1, 32);
        let tile = random_area(&mut random, end);
        let (levels, exponent) = (random.small(0, 5), random.small(1, 5));
        check_component(tile, &Parameters::random(&mut random, levels, exponent));
    }
}

/// On one axis everything small: all spans up to 17, subsampling up to 4, up to
/// 3 levels and all precinct widths up to 8.
#[test]
fn all_small_spans() {
    for (x0, x1) in (0..17).flat_map(|x0| (x0 + 1..=17).map(move |x1| (x0, x1))) {
        let tile = Rect::new(x0, 3, x1, 5).unwrap();
        for (xrsiz, levels, ppx) in (1..=4)
            .flat_map(|xrsiz| (0..=3).map(move |levels| (xrsiz, levels)))
            .flat_map(|(xrsiz, levels)| (1..=3).map(move |ppx| (xrsiz, levels, ppx)))
        {
            let mut parameters = Parameters::plain(levels, (ppx, 2));
            parameters.precincts[0].0 = ppx - 1;
            (parameters.xrsiz, parameters.xcb) = (xrsiz, 2);
            check_component(tile, &parameters);
        }
    }
}

/// A sub-band or precinct can be empty in one direction only.
#[test]
fn counts_each_direction_on_its_own() {
    // One column at x = 4: the HL sub-band has no width, LL and LH have one.
    let tile = Rect::new(4, 0, 5, 9).unwrap();
    let component = Parameters::plain(1, (15, 15)).component();
    let resolution = component.resolution(tile, 1).unwrap();
    let grid = |orientation| {
        let band = resolution.sub_band(orientation).unwrap();
        let precinct = resolution.precinct(0).unwrap();
        CodeBlockGrid::new(band, precinct, resolution.code_block_size()).unwrap()
    };
    let hl = grid(Orientation::Hl);
    assert_eq!((hl.columns(), hl.rows(), hl.count()), (0, 1, 0));
    let lh = grid(Orientation::Lh);
    assert_eq!((lh.columns(), lh.rows(), lh.count()), (1, 1, 1));

    // Subsampling by 4 leaves no column between 1 and 4, but two rows.
    let mut parameters = Parameters::plain(0, (0, 0));
    parameters.xrsiz = 4;
    let tile = Rect::new(1, 6, 4, 8).unwrap();
    let resolution = parameters.component().resolution(tile, 0).unwrap();
    assert_eq!(
        (resolution.precincts_wide(), resolution.precincts_high()),
        (0, 2)
    );
    assert_eq!(resolution.precinct_count(), 0);
    assert_eq!(resolution.precinct(0), None);
}
