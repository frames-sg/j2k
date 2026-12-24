// SPDX-License-Identifier: MIT OR Apache-2.0

//! Parameters that must be refused.

use crate::tiles::tests::common::Parameters;
use crate::tiles::{
    CellSize, CodeBlockGrid, Component, ComponentParameters, GeometryError, Rect, Span, Tile,
    TileError, MAX_COMPONENTS,
};
use std::prelude::rust_2021::*;
use std::vec;

fn error_of(change: impl Fn(&mut Parameters)) -> Option<GeometryError> {
    let mut p = Parameters::plain(2, (15, 15));
    change(&mut p);
    Component::new(&ComponentParameters {
        xrsiz: p.xrsiz,
        yrsiz: p.yrsiz,
        levels: p.levels,
        xcb: p.xcb,
        ycb: p.ycb,
        precincts: &p.precincts,
    })
    .err()
}

#[test]
fn component_parameters() {
    assert_eq!(error_of(|_| ()), None);
    assert_eq!(error_of(|p| p.xrsiz = 0), Some(GeometryError::Subsampling));
    assert_eq!(error_of(|p| p.yrsiz = 0), Some(GeometryError::Subsampling));
    let count = Some(GeometryError::PrecinctCount);
    assert_eq!(error_of(|p| p.levels = 1), count);
    assert_eq!(error_of(|p| p.levels = 32), count);
    assert_eq!(error_of(|p| p.precincts.clear()), count);
    for levels in [33, 34, 254, 255] {
        let error = error_of(|p| {
            p.levels = levels;
            p.precincts = vec![(15, 15); usize::from(levels) + 1];
        });
        assert_eq!(error, Some(GeometryError::Levels));
    }
}

#[test]
fn code_block_exponents() {
    for (xcb, ycb) in (0..=255).flat_map(|x| (0..=255).map(move |y| (x, y))) {
        let allowed = xcb >= 2 && ycb >= 2 && xcb <= 10 && ycb <= 10 && xcb + ycb <= 12;
        let error = error_of(|p| (p.xcb, p.ycb) = (xcb, ycb));
        assert_eq!(error, (!allowed).then_some(GeometryError::CodeBlockSize));
    }
}

#[test]
fn precinct_exponents() {
    for r in 0..=2 {
        for exponents in (0..=255).flat_map(|e| [(e, 1), (1, e)]) {
            let least = exponents.0.min(exponents.1);
            let allowed = exponents.0.max(exponents.1) <= 15 && (r == 0 || least > 0);
            let error = error_of(|p| p.precincts[usize::from(r)] = exponents);
            let expected = GeometryError::PrecinctSize { resolution: r };
            assert_eq!(error, (!allowed).then_some(expected));
        }
    }
    assert_eq!((CellSize::new(16, 0), CellSize::new(0, 16)), (None, None));
}

#[test]
fn rectangles_and_tiles() {
    assert_eq!(Span::new(3, 2), None);
    assert_eq!((Rect::new(3, 0, 2, 9), Rect::new(0, 3, 9, 2)), (None, None));

    let component = Parameters::plain(0, (15, 15)).component();
    let area = Rect::new(1, 1, 2, 2).unwrap();
    let error = |area, components: &[Component], layers| Tile::new(area, components, layers).err();
    assert_eq!(error(area, &[component], 1), None);
    for empty in [Rect::new(1, 1, 1, 2), Rect::new(1, 1, 2, 1)] {
        let found = error(empty.unwrap(), &[component], 1);
        assert_eq!(found, Some(TileError::EmptyArea));
    }
    assert_eq!(error(area, &[component], 0), Some(TileError::NoLayers));
    assert_eq!(error(area, &[], 1), Some(TileError::NoComponents));
    let mut many = vec![component; usize::from(MAX_COMPONENTS)];
    assert_eq!(error(area, &many, 1), None);
    many.push(component);
    assert_eq!(error(area, &many, 1), Some(TileError::TooManyComponents));
    many.resize(65_537, component);
    assert_eq!(error(area, &many, 1), Some(TileError::TooManyComponents));
}

/// A precinct and a sub-band that are not of the same resolution level.
#[test]
fn precinct_outside_the_sub_band() {
    let size = CellSize::new(2, 2).unwrap();
    let grid = |band: (u32, u32), precinct: (u32, u32)| {
        let band = Rect::new(band.0, 0, band.1, 8).unwrap();
        let precinct = Rect::new(precinct.0, 0, precinct.1, 8).unwrap();
        let across = CodeBlockGrid::new(band, precinct, size)?;

        // The same downwards.
        let turn = |rect: Rect| Rect {
            x: rect.y,
            y: rect.x,
        };
        let down = CodeBlockGrid::new(turn(band), turn(precinct), size)?;
        assert_eq!(
            (down.columns(), down.rows()),
            (across.rows(), across.columns())
        );
        Ok((across.columns(), across.rows()))
    };
    let outside = Err(GeometryError::PrecinctOutsideSubBand);
    assert_eq!(grid((5, 15), (0, 8)), Ok((1, 2)));
    // They touch.
    assert_eq!(grid((8, 15), (0, 8)), Ok((0, 2)));
    // Apart, but not more than up to the next code-block boundary.
    assert_eq!(grid((7, 15), (0, 5)), Ok((0, 2)));
    assert_eq!(grid((8, 15), (0, 5)), Ok((0, 2)));
    assert_eq!(grid((0, 5), (8, 16)), Ok((0, 2)));
    // A boundary and at least one whole cell between them.
    assert_eq!(grid((12, 15), (0, 8)), outside);
    assert_eq!(grid((0, 4), (8, 16)), outside);
    // A sub-band without width has no columns wherever the precinct is.
    assert_eq!(grid((3, 3), (8, 16)), Ok((0, 2)));
    assert_eq!(grid((99, 99), (8, 16)), Ok((0, 2)));
}
