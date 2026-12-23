// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared by the tests: a random number generator, random tiles, and the
//! definitions of Annex B in their plainest form.

use crate::tiles::{Component, ComponentParameters, Rect, Tile};
use std::prelude::rust_2021::*;
use std::vec;

/// A small generator (a linear congruential one, upper bits used) so that every
/// run has the same cases.
pub(crate) struct Random(pub u64);

impl Random {
    /// A number from `low` to `high`, both included.
    pub(crate) fn between(&mut self, low: u32, high: u32) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let range = u64::from(high - low) + 1;
        low + u32::try_from((self.0 >> 33) % range).unwrap()
    }

    pub(crate) fn small(&mut self, low: u8, high: u8) -> u8 {
        u8::try_from(self.between(low.into(), high.into())).unwrap()
    }
}

/// The parameters of a component in a form that owns its precinct sizes.
#[derive(Clone, Debug)]
pub(crate) struct Parameters {
    pub(crate) xrsiz: u8,
    pub(crate) yrsiz: u8,
    pub(crate) levels: u8,
    pub(crate) xcb: u8,
    pub(crate) ycb: u8,
    pub(crate) precincts: Vec<(u8, u8)>,
}

impl Parameters {
    /// Without subsampling, with code-blocks of 64 by 64 and the same precinct
    /// size at all resolution levels.
    pub(crate) fn plain(levels: u8, precinct: (u8, u8)) -> Self {
        Self {
            xrsiz: 1,
            yrsiz: 1,
            levels,
            xcb: 6,
            ycb: 6,
            precincts: vec![precinct; usize::from(levels) + 1],
        }
    }

    pub(crate) fn random(random: &mut Random, levels: u8, exponent: u8) -> Self {
        let mut size = |least| (random.small(least, exponent), random.small(least, exponent));
        let precincts = (0..=levels).map(|r| size(u8::from(r > 0))).collect();
        Self {
            xrsiz: random.small(1, 5),
            yrsiz: random.small(1, 5),
            levels,
            xcb: random.small(2, 4),
            ycb: random.small(2, 4),
            precincts,
        }
    }

    pub(crate) fn component(&self) -> Component {
        Component::new(&ComponentParameters {
            xrsiz: self.xrsiz,
            yrsiz: self.yrsiz,
            levels: self.levels,
            xcb: self.xcb,
            ycb: self.ycb,
            precincts: &self.precincts,
        })
        .unwrap()
    }
}

/// A rectangle of at least one point that ends at most at `end`.
pub(crate) fn random_area(random: &mut Random, end: u32) -> Rect {
    let (x0, y0) = (random.between(0, end - 1), random.between(0, end - 1));
    let (x1, y1) = (random.between(x0 + 1, end), random.between(y0 + 1, end));
    Rect::new(x0, y0, x1, y1).unwrap()
}

/// A tile that owns its components.
#[derive(Clone, Debug)]
pub(crate) struct OwnedTile {
    pub(crate) area: Rect,
    pub(crate) parameters: Vec<Parameters>,
    pub(crate) components: Vec<Component>,
    pub(crate) layers: u8,
}

impl OwnedTile {
    pub(crate) fn new(area: Rect, parameters: Vec<Parameters>, layers: u8) -> Self {
        let components = parameters.iter().map(Parameters::component).collect();
        Self {
            area,
            parameters,
            components,
            layers,
        }
    }

    /// Up to five components with different numbers of levels. Some are equal to
    /// the one before.
    pub(crate) fn random(random: &mut Random, end: u32) -> Self {
        let area = random_area(random, end);
        let mut parameters: Vec<Parameters> = Vec::new();
        for _ in 0..random.between(1, 5) {
            let (levels, exponent) = (random.small(0, 4), random.small(1, 4));
            let next = match parameters.last() {
                Some(last) if random.between(0, 1) == 0 => last.clone(),
                _ => Parameters::random(random, levels, exponent),
            };
            parameters.push(next);
        }
        Self::new(area, parameters, random.small(1, 4))
    }

    pub(crate) fn tile(&self) -> Tile<'_> {
        Tile::new(self.area, &self.components, self.layers).unwrap()
    }
}
