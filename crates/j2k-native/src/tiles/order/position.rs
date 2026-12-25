// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::tiles::component::Component;
use crate::tiles::rect::Span;

/// Reference grid distances, both less than 2^55.
#[derive(Clone, Copy, Debug)]
pub(super) struct Steps {
    /// From one sample of the resolution level to the next:
    /// `XRsiz` * 2^(NL - r).
    sample: u64,
    /// From one precinct to the next: `XRsiz` * 2^(`PPx` + NL - r).
    precinct: u64,
}

impl Steps {
    pub(super) fn of(component: &Component, resolution: u8) -> Option<(Self, Self)> {
        let size = component.precinct_size(resolution)?;
        let n = component.levels().checked_sub(resolution)?;
        let (xrsiz, yrsiz) = component.subsampling();
        let steps = |subsampling: u8, exponent: u8| {
            let sample = u64::from(subsampling) << n;
            Self {
                sample,
                precinct: sample << exponent,
            }
        };
        Some((
            steps(xrsiz, size.x_exponent()),
            steps(yrsiz, size.y_exponent()),
        ))
    }

    /// The position of the first precinct of a resolution level that is not
    /// empty.
    ///
    /// Sample m of the level is at m * `sample`. If its first sample in the
    /// tile is where a precinct starts, that is the position. If not, the
    /// precinct has started before the tile, and its position is the start of
    /// the tile. This is what the conditions in B.12.1.3 amount to.
    pub(super) fn first(self, tile: Span) -> Option<u32> {
        let first_sample = u64::from(tile.start()).next_multiple_of(self.sample);
        if first_sample.is_multiple_of(self.precinct) {
            within(tile, first_sample)
        } else {
            Some(tile.start())
        }
    }

    /// After the first precinct, starts coincide with multiples of `precinct`
    /// inside the tile. Each multiple is a sample position in this resolution,
    /// so the positions increase strictly even with subsampling.
    pub(super) fn next(self, tile: Span, position: u32) -> Option<u32> {
        let position = u64::from(position);
        within(tile, position - position % self.precinct + self.precinct)
    }
}

fn within(tile: Span, position: u64) -> Option<u32> {
    u32::try_from(position).ok().filter(|&p| p < tile.end())
}
