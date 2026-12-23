// SPDX-License-Identifier: MIT OR Apache-2.0

/// Code-block style, Table A.19. The default has no option set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent options, each a bit of Table A.19"
)]
pub(crate) struct Style {
    /// Selective arithmetic coding bypass (D.6): from the fifth coded bit-plane
    /// on, only the cleanup passes use the arithmetic coder.
    pub(crate) bypass: bool,
    /// All contexts return to their initial states before each coding pass.
    pub(crate) reset_contexts: bool,
    /// Every coding pass ends its codeword segment.
    pub(crate) terminate_each_pass: bool,
    /// Contexts treat the rows below the current stripe as insignificant (D.7).
    pub(crate) vertically_causal: bool,
    /// Segments end as D.4.2 and D.6 prescribe. The decoder has no use for it.
    pub(crate) predictable_termination: bool,
    /// Every cleanup pass ends with the segmentation symbol 1010 (D.5).
    pub(crate) segmentation_symbols: bool,
}

/// First coding pass that bypasses the arithmetic coder: the significance
/// propagation pass of the fifth coded bit-plane (Table D.9).
const FIRST_RAW_PASS: u32 = 10;

impl Style {
    /// Reads the style byte of an `SPcod` or `SPcoc` parameter. The two top bits,
    /// which T.800 allows decoders to ignore, are ignored.
    #[must_use]
    #[cfg(test)]
    pub(crate) const fn from_bits(bits: u8) -> Self {
        Self {
            bypass: bits & 0x01 != 0,
            reset_contexts: bits & 0x02 != 0,
            terminate_each_pass: bits & 0x04 != 0,
            vertically_causal: bits & 0x08 != 0,
            predictable_termination: bits & 0x10 != 0,
            segmentation_symbols: bits & 0x20 != 0,
        }
    }

    /// The style byte of an `SPcod` or `SPcoc` parameter.
    #[must_use]
    #[cfg(test)]
    pub(crate) const fn to_bits(self) -> u8 {
        self.bypass as u8
            | (self.reset_contexts as u8) << 1
            | (self.terminate_each_pass as u8) << 2
            | (self.vertically_causal as u8) << 3
            | (self.predictable_termination as u8) << 4
            | (self.segmentation_symbols as u8) << 5
    }

    /// Whether coding pass `pass`, counted from 0, takes its bits directly from
    /// the segment instead of through the arithmetic coder (Table D.9).
    #[must_use]
    pub(crate) const fn is_raw(self, pass: u32) -> bool {
        self.bypass && pass >= FIRST_RAW_PASS && !matches!(PassKind::of(pass), PassKind::Cleanup)
    }

    /// Whether a codeword segment ends after coding pass `pass`, counted from 0,
    /// when more passes follow (Tables D.8 and D.9). The last pass of a block
    /// always ends its segment.
    #[must_use]
    pub(crate) const fn terminates_after(self, pass: u32) -> bool {
        self.terminate_each_pass
            || self.bypass
                && pass + 1 >= FIRST_RAW_PASS
                && !matches!(PassKind::of(pass), PassKind::Significance)
    }

    /// Whether a codeword segment ends after one of the passes from `first` up to
    /// but not including `end`.
    pub(crate) fn terminates_within(self, first: u32, end: u32) -> bool {
        (first..end).any(|pass| self.terminates_after(pass))
    }
}

/// The sub-band a code-block belongs to, which selects a column of Table D.1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Orientation {
    /// Low-pass in both directions.
    LL,
    /// Horizontal high-pass.
    HL,
    /// Vertical high-pass.
    LH,
    /// High-pass in both directions.
    HH,
}

/// The three coding passes of D.3.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PassKind {
    /// Significance propagation pass (D.3.1).
    Significance,
    /// Magnitude refinement pass (D.3.3).
    Refinement,
    /// Cleanup pass (D.3.4).
    Cleanup,
}

impl PassKind {
    /// The kind of coding pass `pass`, counted from 0. The first bit-plane has a
    /// cleanup pass only, all others have three passes.
    #[must_use]
    pub(crate) const fn of(pass: u32) -> Self {
        match pass % 3 {
            0 => Self::Cleanup,
            1 => Self::Significance,
            _ => Self::Refinement,
        }
    }
}

/// How many bit-planes the first `passes` passes reach.
pub(crate) const fn planes_of(passes: u32) -> u32 {
    if passes == 0 {
        0
    } else {
        plane_of(passes - 1) + 1
    }
}

/// Number of the bit-plane that a pass codes, counted from the highest one.
pub(crate) const fn plane_of(pass: u32) -> u32 {
    pass.div_ceil(3)
}

/// The number of passes that `bitplanes` bit-planes have.
pub(crate) const fn max_passes(bitplanes: u32) -> u32 {
    (3 * bitplanes).saturating_sub(2)
}

#[cfg(test)]
mod tests {
    use super::{max_passes, planes_of, Style};

    #[test]
    fn style_byte_round_trips() {
        for bits in 0..=0xFF {
            assert_eq!(Style::from_bits(bits).to_bits(), bits & 0x3F);
        }
    }

    #[test]
    fn planes_and_passes_agree() {
        assert_eq!(planes_of(0), 0);
        for passes in 1..200 {
            let planes = planes_of(passes);
            assert!(max_passes(planes) >= passes);
            assert!(max_passes(planes - 1) < passes);
        }
    }

    #[test]
    fn terminations_follow_tables_d8_and_d9() {
        let bypass = Style {
            bypass: true,
            ..Style::default()
        };
        let every = Style {
            terminate_each_pass: true,
            ..bypass
        };
        for pass in 0..30 {
            assert!(!Style::default().terminates_after(pass));
            assert!(every.terminates_after(pass));
            assert!(!Style::default().is_raw(pass));
        }
        let raw: [u32; 6] = [10, 11, 13, 14, 16, 17];
        let ends: [u32; 7] = [9, 11, 12, 14, 15, 17, 18];
        for pass in 0..=18 {
            assert_eq!(bypass.is_raw(pass), raw.contains(&pass), "{pass}");
            assert_eq!(
                bypass.terminates_after(pass),
                ends.contains(&pass),
                "{pass}"
            );
        }
    }
}
