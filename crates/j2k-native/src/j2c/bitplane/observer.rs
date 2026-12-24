// SPDX-License-Identifier: MIT OR Apache-2.0

use super::super::block::{PassKind, PassObserver};
use crate::profile::{self, ProfileInstant};

/// Time spent in the coding passes of classic code-blocks.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
#[expect(clippy::struct_field_names, reason = "fields expose microsecond units")]
pub(crate) struct J2kBlockDecodeStats {
    pub(crate) sigprop_us: u128,
    pub(crate) magref_us: u128,
    pub(crate) cleanup_us: u128,
    pub(crate) bypass_us: u128,
}

/// Adds the time of every pass to a [`J2kBlockDecodeStats`].
pub(super) struct RecordedPasses<'a> {
    stats: &'a mut J2kBlockDecodeStats,
    started: Option<ProfileInstant>,
}

impl<'a> RecordedPasses<'a> {
    pub(super) fn new(stats: &'a mut J2kBlockDecodeStats) -> Self {
        Self {
            stats,
            started: None,
        }
    }
}

impl PassObserver for RecordedPasses<'_> {
    fn begin(&mut self) {
        self.started = profile::profile_now(true);
    }

    fn end(&mut self, kind: PassKind, raw: bool) {
        let total = match kind {
            _ if raw => &mut self.stats.bypass_us,
            PassKind::Significance => &mut self.stats.sigprop_us,
            PassKind::Refinement => &mut self.stats.magref_us,
            PassKind::Cleanup => &mut self.stats.cleanup_us,
        };
        *total += profile::elapsed_us(self.started.take());
    }
}
