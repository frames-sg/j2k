// SPDX-License-Identifier: MIT OR Apache-2.0

use core::{
    hash::{Hash, Hasher},
    mem::size_of,
};
use std::sync::Arc;

use j2k::DecodeRequest;
use j2k_core::{Downscale, PixelFormat, Rect};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum PreparedPlanKind {
    DirectGray,
    DirectColor,
    RegionScaledColor,
    PreparedGray,
    PreparedColor,
    #[cfg(target_os = "macos")]
    PreparedOperationGray,
    #[cfg(target_os = "macos")]
    PreparedOperationColor,
}

#[derive(Clone, Copy, Debug)]
enum PreparedPlanInput<'a> {
    Contents(&'a [u8]),
    ArcIdentity(&'a Arc<[u8]>),
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PreparedPlanCacheKey<'a> {
    input: PreparedPlanInput<'a>,
    format: PixelFormat,
    roi: Option<Rect>,
    reduction_levels: u8,
    request: Option<DecodeRequest>,
    kind: PreparedPlanKind,
}

impl Hash for PreparedPlanCacheKey<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.kind.hash(state);
        self.format.hash(state);
        self.roi.hash(state);
        self.reduction_levels.hash(state);
        self.request.hash(state);
        match self.input {
            PreparedPlanInput::Contents(input) => {
                0_u8.hash(state);
                hash_contents_sample(input, state);
            }
            PreparedPlanInput::ArcIdentity(input) => {
                1_u8.hash(state);
                Arc::as_ptr(input).addr().hash(state);
                input.len().hash(state);
            }
        }
    }
}

/// Covers the main header of typical codestreams.
const DIGEST_PREFIX_BYTES: usize = 4096;
const DIGEST_SUFFIX_BYTES: usize = 1024;
const DIGEST_WINDOWS: usize = 64;
const DIGEST_WINDOW_BYTES: usize = 64;
pub(crate) const DIGEST_SAMPLED_BYTES: usize =
    DIGEST_PREFIX_BYTES + DIGEST_SUFFIX_BYTES + DIGEST_WINDOWS * DIGEST_WINDOW_BYTES;

/// Sampling bounds hashing work on large inputs. The cache limits full
/// comparisons per digest and input length because unsampled bytes can differ.
fn hash_contents_sample<H: Hasher>(input: &[u8], state: &mut H) {
    input.len().hash(state);
    if input.len() <= DIGEST_SAMPLED_BYTES {
        state.write(input);
        return;
    }
    let (prefix, rest) = input.split_at(DIGEST_PREFIX_BYTES);
    let (middle, suffix) = rest.split_at(rest.len() - DIGEST_SUFFIX_BYTES);
    state.write(prefix);
    // `middle` is longer than DIGEST_WINDOWS * DIGEST_WINDOW_BYTES, so the
    // stride is at least one window and every window lies inside it.
    let stride = middle.len() / DIGEST_WINDOWS;
    for window in middle
        .chunks(stride)
        .take(DIGEST_WINDOWS)
        .map(|chunk| &chunk[..DIGEST_WINDOW_BYTES])
    {
        state.write(window);
    }
    state.write(suffix);
}

impl<'a> PreparedPlanCacheKey<'a> {
    pub(crate) const fn direct_gray(input: &'a [u8], format: PixelFormat) -> Self {
        Self {
            input: PreparedPlanInput::Contents(input),
            format,
            roi: None,
            reduction_levels: 0,
            request: None,
            kind: PreparedPlanKind::DirectGray,
        }
    }

    pub(crate) const fn direct_color(input: &'a [u8], format: PixelFormat) -> Self {
        Self {
            input: PreparedPlanInput::Contents(input),
            format,
            roi: None,
            reduction_levels: 0,
            request: None,
            kind: PreparedPlanKind::DirectColor,
        }
    }

    pub(crate) fn region_scaled_color(
        input: &'a [u8],
        format: PixelFormat,
        roi: Rect,
        scale: Downscale,
    ) -> Self {
        Self {
            input: PreparedPlanInput::Contents(input),
            format,
            roi: Some(roi),
            reduction_levels: u8::try_from(scale.denominator().trailing_zeros()).unwrap_or(u8::MAX),
            request: None,
            kind: PreparedPlanKind::RegionScaledColor,
        }
    }

    /// Keyed by source identity, region and reduction so it never matches the
    /// source's own prepared plan.
    #[cfg(target_os = "macos")]
    pub(crate) const fn prepared_operation(
        input: &'a Arc<[u8]>,
        roi: Rect,
        reduction_levels: u8,
        format: PixelFormat,
        color: bool,
    ) -> Self {
        Self {
            input: PreparedPlanInput::ArcIdentity(input),
            format,
            roi: Some(roi),
            reduction_levels,
            request: None,
            kind: if color {
                PreparedPlanKind::PreparedOperationColor
            } else {
                PreparedPlanKind::PreparedOperationGray
            },
        }
    }

    pub(crate) const fn prepared_gray(
        input: &'a Arc<[u8]>,
        request: DecodeRequest,
        format: PixelFormat,
    ) -> Self {
        Self {
            input: PreparedPlanInput::ArcIdentity(input),
            format,
            roi: None,
            reduction_levels: 0,
            request: Some(request),
            kind: PreparedPlanKind::PreparedGray,
        }
    }

    pub(crate) const fn prepared_color(
        input: &'a Arc<[u8]>,
        request: DecodeRequest,
        format: PixelFormat,
    ) -> Self {
        Self {
            input: PreparedPlanInput::ArcIdentity(input),
            format,
            roi: None,
            reduction_levels: 0,
            request: Some(request),
            kind: PreparedPlanKind::PreparedColor,
        }
    }

    pub(super) fn input_len(self) -> usize {
        match self.input {
            PreparedPlanInput::Contents(input) => input.len(),
            PreparedPlanInput::ArcIdentity(input) => retained_arc_bytes(input),
        }
    }

    pub(super) fn compared_len(self) -> usize {
        match self.input {
            PreparedPlanInput::Contents(input) => input.len(),
            PreparedPlanInput::ArcIdentity(input) => input.len(),
        }
    }

    pub(super) const fn compared_contents(self) -> Option<&'a [u8]> {
        match self.input {
            PreparedPlanInput::Contents(input) => Some(input),
            PreparedPlanInput::ArcIdentity(_) => None,
        }
    }
}

enum OwnedPreparedPlanInput {
    Contents(Vec<u8>),
    /// Contents held in an allocation the cached value owns and counts in
    /// its own weight.
    ValueContents(Arc<[u8]>),
    ArcIdentity(Arc<[u8]>),
}

pub(super) struct OwnedPreparedPlanCacheKey {
    input: OwnedPreparedPlanInput,
    format: PixelFormat,
    roi: Option<Rect>,
    reduction_levels: u8,
    request: Option<DecodeRequest>,
    kind: PreparedPlanKind,
}

impl OwnedPreparedPlanCacheKey {
    pub(super) fn try_from_borrowed(
        key: PreparedPlanCacheKey<'_>,
    ) -> Result<Self, std::collections::TryReserveError> {
        let input = match key.input {
            PreparedPlanInput::Contents(source) => {
                let mut owned = Vec::new();
                owned.try_reserve_exact(source.len())?;
                owned.extend_from_slice(source);
                OwnedPreparedPlanInput::Contents(owned)
            }
            PreparedPlanInput::ArcIdentity(source) => {
                OwnedPreparedPlanInput::ArcIdentity(source.clone())
            }
        };
        Ok(Self::with_input(key, input))
    }

    pub(super) fn sharing_value_contents(
        key: PreparedPlanCacheKey<'_>,
        input: Arc<[u8]>,
    ) -> Option<Self> {
        (key.compared_contents()? == input.as_ref())
            .then(|| Self::with_input(key, OwnedPreparedPlanInput::ValueContents(input)))
    }

    fn with_input(key: PreparedPlanCacheKey<'_>, input: OwnedPreparedPlanInput) -> Self {
        Self {
            input,
            format: key.format,
            roi: key.roi,
            reduction_levels: key.reduction_levels,
            request: key.request,
            kind: key.kind,
        }
    }

    pub(super) const fn shares_value_contents(&self) -> bool {
        matches!(self.input, OwnedPreparedPlanInput::ValueContents(_))
    }

    pub(super) fn matches(&self, key: PreparedPlanCacheKey<'_>) -> bool {
        let input_matches = match (&self.input, key.input) {
            (OwnedPreparedPlanInput::Contents(owned), PreparedPlanInput::Contents(input)) => {
                owned.as_slice() == input
            }
            (OwnedPreparedPlanInput::ValueContents(owned), PreparedPlanInput::Contents(input)) => {
                owned.as_ref() == input
            }
            (OwnedPreparedPlanInput::ArcIdentity(owned), PreparedPlanInput::ArcIdentity(input)) => {
                Arc::ptr_eq(owned, input)
            }
            (
                OwnedPreparedPlanInput::Contents(_) | OwnedPreparedPlanInput::ValueContents(_),
                PreparedPlanInput::ArcIdentity(_),
            )
            | (OwnedPreparedPlanInput::ArcIdentity(_), PreparedPlanInput::Contents(_)) => false,
        };
        input_matches
            && self.format == key.format
            && self.roi == key.roi
            && self.reduction_levels == key.reduction_levels
            && self.request == key.request
            && self.kind == key.kind
    }

    pub(super) fn compared_len(&self) -> usize {
        match &self.input {
            OwnedPreparedPlanInput::Contents(input) => input.len(),
            OwnedPreparedPlanInput::ValueContents(input)
            | OwnedPreparedPlanInput::ArcIdentity(input) => input.len(),
        }
    }

    /// Host bytes the key retains beyond its cached value's weight.
    pub(super) fn input_capacity(&self) -> usize {
        match &self.input {
            OwnedPreparedPlanInput::Contents(input) => input.capacity(),
            OwnedPreparedPlanInput::ValueContents(_) => 0,
            OwnedPreparedPlanInput::ArcIdentity(input) => retained_arc_bytes(input),
        }
    }

    #[cfg(test)]
    pub(super) fn with_input_capacity_for_test(capacity: usize, input: &[u8]) -> Self {
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(capacity)
            .expect("test key capacity reservation");
        owned.extend_from_slice(input);
        Self {
            input: OwnedPreparedPlanInput::Contents(owned),
            format: PixelFormat::Rgb8,
            roi: None,
            reduction_levels: 0,
            request: None,
            kind: PreparedPlanKind::DirectColor,
        }
    }
}

fn retained_arc_bytes(input: &Arc<[u8]>) -> usize {
    input.len().saturating_add(2 * size_of::<usize>())
}
