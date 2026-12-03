// SPDX-License-Identifier: MIT OR Apache-2.0
// j2k-coverage: shared-accelerator-host

use crate::{error::J2kError, J2kReferenceGrid};
use j2k_core::{Downscale, Rect};

/// Device decode shape requested by a GPU adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceDecodeRequest {
    /// Decode the full image at full resolution.
    Full,
    /// Decode a full-resolution source region.
    Region {
        /// Source region of interest.
        roi: Rect,
    },
    /// Decode the full image at reduced resolution.
    Scaled {
        /// Requested downscale factor.
        scale: Downscale,
    },
    /// Decode a source region at reduced resolution.
    RegionScaled {
        /// Source region of interest.
        roi: Rect,
        /// Requested downscale factor.
        scale: Downscale,
    },
}

/// Normalized device decode plan derived from source dimensions and request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceDecodePlan {
    grid: J2kReferenceGrid,
    source_rect: Rect,
    scale: Downscale,
    output_rect: Rect,
}

impl DeviceDecodePlan {
    /// Build a normalized plan for an image whose reference-grid origin is a
    /// multiple of the request's downscale denominator, such as `(0, 0)`,
    /// and whose components don't all share one sampling other than
    /// `(1, 1)`.
    ///
    /// For any image, use [`Self::for_reference_grid`]: another origin moves
    /// the reduced grid against the image's own, and a shared sampling makes
    /// decodes write the components' smaller grid, which this plan does not
    /// see.
    pub fn for_image(
        source_dims: (u32, u32),
        request: DeviceDecodeRequest,
    ) -> Result<Self, J2kError> {
        Self::for_reference_grid(J2kReferenceGrid::at_origin(source_dims), request)
    }

    /// Build a normalized plan for an image placed on the reference grid as
    /// `grid` places it.
    ///
    /// A reduced output covers the reduced samples whose reference-grid
    /// footprints overlap the requested region: a reduction by `s` spans
    /// `[ceil(origin / s), ceil((origin + size) / s))` on each axis, so an
    /// origin that is not a multiple of `s` can make the output a sample
    /// narrower than `ceil(size / s)` and shifts where a region lands. When
    /// every component shares a sampling other than `(1, 1)`, the output
    /// lies on those components' smaller grid instead, and covers the
    /// component samples inside the region (see
    /// [`J2kReferenceGrid::reduced_region`]).
    ///
    /// # Errors
    /// Returns [`J2kError::InvalidRegion`] for an empty region or one that
    /// leaves the image area.
    pub fn for_reference_grid(
        grid: J2kReferenceGrid,
        request: DeviceDecodeRequest,
    ) -> Result<Self, J2kError> {
        let source_dims = grid.image_size;
        let (source_rect, scale) = match request {
            DeviceDecodeRequest::Full => (Rect::full(source_dims), Downscale::None),
            DeviceDecodeRequest::Region { roi } => (roi, Downscale::None),
            DeviceDecodeRequest::Scaled { scale } => (Rect::full(source_dims), scale),
            DeviceDecodeRequest::RegionScaled { roi, scale } => (roi, scale),
        };

        if source_rect.w == 0 || source_rect.h == 0 || !source_rect.is_within(source_dims) {
            return Err(J2kError::InvalidRegion {
                x: source_rect.x,
                y: source_rect.y,
                w: source_rect.w,
                h: source_rect.h,
                image_w: source_dims.0,
                image_h: source_dims.1,
            });
        }

        Ok(Self {
            grid,
            source_rect,
            scale,
            output_rect: reference_grid_covering(grid, source_rect, scale.denominator()),
        })
    }

    /// Original image dimensions.
    pub fn source_dims(self) -> (u32, u32) {
        self.grid.image_size
    }

    /// Full-resolution source rectangle to read.
    pub fn source_rect(self) -> Rect {
        self.source_rect
    }

    /// Requested downscale factor.
    pub fn scale(self) -> Downscale {
        self.scale
    }

    /// Output rectangle in reduced-resolution coordinates, on the grid
    /// decodes write (see [`Self::for_reference_grid`]). It can be empty
    /// when the region holds no sample of that grid.
    pub fn output_rect(self) -> Rect {
        self.output_rect
    }

    /// Output dimensions in pixels.
    pub fn output_dims(self) -> (u32, u32) {
        (self.output_rect.w, self.output_rect.h)
    }

    /// Dimensions of the whole image at this plan's scale: the reduced
    /// image a region of [`Self::output_rect`] lies in.
    pub fn reduced_image_dims(self) -> (u32, u32) {
        let whole = reference_grid_covering(
            self.grid,
            Rect::full(self.grid.image_size),
            self.scale.denominator(),
        );
        (whole.w, whole.h)
    }

    /// Target resolution hint for native decoders that accept one.
    pub fn target_resolution(self) -> Option<(u32, u32)> {
        (self.scale != Downscale::None).then_some(self.output_dims())
    }

    /// Return true when the request is an unscaled full-frame decode.
    pub fn is_full_frame(self) -> bool {
        self.source_rect == Rect::full(self.grid.image_size) && self.scale == Downscale::None
    }
}

/// The samples of `grid`'s image reduced by `denominator` that a decode of
/// region `rect` of the full-resolution image covers, in reduced image
/// coordinates: those whose footprints overlap the samples `rect` holds on
/// the grid decodes write.
///
/// That grid is the reference grid itself when `grid.output_sampling` is
/// `(1, 1)`. Otherwise it is the grid of the components that all share that
/// sampling `r` (ITU-T T.800 B.2): on an axis, `rect` holds the component
/// samples `[ceil((origin + x) / r), ceil((origin + x + w) / r))`, which can
/// be none, and the image spans `[ceil(origin / r), ceil((origin + size) /
/// r))`. A reduction by `s` spans `[ceil(o / s), ceil(e / s))` of that grid's
/// `[o, e)` (B.5). For an image of sampling `(1, 1)` whose origin is a
/// multiple of `denominator` this is [`Rect::scaled_covering`].
pub(crate) fn reference_grid_covering(
    grid: J2kReferenceGrid,
    rect: Rect,
    denominator: u32,
) -> Rect {
    let axis = |start, length, origin, size, sampling| Axis {
        start,
        length,
        origin,
        size,
        sampling,
    };
    let (x, w) = axis(
        rect.x,
        rect.w,
        grid.image_origin.0,
        grid.image_size.0,
        grid.output_sampling.0,
    )
    .covering(denominator);
    let (y, h) = axis(
        rect.y,
        rect.h,
        grid.image_origin.1,
        grid.image_size.1,
        grid.output_sampling.1,
    )
    .covering(denominator);
    Rect { x, y, w, h }
}

/// One axis of a region of an image on the reference grid.
struct Axis {
    start: u32,
    length: u32,
    origin: u32,
    size: u32,
    sampling: u8,
}

impl Axis {
    /// [`reference_grid_covering`] on this axis: the first reduced sample,
    /// counted from the reduced image's first, and the count.
    fn covering(&self, denominator: u32) -> (u32, u32) {
        let sampling = u64::from(self.sampling.max(1));
        let denominator = u64::from(denominator.max(1));
        let origin = u64::from(self.origin);
        let start = origin + u64::from(self.start);
        // The image and the region on the grid decodes write.
        let grid_first = origin.div_ceil(sampling);
        let grid_end = (origin + u64::from(self.size)).div_ceil(sampling);
        let grid_start = start.div_ceil(sampling);
        let grid_stop = (start + u64::from(self.length)).div_ceil(sampling);
        let first = grid_first.div_ceil(denominator);
        let end = grid_end.div_ceil(denominator);
        let low = (grid_start / denominator).clamp(first, end);
        let high = if grid_stop > grid_start {
            grid_stop.div_ceil(denominator).clamp(low, end)
        } else {
            low
        };
        // Both lie within the reduced size, which is at most `size`.
        let offset = u32::try_from(low - first).unwrap_or(u32::MAX);
        let count = u32::try_from(high - low).unwrap_or(u32::MAX);
        (offset, count)
    }
}

#[cfg(test)]
mod tests {
    use super::{reference_grid_covering, DeviceDecodePlan, DeviceDecodeRequest};
    use crate::J2kReferenceGrid;
    use j2k_core::{Downscale, Rect};

    const fn rect(x: u32, y: u32, w: u32, h: u32) -> Rect {
        Rect { x, y, w, h }
    }

    /// The geometry of T.803 `p1_01`: a 122x99 image at reference-grid
    /// origin (5, 128) whose one component is sampled every second column.
    fn p1_01() -> J2kReferenceGrid {
        J2kReferenceGrid {
            image_origin: (5, 128),
            image_size: (122, 99),
            tile_origin: (1, 101),
            tile_size: (127, 126),
            output_sampling: (2, 1),
        }
    }

    /// With an odd origin, the image's first column lies between two
    /// component samples: a region of it holds none, the next column holds
    /// the first sample, and the component grid spans
    /// `[ceil(5 / 2), ceil(127 / 2))`, 61 columns, and `[2, 32)` at half
    /// size.
    #[test]
    fn regions_of_shared_sampling_cover_the_component_samples_they_hold() {
        let grid = p1_01();
        let whole = Rect::full(grid.image_size);
        assert_eq!(reference_grid_covering(grid, whole, 1), rect(0, 0, 61, 99));
        assert_eq!(reference_grid_covering(grid, whole, 2), rect(0, 0, 30, 50));
        assert_eq!(reference_grid_covering(grid, rect(0, 0, 1, 1), 1).w, 0);
        assert_eq!(
            reference_grid_covering(grid, rect(1, 0, 1, 1), 1),
            rect(0, 0, 1, 1)
        );
        // Reference columns [15, 24) hold component samples 8 to 11, the
        // sixth to ninth; at half size they lie in reduced samples 4 and 5
        // of a grid that starts at ceil(3 / 2) = 2. Rows [131, 135) overlap
        // reduced rows 65 to 67 of a grid that starts at 64.
        assert_eq!(
            reference_grid_covering(grid, rect(10, 3, 9, 4), 1),
            rect(5, 3, 4, 4)
        );
        assert_eq!(
            reference_grid_covering(grid, rect(10, 3, 9, 4), 2),
            rect(2, 1, 2, 3)
        );
        // The area `opj_decompress -d` decodes lies inside the covering.
        assert_eq!(
            grid.reduced_area(rect(10, 3, 9, 4), 1),
            Some(rect(2, 2, 2, 2))
        );
        assert_eq!(
            grid.reduced_area(rect(10, 3, 9, 4), 0),
            Some(rect(5, 3, 4, 4))
        );

        let plan = DeviceDecodePlan::for_reference_grid(
            grid,
            DeviceDecodeRequest::RegionScaled {
                roi: rect(10, 3, 9, 4),
                scale: Downscale::Half,
            },
        )
        .expect("plan");
        assert_eq!(plan.output_rect(), rect(2, 1, 2, 3));
        assert_eq!(plan.reduced_image_dims(), (30, 50));
        assert_eq!(plan.source_dims(), (122, 99));
    }

    /// An image whose decodes write its image area keeps the reference-grid
    /// covering of its regions.
    #[test]
    fn unit_sampling_keeps_the_reference_grid_covering() {
        let grid = J2kReferenceGrid {
            output_sampling: (1, 1),
            ..p1_01()
        };
        assert_eq!(
            reference_grid_covering(grid, rect(10, 3, 9, 4), 1),
            rect(10, 3, 9, 4)
        );
        // Reference columns [15, 24) at half size: samples 7 to 11 of a
        // grid that starts at 3.
        assert_eq!(
            reference_grid_covering(grid, rect(10, 3, 9, 4), 2),
            rect(4, 1, 5, 3)
        );
    }
}
