// SPDX-License-Identifier: MIT OR Apache-2.0

use super::lifting;
use crate::j2c::forward_mct::{ict_pixel, rct_pixel};
use crate::j2c::transform::{forward_line_53, Parity};
use crate::math::{dispatch, Level};
use crate::measures::Dimensions;
use crate::{EncodeError, EncodeResult};
use j2k_types::encode_geometry::encode_dwt_level_dimensions_at_origin;

pub(super) fn usize_from_u32(value: u32, what: &'static str) -> EncodeResult<usize> {
    usize::try_from(value).map_err(|_| EncodeError::ArithmeticOverflow { what })
}

fn u32_from_usize(value: usize, what: &'static str) -> EncodeResult<u32> {
    u32::try_from(value).map_err(|_| EncodeError::ArithmeticOverflow { what })
}

/// The sub-bands of a forward transformation left in place in one buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct InPlaceSubBands {
    /// Coordinates of the first sample; their parity decides which is low-pass.
    pub(crate) first_sample: (u32, u32),
    pub(crate) ll_size: Dimensions,
    pub(crate) level_count: u8,
}

/// A rectangle within a buffer that holds rows of samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BufferRectangle {
    /// Of its first sample, in samples.
    pub(crate) offset: usize,
    pub(crate) size: Dimensions,
    /// From one row to the next, in samples.
    pub(crate) row_distance: usize,
}

/// Validated borrowed view over a possibly strided packed subband or code block.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PackedSubbandView<'a, T> {
    coefficients: &'a [T],
    rect: BufferRectangle,
}

impl<'a, T> PackedSubbandView<'a, T> {
    pub(crate) fn try_new(coefficients: &'a [T], rect: BufferRectangle) -> EncodeResult<Self> {
        if rect.size.width == 0 || rect.size.height == 0 {
            if rect.offset > coefficients.len() {
                return Err(EncodeError::InternalInvariant {
                    what: "empty packed subband offset exceeds coefficient storage",
                });
            }
            return Ok(Self { coefficients, rect });
        }
        let width = usize_from_u32(rect.size.width, "packed subband width")?;
        let height = usize_from_u32(rect.size.height, "packed subband height")?;
        if rect.row_distance < width {
            return Err(EncodeError::InternalInvariant {
                what: "packed subband row stride is shorter than its width",
            });
        }
        let end = (height - 1)
            .checked_mul(rect.row_distance)
            .and_then(|rows| rows.checked_add(rect.offset))
            .and_then(|last_row| last_row.checked_add(width))
            .ok_or(EncodeError::ArithmeticOverflow {
                what: "packed subband borrowed range",
            })?;
        if end > coefficients.len() {
            return Err(EncodeError::InternalInvariant {
                what: "packed subband borrowed range exceeds coefficient storage",
            });
        }
        Ok(Self { coefficients, rect })
    }

    pub(crate) fn width(self) -> u32 {
        self.rect.size.width
    }

    pub(crate) fn height(self) -> u32 {
        self.rect.size.height
    }

    pub(crate) fn row(self, y: u32) -> Option<&'a [T]> {
        if y >= self.rect.size.height {
            return None;
        }
        let y = usize::try_from(y).ok()?;
        let width = usize::try_from(self.rect.size.width).ok()?;
        let row_offset = y.checked_mul(self.rect.row_distance)?;
        let start = self.rect.offset.checked_add(row_offset)?;
        let end = start.checked_add(width)?;
        self.coefficients.get(start..end)
    }
}

/// Where one decomposition level of [`InPlaceSubBands`] lies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct InPlaceLevel {
    pub(crate) hl: BufferRectangle,
    pub(crate) lh: BufferRectangle,
    pub(crate) hh: BufferRectangle,
    /// Columns and rows of the low-pass part.
    pub(crate) low: Dimensions,
    /// Columns and rows of the high-pass part.
    pub(crate) high: Dimensions,
}

/// Allocation-free geometry for a packed quadrant DWT plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PackedDwtGeometry {
    plane_width: u32,
    plane_height: u32,
    plane_len: usize,
    shape: InPlaceSubBands,
}

impl PackedDwtGeometry {
    pub(crate) fn try_new(
        plane_width: u32,
        plane_height: u32,
        plane_len: usize,
        shape: InPlaceSubBands,
    ) -> EncodeResult<Self> {
        validate_packed_dwt_plane(plane_len, plane_width, plane_height)?;
        let mut current_width = plane_width;
        let mut current_height = plane_height;
        let mut origin = shape.first_sample;
        for _ in 0..shape.level_count {
            if current_width < 2 && current_height < 2 {
                return Err(EncodeError::InternalInvariant {
                    what: "packed forward DWT geometry has too many levels",
                });
            }
            let level =
                encode_dwt_level_dimensions_at_origin(current_width, current_height, origin);
            current_width = level.low_width;
            current_height = level.low_height;
            origin = (origin.0.div_ceil(2), origin.1.div_ceil(2));
        }
        if current_width != shape.ll_size.width || current_height != shape.ll_size.height {
            return Err(EncodeError::InternalInvariant {
                what: "packed forward DWT LL geometry mismatch",
            });
        }
        Ok(Self {
            plane_width,
            plane_height,
            plane_len,
            shape,
        })
    }

    pub(crate) fn ll(self) -> EncodeResult<BufferRectangle> {
        self.rect(0, 0, self.shape.ll_size.width, self.shape.ll_size.height)
    }

    /// Return detail rectangles in decoder resolution order: index zero is the
    /// lowest-resolution HL/LH/HH triplet.
    pub(crate) fn level(self, resolution_index: u8) -> EncodeResult<InPlaceLevel> {
        if resolution_index >= self.shape.level_count {
            return Err(EncodeError::InvalidInput {
                what: "packed forward DWT resolution index is out of range",
            });
        }
        let forward_level = self.shape.level_count - resolution_index - 1;
        let mut current_width = self.plane_width;
        let mut current_height = self.plane_height;
        let mut origin = self.shape.first_sample;
        for _ in 0..forward_level {
            let level =
                encode_dwt_level_dimensions_at_origin(current_width, current_height, origin);
            current_width = level.low_width;
            current_height = level.low_height;
            origin = (origin.0.div_ceil(2), origin.1.div_ceil(2));
        }

        let level = encode_dwt_level_dimensions_at_origin(current_width, current_height, origin);
        let low_width = level.low_width;
        let low_height = level.low_height;
        let high_width = level.high_width;
        let high_height = level.high_height;
        Ok(InPlaceLevel {
            hl: self.rect(low_width, 0, high_width, low_height)?,
            lh: self.rect(0, low_height, low_width, high_height)?,
            hh: self.rect(low_width, low_height, high_width, high_height)?,
            low: Dimensions {
                width: low_width,
                height: low_height,
            },
            high: Dimensions {
                width: high_width,
                height: high_height,
            },
        })
    }

    pub(crate) fn num_levels(self) -> u8 {
        self.shape.level_count
    }

    fn rect(self, x: u32, y: u32, width: u32, height: u32) -> EncodeResult<BufferRectangle> {
        let row_stride = usize_from_u32(self.plane_width, "packed forward DWT row stride")?;
        if width == 0 || height == 0 {
            return Ok(BufferRectangle {
                offset: 0,
                size: Dimensions { width, height },
                row_distance: row_stride,
            });
        }
        let x_end = x
            .checked_add(width)
            .ok_or(EncodeError::ArithmeticOverflow {
                what: "packed forward DWT subband x extent",
            })?;
        let y_end = y
            .checked_add(height)
            .ok_or(EncodeError::ArithmeticOverflow {
                what: "packed forward DWT subband y extent",
            })?;
        if x_end > self.plane_width || y_end > self.plane_height {
            return Err(EncodeError::InternalInvariant {
                what: "packed forward DWT subband exceeds its coefficient plane",
            });
        }
        let x = usize_from_u32(x, "packed forward DWT subband x offset")?;
        let y = usize_from_u32(y, "packed forward DWT subband y offset")?;
        let x_end = usize_from_u32(x_end, "packed forward DWT subband x extent")?;
        let y_end = usize_from_u32(y_end, "packed forward DWT subband y extent")?;
        let offset = y
            .checked_mul(row_stride)
            .and_then(|row| row.checked_add(x))
            .ok_or(EncodeError::ArithmeticOverflow {
                what: "packed forward DWT subband offset",
            })?;
        let end = (y_end - 1)
            .checked_mul(row_stride)
            .and_then(|row| row.checked_add(x_end))
            .ok_or(EncodeError::ArithmeticOverflow {
                what: "packed forward DWT subband range",
            })?;
        if end > self.plane_len {
            return Err(EncodeError::InternalInvariant {
                what: "packed forward DWT subband range exceeds storage",
            });
        }
        Ok(BufferRectangle {
            offset,
            size: Dimensions { width, height },
            row_distance: row_stride,
        })
    }
}

/// One level of the packed transform: the `width` x `height` region in the
/// top-left corner of a plane with row stride `stride`, its low-pass size, and
/// whether its first column and row sit at odd coordinates.
#[derive(Debug, Clone, Copy)]
pub(super) struct LevelRegion {
    pub(super) stride: usize,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) low_width: usize,
    pub(super) low_height: usize,
    pub(super) odd_x: bool,
    pub(super) odd_y: bool,
}

/// The `width` x `height` level at `level_origin` of a plane of row stride
/// `stride`.
fn level_region(
    stride: usize,
    width: usize,
    height: usize,
    level_origin: (u32, u32),
) -> EncodeResult<LevelRegion> {
    let level = encode_dwt_level_dimensions_at_origin(
        u32_from_usize(width, "packed forward DWT level width")?,
        u32_from_usize(height, "packed forward DWT level height")?,
        level_origin,
    );
    Ok(LevelRegion {
        stride,
        width,
        height,
        low_width: usize_from_u32(level.low_width, "packed forward DWT low width")?,
        low_height: usize_from_u32(level.low_height, "packed forward DWT low height")?,
        odd_x: level_origin.0 & 1 != 0,
        odd_y: level_origin.1 & 1 != 0,
    })
}

fn forward_dwt_packed_core<T: Copy>(
    coefficients: &mut [T],
    width: usize,
    height: usize,
    level_count: u8,
    line_scratch: &mut [T],
    origin: (u32, u32),
    mut transform_level: impl FnMut(&mut [T], &mut [T], LevelRegion) -> EncodeResult<()>,
) -> EncodeResult<InPlaceSubBands> {
    let mut current_width = width;
    let mut current_height = height;
    let mut actual_levels = 0_u8;
    let mut level_origin = origin;

    for _ in 0..level_count {
        if current_width < 2 && current_height < 2 {
            break;
        }
        let level = level_region(width, current_width, current_height, level_origin)?;
        transform_level(coefficients, line_scratch, level)?;

        current_width = level.low_width;
        current_height = level.low_height;
        level_origin = (level_origin.0.div_ceil(2), level_origin.1.div_ceil(2));
        actual_levels += 1;
    }

    Ok(InPlaceSubBands {
        first_sample: origin,
        ll_size: Dimensions {
            width: u32_from_usize(current_width, "packed forward DWT LL width")?,
            height: u32_from_usize(current_height, "packed forward DWT LL height")?,
        },
        level_count: actual_levels,
    })
}

/// Lift every column, then every row, of one level as an interleaved line in
/// the line scratch and write the line back as its packed halves.
fn line_level<T: Copy>(
    coefficients: &mut [T],
    line_scratch: &mut [T],
    level: LevelRegion,
    lift: impl Fn(&mut [T], bool),
) {
    let LevelRegion {
        stride,
        width,
        height,
        low_width,
        low_height,
        odd_x,
        odd_y,
    } = level;
    let (x_phase, y_phase) = (usize::from(odd_x), usize::from(odd_y));

    // Analysis is vertical first and horizontal second because synthesis
    // applies the inverse operations in the opposite order.
    if height != 0 {
        for x in 0..width {
            for y in 0..height {
                line_scratch[y] = coefficients[y * stride + x];
            }
            lift(&mut line_scratch[..height], odd_y);

            for i in 0..low_height {
                coefficients[i * stride + x] = line_scratch[i * 2 + y_phase];
            }
            for i in 0..height - low_height {
                coefficients[(low_height + i) * stride + x] = line_scratch[i * 2 + 1 - y_phase];
            }
        }
    }

    if width != 0 {
        for y in 0..height {
            let row_start = y * stride;
            line_scratch[..width].copy_from_slice(&coefficients[row_start..row_start + width]);
            lift(&mut line_scratch[..width], odd_x);

            for i in 0..low_width {
                coefficients[row_start + i] = line_scratch[i * 2 + x_phase];
            }
            for i in 0..width - low_width {
                coefficients[row_start + low_width + i] = line_scratch[i * 2 + 1 - x_phase];
            }
        }
    }
}

/// Transform one f32 sample plane in place while retaining its packed quadrant
/// layout. The caller owns the coefficient plane and one reusable scratch of at
/// least `max(width, height)` samples; `packed_dwt_scratch_len` samples let the
/// vertical pass lift full-width column strips, and each further multiple of it
/// lets one more Rayon worker lift strips and rows. The output does not depend
/// on the scratch length.
///
/// With `spare`, a plane as long as `coefficients`, the first level is lifted
/// out of place into it in cache-sized bands, reading and writing each sample
/// about once; the transform is then left in `spare` and `coefficients` holds
/// scratch. This needs at least `packed_dwt_scratch_len` scratch samples.
#[expect(
    clippy::too_many_arguments,
    reason = "the plane geometry, scratch and spare plane are independent inputs"
)]
pub(crate) fn try_forward_dwt_packed_f32(
    coefficients: &mut [f32],
    width: u32,
    height: u32,
    level_count: u8,
    reversible: bool,
    line_scratch: &mut [f32],
    mut spare: Option<&mut [f32]>,
    origin: (u32, u32),
) -> EncodeResult<InPlaceSubBands> {
    validate_packed_dwt_plane(coefficients.len(), width, height)?;
    validate_line_scratch(line_scratch.len(), width, height)?;
    let workers = line_scratch.len() / lifting::packed_dwt_scratch_len(width, height)?;
    if spare
        .as_deref()
        .is_some_and(|spare| spare.len() != coefficients.len() || workers == 0)
    {
        return Err(EncodeError::InvalidInput {
            what: "out-of-place forward DWT needs a full-length spare plane and strip scratch",
        });
    }
    let mut first_level = true;
    let shape = forward_dwt_packed_core(
        coefficients,
        usize_from_u32(width, "packed forward DWT width")?,
        usize_from_u32(height, "packed forward DWT height")?,
        level_count,
        line_scratch,
        origin,
        |coefficients, scratch, level| {
            let out_of_place = core::mem::take(&mut first_level);
            dispatch!(Level::new(), simd => match spare.as_deref_mut() {
                Some(spare) if out_of_place => lifting::transform_level_into(
                    simd, coefficients, spare, scratch, workers, level, reversible,
                ),
                Some(spare) => {
                    lifting::transform_level(simd, spare, scratch, workers, level, reversible)
                }
                None => lifting::transform_level(
                    simd, coefficients, scratch, workers, level, reversible,
                ),
            })
        },
    )?;
    if let (true, Some(spare)) = (first_level, spare) {
        spare.copy_from_slice(coefficients);
    }
    Ok(shape)
}

/// [`try_forward_dwt_packed_f32`] for a single grayscale component of `1..=16`
/// bits per sample in packed little-endian `pixels`, directly into `output`.
/// The first DWT level reads the raw pixels in one pass of cache-sized bands,
/// applying the bit mask, sign extension / unsigned level shift, and level-0
/// lifting without writing a deinterleaved plane or allocating a spare plane;
/// later levels run in place in `output`.
#[expect(
    clippy::too_many_arguments,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    reason = "the plane geometry, pixel format and scratch are independent inputs; bounded integer samples convert to f32 identically to try_deinterleave_to_f32"
)]
pub(crate) fn try_forward_dwt_packed_f32_from_gray(
    pixels: &[u8],
    output: &mut [f32],
    width: u32,
    height: u32,
    bit_depth: u8,
    signed: bool,
    level_count: u8,
    reversible: bool,
    line_scratch: &mut [f32],
    origin: (u32, u32),
) -> EncodeResult<InPlaceSubBands> {
    if bit_depth == 0 || bit_depth > 16 {
        return Err(EncodeError::InvalidInput {
            what: "gray fused forward DWT supports 1-16 bits per sample",
        });
    }
    validate_packed_dwt_plane(output.len(), width, height)?;
    validate_line_scratch(line_scratch.len(), width, height)?;
    let workers = line_scratch.len() / lifting::packed_dwt_scratch_len(width, height)?;
    let bytes_per_sample = if bit_depth <= 8 { 1usize } else { 2usize };
    let required_bytes =
        output
            .len()
            .checked_mul(bytes_per_sample)
            .ok_or(EncodeError::ArithmeticOverflow {
                what: "gray forward DWT pixel bytes",
            })?;
    if workers == 0 || pixels.len() < required_bytes {
        return Err(EncodeError::InvalidInput {
            what: "gray forward DWT needs every pixel and strip scratch",
        });
    }
    let stride = usize_from_u32(width, "packed forward DWT width")?;
    let height_usize = usize_from_u32(height, "packed forward DWT height")?;
    let transform = (stride, height_usize, level_count, line_scratch, origin);

    if bit_depth <= 8 {
        let mask = u8::MAX >> (8 - bit_depth);
        if signed {
            let shift = 8_u8 - bit_depth;
            let read_row = move |y: usize, first: usize, [dst]: [&mut [f32]; 1]| {
                dispatch!(Level::new(), _simd => {
                    let src = &pixels[y * stride + first..][..dst.len()];
                    for (out, &b) in dst.iter_mut().zip(src) {
                        let s = ((b & mask) << shift) as i8 >> shift;
                        *out = f32::from(s);
                    }
                });
            };
            forward_gray(&read_row, output, transform, workers, reversible)
        } else {
            let offset = f32::from(1_u16 << (bit_depth - 1));
            let read_row = move |y: usize, first: usize, [dst]: [&mut [f32]; 1]| {
                dispatch!(Level::new(), _simd => {
                    let src = &pixels[y * stride + first..][..dst.len()];
                    for (out, &b) in dst.iter_mut().zip(src) {
                        *out = f32::from(b & mask) - offset;
                    }
                });
            };
            forward_gray(&read_row, output, transform, workers, reversible)
        }
    } else {
        let pixels16 = pixels.as_chunks::<2>().0;
        let mask = u16::MAX >> (16 - bit_depth);
        if signed {
            let shift = 16_u8 - bit_depth;
            let read_row = move |y: usize, first: usize, [dst]: [&mut [f32]; 1]| {
                dispatch!(Level::new(), _simd => {
                    let src = &pixels16[y * stride + first..][..dst.len()];
                    for (out, &pair) in dst.iter_mut().zip(src) {
                        let raw = u16::from_le_bytes(pair) & mask;
                        let s = (raw << shift) as i16 >> shift;
                        *out = f32::from(s);
                    }
                });
            };
            forward_gray(&read_row, output, transform, workers, reversible)
        } else {
            let offset = (1_u32 << (bit_depth - 1)) as f32;
            let read_row = move |y: usize, first: usize, [dst]: [&mut [f32]; 1]| {
                dispatch!(Level::new(), _simd => {
                    let src = &pixels16[y * stride + first..][..dst.len()];
                    for (out, &pair) in dst.iter_mut().zip(src) {
                        let raw = u16::from_le_bytes(pair) & mask;
                        *out = f32::from(raw) - offset;
                    }
                });
            };
            forward_gray(&read_row, output, transform, workers, reversible)
        }
    }
}

/// A reader of one plane's rows for `lifting::transform_planes_from`.
type GrayRows<'a> = dyn Fn(usize, usize, [&mut [f32]; 1]) + Sync + 'a;

fn forward_gray(
    read_rows: &GrayRows<'_>,
    output: &mut [f32],
    (width, height, num_levels, line_scratch, origin): (usize, usize, u8, &mut [f32], (u32, u32)),
    workers: usize,
    reversible: bool,
) -> EncodeResult<InPlaceSubBands> {
    match first_level_region(width, height, num_levels, origin)? {
        Some(level) => dispatch!(Level::new(), simd => lifting::transform_planes_from(
            simd,
            read_rows,
            [output],
            line_scratch,
            workers,
            level,
            reversible,
        ))?,
        None => {
            for y in 0..height {
                read_rows(y, 0, [&mut output[y * width..][..width]]);
            }
        }
    }
    let mut first_level = true;
    forward_dwt_packed_core(
        output,
        width,
        height,
        num_levels,
        line_scratch,
        origin,
        |plane, scratch, level| {
            if core::mem::take(&mut first_level) {
                return Ok(());
            }
            dispatch!(Level::new(), simd => {
                lifting::transform_level(simd, plane, scratch, workers, level, reversible)
            })
        },
    )
}

/// [`try_forward_dwt_packed_f32`] for the three components of 8-bit RGB
/// `pixels` under the forward RCT (reversible) or ICT, into `outputs`. The
/// first level of all three runs in one pass of cache-sized bands that read
/// each pixel once, level shifted and transformed as the deinterleave and
/// MCT stages do, so no component plane is written and read back; the other
/// levels run in place in each output. This needs at least
/// `packed_rgb8_dwt_scratch_len(width, height)` scratch samples, and each
/// further multiple of it runs one more worker.
#[expect(
    clippy::too_many_arguments,
    clippy::redundant_closure,
    reason = "the pixels, output planes, plane geometry and scratch are independent inputs; the pixel transforms are closures to carry #[inline(always)], which a function item's Fn shim lacks"
)]
pub(crate) fn try_forward_dwt_packed_f32_from_rgb8(
    pixels: &[u8],
    outputs: [&mut [f32]; 3],
    width: u32,
    height: u32,
    level_count: u8,
    reversible: bool,
    line_scratch: &mut [f32],
    origin: (u32, u32),
) -> EncodeResult<InPlaceSubBands> {
    for output in &outputs {
        validate_packed_dwt_plane(output.len(), width, height)?;
    }
    validate_line_scratch(line_scratch.len(), width, height)?;
    let workers = line_scratch.len() / lifting::packed_rgb8_dwt_scratch_len(width, height)?;
    let pixels = pixels.as_chunks::<3>().0;
    if workers == 0 || pixels.len() < outputs[0].len() {
        return Err(EncodeError::InvalidInput {
            what: "RGB forward DWT needs every pixel and strip scratch",
        });
    }
    let stride = usize_from_u32(width, "packed forward DWT width")?;
    let height = usize_from_u32(height, "packed forward DWT height")?;
    let transform = (stride, height, level_count, line_scratch, origin);
    if reversible {
        forward_rgb8(
            &rgb8_rows(
                pixels,
                stride,
                #[inline(always)]
                |r, g, b| rct_pixel(r, g, b),
            ),
            outputs,
            transform,
            workers,
            true,
        )
    } else {
        forward_rgb8(
            &rgb8_rows(
                pixels,
                stride,
                #[inline(always)]
                |r, g, b| ict_pixel(r, g, b),
            ),
            outputs,
            transform,
            workers,
            false,
        )
    }
}

/// Rows of the three transformed components of RGB `pixels`, for
/// `lifting::transform_planes_from`.
fn rgb8_rows<'a>(
    pixels: &'a [[u8; 3]],
    stride: usize,
    transform: impl Fn(f32, f32, f32) -> [f32; 3] + Sync + 'a,
) -> impl Fn(usize, usize, [&mut [f32]; 3]) + Sync + 'a {
    // The rows are read through a trait object, outside the transform's
    // dispatch, so each row dispatches again (see `math`).
    move |y, first, [luma, blue, red]| {
        dispatch!(Level::new(), _simd => {
            let samples = luma.iter_mut().zip(blue.iter_mut()).zip(red.iter_mut());
            for (((y, cb), cr), pixel) in samples.zip(&pixels[y * stride + first..]) {
                let [r, g, b] = pixel.map(|value| f32::from(value) - 128.0);
                [*y, *cb, *cr] = transform(r, g, b);
            }
        });
    }
}

/// A reader of the three planes' rows for `lifting::transform_planes_from`.
type RgbRows<'a> = dyn Fn(usize, usize, [&mut [f32]; 3]) + Sync + 'a;

/// The packed transform of the three planes `read_rows` yields: their first
/// level together, out of place into `outputs`, then each one's other levels
/// in place.
fn forward_rgb8(
    read_rows: &RgbRows<'_>,
    mut outputs: [&mut [f32]; 3],
    (width, height, num_levels, line_scratch, origin): (usize, usize, u8, &mut [f32], (u32, u32)),
    workers: usize,
    reversible: bool,
) -> EncodeResult<InPlaceSubBands> {
    match first_level_region(width, height, num_levels, origin)? {
        Some(level) => dispatch!(Level::new(), simd => lifting::transform_planes_from(
            simd,
            read_rows,
            outputs.each_mut().map(|output| &mut **output),
            line_scratch,
            workers,
            level,
            reversible,
        ))?,
        None => {
            for y in 0..height {
                read_rows(
                    y,
                    0,
                    outputs
                        .each_mut()
                        .map(|output| &mut output[y * width..][..width]),
                );
            }
        }
    }
    // The levels after the first, for one plane on `workers` scratch parts.
    let later_levels = |output: &mut [f32], scratch: &mut [f32], workers: usize| {
        let mut first_level = true;
        forward_dwt_packed_core(
            output,
            width,
            height,
            num_levels,
            scratch,
            origin,
            |plane, scratch, level| {
                if core::mem::take(&mut first_level) {
                    return Ok(());
                }
                dispatch!(Level::new(), simd => {
                    lifting::transform_level(simd, plane, scratch, workers, level, reversible)
                })
            },
        )
    };
    let [luma, blue, red] = outputs;
    // On the pool the three planes run side by side, each on a third of the
    // workers, so one plane's per-level barriers and its small, poorly scaling
    // levels overlap the others' work. Each plane sees the same operations.
    // With no later level there is nothing to fork for.
    #[cfg(feature = "parallel")]
    if workers >= 3 && num_levels > 1 {
        let part = workers / 3 * (line_scratch.len() / workers);
        let (luma_scratch, rest) = line_scratch.split_at_mut(part);
        let (blue_scratch, rest) = rest.split_at_mut(part);
        let red_scratch = &mut rest[..part];
        let per_plane = workers / 3;
        let ((first, second), third) = rayon::join(
            || {
                rayon::join(
                    || later_levels(luma, luma_scratch, per_plane),
                    || later_levels(blue, blue_scratch, per_plane),
                )
            },
            || later_levels(red, red_scratch, per_plane),
        );
        // The three planes share one geometry, so one shape describes them.
        second?;
        third?;
        return first;
    }
    let first = later_levels(luma, line_scratch, workers);
    later_levels(blue, line_scratch, workers)?;
    later_levels(red, line_scratch, workers)?;
    first
}

/// The first level of a `width` x `height` plane at `origin`, as
/// `forward_dwt_packed_core` lifts it; `None` when no level is lifted.
fn first_level_region(
    width: usize,
    height: usize,
    level_count: u8,
    origin: (u32, u32),
) -> EncodeResult<Option<LevelRegion>> {
    if level_count == 0 || (width < 2 && height < 2) {
        return Ok(None);
    }
    level_region(width, width, height, origin).map(Some)
}

/// Transform one exact i64 sample plane in place with the reversible 5/3 DWT.
pub(crate) fn try_forward_dwt_packed_i64(
    coefficients: &mut [i64],
    width: u32,
    height: u32,
    level_count: u8,
    line_scratch: &mut [i64],
    origin: (u32, u32),
) -> EncodeResult<InPlaceSubBands> {
    validate_packed_dwt_plane(coefficients.len(), width, height)?;
    validate_line_scratch(line_scratch.len(), width, height)?;
    forward_dwt_packed_core(
        coefficients,
        usize_from_u32(width, "packed forward DWT width")?,
        usize_from_u32(height, "packed forward DWT height")?,
        level_count,
        line_scratch,
        origin,
        |coefficients, scratch, level| {
            line_level(coefficients, scratch, level, |line, odd_origin| {
                let first = if odd_origin {
                    Parity::Odd
                } else {
                    Parity::Even
                };
                dispatch!(Level::new(), simd => forward_line_53(simd, first, line));
            });
            Ok(())
        },
    )
}

pub(super) fn validate_packed_dwt_plane(
    coefficient_count: usize,
    width: u32,
    height: u32,
) -> EncodeResult<()> {
    if width == 0 || height == 0 {
        return Err(EncodeError::InvalidInput {
            what: "packed forward DWT dimensions must be non-zero",
        });
    }
    let width = usize_from_u32(width, "packed forward DWT width")?;
    let height = usize_from_u32(height, "packed forward DWT height")?;
    let expected = width
        .checked_mul(height)
        .ok_or(EncodeError::ArithmeticOverflow {
            what: "packed forward DWT coefficient count",
        })?;
    if coefficient_count != expected {
        return Err(EncodeError::InvalidInput {
            what: "packed forward DWT coefficient length mismatch",
        });
    }
    Ok(())
}

fn validate_line_scratch(scratch_count: usize, width: u32, height: u32) -> EncodeResult<()> {
    let required_scratch = usize_from_u32(width, "packed forward DWT scratch width")?
        .max(usize_from_u32(height, "packed forward DWT scratch height")?);
    if scratch_count < required_scratch {
        return Err(EncodeError::InvalidInput {
            what: "packed forward DWT line scratch is too short",
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::*;
    use crate::j2c::fdwt::{forward_dwt, packed_dwt_scratch_len, reference};

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn packed_shape_dimension_conversion_rejects_u32_overflow() {
        const WHAT: &str = "test packed DWT dimension";
        assert_eq!(
            u32_from_usize(usize::MAX, WHAT),
            Err(EncodeError::ArithmeticOverflow { what: WHAT })
        );
    }

    fn copied_view<T: Copy>(plane: &[T], rect: BufferRectangle) -> Vec<T> {
        let view = PackedSubbandView::try_new(plane, rect).expect("valid packed test view");
        let width = usize::try_from(view.width()).expect("test view width fits address space");
        let height = usize::try_from(view.height()).expect("test view height fits address space");
        let mut copied = Vec::with_capacity(
            width
                .checked_mul(height)
                .expect("test view area fits address space"),
        );
        for row in 0..view.height() {
            copied.extend_from_slice(view.row(row).expect("validated test row"));
        }
        copied
    }

    #[test]
    fn reversible_f32_packed_views_match_odd_multilevel_decomposition() {
        let original = (0..35)
            .map(|index| {
                f32::from(i16::try_from(index * 29 - 211).expect("test coefficient fits i16"))
            })
            .collect::<Vec<_>>();
        let expected = forward_dwt(&original, 7, 5, 3, true);
        let mut packed = original;
        let mut scratch = vec![0.0_f32; 7];
        let shape =
            try_forward_dwt_packed_f32(&mut packed, 7, 5, 3, true, &mut scratch, None, (0, 0))
                .expect("valid packed reversible transform");
        let geometry =
            PackedDwtGeometry::try_new(7, 5, packed.len(), shape).expect("valid geometry");

        assert_eq!(
            copied_view(&packed, geometry.ll().expect("LL rect")),
            expected.ll
        );
        for (resolution, expected_level) in expected.levels.iter().enumerate() {
            let rects = geometry
                .level(u8::try_from(resolution).expect("test resolution fits u8"))
                .expect("detail rects");
            assert_eq!(copied_view(&packed, rects.hl), expected_level.hl);
            assert_eq!(copied_view(&packed, rects.lh), expected_level.lh);
            assert_eq!(copied_view(&packed, rects.hh), expected_level.hh);
        }
    }

    #[test]
    fn irreversible_f32_packed_views_match_even_multilevel_decomposition() {
        let original = (0..64)
            .map(|index| {
                f32::from(i16::try_from(index * 17 - 301).expect("test coefficient fits i16"))
                    * 0.25
            })
            .collect::<Vec<_>>();
        let expected = forward_dwt(&original, 8, 8, 3, false);
        let mut packed = original;
        let mut scratch = vec![0.0_f32; 8];
        let shape =
            try_forward_dwt_packed_f32(&mut packed, 8, 8, 3, false, &mut scratch, None, (0, 0))
                .expect("valid packed irreversible transform");
        let geometry =
            PackedDwtGeometry::try_new(8, 8, packed.len(), shape).expect("valid geometry");

        assert_eq!(
            copied_view(&packed, geometry.ll().expect("LL rect")),
            expected.ll
        );
        for (resolution, expected_level) in expected.levels.iter().enumerate() {
            let rects = geometry
                .level(u8::try_from(resolution).expect("test resolution fits u8"))
                .expect("detail rects");
            assert_eq!(copied_view(&packed, rects.hl), expected_level.hl);
            assert_eq!(copied_view(&packed, rects.lh), expected_level.lh);
            assert_eq!(copied_view(&packed, rects.hh), expected_level.hh);
        }
    }

    #[test]
    fn exact_i64_packed_views_match_38_bit_reference_coefficients() {
        let original = (0_usize..25)
            .map(|index| {
                let magnitude = (1_i64 << 37)
                    - 1
                    - i64::try_from(index * 101).expect("test coefficient offset fits i64");
                if index.is_multiple_of(2) {
                    magnitude
                } else {
                    -magnitude
                }
            })
            .collect::<Vec<_>>();
        let mut packed = original;
        let mut scratch = vec![0_i64; 5];
        let shape = try_forward_dwt_packed_i64(&mut packed, 5, 5, 2, &mut scratch, (0, 0))
            .expect("valid exact packed transform");
        let geometry =
            PackedDwtGeometry::try_new(5, 5, packed.len(), shape).expect("valid geometry");

        assert_eq!(
            copied_view(&packed, geometry.ll().expect("LL rect")),
            [0; 4]
        );

        let lowest = geometry.level(0).expect("lowest detail rects");
        assert_eq!(copied_view(&packed, lowest.hl), [0; 2]);
        assert_eq!(copied_view(&packed, lowest.lh), [0; 2]);
        assert_eq!(copied_view(&packed, lowest.hh), [0]);

        let highest = geometry.level(1).expect("highest detail rects");
        assert_eq!(
            copied_view(&packed, highest.hl),
            [-1_010, -1_010, 0, 0, 1_010, 1_010]
        );
        assert_eq!(
            copied_view(&packed, highest.lh),
            [-202, 0, 202, -202, 0, 202]
        );
        assert_eq!(
            copied_view(&packed, highest.hh),
            [
                549_755_811_460,
                549_755_810_652,
                549_755_807_420,
                549_755_806_612
            ]
        );
    }

    #[test]
    fn odd_geometry_descriptors_use_original_plane_stride() {
        let mut coefficients = vec![0.0_f32; 15];
        let mut scratch = vec![0.0_f32; 5];
        let shape = try_forward_dwt_packed_f32(
            &mut coefficients,
            5,
            3,
            2,
            true,
            &mut scratch,
            None,
            (0, 0),
        )
        .expect("valid odd transform");
        let geometry =
            PackedDwtGeometry::try_new(5, 3, coefficients.len(), shape).expect("valid geometry");

        assert_eq!(
            geometry.ll().expect("LL rect"),
            BufferRectangle {
                offset: 0,
                size: Dimensions {
                    width: 2,
                    height: 1
                },
                row_distance: 5,
            }
        );
        let lowest = geometry.level(0).expect("lowest detail level");
        assert_eq!(
            (
                lowest.hl.offset,
                lowest.hl.size.width,
                lowest.hl.size.height
            ),
            (2, 1, 1)
        );
        assert_eq!(
            (
                lowest.lh.offset,
                lowest.lh.size.width,
                lowest.lh.size.height
            ),
            (5, 2, 1)
        );
        assert_eq!(
            (
                lowest.hh.offset,
                lowest.hh.size.width,
                lowest.hh.size.height
            ),
            (7, 1, 1)
        );
        let highest = geometry.level(1).expect("highest detail level");
        assert_eq!(
            (
                highest.hl.offset,
                highest.hl.size.width,
                highest.hl.size.height
            ),
            (3, 2, 2)
        );
        assert_eq!(
            (
                highest.lh.offset,
                highest.lh.size.width,
                highest.lh.size.height
            ),
            (10, 3, 1)
        );
        assert_eq!(
            (
                highest.hh.offset,
                highest.hh.size.width,
                highest.hh.size.height
            ),
            (13, 2, 1)
        );
    }

    #[test]
    fn packed_transform_rejects_zero_axes_and_wrong_storage_lengths() {
        let mut empty = Vec::<f32>::new();
        assert_eq!(
            try_forward_dwt_packed_f32(&mut empty, 0, 1, 1, true, &mut [0.0], None, (0, 0)),
            Err(EncodeError::InvalidInput {
                what: "packed forward DWT dimensions must be non-zero",
            })
        );
        assert_eq!(
            try_forward_dwt_packed_f32(&mut empty, 1, 0, 1, true, &mut [0.0], None, (0, 0)),
            Err(EncodeError::InvalidInput {
                what: "packed forward DWT dimensions must be non-zero",
            })
        );
        let mut one_short = vec![0.0_f32; 14];
        assert_eq!(
            try_forward_dwt_packed_f32(&mut one_short, 5, 3, 1, true, &mut [0.0; 5], None, (0, 0)),
            Err(EncodeError::InvalidInput {
                what: "packed forward DWT coefficient length mismatch",
            })
        );
        let mut one_over = vec![0_i64; 16];
        assert_eq!(
            try_forward_dwt_packed_i64(&mut one_over, 5, 3, 1, &mut [0; 5], (0, 0)),
            Err(EncodeError::InvalidInput {
                what: "packed forward DWT coefficient length mismatch",
            })
        );
    }

    #[test]
    fn packed_transform_accepts_exact_scratch_and_rejects_one_short() {
        let mut coefficients = vec![0.0_f32; 15];
        assert_eq!(
            try_forward_dwt_packed_f32(
                &mut coefficients,
                5,
                3,
                1,
                true,
                &mut [0.0; 4],
                None,
                (0, 0)
            ),
            Err(EncodeError::InvalidInput {
                what: "packed forward DWT line scratch is too short",
            })
        );
        let mut spare = [0.0_f32; 15];
        assert_eq!(
            try_forward_dwt_packed_f32(
                &mut coefficients,
                5,
                3,
                1,
                true,
                &mut [0.0; 5],
                Some(&mut spare[..14]),
                (0, 0),
            ),
            Err(EncodeError::InvalidInput {
                what: "out-of-place forward DWT needs a full-length spare plane and strip scratch",
            })
        );
        let shape = try_forward_dwt_packed_f32(
            &mut coefficients,
            5,
            3,
            u8::MAX,
            true,
            &mut [0.0; 5],
            None,
            (0, 0),
        )
        .expect("exact scratch length is accepted");
        assert_eq!(shape.level_count, 3);
        assert_eq!((shape.ll_size.width, shape.ll_size.height), (1, 1));
    }

    /// The column-at-a-time transform that the SIMD strips replaced.
    fn line_transform(
        plane: &mut [f32],
        (width, height): (usize, usize),
        level_count: u8,
        origin: (u32, u32),
        reversible: bool,
    ) -> EncodeResult<InPlaceSubBands> {
        let lift = if reversible {
            reference::forward_53
        } else {
            reference::forward_97
        };
        let mut line = vec![0.0; width.max(height)];
        forward_dwt_packed_core(
            plane,
            width,
            height,
            level_count,
            &mut line,
            origin,
            |p, l, r| {
                line_level(p, l, r, lift);
                Ok(())
            },
        )
    }

    #[test]
    fn f32_packed_transform_matches_line_transform_bit_for_bit() {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            f32::from(u16::try_from(state >> 48).expect("16-bit sample")) - 32768.0
        };
        let geometries = [
            (1, 1),
            (1, 9),
            (9, 1),
            (2, 2),
            (3, 5),
            (8, 8),
            (31, 33),
            (33, 31),
            (48, 4),
            (49, 3),
            (64, 17),
            (65, 70),
            (100, 3),
            (2049, 5),
            (2112, 3),
            (300, 260),
            (517, 131),
        ];
        for ((width, height), origin, reversible, num_levels, extreme) in geometries
            .into_iter()
            .flat_map(|g| [(0, 0), (1, 1), (1, 0), (3, 6)].map(|o| (g, o)))
            .flat_map(|(g, o)| [true, false].map(|r| (g, o, r)))
            .flat_map(|(g, o, r)| [1, 2, u8::MAX].map(|n| (g, o, r, n)))
            .flat_map(|(g, o, r, n)| [false, true].map(|e| (g, o, r, n, e)))
        {
            // Extreme samples make the even-length 5/3 edge forms overflow.
            let original = (0..width * height)
                .map(|_| match (next(), extreme) {
                    (value, true) if value < -28672.0 => f32::MAX.copysign(value + 32000.0),
                    (value, _) if reversible => value,
                    (value, _) => value / 64.0,
                })
                .collect::<Vec<_>>();
            let mut expected = original.clone();
            let expected_shape = line_transform(
                &mut expected,
                (width, height),
                num_levels,
                origin,
                reversible,
            );
            let (w, h) = (
                u32::try_from(width).expect("width"),
                u32::try_from(height).expect("height"),
            );
            let strip_scratch = packed_dwt_scratch_len(w, h).expect("strip scratch");
            // Three strip scratches run three workers on large levels.
            for scratch_len in [
                width.max(height),
                width.max(5 * height),
                strip_scratch,
                3 * strip_scratch,
            ] {
                // Full strip scratch also runs the first level out of place.
                for out_of_place in [false, scratch_len >= strip_scratch] {
                    let mut actual = original.clone();
                    let mut spare = vec![0.0; original.len()];
                    let mut scratch = vec![0.0; scratch_len];
                    let shape = try_forward_dwt_packed_f32(
                        &mut actual,
                        w,
                        h,
                        num_levels,
                        reversible,
                        &mut scratch,
                        out_of_place.then_some(spare.as_mut_slice()),
                        origin,
                    );
                    let output = if out_of_place { &spare } else { &actual };
                    let context = format!(
                        "{width}x{height} origin {origin:?} levels {num_levels} \
                         reversible {reversible} extreme {extreme} scratch {scratch_len} \
                         out of place {out_of_place}"
                    );
                    assert_eq!(shape, expected_shape, "{context}");
                    let bits =
                        |plane: &[f32]| plane.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(output), bits(&expected), "{context}");
                }
            }
        }
    }

    #[test]
    fn rgb8_transform_matches_deinterleave_mct_and_transform_bit_for_bit() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let geometries = [(1, 1), (2, 9), (3, 5), (65, 70), (300, 260), (2049, 5)];
        for ((width, height), origin, reversible, num_levels) in geometries
            .into_iter()
            .flat_map(|g| [(0, 0), (1, 1), (3, 6)].map(|o| (g, o)))
            .flat_map(|(g, o)| [true, false].map(|r| (g, o, r)))
            .flat_map(|(g, o, r)| [0, 1, 2, u8::MAX].map(|n| (g, o, r, n)))
        {
            let pixels = (0..width * height * 3)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    u8::try_from(state >> 56).expect("8-bit sample")
                })
                .collect::<Vec<_>>();
            let mut planes = (0..3)
                .map(|c| {
                    let level_shift = |pixel: &[u8]| f32::from(pixel[c]) - 128.0;
                    pixels.chunks(3).map(level_shift).collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            if reversible {
                crate::j2c::forward_mct::forward_rct(&mut planes);
            } else {
                crate::j2c::forward_mct::forward_ict(&mut planes);
            }
            let (w, h) = (
                u32::try_from(width).expect("width"),
                u32::try_from(height).expect("height"),
            );
            let strip_scratch = packed_dwt_scratch_len(w, h).expect("strip scratch");
            let rgb_scratch =
                super::lifting::packed_rgb8_dwt_scratch_len(w, h).expect("RGB strip scratch");
            let mut expected_shape = None;
            for plane in &mut planes {
                let mut scratch = vec![0.0; strip_scratch];
                expected_shape = Some(try_forward_dwt_packed_f32(
                    plane,
                    w,
                    h,
                    num_levels,
                    reversible,
                    &mut scratch,
                    None,
                    origin,
                ));
            }
            // Three strip scratches run three workers on large levels.
            for scratch_len in [rgb_scratch, 3 * rgb_scratch] {
                let mut actual = [(); 3].map(|()| vec![0.0; width * height]);
                let mut scratch = vec![0.0; scratch_len];
                let shape = try_forward_dwt_packed_f32_from_rgb8(
                    &pixels,
                    actual.each_mut().map(Vec::as_mut_slice),
                    w,
                    h,
                    num_levels,
                    reversible,
                    &mut scratch,
                    origin,
                );
                let context = format!(
                    "{width}x{height} origin {origin:?} levels {num_levels} \
                     reversible {reversible} scratch {scratch_len}"
                );
                assert_eq!(Some(shape), expected_shape, "{context}");
                let bits = |plane: &[f32]| plane.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                for (component, (actual, expected)) in actual.iter().zip(&planes).enumerate() {
                    assert_eq!(
                        bits(actual),
                        bits(expected),
                        "{context} component {component}"
                    );
                }
            }
        }
    }

    #[test]
    fn rgb8_scratch_covers_rows_band_blocks_and_half_height_strips() {
        for (width, height, expected) in [
            (4096, 2048, 64 * 1024),
            (4096, 3, 4096),
            (10, 7, 3 * 10 * 7),
            (100, 100, 3 * 32 * 40),
            (100, 1000, 32 * 500),
            (1, 1000, 1000),
        ] {
            assert_eq!(
                super::super::lifting::packed_rgb8_dwt_scratch_len(width, height),
                Ok(expected)
            );
        }
    }

    #[test]
    fn strip_scratch_covers_full_strips_and_rows() {
        for (width, height, expected) in [
            (10, 7, 70),
            (100, 7, 224),
            (100, 2, 100),
            (4096, 3, 4096),
            (4096, 100, 6400),
        ] {
            assert_eq!(packed_dwt_scratch_len(width, height), Ok(expected));
        }
    }

    #[test]
    fn fused_gray_forward_dwt_matches_deinterleaved_for_signed_unsigned_and_depths() {
        for (width, height, bit_depth, signed, reversible, origin) in [
            (17_u32, 13_u32, 8_u8, false, true, (0, 0)),
            (17, 13, 8, true, true, (1, 0)),
            (19, 15, 12, false, true, (0, 1)),
            (19, 15, 12, true, false, (1, 1)),
            (25, 21, 16, false, false, (0, 0)),
            (25, 21, 16, true, true, (1, 1)),
        ] {
            let n = (width * height) as usize;
            let bytes_per_sample = if bit_depth <= 8 { 1 } else { 2 };
            let mut pixels = Vec::with_capacity(n * bytes_per_sample);
            let mut expected = Vec::with_capacity(n);
            for i in 0..n {
                let mask = usize::from(u16::MAX >> (16 - bit_depth));
                let raw = u16::try_from((i * 251 + 17) & mask).expect("masked sample fits u16");
                if bytes_per_sample == 1 {
                    let b = u8::try_from(raw).expect("a sample of at most 8 bits fits u8");
                    pixels.push(b);
                    if signed {
                        let shift = 8 - bit_depth;
                        expected.push(f32::from((b << shift).cast_signed() >> shift));
                    } else {
                        expected.push(f32::from(b) - f32::from(1_u16 << (bit_depth - 1)));
                    }
                } else {
                    pixels.extend_from_slice(&raw.to_le_bytes());
                    if signed {
                        let shift = 16 - bit_depth;
                        expected.push(f32::from((raw << shift).cast_signed() >> shift));
                    } else {
                        expected.push(f32::from(raw) - f32::from(1_u16 << (bit_depth - 1)));
                    }
                }
            }
            let level_count = 3;
            let scratch_len = packed_dwt_scratch_len(width, height).unwrap();
            let mut scratch = vec![0.0_f32; scratch_len];
            let mut actual = vec![0.0_f32; n];
            let actual_shape = try_forward_dwt_packed_f32_from_gray(
                &pixels,
                &mut actual,
                width,
                height,
                bit_depth,
                signed,
                level_count,
                reversible,
                &mut scratch,
                origin,
            )
            .unwrap();
            let expected_shape = try_forward_dwt_packed_f32(
                &mut expected,
                width,
                height,
                level_count,
                reversible,
                &mut scratch,
                None,
                origin,
            )
            .unwrap();
            assert_eq!(actual_shape, expected_shape);
            let actual_bits: Vec<u32> = actual.iter().map(|v| v.to_bits()).collect();
            let expected_bits: Vec<u32> = expected.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                actual_bits, expected_bits,
                "mismatch for {width}x{height} b={bit_depth} signed={signed} rev={reversible} origin={origin:?}"
            );
        }
    }
}
