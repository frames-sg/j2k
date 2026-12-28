// SPDX-License-Identifier: MIT OR Apache-2.0

//! `place_subsampled` replicates each sample over its clipped footprint. At
//! full resolution the footprints do not overlap, so rows within a footprint
//! can share the first row's values.

use core::ops::Range;

use crate::error::{DecodingError, Result};
use crate::tiles::Rect;

pub(super) struct SubsampledPlacement<'a> {
    /// IDWT output, indexed relative to `component_origin` with row stride
    /// `input_stride`.
    pub(super) input: &'a [f32],
    pub(super) input_stride: usize,
    pub(super) component_origin: (u32, u32),
    /// Component-grid columns and rows to place.
    pub(super) columns: Range<u32>,
    pub(super) rows: Range<u32>,
    pub(super) scale: (u32, u32),
    pub(super) image_size: (u32, u32),
    /// Reference-grid position of the image origin.
    pub(super) image_offset: (u32, u32),
}

// WHY: Only the image's first sample can be less than one step past the
// origin. Extending later tiles or crops would shift their sample grid.
fn footprint_start(position: u32, origin: u32, step: u32) -> u32 {
    if position.saturating_sub(origin) < step {
        origin
    } else {
        position
    }
}

pub(super) fn place_subsampled(placement: &SubsampledPlacement<'_>, output: &mut [f32]) {
    let (scale_x, scale_y) = placement.scale;
    let (image_width, image_height) = placement.image_size;
    let (x_offset, y_offset) = placement.image_offset;
    let (x0, x1) = (placement.columns.start, placement.columns.end);
    // WHY: The last footprint can extend past u32::MAX, but the image ends
    // at or before it.
    let first_column = scale_x.saturating_mul(x0).max(x_offset);
    let end_column = scale_x.saturating_mul(x1).min(image_width + x_offset);
    if first_column >= end_column {
        return;
    }
    let width = image_width as usize;
    let left = footprint_start(first_column, x_offset, scale_x);
    let written = (left - x_offset) as usize..(end_column - x_offset) as usize;
    let input_columns =
        (x0 - placement.component_origin.0) as usize..(x1 - placement.component_origin.0) as usize;
    for y in placement.rows.clone() {
        let top = scale_y.saturating_mul(y);
        let first_row = if y == placement.rows.start {
            footprint_start(top, y_offset, scale_y)
        } else {
            top.max(y_offset)
        };
        let end_row = top.saturating_add(scale_y).min(image_height + y_offset);
        if first_row >= end_row {
            continue;
        }
        let input_row = &placement.input
            [(y - placement.component_origin.1) as usize * placement.input_stride..];
        let out_row = (first_row - y_offset) as usize;
        let samples = &input_row[input_columns.clone()];
        let row = &mut output[out_row * width..][..width];
        if left < first_column {
            row[..(first_column - x_offset) as usize].fill(samples[0]);
        }
        fill_row(samples, row, placement);
        for row in out_row + 1..(end_row - y_offset) as usize {
            output.copy_within(
                out_row * width + written.start..out_row * width + written.end,
                row * width + written.start,
            );
        }
    }
}

fn fill_row(samples: &[f32], out_row: &mut [f32], placement: &SubsampledPlacement<'_>) {
    let scale_x = placement.scale.0;
    let x_offset = placement.image_offset.0;
    let (x0, x1) = (placement.columns.start, placement.columns.end);
    let limit = placement.image_size.0 + x_offset;
    let start = scale_x.saturating_mul(x0);
    let Some(end) = scale_x
        .checked_mul(x1)
        .filter(|&end| start >= x_offset && end <= limit)
    else {
        let column =
            |x: u32| (scale_x.saturating_mul(x).clamp(x_offset, limit) - x_offset) as usize;
        for (x, &sample) in (x0..x1).zip(samples) {
            out_row[column(x)..column(x + 1)].fill(sample);
        }
        return;
    };
    let out = &mut out_row[(start - x_offset) as usize..(end - x_offset) as usize];
    match scale_x {
        1 => out.copy_from_slice(samples),
        2 => {
            for (pair, &sample) in out.as_chunks_mut::<2>().0.iter_mut().zip(samples) {
                *pair = [sample; 2];
            }
        }
        _ => {
            for (footprint, &sample) in out.chunks_exact_mut(scale_x as usize).zip(samples) {
                footprint.fill(sample);
            }
        }
    }
}

pub(super) struct Axis {
    /// Positions of the grid from one sample to the next, before the division
    /// by `shrink`.
    separation: u32,
    /// By how much the whole image shrinks because no component uses the grid
    /// fully.
    shrink: u32,
    origin: u32,
    plane: Range<u32>,
}

impl Axis {
    pub(super) fn new(
        (separation, shrink): (u8, u32),
        (offset, image): (u32, u32),
        plane: Range<u32>,
    ) -> Self {
        Self {
            separation: u32::from(separation),
            shrink,
            origin: offset,
            plane: offset + plane.start..offset + plane.end.min(image),
        }
    }

    fn filled(&self, samples: Range<u32>, first_sample: u32) -> Range<usize> {
        let place = |sample: u32| self.separation * sample / self.shrink;
        let first = place(samples.start);
        let start = if self.shrink == 1 && samples.start == first_sample {
            footprint_start(first, self.origin, self.separation)
        } else {
            first
        }
        .max(self.plane.start);
        let end = place(samples.end - 1)
            .saturating_add(self.separation)
            .min(self.plane.end);
        if start < end {
            (start - self.plane.start) as usize..(end - self.plane.start) as usize
        } else {
            0..0
        }
    }

    fn len(&self) -> usize {
        self.plane.len()
    }
}

pub(super) fn spread<T: Copy>(
    (input, input_rect): (&[T], Rect),
    needed: Rect,
    (columns, rows): (&Axis, &Axis),
    output: &mut [T],
    convert: impl Fn(T) -> T,
    check: impl Fn() -> Result<()>,
) -> Result<()> {
    if needed.is_empty() {
        return Ok(());
    }
    let missing = DecodingError::CodeBlockDecodeFailure;
    let width = columns.len();
    let filled = columns.filled(needed.x.start()..needed.x.end(), needed.x.start());
    for y in needed.y.start()..needed.y.end() {
        check()?;
        let mut rows = rows.filled(y..y + 1, needed.y.start());
        let Some(first) = rows.next() else {
            continue;
        };
        let start = (y - input_rect.y.start()) as usize * input_rect.width() as usize
            + (needed.x.start() - input_rect.x.start()) as usize;
        let samples = input
            .get(start..start + needed.width() as usize)
            .ok_or(missing)?;
        let row = output
            .get_mut(first * width..(first + 1) * width)
            .ok_or(missing)?;
        for (x, &sample) in (needed.x.start()..needed.x.end()).zip(samples) {
            row[columns.filled(x..x + 1, needed.x.start())].fill(convert(sample));
        }
        if rows.end * width > output.len() {
            return Err(missing.into());
        }
        for row in rows {
            let source = first * width + filled.start..first * width + filled.end;
            output.copy_within(source, row * width + filled.start);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{place_subsampled, spread, Axis, SubsampledPlacement};
    use crate::tiles::Rect;
    use alloc::vec;
    use alloc::vec::Vec;

    fn place_reference(placement: &SubsampledPlacement<'_>, output: &mut [f32]) {
        let (scale_x, scale_y) = placement.scale;
        let (image_width, image_height) = placement.image_size;
        let (x_offset, y_offset) = placement.image_offset;
        let start = |sample: u32, first: u32, origin: u32, step: u32| {
            if sample == first && sample == origin.div_ceil(step) {
                origin
            } else {
                (sample * step).max(origin)
            }
        };
        for y in placement.rows.clone() {
            let relative_y = (y - placement.component_origin.1) as usize;
            let top = start(y, placement.rows.start, y_offset, scale_y);
            for x in placement.columns.clone() {
                let relative_x = (x - placement.component_origin.0) as usize;
                let sample = placement.input[relative_y * placement.input_stride + relative_x];
                let left = start(x, placement.columns.start, x_offset, scale_x);
                for x_position in left..(scale_x * x + scale_x).min(image_width + x_offset) {
                    for y_position in top..(scale_y * y + scale_y).min(image_height + y_offset) {
                        output[(y_position - y_offset) as usize * image_width as usize
                            + (x_position - x_offset) as usize] = sample;
                    }
                }
            }
        }
    }

    #[test]
    fn placement_matches_the_per_sample_reference() {
        for scale in [(1_u32, 1_u32), (2, 1), (1, 2), (2, 2), (3, 2)] {
            for (image_offset, origin, columns, rows) in [
                ((0_u32, 0_u32), (0_u32, 0_u32), 0_u32..5, 0_u32..4),
                ((1, 1), (0, 0), 0..5, 0..4),
                ((1, 1), (1, 1), 1..5, 1..4),
                ((0, 0), (2, 1), 2..6, 1..4),
                ((3, 2), (1, 1), 1..6, 1..5),
            ] {
                let (scale_x, scale_y) = scale;
                let image_size = (
                    (scale_x * columns.end)
                        .saturating_sub(image_offset.0)
                        .max(1)
                        - 1,
                    (scale_y * rows.end).saturating_sub(image_offset.1).max(1),
                );
                let input_stride = (columns.end - origin.0) as usize;
                let input = core::iter::successors(Some(0.5_f32), |value| Some(value + 1.0))
                    .take(input_stride * (rows.end - origin.1) as usize)
                    .collect::<Vec<_>>();
                let placement = SubsampledPlacement {
                    input: &input,
                    input_stride,
                    component_origin: origin,
                    columns: columns.clone(),
                    rows: rows.clone(),
                    scale,
                    image_size,
                    image_offset,
                };
                let len = (image_size.0 * image_size.1) as usize;
                let (mut fast, mut reference) = (vec![-1.0; len], vec![-1.0; len]);
                place_subsampled(&placement, &mut fast);
                place_reference(&placement, &mut reference);
                assert_eq!(fast, reference, "scale {scale:?} offset {image_offset:?}");
            }
        }
    }

    fn by_position(
        input: Rect,
        needed: Rect,
        separation: [u8; 2],
        shrink: [u32; 2],
        offset: [u32; 2],
        plane: Rect,
    ) -> Vec<i64> {
        let covers = |sample: u32, axis: usize, position: u32| {
            let step = u32::from(separation[axis]);
            let first = [needed.x.start(), needed.y.start()][axis];
            let at = position + offset[axis];
            if shrink[axis] == 1 && first == offset[axis].div_ceil(step) {
                return sample == (at / step).max(first);
            }
            let start = step * sample / shrink[axis];
            (start..start + step).contains(&at)
        };
        let mut out = vec![-1; (plane.width() * plane.height()) as usize];
        for (index, value) in (0_u32..).zip(&mut out) {
            let x = plane.x.start() + index % plane.width();
            let y = plane.y.start() + index / plane.width();
            // Later samples replace earlier ones where they overlap.
            let column = (needed.x.start()..needed.x.end())
                .rev()
                .find(|&at| covers(at, 0, x));
            let row = (needed.y.start()..needed.y.end())
                .rev()
                .find(|&at| covers(at, 1, y));
            if let (Some(column), Some(row)) = (column, row) {
                let at = (row - input.y.start()) * input.width() + column - input.x.start();
                *value = i64::from(at) + 1000;
            }
        }
        out
    }

    #[test]
    fn samples_fill_the_positions_up_to_the_next_ones() {
        let input = Rect::spanning(2..9, 1..7);
        let samples: Vec<i64> = (0..42).collect();
        let whole = Rect::spanning(0..19, 0..16);
        let part = Rect::spanning(3..11, 4..9);
        for needed in [
            input,
            Rect::spanning(3..8, 2..6),
            Rect::spanning(4..4, 4..6),
        ] {
            for (separation, shrink) in [
                ([2, 2], [1, 1]),
                ([2, 2], [2, 2]),
                ([3, 2], [2, 1]),
                ([4, 3], [1, 3]),
                ([5, 1], [2, 1]),
            ] {
                for (offset, plane) in [
                    ([0, 0], whole),
                    ([3, 1], whole),
                    ([3, 5], whole),
                    ([1, 2], part),
                ] {
                    let axis = |axis: usize, image, plane| {
                        Axis::new(
                            (separation[axis], shrink[axis]),
                            (offset[axis], image),
                            plane,
                        )
                    };
                    let columns = axis(0, 19, plane.x.start()..plane.x.end());
                    let rows = axis(1, 16, plane.y.start()..plane.y.end());
                    let mut output = vec![-1; (plane.width() * plane.height()) as usize];
                    spread(
                        (&samples, input),
                        needed,
                        (&columns, &rows),
                        &mut output,
                        |sample| sample + 1000,
                        || Ok(()),
                    )
                    .expect("planes of the right size");
                    let expected = by_position(input, needed, separation, shrink, offset, plane);
                    assert_eq!(output, expected, "{separation:?} {shrink:?} {offset:?}");
                }
            }
        }
    }

    #[test]
    fn a_plane_that_is_too_short_is_an_error() {
        let input = Rect::spanning(0..2, 0..2);
        let axis = Axis::new((2, 1), (0, 4), 0..4);
        for len in [0, 3, 7, 11, 15] {
            let mut output = vec![0.0_f32; len];
            let samples = [1.0, 2.0, 3.0, 4.0];
            spread(
                (&samples, input),
                input,
                (&axis, &axis),
                &mut output,
                |x| x,
                || Ok(()),
            )
            .expect_err("a plane without its last row");
        }
    }
}
