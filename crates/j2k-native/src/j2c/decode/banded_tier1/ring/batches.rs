// SPDX-License-Identifier: MIT OR Apache-2.0

//! [`RowOutput::write_batches`]: a tile's rows reconstructed a batch at a
//! time, one pool task per component, and finished on the pool.

use super::exact::{batch_rct_fits, reconstruct_rows_into, BatchIntegers};
use super::{Rgb8Rows, RowOutput};
use crate::error::{DecodingError, ValidationError};
use crate::j2c::decode::{reversible_exact, store, Result, TileToDecode};
use crate::j2c::idwt::{LineReconstruction, SubBandRows};
use crate::j2c::mct::DeferredMct;
use crate::ComponentPlane;

#[cfg(feature = "parallel")]
impl RowOutput<'_, '_, '_> {
    /// [`Self::write`] through one reader per component, each on its own
    /// pool task, `batch` rows at a time. Each component's reconstruction
    /// advances `batch` rows into its own rows of `scratch`, then the rows
    /// are transformed and handed over, packed straight into the sink's RGB8
    /// destination when it has one for three 8-bit components. With room for
    /// two batches in `scratch`, a batch is transformed and packed on the
    /// pool while the next one reconstructs.
    pub(in crate::j2c::decode) fn write_batches(
        &mut self,
        lines: &mut [LineReconstruction<'_>],
        readers: &mut [&mut (dyn SubBandRows + Send)],
        scratch: &mut [f32],
        batch: usize,
    ) -> Result<()> {
        let (copy, components) = (self.copy, lines.len());
        let width = copy.width() as usize;
        if lines.is_empty() || width == 0 || batch == 0 {
            return Ok(());
        }
        let batch_len = width
            .checked_mul(batch)
            .ok_or(ValidationError::ImageTooLarge)?;
        let half = batch_len
            .checked_mul(components)
            .ok_or(ValidationError::ImageTooLarge)?;
        let transform = (self.tile, self.round_irreversible_output);
        let tasks = readers.len();
        let (now, rest) = scratch.split_at_mut(half.min(scratch.len()));
        // With room for two batches, a batch is transformed and handed over
        // on the pool while the next one reconstructs in the other half of
        // `scratch`.
        let pipelined = rest.len() >= half;
        let mut halves = [now, rest];
        // A checked tile's batches keep the rows whose samples `f32` can't
        // hold as integers, for the inverse RCT.
        if self.checked_rct && batch > BatchIntegers::MAX_ROWS {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        let checked = self.checked_rct;
        let mut integers = [BatchIntegers::default(); 2];
        // The rows, from a row, of the batch in `halves[1]` left to finish.
        let mut pending = None;
        let mut y = copy.y.start();
        loop {
            let rows = (copy.y.end().saturating_sub(y) as usize).min(batch);
            let [now, before] = &mut halves;
            let [now_integers, before_integers] = &mut integers;
            let done = pending.take();
            if rows == 0 {
                if let Some(done) = done {
                    self.finish_batch(
                        transform,
                        (before, checked.then_some(&*before_integers)),
                        done,
                        (batch_len, components, tasks),
                        None,
                    )?;
                }
                return Ok(());
            }
            let mut parts = batch_parts(now, batch_len, rows * width, components)?;
            let mut reconstruct = || {
                reconstruct_batch(
                    lines,
                    readers,
                    &mut parts[..components],
                    (y, width),
                    checked.then_some(&mut *now_integers),
                )
            };
            match done {
                Some(done) => self.finish_batch(
                    transform,
                    (before, checked.then_some(&*before_integers)),
                    done,
                    (batch_len, components, tasks),
                    Some(&mut reconstruct),
                )?,
                None => reconstruct()?,
            }
            if pipelined {
                pending = Some((y, rows));
                halves.swap(0, 1);
                integers.swap(0, 1);
            } else {
                let [now, _] = &mut halves;
                self.finish_batch(
                    transform,
                    (now, checked.then_some(&integers[0])),
                    (y, rows),
                    (batch_len, components, tasks),
                    None,
                )?;
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "a batch holds at most the `copy.y1 - y` rows left, a u32"
            )]
            let rows = rows as u32;
            y += rows;
        }
    }

    /// Transform the `rows` rows of each component in `buffer`, `batch_len`
    /// samples apart, from row `y`, in up to `tasks` ranges, and hand them
    /// over: packed into the sink's RGB8 rows when it has them, else through
    /// `write_rows`. With `alongside`, the rows finish on the pool while
    /// `alongside` runs here.
    fn finish_batch(
        &mut self,
        transform: (&TileToDecode<'_>, bool),
        (buffer, integers): (&mut [f32], Option<&BatchIntegers>),
        (y, rows): (u32, usize),
        (batch_len, components, tasks): (usize, usize, usize),
        alongside: Option<&mut dyn FnMut() -> Result<()>>,
    ) -> Result<()> {
        let width = self.copy.width() as usize;
        let mut parts = batch_parts(buffer, batch_len, rows * width, components)?;
        let mct = self.mct;
        let destination = self.rgb8_rows(y, rows)?;
        let packed = destination.is_some();
        let mct = mct.filter(|_| packed);
        let finished = match alongside {
            Some(alongside) => {
                let mut finished = Ok(0);
                let mut alongside_result = Ok(());
                overlap(
                    || {
                        finished = finish_rows(
                            (transform, mct, integers),
                            &mut parts[..components],
                            width,
                            destination,
                            tasks,
                        );
                    },
                    || alongside_result = alongside(),
                );
                alongside_result.and(finished)
            }
            None => finish_rows(
                (transform, mct, integers),
                &mut parts[..components],
                width,
                destination,
                tasks,
            ),
        };
        #[cfg(test)]
        if let Ok(rows) = finished {
            self.integer_rct_rows += rows;
        }
        let finished = finished.map(drop);
        let samples = rows * width * components;
        if packed {
            // The rows are in the destination once they are packed, whatever
            // failed alongside, so they count as handed over: a tile that
            // then fails must not decode them again.
            self.streamed = self.streamed.saturating_add(samples);
            return finished;
        }
        finished?;
        self.write_component_rows(&parts[..components], y, rows)?;
        self.streamed = self.streamed.saturating_add(samples);
        if self.target.stopped() {
            return Err(DecodingError::SinkStopped.into());
        }
        Ok(())
    }

    /// Hand `rows` rows of each component in `parts`, from row `y`, to the
    /// sink.
    fn write_component_rows(&mut self, parts: &[&mut [f32]], y: u32, rows: usize) -> Result<()> {
        let (copy, region) = (self.copy, self.region);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "`rows` is one batch of the copy rectangle's rows, at most its u32 height"
        )]
        let component_rows: [ComponentPlane<'_>; 4] =
            core::array::from_fn(|index| ComponentPlane {
                samples: parts.get(index).map_or(&[][..], |part| &**part),
                dimensions: (copy.width(), rows as u32),
                bit_depth: self.depths[index].0,
                signed: self.depths[index].1,
                sampling: (1, 1),
            });
        self.target.write_rows(
            copy.x.start() - region.x.start(),
            y - region.y.start(),
            &component_rows[..parts.len()],
        )
    }
}

/// Each component's first `len` samples of its `batch_len` in `buffer`.
#[cfg(feature = "parallel")]
fn batch_parts(
    buffer: &mut [f32],
    batch_len: usize,
    len: usize,
    components: usize,
) -> Result<[&mut [f32]; 4]> {
    let mut parts: [&mut [f32]; 4] = Default::default();
    for (part, chunk) in parts
        .iter_mut()
        .zip(buffer.chunks_exact_mut(batch_len))
        .take(components)
    {
        *part = chunk
            .get_mut(..len)
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    }
    if parts[..components.min(4)]
        .iter()
        .any(|part| part.len() != len)
    {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    Ok(parts)
}

/// Run `spawned` on the pool while `inline` runs here, and return once both
/// have.
#[cfg(feature = "parallel")]
fn overlap(spawned: impl FnOnce() + Send, inline: impl FnOnce()) {
    rayon::in_place_scope(|scope| {
        scope.spawn(move |_| spawned());
        inline();
    });
}

/// Reconstruct the next `parts[c].len() / width` rows of each component `c`,
/// from row `first_y`, into `parts[c]`, through its own reader: on the pool,
/// one component per task. With `integers`, rows whose samples `f32` can't
/// hold keep their integers there.
#[cfg(feature = "parallel")]
fn reconstruct_batch(
    lines: &mut [LineReconstruction<'_>],
    readers: &mut [&mut (dyn SubBandRows + Send)],
    parts: &mut [&mut [f32]],
    (first_y, width): (u32, usize),
    integers: Option<&mut BatchIntegers>,
) -> Result<()> {
    if readers.len() < lines.len() {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    let mut results: [Result<()>; 4] = core::array::from_fn(|_| Ok(()));
    let mut unchecked = BatchIntegers::default();
    let checked = integers.is_some();
    let integers = integers.unwrap_or(&mut unchecked);
    rayon::in_place_scope(|scope| {
        let mut tasks = lines
            .iter_mut()
            .zip(readers.iter_mut())
            .zip(parts.iter_mut())
            .zip(results.iter_mut())
            .zip(integers.bounds.iter_mut().zip(integers.rows.iter_mut()));
        let first = tasks.next();
        for ((((line, reader), part), result), held) in tasks {
            scope.spawn(move |_| {
                *result = reconstruct_rows_into(
                    line,
                    &mut **reader,
                    (part, checked.then_some(held)),
                    (first_y, width),
                );
            });
        }
        if let Some(((((line, reader), part), result), held)) = first {
            *result = reconstruct_rows_into(
                line,
                &mut **reader,
                (part, checked.then_some(held)),
                (first_y, width),
            );
        }
    });
    results.into_iter().collect()
}

/// One range of a batch's rows: each component's rows and their output,
/// and for a checked tile, what the batch holds as integers from its row
/// `first`.
#[cfg(feature = "parallel")]
struct BatchRows<'p, 'o, 'l, 'i> {
    parts: [&'p mut [f32]; 4],
    rgb8: Option<Rgb8Rows<'o, 'l>>,
    integers: Option<(&'i BatchIntegers, usize)>,
}

/// How a batch's rows are transformed: the tile and whether irreversible
/// samples round, the RGB8 pack's MCT, and a checked tile's integers.
#[cfg(feature = "parallel")]
type BatchTransform<'t, 'i> = (
    (&'t TileToDecode<'t>, bool),
    Option<DeferredMct>,
    Option<&'i BatchIntegers>,
);

#[cfg(feature = "parallel")]
impl BatchRows<'_, '_, '_, '_> {
    /// Transform the rows one at a time, as [`RowOutput::write`] does, then
    /// pack them into the RGB8 rows if there are any; with the `mct` of
    /// three components and RGB8 rows, each row finishes through
    /// [`DeferredMct::pack_rgb8_row`] instead. Returns the rows whose
    /// inverse RCT ran in integers.
    fn finish(
        mut self,
        ((tile, round_irreversible_output), mct): ((&TileToDecode<'_>, bool), Option<DeferredMct>),
        components: usize,
        width: usize,
    ) -> Result<usize> {
        let rows = self.parts[0].len().checked_div(width).unwrap_or(0);
        if let Some((integers, first)) = self.integers {
            if !batch_rct_fits(integers, first..first + rows, components) {
                return self.finish_checked(
                    (tile, round_irreversible_output),
                    (integers, first),
                    components,
                    width,
                );
            }
        }
        if let (Some(mct), Some(rgb8)) = (mct, self.rgb8.as_mut()) {
            let [red, green, blue, _] = &mut self.parts;
            let samples = red
                .chunks_exact_mut(width)
                .zip(green.chunks_exact_mut(width))
                .zip(blue.chunks_exact_mut(width));
            for (index, ((red, green), blue)) in samples.enumerate() {
                let pixels = rgb8.pixels(index, width)?;
                mct.pack_rgb8_row([red, green, blue], pixels, crate::color::pack_rgb8);
            }
            return Ok(0);
        }
        for row in 0..rows {
            let mut outputs: [&mut [f32]; 4] = Default::default();
            for (output, part) in outputs.iter_mut().zip(self.parts.iter_mut()) {
                *output = part
                    .get_mut(row * width..(row + 1) * width)
                    .unwrap_or_default();
            }
            store::transform_streamed_rows(
                tile,
                round_irreversible_output,
                &mut outputs[..components],
            )?;
        }
        self.pack(width)?;
        Ok(0)
    }

    /// Pack the transformed rows into the RGB8 rows, if there are any.
    fn pack(self, width: usize) -> Result<()> {
        let Some(mut rgb8) = self.rgb8 else {
            return Ok(());
        };
        let [red, green, blue, _] = &self.parts;
        let samples = red
            .chunks_exact(width)
            .zip(green.chunks_exact(width))
            .zip(blue.chunks_exact(width));
        for (index, ((red, green), blue)) in samples.enumerate() {
            let pixels = rgb8.pixels(index, width)?;
            crate::color::pack_rgb8([red, green, blue], pixels);
        }
        Ok(())
    }

    /// [`Self::finish`] for a checked tile's rows whose bounds don't show
    /// the `f32` inverse RCT exact, or some of which hold integers: each row
    /// whose samples, or largest magnitudes, need it runs the transform in
    /// integers, then the rows are packed.
    fn finish_checked(
        mut self,
        (tile, round_irreversible_output): (&TileToDecode<'_>, bool),
        (integers, first): (&BatchIntegers, usize),
        components: usize,
        width: usize,
    ) -> Result<usize> {
        let rows = self.parts[0].len().checked_div(width).unwrap_or(0);
        let mut exact_rows = 0;
        for row in 0..rows {
            let held: [bool; 4] =
                core::array::from_fn(|component| integers.holds_integers(component, first + row));
            let mut outputs: [&mut [f32]; 4] = Default::default();
            for (output, part) in outputs.iter_mut().zip(self.parts.iter_mut()) {
                *output = part
                    .get_mut(row * width..(row + 1) * width)
                    .unwrap_or_default();
            }
            let exact = match &outputs {
                [red, green, blue, _] => reversible_exact::streamed_rct_needs_integers(
                    [red, green, blue],
                    [
                        held[0].then(|| reversible_exact::integer_bits(red)),
                        held[1].then(|| reversible_exact::integer_bits(green)),
                        held[2].then(|| reversible_exact::integer_bits(blue)),
                    ],
                    [integers.bounds[0], integers.bounds[1], integers.bounds[2]],
                ),
            };
            store::transform_streamed_rows_held(
                tile,
                round_irreversible_output,
                &mut outputs[..components],
                (&held[..components], exact),
            )?;
            exact_rows += usize::from(exact);
        }
        self.pack(width)?;
        Ok(exact_rows)
    }
}

/// Transform each component's rows in `parts`, `width` samples each, and
/// pack them into `rgb8` when given, in up to `tasks` ranges of rows, all but
/// the first spawned on the pool.
#[cfg(feature = "parallel")]
fn finish_rows(
    (tile_transform, mct, integers): BatchTransform<'_, '_>,
    parts: &mut [&mut [f32]],
    width: usize,
    mut rgb8: Option<Rgb8Rows<'_, '_>>,
    tasks: usize,
) -> Result<usize> {
    let transform = (tile_transform, mct);
    let components = parts.len();
    let rows = parts
        .first()
        .map_or(0, |part| part.len().checked_div(width).unwrap_or(0));
    if components == 0 || components > 4 || rows == 0 {
        return Ok(0);
    }
    let range_rows = rows.div_ceil(tasks.clamp(1, 4));
    let mut rest: [&mut [f32]; 4] = Default::default();
    for (rest, part) in rest.iter_mut().zip(parts.iter_mut()) {
        *rest = &mut **part;
    }
    let mut ranges: [Option<BatchRows<'_, '_, '_, '_>>; 4] = Default::default();
    let mut first = 0;
    for range in &mut ranges {
        let take = range_rows.min(rest[0].len() / width);
        if take == 0 {
            break;
        }
        let mut range_parts: [&mut [f32]; 4] = Default::default();
        for (part, rest) in range_parts.iter_mut().zip(rest.iter_mut()) {
            let samples = core::mem::take(rest);
            let (head, tail) = samples.split_at_mut((take * width).min(samples.len()));
            *part = head;
            *rest = tail;
        }
        let range_rgb8 = match rgb8.take() {
            Some(rows) => {
                let (head, tail) = rows.split_at(take);
                rgb8 = Some(tail);
                Some(head)
            }
            None => None,
        };
        *range = Some(BatchRows {
            parts: range_parts,
            rgb8: range_rgb8,
            integers: integers.map(|integers| (integers, first)),
        });
        first += take;
    }
    let mut results: [Result<usize>; 4] = core::array::from_fn(|_| Ok(0));
    rayon::in_place_scope(|scope| {
        let mut jobs = ranges.into_iter().zip(results.iter_mut());
        let first = jobs.next();
        for (range, result) in jobs {
            if let Some(range) = range {
                scope.spawn(move |_| *result = range.finish(transform, components, width));
            }
        }
        if let Some((Some(range), result)) = first {
            *result = range.finish(transform, components, width);
        }
    });
    results.into_iter().sum()
}
