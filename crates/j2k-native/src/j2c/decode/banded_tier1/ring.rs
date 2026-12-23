// SPDX-License-Identifier: MIT OR Apache-2.0

//! The streamed IDWT's rings, and the rows they finish handed over to the
//! tile's row target.

use alloc::vec::Vec;

use crate::error::{DecodingError, ValidationError};
use crate::j2c::decode::{
    record_workspace, reversible_exact, store, MainHeader, Result, TileRecords, TileToDecode,
    TileWorkspace,
};
use crate::j2c::idwt::{LinePlan, LineReconstruction, SubBandRows};
use crate::j2c::mct::DeferredMct;
use crate::tiles::Rect;
use crate::{
    try_zero_fill_decode_elements, ComponentPlane, ComponentRowSink, IntegerComponentRows,
};

#[cfg(feature = "parallel")]
mod batches;
#[cfg(feature = "parallel")]
mod exact;

/// Plan every component's streamed reconstruction of its active levels.
/// No plans when no component has rows to reconstruct; every component of
/// a 1x1-sampled tile reconstructs the same rows.
/// Pull each component's active levels before constructing its line plan,
/// preserving the serial caller's band-push and error order.
pub(in crate::j2c::decode) fn plan_tile_lines(
    tile: &TileToDecode<'_>,
    main_header: &MainHeader<'_>,
    workspace: &TileWorkspace,
    records: &TileRecords<'_>,
    active_levels: impl ExactSizeIterator<Item = Result<usize>>,
) -> Result<Vec<LinePlan>> {
    let mut line_plans = Vec::new();
    line_plans
        .try_reserve_exact(active_levels.len())
        .map_err(|_| DecodingError::HostAllocationFailed)?;
    for (component_index, (component_info, levels)) in
        tile.components.iter().zip(active_levels).enumerate()
    {
        let check = reversible_exact::line_check(tile, component_index);
        if let Some(plan) = LinePlan::new(
            records,
            workspace,
            component_index,
            levels?,
            main_header,
            (component_info.transformation(), &check),
        )? {
            line_plans.push(plan);
        }
    }
    if line_plans.is_empty() {
        return Ok(line_plans);
    }
    if line_plans.len() != tile.components.len()
        || line_plans
            .iter()
            .any(|plan| plan.copy != line_plans[0].copy || plan.region != line_plans[0].region)
    {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    Ok(line_plans)
}

/// Build every component's reconstruction in its own slice of the ring buffer.
pub(in crate::j2c::decode) fn line_reconstructions<'a>(
    plans: &[LinePlan],
    ring_lens: &[usize],
    mut rings: &'a mut [f32],
) -> Result<Vec<LineReconstruction<'a>>> {
    let mut lines = Vec::new();
    lines
        .try_reserve_exact(plans.len())
        .map_err(|_| DecodingError::HostAllocationFailed)?;
    for (plan, len) in plans.iter().zip(ring_lens) {
        let (ring, tail) = core::mem::take(&mut rings).split_at_mut(*len);
        rings = tail;
        lines.push(plan.reconstruction(ring)?);
    }
    Ok(lines)
}

/// Take the context's ring buffer, grown to hold every plan's rings and
/// `scratch_len` more samples, and return it with each plan's ring length.
pub(in crate::j2c::decode) fn take_line_buffer(
    workspace: &mut TileWorkspace,
    records: &TileRecords<'_>,
    line_plans: &[LinePlan],
    scratch_len: usize,
) -> Result<(Vec<f32>, Vec<usize>)> {
    let mut ring_lens = Vec::new();
    ring_lens
        .try_reserve_exact(line_plans.len())
        .map_err(|_| DecodingError::HostAllocationFailed)?;
    for plan in line_plans {
        ring_lens.push(plan.ring_len()?);
    }
    let total = ring_lens
        .iter()
        .try_fold(scratch_len, |total, len| total.checked_add(*len))
        .ok_or(ValidationError::ImageTooLarge)?;
    debug_assert!(
        total <= records.roi_idwt_charge_elements,
        "the ROI plan charged {} IDWT samples for {total}",
        records.roi_idwt_charge_elements
    );
    let mut buffer = core::mem::take(&mut workspace.idwt_line_rings);
    let resized = if buffer.len() < total {
        try_zero_fill_decode_elements(&mut buffer, total)
    } else {
        Ok(())
    };
    workspace.idwt_line_rings = buffer;
    resized?;
    record_workspace(workspace, records, 0)?;
    let mut buffer = core::mem::take(&mut workspace.idwt_line_rings);
    buffer.truncate(total);
    Ok((buffer, ring_lens))
}

/// Where a streamed tile hands its rows over.
pub(in crate::j2c::decode) enum RowTarget<'o, 'l> {
    /// The decode's row sink.
    Sink(&'o mut (dyn ComponentRowSink + 'l)),
    /// A tile worker's own lines of the RGB8 region the decode's sink
    /// offers (see `tile_workers::decode_region_tiles`).
    #[cfg_attr(
        not(feature = "parallel"),
        expect(dead_code, reason = "only tile workers hand a tile its own lines")
    )]
    Lines(&'o mut TileLines<'l>),
}

#[cfg(feature = "parallel")]
impl<'l> RowTarget<'_, 'l> {
    /// The same target, borrowed for a shorter time.
    pub(in crate::j2c::decode) fn reborrow(&mut self) -> RowTarget<'_, 'l> {
        match self {
            Self::Sink(sink) => RowTarget::Sink(&mut **sink),
            Self::Lines(lines) => RowTarget::Lines(lines),
        }
    }
}

impl RowTarget<'_, '_> {
    /// Hand rows of component samples to the sink. Lines take only packed
    /// RGB8 rows, so they refuse samples.
    fn write_rows(&mut self, x: u32, y: u32, planes: &[ComponentPlane<'_>]) -> Result<()> {
        match self {
            Self::Sink(sink) => {
                sink.write_rows(x, y, planes);
                Ok(())
            }
            Self::Lines(_) => Err(DecodingError::CodeBlockDecodeFailure.into()),
        }
    }

    fn stopped(&self) -> bool {
        match self {
            Self::Sink(sink) => sink.stopped(),
            Self::Lines(_) => false,
        }
    }

    /// Whether the target takes rows of component samples as integers.
    fn takes_integer_rows(&self) -> bool {
        match self {
            Self::Sink(sink) => sink.takes_integer_rows(),
            Self::Lines(_) => false,
        }
    }

    /// Hand rows of component samples to the sink as integers.
    fn write_integer_rows(
        &mut self,
        x: u32,
        y: u32,
        planes: &[IntegerComponentRows<'_>],
    ) -> Result<()> {
        match self {
            Self::Sink(sink) => {
                sink.write_integer_rows(x, y, planes);
                Ok(())
            }
            Self::Lines(_) => Err(DecodingError::CodeBlockDecodeFailure.into()),
        }
    }
}

/// One tile's own lines of the RGB8 region a row sink offers (see
/// `ComponentRowSink::rgb8_region`): for each row the tile reconstructs, the
/// bytes of exactly its columns, which no other tile's lines hold.
pub(in crate::j2c::decode) struct TileLines<'l> {
    /// The rows and columns the tile reconstructs, relative to the region.
    pub(in crate::j2c::decode) rect: Rect,
    /// A line of `3 * rect.width()` bytes for each of `rect`'s rows.
    pub(in crate::j2c::decode) lines: Vec<&'l mut [u8]>,
}

/// Where a tile's reconstructed rows go: transformed, then to the target.
pub(in crate::j2c::decode) struct RowOutput<'o, 't, 'l> {
    tile: &'o TileToDecode<'t>,
    target: RowTarget<'o, 'l>,
    round_irreversible_output: bool,
    control: crate::DecodeOperationControl,
    /// Each component's bit depth and signedness.
    depths: [(u8, bool); 4],
    /// The rows, in the coordinates of `region`, that the tile reconstructs.
    copy: Rect,
    region: Rect,
    /// The inverse MCT of three 8-bit components, which finishes their rows
    /// for an RGB8 destination (see [`DeferredMct::pack_rgb8_row`]).
    mct: Option<DeferredMct>,
    /// Whether the tile's inverse RCT follows reconstructions that run the
    /// data check (see `reversible_exact`), so that a row whose bounds
    /// don't show the `f32` transform exact runs it in integers.
    pub(in crate::j2c::decode) checked_rct: bool,
    /// Rows whose inverse RCT ran in integers.
    #[cfg(test)]
    pub(in crate::j2c::decode) integer_rct_rows: usize,
    /// Samples handed to the sink.
    pub(in crate::j2c::decode) streamed: usize,
}

impl<'o, 't, 'l> RowOutput<'o, 't, 'l> {
    /// The output of `tile`'s rows `copy`, in the coordinates of `region`,
    /// to `target`.
    pub(in crate::j2c::decode) fn new(
        tile: &'o TileToDecode<'t>,
        target: RowTarget<'o, 'l>,
        workspace: &TileWorkspace,
        copy: Rect,
        region: Rect,
    ) -> Self {
        let depths: [(u8, bool); 4] = core::array::from_fn(|index| {
            workspace
                .component_planes
                .get(index)
                .map_or((0, false), |component| {
                    (component.sample_format.bits, component.sample_format.signed)
                })
        });
        let rgb8 = tile.components.len() == 3 && depths[..3].iter().all(|(depth, _)| *depth == 8);
        Self {
            tile,
            target,
            round_irreversible_output: workspace.round_irreversible_output,
            control: workspace.operation_control.clone(),
            depths,
            copy,
            region,
            mct: (rgb8 && tile.multiple_component_transformation).then(|| {
                DeferredMct::for_rows(&tile.components, workspace.round_irreversible_output)
            }),
            checked_rct: reversible_exact::line_check(tile, 0).colour,
            #[cfg(test)]
            integer_rct_rows: 0,
            streamed: 0,
        }
    }

    /// The target's RGB8 rows for `rows` rows of the tile from row `y`,
    /// when it has a destination for three 8-bit components. A tile's own
    /// lines must be the rows and columns it reconstructs, and only take
    /// three 8-bit components.
    fn rgb8_rows(&mut self, y: u32, rows: usize) -> Result<Option<Rgb8Rows<'_, 'l>>> {
        let (copy, region) = (self.copy, self.region);
        let rgb8 = self.depths.len() >= 3
            && self.tile.components.len() == 3
            && self.depths[..3].iter().all(|(depth, _)| *depth == 8);
        match &mut self.target {
            RowTarget::Sink(sink) => {
                if !rgb8 {
                    return Ok(None);
                }
                let Some(out) = sink.rgb8_region(region.width(), region.height()) else {
                    return Ok(None);
                };
                let stride = region.width() as usize * 3;
                let start = (y - region.y.start()) as usize * stride;
                let out = out
                    .get_mut(start..start + rows * stride)
                    .ok_or(DecodingError::CodeBlockDecodeFailure)?;
                Ok(Some(Rgb8Rows {
                    lines: Rgb8Lines::Strided { out, stride },
                    x: (copy.x.start() - region.x.start()) as usize * 3,
                }))
            }
            RowTarget::Lines(tile) => {
                let own = Rect::spanning(
                    copy.x.start() - region.x.start()..copy.x.end() - region.x.start(),
                    copy.y.start() - region.y.start()..copy.y.end() - region.y.start(),
                );
                // A mismatch fails the tile, and the region decodes again on
                // the serial loop.
                if !rgb8 || tile.rect != own {
                    return Err(DecodingError::CodeBlockDecodeFailure.into());
                }
                let first = (y - copy.y.start()) as usize;
                let lines = tile
                    .lines
                    .get_mut(first..first + rows)
                    .ok_or(DecodingError::CodeBlockDecodeFailure)?;
                Ok(Some(Rgb8Rows {
                    lines: Rgb8Lines::Lines(lines),
                    x: 0,
                }))
            }
        }
    }

    /// Advance every component's reconstruction a row at a time and finish
    /// each row in the IDWT's ring once no lifting step reads it: transformed
    /// in place and packed into the sink's RGB8 rows when it has them, the
    /// inverse MCT fused into the pack where [`DeferredMct::pack_rgb8_row`]
    /// fuses it, else handed to `write_rows`.
    #[expect(
        clippy::too_many_lines,
        reason = "the row loop keeps every component's row, the RCT check and both kinds of target in one place"
    )]
    pub(in crate::j2c::decode) fn write(
        &mut self,
        lines: &mut [LineReconstruction<'_>],
        rows: &mut dyn SubBandRows,
    ) -> Result<()> {
        let (copy, components) = (self.copy, lines.len());
        let width = copy.width() as usize;
        if lines.is_empty() || width == 0 {
            return Ok(());
        }
        let (tile, round_irreversible_output, mct) =
            (self.tile, self.round_irreversible_output, self.mct);
        // Rows whose last level lifts in `i32` lanes go to a sink that takes
        // integers as they are (see `integer_addends`); otherwise each such
        // row takes its level shift as it becomes values, in the same pass.
        if let Some(addends) = self.integer_addends(lines) {
            return self.write_integers(lines, rows, addends);
        }
        if !tile.multiple_component_transformation {
            for (line, info) in lines.iter_mut().zip(&tile.components) {
                line.set_level_shift(info.level_shift_f32());
            }
        }
        for y in copy.y.start()..copy.y.end() {
            self.control.check()?;
            // Every component's row final before any takes the arrival that
            // frees it, so the bands decode in the order rows handed over
            // final read them, and a failing tile meets the same band first.
            for line in lines.iter_mut() {
                line.finish_next_row(rows)?;
            }
            // The bounds cover every row handed over so far, this one too.
            let mut bounds = [None; 3];
            if self.checked_rct {
                for (bound, line) in bounds.iter_mut().zip(lines.iter()) {
                    *bound = line.output_bound();
                }
            }
            let mut outputs: [&mut [f32]; 4] = Default::default();
            let mut integers: [Option<&[i32]>; 4] = Default::default();
            let mut shifted = [false; 4];
            for (((line, output), row_integers), shifted) in lines
                .iter_mut()
                .zip(outputs.iter_mut())
                .zip(integers.iter_mut())
                .zip(shifted.iter_mut())
            {
                let row = line
                    .next_row_unread(rows)?
                    .ok_or(DecodingError::CodeBlockDecodeFailure)?;
                if row.y != y || row.samples.len() != width {
                    return Err(DecodingError::CodeBlockDecodeFailure.into());
                }
                *output = row.samples;
                *row_integers = row.integers;
                *shifted = row.shifted;
            }
            let shifted = &shifted[..components];
            let outputs = &mut outputs[..components];
            let exact = self.checked_rct
                && match &*outputs {
                    [red, green, blue, ..] => reversible_exact::streamed_rct_needs_integers(
                        [red, green, blue],
                        [integers[0], integers[1], integers[2]],
                        bounds,
                    ),
                    _ => false,
                };
            let transform_rows = |outputs: &mut [&mut [f32]]| {
                if exact {
                    store::transform_streamed_rows_exact(
                        tile,
                        round_irreversible_output,
                        outputs,
                        &integers[..components],
                    )
                } else {
                    store::transform_streamed_rows_shifted(
                        tile,
                        round_irreversible_output,
                        outputs,
                        shifted,
                    )
                }
            };
            #[cfg(test)]
            {
                self.integer_rct_rows += usize::from(exact);
            }
            if let Some(mut rgb8) = self.rgb8_rows(y, 1)? {
                let pixels = rgb8.pixels(0, width)?;
                match (mct.filter(|_| !exact), outputs) {
                    (Some(mct), [red, green, blue]) => {
                        mct.pack_rgb8_row([red, green, blue], pixels, crate::color::pack_rgb8);
                    }
                    (_, outputs) => {
                        transform_rows(outputs)?;
                        let [red, green, blue, ..] = outputs else {
                            return Err(DecodingError::CodeBlockDecodeFailure.into());
                        };
                        crate::color::pack_rgb8([red, green, blue], pixels);
                    }
                }
                self.streamed = self.streamed.saturating_add(width * components);
                continue;
            }
            transform_rows(outputs)?;
            let component_rows: [ComponentPlane<'_>; 4] =
                core::array::from_fn(|index| ComponentPlane {
                    samples: outputs.get(index).map_or(&[][..], |row| &**row),
                    dimensions: (copy.width(), 1),
                    bit_depth: self.depths[index].0,
                    signed: self.depths[index].1,
                    sampling: (1, 1),
                });
            self.target.write_rows(
                copy.x.start() - self.region.x.start(),
                y - self.region.y.start(),
                &component_rows[..components],
            )?;
            self.streamed = self.streamed.saturating_add(width * components);
            if self.target.stopped() {
                return Err(DecodingError::SinkStopped.into());
            }
        }
        Ok(())
    }
}

impl RowOutput<'_, '_, '_> {
    /// The level shift of each component when the tile's rows go to the
    /// target as integers: it has no inverse MCT, its target takes integers
    /// and no RGB8 pack, and every component's last level lifts in `i32`
    /// lanes, with a level shift `i32` holds.
    fn integer_addends(&self, lines: &[LineReconstruction<'_>]) -> Option<[i32; 4]> {
        let rgb8 = self.tile.components.len() == 3
            && self.depths[..3].iter().all(|(depth, _)| *depth == 8);
        if self.tile.multiple_component_transformation
            || rgb8
            || lines.len() > 4
            || !self.target.takes_integer_rows()
            || !lines.iter().all(LineReconstruction::last_level_lanes)
        {
            return None;
        }
        let mut addends = [0; 4];
        for (addend, info) in addends.iter_mut().zip(&self.tile.components) {
            *addend = i32::try_from(info.level_shift_i64()).ok()?;
        }
        Some(addends)
    }

    /// [`Self::write`] for a tile whose rows go to the target as integers
    /// (see [`Self::integer_addends`]).
    fn write_integers(
        &mut self,
        lines: &mut [LineReconstruction<'_>],
        rows: &mut dyn SubBandRows,
        addends: [i32; 4],
    ) -> Result<()> {
        let (copy, components) = (self.copy, lines.len());
        let width = copy.width() as usize;
        for line in lines.iter_mut() {
            if !line.hand_over_bits() {
                return Err(DecodingError::CodeBlockDecodeFailure.into());
            }
        }
        for y in copy.y.start()..copy.y.end() {
            self.control.check()?;
            // As in `write`: every component's row final first.
            for line in lines.iter_mut() {
                line.finish_next_row(rows)?;
            }
            let mut samples: [&[i32]; 4] = Default::default();
            for (line, samples) in lines.iter_mut().zip(samples.iter_mut()) {
                let row = line
                    .next_row_unread(rows)?
                    .ok_or(DecodingError::CodeBlockDecodeFailure)?;
                if row.y != y || row.samples.len() != width || !row.bits {
                    return Err(DecodingError::CodeBlockDecodeFailure.into());
                }
                *samples = bytemuck::cast_slice(row.samples);
            }
            let planes: [IntegerComponentRows<'_>; 4] =
                core::array::from_fn(|index| IntegerComponentRows {
                    samples: samples[index],
                    dimensions: (copy.width(), 1),
                    bit_depth: self.depths[index].0,
                    signed: self.depths[index].1,
                    addend: addends[index],
                });
            self.target.write_integer_rows(
                copy.x.start() - self.region.x.start(),
                y - self.region.y.start(),
                &planes[..components],
            )?;
            self.streamed = self.streamed.saturating_add(width * components);
            if self.target.stopped() {
                return Err(DecodingError::SinkStopped.into());
            }
        }
        Ok(())
    }
}

/// Output rows that take three 8-bit components packed as RGB8.
struct Rgb8Rows<'o, 'l> {
    /// One output line per reconstructed row.
    lines: Rgb8Lines<'o, 'l>,
    /// Where the reconstructed samples start in each output line, in bytes.
    x: usize,
}

/// The lines of [`Rgb8Rows`].
enum Rgb8Lines<'o, 'l> {
    /// Whole output rows, `stride` bytes each.
    Strided { out: &'o mut [u8], stride: usize },
    /// A tile worker's own lines (see [`TileLines`]).
    Lines(&'o mut [&'l mut [u8]]),
}

impl Rgb8Rows<'_, '_> {
    /// The pixels of line `index` that `width` reconstructed samples fill.
    fn pixels(&mut self, index: usize, width: usize) -> Result<&mut [u8]> {
        let line = match &mut self.lines {
            Rgb8Lines::Strided { out, stride } => index
                .checked_mul(*stride)
                .and_then(|start| out.get_mut(start..start.checked_add(*stride)?)),
            Rgb8Lines::Lines(lines) => lines.get_mut(index).map(|line| &mut **line),
        };
        line.and_then(|line| line.get_mut(self.x..self.x.checked_add(width.checked_mul(3)?)?))
            .ok_or_else(|| DecodingError::CodeBlockDecodeFailure.into())
    }

    /// The first `rows` lines, and the rest.
    #[cfg(feature = "parallel")]
    fn split_at(self, rows: usize) -> (Self, Self) {
        let x = self.x;
        let (head, tail) = match self.lines {
            Rgb8Lines::Strided { out, stride } => {
                let (head, tail) = out.split_at_mut(rows.saturating_mul(stride).min(out.len()));
                (
                    Rgb8Lines::Strided { out: head, stride },
                    Rgb8Lines::Strided { out: tail, stride },
                )
            }
            Rgb8Lines::Lines(lines) => {
                let (head, tail) = lines.split_at_mut(rows.min(lines.len()));
                (Rgb8Lines::Lines(head), Rgb8Lines::Lines(tail))
            }
        };
        (Self { lines: head, x }, Self { lines: tail, x })
    }
}
