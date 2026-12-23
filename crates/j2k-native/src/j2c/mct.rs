//! The irreversible multi-component transformation, as specified in
//! Annex G.2 and G.3.

use super::codestream::{ComponentInfo, Header, WaveletTransform};
use super::decode::TileDecodeContext;
use super::idwt::{pack_last_level, LastLevel};
use crate::color::round_to_u8;
use crate::error::{bail, err, ColorError, DecodingError, Result};
use crate::math::{
    dispatch, f32x8, floor_div_i64, floor_f32, mul_add, round_ties_even_then_add, Level, Simd,
};
use crate::{HtCodeBlockDecoder, J2kInverseMctJob, J2kWaveletTransform};
use j2k_codec_math::mct;

#[derive(Clone, Copy, Debug)]
pub(crate) enum NativePackTransform {
    Gray(SampleShift),
    Rgb { mct: bool },
}

/// Apply the inverse multi-component transform, as specified in G.2 and G.3.
/// `parallel` lets the CPU transform run on the Rayon pool.
pub(crate) fn apply_inverse(
    tile_ctx: &mut TileDecodeContext,
    component_infos: &[super::codestream::ComponentInfo],
    header: &Header<'_>,
    backend: &mut Option<&mut dyn HtCodeBlockDecoder>,
    parallel: bool,
) -> Result<()> {
    if tile_ctx.channel_data.len() < 3 {
        return if header.strict {
            err!(ColorError::Mct)
        } else {
            Ok(())
        };
    }

    let round_irreversible_output = tile_ctx.round_irreversible_output;
    let (s, _) = tile_ctx.channel_data.split_at_mut(3);
    let [s0, s1, s2] = s else { unreachable!() };

    let transform = component_infos[0].wavelet_transform();

    if transform != component_infos[1].wavelet_transform()
        || component_infos[1].wavelet_transform() != component_infos[2].wavelet_transform()
    {
        bail!(ColorError::Mct);
    }

    if s0.container.len() != s1.container.len() || s1.container.len() != s2.container.len() {
        bail!(ColorError::Mct);
    }

    if s0.integer_container.is_some()
        || s1.integer_container.is_some()
        || s2.integer_container.is_some()
    {
        return apply_inverse_i64(
            transform,
            s0,
            s1,
            s2,
            [
                component_infos[0].unsigned_level_shift_i64(),
                component_infos[1].unsigned_level_shift_i64(),
                component_infos[2].unsigned_level_shift_i64(),
            ],
        );
    }

    let addends = [
        component_infos[0].unsigned_level_shift(),
        component_infos[1].unsigned_level_shift(),
        component_infos[2].unsigned_level_shift(),
    ];
    let output = DeferredMct::new(
        transform,
        addends,
        round_irreversible_output && has_fractional_samples(component_infos),
    );

    if tile_ctx.defer_mct && backend.is_none() {
        tile_ctx.deferred_mct = Some(DeferredMct {
            last_level: tile_ctx.fused_last_level.take(),
            integer_shifts: integer_rct_shifts(transform, &component_infos[..3]),
            ..output
        });
        return Ok(());
    }

    let handled = if output.rounding.is_some() {
        false
    } else if let Some(backend) = backend.as_deref_mut() {
        backend.decode_inverse_mct(J2kInverseMctJob {
            transform: J2kWaveletTransform::from(transform),
            plane0: &mut s0.container,
            plane1: &mut s1.container,
            plane2: &mut s2.container,
            addend0: output.addends[0],
            addend1: output.addends[1],
            addend2: output.addends[2],
        })?
    } else {
        false
    };

    let planes = (
        &mut s0.container[..],
        &mut s1.container[..],
        &mut s2.container[..],
    );
    // Centered output never goes to the backend, so its rounding always runs
    // with the CPU transform.
    if !handled {
        transform_planes(transform, planes, output.addends, output.rounding, parallel);
    }

    Ok(())
}

/// Whether any of the first three of `component_infos`, which the colour
/// transform mixes, has samples that can be fractional.
fn has_fractional_samples(component_infos: &[ComponentInfo]) -> bool {
    component_infos
        .iter()
        .take(3)
        .any(ComponentInfo::has_fractional_samples)
}

/// The CPU transform [`apply_inverse`] applies to the first three planes,
/// on one row of each: `component_infos` are those it receives.
pub(crate) fn apply_inverse_rows(
    component_infos: &[ComponentInfo],
    round_irreversible_output: bool,
    rows: (&mut [f32], &mut [f32], &mut [f32]),
) {
    DeferredMct::for_rows(component_infos, round_irreversible_output).transform_chunk(rows);
}

/// [`apply_inverse_rows`] for reversible rows whose `f32` inverse RCT the
/// samples' bounds don't show exact: the transform in integers. Each
/// component's samples come from `wide` when given, which holds those `f32`
/// can't, else from its row, whose samples are integers `f32` holds. The
/// outputs, level shift added, round to `f32` once.
pub(crate) fn apply_inverse_rct_rows_exact<T: Copy + Into<i64>>(
    component_infos: &[ComponentInfo],
    (red, green, blue): (&mut [f32], &mut [f32], &mut [f32]),
    wide: [Option<&[T]>; 3],
) {
    let shifts = [
        component_infos[0].unsigned_level_shift_i64(),
        component_infos[1].unsigned_level_shift_i64(),
        component_infos[2].unsigned_level_shift_i64(),
    ];
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the row samples are integers f32 holds"
    )]
    let sample = |row: &[f32], wide: Option<&[T]>, index: usize| {
        wide.and_then(|wide| wide.get(index).copied())
            .map_or(row[index] as i64, Into::into)
    };
    for index in 0..red.len().min(green.len()).min(blue.len()) {
        let luma = sample(red, wide[0], index);
        let blue_difference = sample(green, wide[1], index);
        let red_difference = sample(blue, wide[2], index);
        let g = luma - floor_div_i64(red_difference + blue_difference, 4);
        #[expect(
            clippy::cast_precision_loss,
            reason = "outputs past 2^24 round; every integer output clamps them"
        )]
        {
            red[index] = (red_difference + g + shifts[0]) as f32;
            green[index] = (g + shifts[1]) as f32;
            blue[index] = (blue_difference + g + shifts[2]) as f32;
        }
    }
}

/// [`apply_inverse_rct_rows_exact`] for rows that each hold `f32` samples
/// or, where `held` says, their integers as bits, and receive the outputs in
/// place.
#[cfg(feature = "parallel")]
pub(crate) fn apply_inverse_rct_rows_exact_held(
    component_infos: &[ComponentInfo],
    (red, green, blue): (&mut [f32], &mut [f32], &mut [f32]),
    held: [bool; 3],
) {
    let shifts = [
        component_infos[0].unsigned_level_shift_i64(),
        component_infos[1].unsigned_level_shift_i64(),
        component_infos[2].unsigned_level_shift_i64(),
    ];
    #[expect(
        clippy::cast_possible_truncation,
        reason = "samples not held as integers are integers f32 holds"
    )]
    let sample = |value: f32, held: bool| {
        if held {
            i64::from(value.to_bits().cast_signed())
        } else {
            value as i64
        }
    };
    for index in 0..red.len().min(green.len()).min(blue.len()) {
        let luma = sample(red[index], held[0]);
        let blue_difference = sample(green[index], held[1]);
        let red_difference = sample(blue[index], held[2]);
        let g = luma - floor_div_i64(red_difference + blue_difference, 4);
        #[expect(
            clippy::cast_precision_loss,
            reason = "outputs past 2^24 round; every integer output clamps them"
        )]
        {
            red[index] = (red_difference + g + shifts[0]) as f32;
            green[index] = (g + shifts[1]) as f32;
            blue[index] = (blue_difference + g + shifts[2]) as f32;
        }
    }
}

/// Samples per plane in one chunk: three planes' worth stays in cache
/// between the transform and the rounding.
const MCT_CHUNK: usize = 1 << 14;

/// Samples per plane from which the chunks run on the pool. Below it, as for
/// most region decodes, fanning the chunks out costs more than it saves once
/// other decodes share the machine.
#[cfg(any(feature = "parallel", test))]
const MCT_POOL_SAMPLES: usize = 1 << 22;

/// The CPU inverse transform of the first three planes that
/// [`apply_inverse`] left to the RGB8 pack of a plain colour image.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DeferredMct {
    transform: WaveletTransform,
    addends: [f32; 3],
    rounding: Option<[f32; 3]>,
    /// The last IDWT level the decode also left to the pack: each plane
    /// holds its sub-bands rather than samples.
    last_level: Option<LastLevel>,
    /// For a reversible transform of components coded without quantization,
    /// whose coefficients are integers, the level shifts as integers (see
    /// [`integer_rct_shifts`]).
    integer_shifts: Option<[i16; 3]>,
}

/// The level shifts of `components` as integers when `transform` is the
/// reversible one and every component is coded without quantization, so its
/// coefficients, and the samples the exact `f32` transforms make of them,
/// are integers.
fn integer_rct_shifts(
    transform: WaveletTransform,
    components: &[ComponentInfo],
) -> Option<[i16; 3]> {
    let [first, second, third] = components else {
        return None;
    };
    if transform != WaveletTransform::Reversible53
        || !components
            .iter()
            .all(super::reversible_range::is_reversible)
    {
        return None;
    }
    let shift =
        |component: &ComponentInfo| i16::try_from(component.unsigned_level_shift_i64()).ok();
    Some([shift(first)?, shift(second)?, shift(third)?])
}

/// Samples per plane in one fused pack chunk: the three planes' scratch
/// stays small on the stack and in L1, and chunks are multiples of the SIMD
/// width (see [`transform_planes`]).
const PACK_CHUNK: usize = 1 << 10;

/// Fewest chunks per fused pack task.
#[cfg(feature = "parallel")]
const PACK_TASK_CHUNKS: usize = 64;

impl DeferredMct {
    /// The transform [`apply_inverse_rows`] applies to rows of
    /// `component_infos`, for a streamed decode to pack its rows with.
    pub(crate) fn for_rows(
        component_infos: &[ComponentInfo],
        round_irreversible_output: bool,
    ) -> Self {
        let addends = [
            component_infos[0].unsigned_level_shift(),
            component_infos[1].unsigned_level_shift(),
            component_infos[2].unsigned_level_shift(),
        ];
        Self::new(
            component_infos[0].wavelet_transform(),
            addends,
            round_irreversible_output && has_fractional_samples(component_infos),
        )
    }

    /// The inverse transform of samples decoded with `transform`, then
    /// their level shifts `addends`, rounding the centered output to whole
    /// numbers, ties to even, before the shift when `round_centered`: for
    /// integer output of samples that can be fractional (see
    /// [`ComponentInfo::has_fractional_samples`]).
    pub(crate) fn new(
        transform: WaveletTransform,
        addends: [f32; 3],
        round_centered: bool,
    ) -> Self {
        Self {
            transform,
            addends: if round_centered { [0.0; 3] } else { addends },
            rounding: round_centered.then_some(addends),
            last_level: None,
            integer_shifts: None,
        }
    }

    /// Whether [`Self::pack_fused_rgb8`] packs: this build fuses the RCT
    /// into the RGB8 pack for 5/3 samples on ARM64 with SIMD (they are
    /// never rounded as centered output; on x86-64 the fused pack measured
    /// no faster on AMD Zen 3), and the ICT for 9/7 samples (see
    /// [`Self::pack_rgb8`]).
    pub(crate) fn fuses_rgb8_pack(self) -> bool {
        match self.transform {
            WaveletTransform::Reversible53 => {
                cfg!(all(feature = "simd", target_arch = "aarch64")) && self.rounding.is_none()
            }
            WaveletTransform::Irreversible97 => cfg!(all(
                feature = "simd",
                any(
                    target_arch = "x86_64",
                    all(feature = "std", target_arch = "aarch64")
                )
            )),
        }
    }

    /// Transform `rows` and pack them as RGB8 into `output` in one pass,
    /// reading the rows only; with the same expressions as
    /// [`Self::transform_chunk`] and the standard RGB8 pack, so the bytes are
    /// theirs. Only where [`Self::fuses_rgb8_pack`]; otherwise nothing is
    /// written.
    fn pack_fused_rgb8(self, rows: [&[f32]; 3], output: &mut [u8]) {
        if !self.fuses_rgb8_pack() {
            return;
        }
        match self.transform {
            WaveletTransform::Reversible53 => self.pack_rct_rgb8(rows, output),
            WaveletTransform::Irreversible97 => self.pack_ict_rgb8(rows, output),
        }
    }

    /// Transform one row of each of the three components and pack it as
    /// RGB8 into `output`: through the fused pack where this build has one
    /// (see [`Self::fuses_rgb8_pack`]), which only reads the rows, otherwise
    /// transformed in place and packed by `pack`, which must be the standard
    /// RGB8 pack where the fused one exists. Both routes finish their rows
    /// here: the planes' last level as it reconstructs them (see
    /// [`Self::pack_rgb8`]) and the streamed IDWT's rows.
    #[expect(
        clippy::inline_always,
        reason = "the row finish inlines into the planes' dispatched row streamer"
    )]
    #[inline(always)]
    pub(crate) fn pack_rgb8_row(
        self,
        [r, g, b]: [&mut [f32]; 3],
        output: &mut [u8],
        pack: impl Fn([&[f32]; 3], &mut [u8]),
    ) {
        if self.fuses_rgb8_pack() {
            self.pack_fused_rgb8([r, g, b], output);
        } else {
            self.transform_chunk((&mut *r, &mut *g, &mut *b));
            pack([r, g, b], output);
        }
    }

    /// Transform the planes in place, as [`apply_inverse`] would have. Planes
    /// that hold a last level's sub-bands are left to [`Self::pack_rgb8`].
    pub(crate) fn apply(
        self,
        planes: (&mut [f32], &mut [f32], &mut [f32]),
        parallel: bool,
    ) -> Result<()> {
        if self.last_level.is_some() {
            bail!(DecodingError::IncompletePlaneStore);
        }
        transform_planes(
            self.transform,
            planes,
            self.addends,
            self.rounding,
            parallel,
        );
        Ok(())
    }

    /// Transform the planes chunk by chunk and pack each chunk as RGB8 with
    /// `pack` while it is in cache, where [`Self::apply`] transforms the
    /// whole planes and the pack reads them again. On the pool each chunk is
    /// transformed in scratch, so the planes are not written back: the
    /// workers share memory bandwidth. One thread transforms in place, which
    /// costs less than the copy. With a last level, the planes hold its
    /// high bands and the next component's LL band, with `first_ll` kept
    /// separately. Each reconstructed row is transformed and packed. Where
    /// [`Self::fuses_rgb8_pack`] (9/7 rows on hosted ARM64 and x86-64 with
    /// SIMD, and 5/3 rows on ARM64), rows take the fused pack instead of
    /// `pack`, so `pack` must be the standard RGB8 pack there.
    pub(crate) fn pack_rgb8(
        self,
        [r, g, b]: [&mut [f32]; 3],
        first_ll: &[f32],
        scratch: [&mut [f32]; 2],
        output: &mut [u8],
        parallel: bool,
        pack: impl Fn([&[f32]; 3], &mut [u8]) + Sync,
    ) -> Result<()> {
        if let Some(level) = self.last_level {
            let planes = [&*r, &*g, &*b];
            return pack_last_level(
                level,
                planes,
                first_ll,
                scratch,
                output,
                parallel,
                self.integer_shifts.filter(|_| self.rounding.is_none()),
                |rows, output| self.pack_rgb8_row(rows, output, &pack),
            );
        }
        #[cfg(feature = "parallel")]
        if parallel && r.len() > PACK_CHUNK && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            type Scratch = [[f32; PACK_CHUNK]; 3];
            let run = |scratch: &mut Scratch,
                       output: &mut [u8],
                       ((r, g), b): ((&[f32], &[f32]), &[f32])| {
                let [s0, s1, s2] = scratch;
                let (s0, s1, s2) = (&mut s0[..r.len()], &mut s1[..g.len()], &mut s2[..b.len()]);
                s0.copy_from_slice(r);
                s1.copy_from_slice(g);
                s2.copy_from_slice(b);
                self.transform_chunk((s0, s1, s2));
                pack([s0, s1, s2], output);
            };
            output
                .par_chunks_mut(3 * PACK_CHUNK)
                .zip(r.par_chunks(PACK_CHUNK).zip(g.par_chunks(PACK_CHUNK)))
                .zip(b.par_chunks(PACK_CHUNK))
                // Each task zeroes one scratch; long tasks keep that rare.
                .with_min_len(PACK_TASK_CHUNKS)
                .for_each_init(
                    || [[0.0; PACK_CHUNK]; 3],
                    |scratch, ((output, rg), b)| run(scratch, output, (rg, b)),
                );
            return Ok(());
        }
        let _ = parallel;
        let chunks = r.chunks_mut(PACK_CHUNK).zip(g.chunks_mut(PACK_CHUNK));
        let outputs = output.chunks_mut(3 * PACK_CHUNK);
        for (output, ((s0, s1), s2)) in outputs.zip(chunks.zip(b.chunks_mut(PACK_CHUNK))) {
            self.transform_chunk((s0, s1, s2));
            pack([s0, s1, s2], output);
        }
        Ok(())
    }

    /// Retain the transform's FMA and rounding boundaries while writing RGB8
    /// directly, at the dispatched SIMD level (see `math`). A separate
    /// indexed loop lets LLVM combine the conversion and interleaved stores
    /// without the streaming DWT's surrounding control flow. Kept out of line
    /// so the per-row closure of [`Self::pack_rgb8`] stays small enough to
    /// inline into the dispatched row streamer; an outlined closure loses the
    /// dispatch's target features.
    #[inline(never)]
    fn pack_ict_rgb8(self, planes: [&[f32]; 3], output: &mut [u8]) {
        if self.rounding.is_some() {
            dispatch!(Level::new(), simd => self.pack_ict_rgb8_at::<true, _>(simd, planes, output));
        } else {
            dispatch!(Level::new(), simd => self.pack_ict_rgb8_at::<false, _>(simd, planes, output));
        }
    }

    /// The loop of [`Self::pack_ict_rgb8`]: [`apply_inner_impl`]'s 9/7
    /// expressions, then [`round_centered_and_shift`] for centered output,
    /// then the standard RGB8 pack's rounding and saturating cast.
    #[expect(
        clippy::inline_always,
        reason = "RGB8 samples use the same rounding and saturating cast as the standard pack; inlined into each SIMD dispatch target"
    )]
    #[inline(always)]
    fn pack_ict_rgb8_at<const CENTERED: bool, S: Simd>(
        self,
        simd: S,
        [luma, cb, cr]: [&[f32]; 3],
        output: &mut [u8],
    ) {
        let len = (output.len() / 3)
            .min(luma.len())
            .min(cb.len())
            .min(cr.len());
        // On x86-64 whole blocks of eight pixels are packed by hand first,
        // which measured faster there than LLVM's vectorization of the loop.
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let start = self.pack_ict_rgb8_blocks::<CENTERED, S>(simd, [luma, cb, cr], output, len);
        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        let start = {
            let _ = simd;
            0
        };
        let pixels = output.as_chunks_mut::<3>().0;
        let shift = self.rounding.unwrap_or([0.0; 3]);
        for index in start..len {
            let mut red = mul_add(cr[index], mct::ICT_INV_R_CR, luma[index]) + self.addends[0];
            let mut green = mul_add(
                cr[index],
                mct::ICT_INV_G_CR,
                mul_add(cb[index], mct::ICT_INV_G_CB, luma[index]),
            ) + self.addends[1];
            let mut blue = mul_add(cb[index], mct::ICT_INV_B_CB, luma[index]) + self.addends[2];
            if CENTERED {
                red = round_ties_even_then_add(red, shift[0]);
                green = round_ties_even_then_add(green, shift[1]);
                blue = round_ties_even_then_add(blue, shift[2]);
            }
            pixels[index] = [round_to_u8(red), round_to_u8(green), round_to_u8(blue)];
        }
    }

    /// The whole blocks of eight among the first `len` pixels of
    /// [`Self::pack_ict_rgb8_at`], eight at a time: the expressions of
    /// [`apply_inner_impl`] and [`round_centered_and_shift`], then the RGB8
    /// pack. Returns how many pixels it packed.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[inline(always)]
    fn pack_ict_rgb8_blocks<const CENTERED: bool, S: Simd>(
        self,
        simd: S,
        [luma, cb, cr]: [&[f32]; 3],
        output: &mut [u8],
        len: usize,
    ) -> usize {
        use fearless_simd::{f32x8, SimdBase, SimdFloat};

        let vector_len = len / 8 * 8;
        let red_from_chroma = f32x8::splat(simd, mct::ICT_INV_R_CR);
        let green_from_red_chroma = f32x8::splat(simd, mct::ICT_INV_G_CR);
        let green_from_blue_chroma = f32x8::splat(simd, mct::ICT_INV_G_CB);
        let blue_from_chroma = f32x8::splat(simd, mct::ICT_INV_B_CB);
        let red_level = f32x8::splat(simd, self.addends[0]);
        let green_level = f32x8::splat(simd, self.addends[1]);
        let blue_level = f32x8::splat(simd, self.addends[2]);
        let shift = self.rounding.unwrap_or([0.0; 3]);
        let red_shift = f32x8::splat(simd, shift[0]);
        let green_shift = f32x8::splat(simd, shift[1]);
        let blue_shift = f32x8::splat(simd, shift[2]);
        for start in (0..vector_len).step_by(8) {
            let y_0 = f32x8::from_slice(simd, &luma[start..start + 8]);
            let y_1 = f32x8::from_slice(simd, &cb[start..start + 8]);
            let y_2 = f32x8::from_slice(simd, &cr[start..start + 8]);
            let mut red = y_2.mul_add_precise(red_from_chroma, y_0) + red_level;
            let mut green = y_2.mul_add_precise(
                green_from_red_chroma,
                y_1.mul_add_precise(green_from_blue_chroma, y_0),
            ) + green_level;
            let mut blue = y_1.mul_add_precise(blue_from_chroma, y_0) + blue_level;
            if CENTERED {
                red = red.round_ties_even() + red_shift;
                green = green.round_ties_even() + green_shift;
                blue = blue.round_ties_even() + blue_shift;
                store_whole_rgb8_x8(simd, [red, green, blue], &mut output[3 * start..3 * len]);
            } else {
                crate::color::store_rgb8_x8(
                    simd,
                    [red, green, blue],
                    &mut output[3 * start..3 * start + 24],
                );
            }
        }
        vector_len
    }

    /// The fused RCT pack of [`Self::pack_fused_rgb8`], at the dispatched
    /// SIMD level: [`apply_inner_impl`]'s 5/3 expressions, then the standard
    /// RGB8 pack's rounding and saturating cast. Kept out of line for the
    /// same reason as [`Self::pack_ict_rgb8`].
    #[inline(never)]
    fn pack_rct_rgb8(self, planes: [&[f32]; 3], output: &mut [u8]) {
        dispatch!(Level::new(), simd => self.pack_rct_rgb8_at(simd, planes, output));
    }

    /// The loop of [`Self::pack_rct_rgb8`]: an indexed loop over whole
    /// pixels, which LLVM vectorizes.
    #[expect(
        clippy::inline_always,
        reason = "RGB8 samples use the same rounding and saturating cast as the standard pack; inlined into each SIMD dispatch target"
    )]
    #[inline(always)]
    fn pack_rct_rgb8_at<S: Simd>(self, simd: S, [luma, cb, cr]: [&[f32]; 3], output: &mut [u8]) {
        let _ = simd;
        let len = (output.len() / 3)
            .min(luma.len())
            .min(cb.len())
            .min(cr.len());
        let pixels = &mut output.as_chunks_mut::<3>().0[..len];
        let (luma, cb, cr) = (&luma[..len], &cb[..len], &cr[..len]);
        for index in 0..len {
            let green = luma[index] - floor_f32((cr[index] + cb[index]) * mct::RCT_QUARTER);
            pixels[index] = [
                round_to_u8(cr[index] + green + self.addends[0]),
                round_to_u8(green + self.addends[1]),
                round_to_u8(cb[index] + green + self.addends[2]),
            ];
        }
    }

    pub(crate) fn transform_chunk(self, planes: (&mut [f32], &mut [f32], &mut [f32])) {
        transform_planes(self.transform, planes, self.addends, self.rounding, false);
    }
}

/// The RGB8 pack of eight pixels whose samples are whole numbers (the
/// centered rounding already ran), into the first 24 bytes of `output`.
/// Matches the saturating `as u8` cast (NaN to zero) like
/// [`crate::color::store_rgb8_x8`], but skips its rounding and uses the
/// signed conversion, which is exact on `0..=255` and native on x86-64 where
/// the unsigned one is emulated. With four spare bytes after the pixels, each
/// half is stored with one overlapping 16-byte store; the next pixels (or the
/// scalar remainder) overwrite the spare bytes.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline(always)]
fn store_whole_rgb8_x8<S: Simd>(
    simd: S,
    [red, green, blue]: [fearless_simd::f32x8<S>; 3],
    output: &mut [u8],
) {
    use fearless_simd::{u8x16, Bytes, SimdBase};

    let packed =
        whole_u8_x8(simd, red) | (whole_u8_x8(simd, green) << 8) | (whole_u8_x8(simd, blue) << 16);
    let indices = u8x16::from_slice(simd, &[0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 0, 0, 0, 0]);
    let (first, second) = simd.split_u32x8(packed);
    let first = first.bitcast::<u8x16<S>>().swizzle_dyn(indices);
    let second = second.bitcast::<u8x16<S>>().swizzle_dyn(indices);
    if output.len() >= 28 {
        first.store_slice(&mut output[..16]);
        second.store_slice(&mut output[12..28]);
    } else {
        output[..12].copy_from_slice(&first.to_array()[..12]);
        output[12..24].copy_from_slice(&second.to_array()[..12]);
    }
}

/// One byte value per lane of eight whole-number samples: the saturating
/// `as u8` cast (NaN to zero) through the native signed conversion.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline(always)]
fn whole_u8_x8<S: Simd>(simd: S, value: fearless_simd::f32x8<S>) -> fearless_simd::u32x8<S> {
    use fearless_simd::{f32x8, Bytes, Select, SimdBase};

    let zero = f32x8::splat(simd, 0.0);
    let clamped = value
        .simd_ge(zero)
        .select(value, zero)
        .min(f32x8::splat(simd, 255.0));
    simd.cvt_i32_f32x8(clamped).bitcast()
}

/// The CPU inverse transform, then (for centered 9/7 output) the rounding
/// and level shift, chunk by chunk so each chunk makes one trip to memory.
/// Chunks are multiples of the SIMD width, so every sample sees the same
/// operations as a whole-plane pass. `parallel` runs the chunks on the pool.
fn transform_planes(
    transform: WaveletTransform,
    (s0, s1, s2): (&mut [f32], &mut [f32], &mut [f32]),
    addends: [f32; 3],
    rounding: Option<[f32; 3]>,
    parallel: bool,
) {
    let run = |s0: &mut [f32], s1: &mut [f32], s2: &mut [f32]| {
        apply_inner(transform, s0, s1, s2, addends);
        if let Some(shift) = rounding {
            round_centered_and_shift(s0, shift[0]);
            round_centered_and_shift(s1, shift[1]);
            round_centered_and_shift(s2, shift[2]);
        }
    };
    #[cfg(feature = "parallel")]
    if parallel && s0.len() >= MCT_POOL_SAMPLES && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        s0.par_chunks_mut(MCT_CHUNK)
            .zip(s1.par_chunks_mut(MCT_CHUNK))
            .zip(s2.par_chunks_mut(MCT_CHUNK))
            .for_each(|((s0, s1), s2)| run(s0, s1, s2));
        return;
    }
    let _ = parallel;
    let chunks = s0.chunks_mut(MCT_CHUNK).zip(s1.chunks_mut(MCT_CHUNK));
    for ((s0, s1), s2) in chunks.zip(s2.chunks_mut(MCT_CHUNK)) {
        run(s0, s1, s2);
    }
}

/// The output step of one decoded component's samples: its level shift,
/// after rounding to whole numbers for centered output.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum SampleShift {
    Copy,
    Add(f32),
    RoundThenAdd(f32),
}

impl SampleShift {
    /// The step that adds `addend`, rounding first when `round`.
    pub(crate) fn new(addend: f32, round: bool) -> Self {
        if round {
            Self::RoundThenAdd(addend)
        } else if addend != 0.0 {
            Self::Add(addend)
        } else {
            Self::Copy
        }
    }

    /// The step for the samples of `component`: centered output that can be
    /// fractional rounds when `round_irreversible_output` (see
    /// [`ComponentInfo::has_fractional_samples`]).
    pub(crate) fn for_component(
        addend: f32,
        component: &ComponentInfo,
        round_irreversible_output: bool,
    ) -> Self {
        Self::new(
            addend,
            round_irreversible_output && component.has_fractional_samples(),
        )
    }

    /// What the step adds to a sample that is already an integer, which
    /// rounding leaves as it is.
    #[cfg(feature = "parallel")]
    pub(crate) fn integer_addend(self) -> f32 {
        match self {
            Self::Copy => 0.0,
            Self::Add(addend) | Self::RoundThenAdd(addend) => addend,
        }
    }

    /// Transform `samples` in place, as [`Self::copy`] would.
    #[inline]
    pub(crate) fn apply(self, samples: &mut [f32]) {
        match self {
            Self::Copy => {}
            Self::Add(addend) => {
                for sample in samples {
                    *sample += addend;
                }
            }
            Self::RoundThenAdd(addend) => round_centered_and_shift(samples, addend),
        }
    }

    /// Write the transformed `input` to `output`, of the same length.
    pub(crate) fn copy(self, input: &[f32], output: &mut [f32]) {
        match self {
            Self::Copy => output.copy_from_slice(input),
            Self::Add(addend) => {
                for (output, &input) in output.iter_mut().zip(input) {
                    *output = input + addend;
                }
            }
            Self::RoundThenAdd(addend) => dispatch!(Level::new(), _simd => {
                for (output, &input) in output.iter_mut().zip(input) {
                    *output = round_ties_even_then_add(input, addend);
                }
            }),
        }
    }
}

/// Round every sample to the nearest integer, ties to even, then add
/// `addend`: the centered output step of 9/7 samples.
pub(crate) fn round_centered_and_shift(samples: &mut [f32], addend: f32) {
    dispatch!(Level::new(), simd => round_centered_and_shift_at(simd, samples, addend));
}

/// [`round_centered_and_shift`] at the dispatched SIMD level (see `math`).
/// On x86-64 whole blocks of eight are rounded by hand first, which measured
/// faster there than LLVM's vectorization of the loop.
#[expect(
    clippy::inline_always,
    reason = "inlined into each SIMD dispatch target"
)]
#[inline(always)]
fn round_centered_and_shift_at<S: Simd>(simd: S, samples: &mut [f32], addend: f32) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    let samples = {
        use fearless_simd::{f32x8, SimdBase, SimdFloat};

        let shift = f32x8::splat(simd, addend);
        let (chunks, rest) = samples.as_chunks_mut::<8>();
        for chunk in chunks {
            (f32x8::from_slice(simd, chunk).round_ties_even() + shift).store_slice(chunk);
        }
        rest
    };
    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
    let _ = simd;
    for sample in samples {
        *sample = round_ties_even_then_add(*sample, addend);
    }
}

fn apply_inverse_i64(
    transform: WaveletTransform,
    s0: &mut super::ComponentData,
    s1: &mut super::ComponentData,
    s2: &mut super::ComponentData,
    addends: [i64; 3],
) -> Result<()> {
    if transform != WaveletTransform::Reversible53 {
        bail!(ColorError::Mct);
    }

    let (Some(y0), Some(y1), Some(y2)) = (
        s0.integer_container.as_mut(),
        s1.integer_container.as_mut(),
        s2.integer_container.as_mut(),
    ) else {
        bail!(ColorError::Mct);
    };
    if y0.len() != y1.len() || y1.len() != y2.len() {
        bail!(ColorError::Mct);
    }

    for ((y0, y1), y2) in y0.iter_mut().zip(y1.iter_mut()).zip(y2.iter_mut()) {
        let src0 = *y0;
        let src1 = *y1;
        let src2 = *y2;
        let green = src0 - floor_div_i64(src2 + src1, 4);
        *y0 = src2 + green + addends[0];
        *y1 = green + addends[1];
        *y2 = src1 + green + addends[2];
    }

    Ok(())
}

pub(crate) fn apply_inner(
    transform: WaveletTransform,
    s0: &mut [f32],
    s1: &mut [f32],
    s2: &mut [f32],
    addends: [f32; 3],
) {
    dispatch!(Level::new(), simd => apply_inner_impl(simd, transform, s0, s1, s2, addends));
}

#[expect(
    clippy::inline_always,
    reason = "the SIMD implementation is intentionally specialized and inlined at the architecture dispatch boundary"
)]
#[inline(always)]
fn apply_inner_impl<S: Simd>(
    simd: S,
    transform: WaveletTransform,
    s0: &mut [f32],
    s1: &mut [f32],
    s2: &mut [f32],
    addends: [f32; 3],
) {
    match transform {
        // Irreversible MCT, specified in G.3.
        WaveletTransform::Irreversible97 => {
            let red_from_chroma = f32x8::splat(simd, mct::ICT_INV_R_CR);
            let green_from_red_chroma = f32x8::splat(simd, mct::ICT_INV_G_CR);
            let green_from_blue_chroma = f32x8::splat(simd, mct::ICT_INV_G_CB);
            let blue_from_chroma = f32x8::splat(simd, mct::ICT_INV_B_CB);
            let red_level = f32x8::splat(simd, addends[0]);
            let green_level = f32x8::splat(simd, addends[1]);
            let blue_level = f32x8::splat(simd, addends[2]);
            let (s0_chunks, s0_rest) = s0.as_chunks_mut::<8>();
            let (s1_chunks, s1_rest) = s1.as_chunks_mut::<8>();
            let (s2_chunks, s2_rest) = s2.as_chunks_mut::<8>();
            for ((y0, y1), y2) in s0_chunks.iter_mut().zip(s1_chunks).zip(s2_chunks) {
                let y_0 = f32x8::from_slice(simd, y0);
                let y_1 = f32x8::from_slice(simd, y1);
                let y_2 = f32x8::from_slice(simd, y2);

                let i0 = y_2.mul_add(red_from_chroma, y_0) + red_level;
                let i1 = y_2.mul_add(
                    green_from_red_chroma,
                    y_1.mul_add(green_from_blue_chroma, y_0),
                ) + green_level;
                let i2 = y_1.mul_add(blue_from_chroma, y_0) + blue_level;

                i0.store(y0);
                i1.store(y1);
                i2.store(y2);
            }
            for ((y0, y1), y2) in s0_rest.iter_mut().zip(s1_rest).zip(s2_rest) {
                let src0 = *y0;
                let src1 = *y1;
                let src2 = *y2;
                // Same fused expressions as the SIMD body above and Metal.
                *y0 = mul_add(src2, mct::ICT_INV_R_CR, src0) + addends[0];
                *y1 = mul_add(
                    src2,
                    mct::ICT_INV_G_CR,
                    mul_add(src1, mct::ICT_INV_G_CB, src0),
                ) + addends[1];
                *y2 = mul_add(src1, mct::ICT_INV_B_CB, src0) + addends[2];
            }
        }
        // Reversible MCT, specified in G.2.
        WaveletTransform::Reversible53 => {
            let quarter = f32x8::splat(simd, mct::RCT_QUARTER);
            let red_level = f32x8::splat(simd, addends[0]);
            let green_level = f32x8::splat(simd, addends[1]);
            let blue_level = f32x8::splat(simd, addends[2]);
            let (s0_chunks, s0_rest) = s0.as_chunks_mut::<8>();
            let (s1_chunks, s1_rest) = s1.as_chunks_mut::<8>();
            let (s2_chunks, s2_rest) = s2.as_chunks_mut::<8>();
            for ((y0, y1), y2) in s0_chunks.iter_mut().zip(s1_chunks).zip(s2_chunks) {
                let y_0 = f32x8::from_slice(simd, y0);
                let y_1 = f32x8::from_slice(simd, y1);
                let y_2 = f32x8::from_slice(simd, y2);

                let i1 = y_0 - ((y_2 + y_1) * quarter).floor();
                let i0 = y_2 + i1 + red_level;
                let i2 = y_1 + i1 + blue_level;

                i0.store(y0);
                (i1 + green_level).store(y1);
                i2.store(y2);
            }
            for ((y0, y1), y2) in s0_rest.iter_mut().zip(s1_rest).zip(s2_rest) {
                let src0 = *y0;
                let src1 = *y1;
                let src2 = *y2;
                let i1 = src0 - floor_f32((src2 + src1) * mct::RCT_QUARTER);
                *y0 = src2 + i1 + addends[0];
                *y1 = i1 + addends[1];
                *y2 = src1 + i1 + addends[2];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::round_f32;
    use std::time::{Duration, Instant};

    #[test]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the test pack rounds and saturates to 8 bits like the RGB8 output"
    )]
    fn chunked_inverse_mct_matches_whole_plane_passes() {
        // Serial cases: planes a few chunks long with a ragged tail. Pool
        // cases: planes past the pool floor, in a two-thread pool so the pool
        // path runs on any machine.
        let small = 2 * MCT_CHUNK + 13;
        let large = MCT_POOL_SAMPLES + 13;
        let plane = |seed: u32, len: usize| {
            (0..len)
                .map(|index| {
                    let index = u32::try_from(index).expect("index fits u32");
                    f32::from(u16::try_from((index * seed) % 4093).expect("u16")) / 8.0 - 255.0
                })
                .collect::<Vec<_>>()
        };
        let planes = |len| [plane(7, len), plane(13, len), plane(29, len)];
        let addends = [128.0, 0.0, 2048.0];
        for transform in [
            WaveletTransform::Reversible53,
            WaveletTransform::Irreversible97,
        ] {
            for (rounding, parallel, len) in [
                (None, false, small),
                (None, true, large),
                (Some(addends), false, small),
                (Some(addends), true, large),
            ] {
                let mut expected = planes(len);
                let [e0, e1, e2] = &mut expected;
                apply_inner(transform, e0, e1, e2, addends);
                if let Some(shift) = rounding {
                    for (plane, shift) in [e0, e1, e2].into_iter().zip(shift) {
                        round_centered_and_shift(plane, shift);
                    }
                }
                let mut actual = planes(len);
                let [a0, a1, a2] = &mut actual;
                let mut run =
                    || transform_planes(transform, (a0, a1, a2), addends, rounding, parallel);
                #[cfg(feature = "parallel")]
                if parallel {
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(2)
                        .build()
                        .expect("two-thread pool")
                        .install(run);
                } else {
                    run();
                }
                #[cfg(not(feature = "parallel"))]
                run();
                assert!(
                    actual
                        .iter()
                        .flatten()
                        .map(|v| v.to_bits())
                        .eq(expected.iter().flatten().map(|v| v.to_bits())),
                    "{transform:?} {rounding:?} {parallel}"
                );

                // The pack that fuses the deferred transform writes the same bytes.
                let pack = |[r, g, b]: [&[f32]; 3], output: &mut [u8]| {
                    let samples = r.iter().zip(g).zip(b);
                    for (pixel, ((r, g), b)) in
                        output.as_chunks_mut::<3>().0.iter_mut().zip(samples)
                    {
                        pixel.copy_from_slice(&[*r, *g, *b].map(|v| v.round() as u8));
                    }
                };
                let mut packed = vec![0_u8; 3 * len];
                pack([&expected[0], &expected[1], &expected[2]], &mut packed);
                let [mut s0, mut s1, mut s2] = planes(len);
                let mut fused = vec![0_u8; 3 * len];
                DeferredMct {
                    transform,
                    addends,
                    rounding,
                    last_level: None,
                    integer_shifts: None,
                }
                .pack_rgb8(
                    [&mut s0, &mut s1, &mut s2],
                    &[],
                    [&mut [], &mut []],
                    &mut fused,
                    parallel,
                    pack,
                )
                .expect("fused pack");
                assert_eq!(fused, packed, "fused {transform:?} {rounding:?} {parallel}");
            }
        }
    }

    #[test]
    fn inverse_mct_applies_mixed_addends_to_simd_chunks_and_scalar_tail() {
        let source0 = [-15.0, -8.0, -1.0, 0.0, 1.0, 7.0, 13.0, 21.0, 34.0];
        let source1 = [9.0, -7.0, 5.0, -3.0, 1.0, 2.0, -4.0, 6.0, -8.0];
        let source2 = [-6.0, 4.0, -2.0, 0.0, 2.0, -4.0, 6.0, -8.0, 10.0];
        let addends = [128.0, 0.0, 2048.0];

        for transform in [
            WaveletTransform::Reversible53,
            WaveletTransform::Irreversible97,
        ] {
            let mut plane0 = source0;
            let mut plane1 = source1;
            let mut plane2 = source2;
            apply_inner(transform, &mut plane0, &mut plane1, &mut plane2, addends);

            for index in 0..source0.len() {
                let (expected0, expected1, expected2) = match transform {
                    WaveletTransform::Reversible53 => {
                        let green = source0[index]
                            - floor_f32((source2[index] + source1[index]) * mct::RCT_QUARTER);
                        (source2[index] + green, green, source1[index] + green)
                    }
                    WaveletTransform::Irreversible97 => (
                        source0[index] + mct::ICT_INV_R_CR * source2[index],
                        source0[index]
                            + mct::ICT_INV_G_CB * source1[index]
                            + mct::ICT_INV_G_CR * source2[index],
                        source0[index] + mct::ICT_INV_B_CB * source1[index],
                    ),
                };
                let expected = [
                    expected0 + addends[0],
                    expected1 + addends[1],
                    expected2 + addends[2],
                ];
                let actual = [plane0[index], plane1[index], plane2[index]];
                if transform == WaveletTransform::Reversible53 {
                    assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
                } else {
                    for (actual, expected) in actual.into_iter().zip(expected) {
                        assert!((actual - expected).abs() <= 0.000_25);
                    }
                }
            }
        }
    }

    #[test]
    fn irreversible_scalar_tail_matches_simd_body_bits() {
        // These inputs round differently fused and unfused, so a tail computed
        // without FMA disagrees with the SIMD body and with Metal.
        let y0 = f32::from_bits(0xc23e_1ece);
        let y1 = f32::from_bits(0x4126_4c1f);
        let y2 = f32::from_bits(0xc129_2742);
        let expected = [
            crate::math::mul_add(y2, mct::ICT_INV_R_CR, y0),
            crate::math::mul_add(
                y2,
                mct::ICT_INV_G_CR,
                crate::math::mul_add(y1, mct::ICT_INV_G_CB, y0),
            ),
            crate::math::mul_add(y1, mct::ICT_INV_B_CB, y0),
        ];
        assert_ne!(
            expected[0].to_bits(),
            (y0 + mct::ICT_INV_R_CR * y2).to_bits(),
            "fixture must separate fused from unfused rounding"
        );

        let mut plane0 = [y0; 9];
        let mut plane1 = [y1; 9];
        let mut plane2 = [y2; 9];
        apply_inner(
            WaveletTransform::Irreversible97,
            &mut plane0,
            &mut plane1,
            &mut plane2,
            [0.0; 3],
        );

        for index in 0..plane0.len() {
            assert_eq!(
                [plane0[index], plane1[index], plane2[index]].map(f32::to_bits),
                expected.map(f32::to_bits),
                "sample {index}"
            );
        }

        // Move the FMA-sensitive values to a rounding tie. Unfused arithmetic
        // crosses this tie in either the direct or centered conversion.
        let deferred = DeferredMct {
            transform: WaveletTransform::Irreversible97,
            addends: expected.map(|sample| 0.5 - sample),
            rounding: None,
            last_level: None,
            integer_shifts: None,
        };
        let mut packed = [0_u8; 27];
        deferred.pack_ict_rgb8([&[y0; 9], &[y1; 9], &[y2; 9]], &mut packed);
        assert_eq!(packed, [1; 27]);
        let centered = DeferredMct {
            rounding: Some([128.0; 3]),
            ..deferred
        };
        centered.pack_ict_rgb8([&[y0; 9], &[y1; 9], &[y2; 9]], &mut packed);
        assert_eq!(packed, [128; 27]);
    }

    #[test]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "the reference pack rounds and saturates to 8 bits like the RGB8 output"
    )]
    fn fused_ict_pack_matches_transform_then_pack() {
        // Ties, saturation on both sides, NaN and infinities, in vector
        // blocks and a ragged remainder.
        let mut values = vec![
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            0.5,
            -0.5,
            1.5,
            2.5,
            254.5,
            255.5,
            -127.5,
            127.5,
            f32::from_bits(0x3eff_ffff),
            f32::from_bits(0xc117_fffc),
        ];
        let mut state = 0x2545_f491_u32;
        while values.len() < 3 * 61 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            values.push((state >> 8) as f32 / 16_384.0 - 512.0);
        }
        let (luma, chroma) = values.split_at(61);
        let (cb, cr) = chroma.split_at(61);
        for (addends, rounding) in [
            ([0.0; 3], Some([128.0; 3])),
            ([128.0; 3], None),
            ([0.25, -3.0, 127.5], None),
        ] {
            let deferred = DeferredMct {
                transform: WaveletTransform::Irreversible97,
                addends,
                rounding,
                last_level: None,
                integer_shifts: None,
            };
            let mut planes = [luma.to_vec(), cb.to_vec(), cr.to_vec()];
            let [r, g, b] = &mut planes;
            deferred.transform_chunk((r.as_mut_slice(), g.as_mut_slice(), b.as_mut_slice()));
            let expected: Vec<u8> = (0..luma.len())
                .flat_map(|index| planes.each_ref().map(|plane| round_f32(plane[index]) as u8))
                .collect();
            for len in [0, 7, 8, 9, 16, 61] {
                let mut packed = vec![0xa5_u8; 3 * len];
                deferred.pack_ict_rgb8([&luma[..len], &cb[..len], &cr[..len]], &mut packed);
                assert_eq!(packed, expected[..3 * len], "{rounding:?} {len}");
                // Output room past the planes' pixels stays untouched.
                let mut packed = vec![0xa5_u8; 3 * len + 5];
                deferred.pack_ict_rgb8([&luma[..len], &cb[..len], &cr[..len]], &mut packed);
                assert_eq!(packed[..3 * len], expected[..3 * len], "{rounding:?} {len}");
                assert!(
                    packed[3 * len..].iter().all(|&byte| byte == 0xa5),
                    "{rounding:?} {len}"
                );
            }
        }
    }

    #[test]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "the reference pack rounds and saturates to 8 bits like the RGB8 output"
    )]
    fn fused_rct_pack_matches_transform_then_pack() {
        // Integers on both sides of the 8-bit range, halves (a reversible
        // plane past the exact range is not all integers), NaN and
        // infinities, in vector blocks and a ragged remainder.
        let mut values = vec![
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            0.5,
            -0.5,
            1.5,
            -129.0,
            127.0,
            255.5,
            -127.5,
            16_777_218.0,
            -16_777_216.0,
            f32::from_bits(0x3eff_ffff),
        ];
        let mut state = 0x2545_f491_u32;
        while values.len() < 3 * 61 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let value = (state >> 8) as f32 / 64.0 - 512.0;
            values.push(if state.is_multiple_of(4) {
                value
            } else {
                value.floor()
            });
        }
        let (luma, chroma) = values.split_at(61);
        let (cb, cr) = chroma.split_at(61);
        for addends in [[128.0; 3], [0.0; 3], [0.25, -3.0, 127.5]] {
            let deferred = DeferredMct::new(WaveletTransform::Reversible53, addends, true);
            let mut planes = [luma.to_vec(), cb.to_vec(), cr.to_vec()];
            let [r, g, b] = &mut planes;
            deferred.transform_chunk((r.as_mut_slice(), g.as_mut_slice(), b.as_mut_slice()));
            let expected: Vec<u8> = (0..luma.len())
                .flat_map(|index| planes.each_ref().map(|plane| round_f32(plane[index]) as u8))
                .collect();
            for len in [0, 7, 8, 9, 16, 61] {
                let rows = [&luma[..len], &cb[..len], &cr[..len]];
                let mut packed = vec![0xa5_u8; 3 * len + 5];
                deferred.pack_rct_rgb8(rows, &mut packed);
                assert_eq!(packed[..3 * len], expected[..3 * len], "{addends:?} {len}");
                // Output room past the rows' pixels stays untouched.
                assert!(packed[3 * len..].iter().all(|&byte| byte == 0xa5));
                // Every dispatched variant writes the same bytes.
                for (index, simd_level) in crate::math::test_levels().into_iter().enumerate() {
                    let mut at_level = vec![0xa5_u8; 3 * len + 5];
                    dispatch!(simd_level, simd => deferred.pack_rct_rgb8_at(
                        simd, rows, &mut at_level,
                    ));
                    assert_eq!(at_level, packed, "{addends:?} {len} SIMD level {index}");
                }
                // Where rows take the fused pack, the rows themselves stay as
                // read.
                if !deferred.fuses_rgb8_pack() {
                    continue;
                }
                let mut rows = rows.map(<[f32]>::to_vec);
                let [r, g, b] = &mut rows;
                let mut finished = vec![0_u8; 3 * len];
                let row_slices = [r.as_mut_slice(), g.as_mut_slice(), b.as_mut_slice()];
                deferred.pack_rgb8_row(row_slices, &mut finished, |_, _| {
                    panic!("the fused pack replaces the standard one")
                });
                assert_eq!(finished, expected[..3 * len], "{addends:?} {len}");
                let bits = |rows: [&[f32]; 3]| {
                    rows.map(|row| row.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
                };
                assert_eq!(
                    bits([&r[..], &g[..], &b[..]]),
                    bits([&luma[..len], &cb[..len], &cr[..len]])
                );
            }
        }
    }

    #[test]
    fn irreversible_output_rounds_before_unsigned_level_shift() {
        let mut samples = [f32::from_bits(0xc117_fffc), -9.5, -8.5];
        round_centered_and_shift(&mut samples, 128.0);
        assert_eq!(
            samples.map(f32::to_bits),
            [119.0, 118.0, 120.0].map(f32::to_bits)
        );
        // A full SIMD block and a remainder round the same way.
        let mut samples = [
            f32::from_bits(0xc117_fffc),
            -9.5,
            -8.5,
            0.5,
            1.5,
            2.5,
            -0.5,
            -1.5,
            254.5,
            -128.5,
            f32::from_bits(0x3eff_ffff),
        ];
        round_centered_and_shift(&mut samples, 128.0);
        assert_eq!(
            samples.map(f32::to_bits),
            [119.0, 118.0, 120.0, 128.0, 130.0, 130.0, 128.0, 126.0, 382.0, 0.0, 128.0]
                .map(f32::to_bits)
        );

        let deferred = DeferredMct {
            transform: WaveletTransform::Irreversible97,
            addends: [0.0; 3],
            rounding: Some([128.0; 3]),
            last_level: None,
            integer_shifts: None,
        };
        let mut packed = [0_u8; 27];
        deferred.pack_ict_rgb8(
            [&[f32::from_bits(0xc117_fffc); 9], &[0.0; 9], &[0.0; 9]],
            &mut packed,
        );
        assert_eq!(packed, [119; 27]);
    }

    #[test]
    #[ignore = "performance guard harness; run explicitly with --ignored --nocapture"]
    fn inverse_mct_shift_fusion_perf_guard() {
        const LEN: usize = 512 * 512;
        const SAMPLES: usize = 21;
        let source0 = (0..LEN)
            .map(|index| {
                f32::from(u16::try_from(index % 251).expect("bounded test sample")) - 125.0
            })
            .collect::<Vec<_>>();
        let source1 = (0..LEN)
            .map(|index| f32::from(u16::try_from(index % 127).expect("bounded test sample")) - 63.0)
            .collect::<Vec<_>>();
        let source2 = (0..LEN)
            .map(|index| f32::from(u16::try_from(index % 61).expect("bounded test sample")) - 30.0)
            .collect::<Vec<_>>();
        let mut plane0 = source0.clone();
        let mut plane1 = source1.clone();
        let mut plane2 = source2.clone();
        let addends = [128.0, 128.0, 128.0];
        let mut fused = Vec::with_capacity(SAMPLES);
        let mut separate = Vec::with_capacity(SAMPLES);

        for _ in 0..SAMPLES {
            plane0.copy_from_slice(&source0);
            plane1.copy_from_slice(&source1);
            plane2.copy_from_slice(&source2);
            let started = Instant::now();
            apply_inner(
                WaveletTransform::Irreversible97,
                &mut plane0,
                &mut plane1,
                &mut plane2,
                addends,
            );
            std::hint::black_box((&plane0, &plane1, &plane2));
            fused.push(started.elapsed());

            plane0.copy_from_slice(&source0);
            plane1.copy_from_slice(&source1);
            plane2.copy_from_slice(&source2);
            let started = Instant::now();
            apply_inner(
                WaveletTransform::Irreversible97,
                &mut plane0,
                &mut plane1,
                &mut plane2,
                [0.0; 3],
            );
            for plane in [&mut plane0, &mut plane1, &mut plane2] {
                for sample in plane {
                    *sample += 128.0;
                }
            }
            std::hint::black_box((&plane0, &plane1, &plane2));
            separate.push(started.elapsed());
        }

        let fused = median(fused);
        let separate = median(separate);
        eprintln!(
            "j2k_native_inverse_mct_shift_perf len={LEN} fused_us={} separate_us={}",
            fused.as_micros(),
            separate.as_micros()
        );
        assert!(
            fused.as_nanos().saturating_mul(100) <= separate.as_nanos().saturating_mul(95),
            "fused inverse MCT/sign shift must improve its targeted median by at least 5%"
        );
    }

    fn median(mut samples: Vec<Duration>) -> Duration {
        samples.sort_unstable();
        samples[samples.len() / 2]
    }
}
