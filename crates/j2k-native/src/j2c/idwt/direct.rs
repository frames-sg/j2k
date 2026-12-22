// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;

use super::super::build::Decomposition;
use super::super::codestream::WaveletTransform;
use super::super::decode::DecompositionStorage;
use super::super::rect::IntRect;
use super::banded::{
    filter_2d_banded, filter_2d_banded_from_bands, filter_2d_banded_lanes, packed_band_rects,
    use_banded,
};
use super::horizontal::{filter_horizontal, filter_horizontal_codestream};
use super::integer;
use super::interleave::{interleave_samples, interleave_samples_into};
use super::model::{CoefficientSource, IDWTInput, IDWTTempOutput};
use super::roi::interleave_samples_roi;
use super::vertical::{filter_vertical, filter_vertical_codestream};
use crate::error::{bail, DecodingError};
use crate::{
    checked_decode_usize_product2, try_resize_decode_elements, HtCodeBlockDecoder, J2kIdwtBand,
    J2kIdwtNormalization, J2kRect, J2kSingleDecompositionIdwtJob, J2kWaveletTransform, Result,
};

#[expect(
    clippy::too_many_arguments,
    reason = "the level driver keeps both IDWT buffers, the band scratch, backend hook, and optional fused output shift explicit"
)]
pub(super) fn apply_level(
    input: IDWTInput<'_>,
    target: &mut Vec<f32>,
    band_scratch: &mut Vec<f32>,
    decomposition: &Decomposition,
    transform: WaveletTransform,
    storage: &DecompositionStorage<'_>,
    backend: &mut Option<&mut dyn HtCodeBlockDecoder>,
    parallel: bool,
    final_shift: crate::j2c::mct::SampleShift,
) -> Result<(IDWTTempOutput, bool)> {
    let handled = if let Some(backend) = backend.as_deref_mut() {
        let required_len = checked_decode_usize_product2(
            decomposition.rect.width() as usize,
            decomposition.rect.height() as usize,
        )?;
        try_resize_decode_elements(target, required_len, 0.0)?;
        let job = single_decomposition_job(input, decomposition, storage, transform);
        let normalization = match transform {
            WaveletTransform::Reversible53 => J2kIdwtNormalization::Standard,
            WaveletTransform::Irreversible97 => J2kIdwtNormalization::OpenJpegCodestream,
        };
        backend
            .decode_single_decomposition_idwt_with_normalization(job, normalization, target)
            .map_err(|_| DecodingError::CodeBlockDecodeFailure)?
    } else {
        false
    };

    if handled {
        Ok((
            IDWTTempOutput {
                rect: decomposition.rect,
            },
            false,
        ))
    } else if use_banded(
        decomposition.rect.width() as usize,
        decomposition.rect.height() as usize,
    ) {
        let output = filter_2d_banded(
            input,
            decomposition,
            target,
            band_scratch,
            transform,
            storage,
            parallel,
            final_shift,
        )?;
        Ok((
            output,
            !matches!(final_shift, crate::j2c::mct::SampleShift::Copy),
        ))
    } else {
        Ok((
            filter_2d(input, target, decomposition, transform, storage)?,
            false,
        ))
    }
}

/// One 5/3 level in `i32` lanes (see [`super::integer`]) into `target`,
/// from its LL band `input`, which holds bits when `ll_bits` and decoded
/// coefficients otherwise. The level is written as bits.
pub(super) fn apply_level_lanes(
    input: IDWTInput<'_>,
    ll_bits: bool,
    target: &mut Vec<f32>,
    band_scratch: &mut Vec<f32>,
    decomposition: &Decomposition,
    storage: &DecompositionStorage<'_>,
    parallel: bool,
) -> Result<IDWTTempOutput> {
    let rect = decomposition.rect;
    let (width, height) = (rect.width() as usize, rect.height() as usize);
    let len = checked_decode_usize_product2(width, height)?;
    super::try_grow_level_buffer(target, len)?;
    let band = |index: usize| {
        &storage.coefficients[storage.sub_bands[decomposition.sub_bands[index]]
            .coefficients
            .clone()]
    };
    let bands = [input.coefficients, band(0), band(1), band(2)];
    if use_banded(width, height) {
        filter_2d_banded_lanes(rect, bands, target, band_scratch, ll_bits, parallel)?;
    } else {
        integer::synthesize_level(rect, bands, ll_bits, &mut target[..len]);
    }
    Ok(IDWTTempOutput { rect })
}

/// CPU reconstruction into a previous component's initialized dead prefix.
/// Keep this separate from the ordinary vector and accelerator path.
pub(super) fn apply_level_into(
    input: IDWTInput<'_>,
    target: &mut [f32],
    band_scratch: &mut Vec<f32>,
    decomposition: &Decomposition,
    transform: WaveletTransform,
    storage: &DecompositionStorage<'_>,
    parallel: bool,
) -> Result<IDWTTempOutput> {
    let rect = decomposition.rect;
    let len = checked_decode_usize_product2(rect.width() as usize, rect.height() as usize)?;
    let target = &mut target[..len];
    if use_banded(rect.width() as usize, rect.height() as usize) {
        let band = |index: usize| {
            &storage.coefficients[storage.sub_bands[decomposition.sub_bands[index]]
                .coefficients
                .clone()]
        };
        filter_2d_banded_from_bands(
            rect,
            [input.coefficients, band(0), band(1), band(2)],
            target,
            band_scratch,
            transform,
            super::OPENJPEG_NORMALIZED_HIGH_PASS_F32,
            parallel,
        )?;
    } else {
        interleave_samples_into(input, decomposition, target, storage);
        if rect.width() > 0 && rect.height() > 0 {
            filter_horizontal_codestream(target, rect, transform);
            filter_vertical_codestream(target, rect, transform);
        }
    }
    Ok(IDWTTempOutput { rect })
}

pub(crate) fn apply_single_decomposition_idwt_job(
    job: J2kSingleDecompositionIdwtJob<'_>,
    target: &mut Vec<f32>,
) -> Result<()> {
    apply_single_decomposition_idwt_job_with_normalization(job, target, false, false)
}

pub(crate) fn apply_codestream_single_decomposition_idwt_job(
    job: J2kSingleDecompositionIdwtJob<'_>,
    target: &mut Vec<f32>,
    parallel: bool,
) -> Result<()> {
    apply_single_decomposition_idwt_job_with_normalization(job, target, true, parallel)
}

#[derive(Clone, Copy)]
pub(crate) struct CodestreamPyramidLevel<'a> {
    pub(crate) rect: J2kRect,
    pub(crate) high: [J2kIdwtBand<'a>; 3],
}

impl CodestreamPyramidLevel<'static> {
    pub(crate) const EMPTY: Self = Self {
        rect: J2kRect {
            x0: 0,
            y0: 0,
            x1: 0,
            y1: 0,
        },
        high: [J2kIdwtBand {
            rect: J2kRect {
                x0: 0,
                y0: 0,
                x1: 0,
                y1: 0,
            },
            coefficients: &[],
        }; 3],
    };
}

/// Scratch needed when the last two reversible levels can share one pool dispatch.
pub(crate) fn gray_pyramid_pair_scratch_elements(
    inner: J2kRect,
    outer: J2kRect,
    parallel: bool,
) -> Result<Option<usize>> {
    if !parallel {
        return Ok(None);
    }
    super::banded::planned_pair_band_scratch_elements(
        inner.try_into()?,
        outer.try_into()?,
        WaveletTransform::Reversible53,
    )
}

/// Reconstruct the levels below a grayscale image's fused output stage.
/// Both native tiles and retained plans supply packed detail bands. The last
/// write goes to `output`; previous levels alternate between the two vectors.
pub(crate) fn apply_codestream_pyramid(
    initial_ll: J2kIdwtBand<'_>,
    levels: &[CodestreamPyramidLevel<'_>],
    output: &mut Vec<f32>,
    scratch: &mut Vec<f32>,
    band_scratch: &mut Vec<f32>,
    parallel: bool,
    check: impl FnMut() -> Result<()>,
) -> Result<(J2kRect, usize)> {
    reconstruct_pyramid(
        initial_ll,
        levels,
        PyramidTarget::Vector(output),
        scratch,
        band_scratch,
        parallel,
        check,
    )
}

/// Later color components can use the consumed coefficient prefix of the previous
/// plane as their output while component zero's reconstructed LL stays in its vector.
pub(super) enum PyramidTarget<'a> {
    Vector(&'a mut Vec<f32>),
    Prefix(&'a mut [f32]),
}

impl PyramidTarget<'_> {
    fn writable(&mut self, len: usize) -> Result<&mut [f32]> {
        match self {
            Self::Vector(v) => {
                super::try_grow_level_buffer(v, len)?;
                Ok(&mut v[..len])
            }
            Self::Prefix(slice) => slice
                .get_mut(..len)
                .ok_or_else(|| DecodingError::OutputBufferTooSmall.into()),
        }
    }
    fn samples(&self, len: usize) -> &[f32] {
        match self {
            Self::Vector(v) => &v[..len],
            Self::Prefix(slice) => &slice[..len],
        }
    }
    fn finish(&mut self, len: usize) {
        if let Self::Vector(v) = self {
            v.truncate(len);
        }
    }
}

pub(super) fn reconstruct_pyramid(
    initial_ll: J2kIdwtBand<'_>,
    levels: &[CodestreamPyramidLevel<'_>],
    mut output: PyramidTarget<'_>,
    scratch: &mut Vec<f32>,
    band_scratch: &mut Vec<f32>,
    parallel: bool,
    mut check: impl FnMut() -> Result<()>,
) -> Result<(J2kRect, usize)> {
    validate_direct_band(initial_ll)?;
    let Some((last, prior)) = levels.split_last() else {
        let count = band_area(initial_ll.rect)?;
        output
            .writable(count)?
            .copy_from_slice(&initial_ll.coefficients[..count]);
        output.finish(count);
        return Ok((initial_ll.rect, count));
    };
    let pair = match prior.split_last() {
        Some((inner, preceding)) if parallel => {
            let low_rect = preceding.last().map_or(initial_ll.rect, |level| level.rect);
            inner.has_packed_inputs(low_rect)
                && last.has_packed_inputs(inner.rect)
                && gray_pyramid_pair_scratch_elements(inner.rect, last.rect, parallel)?.is_some()
        }
        _ => false,
    };
    let writes = levels.len() - usize::from(pair);
    let scratch = PyramidTarget::Vector(scratch);
    let (mut dest, mut previous) = if writes.is_multiple_of(2) {
        (scratch, output)
    } else {
        (output, scratch)
    };
    let mut rect = initial_ll.rect;
    let mut count = band_area(rect)?;
    let mut written = 0usize;
    for (index, level) in levels[..writes].iter().enumerate() {
        check()?;
        let ll = if index == 0 {
            initial_ll
        } else {
            J2kIdwtBand {
                rect,
                coefficients: previous.samples(count),
            }
        };
        #[cfg(feature = "parallel")]
        if pair && index + 1 == writes {
            count = band_area(last.rect)?;
            apply_pyramid_pair(ll, [*level, *last], dest.writable(count)?, band_scratch)?;
            dest.finish(count);
            return Ok((last.rect, written.saturating_add(count)));
        }
        rect = level.rect;
        count = band_area(rect)?;
        apply_pyramid_level(*level, ll, dest.writable(count)?, band_scratch, parallel)?;
        written = written.saturating_add(count);
        (dest, previous) = (previous, dest);
    }
    previous.finish(count);
    Ok((rect, written))
}

impl<'a> CodestreamPyramidLevel<'a> {
    #[cfg(feature = "parallel")]
    fn packed_highs(self) -> Result<(IntRect, [&'a [f32]; 3])> {
        Ok((
            self.rect.try_into()?,
            self.high.map(|band| band.coefficients),
        ))
    }

    /// The paired kernel reads packed bands directly. A windowed band uses
    /// the single-level kernel, which maps samples through its own rectangle.
    fn has_packed_inputs(&self, ll: J2kRect) -> bool {
        let Ok(rect) = IntRect::try_from(self.rect) else {
            return false;
        };
        let [low, hl, lh, hh] = packed_band_rects(rect);
        ll == low.into()
            && self
                .high
                .iter()
                .zip([hl, lh, hh])
                .all(|(band, rect)| band.rect == rect.into() && validate_direct_band(*band).is_ok())
    }
}

fn band_area(rect: J2kRect) -> Result<usize> {
    checked_decode_usize_product2(rect.width() as usize, rect.height() as usize)
}

#[cfg(feature = "parallel")]
fn apply_pyramid_pair(
    ll: J2kIdwtBand<'_>,
    levels: [CodestreamPyramidLevel<'_>; 2],
    target: &mut [f32],
    band_scratch: &mut Vec<f32>,
) -> Result<()> {
    super::banded::filter_2d_banded_pair_from_bands(
        ll.coefficients,
        [levels[0].packed_highs()?, levels[1].packed_highs()?],
        target,
        band_scratch,
        WaveletTransform::Reversible53,
        crate::j2c::mct::SampleShift::Copy,
    )
}

fn apply_pyramid_level(
    level: CodestreamPyramidLevel<'_>,
    ll: J2kIdwtBand<'_>,
    target: &mut [f32],
    band_scratch: &mut Vec<f32>,
    parallel: bool,
) -> Result<()> {
    let job = J2kSingleDecompositionIdwtJob {
        rect: level.rect,
        transform: J2kWaveletTransform::Reversible53,
        ll,
        hl: level.high[0],
        lh: level.high[1],
        hh: level.high[2],
    };
    let rect = validated_job_rect(&job)?;
    apply_single_decomposition_idwt_job_with_scratch(
        job,
        rect,
        target,
        band_scratch,
        true,
        parallel,
    )
}

fn apply_single_decomposition_idwt_job_with_normalization(
    job: J2kSingleDecompositionIdwtJob<'_>,
    target: &mut Vec<f32>,
    openjpeg_codestream: bool,
    parallel: bool,
) -> Result<()> {
    let rect = validated_job_rect(&job)?;
    let mut band_scratch = Vec::new();
    let count = band_area(job.rect)?;
    super::try_grow_level_buffer(target, count)?;
    apply_single_decomposition_idwt_job_with_scratch(
        job,
        rect,
        &mut target[..count],
        &mut band_scratch,
        openjpeg_codestream,
        parallel,
    )?;
    target.truncate(count);
    Ok(())
}

fn validated_job_rect(job: &J2kSingleDecompositionIdwtJob<'_>) -> Result<IntRect> {
    let rect = IntRect::try_from(job.rect)?;
    for band in [job.ll, job.hl, job.lh, job.hh] {
        validate_direct_band(band)?;
    }
    Ok(rect)
}

fn apply_single_decomposition_idwt_job_with_scratch(
    job: J2kSingleDecompositionIdwtJob<'_>,
    rect: IntRect,
    target: &mut [f32],
    band_scratch: &mut Vec<f32>,
    openjpeg_codestream: bool,
    parallel: bool,
) -> Result<()> {
    let transform = WaveletTransform::from(job.transform);
    if use_banded(rect.width() as usize, rect.height() as usize) {
        let bands = [job.ll, job.hl, job.lh, job.hh];
        let packed = packed_band_rects(rect);
        if bands
            .iter()
            .zip(packed)
            .all(|(band, packed)| band.rect == packed.into())
        {
            // Every band is exactly the packed sub-band of this level, so
            // the windowed interleave below reads the same samples the
            // banded reconstruction does.
            let high_pass = if openjpeg_codestream {
                super::OPENJPEG_NORMALIZED_HIGH_PASS_F32
            } else {
                j2k_codec_math::dwt::DWT97_INV_KAPPA_F32
            };
            return filter_2d_banded_from_bands(
                rect,
                bands.map(|band| band.coefficients),
                target,
                band_scratch,
                transform,
                high_pass,
                parallel,
            );
        }
    }
    interleave_samples_roi(
        direct_coefficient_source(job.ll)?,
        direct_coefficient_source(job.hl)?,
        direct_coefficient_source(job.lh)?,
        direct_coefficient_source(job.hh)?,
        target,
        rect,
    );
    if rect.width() > 0 && rect.height() > 0 {
        if openjpeg_codestream && transform == WaveletTransform::Irreversible97 {
            filter_horizontal_codestream(target, rect, transform);
            filter_vertical_codestream(target, rect, transform);
        } else {
            filter_horizontal(target, rect, transform);
            filter_vertical(target, rect, transform);
        }
    }
    Ok(())
}

fn validate_direct_band(band: J2kIdwtBand<'_>) -> Result<()> {
    let rect = IntRect::try_from(band.rect)?;
    let required_len = rect
        .width()
        .checked_mul(rect.height())
        .and_then(|len| usize::try_from(len).ok())
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    if band.coefficients.len() < required_len {
        bail!(DecodingError::CodeBlockDecodeFailure);
    }
    Ok(())
}

fn direct_coefficient_source(band: J2kIdwtBand<'_>) -> Result<CoefficientSource<'_>> {
    let rect = IntRect::try_from(band.rect)?;
    Ok(CoefficientSource::new(
        band.coefficients,
        rect,
        rect.width(),
    ))
}

fn single_decomposition_job<'a>(
    input: IDWTInput<'a>,
    decomposition: &'a Decomposition,
    storage: &'a DecompositionStorage<'a>,
    transform: WaveletTransform,
) -> J2kSingleDecompositionIdwtJob<'a> {
    let hl = &storage.sub_bands[decomposition.sub_bands[0]];
    let lh = &storage.sub_bands[decomposition.sub_bands[1]];
    let hh = &storage.sub_bands[decomposition.sub_bands[2]];
    J2kSingleDecompositionIdwtJob {
        rect: J2kRect::from(decomposition.rect),
        transform: J2kWaveletTransform::from(transform),
        ll: J2kIdwtBand {
            rect: J2kRect::from(input.rect),
            coefficients: input.coefficients,
        },
        hl: J2kIdwtBand {
            rect: J2kRect::from(hl.rect),
            coefficients: &storage.coefficients[hl.coefficients.clone()],
        },
        lh: J2kIdwtBand {
            rect: J2kRect::from(lh.rect),
            coefficients: &storage.coefficients[lh.coefficients.clone()],
        },
        hh: J2kIdwtBand {
            rect: J2kRect::from(hh.rect),
            coefficients: &storage.coefficients[hh.coefficients.clone()],
        },
    }
}

/// The `2D_SR` procedure illustrated in Figure F.6.
pub(super) fn filter_2d(
    // The LL sub band of the given decomposition level.
    input: IDWTInput<'_>,
    coefficients: &mut Vec<f32>,
    decomposition: &Decomposition,
    transform: WaveletTransform,
    storage: &DecompositionStorage<'_>,
) -> Result<IDWTTempOutput> {
    // First interleave all sub-bands into a single buffer.
    interleave_samples(input, decomposition, coefficients, storage)?;

    if decomposition.rect.width() > 0 && decomposition.rect.height() > 0 {
        // The buffer may hold more samples than this level; filter only its own.
        let level_len = checked_decode_usize_product2(
            decomposition.rect.width() as usize,
            decomposition.rect.height() as usize,
        )?;
        let coefficients = &mut coefficients[..level_len];
        filter_horizontal_codestream(coefficients, decomposition.rect, transform);
        filter_vertical_codestream(coefficients, decomposition.rect, transform);
    }

    Ok(IDWTTempOutput {
        rect: decomposition.rect,
    })
}
