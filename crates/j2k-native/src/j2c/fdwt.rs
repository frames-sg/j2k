//! The forward wavelet transform of the encoder, the reverse of `idwt`: 5/3 for
//! lossless and 9/7 for lossy images.
//!
//! A level splits its samples into the sub-bands LL, HL, LH and HH, and the next
//! level splits LL again.

#[cfg(test)]
use alloc::vec;
use alloc::vec::Vec;
use core::mem::size_of;

use crate::measures::Dimensions;
use crate::{EncodeError, EncodeResult};
use j2k_codec_math::dwt;

mod lifting;
mod packed;
pub(crate) use lifting::{packed_dwt_scratch_len, packed_rgb8_dwt_scratch_len};
pub(crate) use packed::{
    try_forward_dwt_packed_f32, try_forward_dwt_packed_f32_from_gray,
    try_forward_dwt_packed_f32_from_rgb8, try_forward_dwt_packed_i64, BufferRectangle,
    PackedDwtGeometry, PackedSubbandView,
};

/// Lifting steps of the 9/7 wavelet (T.800 Table F.4).
const ALPHA: f32 = dwt::DWT97_ALPHA_F32;
const BETA: f32 = dwt::DWT97_BETA_F32;
const GAMMA: f32 = dwt::DWT97_GAMMA_F32;
const DELTA: f32 = dwt::DWT97_DELTA_F32;
const KAPPA: f32 = dwt::DWT97_KAPPA_F32;
const INV_KAPPA: f32 = dwt::DWT97_INV_KAPPA_F32;

fn try_extract_rect<T: Copy>(
    buffer: &[T],
    rect: BufferRectangle,
    what: &'static str,
) -> EncodeResult<Vec<T>> {
    let view = PackedSubbandView::try_new(buffer, rect)?;
    let width =
        usize::try_from(view.width()).map_err(|_| EncodeError::ArithmeticOverflow { what })?;
    let height =
        usize::try_from(view.height()).map_err(|_| EncodeError::ArithmeticOverflow { what })?;
    let capacity = width
        .checked_mul(height)
        .ok_or(EncodeError::ArithmeticOverflow { what })?;
    let requested_bytes = capacity
        .checked_mul(size_of::<T>())
        .ok_or(EncodeError::ArithmeticOverflow { what })?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| EncodeError::HostAllocationFailed {
            what,
            bytes: requested_bytes,
        })?;
    for row in 0..view.height() {
        let source = view.row(row).ok_or(EncodeError::InternalInvariant {
            what: "validated forward DWT subband row is missing",
        })?;
        values.extend_from_slice(source);
    }
    if values.len() != capacity {
        return Err(EncodeError::InternalInvariant {
            what: "forward DWT extracted subband length mismatch",
        });
    }
    Ok(values)
}

/// The sub-bands of a forward transformation in separate buffers.
#[derive(Debug)]
pub(crate) struct SeparateSubBands {
    /// What the last level left as its LL sub-band.
    pub(crate) ll: Vec<f32>,
    pub(crate) ll_size: Dimensions,
    /// The other three sub-bands of each level.
    pub(crate) levels: Vec<SeparateLevel>,
}

/// One decomposition level of [`SeparateSubBands`].
#[derive(Debug)]
pub(crate) struct SeparateLevel {
    pub(crate) hl: Vec<f32>,
    pub(crate) lh: Vec<f32>,
    pub(crate) hh: Vec<f32>,
    /// Columns and rows of the low-pass part.
    pub(crate) low: Dimensions,
    /// Columns and rows of the high-pass part.
    pub(crate) high: Dimensions,
}

/// Transform a component of `width` x `height` samples, stored row by row, with
/// `num_levels` levels of the 5/3 wavelet if `reversible`, and else of the 9/7
/// wavelet.
pub(crate) fn try_forward_dwt(
    samples: &[f32],
    width: u32,
    height: u32,
    num_levels: u8,
    reversible: bool,
) -> EncodeResult<SeparateSubBands> {
    packed::validate_packed_dwt_plane(samples.len(), width, height)?;

    // Legacy decomposed output uses the same packed transform core as the
    // allocation-aware encode path, then extracts bands for compatibility.
    let sample_bytes =
        samples
            .len()
            .checked_mul(size_of::<f32>())
            .ok_or(EncodeError::ArithmeticOverflow {
                what: "forward DWT sample bytes",
            })?;
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(samples.len())
        .map_err(|_| EncodeError::HostAllocationFailed {
            what: "forward DWT packed coefficients",
            bytes: sample_bytes,
        })?;
    buffer.extend_from_slice(samples);
    let scratch_count = packed_dwt_scratch_len(width, height)?;
    let scratch_bytes =
        scratch_count
            .checked_mul(size_of::<f32>())
            .ok_or(EncodeError::ArithmeticOverflow {
                what: "forward DWT line scratch bytes",
            })?;
    let mut line_buf = Vec::new();
    line_buf
        .try_reserve_exact(scratch_count)
        .map_err(|_| EncodeError::HostAllocationFailed {
            what: "forward DWT line scratch",
            bytes: scratch_bytes,
        })?;
    line_buf.resize(scratch_count, 0.0_f32);
    let shape = try_forward_dwt_packed_f32(
        &mut buffer,
        width,
        height,
        num_levels,
        reversible,
        &mut line_buf,
        None,
        (0, 0),
    )?;
    let geometry = PackedDwtGeometry::try_new(width, height, buffer.len(), shape)?;
    drop(line_buf);

    let level_count = usize::from(geometry.num_levels());
    let level_bytes = level_count.checked_mul(size_of::<SeparateLevel>()).ok_or(
        EncodeError::ArithmeticOverflow {
            what: "forward DWT level owner bytes",
        },
    )?;
    let mut levels = Vec::new();
    levels
        .try_reserve_exact(level_count)
        .map_err(|_| EncodeError::HostAllocationFailed {
            what: "forward DWT level owners",
            bytes: level_bytes,
        })?;
    for resolution_index in 0..geometry.num_levels() {
        let rects = geometry.level(resolution_index)?;
        levels.push(SeparateLevel {
            hl: try_extract_rect(&buffer, rects.hl, "forward DWT HL coefficients")?,
            lh: try_extract_rect(&buffer, rects.lh, "forward DWT LH coefficients")?,
            hh: try_extract_rect(&buffer, rects.hh, "forward DWT HH coefficients")?,
            low: Dimensions {
                width: rects.low.width,
                height: rects.low.height,
            },
            high: Dimensions {
                width: rects.high.width,
                height: rects.high.height,
            },
        });
    }

    let ll = geometry.ll()?;

    Ok(SeparateSubBands {
        ll: try_extract_rect(&buffer, ll, "forward DWT LL coefficients")?,
        ll_size: Dimensions {
            width: shape.ll_size.width,
            height: shape.ll_size.height,
        },
        levels,
    })
}

#[cfg(test)]
pub(crate) fn forward_dwt(
    samples: &[f32],
    width: u32,
    height: u32,
    level_count: u8,
    reversible: bool,
) -> SeparateSubBands {
    try_forward_dwt(samples, width, height, level_count, reversible)
        .expect("test forward DWT geometry and allocation")
}

/// The forward filters of T.800 F.4.8 one sample at a time, as the reference
/// for the packed transform. `odd_origin` says that the first sample is at an
/// odd coordinate, which makes it high-pass.
#[cfg(test)]
mod reference {
    use super::{ALPHA, BETA, DELTA, GAMMA, INV_KAPPA, KAPPA};
    use crate::math::{floor_f32, mul_add};

    /// Change every second sample, starting with `first`, by what its two
    /// neighbors give; the line is mirrored at its ends (F.4.7).
    fn lift(line: &mut [f32], first: usize, change: impl Fn(f32, f32) -> f32) {
        let last = line.len() - 1;
        for at in (first..=last).step_by(2) {
            let before = if at == 0 { 1 } else { at - 1 };
            let after = if at == last { last - 1 } else { at + 1 };
            line[at] = change(line[at], line[before] + line[after]);
        }
    }

    pub(super) fn forward_53(line: &mut [f32], odd_origin: bool) {
        if line.len() < 2 {
            line.iter_mut()
                .filter(|_| odd_origin)
                .for_each(|x| *x *= 2.0);
            return;
        }
        let high = usize::from(!odd_origin);
        lift(line, high, |x, sum| x - floor_f32(sum * 0.5));
        lift(line, 1 - high, |x, sum| x + floor_f32(sum * 0.25 + 0.5));
    }

    pub(super) fn forward_97(line: &mut [f32], odd_origin: bool) {
        if line.len() < 2 {
            line.iter_mut()
                .filter(|_| odd_origin)
                .for_each(|x| *x *= 2.0);
            return;
        }
        let high = usize::from(!odd_origin);
        for (first, factor) in [
            (high, ALPHA),
            (1 - high, BETA),
            (high, GAMMA),
            (1 - high, DELTA),
        ] {
            lift(line, first, |x, sum| mul_add(factor, sum, x));
        }
        for (at, x) in line.iter_mut().enumerate() {
            *x *= if at % 2 == high { KAPPA } else { INV_KAPPA };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::reference::{forward_53, forward_97};
    use super::*;
    use crate::j2c::transform::{forward_line_53, inverse_line_53, inverse_line_97, Parity};
    use crate::math::{dispatch, Level};

    fn assert_close(samples: &[f32], expected: &[f32], tolerance: f32, what: &str) {
        assert_eq!(samples.len(), expected.len(), "{what}");
        for (index, (sample, expected)) in samples.iter().zip(expected).enumerate() {
            let difference = (sample - expected).abs();
            assert!(
                difference < tolerance,
                "{what}: {sample} at {index}, not {expected}"
            );
        }
    }

    #[test]
    fn inverse_line_53_undoes_the_forward_line() {
        let samples = [10.0, 20.0, 30.0, 40.0, -7.0, 255.0, 0.0];
        for len in 2..=samples.len() {
            let mut line = samples[..len].to_vec();
            forward_53(&mut line, false);
            assert_ne!(line, samples[..len]);
            dispatch!(Level::new(), simd => inverse_line_53(simd, Parity::Even, &mut line));
            assert_eq!(line, samples[..len]);
        }
    }

    #[test]
    fn forward_53_i64_round_trips_38_bit_values() {
        let original = vec![
            (1_i64 << 37) - 1,
            -(1_i64 << 37),
            (1_i64 << 36) + 17,
            -((1_i64 << 36) - 9),
            123_456_789,
            -987_654_321,
            0,
        ];
        let mut data = original.clone();

        dispatch!(Level::new(), simd => {
            forward_line_53(simd, Parity::Even, &mut data);
            inverse_line_53(simd, Parity::Even, &mut data);
        });

        assert_eq!(data, original);
    }

    #[test]
    #[expect(
        clippy::cast_precision_loss,
        reason = "this parity test deliberately converts coefficients restricted to the exact f32 integer range"
    )]
    #[expect(
        clippy::similar_names,
        reason = "i64 and f32 suffixes distinguish the two transform paths under comparison"
    )]
    fn forward_dwt_i64_matches_f32_path_for_exact_range() {
        let mut coefficients_i64 = (0..25)
            .map(|idx| i64::from(((idx * 37 + idx / 3) & 0xffff) - 32_768))
            .collect::<Vec<_>>();
        let mut coefficients_f32 = coefficients_i64
            .iter()
            .map(|sample| *sample as f32)
            .collect::<Vec<_>>();
        let mut scratch_i64 = vec![0_i64; 5];
        let mut scratch_f32 = vec![0.0_f32; 5];

        let shape_i64 =
            try_forward_dwt_packed_i64(&mut coefficients_i64, 5, 5, 2, &mut scratch_i64, (0, 0))
                .expect("valid exact packed transform");
        let shape_f32 = try_forward_dwt_packed_f32(
            &mut coefficients_f32,
            5,
            5,
            2,
            true,
            &mut scratch_f32,
            None,
            (0, 0),
        )
        .expect("valid reversible packed transform");

        assert_eq!(shape_i64, shape_f32);
        assert_eq!(
            coefficients_i64
                .iter()
                .map(|sample| *sample as f32)
                .collect::<Vec<_>>(),
            coefficients_f32
        );
    }

    #[test]
    fn forward_53_kernel_matches_reference_for_common_tile_widths() {
        for len in [2usize, 4, 8, 64, 512] {
            let mut expected = (0..len)
                .map(|idx| {
                    f32::from(
                        u8::try_from((idx * 37 + idx / 3) & 0xff)
                            .expect("masked test sample fits u8"),
                    ) - 128.0
                })
                .collect::<Vec<_>>();
            let mut actual = expected.clone();

            forward_53(&mut expected, false);
            dispatch!(Level::new(), simd => {
                forward_line_53(simd, Parity::Even, &mut actual);
            });

            assert_eq!(actual, expected, "len={len}");
        }
    }

    #[test]
    fn test_forward_97_round_trip() {
        for len in [2usize, 3, 8, 9, 64, 65] {
            let original: Vec<f32> = (0..len)
                .map(|idx| {
                    f32::from(
                        u8::try_from((idx * 37 + idx / 3) & 0xff)
                            .expect("masked test sample fits u8"),
                    ) - 128.0
                })
                .collect();
            let mut data = original.clone();

            forward_97(&mut data, false);
            dispatch!(Level::new(), simd => {
                inverse_line_97(simd, Parity::Even, &mut data, INV_KAPPA);
            });

            assert_close(
                &data,
                &original,
                0.01,
                &format!("length {}", original.len()),
            );
        }
    }

    #[test]
    fn forward_lift_97_places_constant_signal_in_low_pass() {
        for len in [2usize, 3, 8, 9, 64, 65] {
            let mut data = vec![50.0; len];

            forward_97(&mut data, false);

            for &low in data.iter().step_by(2) {
                assert!((low - 50.0).abs() < 0.001, "len={len} data={data:?}");
            }
            for &high in data.iter().skip(1).step_by(2) {
                assert!(high.abs() < 0.001, "len={len} data={data:?}");
            }
        }
    }

    #[test]
    fn forward_lift_97_uses_target_independent_fused_rounding() {
        let mut data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

        forward_97(&mut data, false);

        assert_eq!(
            data.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
            vec![
                0x3faa_b4bc,
                0x3e7f_ffff,
                0x4044_b068,
                0x3350_dd84,
                0x409e_49c0,
                0xbe3a_ec76,
                0x40e2_0777,
                0x3f5d_7665,
            ]
        );
    }

    #[test]
    fn each_level_halves_the_low_pass_and_rounds_up() {
        for (width, height, levels, reversible) in [
            (4, 4, 1, true),
            (8, 8, 3, false),
            (5, 3, 1, true),
            (13, 6, 3, true),
            (1, 9, 2, false),
        ] {
            let samples: Vec<f32> = (0..width * height)
                .map(|x| f32::from(u8::try_from(x).expect("few samples")))
                .collect();
            let result = forward_dwt(&samples, width, height, levels, reversible);
            assert_eq!(result.levels.len(), usize::from(levels));
            let (mut low, mut len) = ((width, height), samples.len());
            // The finest level is the last one.
            for level in result.levels.iter().rev() {
                let high = (low.0 / 2, low.1 / 2);
                low = (low.0.div_ceil(2), low.1.div_ceil(2));
                assert_eq!((level.low.width, level.low.height), low);
                assert_eq!((level.high.width, level.high.height), high);
                len -= level.hl.len() + level.lh.len() + level.hh.len();
            }
            assert_eq!((result.ll_size.width, result.ll_size.height), low);
            assert_eq!(result.ll.len(), len, "the sub-bands have all samples");
        }
    }
}
