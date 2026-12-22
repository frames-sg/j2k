// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;

use super::cleanup::{decode_cleanup_symbols_first_row, decode_cleanup_symbols_row};
use super::readers::{unstuff_magsgn, FlatBitReader, MelDecoder, ReverseBitReader};
#[cfg(feature = "simd")]
use super::readers::{unstuff_vlc, FlatVlcReader};
use super::stats::HtDecodeObserver;
#[cfg(feature = "simd")]
use crate::math::{dispatch, Level};

#[cfg(feature = "simd")]
mod simd;

/// Whether the SIMD rows handle a block with this many missing MSBs.
#[cfg(feature = "simd")]
fn uses_simd_rows(missing_msbs: u32) -> bool {
    missing_msbs + 2 <= simd::MAX_SIMD_MMSBP2
}

#[cfg(feature = "simd")]
pub(super) fn supports_cleanup_to_f32(missing_msbs: u32, width: u32) -> bool {
    width != 0 && width.is_multiple_of(4) && uses_simd_rows(missing_msbs)
}

/// Whether the direct rows decode a block with this many missing MSBs in
/// 16-bit lanes: two quads at a time with NEON's 16-bit variable shifts, and
/// on x86, which would emulate those one lane at a time, four quads at a
/// time with multiplies in the sample pass of [`TWO_PASS_NARROW_ROWS`].
#[cfg(feature = "simd")]
fn uses_narrow_rows(missing_msbs: u32) -> bool {
    cfg!(any(
        target_arch = "aarch64",
        target_arch = "x86",
        target_arch = "x86_64"
    )) && missing_msbs <= simd::MAX_NARROW_MISSING_MSBS
}

/// Whether the direct rows decode a block in 16-bit lanes in two passes,
/// its symbols and then its samples
/// ([`simd::decode_cleanup_and_magnitude_sign_two_pass`]): on x86-64, whose
/// 16 registers cannot hold the VLC, MEL and `MagSgn` readers of the pair
/// loop at once. A block in 32-bit lanes keeps the pair loop there: its
/// sample pass would decode only two quads at a time, and on Zen 3 two
/// passes made such blocks, typical of 16-bit MR images, slower.
#[cfg(feature = "simd")]
const TWO_PASS_NARROW_ROWS: bool = cfg!(any(target_arch = "x86", target_arch = "x86_64"));

/// The direct rows for this target on the given arguments, in 16-bit lanes
/// when `$narrow`: those in two passes on x86 ([`TWO_PASS_NARROW_ROWS`]).
#[cfg(feature = "simd")]
macro_rules! direct_rows {
    ($narrow:expr, $($arg:expr),+ $(,)?) => {
        match ($narrow, TWO_PASS_NARROW_ROWS) {
            (true, true) => dispatch!(Level::new(), simd =>
                simd::decode_cleanup_and_magnitude_sign_two_pass::<_, _, true>(simd, $($arg),+)),
            (true, false) => dispatch!(Level::new(), simd =>
                simd::decode_cleanup_and_magnitude_sign_direct_rows::<_, _, true>(
                    simd, $($arg),+
                )),
            (false, _) => dispatch!(Level::new(), simd =>
                simd::decode_cleanup_and_magnitude_sign_direct_rows::<_, _, false>(
                    simd, $($arg),+
                )),
        }
    };
}

/// Words of `v_n` scratch a `width`-wide block's cleanup pass needs: one per
/// column pair and two more for the stored-row walkers, and the pair state
/// of the direct rows.
pub(super) fn v_n_scratch_words(width: u32) -> usize {
    let v_n_width = width.div_ceil(2) as usize + 2;
    #[cfg(feature = "simd")]
    let v_n_width = v_n_width.max(simd::direct_state_words(width));
    v_n_width
}

/// Validate cleanup scratch and clear the preceding quad row's magnitudes.
fn prepare_cleanup_scratch(
    width: u32,
    height: u32,
    sstr: usize,
    scratch: &[u16],
    v_n_scratch: &mut [u32],
) -> Option<()> {
    let quad_rows = height.div_ceil(2) as usize;
    if scratch.len() < sstr * (quad_rows + 1) {
        return None;
    }
    let v_n_width = width.div_ceil(2) as usize + 2;
    if v_n_scratch.len() < v_n_width {
        return None;
    }
    v_n_scratch[..v_n_width].fill(0);
    Some(())
}

fn sample_mask(bit: u32) -> u32 {
    1 << (4 + bit)
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::inline_always,
    reason = "31-bit decoded magnitudes; inlined so the `&mut` MagSgn reader stays in registers"
)]
#[inline(always)]
fn decode_mag_sgn_sample_with_vn(
    magsgn: &mut FlatBitReader<'_>,
    inf: u32,
    bit: u32,
    uq: u32,
    p: u32,
) -> (u32, u32) {
    // Branch-free: an insignificant sample consumes no bits and yields zero,
    // exactly as an early return would, without a data-dependent branch.
    let significant = 0_u32.wrapping_sub((inf & sample_mask(bit)) >> (4 + bit));
    let ms_val = magsgn.fetch();
    let m_n = (uq - ((inf >> (12 + bit)) & 1)) & significant;
    magsgn.advance(m_n);

    // `m_n` is at most 32 here; shifting in 64 bits covers 0 and 32 without
    // a case split, and the implicit one above bit 31 drops out as before.
    let mask = ((1_u64 << m_n) - 1) as u32;
    let e1 = (u64::from((inf >> (8 + bit)) & 1) << m_n) as u32;
    let v_n = ((ms_val & mask) | e1 | 1) & significant;
    let magnitude = if p == 0 {
        ((u64::from(v_n) + 1) >> 1) as u32
    } else {
        (v_n + 2) << (p - 1)
    };
    (((ms_val << 31) | magnitude) & significant, v_n)
}

/// The `MagSgn` pass alone, from already decoded cleanup symbols: the
/// reference the fused cleanup/`MagSgn` rows are tested against.
#[cfg(test)]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "the phase entry point keeps independent bitstream, geometry, and scratch inputs explicit"
)]
pub(super) fn decode_magnitude_sign_phase(
    coded_data: &[u8],
    lcup: usize,
    scup: usize,
    scratch: &[u16],
    decoded_data: &mut [u32],
    missing_msbs: u32,
    width: u32,
    height: u32,
    stride: u32,
    sstr: usize,
    v_n_scratch: &mut [u32],
    magsgn_buffer: &mut Vec<u8>,
) -> Option<()> {
    let v_n_width = width.div_ceil(2) as usize + 2;
    if v_n_scratch.len() < v_n_width {
        return None;
    }
    v_n_scratch[..v_n_width].fill(0);
    let consumable = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(4)?;
    let flat = unstuff_magsgn(&coded_data[..lcup - scup], magsgn_buffer, consumable)?;
    let mut magsgn = FlatBitReader::new(flat)?;
    #[cfg(feature = "simd")]
    if uses_simd_rows(missing_msbs) {
        return dispatch!(Level::new(), simd => simd::decode_magnitude_sign_rows(
            simd,
            &mut magsgn,
            scratch,
            decoded_data,
            v_n_scratch,
            missing_msbs,
            width,
            height,
            stride,
            sstr,
        ));
    }
    decode_magnitude_sign_first_row_from_cleanup(
        &mut magsgn,
        scratch,
        decoded_data,
        v_n_scratch,
        missing_msbs,
        width,
        height,
        stride,
    )?;

    for y in (2..height).step_by(2) {
        decode_magnitude_sign_row_from_cleanup(
            &mut magsgn,
            scratch,
            decoded_data,
            v_n_scratch,
            missing_msbs,
            width,
            height,
            y,
            stride,
            sstr,
        )?;
    }

    Some(())
}

#[expect(
    clippy::inline_always,
    clippy::too_many_arguments,
    reason = "this stable per-quad hot helper keeps scan cursors explicit and must inline into both row walkers"
)]
#[inline(always)]
fn decode_magnitude_sign_pair_from_cleanup(
    magsgn: &mut FlatBitReader<'_>,
    decoded_data: &mut [u32],
    v_n_scratch: &mut [u32],
    inf: u32,
    uq: u32,
    mmsbp2: u32,
    p: u32,
    width: u32,
    stride: usize,
    second_row_present: bool,
    x: &mut u32,
    dp: &mut usize,
    vp: &mut usize,
    prev_v_n: &mut u32,
) -> Option<()> {
    if uq > mmsbp2 {
        return None;
    }

    if inf & 0xF0 == 0 {
        // No significant sample: no MagSgn bits, zero output and zero `v_n`,
        // exactly what the per-sample path produces for this quad.
        decoded_data[*dp] = 0;
        if second_row_present {
            decoded_data[*dp + stride] = 0;
        }
        v_n_scratch[*vp] = *prev_v_n;
        *prev_v_n = 0;
        *dp += 1;
        *x += 1;
        if *x < width {
            decoded_data[*dp] = 0;
            if second_row_present {
                decoded_data[*dp + stride] = 0;
            }
            *dp += 1;
            *x += 1;
        }
        *vp += 1;
        return Some(());
    }

    let (val0, _) = decode_mag_sgn_sample_with_vn(magsgn, inf, 0, uq, p);
    decoded_data[*dp] = val0;

    let (val1, v_n1) = decode_mag_sgn_sample_with_vn(magsgn, inf, 1, uq, p);
    if second_row_present {
        decoded_data[*dp + stride] = val1;
    }
    v_n_scratch[*vp] = *prev_v_n | v_n1;
    *prev_v_n = 0;
    *dp += 1;
    *x += 1;

    if *x >= width {
        *vp += 1;
        return Some(());
    }

    let (val2, _) = decode_mag_sgn_sample_with_vn(magsgn, inf, 2, uq, p);
    decoded_data[*dp] = val2;

    let (val3, v_n3) = decode_mag_sgn_sample_with_vn(magsgn, inf, 3, uq, p);
    if second_row_present {
        decoded_data[*dp + stride] = val3;
    }
    *prev_v_n = v_n3;
    *dp += 1;
    *x += 1;
    *vp += 1;

    Some(())
}

#[expect(
    clippy::inline_always,
    clippy::too_many_arguments,
    reason = "this stable first-row hot path mirrors the cleanup scan state without packaging transient cursors"
)]
#[inline(always)]
pub(super) fn decode_magnitude_sign_first_row_from_cleanup(
    magsgn: &mut FlatBitReader<'_>,
    cleanup: &[u16],
    decoded_data: &mut [u32],
    v_n_scratch: &mut [u32],
    missing_msbs: u32,
    width: u32,
    height: u32,
    stride: u32,
) -> Option<()> {
    decode_magnitude_sign_row_inner::<true>(
        magsgn,
        cleanup,
        decoded_data,
        v_n_scratch,
        missing_msbs,
        width,
        height,
        0,
        stride,
        0,
    )
}

#[expect(
    clippy::inline_always,
    clippy::too_many_arguments,
    reason = "this stable row hot path mirrors the cleanup scan state without packaging transient cursors"
)]
#[inline(always)]
fn decode_magnitude_sign_row_inner<const FIRST: bool>(
    magsgn: &mut FlatBitReader<'_>,
    cleanup: &[u16],
    decoded_data: &mut [u32],
    v_n_scratch: &mut [u32],
    missing_msbs: u32,
    width: u32,
    height: u32,
    y: u32,
    stride: u32,
    sstr: usize,
) -> Option<()> {
    let p = 30 - missing_msbs;
    let mmsbp2 = missing_msbs + 2;
    let row_base = if FIRST { 0 } else { (y >> 1) as usize * sstr };
    let stride = stride as usize;
    let second_row_present = y + 1 < height;
    let mut prev_v_n = 0u32;
    let mut x = 0u32;
    let mut sp = row_base;
    let mut vp = 0usize;
    let mut dp = y as usize * stride;

    while x < width {
        let inf = u32::from(cleanup[sp]);
        let mut uq = u32::from(cleanup[sp + 1]);
        if !FIRST {
            let mut gamma = inf & 0xF0;
            gamma &= gamma.wrapping_sub(0x10);
            let mut emax = v_n_scratch[vp] | v_n_scratch[vp + 1];
            emax = (emax | 2).ilog2();
            uq += if gamma != 0 { emax } else { 1 };
        }
        decode_magnitude_sign_pair_from_cleanup(
            magsgn,
            decoded_data,
            v_n_scratch,
            inf,
            uq,
            mmsbp2,
            p,
            width,
            stride,
            second_row_present,
            &mut x,
            &mut dp,
            &mut vp,
            &mut prev_v_n,
        )?;
        sp += 2;
    }
    v_n_scratch[vp] = prev_v_n;

    Some(())
}

#[expect(
    clippy::inline_always,
    clippy::too_many_arguments,
    reason = "this stable row hot path mirrors the cleanup scan state without packaging transient cursors"
)]
#[inline(always)]
pub(super) fn decode_magnitude_sign_row_from_cleanup(
    magsgn: &mut FlatBitReader<'_>,
    cleanup: &[u16],
    decoded_data: &mut [u32],
    v_n_scratch: &mut [u32],
    missing_msbs: u32,
    width: u32,
    height: u32,
    y: u32,
    stride: u32,
    sstr: usize,
) -> Option<()> {
    decode_magnitude_sign_row_inner::<false>(
        magsgn,
        cleanup,
        decoded_data,
        v_n_scratch,
        missing_msbs,
        width,
        height,
        y,
        stride,
        sstr,
    )
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "the fused cleanup/magnitude phase keeps bitstream, geometry, scratch, and observer state explicit"
)]
pub(super) fn decode_cleanup_and_magnitude_sign_phase(
    coded_data: &[u8],
    lcup: usize,
    scup: usize,
    decoded_data: &mut [u32],
    missing_msbs: u32,
    width: u32,
    height: u32,
    stride: u32,
    sstr: usize,
    scratch: &mut [u16],
    v_n_scratch: &mut [u32],
    magsgn_buffer: &mut Vec<u8>,
    vlc_buffer: &mut Vec<u8>,
    observer: &mut impl HtDecodeObserver,
) -> Option<()> {
    prepare_cleanup_scratch(width, height, sstr, scratch, v_n_scratch)?;

    let mut mel = MelDecoder::new(coded_data, lcup, scup);
    let consumable = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(4)?;
    let flat = unstuff_magsgn(&coded_data[..lcup - scup], magsgn_buffer, consumable)?;
    let mut magsgn = FlatBitReader::new(flat)?;
    let mut run = mel.get_run()?;

    #[cfg(feature = "simd")]
    if uses_simd_rows(missing_msbs) {
        // As the direct-output rows: the VLC bits unstuffed once per block.
        let flat_vlc = unstuff_vlc(coded_data, lcup, scup, vlc_buffer)?;
        let mut vlc = FlatVlcReader::new(flat_vlc)?;
        return dispatch!(Level::new(), simd => simd::decode_cleanup_and_magnitude_sign_rows(
            simd,
            &mut mel,
            &mut vlc,
            &mut run,
            &mut magsgn,
            scratch,
            decoded_data,
            v_n_scratch,
            missing_msbs,
            width,
            height,
            stride,
            sstr,
            observer,
        ));
    }

    #[cfg(not(feature = "simd"))]
    let _ = vlc_buffer;
    let mut vlc = ReverseBitReader::new_vlc(coded_data, lcup, scup);
    let phase_start = observer.phase_start();
    decode_cleanup_symbols_first_row(&mut mel, &mut vlc, &mut run, scratch, width)?;
    observer.add_cleanup_us(phase_start);

    let phase_start = observer.phase_start();
    decode_magnitude_sign_first_row_from_cleanup(
        &mut magsgn,
        scratch,
        decoded_data,
        v_n_scratch,
        missing_msbs,
        width,
        height,
        stride,
    )?;
    observer.add_mag_sgn_us(phase_start);

    for y in (2..height).step_by(2) {
        let phase_start = observer.phase_start();
        decode_cleanup_symbols_row(&mut mel, &mut vlc, &mut run, scratch, width, y, sstr)?;
        observer.add_cleanup_us(phase_start);

        let phase_start = observer.phase_start();
        decode_magnitude_sign_row_from_cleanup(
            &mut magsgn,
            scratch,
            decoded_data,
            v_n_scratch,
            missing_msbs,
            width,
            height,
            y,
            stride,
            sstr,
        )?;
        observer.add_mag_sgn_us(phase_start);
    }

    Some(())
}

#[cfg(feature = "simd")]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "the direct cleanup entry keeps bitstream, geometry, scratch, and output conversion explicit"
)]
pub(super) fn decode_cleanup_and_magnitude_sign_to_f32<const IRREVERSIBLE_MIDPOINT: bool>(
    coded_data: &[u8],
    lcup: usize,
    scup: usize,
    decoded_data: &mut [f32],
    missing_msbs: u32,
    coded_bitplanes: u8,
    dequantization_step: f32,
    width: u32,
    height: u32,
    stride: u32,
    sstr: usize,
    scratch: &mut [u16],
    v_n_scratch: &mut [u32],
    magsgn_buffer: &mut Vec<u8>,
    vlc_buffer: &mut Vec<u8>,
) -> Option<()> {
    let DirectCleanupBits { magsgn, vlc } = prepare_direct_cleanup_bits(
        coded_data,
        lcup,
        scup,
        missing_msbs,
        width,
        height,
        sstr,
        scratch,
        v_n_scratch,
        magsgn_buffer,
        vlc_buffer,
    )?;
    let output = simd::FinalOutput::<IRREVERSIBLE_MIDPOINT> {
        coefficient_shift: 31 - u32::from(coded_bitplanes),
        midpoint_scale: crate::math::pow2i(-(31_i32 - i32::from(coded_bitplanes))),
        dequantization_step,
    };

    direct_rows!(
        uses_narrow_rows(missing_msbs) && output.narrow_supported(),
        coded_data,
        lcup,
        scup,
        magsgn,
        vlc,
        scratch,
        decoded_data,
        v_n_scratch,
        missing_msbs,
        width,
        height,
        stride,
        sstr,
        output,
    )
}

/// [`decode_cleanup_and_magnitude_sign_to_f32`] for a block whose refinement
/// passes follow: the same direct rows, publishing the sign-magnitude words
/// those passes refine. Its prologue matches the `f32` entry's.
#[cfg(feature = "simd")]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "the direct cleanup entry keeps bitstream, geometry and scratch explicit"
)]
pub(super) fn decode_cleanup_and_magnitude_sign_direct(
    coded_data: &[u8],
    lcup: usize,
    scup: usize,
    decoded_data: &mut [u32],
    missing_msbs: u32,
    width: u32,
    height: u32,
    stride: u32,
    sstr: usize,
    scratch: &mut [u16],
    v_n_scratch: &mut [u32],
    magsgn_buffer: &mut Vec<u8>,
    vlc_buffer: &mut Vec<u8>,
) -> Option<()> {
    let DirectCleanupBits { magsgn, vlc } = prepare_direct_cleanup_bits(
        coded_data,
        lcup,
        scup,
        missing_msbs,
        width,
        height,
        sstr,
        scratch,
        v_n_scratch,
        magsgn_buffer,
        vlc_buffer,
    )?;

    direct_rows!(
        uses_narrow_rows(missing_msbs),
        coded_data,
        lcup,
        scup,
        magsgn,
        vlc,
        scratch,
        decoded_data,
        v_n_scratch,
        missing_msbs,
        width,
        height,
        stride,
        sstr,
        simd::SignMagnitude,
    )
}

#[cfg(feature = "simd")]
struct DirectCleanupBits<'m, 'v> {
    magsgn: &'m [u8],
    vlc: &'v [u8],
}

#[cfg(feature = "simd")]
#[expect(
    clippy::too_many_arguments,
    reason = "the shared direct-cleanup preflight keeps its two output buffers and scratch explicit"
)]
fn prepare_direct_cleanup_bits<'m, 'v>(
    coded_data: &[u8],
    lcup: usize,
    scup: usize,
    missing_msbs: u32,
    width: u32,
    height: u32,
    sstr: usize,
    scratch: &mut [u16],
    v_n_scratch: &mut [u32],
    magsgn_buffer: &'m mut Vec<u8>,
    vlc_buffer: &'v mut Vec<u8>,
) -> Option<DirectCleanupBits<'m, 'v>> {
    if !supports_cleanup_to_f32(missing_msbs, width) {
        return None;
    }
    prepare_cleanup_scratch(width, height, sstr, scratch, v_n_scratch)?;
    let consumable = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(4)?;
    Some(DirectCleanupBits {
        magsgn: unstuff_magsgn(&coded_data[..lcup - scup], magsgn_buffer, consumable)?,
        vlc: unstuff_vlc(coded_data, lcup, scup, vlc_buffer)?,
    })
}
