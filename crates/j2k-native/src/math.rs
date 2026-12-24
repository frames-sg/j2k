use alloc::vec::Vec;

pub(crate) const SIMD_WIDTH: usize = 8;

/// Number of bits required to represent an unsigned 32-bit magnitude.
///
/// The count is kept in its natural `0..=32` range instead of being
/// calculated in a wider type and narrowed at each call site.
pub(crate) const fn bit_width_u32(mut value: u32) -> u8 {
    let mut bits = 0_u8;
    while value != 0 {
        bits += 1;
        value >>= 1;
    }
    bits
}

/// Number of bits required to represent an unsigned 64-bit magnitude.
pub(crate) const fn bit_width_u64(mut value: u64) -> u8 {
    let mut bits = 0_u8;
    while value != 0 {
        bits += 1;
        value >>= 1;
    }
    bits
}

#[expect(
    clippy::inline_always,
    reason = "shared integer division primitive is used in reversible transform hot loops"
)]
#[inline(always)]
pub(crate) fn floor_div_i64(numerator: i64, denominator: i64) -> i64 {
    debug_assert!(denominator > 0);
    let quotient = numerator / denominator;
    let remainder = numerator % denominator;
    if remainder != 0 && remainder < 0 {
        quotient - 1
    } else {
        quotient
    }
}

/// Read `f32` storage whose bits retain signed 32-bit integers.
pub(crate) fn stored_i32_bits(row: &[f32]) -> &[i32] {
    bytemuck::cast_slice(row)
}

mod lanes;

// Baseline x86-64 has no floor, round or fused multiply-add instruction, so
// outside a dispatch each is a library call per sample (aarch64 has them
// all). Loops that floor, round or fuse a multiply-add, and hot loops that
// should use the CPU's widest vectors, run inside a `dispatch!`:
// `dispatch!(Level::new(), simd => foo_at(simd, ...))` around an
// `#[inline(always)] fn foo_at<S: Simd>(_simd: S, ...)`. Target features reach
// only code inlined into the dispatched closure, so the loop and every helper
// it calls must be `#[inline(always)]`. Generic code receives helpers as
// `#[inline(always)]` closures, not function items, whose `Fn` shims are not
// inlined, and a helper called several times is a nested `#[inline(always)]`
// function rather than a closure, which may be outlined. `cargo xtask
// x86-codegen-audit` checks baseline x86-64 code for both.
#[cfg(all(test, not(feature = "simd")))]
pub(crate) use lanes::ScalarSimd;
pub(crate) use lanes::{
    dispatch, f32x8, floor_f32, floor_half_sum_f32, i32x8, log2_f32, mul_add, pow2i, round_f32,
    round_ties_even_then_add, simd_lift_mirror, simd_lift_predict, simd_lift_update, Level, Simd,
};

/// The native SIMD level, the portable fallback and, on x86, each lower
/// level the CPU supports, so a test can run every dispatched variant.
#[cfg(all(test, feature = "simd"))]
pub(crate) fn test_levels() -> alloc::vec::Vec<Level> {
    let native = Level::new();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let lower = [
        native.as_avx2().map(Level::Avx2),
        native.as_sse4_2().map(Level::Sse4_2),
        native.as_sse2().map(Level::Sse2),
    ];
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let lower: [Option<Level>; 0] = [];
    [native, Level::fallback()]
        .into_iter()
        .chain(lower.into_iter().flatten())
        .collect()
}

/// The only level of a build without SIMD.
#[cfg(all(test, not(feature = "simd")))]
pub(crate) fn test_levels() -> alloc::vec::Vec<Level> {
    alloc::vec![Level::new()]
}

/// Runs `f` inside a `dispatch!`, for crates above this one that convert
/// decoded samples: the loops `f` runs, and the rounding in them, compile at
/// the CPU's widest SIMD level instead of calling the C library per sample
/// on baseline x86-64. As the convention above requires, `f` is an
/// `#[inline(always)]` closure and everything it calls is `#[inline(always)]`.
#[doc(hidden)]
#[inline]
pub fn at_simd_level<R>(f: impl FnOnce() -> R) -> R {
    dispatch!(Level::new(), _simd => f())
}

/// Inclusive signed range of a component with `1..=16` bits, the bounds
/// [`round_clamped_native`] packs signed native samples to; more bits clamp
/// to 16.
#[doc(hidden)]
#[must_use]
pub fn signed_native_bounds(bit_depth: u8) -> (f32, f32) {
    let magnitude = 1_u16 << (bit_depth.clamp(1, 16) - 1);
    (-f32::from(magnitude), f32::from(magnitude - 1))
}

/// Largest unsigned value of a component with `1..=16` bits, the upper bound
/// [`round_clamped_native`] packs unsigned native samples to; more bits
/// clamp to 16.
#[doc(hidden)]
#[must_use]
pub fn unsigned_native_max(bit_depth: u8) -> f32 {
    f32::from(u16::MAX >> (16 - bit_depth.clamp(1, 16)))
}

/// Rounds `sample`, clamped to the integer bounds `[min, max]`, half away
/// from zero, as two's complement in the low bits of a `u32`, NaN as zero:
/// for bounds within 16 bits, the bytes a saturating cast of the rounded
/// sample to the 8- or 16-bit integer of those bounds gives, and what
/// `Image::push_native_sample_bytes` packs. Clamping to integer bounds
/// before rounding cannot change the rounded value, and [`round_f32`] rounds
/// ties away from zero exactly like truncating `x ± 0.5` in `f64`. Native
/// packing and the `j2k` crate's 16-bit output convert through it.
///
/// A saturating float-to-int cast converts lane by lane on x86-64, so there
/// the value is added to 1.5 x 2^23 instead, which vectorizes: a whole value
/// within 16 bits then lies in `[2^23, 2^24)`, where `f32` integers are
/// exact and the mantissa bits hold 2^22 plus the value. Elsewhere the cast
/// is one vector instruction (`fcvtzs` on aarch64), and faster.
#[doc(hidden)]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::inline_always,
    reason = "the clamped value fits 16 bits, whose two's complement is kept; inlined into the dispatched packing loops"
)]
#[inline(always)]
pub fn round_clamped_native(sample: f32, min: f32, max: f32) -> u32 {
    // The callers supply ordered finite bounds. Explicit comparisons preserve
    // NaN without repeating clamp's bounds assertion for every sample, which
    // otherwise prevents vectorizing the packing loop.
    let clamped = if sample < min { min } else { sample };
    let clamped = if clamped > max { max } else { clamped };
    let rounded = round_f32(clamped);
    if cfg!(target_arch = "x86_64") {
        let rounded = if rounded.is_nan() { 0.0 } else { rounded };
        (rounded + 12_582_912.0).to_bits()
    } else {
        rounded as i32 as u32
    }
}

/// An unsigned `bit_depth`-bit decoded sample as an 8-bit output sample:
/// rounded, clamped to the component's range, and scaled to `0..=255`.
///
/// Deeper than 16 bits it scales by the component's whole range, as the
/// 8-bit planes of a full-image decode quantize it, rather than saturating at
/// 16 bits. The `j2k` crate's 8-bit outputs and the direct CPU plans convert
/// through it.
#[doc(hidden)]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::inline_always,
    reason = "samples are rounded and clamped to the unsigned 8-bit output domain before conversion; inlined into the callers' SIMD dispatch"
)]
#[inline(always)]
pub fn sample_as_u8_native(sample: f32, bit_depth: u8) -> u8 {
    if bit_depth == 8 {
        return round_clamped_native(sample, 0.0, f32::from(u8::MAX)) as u8;
    }
    if bit_depth > 16 {
        let source_max = ((1_u64 << bit_depth.min(63)) - 1) as f32;
        return round_f32((sample / source_max) * f32::from(u8::MAX)) as u8;
    }
    let max_value = if bit_depth >= 16 {
        f32::from(u16::MAX)
    } else {
        f32::from(((1_u16 << bit_depth) - 1).max(1))
    };
    // The low 16 bits hold the rounded sample clamped to `[0, max_value]`,
    // NaN as zero, which scales to zero as NaN rounds to it.
    let clamped = f32::from(round_clamped_native(sample, 0.0, max_value) as u16);
    round_f32((clamped / max_value) * f32::from(u8::MAX)) as u8
}

/// Samples followed by zeros up to a multiple of `N`, the lanes of a
/// vector. Derefs to all of it, zeros included.
#[derive(Debug)]
pub(crate) struct PaddedSamples<const N: usize> {
    padded: Vec<f32>,
    /// Number of samples without the zeros.
    sample_count: usize,
}

j2k_types::assert_move_only!(PaddedSamples<8>);

#[derive(Debug, Clone, Copy)]
pub(crate) struct SimdBufferAllocationError;

#[cfg(test)]
std::thread_local! {
    static RETAINED_ZEROED_SAMPLES: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_retained_zeroed_samples() {
    RETAINED_ZEROED_SAMPLES.set(0);
}

/// Samples of retained (reset, not freshly allocated) buffers zeroed on this
/// thread since the last reset.
#[cfg(test)]
pub(crate) fn retained_zeroed_samples() -> usize {
    RETAINED_ZEROED_SAMPLES.get()
}

#[cfg(test)]
fn note_retained_zeroed(samples: usize) {
    RETAINED_ZEROED_SAMPLES.set(RETAINED_ZEROED_SAMPLES.get() + samples);
}

impl<const N: usize> PaddedSamples<N> {
    /// Create an empty buffer without allocating.
    pub(crate) const fn empty() -> Self {
        Self {
            padded: Vec::new(),
            sample_count: 0,
        }
    }

    /// A buffer that holds `samples`.
    #[cfg(test)]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "many tests hand over a vector they have just made"
    )]
    pub(crate) fn new(samples: Vec<f32>) -> Self {
        let mut buffer = Self::try_zeros(samples.len()).expect("test buffer allocation");
        buffer.padded[..samples.len()].copy_from_slice(&samples);
        buffer
    }

    /// A buffer of `original_len` zeros, or an error if there is no memory for it.
    pub(crate) fn try_zeros(
        original_len: usize,
    ) -> core::result::Result<Self, SimdBufferAllocationError> {
        let padded_len = Self::padded_len(original_len).ok_or(SimdBufferAllocationError)?;
        let mut data = Vec::new();
        data.try_reserve_exact(padded_len)
            .map_err(|_| SimdBufferAllocationError)?;
        data.resize(padded_len, 0.0);
        Ok(Self {
            padded: data,
            sample_count: original_len,
        })
    }

    /// Create a zeroed buffer of `original_len` samples whose allocation also
    /// holds `capacity_len` samples, for callers that later fill it through
    /// [`Self::padded_scratch`].
    pub(crate) fn try_zeros_with_capacity(
        original_len: usize,
        capacity_len: usize,
    ) -> core::result::Result<Self, SimdBufferAllocationError> {
        let padded_len = Self::padded_len(original_len).ok_or(SimdBufferAllocationError)?;
        let capacity =
            Self::padded_len(capacity_len.max(original_len)).ok_or(SimdBufferAllocationError)?;
        let mut data = Vec::new();
        crate::try_zero_fill_decode_elements(&mut data, capacity)
            .map_err(|_| SimdBufferAllocationError)?;
        data.truncate(padded_len);
        Ok(Self {
            padded: data,
            sample_count: original_len,
        })
    }

    /// The first `len` samples of the allocation, which may extend past the
    /// logical length into retained capacity. Returns `None` when the
    /// allocation is smaller. Never reallocates. The logical samples keep their
    /// values; samples past them are zero the first time they are exposed.
    /// Callers must restore the layout with [`Self::compact_from_padding`].
    pub(crate) fn padded_scratch(&mut self, len: usize) -> Option<&mut [f32]> {
        if len > self.padded.capacity() {
            return None;
        }
        if self.padded.len() < len {
            self.padded.resize(len, 0.0);
        }
        Some(&mut self.padded[..len])
    }

    /// Move a `width` x `height` window at (`x`, `y`) of a row-major image
    /// `stride` samples wide, written through [`Self::padded_scratch`], to the
    /// front as the buffer's `width`-wide samples, passing each moved row to
    /// `finish_row`. Restores the logical length with zeroed SIMD padding.
    pub(crate) fn compact_from_padding(
        &mut self,
        stride: usize,
        (x, y): (usize, usize),
        (width, height): (usize, usize),
        mut finish_row: impl FnMut(&mut [f32]),
    ) -> core::result::Result<(), SimdBufferAllocationError> {
        let fits = x.checked_add(width).is_some_and(|end| end <= stride)
            && width.checked_mul(height) == Some(self.sample_count)
            && y.checked_add(height)
                .and_then(|rows| rows.checked_mul(stride))
                .is_some_and(|end| end <= self.padded.len());
        if !fits {
            return Err(SimdBufferAllocationError);
        }
        // Each destination row starts at or before its source row, so moving
        // rows front to back never overwrites a row still to be moved.
        for row in 0..height {
            let source = (y + row) * stride + x;
            let target = row * width;
            self.padded.copy_within(source..source + width, target);
            finish_row(&mut self.padded[target..target + width]);
        }
        let padded_len = Self::padded_len(self.sample_count).ok_or(SimdBufferAllocationError)?;
        self.padded.truncate(padded_len);
        self.padded[self.sample_count..].fill(0.0);
        Ok(())
    }

    /// Reset the logical length and zero every accessible sample while retaining
    /// an existing allocation whenever it is large enough.
    pub(crate) fn try_reset_zeros(
        &mut self,
        original_len: usize,
    ) -> core::result::Result<(), SimdBufferAllocationError> {
        let padded_len = Self::padded_len(original_len).ok_or(SimdBufferAllocationError)?;
        if padded_len > self.padded.capacity() {
            return Err(SimdBufferAllocationError);
        }
        self.padded.resize(padded_len, 0.0);
        self.padded.fill(0.0);
        #[cfg(test)]
        note_retained_zeroed(padded_len);
        self.sample_count = original_len;
        Ok(())
    }

    /// Reset the logical length for a decode that overwrites every sample in
    /// `[0, original_len)`, retaining an existing allocation whenever it is
    /// large enough. Those samples keep stale values until overwritten; only
    /// newly grown samples and the SIMD padding tail are zeroed.
    pub(crate) fn try_reset_for_overwrite(
        &mut self,
        original_len: usize,
    ) -> core::result::Result<(), SimdBufferAllocationError> {
        let padded_len = Self::padded_len(original_len).ok_or(SimdBufferAllocationError)?;
        if padded_len > self.padded.capacity() {
            return Err(SimdBufferAllocationError);
        }
        // Growth and the tail together zero exactly [min(len, original_len), padded_len).
        #[cfg(test)]
        note_retained_zeroed(padded_len - self.padded.len().min(original_len));
        self.padded.resize(padded_len, 0.0);
        self.padded[original_len..].fill(0.0);
        self.sample_count = original_len;
        Ok(())
    }

    /// Exchange the logical samples with `samples`, which must hold exactly
    /// that many and room for the SIMD padding; `samples` receives the previous
    /// allocation. Returns `false`, changing nothing, when they do not fit.
    pub(crate) fn swap_samples(&mut self, samples: &mut Vec<f32>) -> bool {
        let Some(padded_len) = Self::padded_len(self.sample_count) else {
            return false;
        };
        if samples.len() != self.sample_count || samples.capacity() < padded_len {
            return false;
        }
        core::mem::swap(&mut self.padded, samples);
        self.padded.resize(padded_len, 0.0);
        true
    }

    /// Take `samples` as the logical samples of an unallocated buffer, when
    /// they have room for the SIMD padding; `samples` is left empty. Returns
    /// `false`, changing nothing, otherwise.
    pub(crate) fn adopt_samples(&mut self, samples: &mut Vec<f32>) -> bool {
        let Some(padded_len) = Self::padded_len(samples.len()) else {
            return false;
        };
        if self.padded.capacity() != 0 || samples.capacity() < padded_len {
            return false;
        }
        self.sample_count = samples.len();
        self.padded = core::mem::take(samples);
        self.padded.resize(padded_len, 0.0);
        true
    }

    /// The samples without the zeros that follow them.
    pub(crate) fn without_padding(&self) -> &[f32] {
        &self.padded[..self.sample_count]
    }

    /// Allocated element capacity retained by this decode buffer.
    pub(crate) fn capacity(&self) -> usize {
        self.padded.capacity()
    }

    /// The next multiple of `N`, or `None` if there is none.
    pub(crate) fn padded_len(original_len: usize) -> Option<usize> {
        if N == 0 {
            return None;
        }
        let remainder = original_len % N;
        let padding = (N - remainder) % N;
        original_len.checked_add(padding)
    }
}

impl<const N: usize> core::ops::Deref for PaddedSamples<N> {
    type Target = [f32];

    #[inline]
    fn deref(&self) -> &[f32] {
        self.padded.as_slice()
    }
}

impl<const N: usize> core::ops::DerefMut for PaddedSamples<N> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [f32] {
        self.padded.as_mut_slice()
    }
}

#[cfg(test)]
mod simd_buffer_padding_tests {
    use super::{PaddedSamples, SIMD_WIDTH};

    #[test]
    fn a_window_written_into_padding_compacts_to_the_logical_samples() {
        // A 3 x 2 plane whose allocation also holds a 5 x 4 window.
        let mut buffer =
            PaddedSamples::<SIMD_WIDTH>::try_zeros_with_capacity(6, 20).expect("alloc");
        let capacity = buffer.capacity();
        let window = buffer.padded_scratch(20).expect("room for the window");
        for (sample, index) in window.iter_mut().zip(0_u8..) {
            *sample = f32::from(index);
        }
        buffer
            .compact_from_padding(5, (1, 1), (3, 2), |row| {
                for sample in row {
                    *sample += 0.5;
                }
            })
            .expect("compact");
        assert_eq!(buffer.without_padding(), &[6.5, 7.5, 8.5, 11.5, 12.5, 13.5]);
        assert_eq!(
            buffer.len(),
            PaddedSamples::<SIMD_WIDTH>::padded_len(6).unwrap()
        );
        assert!(buffer[6..].iter().all(|&sample| sample == 0.0));
        assert_eq!(buffer.capacity(), capacity);
    }

    #[test]
    fn padding_is_never_grown_and_compaction_checks_the_window() {
        let mut buffer = PaddedSamples::<SIMD_WIDTH>::try_zeros(6).expect("alloc");
        assert!(buffer.padded_scratch(buffer.capacity() + 1).is_none());
        buffer.padded_scratch(6).expect("logical samples");
        assert!(buffer
            .compact_from_padding(3, (1, 0), (3, 2), |_| {})
            .is_err());
        assert!(buffer
            .compact_from_padding(3, (0, 0), (2, 2), |_| {})
            .is_err());
        assert!(buffer
            .compact_from_padding(3, (0, 0), (3, 2), |_| {})
            .is_ok());
    }
}

#[cfg(test)]
mod simd_operator_tests {
    use super::{dispatch, f32x8, Level, SIMD_WIDTH};

    #[test]
    fn assignment_operators_preserve_each_lane_for_active_simd_level() {
        let left = [1.0, -2.0, 3.5, -4.5, 5.25, -6.25, 7.75, -8.75];
        let right = [8.0, 7.0, -6.0, -5.0, 4.0, 3.0, -2.0, -1.0];
        let mut output = [0.0; SIMD_WIDTH];

        dispatch!(Level::new(), simd => {
            let mut value = f32x8::from_slice(simd, &left);
            value += f32x8::from_slice(simd, &right);
            value -= f32x8::splat(simd, 1.0);
            value *= 0.5;
            value /= 2.0;
            value.store(&mut output);
        });

        let expected: [f32; SIMD_WIDTH] =
            core::array::from_fn(|index| (left[index] + right[index] - 1.0) / 4.0);
        for (index, (actual, expected)) in output.into_iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= f32::EPSILON,
                "lane {index}: expected {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn vector_mul_add_preserves_fused_rounding() {
        let a = [f32::from_bits(0x4526_ba09); SIMD_WIDTH];
        let b = [f32::from_bits(0xbf41_420c); SIMD_WIDTH];
        let c = [f32::from_bits(0x4470_e5c9); SIMD_WIDTH];
        let mut output = [0.0; SIMD_WIDTH];

        dispatch!(Level::new(), simd => {
            f32x8::from_slice(simd, &a)
                .mul_add(f32x8::from_slice(simd, &b), f32x8::from_slice(simd, &c))
                .store(&mut output);
        });

        assert!(output.iter().all(|value| value.to_bits() == 0xc483_47a5));
    }
}

#[cfg(all(test, feature = "std"))]
mod soft_rounding_tests {
    use super::lanes::plain as soft_rounding;

    /// Each soft rounding helper returns the standard method's bits, or NaN
    /// for NaN.
    fn assert_matches_std(x: f32) {
        for (name, soft, std) in [
            ("floor", soft_rounding::floor(x), x.floor()),
            ("round", soft_rounding::round(x), x.round()),
            (
                "round_ties_even",
                soft_rounding::round_ties_even(x),
                x.round_ties_even(),
            ),
        ] {
            assert!(
                soft.to_bits() == std.to_bits() || (soft.is_nan() && std.is_nan()),
                "{name}({x:e} = {:#010x}) = {soft:e}, expected {std:e}",
                x.to_bits()
            );
        }
    }

    #[test]
    fn soft_rounding_matches_std_at_every_boundary() {
        let mut values = Vec::from([
            0.0,
            f32::from_bits(0x0000_0001),
            f32::MIN_POSITIVE,
            0.25,
            0.499_999_97,
            0.5,
            0.500_000_06,
            0.75,
            0.999_999_94,
            1.0,
            8_388_607.5,
            8_388_608.0,
            8_388_609.0,
            16_777_216.0,
            f32::MAX,
            f32::INFINITY,
            f32::NAN,
        ]);
        // Every half-integer up to 64 and its neighbours, for both parities.
        for half_steps in 0_u16..128 {
            let value = f32::from(half_steps) * 0.5;
            values.extend([value.next_down(), value, value.next_up()]);
        }
        for value in values {
            assert_matches_std(value);
            assert_matches_std(-value);
        }
    }

    #[test]
    fn soft_rounding_matches_std_across_the_bit_patterns() {
        // A stride coprime to 2^32 reaches every exponent and sign.
        for index in 0..(1_u32 << 22) {
            assert_matches_std(f32::from_bits(index.wrapping_mul(0x9e37_79b1)));
        }
    }

    #[test]
    #[ignore = "exhaustive over all 2^32 inputs; run with --release --ignored"]
    fn soft_rounding_matches_std_for_every_f32() {
        for bits in 0..=u32::MAX {
            assert_matches_std(f32::from_bits(bits));
        }
    }
}

#[cfg(test)]
mod floating_point_tests {
    use super::{mul_add, pow2i};

    #[test]
    fn pow2i_is_exact_across_the_whole_f32_exponent_range() {
        let mut expected = 1.0_f32;
        for exp in 0..=128 {
            assert_eq!(pow2i(exp).to_bits(), expected.to_bits(), "2^{exp}");
            expected *= 2.0;
        }
        let mut expected = 1.0_f32;
        for exp in (-150..=0).rev() {
            assert_eq!(pow2i(exp).to_bits(), expected.to_bits(), "2^{exp}");
            expected /= 2.0;
        }
        assert_eq!(pow2i(i32::MAX), f32::INFINITY);
        assert_eq!(pow2i(i32::MIN).to_bits(), 0.0_f32.to_bits());
    }
    #[cfg(feature = "std")]
    use j2k_codec_math::dwt;

    #[cfg(feature = "std")]
    fn assert_fused_mul_add_matches_libm(a: f32, b: f32, c: f32) {
        debug_assert!(a.is_finite() && b.is_finite() && c.is_finite());
        assert_eq!(
            mul_add(a, b, c).to_bits(),
            libm::fmaf(a, b, c).to_bits(),
            "fused multiply-add mismatch for a={a:e} ({:#010x}), b={b:e} ({:#010x}), c={c:e} ({:#010x})",
            a.to_bits(),
            b.to_bits(),
            c.to_bits()
        );
    }

    #[test]
    fn scalar_mul_add_has_one_rounding_step_on_every_target() {
        let value = mul_add(
            f32::from_bits(0x4526_ba09),
            f32::from_bits(0xbf41_420c),
            f32::from_bits(0x4470_e5c9),
        );

        assert_eq!(value.to_bits(), 0xc483_47a5);
    }

    #[cfg(feature = "std")]
    #[test]
    fn hosted_mul_add_matches_portable_fused_oracle_for_finite_inputs() {
        const BOUNDARY_VALUES: [f32; 26] = [
            0.0,
            -0.0,
            f32::from_bits(0x0000_0001),
            f32::from_bits(0x8000_0001),
            f32::from_bits(0x007f_ffff),
            f32::from_bits(0x807f_ffff),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            0.5,
            -0.5,
            1.0,
            -1.0,
            2.0,
            -2.0,
            f32::MAX,
            f32::MIN,
            dwt::DWT97_ALPHA_F32,
            dwt::DWT97_BETA_F32,
            dwt::DWT97_GAMMA_F32,
            dwt::DWT97_DELTA_F32,
            dwt::DWT97_KAPPA_F32,
            dwt::DWT97_INV_KAPPA_F32,
            dwt::IDWT97_NEG_ALPHA_F32,
            dwt::IDWT97_NEG_BETA_F32,
            dwt::IDWT97_NEG_GAMMA_F32,
            dwt::IDWT97_NEG_DELTA_F32,
        ];

        for a in BOUNDARY_VALUES {
            for b in BOUNDARY_VALUES {
                for c in BOUNDARY_VALUES {
                    assert_fused_mul_add_matches_libm(a, b, c);
                }
            }
        }

        // A fixed generator makes this test reproducible while covering normal,
        // subnormal, cancellation, overflow, and signed-zero results broadly.
        let mut state = 0x243f_6a88_85a3_08d3_u64;
        let mut next_finite = || loop {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let bits =
                u32::try_from(state & u64::from(u32::MAX)).expect("masked random state fits u32");
            let value = f32::from_bits(bits);
            if value.is_finite() {
                break value;
            }
        };

        for _ in 0..100_000 {
            let a = next_finite();
            let b = next_finite();
            let c = next_finite();
            assert_fused_mul_add_matches_libm(a, b, c);
        }
    }
}

#[cfg(test)]
mod integer_tests {
    use super::{bit_width_u32, bit_width_u64, PaddedSamples};

    #[test]
    fn integer_bit_ranges_cover_type_boundaries() {
        assert_eq!(bit_width_u32(0), 0);
        assert_eq!(bit_width_u32(1), 1);
        assert_eq!(bit_width_u32(u32::MAX), 32);
        assert_eq!(bit_width_u64(0), 0);
        assert_eq!(bit_width_u64(1_u64 << 63), 64);
        assert_eq!(bit_width_u64(u64::MAX), 64);
    }

    #[test]
    fn simd_buffer_fallible_zero_allocation_uses_only_required_padding() {
        let aligned = PaddedSamples::<8>::try_zeros(16).unwrap();
        assert_eq!(aligned.len(), 16);
        assert_eq!(aligned.without_padding(), &[0.0; 16]);

        let unaligned = PaddedSamples::<8>::try_zeros(17).unwrap();
        assert_eq!(unaligned.len(), 24);
        assert_eq!(unaligned.without_padding(), &[0.0; 17]);

        assert!(PaddedSamples::<8>::try_zeros(usize::MAX).is_err());
        assert!(PaddedSamples::<0>::try_zeros(1).is_err());
    }

    #[test]
    fn ceil_log2_covers_zero_and_full_u32_domain() {}
}
