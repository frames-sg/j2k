// SPDX-License-Identifier: MIT OR Apache-2.0

//! The few vector operations the coder needs, in plain Rust and on `fearless_simd`.

/// A way to compute with four 32-bit lanes.
pub(crate) trait Lanes: Copy {
    /// Four `u32`.
    type V: Copy;
    /// A factor for `scale`.
    type F: Copy;
    /// A distance for `shl_all`.
    type S: Copy;
    /// Whether these are vector instructions for certain. If not, the compiler may or may
    /// not find some, and plain loops over many samples are the safer way.
    const VECTORS: bool;

    fn splat(self, value: u32) -> Self::V;
    fn array(self, value: [u32; 4]) -> Self::V;
    /// Two pairs of lanes, the lower half of each word first.
    fn halves(self, a: u64, b: u64) -> Self::V;
    fn to_array(self, v: Self::V) -> [u32; 4];
    fn and(self, a: Self::V, b: Self::V) -> Self::V;
    fn or(self, a: Self::V, b: Self::V) -> Self::V;
    fn xor(self, a: Self::V, b: Self::V) -> Self::V;
    fn add(self, a: Self::V, b: Self::V) -> Self::V;
    fn sub(self, a: Self::V, b: Self::V) -> Self::V;
    /// `a + b`, where no sum exceeds 32 bits.
    fn add_free(self, a: Self::V, b: Self::V) -> Self::V;
    /// `2^by`, up to `2^31`, at least in the first lane. If `by` is from 32 to 63, the result of
    /// this and the next two is not specified.
    fn power(self, by: u32) -> Self::V;
    /// `a + b * 2^by` with `power(by)` as `top`, where no result exceeds 32 bits.
    fn add_raised(self, a: Self::V, b: Self::V, by: u32, top: Self::V) -> Self::V;
    /// `width * 2^by - 1` where `mask` is all ones, and 0 where it is 0 and `width` as well. The
    /// product can be `2^32`.
    fn low_bits(self, mask: Self::V, width: Self::V, by: u32, top: Self::V) -> Self::V;
    fn distance(self, by: u32) -> Self::S;
    /// Moves all lanes up by the same distance, where no result exceeds 32 bits.
    fn shl_all(self, a: Self::V, by: Self::S) -> Self::V;
    fn shl<const N: u32>(self, a: Self::V) -> Self::V;
    fn shr<const N: u32>(self, a: Self::V) -> Self::V;
    fn shr_by(self, a: Self::V, by: Self::V) -> Self::V;
    /// All ones where a lane is not 0.
    fn not_zero(self, a: Self::V) -> Self::V;
    /// The largest lane.
    fn largest(self, a: Self::V) -> u32;
    /// All ones where a lane has the same highest bit as `with`, 0 elsewhere. A lane of 0
    /// has none.
    fn same_top(self, a: Self::V, with: u32) -> Self::V;
    /// One bit for each lane, which has to be 0 or all ones: first those of `masks[0]`, the
    /// lowest lane first, and so on.
    fn flags(self, masks: [Self::V; 4]) -> u32;
    /// Lanes of `a` and `b` in turns: first those from the lower halves, then the rest.
    fn zip(self, a: Self::V, b: Self::V) -> (Self::V, Self::V);
    /// The reverse of `halves`.
    fn to_halves(self, v: Self::V) -> [u64; 2];
    /// Even lanes of `a` and `b`, and odd lanes.
    fn unzip(self, a: Self::V, b: Self::V) -> (Self::V, Self::V);
    /// The last lane of `a` followed by the first three of `b`.
    fn after(self, a: Self::V, b: Self::V) -> Self::V;
    fn factor(self, value: f32) -> Self::F;
    /// The bits of `v as f32 * by`.
    fn scale(self, v: Self::V, by: Self::F) -> Self::V;
    fn store(self, v: Self::V, to: &mut [u32; 4]);
    fn store_f32(self, v: Self::V, to: &mut [f32; 4]);
    /// Writes 32 bytes that begin 8 - `shift` bits into `from`. Is one of the first 32
    /// bytes of `from` 0xFF?
    fn shift_block(self, from: &[u8; 33], shift: u32, to: &mut [u8; 32]) -> bool;
    /// Writes 32 bytes that begin `skip` bits, up to 7, into `from`. Is one of them 0xFF?
    fn unaligned_block(self, from: &[u8; 33], skip: u32, to: &mut [u8; 32]) -> bool;
    /// Calls `f` as a function of its own, compiled for the same instructions.
    fn call<R>(self, f: impl FnOnce() -> R) -> R;
}

/// Plain Rust, left to the compiler to vectorize.
#[derive(Clone, Copy)]
pub(crate) struct Plain;

#[inline(always)]
fn zip(a: [u32; 4], b: [u32; 4], f: impl Fn(u32, u32) -> u32) -> [u32; 4] {
    [f(a[0], b[0]), f(a[1], b[1]), f(a[2], b[2]), f(a[3], b[3])]
}

impl Lanes for Plain {
    type V = [u32; 4];
    type F = f32;
    type S = u32;
    const VECTORS: bool = false;

    #[inline(always)]
    fn splat(self, value: u32) -> [u32; 4] {
        [value; 4]
    }
    #[inline(always)]
    fn array(self, value: [u32; 4]) -> [u32; 4] {
        value
    }
    #[inline(always)]
    fn halves(self, a: u64, b: u64) -> [u32; 4] {
        [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32]
    }
    #[inline(always)]
    fn to_array(self, v: [u32; 4]) -> [u32; 4] {
        v
    }
    #[inline(always)]
    fn and(self, a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
        zip(a, b, |a, b| a & b)
    }
    #[inline(always)]
    fn or(self, a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
        zip(a, b, |a, b| a | b)
    }
    #[inline(always)]
    fn xor(self, a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
        zip(a, b, |a, b| a ^ b)
    }
    #[inline(always)]
    fn add(self, a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
        zip(a, b, u32::wrapping_add)
    }
    #[inline(always)]
    fn sub(self, a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
        zip(a, b, u32::wrapping_sub)
    }
    #[inline(always)]
    fn add_free(self, a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
        self.add(a, b)
    }
    #[inline(always)]
    fn power(self, by: u32) -> [u32; 4] {
        self.splat(1 << (by & 31))
    }
    #[inline(always)]
    fn add_raised(self, a: [u32; 4], b: [u32; 4], by: u32, _: [u32; 4]) -> [u32; 4] {
        zip(a, b, |a, b| a.wrapping_add(b << (by & 31)))
    }
    #[inline(always)]
    fn low_bits(self, mask: [u32; 4], width: [u32; 4], by: u32, _: [u32; 4]) -> [u32; 4] {
        zip(mask, width, |mask, width| {
            (width << (by & 31)).wrapping_add(mask)
        })
    }
    #[inline(always)]
    fn distance(self, by: u32) -> u32 {
        by
    }
    #[inline(always)]
    fn shl_all(self, a: [u32; 4], by: u32) -> [u32; 4] {
        a.map(|a| a << by)
    }
    #[inline(always)]
    fn shl<const N: u32>(self, a: [u32; 4]) -> [u32; 4] {
        a.map(|a| a << N)
    }
    #[inline(always)]
    fn shr<const N: u32>(self, a: [u32; 4]) -> [u32; 4] {
        a.map(|a| a >> N)
    }
    #[inline(always)]
    fn shr_by(self, a: [u32; 4], by: [u32; 4]) -> [u32; 4] {
        zip(a, by, |a, by| a >> (by & 31))
    }
    #[inline(always)]
    fn not_zero(self, a: [u32; 4]) -> [u32; 4] {
        a.map(|a| if a != 0 { u32::MAX } else { 0 })
    }
    #[inline(always)]
    fn largest(self, a: [u32; 4]) -> u32 {
        a[0].max(a[1]).max(a[2].max(a[3]))
    }
    #[inline(always)]
    fn same_top(self, a: [u32; 4], with: u32) -> [u32; 4] {
        a.map(|a| if a ^ with < a & with { u32::MAX } else { 0 })
    }
    #[inline(always)]
    fn flags(self, masks: [[u32; 4]; 4]) -> u32 {
        let mut all = 0;
        for (i, mask) in masks.iter().enumerate() {
            let four = mask[0] & 1 | mask[1] & 2 | mask[2] & 4 | mask[3] & 8;
            all |= four << (4 * i);
        }
        all
    }
    #[inline(always)]
    fn zip(self, a: [u32; 4], b: [u32; 4]) -> ([u32; 4], [u32; 4]) {
        ([a[0], b[0], a[1], b[1]], [a[2], b[2], a[3], b[3]])
    }
    #[inline(always)]
    fn to_halves(self, v: [u32; 4]) -> [u64; 2] {
        [
            u64::from(v[0]) | u64::from(v[1]) << 32,
            u64::from(v[2]) | u64::from(v[3]) << 32,
        ]
    }
    #[inline(always)]
    fn unzip(self, a: [u32; 4], b: [u32; 4]) -> ([u32; 4], [u32; 4]) {
        ([a[0], a[2], b[0], b[2]], [a[1], a[3], b[1], b[3]])
    }
    #[inline(always)]
    fn after(self, a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
        [a[3], b[0], b[1], b[2]]
    }
    #[inline(always)]
    fn factor(self, value: f32) -> f32 {
        value
    }
    #[expect(clippy::cast_precision_loss, reason = "large magnitudes are rounded")]
    #[inline(always)]
    fn scale(self, v: [u32; 4], by: f32) -> [u32; 4] {
        v.map(|v| (v as f32 * by).to_bits())
    }
    #[inline(always)]
    fn store(self, v: [u32; 4], to: &mut [u32; 4]) {
        *to = v;
    }
    #[inline(always)]
    fn store_f32(self, v: [u32; 4], to: &mut [f32; 4]) {
        *to = v.map(f32::from_bits);
    }
    #[inline(always)]
    fn shift_block(self, from: &[u8; 33], shift: u32, to: &mut [u8; 32]) -> bool {
        let mut found = 0;
        for k in 0..4 {
            let x = u64::from_le_bytes(from[8 * k..8 * k + 8].try_into().unwrap());
            let y = u64::from_le_bytes(from[8 * k + 1..8 * k + 9].try_into().unwrap());
            to[8 * k..8 * k + 8].copy_from_slice(&(x >> (8 - shift) | y << shift).to_le_bytes());
            found |= (!x).wrapping_sub(0x0101_0101_0101_0101) & x & 0x8080_8080_8080_8080;
        }
        found != 0
    }
    #[inline(always)]
    fn unaligned_block(self, from: &[u8; 33], skip: u32, to: &mut [u8; 32]) -> bool {
        let mut found = 0;
        for k in 0..4 {
            let x = u64::from_le_bytes(from[8 * k..8 * k + 8].try_into().unwrap());
            let y = u64::from_le_bytes(from[8 * k + 1..8 * k + 9].try_into().unwrap());
            let word = x >> skip | y << (8 - skip);
            to[8 * k..8 * k + 8].copy_from_slice(&word.to_le_bytes());
            found |= (!word).wrapping_sub(0x0101_0101_0101_0101) & word & 0x8080_8080_8080_8080;
        }
        found != 0
    }
    #[inline(never)]
    fn call<R>(self, f: impl FnOnce() -> R) -> R {
        f()
    }
}

/// Two lanes in each of two words, the first one in the lower half.
///
/// Most steps of the decoder need no more than one instruction for a word, because nothing goes
/// from one half to the other. This is twice as fast as `Plain` there. The operations that only
/// an encoder needs are left to `Plain`.
#[derive(Clone, Copy)]
pub(crate) struct Halves;

const ONES: u64 = 0x1_0000_0001;

#[inline(always)]
fn both(a: [u64; 2], b: [u64; 2], f: impl Fn(u64, u64) -> u64) -> [u64; 2] {
    [f(a[0], b[0]), f(a[1], b[1])]
}

macro_rules! by_plain {
    ($($name:ident($($a:ident),*);)*) => {$(
        #[inline(always)]
        fn $name(self, $($a: [u64; 2]),*) -> [u64; 2] {
            Plain.to_halves(Plain.$name($(self.to_array($a)),*))
        }
    )*};
}

impl Lanes for Halves {
    type V = [u64; 2];
    type F = f32;
    type S = u32;
    const VECTORS: bool = false;

    by_plain! {
        add(a, b);
        sub(a, b);
        shr_by(a, by);
        not_zero(a);
    }
    #[inline(always)]
    fn splat(self, value: u32) -> [u64; 2] {
        // Not `[two; 2]`: the compiler makes that a call of a function that fills memory.
        let two = u64::from(value) * ONES;
        [two, two]
    }
    #[inline(always)]
    fn array(self, value: [u32; 4]) -> [u64; 2] {
        Plain.to_halves(value)
    }
    #[inline(always)]
    fn halves(self, a: u64, b: u64) -> [u64; 2] {
        [a, b]
    }
    #[inline(always)]
    fn to_array(self, v: [u64; 2]) -> [u32; 4] {
        Plain.halves(v[0], v[1])
    }
    #[inline(always)]
    fn to_halves(self, v: [u64; 2]) -> [u64; 2] {
        v
    }
    #[inline(always)]
    fn and(self, a: [u64; 2], b: [u64; 2]) -> [u64; 2] {
        both(a, b, |a, b| a & b)
    }
    #[inline(always)]
    fn or(self, a: [u64; 2], b: [u64; 2]) -> [u64; 2] {
        both(a, b, |a, b| a | b)
    }
    #[inline(always)]
    fn xor(self, a: [u64; 2], b: [u64; 2]) -> [u64; 2] {
        both(a, b, |a, b| a ^ b)
    }
    #[inline(always)]
    fn add_free(self, a: [u64; 2], b: [u64; 2]) -> [u64; 2] {
        both(a, b, u64::wrapping_add)
    }
    #[inline(always)]
    fn power(self, by: u32) -> [u64; 2] {
        [1 << (by & 31), 0]
    }
    #[inline(always)]
    fn add_raised(self, a: [u64; 2], b: [u64; 2], by: u32, _: [u64; 2]) -> [u64; 2] {
        both(a, b, |a, b| a.wrapping_add(b << (by & 63)))
    }
    #[inline(always)]
    fn low_bits(self, mask: [u64; 2], width: [u64; 2], by: u32, _: [u64; 2]) -> [u64; 2] {
        both(mask, width, |mask, width| {
            (width << (by & 63)).wrapping_sub(mask & ONES)
        })
    }
    #[inline(always)]
    fn distance(self, by: u32) -> u32 {
        by
    }
    #[inline(always)]
    fn shl_all(self, a: [u64; 2], by: u32) -> [u64; 2] {
        a.map(|a| a << (by & 31))
    }
    #[inline(always)]
    fn shl<const N: u32>(self, a: [u64; 2]) -> [u64; 2] {
        a.map(|a| (a << N) & (u64::from(u32::MAX << N) * ONES))
    }
    #[inline(always)]
    fn shr<const N: u32>(self, a: [u64; 2]) -> [u64; 2] {
        a.map(|a| (a >> N) & (u64::from(u32::MAX >> N) * ONES))
    }
    #[inline(always)]
    fn largest(self, a: [u64; 2]) -> u32 {
        Plain.largest(self.to_array(a))
    }
    #[inline(always)]
    fn same_top(self, a: [u64; 2], with: u32) -> [u64; 2] {
        self.array(Plain.same_top(self.to_array(a), with))
    }
    #[inline(always)]
    fn flags(self, masks: [[u64; 2]; 4]) -> u32 {
        Plain.flags(masks.map(|mask| self.to_array(mask)))
    }
    #[inline(always)]
    fn zip(self, a: [u64; 2], b: [u64; 2]) -> ([u64; 2], [u64; 2]) {
        let (low, high) = Plain.zip(self.to_array(a), self.to_array(b));
        (self.array(low), self.array(high))
    }
    #[inline(always)]
    fn unzip(self, a: [u64; 2], b: [u64; 2]) -> ([u64; 2], [u64; 2]) {
        const LOW: u64 = 0xFFFF_FFFF;
        (
            both([a[0], b[0]], [a[1], b[1]], |first, second| {
                first & LOW | second << 32
            }),
            both([a[0], b[0]], [a[1], b[1]], |first, second| {
                first >> 32 | second & !LOW
            }),
        )
    }
    #[inline(always)]
    fn after(self, a: [u64; 2], b: [u64; 2]) -> [u64; 2] {
        [a[1] >> 32 | b[0] << 32, b[0] >> 32 | b[1] << 32]
    }
    #[inline(always)]
    fn factor(self, value: f32) -> f32 {
        value
    }
    #[inline(always)]
    fn scale(self, v: [u64; 2], by: f32) -> [u64; 2] {
        self.array(Plain.scale(self.to_array(v), by))
    }
    #[inline(always)]
    fn store(self, v: [u64; 2], to: &mut [u32; 4]) {
        *to = self.to_array(v);
    }
    #[inline(always)]
    fn store_f32(self, v: [u64; 2], to: &mut [f32; 4]) {
        *to = self.to_array(v).map(f32::from_bits);
    }
    #[inline(always)]
    fn shift_block(self, from: &[u8; 33], shift: u32, to: &mut [u8; 32]) -> bool {
        Plain.shift_block(from, shift, to)
    }
    #[inline(always)]
    fn unaligned_block(self, from: &[u8; 33], skip: u32, to: &mut [u8; 32]) -> bool {
        Plain.unaligned_block(from, skip, to)
    }
    #[inline(always)]
    fn call<R>(self, f: impl FnOnce() -> R) -> R {
        Plain.call(f)
    }
}

#[cfg(feature = "simd")]
mod vector {
    use super::Lanes;
    use fearless_simd::prelude::*;
    use fearless_simd::{f32x4, u32x4, u64x2, u8x16};

    /// Vector instructions, proven to be available by the token.
    #[derive(Clone, Copy)]
    pub(crate) struct Vector<S>(pub S);

    impl<S: Simd> Vector<S> {
        /// For CPUs with an instruction that gathers the top bits of all lanes.
        #[inline(always)]
        pub(super) fn flags_by_bitmask(self, masks: [u32x4<S>; 4]) -> u32 {
            let zero = self.splat(0);
            let [a, b, c, d] = masks.map(
                #[inline(always)]
                |mask| mask.simd_eq(zero).to_bitmask() as u32,
            );
            (a | b << 4 | c << 8 | d << 12) ^ 0xFFFF
        }

        /// For CPUs that can add up all lanes.
        #[inline(always)]
        pub(super) fn flags_by_sum(self, masks: [u32x4<S>; 4]) -> u32 {
            let [a, b, c, d] = masks;
            let first = a & self.array([1, 2, 4, 8]) | b & self.array([16, 32, 64, 128]);
            let second = c & self.array([1 << 8, 1 << 9, 1 << 10, 1 << 11])
                | d & self.array([1 << 12, 1 << 13, 1 << 14, 1 << 15]);
            (first | second).reduce_sum()
        }
    }

    impl<S: Simd> Lanes for Vector<S> {
        type V = u32x4<S>;
        type F = f32x4<S>;
        type S = u32x4<S>;
        const VECTORS: bool = true;

        #[inline(always)]
        fn splat(self, value: u32) -> u32x4<S> {
            u32x4::splat(self.0, value)
        }
        #[inline(always)]
        fn array(self, value: [u32; 4]) -> u32x4<S> {
            value.simd_into(self.0)
        }
        #[inline(always)]
        fn halves(self, a: u64, b: u64) -> u32x4<S> {
            if cfg!(target_endian = "big") {
                return self.array([a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32]);
            }
            let v: u64x2<S> = [a, b].simd_into(self.0);
            u32x4::from_bytes(v.to_bytes())
        }
        #[inline(always)]
        fn to_array(self, v: u32x4<S>) -> [u32; 4] {
            v.into()
        }
        #[inline(always)]
        fn and(self, a: u32x4<S>, b: u32x4<S>) -> u32x4<S> {
            a & b
        }
        #[inline(always)]
        fn or(self, a: u32x4<S>, b: u32x4<S>) -> u32x4<S> {
            a | b
        }
        #[inline(always)]
        fn xor(self, a: u32x4<S>, b: u32x4<S>) -> u32x4<S> {
            a ^ b
        }
        #[inline(always)]
        fn add(self, a: u32x4<S>, b: u32x4<S>) -> u32x4<S> {
            a + b
        }
        #[inline(always)]
        fn sub(self, a: u32x4<S>, b: u32x4<S>) -> u32x4<S> {
            a - b
        }
        #[inline(always)]
        fn add_free(self, a: u32x4<S>, b: u32x4<S>) -> u32x4<S> {
            a + b
        }
        #[inline(always)]
        fn power(self, by: u32) -> u32x4<S> {
            self.splat(1 << (by & 31))
        }
        #[inline(always)]
        fn add_raised(self, a: u32x4<S>, b: u32x4<S>, _: u32, top: u32x4<S>) -> u32x4<S> {
            a + b * top
        }
        #[inline(always)]
        fn low_bits(self, mask: u32x4<S>, width: u32x4<S>, _: u32, top: u32x4<S>) -> u32x4<S> {
            mask + width * top
        }
        #[inline(always)]
        fn distance(self, by: u32) -> u32x4<S> {
            self.splat(by)
        }
        #[inline(always)]
        fn shl_all(self, a: u32x4<S>, by: u32x4<S>) -> u32x4<S> {
            a << by
        }
        #[inline(always)]
        fn shl<const N: u32>(self, a: u32x4<S>) -> u32x4<S> {
            a << N
        }
        #[inline(always)]
        fn shr<const N: u32>(self, a: u32x4<S>) -> u32x4<S> {
            a >> N
        }
        #[inline(always)]
        fn shr_by(self, a: u32x4<S>, by: u32x4<S>) -> u32x4<S> {
            a >> by
        }
        #[inline(always)]
        fn not_zero(self, a: u32x4<S>) -> u32x4<S> {
            let zero = self.splat(0);
            a.simd_eq(zero).select(zero, self.splat(u32::MAX))
        }
        #[inline(always)]
        fn largest(self, a: u32x4<S>) -> u32 {
            a.reduce_max()
        }
        #[inline(always)]
        fn same_top(self, a: u32x4<S>, with: u32) -> u32x4<S> {
            // The highest bit in which both agree has to be above all in which they differ.
            let with = self.splat(with);
            (a ^ with)
                .simd_lt(a & with)
                .select(self.splat(u32::MAX), self.splat(0))
        }
        #[inline(always)]
        fn flags(self, masks: [u32x4<S>; 4]) -> u32 {
            if cfg!(any(target_arch = "x86", target_arch = "x86_64")) {
                self.flags_by_bitmask(masks)
            } else {
                self.flags_by_sum(masks)
            }
        }
        #[inline(always)]
        fn zip(self, a: u32x4<S>, b: u32x4<S>) -> (u32x4<S>, u32x4<S>) {
            (a.zip_low(b), a.zip_high(b))
        }
        #[inline(always)]
        fn to_halves(self, v: u32x4<S>) -> [u64; 2] {
            u64x2::from_bytes(v.to_bytes()).into()
        }
        #[inline(always)]
        fn unzip(self, a: u32x4<S>, b: u32x4<S>) -> (u32x4<S>, u32x4<S>) {
            (a.unzip_low(b), a.unzip_high(b))
        }
        #[inline(always)]
        fn after(self, a: u32x4<S>, b: u32x4<S>) -> u32x4<S> {
            a.slide::<3>(b)
        }
        #[inline(always)]
        fn factor(self, value: f32) -> f32x4<S> {
            f32x4::splat(self.0, value)
        }
        #[inline(always)]
        fn scale(self, v: u32x4<S>, by: f32x4<S>) -> u32x4<S> {
            let v: f32x4<S> = v.to_float();
            u32x4::from_bytes((v * by).to_bytes())
        }
        #[inline(always)]
        fn store(self, v: u32x4<S>, to: &mut [u32; 4]) {
            *to = v.into();
        }
        #[inline(always)]
        fn store_f32(self, v: u32x4<S>, to: &mut [f32; 4]) {
            *to = f32x4::from_bytes(v.to_bytes()).into();
        }
        #[inline(always)]
        fn shift_block(self, from: &[u8; 33], shift: u32, to: &mut [u8; 32]) -> bool {
            let up = u64x2::splat(self.0, u64::from(shift));
            let down = u64x2::splat(self.0, u64::from(8 - shift));
            let mut largest = u8x16::splat(self.0, 0);
            for k in 0..2 {
                let x = u8x16::from_slice(self.0, &from[16 * k..16 * k + 16]);
                let y = u8x16::from_slice(self.0, &from[16 * k + 1..16 * k + 17]);
                let v = u64x2::from_bytes(x) >> down | u64x2::from_bytes(y) << up;
                v.to_bytes().store_slice(&mut to[16 * k..16 * k + 16]);
                largest = largest.max(x);
            }
            largest.simd_eq(0xFF).any_true()
        }
        #[inline(always)]
        fn unaligned_block(self, from: &[u8; 33], skip: u32, to: &mut [u8; 32]) -> bool {
            let down = u64x2::splat(self.0, u64::from(skip));
            let up = u64x2::splat(self.0, u64::from(8 - skip));
            let mut largest = u8x16::splat(self.0, 0);
            for k in 0..2 {
                let x = u8x16::from_slice(self.0, &from[16 * k..16 * k + 16]);
                let y = u8x16::from_slice(self.0, &from[16 * k + 1..16 * k + 17]);
                let v = (u64x2::from_bytes(x) >> down | u64x2::from_bytes(y) << up).to_bytes();
                v.store_slice(&mut to[16 * k..16 * k + 16]);
                largest = largest.max(v);
            }
            largest.simd_eq(0xFF).any_true()
        }
        #[inline(always)]
        fn call<R>(self, f: impl FnOnce() -> R) -> R {
            self.0.vectorize(f)
        }
    }
}
#[cfg(feature = "simd")]
pub(crate) use vector::Vector;

#[cfg(all(test, feature = "simd"))]
mod tests {
    extern crate std;
    use super::{Halves, Lanes, Plain, Vector};

    /// Many small numbers, zeros and numbers with one bit.
    struct Numbers(u32);

    impl Numbers {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            match self.0 >> 28 {
                0 => 0,
                1 => 1 << (self.0 & 31),
                2 => u32::MAX,
                3..=7 => self.0 & 0x3FFF,
                _ => self.0,
            }
        }

        fn four(&mut self) -> [u32; 4] {
            [self.next(), self.next(), self.next(), self.next()]
        }
    }

    /// The operations with limits, which only the decoder uses.
    fn within_limits<L: Lanes>(l: L, numbers: &mut Numbers) {
        let by = numbers.next() % 32;
        let small = numbers.four().map(|a| a & ((1 << by) - 1));
        let bits = numbers.four();
        let mask = Plain.not_zero(bits.map(|a| a & 0x100));
        let known = Plain.and(bits.map(|a| a & 1), mask);
        let width = Plain.and(known.map(|k| 2 - k), mask);

        let top = l.power(by);
        assert_eq!(l.to_array(top)[0], 1 << by);
        let got = l.low_bits(l.array(mask), l.array(width), by, top);
        for (got, (width, mask)) in l.to_array(got).into_iter().zip(width.into_iter().zip(mask)) {
            let want = if mask == 0 {
                0
            } else {
                (u64::from(width) << by) - 1
            };
            assert_eq!(u64::from(got), want);
        }
        let got = l.to_array(l.add_raised(l.array(small), l.array(known), by, top));
        assert_eq!(got, std::array::from_fn(|i| small[i] + (known[i] << by)));
        let half = small.map(|a| a / 2);
        let got = l.add_free(l.array(half), l.array(half));
        assert_eq!(l.to_array(got), half.map(|a| 2 * a));
        let up = 32 - by.max(1);
        let got = l.shl_all(l.array(small), l.distance(up));
        assert_eq!(l.to_array(got), small.map(|a| a << up));
    }

    /// The operations on lanes give the same as in plain Rust.
    fn lanes<L: Lanes>(l: L, numbers: &mut Numbers) {
        let (a, b, small) = (
            numbers.four(),
            numbers.four(),
            numbers.four().map(|n| n % 32),
        );
        let (va, vb) = (l.array(a), l.array(b));
        let same = |v, want: [u32; 4]| assert_eq!(l.to_array(v), want, "{a:x?} {b:x?}");
        same(l.splat(a[0]), Plain.splat(a[0]));
        let halves = Plain.to_halves(a);
        assert_eq!(l.to_halves(va), halves);
        same(l.halves(halves[0], halves[1]), a);
        same(l.and(va, vb), Plain.and(a, b));
        same(l.or(va, vb), Plain.or(a, b));
        same(l.xor(va, vb), Plain.xor(a, b));
        same(l.add(va, vb), Plain.add(a, b));
        same(l.sub(va, vb), Plain.sub(a, b));
        same(l.shl::<31>(va), Plain.shl::<31>(a));
        same(l.shr::<1>(va), Plain.shr::<1>(a));
        same(l.shr_by(va, l.array(small)), Plain.shr_by(a, small));
        same(l.not_zero(va), Plain.not_zero(a));
        assert_eq!(l.largest(va), Plain.largest(a));
        for with in [0, a[0], Plain.largest(a), b[1]] {
            same(l.same_top(va, with), Plain.same_top(a, with));
            let has_top = |n: u32| n != 0 && n.leading_zeros() == with.leading_zeros();
            let want = a.map(|n| if has_top(n) { u32::MAX } else { 0 });
            assert_eq!(Plain.same_top(a, with), want);
        }
        let masks = [a, b, small, a.map(|n| n << 9)].map(|m| Plain.not_zero(m));
        assert_eq!(l.flags(masks.map(|m| l.array(m))), Plain.flags(masks));
        let (low, high) = l.zip(va, vb);
        assert_eq!((l.to_array(low), l.to_array(high)), Plain.zip(a, b));
        let (even, odd) = l.unzip(va, vb);
        assert_eq!((l.to_array(even), l.to_array(odd)), Plain.unzip(a, b));
        same(l.after(va, vb), Plain.after(a, b));
        same(l.scale(va, l.factor(0.3)), Plain.scale(a, 0.3));
        let (mut to, mut want) = ([0; 4], [0; 4]);
        l.store(va, &mut to);
        Plain.store(a, &mut want);
        assert_eq!(to, want);
        let (mut to, mut want) = ([0.0; 4], [0.0; 4]);
        l.store_f32(l.array(small), &mut to);
        Plain.store_f32(small, &mut want);
        assert_eq!(to.map(f32::to_bits), want.map(f32::to_bits));
    }

    /// The operations on 32 bytes give the same as in plain Rust, and what they should.
    fn blocks<L: Lanes>(l: L, numbers: &mut Numbers) {
        let mut from = [0; 33];
        for four in from.chunks_mut(4) {
            four.copy_from_slice(&numbers.next().to_le_bytes()[..four.len()]);
        }
        if numbers.next().is_multiple_of(3) {
            from[numbers.next() as usize % 33] = 0xFF;
            from[numbers.next() as usize % 33] = 0xFF;
        }
        for shift in 0..8 {
            let (mut to, mut want) = ([0; 32], [0; 32]);
            let found = Plain.shift_block(&from, shift, &mut want);
            assert_eq!(l.shift_block(&from, shift, &mut to), found);
            assert_eq!(to, want);
            let word = u16::from_le_bytes([from[4], from[5]]);
            assert_eq!(want[4], (word << shift >> 8) as u8);
            let found = Plain.unaligned_block(&from, shift, &mut want);
            assert_eq!(l.unaligned_block(&from, shift, &mut to), found);
            assert_eq!(to, want);
            assert_eq!(found, want.contains(&0xFF));
            assert_eq!(want[4], (word >> shift) as u8);
        }
    }

    fn compare<S: fearless_simd::Simd>(simd: S) {
        let mut numbers = Numbers(0x9E37_79B9);
        for _ in 0..3000 {
            within_limits(Vector(simd), &mut numbers);
            within_limits(Plain, &mut numbers);
            within_limits(Halves, &mut numbers);
            lanes(Vector(simd), &mut numbers);
            lanes(Halves, &mut numbers);
            blocks(Vector(simd), &mut numbers);
            // Both ways to get flags, whatever CPU this is.
            let vector = Vector(simd);
            let masks = [(); 4].map(|()| Plain.not_zero(numbers.four().map(|n| n & 0x101)));
            let vectors = masks.map(|m| vector.array(m));
            assert_eq!(vector.flags_by_bitmask(vectors), Plain.flags(masks));
            assert_eq!(vector.flags_by_sum(vectors), Plain.flags(masks));
        }
    }

    #[test]
    fn all_lanes_agree() {
        use fearless_simd::{dispatch, Level};
        for level in [Level::baseline(), Level::new()] {
            dispatch!(level, simd => compare(simd));
        }
    }
}
