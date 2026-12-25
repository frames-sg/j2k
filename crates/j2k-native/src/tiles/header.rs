// SPDX-License-Identifier: MIT OR Apache-2.0

//! Fields of a packet header (B.10.4 to B.10.7).
//!
//! The caller provides the bits, already without the stuffed ones (B.10.1), as
//! [`HeaderBits`] and the tag trees (B.10.2) as [`TagTree`].
//!
//! `read_code_block` reads everything about one code-block up to its Lblock.
//! Then follows one `read_length` for each codeword segment (B.10.8); how the
//! coding passes are split into segments is up to the caller. All functions stop
//! at the first field that fails and read nothing behind it.

use core::num::NonZeroU8;

/// The value of Lblock before the first packet of a code-block (B.10.7.1).
#[cfg(test)]
pub(crate) const LBLOCK_START: u32 = 3;

const MAX_LENGTH_BITS: u32 = 255;

pub(crate) trait HeaderBits {
    /// The next `count` bits, 0 to 32, as a number with the first bit as its
    /// most significant one. `None` if fewer are left.
    fn bits(&mut self, count: u32) -> Option<u32>;
}

pub(crate) trait TagTree {
    /// Reads as much as it takes to know whether the leaf in `column` and `row`
    /// is less than `threshold`. `Some(Some(value))` if it is, `Some(None)` if it
    /// is not, and `None` if the bits end before.
    #[expect(
        clippy::option_option,
        reason = "the outer one is the end of the bits, for the `?` of the callers"
    )]
    fn below<B: HeaderBits>(
        &mut self,
        column: u32,
        row: u32,
        threshold: u32,
        bits: &mut B,
    ) -> Option<Option<u32>>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum HeaderError {
    EndOfData,
    ZeroBitPlanes,
    Lblock,
    LengthBits,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CodeBlockState {
    pub(crate) zero_bit_planes: Option<u8>,
    pub(crate) lblock: u32,
}

#[cfg(test)]
impl Default for CodeBlockState {
    fn default() -> Self {
        Self {
            zero_bit_planes: None,
            lblock: LBLOCK_START,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CodeBlockPlace {
    pub(crate) layer: u8,
    pub(crate) column: u32,
    pub(crate) row: u32,
}

/// Reads the fields of one code-block up to and including the increase of
/// Lblock, in the order of B.10.8.
/// `state` changes only if all fields could be read.
#[cfg(test)]
pub(crate) fn read_code_block(
    state: &mut CodeBlockState,
    place: CodeBlockPlace,
    inclusion: &mut impl TagTree,
    zero_bit_planes: &mut impl TagTree,
    bits: &mut impl HeaderBits,
) -> Result<Option<NonZeroU8>, HeaderError> {
    let included = match state.zero_bit_planes {
        Some(_) => read_included_again(bits)?,
        None => read_first_inclusion(inclusion, place, bits)?,
    };
    if !included {
        return Ok(None);
    }
    let planes = match state.zero_bit_planes {
        Some(planes) => planes,
        None => read_zero_bit_planes(zero_bit_planes, place, bits)?,
    };
    let passes = read_coding_passes(bits)?;
    let lblock = read_lblock(state.lblock, bits)?;
    *state = CodeBlockState {
        zero_bit_planes: Some(planes),
        lblock,
    };
    Ok(Some(passes))
}

/// One bit (B.10.4).
pub(crate) fn read_included_again(bits: &mut impl HeaderBits) -> Result<bool, HeaderError> {
    Ok(read(bits, 1)? == 1)
}

/// Inclusion of a code-block that no earlier packet has included (B.10.4):
/// the tag tree holds the layer of its first inclusion.
pub(crate) fn read_first_inclusion(
    inclusion: &mut impl TagTree,
    place: CodeBlockPlace,
    bits: &mut impl HeaderBits,
) -> Result<bool, HeaderError> {
    let threshold = u32::from(place.layer) + 1;
    inclusion
        .below(place.column, place.row, threshold, bits)
        .map(|layer| layer.is_some())
        .ok_or(HeaderError::EndOfData)
}

/// The number of zero bit-planes (B.10.5), which the first packet with data
/// of a code-block has.
pub(crate) fn read_zero_bit_planes(
    tree: &mut impl TagTree,
    place: CodeBlockPlace,
    bits: &mut impl HeaderBits,
) -> Result<u8, HeaderError> {
    let threshold = u32::from(u8::MAX) + 1;
    tree.below(place.column, place.row, threshold, bits)
        .ok_or(HeaderError::EndOfData)?
        .and_then(|planes| u8::try_from(planes).ok())
        .ok_or(HeaderError::ZeroBitPlanes)
}

/// 1 to 164 (Table B.4).
pub(crate) fn read_coding_passes(bits: &mut impl HeaderBits) -> Result<NonZeroU8, HeaderError> {
    // Each row of the table that ends with a number: its bits, and the passes
    // for 0. The largest number, all ones, leads to the next row.
    let rows = [(1, 1), (1, 2), (2, 3), (5, 6), (7, 37)];
    let mut passes = 0;
    for (count, base) in rows {
        let number = read(bits, count)?;
        passes = number.saturating_add(base);
        if number != (1 << count) - 1 {
            break;
        }
    }
    // The table ends at 164, so neither of these can fail.
    let passes = u8::try_from(passes).unwrap_or(u8::MAX);
    Ok(NonZeroU8::new(passes).unwrap_or(NonZeroU8::MIN))
}

/// `lblock` increased by the number of ones before the next zero (B.10.7.1).
pub(crate) fn read_lblock(mut lblock: u32, bits: &mut impl HeaderBits) -> Result<u32, HeaderError> {
    while read(bits, 1)? == 1 {
        lblock = lblock.checked_add(1).ok_or(HeaderError::Lblock)?;
    }
    Ok(lblock)
}

/// Lblock + floor(log2(passes)) bits (Equation (B-19)). If these are more
/// than 32, the result is their last 32.
pub(crate) fn read_length(
    lblock: u32,
    passes: NonZeroU8,
    bits: &mut impl HeaderBits,
) -> Result<u32, HeaderError> {
    let mut left = lblock
        .checked_add(passes.ilog2())
        .filter(|&count| count <= MAX_LENGTH_BITS)
        .ok_or(HeaderError::LengthBits)?;
    while left > 32 {
        let ignored = (left - 32).min(32);
        read(bits, ignored)?;
        left -= ignored;
    }
    read(bits, left)
}

fn read(bits: &mut impl HeaderBits, count: u32) -> Result<u32, HeaderError> {
    bits.bits(count).ok_or(HeaderError::EndOfData)
}
