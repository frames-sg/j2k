// SPDX-License-Identifier: MIT OR Apache-2.0

//! Colour conversions and the 8-bit output of a JPEG 2000 decoder.
//!
//! [`rgb_from_sycc`] and [`icc_from_lab`] convert three planes in place. `pack_1` to `pack_4`
//! turn planes of 8 bits into interleaved bytes, [`pack_3_block`] does that for eight pixels
//! within another loop, and [`pack_window`] handles any number of planes, any precision and a
//! part of the image. [`decide`] finds the colour space of an image.
//!
//! No function chooses an instruction set. With the `simd` feature they take a `fearless_simd`
//! token and are inlined into the caller, which has to be a function that was dispatched for that
//! token. Call them directly inside the closure of `dispatch!`; a closure or function in between
//! has to be `#[inline(always)]` as well. Without the feature the token is the one of
//! [`crate::math`].

#[expect(
    clippy::inline_always,
    reason = "vector code belongs into the caller's dispatched function"
)]
mod kernels;
mod space;

pub(crate) use kernels::bytes::to_byte;
pub(crate) use kernels::lab::{icc_from_lab, LabAxis, LabParameters};
#[cfg(test)]
pub(crate) use kernels::pack::pack_1;
#[cfg(test)]
pub(crate) use kernels::pack::pack_2;
pub(crate) use kernels::pack::pack_3;
#[cfg(any(
    test,
    all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64"))
))]
pub(crate) use kernels::pack::pack_3_block;
#[cfg(test)]
pub(crate) use kernels::pack::pack_4;
pub(crate) use kernels::sycc::rgb_from_sycc;
pub(crate) use kernels::window::{pack_window, Plane, Window};
#[cfg(test)]
pub(crate) use space::Decision;
#[cfg(test)]
pub(crate) use space::SpaceError;
pub(crate) use space::{decide, Definitions, Enumerated, Header, Palette, Space, Specification};

/// Why nothing was done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub(crate) enum Error {
    /// The bit depth of the image is out of range.
    BitDepth,
    /// The precision of a plane is out of range.
    Precision,
    /// The planes are not equally long.
    LengthMismatch,
    /// There are no planes, or too many.
    PlaneCount,
    /// A row of the window is not within a row of the planes.
    InvalidWindow,
    /// The planes end before the window does.
    PlaneTooShort,
    /// The output has no room for all bytes.
    OutputTooShort,
}

#[cfg(test)]
mod tests;
