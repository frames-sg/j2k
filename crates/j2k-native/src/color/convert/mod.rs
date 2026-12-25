// SPDX-License-Identifier: MIT OR Apache-2.0

//! With SIMD enabled, call these kernels inside `dispatch!` so they inherit its
//! target features. Any intervening function or closure also needs
//! `#[inline(always)]`.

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub(crate) enum Error {
    /// The bit depth of the image is out of range.
    BitDepth,
    /// The precision of a plane is out of range.
    Precision,
    LengthMismatch,
    PlaneCount,
    /// A row of the window is not within a row of the planes.
    InvalidWindow,
    PlaneTooShort,
    OutputTooShort,
}

#[cfg(test)]
mod tests;
