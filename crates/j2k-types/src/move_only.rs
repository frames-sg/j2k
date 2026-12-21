// SPDX-License-Identifier: MIT OR Apache-2.0

//! Compile-time assertions for owner types that must not implement `Clone`.

#[doc(hidden)]
pub trait AmbiguousIfClone<Marker> {}

impl<T: ?Sized> AmbiguousIfClone<()> for T {}

#[doc(hidden)]
pub struct CloneMarker;

impl<T: Clone> AmbiguousIfClone<CloneMarker> for T {}

#[doc(hidden)]
pub struct RequireUnambiguous<T: ?Sized + AmbiguousIfClone<Marker>, Marker>(
    core::marker::PhantomData<(*const T, Marker)>,
);

#[doc(hidden)]
#[macro_export]
macro_rules! assert_move_only {
    ($($ty:ty),* $(,)?) => {
        $(
            const _: () = {
                let _: Option<$crate::move_only::RequireUnambiguous<$ty, _>> = None;
            };
        )*
    };
}

pub use assert_move_only;
