// SPDX-License-Identifier: MIT OR Apache-2.0

//! Writing marker segments (T.800 Annex A), the counterpart of
//! [`segments`](crate::headers::segments).
//!
//! Every segment is a small value with public fields. Bring [`Segment`] into
//! scope to ask for its size or to write it. A list is anything that can be
//! cloned and iterated: an array, `slice.iter().copied()`, or the iterator of a
//! [`View`](crate::headers::View). It must give the same items every time.
//!
//! An error means that a value does not fit its field or that the segment
//! contradicts itself. Whether the values make sense together, for example
//! whether the tiles cover the image, is not checked.

mod coding;
mod delimiting;
mod fixed;
mod quantization;
mod region;

pub(crate) use coding::Cod;
pub(crate) use delimiting::{Delimiter, Tlm};
pub(crate) use fixed::{Cap, Siz};
pub(crate) use quantization::{Qcc, Qcd, Quantization, Step};
pub(crate) use region::{ComponentIndex, Rgn};

/// Why a segment cannot be written.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum WriteError {
    /// The segment is longer than its 16-bit length field can say.
    TooLong,
    /// SIZ: more than 16384 components.
    TooManyComponents,
    /// SIZ: a depth outside 1 to 38 bits.
    Depth,
    /// CAP: not one word for each bit that is set in `Pcap`.
    CapabilityWords,
    /// COD: a code-block exponent below 2.
    CodeBlockExponent,
    /// COD: a precinct exponent above 15.
    PrecinctExponent,
    /// QCD or QCC: more than 7 guard bits.
    GuardBits,
    /// QCD or QCC without quantization: an exponent above 31.
    StepExponent,
    /// QCD or QCC with derived step sizes: not exactly one step size.
    DerivedSteps,
    /// QCC or RGN: the component does not exist.
    ComponentIndex,
}

/// Something that can be written to a codestream: a [`Delimiter`], a segment of
/// this module or a [`Sot`](crate::headers::segments::Sot).
pub(crate) trait Segment {
    /// The number of bytes that [`write`](Self::write) gives, with the marker.
    ///
    /// # Errors
    ///
    /// The same as for [`write`](Self::write).
    #[cfg(test)]
    fn size(&self) -> Result<usize, WriteError>;

    /// Passes the bytes to `out` in order, in pieces, from the marker on.
    ///
    /// # Errors
    ///
    /// A [`WriteError`] if the segment cannot be written. `out` is not called
    /// then.
    fn write(&self, out: impl FnMut(&[u8])) -> Result<(), WriteError>;
}

/// A segment with a length field.
///
/// `parameters` is the only description of the contents. It runs once to count
/// the bytes, which gives the length field and finds every error, and once more
/// to write them.
trait Contents {
    /// The marker code (Table A.2).
    const MARKER: [u8; 2];

    /// Passes everything after the length field to `out`.
    fn parameters(&self, out: &mut Fields<impl FnMut(&[u8])>) -> Result<(), WriteError>;

    /// The value of the length field.
    fn length(&self) -> Result<u16, WriteError> {
        let mut counter = Fields::new(|_: &[u8]| {});
        self.parameters(&mut counter)?;
        Ok(counter.length)
    }
}

impl<T: Contents> Segment for T {
    #[cfg(test)]
    fn size(&self) -> Result<usize, WriteError> {
        Ok(T::MARKER.len() + usize::from(self.length()?))
    }

    fn write(&self, mut out: impl FnMut(&[u8])) -> Result<(), WriteError> {
        let length = self.length()?;
        out(&T::MARKER);
        out(&length.to_be_bytes());
        self.parameters(&mut Fields::new(out))
    }
}

/// Passes fields on as long as the length field can count them.
struct Fields<F> {
    out: F,
    /// The value that the length field needs so far. It counts itself.
    length: u16,
}

impl<F: FnMut(&[u8])> Fields<F> {
    const fn new(out: F) -> Self {
        Self { out, length: 2 }
    }

    fn put<const N: usize>(&mut self, field: [u8; N]) -> Result<(), WriteError> {
        self.length = u16::try_from(N)
            .ok()
            .and_then(|size| self.length.checked_add(size))
            .ok_or(WriteError::TooLong)?;
        (self.out)(&field);
        Ok(())
    }

    fn u8(&mut self, field: u8) -> Result<(), WriteError> {
        self.put([field])
    }

    fn u16(&mut self, field: u16) -> Result<(), WriteError> {
        self.put(field.to_be_bytes())
    }

    fn u32(&mut self, field: u32) -> Result<(), WriteError> {
        self.put(field.to_be_bytes())
    }
}
