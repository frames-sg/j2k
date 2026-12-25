// SPDX-License-Identifier: MIT OR Apache-2.0

//! T.800 Annex A. Sizing and writing traverse the same list, so cloned iterators
//! must yield identical items. Validation covers field widths and consistency
//! within each segment. The caller checks image geometry across segments.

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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum WriteError {
    TooLong,
    TooManyComponents,
    Depth,
    CapabilityWords,
    CodeBlockExponent,
    PrecinctExponent,
    GuardBits,
    StepExponent,
    DerivedSteps,
    ComponentIndex,
}

pub(crate) trait Segment {
    /// Includes the marker.
    #[cfg(test)]
    fn size(&self) -> Result<usize, WriteError>;

    /// A [`WriteError`] if the segment cannot be written. `out` is not called
    /// then.
    fn write(&self, out: impl FnMut(&[u8])) -> Result<(), WriteError>;
}

/// `parameters` is the only description of the contents. It runs once to
/// count the bytes, which gives the length field and finds every error, and
/// once more to write them.
trait Contents {
    /// The marker code (Table A.2).
    const MARKER: [u8; 2];

    /// Passes everything after the length field to `out`.
    fn parameters(&self, out: &mut Fields<impl FnMut(&[u8])>) -> Result<(), WriteError>;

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
