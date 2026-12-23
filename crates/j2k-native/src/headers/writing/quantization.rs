// SPDX-License-Identifier: MIT OR Apache-2.0

//! Quantization: the segments QCD (T.800 A.6.4) and QCC (A.6.5).

use super::{ComponentIndex, Contents, Fields, WriteError};
use crate::headers::segments::{QuantizationStyle, StepSize};

/// Quantization default (Table A.27).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Qcd<I> {
    /// `Sqcd` and `SPqcd`.
    pub(crate) quantization: Quantization<I>,
}

impl<I: IntoIterator<Item = Step> + Clone> Contents for Qcd<I> {
    const MARKER: [u8; 2] = [0xFF, 0x5C];

    fn parameters(&self, out: &mut Fields<impl FnMut(&[u8])>) -> Result<(), WriteError> {
        self.quantization.put(out)
    }
}

/// Quantization of one component (Table A.31).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Qcc<I> {
    /// `Cqcc`.
    pub(crate) component: ComponentIndex,
    /// `Sqcc` and `SPqcc`.
    pub(crate) quantization: Quantization<I>,
}

impl<I: IntoIterator<Item = Step> + Clone> Contents for Qcc<I> {
    const MARKER: [u8; 2] = [0xFF, 0x5D];

    fn parameters(&self, out: &mut Fields<impl FnMut(&[u8])>) -> Result<(), WriteError> {
        self.component.put(out)?;
        self.quantization.put(out)
    }
}

/// The step sizes of a component and how they are given (Table A.28).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Quantization<I> {
    /// How the step sizes are given.
    pub(crate) style: QuantizationStyle,
    /// The number of guard bits, 0 to 7.
    pub(crate) guard_bits: u8,
    /// The step sizes in the order of clause F.3.1; exactly one if they are
    /// derived.
    pub(crate) steps: I,
}

impl<I: IntoIterator<Item = Step> + Clone> Quantization<I> {
    fn put(&self, out: &mut Fields<impl FnMut(&[u8])>) -> Result<(), WriteError> {
        if self.guard_bits > 7 {
            return Err(WriteError::GuardBits);
        }
        if self.style == QuantizationStyle::Derived && self.steps_up_to_2() != 1 {
            return Err(WriteError::DerivedSteps);
        }
        out.u8(self.guard_bits << 5 | self.style as u8)?;
        for step in self.steps.clone() {
            match self.style {
                QuantizationStyle::None => out.u8(step.to_byte()?)?,
                QuantizationStyle::Derived | QuantizationStyle::Expounded => {
                    out.u16(step.to_word())?;
                }
            }
        }
        Ok(())
    }

    /// The number of step sizes, or 2 if there are more.
    fn steps_up_to_2(&self) -> usize {
        self.steps.clone().into_iter().take(2).count()
    }
}

/// The step size of a sub-band as an encoder computes it. Unlike a
/// [`StepSize`], which was read, it can have more bits than its field.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Step {
    /// The exponent. Without quantization it must be at most 31. Otherwise only
    /// the low five bits are written.
    pub(crate) exponent: u16,
    /// The mantissa. Only the low eleven bits are written, and nothing without
    /// quantization.
    pub(crate) mantissa: u16,
}

impl Step {
    /// Table A.29.
    fn to_byte(self) -> Result<u8, WriteError> {
        match u8::try_from(self.exponent) {
            Ok(exponent @ 0..=31) => Ok(exponent << 3),
            _ => Err(WriteError::StepExponent),
        }
    }

    /// Table A.30.
    const fn to_word(self) -> u16 {
        (self.exponent & 0x1F) << 11 | (self.mantissa & 0x07FF)
    }
}

impl From<StepSize> for Step {
    fn from(step: StepSize) -> Self {
        Self {
            exponent: step.exponent.into(),
            mantissa: step.mantissa,
        }
    }
}
