// SPDX-License-Identifier: MIT OR Apache-2.0

//! QCD and QCC: Tables A.27 to A.31, and Equation (E-5).

use crate::headers::segments::{
    Qcc, Qcd, Quantization, QuantizationStyle, SegmentError, StepSize, SubBand,
};
use crate::headers::View;
use std::prelude::rust_2021::*;
use std::vec;

use crate::headers::tests::support::{hex, whole};

fn steps(quantization: Quantization<'_>) -> Vec<(u8, u16)> {
    let pair = |step: StepSize| (step.exponent, step.mantissa);
    quantization.steps().iter().map(pair).collect()
}

fn step(exponent: u8, mantissa: u16) -> StepSize {
    StepSize { exponent, mantissa }
}

#[test]
fn no_quantization() {
    let mut bytes = hex("0007 40  48 50 57 F8");
    let qcd = whole(&mut bytes, SegmentError::Qcd, Qcd::parse).quantization;
    assert_eq!(qcd.style(), QuantizationStyle::None);
    assert_eq!(qcd.guard_bits(), 2);
    assert_eq!(steps(qcd), [(9, 0), (10, 0), (10, 0), (31, 0)]);
}

#[test]
fn derived() {
    let mut bytes = hex("0005 21  6F12");
    let qcd = whole(&mut bytes, SegmentError::Qcd, Qcd::parse).quantization;
    assert_eq!(qcd.style(), QuantizationStyle::Derived);
    assert_eq!(qcd.guard_bits(), 1);
    assert_eq!(steps(qcd), [(13, 0x712)]);
}

#[test]
fn expounded() {
    let mut bytes = hex("000B E2  0800 07FF FFFF 8001");
    let qcd = whole(&mut bytes, SegmentError::Qcd, Qcd::parse).quantization;
    assert_eq!(qcd.style(), QuantizationStyle::Expounded);
    assert_eq!(qcd.guard_bits(), 7);
    assert_eq!(steps(qcd), [(1, 0), (0, 2047), (31, 2047), (16, 1)]);
}

#[test]
fn styles() {
    for byte in 0..=255_u8 {
        let bytes = [&[0, 5, byte], &[0x48, 0x50][..]].concat();
        let found = Qcd::parse(&bytes);
        if byte % 32 > 2 {
            assert_eq!(found, Err(SegmentError::Qcd));
        } else {
            let quantization = found.unwrap().segment.quantization;
            assert_eq!(quantization.guard_bits(), byte / 32);
        }
    }
}

/// The error or the bytes used and the number of steps, for a length and a
/// style in front of plenty of data.
fn with_length(length: u16, style: u8) -> Result<(usize, usize), SegmentError> {
    let mut bytes = length.to_be_bytes().to_vec();
    bytes.push(style);
    bytes.extend([0x48; 20]);
    let parsed = Qcd::parse(&bytes)?;
    Ok((parsed.used, parsed.segment.quantization.steps().len()))
}

#[test]
fn qcd_length_gives_the_number_of_steps() {
    for style in 0..=2 {
        for length in 0..=2 {
            assert_eq!(with_length(length, style), Err(SegmentError::Qcd));
        }
    }
    assert_eq!(with_length(3, 0), Ok((3, 0)));
    assert_eq!(with_length(4, 0), Ok((4, 1)));
    assert_eq!(with_length(23, 0), Ok((23, 20)));
    assert_eq!(with_length(24, 0), Err(SegmentError::Qcd));
    // Derived step sizes are one, whatever the length.
    assert_eq!(with_length(3, 1), Ok((5, 1)));
    assert_eq!(with_length(5, 1), Ok((5, 1)));
    assert_eq!(with_length(0xFFFF, 1), Ok((5, 1)));
    // A last odd byte is not read.
    assert_eq!(with_length(3, 2), Ok((3, 0)));
    assert_eq!(with_length(4, 2), Ok((3, 0)));
    assert_eq!(with_length(5, 2), Ok((5, 1)));
    assert_eq!(with_length(6, 2), Ok((5, 1)));
    assert_eq!(with_length(24, 2), Ok((23, 10)));
    assert_eq!(with_length(25, 2), Err(SegmentError::Qcd));
}

#[test]
fn the_odd_last_byte_can_be_missing() {
    let bytes = hex("0006 22 4801");
    assert_eq!(Qcd::parse(&bytes).unwrap().used, 5);
}

#[test]
fn qcc_with_both_index_sizes() {
    let mut short = hex("0006 05 40  48 50");
    let qcc = whole(&mut short, SegmentError::Qcc, |bytes| Qcc::parse(bytes, 6));
    assert_eq!(qcc.component, 5);
    assert_eq!(steps(qcc.quantization), [(9, 0), (10, 0)]);

    let mut long = hex("0009 0100 42  4801 5002");
    let qcc = whole(&mut long, SegmentError::Qcc, |bytes| Qcc::parse(bytes, 257));
    assert_eq!(qcc.component, 256);
    assert_eq!(steps(qcc.quantization), [(9, 1), (10, 2)]);
}

#[test]
fn qcc_component_and_length_limits() {
    let parse = |text: &str, component_count| {
        let bytes = hex(text);
        Qcc::parse(&bytes, component_count).map(|qcc| qcc.used)
    };
    let fault = Err(SegmentError::Qcc);
    assert_eq!(parse("0005 05 40 48", 6), Ok(5));
    assert_eq!(parse("0005 05 40 48", 5), fault);
    assert_eq!(parse("0006 0100 40 48", 257), Ok(6));
    assert_eq!(parse("0006 0101 40 48", 257), fault);
    // The length must cover the index and the style.
    assert_eq!(parse("0004 05 40 48", 6), Ok(4));
    assert_eq!(parse("0003 05 40 48", 6), fault);
    assert_eq!(parse("0005 0100 40 48", 257), Ok(5));
    assert_eq!(parse("0004 0100 40 48", 257), fault);
    assert_eq!(parse("0004 05 41 4801", 6), Ok(6));
    assert_eq!(parse("0003 05 41 4801", 6), fault);
}

/// A QCD segment with these step sizes.
fn qcd(style: u8, step_bytes: &[u8]) -> Vec<u8> {
    let length = u16::try_from(3 + step_bytes.len()).unwrap();
    [&length.to_be_bytes()[..], &[style], step_bytes].concat()
}

/// The step size of a sub-band, looked up in the segment. A copy of the steps
/// must give the same.
fn look_up(
    quantization: Quantization<'_>,
    band: SubBand,
    levels: u8,
) -> Result<StepSize, SegmentError> {
    let (style, steps) = (quantization.style(), quantization.steps());
    let copy: Vec<_> = steps.iter().collect();
    let found = style.step(band, levels, |index| steps.get(index));
    let in_copy = style.step(band, levels, |index| copy.get(index).copied());
    assert_eq!(found, in_copy);
    found
}

fn quantization(bytes: &[u8]) -> Quantization<'_> {
    Qcd::parse(bytes).unwrap().segment.quantization
}

#[test]
fn check_against_the_levels() {
    use SegmentError::{NoSteps, TooFewSteps};
    for (style, size) in [(0, 1), (2, 2)] {
        let check = |count: usize, levels| {
            let bytes = qcd(style, &vec![0x48; count * size]);
            let steps = quantization(&bytes);
            steps.style().check_levels(steps.steps().len(), levels)
        };
        assert_eq!(check(0, 0), Err(NoSteps));
        assert_eq!(check(0, 32), Err(NoSteps));
        assert_eq!(check(1, 0), Ok(()));
        assert_eq!(check(1, 1), Err(TooFewSteps));
        assert_eq!(check(3, 1), Err(TooFewSteps));
        assert_eq!(check(4, 1), Ok(()));
        assert_eq!(check(96, 32), Err(TooFewSteps));
        assert_eq!(check(97, 32), Ok(()));
        assert_eq!(check(97, 5), Ok(()));
    }
    let derived = QuantizationStyle::Derived;
    assert_eq!(derived.check_levels(0, 0), Err(NoSteps));
    assert_eq!(derived.check_levels(1, 32), Ok(()));
}

#[test]
fn signalled_steps_by_sub_band() {
    // Entry i has the exponent i.
    let steps: Vec<u8> = (0..7).map(|exponent| exponent << 3).collect();
    let bytes = qcd(0, &steps);
    let quantization = quantization(&bytes);
    let missing = Err(SegmentError::MissingStep);
    for (band, expected) in [
        (SubBand::Ll, Ok(step(0, 0))),
        (SubBand::Hl(0), missing),
        (SubBand::Lh(0), missing),
        (SubBand::Hh(0), missing),
        (SubBand::Hl(1), Ok(step(1, 0))),
        (SubBand::Lh(1), Ok(step(2, 0))),
        (SubBand::Hh(1), Ok(step(3, 0))),
        (SubBand::Hl(2), Ok(step(4, 0))),
        (SubBand::Lh(2), Ok(step(5, 0))),
        (SubBand::Hh(2), Ok(step(6, 0))),
        (SubBand::Hl(3), missing),
        (SubBand::Hh(255), missing),
    ] {
        assert_eq!(look_up(quantization, band, 2), expected, "{band:?}");
    }
}

#[test]
fn derived_steps_by_sub_band() {
    // The exponent 13 and the mantissa 0x712 with 5 levels: 13 - 5 + nb.
    let bytes = qcd(1, &[0x6F, 0x12]);
    let quantization = quantization(&bytes);
    for (resolution, exponent) in [(1, 13), (2, 12), (3, 11), (4, 10), (5, 9)] {
        for band in [SubBand::Hl, SubBand::Lh, SubBand::Hh] {
            let expected = Ok(step(exponent, 0x712));
            assert_eq!(look_up(quantization, band(resolution), 5), expected);
        }
    }
    assert_eq!(look_up(quantization, SubBand::Ll, 5), Ok(step(13, 0x712)));
    let missing = Err(SegmentError::MissingStep);
    assert_eq!(look_up(quantization, SubBand::Hl(0), 5), missing);
    assert_eq!(look_up(quantization, SubBand::Hl(6), 5), missing);
    assert_eq!(look_up(quantization, SubBand::Hh(1), 0), missing);
    assert_eq!(look_up(quantization, SubBand::Ll, 0), Ok(step(13, 0x712)));
}

#[test]
fn no_steps_to_look_up() {
    for style in [QuantizationStyle::None, QuantizationStyle::Derived] {
        let found = style.step(SubBand::Ll, 0, |_| None);
        assert_eq!(found, Err(SegmentError::MissingStep));
    }
}

#[test]
fn derived_exponent_must_reach_the_levels() {
    let bytes = qcd(1, &[5 << 3, 0]);
    let quantization = quantization(&bytes);
    assert_eq!(look_up(quantization, SubBand::Ll, 5), Ok(step(5, 0)));
    assert_eq!(look_up(quantization, SubBand::Hh(5), 5), Ok(step(1, 0)));
    // Here 5 - 6 + 6 would not be negative, but the description refuses it.
    let error = Err(SegmentError::DerivedExponent);
    assert_eq!(look_up(quantization, SubBand::Ll, 6), error);
    assert_eq!(look_up(quantization, SubBand::Hl(6), 6), error);
    assert_eq!(look_up(quantization, SubBand::Hl(255), 255), error);
}
