// SPDX-License-Identifier: MIT OR Apache-2.0

//! `corpus/conformance/scaled_matrix.py` encodes each case with libjpeg-turbo
//! 3.1.4.1 `cjpeg` and records `djpeg -dct int -scale 1/N` output for N = 1,
//! 2, 4, 8 (default fancy upsampling, as `OpenSlide` uses it). The cases cover
//! every chroma layout libjpeg-turbo decodes differently at reduced scale,
//! chroma at most two samples wide, restart intervals, progressive scans,
//! multi-scan sequential coding, 12-bit precision, and Adobe CMYK/YCCK
//! (sources from the generator's own encoder, recoded with `jpegtran`;
//! `djpeg` writes them as RGB).

const CASES_TSV: &str = include_str!("../fixtures/scaled_matrix/cases.tsv");
const DATA: &[u8] = include_bytes!("../fixtures/scaled_matrix/data.bin");

pub const SCALED_MATRIX_DENOMINATORS: [u32; 4] = [1, 2, 4, 8];

#[derive(Clone, Copy, Debug)]
pub struct ScaledMatrixCase {
    pub name: &'static str,
    /// `gray`, `444`, `422`, `440`, `420`, `411`, `410` or `1x4` (luma
    /// sampling; chroma is 1x1), or a four-component layout: `cmyk444`,
    /// `cmyk420` (C at 2x2), `ycck444`, or `ycck420` (Y and K at 2x2).
    pub layout: &'static str,
    /// `baseline`, `restart` (one-MCU interval), `progressive`, `extended`
    /// (12-bit sequential), or `multiscan` (sequential with the components
    /// split across scans).
    pub coding: &'static str,
    pub precision: u8,
    pub width: u32,
    pub height: u32,
    pub jpeg: &'static [u8],
    references: [&'static [u8]; 4],
}

impl ScaledMatrixCase {
    pub fn is_gray(&self) -> bool {
        self.layout == "gray"
    }

    pub fn channels(&self) -> usize {
        if self.is_gray() {
            1
        } else {
            3
        }
    }

    /// Rounded up as libjpeg does.
    pub fn scaled_dimensions(&self, denominator: u32) -> (u32, u32) {
        (
            self.width.div_ceil(denominator),
            self.height.div_ceil(denominator),
        )
    }

    /// `djpeg -scale 1/denominator` output without its PNM header: 8-bit
    /// samples, or big-endian 16-bit samples for 12-bit cases.
    ///
    /// # Panics
    ///
    /// Panics if `denominator` is not 1, 2, 4 or 8.
    pub fn reference(&self, denominator: u32) -> &'static [u8] {
        let index = SCALED_MATRIX_DENOMINATORS
            .iter()
            .position(|&d| d == denominator)
            .expect("scaled matrix references cover 1/1, 1/2, 1/4 and 1/8");
        self.references[index]
    }

    /// # Panics
    ///
    /// Panics if `denominator` is unsupported or the case is 8-bit.
    pub fn reference_u16(&self, denominator: u32) -> Vec<u16> {
        assert!(self.precision > 8, "{} is an 8-bit case", self.name);
        self.reference(denominator)
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u16::from_be_bytes([pair[0], pair[1]]))
            .collect()
    }
}

fn slice(field: &str) -> &'static [u8] {
    let (offset, len) = field
        .split_once(':')
        .expect("scaled matrix slices are offset:length");
    let offset: usize = offset.parse().expect("scaled matrix offset");
    let len: usize = len.parse().expect("scaled matrix length");
    &DATA[offset..offset + len]
}

/// # Panics
///
/// Panics if the committed manifest is malformed.
pub fn scaled_matrix_cases() -> Vec<ScaledMatrixCase> {
    CASES_TSV
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| {
            let fields: Vec<&'static str> = line.split('\t').collect();
            assert_eq!(fields.len(), 11, "scaled matrix row: {line}");
            ScaledMatrixCase {
                name: fields[0],
                layout: fields[1],
                coding: fields[2],
                precision: fields[3].parse().expect("precision"),
                width: fields[4].parse().expect("width"),
                height: fields[5].parse().expect("height"),
                jpeg: slice(fields[6]),
                references: [
                    slice(fields[7]),
                    slice(fields[8]),
                    slice(fields[9]),
                    slice(fields[10]),
                ],
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{scaled_matrix_cases, SCALED_MATRIX_DENOMINATORS};

    #[test]
    fn every_reference_has_the_scaled_geometry() {
        let cases = scaled_matrix_cases();
        assert_eq!(cases.len(), 322);
        for case in cases {
            assert_eq!(&case.jpeg[..2], &[0xFF, 0xD8], "{}", case.name);
            let bytes_per_sample = if case.precision > 8 { 2 } else { 1 };
            for denominator in SCALED_MATRIX_DENOMINATORS {
                let (w, h) = case.scaled_dimensions(denominator);
                assert_eq!(
                    case.reference(denominator).len(),
                    w as usize * h as usize * case.channels() * bytes_per_sample,
                    "{} 1/{denominator}",
                    case.name
                );
            }
        }
    }
}
