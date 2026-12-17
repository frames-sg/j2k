// SPDX-License-Identifier: MIT OR Apache-2.0

//! Parse a Start-of-Frame segment payload into header-level facts.
//!
//! SOF marker codes we accept:
//! - `FFC0` — SOF0 baseline sequential, 8-bit
//! - `FFC1` — SOF1 extended sequential, 8 or 12 bit
//! - `FFC2` — SOF2 progressive, 8 or 12 bit
//! - `FFC3` — SOF3 lossless (Annex H predictor)
//!
//! Anything else maps to `JpegError::UnsupportedSof` with a typed reason.

use crate::error::{JpegError, UnsupportedReason};
use crate::info::{SamplingFactors, SofKind};
use core::ops::{Deref, Index};

const MAX_FRAME_COMPONENTS: usize = 4;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct FrameComponentValues {
    entries: [u8; MAX_FRAME_COMPONENTS],
    len: u8,
}

impl FrameComponentValues {
    fn push(&mut self, value: u8) -> Result<(), JpegError> {
        let index = usize::from(self.len);
        let slot = self
            .entries
            .get_mut(index)
            .ok_or(JpegError::UnsupportedComponentCount {
                count: self.len.saturating_add(1),
            })?;
        *slot = value;
        self.len += 1;
        Ok(())
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        &self.entries[..usize::from(self.len)]
    }
}

impl Deref for FrameComponentValues {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl Index<usize> for FrameComponentValues {
    type Output = u8;

    fn index(&self, index: usize) -> &Self::Output {
        &self.as_slice()[index]
    }
}

#[derive(Debug)]
pub(crate) struct ParsedSof {
    pub(crate) sof_kind: SofKind,
    pub(crate) bit_depth: u8,
    pub(crate) width: u16,
    pub(crate) height: u16,
    pub(crate) sampling: SamplingFactors,
    pub(crate) component_ids: FrameComponentValues,
    /// Quantization-table id for each component (SOF3 ignores this; kept
    /// for baseline/extended/progressive).
    pub(crate) quant_table_ids: FrameComponentValues,
}

pub(crate) fn parse_sof(
    marker_code: u8,
    payload: &[u8],
    payload_offset: usize,
) -> Result<ParsedSof, JpegError> {
    let mut sof = parse_declared_sof(marker_code, payload, payload_offset, false)?;
    // A lone component fills the frame and codes one data unit per MCU
    // (T.81 A.2.2), whatever sampling factors the header declares.
    if sof.sampling.len() == 1 {
        sof.sampling = SamplingFactors::from_validated_components(&[(1, 1)]);
    }
    Ok(sof)
}

/// Read the declared sampling factors. Only TIFF tile preparation can
/// repair zero dimensions from the container.
#[expect(
    clippy::cast_possible_truncation,
    reason = "validated SOF component counts fit the JPEG component-count byte"
)]
pub(crate) fn parse_declared_sof(
    marker_code: u8,
    payload: &[u8],
    payload_offset: usize,
    allow_zero_dimensions: bool,
) -> Result<ParsedSof, JpegError> {
    if payload.len() < 8 {
        return Err(JpegError::Truncated {
            offset: payload_offset + payload.len(),
            expected: 8 - payload.len(),
        });
    }

    let precision = payload[0];
    let height = u16::from_be_bytes([payload[1], payload[2]]);
    let width = u16::from_be_bytes([payload[3], payload[4]]);
    let nf = payload[5];

    let expected_len = 6 + (nf as usize) * 3;
    if payload.len() < expected_len {
        return Err(JpegError::Truncated {
            offset: payload_offset + payload.len(),
            expected: expected_len - payload.len(),
        });
    }

    let sof_kind = match (marker_code, precision) {
        (0xC0, 8) => SofKind::Baseline8,
        (0xC1, 8) => SofKind::Extended8,
        (0xC1, 12) => SofKind::Extended12,
        (0xC2, 8) => SofKind::Progressive8,
        (0xC2, 12) => SofKind::Progressive12,
        (0xC3, 2..=16) => SofKind::Lossless,
        // Differential sequential, currently unsupported.
        (0xC5, _) => {
            return Err(JpegError::UnsupportedSof {
                marker: marker_code,
                reason: UnsupportedReason::DifferentialBaseline,
            });
        }
        // Hierarchical/differential progressive/lossless, currently unsupported.
        (0xC6 | 0xC7, _) => {
            return Err(JpegError::UnsupportedSof {
                marker: marker_code,
                reason: UnsupportedReason::Hierarchical,
            });
        }
        // Arithmetic
        (0xC9..=0xCB, _) => {
            return Err(JpegError::UnsupportedSof {
                marker: marker_code,
                reason: UnsupportedReason::ArithmeticCoding,
            });
        }
        // Differential + arithmetic
        (0xCD..=0xCF, _) => {
            return Err(JpegError::UnsupportedSof {
                marker: marker_code,
                reason: UnsupportedReason::ArithmeticAndHierarchical,
            });
        }
        (_, bad_precision) => {
            return Err(JpegError::UnsupportedBitDepth {
                depth: bad_precision,
            });
        }
    };

    if !allow_zero_dimensions && (width == 0 || height == 0) {
        return Err(JpegError::ZeroDimension { width, height });
    }

    if !matches!(nf, 1 | 3 | 4) {
        return Err(JpegError::UnsupportedComponentCount { count: nf });
    }

    let mut components = [(0u8, 0u8); 4];
    let mut component_ids = FrameComponentValues::default();
    let mut quant_table_ids = FrameComponentValues::default();

    for (i, component_slot) in components[..usize::from(nf)].iter_mut().enumerate() {
        let base = 6 + i * 3;
        let component_id = payload[base];
        let sampling_byte = payload[base + 1];
        let tq = payload[base + 2];
        let h = sampling_byte >> 4;
        let v = sampling_byte & 0x0F;
        if !(1..=4).contains(&h) || !(1..=4).contains(&v) {
            return Err(JpegError::InvalidSampling {
                component: i as u8,
                h,
                v,
            });
        }
        *component_slot = (h, v);
        component_ids.push(component_id)?;
        quant_table_ids.push(tq)?;
    }
    Ok(ParsedSof {
        sof_kind,
        bit_depth: precision,
        width,
        height,
        sampling: SamplingFactors::from_validated_components(&components[..nf as usize]),
        component_ids,
        quant_table_ids,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    fn sof0_420_payload() -> Vec<u8> {
        // precision=8, height=16, width=16, Nf=3,
        // [Y: id=1 H=2 V=2 Tq=0][Cb: id=2 H=1 V=1 Tq=1][Cr: id=3 H=1 V=1 Tq=1]
        vec![
            8,
            0,
            16,
            0,
            16,
            3,
            1,
            (2 << 4) | 2,
            0,
            2,
            (1 << 4) | 1,
            1,
            3,
            (1 << 4) | 1,
            1,
        ]
    }

    #[test]
    fn parses_sof0_baseline_420() {
        let p = parse_sof(0xC0, &sof0_420_payload(), 0).unwrap();
        assert_eq!(p.sof_kind, SofKind::Baseline8);
        assert_eq!(p.width, 16);
        assert_eq!(p.height, 16);
        assert_eq!(p.bit_depth, 8);
        assert_eq!(p.sampling.components(), &[(2, 2), (1, 1), (1, 1)]);
        assert_eq!(p.sampling.max_h, 2);
        assert_eq!(p.sampling.max_v, 2);
        assert_eq!(p.component_ids.as_slice(), [1, 2, 3]);
        assert_eq!(p.quant_table_ids.as_slice(), [0, 1, 1]);
    }

    #[test]
    fn parses_sof1_extended_12_bit() {
        let mut payload = sof0_420_payload();
        payload[0] = 12;
        let p = parse_sof(0xC1, &payload, 0).unwrap();
        assert_eq!(p.sof_kind, SofKind::Extended12);
        assert_eq!(p.bit_depth, 12);
    }

    #[test]
    fn parses_sof3_lossless() {
        let mut payload = sof0_420_payload();
        payload[0] = 16; // 16-bit lossless
        let p = parse_sof(0xC3, &payload, 0).unwrap();
        assert_eq!(p.sof_kind, SofKind::Lossless);
        assert_eq!(p.bit_depth, 16);
    }

    #[test]
    fn rejects_sof9_arithmetic() {
        let err = parse_sof(0xC9, &sof0_420_payload(), 0).unwrap_err();
        assert!(matches!(
            err,
            JpegError::UnsupportedSof {
                reason: UnsupportedReason::ArithmeticCoding,
                ..
            }
        ));
    }

    #[test]
    fn rejects_sof5_differential_baseline() {
        let err = parse_sof(0xC5, &sof0_420_payload(), 0).unwrap_err();
        assert!(matches!(
            err,
            JpegError::UnsupportedSof {
                reason: UnsupportedReason::DifferentialBaseline,
                ..
            }
        ));
    }

    #[test]
    fn rejects_sof6_hierarchical() {
        let err = parse_sof(0xC6, &sof0_420_payload(), 0).unwrap_err();
        assert!(matches!(
            err,
            JpegError::UnsupportedSof {
                reason: UnsupportedReason::Hierarchical,
                ..
            }
        ));
    }

    #[test]
    fn rejects_zero_dimension() {
        let mut payload = sof0_420_payload();
        payload[1] = 0;
        payload[2] = 0;
        let err = parse_sof(0xC0, &payload, 0).unwrap_err();
        assert!(matches!(err, JpegError::ZeroDimension { .. }));
    }

    #[test]
    fn rejects_two_component_image() {
        let payload = vec![8, 0, 16, 0, 16, 2, 1, 0x11, 0, 2, 0x11, 0];
        let err = parse_sof(0xC0, &payload, 0).unwrap_err();
        assert!(matches!(
            err,
            JpegError::UnsupportedComponentCount { count: 2 }
        ));
    }

    #[test]
    fn rejects_invalid_sampling_factor() {
        let mut payload = sof0_420_payload();
        payload[7] = 0x05; // H=0, V=5 — H is zero which is invalid
        let err = parse_sof(0xC0, &payload, 0).unwrap_err();
        assert!(matches!(err, JpegError::InvalidSampling { .. }));
    }

    #[test]
    fn rejects_truncated_payload() {
        let err = parse_sof(0xC0, &[8, 0, 16, 0, 16], 0).unwrap_err();
        assert!(matches!(err, JpegError::Truncated { .. }));
    }

    fn sof_payload(precision: u8, height: u16, width: u16, components: &[[u8; 3]]) -> Vec<u8> {
        let mut payload = vec![precision];
        payload.extend_from_slice(&height.to_be_bytes());
        payload.extend_from_slice(&width.to_be_bytes());
        payload.push(u8::try_from(components.len()).unwrap());
        for component in components {
            payload.extend_from_slice(component);
        }
        payload
    }

    #[test]
    fn decoder_and_public_sof_parsers_report_the_expected_frame() {
        use SofKind::{Baseline8, Extended12, Extended8, Lossless, Progressive12, Progressive8};
        let ycc = [[1, 0x22, 0], [2, 0x11, 1], [3, 0x11, 1]];
        let cmyk = [[1, 0x11, 0], [2, 0x11, 1], [3, 0x11, 2], [4, 0x11, 3]];
        let check = |marker, depth, kind, width, height, components: &[[u8; 3]]| {
            let payload = sof_payload(depth, height, width, components);
            let decoded = parse_sof(marker, &payload, 0).unwrap();
            let public = crate::parse_sof_info(marker, &payload).unwrap();
            let tile = crate::segment::parse_sof_info_allowing_zero_dimensions(marker, &payload, 0)
                .unwrap();
            let ids: Vec<_> = components.iter().map(|c| c[0]).collect();
            let tables: Vec<_> = components.iter().map(|c| c[2]).collect();
            let declared: Vec<_> = components.iter().map(|c| (c[1] >> 4, c[1] & 15)).collect();

            assert_eq!(tile, public);
            assert_eq!(public.marker, marker);
            assert_eq!((public.sof_kind, public.bit_depth), (kind, depth));
            assert_eq!(public.dimensions, (width, height));
            assert_eq!(public.component_ids, ids);
            assert_eq!(public.quant_table_ids, tables);
            assert_eq!(public.sampling.components(), declared);
            assert_eq!(
                public.sampling.max_h,
                declared.iter().map(|p| p.0).max().unwrap()
            );
            assert_eq!(
                public.sampling.max_v,
                declared.iter().map(|p| p.1).max().unwrap()
            );

            assert_eq!((decoded.sof_kind, decoded.bit_depth), (kind, depth));
            assert_eq!((decoded.width, decoded.height), (width, height));
            assert_eq!(decoded.component_ids.as_slice(), ids);
            assert_eq!(decoded.quant_table_ids.as_slice(), tables);
            if components.len() == 1 {
                assert_eq!(decoded.sampling.components(), [(1, 1)]);
                assert_eq!((decoded.sampling.max_h, decoded.sampling.max_v), (1, 1));
            } else {
                assert_eq!(decoded.sampling, public.sampling);
            }
        };
        for h in 1..=4 {
            for v in 1..=4 {
                check(0xc0, 8, Baseline8, 32, 16, &[[1, h << 4 | v, 0]]);
            }
        }
        for (width, height) in [(16, 16), (65_535, 65_535), (65_501, 8), (8, 65_535)] {
            check(0xc0, 8, Baseline8, width, height, &ycc);
        }
        check(0xc1, 8, Extended8, 32, 16, &[[7, 0x41, 2]]);
        check(0xc1, 12, Extended12, 5, 9, &[[1, 0x14, 0]]);
        check(0xc2, 8, Progressive8, 1, 1, &[[1, 0x33, 1]]);
        check(0xc2, 12, Progressive12, 8, 8, &cmyk);
        check(0xc3, 2, Lossless, 3, 3, &[[1, 0x12, 0]]);
        check(0xc3, 16, Lossless, 3, 3, &ycc);
    }

    #[test]
    fn only_tiff_repair_accepts_zero_dimensions_in_a_frame_header() {
        let ycc = [[1, 0x22, 0], [2, 0x11, 1], [3, 0x11, 1]];
        for (marker, depth, width, height, components) in [
            (0xc0, 8, 8, 0, &ycc[..]),
            (0xc1, 12, 0, 8, &ycc[..1]),
            (0xc3, 8, 0, 0, &ycc[..]),
        ] {
            let bytes = sof_payload(depth, height, width, components);
            let error = JpegError::ZeroDimension { width, height };
            assert_eq!(parse_sof(marker, &bytes, 0).unwrap_err(), error);
            assert_eq!(crate::parse_sof_info(marker, &bytes).unwrap_err(), error);
            let tile =
                crate::segment::parse_sof_info_allowing_zero_dimensions(marker, &bytes, 0).unwrap();
            assert_eq!(tile.dimensions, (width, height));
            assert_eq!(tile.marker, marker);
        }
    }

    #[test]
    fn malformed_frame_headers_report_the_same_errors_across_entry_points() {
        let reject = |marker, bytes: &[u8], error| {
            assert_eq!(parse_sof(marker, bytes, 0).unwrap_err(), error);
            assert_eq!(crate::parse_sof_info(marker, bytes).unwrap_err(), error);
            assert_eq!(
                crate::segment::parse_sof_info_allowing_zero_dimensions(marker, bytes, 0)
                    .unwrap_err(),
                error
            );
        };
        let ycc = [[1, 0x22, 0], [2, 0x11, 1], [3, 0x11, 1]];
        let bytes = sof_payload(8, 8, 8, &ycc);
        for (offset, expected) in [(0, 8), (5, 3), (12, 3)] {
            reject(
                0xc0,
                &bytes[..offset],
                JpegError::Truncated { offset, expected },
            );
        }
        for count in [0u8, 2, 5] {
            let mut payload = sof_payload(8, 8, 8, &[[1, 0x11, 0]; 5][..usize::from(count)]);
            if count == 0 {
                payload.extend([1, 0x11]);
            }
            reject(
                0xc0,
                &payload,
                JpegError::UnsupportedComponentCount { count },
            );
        }
        for (component, h, v) in [(0, 0, 5), (1, 1, 5), (0, 5, 1)] {
            let mut components = ycc;
            components[usize::from(component)][1] = h << 4 | v;
            let count = if component == 0 { 1 } else { 3 };
            reject(
                0xc0,
                &sof_payload(8, 8, 8, &components[..count]),
                JpegError::InvalidSampling { component, h, v },
            );
        }
        for (marker, depth) in [(0xc0, 12), (0xc2, 16), (0xc3, 1), (0xc4, 8)] {
            reject(
                marker,
                &sof_payload(depth, 8, 8, &ycc),
                JpegError::UnsupportedBitDepth { depth },
            );
        }
        for (marker, reason) in [
            (0xc5, UnsupportedReason::DifferentialBaseline),
            (0xc7, UnsupportedReason::Hierarchical),
            (0xc9, UnsupportedReason::ArithmeticCoding),
            (0xcf, UnsupportedReason::ArithmeticAndHierarchical),
        ] {
            reject(marker, &bytes, JpegError::UnsupportedSof { marker, reason });
        }
    }
}
