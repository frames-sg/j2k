// SPDX-License-Identifier: MIT OR Apache-2.0

use super::allocation::{
    checked_phase_capacity, coefficient_capacity_bytes, validate_coefficient_workspace,
};
use super::model::PreparedProgressiveComponentPlan;
use super::scan::{decode_eob_run, refine_band, refine_non_zeroes};
use super::{decode_progressive, ProgressiveRows};
use crate::allocation::checked_allocation_bytes;
use crate::entropy::ZIGZAG;
use crate::error::JpegError;
use crate::info::{ColorSpace, DownscaleFactor, Rect};
use crate::internal::bit_reader::BitReader;
use crate::output::OutputWriter;
use crate::Decoder;
use alloc::vec::Vec;

#[test]
fn external_rows_reduce_the_remaining_progressive_phase_capacity() {
    let cap = 512;
    let internal = 400;

    assert_eq!(
        checked_phase_capacity(cap - internal, internal, cap).expect("exact phase boundary"),
        cap
    );
    assert!(matches!(
        checked_phase_capacity(cap - internal + 1, internal, cap),
        Err(JpegError::MemoryCapExceeded {
            requested: 513,
            cap: 512,
        })
    ));
}

#[test]
fn coefficient_workspace_rejects_aggregate_component_planes() {
    let cap = j2k_core::DEFAULT_MAX_HOST_ALLOCATION_BYTES;
    let blocks_per_component = cap / core::mem::size_of::<[i32; 64]>() * 3 / 5;
    let block_cols = u32::try_from(blocks_per_component).expect("test block count fits u32");
    let component = || PreparedProgressiveComponentPlan {
        h: 1,
        v: 1,
        output_index: 0,
        quant: [1; 64],
        block_cols,
        block_rows: 1,
        sample_width: block_cols.saturating_mul(8),
        sample_height: 8,
    };
    assert!(checked_allocation_bytes::<[i32; 64]>(blocks_per_component).is_ok());
    let components = [component(), component()];
    assert!(matches!(
        validate_coefficient_workspace(&components),
        Err(JpegError::MemoryCapExceeded { requested, cap: limit })
            if requested > limit && limit == cap
    ));
}

/// The memory limits were set for one allocation per component; the shared
/// allocation must be charged exactly as those were, so the same inputs keep
/// hitting the same limits.
#[test]
fn shared_coefficient_allocation_is_charged_like_one_per_component() {
    let component = |block_cols, block_rows| PreparedProgressiveComponentPlan {
        h: 1,
        v: 1,
        output_index: 0,
        quant: [1; 64],
        block_cols,
        block_rows,
        sample_width: block_cols * 8,
        sample_height: block_rows * 8,
    };
    for components in [
        vec![component(5, 3)],
        vec![component(4, 4), component(2, 2), component(2, 2)],
        vec![
            component(7, 1),
            component(7, 1),
            component(7, 1),
            component(7, 1),
        ],
    ] {
        let blocks = components
            .iter()
            .map(|component| (component.block_cols * component.block_rows) as usize)
            .sum();
        assert_eq!(
            coefficient_capacity_bytes(components.len(), blocks).expect("shared charge"),
            validate_coefficient_workspace(&components).expect("planned charge"),
        );
    }
}

#[test]
fn decode_eob_run_combines_prefix_and_extra_bits() {
    let bytes = [0b1010_0000u8];
    let mut br = BitReader::new(&bytes);

    let run = decode_eob_run(&mut br, 3).unwrap();

    assert_eq!(run, 12);
}

#[test]
fn refine_non_zeroes_updates_existing_coefficients_by_sign() {
    let mut block = [0i32; 64];
    block[usize::from(ZIGZAG[1])] = 4;
    block[usize::from(ZIGZAG[2])] = -4;
    let bytes = [0b1100_0000u8];
    let mut br = BitReader::new(&bytes);

    refine_non_zeroes(&mut br, &mut block, 1, 2, 64, 2).unwrap();

    assert_eq!(block[usize::from(ZIGZAG[1])], 6);
    assert_eq!(block[usize::from(ZIGZAG[2])], -6);
}

#[test]
fn refine_non_zeroes_stops_at_requested_zero_run() {
    let mut block = [0i32; 64];
    block[usize::from(ZIGZAG[3])] = 8;
    let bytes = [0u8];
    let mut br = BitReader::new(&bytes);

    let index = refine_non_zeroes(&mut br, &mut block, 1, 4, 1, 2).unwrap();

    assert_eq!(index, 2);
}

fn xorshift(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

/// Zigzag-order nonzero mask of a natural-order block's AC coefficients.
fn nonzero_mask(block: &[i32; 64]) -> u64 {
    (1..64)
        .filter(|&k| block[usize::from(ZIGZAG[k])] != 0)
        .fold(0, |mask, k| mask | 1 << k)
}

#[test]
fn mask_driven_refinement_matches_the_coefficient_walk() {
    let mut state = 0x2468_ace1;
    for case in 0..20_000 {
        let mut block = [0i32; 64];
        let density = xorshift(&mut state) % 5;
        for coefficient in block.iter_mut().skip(1) {
            if xorshift(&mut state) % 5 < density {
                let magnitude = i32::try_from(1 + xorshift(&mut state) % 40).expect("small");
                *coefficient = if xorshift(&mut state) & 1 == 0 {
                    magnitude
                } else {
                    -magnitude
                };
            }
        }
        let start = u8::try_from(1 + xorshift(&mut state) % 63).expect("band start");
        let end = start + u8::try_from(xorshift(&mut state) % u32::from(64 - start)).expect("end");
        let zero_run_length = if case % 7 == 0 {
            64
        } else {
            usize::try_from(xorshift(&mut state) % 16).expect("run")
        };
        let bit = 1i32 << (xorshift(&mut state) % 3);
        let bytes: Vec<u8> = (0..16)
            .map(|_| u8::try_from(xorshift(&mut state) % 255).expect("byte"))
            .collect();

        let mut expected_block = block;
        let mut expected_reader = BitReader::new(&bytes);
        let expected = refine_non_zeroes(
            &mut expected_reader,
            &mut expected_block,
            start,
            end,
            zero_run_length,
            bit,
        );
        let mut actual_block = block;
        let mut actual_reader = BitReader::new(&bytes);
        let actual = refine_band(
            &mut actual_reader,
            &mut actual_block,
            nonzero_mask(&block),
            start,
            end,
            zero_run_length,
            bit,
        );
        let context = format!("case {case}: band {start}..={end}, run {zero_run_length}");
        assert_eq!(actual, expected, "{context}");
        assert_eq!(actual_block, expected_block, "{context}");
        assert_eq!(
            actual_reader.read_bits(8).ok(),
            expected_reader.read_bits(8).ok(),
            "{context}: bits consumed"
        );
    }
}

/// Records the rows a luma reader keeps: gray rows, and the first row of
/// each color triple.
#[derive(Default)]
struct LumaRows {
    rows: Vec<(u32, Vec<u8>)>,
    gray_rows: usize,
}

impl OutputWriter for LumaRows {
    fn write_rgb_row(
        &mut self,
        y: u32,
        r_row: &[u8],
        _g_row: &[u8],
        _b_row: &[u8],
    ) -> Result<(), JpegError> {
        self.rows.push((y, r_row.to_vec()));
        Ok(())
    }

    fn write_ycbcr_row(
        &mut self,
        y: u32,
        y_row: &[u8],
        _cb_row: &[u8],
        _cr_row: &[u8],
    ) -> Result<(), JpegError> {
        self.rows.push((y, y_row.to_vec()));
        Ok(())
    }

    fn write_gray_row(&mut self, y: u32, gray_row: &[u8]) -> Result<(), JpegError> {
        self.rows.push((y, gray_row.to_vec()));
        self.gray_rows += 1;
        Ok(())
    }
}

#[test]
fn luma_rows_of_a_progressive_decode_are_the_y_rows_of_its_component_decode() {
    let mut ycbcr_cases = 0;
    for case in j2k_test_support::scaled_matrix_cases() {
        if !matches!(case.coding, "progressive" | "multiscan") {
            continue;
        }
        let decoder = Decoder::new(case.jpeg).expect("valid matrix JPEG");
        let plan = decoder.progressive_plan.as_ref().expect("multi-scan plan");
        for downscale in [
            DownscaleFactor::Full,
            DownscaleFactor::Half,
            DownscaleFactor::Quarter,
            DownscaleFactor::Eighth,
        ] {
            let rows_of = |rows: ProgressiveRows| {
                let mut writer = LumaRows::default();
                decode_progressive(
                    plan,
                    decoder.backend,
                    decoder.bytes,
                    &mut writer,
                    0,
                    (downscale, Rect::full(plan.dimensions), rows),
                )
                .unwrap_or_else(|err| panic!("{} {rows:?} at {downscale:?}: {err:?}", case.name));
                let (_, height) = case.scaled_dimensions(downscale.denominator());
                assert_eq!(writer.rows.len(), height as usize, "{}", case.name);
                writer
            };
            let components = rows_of(ProgressiveRows::Components);
            let luma = rows_of(ProgressiveRows::Luma);
            assert_eq!(luma.rows, components.rows, "{} at {downscale:?}", case.name);
            if plan.color_space == ColorSpace::YCbCr && plan.components.len() == 3 {
                ycbcr_cases += 1;
                assert_eq!(luma.gray_rows, luma.rows.len(), "{}", case.name);
                assert_eq!(components.gray_rows, 0, "{}", case.name);
            }
        }
    }
    // The matrix holds progressive YCbCr images in several layouts.
    assert!(ycbcr_cases >= 8, "only {ycbcr_cases} YCbCr decodes");
}
