// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use j2k_native::{
    HtOwnedCodeBlockBatchJob, HtOwnedSubBandPlan, J2kClassicCodeBlockPayload, J2kCodeBlockSegment,
    J2kCodeBlockStyle, J2kCodestreamRange, J2kOwnedCodeBlockBatchJob, J2kOwnedSubBandPlan, J2kRect,
    J2kSubBandType,
};

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "the inline mixed-coder fixture keeps both payload contracts visible in one regression"
)]
fn referenced_htj2k_component_prepares_observed_classic_and_ht_steps() {
    let rect = J2kRect {
        x0: 0,
        y0: 0,
        x1: 1,
        y1: 1,
    };
    let geometry = NativeGrayscalePlan {
        signed: false,
        dimensions: (1, 1),
        bit_depth: 8,
        steps: vec![
            J2kDirectGrayscaleStep::HtSubBand(HtOwnedSubBandPlan {
                band_id: 0,
                rect,
                width: 1,
                height: 1,
                irreversible_midpoint: false,
                jobs: vec![HtOwnedCodeBlockBatchJob {
                    output_x: 0,
                    output_y: 0,
                    data: Vec::new(),
                    cleanup_length: 1,
                    refinement_length: 0,
                    width: 1,
                    height: 1,
                    output_stride: 1,
                    missing_bit_planes: 7,
                    number_of_coding_passes: 1,
                    num_bitplanes: 8,
                    roi_shift: 0,
                    stripe_causal: false,
                    strict: true,
                    dequantization_step: 1.0,
                }],
            }),
            J2kDirectGrayscaleStep::ClassicSubBand(J2kOwnedSubBandPlan {
                band_id: 1,
                rect,
                width: 1,
                height: 1,
                irreversible_midpoint: false,
                jobs: vec![J2kOwnedCodeBlockBatchJob {
                    output_x: 0,
                    output_y: 0,
                    data: Vec::new(),
                    segments: vec![J2kCodeBlockSegment {
                        data_offset: 0,
                        data_length: 1,
                        start_coding_pass: 0,
                        end_coding_pass: 1,
                        use_arithmetic: true,
                    }],
                    width: 1,
                    height: 1,
                    output_stride: 1,
                    missing_bit_planes: 7,
                    number_of_coding_passes: 1,
                    total_bitplanes: 8,
                    roi_shift: 0,
                    sub_band_type: J2kSubBandType::LowLow,
                    style: J2kCodeBlockStyle {
                        selective_arithmetic_coding_bypass: false,
                        reset_context_probabilities: false,
                        termination_on_each_pass: false,
                        vertically_causal_context: false,
                        segmentation_symbols: false,
                    },
                    strict: true,
                    dequantization_step: 1.0,
                }],
            }),
        ],
    };
    let input = Arc::<[u8]>::from([0xAA, 0xBB]);
    let ht_payloads = [HtCodeBlockPayloadRanges {
        cleanup: J2kCodestreamRange {
            offset: 0,
            length: 1,
        },
        refinement: None,
    }];
    let classic_payloads = [J2kClassicCodeBlockPayload {
        first_range: 0,
        range_count: 1,
        combined_length: 1,
    }];
    let classic_ranges = [J2kCodestreamRange {
        offset: 1,
        length: 1,
    }];
    let mut ht_cursor = 0;
    let mut classic_cursor =
        ReferencedClassicPayloadCursor::new(&input, &classic_payloads, &classic_ranges);
    let mut steps = Vec::new();

    append_referenced_htj2k_component_steps(
        &geometry,
        &input,
        &ht_payloads,
        &mut ht_cursor,
        &mut classic_cursor,
        &mut steps,
    )
    .expect("mixed referenced HTJ2K geometry must retain both entropy coders");

    assert_eq!(ht_cursor, ht_payloads.len());
    classic_cursor.ensure_exhausted().unwrap();
    assert!(matches!(
        steps.as_slice(),
        [
            PreparedDirectGrayscaleStep::HtSubBand(_),
            PreparedDirectGrayscaleStep::ClassicSubBand(_)
        ]
    ));
}

/// A 96 x 64 classic grayscale image in 32 x 32 tiles, 3 x 2 of them, and
/// the coefficients of one tile.
const MERGE_TILES: usize = 6;
const MERGE_TILE_COEFFICIENTS: usize = 32 * 32;

fn tiled_classic_gray_plan(tile_size: Option<(u32, u32)>) -> PreparedDirectGrayscalePlan {
    let (width, height) = (96, 64);
    let pixels = j2k_test_support::patterned_gray8(width, height);
    let bytes = j2k_native::encode(
        &pixels,
        width,
        height,
        1,
        8,
        false,
        &j2k_native::EncodeOptions {
            reversible: true,
            num_decomposition_levels: 2,
            tile_size,
            ..j2k_native::EncodeOptions::default()
        },
    )
    .expect("encode tiled classic fixture");
    let image = j2k_native::Image::new(&bytes, &j2k_native::DecodeSettings::default())
        .expect("tiled classic image");
    let referenced = image
        .build_referenced_classic_plan_region_with_context(
            &mut j2k_native::DecoderContext::default(),
            (0, 0, width, height),
        )
        .expect("referenced classic plan");
    crate::engine::prepare_referenced_classic_grayscale_plan(&referenced, &bytes)
        .expect("prepared classic plan")
}

fn kinds(plan: &PreparedDirectGrayscalePlan) -> String {
    plan.steps
        .iter()
        .map(|step| match step {
            PreparedDirectGrayscaleStep::ClassicSubBand(_)
            | PreparedDirectGrayscaleStep::HtSubBand(_) => 'T',
            PreparedDirectGrayscaleStep::Idwt(_) => 'I',
            PreparedDirectGrayscaleStep::Store(_) => 'S',
        })
        .collect()
}

/// The band ids of the inverse transforms and stores, in step order.
fn reconstruction_bands(plan: &PreparedDirectGrayscalePlan) -> Vec<j2k_native::J2kDirectBandId> {
    plan.steps
        .iter()
        .filter_map(|step| match step {
            PreparedDirectGrayscaleStep::Idwt(idwt) => Some(idwt.step.output_band_id),
            PreparedDirectGrayscaleStep::Store(store) => Some(store.input_band_id),
            _ => None,
        })
        .collect()
}

#[test]
fn merged_tile_tier1_order_puts_every_tile_in_one_group() {
    let per_tile = tiled_classic_gray_plan(Some((32, 32)));
    assert_eq!(per_tile.classic_groups.len(), MERGE_TILES);
    let tile_kinds = "TTTTTTTIIS";
    assert_eq!(kinds(&per_tile), tile_kinds.repeat(MERGE_TILES));

    let mut merged = tiled_classic_gray_plan(Some((32, 32)));
    merge_tile_tier1_steps(&mut merged).expect("merge tile Tier-1 steps");
    assert_eq!(merged.classic_groups.len(), 1);
    assert_eq!(merged.classic_groups[0].start_step, 0);
    assert_eq!(merged.classic_groups[0].end_step, 7 * MERGE_TILES);
    assert_eq!(
        kinds(&merged),
        format!(
            "{}{}",
            "T".repeat(7 * MERGE_TILES),
            "IIS".repeat(MERGE_TILES)
        )
    );
    assert_eq!(
        reconstruction_bands(&merged),
        reconstruction_bands(&per_tile),
        "inverse transforms and stores keep their order"
    );
}

#[test]
fn merged_tile_tier1_groups_stop_at_their_coefficient_limit() {
    let mut merged = tiled_classic_gray_plan(Some((32, 32)));
    merge_tile_tier1_steps_within(&mut merged, 2 * MERGE_TILE_COEFFICIENTS)
        .expect("merge tile Tier-1 steps in pairs");
    assert_eq!(merged.classic_groups.len(), MERGE_TILES / 2);
    assert_eq!(
        kinds(&merged),
        format!("{}{}", "T".repeat(14), "IISIIS").repeat(MERGE_TILES / 2)
    );

    // A limit below one tile still takes a tile per group.
    let mut single = tiled_classic_gray_plan(Some((32, 32)));
    merge_tile_tier1_steps_within(&mut single, 1).expect("merge tile Tier-1 steps singly");
    assert_eq!(single.classic_groups.len(), MERGE_TILES);
    assert_eq!(kinds(&single), "TTTTTTTIIS".repeat(MERGE_TILES));
}

#[test]
fn merged_tile_tier1_order_leaves_a_single_tile_plan_alone() {
    let mut plan = tiled_classic_gray_plan(None);
    let before = kinds(&plan);
    merge_tile_tier1_steps(&mut plan).expect("merge single-tile plan");
    assert_eq!(kinds(&plan), before);
    assert_eq!(plan.classic_groups.len(), 1);
}
