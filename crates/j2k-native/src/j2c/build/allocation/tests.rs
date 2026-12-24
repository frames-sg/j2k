// SPDX-License-Identifier: MIT OR Apache-2.0

use super::plan::{tag_tree_node_count, IdwtWorkspaceTracker};
use super::reuse::{discard_stale_capacity, ReallocationBudget};
use super::{
    charge_data_checked_integer_idwt, release_unused_roi_workspace, roi_workspace_bytes,
    BuildWorkspace, DecompositionAllocationPlan, RecordCounts, SegmentShareRecord,
    DEFAULT_MAX_DECODE_BYTES,
};
use crate::error::{DecodeError, ValidationError};
use crate::j2c::build::{DecompositionLevelRecord, SubBandKind, SubBandRecord};
use crate::j2c::codestream::Transformation;
use crate::j2c::decode::{DecodeAllocationBudget, TileRecords};
use crate::j2c::tag_tree::TagTree;
use crate::j2c::work::StructureWork;
use crate::tiles::Rect;
use alloc::vec::Vec;
use core::mem::size_of;

fn coefficient_plan(baseline: usize, coefficients: usize) -> DecompositionAllocationPlan {
    let mut plan =
        DecompositionAllocationPlan::new(baseline, false, false, BuildWorkspace::CoefficientsOnly)
            .expect("baseline");
    plan.add_component_coefficients(coefficients)
        .expect("target count");
    plan
}

#[test]
fn data_checked_integer_idwt_upgrades_the_planned_sample_width_once() {
    let mut records = TileRecords {
        structural_workspace_bytes: 17,
        roi_idwt_charge_elements: 3,
        ..TileRecords::default()
    };
    charge_data_checked_integer_idwt(&mut records).expect("add integer IDWT charge");
    assert_eq!(records.structural_workspace_bytes, 17 + 3 * 8);
    charge_data_checked_integer_idwt(&mut records).expect("already charged");
    assert_eq!(records.structural_workspace_bytes, 17 + 3 * 8);

    records.data_checked_integer_idwt_charged = false;
    records.structural_workspace_bytes = DEFAULT_MAX_DECODE_BYTES - 7;
    records.roi_idwt_charge_elements = 1;
    let error = charge_data_checked_integer_idwt(&mut records)
        .expect_err("one integer workspace sample needs eight bytes");
    assert!(matches!(
        error,
        DecodeError::Validation(ValidationError::ImageTooLarge)
    ));
}

#[test]
fn logical_record_bytes_are_independent_of_the_decode_cap() {
    let count = DEFAULT_MAX_DECODE_BYTES / size_of::<SubBandRecord>() + 1;
    let bytes = RecordCounts {
        sub_bands: count,
        ..RecordCounts::default()
    }
    .checked_bytes()
    .expect("record byte count fits usize");
    assert_eq!(bytes, count * size_of::<SubBandRecord>());
    assert!(bytes > DEFAULT_MAX_DECODE_BYTES);
}

#[test]
fn metadata_plan_retains_logical_samples_without_allocating_pixel_storage() {
    let mut records = TileRecords {
        decodes_integers: true,
        ..TileRecords::default()
    };
    records.coefficients_f32.try_reserve_exact(8).unwrap();
    records.coefficients_i64.try_reserve_exact(8).unwrap();
    let baseline = DEFAULT_MAX_DECODE_BYTES - size_of::<SubBandRecord>();
    let mut plan =
        DecompositionAllocationPlan::new(baseline, true, false, BuildWorkspace::MetadataOnly)
            .unwrap();
    plan.sub_bands = 1;
    let logical_samples = DEFAULT_MAX_DECODE_BYTES / size_of::<f32>() + 1;
    plan.add_component_coefficients(logical_samples).unwrap();
    plan.validate_minimum_live_workspace(0)
        .expect("metadata fits without pixel storage");
    discard_stale_capacity(&mut records, &plan);
    super::reuse::reserve_decomposition_storage(&plan, &mut records, baseline)
        .expect("only metadata is reserved");
    plan.account_live_workspace(&records, 0).unwrap();
    assert_eq!(plan.coefficients, logical_samples);
    assert_eq!(plan.total_bytes, DEFAULT_MAX_DECODE_BYTES);
    assert_eq!(records.coefficients_f32.capacity(), 0);
    assert_eq!(records.coefficients_i64.capacity(), 0);
    assert_eq!(records.sub_bands.capacity(), 1);
}

#[test]
fn exact_region_coefficients_and_integer_windows_share_the_live_budget() {
    use crate::j2c::build::CoefficientLayout;
    use crate::j2c::decode::WantedOutput;
    use crate::{DecodeSettings, EncodeOptions, Image};

    let pixels: Vec<u8> = (0..128 * 128)
        .flat_map(|_| ((1_u32 << 28) + 17).to_le_bytes())
        .collect();
    let bytes = crate::encode(
        &pixels,
        128,
        128,
        1,
        29,
        false,
        &EncodeOptions {
            reversible: true,
            use_mct: false,
            num_decomposition_levels: 3,
            ..EncodeOptions::default()
        },
    )
    .unwrap();
    let image = Image::new(&bytes, &DecodeSettings::default()).unwrap();
    let tiles = crate::j2c::tile::parse(
        &mut crate::reader::BitCursor::new(image.tile_part_bytes),
        &image.main_header,
        0,
    )
    .unwrap();
    let build = || {
        let mut records = TileRecords {
            decodes_integers: true,
            ..TileRecords::default()
        };
        let selection = crate::j2c::build::select_region_precincts(
            &tiles[0],
            &image.main_header,
            &mut records,
            WantedOutput::from_tuple((59, 53, 7, 9)),
            0,
        )
        .unwrap();
        let baseline = selection
            .as_ref()
            .map_or(0, crate::j2c::build::PrecinctSelection::owned_bytes);
        crate::j2c::build::build(
            &tiles[0],
            &mut records,
            baseline,
            true,
            BuildWorkspace::DecodePixels {
                skipped_resolution_levels: 0,
                coefficient_layout: CoefficientLayout::Component,
            },
            selection.as_ref(),
        )
        .unwrap();
        (records, selection)
    };
    let (mut storage, _selection) = build();
    assert_eq!(
        (
            storage.coefficients_f32.capacity(),
            storage.coefficients_i64.capacity()
        ),
        (0, 0),
        "ROI planning must precede coefficient allocation for exact samples too"
    );
    let before = storage.structural_workspace_bytes;
    super::allocate_deferred_coefficients(&mut storage, 0, true).unwrap();
    let count = storage.coefficients_i64.len();
    assert!(
        count > 0 && count < 128 * 128,
        "only ROI support windows are stored"
    );
    assert_eq!(storage.coefficients_f32.len(), count);
    let window_elements = crate::j2c::idwt::roi_idwt_peak_elements(&storage, 0).unwrap();
    assert!(window_elements > 0);
    let added = window_elements * size_of::<i64>()
        + storage.coefficients_f32.capacity() * size_of::<f32>()
        + storage.coefficients_i64.capacity() * size_of::<i64>();
    assert_eq!(storage.structural_workspace_bytes - before, added);
    for extra in [0, 1] {
        let (mut storage, _selection) = build();
        storage.structural_workspace_bytes = DEFAULT_MAX_DECODE_BYTES - added + extra;
        let result = super::allocate_deferred_coefficients(&mut storage, 0, true);
        if extra == 0 {
            result.expect("exact boundary fits");
            assert_eq!(storage.structural_workspace_bytes, DEFAULT_MAX_DECODE_BYTES);
        } else {
            assert!(
                result.is_err(),
                "one byte beyond the combined owners must fail"
            );
        }
    }
}

#[test]
fn allocation_plan_tag_tree_count_matches_builder_for_edge_shapes() {
    for (width, height) in [
        (0, 0),
        (0, 4),
        (4, 0),
        (1, 1),
        (1, 3),
        (3, 1),
        (2, 2),
        (3, 5),
        (8, 8),
    ] {
        let mut nodes = Vec::new();
        let _tree = TagTree::new(width, height, &mut nodes);
        assert_eq!(
            nodes.len(),
            tag_tree_node_count(width, height).unwrap(),
            "{width}x{height} tag tree"
        );
    }
}

#[test]
fn same_size_second_tile_reuses_capacity_without_charging_a_second_owner() {
    let mut records = TileRecords::default();
    records
        .coefficients_f32
        .try_reserve_exact(2)
        .expect("small test capacity");
    let target = records.coefficients_f32.capacity();
    let coefficient_bytes = target * size_of::<f32>();
    let baseline = DEFAULT_MAX_DECODE_BYTES - coefficient_bytes;
    let mut plan = coefficient_plan(baseline, target);

    discard_stale_capacity(&mut records, &plan);
    assert_eq!(records.coefficients_f32.capacity(), target);
    plan.account_live_workspace(&records, 0)
        .expect("same-size reuse fits exactly");
    assert_eq!(plan.total_bytes, DEFAULT_MAX_DECODE_BYTES);

    let mut reallocation =
        ReallocationBudget::for_storage(&records, baseline).expect("live baseline");
    reallocation
        .reserve(&mut records.coefficients_f32, target)
        .expect("same target is allocation-free");
    assert_eq!(records.coefficients_f32.capacity(), target);
}

#[test]
fn stale_capacity_is_released_even_when_only_a_later_phase_would_need_the_space() {
    let mut records = TileRecords::default();
    records
        .coefficients_f32
        .try_reserve_exact(4)
        .expect("small test capacity");
    records
        .segment_shares
        .try_reserve_exact(2)
        .expect("small segment capacity");
    let baseline = DEFAULT_MAX_DECODE_BYTES - 2 * size_of::<f32>();
    let mut plan = coefficient_plan(baseline, 1);

    // The logical build has room without consulting a failure fallback, but
    // keeping either stale owner would steal capacity from packet/decode work.
    discard_stale_capacity(&mut records, &plan);
    assert_eq!(records.coefficients_f32.capacity(), 0);
    assert_eq!(records.segment_shares.capacity(), 0);
    plan.account_live_workspace(&records, 0)
        .expect("logical request remains admissible");
}

#[test]
fn retained_segment_capacity_is_added_once_outside_the_structural_total() {
    let mut records = TileRecords::default();
    records
        .segment_shares
        .try_reserve_exact(2)
        .expect("small test capacity");
    let segment_bytes = records.segment_shares.capacity() * size_of::<SegmentShareRecord<'_>>();
    let baseline = DEFAULT_MAX_DECODE_BYTES - segment_bytes;
    let mut plan = coefficient_plan(baseline, 0);

    plan.account_live_workspace(&records, 0)
        .expect("segment capacity fits once");
    assert_eq!(plan.total_bytes, baseline);
    records.structural_workspace_bytes = plan.total_bytes;
    DecodeAllocationBudget::for_storage(&records)
        .expect("downstream adds the separate segment owner once");
}

#[test]
fn roi_release_restores_the_exact_reserved_boundary() {
    let sub_bands = 7;
    let decompositions = 3;
    let components = 2;
    let bytes = roi_workspace_bytes(sub_bands, decompositions, components).expect("ROI bytes");
    let mut records = TileRecords::default();
    let empty = Rect::default();
    for _ in 0..sub_bands {
        records.sub_bands.push(SubBandRecord {
            kind: SubBandKind::LL,
            area: empty,
            precincts: 0..0,
            coefficients: 0..0,
            stored_area: empty,
        });
    }
    for _ in 0..decompositions {
        records.decomposition_levels.push(DecompositionLevelRecord {
            sub_bands: [0; 3],
            combined_area: empty,
        });
    }
    records.structural_workspace_bytes = DEFAULT_MAX_DECODE_BYTES;
    release_unused_roi_workspace(&mut records, components).expect("planned ROI bytes were present");
    assert_eq!(
        records.structural_workspace_bytes,
        DEFAULT_MAX_DECODE_BYTES - bytes
    );
    let mut budget = DecodeAllocationBudget::from_live_bytes(records.structural_workspace_bytes)
        .expect("released baseline");
    budget
        .include_elements::<u8>(bytes)
        .expect("exact released boundary is reusable");
    assert!(budget.include_elements::<u8>(1).is_err());
}

#[test]
fn skipped_resolution_idwt_workspace_uses_padded_active_high_water() {
    let ll = Rect::with_size(0, 0, 2, 2);
    let rects = [
        Rect::with_size(0, 0, 4, 3),
        Rect::with_size(0, 0, 8, 5),
        Rect::with_size(0, 0, 16, 9),
    ];

    let mut skipped_one = IdwtWorkspaceTracker::new(Some(2), Transformation::Irreversible97);
    for rect in rects {
        skipped_one.observe(rect);
    }
    assert_eq!(skipped_one.finish(ll).unwrap(), Some(54 + 20));

    let mut full = IdwtWorkspaceTracker::new(Some(3), Transformation::Irreversible97);
    for rect in rects {
        full.observe(rect);
    }
    assert_eq!(full.finish(ll).unwrap(), Some(170 + 54));

    let mut ll_only = IdwtWorkspaceTracker::new(Some(0), Transformation::Irreversible97);
    for rect in rects {
        ll_only.observe(rect);
    }
    assert_eq!(ll_only.finish(ll).unwrap(), Some(4));
}

/// A one-component image of noise, `levels` decompositions deep.
#[cfg(feature = "parallel")]
fn gray_noise_codestream(width: u32, height: u32, levels: u8, reversible: bool) -> Vec<u8> {
    let mut state = 0x9e37_79b9_u32;
    let pixels: Vec<u8> = (0..width * height)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state.to_le_bytes()[3]
        })
        .collect();
    let options = crate::EncodeOptions {
        reversible,
        num_decomposition_levels: levels,
        ..crate::EncodeOptions::default()
    };
    crate::encode(&pixels, width, height, 1, 8, false, &options).expect("encode fixture")
}

/// Images whose two finest IDWT levels `idwt::apply` reconstructs as one
/// pass on a pool of 2, 4 or 8 threads, with and without a level below the
/// pair, for both transforms.
#[cfg(feature = "parallel")]
const PAIRED_IDWT_IMAGES: [(u32, u32, u8, bool); 4] = [
    (512, 512, 2, false),
    (600, 700, 3, true),
    (1024, 768, 4, false),
    (777, 1100, 3, false),
];

/// The paired pass writes only the finer level, and each worker streams
/// the coarser level's rows it reads into its band scratch: what the IDWT
/// holds is the finest level's output, that band scratch, and a ping-pong
/// buffer for the level below the pair alone. The plan must charge all of
/// it, and the output is the serial level-by-level decode's.
#[cfg(feature = "parallel")]
#[test]
fn paired_idwt_levels_hold_no_more_than_the_plan_charges() {
    use crate::j2c::build::CoefficientLayout;
    use crate::j2c::idwt::level_buffer_sizes;
    use crate::{CpuDecodeParallelism, DecodeSettings, DecoderContext, Image};

    for (width, height, levels, reversible) in PAIRED_IDWT_IMAGES {
        let bytes = gray_noise_codestream(width, height, levels, reversible);
        let image = Image::new(&bytes, &DecodeSettings::default()).expect("parse fixture");
        let mut serial_context = DecoderContext::default();
        serial_context.set_cpu_decode_parallelism(CpuDecodeParallelism::Serial);
        let serial = image
            .decode_with_context(&mut serial_context)
            .expect("serial decode")
            .data;
        for threads in [2, 4, 8] {
            let label = format!("{width}x{height}, {levels} levels, {threads} threads");
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool");
            pool.install(|| {
                let tiles = crate::j2c::tile::parse(
                    &mut crate::reader::BitCursor::new(image.tile_part_bytes),
                    &image.main_header,
                    0,
                )
                .expect("parse tile");
                let (_, charged) = super::plan::build_allocation_plan(
                    &tiles[0],
                    0,
                    false,
                    false,
                    BuildWorkspace::DecodePixels {
                        skipped_resolution_levels: 0,
                        coefficient_layout: CoefficientLayout::Component,
                    },
                    None,
                    None,
                )
                .expect("plan");
                let level_rects: Vec<Rect> = tiles[0]
                    .component_tiles()
                    .next()
                    .expect("component tile")
                    .expect("valid component")
                    .resolution_tiles()
                    .map(|resolution| resolution.area)
                    .collect();
                let mut context = DecoderContext::default();
                let paired = image
                    .decode_with_context(&mut context)
                    .expect("paired decode")
                    .data;
                assert_eq!(paired, serial, "{label}");
                let workspace = &context.tile_decode_context;
                let held = workspace.idwt_capacity_bytes().expect("IDWT bytes");
                assert!(
                    held <= charged * size_of::<f32>(),
                    "{label}: the IDWT holds {held} bytes, the plan charged {}",
                    charged * size_of::<f32>()
                );
                // Only the levels below the pair go through the ping-pong
                // buffer, and the last of them is the third-finest level.
                let below_pair = usize::from(levels)
                    .checked_sub(2)
                    .filter(|&index| index > 0)
                    .map_or(0, |index| level_buffer_sizes(level_rects[index]).unwrap().1);
                assert_eq!(
                    workspace.wavelet_scratch.capacity(),
                    below_pair,
                    "{label}: ping-pong buffer"
                );
            });
        }
    }
}

/// The build of a tile whose two finest IDWT levels pair admits it exactly
/// at the budget: from a retained baseline of the budget less its charge,
/// with one byte more refused before any storage is reserved. The IDWT part
/// of that charge is what the admitted decode's IDWT then holds at most.
#[cfg(feature = "parallel")]
#[test]
fn paired_idwt_tile_fits_exactly_the_budget_it_is_charged() {
    use crate::j2c::build::CoefficientLayout;
    use crate::{DecodeSettings, DecoderContext, Image};

    let bytes = gray_noise_codestream(1024, 768, 4, false);
    let image = Image::new(&bytes, &DecodeSettings::default()).expect("parse fixture");
    let tiles = crate::j2c::tile::parse(
        &mut crate::reader::BitCursor::new(image.tile_part_bytes),
        &image.main_header,
        0,
    )
    .expect("parse tile");
    let pixels = BuildWorkspace::DecodePixels {
        skipped_resolution_levels: 0,
        coefficient_layout: CoefficientLayout::Component,
    };
    let build = |baseline: usize, workspace| {
        let mut records = TileRecords::default();
        let result =
            crate::j2c::build::build(&tiles[0], &mut records, baseline, false, workspace, None);
        (result, records)
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("pool");
    pool.install(|| {
        let (planned, storage) = build(0, pixels);
        planned.expect("plan from an empty baseline");
        let charge = storage.structural_workspace_bytes;

        let (fits, storage) = build(DEFAULT_MAX_DECODE_BYTES - charge, pixels);
        fits.expect("a tile that fits exactly");
        assert_eq!(storage.structural_workspace_bytes, DEFAULT_MAX_DECODE_BYTES);

        let (refused, storage) = build(DEFAULT_MAX_DECODE_BYTES - charge + 1, pixels);
        assert_eq!(
            refused,
            Err(DecodeError::Validation(ValidationError::ImageTooLarge))
        );
        assert_eq!(
            (
                storage.coefficients_f32.capacity(),
                storage.code_blocks.capacity()
            ),
            (0, 0),
            "refused before allocating"
        );

        let (_, without_idwt) = build(0, BuildWorkspace::CoefficientsOnly);
        let idwt_charge = charge - without_idwt.structural_workspace_bytes;
        let mut context = DecoderContext::default();
        image
            .decode_with_context(&mut context)
            .expect("paired decode");
        let held = context
            .tile_decode_context
            .idwt_capacity_bytes()
            .expect("IDWT bytes");
        assert!(
            held <= idwt_charge,
            "the IDWT holds {held} bytes, the plan charged {idwt_charge}"
        );
    });
}

#[test]
fn impossible_metadata_count_rejects_at_the_logical_preflight() {
    let mut plan = coefficient_plan(0, 0);
    plan.layers = DEFAULT_MAX_DECODE_BYTES / size_of::<super::LayerRecord>() + 1;
    assert_eq!(
        plan.validate_minimum_live_workspace(0),
        Err(DecodeError::Validation(ValidationError::ImageTooLarge))
    );
}

#[test]
fn reusable_growth_drops_the_empty_old_buffer_at_the_transient_boundary() {
    let mut records = TileRecords::default();
    records
        .coefficients_f32
        .try_reserve_exact(1)
        .expect("small test capacity");
    let target = records.coefficients_f32.capacity() + 1;
    let baseline = DEFAULT_MAX_DECODE_BYTES - target * size_of::<f32>();
    let mut reallocation =
        ReallocationBudget::for_storage(&records, baseline).expect("live baseline");

    reallocation
        .reserve(&mut records.coefficients_f32, target)
        .expect("dropping the empty old buffer makes the exact final target fit");
    assert!(records.coefficients_f32.capacity() >= target);
}

#[test]
fn reusable_capacity_growth_rejects_a_logical_target_over_the_aggregate_cap() {
    let mut records = TileRecords::default();
    records
        .coefficients_f32
        .try_reserve_exact(1)
        .expect("small test capacity");
    let coefficient_bytes = records.coefficients_f32.capacity() * size_of::<f32>();
    let baseline = DEFAULT_MAX_DECODE_BYTES - coefficient_bytes;
    let mut reallocation =
        ReallocationBudget::for_storage(&records, baseline).expect("live baseline");
    let target = records.coefficients_f32.capacity() + 1;

    assert_eq!(
        reallocation.reserve(&mut records.coefficients_f32, target),
        Err(DecodeError::Validation(ValidationError::ImageTooLarge))
    );
}

#[test]
fn zeroed_growth_releases_the_old_buffer_before_taking_the_new_one() {
    let mut records = TileRecords::default();
    records.coefficients_f32.push(9.0);
    let old_bytes = records.coefficients_f32.capacity() * size_of::<f32>();
    let target = records.coefficients_f32.capacity() + 1;
    // Room for the new buffer only once the old one is gone.
    let baseline = DEFAULT_MAX_DECODE_BYTES - target * size_of::<f32>();
    let mut reallocation =
        ReallocationBudget::for_storage(&records, baseline).expect("live baseline");
    assert_eq!(reallocation.live_bytes(), baseline + old_bytes);

    reallocation
        .reserve_zeroed(&mut records.coefficients_f32, target)
        .expect("the old buffer is released first");
    assert_eq!(records.coefficients_f32, vec![0.0; target]);
    assert_eq!(
        reallocation.live_bytes(),
        baseline + records.coefficients_f32.capacity() * size_of::<f32>()
    );
}

#[test]
fn zeroed_reuse_keeps_the_allocation_and_none_of_its_samples() {
    let mut records = TileRecords::default();
    records.coefficients_f32.extend([5.0_f32; 8]);
    let capacity = records.coefficients_f32.capacity();
    let baseline = DEFAULT_MAX_DECODE_BYTES - capacity * size_of::<f32>();
    let mut reallocation =
        ReallocationBudget::for_storage(&records, baseline).expect("live baseline");

    reallocation
        .reserve_zeroed(&mut records.coefficients_f32, 6)
        .expect("the retained allocation has room");
    crate::try_zero_fill_decode_elements(&mut records.coefficients_f32, 6).expect("zero fill");
    assert_eq!(records.coefficients_f32.capacity(), capacity);
    assert_eq!(records.coefficients_f32, vec![0.0; 6]);
    assert_eq!(reallocation.live_bytes(), DEFAULT_MAX_DECODE_BYTES);
}

#[test]
fn zeroed_growth_rejects_a_target_over_the_aggregate_cap() {
    let mut records = TileRecords::default();
    records
        .coefficients_f32
        .try_reserve_exact(1)
        .expect("small test capacity");
    let coefficient_bytes = records.coefficients_f32.capacity() * size_of::<f32>();
    let baseline = DEFAULT_MAX_DECODE_BYTES - coefficient_bytes;
    let mut reallocation =
        ReallocationBudget::for_storage(&records, baseline).expect("live baseline");
    let target = records.coefficients_f32.capacity() + 1;

    assert_eq!(
        reallocation.reserve_zeroed(&mut records.coefficients_f32, target),
        Err(DecodeError::Validation(ValidationError::ImageTooLarge))
    );
    assert_eq!(records.coefficients_f32.capacity(), 0);
}

#[test]
fn region_decode_scratch_preserves_the_allocation_boundary() {
    use crate::{
        encode, DecodeSettings, DecoderContext, EncodeOptions, EncodeProgressionOrder, Image,
    };
    // Two large precincts of 4x4 blocks, with one pixel in the second.
    // Empty packets need no segments. A retained baseline leaves only a
    // small part of the cap available without allocating a large image.
    let pixels = vec![128; 128 * 64];
    let options = EncodeOptions {
        reversible: true,
        num_decomposition_levels: 0,
        code_block_width_exp: 0,
        code_block_height_exp: 0,
        precinct_exponents: vec![(6, 6)],
        progression_order: EncodeProgressionOrder::Rlcp,
        num_layers: 3,
        ..EncodeOptions::default()
    };
    let control = encode(&pixels, 128, 64, 1, 8, false, &options).expect("encode fixture");
    let decode = |bytes: &[u8], baseline| -> crate::Result<Vec<f32>> {
        let image = Image::new_with_retained_baseline(bytes, &DecodeSettings::default(), baseline)?;
        let mut context = DecoderContext::default();
        let mut prepared = image.prepare_region_decoder_with_context(&mut context)?;
        let region = prepared.decode_region_components((64, 0, 1, 1))?;
        Ok(region.planes()[0].samples().to_vec())
    };
    // RLCP keeps the parsed-only precinct, so it has the pre-scratch charge.
    let mut accepted = 0;
    let mut rejected = DEFAULT_MAX_DECODE_BYTES;
    while rejected - accepted > 1 {
        let candidate = usize::midpoint(accepted, rejected);
        match decode(&control, candidate) {
            Ok(pixels) => {
                assert_eq!(pixels, [128.0]);
                accepted = candidate;
            }
            Err(error) => {
                assert!(
                    matches!(
                        error,
                        DecodeError::Validation(ValidationError::ImageTooLarge)
                            | DecodeError::AllocationTooLarge { .. }
                    ),
                    "{error:?}"
                );
                rejected = candidate;
            }
        }
    }
    let cod = control
        .windows(2)
        .position(|w| w == [0xff, 0x52])
        .expect("COD");
    // Position-major orders also keep a place in every component and
    // resolution. Give the RLCP control the same remaining budget.
    let order_bytes = |order| {
        let mut bytes = control.clone();
        bytes[cod + 5] = order;
        let image = Image::new(&bytes, &DecodeSettings::default()).expect("parse fixture");
        let tiles = crate::j2c::tile::parse(
            &mut crate::reader::BitCursor::new(image.tile_part_bytes),
            &image.main_header,
            0,
        )
        .expect("parse tile");
        crate::j2c::progression::PacketPlan::new(&tiles[0], 0, &StructureWork::default())
            .expect("packet order")
            .owned_bytes()
    };
    for order in [2, 3, 4] {
        let mut bytes = control.clone();
        // Every packet is empty, so the payload is valid in all orders.
        bytes[cod + 5] = order;
        let extra_bytes = order_bytes(order) - order_bytes(control[cod + 5]);
        for baseline in [accepted - 1, accepted, rejected] {
            assert_eq!(
                decode(&bytes, baseline - extra_bytes),
                decode(&control, baseline),
                "order={order}, baseline={baseline}"
            );
        }
    }
}

/// A layer record keeps its segment range in 8 bytes, tells a layer whose
/// packet is unread from one that contributed no segments, and refuses a
/// range it can't hold rather than truncating it.
#[test]
fn layer_records_keep_their_segment_ranges() {
    use crate::j2c::build::LayerRecord;

    assert_eq!(size_of::<LayerRecord>(), 8);
    assert_eq!(LayerRecord::UNREAD.segment_shares(), None);
    for range in [0..0, 0..3, 7..7, 41..48] {
        let layer = LayerRecord::with_segments(range.clone()).expect("range fits");
        assert_eq!(layer.segment_shares(), Some(range));
    }
    let last = u32::MAX as usize;
    assert_eq!(
        LayerRecord::with_segments(last - 2..last - 1).and_then(LayerRecord::segment_shares),
        Some(last - 2..last - 1)
    );
    assert!(LayerRecord::with_segments(last..last + 1).is_none());
    assert!(LayerRecord::with_segments(0..last).is_none());
    let start = core::hint::black_box(5);
    assert!(LayerRecord::with_segments(start..start - 2).is_none());
}
