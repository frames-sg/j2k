// SPDX-License-Identifier: MIT OR Apache-2.0

//! Full-image explicit Metal decodes of multi-tile codestreams.

use super::*;
use crate::decoder::tiled::{
    hook_tile_groups_for_test, planned_group_bytes_for_test, reset_tile_groups_for_test,
    set_rejected_tile_group_for_test, set_tile_group_budget_for_test, tile_groups_for_test,
};

mod bands;
mod into;
mod requests;
use crate::engine::{
    metal_command_buffers_for_test, peak_direct_command_buffer_bytes_for_test,
    reset_metal_command_buffers_for_test, reset_peak_direct_command_buffer_bytes_for_test,
    reset_retired_tier1_status_checks_for_test, retired_tier1_status_checks_for_test,
};

/// 4 x 3 tiles of 64 x 64 whose last column and row are 8 samples, so edge
/// tiles take fewer decomposition levels than the interior ones would.
const DIMENSIONS: (u32, u32) = (200, 136);
const TILE: (u32, u32) = (64, 64);
const TILES: usize = 12;

fn tiled_fixture(components: u16, ht: bool) -> Vec<u8> {
    let (width, height) = DIMENSIONS;
    let pixels = match components {
        1 => j2k_test_support::patterned_gray8(width, height),
        _ => j2k_test_support::patterned_rgb8(width, height),
    };
    let options = j2k_native::EncodeOptions {
        reversible: true,
        tile_size: Some(TILE),
        ..j2k_native::EncodeOptions::default()
    };
    let encode = if ht {
        j2k_native::encode_htj2k
    } else {
        j2k_native::encode
    };
    let bytes = encode(&pixels, width, height, components, 8, false, &options)
        .expect("encode tiled fixture");
    assert_eq!(
        J2kDecoder::new(&bytes)
            .expect("tiled fixture decoder")
            .inner()
            .info()
            .tile_layout
            .map(|grid| grid.tiles_x * grid.tiles_y),
        Some(u32::try_from(TILES).expect("tile count fits u32")),
        "fixture tile grid"
    );
    bytes
}

fn cpu_pixels(bytes: &[u8], fmt: PixelFormat) -> Vec<u8> {
    J2kDecoder::new(bytes)
        .expect("CPU decoder")
        .decode_request_to_device(MetalDecodeRequest::full(fmt, BackendRequest::Cpu))
        .expect("CPU decode")
        .as_bytes()
        .expect("CPU pixels")
        .into_owned()
}

/// What one explicit Metal decode of `bytes` cost.
struct MetalDecode {
    pixels: Vec<u8>,
    command_buffers: usize,
    tier1_status_checks: usize,
}

fn metal_decode(
    bytes: &[u8],
    fmt: PixelFormat,
    session: Option<&MetalBackendSession>,
) -> MetalDecode {
    let mut decoder = J2kDecoder::new(bytes).expect("Metal decoder");
    let request = MetalDecodeRequest::full(fmt, BackendRequest::Metal);
    reset_metal_command_buffers_for_test();
    reset_retired_tier1_status_checks_for_test();
    let surface = match session {
        Some(session) => decoder.decode_request_to_device_with_session(request, session),
        None => decoder.decode_request_to_device(request),
    }
    .expect("explicit Metal tiled decode");
    let command_buffers = metal_command_buffers_for_test();
    let tier1_status_checks = retired_tier1_status_checks_for_test();
    assert_eq!(surface.backend_kind(), BackendKind::Metal);
    assert_eq!(surface.residency(), SurfaceResidency::MetalResidentDecode);
    MetalDecode {
        pixels: surface.as_bytes().expect("Metal pixels").into_owned(),
        command_buffers,
        tier1_status_checks,
    }
}

/// A multi-tile image decodes in one command buffer, plus the one that
/// shares classic Tier-1 with the CPU pool, and its tiles' code blocks share
/// one Tier-1 dispatch per component. Decoding tile by tile through the
/// native decoder's hooks committed and waited on a command buffer for every
/// sub-band, inverse transform and store of every tile, and the first
/// all-tile plan still ran one Tier-1 dispatch per tile and component.
#[test]
fn tiled_full_decode_batches_every_tile_into_one_command_buffer() {
    use PixelFormat::{Gray16, Gray8, Rgb16, Rgb8};

    if !should_run_metal_runtime()
        || !j2k_test_support::run_under_metal_api_validation(
            module_path!(),
            "tiled_full_decode_batches_every_tile_into_one_command_buffer",
        )
    {
        return;
    }
    // RGBA output of a three-component image takes another route on Metal,
    // tiled or not.
    let cases = [(1, Gray8), (1, Gray16), (3, Rgb8), (3, Rgb16)];
    for ht in [false, true] {
        for (components, fmt) in cases {
            let label = format!("ht={ht} {fmt:?}");
            let bytes = tiled_fixture(components, ht);
            let expected = cpu_pixels(&bytes, fmt);
            let decoded = metal_decode(&bytes, fmt, None);
            assert_eq!(decoded.pixels, expected, "{label}: Metal matches the CPU");
            assert!(
                decoded.command_buffers <= 2,
                "{label}: {} command buffers for {TILES} tiles",
                decoded.command_buffers
            );
            assert!(
                (1..=usize::from(components)).contains(&decoded.tier1_status_checks),
                "{label}: {} Tier-1 dispatch groups for {TILES} tiles",
                decoded.tier1_status_checks
            );
        }
    }
}

/// The tiles of a classic grayscale image decode their code blocks on the
/// GPU and the CPU pool together, as a colour image's components do, in a
/// command buffer ahead of the transforms and stores; HTJ2K blocks stay on
/// the GPU. The GPU decoded every classic block alone, so a 16384 x 16384
/// Gray8 image in 1024 x 1024 tiles took 570 ms, more than the CPU's 500 ms.
#[test]
fn tiled_classic_gray_decodes_share_tier1_with_the_cpu_pool() {
    if !should_run_metal_runtime()
        || !j2k_test_support::run_under_metal_api_validation(
            module_path!(),
            "tiled_classic_gray_decodes_share_tier1_with_the_cpu_pool",
        )
    {
        return;
    }
    for ht in [false, true] {
        for fmt in [PixelFormat::Gray8, PixelFormat::Gray16] {
            let label = format!("ht={ht} {fmt:?}");
            let bytes = tiled_fixture(1, ht);
            let decoded = metal_decode(&bytes, fmt, None);
            assert_eq!(decoded.pixels, cpu_pixels(&bytes, fmt), "{label}");
            assert_eq!(
                decoded.command_buffers,
                if ht { 1 } else { 2 },
                "{label}: a classic image's shared Tier-1 has a command buffer of its own"
            );
        }
    }
}

/// The session route takes the same all-tile plan as the plain one.
#[test]
fn tiled_full_decode_with_session_matches_cpu() {
    if !should_run_metal_runtime() {
        return;
    }
    let session = MetalBackendSession::system_default().expect("Metal session");
    for ht in [false, true] {
        let bytes = tiled_fixture(3, ht);
        let expected = cpu_pixels(&bytes, PixelFormat::Rgb8);
        let decoded = metal_decode(&bytes, PixelFormat::Rgb8, Some(&session));
        assert_eq!(
            decoded.pixels, expected,
            "ht={ht}: session decode matches the CPU"
        );
        assert!(
            decoded.command_buffers <= 2,
            "ht={ht}: {} command buffers for {TILES} tiles",
            decoded.command_buffers
        );
    }
}

/// A decoder keeps its all-tile plan, so a second decode plans nothing.
#[test]
fn tiled_full_decode_reuses_the_decoder_plan() {
    if !should_run_metal_runtime() {
        return;
    }
    let bytes = tiled_fixture(1, false);
    let expected = cpu_pixels(&bytes, PixelFormat::Gray8);
    let mut decoder = J2kDecoder::new(&bytes).expect("Metal decoder");
    let request = MetalDecodeRequest::full(PixelFormat::Gray8, BackendRequest::Metal);
    let first = decoder
        .decode_request_to_device(request)
        .expect("first tiled decode");
    let plan = decoder
        .tiled_plans
        .gray_plan_for_test()
        .expect("decoder keeps the tiled plan");
    let second = decoder
        .decode_request_to_device(request)
        .expect("second tiled decode");
    assert!(Arc::ptr_eq(
        &plan,
        &decoder
            .tiled_plans
            .gray_plan_for_test()
            .expect("decoder still keeps the tiled plan")
    ));
    assert_eq!(first.as_bytes().expect("first pixels").as_ref(), expected);
    assert_eq!(second.as_bytes().expect("second pixels").as_ref(), expected);
}

/// Restores the default tile-group budget when a test ends.
struct GroupBudget;

impl GroupBudget {
    fn set(budget: usize) -> Self {
        set_tile_group_budget_for_test(Some(budget));
        Self
    }
}

impl Drop for GroupBudget {
    fn drop(&mut self) {
        set_tile_group_budget_for_test(None);
    }
}

/// Makes one tile group of each decode fail as a group whose code blocks
/// the Metal kernels reject does, until the test ends.
struct RejectedGroup;

impl RejectedGroup {
    fn set(index: usize) -> Self {
        set_rejected_tile_group_for_test(Some(index));
        Self
    }
}

impl Drop for RejectedGroup {
    fn drop(&mut self) {
        set_rejected_tile_group_for_test(None);
    }
}

/// One explicit Metal decode of a tiled image.
struct BudgetedDecode {
    pixels: Vec<u8>,
    /// The tile groups it took.
    groups: usize,
    /// The most device bytes one of its command buffers held.
    peak_bytes: usize,
    /// The most device bytes one of its groups was charged, which groups
    /// are split by. It doesn't depend on how much of a classic image's
    /// Tier-1 the CPU pool took, as the bytes command buffers hold do.
    planned_bytes: usize,
}

fn budgeted_decode(bytes: &[u8], fmt: PixelFormat) -> BudgetedDecode {
    reset_tile_groups_for_test();
    reset_peak_direct_command_buffer_bytes_for_test();
    let pixels = metal_decode(bytes, fmt, None).pixels;
    BudgetedDecode {
        pixels,
        groups: tile_groups_for_test(),
        peak_bytes: peak_direct_command_buffer_bytes_for_test(),
        planned_bytes: planned_group_bytes_for_test(),
    }
}

/// A tiled image whose working set is over the device budget decodes in
/// several groups of tiles, each command buffer holding no more than the
/// budget, to the same pixels. One plan of every tile held the whole
/// image's working set until it completed.
#[test]
fn tiled_full_decode_splits_into_groups_under_the_device_budget() {
    if !should_run_metal_runtime()
        || !j2k_test_support::run_under_metal_api_validation(
            module_path!(),
            "tiled_full_decode_splits_into_groups_under_the_device_budget",
        )
    {
        return;
    }
    let cases = [
        (1, PixelFormat::Gray8),
        (3, PixelFormat::Rgb8),
        (3, PixelFormat::Rgb16),
    ];
    for ht in [false, true] {
        for (components, fmt) in cases {
            let label = format!("ht={ht} {fmt:?}");
            let bytes = tiled_fixture(components, ht);
            let expected = cpu_pixels(&bytes, fmt);
            let whole = budgeted_decode(&bytes, fmt);
            assert_eq!(whole.pixels, expected, "{label}: one group matches the CPU");
            assert_eq!(
                whole.groups, 1,
                "{label}: the default budget takes one group"
            );
            assert!(
                whole.peak_bytes <= whole.planned_bytes,
                "{label}: the image held more than it was charged"
            );

            let budget = whole.planned_bytes / 3;
            let _budget = GroupBudget::set(budget);
            let grouped = budgeted_decode(&bytes, fmt);
            assert_eq!(
                grouped.pixels, expected,
                "{label}: tile groups match the CPU"
            );
            assert!(
                (3..=TILES).contains(&grouped.groups),
                "{label}: {} groups for a third of {} bytes",
                grouped.groups,
                whole.planned_bytes
            );
            assert!(
                grouped.peak_bytes <= budget,
                "{label}: a group held {} bytes over its {budget}-byte budget",
                grouped.peak_bytes
            );
        }
    }
}

/// A tile that alone needs more device memory than a group may hold fails
/// with the allocation-size error an oversized single-tile image returns.
#[test]
fn tiled_full_decode_rejects_a_tile_over_the_device_budget() {
    if !should_run_metal_runtime() {
        return;
    }
    let bytes = tiled_fixture(1, false);
    let _budget = GroupBudget::set(4096);
    let error = J2kDecoder::new(&bytes)
        .expect("Metal decoder")
        .decode_request_to_device(MetalDecodeRequest::full(
            PixelFormat::Gray8,
            BackendRequest::Metal,
        ))
        .err()
        .expect("a 64 x 64 tile is over a 4 KiB budget");
    assert!(
        matches!(
            error,
            Error::MetalSupport {
                source: j2k_metal_support::MetalSupportError::BufferAllocationTooLarge {
                    cap: 4096,
                    ..
                },
                ..
            }
        ),
        "{error:?}"
    );
}

/// The routing measurements cover single-tile codestreams, so `Auto` sends a
/// half-size decode of a large single-tile RGB8 image to Metal and keeps the
/// same image on the CPU when it is tiled. Metal decoded a tiled half-size
/// request tile by tile, hundreds of times slower than the CPU.
#[test]
fn auto_keeps_tiled_half_size_decodes_on_the_cpu() {
    if !should_run_metal_runtime() {
        return;
    }
    // The half-size cells are keyed by output size, 1024 x 1024 here.
    let (width, height) = (2048, 2048);
    let pixels = j2k_test_support::gradient_u8(width, height, 3);
    let request =
        MetalDecodeRequest::scaled(PixelFormat::Rgb8, Downscale::Half, BackendRequest::Auto);
    for tile_size in [None, Some((512, 512))] {
        let bytes = j2k_native::encode_htj2k(
            &pixels,
            width,
            height,
            3,
            8,
            false,
            &j2k_native::EncodeOptions {
                reversible: true,
                num_decomposition_levels: 2,
                tile_size,
                ..j2k_native::EncodeOptions::default()
            },
        )
        .expect("encode Auto routing fixture");
        let surface = J2kDecoder::new(&bytes)
            .expect("Auto decoder")
            .decode_request_to_device(request)
            .expect("Auto decode");
        let expected = if tile_size.is_some() {
            BackendKind::Cpu
        } else {
            BackendKind::Metal
        };
        assert_eq!(surface.backend_kind(), expected, "tiles {tile_size:?}");
    }
}
