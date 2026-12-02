// SPDX-License-Identifier: MIT OR Apache-2.0

//! Batch groups of tiled images larger than a command buffer's device
//! budget.

use std::num::NonZeroUsize;

use j2k::{BackendRequest, BatchDecodeOptions, BatchLayout, EncodedImage, PreparedImageOperation};
use j2k_core::{PixelFormat, Rect};
use j2k_metal_support::{MetalImageDestination, MetalImageLayout};
use objc2::Message as _;

use super::tiled_group_tests::{cpu_images_in, single_tile, tiled};
use super::{MetalBatchDecodeResult, MetalBatchDecoder};
use crate::decoder::{
    planned_group_bytes_for_test, reset_tile_groups_for_test, set_tile_group_budget_for_test,
    tile_groups_for_test,
};
use crate::engine::{
    peak_direct_command_buffer_bytes_for_test, reset_peak_direct_command_buffer_bytes_for_test,
};
use crate::{Error, J2kDecoder, MetalDecodeRequest};

/// Tiles of each fixture image.
const TILES: usize = 12;

/// Sets the device budget of tile groups and batch runs on this thread
/// until dropped.
struct Budget;

impl Budget {
    fn set(bytes: usize) -> Self {
        set_tile_group_budget_for_test(Some(bytes));
        Self
    }
}

impl Drop for Budget {
    fn drop(&mut self) {
        set_tile_group_budget_for_test(None);
    }
}

const fn format(components: u16) -> PixelFormat {
    if components == 1 {
        PixelFormat::Gray8
    } else {
        PixelFormat::Rgb8
    }
}

/// The device bytes the single-image route charges one fixture image as
/// one group of all its tiles.
fn whole_image_bytes(components: u16, ht: bool) -> usize {
    let bytes = tiled(components, ht, 0);
    reset_tile_groups_for_test();
    J2kDecoder::new(&bytes)
        .expect("Metal decoder")
        .decode_request_to_device(MetalDecodeRequest::full(
            format(components),
            BackendRequest::Metal,
        ))
        .expect("single-image decode");
    assert_eq!(
        tile_groups_for_test(),
        1,
        "one group under the default budget"
    );
    planned_group_bytes_for_test()
}

/// The most device bytes the direct single-tile fixture holds in one
/// command buffer.
fn single_image_bytes(components: u16, ht: bool) -> usize {
    let bytes = single_tile(components, ht, 0);
    reset_peak_direct_command_buffer_bytes_for_test();
    J2kDecoder::new(&bytes)
        .expect("Metal decoder")
        .decode_request_to_device(MetalDecodeRequest::full(
            format(components),
            BackendRequest::Metal,
        ))
        .expect("single-tile decode");
    peak_direct_command_buffer_bytes_for_test()
}

fn inputs(components: u16, ht: bool, count: u32) -> Vec<EncodedImage> {
    (0..count)
        .map(|seed| EncodedImage::full(tiled(components, ht, seed)))
        .collect()
}

fn decoder(layout: BatchLayout) -> MetalBatchDecoder {
    let mut options = BatchDecodeOptions::default();
    options.layout = layout;
    MetalBatchDecoder::system_default_with_options(options).expect("Metal decoder")
}

/// The images of a batch result's resident groups, by input index.
fn resident_images(result: MetalBatchDecodeResult, count: usize) -> Vec<Vec<u8>> {
    let (groups, errors, group_errors) = result.into_parts();
    assert!(errors.is_empty(), "{errors:?}");
    assert!(group_errors.is_empty(), "{group_errors:?}");
    let mut images = vec![Vec::new(); count];
    for group in groups {
        let resident = group.resident_batch().expect("resident storage");
        // SAFETY: the group completed and nothing writes its storage.
        let bytes = unsafe {
            j2k_metal_support::checked_buffer_read_vec::<u8>(
                resident.metal_buffer(),
                resident.byte_offset(),
                resident.byte_len(),
            )
        }
        .expect("resident bytes");
        let stride = resident.image_stride_bytes();
        for (position, &index) in group.source_indices().iter().enumerate() {
            images[index] = bytes[position * stride..][..stride].to_vec();
        }
    }
    images
}

/// A dense destination for `count` images of `dimensions` in `fmt`.
fn destination(
    decoder: &MetalBatchDecoder,
    dimensions: (u32, u32),
    fmt: PixelFormat,
    count: usize,
) -> MetalImageDestination {
    let row_bytes = dimensions.0 as usize * fmt.bytes_per_pixel();
    let image_bytes = row_bytes * dimensions.1 as usize;
    let buffer = j2k_metal_support::checked_shared_buffer(
        decoder.backend_session().device(),
        image_bytes * count,
    )
    .expect("destination buffer");
    let layout = MetalImageLayout::new_batch(0, dimensions, row_bytes, fmt, count, image_bytes)
        .expect("destination layout");
    // SAFETY: the new buffer is written only by the decode it is passed to,
    // and read after that decode completes.
    unsafe { MetalImageDestination::from_exclusive_buffer(buffer, layout) }.expect("destination")
}

/// The images of a completed `destination`.
fn destination_images(destination: &MetalImageDestination) -> Vec<Vec<u8>> {
    let layout = destination.layout();
    // SAFETY: the decode writing the destination completed.
    let bytes = unsafe {
        j2k_metal_support::checked_buffer_read_vec::<u8>(
            destination.raw_buffer(),
            layout.byte_offset(),
            layout.byte_len(),
        )
    }
    .expect("destination bytes");
    bytes
        .chunks(layout.image_stride_bytes())
        .map(<[u8]>::to_vec)
        .collect()
}

/// Tile groups and the most device bytes one command buffer held, since
/// the counters were last reset.
fn counted() -> (usize, usize) {
    (
        tile_groups_for_test(),
        peak_direct_command_buffer_bytes_for_test(),
    )
}

fn reset_counters() {
    reset_tile_groups_for_test();
    reset_peak_direct_command_buffer_bytes_for_test();
}

/// A batch whose tiled images are each over the device budget decodes
/// every image a group of tiles at a time, in the batch layout, to the
/// CPU's pixels, and no command buffer holds more than the budget. The
/// group's one command buffer held every image's whole working set: 3 GiB
/// for a 16384 x 16384 Gray8 image in 1024 x 1024 tiles, and as much again
/// for each more image of the batch.
#[test]
fn tiled_batch_images_over_the_budget_decode_a_tile_group_at_a_time() {
    if !j2k_test_support::metal_runtime_gate(module_path!())
        || !j2k_test_support::run_under_metal_api_validation(
            module_path!(),
            "tiled_batch_images_over_the_budget_decode_a_tile_group_at_a_time",
        )
    {
        return;
    }
    for ht in [false, true] {
        for components in [1, 3] {
            let budget = whole_image_bytes(components, ht) / 3;
            let layouts: &[BatchLayout] = if components == 1 {
                &[BatchLayout::Nchw]
            } else {
                &[BatchLayout::Nhwc, BatchLayout::Nchw]
            };
            for &layout in layouts {
                for count in [1, 3] {
                    let label =
                        format!("ht={ht} components={components} {layout:?} images={count}");
                    let inputs = inputs(components, ht, count);
                    let expected = cpu_images_in(&inputs, layout);
                    let _budget = Budget::set(budget);
                    reset_counters();
                    let result = decoder(layout).decode_batch(inputs).expect("decode batch");
                    let (groups, peak) = counted();
                    assert_eq!(resident_images(result, count as usize), expected, "{label}");
                    let count = count as usize;
                    assert!(
                        (3 * count..=TILES * count).contains(&groups),
                        "{label}: {groups} tile groups for a third of each image's bytes"
                    );
                    assert!(
                        peak <= budget,
                        "{label}: a command buffer held {peak} bytes over its {budget}-byte budget"
                    );
                }
            }
        }
    }
}

/// A decode of the prepared batch through one resident entry point.
type ResidentDecode<'a> = &'a dyn Fn(&mut MetalBatchDecoder) -> MetalBatchDecodeResult;

/// The fixtures the entry-point tests decode: two images of each.
const ENTRY_POINT_CASES: [(u16, bool, BatchLayout); 2] =
    [(1, false, BatchLayout::Nhwc), (3, true, BatchLayout::Nchw)];

/// Every resident batch entry point decodes a tiled image over the budget
/// a tile group at a time, to the CPU's pixels.
#[test]
fn every_resident_entry_point_decodes_tiled_images_over_the_budget_in_groups() {
    if !j2k_test_support::metal_runtime_gate(module_path!())
        || !j2k_test_support::run_under_metal_api_validation(
            module_path!(),
            "every_resident_entry_point_decodes_tiled_images_over_the_budget_in_groups",
        )
    {
        return;
    }
    for (components, ht, layout) in ENTRY_POINT_CASES {
        let budget = whole_image_bytes(components, ht) / 3;
        let inputs = inputs(components, ht, 2);
        let expected = cpu_images_in(&inputs, layout);
        let _budget = Budget::set(budget);
        let mut decoder = decoder(layout);
        let prepared = decoder.prepare(inputs).expect("prepare");
        let group = &prepared.groups()[0];
        let (w, h) = group.info().dimensions;
        let workers = NonZeroUsize::new(4).expect("workers");
        let roi = Rect { x: 0, y: 0, w, h };
        let operations: Vec<_> = group
            .images()
            .iter()
            .map(|image| PreparedImageOperation::new(image, roi, 0))
            .collect();
        let entry_points: [(&str, ResidentDecode<'_>); 5] = [
            ("decode_prepared", &|d| {
                d.decode_prepared(&prepared).expect("decode")
            }),
            ("submit_prepared", &|d| {
                d.submit_prepared(&prepared)
                    .expect("submit")
                    .wait()
                    .expect("wait")
            }),
            ("decode_prepared_cooperative", &|d| {
                d.decode_prepared_cooperative(&prepared, workers)
                    .expect("decode")
            }),
            ("decode_operations", &|d| {
                d.decode_operations(&operations).expect("decode")
            }),
            ("decode_prepared_group", &|d| MetalBatchDecodeResult {
                groups: vec![d.decode_prepared_group(group).expect("decode")],
                errors: Vec::new(),
                group_errors: Vec::new(),
            }),
        ];
        for (name, decode) in entry_points {
            let label = format!("{name} components={components} ht={ht}");
            reset_counters();
            let images = resident_images(decode(&mut decoder), 2);
            let (groups, peak) = counted();
            assert_eq!(images, expected, "{label}");
            assert!(groups >= 6, "{label}: several tile groups an image");
            assert!(peak <= budget, "{label}: a command buffer over the budget");
        }
    }
}

/// Every batch entry point that decodes into a caller's destination decodes
/// a tiled image over the budget a tile group at a time, to the CPU's
/// pixels.
#[test]
fn every_destination_entry_point_decodes_tiled_images_over_the_budget_in_groups() {
    if !j2k_test_support::metal_runtime_gate(module_path!())
        || !j2k_test_support::run_under_metal_api_validation(
            module_path!(),
            "every_destination_entry_point_decodes_tiled_images_over_the_budget_in_groups",
        )
    {
        return;
    }
    for (components, ht, layout) in ENTRY_POINT_CASES {
        let budget = whole_image_bytes(components, ht) / 3;
        let fmt = format(components);
        let inputs = inputs(components, ht, 2);
        let expected = cpu_images_in(&inputs, layout);
        let _budget = Budget::set(budget);
        let mut decoder = decoder(layout);
        let prepared = decoder.prepare(inputs).expect("prepare");
        let group = &prepared.groups()[0];
        let dimensions = group.info().dimensions;
        for name in [
            "decode_prepared_group_into",
            "submit_prepared_group_into",
            "submit_prepared_groups_into",
        ] {
            let into = destination(&decoder, dimensions, fmt, 2);
            // SAFETY: the same buffer, written only by this decode and read
            // after it completes.
            let submitted = unsafe {
                MetalImageDestination::from_exclusive_buffer(
                    into.raw_buffer().retain(),
                    into.layout(),
                )
            }
            .expect("submitted destination");
            reset_counters();
            match name {
                "decode_prepared_group_into" => decoder
                    .decode_prepared_group_into(group, &submitted)
                    .expect("decode"),
                "submit_prepared_group_into" => {
                    decoder
                        .submit_prepared_group_into(group, submitted)
                        .expect("submit")
                        .wait()
                        .expect("wait");
                }
                _ => {
                    decoder
                        .submit_prepared_groups_into([(group, submitted)])
                        .expect("submit")
                        .pop()
                        .expect("one group")
                        .expect("submitted group")
                        .wait()
                        .expect("wait");
                }
            }
            let (groups, peak) = counted();
            let label = format!("{name} components={components} ht={ht}");
            assert_eq!(destination_images(&into), expected, "{label}");
            assert!(groups >= 6, "{label}: several tile groups an image");
            assert!(peak <= budget, "{label}: a command buffer over the budget");
        }
    }
}

/// Tiled images that each fit the budget, but not together, decode in runs
/// of whole images into their places in the group's output, no command
/// buffer holding more than the budget.
#[test]
fn tiled_batch_images_that_fit_alone_decode_in_runs_under_the_budget() {
    if !j2k_test_support::metal_runtime_gate(module_path!())
        || !j2k_test_support::run_under_metal_api_validation(
            module_path!(),
            "tiled_batch_images_that_fit_alone_decode_in_runs_under_the_budget",
        )
    {
        return;
    }
    for (components, ht) in [(1, false), (3, true)] {
        // Two images fit together, three don't.
        let budget = whole_image_bytes(components, ht) * 5 / 2;
        let inputs = inputs(components, ht, 5);
        let expected = cpu_images_in(&inputs, BatchLayout::Nchw);
        let _budget = Budget::set(budget);
        reset_counters();
        let result = decoder(BatchLayout::Nchw)
            .decode_batch(inputs)
            .expect("decode batch");
        let (groups, peak) = counted();
        let label = format!("components={components} ht={ht}");
        assert_eq!(resident_images(result, 5), expected, "{label}");
        assert_eq!(groups, 0, "{label}: no image needs its tiles in groups");
        assert!(
            peak <= budget,
            "{label}: {peak} bytes over a {budget}-byte budget"
        );
    }
}

/// A tile that alone needs more device memory than the budget fails its
/// group with the allocation-size error, as it does for a single image,
/// and before any of the image's tiles is decoded.
#[test]
fn a_tiled_batch_image_with_a_tile_over_the_budget_fails_cleanly() {
    if !j2k_test_support::metal_runtime_gate(module_path!()) {
        return;
    }
    let inputs = inputs(1, false, 2);
    let _budget = Budget::set(4096);
    reset_counters();
    let (groups, errors, group_errors) = decoder(BatchLayout::Nchw)
        .decode_batch(inputs.clone())
        .expect("decode batch")
        .into_parts();
    assert!(
        groups.is_empty() && errors.is_empty(),
        "{groups:?} {errors:?}"
    );
    assert_eq!(group_errors.len(), 1, "{group_errors:?}");
    assert_eq!(group_errors[0].source_indices(), [0, 1]);
    assert!(
        matches!(
            group_errors[0].source(),
            Error::MetalSupport {
                source: j2k_metal_support::MetalSupportError::BufferAllocationTooLarge {
                    cap: 4096,
                    ..
                },
                ..
            }
        ),
        "{:?}",
        group_errors[0].source()
    );
    assert_eq!(counted().0, 0, "no tile group decoded");

    let mut decoder = decoder(BatchLayout::Nchw);
    let prepared = decoder.prepare(inputs).expect("prepare");
    let group = &prepared.groups()[0];
    let into = destination(&decoder, group.info().dimensions, PixelFormat::Gray8, 2);
    let error = decoder
        .decode_prepared_group_into(group, &into)
        .expect_err("a 64 x 64 tile is over a 4 KiB budget");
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

/// Exact operations group by their output contract, not the source tile
/// layout. A single-tile plan that cannot be split must not make the mixed
/// group's command buffer exceed the budget enabled by its tiled peer.
#[test]
fn a_mixed_layout_operation_group_rejects_an_unsplittable_plan_over_budget() {
    if !j2k_test_support::metal_runtime_gate(module_path!()) {
        return;
    }
    let mut decoder = decoder(BatchLayout::Nchw);
    let prepared = decoder
        .prepare(vec![
            EncodedImage::full(single_tile(1, false, 0)),
            EncodedImage::full(tiled(1, false, 1)),
        ])
        .expect("prepare mixed tile layouts");
    assert_eq!(
        prepared.groups().len(),
        2,
        "tile layouts prepare separately"
    );
    let roi = Rect::full(prepared.groups()[0].info().dimensions);
    let operations = [
        PreparedImageOperation::new(&prepared.groups()[0].images()[0], roi, 0),
        PreparedImageOperation::new(&prepared.groups()[1].images()[0], roi, 0),
    ];
    let budget = single_image_bytes(1, false) - 1;
    let _budget = Budget::set(budget);
    reset_counters();
    let (groups, errors, group_errors) = decoder
        .decode_operations(&operations)
        .expect("report the group error")
        .into_parts();
    assert!(
        groups.is_empty() && errors.is_empty(),
        "{groups:?} {errors:?}"
    );
    assert_eq!(group_errors.len(), 1, "{group_errors:?}");
    assert_eq!(group_errors[0].source_indices(), [0, 1]);
    assert!(
        matches!(
            group_errors[0].source(),
            Error::MetalSupport {
                message,
                source: j2k_metal_support::MetalSupportError::BufferAllocationTooLarge {
                    requested,
                    cap,
                },
            } if message.contains("single-tile image") && *requested > *cap && *cap == budget
        ),
        "{:?}",
        group_errors[0].source()
    );
    assert_eq!(counted().0, 0, "no tiled work was submitted");
}
