// SPDX-License-Identifier: MIT OR Apache-2.0

//! `decode_into_metal` of multi-tile codestreams.

use super::*;
use j2k_metal_support::{MetalImageDestination, MetalImageLayout};

/// Bytes before the image in the destination buffer, and past each row.
const OFFSET: usize = 64;
const ROW_PADDING: usize = 6;
const FILL: u8 = 0x5A;

/// Decodes `bytes` into a padded destination at an offset, and returns
/// the buffer's bytes and the command buffers the decode committed.
fn decode_into_padded(
    bytes: &[u8],
    fmt: PixelFormat,
    session: &MetalBackendSession,
) -> (Vec<u8>, usize) {
    let (width, height) = DIMENSIONS;
    let pitch = width as usize * fmt.bytes_per_pixel() + ROW_PADDING;
    let len = OFFSET + pitch * height as usize;
    let buffer =
        j2k_metal_support::checked_shared_buffer_with_bytes(session.device(), &vec![FILL; len])
            .expect("destination buffer");
    let layout = MetalImageLayout::new(OFFSET, DIMENSIONS, pitch, fmt).expect("destination layout");
    // SAFETY: the buffer is fresh and only this decode writes it until the
    // decode returns.
    let destination =
        unsafe { MetalImageDestination::from_exclusive_buffer(buffer.clone(), layout) }
            .expect("destination");
    let mut decoder = J2kDecoder::new(bytes).expect("Metal decoder");
    reset_metal_command_buffers_for_test();
    decoder
        .decode_into_metal_with_session(&destination, session)
        .expect("tiled decode into a destination");
    let command_buffers = metal_command_buffers_for_test();
    // SAFETY: the decode completed and nothing else writes the buffer.
    let contents = unsafe { j2k_metal_support::checked_buffer_read_vec::<u8>(&buffer, 0, len) }
        .expect("destination contents");
    (contents, command_buffers)
}

/// A tiled image decodes into the caller's destination a group of tiles at
/// a time: the image's rows match the CPU and bytes outside them are not
/// written, in one group or several. `decode_into_metal` rejected every
/// tiled image with `MetalDirectFallback`.
#[test]
fn tiled_decode_into_metal_writes_the_destination_rows() {
    if !should_run_metal_runtime()
        || !j2k_test_support::run_under_metal_api_validation(
            module_path!(),
            "tiled_decode_into_metal_writes_the_destination_rows",
        )
    {
        return;
    }
    let session = MetalBackendSession::system_default().expect("Metal session");
    let cases = [
        (1, PixelFormat::Gray8),
        (1, PixelFormat::Gray16),
        (3, PixelFormat::Rgb8),
    ];
    for ht in [false, true] {
        for (components, fmt) in cases {
            let bytes = tiled_fixture(components, ht);
            let expected = cpu_pixels(&bytes, fmt);
            let row_bytes = DIMENSIONS.0 as usize * fmt.bytes_per_pixel();
            let pitch = row_bytes + ROW_PADDING;
            for several_groups in [false, true] {
                let label = format!("ht={ht} {fmt:?} several_groups={several_groups}");
                let _budget = several_groups
                    .then(|| GroupBudget::set(budgeted_decode(&bytes, fmt).planned_bytes / 3));
                let (contents, command_buffers) = decode_into_padded(&bytes, fmt, &session);
                assert!(
                    contents[..OFFSET].iter().all(|&byte| byte == FILL),
                    "{label}: bytes before the image"
                );
                let image = &contents[OFFSET..];
                for (row, expected_row) in expected.chunks(row_bytes).enumerate() {
                    let start = row * pitch;
                    assert_eq!(
                        &image[start..start + row_bytes],
                        expected_row,
                        "{label}: row {row}"
                    );
                    assert!(
                        image[start + row_bytes..start + pitch]
                            .iter()
                            .all(|&byte| byte == FILL),
                        "{label}: padding of row {row}"
                    );
                }
                if !several_groups {
                    assert!(
                        command_buffers <= 3,
                        "{label}: {command_buffers} command buffers"
                    );
                }
            }
        }
    }
}

/// A tile group whose code blocks the Metal kernels reject fails a decode
/// into a destination with `MetalDirectFallback`, which
/// `decode_request_to_device` then decodes; the destination never takes the
/// native decoder's hooks.
#[test]
fn tiled_decode_into_metal_of_a_rejected_group_is_a_direct_fallback() {
    if !should_run_metal_runtime() {
        return;
    }
    let session = MetalBackendSession::system_default().expect("Metal session");
    let fmt = PixelFormat::Rgb8;
    let bytes = tiled_fixture(3, false);
    let _budget = GroupBudget::set(budgeted_decode(&bytes, fmt).planned_bytes / 3);
    let _rejected = RejectedGroup::set(1);
    let (width, height) = DIMENSIONS;
    let pitch = width as usize * fmt.bytes_per_pixel();
    let buffer = j2k_metal_support::checked_shared_buffer_for_len::<u8>(
        session.device(),
        pitch * height as usize,
    )
    .expect("destination buffer");
    let bytes_in_image = pitch * height as usize;
    // SAFETY: the buffer is new and nothing else uses it yet.
    unsafe { j2k_metal_support::checked_buffer_fill_bytes(&buffer, 0, bytes_in_image, 0xA5) }
        .expect("fill destination");
    let layout = MetalImageLayout::new(0, DIMENSIONS, pitch, fmt).expect("destination layout");
    // SAFETY: the buffer is fresh and only this decode writes it until the
    // decode returns.
    let destination =
        unsafe { MetalImageDestination::from_exclusive_buffer(buffer.clone(), layout) }
            .expect("destination");
    reset_tile_groups_for_test();
    let error = J2kDecoder::new(&bytes)
        .expect("Metal decoder")
        .decode_into_metal_with_session(&destination, &session)
        .expect_err("a rejected group fails a destination decode");
    assert!(
        matches!(
            error,
            Error::MetalDirectFallback {
                reason: MetalDirectFallbackReason::UnsupportedPlan,
                ..
            }
        ),
        "{error:?}"
    );
    assert_eq!(hook_tile_groups_for_test(), 0);
    // The first group was decoded and copied before the second was rejected:
    // none of its samples may stay behind.
    drop(destination);
    // SAFETY: the decode has returned, so nothing writes the buffer any more.
    let left =
        unsafe { j2k_metal_support::checked_buffer_read_vec::<u8>(&buffer, 0, bytes_in_image) }
            .expect("read destination");
    assert!(left.iter().all(|&byte| byte == 0));
}
