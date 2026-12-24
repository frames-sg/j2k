// SPDX-License-Identifier: MIT OR Apache-2.0

use core::mem::{align_of, offset_of, size_of};

use j2k_core::PixelFormat;
use j2k_metal_support::{MetalImageDestination, MetalImageLayout};

use super::FailedDecodeScrub;
use crate::engine::{
    abi::{
        J2kClassicStatus, J2kFailedStatusScanParams, J2kHtStatus, J2kZeroImageRowsParams,
        J2K_CLASSIC_STATUS_FAIL, J2K_CLASSIC_STATUS_OK, J2K_HT_STATUS_FAIL, J2K_HT_STATUS_OK,
        J2K_HT_STATUS_UNSUPPORTED,
    },
    checked_buffer_slice, commit_and_wait_metal, new_blit_command_encoder, new_command_buffer,
    new_compute_command_encoder, new_private_buffer, new_shared_buffer_with_slice, with_runtime,
    Buffer, DirectStatusCheck, Error, MetalRuntime,
};
use crate::metal_types::prelude::*;

const FILL: u8 = 0xA5;
/// Two padded 5x3 Gray8 images, 8 bytes into the allocation.
const BASE: usize = 8;
const WIDTH: u32 = 5;
const HEIGHT: u32 = 3;
const PITCH: usize = 8;
const IMAGES: usize = 2;
const IMAGE_STRIDE: usize = 32;
const BUFFER_BYTES: usize = 72;

fn layout() -> MetalImageLayout {
    MetalImageLayout::new_batch(
        BASE,
        (WIDTH, HEIGHT),
        PITCH,
        PixelFormat::Gray8,
        IMAGES,
        IMAGE_STRIDE,
    )
    .expect("padded Gray8 group layout")
}

fn scrub_of(buffer: &Buffer) -> FailedDecodeScrub {
    // SAFETY: each test owns `buffer` and reads it only after every command
    // buffer that binds it has completed.
    let destination =
        unsafe { MetalImageDestination::from_exclusive_buffer(buffer.clone(), layout()) }
            .expect("destination within the allocation");
    FailedDecodeScrub::new(&destination).expect("scrub of a validated destination")
}

fn filled_destination(runtime: &MetalRuntime) -> Result<Buffer, Error> {
    new_shared_buffer_with_slice(&runtime.device, &[FILL; BUFFER_BYTES])
}

fn is_pixel(byte: usize) -> bool {
    let Some(relative) = byte.checked_sub(BASE) else {
        return false;
    };
    let (image, in_image) = (relative / IMAGE_STRIDE, relative % IMAGE_STRIDE);
    image < IMAGES && in_image / PITCH < HEIGHT as usize && in_image % PITCH < WIDTH as usize
}

/// Every pixel byte is zero and every other byte still holds the fill.
fn assert_pixels_zeroed(bytes: &[u8]) {
    for (byte, &value) in bytes.iter().enumerate() {
        let expected = if is_pixel(byte) { 0 } else { FILL };
        assert_eq!(value, expected, "byte {byte}");
    }
}

fn assert_untouched(bytes: &[u8]) {
    assert!(
        bytes.iter().all(|&value| value == FILL),
        "a decode that did not fail must leave the destination as the stores wrote it"
    );
}

fn ht_statuses(runtime: &MetalRuntime, codes: &[u32]) -> Result<DirectStatusCheck, Error> {
    let statuses = codes
        .iter()
        .map(|&code| J2kHtStatus {
            code,
            detail: 7,
            ..J2kHtStatus::default()
        })
        .collect::<Vec<_>>();
    Ok(DirectStatusCheck::Ht {
        buffer: new_shared_buffer_with_slice(&runtime.device, &statuses)?,
        len: statuses.len(),
        dispatches: 1,
        refinement_dispatches: 0,
        source_indices: None,
        recyclable_status: None,
    })
}

fn classic_statuses(runtime: &MetalRuntime, codes: &[u32]) -> Result<(Buffer, usize), Error> {
    let statuses = codes
        .iter()
        .map(|&code| J2kClassicStatus {
            code,
            detail: 9,
            ..J2kClassicStatus::default()
        })
        .collect::<Vec<_>>();
    Ok((
        new_shared_buffer_with_slice(&runtime.device, &statuses)?,
        statuses.len(),
    ))
}

/// The destination after one command buffer that ends with the scrub pass
/// for `status_checks`.
fn destination_after_scrub_pass(
    runtime: &MetalRuntime,
    status_checks: &[DirectStatusCheck],
) -> Result<Vec<u8>, Error> {
    let destination = filled_destination(runtime)?;
    let scrub = scrub_of(&destination);
    let command_buffer = new_command_buffer(&runtime.queue)?;
    let encoder = new_compute_command_encoder(&command_buffer)?;
    let pass = scrub.encode_for_failed_statuses(runtime, &encoder, status_checks);
    encoder.endEncoding();
    pass?;
    commit_and_wait_metal(&command_buffer)?;
    checked_buffer_slice::<u8>(&destination, BUFFER_BYTES, "scrubbed destination")
}

#[test]
fn scrub_parameters_match_the_shader_abi() {
    assert_eq!(size_of::<J2kFailedStatusScanParams>(), 16);
    assert_eq!(align_of::<J2kFailedStatusScanParams>(), 4);
    assert_eq!(size_of::<J2kZeroImageRowsParams>(), 32);
    assert_eq!(align_of::<J2kZeroImageRowsParams>(), 8);
    assert_eq!(offset_of!(J2kZeroImageRowsParams, row_pitch), 8);
    assert_eq!(offset_of!(J2kZeroImageRowsParams, row_bytes), 16);
    assert_eq!(offset_of!(J2kZeroImageRowsParams, images), 24);
    // The scan reads a record's first word as its code, where zero is OK.
    assert_eq!(offset_of!(J2kHtStatus, code), 0);
    assert_eq!(offset_of!(J2kClassicStatus, code), 0);
    assert_eq!(J2K_HT_STATUS_OK, 0);
    assert_eq!(J2K_CLASSIC_STATUS_OK, 0);
}

#[test]
fn scrub_pass_zeroes_pixels_and_keeps_padding_when_a_tier1_status_failed() {
    if !j2k_test_support::metal_runtime_gate(module_path!()) {
        return;
    }
    with_runtime(|runtime| {
        for failure in [J2K_HT_STATUS_FAIL, J2K_HT_STATUS_UNSUPPORTED, u32::MAX] {
            let statuses = ht_statuses(
                runtime,
                &[
                    J2K_HT_STATUS_OK,
                    J2K_HT_STATUS_OK,
                    failure,
                    J2K_HT_STATUS_OK,
                ],
            )?;
            assert_pixels_zeroed(&destination_after_scrub_pass(runtime, &[statuses])?);
        }
        // Any one status buffer of several is enough.
        let (classic, len) = classic_statuses(runtime, &[J2K_CLASSIC_STATUS_FAIL])?;
        let checks = [
            ht_statuses(runtime, &[J2K_HT_STATUS_OK; 3])?,
            DirectStatusCheck::Classic {
                buffer: classic,
                len,
                source_indices: None,
            },
        ];
        assert_pixels_zeroed(&destination_after_scrub_pass(runtime, &checks)?);
        Ok(())
    })
    .expect("scrub pass over failed statuses");
}

#[test]
fn scrub_pass_writes_nothing_when_every_tier1_status_is_ok() {
    if !j2k_test_support::metal_runtime_gate(module_path!()) {
        return;
    }
    with_runtime(|runtime| {
        let (classic, len) = classic_statuses(runtime, &[J2K_CLASSIC_STATUS_OK; 5])?;
        let checks = [
            ht_statuses(runtime, &[J2K_HT_STATUS_OK; 4])?,
            DirectStatusCheck::Classic {
                buffer: classic,
                len,
                source_indices: None,
            },
        ];
        assert_untouched(&destination_after_scrub_pass(runtime, &checks)?);
        // A decode with CPU Tier-1 has no statuses and encodes no pass.
        assert_untouched(&destination_after_scrub_pass(runtime, &[])?);
        Ok(())
    })
    .expect("scrub pass over successful statuses");
}

#[test]
fn scrub_pass_reads_only_its_own_group_of_a_shared_status_buffer() {
    if !j2k_test_support::metal_runtime_gate(module_path!()) {
        return;
    }
    with_runtime(|runtime| {
        let codes = [
            J2K_CLASSIC_STATUS_OK,
            J2K_CLASSIC_STATUS_FAIL,
            J2K_CLASSIC_STATUS_OK,
            J2K_CLASSIC_STATUS_OK,
        ];
        let shared = |status_indices: Vec<usize>| -> Result<DirectStatusCheck, Error> {
            let (buffer, buffer_len) = classic_statuses(runtime, &codes)?;
            Ok(DirectStatusCheck::ClassicShared {
                buffer,
                buffer_len,
                status_indices,
                source_indices: None,
            })
        };
        // Another group's failed block must not clear this group's output.
        assert_untouched(&destination_after_scrub_pass(
            runtime,
            &[shared(Vec::from([0, 2, 3]))?],
        )?);
        assert_pixels_zeroed(&destination_after_scrub_pass(
            runtime,
            &[shared(Vec::from([3, 1]))?],
        )?);
        // An index outside the buffer is rejected instead of read on the GPU.
        let error = destination_after_scrub_pass(runtime, &[shared(Vec::from([4]))?])
            .expect_err("out-of-range status index");
        assert!(matches!(error, Error::MetalStateInvariant { .. }));
        Ok(())
    })
    .expect("scrub pass over a shared status buffer");
}

#[test]
fn fail_closed_zeroes_a_cpu_visible_destination_only_for_an_error() {
    if !j2k_test_support::metal_runtime_gate(module_path!()) {
        return;
    }
    with_runtime(|runtime| {
        let destination = filled_destination(runtime)?;
        let scrub = scrub_of(&destination);
        assert_eq!(scrub.fail_closed(runtime, Ok(17_u8))?, 17);
        assert_untouched(&checked_buffer_slice::<u8>(
            &destination,
            BUFFER_BYTES,
            "destination after a successful decode",
        )?);

        let error = scrub
            .fail_closed::<()>(
                runtime,
                Err(Error::MetalKernel {
                    message: "test decode failure".to_string(),
                }),
            )
            .expect_err("the decode error is returned");
        assert!(
            matches!(error, Error::MetalKernel { ref message } if message == "test decode failure"),
            "a cleared destination keeps the decode's own error: {error:?}"
        );
        assert_pixels_zeroed(&checked_buffer_slice::<u8>(
            &destination,
            BUFFER_BYTES,
            "destination after a failed decode",
        )?);
        Ok(())
    })
    .expect("host scrub of a shared destination");
}

#[test]
fn fail_closed_zeroes_a_private_destination_on_the_gpu() {
    if !j2k_test_support::metal_runtime_gate(module_path!()) {
        return;
    }
    with_runtime(|runtime| {
        let staging = filled_destination(runtime)?;
        let destination = new_private_buffer(&runtime.device, BUFFER_BYTES)?;
        let copy = |source: &Buffer, target: &Buffer| -> Result<(), Error> {
            let command_buffer = new_command_buffer(&runtime.queue)?;
            let blit = new_blit_command_encoder(&command_buffer)?;
            let copied = blit.copy_from_buffer(source, 0, target, 0, BUFFER_BYTES as u64);
            blit.endEncoding();
            copied?;
            commit_and_wait_metal(&command_buffer)
        };
        copy(&staging, &destination)?;

        let scrub = scrub_of(&destination);
        scrub
            .fail_closed::<()>(
                runtime,
                Err(Error::MetalKernel {
                    message: "test decode failure".to_string(),
                }),
            )
            .expect_err("the decode error is returned");

        let readback = new_shared_buffer_with_slice(&runtime.device, &[0x11_u8; BUFFER_BYTES])?;
        copy(&destination, &readback)?;
        assert_pixels_zeroed(&checked_buffer_slice::<u8>(
            &readback,
            BUFFER_BYTES,
            "private destination after a failed decode",
        )?);
        Ok(())
    })
    .expect("GPU scrub of a private destination");
}
