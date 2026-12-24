// SPDX-License-Identifier: MIT OR Apache-2.0

//! Grouped tile copies validate every destination slot before any blit.

use super::*;
use crate::buffers::{checked_fill_buffer_u8, new_shared_buffer};

const DIMENSIONS: (u32, u32) = (16, 8);
const TILE_BYTES: usize = 16 * 8 * 3;
const CANARY: u8 = 0xEE;

fn source_tile(runtime: &MetalRuntime, value: u8) -> Result<Surface, Error> {
    let buffer = new_shared_buffer(&runtime.device, TILE_BYTES)?;
    checked_fill_buffer_u8(&buffer, TILE_BYTES, value, "grouped output test source")?;
    Surface::from_metal_buffer(buffer, DIMENSIONS, PixelFormat::Rgb8)
}

fn output_with_canary(
    session: &crate::MetalBackendSession,
    tile_capacity: usize,
) -> crate::MetalBatchOutputBuffer {
    let output = crate::MetalBatchOutputBuffer::new_rgb8_tiles(session, DIMENSIONS, tile_capacity)
        .expect("output buffer");
    checked_fill_buffer_u8(
        output.buffer_trusted(),
        output.byte_len(),
        CANARY,
        "grouped output test canary",
    )
    .expect("fill canary");
    output
}

fn output_bytes(output: &crate::MetalBatchOutputBuffer) -> Vec<u8> {
    crate::buffers::checked_buffer_slice::<u8>(
        output.buffer_trusted(),
        output.byte_len(),
        "grouped output test readback",
    )
    .expect("output bytes")
}

#[test]
fn grouped_copy_rejects_a_slot_past_the_output_before_encoding_any_blit() {
    if !should_run_metal_runtime() {
        return;
    }
    let session = crate::MetalBackendSession::system_default().expect("Metal backend session");
    let runtime = session.runtime_result().as_ref().expect("Metal runtime");

    // Slot 0 fits a one-slot output; slots 1 and 3 lie past its end.
    for indices in [&[0_usize, 1][..], &[3], &[usize::MAX]] {
        let output = output_with_canary(&session, 1);
        let tiles = indices
            .iter()
            .map(|_| source_tile(runtime, 0x11))
            .collect::<Vec<_>>();
        let result = copy_grouped_surfaces_to_output(
            runtime, &output, DIMENSIONS, TILE_BYTES, indices, tiles, 0,
        );
        let last = *indices.last().expect("one index");
        match result {
            Err(Error::Buffer(j2k_core::BufferError::OutputTooSmall { required, have })) => {
                let expected = last
                    .checked_add(1)
                    .and_then(|slots| slots.checked_mul(TILE_BYTES));
                assert_eq!(Some(required), expected);
                assert_eq!(have, TILE_BYTES);
            }
            Err(Error::Buffer(j2k_core::BufferError::SizeOverflow { .. })) => {
                assert_eq!(last, usize::MAX);
            }
            Err(error) => panic!("{indices:?}: unexpected error: {error}"),
            Ok(_) => panic!("{indices:?}: a slot past the output must be rejected"),
        }
        // The in-range tile of a rejected group is not copied either.
        assert!(
            output_bytes(&output).iter().all(|&byte| byte == CANARY),
            "{indices:?}: a rejected group must not write the output"
        );
    }
}

#[test]
fn grouped_copy_rejects_a_tile_larger_than_one_output_slot() {
    if !should_run_metal_runtime() {
        return;
    }
    let session = crate::MetalBackendSession::system_default().expect("Metal backend session");
    let runtime = session.runtime_result().as_ref().expect("Metal runtime");
    let output = output_with_canary(&session, 2);

    let result = copy_grouped_surfaces_to_output(
        runtime,
        &output,
        DIMENSIONS,
        TILE_BYTES + 1,
        &[0],
        Vec::from([source_tile(runtime, 0x11)]),
        0,
    );

    assert!(matches!(result, Err(Error::UnsupportedMetalRequest { .. })));
    assert!(output_bytes(&output).iter().all(|&byte| byte == CANARY));
}

#[test]
fn grouped_copy_writes_each_tile_into_its_own_slot() {
    if !should_run_metal_runtime() {
        return;
    }
    let session = crate::MetalBackendSession::system_default().expect("Metal backend session");
    let runtime = session.runtime_result().as_ref().expect("Metal runtime");
    let output = output_with_canary(&session, 3);

    let copied = copy_grouped_surfaces_to_output(
        runtime,
        &output,
        DIMENSIONS,
        TILE_BYTES,
        &[2, 0],
        Vec::from([source_tile(runtime, 0x22), source_tile(runtime, 0x44)]),
        0,
    )
    .expect("both slots are inside the output");

    assert_eq!(copied.len(), 2);
    for (index, surface) in copied {
        let surface = surface.expect("copied tile");
        let expected = if index == 2 { 0x22 } else { 0x44 };
        assert!(surface
            .as_bytes()
            .expect("tile bytes")
            .iter()
            .all(|&byte| byte == expected));
    }
    let bytes = output_bytes(&output);
    assert!(bytes[..TILE_BYTES].iter().all(|&byte| byte == 0x44));
    assert!(bytes[TILE_BYTES..2 * TILE_BYTES]
        .iter()
        .all(|&byte| byte == CANARY));
    assert!(bytes[2 * TILE_BYTES..].iter().all(|&byte| byte == 0x22));
}
