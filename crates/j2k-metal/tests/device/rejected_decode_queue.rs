// SPDX-License-Identifier: MIT OR Apache-2.0

//! Rejected decodes must give their command buffers back to the queue.
//!
//! A Metal command queue hands out no further command buffer while 64
//! uncommitted ones are alive. A decode that is rejected after it created its
//! command buffer drops that buffer uncommitted, and Metal hands command
//! buffers out autoreleased: on a thread that never drains an autorelease
//! pool, a build that does not elide the autoreleased return kept every
//! dropped buffer alive, and the 65th rejected decode blocked forever inside
//! `-[MTLCommandQueue commandBuffer]`.

use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc, Arc,
    },
    time::Duration,
};

use super::*;

/// More than four times the queue's limit of uncommitted command buffers.
const REJECTED_DECODES: usize = 300;
/// The rejected decodes take a few seconds; a hang never finishes.
const WATCHDOG: Duration = Duration::from_secs(180);

/// A 64x64 classic codestream with three 16-bit components whose SIZ marks the
/// second one unsigned and the others signed. The Metal decode runs its code
/// blocks, creates the command buffer of the final pack, and only then rejects
/// the mixed signedness.
fn fixture_mixed_signedness_classic() -> Vec<u8> {
    let mut pixels = Vec::new();
    for index in 0..64_i32 * 64 * 3 {
        let sample = i16::try_from((index * 37) % 2000 - 1000).expect("sample fits i16");
        pixels.extend_from_slice(&sample.to_le_bytes());
    }
    let options = EncodeOptions {
        num_decomposition_levels: 2,
        use_mct: false,
        ..EncodeOptions::default()
    };
    let mut bytes =
        encode(&pixels, 64, 64, 3, 16, true, &options).expect("encode signed 16-bit components");
    let siz = bytes
        .windows(2)
        .position(|pair| pair == [0xff, 0x51])
        .expect("SIZ marker");
    // Ssiz of the second component: three bytes per component after the
    // 38-byte fixed part of the segment that follows the marker.
    bytes[siz + 2 + 38 + 3] &= 0x7f;
    bytes
}

/// Runs `work` on a thread without an autorelease pool, as callers' worker
/// threads are, and fails instead of hanging the suite when it stops.
fn run_with_watchdog<T: Send + 'static>(
    what: &str,
    work: impl FnOnce(&AtomicUsize) -> T + Send + 'static,
) -> T {
    let progress = Arc::new(AtomicUsize::new(0));
    let (finished, completion) = mpsc::channel();
    let worker_progress = Arc::clone(&progress);
    std::thread::spawn(move || {
        // The receiver is gone only when the watchdog below already failed.
        let _ = finished.send(work(&worker_progress));
    });
    match completion.recv_timeout(WATCHDOG) {
        Ok(value) => value,
        Err(mpsc::RecvTimeoutError::Timeout) => panic!(
            "{what} hung after {} completed attempts",
            progress.load(Ordering::SeqCst)
        ),
        Err(mpsc::RecvTimeoutError::Disconnected) => panic!(
            "{what} panicked after {} completed attempts",
            progress.load(Ordering::SeqCst)
        ),
    }
}

#[test]
fn rejected_surface_decodes_return_their_command_buffers_to_the_queue() {
    if !should_run_metal_runtime() {
        return;
    }
    let rejected = fixture_mixed_signedness_classic();
    let valid = fixture_gray8();
    let decoded = run_with_watchdog("rejected Metal surface decodes", move |progress| {
        for attempt in 0..REJECTED_DECODES {
            let error = J2kDecoder::new(&rejected)
                .expect("the mixed-signedness codestream parses")
                .decode_request_to_device(MetalDecodeRequest::full(
                    PixelFormat::Rgb16,
                    BackendRequest::Metal,
                ))
                .err()
                .expect("Metal rejects components of mixed signedness");
            assert!(
                error.to_string().contains("share one signedness"),
                "attempt {attempt} was rejected for another reason: {error}"
            );
            progress.store(attempt + 1, Ordering::SeqCst);
        }
        // The thread's queue still decodes a valid image.
        J2kDecoder::new(&valid)
            .expect("parse valid fixture")
            .decode_request_to_device(MetalDecodeRequest::full(
                PixelFormat::Gray8,
                BackendRequest::Metal,
            ))
            .expect("valid decode after the rejected ones")
            .as_bytes()
            .expect("surface bytes")
            .into_owned()
    });
    assert_eq!(decoded, (0..16).collect::<Vec<u8>>());
}

/// The same queue limit applies to a session that every attempt shares, whose
/// queue must still serve a decode into a caller-owned destination afterwards.
#[test]
fn rejected_decodes_do_not_exhaust_a_shared_session_queue() {
    if !should_run_metal_runtime() {
        return;
    }
    let rejected = fixture_mixed_signedness_classic();
    let valid = fixture_ht_gray8();
    let decoded = run_with_watchdog("rejected Metal session decodes", move |progress| {
        let session = MetalBackendSession::system_default().expect("Metal session");
        for attempt in 0..REJECTED_DECODES {
            let result = J2kDecoder::new(&rejected)
                .expect("the mixed-signedness codestream parses")
                .decode_request_to_device_with_session(
                    MetalDecodeRequest::full(PixelFormat::Rgb16, BackendRequest::Metal),
                    &session,
                );
            assert!(
                result.is_err(),
                "attempt {attempt}: Metal rejects components of mixed signedness"
            );
            progress.store(attempt + 1, Ordering::SeqCst);
        }
        let buffer = j2k_metal_support::checked_shared_buffer_for_len::<u8>(session.device(), 16)
            .expect("destination buffer");
        let layout =
            MetalImageLayout::new(0, (4, 4), 4, PixelFormat::Gray8).expect("destination layout");
        // SAFETY: the decode below is synchronous and the buffer is read only
        // after it returns.
        let destination =
            unsafe { MetalImageDestination::from_exclusive_buffer(buffer.clone(), layout) }
                .expect("destination");
        J2kDecoder::new(&valid)
            .expect("parse valid fixture")
            .decode_into_metal_with_session(&destination, &session)
            .expect("valid decode on the session after the rejected ones");
        // SAFETY: the synchronous decode has completed.
        unsafe { j2k_metal_support::checked_buffer_read_vec::<u8>(&buffer, 0, 16) }
            .expect("read destination")
    });
    assert_eq!(decoded, (0..16).collect::<Vec<u8>>());
}
