// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;

#[test]
fn tile_batch_decode_many_device_preserves_full_tile_order() {
    if !should_run_metal_runtime() {
        return;
    }

    let classic_bytes = fixture_gray8();
    let reversed_bytes = fixture_gray8_reversed();
    let mut ctx = J2kContext::default();
    let mut pool = J2kScratchPool::new();
    let inputs = [classic_bytes.as_slice(), reversed_bytes.as_slice()];

    let surfaces = Codec::decode_tiles_to_device(
        &mut ctx,
        &mut pool,
        &inputs,
        PixelFormat::Gray8,
        BackendRequest::Metal,
    )
    .expect("decode full-tile batch");

    let mut classic_host_decoder = J2kDecoder::new(&classic_bytes).expect("classic host decoder");
    let mut classic_host = [0u8; 16];
    classic_host_decoder
        .decode_into(&mut classic_host, 4, PixelFormat::Gray8)
        .expect("classic host decode");

    let mut reversed_host_decoder =
        J2kDecoder::new(&reversed_bytes).expect("reversed host decoder");
    let mut reversed_host = [0u8; 16];
    reversed_host_decoder
        .decode_into(&mut reversed_host, 4, PixelFormat::Gray8)
        .expect("reversed host decode");

    assert_eq!(surfaces.len(), 2);
    assert_eq!(surfaces[0].backend_kind(), BackendKind::Metal);
    assert_eq!(surfaces[1].backend_kind(), BackendKind::Metal);
    assert_eq!(
        surfaces[0].as_bytes().expect("surface byte access"),
        classic_host.as_slice()
    );
    assert_eq!(
        surfaces[1].as_bytes().expect("surface byte access"),
        reversed_host.as_slice()
    );
}

#[test]
fn metal_tile_batch_supports_region_and_scaled_requests() {
    if !should_run_metal_runtime() {
        return;
    }

    let bytes = fixture_gray8();
    let roi = Rect {
        x: 0,
        y: 0,
        w: 2,
        h: 2,
    };
    let mut batch = MetalTileBatch::with_capacity(2);

    assert_eq!(
        batch
            .push_tile_request(
                &bytes,
                MetalDecodeRequest::region(PixelFormat::Gray8, roi, BackendRequest::Metal)
            )
            .expect("push region tile"),
        0
    );
    assert_eq!(
        batch
            .push_tile_request(
                &bytes,
                MetalDecodeRequest::scaled(
                    PixelFormat::Gray8,
                    Downscale::Half,
                    BackendRequest::Metal
                )
            )
            .expect("push scaled tile"),
        1
    );

    let surfaces = batch.decode_all().expect("batch decode");
    assert_eq!(surfaces.len(), 2);
    assert_eq!(surfaces[0].dimensions(), (2, 2));
    assert_eq!(surfaces[1].dimensions(), (2, 2));
    assert_eq!(surfaces[0].backend_kind(), BackendKind::Metal);
    assert_eq!(surfaces[1].backend_kind(), BackendKind::Metal);
}

#[test]
fn metal_tile_batch_supports_region_scaled_requests() {
    if !should_run_metal_runtime() {
        return;
    }

    let bytes = fixture_gray8();
    let roi = Rect {
        x: 1,
        y: 0,
        w: 2,
        h: 3,
    };
    let scale = Downscale::Half;
    let scaled = roi.scaled_covering(scale);
    let mut batch = MetalTileBatch::with_capacity(1);

    assert_eq!(
        batch
            .push_tile_request(
                &bytes,
                MetalDecodeRequest::region_scaled(
                    PixelFormat::Gray8,
                    roi,
                    scale,
                    BackendRequest::Metal
                )
            )
            .expect("push region scaled tile"),
        0
    );

    let surfaces = batch.decode_all().expect("batch decode");
    assert_eq!(surfaces.len(), 1);
    assert_eq!(surfaces[0].dimensions(), (scaled.w, scaled.h));
    assert_eq!(surfaces[0].backend_kind(), BackendKind::Metal);
}

#[test]
fn submitted_distinct_region_scaled_htj2k_grayscale_tiles_flush_as_one_device_batch() {
    if !should_run_metal_runtime() {
        return;
    }

    let ht_bytes = fixture_ht_gray8();
    let reversed_bytes = fixture_ht_gray8_reversed();
    assert_ne!(ht_bytes, reversed_bytes, "HTJ2K batch fixtures must differ");
    let roi = Rect {
        x: 1,
        y: 0,
        w: 2,
        h: 3,
    };
    let scale = Downscale::Half;
    let scaled = roi.scaled_covering(scale);
    let mut ctx = J2kContext::default();
    let mut session = MetalSession::default();
    let mut pool = J2kScratchPool::new();

    let ht_submission = submit_tile_region_scaled_to_device!(
        &mut ctx,
        &mut session,
        &mut pool,
        &ht_bytes,
        PixelFormat::Gray8,
        roi,
        scale,
        BackendRequest::Metal,
    )
    .expect("submit ht region-scaled tile");
    let reversed_submission = submit_tile_region_scaled_to_device!(
        &mut ctx,
        &mut session,
        &mut pool,
        &reversed_bytes,
        PixelFormat::Gray8,
        roi,
        scale,
        BackendRequest::Metal,
    )
    .expect("submit reversed ht region-scaled tile");

    assert_eq!(
        session.submissions().expect("session submissions"),
        0,
        "region-scaled submitted tile surfaces should stay queued until wait"
    );

    let expected = [&ht_bytes, &reversed_bytes]
        .into_iter()
        .map(|bytes| {
            let mut decoder = J2kDecoder::new(bytes).expect("host decoder");
            let stride = scaled.w as usize;
            let mut host = vec![0u8; stride * scaled.h as usize];
            decoder
                .decode_region_scaled_into(
                    &mut J2kScratchPool::new(),
                    &mut host,
                    stride,
                    PixelFormat::Gray8,
                    roi,
                    scale,
                )
                .expect("host region-scaled decode");
            host
        })
        .collect::<Vec<_>>();

    let ht_surface = ht_submission.wait().expect("ht region-scaled surface");
    let reversed_surface = reversed_submission
        .wait()
        .expect("reversed ht region-scaled surface");
    assert_eq!(ht_surface.backend_kind(), BackendKind::Metal);
    assert_eq!(reversed_surface.backend_kind(), BackendKind::Metal);
    assert_eq!(ht_surface.dimensions(), (scaled.w, scaled.h));
    assert_eq!(reversed_surface.dimensions(), (scaled.w, scaled.h));
    assert_eq!(
        ht_surface.as_bytes().expect("surface byte access"),
        expected[0].as_slice()
    );
    assert_eq!(
        reversed_surface.as_bytes().expect("surface byte access"),
        expected[1].as_slice()
    );
    assert_eq!(
        session.submissions().expect("session submissions"),
        1,
        "distinct queued HTJ2K region-scaled grayscale tiles should flush through one Metal command buffer"
    );
}

#[test]
fn submitted_distinct_region_scaled_htj2k_gray16_tiles_flush_as_one_device_batch() {
    if !should_run_metal_runtime() {
        return;
    }

    let first_bytes = fixture_ht_gray12_offset(0);
    let second_bytes = fixture_ht_gray12_offset(37);
    assert_ne!(
        first_bytes, second_bytes,
        "HTJ2K Gray16 batch fixtures must differ"
    );
    let roi = Rect {
        x: 1,
        y: 0,
        w: 2,
        h: 3,
    };
    let scale = Downscale::Half;
    let scaled = roi.scaled_covering(scale);
    let mut ctx = J2kContext::default();
    let mut session = MetalSession::default();
    let mut pool = J2kScratchPool::new();

    let first_submission = submit_tile_region_scaled_to_device!(
        &mut ctx,
        &mut session,
        &mut pool,
        &first_bytes,
        PixelFormat::Gray16,
        roi,
        scale,
        BackendRequest::Metal,
    )
    .expect("submit first ht gray16 region-scaled tile");
    let second_submission = submit_tile_region_scaled_to_device!(
        &mut ctx,
        &mut session,
        &mut pool,
        &second_bytes,
        PixelFormat::Gray16,
        roi,
        scale,
        BackendRequest::Metal,
    )
    .expect("submit second ht gray16 region-scaled tile");

    let expected = [&first_bytes, &second_bytes]
        .into_iter()
        .map(|bytes| {
            let mut decoder = J2kDecoder::new(bytes).expect("host decoder");
            let stride = scaled.w as usize * PixelFormat::Gray16.bytes_per_pixel();
            let mut host = vec![0u8; stride * scaled.h as usize];
            decoder
                .decode_region_scaled_into(
                    &mut J2kScratchPool::new(),
                    &mut host,
                    stride,
                    PixelFormat::Gray16,
                    roi,
                    scale,
                )
                .expect("host region-scaled gray16 decode");
            host
        })
        .collect::<Vec<_>>();

    let first_surface = first_submission.wait().expect("first gray16 surface");
    let second_surface = second_submission.wait().expect("second gray16 surface");
    assert_eq!(first_surface.backend_kind(), BackendKind::Metal);
    assert_eq!(second_surface.backend_kind(), BackendKind::Metal);
    assert_eq!(first_surface.dimensions(), (scaled.w, scaled.h));
    assert_eq!(second_surface.dimensions(), (scaled.w, scaled.h));
    assert_eq!(
        first_surface.as_bytes().expect("surface byte access"),
        expected[0].as_slice()
    );
    assert_eq!(
        second_surface.as_bytes().expect("surface byte access"),
        expected[1].as_slice()
    );
    assert_eq!(
        session.submissions().expect("session submissions"),
        1,
        "distinct queued HTJ2K region-scaled Gray16 tiles should flush through one Metal command buffer"
    );
}

#[test]
fn distinct_full_rgb_tiles_match_the_cpu_with_and_without_a_backend_session() {
    if !should_run_metal_runtime() {
        return;
    }
    let inputs: Vec<Arc<[u8]>> = (0..16_u8)
        .map(|seed| Arc::from(fixture_ht_rgb_u8_sized(96, 80, seed.wrapping_mul(5))))
        .collect();
    let expected: Vec<Vec<u8>> = inputs
        .iter()
        .map(|input| {
            let mut decoder = J2kDecoder::new(input).expect("host decoder");
            let mut host = vec![0_u8; 96 * 80 * 3];
            decoder
                .decode_into(&mut host, 96 * 3, PixelFormat::Rgb8)
                .expect("host decode");
            host
        })
        .collect();
    let backend = MetalBackendSession::system_default().expect("Metal backend session");
    let decode = |mut batch: MetalTileBatch| {
        for input in &inputs {
            batch
                .push_shared_tile_request(
                    Arc::clone(input),
                    MetalDecodeRequest::full(PixelFormat::Rgb8, BackendRequest::Metal),
                )
                .expect("queue distinct tile");
        }
        batch.decode_all().expect("distinct tile batch")
    };

    // Without a session, then twice on one session: planning, then cached plans.
    for (label, batch) in [
        (
            "default session",
            MetalTileBatch::with_capacity(inputs.len()),
        ),
        (
            "backend session, new plans",
            MetalTileBatch::with_session(MetalSession::with_backend_session(backend.clone())),
        ),
        (
            "backend session, cached plans",
            MetalTileBatch::with_session(MetalSession::with_backend_session(backend.clone())),
        ),
    ] {
        let surfaces = decode(batch);
        assert_eq!(surfaces.len(), inputs.len(), "{label}");
        for (index, (surface, host)) in surfaces.iter().zip(&expected).enumerate() {
            assert_eq!(
                surface.backend_kind(),
                BackendKind::Metal,
                "{label} {index}"
            );
            assert_eq!(
                surface.as_bytes().expect("surface byte access").as_ref(),
                host.as_slice(),
                "{label} tile {index}"
            );
        }
    }
}

/// Runs `work` on its own thread and fails if it has not finished within
/// `limit`, so a deadlock fails the test instead of hanging the suite.
fn finishes_within<T: Send + 'static>(
    limit: std::time::Duration,
    work: impl FnOnce() -> T + Send + 'static,
) -> T {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = sender.send(work());
    });
    receiver
        .recv_timeout(limit)
        .expect("the work finishes without deadlocking")
}

/// Shared tile inputs and their CPU decodes.
type TilesAndDecodes = (Arc<Vec<Arc<[u8]>>>, Arc<Vec<Vec<u8>>>);

/// Eight distinct 96 x 80 RGB HTJ2K tiles and their CPU decodes.
fn distinct_rgb_tiles() -> TilesAndDecodes {
    let inputs: Vec<Arc<[u8]>> = (0..8_u8)
        .map(|seed| Arc::from(fixture_ht_rgb_u8_sized(96, 80, seed.wrapping_mul(7))))
        .collect();
    let expected = inputs
        .iter()
        .map(|input| {
            let mut decoder = J2kDecoder::new(input).expect("host decoder");
            let mut host = vec![0_u8; 96 * 80 * 3];
            decoder
                .decode_into(&mut host, 96 * 3, PixelFormat::Rgb8)
                .expect("host decode");
            host
        })
        .collect();
    (Arc::new(inputs), Arc::new(expected))
}

fn check_metal_tile(surface: &Surface, expected: &[u8], label: &str) -> Result<(), String> {
    if surface.backend_kind() != BackendKind::Metal {
        return Err(format!("{label}: decoded on {:?}", surface.backend_kind()));
    }
    let bytes = surface
        .as_bytes()
        .map_err(|error| format!("{label}: {error}"))?;
    if bytes.as_ref() != expected {
        return Err(format!("{label}: differs from the CPU decode"));
    }
    Ok(())
}

#[test]
fn rayon_tasks_sharing_one_session_decode_tile_batches_without_deadlock() {
    use rayon::prelude::*;

    if !should_run_metal_runtime() {
        return;
    }
    let (inputs, expected) = distinct_rgb_tiles();
    let session = MetalSession::with_backend_session(
        MetalBackendSession::system_default().expect("Metal backend session"),
    );
    let outcome = finishes_within(std::time::Duration::from_secs(300), move || {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("Rayon pool");
        pool.install(|| {
            (0..32_usize)
                .into_par_iter()
                .map(|task| {
                    let picks = (0..4)
                        .map(|offset| (task + offset) % inputs.len())
                        .collect::<Vec<_>>();
                    let mut batch = MetalTileBatch::with_session(session.clone());
                    for &pick in &picks {
                        batch
                            .push_shared_tile_request(
                                Arc::clone(&inputs[pick]),
                                MetalDecodeRequest::full(PixelFormat::Rgb8, BackendRequest::Metal),
                            )
                            .map_err(|error| format!("task {task}: {error}"))?;
                    }
                    let surfaces = batch
                        .decode_all()
                        .map_err(|error| format!("task {task}: {error}"))?;
                    if surfaces.len() != picks.len() {
                        return Err(format!("task {task}: {} surfaces", surfaces.len()));
                    }
                    for (surface, &pick) in surfaces.iter().zip(&picks) {
                        check_metal_tile(surface, &expected[pick], &format!("task {task}"))?;
                    }
                    Ok(())
                })
                .collect::<Result<Vec<()>, String>>()
        })
    });
    outcome.expect("every task decodes its tiles exactly on Metal");
}

#[test]
fn submissions_waited_from_rayon_workers_complete_without_deadlock() {
    use rayon::prelude::*;

    if !should_run_metal_runtime() {
        return;
    }
    let (inputs, expected) = distinct_rgb_tiles();
    let mut session = MetalSession::with_backend_session(
        MetalBackendSession::system_default().expect("Metal backend session"),
    );
    let mut ctx = J2kContext::default();
    let mut scratch = J2kScratchPool::new();
    let submissions = (0..16)
        .map(|index| {
            Codec::submit_tile_to_device(
                &mut ctx,
                &mut session,
                &mut scratch,
                &inputs[index % inputs.len()],
                PixelFormat::Rgb8,
                BackendRequest::Metal,
            )
            .expect("submit tile")
        })
        .collect::<Vec<_>>();
    let outcome = finishes_within(std::time::Duration::from_secs(300), move || {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("Rayon pool");
        pool.install(|| {
            submissions
                .into_par_iter()
                .enumerate()
                .map(|(index, submission)| {
                    let surface = submission
                        .wait()
                        .map_err(|error| format!("submission {index}: {error}"))?;
                    check_metal_tile(
                        &surface,
                        &expected[index % expected.len()],
                        &format!("submission {index}"),
                    )
                })
                .collect::<Result<Vec<()>, String>>()
        })
    });
    outcome.expect("every submission decodes exactly on Metal");
    let submissions = session.submissions().expect("session submissions");

    // The same requests waited on one thread, which never decodes a request
    // twice; the difference is the requests workers decoded again alone.
    let mut sequential = MetalSession::with_backend_session(
        MetalBackendSession::system_default().expect("Metal backend session"),
    );
    let reference = (0..16)
        .map(|index| {
            Codec::submit_tile_to_device(
                &mut ctx,
                &mut sequential,
                &mut scratch,
                &inputs[index % inputs.len()],
                PixelFormat::Rgb8,
                BackendRequest::Metal,
            )
            .expect("submit tile")
        })
        .collect::<Vec<_>>();
    for submission in reference {
        submission.wait().expect("sequential wait");
    }
    let once = sequential.submissions().expect("sequential submissions");
    eprintln!(
        "submissions waited from Rayon workers: {submissions} device submissions, {once} when waited on one thread"
    );
    assert!(submissions >= once);
}

/// Many small tasks sharing one session, so that waits and flushes nest on
/// the workers that run them: each nested wait may run further tasks on top
/// of itself, which must neither deadlock nor overflow a worker's stack.
#[test]
fn many_small_rayon_tasks_sharing_one_session_finish_without_deadlock() {
    use rayon::prelude::*;

    if !should_run_metal_runtime() {
        return;
    }
    let tiles: Arc<Vec<Arc<[u8]>>> = Arc::new(vec![
        Arc::from(fixture_gray8()),
        Arc::from(fixture_gray8_reversed()),
    ]);
    let expected: Arc<Vec<Vec<u8>>> = Arc::new(
        tiles
            .iter()
            .map(|tile| {
                let mut host = vec![0_u8; 16];
                J2kDecoder::new(tile)
                    .expect("host decoder")
                    .decode_into(&mut host, 4, PixelFormat::Gray8)
                    .expect("host decode");
                host
            })
            .collect(),
    );
    let mut session = MetalSession::with_backend_session(
        MetalBackendSession::system_default().expect("Metal backend session"),
    );
    let mut ctx = J2kContext::default();
    let mut scratch = J2kScratchPool::new();
    let queued = (0..256)
        .map(|index| {
            Codec::submit_tile_to_device(
                &mut ctx,
                &mut session,
                &mut scratch,
                &tiles[index % tiles.len()],
                PixelFormat::Gray8,
                BackendRequest::Metal,
            )
            .expect("submit tile")
        })
        .collect::<Vec<_>>();
    let started = std::time::Instant::now();
    let shared = session.clone();
    let outcome = finishes_within(std::time::Duration::from_secs(300), move || {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("Rayon pool");
        pool.install(|| {
            let batches = (0..512_usize).into_par_iter().map(|task| {
                let mut batch = MetalTileBatch::with_session(shared.clone());
                for offset in 0..2 {
                    batch
                        .push_shared_tile_request(
                            Arc::clone(&tiles[(task + offset) % tiles.len()]),
                            MetalDecodeRequest::full(PixelFormat::Gray8, BackendRequest::Metal),
                        )
                        .map_err(|error| format!("task {task}: {error}"))?;
                }
                let surfaces = batch
                    .decode_all()
                    .map_err(|error| format!("task {task}: {error}"))?;
                for (offset, surface) in surfaces.iter().enumerate() {
                    check_metal_tile(
                        surface,
                        &expected[(task + offset) % tiles.len()],
                        &format!("task {task}"),
                    )?;
                }
                Ok(())
            });
            let waits = queued
                .into_par_iter()
                .enumerate()
                .map(|(index, submission)| {
                    let surface = submission
                        .wait()
                        .map_err(|error| format!("submission {index}: {error}"))?;
                    check_metal_tile(
                        &surface,
                        &expected[index % tiles.len()],
                        &format!("submission {index}"),
                    )
                });
            batches.chain(waits).collect::<Result<Vec<()>, String>>()
        })
    });
    outcome.expect("every small task decodes exactly on Metal");
    eprintln!(
        "768 small tasks on 4 workers: {:?}, {} device submissions",
        started.elapsed(),
        session.submissions().expect("session submissions")
    );
}
