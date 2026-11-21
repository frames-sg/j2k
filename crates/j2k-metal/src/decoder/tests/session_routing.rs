// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use j2k_core::DeviceSubmission;

/// Lossless HTJ2K shapes whose single and repeated full decodes `Auto` sends
/// to Metal.
const AUTO_FULL_SHAPES: [(u16, PixelFormat, (u32, u32)); 2] = [
    (1, PixelFormat::Gray8, (2048, 2048)),
    (3, PixelFormat::Rgb8, (1024, 1024)),
];

fn ht_fixture(components: u16, (width, height): (u32, u32)) -> (Vec<u8>, Vec<u8>) {
    let pixels = j2k_test_support::gradient_u8(width, height, usize::from(components));
    let bytes = j2k_native::encode_htj2k(
        &pixels,
        width,
        height,
        components,
        8,
        false,
        &j2k_native::EncodeOptions {
            reversible: true,
            num_decomposition_levels: 2,
            ..j2k_native::EncodeOptions::default()
        },
    )
    .expect("encode session-routing fixture");
    (bytes, pixels)
}

fn session_with_queue() -> MetalBackendSession {
    let device = j2k_metal_support::system_default_device().expect("Metal device");
    let queue = j2k_metal_support::checked_command_queue(&device).expect("caller command queue");
    let session = MetalBackendSession::with_command_queue(device, queue.clone())
        .expect("session with caller queue");
    assert!(session.uses_command_queue(&queue).expect("session queue"));
    session
}

fn assert_session_used(session: &MetalBackendSession, bytes: &[u8], fmt: PixelFormat) {
    use crate::session::direct_plan_cache::{
        cached_session_direct_color_plan, cached_session_direct_gray_plan,
        direct_gray_plan_cache_key, direct_plan_cache_key,
    };

    let has_plan = match fmt {
        PixelFormat::Gray8 => {
            cached_session_direct_gray_plan(session, direct_gray_plan_cache_key(bytes, fmt))
                .expect("session grayscale cache")
                .is_some()
        }
        PixelFormat::Rgb8 => {
            cached_session_direct_color_plan(session, direct_plan_cache_key(bytes, fmt))
                .expect("session color cache")
                .is_some()
        }
        _ => unreachable!("fixture formats"),
    };
    assert!(has_plan, "{fmt:?} plan must belong to the supplied session");
    let pools = session
        .buffer_pool_diagnostics()
        .expect("session scratch pools");
    assert!(
        pools.private.peak_cached_buffers + pools.shared.peak_cached_buffers > 0,
        "{fmt:?} execution must use the runtime attached to the caller queue"
    );
}

#[test]
fn single_auto_decode_preserves_supplied_session() {
    if !should_run_metal_runtime() {
        return;
    }
    for (components, fmt, dimensions) in AUTO_FULL_SHAPES {
        let (bytes, pixels) = ht_fixture(components, dimensions);
        let session = session_with_queue();
        let surface = J2kDecoder::new(&bytes)
            .expect("decoder")
            .decode_request_to_device_with_session(
                MetalDecodeRequest::full(fmt, BackendRequest::Auto),
                &session,
            )
            .expect("Auto decode with supplied session");
        assert_eq!(surface.backend_kind(), BackendKind::Metal);
        assert_eq!(surface.as_bytes().expect("decoded samples"), pixels);
        assert_session_used(&session, &bytes, fmt);
    }
}

#[test]
fn repeated_auto_decode_preserves_supplied_session() {
    if !should_run_metal_runtime() {
        return;
    }
    for (components, fmt, dimensions) in AUTO_FULL_SHAPES {
        let (bytes, pixels) = ht_fixture(components, dimensions);
        let input = Arc::<[u8]>::from(bytes);
        let backend = session_with_queue();
        let mut session = crate::MetalSession::with_backend_session(backend.clone());
        let submissions = (0..16)
            .map(|_| {
                batch::queue_tile_request_shared_with_retained(
                    &mut session,
                    input.clone(),
                    fmt,
                    BackendRequest::Auto,
                    batch::BatchOp::Full,
                    0,
                )
                .expect("queue Auto decode")
            })
            .collect::<Vec<_>>();
        for (index, submission) in submissions.into_iter().enumerate() {
            let surface = submission.wait().expect("repeated Auto decode");
            assert_eq!(surface.backend_kind(), BackendKind::Metal);
            if index == 0 {
                assert_eq!(surface.as_bytes().expect("decoded samples"), pixels);
            }
        }
        assert_eq!(session.submissions().expect("submission count"), 1);
        assert_session_used(&backend, &input, fmt);
    }
}

#[test]
fn tile_batch_with_session_decodes_distinct_inputs_on_supplied_session() {
    if !should_run_metal_runtime() {
        return;
    }
    let (gradient, gradient_pixels) = ht_fixture(3, (640, 480));
    let patterned_pixels = j2k_test_support::patterned_rgb8(640, 480);
    let patterned = j2k_native::encode_htj2k(
        &patterned_pixels,
        640,
        480,
        3,
        8,
        false,
        &j2k_native::EncodeOptions {
            reversible: true,
            num_decomposition_levels: 2,
            ..j2k_native::EncodeOptions::default()
        },
    )
    .expect("encode second session-routing fixture");
    let backend = session_with_queue();
    let mut batch = crate::MetalTileBatch::with_session(crate::MetalSession::with_backend_session(
        backend.clone(),
    ));
    for input in [&gradient, &patterned] {
        batch
            .push_shared_tile_request(
                Arc::<[u8]>::from(input.as_slice()),
                MetalDecodeRequest::full(PixelFormat::Rgb8, BackendRequest::Metal),
            )
            .expect("queue distinct tile");
    }
    let surfaces = batch.decode_all().expect("distinct tile batch");
    assert_eq!(surfaces.len(), 2);
    for (surface, pixels) in surfaces.iter().zip([&gradient_pixels, &patterned_pixels]) {
        assert_eq!(surface.backend_kind(), BackendKind::Metal);
        assert_eq!(
            &surface.as_bytes().expect("decoded samples")[..],
            &pixels[..]
        );
    }
    assert_session_used(&backend, &gradient, PixelFormat::Rgb8);
    assert_session_used(&backend, &patterned, PixelFormat::Rgb8);
}

/// `count` small distinct grayscale HTJ2K codestreams and their pixels.
fn small_gray_inputs(count: u8) -> Vec<(Arc<[u8]>, Vec<u8>)> {
    (0..count)
        .map(|seed| {
            let pixels = (0..48_usize * 32)
                .map(|index| u8::try_from(index * usize::from(seed + 1) % 251).expect("byte"))
                .collect::<Vec<_>>();
            let bytes = j2k_native::encode_htj2k(
                &pixels,
                48,
                32,
                1,
                8,
                false,
                &j2k_native::EncodeOptions {
                    reversible: true,
                    num_decomposition_levels: 2,
                    ..j2k_native::EncodeOptions::default()
                },
            )
            .expect("encode batch-planning fixture");
            (Arc::from(bytes), pixels)
        })
        .collect()
}

fn input_index(inputs: &[Arc<[u8]>], decoder: &J2kDecoder<'_>) -> usize {
    inputs
        .iter()
        .position(|input| core::ptr::eq(input.as_ptr(), decoder.bytes.as_ptr()))
        .expect("decoder of a batch input")
}

#[test]
fn batch_planning_reports_the_first_failing_input_in_input_order() {
    use super::super::direct_paths::prepare_batch_plans;

    if !should_run_metal_runtime() {
        return;
    }
    let session = MetalBackendSession::system_default().expect("Metal session");
    let inputs = small_gray_inputs(6)
        .into_iter()
        .map(|(bytes, _)| bytes)
        .collect::<Vec<_>>();
    // Input 2 fails at once and input 1 later, so input 1 is reported only
    // if errors are taken in input order rather than completion order.
    let outcome = prepare_batch_plans(&inputs, Some(&session), "test batch plans", |decoder, _| {
        match input_index(&inputs, decoder) {
            1 => {
                std::thread::sleep(std::time::Duration::from_millis(50));
                Err(Error::MetalKernel {
                    message: "input 1".to_string(),
                })
            }
            2 => Err(Error::MetalKernel {
                message: "input 2".to_string(),
            }),
            _ => Ok(Some(Arc::new(()))),
        }
    });
    match outcome {
        Err(Error::MetalKernel { message }) => assert_eq!(message, "input 1"),
        Err(error) => panic!("unexpected error {error}"),
        Ok(_) => panic!("a failing input fails the batch"),
    }
}

#[test]
fn batch_planning_stops_at_the_first_input_without_a_plan() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::super::direct_paths::{prepare_batch_plans, BatchPlans};

    if !should_run_metal_runtime() {
        return;
    }
    let session = MetalBackendSession::system_default().expect("Metal session");
    let inputs = small_gray_inputs(8)
        .into_iter()
        .map(|(bytes, _)| bytes)
        .collect::<Vec<_>>();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .expect("Rayon pool");
    let planned = AtomicUsize::new(0);
    let outcome = pool.install(|| {
        prepare_batch_plans(&inputs, Some(&session), "test batch plans", |decoder, _| {
            if input_index(&inputs, decoder) == 0 {
                return Ok(None);
            }
            planned.fetch_add(1, Ordering::SeqCst);
            Ok(Some(Arc::new(())))
        })
    });
    assert!(matches!(outcome, Ok(BatchPlans::Unsupported)));
    assert!(
        planned.load(Ordering::SeqCst) <= 1,
        "only the input planned alongside input 0 may have started"
    );
}

#[test]
fn batch_planning_plans_identical_inputs_once() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::super::direct_paths::{prepare_batch_plans, BatchPlans};

    if !should_run_metal_runtime() {
        return;
    }
    let session = MetalBackendSession::system_default().expect("Metal session");
    let distinct = small_gray_inputs(3)
        .into_iter()
        .map(|(bytes, _)| bytes)
        .collect::<Vec<_>>();
    let inputs = [
        distinct[0].clone(),
        distinct[1].clone(),
        distinct[0].clone(),
        Arc::<[u8]>::from(distinct[1].to_vec()),
        distinct[2].clone(),
    ];
    let planned = AtomicUsize::new(0);
    let outcome = prepare_batch_plans(&inputs, Some(&session), "test batch plans", |decoder, _| {
        planned.fetch_add(1, Ordering::SeqCst);
        Ok(Some(Arc::new(decoder.bytes.to_vec())))
    });
    let Ok(BatchPlans::Ready(plans)) = outcome else {
        panic!("every input has a plan");
    };
    assert_eq!(planned.load(Ordering::SeqCst), 3);
    assert_eq!(plans.len(), inputs.len());
    for (plan, input) in plans.iter().zip(&inputs) {
        assert_eq!(plan.as_slice(), input.as_ref());
    }
    assert!(Arc::ptr_eq(&plans[0], &plans[2]));
    assert!(Arc::ptr_eq(&plans[1], &plans[3]));
}

#[test]
fn grayscale_batch_reports_the_first_malformed_input_as_a_serial_loop_does() {
    if !should_run_metal_runtime() {
        return;
    }
    let session = MetalBackendSession::system_default().expect("Metal session");
    let valid = small_gray_inputs(2)
        .into_iter()
        .map(|(bytes, _)| bytes)
        .collect::<Vec<_>>();
    let not_a_codestream = Arc::<[u8]>::from(b"not a codestream".as_slice());
    let truncated_header = Arc::<[u8]>::from([0xff_u8, 0x4f, 0xff, 0x51].as_slice());
    let parse_error = |input: &Arc<[u8]>| {
        J2kDecoder::new(input)
            .err()
            .expect("malformed input")
            .to_string()
    };
    assert_ne!(
        parse_error(&not_a_codestream),
        parse_error(&truncated_header)
    );

    for (first, second) in [
        (&not_a_codestream, &truncated_header),
        (&truncated_header, &not_a_codestream),
    ] {
        let inputs = [
            valid[0].clone(),
            first.clone(),
            second.clone(),
            valid[1].clone(),
        ];
        for session in [Some(&session), None] {
            let Err(error) = crate::decoder::decode_full_grayscale_batch_direct_to_device_routed(
                &inputs,
                PixelFormat::Gray8,
                session,
            ) else {
                panic!("a malformed input fails the batch");
            };
            assert_eq!(
                error.to_string(),
                parse_error(first),
                "session={}",
                session.is_some()
            );
        }
    }
}

#[test]
fn session_less_batch_planning_runs_on_the_callers_runtime() {
    if !should_run_metal_runtime() {
        return;
    }
    let Ok(device) = j2k_metal_support::system_default_device() else {
        j2k_test_support::metal_device_unavailable_is_skip(module_path!());
        return;
    };
    let fixtures = small_gray_inputs(8);
    let inputs = fixtures
        .iter()
        .map(|(bytes, _)| bytes.clone())
        .collect::<Vec<_>>();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("Rayon pool");
    let surfaces = pool
        .install(|| {
            crate::engine::with_isolated_runtime_for_device_for_test(&device, || {
                crate::decoder::decode_full_grayscale_batch_direct_to_device_routed(
                    &inputs,
                    PixelFormat::Gray8,
                    None,
                )
            })
        })
        .expect("session-less distinct batch");
    assert_eq!(surfaces.len(), fixtures.len());
    for (surface, (_, pixels)) in surfaces.iter().zip(&fixtures) {
        assert_eq!(surface.backend_kind(), BackendKind::Metal);
        assert_eq!(
            &surface.as_bytes().expect("decoded samples")[..],
            &pixels[..]
        );
    }

    let initialized = pool.broadcast(|_| crate::engine::default_session_initialized_for_test());
    assert!(
        initialized.iter().all(|initialized| !initialized),
        "pool workers planned on the caller's runtime without default sessions of their own: {initialized:?}"
    );
}

#[test]
fn parallel_planning_chunks_are_capped_by_count_and_input_bytes() {
    use super::super::direct_paths::parallel_plan_chunk_len;

    let chunk = |lens: &[usize], max_inputs, max_bytes| {
        parallel_plan_chunk_len(lens.iter().copied(), max_inputs, max_bytes)
    };
    assert_eq!(chunk(&[10; 20], 16, 1000), 16, "count cap");
    assert_eq!(chunk(&[10; 20], 16, 35), 3, "byte cap");
    assert_eq!(
        chunk(&[10, 20, 30], 16, 30),
        2,
        "an input that reaches the cap fits"
    );
    assert_eq!(
        chunk(&[500, 1], 16, 100),
        1,
        "an input over the cap goes alone"
    );
    assert_eq!(chunk(&[1, 500], 16, 100), 1, "and starts its own chunk");
    assert_eq!(chunk(&[5; 3], 0, 100), 1, "at least one input");
    assert_eq!(chunk(&[], 16, 100), 0);
}
