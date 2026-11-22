// SPDX-License-Identifier: MIT OR Apache-2.0

use super::super::{
    JpegCachedPlan, JpegCachedPlanBuildError, JpegFastPacketState, JpegPlanCache,
    JpegPlanCacheError, SharedJpegFastPacket, SharedJpegInput,
};
use super::{rewrite_first_sof_quant_table_selector, unsupported_summary};
use crate::adapter::{
    build_fast420_packet, build_fast444_packet, summarize_device_batch, DeviceBatchSummary,
    JpegFastPacket, JpegFastPacketFamily,
};
use crate::{ColorSpace, Decoder, JpegError, PixelFormat, Warning};
use j2k_test_support::{
    jpeg_scan_tail_cases, rgb_app14_8x8_jpeg, with_jpeg_scan_tail, ScanTailOutcome,
    JPEG_BASELINE_420_16X16, JPEG_BASELINE_422_16X8, JPEG_BASELINE_444_8X8,
    JPEG_BASELINE_444_RESTART_67X45, JPEG_GRAYSCALE_8X8,
};

#[test]
fn inspect_once_builder_produces_each_ready_family_with_canonical_summary() {
    for (bytes, expected_family) in [
        (JPEG_BASELINE_420_16X16, JpegFastPacketFamily::Fast420),
        (JPEG_BASELINE_422_16X8, JpegFastPacketFamily::Fast422),
        (JPEG_BASELINE_444_8X8, JpegFastPacketFamily::Fast444),
    ] {
        let input = SharedJpegInput::try_copy_from_slice(bytes).expect("copy fixture");
        let retained_input = input.clone();
        let plan = JpegCachedPlan::build(input).expect("build cached JPEG plan");
        let expected_summary =
            summarize_device_batch(&Decoder::new(bytes).expect("construct fixture decoder"), 4);

        assert_eq!(plan.batch_summary(), expected_summary);
        assert_eq!(
            plan.fast_packet()
                .expect("ready fixture packet")
                .as_packet()
                .family(),
            expected_family
        );
        assert!(SharedJpegInput::ptr_eq(plan.input(), &retained_input));
        let cloned = plan.clone();
        assert!(SharedJpegFastPacket::ptr_eq(
            plan.fast_packet().expect("original packet"),
            cloned.fast_packet().expect("cloned packet")
        ));
    }
}

#[test]
fn app14_rgb_444_retains_color_mode_and_one_validated_family() {
    let bytes = rgb_app14_8x8_jpeg();
    let input = SharedJpegInput::try_copy_from_slice(&bytes).expect("copy RGB fixture");
    let plan = JpegCachedPlan::build(input).expect("build RGB cached plan");

    assert_eq!(plan.color_space(), ColorSpace::Rgb);
    assert!(plan.batch_summary().matches_fast_444);
    assert!(!plan.batch_summary().matches_fast_420);
    assert!(!plan.batch_summary().matches_fast_422);
    assert_eq!(
        plan.fast_packet()
            .expect("ready RGB packet")
            .as_packet()
            .family(),
        JpegFastPacketFamily::Fast444
    );
}

#[test]
fn grayscale_is_an_explicit_unsupported_plan_with_no_fast_flags() {
    let input = SharedJpegInput::try_copy_from_slice(JPEG_GRAYSCALE_8X8).expect("copy fixture");
    let plan = JpegCachedPlan::build(input).expect("build unsupported plan");
    let expected = summarize_device_batch(
        &Decoder::new(JPEG_GRAYSCALE_8X8).expect("construct fixture decoder"),
        4,
    );

    assert_eq!(plan.batch_summary(), expected);
    assert!(matches!(
        plan.packet_state(),
        JpegFastPacketState::Unsupported
    ));
    assert!(plan.fast_packet().is_none());
}

#[test]
fn malformed_decode_and_hard_packet_errors_remain_typed_and_uncached() {
    let mut cache = JpegPlanCache::new();
    let malformed = SharedJpegInput::try_copy_from_slice(&[0xff, 0xd8]).expect("copy malformed");
    assert!(matches!(
        JpegCachedPlan::build(malformed),
        Err(JpegCachedPlanBuildError::Decode(_))
    ));

    let invalid_table =
        rewrite_first_sof_quant_table_selector(JPEG_BASELINE_420_16X16.to_vec(), u8::MAX);
    let input = SharedJpegInput::try_copy_from_slice(&invalid_table).expect("copy invalid table");
    assert!(matches!(
        JpegCachedPlan::build(input),
        Err(JpegCachedPlanBuildError::FastPacket(_))
    ));
    assert_eq!(cache.diagnostics().entries, 0);
    assert!(cache.get(&invalid_table).is_none());
}

/// Damaged entropy data fails only the decodes that read it, so a plan for
/// a supported family still builds: without a packet, carrying the packet
/// error, and cached like any other plan.
#[test]
fn damaged_entropy_leaves_a_plan_without_a_packet_that_carries_the_error() {
    let mut damaged = JPEG_BASELINE_444_RESTART_67X45.to_vec();
    let cut = damaged.len() * 3 / 4;
    damaged.truncate(if damaged[cut - 1] == 0xff {
        cut - 1
    } else {
        cut
    });
    damaged.extend_from_slice(&[0xff, 0xd9]);
    let packet_error = build_fast444_packet(&damaged).expect_err("damaged packet");

    let input = SharedJpegInput::try_copy_from_slice(&damaged).expect("copy damaged input");
    let plan = JpegCachedPlan::build(input).expect("plan for damaged entropy");
    assert!(
        matches!(plan.packet_state(), JpegFastPacketState::MalformedEntropy(error) if *error == packet_error),
        "{:?}",
        plan.packet_state()
    );
    assert!(plan.fast_packet().is_none());
    assert_eq!(plan.batch_summary(), {
        let decoder = Decoder::new(&damaged).expect("decoder");
        DeviceBatchSummary {
            matches_fast_444: false,
            ..summarize_device_batch(&decoder, 4)
        }
    });

    let mut cache = JpegPlanCache::new();
    let cached = cache.resolve(&damaged).expect("resolve damaged input");
    assert!(matches!(
        cached.packet_state(),
        JpegFastPacketState::MalformedEntropy(_)
    ));
    assert_eq!(cache.diagnostics().entries, 1);
}

/// A plan is shared by every decoder of its bytes, so data after the last
/// MCU that needs a recovery is recorded with the packet instead of judged:
/// adapters with a CPU entropy route see no packet, and adapters that need
/// one get it only for a lenient decoder, which CPU decode would let
/// recover. A marker that is an error under either policy leaves no packet.
#[test]
fn scan_end_recovery_keeps_the_packet_for_lenient_decoders_only() {
    let clean = JPEG_BASELINE_420_16X16;
    let clean_packet = build_fast420_packet(clean).expect("clean packet");
    for (tail, expected) in [
        (
            &[0x12, 0x34, 0x56, 0xff, 0xd9][..],
            crate::Warning::ExtraneousData {
                bytes: 3,
                marker: Some(0xd9),
            },
        ),
        (
            &[0x12, 0x34, 0x56, 0xff, 0xfe, 0x00, 0x02, 0xff, 0xd9][..],
            crate::Warning::ExtraneousData {
                bytes: 3,
                marker: Some(0xfe),
            },
        ),
        (
            &[0xff, 0xd0, 0xff, 0xd9][..],
            crate::Warning::ExtraneousData {
                bytes: 0,
                marker: Some(0xd0),
            },
        ),
    ] {
        let bytes = j2k_test_support::with_jpeg_scan_tail(clean, tail);
        assert!(
            matches!(
                build_fast420_packet(&bytes),
                Err(crate::adapter::FastPacketError::Decode(crate::JpegError::RecoveryRequired { warning }))
                    if warning == expected
            ),
            "{tail:x?}"
        );
        let plan = JpegCachedPlan::build(
            SharedJpegInput::try_copy_from_slice(&bytes).expect("copy input"),
        )
        .expect("plan");
        let JpegFastPacketState::NeedsRecovery { packet, warning } = plan.packet_state() else {
            panic!("{tail:x?}: {:?}", plan.packet_state());
        };
        assert_eq!(*warning, expected, "{tail:x?}");
        assert!(plan.fast_packet().is_none(), "{tail:x?}");
        assert!(!plan.batch_summary().matches_fast_420, "{tail:x?}");
        let packet = packet.fast420().expect("4:2:0 packet");
        assert_eq!(packet.entropy_checkpoints, clean_packet.entropy_checkpoints);
        assert!(packet
            .entropy_bytes
            .starts_with(&clean_packet.entropy_bytes));

        let strict = Decoder::new(&bytes).expect("strict decoder");
        assert!(
            matches!(
                plan.packet_for_decoder(Some(&strict)),
                Err(crate::adapter::FastPacketError::Decode(
                    crate::JpegError::RecoveryRequired { .. }
                ))
            ),
            "{tail:x?}"
        );
        assert!(plan.packet_for_decoder(None).is_err(), "{tail:x?}");
        let lenient = Decoder::from_view(
            crate::JpegView::parse_with_options(
                &bytes,
                crate::DecodeOptions::default().with_strict(false),
            )
            .expect("view"),
        )
        .expect("lenient decoder");
        assert!(
            plan.packet_for_decoder(Some(&lenient))
                .expect("lenient packet")
                .is_some(),
            "{tail:x?}"
        );
    }

    let rejected = j2k_test_support::with_jpeg_scan_tail(clean, &[0x12, 0xff, 0x02, 0xff, 0xd9]);
    let plan =
        JpegCachedPlan::build(SharedJpegInput::try_copy_from_slice(&rejected).expect("copy input"))
            .expect("plan");
    assert!(
        matches!(
            plan.packet_state(),
            JpegFastPacketState::MalformedEntropy(_)
        ),
        "{:?}",
        plan.packet_state()
    );
    assert!(plan.packet_for_decoder(None).is_err());
}

/// A baseline image of the GPU benchmark pattern or, when `flat`, of one
/// grey, which codes each MCU in a few bytes.
fn encoded(
    subsampling: crate::JpegSubsampling,
    (width, height): (u32, u32),
    restart_interval: Option<u16>,
    flat: bool,
) -> Vec<u8> {
    let mut rgb = j2k_test_support::gpu_bench_rgb8(width, height);
    if flat {
        rgb.fill(128);
    }
    crate::encode_jpeg_baseline(
        crate::JpegSamples::Rgb8 {
            data: &rgb,
            width,
            height,
        },
        crate::JpegEncodeOptions {
            quality: 85,
            subsampling,
            restart_interval,
            backend: crate::JpegBackend::Cpu,
        },
    )
    .expect("encode seed")
    .data
}

fn plan_for(bytes: &[u8]) -> JpegCachedPlan {
    JpegCachedPlan::build(SharedJpegInput::try_copy_from_slice(bytes).expect("copy input"))
        .expect("plan")
}

fn rgb8_decode(bytes: &[u8], strict: bool) -> Result<(Vec<u8>, crate::DecodeOutcome), JpegError> {
    let options = crate::DecodeOptions::default().with_strict(strict);
    crate::JpegView::parse_with_options(bytes, options)
        .and_then(Decoder::from_view)
        .and_then(|decoder| decoder.decode_request(crate::DecodeRequest::full(PixelFormat::Rgb8)))
}

/// The packet a plan keeps, and the recovery its scan end needs.
fn kept_packet<'a>(
    plan: &'a JpegCachedPlan,
    label: &str,
) -> (&'a JpegFastPacket, Option<&'a Warning>) {
    match plan.packet_state() {
        JpegFastPacketState::Ready(packet) => (packet.as_packet(), None),
        JpegFastPacketState::NeedsRecovery { packet, warning } => {
            (packet.as_packet(), Some(warning))
        }
        state => panic!("{label}: no packet: {state:?}"),
    }
}

fn same_packet(left: &JpegFastPacket, right: &JpegFastPacket) -> bool {
    match (left, right) {
        (JpegFastPacket::Fast420(left), JpegFastPacket::Fast420(right)) => left == right,
        (JpegFastPacket::Fast422(left), JpegFastPacket::Fast422(right)) => left == right,
        (JpegFastPacket::Fast444(left), JpegFastPacket::Fast444(right)) => left == right,
        _ => false,
    }
}

/// The length of a packet's entropy bytes, and its last checkpoint's offset
/// into them.
fn entropy_end(packet: &JpegFastPacket) -> (usize, usize) {
    let (bytes, checkpoints) = match packet {
        JpegFastPacket::Fast420(packet) => (&packet.entropy_bytes, &packet.entropy_checkpoints),
        JpegFastPacket::Fast422(packet) => (&packet.entropy_bytes, &packet.entropy_checkpoints),
        JpegFastPacket::Fast444(packet) => (&packet.entropy_bytes, &packet.entropy_checkpoints),
    };
    let last = checkpoints.last().expect("a packet has a checkpoint");
    let last = usize::try_from(last.entropy_pos).expect("checkpoint offset fits usize");
    (bytes.len(), last)
}

/// Any number of 0xFF fill bytes may precede a marker (T.81 B.1.1.2), so
/// fill after the last MCU is not data. CPU decode judges a scan tail with
/// fill as it judges the tail without it, and the plan does too, with the
/// same packet: EOI after fill, or the end of the input after fill (a
/// `MissingEoi`, which neither policy rejects), leaves the clean image's
/// ready packet, and junk before fill and EOI needs the recovery CPU decode
/// reports, for the bytes before the fill. No fill reaches the entropy
/// bytes. The flat images' walks park on the last fill byte before the
/// marker at their last checkpoint, past the bytes that end the scan.
#[test]
fn fill_after_the_last_mcu_leaves_the_packet_of_the_tail_without_it() {
    use crate::JpegSubsampling::{Ybr420, Ybr422, Ybr444};
    let seeds = [
        ("420", encoded(Ybr420, (64, 48), None, false), false),
        (
            "420-restart2",
            encoded(Ybr420, (64, 48), Some(2), false),
            false,
        ),
        (
            "422-restart1",
            encoded(Ybr422, (48, 32), Some(1), false),
            false,
        ),
        (
            "444-restart3",
            encoded(Ybr444, (48, 40), Some(3), false),
            false,
        ),
        ("flat-422", encoded(Ybr422, (32, 8), None, true), true),
        ("flat-444", encoded(Ybr444, (16, 8), None, true), true),
    ];
    let cases = jpeg_scan_tail_cases();
    let filled = cases
        .iter()
        .filter(|case| case.name.contains("fill"))
        .collect::<Vec<_>>();
    assert_eq!(filled.len(), 7);
    let mut cpu_checked = 0;
    for (name, clean, parks) in &seeds {
        let clean_plan = plan_for(clean);
        let (clean_packet, None) = kept_packet(&clean_plan, name) else {
            panic!("{name}: the clean image needs a recovery");
        };
        let (entropy_len, last_offset) = entropy_end(clean_packet);
        assert_eq!(
            last_offset == entropy_len,
            *parks,
            "{name}: whether the last checkpoint parks on EOI"
        );
        for case in &filled {
            let label = format!("{name} {}", case.name);
            let unfilled_name = case.name.replace("fill-", "");
            let unfilled = cases
                .iter()
                .find(|other| other.name == unfilled_name)
                .unwrap_or_else(|| panic!("{label}: no tail without fill"));
            let bytes = with_jpeg_scan_tail(clean, &case.tail);
            let plan = plan_for(&bytes);
            let unfilled_plan = plan_for(&with_jpeg_scan_tail(clean, &unfilled.tail));
            let (packet, warning) = kept_packet(&plan, &label);
            let (unfilled_packet, unfilled_warning) =
                kept_packet(&unfilled_plan, &format!("{name} {unfilled_name}"));
            assert!(same_packet(packet, unfilled_packet), "{label}: packet");
            assert_eq!(warning, unfilled_warning, "{label}");
            let expected = match case.outcome {
                ScanTailOutcome::Accepted | ScanTailOutcome::MissingEoi => None,
                ScanTailOutcome::Recovery { bytes, marker } => {
                    Some(Warning::ExtraneousData { bytes, marker })
                }
                ScanTailOutcome::Rejected { .. } => panic!("{label}: a rejected tail"),
            };
            assert_eq!(warning, expected.as_ref(), "{label}");
            if warning.is_none() {
                assert!(same_packet(packet, clean_packet), "{label}: clean packet");
                assert!(plan.fast_packet().is_some(), "{label}");
                assert_eq!(plan.batch_summary(), clean_plan.batch_summary(), "{label}");
            }
            // Where a Huffman code's lookahead passes the end of an input
            // without EOI, CPU decode fails before it judges the end of the
            // scan; the plan builds without decoding pixels.
            if let Ok((_, outcome)) = rgb8_decode(&bytes, false) {
                let extraneous = outcome
                    .warnings
                    .iter()
                    .find(|warning| matches!(warning, Warning::ExtraneousData { .. }));
                assert_eq!(warning, extraneous, "{label}: CPU decode");
                cpu_checked += 1;
            }
        }
    }
    assert!(
        cpu_checked >= seeds.len() * (filled.len() - 1),
        "{cpu_checked}"
    );
}

/// Fill before the restart markers inside a scan is not data either: CPU
/// decode returns the clean image, and the plan keeps its packet.
#[test]
fn fill_before_restart_markers_leaves_the_clean_packet() {
    let clean = encoded(crate::JpegSubsampling::Ybr422, (48, 32), Some(1), false);
    let scan_offset = Decoder::new(&clean).expect("decoder").plan.scan_offset;
    let (header, scan) = clean.split_at(scan_offset);
    let mut filled = header.to_vec();
    let mut restarts = 0;
    for (index, &byte) in scan.iter().enumerate() {
        if byte == 0xff && matches!(scan.get(index + 1), Some(0xd0..=0xd7)) {
            filled.extend_from_slice(&[0xff; 3]);
            restarts += 1;
        }
        filled.push(byte);
    }
    assert_eq!(restarts, 11);

    let (pixels, outcome) = rgb8_decode(&filled, true).expect("CPU decode with fill");
    assert_eq!(pixels, rgb8_decode(&clean, true).expect("clean decode").0);
    assert!(outcome.warnings.is_empty(), "{:?}", outcome.warnings);
    let plan = plan_for(&filled);
    let clean_plan = plan_for(&clean);
    assert!(same_packet(
        plan.fast_packet().expect("ready packet").as_packet(),
        clean_plan.fast_packet().expect("clean packet").as_packet(),
    ));
}

#[test]
fn plan_state_rejects_ambiguous_or_contradictory_family_summaries() {
    let unsupported = JpegCachedPlan::try_new(
        SharedJpegInput::try_copy_from_slice(b"unsupported").expect("copy input"),
        DeviceBatchSummary {
            matches_fast_420: true,
            ..unsupported_summary()
        },
        ColorSpace::YCbCr,
        JpegFastPacketState::Unsupported,
    );
    assert!(matches!(unsupported, Err(JpegPlanCacheError::Invariant(_))));

    let packet = SharedJpegFastPacket::try_new(
        build_fast420_packet(JPEG_BASELINE_420_16X16)
            .expect("build packet")
            .into(),
    )
    .expect("share packet");
    for summary in [
        unsupported_summary(),
        DeviceBatchSummary {
            matches_fast_420: false,
            matches_fast_422: true,
            ..unsupported_summary()
        },
        DeviceBatchSummary {
            matches_fast_420: true,
            matches_fast_422: true,
            ..unsupported_summary()
        },
    ] {
        let result = JpegCachedPlan::try_new(
            SharedJpegInput::try_copy_from_slice(JPEG_BASELINE_420_16X16).expect("copy fixture"),
            summary,
            ColorSpace::YCbCr,
            JpegFastPacketState::Ready(packet.clone()),
        );
        assert!(matches!(result, Err(JpegPlanCacheError::Invariant(_))));
    }
}
