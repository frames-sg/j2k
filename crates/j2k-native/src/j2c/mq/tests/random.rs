// SPDX-License-Identifier: MIT OR Apache-2.0

//! The MQ coder against transcriptions of the flowcharts in Annex C and J.1, on
//! random and adversarial data.

use super::support::designs::Design;
use super::support::{reference, Rng};
use crate::j2c::mq::{Error, MqContext, MqDecoder, MqEncoder};

/// Decodes the context sequence with `D` and returns the decisions together
/// with the final context states.
fn run<'a, D: Design<'a>>(
    data: &'a [u8],
    states: &[(u8, u8)],
    sequence: &[u8],
) -> (Vec<u8>, Vec<(u8, u8)>) {
    let mut decoder = D::start(data);
    let mut contexts: Vec<_> = states.iter().map(|&(i, mps)| D::context(i, mps)).collect();
    let decisions = sequence
        .iter()
        .map(|&cx| decoder.decode(&mut contexts[usize::from(cx)]) as u8)
        .collect();
    (decisions, contexts.into_iter().map(D::state).collect())
}

/// The decoder must decode like the software-conventions flowcharts of J.1, on
/// valid and invalid data alike.
fn assert_all_match_reference(data: &[u8], states: &[(u8, u8)], sequence: &[u8]) {
    let expected = run::<reference::SoftwareDecoder>(data, states, sequence);
    let check = |name: &str, actual: (Vec<u8>, Vec<(u8, u8)>)| {
        if actual != expected {
            let at = actual.0.iter().zip(&expected.0).position(|(a, b)| a != b);
            panic!("{name} differs at decision {at:?} on {data:02X?}");
        }
    };
    check("crate", run::<MqDecoder>(data, states, sequence));
}

fn random_states(rng: &mut Rng, count: usize) -> Vec<(u8, u8)> {
    (0..count)
        .map(|_| (rng.below(47) as u8, rng.below(2) as u8))
        .collect()
}

fn random_sequence(rng: &mut Rng, contexts: usize, len: usize) -> Vec<u8> {
    (0..len).map(|_| rng.below(contexts as u32) as u8).collect()
}

/// Enough decisions to use up `len` bytes with these contexts most of the time,
/// plus some that run on exhausted data.
fn decisions_for(len: usize) -> usize {
    len * 12 + 200
}

#[test]
fn random_bytes_match_reference() {
    let mut rng = Rng::new(1);
    for round in 0..3000 {
        let len = rng.below(120) as usize;
        let data = match round % 3 {
            0 => rng.bytes(len),
            1 => rng.stuffing_heavy_bytes(len),
            _ => rng.stuffing_heavy_bytes_without_markers(len),
        };
        let states = random_states(&mut rng, 19);
        let sequence = random_sequence(&mut rng, 19, decisions_for(len));
        assert_all_match_reference(&data, &states, &sequence);
    }
}

#[test]
fn long_random_inputs_match_reference() {
    let mut rng = Rng::new(2);
    for _ in 0..6 {
        for data in [
            rng.bytes(20_000),
            rng.stuffing_heavy_bytes_without_markers(20_000),
        ] {
            let states = random_states(&mut rng, 19);
            let sequence = random_sequence(&mut rng, 19, decisions_for(data.len()));
            assert_all_match_reference(&data, &states, &sequence);
        }
    }
}

#[test]
fn single_context_from_every_state_matches_reference() {
    let mut rng = Rng::new(3);
    for index in 0..47 {
        for mps in 0..2 {
            for round in 0..12 {
                let data = if round % 2 == 0 {
                    rng.bytes(40)
                } else {
                    rng.stuffing_heavy_bytes_without_markers(40)
                };
                assert_all_match_reference(&data, &[(index, mps)], &[0; 1500]);
            }
        }
    }
}

#[test]
fn every_truncation_of_short_inputs_matches_reference() {
    let mut rng = Rng::new(4);
    for round in 0..240 {
        let full = match round % 4 {
            0 => vec![0xFF; 24],
            1 => rng.bytes(24),
            2 => rng.stuffing_heavy_bytes(24),
            _ => rng.stuffing_heavy_bytes_without_markers(24),
        };
        let states = random_states(&mut rng, 19);
        let sequence = random_sequence(&mut rng, 19, 600);
        for len in 0..=full.len() {
            assert_all_match_reference(&full[..len], &states, &sequence);
        }
    }
}

#[test]
fn all_inputs_of_up_to_two_bytes_match_reference() {
    let mut rng = Rng::new(5);
    let states = random_states(&mut rng, 5);
    let sequence = random_sequence(&mut rng, 5, 80);
    assert_all_match_reference(&[], &states, &sequence);
    for first in 0..=255 {
        assert_all_match_reference(&[first], &states, &sequence);
        for second in 0..=255 {
            assert_all_match_reference(&[first, second], &states, &sequence);
        }
    }
}

/// Three bytes around the stuffing and marker limits, in all combinations, in
/// front of data that lets a wrong carry show up later.
#[test]
fn edge_bytes_in_all_combinations_match_reference() {
    const EDGES: [u8; 8] = [0x00, 0x7F, 0x80, 0x8F, 0x90, 0xAA, 0xFE, 0xFF];
    let mut rng = Rng::new(6);
    for a in EDGES {
        for b in EDGES {
            for c in EDGES {
                for d in EDGES {
                    let mut data = vec![a, b, c, d];
                    let tail = rng.stuffing_heavy_bytes_without_markers(12);
                    data.extend(tail);
                    let states = random_states(&mut rng, 4);
                    let sequence = random_sequence(&mut rng, 4, 250);
                    assert_all_match_reference(&data, &states, &sequence);
                }
            }
        }
    }
}

/// D.4.1: running out of data is the same as two more 0xFF bytes, and the same
/// as a marker.
#[test]
fn exhausted_data_reads_as_ff_bytes() {
    let mut rng = Rng::new(7);
    for _ in 0..500 {
        let len = rng.below(20) as usize;
        let data = rng.stuffing_heavy_bytes_without_markers(len);
        let states = random_states(&mut rng, 19);
        let sequence = random_sequence(&mut rng, 19, 1000);
        let expected = run::<MqDecoder>(&data, &states, &sequence);
        for tail in [
            &[0xFF, 0xFF][..],
            &[0xFF; 9],
            &[0xFF, 0x90, 0x12, 0x34, 0x56],
        ] {
            let extended = [&data[..], tail].concat();
            assert_eq!(run::<MqDecoder>(&extended, &states, &sequence), expected);
        }
    }
}

/// After 0xFF, a byte from 0x80 to 0x8F can move the code value out of the
/// interval, which no encoder does. Annex C and J.1 decode differently then, and
/// the crate follows J.1.
#[test]
fn invalid_carries_decode_like_annex_j1() {
    let mut rng = Rng::new(8);
    let mut references_differ = 0;
    for carry in 0x80..=0x8F {
        for index in 0..47 {
            let mut data = vec![0xFF, carry];
            data.extend(rng.bytes(30));
            let states = [(index, 0), (46, 0)];
            let sequence = [0, 0, 1].repeat(200);
            assert_all_match_reference(&data, &states, &sequence);
            let annex_c = run::<reference::Decoder>(&data, &states, &sequence);
            let annex_j = run::<reference::SoftwareDecoder>(&data, &states, &sequence);
            references_differ += u32::from(annex_c != annex_j);
        }
    }
    assert!(references_differ > 300, "only {references_differ} cases");
}

/// Compares the run query with single steps of the J.1 flowcharts: a decision
/// belongs to the run if it only subtracts Qe from A.
#[test]
fn mps_runs_match_single_decisions() {
    let mut rng = Rng::new(13);
    let mut longest = 0;
    let mut nonzero = 0;
    for round in 0..240 {
        let len = rng.below(60) as usize;
        let data = match round % 3 {
            0 => rng.bytes(len),
            1 => rng.stuffing_heavy_bytes(len),
            // Few LPS, so that contexts reach small Qe and runs get long.
            _ => vec![if rng.chance(1, 2) { 0x00 } else { 0xAA }; len],
        };
        let states = random_states(&mut rng, 6);
        let mut contexts: Vec<_> = states
            .iter()
            .map(|&(i, mps)| MqContext::new(i, mps).unwrap())
            .collect();
        let mut decoder = MqDecoder::new(&data);
        let mut flowcharts = reference::SoftwareDecoder::new(&data);
        for _ in 0..120 {
            let which = rng.below(6) as usize;
            let cx = contexts[which];
            let mut flowcharts_cx = reference::Cx {
                i: cx.index(),
                mps: cx.mps(),
            };
            let qe = reference::TABLE_C2[usize::from(cx.index())].0;

            let before = decoder.clone();
            let count = decoder.mps_run(cx);
            assert_eq!(decoder, before);
            longest = longest.max(count);
            nonzero += u32::from(count > 0);

            // A part of the run, then the rest with a limit that is too large.
            let part = rng.below(count + 1);
            let mut jumped = decoder.clone();
            assert_eq!(jumped.take_mps_run(cx, 0), 0);
            assert_eq!(jumped, decoder);
            assert_eq!(jumped.take_mps_run(cx, part), part);
            for step in 0..count {
                if step == part {
                    assert_eq!(jumped, decoder, "after {part} of {count}");
                }
                let mut same_cx = cx;
                assert_eq!(decoder.decode(&mut same_cx), u32::from(cx.mps()));
                assert_eq!(same_cx, cx);

                let (a, c, ct) = flowcharts.registers();
                assert_eq!(flowcharts.decode(&mut flowcharts_cx), u32::from(cx.mps()));
                assert_eq!(flowcharts.registers(), (a - qe, c, ct));
            }
            assert_eq!(jumped.mps_run(cx), count - part);
            let limit = if rng.chance(1, 2) { u32::MAX } else { count };
            assert_eq!(jumped.take_mps_run(cx, limit), count - part);
            assert_eq!(jumped, decoder, "after all {count}");

            // The decision after the run is not part of it.
            assert_eq!(decoder.mps_run(cx), 0);
            let (a, _, _) = flowcharts.registers();
            let bit = flowcharts.decode(&mut flowcharts_cx);
            let plain = bit == u32::from(cx.mps()) && flowcharts.registers().0 == a - qe;
            assert!(!plain, "the run is longer than {count}");
            assert_eq!(decoder.decode(&mut contexts[which]), bit);
        }
    }
    // A run cannot be longer than 0x7FFF, which takes Qe = 1 and A = 0xFFFF.
    assert!((0x7000..=0x7FFF).contains(&longest), "{longest}");
    assert!(nonzero > 10_000, "{nonzero}");
}

#[test]
fn a_copy_continues_like_the_original() {
    let mut rng = Rng::new(14);
    let data = rng.bytes(400);
    let sequence = random_sequence(&mut rng, 19, 3000);
    let mut contexts = [MqContext::INITIAL; 256];
    let mut decoder = MqDecoder::new(&data);
    for part in sequence.chunks(100) {
        let mut local = decoder.clone();
        let mut local_contexts = contexts;
        for &cx in part {
            let cx = usize::from(cx);
            assert_eq!(
                local.decode(&mut local_contexts[cx]),
                decoder.decode(&mut contexts[cx])
            );
        }
        assert_eq!(local, decoder);
        assert_eq!(local_contexts, contexts);
        decoder = local;
    }
}

struct Decisions {
    sequence: Vec<u8>,
    bits: Vec<u8>,
}

/// Decisions whose probability of being 1 is `ones[context]` out of 1000.
fn biased_decisions(rng: &mut Rng, ones: &[u32], len: usize) -> Decisions {
    let sequence = random_sequence(rng, ones.len(), len);
    let bits = sequence
        .iter()
        .map(|&cx| u8::from(rng.chance(ones[usize::from(cx)], 1000)))
        .collect();
    Decisions { sequence, bits }
}

const BIASES: [&[u32]; 7] = [
    &[500],
    &[0],
    &[1000],
    &[3],
    &[20, 980],
    &[500, 480, 520, 300],
    &[
        1, 10, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 950, 990, 999, 500, 500, 30, 500,
    ],
];

#[test]
fn encoder_matches_reference_and_round_trips() {
    let mut rng = Rng::new(9);
    for ones in BIASES {
        for round in 0..150 {
            let len = if round == 0 {
                100_000
            } else {
                rng.below(600) as usize
            };
            let input = biased_decisions(&mut rng, ones, len);
            let states = random_states(&mut rng, ones.len());

            let mut encoder = MqEncoder::new();
            let longest = MqEncoder::max_len(len, ones.len(), 1).unwrap();
            let mut contexts: Vec<_> = states
                .iter()
                .map(|&(i, mps)| MqContext::new(i, mps).unwrap())
                .collect();
            let mut flowcharts = reference::Encoder::new();
            let mut flowcharts_contexts: Vec<_> = states
                .iter()
                .map(|&(i, mps)| reference::Cx { i, mps })
                .collect();
            for (&cx, &bit) in input.sequence.iter().zip(&input.bits) {
                let cx = usize::from(cx);
                encoder.encode(&mut contexts[cx], bit.into()).unwrap();
                flowcharts.encode(&mut flowcharts_contexts[cx], u32::from(bit));
            }
            let predictable = rng.chance(1, 2);
            let (len, expected) = if predictable {
                (encoder.flush_predictable(), flowcharts.flush_predictable())
            } else {
                (encoder.flush(), flowcharts.flush())
            };
            assert_eq!(len, Ok(encoder.bytes().len()));
            assert_eq!(encoder.bytes(), expected);
            assert_ne!(encoder.bytes().last(), Some(&0xFF));
            assert!(encoder.bytes().len() <= longest);

            // On valid data Annex C and J.1 agree.
            assert_all_match_reference(encoder.bytes(), &states, &input.sequence);
            let (decoded, _) = run::<MqDecoder>(encoder.bytes(), &states, &input.sequence);
            assert_eq!(decoded, input.bits);
            let (decoded, _) = run::<reference::Decoder>(encoder.bytes(), &states, &input.sequence);
            assert_eq!(decoded, input.bits);
        }
    }
}

#[test]
fn coded_data_never_contains_a_marker() {
    let mut rng = Rng::new(10);
    let mut stuffed = 0;
    for _ in 0..40 {
        let input = biased_decisions(&mut rng, &[500, 100, 990], 20_000);
        let mut encoder = MqEncoder::new();
        let mut contexts = [MqContext::INITIAL; 3];
        for (&cx, &bit) in input.sequence.iter().zip(&input.bits) {
            encoder
                .encode(&mut contexts[usize::from(cx)], bit.into())
                .unwrap();
        }
        encoder.flush().unwrap();
        for pair in encoder.bytes().windows(2).filter(|pair| pair[0] == 0xFF) {
            assert!(pair[1] <= 0x8F, "{pair:02X?}");
            stuffed += 1;
        }
    }
    assert!(stuffed > 100, "only {stuffed} stuffed bytes were exercised");
}

#[test]
fn segments_after_a_flush_are_independent() {
    let mut rng = Rng::new(11);
    let ones = [500, 30, 900];
    let states = [(0, 0), (4, 0), (46, 0)];
    for _ in 0..200 {
        let mut encoder = MqEncoder::new();
        let mut contexts = states.map(|(i, mps)| MqContext::new(i, mps).unwrap());
        let mut segments = Vec::new();
        let mut start = 0;
        for _ in 0..5 {
            let len = rng.below(80) as usize;
            let input = biased_decisions(&mut rng, &ones, len);
            for (&cx, &bit) in input.sequence.iter().zip(&input.bits) {
                encoder
                    .encode(&mut contexts[usize::from(cx)], bit.into())
                    .unwrap();
            }
            let end = encoder.flush().unwrap();
            segments.push((start..end, input));
            start = end;
        }
        // The contexts carry over from one segment to the next.
        let bytes = encoder.into_bytes();
        let mut contexts = states.map(|(i, mps)| MqContext::new(i, mps).unwrap());
        for (range, input) in segments {
            let mut decoder = MqDecoder::new(&bytes[range]);
            for (&cx, &bit) in input.sequence.iter().zip(&input.bits) {
                assert_eq!(
                    decoder.decode(&mut contexts[usize::from(cx)]),
                    u32::from(bit)
                );
            }
        }
    }
}

#[test]
fn sufficient_len_covers_every_pass() {
    let mut rng = Rng::new(12);
    let mut widest_margin = 0;
    for ones in BIASES {
        for _ in 0..60 {
            let len = 1 + rng.below(400) as usize;
            let input = biased_decisions(&mut rng, ones, len);
            let states = random_states(&mut rng, ones.len());
            let mut encoder = MqEncoder::new();
            let mut contexts: Vec<_> = states
                .iter()
                .map(|&(i, mps)| MqContext::new(i, mps).unwrap())
                .collect();
            let mut lengths = vec![encoder.sufficient_len()];
            for (&cx, &bit) in input.sequence.iter().zip(&input.bits) {
                encoder
                    .encode(&mut contexts[usize::from(cx)], bit.into())
                    .unwrap();
                lengths.push(encoder.sufficient_len());
            }
            encoder.flush().unwrap();
            let bytes = encoder.bytes();
            assert!(lengths.windows(2).all(|pair| pair[0] <= pair[1]));
            for (count, &len) in lengths.iter().enumerate() {
                let mut prefix = &bytes[..len.min(bytes.len())];
                widest_margin = widest_margin.max(len.saturating_sub(bytes.len()));
                // Also without a final 0xFF, which B.10.7 moves to the next pass.
                if prefix.last() == Some(&0xFF) {
                    prefix = &prefix[..prefix.len() - 1];
                }
                let (decoded, _) = run::<MqDecoder>(prefix, &states, &input.sequence[..count]);
                assert_eq!(decoded, input.bits[..count], "after {count} decisions");
            }
        }
    }
    assert!(widest_margin <= 3, "{widest_margin}");
}

#[test]
fn empty_segment_is_what_the_flowcharts_give() {
    let mut encoder = MqEncoder::new();
    assert_eq!(encoder.flush(), Ok(2));
    assert_eq!(encoder.bytes(), reference::Encoder::new().flush());
    assert_eq!(encoder.flush_predictable(), Ok(2));
    assert_eq!(reference::Encoder::new().flush_predictable(), [0_u8; 0]);
}

/// Short segments meet every value of CT at the end, with and without a complete
/// byte before.
#[test]
fn predictable_termination_follows_d42() {
    let mut rng = Rng::new(15);
    let mut lengths = [0; 8];
    for _ in 0..20_000 {
        let input_len = rng.below(24) as usize;
        let states = random_states(&mut rng, 3);
        let input = biased_decisions(&mut rng, &[500, 100, 950], input_len);
        let mut encoder = MqEncoder::new();
        // Something in front that must not have any influence.
        let mut start = 0;
        if rng.chance(1, 2) {
            encoder.encode(&mut { MqContext::UNIFORM }, 1).unwrap();
            start = encoder.flush().unwrap();
        }
        let mut flowcharts = reference::Encoder::new();
        for (&cx, &bit) in input.sequence.iter().zip(&input.bits) {
            let (i, mps) = states[usize::from(cx)];
            encoder
                .encode(&mut MqContext::new(i, mps).unwrap(), bit.into())
                .unwrap();
            flowcharts.encode(&mut reference::Cx { i, mps }, u32::from(bit));
        }
        let end = encoder.flush_predictable().unwrap();
        let expected = flowcharts.flush_predictable();
        assert_eq!(&encoder.bytes()[start..end], expected);
        lengths[expected.len().min(7)] += 1;

        let mut decoder = MqDecoder::new(&encoder.bytes()[start..end]);
        for (&cx, &bit) in input.sequence.iter().zip(&input.bits) {
            let (i, mps) = states[usize::from(cx)];
            let mut cx = MqContext::new(i, mps).unwrap();
            assert_eq!(decoder.decode(&mut cx), u32::from(bit));
        }
    }
    assert!(lengths.iter().all(|&count| count > 50), "{lengths:?}");
}

/// A run of MPS decisions leaves the encoder as single calls do.
#[test]
fn encoded_mps_runs_match_single_decisions() {
    let mut rng = Rng::new(16);
    let (mut longest, mut cut) = (0, 0);
    for _ in 0..400 {
        let states = random_states(&mut rng, 6);
        let contexts: Vec<_> = states
            .iter()
            .map(|&(i, mps)| MqContext::new(i, mps).unwrap())
            .collect();
        let (mut runs, mut runs_contexts) = (MqEncoder::new(), contexts.clone());
        let (mut single, mut single_contexts) = (MqEncoder::new(), contexts);
        for _ in 0..200 {
            let which = rng.below(6) as usize;
            let cx = runs_contexts[which];
            let limit = match rng.below(4) {
                0 => rng.below(4),
                1 => rng.below(40),
                2 => 100_000,
                _ => u32::MAX,
            };
            let count = runs.put_mps_run(cx, limit);
            assert!(count <= limit);
            for _ in 0..count {
                single
                    .encode(&mut single_contexts[which], cx.mps().into())
                    .unwrap();
                assert_eq!(single_contexts[which], cx, "no change within a run");
            }
            longest = longest.max(count);
            if count < limit {
                // One more would renormalize.
                assert_eq!(runs.put_mps_run(cx, 1), 0);
                cut += 1;
            }
            let bit = rng.below(2);
            runs.encode(&mut runs_contexts[which], bit).unwrap();
            single.encode(&mut single_contexts[which], bit).unwrap();
        }
        assert_eq!(runs.flush(), single.flush());
        assert_eq!(runs.bytes(), single.bytes());
    }
    assert!(longest > 0x7000 && cut > 1000, "{longest} {cut}");
}

#[test]
fn cleared_encoder_starts_over() {
    let mut encoder = MqEncoder::new();
    let mut cx = MqContext::UNIFORM;
    for bit in [1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1] {
        encoder.encode(&mut cx, bit).unwrap();
    }
    encoder.clear();
    assert_eq!(encoder.bytes(), [0_u8; 0]);
    assert_eq!(encoder.flush(), Ok(2));
    assert_eq!(encoder.bytes(), reference::Encoder::new().flush());
}

/// `encode_reserved` does the same as `encode`, and exceeding the reservation is
/// reported.
#[test]
fn reserved_decisions_match_checked_ones() {
    let mut rng = Rng::new(17);
    for round in 0..300 {
        let (mut checked, mut reserved) = (MqEncoder::new(), MqEncoder::new());
        for part in 0..20 {
            let count = rng.below(60) as usize;
            reserved.reserve_decisions(count).unwrap();
            for _ in 0..count {
                // States with a small Qe, whose LPS completes the most bytes.
                let index = if round % 2 == 0 {
                    45
                } else {
                    rng.below(47) as u8
                };
                let cx = MqContext::new(index, 0).unwrap();
                let bit = if round % 4 == 0 { 1 } else { rng.below(2) };
                let (mut first, mut second) = (cx, cx);
                checked.encode(&mut first, bit).unwrap();
                reserved.encode_reserved(&mut second, bit);
                assert_eq!(first, second);
            }
            if part % 7 == 6 {
                assert_eq!(checked.flush(), reserved.flush());
            }
        }
        assert_eq!(checked.flush(), reserved.flush());
        assert_eq!(checked.bytes(), reserved.bytes());

        // Far more than there is room for.
        let capacity = reserved.capacity();
        for _ in 0..capacity + 10 {
            reserved.encode_reserved(&mut MqContext::new(45, 0).unwrap(), 1);
        }
        assert_eq!(reserved.flush(), Err(Error::OutOfMemory));
        assert_eq!(reserved.reserve_decisions(1), Err(Error::OutOfMemory));
        assert_eq!(
            reserved.encode(&mut { MqContext::INITIAL }, 0),
            Err(Error::OutOfMemory)
        );
        assert_eq!(reserved.bytes(), [0_u8; 0]);
        assert_eq!(reserved.capacity(), capacity);
        reserved.clear();
        assert_eq!(
            reserved.reserve_decisions(usize::MAX),
            Err(Error::OutOfMemory)
        );
        assert_eq!(reserved.flush(), Ok(2));
    }
}
