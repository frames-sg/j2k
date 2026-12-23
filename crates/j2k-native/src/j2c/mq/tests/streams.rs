// SPDX-License-Identifier: MIT OR Apache-2.0

//! Round trips and recorded streams.

use crate::j2c::mq::{MqContext, MqDecoder, MqEncoder};
use alloc::vec::Vec;

fn encode(encoder: &mut MqEncoder, bit: u32, context: &mut MqContext) {
    encoder.encode(context, bit).expect("encoder output");
}

fn finish(mut encoder: MqEncoder) -> Vec<u8> {
    encoder.flush().expect("encoder output");
    encoder.into_bytes()
}

#[test]
#[cfg_attr(
    test,
    expect(clippy::similar_names, reason = "paired encoder/decoder state")
)]
fn test_encode_all_lps() {
    let mut encoder = MqEncoder::new();
    let mut ctx = MqContext::default();
    for _ in 0..50 {
        encode(&mut encoder, 1, &mut ctx);
    }
    let encoded = finish(encoder);

    let mut decoder = MqDecoder::new(&encoded);
    let mut dec_ctx = MqContext::default();
    for _ in 0..50 {
        assert_eq!(decoder.decode(&mut dec_ctx), 1);
    }
}

#[test]
#[cfg_attr(
    test,
    expect(clippy::similar_names, reason = "paired encoder/decoder state")
)]
fn test_multiple_contexts() {
    let symbols_a = [0u32, 1, 0, 0, 1, 1, 0, 1];
    let symbols_b = [1u32, 1, 0, 1, 0, 0, 1, 0];

    let mut encoder = MqEncoder::new();
    let mut ctx_a = MqContext::default();
    let mut ctx_b = MqContext::default();

    for i in 0..8 {
        encode(&mut encoder, symbols_a[i], &mut ctx_a);
        encode(&mut encoder, symbols_b[i], &mut ctx_b);
    }
    let encoded = finish(encoder);

    let mut decoder = MqDecoder::new(&encoded);
    let mut dec_ctx_a = MqContext::default();
    let mut dec_ctx_b = MqContext::default();

    for i in 0..8 {
        assert_eq!(decoder.decode(&mut dec_ctx_a), symbols_a[i]);
        assert_eq!(decoder.decode(&mut dec_ctx_b), symbols_b[i]);
    }
}

#[test]
#[cfg_attr(
    test,
    expect(clippy::similar_names, reason = "paired encoder/decoder state")
)]
fn test_many_context_round_trip() {
    let mut state = 0x1234_5678u32;
    let mut symbols = Vec::new();
    let mut labels = Vec::new();
    let mut encoder = MqEncoder::new();
    let mut enc_contexts = [MqContext::default(); 19];
    enc_contexts[0] = MqContext::ZERO_NEIGHBOURS;
    enc_contexts[17] = MqContext::RUN_LENGTH;
    enc_contexts[18] = MqContext::UNIFORM;

    for _ in 0..100_000 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let label = (state % 19) as usize;
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let bit = (state >> 31) & 1;
        encode(&mut encoder, bit, &mut enc_contexts[label]);
        labels.push(label);
        symbols.push(bit);
    }

    let encoded = finish(encoder);
    // Internal 0xFF bytes (and their stuffed successors) must survive; only a
    // terminal 0xFF is omitted.
    assert!(encoded[..encoded.len() - 1].contains(&0xFF));
    assert_ne!(encoded.last(), Some(&0xFF));
    let mut decoder = MqDecoder::new(&encoded);
    let mut dec_contexts = [MqContext::default(); 19];
    dec_contexts[0] = MqContext::ZERO_NEIGHBOURS;
    dec_contexts[17] = MqContext::RUN_LENGTH;
    dec_contexts[18] = MqContext::UNIFORM;

    for (index, (&label, &symbol)) in labels.iter().zip(symbols.iter()).enumerate() {
        let decoded = decoder.decode(&mut dec_contexts[label]);
        assert_eq!(decoded, symbol, "mismatch at symbol {index}");
    }
}

#[test]
#[cfg_attr(
    test,
    expect(clippy::similar_names, reason = "paired encoder/decoder state")
)]
fn test_context_state_identical() {
    let mut enc_ctx = MqContext::default();
    let mut dec_ctx = MqContext::default();

    let bits = [0u32, 0, 1, 0, 1, 1, 0, 0];
    let mut encoder = MqEncoder::new();
    for &b in &bits {
        encode(&mut encoder, b, &mut enc_ctx);
    }
    let encoded = finish(encoder);

    let mut decoder = MqDecoder::new(&encoded);
    for &b in &bits {
        let decoded = decoder.decode(&mut dec_ctx);
        assert_eq!(decoded, b);
    }

    // The decoder has followed every change of the encoder.
    assert_eq!(enc_ctx, dec_ctx);
}

#[test]
fn finish_omits_pending_terminal_ff() {
    // T.800 B.10.7: the bytes included for a code-block must not end in 0xFF.
    let mut encoder = MqEncoder::new();
    let mut context = MqContext::default();
    encode(&mut encoder, 0, &mut context);
    assert_eq!(finish(encoder), [0x7f]);
}

#[test]
#[cfg_attr(
    test,
    expect(clippy::similar_names, reason = "paired encoder/decoder state")
)]
fn short_sequences_never_end_in_ff_and_round_trip() {
    for len in 1..=8_u32 {
        for pattern in 0..(1_u32 << len) {
            let symbols: Vec<u32> = (0..len).map(|bit| (pattern >> bit) & 1).collect();
            let mut encoder = MqEncoder::new();
            let mut enc_ctx = MqContext::default();
            for &symbol in &symbols {
                encode(&mut encoder, symbol, &mut enc_ctx);
            }
            let encoded = finish(encoder);
            assert!(!encoded.is_empty(), "len {len} pattern {pattern:#b}");
            assert_ne!(
                encoded.last(),
                Some(&0xFF),
                "len {len} pattern {pattern:#b}"
            );

            let mut decoder = MqDecoder::new(&encoded);
            let mut dec_ctx = MqContext::default();
            for (index, &symbol) in symbols.iter().enumerate() {
                assert_eq!(
                    decoder.decode(&mut dec_ctx),
                    symbol,
                    "len {len} pattern {pattern:#b} symbol {index}"
                );
            }
        }
    }
}

#[test]
fn encoded_bytes_match_recorded_reference_streams() {
    // Rows: seed, ones per thousand, symbols, then the length and FNV-1a of
    // the bytes from the bit-by-bit Annex C procedure; 19 contexts as in
    // classic Tier-1.
    for (seed, ones, symbols, expected) in [
        (1, 500, 4_000, (523, 0x4140_f6e8_7ab6_78ca)),
        (2, 50, 4_000, (158, 0x7732_5507_3388_6950)),
        (3, 950, 4_000, (171, 0xc394_3501_d9e2_1f73)),
        (4, 5, 20_000, (121, 0x3797_f46b_e3be_012f)),
        (5, 1_000, 1_000, (14, 0x4eae_2264_3f55_d2e9)),
    ] {
        let mut state: u64 = seed;
        let mut encoder = MqEncoder::new();
        let mut contexts = [MqContext::default(); 19];
        for _ in 0..symbols {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let label = usize::try_from(state >> 59).expect("five bits fit usize") % 19;
            let bit = u32::from((state >> 33) % 1_000 < ones);
            encode(&mut encoder, bit, &mut contexts[label]);
        }
        let bytes = finish(encoder);
        let digest = bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
        });
        assert_eq!((bytes.len(), digest), expected, "seed {seed}");
    }
}

#[test]
fn codewords_stay_within_fifteen_bits_per_symbol_plus_the_flush() {
    // A symbol renormalizes by at most 15 bits and a byte carries at least 7,
    // so N symbols give at most 15 N / 7 bytes plus two flush bytes. Patterns:
    // every symbol the MPS, every symbol the LPS, alternating, random at one
    // half and one in twenty, and an adversary that drives a context to the
    // smallest Qe with MPS symbols and then codes its LPS, the costliest
    // symbol there is.
    for pattern in 0..6 {
        for symbols in [1_usize, 2, 7, 15, 100, 10_000, 200_000] {
            let mut encoder = MqEncoder::new();
            let mut contexts = [MqContext::default(); 19];
            let mut state = 0x9e37_79b9_7f4a_7c15_u64;
            for index in 0..symbols {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let label = index % 19;
                let context = &mut contexts[label];
                let mps = u32::from(context.mps());
                let bit = match pattern {
                    0 => mps,
                    1 => 1 - mps,
                    2 => u32::from(index % 2 == 0),
                    3 => u32::from(state >> 63 == 1),
                    4 => u32::from(state.is_multiple_of(20)),
                    _ if context.index() == 45 => 1 - mps,
                    _ => mps,
                };
                encode(&mut encoder, bit, context);
            }
            let bytes = finish(encoder).len();
            assert!(
                bytes <= (15 * symbols).div_ceil(7) + 2,
                "pattern {pattern}, {symbols} symbols: {bytes} bytes"
            );
        }
    }
}
