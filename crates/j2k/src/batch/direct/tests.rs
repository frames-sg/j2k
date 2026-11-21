// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use j2k_native::{encode, encode_htj2k, EncodeOptions};
use j2k_test_support::wrap_codestream_jp2;

fn encode_rgb_codestream(htj2k: bool) -> Vec<u8> {
    let pixels = (0..16 * 16 * 3)
        .map(|idx| u8::try_from((idx * 11 + idx / 3) & 0xff).expect("masked fixture byte"))
        .collect::<Vec<_>>();
    let options = EncodeOptions {
        reversible: true,
        num_decomposition_levels: 2,
        ..EncodeOptions::default()
    };
    if htj2k {
        encode_htj2k(&pixels, 16, 16, 3, 8, false, &options).expect("encode HTJ2K")
    } else {
        encode(&pixels, 16, 16, 3, 8, false, &options).expect("encode J2K")
    }
}

#[test]
fn htj2k_eligibility_accepts_raw_and_jp2_wrapped_inputs() {
    let raw_htj2k = encode_rgb_codestream(true);
    let jp2_htj2k = wrap_codestream_jp2(&raw_htj2k, 16, 16, 3, 8, 16);
    let raw_classic = encode_rgb_codestream(false);
    let jp2_classic = wrap_codestream_jp2(&raw_classic, 16, 16, 3, 8, 16);

    assert!(input_declares_htj2k(&raw_htj2k));
    assert!(input_declares_htj2k(&jp2_htj2k));
    assert!(!input_declares_htj2k(&raw_classic));
    assert!(!input_declares_htj2k(&jp2_classic));

    let mut malformed_jp2 = jp2_htj2k;
    malformed_jp2[11] = 0;
    assert!(!input_declares_htj2k(&malformed_jp2));
    assert!(!input_declares_htj2k(&malformed_jp2[..8]));
}

/// `codestream` with every exponent of its main no-quantization QCD raised
/// by `raise`.
fn with_raised_qcd_exponents(codestream: &[u8], raise: u8) -> Vec<u8> {
    let mut bytes = codestream.to_vec();
    let mut at = 2;
    loop {
        let marker = u16::from_be_bytes([bytes[at], bytes[at + 1]]);
        assert_ne!(marker, 0xFF90, "a QCD in the main header");
        let length = usize::from(u16::from_be_bytes([bytes[at + 2], bytes[at + 3]]));
        if marker == 0xFF5C {
            for exponent in &mut bytes[at + 5..at + 2 + length] {
                *exponent += raise << 3;
            }
            return bytes;
        }
        at += 2 + length;
    }
}

/// The direct colour plan's `f32` reversible transforms need the header to
/// bound them; a stream whose header doesn't decodes without the plan.
#[test]
fn direct_color_plans_need_a_header_that_bounds_the_reversible_transforms() {
    let pixels = (0..64 * 64 * 3)
        .map(|idx| u8::try_from((idx * 11 + idx / 3) & 0xff).expect("masked fixture byte"))
        .collect::<Vec<_>>();
    let options = EncodeOptions {
        reversible: true,
        num_decomposition_levels: 5,
        ..EncodeOptions::default()
    };
    let source = encode_htj2k(&pixels, 64, 64, 3, 8, false, &options).expect("encode HTJ2K");
    let roi = Rect::full((64, 64));
    let plan = |input: &[u8]| {
        build_direct_color_region_plan(input, roi, Downscale::None)
            .expect("direct colour planning")
            .is_some()
    };
    assert!(plan(&source));
    assert!(!plan(&with_raised_qcd_exponents(&source, 10)));
}
