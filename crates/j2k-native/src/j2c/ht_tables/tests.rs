// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    HT_UVLC_ENCODE_TABLE, HT_UVLC_ENCODE_TABLE_BYTES, HT_VLC_ENCODE_TABLE0, HT_VLC_ENCODE_TABLE1,
    UVLC_TABLE0, UVLC_TABLE1, VLC_TABLE0, VLC_TABLE1,
};

/// Every codeword that the encoder tables have is one that the decoder tables
/// decode to the same quad.
#[test]
fn encoder_codewords_decode_to_their_quad() {
    for (encode, decode) in [
        (&HT_VLC_ENCODE_TABLE0, &VLC_TABLE0),
        (&HT_VLC_ENCODE_TABLE1, &VLC_TABLE1),
    ] {
        let mut codewords = 0;
        for (index, &entry) in encode.iter().enumerate() {
            let (context, rho, pattern) = (index >> 8, index >> 4 & 15, index & 15);
            if entry == 0 {
                // No codeword: nothing is significant in context 0, or the
                // pattern has bits of samples that are not.
                assert!(
                    context == 0 && rho == 0 || pattern & !rho != 0,
                    "{index:#x}"
                );
                continue;
            }
            codewords += 1;
            let (code, length, known) = (entry >> 8, entry >> 4 & 15, usize::from(entry & 15));
            let decoded = usize::from(decode[context << 7 | usize::from(code)]);
            assert_eq!(decoded & 7, usize::from(length), "{index:#x}");
            assert_eq!(decoded >> 3 & 1 != 0, pattern != 0, "{index:#x}");
            assert_eq!(decoded >> 4 & 15, rho, "{index:#x}");
            assert_eq!(decoded >> 8 & 15, pattern & known, "{index:#x}");
            assert_eq!(decoded >> 12, known, "{index:#x}");
        }
        // Each of 8 contexts has 3^4 pairs of a rho and a pattern within it,
        // but for the pair without samples in context 0.
        assert_eq!(codewords, 8 * 81 - 1);
    }
}

/// A pair of residuals written with the encoder table reads back from the
/// decoder tables.
#[test]
fn residual_pairs_read_back() {
    for u0 in 0..=32_u32 {
        for u1 in 0..=32_u32 {
            let modes = usize::from(u0 != 0) << 6 | usize::from(u1 != 0) << 7;
            assert_eq!(read_pair(&UVLC_TABLE1, modes, [u0, u1], 0), [u0, u1]);
            if u0.min(u1) > 2 {
                // The first row with MEL symbol 1.
                assert_eq!(read_pair(&UVLC_TABLE0, 256, [u0 - 2, u1 - 2], 2), [u0, u1]);
            } else if u0 <= 2 {
                assert_eq!(read_pair(&UVLC_TABLE0, modes, [u0, u1], 0), [u0, u1]);
            }
        }
    }
    // The first row with MEL symbol 0: after a first residual above 2, one bit
    // tells whether the second is 1 or 2.
    for second in [1, 2] {
        let prefixes = 0b100 | (second - 1) << 3;
        let entry = UVLC_TABLE0[0xC0 | prefixes];
        assert_eq!(entry & 7, 4);
        assert_eq!(usize::from(entry >> 13), second);
    }
}

fn read_pair(table: &[u16], mode: usize, written: [u32; 2], extra: u32) -> [u32; 2] {
    let [first, second] = written.map(|u| HT_UVLC_ENCODE_TABLE[u as usize]);
    let mut stream = 0_usize;
    let mut length = 0;
    for (bits, count) in [
        (first.pre, first.pre_len),
        (second.pre, second.pre_len),
        (first.suf, first.suf_len),
        (second.suf, second.suf_len),
    ] {
        stream |= usize::from(bits) << length;
        length += count;
    }
    if mode == 0 {
        assert_eq!(length, 0);
        return [0, 0];
    }
    let entry = u32::from(table[mode | stream & 63]);
    let (prefixes, suffixes, suffix) = (entry & 7, entry >> 3 & 15, entry >> 7 & 7);
    assert_eq!(u32::from(length), prefixes + suffixes);
    let stream = u32::try_from(stream).expect("short stream") >> prefixes;
    let first = (entry >> 10 & 7) + (stream & ((1 << suffix) - 1));
    let second = (entry >> 13) + (stream >> suffix & ((1 << (suffixes - suffix)) - 1));
    // The extra 2 is in the table, not in what was written.
    assert_eq!([first, second], written.map(|u| u + extra));
    [first, second]
}

#[test]
fn residual_extensions_continue_from_33() {
    for (u, row) in HT_UVLC_ENCODE_TABLE.iter().enumerate().skip(33) {
        assert_eq!(
            (row.pre, row.pre_len, row.suf_len, row.ext_len),
            (0, 3, 5, 4)
        );
        assert_eq!(5 + usize::from(row.suf) + 4 * usize::from(row.ext), u);
    }
    let bytes = HT_UVLC_ENCODE_TABLE_BYTES.as_chunks::<6>().0;
    for (row, bytes) in HT_UVLC_ENCODE_TABLE.iter().zip(bytes) {
        let fields = [
            row.pre,
            row.pre_len,
            row.suf,
            row.suf_len,
            row.ext,
            row.ext_len,
        ];
        assert_eq!(&fields, bytes);
    }
}
