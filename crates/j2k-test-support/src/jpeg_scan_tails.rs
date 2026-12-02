// SPDX-License-Identifier: MIT OR Apache-2.0

//! What may follow the last MCU of a single-scan JPEG: tails that replace a
//! clean stream's final EOI, each with the outcome CPU decode gives it under
//! the strict and lenient policies.

/// How CPU decode of a whole image judges a scan tail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScanTailOutcome {
    /// EOI after any `0xFF` fill bytes and `APPn` or COM segments: decoded
    /// under both policies, without a warning.
    Accepted,
    /// The input ends after the data and any fill bytes and `APPn` or COM
    /// segments: decoded under both policies with a missing-EOI warning.
    MissingEoi,
    /// Extraneous data: strict decoding requires a recovery, and lenient
    /// decoding decodes with an extraneous-data warning of these `bytes`
    /// before `marker` (`None` at the end of the input).
    Recovery {
        /// Bytes before the marker, fill excluded.
        bytes: usize,
        /// The marker after them.
        marker: Option<u8>,
    },
    /// An unexpected-marker error under both policies.
    Rejected {
        /// The marker found where EOI belongs.
        marker: u8,
    },
}

/// One tail and its outcome.
#[derive(Clone, Debug)]
pub struct ScanTailCase {
    /// A short name for messages.
    pub name: String,
    /// The bytes that replace the clean stream's final EOI.
    pub tail: Vec<u8>,
    /// What CPU decode of the whole image does with them.
    pub outcome: ScanTailOutcome,
}

const EOI: &[u8] = &[0xff, 0xd9];

/// Markers that may follow the last MCU in a stream lenient decoding
/// accepts, with a segment where the marker has one: RST3, APP1, COM, DNL.
const ACCEPTED_MARKERS: &[(u8, &[u8])] = &[
    (0xd3, &[0xff, 0xd3]),
    (0xe1, &[0xff, 0xe1, 0x00, 0x04, b'a', b'b']),
    (0xfe, &[0xff, 0xfe, 0x00, 0x04, b'a', b'b']),
    (0xdc, &[0xff, 0xdc, 0x00, 0x04, 0x00, 0x30]),
];

/// Markers that are an error there under either policy: DHT, SOF0, a
/// reserved code, and TEM.
const REJECTED_MARKERS: &[(u8, &[u8])] = &[
    (0xc4, &[0xff, 0xc4, 0x00, 0x04, 0x00, 0x00]),
    (0xc0, &[0xff, 0xc0, 0x00, 0x04, 0x00, 0x00]),
    (0x02, &[0xff, 0x02]),
    (0x01, &[0xff, 0x01]),
];

/// Every scan tail the rules distinguish.
///
/// They are EOI with and without fill, the end of the input, extraneous
/// bytes (including a stuffed `FF 00` pair) before EOI, fill, each accepted
/// and each rejected marker, and the end of the input, those markers
/// straight after the data, and `APPn` and COM segments straight after the
/// data with each of those after them.
#[must_use]
pub fn jpeg_scan_tail_cases() -> Vec<ScanTailCase> {
    let mut cases = vec![
        case("eoi", &[EOI], ScanTailOutcome::Accepted),
        case("fill-eoi", &[&[0xff, 0xff], EOI], ScanTailOutcome::Accepted),
        case("end", &[], ScanTailOutcome::MissingEoi),
        case("fill-end", &[&[0xff, 0xff]], ScanTailOutcome::MissingEoi),
    ];
    let long: Vec<u8> = (0..200_u8).map(|byte| byte % 0xfe).collect();
    let junks: [(&str, &[u8]); 4] = [
        ("junk1", &[0x00]),
        ("junk3", &[0x12, 0x34, 0x56]),
        ("stuffed", &[0x12, 0xff, 0x00, 0x34]),
        ("junk200", &long),
    ];
    for (junk_name, junk) in junks {
        let bytes = junk.len();
        let recovery = |marker| ScanTailOutcome::Recovery {
            bytes,
            marker: Some(marker),
        };
        cases.push(case(
            &format!("{junk_name}-eoi"),
            &[junk, EOI],
            recovery(0xd9),
        ));
        cases.push(case(
            &format!("{junk_name}-fill-eoi"),
            &[junk, &[0xff, 0xff], EOI],
            recovery(0xd9),
        ));
        cases.push(case(
            &format!("{junk_name}-end"),
            &[junk],
            ScanTailOutcome::Recovery {
                bytes,
                marker: None,
            },
        ));
        for &(marker, segment) in ACCEPTED_MARKERS {
            cases.push(case(
                &format!("{junk_name}-{marker:02x}"),
                &[junk, segment, EOI],
                recovery(marker),
            ));
        }
        for &(marker, segment) in REJECTED_MARKERS {
            cases.push(case(
                &format!("{junk_name}-{marker:02x}"),
                &[junk, segment, EOI],
                ScanTailOutcome::Rejected { marker },
            ));
        }
    }
    for &(marker, segment) in ACCEPTED_MARKERS {
        cases.push(case(
            &format!("{marker:02x}"),
            &[segment, EOI],
            // An APPn or COM segment straight after the data is metadata.
            if matches!(marker, 0xe0..=0xef | 0xfe) {
                ScanTailOutcome::Accepted
            } else {
                ScanTailOutcome::Recovery {
                    bytes: 0,
                    marker: Some(marker),
                }
            },
        ));
    }
    cases.extend(metadata_segment_cases());
    cases.push(case(
        "fill-d3",
        &[&[0xff], ACCEPTED_MARKERS[0].1, EOI],
        ScanTailOutcome::Recovery {
            bytes: 0,
            marker: Some(0xd3),
        },
    ));
    for &(marker, segment) in REJECTED_MARKERS {
        cases.push(case(
            &format!("{marker:02x}"),
            &[segment, EOI],
            ScanTailOutcome::Rejected { marker },
        ));
    }
    cases
}

/// Tails that start with `APPn` or COM segments straight after the data.
/// What follows the segments is judged as if it followed the data, and a
/// segment the input cuts off is no segment.
fn metadata_segment_cases() -> Vec<ScanTailCase> {
    let (app1, com) = (ACCEPTED_MARKERS[1].1, ACCEPTED_MARKERS[2].1);
    let recovery = |bytes, marker| ScanTailOutcome::Recovery { bytes, marker };
    vec![
        case("fill-fe", &[&[0xff], com, EOI], ScanTailOutcome::Accepted),
        case("e1-fe", &[app1, com, EOI], ScanTailOutcome::Accepted),
        case("fe-end", &[com], ScanTailOutcome::MissingEoi),
        case(
            "fe-fill-end",
            &[com, &[0xff, 0xff]],
            ScanTailOutcome::MissingEoi,
        ),
        case(
            "fe-junk1-eoi",
            &[com, &[0x00], EOI],
            recovery(1, Some(0xd9)),
        ),
        case("fe-junk1-end", &[com, &[0x00]], recovery(1, None)),
        case(
            "fe-d3",
            &[com, ACCEPTED_MARKERS[0].1, EOI],
            recovery(0, Some(0xd3)),
        ),
        case(
            "fe-junk1-fe",
            &[com, &[0x00], com, EOI],
            recovery(1, Some(0xfe)),
        ),
        case(
            "fe-c4",
            &[com, REJECTED_MARKERS[0].1, EOI],
            ScanTailOutcome::Rejected { marker: 0xc4 },
        ),
        case("fe-cut", &[&com[..5]], recovery(0, Some(0xfe))),
    ]
}

fn case(name: &str, parts: &[&[u8]], outcome: ScanTailOutcome) -> ScanTailCase {
    ScanTailCase {
        name: name.to_string(),
        tail: parts.concat(),
        outcome,
    }
}

/// `clean`, which must end with EOI straight after its scan's data, with
/// that EOI replaced by `tail`.
///
/// # Panics
///
/// Panics when `clean` doesn't end with EOI.
#[must_use]
pub fn with_jpeg_scan_tail(clean: &[u8], tail: &[u8]) -> Vec<u8> {
    let body = clean.strip_suffix(EOI).expect("a clean JPEG ends with EOI");
    [body, tail].concat()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tails_replace_only_the_final_eoi() {
        let clean = [0xff, 0xd8, 0x12, 0xff, 0xd9];
        assert_eq!(
            with_jpeg_scan_tail(&clean, &[0x00]),
            [0xff, 0xd8, 0x12, 0x00]
        );
        let cases = jpeg_scan_tail_cases();
        let names = cases.iter().map(|case| case.name.as_str());
        assert_eq!(
            names
                .clone()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            cases.len()
        );
        assert!(cases.iter().any(|case| case.name == "stuffed-fe"));
    }
}
