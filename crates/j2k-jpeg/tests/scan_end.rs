// SPDX-License-Identifier: MIT OR Apache-2.0

//! What may follow the last MCU of a single-scan JPEG, judged under the
//! strict and lenient policies on every request that reads the end of the
//! scan, and ignored by regions that stop before it.

use j2k_jpeg::{
    DecodeOptions, DecodeOutcome, DecodeRequest, Decoder, Downscale, JpegError, JpegView,
    PixelFormat, Rect, Warning,
};
use j2k_test_support::{jpeg_scan_tail_cases, with_jpeg_scan_tail, ScanTailOutcome};

struct Seed {
    name: &'static str,
    bytes: Vec<u8>,
    fmt: PixelFormat,
    /// Whether a region in the first MCU row stops before the end of the
    /// scan: it does for the colour DCT routes, never for lossless and
    /// 12-bit decodes, which read the whole scan, and the grayscale route
    /// decides by image size.
    regions_stop_early: Option<bool>,
    scaled: bool,
}

fn baseline(
    subsampling: j2k_jpeg::JpegSubsampling,
    size: (u32, u32),
    restart: Option<u16>,
) -> Vec<u8> {
    let (width, height) = size;
    let rgb = j2k_test_support::gpu_bench_rgb8(width, height);
    let gray = rgb.iter().step_by(3).copied().collect::<Vec<_>>();
    let samples = if subsampling == j2k_jpeg::JpegSubsampling::Gray {
        j2k_jpeg::JpegSamples::Gray8 {
            data: &gray,
            width,
            height,
        }
    } else {
        j2k_jpeg::JpegSamples::Rgb8 {
            data: &rgb,
            width,
            height,
        }
    };
    j2k_jpeg::encode_jpeg_baseline(
        samples,
        j2k_jpeg::JpegEncodeOptions {
            quality: 85,
            subsampling,
            restart_interval: restart,
            backend: j2k_jpeg::JpegBackend::Cpu,
        },
    )
    .expect("encode baseline seed")
    .data
}

fn seeds() -> Vec<Seed> {
    use j2k_jpeg::JpegSubsampling::{Gray, Ybr420, Ybr444};
    let gray12 = (0..40_u16 * 24)
        .map(|index| (index * 37) % 4096)
        .collect::<Vec<_>>();
    let extended12 = j2k_jpeg::encode_jpeg_extended12(
        j2k_jpeg::JpegSamples12::Gray {
            data: &gray12,
            width: 40,
            height: 24,
        },
        j2k_jpeg::JpegEncodeOptions {
            quality: 90,
            subsampling: Gray,
            restart_interval: None,
            backend: j2k_jpeg::JpegBackend::Cpu,
        },
    )
    .expect("encode 12-bit seed")
    .data;
    let lossless_rgb = j2k_test_support::gpu_bench_rgb8(24, 16);
    let lossless = j2k_jpeg::encode_jpeg_lossless(
        j2k_jpeg::JpegLosslessSamples::Rgb8 {
            data: &lossless_rgb,
            width: 24,
            height: 16,
        },
        j2k_jpeg::JpegLosslessEncodeOptions::new(8),
    )
    .expect("encode lossless seed")
    .data;
    let dct = |name, bytes, fmt| Seed {
        name,
        bytes,
        fmt,
        regions_stop_early: Some(true),
        scaled: true,
    };
    vec![
        dct("420", baseline(Ybr420, (64, 48), None), PixelFormat::Rgb8),
        dct(
            "420-restart2",
            baseline(Ybr420, (64, 48), Some(2)),
            PixelFormat::Rgb8,
        ),
        dct(
            "444-restart3",
            baseline(Ybr444, (48, 40), Some(3)),
            PixelFormat::Rgb8,
        ),
        Seed {
            regions_stop_early: None,
            ..dct("gray", baseline(Gray, (40, 24), None), PixelFormat::Gray8)
        },
        Seed {
            name: "gray12",
            bytes: extended12,
            fmt: PixelFormat::Gray16,
            regions_stop_early: Some(false),
            scaled: true,
        },
        Seed {
            name: "lossless",
            bytes: lossless,
            fmt: PixelFormat::Rgb8,
            regions_stop_early: Some(false),
            scaled: false,
        },
    ]
}

fn decode(
    bytes: &[u8],
    strict: bool,
    request: DecodeRequest,
) -> Result<(Vec<u8>, DecodeOutcome), JpegError> {
    let options = DecodeOptions::default().with_strict(strict);
    Decoder::from_view(JpegView::parse_with_options(bytes, options)?)?.decode_request(request)
}

/// The requests of a seed, each with whether it reads the end of the scan
/// when that is known.
fn requests(seed: &Seed) -> Vec<(DecodeRequest, Option<bool>)> {
    let (width, height) = Decoder::new(&seed.bytes).expect("seed").info().dimensions;
    let top = Rect {
        x: 0,
        y: 0,
        w: width / 2,
        h: 8,
    };
    let bottom = Rect {
        x: width / 4,
        y: height - 4,
        w: width / 2,
        h: 4,
    };
    let mut requests = vec![
        (DecodeRequest::full(seed.fmt), Some(true)),
        (
            DecodeRequest::region(seed.fmt, top),
            seed.regions_stop_early.map(|early| !early),
        ),
        (DecodeRequest::region(seed.fmt, bottom), Some(true)),
    ];
    if seed.scaled {
        requests.push((DecodeRequest::scaled(seed.fmt, Downscale::Half), Some(true)));
    }
    requests
}

/// Every tail after the last MCU decodes, needs a recovery, or fails as the
/// rule says, under both policies, on every route a request takes: strict
/// decoding accepts only EOI after fill bytes (or the end of the input),
/// lenient decoding also accepts extraneous bytes and restart markers, APP
/// and COM segments or DNL in place of EOI, and other markers are errors. A lenient decode that
/// recovers returns the clean image's pixels.
#[test]
fn what_follows_the_last_mcu_is_judged_alike_on_every_request() {
    for seed in seeds() {
        let requests = requests(&seed);
        let clean = requests
            .iter()
            .map(|&(request, _)| {
                decode(&seed.bytes, true, request)
                    .unwrap_or_else(|error| panic!("{} clean {request:?}: {error}", seed.name))
                    .0
            })
            .collect::<Vec<_>>();
        // A request reads the end of the scan exactly when a strict decode
        // rejects three extraneous bytes before EOI.
        let junk = with_jpeg_scan_tail(&seed.bytes, &[0x12, 0x34, 0x56, 0xff, 0xd9]);
        let reads_end = requests
            .iter()
            .map(|&(request, known)| {
                let reads = decode(&junk, true, request).is_err();
                if let Some(known) = known {
                    assert_eq!(reads, known, "{} {request:?} reads the end", seed.name);
                }
                reads
            })
            .collect::<Vec<_>>();
        for case in jpeg_scan_tail_cases() {
            let bytes = with_jpeg_scan_tail(&seed.bytes, &case.tail);
            for ((&(request, _), &reads_end), expected) in
                requests.iter().zip(&reads_end).zip(&clean)
            {
                for strict in [true, false] {
                    let label = format!("{} {} strict={strict} {request:?}", seed.name, case.name);
                    let result = decode(&bytes, strict, request);
                    if !reads_end {
                        let (pixels, outcome) =
                            result.unwrap_or_else(|error| panic!("{label}: {error}"));
                        assert!(pixels == *expected, "{label}: pixels");
                        assert!(
                            outcome.warnings.is_empty(),
                            "{label}: {:?}",
                            outcome.warnings
                        );
                        continue;
                    }
                    check_outcome(&label, &result, case.outcome, strict, expected);
                }
            }
        }
    }
}

fn check_outcome(
    label: &str,
    result: &Result<(Vec<u8>, DecodeOutcome), JpegError>,
    outcome: ScanTailOutcome,
    strict: bool,
    expected: &[u8],
) {
    let decoded = |warnings: &[Warning], recovered: bool| {
        let (pixels, outcome) = result
            .as_ref()
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        assert!(pixels == expected, "{label}: pixels");
        assert_eq!(outcome.warnings, warnings, "{label}");
        assert_eq!(outcome.recovered, recovered, "{label}");
    };
    match outcome {
        ScanTailOutcome::Accepted => decoded(&[], false),
        ScanTailOutcome::MissingEoi => decoded(&[Warning::MissingEoi], false),
        ScanTailOutcome::Recovery { bytes, marker } => {
            let extraneous = Warning::ExtraneousData { bytes, marker };
            if strict {
                let error = result.as_ref().expect_err(label);
                assert!(
                    matches!(error, JpegError::RecoveryRequired { warning } if *warning == extraneous),
                    "{label}: {error:?}"
                );
            } else if marker.is_none() {
                decoded(&[extraneous, Warning::MissingEoi], true);
            } else {
                decoded(&[extraneous], true);
            }
        }
        ScanTailOutcome::Rejected { marker } => {
            let error = result.as_ref().expect_err(label);
            assert!(
                matches!(error, JpegError::UnexpectedMarker { found, .. } if *found == marker),
                "{label}: {error:?}"
            );
        }
    }
}

/// Both warnings the end of a scan can leave join any number of header
/// warnings: a lenient decode of a file with APP segments the decoder
/// doesn't know, extraneous bytes after its last MCU and no EOI returns
/// them all.
#[test]
fn extraneous_data_and_a_missing_eoi_join_any_number_of_header_warnings() {
    let clean = &seeds()[0];
    let request = DecodeRequest::full(clean.fmt);
    let (expected, _) = decode(&clean.bytes, true, request).expect("clean seed");
    for segments in 0..=9 {
        let mut bytes = clean.bytes[..2].to_vec();
        for _ in 0..segments {
            bytes.extend_from_slice(&[0xff, 0xe1, 0x00, 0x04, b'a', b'b']);
        }
        bytes.extend_from_slice(&clean.bytes[2..clean.bytes.len() - 2]);
        bytes.extend_from_slice(&[0x12, 0x34]);
        let (pixels, outcome) = decode(&bytes, false, request)
            .unwrap_or_else(|error| panic!("{segments} APP segments: {error}"));
        assert!(pixels == expected, "{segments} APP segments: pixels");
        assert!(outcome.recovered);
        assert_eq!(outcome.warnings.len(), segments + 2);
        assert_eq!(
            outcome.warnings[segments..],
            [
                Warning::ExtraneousData {
                    bytes: 2,
                    marker: None
                },
                Warning::MissingEoi
            ]
        );
    }
}

/// An input that ends without a marker decodes as the same input with EOI
/// appended does, wherever it ends: the same pixels with a missing-EOI
/// warning added when the scan's data is all there, and an error when it is
/// not. The GPU backends walk such a scan with EOI appended, so this is also
/// what keeps them and CPU decode accepting the same inputs.
#[test]
fn an_input_that_ends_early_decodes_as_it_does_with_eoi_appended() {
    for seed in seeds() {
        let body = seed.bytes.strip_suffix(&[0xff, 0xd9]).expect("clean seed");
        let scan_start = body
            .windows(2)
            .rposition(|pair| pair == [0xff, 0xda])
            .expect("SOS");
        // Every end in the last restart intervals, and a spread of earlier ones.
        let ends = (scan_start + 16..body.len().saturating_sub(96))
            .step_by(37)
            .chain(body.len().saturating_sub(96).max(scan_start + 16)..=body.len());
        let (mut decoded, mut failed) = (0_usize, 0_usize);
        for end in ends {
            let cut = &body[..end];
            let terminated = [cut, &[0xff, 0xd9]].concat();
            for (request, _) in requests(&seed) {
                for strict in [true, false] {
                    let label = format!("{} end={end} strict={strict} {request:?}", seed.name);
                    match (
                        decode(cut, strict, request),
                        decode(&terminated, strict, request),
                    ) {
                        (Ok((pixels, outcome)), Ok((expected, with_eoi))) => {
                            assert!(pixels == expected, "{label}: pixels");
                            assert_eq!(outcome.recovered, with_eoi.recovered, "{label}");
                            let mut warnings = outcome.warnings;
                            if warnings != with_eoi.warnings {
                                assert_eq!(warnings.pop(), Some(Warning::MissingEoi), "{label}");
                                assert_eq!(warnings, with_eoi.warnings, "{label}");
                            }
                            decoded += 1;
                        }
                        (Err(_), Err(_)) => failed += 1,
                        (cut, terminated) => panic!(
                            "{label}: {:?} without EOI, {:?} with it",
                            cut.map(|(_, outcome)| outcome),
                            terminated.map(|(_, outcome)| outcome)
                        ),
                    }
                }
            }
        }
        assert!(
            decoded > 0 && failed > 0,
            "{}: {decoded} decoded, {failed} failed",
            seed.name
        );
    }
}

/// A split lossless frame follows the single-scan policy after its last
/// scan. The header parser also rejects truncated APP and COM segments.
#[test]
fn what_follows_a_split_lossless_frames_last_scan_is_judged_as_a_single_scans_end_is() {
    let cases = j2k_test_support::lossless_matrix_cases()
        .into_iter()
        .filter(|case| case.scans.is_some() && case.reference_samples().is_some())
        .collect::<Vec<_>>();
    assert!(cases.len() >= 4, "{} split lossless cases", cases.len());
    let (mut recovered, mut rejected) = (0_usize, 0_usize);
    for seed in cases {
        let fmt = if seed.precision > 8 {
            PixelFormat::Rgb16
        } else {
            PixelFormat::Rgb8
        };
        let request = DecodeRequest::full(fmt);
        let (clean, _) = decode(seed.jpeg, true, request)
            .unwrap_or_else(|error| panic!("{} clean: {error}", seed.name));
        for case in jpeg_scan_tail_cases() {
            let bytes = with_jpeg_scan_tail(seed.jpeg, &case.tail);
            for strict in [true, false] {
                let label = format!("{} {} strict={strict}", seed.name, case.name);
                let result = decode(&bytes, strict, request);
                let decoded = |warnings: &[Warning], recovers: bool| {
                    let (pixels, outcome) = result
                        .as_ref()
                        .unwrap_or_else(|error| panic!("{label}: {error}"));
                    assert!(*pixels == clean, "{label}: pixels");
                    // The header walk reports the APP segment it read.
                    let judged = outcome
                        .warnings
                        .iter()
                        .filter(|warning| !matches!(warning, Warning::UnknownAppMarker { .. }))
                        .cloned()
                        .collect::<Vec<_>>();
                    assert_eq!(judged, warnings, "{label}");
                    assert_eq!(outcome.recovered, recovers, "{label}");
                };
                match case.outcome {
                    ScanTailOutcome::Accepted => decoded(&[], false),
                    ScanTailOutcome::MissingEoi => decoded(&[Warning::MissingEoi], false),
                    // The header walk reads the segments after the last
                    // scan, and one the input cuts off is truncated.
                    ScanTailOutcome::Recovery { .. } if case.name == "fe-cut" => {
                        let error = result.as_ref().expect_err(&label);
                        assert!(
                            matches!(error, JpegError::Truncated { .. }),
                            "{label}: {error:?}"
                        );
                    }
                    ScanTailOutcome::Recovery { bytes, marker } => {
                        let extraneous = Warning::ExtraneousData { bytes, marker };
                        if strict {
                            let error = result.as_ref().expect_err(&label);
                            assert!(
                                matches!(error, JpegError::RecoveryRequired { warning } if *warning == extraneous),
                                "{label}: {error:?}"
                            );
                        } else if marker.is_none() {
                            // The header walk's warning comes first.
                            decoded(&[Warning::MissingEoi, extraneous], true);
                        } else {
                            decoded(&[extraneous], true);
                        }
                        recovered += 1;
                    }
                    ScanTailOutcome::Rejected { .. } => {
                        let error = result.as_ref().expect_err(&label);
                        assert!(
                            !matches!(error, JpegError::RecoveryRequired { .. }),
                            "{label}: {error:?}"
                        );
                        rejected += 1;
                    }
                }
            }
        }
    }
    assert!(
        recovered > 0 && rejected > 0,
        "{recovered} recovered, {rejected} rejected"
    );
}

/// Where the entropy-coded data of a JPEG's first scan ends: the offset of
/// the first marker after its SOS segment that isn't a restart marker.
fn first_scan_end(bytes: &[u8]) -> usize {
    let sos = bytes
        .windows(2)
        .position(|pair| pair == [0xff, 0xda])
        .expect("SOS");
    let length = usize::from(u16::from_be_bytes([bytes[sos + 2], bytes[sos + 3]]));
    (sos + 2 + length..bytes.len() - 1)
        .find(|&at| bytes[at] == 0xff && !matches!(bytes[at + 1], 0x00 | 0xd0..=0xd7))
        .expect("the marker after the first scan")
}

/// Between two scans of a lossless frame, `0xFF` fill bytes may precede the
/// next marker. Other bytes there, and a restart marker past the scan's last
/// MCU, are extraneous data as they are after the frame's last scan: strict
/// decoding needs a recovery, and lenient decoding returns the clean image's
/// pixels with one warning for each scan they follow.
#[test]
fn extraneous_data_after_an_earlier_scan_of_a_split_lossless_frame_needs_recovery() {
    let cases = j2k_test_support::lossless_matrix_cases()
        .into_iter()
        .filter(|case| case.scans.is_some() && case.reference_samples().is_some())
        .collect::<Vec<_>>();
    assert!(cases.len() >= 4, "{} split lossless cases", cases.len());
    for seed in cases {
        let fmt = if seed.precision > 8 {
            PixelFormat::Rgb16
        } else {
            PixelFormat::Rgb8
        };
        let request = DecodeRequest::full(fmt);
        let (clean, _) = decode(seed.jpeg, true, request)
            .unwrap_or_else(|error| panic!("{} clean: {error}", seed.name));
        let end = first_scan_end(seed.jpeg);
        let next = seed.jpeg[end + 1];
        let with = |inserted: &[u8], tail: &[u8]| {
            let body = seed.jpeg.strip_suffix(&[0xff, 0xd9]).expect("clean seed");
            [&body[..end], inserted, &body[end..], tail].concat()
        };

        // Fill bytes are no data.
        for strict in [true, false] {
            let (pixels, outcome) = decode(&with(&[0xff, 0xff], &[0xff, 0xd9]), strict, request)
                .unwrap_or_else(|error| panic!("{} fill strict={strict}: {error}", seed.name));
            assert!(pixels == clean, "{} fill: pixels", seed.name);
            assert_eq!(outcome.warnings, [], "{} fill", seed.name);
        }

        let junk = Warning::ExtraneousData {
            bytes: 3,
            marker: Some(next),
        };
        let restart = Warning::ExtraneousData {
            bytes: 0,
            marker: Some(0xd3),
        };
        let last = Warning::ExtraneousData {
            bytes: 1,
            marker: Some(0xd9),
        };
        let eoi: &[u8] = &[0xff, 0xd9];
        let inputs: [(&str, Vec<u8>, Vec<Warning>); 5] = [
            (
                "junk around TEM",
                with(&[0x12, 0xff, 0x01, 0x34, 0x56], eoi),
                vec![junk.clone()],
            ),
            ("junk", with(&[0x12, 0x34, 0x56], eoi), vec![junk.clone()]),
            (
                "fill after junk",
                with(&[0x12, 0x34, 0x56, 0xff], eoi),
                vec![junk.clone()],
            ),
            ("restart marker", with(&[0xff, 0xd3], eoi), vec![restart]),
            (
                "junk after two scans",
                with(&[0x12, 0x34, 0x56], &[0x00, 0xff, 0xd9]),
                vec![junk, last],
            ),
        ];
        for (name, bytes, warnings) in inputs {
            let label = format!("{} {name}", seed.name);
            let error = decode(&bytes, true, request).expect_err(&label);
            assert!(
                matches!(&error, JpegError::RecoveryRequired { warning } if *warning == warnings[0]),
                "{label}: {error:?}"
            );
            let (pixels, outcome) =
                decode(&bytes, false, request).unwrap_or_else(|error| panic!("{label}: {error}"));
            assert!(pixels == clean, "{label}: pixels");
            assert_eq!(outcome.warnings, warnings, "{label}");
            assert!(outcome.recovered, "{label}");
        }
    }
}

#[test]
fn dnl_after_scan_data_needs_recovery_without_changing_pixels() {
    let progressive = j2k_test_support::progressive_8x8_jpeg();
    let sequential = j2k_test_support::scaled_matrix_cases()
        .into_iter()
        .find(|case| case.coding == "multiscan" && case.precision == 8 && case.layout == "444")
        .expect("split sequential fixture");
    let lossless = j2k_test_support::lossless_matrix_cases()
        .into_iter()
        .find(|case| case.scans.is_some() && case.precision == 8 && case.layout == "rgb444")
        .expect("split lossless fixture");
    let request = DecodeRequest::full(PixelFormat::Rgb8);
    for (name, bytes) in [
        ("progressive", progressive.as_slice()),
        ("sequential", sequential.jpeg),
        ("lossless", lossless.jpeg),
    ] {
        let clean = decode(bytes, true, request).expect("clean frame").0;
        let first = first_scan_end(bytes);
        let last = bytes.len() - 2;
        let comment = [0xff, 0xfe, 0, 4, b'h', b'i'];
        let tem = [0xff, 1];
        let dnl = [0xff, 0xdc, 0, 4, 0, 8];
        for (offset, prefix) in [
            (first, &[][..]),
            (first, &comment),
            (first, &tem),
            (last, &[]),
            (last, &comment),
        ] {
            let mut with_dnl = bytes.to_vec();
            with_dnl.splice(offset..offset, prefix.iter().chain(&dnl).copied());
            let warning = Warning::ExtraneousData {
                bytes: 0,
                marker: Some(0xdc),
            };
            assert_eq!(
                decode(&with_dnl, true, request).err(),
                Some(JpegError::RecoveryRequired {
                    warning: warning.clone()
                }),
                "{name} at {offset}"
            );
            let (pixels, outcome) = decode(&with_dnl, false, request).expect("lenient decode");
            assert!(pixels == clean, "{name} at {offset}");
            assert_eq!(outcome.warnings, [warning]);
            assert!(outcome.recovered);
        }
    }
}

#[test]
fn malformed_or_misplaced_dnl_is_rejected_under_both_policies() {
    let bytes = j2k_test_support::progressive_8x8_jpeg();
    let end = first_scan_end(&bytes);
    let dnl = [0xff, 0xdc, 0, 4, 0, 8];
    let dri = [0xff, 0xdd, 0, 4, 0, 0];
    for strict in [true, false] {
        let parse = |input: &[u8]| {
            JpegView::parse_with_options(input, DecodeOptions::default().with_strict(strict)).err()
        };
        for length in [3u8, 5] {
            let mut malformed = bytes.clone();
            let segment = [0xff, 0xdc, 0, length, 0, 8, 0];
            malformed.splice(end..end, segment[..usize::from(length) + 2].iter().copied());
            assert_eq!(
                parse(&malformed),
                Some(JpegError::InvalidSegmentLength {
                    offset: end,
                    marker: 0xdc,
                    length: u16::from(length),
                })
            );
        }
        assert!(matches!(
            parse(&[&bytes[..end], &dnl[..5]].concat()),
            Some(JpegError::Truncated { .. })
        ));
        for previous in [dri, dnl] {
            let mut misplaced = bytes.clone();
            misplaced.splice(end..end, previous.into_iter().chain(dnl));
            assert_eq!(
                parse(&misplaced),
                Some(JpegError::InvalidMarker {
                    offset: end + previous.len(),
                    marker: 0xdc
                })
            );
        }
    }
}

/// `tail` without the bytes before its first marker: bytes straight after
/// a scan's entropy-coded data that a marker walk can't tell from that data.
fn without_leading_junk(tail: &[u8]) -> &[u8] {
    let marker = tail
        .windows(2)
        .position(|pair| pair[0] == 0xff && pair[1] != 0x00);
    &tail[marker.unwrap_or(tail.len())..]
}

/// The restart index judges the end of a restart-coded scan as decoding
/// does under the policy its view was parsed with, strict by default: it is
/// built for every tail that decoding accepts, with the clean stream's
/// segments, and fails with decoding's error for every tail decoding
/// rejects. It reads markers, not entropy-coded data, so bytes straight
/// after the last MCU are its last interval's data to it, and it judges the
/// tail from the first marker after them. DCT coefficient extraction, which
/// decodes the scan under the default policy, accepts and rejects exactly
/// the tails strict decoding does. The index used to accept every tail
/// lenient decoding accepts, whatever the policy, and so did extraction.
#[test]
fn the_restart_index_judges_the_end_of_the_scan_as_decoding_does() {
    use j2k_jpeg::transcode::{extract_dct_blocks, DctExtractOptions};
    let seeds = [
        (
            "gray restart",
            j2k_test_support::restart_coded_grayscale_jpeg(24, 8),
            PixelFormat::Gray8,
        ),
        (
            "4:2:0 restart",
            baseline(j2k_jpeg::JpegSubsampling::Ybr420, (48, 32), Some(2)),
            PixelFormat::Rgb8,
        ),
    ];
    let (mut refused_by_strict, mut accepted_by_lenient) = (0, 0);
    for (name, clean, fmt) in seeds {
        let index = JpegView::parse(&clean)
            .and_then(|view| view.restart_index())
            .unwrap_or_else(|error| panic!("{name}: {error}"))
            .expect("restart-coded seed has an index");
        assert!(index.segments.len() > 1, "{name}");
        let coefficients = extract_dct_blocks(&clean, DctExtractOptions::quantized_only())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let check = |label: &str, decoded: &Result<(), JpegError>, indexed| match (decoded, indexed)
        {
            (Ok(()), Ok(Some(indexed))) => assert_eq!(indexed, index, "{label}"),
            (Err(decoded), Err(indexed)) => assert!(
                same_error(decoded, &indexed),
                "{label}: {decoded:?} {indexed:?}"
            ),
            (decoded, indexed) => panic!("{label}: decode {decoded:?}, index {indexed:?}"),
        };
        for case in jpeg_scan_tail_cases() {
            let bytes = with_jpeg_scan_tail(&clean, &case.tail);
            let marker_tail = with_jpeg_scan_tail(&clean, without_leading_junk(&case.tail));
            for strict in [true, false] {
                let label = format!("{name} {} strict={strict}", case.name);
                let decode_tail =
                    |bytes: &[u8]| decode(bytes, strict, DecodeRequest::full(fmt)).map(|_| ());
                let decoded = decode_tail(&bytes);
                let options = DecodeOptions::default().with_strict(strict);
                let indexed = JpegView::parse_with_options(&bytes, options)
                    .and_then(|view| view.restart_index());
                check(&label, &decode_tail(&marker_tail), indexed);
                if !strict {
                    accepted_by_lenient += usize::from(decoded.is_ok());
                    continue;
                }
                refused_by_strict +=
                    usize::from(matches!(decoded, Err(JpegError::RecoveryRequired { .. })));
                // The default policy is strict.
                let by_default = JpegView::parse(&bytes).and_then(|view| view.restart_index());
                check(
                    &format!("{label} default"),
                    &decode_tail(&marker_tail),
                    by_default,
                );
                let extracted = extract_dct_blocks(&bytes, DctExtractOptions::quantized_only());
                match (&decoded, extracted) {
                    (Ok(()), Ok(extracted)) => {
                        assert_eq!(extracted.components, coefficients.components, "{label}");
                    }
                    (Err(decoded), Err(error)) => {
                        assert!(same_error(decoded, &error), "{label} extract: {error:?}");
                    }
                    (decoded, extracted) => panic!(
                        "{label} extract: decode {decoded:?}, extract {:?}",
                        extracted.map(|_| ())
                    ),
                }
            }
        }
    }
    assert!(refused_by_strict > 0 && accepted_by_lenient > refused_by_strict);
}

/// Decoding's error and another route's are the same error. Some decode
/// routes report an unexpected marker's offset within the scan data rather
/// than the input, so only its marker is compared.
fn same_error(decoded: &JpegError, other: &JpegError) -> bool {
    match (decoded, other) {
        (
            JpegError::UnexpectedMarker { found, .. },
            JpegError::UnexpectedMarker { found: other, .. },
        ) => found == other,
        (decoded, other) => decoded == other,
    }
}

/// A restart-coded scan short of restart markers fails the restart index
/// with the error decoding reports for it, under both policies: where a
/// marker ends the data, decoding meets it at the next restart boundary in
/// place of the restart marker it expects; where the input ends, the MCUs
/// run out. The index used to report a missing EOI, or an unexpected
/// marker, whatever decoding said. Check the index's absolute marker
/// offset separately from the decoder's scan-relative offset.
#[test]
fn a_scan_short_of_restart_markers_fails_the_index_as_decoding_does() {
    use j2k_jpeg::transcode::{extract_dct_blocks, DctExtractOptions};
    let seeds = [
        (
            "gray restart",
            j2k_test_support::restart_coded_grayscale_jpeg(24, 8),
            PixelFormat::Gray8,
        ),
        (
            "4:2:0 restart",
            baseline(j2k_jpeg::JpegSubsampling::Ybr420, (48, 32), Some(2)),
            PixelFormat::Rgb8,
        ),
    ];
    let same = |decoded: &JpegError, indexed: &JpegError| match (decoded, indexed) {
        (
            JpegError::RestartMismatch {
                expected, found, ..
            },
            JpegError::RestartMismatch {
                expected: indexed_expected,
                found: indexed_found,
                ..
            },
        ) => expected == indexed_expected && found == indexed_found,
        (decoded, indexed) => decoded == indexed,
    };
    for (name, clean, fmt) in seeds {
        let sos = clean
            .windows(2)
            .rposition(|pair| pair == [0xff, 0xda])
            .expect("SOS");
        let last_restart = clean
            .windows(2)
            .rposition(|pair| pair[0] == 0xff && (0xd0..=0xd7).contains(&pair[1]))
            .filter(|&at| at > sos)
            .expect("a restart marker");
        let short = &clean[..last_restart];
        for (tail_name, tail) in [
            ("EOI", &[0xff, 0xd9][..]),
            ("fill EOI", &[0xff, 0xff, 0xd9]),
            ("COM", &[0xff, 0xfe, 0x00, 0x04, b'h', b'i', 0xff, 0xd9]),
            ("APP1", &[0xff, 0xe1, 0x00, 0x04, b'h', b'i', 0xff, 0xd9]),
            ("DNL", &[0xff, 0xdc, 0x00, 0x04, 0x00, 0x08, 0xff, 0xd9]),
            ("DHT", &[0xff, 0xc4, 0x00, 0x04, 0x00, 0x00, 0xff, 0xd9]),
            ("end", &[]),
        ] {
            let bytes = [short, tail].concat();
            for strict in [true, false] {
                let label = format!("{name} {tail_name} strict={strict}");
                let decoded = decode(&bytes, strict, DecodeRequest::full(fmt))
                    .map(|_| ())
                    .expect_err(&label);
                assert!(
                    matches!(
                        decoded,
                        JpegError::RestartMismatch { .. } | JpegError::UnexpectedEoi { .. }
                    ),
                    "{label}: {decoded:?}"
                );
                let options = DecodeOptions::default().with_strict(strict);
                let indexed = JpegView::parse_with_options(&bytes, options)
                    .and_then(|view| view.restart_index())
                    .expect_err(&label);
                assert!(same(&decoded, &indexed), "{label}: {decoded:?} {indexed:?}");
                if let JpegError::RestartMismatch { offset, .. } = indexed {
                    let code = tail
                        .iter()
                        .position(|&byte| byte != 0xff)
                        .expect("marker code");
                    assert_eq!(offset, last_restart + code - 1, "{label}");
                }
            }
            let extracted = extract_dct_blocks(&bytes, DctExtractOptions::quantized_only())
                .map(|_| ())
                .expect_err(tail_name);
            let decoded = decode(&bytes, true, DecodeRequest::full(fmt))
                .map(|_| ())
                .expect_err(tail_name);
            assert!(
                same(&decoded, &extracted),
                "{name} {tail_name} extract: {decoded:?} {extracted:?}"
            );
        }
    }
}

/// The scan endings the review named, under each policy: a COM segment
/// before EOI is accepted by both; a stray restart marker after the last
/// MCU, and DNL there, only by lenient decoding.
#[test]
fn restart_coded_extraction_refuses_what_strict_decoding_refuses() {
    use j2k_jpeg::transcode::{extract_dct_blocks, DctExtractOptions};
    let clean = j2k_test_support::restart_coded_grayscale_jpeg(24, 8);
    let com = [0xff, 0xfe, 0x00, 0x04, b'h', b'i'];
    let dnl = [0xff, 0xdc, 0x00, 0x04, 0x00, 0x08];
    let tail = |segment: &[u8]| with_jpeg_scan_tail(&clean, &[segment, &[0xff, 0xd9]].concat());
    for (name, bytes, recovery) in [
        ("COM", tail(&com), None),
        ("stray RST0", tail(&[0xff, 0xd0]), Some(0xd0)),
        ("DNL", tail(&dnl), Some(0xdc)),
    ] {
        let refusal = recovery.map(|marker| JpegError::RecoveryRequired {
            warning: Warning::ExtraneousData {
                bytes: 0,
                marker: Some(marker),
            },
        });
        let extracted = extract_dct_blocks(&bytes, DctExtractOptions::quantized_only());
        assert_eq!(extracted.err(), refusal, "{name} extract");
        let strict = JpegView::parse(&bytes).and_then(|view| view.restart_index());
        assert_eq!(strict.err(), refusal, "{name} strict index");
        let lenient = DecodeOptions::default().with_strict(false);
        let index = JpegView::parse_with_options(&bytes, lenient)
            .and_then(|view| view.restart_index())
            .unwrap_or_else(|error| panic!("{name} lenient index: {error}"));
        assert!(index.is_some(), "{name} lenient index");
    }
}

#[test]
fn tile_preparation_requires_a_scan_even_without_restart_validation() {
    use j2k_jpeg::{find_scan_ranges, prepare_tiff_jpeg_tile, JpegTilePrepareOptions, MarkerKind};

    let mut tile = baseline(j2k_jpeg::JpegSubsampling::Gray, (24, 16), None);
    let scan = find_scan_ranges(&tile).expect("clean ranges");
    tile.truncate(scan.sos_marker_offset);
    tile.extend_from_slice(&[0xff, 0xd9]);
    assert_eq!(
        prepare_tiff_jpeg_tile(&tile, None, JpegTilePrepareOptions::default()).unwrap_err(),
        JpegError::MissingMarker {
            marker: MarkerKind::Sos
        }
    );
}

/// TIFF tile preparation and `find_scan_ranges` end a scan's data where
/// decoding does: at the first `0xFF` fill byte before the marker after it
/// (T.81 B.1.1.2), and an input that ends inside fill bytes has no EOI.
/// They used to end it at the last fill byte, so `FF FF D9` failed restart
/// validation, and fill bytes at the end of the input failed preparation
/// under every option.
#[test]
fn tile_preparation_ends_the_scan_data_where_decoding_does() {
    use j2k_jpeg::{
        find_scan_ranges, iter_segments, prepare_tiff_jpeg_tile, JpegTilePrepareOptions,
    };
    let seeds = [
        (
            "gray",
            baseline(j2k_jpeg::JpegSubsampling::Gray, (24, 16), None),
            PixelFormat::Gray8,
        ),
        (
            "gray restart",
            j2k_test_support::restart_coded_grayscale_jpeg(24, 8),
            PixelFormat::Gray8,
        ),
        (
            "4:2:0 restart",
            baseline(j2k_jpeg::JpegSubsampling::Ybr420, (48, 32), Some(2)),
            PixelFormat::Rgb8,
        ),
    ];
    for (name, clean, fmt) in seeds {
        let data_end = clean.len() - 2;
        let ranges = find_scan_ranges(&clean).expect("clean ranges");
        assert_eq!(ranges.entropy_range.end, data_end, "{name}");
        for case in jpeg_scan_tail_cases() {
            let label = format!("{name} {}", case.name);
            let bytes = with_jpeg_scan_tail(&clean, &case.tail);
            if decode(&bytes, false, DecodeRequest::full(fmt)).is_err() {
                continue;
            }
            // Every tile lenient decoding accepts is prepared, and every
            // tile strict decoding accepts passes restart validation too.
            let strict = decode(&bytes, true, DecodeRequest::full(fmt)).is_ok();
            for validate_restart_markers in [false, true] {
                let options = JpegTilePrepareOptions {
                    validate_restart_markers,
                    ..JpegTilePrepareOptions::default()
                };
                let prepared = prepare_tiff_jpeg_tile(&bytes, None, options);
                if strict || !validate_restart_markers {
                    let tile = prepared.unwrap_or_else(|error| {
                        panic!(
                            "{label} validate_restart_markers={validate_restart_markers}: {error}"
                        )
                    });
                    assert_eq!(tile.as_bytes(), bytes, "{label}");
                }
            }
            // The segment iterator ends a scan's data the same way; after a
            // segment that follows the scan it still needs a marker.
            let has_segment = case
                .tail
                .windows(2)
                .any(|pair| pair[0] == 0xff && matches!(pair[1], 0xdc | 0xe0..=0xef | 0xfe));
            if !has_segment {
                assert!(
                    iter_segments(&bytes).all(|segment| segment.is_ok()),
                    "{label}: segments"
                );
            }
            let ranges =
                find_scan_ranges(&bytes).unwrap_or_else(|error| panic!("{label}: {error}"));
            // Fill bytes, a marker, or the end of the input straight after
            // the data end it there. Restart markers belong to the scan's
            // data as the ranges report it; only its geometry tells one past
            // the last MCU apart.
            let first_code = case.tail.iter().find(|&&byte| byte != 0xff);
            if case.tail.first().is_none_or(|&byte| byte == 0xff)
                && !matches!(first_code, Some(0xd0..=0xd7))
            {
                assert_eq!(ranges.entropy_range.end, data_end, "{label}");
            }
            let eoi = bytes.len() - 2;
            let ends_in_eoi = bytes[eoi..] == [0xff, 0xd9] && ranges.entropy_range.end == data_end;
            if ends_in_eoi && case.tail.iter().skip_while(|&&byte| byte == 0xff).count() == 1 {
                assert_eq!(ranges.eoi_marker_offset, Some(eoi), "{label}");
            }
        }
    }
}

fn restart_seeds() -> [(&'static str, Vec<u8>, PixelFormat); 2] {
    [
        (
            "gray",
            j2k_test_support::restart_coded_grayscale_jpeg(24, 8),
            PixelFormat::Gray8,
        ),
        (
            "4:2:0",
            baseline(j2k_jpeg::JpegSubsampling::Ybr420, (48, 32), Some(2)),
            PixelFormat::Rgb8,
        ),
    ]
}

#[test]
fn restart_index_matches_decode_at_the_end_of_the_scan() {
    for (name, clean, fmt) in restart_seeds() {
        let index = JpegView::parse(&clean)
            .and_then(|view| view.restart_index())
            .expect("clean scan")
            .expect("restart index");
        assert!(index.segments.len() > 1);
        for case in jpeg_scan_tail_cases() {
            let bytes = with_jpeg_scan_tail(&clean, &case.tail);
            // The index only reads markers. Bytes before the first marker
            // still belong to the last interval from its point of view.
            let marker_tail = with_jpeg_scan_tail(&clean, without_leading_junk(&case.tail));
            for strict in [true, false] {
                let label = format!("{name} {} strict={strict}", case.name);
                let decoded = decode(&marker_tail, strict, DecodeRequest::full(fmt));
                let options = DecodeOptions::default().with_strict(strict);
                let indexed = JpegView::parse_with_options(&bytes, options)
                    .and_then(|view| view.restart_index());
                if strict {
                    assert_eq!(
                        JpegView::parse(&bytes).and_then(|view| view.restart_index()),
                        indexed,
                        "{label}"
                    );
                }
                match (decoded, indexed) {
                    (Ok(_), Ok(Some(got))) => assert_eq!(got, index, "{label}"),
                    (Err(decoded), Err(got)) => {
                        assert!(same_error(&decoded, &got), "{label}: {decoded:?} {got:?}");
                    }
                    (decoded, indexed) => panic!(
                        "{label}: decode {:?}, index {indexed:?}",
                        decoded.map(|_| ())
                    ),
                }
            }
        }
    }
}

#[test]
fn restart_coded_extraction_matches_strict_decode_at_the_end_of_the_scan() {
    use j2k_jpeg::transcode::{extract_dct_blocks, DctExtractOptions};

    for (name, clean, fmt) in restart_seeds() {
        let extract = |bytes: &[u8]| extract_dct_blocks(bytes, DctExtractOptions::quantized_only());
        let expected = extract(&clean).expect("clean coefficients");
        for case in jpeg_scan_tail_cases() {
            let bytes = with_jpeg_scan_tail(&clean, &case.tail);
            let label = format!("{name} {}", case.name);
            // Extraction reads the entropy data too, so it can detect stray
            // bytes before the final marker that the index alone cannot see.
            let decoded = decode(&bytes, true, DecodeRequest::full(fmt));
            match (decoded, extract(&bytes)) {
                (Ok(_), Ok(image)) => {
                    assert_eq!(image.components, expected.components, "{label}");
                    assert_eq!(image.restart_index, expected.restart_index, "{label}");
                }
                (Err(decoded), Err(error)) => {
                    assert!(
                        same_error(&decoded, &error),
                        "{label}: {decoded:?} {error:?}"
                    );
                }
                (decoded, extracted) => panic!(
                    "{label}: decode {:?}, extract {:?}",
                    decoded.map(|_| ()),
                    extracted.map(|_| ())
                ),
            }
        }
    }
}

#[test]
fn restart_index_reports_missing_restarts_at_the_marker_offset() {
    for (name, clean, fmt) in restart_seeds() {
        let sos = clean
            .windows(2)
            .rposition(|pair| pair == [0xff, 0xda])
            .expect("SOS");
        let last_restart = clean
            .windows(2)
            .rposition(|pair| pair[0] == 0xff && (0xd0..=0xd7).contains(&pair[1]))
            .filter(|&at| at > sos)
            .expect("a restart marker");
        let short = &clean[..last_restart];
        for (tail_name, tail) in [
            ("EOI", &[0xff, 0xd9][..]),
            ("fill EOI", &[0xff, 0xff, 0xd9]),
            ("COM", &[0xff, 0xfe, 0x00, 0x04, b'h', b'i', 0xff, 0xd9]),
            ("APP1", &[0xff, 0xe1, 0x00, 0x04, b'h', b'i', 0xff, 0xd9]),
            ("DNL", &[0xff, 0xdc, 0x00, 0x04, 0x00, 0x08, 0xff, 0xd9]),
            ("DHT", &[0xff, 0xc4, 0x00, 0x04, 0x00, 0x00, 0xff, 0xd9]),
            ("end", &[]),
        ] {
            let bytes = [short, tail].concat();
            for strict in [true, false] {
                let label = format!("{name} {tail_name} strict={strict}");
                let decoded = decode(&bytes, strict, DecodeRequest::full(fmt))
                    .map(|_| ())
                    .expect_err(&label);
                assert!(
                    matches!(
                        decoded,
                        JpegError::RestartMismatch { .. } | JpegError::UnexpectedEoi { .. }
                    ),
                    "{label}: {decoded:?}"
                );
                let options = DecodeOptions::default().with_strict(strict);
                let indexed = JpegView::parse_with_options(&bytes, options)
                    .and_then(|view| view.restart_index())
                    .expect_err(&label);

                match decoded {
                    JpegError::RestartMismatch {
                        expected, found, ..
                    } => {
                        let marker = tail.iter().position(|b| *b != 0xff).expect("marker code");
                        assert_eq!(
                            indexed,
                            JpegError::RestartMismatch {
                                offset: short.len() + marker - 1,
                                expected,
                                found
                            },
                            "{label}"
                        );
                    }
                    _ => assert_eq!(decoded, indexed, "{label}"),
                }
            }
        }
    }
}
