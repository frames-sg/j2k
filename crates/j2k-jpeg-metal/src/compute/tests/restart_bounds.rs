// SPDX-License-Identifier: MIT OR Apache-2.0

//! Each restart interval reads only its own entropy bytes.
//!
//! The CPU reader stops at a restart marker: Huffman lookahead past it is
//! padded with one bits and extra bits past it are a decode error. These
//! streams give the all-ones bit string a code in both Huffman tables, so a
//! restart interval with no bytes decodes on the CPU to a block of zero
//! coefficients. A kernel that reads on into the next interval decodes that
//! interval's coefficients instead and reports success.

use super::*;

#[derive(Clone, Copy, Debug)]
enum Family {
    Fast444,
    Fast422,
    Fast420,
}

impl Family {
    const ALL: [Self; 3] = [Self::Fast444, Self::Fast422, Self::Fast420];

    /// Luma sampling factors as the SOF byte; chroma is always 1x1.
    const fn luma_sampling(self) -> u8 {
        match self {
            Self::Fast444 => 0x11,
            Self::Fast422 => 0x21,
            Self::Fast420 => 0x22,
        }
    }

    const fn mcu_size(self) -> (u16, u16) {
        match self {
            Self::Fast444 => (8, 8),
            Self::Fast422 => (16, 8),
            Self::Fast420 => (16, 16),
        }
    }

    const fn blocks_per_mcu(self) -> usize {
        match self {
            Self::Fast444 => 3,
            Self::Fast422 => 4,
            Self::Fast420 => 6,
        }
    }
}

/// One row of MCUs with a restart marker after each. `true` codes a luma DC
/// difference of +127 in that MCU's interval (white); `false` leaves the
/// interval without any bytes (mid-gray on the CPU).
fn restart_jpeg(family: Family, intervals: &[bool]) -> Vec<u8> {
    let (mcu_width, mcu_height) = family.mcu_size();
    let width = mcu_width * u16::try_from(intervals.len()).expect("MCU count fits u16");
    let mut jpeg = Vec::from([0xFF_u8, 0xD8]);
    // DQT: table 0, every entry 8.
    jpeg.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
    jpeg.extend_from_slice(&[8; 64]);
    // SOF0: 8-bit, three components on quantization table 0.
    jpeg.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x11, 0x08]);
    jpeg.extend_from_slice(&mcu_height.to_be_bytes());
    jpeg.extend_from_slice(&width.to_be_bytes());
    jpeg.extend_from_slice(&[
        0x03,
        0x01,
        family.luma_sampling(),
        0x00,
        0x02,
        0x11,
        0x00,
        0x03,
        0x11,
        0x00,
    ]);
    // One code of one bit and two of two bits.
    let mut code_counts = [0_u8; 16];
    code_counts[0] = 1;
    code_counts[1] = 2;
    // DHT DC 0: `0` is category 7, `10` category 1, `11` category 0.
    jpeg.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x16, 0x00]);
    jpeg.extend_from_slice(&code_counts);
    jpeg.extend_from_slice(&[0x07, 0x01, 0x00]);
    // DHT AC 0: `0` is run 0 size 1, `10` a run of sixteen zeros, `11` end of block.
    jpeg.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x16, 0x10]);
    jpeg.extend_from_slice(&code_counts);
    jpeg.extend_from_slice(&[0x01, 0xF0, 0x00]);
    // DRI: a restart marker after every MCU.
    jpeg.extend_from_slice(&[0xFF, 0xDD, 0x00, 0x04, 0x00, 0x01]);
    // SOS: three components on DC table 0 and AC table 0.
    jpeg.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x00, 0x3F, 0x00,
    ]);
    // A coded interval is `0` and seven one bits (DC +127), then end of block
    // (`11`) and, for every other block, a zero DC difference and end of block
    // (`1111`): one zero bit followed by ones, padded with ones to a byte.
    let coded_bits = 10 + 4 * (family.blocks_per_mcu() - 1);
    for (index, &coded) in intervals.iter().enumerate() {
        if coded {
            jpeg.push(0x7F);
            for _ in 1..coded_bits.div_ceil(8) {
                jpeg.extend_from_slice(&[0xFF, 0x00]);
            }
        }
        if index + 1 < intervals.len() {
            jpeg.extend_from_slice(&[0xFF, 0xD0 | u8::try_from(index % 8).expect("RST index")]);
        }
    }
    jpeg.extend_from_slice(&[0xFF, 0xD9]);
    jpeg
}

fn cpu_decode(jpeg: &[u8], request: DecodeRequest) -> Vec<u8> {
    let (bytes, _) = CpuDecoder::new(jpeg)
        .expect("CPU decoder")
        .decode_request(request)
        .expect("CPU decode");
    bytes
}

fn surface_bytes(surface: Result<Option<Surface>, Error>, what: &str) -> Vec<u8> {
    surface
        .unwrap_or_else(|error| panic!("{what}: Metal decode failed: {error}"))
        .unwrap_or_else(|| panic!("{what}: fast packet was declined"))
        .as_bytes()
        .expect("surface bytes")
        .into_owned()
}

/// Full-image decode through the family's single-image kernel.
fn metal_full(runtime: &MetalRuntime, family: Family, jpeg: &[u8]) -> Vec<u8> {
    let decoder = CpuDecoder::new(jpeg).expect("CPU decoder");
    let fmt = PixelFormat::Rgb8;
    let surface = match family {
        Family::Fast444 => {
            let packet = j2k_jpeg::adapter::build_fast444_packet(jpeg).expect("fast444 packet");
            try_decode_fast444_to_surface(runtime, &decoder, Some(&packet), fmt)
        }
        Family::Fast422 => {
            let packet = j2k_jpeg::adapter::build_fast422_packet(jpeg).expect("fast422 packet");
            try_decode_fast422_to_surface(runtime, Some(&packet), fmt)
        }
        Family::Fast420 => {
            let packet = j2k_jpeg::adapter::build_fast420_packet(jpeg).expect("fast420 packet");
            single_decode::try_decode_fast420_to_surface(runtime, &decoder, Some(&packet), fmt)
        }
    };
    surface_bytes(surface, "full decode")
}

/// Region decode through the family's single-image region kernel.
fn metal_region(
    runtime: &MetalRuntime,
    family: Family,
    jpeg: &[u8],
    roi: j2k_jpeg::Rect,
) -> Vec<u8> {
    let decoder = CpuDecoder::new(jpeg).expect("CPU decoder");
    let fmt = PixelFormat::Rgb8;
    let surface = match family {
        Family::Fast444 => {
            let packet = j2k_jpeg::adapter::build_fast444_packet(jpeg).expect("fast444 packet");
            try_decode_fast444_region_to_surface(runtime, &decoder, Some(&packet), fmt, roi)
        }
        Family::Fast422 => {
            let packet = j2k_jpeg::adapter::build_fast422_packet(jpeg).expect("fast422 packet");
            try_decode_fast422_region_to_surface(runtime, Some(&packet), fmt, roi)
        }
        Family::Fast420 => {
            let packet = j2k_jpeg::adapter::build_fast420_packet(jpeg).expect("fast420 packet");
            try_decode_fast420_region_to_surface(runtime, &decoder, Some(&packet), fmt, roi)
        }
    };
    surface_bytes(surface, "region decode")
}

/// The decoded value of every pixel of MCU `index`, when they all agree.
fn mcu_value(rgb: &[u8], family: Family, mcu_count: usize, index: usize) -> Option<u8> {
    let (mcu_width, mcu_height) = family.mcu_size();
    let (mcu_width, mcu_height) = (usize::from(mcu_width), usize::from(mcu_height));
    let stride = mcu_width * mcu_count * 3;
    let first = rgb[index * mcu_width * 3];
    (0..mcu_height)
        .all(|y| {
            rgb[y * stride + index * mcu_width * 3..][..mcu_width * 3]
                .iter()
                .all(|&sample| sample == first)
        })
        .then_some(first)
}

#[test]
fn cpu_pads_an_empty_restart_interval_with_one_bits() {
    for family in Family::ALL {
        let jpeg = restart_jpeg(family, &[false, true, false]);
        let rgb = cpu_decode(&jpeg, DecodeRequest::full(PixelFormat::Rgb8));
        assert_eq!(mcu_value(&rgb, family, 3, 0), Some(128), "{family:?}");
        assert_eq!(mcu_value(&rgb, family, 3, 1), Some(255), "{family:?}");
        assert_eq!(mcu_value(&rgb, family, 3, 2), Some(128), "{family:?}");
    }
}

#[test]
fn full_decode_of_short_restart_intervals_matches_cpu() {
    if !should_run_metal_runtime() {
        return;
    }
    let runtime = MetalRuntime::new().expect("runtime");
    for family in Family::ALL {
        for intervals in [
            &[false, true][..],
            &[true, false],
            &[false, true, false, true],
            &[false, false, true, true, false],
            &[true, true, true],
        ] {
            let jpeg = restart_jpeg(family, intervals);
            let expected = cpu_decode(&jpeg, DecodeRequest::full(PixelFormat::Rgb8));
            assert!(
                metal_full(&runtime, family, &jpeg) == expected,
                "{family:?} {intervals:?}: Metal differs from the CPU decoder"
            );
        }
    }
}

#[test]
fn region_decode_does_not_read_the_interval_after_its_selection() {
    if !should_run_metal_runtime() {
        return;
    }
    let runtime = MetalRuntime::new().expect("runtime");
    for family in Family::ALL {
        // MCU 1 is empty and followed by a coded interval that the region
        // leaves out, so only the bound on the last selected interval keeps
        // its bytes out of MCU 1.
        let intervals = [true, false, true, false];
        let jpeg = restart_jpeg(family, &intervals);
        let (mcu_width, mcu_height) = family.mcu_size();
        for first_mcu in 0..intervals.len() {
            let roi = j2k_jpeg::Rect {
                x: u32::from(mcu_width) * u32::try_from(first_mcu).expect("MCU index"),
                y: 0,
                w: u32::from(mcu_width),
                h: u32::from(mcu_height),
            };
            let expected = cpu_decode(
                &jpeg,
                DecodeRequest::region_scaled(PixelFormat::Rgb8, roi, j2k_core::Downscale::None),
            );
            assert!(
                metal_region(&runtime, family, &jpeg, roi) == expected,
                "{family:?} MCU {first_mcu}: Metal differs from the CPU decoder"
            );
        }
    }
}

#[test]
fn restart_batch_segments_stop_at_the_next_checkpoint() {
    if !should_run_metal_runtime() {
        return;
    }
    let runtime = MetalRuntime::new().expect("runtime");
    // The 4:2:0 full RGB batch kernel is the batch kernel that accepts
    // restart-coded tiles; its segments are the tiles' restart intervals.
    let jpegs = [
        restart_jpeg(Family::Fast420, &[false, true, false, true]),
        restart_jpeg(Family::Fast420, &[true, false, false, true]),
        restart_jpeg(Family::Fast420, &[false, false, true, true]),
    ]
    .map(Arc::<[u8]>::from);
    let requests = jpegs
        .iter()
        .map(|jpeg| {
            batch::QueuedRequest::new(
                Arc::clone(jpeg),
                PixelFormat::Rgb8,
                BackendRequest::Metal,
                batch::BatchOp::Full,
                None,
                None,
                Some(Arc::new(
                    j2k_jpeg::adapter::build_fast420_packet(jpeg).expect("fast420 packet"),
                )),
            )
        })
        .collect::<Vec<_>>();
    let packets = batched_fast_packets(&requests)
        .expect("packet lookup")
        .expect("fast packets");

    let surfaces = try_decode_fast_subsampled_full_rgb_batch_to_surfaces::<JpegFast420PacketV1>(
        &runtime, &requests, &packets, None,
    )
    .expect("batch decode")
    .expect("restart-coded 4:2:0 tiles share the batch kernel");

    assert_eq!(surfaces.len(), jpegs.len());
    for (index, (surface, jpeg)) in surfaces.into_iter().zip(&jpegs).enumerate() {
        let expected = cpu_decode(jpeg, DecodeRequest::full(PixelFormat::Rgb8));
        assert!(
            surface
                .expect("tile surface")
                .as_bytes()
                .expect("tile bytes")
                .as_ref()
                == expected.as_slice(),
            "tile {index}: Metal differs from the CPU decoder"
        );
    }
}
