// SPDX-License-Identifier: MIT OR Apache-2.0

//! Reversible components whose headers bound their transforms within `i32`
//! lift in `i32` lanes (see `idwt::integer`) on the whole-window and the
//! streamed routes. Their `f32` transforms are exact as well, so every
//! route decodes the samples it decodes with the lanes off: whole images,
//! regions, component planes, 8-bit output and rows handed to a sink, as
//! `f32` and as integers, at reduced resolutions, in tiles at odd origins
//! and with levels of one sample, serially and on the pool. Tiles with the
//! inverse RCT keep the `f32` transforms.
//! `reversible_data_check` and `reversible_streamed_check` compare streams
//! past the `f32` range with the integer path.

use alloc::vec::Vec;

use crate::j2c::with_integer_lanes;
use crate::{
    encode, encode_htj2k, ComponentPlane, ComponentRowSink, CpuDecodeParallelism, DecodeSettings,
    DecoderContext, EncodeOptions, Image, IntegerComponentRows,
};

/// Collects a region's rows as `f32` bits, or as integers plus their
/// level shift where it takes integers.
struct Rows {
    width: usize,
    integers: bool,
    planes: Vec<Vec<u32>>,
    integer_calls: usize,
}

impl Rows {
    fn new(width: u32, integers: bool) -> Self {
        Self {
            width: width as usize,
            integers,
            planes: Vec::new(),
            integer_calls: 0,
        }
    }

    fn store(&mut self, (x, y): (u32, u32), component: usize, value: f32) {
        let at = y as usize * self.width + x as usize;
        let plane = &mut self.planes[component];
        if plane.len() <= at {
            plane.resize(at + 1, u32::MAX);
        }
        plane[at] = value.to_bits();
    }
}

impl ComponentRowSink for Rows {
    fn write_rows(&mut self, x: u32, y: u32, planes: &[ComponentPlane<'_>]) {
        self.planes.resize(planes.len(), Vec::new());
        for (component, plane) in planes.iter().enumerate() {
            let (width, height) = plane.dimensions();
            for row in 0..height {
                for column in 0..width {
                    let value = plane.samples()[(row * width + column) as usize];
                    self.store((x + column, y + row), component, value);
                }
            }
        }
    }

    fn takes_integer_rows(&self) -> bool {
        self.integers
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "the test samples stay within 2^24, where the sum is the f32 value"
    )]
    fn write_integer_rows(&mut self, x: u32, y: u32, planes: &[IntegerComponentRows<'_>]) {
        self.integer_calls += 1;
        self.planes.resize(planes.len(), Vec::new());
        for (component, plane) in planes.iter().enumerate() {
            let (width, height) = plane.dimensions();
            for row in 0..height {
                for column in 0..width {
                    let sample = plane.samples()[(row * width + column) as usize];
                    let value = (i64::from(sample) + i64::from(plane.addend())) as f32;
                    self.store((x + column, y + row), component, value);
                }
            }
        }
    }
}

/// Everything the routes decode from `bytes` at `reduction`, and the
/// components and levels that lifted in lanes.
#[derive(Debug, PartialEq)]
struct Decodes {
    native: Vec<Vec<u8>>,
    eight_bit: Vec<Vec<u8>>,
    planes: Vec<Vec<Vec<u32>>>,
    rows: Vec<Vec<Vec<u32>>>,
}

fn decodes(bytes: &[u8], reduction: u8) -> (Decodes, usize, usize) {
    let image = Image::new_with_reduction(bytes, &DecodeSettings::default(), reduction)
        .expect("parse lanes fixture");
    let (width, height) = (image.width(), image.height());
    let regions = [
        (0, 0, width, height),
        (width / 3, height / 4, width.div_ceil(2), height.div_ceil(2)),
        (width - 1, height - 1, 1, 1),
    ];
    let mut decodes = Decodes {
        native: Vec::new(),
        eight_bit: Vec::new(),
        planes: Vec::new(),
        rows: Vec::new(),
    };
    let (mut lane_components, mut lane_levels, mut integer_rows) = (0, 0, 0);
    for parallelism in [CpuDecodeParallelism::Serial, CpuDecodeParallelism::Auto] {
        let new_context = |lines: bool| {
            let mut context = DecoderContext::default();
            context.set_cpu_decode_parallelism(parallelism);
            context.set_line_region_idwt(lines);
            context
        };
        let mut count = |context: &DecoderContext<'_>| {
            let counters = &context.tile_decode_context.debug_counters;
            lane_components += counters.lane_idwt_components;
            lane_levels += counters.lane_line_levels;
        };
        let mut context = new_context(true);
        decodes.native.push(
            image
                .decode_native_with_context(&mut context)
                .expect("native decode")
                .data,
        );
        count(&context);
        let mut context = new_context(true);
        decodes.eight_bit.push(
            image
                .decode_with_context(&mut context)
                .expect("8-bit decode")
                .data,
        );
        count(&context);
        let mut context = new_context(true);
        decodes.planes.push(
            image
                .decode_components_with_context(&mut context)
                .expect("component planes")
                .planes()
                .iter()
                .map(|plane| {
                    plane
                        .samples()
                        .iter()
                        .map(|value| value.to_bits())
                        .collect()
                })
                .collect(),
        );
        count(&context);
        for roi in regions {
            for lines in [false, true] {
                let mut context = new_context(lines);
                decodes.native.push(
                    image
                        .decode_native_region_with_context(roi, &mut context)
                        .expect("native region decode")
                        .data,
                );
                count(&context);
            }
            for integers in [false, true] {
                let mut context = new_context(true);
                let mut sink = Rows::new(roi.2, integers);
                image
                    .decode_region_rows_for_integer_output_with_context(
                        roi,
                        &mut context,
                        &mut sink,
                    )
                    .expect("rows to a sink");
                count(&context);
                integer_rows += sink.integer_calls;
                decodes.rows.push(sink.planes);
            }
        }
    }
    (decodes, lane_components + lane_levels, integer_rows)
}

/// Deterministic noise of `bit_depth` bits.
fn pixels(count: usize, bit_depth: u8, seed: u32) -> Vec<u8> {
    let bytes = usize::from(bit_depth.div_ceil(8));
    let mut state = seed | 1;
    let mut out = Vec::with_capacity(count * bytes);
    for _ in 0..count {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let sample = state >> (32 - u32::from(bit_depth));
        out.extend_from_slice(&sample.to_le_bytes()[..bytes]);
    }
    out
}

struct Case {
    label: &'static str,
    size: (u32, u32),
    components: u16,
    bit_depth: u8,
    signed: bool,
    mct: bool,
    high_throughput: bool,
    tile_size: Option<(u32, u32)>,
    levels: u8,
    /// The reductions that leave levels to lift.
    reductions: &'static [u8],
}

fn codestream(case: &Case) -> Vec<u8> {
    let (width, height) = case.size;
    let samples = (width * height) as usize * usize::from(case.components);
    let options = EncodeOptions {
        num_decomposition_levels: case.levels,
        reversible: true,
        use_mct: case.mct,
        tile_size: case.tile_size,
        ..EncodeOptions::default()
    };
    let pixels = pixels(samples, case.bit_depth, width * 31 + height);
    let encode = if case.high_throughput {
        encode_htj2k
    } else {
        encode
    };
    encode(
        &pixels,
        width,
        height,
        case.components,
        case.bit_depth,
        case.signed,
        &options,
    )
    .expect("encode lanes fixture")
}

const fn case(label: &'static str, size: (u32, u32), components: u16, bit_depth: u8) -> Case {
    Case {
        label,
        size,
        components,
        bit_depth,
        signed: false,
        mct: false,
        high_throughput: true,
        tile_size: None,
        levels: 5,
        reductions: &[0, 1, 2],
    }
}

/// Every route decodes the same samples with the lanes on and off, and the
/// lanes run where the headers allow them.
#[test]
fn lanes_decode_like_the_f32_transforms_on_every_route() {
    let cases = [
        // The medical case: 12-bit and 16-bit gray, HT and classic.
        case("12-bit gray HT", (203, 157), 1, 12),
        Case {
            high_throughput: false,
            ..case("16-bit gray classic", (96, 80), 1, 16)
        },
        Case {
            signed: true,
            ..case("signed 16-bit gray", (77, 64), 1, 16)
        },
        case("8-bit gray", (130, 70), 1, 8),
        // Tiles from odd origins.
        Case {
            tile_size: Some((17, 13)),
            levels: 3,
            ..case("12-bit gray in 17x13 tiles", (60, 47), 1, 12)
        },
        // Levels down to a column or a row of one sample.
        Case {
            reductions: &[0],
            ..case("three columns", (3, 23), 1, 12)
        },
        Case {
            reductions: &[0],
            ..case("three rows", (29, 3), 1, 12)
        },
        // Levels too short for the banded synthesis with band rows longer
        // than its stack scratch, and below them levels within it.
        Case {
            reductions: &[0, 1],
            ..case("wide and eight rows", (600, 8), 1, 12)
        },
        // Tiles with the inverse RCT keep the `f32` transforms.
        Case {
            mct: true,
            ..case("8-bit RGB with the RCT", (64, 48), 3, 8)
        },
        Case {
            mct: true,
            high_throughput: false,
            ..case("12-bit RGB with the RCT", (45, 38), 3, 12)
        },
        case("16-bit RGB without the RCT", (40, 33), 3, 16),
    ];
    for case in &cases {
        let bytes = codestream(case);
        for &reduction in case.reductions {
            let label = alloc::format!("{} at reduction {reduction}", case.label);
            let (lanes, lifted, integer_rows) =
                with_integer_lanes(true, || decodes(&bytes, reduction));
            let (floats, none, no_integer_rows) =
                with_integer_lanes(false, || decodes(&bytes, reduction));
            assert_eq!(lanes, floats, "{label}");
            if case.mct {
                assert_eq!(lifted, 0, "{label}: lanes before the RCT");
            } else {
                assert!(lifted > 0, "{label}: no component lifted in lanes");
            }
            assert_eq!(none, 0, "{label}: lanes while off");
            assert_eq!(no_integer_rows, 0, "{label}: integer rows while off");
            if case.components == 1 && !case.mct {
                assert!(integer_rows > 0, "{label}: no integer rows");
            }
        }
    }
}

/// An image at an odd reference-grid origin lifts in lanes to the same
/// samples on every route; with the RCT, it keeps the `f32` transforms.
#[test]
fn lanes_decode_like_the_f32_transforms_at_an_odd_origin() {
    let fixtures: [(&str, &[u8], bool); 2] = [
        (
            "gray 5/3 at (5, 3)",
            include_bytes!("../../fixtures/image_origin/openjpeg_71x53_origin5x3_53.j2k"),
            false,
        ),
        (
            "RGB 5/3 with the RCT at (5, 3)",
            include_bytes!("../../fixtures/image_origin/openjpeg_rgb_75x56_origin5x3_53.j2k"),
            true,
        ),
    ];
    for (name, bytes, rct) in fixtures {
        for reduction in [0, 1] {
            let label = alloc::format!("{name} at reduction {reduction}");
            let (lanes, lifted, _) = with_integer_lanes(true, || decodes(bytes, reduction));
            let (floats, _, _) = with_integer_lanes(false, || decodes(bytes, reduction));
            assert_eq!(lanes, floats, "{label}");
            assert_eq!(lifted > 0, !rct, "{label}");
        }
    }
}

/// On the pool, the workers that lift the two finest levels also turn their
/// strips into shifted values, so the plane takes that buffer as it is. A
/// second pass over the image to convert and copy it made small images up to
/// a fifth slower on 18 threads.
#[cfg(feature = "parallel")]
#[test]
fn pooled_lanes_hand_their_output_over_without_a_copy() {
    let side = 512_u32;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("decode worker pool");
    for (bit_depth, signed) in [(8, false), (12, false), (16, false), (12, true), (16, true)] {
        let mut samples = pixels((side * side) as usize, bit_depth, 7);
        if signed {
            // Sign-extend, so that the stored words are valid signed samples.
            for word in samples.as_chunks_mut::<2>().0 {
                let shift = 16 - u32::from(bit_depth);
                *word = ((i16::from_le_bytes(*word) << shift) >> shift).to_le_bytes();
            }
        }
        let bytes = encode_htj2k(
            &samples,
            side,
            side,
            1,
            bit_depth,
            signed,
            &EncodeOptions::default(),
        )
        .expect("encode gray fixture");
        let image = Image::new(&bytes, &DecodeSettings::default()).expect("parse gray fixture");
        let mut context = DecoderContext::default();
        context.set_cpu_decode_parallelism(CpuDecodeParallelism::Auto);
        let decoded = with_integer_lanes(true, || {
            pool.install(|| image.decode_native_with_context(&mut context))
        })
        .expect("decode gray fixture");

        assert!(decoded.data == samples, "{bit_depth}-bit, signed {signed}");
        let counters = &context.tile_decode_context.debug_counters;
        assert_eq!(
            (counters.lane_idwt_components, counters.swapped_planes),
            (1, 1),
            "{bit_depth}-bit, signed {signed}"
        );
    }
}
