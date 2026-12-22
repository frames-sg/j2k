// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared JPEG inputs and 9/7 option variants for transcode equality tests.
//!
//! The CPU pins and the Metal and CUDA equality tests iterate the same matrix:
//! grayscale, 4:4:4, 4:2:2 and 4:2:0 sampling, odd and single-block-row
//! sizes, restart intervals, one axis above the 1024-sample staged GPU limit,
//! and decomposition-level, code-block and quality-layer variants.
//!
//! [`ROUTE_VARIANTS`] adds the encode options that send the coefficients down
//! different native encoder routes: explicit component sampling, an explicit
//! whole-image tile, byte targets and packet markers. They are not byte-pinned;
//! every backend must match the CPU for them.

use j2k_jpeg::{
    encode_jpeg_baseline, Decoder, JpegBackend, JpegEncodeOptions, JpegSamples, JpegSubsampling,
};
use j2k_transcode::{htj2k97_subband_total_bitplanes, Htj2k97CodeBlockOptions, JpegToHtj2kOptions};
use j2k_types::J2kSubBandType;

/// One 8-bit baseline JPEG input.
pub struct MatrixJpeg {
    /// Stable fixture name used in pins and failure messages.
    pub name: &'static str,
    /// Encoded JPEG bytes.
    pub bytes: Vec<u8>,
}

/// One irreversible 9/7 option variant applied on top of
/// [`JpegToHtj2kOptions::lossy_97`].
#[derive(Clone, Copy, Debug)]
pub struct MatrixVariant {
    /// Stable variant name used in pins and failure messages.
    pub name: &'static str,
    /// Requested decomposition levels (clamped to the component geometry).
    pub levels: u8,
    /// Code-block width and height exponents minus two.
    pub code_block_exp: (u8, u8),
    /// Global irreversible quantization scale.
    pub scale: f32,
    /// Quality layers; more than one selects the native precomputed route.
    pub layers: u8,
    /// Encode options that select a native encoder route.
    pub route: RouteOptions,
}

/// Encode options that change which native coefficient route encodes a
/// variant. The default changes nothing.
#[derive(Clone, Copy, Debug, Default)]
pub struct RouteOptions {
    /// Request the JPEG's own component sampling explicitly.
    pub explicit_sampling: bool,
    /// Request one tile covering the whole image. The encoder takes this
    /// only for unit-sampled components, so [`matrix_options_for`] skips
    /// subsampled JPEGs.
    pub whole_image_tile: bool,
    /// Cumulative byte targets, one per quality layer, or none.
    pub byte_targets: &'static [u64],
    /// Write PLT, SOP and EPH markers.
    pub packet_markers: bool,
}

const NO_ROUTE_OPTIONS: RouteOptions = RouteOptions {
    explicit_sampling: false,
    whole_image_tile: false,
    byte_targets: &[],
    packet_markers: false,
};

/// The option variants every backend must reproduce.
pub const MATRIX_VARIANTS: [MatrixVariant; 4] = [
    MatrixVariant {
        name: "default",
        levels: 1,
        code_block_exp: (4, 4),
        scale: 1.9,
        layers: 1,
        route: NO_ROUTE_OPTIONS,
    },
    MatrixVariant {
        name: "levels3_cb32x16",
        levels: 3,
        code_block_exp: (3, 2),
        scale: 1.9,
        layers: 1,
        route: NO_ROUTE_OPTIONS,
    },
    MatrixVariant {
        name: "levels5_scale1",
        levels: 5,
        code_block_exp: (4, 4),
        scale: 1.0,
        layers: 1,
        route: NO_ROUTE_OPTIONS,
    },
    MatrixVariant {
        name: "levels2_layers2",
        levels: 2,
        code_block_exp: (4, 4),
        scale: 1.9,
        layers: 2,
        route: NO_ROUTE_OPTIONS,
    },
];

/// Variants that send the coefficients down each native encoder route.
///
/// One layer with explicit sampling or packet markers takes the prequantized or
/// preencoded route (packet markers keep a device HT encoder off the compact
/// route); an explicit tile, byte targets or more layers take the precomputed
/// route.
pub const ROUTE_VARIANTS: [MatrixVariant; 5] = [
    MatrixVariant {
        name: "explicit_sampling",
        levels: 1,
        code_block_exp: (4, 4),
        scale: 1.9,
        layers: 1,
        route: RouteOptions {
            explicit_sampling: true,
            ..NO_ROUTE_OPTIONS
        },
    },
    MatrixVariant {
        name: "packet_markers",
        levels: 1,
        code_block_exp: (4, 4),
        scale: 1.9,
        layers: 1,
        route: RouteOptions {
            packet_markers: true,
            ..NO_ROUTE_OPTIONS
        },
    },
    MatrixVariant {
        name: "whole_image_tile_levels2",
        levels: 2,
        code_block_exp: (4, 4),
        scale: 1.9,
        layers: 1,
        route: RouteOptions {
            whole_image_tile: true,
            explicit_sampling: true,
            ..NO_ROUTE_OPTIONS
        },
    },
    MatrixVariant {
        name: "byte_target",
        levels: 1,
        code_block_exp: (4, 4),
        scale: 1.9,
        layers: 1,
        route: RouteOptions {
            byte_targets: &[4096],
            ..NO_ROUTE_OPTIONS
        },
    },
    MatrixVariant {
        name: "levels2_layers2_targets_markers",
        levels: 2,
        code_block_exp: (4, 4),
        scale: 1.9,
        layers: 2,
        route: RouteOptions {
            byte_targets: &[2048, 16_384],
            packet_markers: true,
            explicit_sampling: true,
            ..NO_ROUTE_OPTIONS
        },
    },
];

/// [`JpegToHtj2kOptions::lossy_97`] with `variant` applied; the precision is
/// left at its default.
///
/// # Panics
///
/// Panics for a variant with an explicit sampling or tile, which depend on
/// the JPEG; use [`matrix_options_for`].
#[must_use]
pub fn matrix_options(variant: MatrixVariant) -> JpegToHtj2kOptions {
    assert!(
        !variant.route.explicit_sampling && !variant.route.whole_image_tile,
        "variant {} depends on the JPEG; use matrix_options_for",
        variant.name
    );
    let mut options = JpegToHtj2kOptions::lossy_97();
    options.encode_options.num_decomposition_levels = variant.levels;
    options.encode_options.code_block_width_exp = variant.code_block_exp.0;
    options.encode_options.code_block_height_exp = variant.code_block_exp.1;
    options.encode_options.irreversible_quantization_scale = variant.scale;
    options.encode_options.num_layers = variant.layers;
    options
        .encode_options
        .quality_layer_byte_targets
        .extend_from_slice(variant.route.byte_targets);
    let markers = variant.route.packet_markers;
    options.encode_options.write_plt = markers;
    options.encode_options.write_sop = markers;
    options.encode_options.write_eph = markers;
    options
}

/// [`matrix_options`] for one JPEG, with its own sampling and size where the
/// variant asks for them.
///
/// `None` when the encoder takes the
/// variant for no JPEG of this kind: an explicit tile with subsampled
/// components.
///
/// # Panics
///
/// Panics if the JPEG header cannot be read.
#[must_use]
pub fn matrix_options_for(variant: MatrixVariant, jpeg: &[u8]) -> Option<JpegToHtj2kOptions> {
    let info = Decoder::inspect(jpeg).expect("matrix JPEG header");
    let sampling = info
        .sampling
        .components()
        .iter()
        .map(|&(h, v)| (info.sampling.max_h / h, info.sampling.max_v / v))
        .collect::<Vec<_>>();
    if variant.route.whole_image_tile && sampling.iter().any(|&factors| factors != (1, 1)) {
        return None;
    }
    let mut options = matrix_options(MatrixVariant {
        route: RouteOptions {
            explicit_sampling: false,
            whole_image_tile: false,
            ..variant.route
        },
        ..variant
    });
    if variant.route.explicit_sampling {
        options.encode_options.component_sampling = Some(sampling);
    }
    if variant.route.whole_image_tile {
        options.encode_options.tile_size = Some(info.dimensions);
    }
    Some(options)
}

/// The largest power-of-two fraction of one at which a one-level
/// [`JpegToHtj2kOptions::lossy_97`] transcode of 8-bit samples first needs
/// `bitplanes` coded bitplanes in some subband.
///
/// # Panics
///
/// Panics if no such scale exists, for example when `bitplanes` exceeds what
/// the step exponent can signal.
#[must_use]
pub fn lossy_97_scale_needing_bitplanes(bitplanes: u8) -> f32 {
    let encode = JpegToHtj2kOptions::lossy_97().encode_options;
    let mut options = Htj2k97CodeBlockOptions {
        bit_depth: 8,
        guard_bits: encode.guard_bits.max(2),
        code_block_width_exp: encode.code_block_width_exp,
        code_block_height_exp: encode.code_block_height_exp,
        irreversible_quantization_scale: 1.0,
        irreversible_quantization_subband_scales: encode.irreversible_quantization_subband_scales,
    };
    loop {
        let most = [
            J2kSubBandType::LowLow,
            J2kSubBandType::HighLow,
            J2kSubBandType::LowHigh,
            J2kSubBandType::HighHigh,
        ]
        .map(|subband| htj2k97_subband_total_bitplanes(options, subband))
        .into_iter()
        .max()
        .unwrap_or(0);
        if most >= bitplanes {
            assert_eq!(
                most, bitplanes,
                "halving the scale skipped {bitplanes} bitplanes"
            );
            return options.irreversible_quantization_scale;
        }
        options.irreversible_quantization_scale *= 0.5;
        assert!(
            options.irreversible_quantization_scale > 0.0,
            "no scale needs {bitplanes} bitplanes"
        );
    }
}

/// The JPEG inputs every backend must reproduce.
#[must_use]
pub fn matrix_jpegs() -> Vec<MatrixJpeg> {
    let mut jpegs = vec![
        MatrixJpeg {
            name: "conformance_grayscale_8x8",
            bytes: j2k_test_support::JPEG_GRAYSCALE_8X8.to_vec(),
        },
        MatrixJpeg {
            name: "conformance_444_8x8",
            bytes: j2k_test_support::JPEG_BASELINE_444_8X8.to_vec(),
        },
        MatrixJpeg {
            name: "conformance_422_16x8",
            bytes: j2k_test_support::JPEG_BASELINE_422_16X8.to_vec(),
        },
        MatrixJpeg {
            name: "conformance_420_16x16",
            bytes: j2k_test_support::JPEG_BASELINE_420_16X16.to_vec(),
        },
        MatrixJpeg {
            name: "conformance_420_restart_32x16",
            bytes: j2k_test_support::JPEG_BASELINE_420_RESTART_32X16.to_vec(),
        },
        MatrixJpeg {
            name: "conformance_444_restart_67x45",
            bytes: j2k_test_support::JPEG_BASELINE_444_RESTART_67X45.to_vec(),
        },
    ];
    for spec in SYNTHETIC {
        jpegs.push(MatrixJpeg {
            name: spec.name,
            bytes: synthetic_jpeg(spec),
        });
    }
    jpegs
}

#[derive(Clone, Copy)]
struct SyntheticSpec {
    name: &'static str,
    width: usize,
    height: usize,
    subsampling: JpegSubsampling,
    restart_interval: Option<u16>,
}

const SYNTHETIC: [SyntheticSpec; 9] = [
    SyntheticSpec {
        name: "synthetic_444_224_restart",
        width: 224,
        height: 224,
        subsampling: JpegSubsampling::Ybr444,
        restart_interval: Some(28),
    },
    SyntheticSpec {
        name: "synthetic_420_224_restart",
        width: 224,
        height: 224,
        subsampling: JpegSubsampling::Ybr420,
        restart_interval: Some(28),
    },
    SyntheticSpec {
        name: "synthetic_420_512_restart",
        width: 512,
        height: 512,
        subsampling: JpegSubsampling::Ybr420,
        restart_interval: Some(64),
    },
    SyntheticSpec {
        name: "synthetic_gray_100x37_restart",
        width: 100,
        height: 37,
        subsampling: JpegSubsampling::Gray,
        restart_interval: Some(3),
    },
    SyntheticSpec {
        name: "synthetic_422_131x77",
        width: 131,
        height: 77,
        subsampling: JpegSubsampling::Ybr422,
        restart_interval: None,
    },
    SyntheticSpec {
        name: "synthetic_420_97x61_restart",
        width: 97,
        height: 61,
        subsampling: JpegSubsampling::Ybr420,
        restart_interval: Some(5),
    },
    SyntheticSpec {
        name: "synthetic_444_45x67_restart",
        width: 45,
        height: 67,
        subsampling: JpegSubsampling::Ybr444,
        restart_interval: Some(1),
    },
    SyntheticSpec {
        name: "synthetic_gray_1031x9",
        width: 1031,
        height: 9,
        subsampling: JpegSubsampling::Gray,
        restart_interval: None,
    },
    SyntheticSpec {
        name: "synthetic_420_1100x1030_restart",
        width: 1100,
        height: 1030,
        subsampling: JpegSubsampling::Ybr420,
        restart_interval: Some(69),
    },
];

fn synthetic_jpeg(spec: SyntheticSpec) -> Vec<u8> {
    let width = u32::try_from(spec.width).expect("fixture width fits u32");
    let height = u32::try_from(spec.height).expect("fixture height fits u32");
    let gray;
    let rgb;
    let samples = if matches!(spec.subsampling, JpegSubsampling::Gray) {
        gray = (0..spec.width * spec.height)
            .map(|index| pattern_sample(index % spec.width, index / spec.width, 0))
            .collect::<Vec<_>>();
        JpegSamples::Gray8 {
            data: &gray,
            width,
            height,
        }
    } else {
        rgb = (0..spec.width * spec.height * 3)
            .map(|index| {
                let pixel = index / 3;
                pattern_sample(pixel % spec.width, pixel / spec.width, index % 3)
            })
            .collect::<Vec<_>>();
        JpegSamples::Rgb8 {
            data: &rgb,
            width,
            height,
        }
    };
    encode_jpeg_baseline(
        samples,
        JpegEncodeOptions {
            quality: 90,
            subsampling: spec.subsampling,
            restart_interval: spec.restart_interval,
            backend: JpegBackend::Cpu,
        },
    )
    .expect("synthetic matrix JPEG encodes")
    .data
}

/// Smooth gradients plus hard wrap-around edges and a checkerboard so every
/// subband carries energy.
fn pattern_sample(x: usize, y: usize, channel: usize) -> u8 {
    let ramp = match channel {
        0 => x * 5 + y * 3 + 17,
        1 => (x ^ y) * 2 + 41,
        _ => x * 11 + y * 13 + 73,
    };
    let checker = if (x / 3 + y / 5).is_multiple_of(2) {
        0
    } else {
        37
    };
    u8::try_from((ramp + checker) & 0xff).expect("masked sample fits u8")
}

/// FNV-1a 64-bit digest used to pin codestream bytes in tests.
#[must_use]
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}
