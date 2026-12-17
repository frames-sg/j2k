// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared codestream inputs for Metal and CUDA reversible decode tests.

use j2k_core::PixelFormat;
use j2k_native::{encode, encode_htj2k, EncodeOptions};

use crate::{
    coarse_bands_raised, exponent_of_24_bits, lifting_mismatch_codestream, qcd_coded_bitplanes,
    qcd_guard_bits, with_component_exponents, with_qcd_exponents, with_roi_shift,
};

const SIZE: u32 = 64;
const LEVELS: u8 = 4;

/// A lossless 16- or 8-bit noise image.
fn noise(
    bits: u8,
    components: u16,
    mct: bool,
    high_throughput: bool,
    tile_size: Option<(u32, u32)>,
) -> Vec<u8> {
    let mut state = 0x2545_f491_u32;
    let bytes_per_sample = if bits <= 8 { 1 } else { 2 };
    let mut pixels = Vec::new();
    for _ in 0..SIZE * SIZE * u32::from(components) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        pixels.extend_from_slice(&(state & ((1 << bits) - 1)).to_le_bytes()[..bytes_per_sample]);
    }
    let options = EncodeOptions {
        num_decomposition_levels: LEVELS,
        reversible: true,
        use_mct: mct,
        tile_size,
        ..EncodeOptions::default()
    };
    if high_throughput {
        encode_htj2k(&pixels, SIZE, SIZE, components, bits, false, &options)
    } else {
        encode(&pixels, SIZE, SIZE, components, bits, false, &options)
    }
    .expect("encode lossless source")
}

/// An input for explicit GPU decoding and a control for mixed-image batches.
pub struct Case {
    /// Description included in route failures.
    pub label: String,
    /// Codestream whose header cannot guarantee exact reconstruction in binary32.
    pub bytes: Vec<u8>,
    /// Output formats exercised for this component layout.
    pub formats: &'static [PixelFormat],
    /// Component precision in bits.
    pub bits: u8,
    /// Control stream for mixed-image batches.
    pub ordinary: Vec<u8>,
}

const GRAY: &[PixelFormat] = &[PixelFormat::Gray8, PixelFormat::Gray16];
const COLOR: &[PixelFormat] = &[PixelFormat::Rgb8, PixelFormat::Rgba8, PixelFormat::Rgb16];

/// Streams within the GPU backends' bit-depth limits whose reversible transforms
/// can exceed the range of exact integers in binary32.
///
/// # Panics
/// Panics if the fixture encoder fails.
pub fn cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for high_throughput in [false, true] {
        let coder = if high_throughput { "HT" } else { "classic" };
        for (components, formats) in [(1, GRAY), (3, COLOR)] {
            let mct = components == 3;
            let ordinary = noise(16, components, mct, high_throughput, None);
            let case = |label: String, bytes: Vec<u8>, bits: u8| Case {
                label,
                bytes,
                formats,
                bits,
                ordinary: ordinary.clone(),
            };
            cases.push(case(
                format!("{coder} x{components} lifting mismatch"),
                lifting_mismatch_codestream(high_throughput, 32, components),
                16,
            ));
            for tile_size in [None, Some((32, 32))] {
                let source = noise(16, components, mct, high_throughput, tile_size);
                let label = format!("{coder} x{components} 16-bit tiles={tile_size:?}");
                let guard_bits = qcd_guard_bits(&source);
                // HT takes 31 coded bitplanes, as in the fuzzed stream that
                // first showed the error; classic 27, as the CPU tests do.
                let exponent = if high_throughput {
                    32 - guard_bits
                } else {
                    28 - guard_bits
                };
                cases.push(case(
                    format!("{label} integers: band 1 exponent {exponent}"),
                    with_qcd_exponents(
                        &source,
                        |band, current| {
                            if band == 1 {
                                exponent
                            } else {
                                current
                            }
                        },
                    ),
                    16,
                ));
                cases.push(case(
                    format!("{label} checked: coarse bands of 24 bits"),
                    with_qcd_exponents(
                        &source,
                        coarse_bands_raised(LEVELS, exponent_of_24_bits(&source)),
                    ),
                    16,
                ));
                if components == 3 {
                    cases.push(case(
                        format!("{label} checked: one component's coarse bands"),
                        with_component_exponents(
                            &source,
                            1,
                            coarse_bands_raised(LEVELS, exponent_of_24_bits(&source)),
                        ),
                        16,
                    ));
                }
            }
            // The shift that brings the bands to 31 coded bitplanes: 21 with
            // one guard bit, 20 with the two the colour transform's encode
            // writes. Past what the levels prove.
            let source = noise(8, components, mct, high_throughput, None);
            let shift = 31 - qcd_coded_bitplanes(&source);
            cases.push(case(
                format!("{coder} x{components} 8-bit checked: ROI shift of {shift}"),
                with_roi_shift(&source, 0, shift),
                8,
            ));
        }
    }
    cases
}

/// Original and raised-exponent four-component streams for the Metal hook route.
///
/// # Panics
/// Panics if the fixture encoder fails.
pub fn four_component_streams(high_throughput: bool) -> (Vec<u8>, Vec<u8>) {
    let source = noise(16, 4, true, high_throughput, None);
    let raised = with_qcd_exponents(
        &source,
        coarse_bands_raised(LEVELS, exponent_of_24_bits(&source)),
    );
    (source, raised)
}
