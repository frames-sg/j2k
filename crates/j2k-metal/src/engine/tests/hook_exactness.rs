// SPDX-License-Identifier: MIT OR Apache-2.0

//! The native decoder's Metal hooks are bypassed for tiles it decodes with
//! integers or after its check of the decoded coefficients, so both hook
//! entries reject a stream whose header doesn't prove the `f32` reversible
//! transforms exact before the native decoder runs. Public requests for such
//! streams are rejected sooner, by the plan builders; these entries are
//! checked directly.

use j2k_core::{PixelFormat, Rect};
use j2k_native::{DecodeSettings, DecoderContext, EncodeOptions, Image};
use j2k_test_support::{coarse_bands_raised, exponent_of_24_bits, with_qcd_exponents};

use super::super::{decode_image_region_to_surface, decode_image_to_surface};
use super::runtime::should_run_metal_runtime;
use crate::Error;

const REJECTION: &str = "J2K Metal decode: reversible transform values may exceed 2^24; the device transforms are not exact for this stream";

/// A 64-square lossless 16-bit stream of `components` components, four
/// levels, its coarse bands raised to 24 bits when `raised`.
fn stream(components: u16, high_throughput: bool, raised: bool) -> Vec<u8> {
    let pixels: Vec<u8> = (0..64 * 64 * u32::from(components))
        .flat_map(|index| {
            u16::try_from((index * 977) % 65_536)
                .expect("16-bit")
                .to_le_bytes()
        })
        .collect();
    let options = EncodeOptions {
        num_decomposition_levels: 4,
        reversible: true,
        use_mct: components == 3,
        ..EncodeOptions::default()
    };
    let bytes = if high_throughput {
        j2k_native::encode_htj2k(&pixels, 64, 64, components, 16, false, &options)
    } else {
        j2k_native::encode(&pixels, 64, 64, components, 16, false, &options)
    }
    .expect("encode");
    if raised {
        with_qcd_exponents(&bytes, coarse_bands_raised(4, exponent_of_24_bits(&bytes)))
    } else {
        bytes
    }
}

fn rejected<T>(result: &Result<T, Error>) -> bool {
    matches!(result, Err(Error::UnsupportedMetalRequest { reason }) if *reason == REJECTION)
}

#[test]
fn hook_entries_reject_streams_whose_transforms_are_not_proven_exact() {
    if !should_run_metal_runtime() {
        return;
    }
    let region = Rect {
        x: 4,
        y: 4,
        w: 24,
        h: 20,
    };
    for high_throughput in [false, true] {
        for (components, format) in [(1, PixelFormat::Gray16), (3, PixelFormat::Rgb16)] {
            let label = format!("HT={high_throughput} x{components} {format:?}");
            let bytes = stream(components, high_throughput, true);
            let image = Image::new(&bytes, &DecodeSettings::default()).expect("parse");
            let mut context = DecoderContext::default();
            assert!(
                rejected(&decode_image_to_surface(&image, &mut context, format)),
                "{label} full"
            );
            let mut context = DecoderContext::default();
            assert!(
                rejected(&decode_image_region_to_surface(
                    &image,
                    &mut context,
                    format,
                    region
                )),
                "{label} region"
            );
            // The same stream with the header the encoder wrote decodes on
            // both entries.
            let bytes = stream(components, high_throughput, false);
            let image = Image::new(&bytes, &DecodeSettings::default()).expect("parse");
            let mut context = DecoderContext::default();
            decode_image_to_surface(&image, &mut context, format)
                .unwrap_or_else(|error| panic!("{label} full: {error:?}"));
            let mut context = DecoderContext::default();
            decode_image_region_to_surface(&image, &mut context, format, region)
                .unwrap_or_else(|error| panic!("{label} region: {error:?}"));
        }
    }
}
