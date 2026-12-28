// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use crate::headers::BitDepth;
use crate::jp2::cdef::ChannelDefinitionTable;
use crate::jp2::colr::{CieLab, ColourSpace as NativeColorSpace};
use crate::jp2::pclr::PaletteTable;
use crate::{encode, encode_htj2k, EncodeOptions};
use alloc::vec;

fn gray_fixture() -> (Vec<u8>, Vec<u8>) {
    let samples = (0_u8..64).map(|value| value * 3).collect::<Vec<_>>();
    let encoded = encode(
        &samples,
        8,
        8,
        1,
        8,
        false,
        &EncodeOptions {
            num_decomposition_levels: 0,
            reversible: true,
            ..EncodeOptions::default()
        },
    )
    .expect("reversible grayscale fixture encodes");
    (samples, encoded)
}

fn insert_main_header_coc(
    mut codestream: Vec<u8>,
    component: u8,
    decomposition_levels: u8,
) -> Vec<u8> {
    let cod_offset = codestream
        .windows(2)
        .position(|marker| marker == [0xff, 0x52])
        .expect("COD marker");
    let cod_length = u16::from_be_bytes(
        codestream[cod_offset + 2..cod_offset + 4]
            .try_into()
            .expect("COD length"),
    ) as usize;
    let cod_end = cod_offset + 2 + cod_length;
    let coding_style = codestream[cod_offset + 4];
    let mut component_parameters = codestream[cod_offset + 9..cod_end].to_vec();
    component_parameters[0] = decomposition_levels;

    let coc_segment_length = u16::try_from(4 + component_parameters.len()).expect("COC length");
    let mut coc = vec![0xff, 0x53];
    coc.extend_from_slice(&coc_segment_length.to_be_bytes());
    coc.push(component);
    coc.push(coding_style);
    coc.extend_from_slice(&component_parameters);
    codestream.splice(cod_end..cod_end, coc);
    codestream
}

fn expected_crop(samples: &[u8], roi: (u32, u32, u32, u32)) -> Vec<u8> {
    let (x, y, width, height) = roi;
    let mut cropped = Vec::new();
    for row in y as usize..(y + height) as usize {
        let start = row * 8 + x as usize;
        cropped.extend_from_slice(&samples[start..start + width as usize]);
    }
    cropped
}

#[derive(Default)]
struct DecliningHtDecoder;

impl HtCodeBlockDecoder for DecliningHtDecoder {}

#[derive(Default)]
struct CapturingIdwtNormalization {
    normalizations: Vec<crate::J2kIdwtNormalization>,
}

impl HtCodeBlockDecoder for CapturingIdwtNormalization {
    fn decode_single_decomposition_idwt_with_normalization(
        &mut self,
        _job: crate::J2kSingleDecompositionIdwtJob<'_>,
        normalization: crate::J2kIdwtNormalization,
        _output: &mut [f32],
    ) -> Result<bool> {
        self.normalizations.push(normalization);
        Ok(false)
    }
}

#[test]
fn irreversible_codestream_decode_requests_openjpeg_idwt_normalization() {
    let samples = (0_u8..64).collect::<Vec<_>>();
    let encoded = encode(
        &samples,
        8,
        8,
        1,
        8,
        false,
        &EncodeOptions {
            num_decomposition_levels: 1,
            reversible: false,
            ..EncodeOptions::default()
        },
    )
    .expect("irreversible grayscale fixture encodes");
    let image = Image::new(&encoded, &DecodeSettings::strict()).expect("fixture parses");
    let mut context = DecoderContext::default();
    let mut decoder = CapturingIdwtNormalization::default();

    image
        .decode_components_with_ht_decoder(&mut context, &mut decoder)
        .expect("declined normalized IDWT hook uses scalar decode");

    assert_eq!(
        decoder.normalizations,
        [crate::J2kIdwtNormalization::OpenJpegCodestream]
    );
}

#[test]
fn image_output_entrypoints_preserve_pixels_regions_and_metadata() {
    let (samples, encoded) = gray_fixture();
    let settings = DecodeSettings::strict();
    let image = Image::new(&encoded, &settings).expect("fixture parses");

    assert_eq!((image.width(), image.height()), (8, 8));
    assert_eq!(image.original_bit_depth(), 8);
    assert!(!image.has_alpha());
    assert!(matches!(image.color_space(), ColorSpace::Gray));
    assert!(image.supports_direct_device_plane_reuse());
    assert_eq!(image.decode().expect("owned byte decode"), samples);

    let mut context = DecoderContext::default();
    let bitmap = image
        .decode_with_context(&mut context)
        .expect("context byte decode");
    assert_eq!(bitmap.data, samples);
    assert_eq!((bitmap.width, bitmap.height), (8, 8));
    assert_eq!(bitmap.original_bit_depth, 8);
    assert!(!bitmap.has_alpha);
    assert!(matches!(bitmap.color_space, ColorSpace::Gray));

    let mut into = vec![0; samples.len()];
    image
        .decode_into(&mut into, &mut context)
        .expect("caller-owned output decode");
    assert_eq!(into, samples);

    let roi = (2, 3, 3, 2);
    let expected = expected_crop(&samples, roi);
    let region = image.decode_region(roi).expect("owned region decode");
    assert_eq!(region.data, expected);
    assert_eq!((region.width, region.height), (3, 2));
    assert_eq!(region.original_bit_depth, 8);

    let mut region_context = DecoderContext::default();
    let region = image
        .decode_region_with_context(roi, &mut region_context)
        .expect("context region decode");
    assert_eq!(region.data, expected);

    let mut component_context = DecoderContext::default();
    {
        let components = image
            .decode_components_with_context(&mut component_context)
            .expect("borrowed component decode");
        assert_eq!(components.dimensions(), (8, 8));
        assert_eq!(components.planes().len(), 1);
        assert_eq!(components.planes()[0].dimensions(), (8, 8));
        assert_eq!(components.planes()[0].bit_depth(), 8);
        assert_eq!(components.planes()[0].sampling(), (1, 1));
    }

    let mut region_component_context = DecoderContext::default();
    let components = image
        .decode_region_components_with_context(roi, &mut region_component_context)
        .expect("borrowed region component decode");
    assert_eq!(components.dimensions(), (3, 2));
    assert_eq!(components.planes()[0].dimensions(), (3, 2));
    let expected_samples = expected.iter().copied().map(f32::from).collect::<Vec<_>>();
    assert_eq!(components.planes()[0].samples(), expected_samples);

    let mut ht_context = DecoderContext::default();
    let mut ht_decoder = DecliningHtDecoder;
    let ht_components = image
        .decode_region_components_with_ht_decoder(&mut ht_context, roi, &mut ht_decoder)
        .expect("declined HT hook uses scalar region decode");
    assert_eq!(ht_components.planes()[0].samples(), expected_samples);
}

#[test]
fn prepared_region_decoder_parses_tile_graph_once_across_regions() {
    let (samples, encoded) = gray_fixture();
    let image = Image::new(&encoded, &DecodeSettings::strict()).expect("fixture parses");
    let mut context = DecoderContext::default();
    crate::j2c::reset_tile_parse_calls();

    let mut decoder = image
        .prepare_region_decoder_with_context(&mut context)
        .expect("prepare region decoder");
    for roi in [(0, 0, 8, 2), (0, 2, 8, 3), (0, 5, 8, 3)] {
        let components = decoder
            .decode_region_components(roi)
            .expect("decode prepared region");
        let expected = expected_crop(&samples, roi)
            .into_iter()
            .map(f32::from)
            .collect::<Vec<_>>();
        assert_eq!(components.planes()[0].samples(), expected);
    }

    assert_eq!(crate::j2c::tile_parse_calls(), 1);
}

#[test]
fn prepared_region_decoder_reuses_one_htj2k_tile_graph() {
    let samples = (0_u8..64).map(|value| value * 3).collect::<Vec<_>>();
    let encoded = encode_htj2k(
        &samples,
        8,
        8,
        1,
        8,
        false,
        &EncodeOptions {
            num_decomposition_levels: 0,
            reversible: true,
            ..EncodeOptions::default()
        },
    )
    .expect("HTJ2K fixture encodes");
    let image = Image::new(&encoded, &DecodeSettings::strict()).expect("fixture parses");
    let mut context = DecoderContext::default();
    crate::j2c::reset_tile_parse_calls();

    let mut decoder = image
        .prepare_region_decoder_with_context(&mut context)
        .expect("prepare HTJ2K region decoder");
    for roi in [(0, 0, 8, 1), (0, 1, 8, 4), (0, 5, 8, 3)] {
        let components = decoder
            .decode_region_components(roi)
            .expect("decode prepared HTJ2K region");
        let expected = expected_crop(&samples, roi)
            .into_iter()
            .map(f32::from)
            .collect::<Vec<_>>();
        assert_eq!(components.planes()[0].samples(), expected);
    }

    assert_eq!(crate::j2c::tile_parse_calls(), 1);
}

#[test]
fn direct_device_plane_reuse_rejects_each_host_postprocess_requirement() {
    let (_, encoded) = gray_fixture();
    let mut image = Image::new(&encoded, &DecodeSettings::strict()).expect("fixture parses");
    assert!(image.supports_direct_device_plane_reuse());

    image.box_contents.channel_definitions = Some(ChannelDefinitionTable {
        definitions: Vec::new(),
    });
    assert!(!image.supports_direct_device_plane_reuse());
    image.box_contents.channel_definitions = None;

    image.box_contents.palette = Some(PaletteTable {
        entries: vec![vec![0]],
        column_depths: vec![BitDepth {
            bits: 8,
            signed: false,
        }],
    });
    assert!(!image.supports_direct_device_plane_reuse());
    image.caller_settings.resolve_palette_indices = false;
    assert!(image.supports_direct_device_plane_reuse());
    image.box_contents.palette = None;

    image.box_contents.colour_specifications[0].colour_space =
        NativeColorSpace::Enumerated(EnumeratedColour::Sycc);
    assert!(!image.supports_direct_device_plane_reuse());
    image.box_contents.colour_specifications[0].colour_space =
        NativeColorSpace::Enumerated(EnumeratedColour::CieLab(CieLab {
            range_l: None,
            offset_l: None,
            range_a: None,
            offset_a: None,
            range_b: None,
            offset_b: None,
            illuminant: None,
        }));
    assert!(!image.supports_direct_device_plane_reuse());
    image.box_contents.colour_specifications[0].colour_space =
        NativeColorSpace::Enumerated(EnumeratedColour::Greyscale);
    assert!(image.supports_direct_device_plane_reuse());
}

#[test]
fn retained_baseline_zero_and_nonzero_paths_preserve_parse_metadata() {
    let (_, encoded) = gray_fixture();
    let settings = DecodeSettings::strict();
    let ordinary = Image::new_with_retained_baseline(&encoded, &settings, 0)
        .expect("zero retained baseline delegates to ordinary parse");
    let retained = Image::new_with_retained_baseline(&encoded, &settings, 1)
        .expect("small retained baseline parses");

    assert_eq!(ordinary.width(), retained.width());
    assert_eq!(ordinary.height(), retained.height());
    assert_eq!(ordinary.original_bit_depth(), retained.original_bit_depth());
    assert_eq!(ordinary.has_alpha(), retained.has_alpha());
    assert_eq!(
        ordinary.color_space().num_channels(),
        retained.color_space().num_channels()
    );
}

#[test]
fn exact_reduction_rejects_a_shorter_component_coc_ladder() {
    let pixels = vec![17_u8; 64 * 64 * 3];
    let encoded = encode(
        &pixels,
        64,
        64,
        3,
        8,
        false,
        &EncodeOptions {
            num_decomposition_levels: 4,
            reversible: true,
            ..EncodeOptions::default()
        },
    )
    .expect("RGB fixture encodes");
    let encoded = insert_main_header_coc(encoded, 1, 2);

    let Err(error) = Image::new_with_reduction(&encoded, &DecodeSettings::strict(), 3) else {
        panic!("component COC must cap exact reduction");
    };

    assert!(matches!(
        error,
        crate::DecodeError::Decoding(DecodingError::UnsupportedFeature(
            "requested reduction exceeds the codestream resolution ladder"
        ))
    ));
}

#[test]
fn exact_reduction_rejects_a_target_resolution_hint() {
    let (_, encoded) = gray_fixture();
    let settings = DecodeSettings {
        target_resolution: Some((1, 1)),
        ..DecodeSettings::strict()
    };

    let Err(error) = Image::new_with_reduction(&encoded, &settings, 0) else {
        panic!("two resolution policies must not be combined");
    };

    assert!(matches!(
        error,
        crate::DecodeError::Decoding(DecodingError::UnsupportedFeature(
            "exact reduction cannot be combined with a target-resolution hint"
        ))
    ));
}

#[cfg(feature = "parallel")]
#[test]
fn fused_gray8_matches_staged_decode_with_reused_context() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("decode pool");
    pool.install(|| {
        let (width, height) = (2049, 2051);
        let len = (width * height) as usize;
        let pixels: Vec<u8> = (0..height)
            .flat_map(|y| (0..width).map(move |x| ((3 * x + 5 * y) % 251) as u8))
            .collect();
        let options = EncodeOptions {
            reversible: false,
            irreversible_quantization_scale: 6.0,
            ..EncodeOptions::default()
        };
        let encoded = encode_htj2k(&pixels, width, height, 1, 8, false, &options)
            .expect("encode lossy grayscale");
        let image = Image::new(&encoded, &crate::DecodeSettings::default()).expect("parse image");
        let mut staged = DecoderContext::default();
        staged.tile_decode_context.staged_rgb8_pack = true;
        let expected = image
            .decode_with_context(&mut staged)
            .expect("staged decode");
        let staged_samples = staged
            .tile_decode_context
            .debug_counters
            .idwt_output_samples;

        let mut context = DecoderContext::default();
        let bitmap = image
            .decode_with_context(&mut context)
            .expect("fused bitmap");
        assert_eq!(bitmap.data, expected.data);
        assert!(
            context
                .tile_decode_context
                .debug_counters
                .idwt_output_samples
                < staged_samples
        );

        let mut output = vec![0xa5; len + 17];
        image
            .decode_into(&mut output, &mut context)
            .expect("fused decode into reused buffer");
        assert_eq!(&output[..len], expected.data);
        assert_eq!(&output[len..], &[0xa5; 17]);
        assert!(
            context
                .tile_decode_context
                .debug_counters
                .idwt_output_samples
                < staged_samples
        );

        context.set_cpu_decode_parallelism(CpuDecodeParallelism::Serial);
        image
            .decode_into(&mut output, &mut context)
            .expect("serial decode with reused context");
        assert_eq!(&output[..len], expected.data);
        assert!(
            context
                .tile_decode_context
                .debug_counters
                .idwt_output_samples
                >= len
        );
    });
}

#[test]
fn one_tile_walk_for_route_and_full_decode() {
    let (pixels, bytes) = gray_fixture();
    let mut image = Image::new(&bytes, &DecodeSettings::strict()).unwrap();
    let mut ctx = DecoderContext::default();
    crate::j2c::reset_tile_parse_calls();
    let start = image.retained_allocation_bytes().unwrap();
    let mut operation = image.tile_operation();
    let floor = operation
        .plan_full_decode(
            0,
            0,
            CpuDecodeParallelism::Auto,
            &crate::DecodeOperationControl::default(),
        )
        .unwrap();
    assert!(operation.retained_allocation_bytes().unwrap() > start);
    assert!(floor.is_some());
    let decoded = operation.decode_with_context(&mut ctx).unwrap();
    drop(operation);
    assert_eq!(image.retained_allocation_bytes().unwrap(), start);
    assert_eq!(decoded.data, pixels);
    assert_eq!(crate::j2c::tile_parse_calls(), 1);
}

#[test]
fn one_tile_walk_for_adjacent_referenced_windows() {
    let pixels: Vec<_> = (0..64 * 32)
        .map(|n| u8::try_from(n % 251).unwrap())
        .collect();
    let bytes = encode_htj2k(
        &pixels,
        64,
        32,
        1,
        8,
        false,
        &EncodeOptions {
            tile_size: Some((32, 32)),
            num_decomposition_levels: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let mut image = Image::new(&bytes, &DecodeSettings::strict()).unwrap();
    let mut ctx = DecoderContext::default();
    crate::j2c::reset_tile_parse_calls();
    let before = image.retained_allocation_bytes().unwrap();
    let mut operation = image.tile_operation();
    for x in [0, 32] {
        operation.prepare_groups(&mut ctx).unwrap();
        let plan = operation
            .build_referenced_htj2k_plan_region_with_context(&mut ctx, (x, 0, 32, 32))
            .unwrap();
        assert_eq!(plan.tiles().len(), 1);
    }
    assert_eq!(crate::j2c::tile_parse_calls(), 1);
    let limited = crate::DecodeOperationControl::new(Some(before), None);
    let result = ctx.with_operation_control(limited, |context| operation.prepare_groups(context));
    assert!(matches!(
        result.unwrap_err().classify(),
        crate::DecodeErrorClass::ResourceLimit { .. }
    ));
    let cancelled = crate::DecodeOperationControl::new(
        None,
        Some(alloc::sync::Arc::new(core::sync::atomic::AtomicBool::new(
            true,
        ))),
    );
    let result = ctx.with_operation_control(cancelled, |context| operation.prepare_groups(context));
    assert!(matches!(
        result,
        Err(crate::DecodeError::Decoding(
            crate::DecodingError::Cancelled
        ))
    ));
    drop(operation);
    assert_eq!(image.retained_allocation_bytes().unwrap(), before);
}
