// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{num::NonZeroUsize, sync::Arc};

use j2k::{
    BatchColor, BatchDecodeOptions, BatchItemError, BatchLayout, CpuBatchDecoder, CpuBatchSamples,
    DecodeRequest, Downscale, EncodedImage, NativeSampleType, PreparationDepth, Rect,
};
use j2k_native::{encode_component_planes_53, EncodeComponentPlane, EncodeOptions};

use super::oracles::{
    decoded_samples_for_source, native_exact_request_oracle, native_request_oracle,
};

/// RGB codestream without MCT whose second and third components use `sampling`.
fn sampled_rgb_fixture(
    width: u32,
    height: u32,
    sampling: (u8, u8),
    precision: u8,
    ht: bool,
) -> Vec<u8> {
    sampled_fixture(width, height, &[(1, 1), sampling, sampling], precision, ht)
}

/// Codestream without MCT with one component per entry of `factors`.
fn sampled_fixture(
    width: u32,
    height: u32,
    factors: &[(u8, u8)],
    precision: u8,
    ht: bool,
) -> Vec<u8> {
    let max = (1_u32 << precision) - 1;
    let data: Vec<Vec<u8>> = factors
        .iter()
        .enumerate()
        .map(|(component, &(sx, sy))| {
            let samples = width.div_ceil(u32::from(sx)) * height.div_ceil(u32::from(sy));
            (0..samples)
                .flat_map(|index| {
                    let component = u32::try_from(component).expect("component index");
                    let sample = (index * 37 + component * 101) % (max + 1);
                    if precision <= 8 {
                        vec![u8::try_from(sample).expect("8-bit sample")]
                    } else {
                        u16::try_from(sample)
                            .expect("16-bit sample")
                            .to_le_bytes()
                            .to_vec()
                    }
                })
                .collect()
        })
        .collect();
    let planes: Vec<_> = data
        .iter()
        .zip(factors)
        .map(|(data, &(x_rsiz, y_rsiz))| EncodeComponentPlane {
            data,
            x_rsiz,
            y_rsiz,
        })
        .collect();
    encode_component_planes_53(
        &planes,
        width,
        height,
        precision,
        false,
        &EncodeOptions {
            use_ht_block_coding: ht,
            use_mct: false,
            reversible: true,
            num_decomposition_levels: 2,
            ..EncodeOptions::default()
        },
    )
    .expect("encode sampled fixture")
}

/// Move the SIZ image and tile grids by `offset` without changing their
/// dimensions or coded samples.
fn translate_siz_grid(bytes: &mut [u8], offset: (u32, u32)) {
    let siz = bytes
        .windows(2)
        .position(|marker| marker == [0xff, 0x51])
        .expect("SIZ marker");
    for (field, delta) in [
        (6, offset.0),
        (10, offset.1),
        (14, offset.0),
        (18, offset.1),
        (30, offset.0),
        (34, offset.1),
    ] {
        let field = &mut bytes[siz + field..siz + field + 4];
        let value = u32::from_be_bytes(field.try_into().expect("four-byte SIZ field"));
        field.copy_from_slice(&(value + delta).to_be_bytes());
    }
}

#[test]
fn exact_metadata_only_preparation_still_consumes_cache_capacity() {
    let bytes: Arc<[u8]> = sampled_rgb_fixture(17, 13, (2, 2), 8, true).into();
    let mut decoder = CpuBatchDecoder::new(BatchDecodeOptions::default());
    let prepared = decoder.prepare(vec![EncodedImage::full(bytes)]).unwrap();
    let image = &prepared.groups()[0].images()[0];
    assert_eq!(image.preparation_depth(), PreparationDepth::MetadataOnly);
    decoder.set_operation_cache_limit_bytes(1);
    let request = j2k::PreparedImageOperation::new(image, Rect::full((17, 13)), 0);
    let result = decoder.decode_operations(&[request]).unwrap();
    assert!(result.errors().is_empty(), "{:?}", result.errors());
    assert_eq!(decoder.operation_cache_retained_bytes(), 0);
    assert_eq!(
        decoder.operation_cache_stats().occupied_slots,
        0,
        "one byte cannot retain an immutable preparation owner"
    );
}

#[test]
fn cpu_batch_upsamples_subsampled_components_like_single_image_decode() {
    const WIDTH: u32 = 17;
    const HEIGHT: u32 = 13;
    let roi = Rect {
        x: 3,
        y: 1,
        w: 9,
        h: 7,
    };
    let requests = [
        DecodeRequest::Full,
        DecodeRequest::Region { roi },
        DecodeRequest::Reduced {
            scale: Downscale::Half,
        },
        DecodeRequest::RegionReduced {
            roi,
            scale: Downscale::Half,
        },
    ];

    for ht in [false, true] {
        for factors in [
            [(1, 1), (2, 1), (2, 1)],
            [(1, 1), (2, 2), (2, 2)],
            [(1, 1), (1, 2), (1, 2)],
            [(1, 1), (3, 2), (3, 2)],
            // No unit-sampled component: decode still targets the image grid
            // because the factors differ.
            [(1, 2), (2, 1), (2, 1)],
        ] {
            for (precision, sample_type) in [(8, NativeSampleType::U8), (12, NativeSampleType::U16)]
            {
                let encoded =
                    Arc::<[u8]>::from(sampled_fixture(WIDTH, HEIGHT, &factors, precision, ht));
                for layout in [BatchLayout::Nchw, BatchLayout::Nhwc] {
                    let mut options = BatchDecodeOptions::default();
                    options.workers = NonZeroUsize::new(1);
                    options.layout = layout;
                    let mut decoder = CpuBatchDecoder::new(options);
                    let prepared = decoder
                        .prepare(
                            requests
                                .into_iter()
                                .map(|request| EncodedImage::new(Arc::clone(&encoded), request))
                                .collect(),
                        )
                        .expect("prepare sampled request matrix");
                    let case =
                        format!("ht={ht} factors={factors:?} precision={precision} {layout:?}");
                    assert!(
                        prepared.errors().is_empty(),
                        "{case}: {:?}",
                        prepared.errors()
                    );
                    assert!(
                        prepared.groups().iter().all(|group| {
                            group.info().color == BatchColor::Rgb
                                && group.info().sample_type == sample_type
                                && group.images().iter().all(|image| {
                                    image.preparation_depth() == PreparationDepth::MetadataOnly
                                })
                        }),
                        "{case}"
                    );

                    let result = decoder
                        .decode_prepared(&prepared)
                        .expect("decode sampled request matrix");
                    assert!(result.errors().is_empty(), "{case}: {:?}", result.errors());
                    for source_index in 0..requests.len() {
                        let image = prepared
                            .groups()
                            .iter()
                            .flat_map(j2k::PreparedBatchGroup::images)
                            .find(|image| image.source_index() == source_index)
                            .expect("prepared sampled source");
                        assert_eq!(
                            decoded_samples_for_source(&result, source_index),
                            native_request_oracle(image, layout),
                            "{case} source={source_index}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn subsampled_and_unit_sampled_rgb_tiles_decode_in_separate_groups() {
    let unit = Arc::<[u8]>::from(sampled_rgb_fixture(16, 16, (1, 1), 8, false));
    let sampled = Arc::<[u8]>::from(sampled_rgb_fixture(16, 16, (2, 1), 8, false));
    let mut options = BatchDecodeOptions::default();
    options.workers = NonZeroUsize::new(1);
    options.layout = BatchLayout::Nhwc;
    let mut decoder = CpuBatchDecoder::new(options);
    let prepared = decoder
        .prepare(vec![
            EncodedImage::full(Arc::clone(&unit)),
            EncodedImage::full(Arc::clone(&sampled)),
            EncodedImage::full(Arc::clone(&unit)),
            EncodedImage::full(sampled),
        ])
        .expect("prepare mixed sampling");
    assert!(prepared.errors().is_empty(), "{:?}", prepared.errors());

    // The unit-sampled tiles keep their offset plan; subsampled tiles retain
    // metadata only, so the two never share a backend execution group.
    let mut groups = prepared
        .groups()
        .iter()
        .map(|group| {
            (
                group.source_indices().to_vec(),
                group.images()[0].preparation_depth(),
            )
        })
        .collect::<Vec<_>>();
    groups.sort_unstable_by_key(|(indices, _)| indices[0]);
    assert_eq!(
        groups,
        [
            (vec![0, 2], PreparationDepth::ClassicOffsetPlan),
            (vec![1, 3], PreparationDepth::MetadataOnly),
        ]
    );

    let result = decoder
        .decode_prepared(&prepared)
        .expect("decode mixed sampling");
    assert!(result.errors().is_empty(), "{:?}", result.errors());
    for source_index in 0..4 {
        let image = prepared
            .groups()
            .iter()
            .flat_map(j2k::PreparedBatchGroup::images)
            .find(|image| image.source_index() == source_index)
            .expect("prepared source");
        assert_eq!(
            decoded_samples_for_source(&result, source_index),
            native_request_oracle(image, BatchLayout::Nhwc),
            "source={source_index}"
        );
    }
}

/// The sample `sampled_fixture` codes at `index` of `component`'s grid.
fn fixture_sample(index: u32, component: usize, precision: u8) -> u16 {
    let component = u32::try_from(component).expect("component index");
    u16::try_from((index * 37 + component * 101) % (1_u32 << precision)).expect("sample")
}

/// The component samples an image region at the reference grid's origin
/// holds on one axis: those at `[ceil(start / step), ceil((start + length) /
/// step))` (ITU-T T.800 B.2).
fn held_samples(start: u32, length: u32, step: u8) -> (u32, u32) {
    let step = u32::from(step);
    let first = start.div_ceil(step);
    (first, (start + length).div_ceil(step) - first)
}

fn widened(samples: &CpuBatchSamples) -> Vec<u16> {
    match samples {
        CpuBatchSamples::U8(samples) => samples.iter().copied().map(u16::from).collect(),
        CpuBatchSamples::U16(samples) => samples.clone(),
        _ => panic!("unsigned fixture samples"),
    }
}

/// Images whose components all share one sampling other than `(1, 1)` decode
/// on the grid those components lie on: full, region and reduced requests
/// return that grid's samples in batch dimensions and rectangles on it, and
/// the image's reference grid reports the sampling. Such images were refused
/// as non-representable.
#[test]
fn uniformly_subsampled_images_decode_on_their_component_grid() {
    const WIDTH: u32 = 17;
    const HEIGHT: u32 = 13;
    let roi = Rect {
        x: 3,
        y: 1,
        w: 9,
        h: 7,
    };
    let requests = [
        (DecodeRequest::Full, Rect::full((WIDTH, HEIGHT)), 0),
        (DecodeRequest::Region { roi }, roi, 0),
        (
            DecodeRequest::Reduced {
                scale: Downscale::Half,
            },
            Rect::full((WIDTH, HEIGHT)),
            1,
        ),
        (
            DecodeRequest::RegionReduced {
                roi,
                scale: Downscale::Half,
            },
            roi,
            1,
        ),
    ];
    let cases: [(&[(u8, u8)], BatchColor); 5] = [
        (&[(2, 2)], BatchColor::Gray),
        (&[(2, 1); 3], BatchColor::Rgb),
        (&[(1, 2); 3], BatchColor::Rgb),
        (&[(3, 2); 3], BatchColor::Rgb),
        (&[(2, 2); 3], BatchColor::Rgb),
    ];
    for ht in [false, true] {
        for (factors, color) in cases {
            for (precision, sample_type) in [(8, NativeSampleType::U8), (12, NativeSampleType::U16)]
            {
                let encoded =
                    Arc::<[u8]>::from(sampled_fixture(WIDTH, HEIGHT, factors, precision, ht));
                let mut options = BatchDecodeOptions::default();
                options.workers = NonZeroUsize::new(1);
                options.layout = BatchLayout::Nhwc;
                let mut decoder = CpuBatchDecoder::new(options);
                let prepared = decoder
                    .prepare(
                        requests
                            .into_iter()
                            .map(|(request, ..)| EncodedImage::new(Arc::clone(&encoded), request))
                            .collect(),
                    )
                    .expect("prepare uniformly sampled requests");
                let case = format!("ht={ht} factors={factors:?} precision={precision}");
                assert!(
                    prepared.errors().is_empty(),
                    "{case}: {:?}",
                    prepared.errors()
                );
                let result = decoder
                    .decode_prepared(&prepared)
                    .expect("decode uniformly sampled requests");
                assert!(result.errors().is_empty(), "{case}: {:?}", result.errors());
                for (source_index, (_, region, levels)) in requests.into_iter().enumerate() {
                    let case = format!("{case} source={source_index}");
                    let group = prepared
                        .groups()
                        .iter()
                        .find(|group| {
                            group
                                .images()
                                .iter()
                                .any(|image| image.source_index() == source_index)
                        })
                        .expect("prepared group");
                    assert_eq!(group.info().color, color, "{case}");
                    assert_eq!(group.info().sample_type, sample_type, "{case}");
                    let fixture = SharedSamplingFixture {
                        width: WIDTH,
                        factors,
                        precision,
                    };
                    assert_component_grid_output(
                        &case,
                        group,
                        &result,
                        source_index,
                        (region, levels),
                        fixture,
                    );
                }
            }
        }
    }
}

/// A `sampled_fixture` image whose components all share `factors[0]`.
#[derive(Clone, Copy)]
struct SharedSamplingFixture<'a> {
    width: u32,
    factors: &'a [(u8, u8)],
    precision: u8,
}

/// Check that input `source_index`, a request for `region` at `levels` of
/// reduction prepared in `group`, was planned and decoded on the component
/// grid of `fixture`.
fn assert_component_grid_output(
    case: &str,
    group: &j2k::PreparedBatchGroup,
    result: &j2k::CpuBatchDecodeResult,
    source_index: usize,
    (region, levels): (Rect, u8),
    fixture: SharedSamplingFixture<'_>,
) {
    let sampling = fixture.factors[0];
    let image = group
        .images()
        .iter()
        .find(|image| image.source_index() == source_index)
        .expect("prepared image");
    assert_eq!(image.reference_grid().output_sampling, sampling, "{case}");
    assert_eq!(
        image.preparation_depth(),
        PreparationDepth::MetadataOnly,
        "{case}"
    );
    let output = image.plan().output_rect();
    assert_eq!(
        Some(output),
        image.reference_grid().reduced_region(region, levels),
        "{case}"
    );
    assert_eq!(group.info().dimensions, (output.w, output.h), "{case}");
    let written = result
        .groups()
        .iter()
        .find(|group| group.source_indices().contains(&source_index))
        .expect("decoded group");
    let position = written
        .source_indices()
        .iter()
        .position(|&index| index == source_index)
        .expect("decoded image");
    assert_eq!(written.decoded_rects()[position], output, "{case}");
    assert_eq!(written.info().dimensions, (output.w, output.h), "{case}");
    let samples = decoded_samples_for_source(result, source_index);
    assert_eq!(
        samples,
        native_exact_request_oracle(image, output, levels, BatchLayout::Nhwc),
        "{case}"
    );
    if levels != 0 {
        return;
    }
    // At full resolution the samples are the ones the fixture codes,
    // losslessly, for the region.
    let (x, w) = held_samples(region.x, region.w, sampling.0);
    let (y, h) = held_samples(region.y, region.h, sampling.1);
    assert_eq!(output, Rect { x, y, w, h }, "{case}");
    let grid_width = fixture.width.div_ceil(u32::from(sampling.0));
    let expected = (y..y + h)
        .flat_map(|row| (x..x + w).map(move |column| row * grid_width + column))
        .flat_map(|index| {
            (0..fixture.factors.len())
                .map(move |component| fixture_sample(index, component, fixture.precision))
        })
        .collect::<Vec<_>>();
    assert_eq!(widened(&samples), expected, "{case}");
}

/// A region between two samples of a uniformly sampled image holds none:
/// preparing it as a request or as an operation is an unsupported error, as
/// for the single-image region decode. An operation source prepares on a
/// region that holds a sample, and its operations decode on the component
/// grid.
#[test]
fn uniformly_subsampled_operations_and_sample_less_regions() {
    const SIZE: (u32, u32) = (17, 13);
    let bytes = Arc::<[u8]>::from(sampled_fixture(SIZE.0, SIZE.1, &[(2, 2); 3], 8, false));
    // Column 1 and row 1 lie between the samples at 0 and 2.
    let between = Rect {
        x: 1,
        y: 1,
        w: 1,
        h: 1,
    };
    let options = BatchDecodeOptions::default();
    let mut decoder = CpuBatchDecoder::new(options);
    let prepared = decoder
        .prepare(vec![
            EncodedImage::new(Arc::clone(&bytes), DecodeRequest::Region { roi: between }),
            EncodedImage::operation_source(Arc::clone(&bytes)),
        ])
        .expect("prepare");
    let [error] = prepared.errors() else {
        panic!("one sample-less request: {:?}", prepared.errors());
    };
    assert_eq!(error.index, 0);
    assert!(
        matches!(
            &error.source,
            BatchItemError::Codec { source, .. }
                if source.to_string().contains("region has no samples")
        ),
        "{:?}",
        error.source
    );
    let source = &prepared.groups()[0].images()[0];
    assert_eq!(source.source_index(), 1);
    assert_eq!(
        source.request(),
        DecodeRequest::Region {
            roi: Rect {
                x: 0,
                y: 0,
                w: 2,
                h: 2
            }
        }
    );
    assert_eq!(source.plan().output_dims(), (1, 1));

    let regions = [
        Rect::full(SIZE),
        Rect {
            x: 3,
            y: 1,
            w: 9,
            h: 7,
        },
        Rect {
            x: 16,
            y: 12,
            w: 1,
            h: 1,
        },
    ];
    for levels in 0..=2 {
        for roi in regions {
            let operation = j2k::PreparedImageOperation::new(source, roi, levels);
            let plans = decoder.plan_operations(&[operation]).expect("plan");
            let [Ok(plan)] = plans.as_slice() else {
                panic!("plan of {roi:?} at {levels}: {plans:?}");
            };
            assert_eq!(
                Some(plan.output_rect),
                source.reference_grid().reduced_region(roi, levels)
            );
            let outputs = decoder.decode_operations(&[operation]).expect("decode");
            assert!(outputs.errors().is_empty(), "{:?}", outputs.errors());
            let [group] = outputs.groups() else {
                panic!("one group for each operation");
            };
            assert_eq!(group.info(), &plan.info, "{roi:?} at {levels}");
            assert_eq!(group.decoded_rects(), [plan.output_rect]);
            assert_eq!(
                *group.samples(),
                native_exact_request_oracle(source, plan.output_rect, levels, options.layout),
                "{roi:?} at {levels}"
            );
        }
    }
    let sample_less = j2k::PreparedImageOperation::new(source, between, 0);
    let plans = decoder.plan_operations(&[sample_less]).expect("plan");
    let error = plans[0].as_ref().expect_err("sample-less operation");
    assert!(
        error.to_string().contains("region has no samples"),
        "{error}"
    );
}

/// Operation-source probing uses the same native-parser recovery as the
/// decoder. With an odd origin and 2x1 sampling, the first image column holds
/// no component sample, so falling back to a one-pixel probe would reject a
/// decodable image after the strict header parser declines it.
#[test]
fn operation_source_uses_a_recovered_shared_sampling_grid_at_an_odd_origin() {
    const SIZE: (u32, u32) = (16, 8);
    let mut bytes = sampled_fixture(SIZE.0, SIZE.1, &[(2, 1)], 8, false);
    translate_siz_grid(&mut bytes, (1, 0));
    let cod = bytes
        .windows(2)
        .position(|marker| marker == [0xff, 0x52])
        .expect("COD marker");
    bytes[cod + 3] += 1;

    let grid = j2k::J2kDecoder::inspect_reference_grid(&bytes).expect("recovered grid");
    assert_eq!(grid.image_origin, (1, 0));
    assert_eq!(grid.image_size, SIZE);
    assert_eq!(grid.output_sampling, (2, 1));

    let source = EncodedImage::operation_source(Arc::from(bytes));
    assert_eq!(
        source.request,
        DecodeRequest::Region {
            roi: Rect {
                x: 0,
                y: 0,
                w: 2,
                h: 1,
            }
        }
    );
}

/// The T.803 files whose components all share one sampling: `p0_02` and
/// `p1_01` (gray, 2x1; `p1_01` lies at origin (5, 128), where the image's
/// first pixel holds no component sample), `p0_10` (RGB, 4x4, four tiles),
/// and their HTJ2K counterparts.
const T803_SHARED_SAMPLING: &[&str] = &[
    "files/codestreams_profile0/p0_02.j2k",
    "files/codestreams_profile1/p1_01.j2k",
    "files/codestreams_profile0/p0_10.j2k",
    "files/htj2k_bsets_profile0/p0_02_bset/ds0_ht_02_b11.j2k",
    "files/htj2k_bsets_profile0/p0_10_bset/ds0_ht_10_b11.j2k",
    "files/htj2k_bsets_profile1/p1_01_bset/ds1_ht_01_b11.j2k",
];

/// The single-image decode of `roi` of T.803 file `name` at `levels` of
/// reduction, as 8-bit gray or RGB: the rectangle it covers and its samples.
fn single_image_region(name: &str, bytes: &[u8], roi: Rect, levels: u8) -> (Rect, Vec<u8>) {
    let mut single = j2k::J2kDecoder::new(bytes).expect("decoder");
    let format = if single.info().components == 1 {
        j2k::PixelFormat::Gray8
    } else {
        j2k::PixelFormat::Rgb8
    };
    let covered = single
        .reference_grid()
        .reduced_region(roi, levels)
        .expect("region");
    let stride = covered.w as usize * format.bytes_per_pixel();
    let mut out = vec![0_u8; stride * covered.h as usize];
    let outcome = single
        .decode_region_scaled_pow2_into(
            &mut j2k::J2kScratchPool::new(),
            &mut out,
            stride,
            format,
            roi,
            levels,
        )
        .unwrap_or_else(|error| panic!("{name} {roi:?} at {levels}: {error}"));
    assert_eq!(outcome.decoded, covered, "{name} {roi:?} at {levels}");
    (covered, out)
}

/// The whole image of `size`, its interior, a corner and a small window.
fn t803_regions(size: (u32, u32)) -> [Rect; 4] {
    [
        Rect::full(size),
        Rect {
            x: 1,
            y: 1,
            w: size.0 - 2,
            h: size.1 - 2,
        },
        Rect {
            x: size.0 / 3,
            y: size.1 / 2,
            w: size.0 - size.0 / 3,
            h: size.1 - size.1 / 2,
        },
        Rect {
            x: 3,
            y: 2,
            w: 9,
            h: 7,
        },
    ]
}

/// Batch requests and operations on the T.803 files above return the
/// samples and rectangles of the single-image region decode, which
/// `j2k-compare` checks against `OpenJPEG`. Runs when `J2K_T803_CORPUS` names
/// the extracted corpus:
///
/// ```text
/// J2K_T803_CORPUS=target/t803/corpus-<sha256> cargo test -p j2k --test owned_batch t803
/// ```
#[test]
fn t803_shared_sampling_files_decode_in_batches_as_single_images_do() {
    let Some(corpus) = std::env::var_os("J2K_T803_CORPUS").map(std::path::PathBuf::from) else {
        eprintln!("J2K_T803_CORPUS is unset; skipping the T.803 shared-sampling batches");
        return;
    };
    let mut compared = 0;
    for name in T803_SHARED_SAMPLING {
        let bytes = Arc::<[u8]>::from(
            std::fs::read(corpus.join(name)).unwrap_or_else(|error| panic!("{name}: {error}")),
        );
        let size = j2k::J2kDecoder::new(&bytes)
            .expect("decoder")
            .info()
            .dimensions;
        let region_decode = |roi, levels| single_image_region(name, &bytes, roi, levels);
        let mut options = BatchDecodeOptions::default();
        options.layout = BatchLayout::Nhwc;
        let mut decoder = CpuBatchDecoder::new(options);
        let prepared = decoder
            .prepare(vec![
                EncodedImage::full(Arc::clone(&bytes)),
                EncodedImage::operation_source(Arc::clone(&bytes)),
            ])
            .expect("prepare");
        assert!(
            prepared.errors().is_empty(),
            "{name}: {:?}",
            prepared.errors()
        );
        let images = prepared
            .groups()
            .iter()
            .flat_map(j2k::PreparedBatchGroup::images)
            .collect::<Vec<_>>();
        let source = images
            .iter()
            .find(|image| image.source_index() == 1)
            .expect("operation source");

        let whole = decoder.decode_prepared(&prepared).expect("decode");
        assert!(whole.errors().is_empty(), "{name}: {:?}", whole.errors());
        let (covered, expected) = region_decode(Rect::full(size), 0);
        let group = whole
            .groups()
            .iter()
            .find(|group| group.source_indices() == [0])
            .expect("full image group");
        assert_eq!(group.decoded_rects(), [covered], "{name}");
        assert_eq!(*group.samples(), CpuBatchSamples::U8(expected), "{name}");

        for levels in 0..=2 {
            for roi in t803_regions(size) {
                let (covered, expected) = region_decode(roi, levels);
                let operation = j2k::PreparedImageOperation::new(source, roi, levels);
                let outputs = decoder.decode_operations(&[operation]).expect("decode");
                assert!(
                    outputs.errors().is_empty(),
                    "{name} {roi:?} at {levels}: {:?}",
                    outputs.errors()
                );
                let [group] = outputs.groups() else {
                    panic!("one group for each operation");
                };
                assert_eq!(
                    group.decoded_rects(),
                    [covered],
                    "{name} {roi:?} at {levels}"
                );
                assert_eq!(
                    *group.samples(),
                    CpuBatchSamples::U8(expected),
                    "{name} {roi:?} at {levels}"
                );
                compared += 1;
            }
        }
    }
    assert!(compared >= 60, "{compared} operations compared");
}
