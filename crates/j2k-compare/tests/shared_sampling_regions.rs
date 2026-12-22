// SPDX-License-Identifier: MIT OR Apache-2.0

//! Region decodes of images whose components all share one sampling other
//! than `(1, 1)` write the component samples the region holds (ITU-T T.800
//! B.2), at full and reduced resolution, as `OpenJPEG`'s
//! `opj_set_decode_area` decodes them, and as the whole-image decode at the
//! same reduction writes them.
//!
//! The vendored `OpenJPEG` decodes HTJ2K regions wrongly, even of images
//! without subsampling, so HTJ2K regions are compared with its whole-image
//! decode, cropped to the area it would decode.
//!
//! The T.803 conformance files with such sampling are checked when
//! `J2K_T803_CORPUS` names the extracted corpus (`cargo xtask t803 fetch`
//! puts it under `target/t803/corpus-<sha256>`):
//!
//! ```text
//! J2K_T803_CORPUS=target/t803/corpus-<sha256> cargo test -p j2k-compare --test shared_sampling_regions
//! ```

use std::path::PathBuf;

use j2k::{J2kDecoder, J2kError, J2kScratchPool};
use j2k_compare::{openjpeg, ExternalDecodeColor, ExternalDecodeRequest};
use j2k_core::{Downscale, PixelFormat, Rect};
use j2k_native::{EncodeOptions, EncodeTypedComponentPlane};

/// A `size` image of `components` 8-bit components that all share
/// `sampling`, coded losslessly with two decomposition levels.
fn fixture(components: u16, sampling: (u8, u8), size: (u32, u32), ht: bool) -> Vec<u8> {
    let grid = (
        size.0.div_ceil(u32::from(sampling.0)),
        size.1.div_ceil(u32::from(sampling.1)),
    );
    let samples = (0..components)
        .map(|component| {
            (0..grid.0 * grid.1)
                .map(|index| {
                    u8::try_from(
                        (index * 37 + u32::from(component) * 91 + index / grid.0 * 11) % 256,
                    )
                    .expect("sample fits u8")
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let planes = samples
        .iter()
        .map(|data| EncodeTypedComponentPlane {
            data,
            x_rsiz: sampling.0,
            y_rsiz: sampling.1,
            bit_depth: 8,
            signed: false,
        })
        .collect::<Vec<_>>();
    j2k_native::encode_typed_component_planes_53(
        &planes,
        size.0,
        size.1,
        &EncodeOptions {
            num_decomposition_levels: 2,
            use_mct: false,
            use_ht_block_coding: ht,
            ..EncodeOptions::default()
        },
    )
    .expect("encode shared-sampling fixture")
}

/// Regions of an image of `size`: the whole image, edges, odd and even
/// corners, and strips one sample wide.
fn regions((width, height): (u32, u32)) -> Vec<Rect> {
    let rect = |x, y, w, h| Rect { x, y, w, h };
    let mut regions = vec![
        Rect::full((width, height)),
        rect(1, 1, width - 2, height - 2),
        rect(0, 0, width / 2, height / 3),
        rect(
            width / 3,
            height / 2,
            width - width / 3,
            height - height / 2,
        ),
        rect(3, 2, 5, 7),
        rect(2, 3, 6, 4),
        rect(width - 1, 0, 1, height),
        rect(0, height - 1, width, 1),
        rect(4, 4, 1, 1),
        rect(5, 5, 1, 1),
    ];
    regions.retain(|roi| roi.w > 0 && roi.h > 0 && roi.is_within((width, height)));
    regions
}

/// What one region decode of `bytes` at `levels` gives, against `OpenJPEG`.
struct Case<'a> {
    label: String,
    bytes: &'a [u8],
    /// Whether the codestream uses HTJ2K block coding.
    ht: bool,
    roi: Rect,
    levels: u8,
}

/// How a region compared with `OpenJPEG`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Compared {
    /// `OpenJPEG` decoded the area, and the samples were compared.
    Samples,
    /// The area holds no sample, or `OpenJPEG` can't decode the image.
    Nothing,
}

/// `rows` of `src` (`width` samples of `channels` bytes wide) inside
/// `inner`, a rectangle of `outer`'s coordinates.
fn crop(src: &[u8], outer: Rect, inner: Rect, channels: usize) -> Vec<u8> {
    let row = outer.w as usize * channels;
    (inner.y - outer.y..inner.y - outer.y + inner.h)
        .flat_map(|y| {
            let start = y as usize * row + (inner.x - outer.x) as usize * channels;
            src[start..start + inner.w as usize * channels].to_vec()
        })
        .collect()
}

/// Check one region decode of `case` on every CPU region API against the
/// whole-image decode at its reduction and against `OpenJPEG`.
fn check(case: &Case<'_>, failures: &mut Vec<String>) -> Compared {
    let label = &case.label;
    let mut decoder = J2kDecoder::new(case.bytes).expect("decoder");
    let grid = decoder.reference_grid();
    let components = decoder.info().components;
    let (fmt, color) = if components == 1 {
        (PixelFormat::Gray8, ExternalDecodeColor::Gray)
    } else {
        (PixelFormat::Rgb8, ExternalDecodeColor::Rgb)
    };
    let channels = fmt.bytes_per_pixel();
    let covering = grid
        .reduced_region(case.roi, case.levels)
        .expect("valid region");
    let area = grid
        .reduced_area(case.roi, case.levels)
        .expect("valid area");

    let mut out = vec![0_u8; (covering.w * covering.h) as usize * channels];
    let stride = covering.w as usize * channels;
    let result = decoder.decode_region_scaled_pow2_into(
        &mut J2kScratchPool::new(),
        &mut out,
        stride,
        fmt,
        case.roi,
        case.levels,
    );
    if covering.w == 0 || covering.h == 0 {
        // The region holds no sample of the component grid.
        if !matches!(result, Err(J2kError::Unsupported(_))) {
            failures.push(format!("{label}: empty {covering:?} gave {result:?}"));
        }
        return Compared::Nothing;
    }
    let written = match result {
        Ok(outcome) => outcome.decoded,
        Err(error) => {
            failures.push(format!("{label}: {error}"));
            return Compared::Nothing;
        }
    };
    if written != covering {
        failures.push(format!(
            "{label}: decoded {written:?}, expected {covering:?}"
        ));
        return Compared::Nothing;
    }
    let whole = whole_image(&mut decoder, fmt, case.levels);
    let whole_rect = grid
        .reduced_region(Rect::full(grid.image_size), case.levels)
        .expect("whole image");
    if crop(&whole, whole_rect, covering, channels) != out {
        failures.push(format!(
            "{label}: samples differ from the whole-image decode"
        ));
    }
    check_other_region_apis(&mut decoder, case, covering, &out, failures);
    if area.w == 0 || area.h == 0 {
        return Compared::Nothing;
    }
    match openjpeg_area(case, grid, color, area, whole_rect) {
        Ok(expected) => {
            if crop(&out, covering, area, channels) != expected {
                failures.push(format!(
                    "{label}: samples of {area:?} differ from OpenJPEG's"
                ));
            }
            Compared::Samples
        }
        // The vendored OpenJPEG decodes none of the T.803 HTJ2K files
        // checked here; their whole-image decodes are the conformance
        // suite's.
        Err(_) if case.ht => Compared::Nothing,
        Err(error) => {
            failures.push(format!("{label}: OpenJPEG: {error}"));
            Compared::Nothing
        }
    }
}

/// The whole image decoded at `levels` of reduction.
fn whole_image(decoder: &mut J2kDecoder<'_>, fmt: PixelFormat, levels: u8) -> Vec<u8> {
    let scale = [
        Downscale::None,
        Downscale::Half,
        Downscale::Quarter,
        Downscale::Eighth,
    ][usize::from(levels)];
    let (width, height) = decoder.info().dimensions;
    let stride = width as usize * fmt.bytes_per_pixel();
    let mut out = vec![0_u8; stride * height as usize];
    let written = decoder
        .decode_scaled_into(&mut J2kScratchPool::new(), &mut out, stride, fmt, scale)
        .expect("whole-image decode")
        .decoded;
    crop(
        &out,
        Rect::full((width, height)),
        Rect {
            x: 0,
            y: 0,
            ..written
        },
        fmt.bytes_per_pixel(),
    )
}

/// `OpenJPEG`'s samples of `area`: its decode of the region, or for HTJ2K,
/// its whole-image decode at the reduction (`whole`) cropped to `area`.
fn openjpeg_area(
    case: &Case<'_>,
    grid: j2k::J2kReferenceGrid,
    color: ExternalDecodeColor,
    area: Rect,
    whole: Rect,
) -> Result<Vec<u8>, String> {
    let origin = grid.image_origin;
    let request = ExternalDecodeRequest {
        color,
        reduce: (case.levels > 0).then_some(u32::from(case.levels)),
        region: None,
        threads: 1,
    };
    if case.ht {
        let samples = openjpeg::decode_request(case.bytes, request)?;
        return Ok(crop(&samples, whole, area, color.channels() as usize));
    }
    let region = Rect {
        x: origin.0 + case.roi.x,
        y: origin.1 + case.roi.y,
        ..case.roi
    };
    openjpeg::decode_request(
        case.bytes,
        ExternalDecodeRequest {
            region: Some(region),
            ..request
        },
    )
}

/// The sRGB region decode, and at full resolution the component region
/// decodes, write the same samples as the packed region decode.
fn check_other_region_apis(
    decoder: &mut J2kDecoder<'_>,
    case: &Case<'_>,
    covering: Rect,
    packed: &[u8],
    failures: &mut Vec<String>,
) {
    let label = &case.label;
    match decoder.decode_region_srgb8_at_reduction(case.roi, case.levels) {
        Ok(srgb) if srgb.dimensions() == (covering.w, covering.h) && srgb.data() == packed => {}
        Ok(srgb) => failures.push(format!("{label}: sRGB region {:?}", srgb.dimensions())),
        Err(error) => failures.push(format!("{label}: sRGB region: {error}")),
    }
    if case.levels != 0 {
        return;
    }
    let channels = usize::from(decoder.info().components);
    let interleave = |planes: Vec<&[u8]>| {
        (0..planes[0].len())
            .flat_map(|index| planes.iter().map(move |plane| plane[index]))
            .collect::<Vec<_>>()
    };
    match decoder.decode_native_region_components(case.roi) {
        Ok(native) => {
            let planes = native
                .planes()
                .iter()
                .map(j2k::J2kNativeComponentPlane::data)
                .collect::<Vec<_>>();
            if native.dimensions() != (covering.w, covering.h)
                || planes.len() != channels
                || interleave(planes) != packed
            {
                failures.push(format!("{label}: native region components differ"));
            }
        }
        Err(error) => failures.push(format!("{label}: native region components: {error}")),
    }
    match decoder.decode_region_components(case.roi) {
        Ok(components) if components.dimensions() == (covering.w, covering.h) => {}
        Ok(components) => failures.push(format!(
            "{label}: region components {:?}",
            components.dimensions()
        )),
        Err(error) => failures.push(format!("{label}: region components: {error}")),
    }
}

/// Gray and RGB images whose components share (2, 1), (1, 2), (2, 2),
/// (3, 2) or (4, 4) sampling, classic and HTJ2K: every region at zero to
/// two levels of reduction decodes `OpenJPEG`'s samples for the area it
/// holds, within the rectangle the decoder reports. Such regions once
/// returned an unsupported error.
#[test]
fn shared_sampling_regions_match_openjpeg() {
    let mut failures = Vec::new();
    let mut compared = 0;
    for (components, sampling, size) in [
        (1_u16, (2_u8, 1_u8), (23_u32, 17_u32)),
        (1, (1, 2), (19, 22)),
        (1, (2, 2), (21, 21)),
        (1, (3, 2), (25, 15)),
        (3, (2, 2), (22, 19)),
        (3, (4, 4), (33, 30)),
    ] {
        for ht in [false, true] {
            let bytes = fixture(components, sampling, size, ht);
            for roi in regions(size) {
                for levels in 0..=2 {
                    let case = Case {
                        label: format!("{components}x{sampling:?} ht={ht} {roi:?} levels={levels}"),
                        bytes: &bytes,
                        ht,
                        roi,
                        levels,
                    };
                    compared += usize::from(check(&case, &mut failures) == Compared::Samples);
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(compared > 200, "{compared} regions compared");
}

/// The T.803 files whose components all share one sampling: `p0_02` and
/// `p1_01` (gray, 2x1, `p1_01` at origin (5, 128) with tiles at (1, 101)),
/// `p0_10` (RGB, 4x4, four tiles), and their HTJ2K counterparts.
const T803_SHARED_SAMPLING: &[&str] = &[
    "files/codestreams_profile0/p0_02.j2k",
    "files/codestreams_profile1/p1_01.j2k",
    "files/codestreams_profile0/p0_10.j2k",
    "files/htj2k_bsets_profile0/p0_02_bset/ds0_ht_02_b11.j2k",
    "files/htj2k_bsets_profile0/p0_02_bset/ds0_ht_02_b12.j2k",
    "files/htj2k_bsets_profile0/p0_10_bset/ds0_ht_10_b11.j2k",
    "files/htj2k_bsets_profile1/p1_01_bset/ds1_ht_01_b11.j2k",
    "files/htj2k_bsets_profile1/p1_01_bset/ds1_ht_01_b12.j2k",
];

/// Region decodes of the T.803 files above, at zero to three levels of
/// reduction, write the samples of the whole-image decode at that reduction
/// and, for the classic files, `OpenJPEG`'s region samples.
#[test]
fn t803_shared_sampling_regions_match_openjpeg() {
    let Some(corpus) = std::env::var_os("J2K_T803_CORPUS").map(PathBuf::from) else {
        eprintln!("J2K_T803_CORPUS is unset; skipping the T.803 shared-sampling regions");
        return;
    };
    let mut failures = Vec::new();
    let mut compared = 0;
    for name in T803_SHARED_SAMPLING {
        let bytes =
            std::fs::read(corpus.join(name)).unwrap_or_else(|error| panic!("{name}: {error}"));
        let size = J2kDecoder::new(&bytes).expect("decoder").info().dimensions;
        for roi in regions(size) {
            for levels in 0..=3 {
                let case = Case {
                    label: format!("{name} {roi:?} levels={levels}"),
                    bytes: &bytes,
                    ht: name.contains("htj2k"),
                    roi,
                    levels,
                };
                compared += usize::from(check(&case, &mut failures) == Compared::Samples);
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    eprintln!("compared {compared} T.803 regions with OpenJPEG");
    assert!(compared > 60, "{compared} regions compared");
}
