// SPDX-License-Identifier: MIT OR Apache-2.0

//! `j2k decode`, the `opj_decompress`-compatible command, writes images
//! whose components all share one sampling other than `(1, 1)` as
//! `OpenJPEG` decodes them: on the grid those components lie on, at their
//! own precision, for the whole image, for a `-d` area and at a `-r`
//! reduction.
//!
//! The command is a binary of another package, so the test runs the one
//! `J2K_CLI` names and is skipped without it. With `J2K_T803_CORPUS` set to
//! the extracted corpus it also checks the T.803 files `p0_02`, `p1_01` and
//! `p0_10`:
//!
//! ```text
//! cargo build -p j2k-cli
//! J2K_CLI=target/debug/j2k J2K_T803_CORPUS=target/t803/corpus-<sha256> \
//!     cargo test -p j2k-compare --test opj_decompress_cli
//! ```

use std::{
    path::{Path, PathBuf},
    process::Command,
};

use j2k::J2kDecoder;
use j2k_compare::{openjpeg, ExternalDecodeColor, ExternalDecodeRequest};
use j2k_core::Rect;
use j2k_native::{EncodeOptions, EncodeTypedComponentPlane};

/// The `j2k` binary to run, when `J2K_CLI` names one.
fn cli() -> Option<PathBuf> {
    let Some(path) = std::env::var_os("J2K_CLI").map(PathBuf::from) else {
        eprintln!("J2K_CLI is unset; skipping the opj_decompress comparison");
        return None;
    };
    assert!(path.is_file(), "J2K_CLI names no file: {}", path.display());
    Some(path)
}

/// A lossless `size` image of `components` unsigned components of `bits`
/// bits that all share `sampling`, with two decomposition levels.
fn fixture(components: u16, sampling: (u8, u8), size: (u32, u32), bits: u8) -> Vec<u8> {
    let grid = (
        size.0.div_ceil(u32::from(sampling.0)),
        size.1.div_ceil(u32::from(sampling.1)),
    );
    let samples = (0..u32::from(components))
        .map(|component| {
            (0..grid.0 * grid.1)
                .flat_map(|index| {
                    let value = (index * 37 + component * 91 + index / grid.0 * 11) % (1 << bits);
                    value.to_le_bytes()[..if bits > 8 { 2 } else { 1 }].to_vec()
                })
                .collect::<Vec<u8>>()
        })
        .collect::<Vec<_>>();
    let planes = samples
        .iter()
        .map(|data| EncodeTypedComponentPlane {
            data,
            x_rsiz: sampling.0,
            y_rsiz: sampling.1,
            bit_depth: bits,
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
            ..EncodeOptions::default()
        },
    )
    .expect("encode shared-sampling fixture")
}

/// A binary PGM or PPM: its width, height, maximum value and samples.
struct Pnm {
    width: u32,
    height: u32,
    maximum: u32,
    samples: Vec<u32>,
}

fn read_pnm(path: &Path) -> Pnm {
    let bytes = std::fs::read(path).expect("read PNM");
    let mut fields = Vec::new();
    let mut at = 0;
    while fields.len() < 4 {
        while bytes[at].is_ascii_whitespace() {
            at += 1;
        }
        let end = at
            + bytes[at..]
                .iter()
                .position(u8::is_ascii_whitespace)
                .expect("PNM header field");
        fields.push(String::from_utf8_lossy(&bytes[at..end]).into_owned());
        at = end;
    }
    assert!(fields[0] == "P5" || fields[0] == "P6", "{}", fields[0]);
    let number = |field: &String| field.parse::<u32>().expect("PNM header number");
    let maximum = number(&fields[3]);
    let body = &bytes[at + 1..];
    let samples = if maximum > 255 {
        body.as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| u32::from(u16::from_be_bytes(pair)))
            .collect()
    } else {
        body.iter().copied().map(u32::from).collect()
    };
    Pnm {
        width: number(&fields[1]),
        height: number(&fields[2]),
        maximum,
        samples,
    }
}

/// One decode to compare: `roi` of the image (in image coordinates), or the
/// whole image, at `levels` of reduction.
#[derive(Clone, Copy)]
struct Request {
    roi: Option<Rect>,
    levels: u8,
}

/// What the command writes for `request` of the image in `input`.
fn run_cli(
    cli: &Path,
    input: &Path,
    gray: bool,
    request: Request,
    grid: j2k::J2kReferenceGrid,
) -> Pnm {
    let output = input.with_extension(if gray { "pgm" } else { "ppm" });
    let mut command = Command::new(cli);
    command.args(["decode", "-quiet", "-i"]).arg(input);
    if let Some(roi) = request.roi {
        // `-d` takes reference-grid coordinates.
        let (x0, y0) = (grid.image_origin.0 + roi.x, grid.image_origin.1 + roi.y);
        command.arg("-d");
        command.arg(format!("{x0},{y0},{},{}", x0 + roi.w, y0 + roi.h));
    }
    if request.levels > 0 {
        command.args(["-r", &request.levels.to_string()]);
    }
    let result = command.arg("-o").arg(&output).output().expect("run j2k");
    assert!(
        result.status.success(),
        "{}: {}",
        input.display(),
        String::from_utf8_lossy(&result.stderr)
    );
    read_pnm(&output)
}

/// `OpenJPEG`'s samples for `request`, as 8-bit gray or RGB, or as unscaled
/// 16-bit gray for deeper samples.
fn openjpeg_samples(
    bytes: &[u8],
    color: ExternalDecodeColor,
    request: Request,
    grid: j2k::J2kReferenceGrid,
) -> Vec<u32> {
    let decoded = openjpeg::decode_request(
        bytes,
        ExternalDecodeRequest {
            color,
            reduce: (request.levels > 0).then_some(u32::from(request.levels)),
            region: request.roi.map(|roi| Rect {
                x: grid.image_origin.0 + roi.x,
                y: grid.image_origin.1 + roi.y,
                ..roi
            }),
            threads: 1,
        },
    )
    .expect("OpenJPEG decode");
    if color == ExternalDecodeColor::Gray16 {
        decoded
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| u32::from(u16::from_ne_bytes(pair)))
            .collect()
    } else {
        decoded.into_iter().map(u32::from).collect()
    }
}

/// Compare the command's output for the image `bytes` (named `name`) with
/// `OpenJPEG`'s, for the whole image and two areas, at every reduction up to
/// `max_levels`. Returns the number of decodes compared.
fn compare(cli: &Path, dir: &Path, name: &str, bytes: &[u8], max_levels: u8) -> usize {
    let decoder = J2kDecoder::new(bytes).expect("decoder");
    let grid = decoder.reference_grid();
    let (width, height) = grid.image_size;
    let info = decoder.info();
    let (gray, bits) = (info.components == 1, info.bit_depth);
    let color = match (gray, bits > 8) {
        (true, false) => ExternalDecodeColor::Gray,
        (true, true) => ExternalDecodeColor::Gray16,
        (false, false) => ExternalDecodeColor::Rgb,
        (false, true) => panic!("{name}: no OpenJPEG comparison for deep colour"),
    };
    let channels = if gray { 1 } else { 3 };
    let input = dir.join(format!("{name}.j2k"));
    std::fs::write(&input, bytes).expect("write codestream");
    let areas = [
        None,
        Some(Rect {
            x: 1,
            y: 1,
            w: width - 2,
            h: height - 2,
        }),
        Some(Rect {
            x: width / 3,
            y: height / 4,
            w: width / 2,
            h: height / 2,
        }),
    ];
    let mut compared = 0;
    for levels in 0..=max_levels {
        for roi in areas {
            let request = Request { roi, levels };
            let label = format!("{name} {roi:?} at {levels}");
            let written = run_cli(cli, &input, gray, request, grid);
            // The area `opj_decompress -d` decodes, on the component grid.
            let area = grid
                .reduced_area(roi.unwrap_or(Rect::full((width, height))), levels)
                .expect("area");
            assert_eq!((written.width, written.height), (area.w, area.h), "{label}");
            assert_eq!(
                written.maximum,
                (1 << bits) - 1,
                "{label}: native precision"
            );
            assert_eq!(
                written.samples.len(),
                (area.w * area.h) as usize * channels,
                "{label}"
            );
            assert!(
                written.samples == openjpeg_samples(bytes, color, request, grid),
                "{label}: samples differ from OpenJPEG's"
            );
            compared += 1;
        }
    }
    compared
}

fn temp_dir(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("j2k-compare-opj-cli-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create test dir");
    dir
}

/// Generated gray and RGB images with (2, 1), (1, 2), (2, 2), (3, 2) and
/// (4, 4) sampling, at 8 bits and, for gray, 12 bits: the command writes
/// `OpenJPEG`'s samples at the image's own precision.
#[test]
fn shared_sampling_images_are_written_as_openjpeg_decodes_them() {
    let Some(cli) = cli() else {
        return;
    };
    let dir = temp_dir("generated");
    let mut compared = 0;
    for (components, sampling, size, bits) in [
        (1_u16, (2_u8, 1_u8), (46_u32, 34_u32), 8_u8),
        (1, (1, 2), (38, 44), 8),
        (1, (2, 2), (42, 42), 12),
        (1, (3, 2), (50, 30), 12),
        (3, (2, 2), (44, 38), 8),
        (3, (4, 4), (66, 60), 8),
    ] {
        let bytes = fixture(components, sampling, size, bits);
        let name = format!("c{components}-{}x{}-{bits}", sampling.0, sampling.1);
        compared += compare(&cli, &dir, &name, &bytes, 2);
    }
    assert_eq!(compared, 6 * 3 * 3);
}

/// The T.803 files whose components all share one sampling: `p0_02` and
/// `p1_01` (gray, 2x1; `p1_01` at origin (5, 128)) and `p0_10` (RGB, 4x4,
/// four tiles).
#[test]
fn t803_shared_sampling_files_are_written_as_openjpeg_decodes_them() {
    let Some(cli) = cli() else {
        return;
    };
    let Some(corpus) = std::env::var_os("J2K_T803_CORPUS").map(PathBuf::from) else {
        eprintln!("J2K_T803_CORPUS is unset; skipping the T.803 files");
        return;
    };
    let dir = temp_dir("t803");
    let mut compared = 0;
    for name in [
        "files/codestreams_profile0/p0_02.j2k",
        "files/codestreams_profile1/p1_01.j2k",
        "files/codestreams_profile0/p0_10.j2k",
    ] {
        let bytes =
            std::fs::read(corpus.join(name)).unwrap_or_else(|error| panic!("{name}: {error}"));
        let max_levels = J2kDecoder::new(&bytes)
            .expect("decoder")
            .max_reduction_levels()
            .expect("levels")
            .min(3);
        let stem = Path::new(name).file_stem().expect("stem").to_string_lossy();
        compared += compare(&cli, &dir, &stem, &bytes, max_levels);
    }
    eprintln!("compared {compared} T.803 decodes with OpenJPEG");
    assert!(compared >= 18, "{compared} decodes compared");
}
