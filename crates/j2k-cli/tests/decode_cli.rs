// SPDX-License-Identifier: MIT OR Apache-2.0

//! The `opj_decompress`-compatible decoder, run as `j2k decode` and through
//! an `opj_decompress` symlink. References are in-repo fixtures, including
//! the reference decoder's own reduced decodes; `opj_decompress` itself is
//! not needed.

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

use j2k_test_support::{OPENJPEG_ORIGIN_23X17_AT_3_5, ORIGIN_REDUCED_RGB, ORIGIN_SOURCE_23X17_RGB};

const OPENJPH: &str = "../j2k-test-support/fixtures/htj2k/openjph_batch";

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("j2k-cli-decode-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create test dir");
    dir
}

/// `opj_decompress` in `dir`: a symlink to the j2k binary, or on Windows,
/// where symlinks need a privilege, a copy of it named `opj_decompress.exe`.
/// The binary recognizes either by its file stem.
#[cfg(unix)]
fn opj_link(dir: &Path) -> PathBuf {
    let link = dir.join("opj_decompress");
    std::os::unix::fs::symlink(env!("CARGO_BIN_EXE_j2k"), &link).expect("link opj_decompress");
    link
}

#[cfg(not(unix))]
fn opj_link(dir: &Path) -> PathBuf {
    let copy = dir.join(format!("opj_decompress{}", std::env::consts::EXE_SUFFIX));
    fs::copy(env!("CARGO_BIN_EXE_j2k"), &copy).expect("copy opj_decompress");
    copy
}

fn run(program: &Path, args: &[&str]) -> Output {
    Command::new(program).args(args).output().expect("run")
}

fn j2k(args: &[&str]) -> Output {
    let mut all = vec!["decode"];
    all.extend_from_slice(args);
    run(Path::new(env!("CARGO_BIN_EXE_j2k")), &all)
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn origin_fixture(dir: &Path) -> PathBuf {
    // No extension: Cantaloupe passes source-cache paths as they are.
    let path = dir.join("origin-image");
    fs::write(&path, OPENJPEG_ORIGIN_23X17_AT_3_5).expect("write fixture");
    path
}

fn rgb(path: &Path) -> (u32, u32, Vec<u8>) {
    let image = image::open(path).expect("read output").to_rgb8();
    (image.width(), image.height(), image.into_raw())
}

/// Rows `y0..y0+h` and columns `x0..x0+w` of a packed RGB image `width` wide.
fn crop(samples: &[u8], width: u32, (x0, y0, w, h): (u32, u32, u32, u32)) -> Vec<u8> {
    samples
        .chunks_exact(width as usize * 3)
        .skip(y0 as usize)
        .take(h as usize)
        .flat_map(|row| &row[x0 as usize * 3..(x0 + w) as usize * 3])
        .copied()
        .collect()
}

#[test]
fn the_opj_decompress_link_decodes_like_openjpeg() {
    let dir = temp_dir("link");
    let opj = opj_link(&dir);
    let input = origin_fixture(&dir);
    let input = input.to_str().expect("utf-8 path");
    for format in ["bmp", "png", "ppm", "tif"] {
        let output = dir.join(format!("full.{format}"));
        let result = run(
            &opj,
            &["-quiet", "-i", input, "-o", output.to_str().expect("path")],
        );
        assert!(
            result.status.success(),
            "{format}: {}",
            text(&result.stderr)
        );
        assert!(
            result.stdout.is_empty() && result.stderr.is_empty(),
            "{format}"
        );
        assert_eq!(
            rgb(&output),
            (23, 17, ORIGIN_SOURCE_23X17_RGB.to_vec()),
            "{format}"
        );
    }
    // OpenJPEG's own reduced decodes, at every reduction.
    for (levels, ((width, height), reference)) in (1..).zip(ORIGIN_REDUCED_RGB) {
        let output = dir.join(format!("r{levels}.bmp"));
        let levels = levels.to_string();
        let result = run(
            &opj,
            &[
                "-quiet",
                "-i",
                input,
                "-r",
                &levels,
                "-o",
                output.to_str().expect("path"),
            ],
        );
        assert!(
            result.status.success(),
            "-r {levels}: {}",
            text(&result.stderr)
        );
        assert_eq!(
            rgb(&output),
            (width, height, reference.to_vec()),
            "-r {levels}"
        );
    }
}

#[test]
fn decode_areas_use_reference_grid_coordinates_and_t800_reduction() {
    let dir = temp_dir("area");
    let input = origin_fixture(&dir);
    let input = input.to_str().expect("utf-8 path");
    // The image occupies x 3..26 and y 5..22 of the reference grid.
    let output = dir.join("area.ppm");
    let result = j2k(&[
        "-quiet",
        "-i",
        input,
        "-d",
        "4,6,20,15",
        "-o",
        output.to_str().expect("path"),
    ]);
    assert!(result.status.success(), "{}", text(&result.stderr));
    assert_eq!(
        rgb(&output),
        (16, 9, crop(ORIGIN_SOURCE_23X17_RGB, 23, (1, 1, 16, 9)))
    );
    // At reduction r the area keeps [ceil(x0 / 2^r), ceil(x1 / 2^r)) of the
    // reduced grid, whose image starts at ceil(origin / 2^r).
    for (levels, ((width, _), reference)) in (1_u32..).zip(ORIGIN_REDUCED_RGB) {
        let scale = 1 << levels;
        let (x, y) = (
            4_u32.div_ceil(scale) - 3_u32.div_ceil(scale),
            6_u32.div_ceil(scale) - 5_u32.div_ceil(scale),
        );
        let (w, h) = (
            20_u32.div_ceil(scale) - 4_u32.div_ceil(scale),
            15_u32.div_ceil(scale) - 6_u32.div_ceil(scale),
        );
        let output = dir.join(format!("area-r{levels}.png"));
        let result = j2k(&[
            "-quiet",
            "-i",
            input,
            "-d",
            "4,6,20,15",
            "-r",
            &levels.to_string(),
            "-o",
            output.to_str().expect("path"),
        ]);
        assert!(result.status.success(), "{}", text(&result.stderr));
        assert_eq!(
            rgb(&output),
            (w, h, crop(reference, width, (x, y, w, h))),
            "-r {levels}"
        );
    }
    // Coordinates before the origin or past the extent are clamped with a warning.
    let output = dir.join("clamped.bmp");
    let result = j2k(&[
        "-i",
        input,
        "-d",
        "0,0,99,99",
        "-o",
        output.to_str().expect("path"),
    ]);
    assert!(result.status.success(), "{}", text(&result.stderr));
    assert!(text(&result.stderr).contains("warning: the decoded area starts at x=0"));
    assert_eq!(rgb(&output), (23, 17, ORIGIN_SOURCE_23X17_RGB.to_vec()));
}

#[test]
fn deep_and_signed_samples_keep_their_precision() {
    let dir = temp_dir("deep");
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join(OPENJPH);
    for (name, signed) in [("gray_u12_53", false), ("gray_s12_53", true)] {
        let input = fixtures.join(format!("{name}.j2c"));
        let oracle = fs::read(fixtures.join(format!("{name}.oracle.raw"))).expect("oracle");
        let expected = oracle
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| {
                let value = i32::from(u16::from_le_bytes(pair));
                if signed {
                    (value << 16 >> 16) + 2048
                } else {
                    value
                }
            })
            .collect::<Vec<_>>();
        let input = input.to_str().expect("path");
        let pgm = dir.join(format!("{name}.pgm"));
        let result = j2k(&["-quiet", "-i", input, "-o", pgm.to_str().expect("path")]);
        assert!(result.status.success(), "{name}: {}", text(&result.stderr));
        let bytes = fs::read(&pgm).expect("pgm");
        assert!(text(&bytes[..16]).contains("4095"), "{name}: maxval");
        let samples = bytes[bytes.len() - expected.len() * 2..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| i32::from(u16::from_be_bytes(pair)))
            .collect::<Vec<_>>();
        assert_eq!(samples, expected, "{name}: PGM keeps 12-bit samples");
        let png = dir.join(format!("{name}.png"));
        let result = j2k(&["-quiet", "-i", input, "-o", png.to_str().expect("path")]);
        assert!(result.status.success(), "{name}: {}", text(&result.stderr));
        let image = image::open(&png).expect("png").to_luma16().into_raw();
        // OpenJPEG scales unsigned samples by 65535 / 4095 and signed ones by
        // 2^15 / 2^11 before offsetting them by 2^15.
        let scaled = expected
            .iter()
            .map(|&v| u16::try_from(if signed { v * 16 } else { v * 65535 / 4095 }).expect("u16"));
        assert_eq!(
            image,
            scaled.collect::<Vec<_>>(),
            "{name}: PNG scales 12 bits to 16"
        );
        let tif = dir.join(format!("{name}.tif"));
        let result = j2k(&["-quiet", "-i", input, "-o", tif.to_str().expect("path")]);
        assert!(result.status.success(), "{name}: {}", text(&result.stderr));
        let image = image::open(&tif).expect("tif").to_luma16().into_raw();
        let raw = expected.iter().map(|&v| u16::try_from(v).expect("u16"));
        assert_eq!(
            image,
            raw.collect::<Vec<_>>(),
            "{name}: TIFF keeps 12-bit samples"
        );
    }
}

#[test]
fn signed_8_bit_samples_keep_their_values() {
    let dir = temp_dir("signed8");
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join(OPENJPH);
    let input = fixtures.join("gray_s8_53.j2c");
    let input = input.to_str().expect("path");
    let gray = |path: &Path| {
        let image = image::open(path).expect("pgm").to_luma8();
        (image.width(), image.height(), image.into_raw())
    };
    // OpenJPEG's PGM offsets signed gray samples by 2^(precision - 1).
    let oracle = fs::read(fixtures.join("gray_s8_53.oracle.raw")).expect("oracle");
    let expected = oracle
        .iter()
        .map(|&byte| u8::try_from(i16::from(i8::from_le_bytes([byte])) + 128).expect("u8"))
        .collect::<Vec<_>>();
    let full = dir.join("full.pgm");
    let result = j2k(&["-quiet", "-i", input, "-o", full.to_str().expect("path")]);
    assert!(result.status.success(), "{}", text(&result.stderr));
    assert_eq!(gray(&full), (19, 13, expected));
    // A reduced area is the matching part of the reduced image: x [1, 5) and
    // y [1, 4) of the 10x7 image at -r 1.
    let reduced = dir.join("r1.pgm");
    let result = j2k(&[
        "-quiet",
        "-i",
        input,
        "-r",
        "1",
        "-o",
        reduced.to_str().expect("path"),
    ]);
    assert!(result.status.success(), "{}", text(&result.stderr));
    let (width, height, samples) = gray(&reduced);
    assert_eq!((width, height), (10, 7));
    let area = dir.join("r1-area.pgm");
    let result = j2k(&[
        "-quiet",
        "-i",
        input,
        "-d",
        "2,2,9,7",
        "-r",
        "1",
        "-o",
        area.to_str().expect("path"),
    ]);
    assert!(result.status.success(), "{}", text(&result.stderr));
    let window = samples
        .as_chunks::<10>()
        .0
        .iter()
        .skip(1)
        .take(3)
        .flat_map(|row| &row[1..5])
        .copied()
        .collect::<Vec<_>>();
    assert_eq!(gray(&area), (4, 3, window));
}

/// A lossless image of `components` components of `bits` bits that all
/// share `sampling`, and its samples on the grid those components lie on,
/// interleaved.
fn shared_sampling_image(
    components: usize,
    sampling: (u8, u8),
    size: (u32, u32),
    (bits, signed): (u8, bool),
) -> (Vec<u8>, Vec<i32>) {
    let grid = (
        size.0.div_ceil(u32::from(sampling.0)),
        size.1.div_ceil(u32::from(sampling.1)),
    );
    let count = grid.0 * grid.1;
    let value = |index: u32, component: usize| {
        let component = u32::try_from(component).expect("component");
        let unsigned = (index * 37 + component * 91 + index / grid.0 * 11) % (1 << bits);
        i32::try_from(unsigned).expect("sample") - if signed { 1 << (bits - 1) } else { 0 }
    };
    let data = (0..components)
        .map(|component| {
            (0..count)
                .flat_map(|index| {
                    let bytes = value(index, component).to_le_bytes();
                    bytes[..if bits > 8 { 2 } else { 1 }].to_vec()
                })
                .collect::<Vec<u8>>()
        })
        .collect::<Vec<_>>();
    let planes = data
        .iter()
        .map(|data| j2k::J2kLosslessComponentPlane {
            data,
            x_rsiz: sampling.0,
            y_rsiz: sampling.1,
        })
        .collect::<Vec<_>>();
    let samples = j2k::J2kLosslessComponentSamples::new(&planes, size.0, size.1, bits, signed)
        .expect("component samples");
    let options = j2k::J2kLosslessEncodeOptions::default()
        .with_cpu_only_backend()
        .with_max_decomposition_levels(Some(2));
    let codestream = j2k::encode_j2k_lossless_components(samples, &options)
        .expect("encode shared-sampling image")
        .codestream;
    let interleaved = (0..count)
        .flat_map(|index| (0..components).map(move |component| value(index, component)))
        .collect();
    (codestream, interleaved)
}

/// The width, height, maximum value and samples of a binary PGM or PPM, or
/// of the PAM the command writes for colour deeper than 8 bits.
fn pnm(path: &Path) -> (u32, u32, u32, Vec<i32>) {
    let bytes = fs::read(path).expect("read PNM");
    let number = |field: &str| field.parse::<u32>().expect("PNM header number");
    let (width, height, maximum, body) = if bytes.starts_with(b"P7") {
        let end = bytes
            .windows(7)
            .position(|window| window == b"ENDHDR\n")
            .expect("PAM header end");
        let header = text(&bytes[..end]);
        let field = |name: &str| {
            let line = header
                .lines()
                .find(|line| line.starts_with(name))
                .unwrap_or_else(|| panic!("PAM {name}"));
            number(line[name.len()..].trim())
        };
        (
            field("WIDTH"),
            field("HEIGHT"),
            field("MAXVAL"),
            &bytes[end + 7..],
        )
    } else {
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
            fields.push(text(&bytes[at..end]));
            at = end;
        }
        assert!(fields[0] == "P5" || fields[0] == "P6", "{}", fields[0]);
        (
            number(&fields[1]),
            number(&fields[2]),
            number(&fields[3]),
            &bytes[at + 1..],
        )
    };
    let samples = if maximum > 255 {
        body.as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| i32::from(u16::from_be_bytes(pair)))
            .collect()
    } else {
        body.iter().copied().map(i32::from).collect()
    };
    (width, height, maximum, samples)
}

/// Rows `y0..y1` and columns `x0..x1` of interleaved samples `width` wide.
fn window(
    samples: &[i32],
    width: u32,
    channels: usize,
    (x0, y0, x1, y1): (u32, u32, u32, u32),
) -> Vec<i32> {
    samples
        .chunks_exact(width as usize * channels)
        .skip(y0 as usize)
        .take((y1 - y0) as usize)
        .flat_map(|row| &row[x0 as usize * channels..x1 as usize * channels])
        .copied()
        .collect()
}

/// Images whose components all share one sampling are written as
/// `opj_decompress` writes them without `-upsample`: on the grid those
/// components lie on, at their own precision. `-d` keeps the component
/// samples the area holds, `[ceil(x0 / XRsiz), ceil(x1 / XRsiz))` across and
/// likewise down, and with `-r` the matching part of the reduced grid. Such
/// images were refused.
#[test]
fn images_whose_components_share_one_sampling_are_written_on_their_grid() {
    let dir = temp_dir("shared-sampling");
    // Large enough that the encoder gives every component grid a
    // resolution level to discard.
    let size = (141_u32, 99_u32);
    // 8-bit and 12-bit samples take the packed decode; 5-bit and signed
    // 8-bit samples take the component planes.
    for (name, components, sampling, depth) in [
        ("gray8", 1, (2_u8, 1_u8), (8_u8, false)),
        ("rgb8", 3, (2, 2), (8, false)),
        ("gray12", 1, (2, 2), (12, false)),
        ("rgb12", 3, (1, 2), (12, false)),
        ("gray5", 1, (2, 2), (5, false)),
        ("gray8s", 1, (3, 2), (8, true)),
    ] {
        let (codestream, source) = shared_sampling_image(components, sampling, size, depth);
        let (bits, signed) = depth;
        // OpenJPEG's PNM offsets signed samples by 2^(precision - 1).
        let offset = if signed { 1 << (bits - 1) } else { 0 };
        let source = source
            .iter()
            .map(|sample| sample + offset)
            .collect::<Vec<_>>();
        let input = dir.join(format!("{name}.j2k"));
        fs::write(&input, &codestream).expect("write codestream");
        let input = input.to_str().expect("path");
        let extension = if components == 1 { "pgm" } else { "ppm" };
        let decode = |label: &str, options: &[&str]| {
            let output = dir.join(format!("{name}-{label}.{extension}"));
            let mut args = vec!["-quiet", "-i", input];
            args.extend_from_slice(options);
            args.extend_from_slice(&["-o", output.to_str().expect("path")]);
            let result = j2k(&args);
            assert!(
                result.status.success(),
                "{name} {label}: {}",
                text(&result.stderr)
            );
            pnm(&output)
        };
        let steps = (u32::from(sampling.0), u32::from(sampling.1));
        let grid = (size.0.div_ceil(steps.0), size.1.div_ceil(steps.1));

        let (width, height, maximum, full) = decode("full", &[]);
        assert_eq!((width, height), grid, "{name}");
        assert_eq!(maximum, (1 << bits) - 1, "{name}: native precision");
        assert_eq!(full, source, "{name}");

        // The area x [3, 94) and y [2, 71) of the image.
        let held = (
            3_u32.div_ceil(steps.0),
            2_u32.div_ceil(steps.1),
            94_u32.div_ceil(steps.0),
            71_u32.div_ceil(steps.1),
        );
        let (width, height, _, area) = decode("area", &["-d", "3,2,94,71"]);
        assert_eq!(
            (width, height),
            (held.2 - held.0, held.3 - held.1),
            "{name}"
        );
        assert_eq!(area, window(&source, grid.0, components, held), "{name}");

        let (width, height, maximum, reduced) = decode("r1", &["-r", "1"]);
        let reduced_grid = (grid.0.div_ceil(2), grid.1.div_ceil(2));
        assert_eq!((width, height), reduced_grid, "{name}");
        assert_eq!(maximum, (1 << bits) - 1, "{name}");
        let held = (
            3_u32.div_ceil(steps.0 * 2),
            2_u32.div_ceil(steps.1 * 2),
            94_u32.div_ceil(steps.0 * 2),
            71_u32.div_ceil(steps.1 * 2),
        );
        let (width, height, _, area) = decode("r1-area", &["-d", "3,2,94,71", "-r", "1"]);
        assert_eq!(
            (width, height),
            (held.2 - held.0, held.3 - held.1),
            "{name}"
        );
        assert_eq!(
            area,
            window(&reduced, reduced_grid.0, components, held),
            "{name}"
        );
    }
}

/// Image servers name `/dev/stdout` as the output file, which only Unix has.
#[cfg(unix)]
#[test]
fn an_output_linked_to_stdout_carries_only_the_image() {
    use std::process::Stdio;

    let dir = temp_dir("stdout");
    let opj = opj_link(&dir);
    let input = origin_fixture(&dir);
    let link = dir.join("out.bmp");
    std::os::unix::fs::symlink("/dev/stdout", &link).expect("link stdout");
    for quiet in [true, false] {
        let mut command = Command::new(&opj);
        if quiet {
            command.arg("-quiet");
        }
        let result = command
            .args([
                "-i",
                input.to_str().expect("path"),
                "-d",
                "4,6,20,15",
                "-r",
                "1",
                "-o",
            ])
            .arg(&link)
            .stdout(Stdio::piped())
            .output()
            .expect("run");
        assert!(result.status.success(), "{}", text(&result.stderr));
        let image = image::load_from_memory_with_format(&result.stdout, image::ImageFormat::Bmp)
            .expect("stdout is one BMP");
        assert_eq!((image.width(), image.height()), (8, 5));
        assert_eq!(result.stderr.is_empty(), quiet, "{}", text(&result.stderr));
    }
}

#[test]
fn threads_and_force_rgb_do_not_change_samples() {
    let dir = temp_dir("options");
    let input = origin_fixture(&dir);
    let input = input.to_str().expect("path");
    let reference = dir.join("one.ppm");
    assert!(j2k(&[
        "-quiet",
        "-i",
        input,
        "-o",
        reference.to_str().expect("path")
    ])
    .status
    .success());
    for threads in ["1", "3", "ALL_CPUS"] {
        let output = dir.join(format!("t{threads}.ppm"));
        let result = j2k(&[
            "-quiet",
            "-threads",
            threads,
            "-i",
            input,
            "-o",
            output.to_str().expect("path"),
        ]);
        assert!(result.status.success(), "{}", text(&result.stderr));
        assert_eq!(
            fs::read(&output).expect("out"),
            fs::read(&reference).expect("ref")
        );
    }
    let gray = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(OPENJPH)
        .join("gray_u8_53.j2c");
    let output = dir.join("gray.ppm");
    let result = j2k(&[
        "-quiet",
        "-force-rgb",
        "-i",
        gray.to_str().expect("path"),
        "-o",
        output.to_str().expect("path"),
    ]);
    assert!(result.status.success(), "{}", text(&result.stderr));
    let image = image::open(&output).expect("ppm");
    assert_eq!(image.color(), image::ColorType::Rgb8);
    let pixels = image.to_rgb8().into_raw();
    assert!(pixels
        .as_chunks::<3>()
        .0
        .iter()
        .all(|pixel| pixel[0] == pixel[1] && pixel[1] == pixel[2]));
}

/// The header fits in memory. Its 2^62-byte sample buffer cannot.
#[cfg(target_pointer_width = "64")]
#[test]
fn unallocatable_output_is_a_cli_error() {
    let dir = temp_dir("allocation");
    let opj = opj_link(&dir);
    let samples = j2k::J2kLosslessSamples::new(&[7], 1, 1, 1, 8, false).expect("samples");
    let mut stream = j2k::encode_j2k_lossless(samples, &j2k::J2kLosslessEncodeOptions::default())
        .expect("one-pixel image")
        .codestream;
    // SIZ image and tile dimensions. No pixel data is needed for this check.
    assert_eq!(stream[..4], [0xFF, 0x4F, 0xFF, 0x51]);
    for offset in [8, 12, 24, 28] {
        stream[offset..offset + 4].copy_from_slice(&(1_u32 << 31).to_be_bytes());
    }
    let input = dir.join("large.j2k");
    fs::write(&input, stream).expect("write header");
    let out = dir.join("large.pgm");
    let args = [
        "-i",
        input.to_str().expect("input"),
        "-o",
        out.to_str().expect("output"),
    ];
    for result in [j2k(&args), run(&opj, &args)] {
        let diagnostic = text(&result.stderr);
        assert_eq!(result.status.code(), Some(1), "{diagnostic}");
        assert!(diagnostic.contains("could not allocate"), "{diagnostic}");
        assert!(!out.exists());
    }
}

#[test]
fn failures_exit_nonzero_with_opj_decompress_messages() {
    let dir = temp_dir("errors");
    let opj = opj_link(&dir);
    let input = origin_fixture(&dir);
    let input = input.to_str().expect("path");
    let junk = dir.join("junk.jp2");
    fs::write(&junk, b"not a JPEG 2000 file at all").expect("junk");
    let deep = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../j2k-test-support/fixtures/openjpeg_origin/gray29_23x17_origin_3_3.j2k");
    let out = dir.join("out.png");
    let out = out.to_str().expect("path");
    for (args, needle) in [
        (vec![], "Required parameters are missing"),
        (
            vec!["-i", junk.to_str().expect("path"), "-o", out],
            "Unknown input file format",
        ),
        (
            vec!["-i", "/nonexistent/image.jp2", "-o", out],
            "infile cannot be read",
        ),
        (
            vec!["-i", input, "-o", out, "-r", "4"],
            "reduce factor 4 exceeds",
        ),
        (
            vec!["-i", input, "-o", out, "-d", "40,40,50,50"],
            "after the image area",
        ),
        (vec!["-i", input, "-o", out, "-l", "1"], "-l 1"),
        (vec!["-i", input, "-o", out, "-t", "0"], "-t"),
        (vec!["-i", input, "-o", out, "-c", "0"], "-c"),
        (vec!["-i", input, "-o", out, "-upsample"], "-upsample"),
        (
            vec!["-i", input, "-o", out, "-allow-partial"],
            "-allow-partial",
        ),
        (vec!["-i", input, "-o", "out.raw"], ".raw"),
        (
            vec!["-i", deep.to_str().expect("path"), "-o", out],
            "precision 29 is larger than 16",
        ),
    ] {
        let result = run(&opj, &args);
        assert_eq!(
            result.status.code(),
            Some(1),
            "{args:?}: {}",
            text(&result.stderr)
        );
        assert!(
            text(&result.stderr).contains(needle),
            "{args:?}: {}",
            text(&result.stderr)
        );
        assert!(result.stdout.is_empty(), "{args:?}");
    }
    assert!(!Path::new(out).exists(), "no output after failures");
    // j2k decode keeps j2k's contract: 2 for arguments, 1 at run time.
    assert_eq!(
        j2k(&["-i", input, "-o", out, "-t", "0"]).status.code(),
        Some(2)
    );
    assert_eq!(
        j2k(&["-i", input, "-o", out, "-r", "4"]).status.code(),
        Some(1)
    );
}

#[test]
fn help_follows_each_contract() {
    let dir = temp_dir("help");
    let opj = opj_link(&dir);
    let result = run(&opj, &["-h"]);
    assert_eq!(result.status.code(), Some(1), "opj_decompress -h exits 1");
    let help = text(&result.stdout);
    assert!(
        help.contains("-i <file>") && help.contains("-threads"),
        "{help}"
    );
    // Cantaloupe reads a "vX.Y.Z" from this output and stops passing -quiet below 2.2.
    assert!(!help.contains(" v0") && !help.contains(" v1"), "{help}");
    let result = j2k(&["-h"]);
    assert_eq!(result.status.code(), Some(0));
    assert!(result.stdout.is_empty() && text(&result.stderr).contains("-d <x0,y0,x1,y1>"));
}
