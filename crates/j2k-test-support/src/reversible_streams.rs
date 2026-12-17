// SPDX-License-Identifier: MIT OR Apache-2.0

//! Reversible JPEG 2000 codestreams whose 5/3 and colour transforms may
//! compute values past 2^24, which `f32` doesn't hold exactly.
//!
//! The byte edits change a codestream's main header so that the decoder
//! reads the same code-block bits as larger coefficients: raised
//! no-quantization exponents (QCD, or a QCC for one component) or an RGN
//! maxshift. The constructed stream codes coefficients whose `f32` inverse
//! transform differs from the integer one at one sample. Codestreams are raw
//! (`SOC` first) with their QCD in the main header.

/// The offset and length of the main header's QCD marker segment.
///
/// # Panics
/// Panics when the main header holds no QCD.
pub fn qcd_segment(bytes: &[u8]) -> (usize, usize) {
    let mut at = 2;
    loop {
        let marker = u16::from_be_bytes([bytes[at], bytes[at + 1]]);
        assert_ne!(marker, 0xFF90, "QCD in the main header");
        let length = usize::from(u16::from_be_bytes([bytes[at + 2], bytes[at + 3]]));
        if marker == 0xFF5C {
            return (at, length);
        }
        at += 2 + length;
    }
}

/// The guard bits of the main header's QCD.
pub fn qcd_guard_bits(bytes: &[u8]) -> u8 {
    let (at, _) = qcd_segment(bytes);
    bytes[at + 4] >> 5
}

/// The most coded bit-planes a band of the main header's QCD signals: its
/// guard bits plus its largest no-quantization exponent, less one. An ROI
/// maxshift adds to it; HTJ2K code blocks hold at most 31.
///
/// # Panics
/// Panics when the QCD quantizes.
pub fn qcd_coded_bitplanes(bytes: &[u8]) -> u8 {
    let (at, length) = qcd_segment(bytes);
    assert_eq!(bytes[at + 4] & 0x1F, 0, "no quantization");
    let exponent = bytes[at + 5..at + 2 + length]
        .iter()
        .map(|byte| byte >> 3)
        .max()
        .expect("a band");
    qcd_guard_bits(bytes) + exponent - 1
}

/// `bytes` with the main header's no-quantization exponents changed by
/// `change`, which takes the band index and exponent.
///
/// # Panics
/// Panics when the QCD quantizes.
pub fn with_qcd_exponents(bytes: &[u8], change: impl Fn(usize, u8) -> u8) -> Vec<u8> {
    let mut bytes = bytes.to_vec();
    let (at, length) = qcd_segment(&bytes);
    assert_eq!(bytes[at + 4] & 0x1F, 0, "no quantization");
    for (band, byte) in bytes[at + 5..at + 2 + length].iter_mut().enumerate() {
        *byte = change(band, *byte >> 3) << 3;
    }
    bytes
}

/// `bytes` with a QCC after the QCD giving `component` the QCD's exponents
/// changed by `change`, which takes the band index and exponent.
///
/// # Panics
/// Panics when the QCC would not fit a marker segment.
pub fn with_component_exponents(
    bytes: &[u8],
    component: u8,
    change: impl Fn(usize, u8) -> u8,
) -> Vec<u8> {
    let (at, length) = qcd_segment(bytes);
    let qcd_body = &bytes[at + 4..at + 2 + length];
    let mut qcc = Vec::from([0xFF, 0x5D]);
    let qcc_length = u16::try_from(length + 1).expect("short marker");
    qcc.extend_from_slice(&qcc_length.to_be_bytes());
    qcc.push(component);
    qcc.push(qcd_body[0]);
    qcc.extend(
        qcd_body[1..]
            .iter()
            .enumerate()
            .map(|(band, byte)| change(band, byte >> 3) << 3),
    );
    let end = at + 2 + length;
    [&bytes[..end], &qcc, &bytes[end..]].concat()
}

/// `bytes` with an RGN after the QCD giving `component` an ROI maxshift of
/// `shift` bits. Codestreams of fewer than 257 components only.
pub fn with_roi_shift(bytes: &[u8], component: u8, shift: u8) -> Vec<u8> {
    let (at, length) = qcd_segment(bytes);
    let rgn = [0xFF, 0x5E, 0x00, 0x05, component, 0x00, shift];
    let end = at + 2 + length;
    [&bytes[..end], &rgn, &bytes[end..]].concat()
}

/// `bytes` with component `component` of its SIZ given `precision` bits,
/// unsigned, though its code blocks were coded for another.
///
/// # Panics
/// Panics when the SIZ doesn't follow the SOC.
pub fn with_component_precision(bytes: &[u8], component: usize, precision: u8) -> Vec<u8> {
    let mut bytes = bytes.to_vec();
    let siz = 2;
    assert_eq!(bytes[siz..siz + 2], [0xFF, 0x51], "SIZ follows SOC");
    bytes[siz + 40 + 3 * component] = precision - 1;
    bytes
}

/// Exponents with every band of a `levels`-level transform but its three
/// finest detail bands raised to `ceiling`.
///
/// With at most 24 bits under the guard bits, their coefficients stay
/// integers `f32` holds, but the coarse levels reconstruct samples near
/// 2^24, and the finest level's sums of those with its odd detail
/// coefficients pass it.
pub fn coarse_bands_raised(levels: u8, ceiling: u8) -> impl Fn(usize, u8) -> u8 {
    let coarse = 3 * usize::from(levels) - 2;
    move |band, exponent| if band < coarse { ceiling } else { exponent }
}

/// The exponent that gives `bytes`' QCD 24 magnitude bits.
pub fn exponent_of_24_bits(bytes: &[u8]) -> u8 {
    25 - qcd_guard_bits(bytes)
}

/// The largest coefficient of the lifting mismatch construction, 2^22 - 1.
const M: f32 = 4_194_303.0;

/// The full-image sample of [`lifting_mismatch_image`] whose `f32`
/// reconstruction differs, at (6, 6), and its half-size sample, at (3, 3):
/// the integer transforms give 32771, the `f32` ones 32772.
pub const LIFTING_MISMATCH_FULL_SAMPLE: (u32, u32) = (6, 6);
/// See [`LIFTING_MISMATCH_FULL_SAMPLE`].
pub const LIFTING_MISMATCH_HALF_SAMPLE: (u32, u32) = (3, 3);
/// The 16-bit sample the integer transforms give there.
pub const LIFTING_MISMATCH_EXACT: u16 = 32771;

/// Coefficients and encode options for the lifting mismatch fixture.
pub struct LiftingMismatchImage {
    pub precomputed: j2k_types::PrecomputedHtj2k53Image,
    pub levels: u8,
    pub guard_bits: u8,
    pub high_throughput: bool,
    pub mct: bool,
}

fn mismatch_level(width: u32, height: u32, mismatch: bool) -> j2k_types::J2kForwardDwt53Level {
    let (low_width, low_height) = (width.div_ceil(2), height.div_ceil(2));
    let (high_width, high_height) = (width / 2, height / 2);
    let mut hl = vec![0.0; (high_width * low_height) as usize];
    let mut lh = vec![0.0; (low_width * high_height) as usize];
    let mut hh = vec![0.0; (high_width * high_height) as usize];
    if mismatch {
        let high = high_width as usize;
        let low = low_width as usize;
        for row in [1, 2] {
            hl[row * high..row * high + 3].copy_from_slice(&[-M, M, -M]);
        }
        hh[high..high + 3].copy_from_slice(&[M, -M, M]);
        lh[low + 1..low + 3].copy_from_slice(&[-M, -M]);
    }
    j2k_types::J2kForwardDwt53Level {
        width,
        height,
        low_width,
        low_height,
        high_width,
        high_height,
        hl,
        lh,
        hh,
    }
}

fn mismatch_component(size: u32, mismatch: bool) -> j2k_types::PrecomputedHtj2k53Component {
    let low = size / 4;
    let mut ll = vec![0.0; (low * low) as usize];
    if mismatch {
        let width = low as usize;
        for (row, value) in [(1, 2_097_155.0), (2, 2_097_156.0)] {
            ll[row * width + 1] = value;
            ll[row * width + 2] = value;
        }
    }
    j2k_types::PrecomputedHtj2k53Component {
        x_rsiz: 1,
        y_rsiz: 1,
        dwt: j2k_types::J2kForwardDwt53Output {
            ll,
            ll_width: low,
            ll_height: low,
            levels: vec![
                mismatch_level(size / 2, size / 2, mismatch),
                mismatch_level(size, size, false),
            ],
        },
    }
}

/// A `size`-square 16-bit image of two 5/3 levels with 7 guard bits, whose
/// every coefficient is below 2^22, for the caller to encode.
///
/// Its coarser level holds coefficients whose rows-first inverse 5/3
/// transform puts 3 at (3, 3) in integers and 4 in `f32`, one rounding per
/// operation; its finer level is zero. `components` of 3 code the RCT, with
/// zero chroma, so each of R, G and B is the first component.
///
/// # Panics
/// Panics when `size` is not a multiple of 16.
pub fn lifting_mismatch_image(
    high_throughput: bool,
    size: u32,
    components: u16,
) -> LiftingMismatchImage {
    assert_eq!(size % 16, 0, "a multiple of 16");
    LiftingMismatchImage {
        precomputed: j2k_types::PrecomputedHtj2k53Image {
            width: size,
            height: size,
            bit_depth: 16,
            signed: false,
            components: (0..components)
                .map(|index| mismatch_component(size, index == 0))
                .collect(),
        },
        levels: 2,
        guard_bits: 7,
        high_throughput,
        mct: components == 3,
    }
}

/// [`lifting_mismatch_image`] encoded by `j2k_native`.
///
/// # Panics
/// Panics when `size` is not a multiple of 16 or the encode fails.
#[cfg(feature = "j2k-native-fixtures")]
pub fn lifting_mismatch_codestream(high_throughput: bool, size: u32, components: u16) -> Vec<u8> {
    use j2k_native::{
        encode_precomputed_htj2k_53_with_mct, encode_precomputed_j2k_53_with_mct, EncodeOptions,
    };

    let image = lifting_mismatch_image(high_throughput, size, components);
    let options = EncodeOptions {
        num_decomposition_levels: image.levels,
        reversible: true,
        use_ht_block_coding: image.high_throughput,
        use_mct: image.mct,
        guard_bits: image.guard_bits,
        validate_high_throughput_codestream: false,
        ..EncodeOptions::default()
    };
    if image.high_throughput {
        encode_precomputed_htj2k_53_with_mct(&image.precomputed, &options, image.mct)
    } else {
        encode_precomputed_j2k_53_with_mct(&image.precomputed, &options, image.mct)
    }
    .expect("encode the lifting mismatch construction")
}
