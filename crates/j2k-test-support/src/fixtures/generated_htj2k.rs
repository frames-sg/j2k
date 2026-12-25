// SPDX-License-Identifier: MIT OR Apache-2.0

fn htj2k_options(reversible: bool) -> j2k_native::EncodeOptions {
    j2k_native::EncodeOptions {
        reversible,
        num_decomposition_levels: 1,
        ..j2k_native::EncodeOptions::default()
    }
}

#[cfg(feature = "j2k-native-fixtures")]
fn encode_htj2k_fixture(
    pixels: &[u8],
    width: u32,
    height: u32,
    components: u8,
    reversible: bool,
) -> Vec<u8> {
    j2k_native::encode_htj2k(
        pixels,
        width,
        height,
        u16::from(components),
        8,
        false,
        &htj2k_options(reversible),
    )
    .expect("encode HTJ2K fixture")
}

#[cfg(feature = "j2k-native-fixtures")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Htj2kRgbaSampleProfile {
    U8Rct,
    U12,
    I16,
}

/// Alpha interpretation callers must encode in the surrounding JPH/JP2 `cdef` box.
#[cfg(feature = "j2k-native-fixtures")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Htj2kRgbaAlpha {
    Straight,
    /// Source samples remain unchanged.
    Premultiplied,
}

#[cfg(feature = "j2k-native-fixtures")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Htj2kRgbaSamples {
    U8(Vec<u8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
}

#[cfg(feature = "j2k-native-fixtures")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Htj2kRgbaFixture {
    pub encoded: Vec<u8>,
    pub samples: Htj2kRgbaSamples,
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub signed: bool,
    pub use_mct: bool,
    pub alpha: Htj2kRgbaAlpha,
}

/// The raw codestream cannot carry alpha semantics. Callers must wrap
/// `encoded` in JPH/JP2 with identity R, G, B channel definitions followed by
/// the requested whole-image alpha interpretation.
///
/// # Panics
///
/// Panics if the native encoder rejects the deterministic reversible fixture.
#[cfg(feature = "j2k-native-fixtures")]
pub fn generated_htj2k_rgba_fixture(
    profile: Htj2kRgbaSampleProfile,
    alpha: Htj2kRgbaAlpha,
) -> Htj2kRgbaFixture {
    const WIDTH: u32 = 8;
    const HEIGHT: u32 = 8;
    const COMPONENTS: u16 = 4;
    let sample_count = WIDTH as usize * HEIGHT as usize * usize::from(COMPONENTS);
    let (samples, pixels, bit_depth, signed, use_mct) = match profile {
        Htj2kRgbaSampleProfile::U8Rct => {
            let values = (0..sample_count)
                .map(|index| {
                    u8::try_from((index * 37 + index / 3) & 0xff)
                        .expect("masked RGBA fixture sample must fit u8")
                })
                .collect::<Vec<_>>();
            (Htj2kRgbaSamples::U8(values.clone()), values, 8, false, true)
        }
        Htj2kRgbaSampleProfile::U12 => {
            let values = (0..sample_count)
                .map(|index| {
                    let index = u32::try_from(index).expect("RGBA fixture index must fit u32");
                    u16::try_from((index * 977 + 31) & 0x0fff)
                        .expect("masked RGBA fixture sample must fit u16")
                })
                .collect::<Vec<_>>();
            let pixels = values
                .iter()
                .flat_map(|sample| sample.to_le_bytes())
                .collect();
            (Htj2kRgbaSamples::U16(values), pixels, 12, false, false)
        }
        Htj2kRgbaSampleProfile::I16 => {
            let values = (0..sample_count)
                .map(|index| {
                    let index = i32::try_from(index).expect("RGBA fixture index must fit i32");
                    i16::try_from((index * 113 + 19) % 20_001 - 10_000)
                        .expect("bounded RGBA fixture sample must fit i16")
                })
                .collect::<Vec<_>>();
            let pixels = values
                .iter()
                .flat_map(|sample| sample.to_le_bytes())
                .collect();
            (Htj2kRgbaSamples::I16(values), pixels, 16, true, false)
        }
    };
    let options = j2k_native::EncodeOptions {
        reversible: true,
        num_decomposition_levels: 2,
        use_mct,
        ..j2k_native::EncodeOptions::default()
    };
    let encoded = j2k_native::encode_htj2k(
        &pixels, WIDTH, HEIGHT, COMPONENTS, bit_depth, signed, &options,
    )
    .expect("encode shared HTJ2K RGBA fixture");
    Htj2kRgbaFixture {
        encoded,
        samples,
        width: WIDTH,
        height: HEIGHT,
        bit_depth,
        signed,
        use_mct,
        alpha,
    }
}

#[cfg(feature = "j2k-native-fixtures")]
pub fn htj2k_gray8_fixture(width: u32, height: u32) -> Vec<u8> {
    let pixels = (0..width * height)
        .map(|idx| (idx & 0xff) as u8)
        .collect::<Vec<_>>();
    encode_htj2k_fixture(&pixels, width, height, 1, true)
}

#[cfg(feature = "j2k-native-fixtures")]
pub fn htj2k_gray8_97_fixture(width: u32, height: u32) -> Vec<u8> {
    let pixels = (0..width * height)
        .map(|idx| ((idx * 11) & 0xff) as u8)
        .collect::<Vec<_>>();
    encode_htj2k_fixture(&pixels, width, height, 1, false)
}

#[cfg(feature = "j2k-native-fixtures")]
/// # Panics
///
/// Panics if the native encoder rejects the deterministic fixture input.
pub fn htj2k_gray8_large_fixture(width: u32, height: u32) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(width as usize * height as usize);
    for y in 0..height {
        for x in 0..width {
            pixels.push(((x * 3 + y * 5) & 0xff) as u8);
        }
    }
    let options = j2k_native::EncodeOptions {
        reversible: true,
        num_decomposition_levels: 3,
        code_block_width_exp: 0,
        code_block_height_exp: 0,
        ..j2k_native::EncodeOptions::default()
    };
    j2k_native::encode_htj2k(&pixels, width, height, 1, 8, false, &options)
        .expect("encode large HTJ2K grayscale fixture")
}

#[cfg(feature = "j2k-native-fixtures")]
pub fn htj2k_rgb8_fixture(width: u32, height: u32) -> Vec<u8> {
    htj2k_rgb8_fixture_with_pixels(width, height).0
}

#[cfg(feature = "j2k-native-fixtures")]
pub fn htj2k_rgb8_fixture_with_pixels(width: u32, height: u32) -> (Vec<u8>, Vec<u8>) {
    let pixels = (0u32..width * height * 3)
        .map(|idx| ((idx * 13 + idx / 3) & 0xff) as u8)
        .collect::<Vec<_>>();
    let codestream = encode_htj2k_fixture(&pixels, width, height, 3, true);
    (codestream, pixels)
}

#[cfg(feature = "j2k-native-fixtures")]
pub fn htj2k_rgb8_pattern_fixture(width: u32, height: u32, seed: u32) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(width as usize * height as usize * 3);
    for idx in 0..width * height {
        pixels.push(((idx * seed + idx / 3) & 0xff) as u8);
        pixels.push(((idx * (seed + 11) + 7) & 0xff) as u8);
        pixels.push(((idx * (seed + 23) + 19) & 0xff) as u8);
    }
    encode_htj2k_fixture(&pixels, width, height, 3, true)
}

#[cfg(feature = "j2k-native-fixtures")]
pub fn htj2k_rgb8_97_fixture(width: u32, height: u32) -> Vec<u8> {
    let pixels = (0u32..width * height * 3)
        .map(|idx| ((idx * 17 + idx / 5) & 0xff) as u8)
        .collect::<Vec<_>>();
    encode_htj2k_fixture(&pixels, width, height, 3, false)
}

#[cfg(feature = "j2k-native-fixtures")]
/// # Panics
///
/// Panics if the native encoder rejects the deterministic fixture input.
pub fn classic_j2k_gray8_fixture(width: u32, height: u32) -> Vec<u8> {
    let pixels = (0..width * height)
        .map(|idx| (idx & 0xff) as u8)
        .collect::<Vec<_>>();
    let options = j2k_native::EncodeOptions {
        reversible: true,
        num_decomposition_levels: 1,
        ..j2k_native::EncodeOptions::default()
    };
    j2k_native::encode(&pixels, width, height, 1, 8, false, &options)
        .expect("encode classic J2K grayscale fixture")
}

/// # Panics
///
/// Panics if the native encoder rejects the image.
#[cfg(feature = "j2k-native-fixtures")]
#[must_use]
pub fn shared_sampling_j2k_fixture(
    components: u16,
    sampling: (u8, u8),
    size: (u32, u32),
    use_ht_block_coding: bool,
) -> (Vec<u8>, Vec<u8>) {
    let grid = (
        size.0.div_ceil(u32::from(sampling.0)),
        size.1.div_ceil(u32::from(sampling.1)),
    );
    let samples = (0..u32::from(components))
        .map(|component| {
            (0..grid.0 * grid.1)
                .map(|index| {
                    u8::try_from((index * 37 + component * 91 + index / grid.0 * 11) % 256)
                        .expect("sample fits u8")
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let planes = samples
        .iter()
        .map(|data| j2k_native::EncodeTypedComponentPlane {
            data,
            x_rsiz: sampling.0,
            y_rsiz: sampling.1,
            bit_depth: 8,
            signed: false,
        })
        .collect::<Vec<_>>();
    let codestream = j2k_native::encode_typed_component_planes_53(
        &planes,
        size.0,
        size.1,
        &j2k_native::EncodeOptions {
            num_decomposition_levels: 2,
            use_mct: false,
            use_ht_block_coding,
            ..j2k_native::EncodeOptions::default()
        },
    )
    .expect("encode shared-sampling fixture");
    let pixels = (0..(grid.0 * grid.1) as usize)
        .flat_map(|index| samples.iter().map(move |plane| plane[index]))
        .collect();
    (codestream, pixels)
}
