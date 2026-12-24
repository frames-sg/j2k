// SPDX-License-Identifier: MIT OR Apache-2.0

//! Codestreams whose headers declare far more work than their bytes hold.
//!
//! A hundred header bytes can declare a thousand tiles of a million precincts
//! each, a thousand progressions over thousands of components, or a sampling
//! that covers a quarter of a megapixel with every sample. The decode must
//! do the work of the packets and the output it was asked for, not of what
//! the headers declare, and stop with a typed error where it cannot. Beside
//! each such codestream, ordinary ones with the same features (tiles decoded
//! below full resolution, tiles without data, progression changes, subsampled
//! components) must decode to the pixels they always did.

use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, Ordering};

use super::*;

/// A component's `(Ssiz, XRsiz, YRsiz)` in SIZ.
type SizComponent = (u8, u8, u8);

/// SIZ: a reference grid from `origin` to `grid`, tiles of `tile` anchored
/// at the grid's origin, and one `(Ssiz, XRsiz, YRsiz)` per component.
fn siz(
    grid: (u32, u32),
    origin: (u32, u32),
    tile: (u32, u32),
    components: &[SizComponent],
) -> Vec<u8> {
    let mut body = vec![0, 0];
    for value in [grid.0, grid.1, origin.0, origin.1, tile.0, tile.1, 0, 0] {
        body.extend_from_slice(&value.to_be_bytes());
    }
    body.extend_from_slice(&u16::try_from(components.len()).unwrap().to_be_bytes());
    for &component in components {
        body.extend_from_slice(&<[u8; 3]>::from(component));
    }
    marker(0x51, &body)
}

/// COD: LRCP, `layers` layers, no MCT, `levels` reversible 5/3 levels,
/// `2^(code_block + 2)` code-blocks, and `precincts`, one byte per resolution,
/// or the largest precincts when empty.
fn cod(layers: u16, levels: u8, code_block: u8, precincts: &[u8]) -> Vec<u8> {
    cod_with(layers, levels, code_block, precincts, false, false)
}

/// [`cod`] with a multi-component transform or the irreversible 9/7 wavelet.
fn cod_with(
    layers: u16,
    levels: u8,
    code_block: u8,
    precincts: &[u8],
    mct: bool,
    irreversible: bool,
) -> Vec<u8> {
    let mut body = vec![u8::from(!precincts.is_empty()), 0];
    body.extend_from_slice(&layers.to_be_bytes());
    body.extend_from_slice(&[
        u8::from(mct),
        levels,
        code_block,
        code_block,
        0,
        u8::from(!irreversible),
    ]);
    body.extend_from_slice(precincts);
    marker(0x52, &body)
}

/// QCD: no quantization, two guard bits, exponent 8 in every sub-band.
fn qcd(levels: u8) -> Vec<u8> {
    let mut body = vec![2 << 5];
    body.extend(core::iter::repeat_n(8 << 3, 1 + 3 * usize::from(levels)));
    marker(0x5c, &body)
}

/// QCD: scalar quantization derived from one step, two guard bits.
fn qcd_derived() -> Vec<u8> {
    let mut body = vec![(2 << 5) | 1];
    body.extend_from_slice(&((8_u16 << 11) | 0x100).to_be_bytes());
    marker(0x5c, &body)
}

/// POC markers holding `changes` progression changes between them, each over
/// every layer, resolution and component in LRCP order.
fn poc(changes: usize, layers: u16, levels: u8, components: u16) -> Vec<u8> {
    let mut change = vec![0];
    if components < 257 {
        change.push(0);
        change.extend_from_slice(&layers.to_be_bytes());
        change.extend_from_slice(&[levels + 1, u8::try_from(components).unwrap_or(0), 0]);
    } else {
        change.extend_from_slice(&0_u16.to_be_bytes());
        change.extend_from_slice(&layers.to_be_bytes());
        change.push(levels + 1);
        change.extend_from_slice(&components.to_be_bytes());
        change.push(0);
    }
    let per_marker = 65_533 / change.len();
    let mut markers = Vec::new();
    let mut left = changes;
    while left > 0 {
        let count = left.min(per_marker);
        markers.extend(marker(0x5f, &change.repeat(count)));
        left -= count;
    }
    markers
}

fn marker(code: u8, body: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0xff, code];
    bytes.extend_from_slice(&u16::try_from(body.len() + 2).unwrap().to_be_bytes());
    bytes.extend_from_slice(body);
    bytes
}

/// The only tile-part of tile `index`, holding `data`.
fn tile_part(index: u16, data: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0xff, 0x90, 0, 10];
    bytes.extend_from_slice(&index.to_be_bytes());
    bytes.extend_from_slice(&u32::try_from(14 + data.len()).unwrap().to_be_bytes());
    bytes.extend_from_slice(&[0, 1, 0xff, 0x93]);
    bytes.extend_from_slice(data);
    bytes
}

fn codestream(main_header: &[Vec<u8>], tile_parts: &[Vec<u8>]) -> Vec<u8> {
    let mut bytes = vec![0xff, 0x4f];
    for part in main_header.iter().chain(tile_parts) {
        bytes.extend_from_slice(part);
    }
    bytes.extend_from_slice(&[0xff, 0xd9]);
    bytes
}

fn serial_context<'a>() -> DecoderContext<'a> {
    let mut context = DecoderContext::default();
    context.set_cpu_decode_parallelism(CpuDecodeParallelism::Serial);
    context
}

fn noise(samples: usize, seed: u32) -> Vec<u8> {
    let mut state = seed;
    (0..samples)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 24) as u8
        })
        .collect()
}

// Tiles that declare more precincts than the decode has any use for.

const TILE_LEVELS: u8 = 12;
/// Samples of one tile at the resolution seven levels below the full one.
const TILE_THUMBNAIL: (u32, u32) = (16, 8);

/// A gray image of `tiles.0` x `tiles.1` tiles of 2048 x 1024 samples with
/// twelve decomposition levels, one-sample precincts in the lowest
/// resolution and two-sample ones above: about 700,000 precincts a tile,
/// with a code-block and two tag trees in each sub-band of each. `tile_data`
/// gives the bytes of each tile's only tile-part, or none for a tile without.
fn tiles_of_tiny_precincts(
    tiles: (u32, u32),
    tile_data: impl Fn(u16) -> Option<Vec<u8>>,
) -> Vec<u8> {
    let mut precincts = vec![0x11; usize::from(TILE_LEVELS) + 1];
    precincts[0] = 0x00;
    let main_header = [
        siz(
            (tiles.0 * 2048, tiles.1 * 1024),
            (0, 0),
            (2048, 1024),
            &[(7, 1, 1)],
        ),
        cod(1, TILE_LEVELS, 4, &precincts),
        qcd(TILE_LEVELS),
    ];
    let tile_parts: Vec<_> = (0..u16::try_from(tiles.0 * tiles.1).unwrap())
        .filter_map(|index| tile_data(index).map(|data| tile_part(index, &data)))
        .collect();
    codestream(&main_header, &tile_parts)
}

/// 130 bytes declare 1,024 tiles of 700,000 precincts each and hold no
/// packet: only the first tile has a tile-part, and it is empty. A decode at
/// a 512 x 256 thumbnail builds one precinct for each sub-band, whatever the
/// headers declare, and gives the samples of absent packets.
#[test]
fn thumbnail_of_tiles_without_packets_builds_few_precincts() {
    let bytes = tiles_of_tiny_precincts((32, 32), |index| (index == 0).then(Vec::new));
    assert_eq!(bytes.len(), 130);
    let settings = DecodeSettings {
        target_resolution: Some((256, 256)),
        ..DecodeSettings::default()
    };
    let image = Image::new(&bytes, &settings).expect("parse header");
    assert_eq!((image.width(), image.height()), (512, 256));

    let mut context = serial_context();
    let decoded = image
        .decode_native_with_context(&mut context)
        .expect("decode thumbnail");
    assert_eq!(decoded.data, vec![128; 512 * 256]);
    let counters = context.tile_decode_context.debug_counters;
    assert_eq!(counters.packet_headers, 0);
    let sub_bands = 1024 * (1 + 3 * usize::from(TILE_LEVELS));
    assert!(counters.built_precincts <= sub_bands);

    // The decode on the worker pool, and of the same samples as a region.
    assert_eq!(image.decode_native().expect("pooled").data, decoded.data);
    assert_eq!(
        image
            .decode_native_region((0, 0, 512, 256))
            .expect("region")
            .data,
        decoded.data
    );
}

/// With a byte of packet data in every tile, each tile's packets have to be
/// located among the precincts its headers declare. All tiles together are held
/// to a limit that grows with the codestream's bytes, and the decode ends with
/// a resource-limit error a few tiles in. One such tile alone is decoded.
#[test]
fn precincts_of_all_tiles_together_are_limited() {
    let decode = |bytes: &[u8]| {
        let image =
            Image::new_with_reduction(bytes, &DecodeSettings::default(), 7).expect("parse header");
        let mut context = serial_context();
        let result = image.decode_native_with_context(&mut context);
        let tiles = context
            .tile_decode_context
            .debug_counters
            .stored_coefficients
            / (TILE_THUMBNAIL.0 * TILE_THUMBNAIL.1) as usize;
        (result.map(|bitmap| bitmap.data), tiles)
    };

    let one = tiles_of_tiny_precincts((8, 1), |index| (index == 0).then(|| vec![0]));
    let (decoded, _) = decode(&one);
    assert_eq!(decoded.expect("one tile with data"), vec![128; 8 * 16 * 8]);

    let every = tiles_of_tiny_precincts((8, 1), |_| Some(vec![0]));
    let (decoded, tiles) = decode(&every);
    let error = decoded.expect_err("eight tiles spend the allowance");
    let DecodeError::AllocationTooLarge { requested, cap, .. } = error else {
        panic!("{error:?}");
    };
    assert!(requested > cap);
    assert!(cap >= 1 << 30);
    let (image, output) = (8 * 2048 * 1024, 8 * 16 * 8 * 16);
    assert!(cap <= (1 << 30) + every.len() * 1024 + image + output);
    assert_eq!(
        error.classify(),
        DecodeErrorClass::ResourceLimit {
            requested: Some(requested),
            cap: Some(cap),
        }
    );
    // The decode stopped at the tile that passed the allowance.
    assert!((1..8).contains(&tiles), "{tiles} tiles were built");
}

/// A tile-part with the index of its tile.
type IndexedTilePart<'a> = (u16, &'a [u8]);

/// The tile-parts of a codestream: the bytes before the first, each
/// tile-part with its tile index, and the bytes after the last.
fn split_tile_parts(bytes: &[u8]) -> (&[u8], Vec<IndexedTilePart<'_>>, &[u8]) {
    let first = bytes
        .windows(4)
        .position(|window| window == [0xff, 0x90, 0, 10])
        .expect("SOT");
    let mut parts = Vec::new();
    let mut position = first;
    while bytes[position..].starts_with(&[0xff, 0x90]) {
        let index = u16::from_be_bytes([bytes[position + 4], bytes[position + 5]]);
        let length = u32::from_be_bytes(bytes[position + 6..position + 10].try_into().unwrap());
        parts.push((index, &bytes[position..position + length as usize]));
        position += length as usize;
    }
    (&bytes[..first], parts, &bytes[position..])
}

/// Ordinary tiled images decode to the same samples whichever way the decode
/// finds the precincts it needs: at every resolution, a decode of the whole
/// image, serial or on the pool, gives what a region decode of the whole
/// image gives, and at full resolution the source.
#[test]
fn tiled_images_decode_alike_at_every_resolution() {
    const WIDTH: u32 = 96;
    const HEIGHT: u32 = 80;
    let pixels = noise((WIDTH * HEIGHT) as usize, 0x9e37_79b9);
    for (progression_order, write_plt, num_layers, use_ht_block_coding) in [
        (EncodeProgressionOrder::Lrcp, false, 1, false),
        (EncodeProgressionOrder::Lrcp, false, 3, false),
        (EncodeProgressionOrder::Rlcp, true, 2, false),
        (EncodeProgressionOrder::Rpcl, false, 2, false),
        (EncodeProgressionOrder::Pcrl, true, 1, true),
        (EncodeProgressionOrder::Cprl, false, 1, true),
    ] {
        let case = format!(
            "{progression_order:?}, PLT={write_plt}, {num_layers} layers, HT={use_ht_block_coding}"
        );
        let options = EncodeOptions {
            reversible: true,
            num_decomposition_levels: 3,
            code_block_width_exp: 0,
            code_block_height_exp: 0,
            precinct_exponents: vec![(2, 2), (3, 3), (3, 3), (4, 4)],
            tile_size: Some((32, 32)),
            progression_order,
            write_plt,
            num_layers,
            use_ht_block_coding,
            ..EncodeOptions::default()
        };
        let bytes = encode(&pixels, WIDTH, HEIGHT, 1, 8, false, &options).expect("encode");
        let mut full_precincts = 0;
        for reduction in 0..=3_u8 {
            let image = Image::new_with_reduction(&bytes, &DecodeSettings::default(), reduction)
                .expect("parse");
            let (width, height) = (image.width(), image.height());
            assert_eq!((width, height), (WIDTH >> reduction, HEIGHT >> reduction));
            let mut context = serial_context();
            let serial = image
                .decode_native_with_context(&mut context)
                .expect("serial decode")
                .data;
            let built = context.tile_decode_context.debug_counters.built_precincts;
            let pooled = image.decode_native().expect("pooled decode").data;
            let region = image
                .decode_native_region((0, 0, width, height))
                .expect("region decode")
                .data;
            assert_eq!(serial, region, "{case}, reduction {reduction}");
            assert_eq!(pooled, region, "{case}, reduction {reduction}");
            if reduction == 0 {
                assert_eq!(serial, pixels, "{case}");
                full_precincts = built;
            } else {
                assert!(built <= full_precincts, "{case}, reduction {reduction}");
            }
        }
    }
}

/// A tile without a tile-part decodes to the samples of absent packets, at
/// every resolution, and leaves the other tiles' samples as they were.
#[test]
fn tiles_without_tile_parts_decode_as_absent_packets_beside_tiles_with_data() {
    const WIDTH: u32 = 96;
    const HEIGHT: u32 = 80;
    const TILE: u32 = 32;
    let pixels = noise((WIDTH * HEIGHT) as usize, 0x2545_f491);
    for progression_order in [EncodeProgressionOrder::Lrcp, EncodeProgressionOrder::Rpcl] {
        let options = EncodeOptions {
            reversible: true,
            num_decomposition_levels: 3,
            code_block_width_exp: 1,
            code_block_height_exp: 1,
            tile_size: Some((TILE, TILE)),
            progression_order,
            ..EncodeOptions::default()
        };
        let whole = encode(&pixels, WIDTH, HEIGHT, 1, 8, false, &options).expect("encode");
        let (main_header, parts, trailer) = split_tile_parts(&whole);
        assert_eq!(parts.len(), 9);
        let kept = |index: u16| index.is_multiple_of(2);
        let mut partial = Vec::new();
        partial.extend_from_slice(main_header);
        for (index, part) in &parts {
            if kept(*index) {
                partial.extend_from_slice(part);
            }
        }
        partial.extend_from_slice(trailer);

        for reduction in 0..=3_u8 {
            let decode = |bytes: &[u8], serial: bool| {
                let image = Image::new_with_reduction(bytes, &DecodeSettings::default(), reduction)
                    .expect("parse");
                let mut context = if serial {
                    serial_context()
                } else {
                    DecoderContext::default()
                };
                let data = image
                    .decode_native_with_context(&mut context)
                    .expect("decode")
                    .data;
                (
                    data,
                    context.tile_decode_context.debug_counters.built_precincts,
                )
            };
            let (reference, reference_precincts) = decode(&whole, true);
            let (decoded, built) = decode(&partial, true);
            let (width, tile) = (WIDTH >> reduction, TILE >> reduction);
            for (position, (&sample, &expected)) in (0_u32..).zip(decoded.iter().zip(&reference)) {
                let (x, y) = (position % width, position / width);
                let index = u16::try_from((y / tile) * 3 + x / tile).unwrap();
                assert_eq!(
                    sample,
                    if kept(index) { expected } else { 128 },
                    "{progression_order:?}, reduction {reduction}, ({x}, {y})"
                );
            }
            assert!(built <= reference_precincts);
            assert_eq!(decode(&partial, false).0, decoded);
            let image = Image::new_with_reduction(&partial, &DecodeSettings::default(), reduction)
                .expect("parse");
            let region = (0, 0, image.width(), image.height());
            assert_eq!(
                image.decode_native_region(region).expect("region").data,
                decoded
            );
        }
    }
}

/// Tiles without packet data have the samples of all-zero coefficients, in the
/// whole image and in regions of it: over reversible and irreversible wavelets, a
/// multi-component transform, components with samplings of their own and
/// shared, signed and exact-integer samples, an image offset from its tile
/// grid, and at full and reduced resolution.
#[test]
fn tiles_without_packets_have_the_samples_of_zero_coefficients() {
    const LEVELS: u8 = 2;
    let gray = [(7, 1, 1)];
    let rgb = [(7, 1, 1); 3];
    // (grid, origin, components, MCT, irreversible, every sample when known)
    let cases: [(_, _, &[SizComponent], _, _, Option<u8>); 9] = [
        ((64, 64), (0, 0), &gray, false, false, Some(128)),
        ((64, 64), (0, 0), &gray, false, true, Some(128)),
        ((64, 64), (0, 0), &rgb, true, false, Some(128)),
        ((64, 64), (0, 0), &rgb, true, true, Some(128)),
        ((70, 70), (6, 6), &gray, false, false, Some(128)),
        // Chroma sampled 2 x 2 beside full-resolution luma.
        (
            (64, 64),
            (0, 0),
            &[(7, 1, 1), (7, 2, 2), (7, 2, 2)],
            false,
            false,
            Some(128),
        ),
        // Every component sampled 2 x 2: planes on the shrunk grid.
        (
            (64, 64),
            (0, 0),
            &[(7, 2, 2), (7, 2, 2)],
            false,
            false,
            Some(128),
        ),
        // Signed 12-bit, and unsigned 29-bit exact-integer samples.
        ((64, 64), (0, 0), &[(0x8b, 1, 1)], false, false, Some(0)),
        (
            (64, 64),
            (0, 0),
            &[(28, 1, 1), (28, 2, 1)],
            false,
            false,
            None,
        ),
    ];
    for (grid, origin, components, mct, irreversible, sample) in cases {
        let main_header = [
            siz(grid, origin, (32, 32), components),
            cod_with(1, LEVELS, 2, &[], mct, irreversible),
            if irreversible {
                qcd_derived()
            } else {
                qcd(LEVELS)
            },
        ];
        // Only the first tile has a tile-part, and it is empty.
        let bytes = codestream(&main_header, &[tile_part(0, &[])]);
        for reduction in 0..=1_u8 {
            let case = format!(
                "{grid:?} from {origin:?}, {components:?}, MCT={mct}, 9/7={irreversible}, reduction {reduction}"
            );
            let image = Image::new_with_reduction(&bytes, &DecodeSettings::default(), reduction)
                .expect("parse header");
            let (width, height) = (image.width(), image.height());
            // The whole image, regions across its tiles, and one inside the
            // first tile, which alone covers it.
            let regions = [
                (0, 0, width, height),
                (width / 4, height / 4, width / 2, height / 2),
                (width - width / 3, 1, width / 3, height - 1),
                (width / 2 - 1, height / 2 - 1, 3, 3),
                (1, 2, 6, 5),
            ];
            let decode = |serial: bool, region: Option<(u32, u32, u32, u32)>| {
                let mut context = if serial {
                    serial_context()
                } else {
                    DecoderContext::default()
                };
                let decoded = match region {
                    Some(region) => image.decode_native_region_with_context(region, &mut context),
                    None => image.decode_native_with_context(&mut context),
                };
                decoded.expect("decode").data
            };
            let whole = decode(true, None);
            assert!(!whole.is_empty(), "{case}");
            assert_eq!(decode(false, None), whole, "{case}");
            assert_eq!(decode(true, Some(regions[0])), whole, "{case}");
            for region in regions {
                let samples = decode(true, Some(region));
                assert_eq!(samples, decode(false, Some(region)), "{case}, {region:?}");
                // Every sample of a component is the same.
                let pixel = whole.len() / (width * height) as usize;
                assert_eq!(
                    samples,
                    whole[..pixel].repeat((region.2 * region.3) as usize),
                    "{case}, {region:?}"
                );
            }
            if let Some(sample) = sample {
                let bytes_per_sample = usize::from(components[0].0 & 0x7f).div_ceil(8);
                assert!(
                    whole
                        .chunks_exact(bytes_per_sample)
                        .all(|bytes| bytes[0] == sample && bytes[1..].iter().all(|&b| b == 0)),
                    "{case}"
                );
            }
        }
    }
}

// Progressions over positions that hold no packet.

const POC_COMPONENTS: u16 = 2000;
const POC_LEVELS: u8 = 32;
const POC_LAYERS: u16 = 32;

/// One sample at an odd position, in the first of 2,000 components: the
/// others are subsampled 2x1 and have none. 32 layers, 32 decomposition
/// levels, a packet for each layer and one byte more, under `changes`
/// progression changes that each cover the whole tile.
fn one_sample_under_progression_changes(changes: usize) -> Vec<u8> {
    let mut components = vec![(7, 2, 1); usize::from(POC_COMPONENTS)];
    components[0] = (7, 1, 1);
    let main_header = [
        siz((2, 1), (1, 0), (2, 1), &components),
        cod(POC_LAYERS, POC_LEVELS, 4, &[]),
        qcd(POC_LEVELS),
        poc(changes, POC_LAYERS, POC_LEVELS, POC_COMPONENTS),
    ];
    codestream(
        &main_header,
        &[tile_part(0, &vec![0; usize::from(POC_LAYERS) + 1])],
    )
}

/// Progression changes that repeat the codestream's own progression, each over
/// 32 layers of 33 resolutions of 2,000 components, for a one-sample image of
/// 32 packets: a few decode as the codestream without them does. A thousand,
/// in 15 kB, are over the decode's limit.
#[test]
fn repeated_progression_changes_decode_as_the_progression_they_repeat() {
    let many = one_sample_under_progression_changes(1000);
    assert_eq!(many.len(), 15_211);
    let error = Image::new(&many, &DecodeSettings::default())
        .expect("parse header")
        .decode_native()
        .map(|bitmap| bitmap.data)
        .expect_err("a thousand walks over the whole tile");
    assert!(matches!(
        error.classify(),
        DecodeErrorClass::ResourceLimit { .. }
    ));

    let changed = one_sample_under_progression_changes(20);
    let plain = one_sample_under_progression_changes(0);
    let decode = |bytes: &[u8]| {
        let image = Image::new(bytes, &DecodeSettings::default()).expect("parse header");
        assert_eq!((image.width(), image.height()), (1, 1));
        let mut context = serial_context();
        let decoded = image
            .decode_native_with_context(&mut context)
            .expect("decode one sample");
        (
            decoded.data,
            context.tile_decode_context.debug_counters.packet_headers,
        )
    };
    let (samples, packets) = decode(&changed);
    assert_eq!(samples.len(), usize::from(POC_COMPONENTS));
    assert_eq!(samples[0], 128);
    assert_eq!(packets, usize::from(POC_LAYERS));
    assert_eq!(decode(&plain), (samples, packets));
}

/// `encoded` with its COD progression order replaced by `cod_order` and a
/// main-header POC marker of `changes`, each `(first resolution, first
/// component, layers, end resolution, end component, order)`.
fn with_progression_changes(
    encoded: &[u8],
    cod_order: u8,
    changes: &[(u8, u8, u16, u8, u8, u8)],
) -> Vec<u8> {
    let cod = encoded
        .windows(2)
        .position(|window| window == [0xff, 0x52])
        .expect("COD");
    let first_tile_part = encoded
        .windows(4)
        .position(|window| window == [0xff, 0x90, 0, 10])
        .expect("SOT");
    let mut body = Vec::new();
    for &(resolution, component, layers, end_resolution, end_component, order) in changes {
        body.extend_from_slice(&[resolution, component]);
        body.extend_from_slice(&layers.to_be_bytes());
        body.extend_from_slice(&[end_resolution, end_component, order]);
    }
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&encoded[..first_tile_part]);
    bytes[cod + 5] = cod_order;
    bytes.extend(marker(0x5f, &body));
    bytes.extend_from_slice(&encoded[first_tile_part..]);
    bytes
}

/// Progression changes order a tile's packets volume by volume, each packet
/// once however often the volumes name it. Codestreams whose packets were
/// written in one progression decode to the same samples when their headers
/// spell that order out as changes instead, with a COD order the packets do
/// not follow: resolution by resolution, a first layer ahead of all layers,
/// component by component, and with the last change repeated forty times.
#[test]
fn progression_changes_order_packets_volume_by_volume() {
    const WIDTH: u32 = 64;
    const HEIGHT: u32 = 48;
    const LEVELS: u8 = 3;
    const LAYERS: u8 = 3;
    const LRCP: u8 = 0;
    const RLCP: u8 = 1;
    const CPRL: u8 = 4;
    let (resolutions, layers) = (LEVELS + 1, u16::from(LAYERS));
    let pixels = noise((WIDTH * HEIGHT * 3) as usize, 0x1234_5678);
    let by_resolution: Vec<_> = (0..resolutions)
        .map(|resolution| (resolution, 0, layers, resolution + 1, 3, LRCP))
        .collect();
    let first_layer_first = vec![
        (0, 0, 1, resolutions, 3, LRCP),
        (0, 0, layers, resolutions, 3, LRCP),
    ];
    let mut repeated = first_layer_first.clone();
    repeated.extend(core::iter::repeat_n(
        (0, 0, layers, resolutions, 3, LRCP),
        40,
    ));
    let by_component: Vec<_> = (0..3)
        .map(|component| (0, component, layers, resolutions, component + 1, RLCP))
        .collect();
    // (the order the packets are written in, a COD order they do not follow,
    // the changes that spell the written order out)
    let cases = [
        (EncodeProgressionOrder::Rlcp, CPRL, by_resolution),
        (EncodeProgressionOrder::Lrcp, CPRL, first_layer_first),
        (EncodeProgressionOrder::Lrcp, RLCP, repeated),
        // One precinct per resolution: CPRL is each component's RLCP.
        (EncodeProgressionOrder::Cprl, LRCP, by_component),
    ];
    for (progression_order, cod_order, changes) in cases {
        for tile_size in [None, Some((32, 32))] {
            let case = format!("{progression_order:?} as {changes:?}, tiles {tile_size:?}");
            let options = EncodeOptions {
                reversible: true,
                num_decomposition_levels: LEVELS,
                code_block_width_exp: 1,
                code_block_height_exp: 1,
                num_layers: LAYERS,
                use_mct: true,
                progression_order,
                tile_size,
                ..EncodeOptions::default()
            };
            let written = encode(&pixels, WIDTH, HEIGHT, 3, 8, false, &options).expect("encode");
            let changed = with_progression_changes(&written, cod_order, &changes);
            for reduction in 0..=2_u8 {
                let decode = |bytes: &[u8]| {
                    let image =
                        Image::new_with_reduction(bytes, &DecodeSettings::default(), reduction)
                            .expect("parse");
                    let (width, height) = (image.width(), image.height());
                    (
                        image.decode_native().expect("decode").data,
                        image
                            .decode_native_with_context(&mut serial_context())
                            .expect("serial decode")
                            .data,
                        image
                            .decode_native_region((width / 4, height / 4, width / 2, height / 2))
                            .expect("region decode")
                            .data,
                    )
                };
                let expected = decode(&written);
                assert_eq!(decode(&changed), expected, "{case}, reduction {reduction}");
                if reduction == 0 {
                    assert_eq!(expected.0, pixels, "{case}");
                }
            }
        }
    }
}

/// A decode whose cancellation flag is set stops with the cancellation
/// error wherever it polls, for the codestreams whose walks used not to.
#[test]
fn cancelled_decodes_of_hostile_headers_report_cancellation() {
    let sampled = sampled_255_square(64);
    for bytes in [
        one_sample_under_progression_changes(1000),
        tiles_of_tiny_precincts((4, 1), |_| Some(vec![0])),
        sampled,
    ] {
        let image = Image::new(&bytes, &DecodeSettings::default()).expect("parse header");
        let flag = Arc::new(AtomicBool::new(true));
        let control = DecodeOperationControl::new(None, Some(Arc::clone(&flag)));
        let mut context = serial_context();
        let result = context
            .with_operation_control(control, |context| image.decode_native_with_context(context));
        assert_eq!(
            result.map(|bitmap| bitmap.data.len()),
            Err(DecodeError::Decoding(DecodingError::Cancelled))
        );
        flag.store(false, Ordering::Relaxed);
    }
}

// Components sampled by the factor the output grid is shrunk by.

/// A gray image of `side` x `side` samples, each sampled every 255
/// reference-grid columns and rows, holding no coefficient.
fn sampled_255_square(side: u32) -> Vec<u8> {
    let grid = side * 255;
    codestream(
        &[
            siz((grid, grid), (0, 0), (grid, grid), &[(7, 255, 255)]),
            cod(1, 1, 2, &[]),
            qcd(1),
        ],
        &[tile_part(0, &[0; 8])],
    )
}

/// 92 bytes declare a megapixel of samples at 255 x 255 sampling. All
/// components share the sampling, so the planes are on the grid shrunk by it
/// and each sample covers one output sample: the decode writes a megapixel,
/// not each of its samples over a 255 x 255 block of it.
#[test]
fn megapixel_at_255_sampling_decodes_each_sample_once() {
    let bytes = sampled_255_square(1024);
    assert_eq!(bytes.len(), 92);
    let image = Image::new(&bytes, &DecodeSettings::default()).expect("parse header");
    assert_eq!((image.width(), image.height()), (1024, 1024));
    let started = std::time::Instant::now();
    let decoded = image.decode_native().expect("decode");
    assert_eq!(decoded.data, vec![128; 1024 * 1024]);
    // Replicating every sample over its sampling took two minutes optimized.
    assert!(started.elapsed() < core::time::Duration::from_secs(60));
}

/// Component planes of `width` x `height` reference-grid samples, each
/// sampled by its own factors, as little-endian samples of `bit_depth`.
fn sampled_planes(
    (width, height): (u32, u32),
    sampling: &[(u8, u8)],
    bit_depth: u8,
) -> Vec<Vec<u8>> {
    let bytes = usize::from(bit_depth).div_ceil(8).next_power_of_two();
    sampling
        .iter()
        .zip(1_u32..)
        .map(|(&(x_rsiz, y_rsiz), seed)| {
            let samples = width.div_ceil(u32::from(x_rsiz)) * height.div_ceil(u32::from(y_rsiz));
            (0..samples)
                .flat_map(|index| {
                    let value = u64::from(index.wrapping_mul(1_000_003).wrapping_add(seed * 7919))
                        & ((1 << bit_depth) - 1);
                    value.to_le_bytes().into_iter().take(bytes)
                })
                .collect()
        })
        .collect()
}

fn encode_sampled(
    (width, height): (u32, u32),
    sampling: &[(u8, u8)],
    bit_depth: u8,
    planes: &[Vec<u8>],
    tile_size: Option<(u32, u32)>,
) -> Vec<u8> {
    let planes: Vec<_> = planes
        .iter()
        .zip(sampling)
        .map(|(data, &(x_rsiz, y_rsiz))| EncodeTypedComponentPlane {
            data,
            x_rsiz,
            y_rsiz,
            bit_depth,
            signed: false,
        })
        .collect();
    let options = EncodeOptions {
        num_decomposition_levels: 2,
        code_block_width_exp: 1,
        code_block_height_exp: 1,
        tile_size,
        use_mct: false,
        ..EncodeOptions::default()
    };
    encode_typed_component_planes_53(&planes, width, height, &options).expect("encode planes")
}

/// Components that all share a sampling decode to their own samples, one
/// output sample each, on the grid shrunk by that sampling: at factors from
/// 2 to 255, through the float planes and the exact-integer ones, in one tile
/// and, where the encoder writes them, in several, and in a region as in the
/// whole image.
#[test]
fn uniformly_sampled_components_decode_to_their_own_samples() {
    const SAMPLES: (u32, u32) = (37, 23);
    for (x_rsiz, y_rsiz) in [(2, 2), (3, 2), (1, 2), (255, 1), (255, 255)] {
        // Only the typed high-bit encoder writes sampled components in tiles.
        for (bit_depth, tiled) in [(8, false), (29, false), (29, true)] {
            {
                let case = format!("{x_rsiz}x{y_rsiz}, {bit_depth} bits, tiled={tiled}");
                let grid = (SAMPLES.0 * u32::from(x_rsiz), SAMPLES.1 * u32::from(y_rsiz));
                let sampling = [(x_rsiz, y_rsiz); 2];
                let planes = sampled_planes(grid, &sampling, bit_depth);
                let tile_size = tiled.then_some((16 * u32::from(x_rsiz), 12 * u32::from(y_rsiz)));
                let bytes = encode_sampled(grid, &sampling, bit_depth, &planes, tile_size);
                let image = Image::new(&bytes, &DecodeSettings::strict()).expect("parse");
                assert_eq!((image.width(), image.height()), SAMPLES, "{case}");

                let decoded = image.decode_native_components().expect("decode planes");
                let sample_bytes = planes[0].len() / (SAMPLES.0 * SAMPLES.1) as usize;
                for (plane, source) in decoded.planes().iter().zip(&planes) {
                    assert_eq!(plane.dimensions(), SAMPLES, "{case}");
                    assert_eq!(plane.data(), source, "{case}");
                }

                let region = (5, 3, 21, 16);
                let cropped = image
                    .decode_native_region_components(region)
                    .expect("decode region planes");
                for (plane, source) in cropped.planes().iter().zip(&planes) {
                    assert_eq!(plane.dimensions(), (region.2, region.3), "{case}");
                    let expected: Vec<u8> = source
                        .chunks_exact(SAMPLES.0 as usize * sample_bytes)
                        .skip(region.1 as usize)
                        .take(region.3 as usize)
                        .flat_map(|row| {
                            &row[region.0 as usize * sample_bytes
                                ..(region.0 + region.2) as usize * sample_bytes]
                        })
                        .copied()
                        .collect();
                    assert_eq!(plane.data(), expected, "{case}");
                }
            }
        }
    }
}

/// Components with samplings of their own are expanded onto the reference
/// grid, each sample over its `XRsiz` x `YRsiz` footprint there, as before:
/// 4:2:0 chroma beside full-resolution luma, in the whole image and in a
/// region of it.
#[test]
fn components_with_their_own_sampling_cover_their_reference_grid_footprint() {
    const GRID: (u32, u32) = (37, 23);
    let sampling = [(1, 1), (2, 2), (2, 2)];
    // Only the typed high-bit encoder writes sampled components in tiles.
    for (bit_depth, tile_size) in [(8, None), (29, None), (29, Some((16, 12)))] {
        {
            let case = format!("{bit_depth} bits, tiles {tile_size:?}");
            let planes = sampled_planes(GRID, &sampling, bit_depth);
            let bytes = encode_sampled(GRID, &sampling, bit_depth, &planes, tile_size);
            let image = Image::new(&bytes, &DecodeSettings::strict()).expect("parse");
            assert_eq!((image.width(), image.height()), GRID, "{case}");
            let sample_bytes = planes[0].len() / (GRID.0 * GRID.1) as usize;
            // The sample of `component` that covers reference-grid (x, y).
            let source = |component: usize, x: u32, y: u32| {
                let (x_rsiz, y_rsiz) = sampling[component];
                let width = GRID.0.div_ceil(u32::from(x_rsiz));
                let index = ((y / u32::from(y_rsiz)) * width + x / u32::from(x_rsiz)) as usize;
                &planes[component][index * sample_bytes..(index + 1) * sample_bytes]
            };

            let decoded = image.decode_native_components().expect("decode planes");
            let region = (6, 5, 20, 13);
            let cropped = image
                .decode_native_region_components(region)
                .expect("decode region planes");
            for component in 0..sampling.len() {
                let plane = &decoded.planes()[component];
                assert_eq!(plane.dimensions(), GRID, "{case}");
                for y in 0..GRID.1 {
                    for x in 0..GRID.0 {
                        let at = (y * GRID.0 + x) as usize * sample_bytes;
                        assert_eq!(
                            &plane.data()[at..at + sample_bytes],
                            source(component, x, y),
                            "{case}, component {component} at ({x}, {y})"
                        );
                    }
                }
                let plane = &cropped.planes()[component];
                assert_eq!(plane.dimensions(), (region.2, region.3), "{case}");
                for y in 0..region.3 {
                    for x in 0..region.2 {
                        let at = (y * region.2 + x) as usize * sample_bytes;
                        assert_eq!(
                            &plane.data()[at..at + sample_bytes],
                            source(component, region.0 + x, region.1 + y),
                            "{case}, component {component} of the region at ({x}, {y})"
                        );
                    }
                }
            }
        }
    }
}
