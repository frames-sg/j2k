// SPDX-License-Identifier: MIT OR Apache-2.0

//! JPEG 2000 / HTJ2K codestream mutations that keep headers parseable and
//! damage what the GPU kernels read: code-block payloads, HT cleanup segment
//! parts (`MagSgn`, MEL, VLC, and the `Scup` suffix length), refinement bytes,
//! and packet headers. Truncation, length-field, header-field, splice, and
//! whole-file bit-flip mutations cover the rest.

use std::ops::Range;

use super::{
    flip_bits_in, flip_bits_in_range, interesting_byte, parse_case_id, schedule_cases,
    MalformedCase, SplitMix64,
};

const SOC: u8 = 0x4f;
const SOT: u8 = 0x90;
const SOD: u8 = 0x93;
const EOC: u8 = 0xd9;
const SIZ: u8 = 0x51;
const COD: u8 = 0x52;
const COC: u8 = 0x53;
const QCD: u8 = 0x5c;
const QCC: u8 = 0x5d;
const RGN: u8 = 0x5e;
const CAP: u8 = 0x50;
const PLT: u8 = 0x58;
const TLM: u8 = 0x55;

/// One marker segment: the offset of its `0xFF` byte and its exclusive end.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MarkerSegment {
    /// Marker code (the byte after `0xFF`).
    pub code: u8,
    /// Offset of the `0xFF` byte.
    pub at: usize,
    /// Exclusive end of the segment.
    pub end: usize,
}

/// One tile-part.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TilePart {
    /// Offset of the `SOT` marker.
    pub sot: usize,
    /// Tile-part header marker segments after `SOT`.
    pub header: Vec<MarkerSegment>,
    /// Packet data after `SOD`.
    pub body: Range<usize>,
}

/// Marker layout of a raw codestream or a JP2/JPH file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct J2kLayout {
    /// Offset of `SOC`.
    pub codestream_start: usize,
    /// Exclusive end of the codestream (after `EOC` when present).
    pub codestream_end: usize,
    /// Main-header marker segments.
    pub main_header: Vec<MarkerSegment>,
    /// Tile-parts in codestream order.
    pub tile_parts: Vec<TilePart>,
}

fn be16(bytes: &[u8], at: usize) -> Option<usize> {
    Some(usize::from(u16::from_be_bytes([
        *bytes.get(at)?,
        *bytes.get(at + 1)?,
    ])))
}

fn be32(bytes: &[u8], at: usize) -> Option<usize> {
    let raw = u32::from_be_bytes(bytes.get(at..at + 4)?.try_into().ok()?);
    usize::try_from(raw).ok()
}

fn codestream_bounds(bytes: &[u8]) -> Option<(usize, usize)> {
    if bytes.get(..2) == Some(&[0xff, SOC]) {
        return Some((0, bytes.len()));
    }
    // JP2/JPH box walk to the `jp2c` box.
    let mut at = 0usize;
    while at + 8 <= bytes.len() {
        let length = be32(bytes, at)?;
        let kind = bytes.get(at + 4..at + 8)?;
        let (header, length) = match length {
            0 => (8, bytes.len() - at),
            1 => {
                let extended = u64::from_be_bytes(bytes.get(at + 8..at + 16)?.try_into().ok()?);
                (16, usize::try_from(extended).ok()?)
            }
            _ => (8, length),
        };
        if length < header {
            return None;
        }
        if kind == b"jp2c" {
            let start = at + header;
            let end = at.checked_add(length)?.min(bytes.len());
            return (bytes.get(start..start + 2) == Some(&[0xff, SOC])).then_some((start, end));
        }
        at = at.checked_add(length)?;
    }
    None
}

fn marker_segments_until(
    bytes: &[u8],
    mut at: usize,
    end: usize,
    stop: u8,
) -> Option<(Vec<MarkerSegment>, usize)> {
    let mut segments = Vec::new();
    loop {
        if at + 2 > end || bytes[at] != 0xff {
            return None;
        }
        let code = bytes[at + 1];
        if code == stop {
            return Some((segments, at));
        }
        let length = be16(bytes, at + 2)?;
        let segment_end = at.checked_add(2 + length)?;
        if length < 2 || segment_end > end {
            return None;
        }
        segments.push(MarkerSegment {
            code,
            at,
            end: segment_end,
        });
        at = segment_end;
    }
}

impl J2kLayout {
    /// Parse the marker layout, or `None` when the input is not a
    /// well-formed codestream with nonzero-length tile-parts or a final
    /// tile-part running to `EOC`.
    #[must_use]
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        let (start, end) = codestream_bounds(bytes)?;
        let (main_header, mut at) = marker_segments_until(bytes, start + 2, end, SOT)?;
        let mut tile_parts = Vec::new();
        while at + 12 <= end && bytes[at] == 0xff && bytes[at + 1] == SOT {
            let psot = be32(bytes, at + 6)?;
            let (header, sod) = marker_segments_until(bytes, at + 12, end, SOD)?;
            let part_end = if psot == 0 {
                end.saturating_sub(2).max(sod + 2)
            } else {
                at.checked_add(psot)?
            };
            if part_end > end || part_end < sod + 2 {
                return None;
            }
            tile_parts.push(TilePart {
                sot: at,
                header,
                body: sod + 2..part_end,
            });
            at = part_end;
        }
        (!tile_parts.is_empty()).then_some(Self {
            codestream_start: start,
            codestream_end: end,
            main_header,
            tile_parts,
        })
    }

    /// Main-header and tile-part-header segments with `code`.
    fn segments(&self, code: u8) -> impl Iterator<Item = &MarkerSegment> {
        self.main_header
            .iter()
            .chain(self.tile_parts.iter().flat_map(|part| part.header.iter()))
            .filter(move |segment| segment.code == code)
    }

    fn bodies(&self) -> Vec<Range<usize>> {
        self.tile_parts
            .iter()
            .map(|part| part.body.clone())
            .filter(|body| !body.is_empty())
            .collect()
    }

    /// Whether COD or CAP signals HT block coding.
    #[must_use]
    pub fn is_htj2k(&self, bytes: &[u8]) -> bool {
        self.segments(CAP).next().is_some()
            || self.segments(COD).any(|cod| {
                bytes
                    .get(cod.at + 12)
                    .is_some_and(|style| style & 0x40 != 0)
            })
    }
}

/// Byte ranges the GPU kernels read, from the CPU's prepared plan of the
/// unmodified seed. Offsets are absolute in the seed bytes.
#[derive(Clone, Debug, Default)]
pub struct J2kTargets {
    /// Every code-block payload fragment (classic) or HT cleanup range.
    pub payloads: Vec<Range<usize>>,
    /// HT cleanup segments, each ending in the 12-bit Scup suffix length.
    pub ht_cleanup: Vec<Range<usize>>,
    /// HT SigProp/MagRef refinement ranges.
    pub ht_refinement: Vec<Range<usize>>,
}

/// A valid seed input and what to aim at.
#[derive(Clone, Debug)]
pub struct J2kSeed {
    /// Unique name without `/`.
    pub name: String,
    /// Seed bytes.
    pub bytes: Vec<u8>,
    /// Payload ranges from the prepared plan; empty when the seed has none.
    pub targets: J2kTargets,
}

impl J2kSeed {
    /// A seed with targets, dropping ranges that do not fit `bytes`.
    ///
    /// # Panics
    ///
    /// Panics when `name` contains `/`, which would break case ids.
    #[must_use]
    pub fn new(name: impl Into<String>, bytes: Vec<u8>, targets: J2kTargets) -> Self {
        let len = bytes.len();
        let keep = |ranges: Vec<Range<usize>>| {
            ranges
                .into_iter()
                .filter(|range| !range.is_empty() && range.end <= len)
                .collect::<Vec<_>>()
        };
        let name = name.into();
        assert!(!name.contains('/'), "seed name {name} must not contain '/'");
        Self {
            targets: J2kTargets {
                payloads: keep(targets.payloads),
                ht_cleanup: keep(targets.ht_cleanup),
                ht_refinement: keep(targets.ht_refinement),
            },
            name,
            bytes,
        }
    }
}

/// Mutation families. The `Payload*` and `Ht*` families keep every header
/// and packet header intact so the decode reaches the kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum J2kMutation {
    /// The unmodified seed.
    Identity,
    /// Flip 1-8 bits inside code-block payloads.
    PayloadBitFlip,
    /// Set 1-4 payload bytes to boundary or random values.
    PayloadByteSet,
    /// Replace one whole payload with random bytes.
    PayloadBlockRandom,
    /// Fill one whole payload with a constant.
    PayloadBlockFill,
    /// Damage one byte in each of many payloads.
    PayloadMany,
    /// Rewrite the 12-bit Scup suffix length at the end of a cleanup segment.
    HtScup,
    /// Damage the MEL stream at the start of the cleanup suffix.
    HtMel,
    /// Damage the VLC stream at the end of the cleanup suffix.
    HtVlc,
    /// Damage the `MagSgn` stream at the start of the cleanup segment.
    HtMagSgn,
    /// Damage `SigProp`/`MagRef` refinement bytes.
    HtRefinement,
    /// Flip bits in packet-header bytes (tile body outside payloads).
    PacketHeaderBitFlip,
    /// Flip bits anywhere in tile-part bodies.
    TileBodyBitFlip,
    /// Truncate, optionally re-terminating with `EOC`.
    Truncate,
    /// Edit `Psot`, a marker length, or packet-length markers.
    LengthField,
    /// Edit SIZ, COD, QCD, CAP, COC, QCC, or RGN fields.
    HeaderField,
    /// Delete, duplicate, or insert a run inside a tile body.
    Splice,
    /// Flip 1-16 bits anywhere in the file.
    FileBitFlip,
}

/// Schedule weights: payload and HT families dominate because they reach
/// the kernels; the structural families each get a smaller share.
const J2K_SCHEDULE: &[J2kMutation] = &[
    J2kMutation::PayloadBitFlip,
    J2kMutation::HtScup,
    J2kMutation::PayloadByteSet,
    J2kMutation::HtMel,
    J2kMutation::PayloadBlockRandom,
    J2kMutation::HtVlc,
    J2kMutation::PayloadBitFlip,
    J2kMutation::HtMagSgn,
    J2kMutation::PacketHeaderBitFlip,
    J2kMutation::PayloadMany,
    J2kMutation::HtRefinement,
    J2kMutation::Truncate,
    J2kMutation::PayloadBlockFill,
    J2kMutation::HeaderField,
    J2kMutation::HtScup,
    J2kMutation::PayloadBitFlip,
    J2kMutation::LengthField,
    J2kMutation::HtVlc,
    J2kMutation::TileBodyBitFlip,
    J2kMutation::PayloadByteSet,
    J2kMutation::Splice,
    J2kMutation::HeaderField,
    J2kMutation::HtMel,
    J2kMutation::FileBitFlip,
];

impl J2kMutation {
    const ALL: [Self; 18] = [
        Self::Identity,
        Self::PayloadBitFlip,
        Self::PayloadByteSet,
        Self::PayloadBlockRandom,
        Self::PayloadBlockFill,
        Self::PayloadMany,
        Self::HtScup,
        Self::HtMel,
        Self::HtVlc,
        Self::HtMagSgn,
        Self::HtRefinement,
        Self::PacketHeaderBitFlip,
        Self::TileBodyBitFlip,
        Self::Truncate,
        Self::LengthField,
        Self::HeaderField,
        Self::Splice,
        Self::FileBitFlip,
    ];

    /// Stable name used in case ids.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Identity => "identity",
            Self::PayloadBitFlip => "payload-bitflip",
            Self::PayloadByteSet => "payload-byteset",
            Self::PayloadBlockRandom => "payload-block-random",
            Self::PayloadBlockFill => "payload-block-fill",
            Self::PayloadMany => "payload-many",
            Self::HtScup => "ht-scup",
            Self::HtMel => "ht-mel",
            Self::HtVlc => "ht-vlc",
            Self::HtMagSgn => "ht-magsgn",
            Self::HtRefinement => "ht-refinement",
            Self::PacketHeaderBitFlip => "packet-header-bitflip",
            Self::TileBodyBitFlip => "tile-body-bitflip",
            Self::Truncate => "truncate",
            Self::LengthField => "length-field",
            Self::HeaderField => "header-field",
            Self::Splice => "splice",
            Self::FileBitFlip => "file-bitflip",
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|mutation| mutation.name() == name)
    }

    fn applies_to(self, seed: &J2kSeed, layout: Option<&J2kLayout>) -> bool {
        let targets = &seed.targets;
        match self {
            Self::Identity | Self::Truncate | Self::FileBitFlip => true,
            Self::PayloadBitFlip
            | Self::PayloadByteSet
            | Self::PayloadBlockRandom
            | Self::PayloadBlockFill
            | Self::PayloadMany => !targets.payloads.is_empty() || layout.is_some(),
            Self::HtScup | Self::HtMel | Self::HtVlc | Self::HtMagSgn => {
                !targets.ht_cleanup.is_empty()
            }
            Self::HtRefinement => !targets.ht_refinement.is_empty(),
            Self::PacketHeaderBitFlip
            | Self::TileBodyBitFlip
            | Self::LengthField
            | Self::HeaderField
            | Self::Splice => layout.is_some(),
        }
    }
}

/// Generate `count` cases over `seeds`: first one identity case per seed,
/// then the weighted schedule, round-robin across seeds.
#[must_use]
pub fn j2k_cases(seeds: &[J2kSeed], count: usize) -> Vec<MalformedCase> {
    let layouts = seeds
        .iter()
        .map(|seed| J2kLayout::parse(&seed.bytes))
        .collect::<Vec<_>>();
    schedule_cases(
        seeds.len(),
        count,
        |seed| {
            J2K_SCHEDULE
                .iter()
                .copied()
                .filter(|mutation| mutation.applies_to(&seeds[seed], layouts[seed].as_ref()))
                .collect()
        },
        J2kMutation::Identity,
        |seed, mutation, index| build_case(&seeds[seed], layouts[seed].as_ref(), mutation, index),
    )
}

/// Cases that once showed a GPU decoder accepting an input the CPU rejects.
/// Their indices lie past the default case counts, so every run adds them
/// to its schedule ([`j2k_regression_cases`]).
///
/// In all five a classic code-block claims coding passes but holds no data.
/// The CPU rejects the block: it claims more passes than its bit-planes
/// hold, or its passes fail the style's termination and segmentation checks
/// on an empty segment. Metal's classic kernel read it as an empty block.
pub const J2K_REGRESSION_CASE_IDS: &[&str] = &[
    "j2k/file-all_modes_gray_97_j2k/header-field/8601",
    "j2k/file-all_modes_gray_97_j2k/header-field/17883",
    "j2k/fuzz-classic_gray8_lrcp_j2c/payload-byteset/9075",
    "j2k/fuzz-classic_gray1_j2c/payload-many/10093",
    "j2k/fuzz-classic_gray1_j2c/payload-bitflip/10297",
];

/// The cases of [`J2K_REGRESSION_CASE_IDS`] whose seeds are in `seeds`.
#[must_use]
pub fn j2k_regression_cases(seeds: &[J2kSeed]) -> Vec<MalformedCase> {
    J2K_REGRESSION_CASE_IDS
        .iter()
        .filter_map(|id| j2k_case_by_id(seeds, id))
        .collect()
}

/// Regenerate the case named `id` from `seeds`.
#[must_use]
pub fn j2k_case_by_id(seeds: &[J2kSeed], id: &str) -> Option<MalformedCase> {
    let (codec, seed_name, mutation, index) = parse_case_id(id)?;
    if codec != "j2k" {
        return None;
    }
    let seed = seeds.iter().find(|seed| seed.name == seed_name)?;
    let mutation = J2kMutation::from_name(mutation)?;
    let layout = J2kLayout::parse(&seed.bytes);
    Some(build_case(seed, layout.as_ref(), mutation, index))
}

fn build_case(
    seed: &J2kSeed,
    layout: Option<&J2kLayout>,
    mutation: J2kMutation,
    index: usize,
) -> MalformedCase {
    let id = format!("j2k/{}/{}/{index}", seed.name, mutation.name());
    let mut rng = SplitMix64::from_id(&id);
    let bytes = mutate(seed, layout, mutation, &mut rng);
    MalformedCase {
        id,
        seed: seed.name.clone(),
        mutation: mutation.name(),
        bytes,
    }
}

fn payload_ranges(seed: &J2kSeed, layout: Option<&J2kLayout>) -> Vec<Range<usize>> {
    if seed.targets.payloads.is_empty() {
        layout.map(J2kLayout::bodies).unwrap_or_default()
    } else {
        seed.targets.payloads.clone()
    }
}

fn mutate(
    seed: &J2kSeed,
    layout: Option<&J2kLayout>,
    mutation: J2kMutation,
    rng: &mut SplitMix64,
) -> Vec<u8> {
    let mut bytes = seed.bytes.clone();
    let targets = &seed.targets;
    match mutation {
        J2kMutation::Identity => {}
        J2kMutation::PayloadBitFlip => {
            let count = rng.range_inclusive(1, 8);
            flip_bits_in(&mut bytes, &payload_ranges(seed, layout), count, rng);
        }
        J2kMutation::PayloadByteSet => {
            let ranges = payload_ranges(seed, layout);
            for _ in 0..rng.range_inclusive(1, 4) {
                if let Some(range) = rng.pick(&ranges).cloned() {
                    let at = range.start + rng.below(range.len());
                    bytes[at] = interesting_byte(rng);
                }
            }
        }
        J2kMutation::PayloadBlockRandom => {
            if let Some(range) = rng.pick(&payload_ranges(seed, layout)).cloned() {
                for byte in &mut bytes[range] {
                    *byte = rng.byte();
                }
            }
        }
        J2kMutation::PayloadBlockFill => {
            if let Some(range) = rng.pick(&payload_ranges(seed, layout)).cloned() {
                let fill = *rng
                    .pick(&[0x00, 0xff, 0xaa, 0x55, 0x80])
                    .expect("fill values");
                bytes[range].fill(fill);
            }
        }
        J2kMutation::PayloadMany => {
            let ranges = payload_ranges(seed, layout);
            let stride = rng.range_inclusive(1, 4);
            for range in ranges.iter().step_by(stride) {
                let at = range.start + rng.below(range.len());
                bytes[at] = interesting_byte(rng);
            }
        }
        J2kMutation::HtScup => mutate_scup(&mut bytes, &targets.ht_cleanup, rng),
        J2kMutation::HtMel => {
            mutate_cleanup_part(&mut bytes, &targets.ht_cleanup, CleanupPart::Mel, rng);
        }
        J2kMutation::HtVlc => {
            mutate_cleanup_part(&mut bytes, &targets.ht_cleanup, CleanupPart::Vlc, rng);
        }
        J2kMutation::HtMagSgn => {
            mutate_cleanup_part(&mut bytes, &targets.ht_cleanup, CleanupPart::MagSgn, rng);
        }
        J2kMutation::HtRefinement => {
            if let Some(range) = rng.pick(&targets.ht_refinement).cloned() {
                if rng.chance(1, 3) {
                    for byte in &mut bytes[range] {
                        *byte = rng.byte();
                    }
                } else {
                    let count = rng.range_inclusive(1, 6);
                    flip_bits_in_range(&mut bytes, range, count, rng);
                }
            }
        }
        J2kMutation::PacketHeaderBitFlip => {
            if let Some(layout) = layout {
                let headers = packet_header_bytes(layout, &payload_ranges(seed, Some(layout)));
                let count = rng.range_inclusive(1, 4);
                flip_bits_in(&mut bytes, &headers, count, rng);
            }
        }
        J2kMutation::TileBodyBitFlip => {
            if let Some(layout) = layout {
                let count = rng.range_inclusive(1, 8);
                flip_bits_in(&mut bytes, &layout.bodies(), count, rng);
            }
        }
        J2kMutation::Truncate => return truncate(&bytes, layout, rng),
        J2kMutation::LengthField => {
            if let Some(layout) = layout {
                mutate_length_field(&mut bytes, layout, rng);
            }
        }
        J2kMutation::HeaderField => {
            if let Some(layout) = layout {
                mutate_header_field(&mut bytes, layout, rng);
            }
        }
        J2kMutation::Splice => {
            if let Some(layout) = layout {
                return splice(&bytes, layout, rng);
            }
        }
        J2kMutation::FileBitFlip => {
            let count = rng.range_inclusive(1, 16);
            let whole = 0..bytes.len();
            flip_bits_in_range(&mut bytes, whole, count, rng);
        }
    }
    bytes
}

#[derive(Clone, Copy)]
enum CleanupPart {
    MagSgn,
    Mel,
    Vlc,
}

fn scup(bytes: &[u8], cleanup: &Range<usize>) -> usize {
    let last = bytes[cleanup.end - 1];
    let second = bytes[cleanup.end - 2];
    (usize::from(last) << 4) | usize::from(second & 0x0f)
}

fn mutate_scup(bytes: &mut [u8], cleanups: &[Range<usize>], rng: &mut SplitMix64) {
    let candidates = cleanups
        .iter()
        .filter(|range| range.len() >= 2)
        .cloned()
        .collect::<Vec<_>>();
    let Some(cleanup) = rng.pick(&candidates).cloned() else {
        return;
    };
    let lcup = cleanup.len();
    let current = scup(bytes, &cleanup);
    let value = match rng.below(9) {
        0 => 0,
        1 => 1,
        2 => lcup,
        3 => lcup + 1,
        4 => lcup + rng.range_inclusive(2, 64),
        5 => 0xfff,
        6 => current.saturating_sub(1),
        7 => current + 1,
        _ => rng.below(0x1000),
    } & 0xfff;
    bytes[cleanup.end - 1] = u8::try_from(value >> 4).expect("12-bit Scup high byte");
    bytes[cleanup.end - 2] =
        (bytes[cleanup.end - 2] & 0xf0) | u8::try_from(value & 0x0f).expect("Scup nibble");
}

fn mutate_cleanup_part(
    bytes: &mut [u8],
    cleanups: &[Range<usize>],
    part: CleanupPart,
    rng: &mut SplitMix64,
) {
    let candidates = cleanups
        .iter()
        .filter(|range| range.len() >= 3)
        .cloned()
        .collect::<Vec<_>>();
    let Some(cleanup) = rng.pick(&candidates).cloned() else {
        return;
    };
    let lcup = cleanup.len();
    let suffix = scup(bytes, &cleanup).clamp(2, lcup);
    let suffix_start = cleanup.end - suffix;
    let region = match part {
        CleanupPart::MagSgn => cleanup.start..suffix_start,
        // MEL reads forward from the start of the suffix.
        CleanupPart::Mel => suffix_start..(suffix_start + 4).min(cleanup.end - 2),
        // VLC reads backward from the byte before the Scup field; its first
        // bits are the high nibble of that field's low byte.
        CleanupPart::Vlc => (cleanup.end - 2).saturating_sub(6).max(suffix_start)..cleanup.end - 1,
    };
    if region.is_empty() {
        // Empty MagSgn or MEL: damage the whole suffix instead.
        let count = rng.range_inclusive(1, 4);
        flip_bits_in_range(bytes, suffix_start..cleanup.end - 2, count, rng);
        return;
    }
    if rng.chance(1, 4) {
        for at in region {
            let keep_scup_nibble = at == cleanup.end - 2;
            let value = rng.byte();
            bytes[at] = if keep_scup_nibble {
                (value & 0xf0) | (bytes[at] & 0x0f)
            } else {
                value
            };
        }
    } else {
        for _ in 0..rng.range_inclusive(1, 4) {
            let at = region.start + rng.below(region.len());
            let bit = if at == cleanup.end - 2 {
                4 + rng.below(4)
            } else {
                rng.below(8)
            };
            bytes[at] ^= 1 << bit;
        }
    }
}

fn packet_header_bytes(layout: &J2kLayout, payloads: &[Range<usize>]) -> Vec<Range<usize>> {
    let mut sorted = payloads.to_vec();
    sorted.sort_by_key(|range| range.start);
    let mut gaps = Vec::new();
    for body in layout.bodies() {
        let mut cursor = body.start;
        for payload in sorted
            .iter()
            .filter(|payload| payload.start >= body.start && payload.end <= body.end)
        {
            if payload.start > cursor {
                gaps.push(cursor..payload.start);
            }
            cursor = cursor.max(payload.end);
        }
        if cursor < body.end {
            gaps.push(cursor..body.end);
        }
    }
    gaps
}

fn truncate(bytes: &[u8], layout: Option<&J2kLayout>, rng: &mut SplitMix64) -> Vec<u8> {
    let bodies = layout.map(J2kLayout::bodies).unwrap_or_default();
    let cut = match (rng.below(4), rng.pick(&bodies).cloned()) {
        (0 | 1, Some(body)) => body.start + rng.below(body.len()),
        (2, Some(body)) => body.start.saturating_sub(rng.range_inclusive(1, 32)),
        _ => rng.below(bytes.len().max(1)),
    };
    let mut truncated = bytes[..cut.min(bytes.len())].to_vec();
    if rng.chance(1, 2) {
        truncated.extend_from_slice(&[0xff, EOC]);
    }
    truncated
}

fn write_be16(bytes: &mut [u8], at: usize, value: usize) {
    let value = u16::try_from(value & 0xffff).expect("masked u16");
    bytes[at..at + 2].copy_from_slice(&value.to_be_bytes());
}

fn write_be32(bytes: &mut [u8], at: usize, value: usize) {
    let value = u32::try_from(value & 0xffff_ffff).expect("masked u32");
    bytes[at..at + 4].copy_from_slice(&value.to_be_bytes());
}

fn nudge(value: usize, rng: &mut SplitMix64) -> usize {
    match rng.below(6) {
        0 => 0,
        1 => value.saturating_sub(1),
        2 => value + 1,
        3 => value.saturating_sub(rng.range_inclusive(2, 64)),
        4 => value + rng.range_inclusive(2, 64),
        _ => usize::MAX,
    }
}

fn mutate_length_field(bytes: &mut [u8], layout: &J2kLayout, rng: &mut SplitMix64) {
    match rng.below(4) {
        0 => {
            // Psot.
            if let Some(part) = rng.pick(&layout.tile_parts) {
                let at = part.sot + 6;
                let psot = be32(bytes, at).unwrap_or(0);
                write_be32(bytes, at, nudge(psot, rng));
            }
        }
        1 => {
            // Packet-length and tile-length markers, when present.
            let lengths = layout
                .segments(PLT)
                .chain(layout.segments(TLM))
                .map(|segment| segment.at + 4..segment.end)
                .filter(|range| !range.is_empty())
                .collect::<Vec<_>>();
            if lengths.is_empty() {
                let count = rng.range_inclusive(1, 3);
                flip_bits_in(bytes, &layout.bodies(), count, rng);
            } else {
                let count = rng.range_inclusive(1, 4);
                flip_bits_in(bytes, &lengths, count, rng);
            }
        }
        _ => {
            // A main or tile-part header marker length.
            let segments = layout
                .main_header
                .iter()
                .chain(layout.tile_parts.iter().flat_map(|part| part.header.iter()))
                .collect::<Vec<_>>();
            if let Some(segment) = rng.pick(&segments) {
                let length = be16(bytes, segment.at + 2).unwrap_or(0);
                write_be16(bytes, segment.at + 2, nudge(length, rng));
            }
        }
    }
}

fn set_byte(bytes: &mut [u8], at: usize, value: u8) {
    if let Some(byte) = bytes.get_mut(at) {
        *byte = value;
    }
}

fn mutate_header_field(bytes: &mut [u8], layout: &J2kLayout, rng: &mut SplitMix64) {
    let kinds = [SIZ, COD, QCD, COD, QCD, CAP, COC, QCC, RGN];
    let present = kinds
        .iter()
        .copied()
        .filter(|code| layout.segments(*code).next().is_some())
        .collect::<Vec<_>>();
    let Some(&code) = rng.pick(&present) else {
        return;
    };
    let segments = layout.segments(code).cloned().collect::<Vec<_>>();
    let Some(segment) = rng.pick(&segments).cloned() else {
        return;
    };
    let at = segment.at;
    match code {
        SIZ => mutate_siz(bytes, &segment, rng),
        COD => match rng.below(6) {
            // Decomposition levels.
            0 => set_byte(
                bytes,
                at + 9,
                *rng.pick(&[0, 1, 6, 15, 32, 33, 255]).expect("levels"),
            ),
            // Code-block width/height exponents.
            1 => set_byte(
                bytes,
                at + 10 + rng.below(2),
                *rng.pick(&[0, 1, 4, 5, 8, 9, 15]).expect("xcb"),
            ),
            // Code-block style bits, including HT and mixed mode.
            2 => {
                let bit = *rng
                    .pick(&[0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80])
                    .expect("style");
                if let Some(style) = bytes.get_mut(at + 12) {
                    *style ^= bit;
                }
            }
            // Wavelet transform.
            3 => set_byte(
                bytes,
                at + 13,
                *rng.pick(&[0, 1, 2, 255]).expect("transform"),
            ),
            // Layers.
            4 => write_be16(
                bytes,
                at + 6,
                *rng.pick(&[0, 2, 255, 0xffff]).expect("layers"),
            ),
            // MCT.
            _ => set_byte(bytes, at + 8, *rng.pick(&[0, 1, 2]).expect("mct")),
        },
        QCD => {
            if rng.chance(1, 3) {
                // Guard bits and quantization style.
                let sqcd = bytes.get(at + 4).copied().unwrap_or(0);
                let guard = u8::try_from(rng.below(8)).expect("3-bit guard") << 5;
                let style = *rng.pick(&[0, 1, 2, sqcd & 0x1f]).expect("style");
                set_byte(bytes, at + 4, guard | style);
            } else {
                // One subband exponent/mantissa byte.
                let start = at + 5;
                if start < segment.end {
                    let target = start + rng.below(segment.end - start);
                    let random = rng.byte();
                    let value = *rng.pick(&[0x00, 0xf8, 0xff, 0x08, random]).expect("exp");
                    set_byte(bytes, target, value);
                }
            }
        }
        _ => {
            // CAP, COC, QCC, RGN: any byte after the length field.
            let start = at + 4;
            if start < segment.end {
                let target = start + rng.below(segment.end - start);
                set_byte(bytes, target, interesting_byte(rng));
            }
        }
    }
}

fn mutate_siz(bytes: &mut [u8], segment: &MarkerSegment, rng: &mut SplitMix64) {
    let at = segment.at;
    let components = be16(bytes, at + 38).unwrap_or(0);
    match rng.below(5) {
        0 | 1 if components > 0 => {
            // Component precision and signedness.
            let component = rng.below(components);
            let precision = *rng
                .pick(&[0x00, 0x07, 0x0b, 0x0f, 0x10, 0x87, 0x8f, 0x1f, 0x25, 0x7f])
                .expect("precision");
            set_byte(bytes, at + 40 + 3 * component, precision);
        }
        2 if components > 0 => {
            // Sampling factors.
            let component = rng.below(components);
            let offset = at + 41 + 3 * component + rng.below(2);
            set_byte(bytes, offset, *rng.pick(&[0, 2, 3, 255]).expect("sampling"));
        }
        3 => {
            // Image or tile size.
            let field = at + 6 + 4 * rng.below(8);
            let value = be32(bytes, field).unwrap_or(0);
            write_be32(bytes, field, nudge(value, rng));
        }
        _ => {
            // Component count.
            write_be16(bytes, at + 38, nudge(components, rng));
        }
    }
}

fn splice(bytes: &[u8], layout: &J2kLayout, rng: &mut SplitMix64) -> Vec<u8> {
    let Some(part) = rng.pick(&layout.tile_parts).cloned() else {
        return bytes.to_vec();
    };
    if part.body.is_empty() {
        return bytes.to_vec();
    }
    let at = part.body.start + rng.below(part.body.len());
    let run = rng.range_inclusive(1, 64).min(part.body.end - at);
    let mut out = bytes[..at].to_vec();
    let delta: isize = match rng.below(3) {
        0 => {
            out.extend_from_slice(&bytes[at + run..]);
            -isize::try_from(run).expect("run fits isize")
        }
        1 => {
            out.extend_from_slice(&bytes[at..at + run]);
            out.extend_from_slice(&bytes[at..]);
            isize::try_from(run).expect("run fits isize")
        }
        _ => {
            out.extend((0..run).map(|_| rng.byte()));
            out.extend_from_slice(&bytes[at..]);
            isize::try_from(run).expect("run fits isize")
        }
    };
    if rng.chance(1, 2) {
        // Keep Psot consistent so only the packet contents moved.
        if let Some(psot) = be32(&out, part.sot + 6).filter(|psot| *psot != 0) {
            write_be32(&mut out, part.sot + 6, psot.saturating_add_signed(delta));
        }
    }
    out
}

/// The checked-in decode fuzz seeds of `j2k` and `j2k-native` as seeds
/// without targets. Every file is read; a missing directory fails loudly.
///
/// # Panics
///
/// Panics when a corpus directory cannot be read.
#[must_use]
pub fn j2k_fuzz_corpus_seeds() -> Vec<J2kSeed> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let directories = [
        "j2k/fuzz/corpus/decode_fuzz",
        "j2k/fuzz/corpus/parse_fuzz",
        "j2k-native/fuzz/corpus/native_decode_fuzz",
    ];
    let mut seeds = Vec::new();
    for directory in directories {
        let path = root.join(directory);
        let mut entries = std::fs::read_dir(&path)
            .unwrap_or_else(|error| panic!("read fuzz corpus {}: {error}", path.display()))
            .map(|entry| entry.expect("read fuzz corpus entry").path())
            .filter(|path| path.is_file())
            .collect::<Vec<_>>();
        entries.sort();
        for file in entries {
            let bytes = std::fs::read(&file)
                .unwrap_or_else(|error| panic!("read fuzz seed {}: {error}", file.display()));
            let stem = file
                .file_name()
                .and_then(|name| name.to_str())
                .expect("fuzz seed names are UTF-8")
                .replace('.', "_");
            seeds.push(J2kSeed::new(
                format!("fuzz-{stem}"),
                bytes,
                J2kTargets::default(),
            ));
        }
    }
    seeds
}

#[cfg(test)]
mod tests {
    use super::{j2k_case_by_id, j2k_cases, J2kLayout, J2kSeed, J2kTargets};

    fn tiny_codestream() -> Vec<u8> {
        let mut bytes = vec![0xff, 0x4f];
        // SIZ with one component.
        let mut siz = vec![0xff, 0x51, 0x00, 41, 0, 0];
        for value in [8u32, 8, 0, 0, 8, 8, 0, 0] {
            siz.extend_from_slice(&value.to_be_bytes());
        }
        siz.extend_from_slice(&[0, 1, 7, 1, 1]);
        bytes.extend_from_slice(&siz);
        // COD.
        bytes.extend_from_slice(&[0xff, 0x52, 0, 12, 0, 0, 0, 1, 0, 1, 4, 4, 0, 1]);
        // QCD.
        bytes.extend_from_slice(&[0xff, 0x5c, 0, 6, 0x20, 0x40, 0x48, 0x48]);
        // SOT + SOD + 8 body bytes.
        let psot = 12u32 + 2 + 8;
        bytes.extend_from_slice(&[0xff, 0x90, 0, 10, 0, 0]);
        bytes.extend_from_slice(&psot.to_be_bytes());
        bytes.extend_from_slice(&[0, 1, 0xff, 0x93]);
        bytes.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        bytes.extend_from_slice(&[0xff, 0xd9]);
        bytes
    }

    #[test]
    fn layout_finds_main_header_and_tile_body() {
        let bytes = tiny_codestream();
        let layout = J2kLayout::parse(&bytes).expect("layout");
        assert_eq!(layout.codestream_start, 0);
        let codes = layout
            .main_header
            .iter()
            .map(|segment| segment.code)
            .collect::<Vec<_>>();
        assert_eq!(codes, [0x51, 0x52, 0x5c]);
        assert_eq!(layout.tile_parts.len(), 1);
        let body = layout.tile_parts[0].body.clone();
        assert_eq!(&bytes[body], &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(!layout.is_htj2k(&bytes));
    }

    #[test]
    fn cases_regenerate_from_their_ids() {
        let bytes = tiny_codestream();
        let body_start = bytes.len() - 10;
        let payload = body_start + 2..body_start + 6;
        let cleanup = body_start..body_start + 8;
        let seeds = [J2kSeed::new(
            "tiny",
            bytes,
            J2kTargets {
                payloads: vec![payload],
                ht_cleanup: vec![cleanup],
                ht_refinement: Vec::new(),
            },
        )];
        let cases = j2k_cases(&seeds, 200);
        assert_eq!(cases.len(), 200);
        for case in &cases {
            let again = j2k_case_by_id(&seeds, &case.id).expect("regenerate case");
            assert_eq!(again.bytes, case.bytes, "{}", case.id);
        }
        let distinct = cases
            .iter()
            .map(|case| case.bytes.clone())
            .collect::<std::collections::BTreeSet<_>>();
        assert!(
            distinct.len() > 100,
            "only {} distinct cases",
            distinct.len()
        );
    }

    #[test]
    fn payload_mutations_only_touch_payload_bytes() {
        let bytes = tiny_codestream();
        let body_start = bytes.len() - 10;
        let payload = body_start + 2..body_start + 6;
        let seeds = [J2kSeed::new(
            "tiny",
            bytes.clone(),
            J2kTargets {
                payloads: vec![payload.clone()],
                ..J2kTargets::default()
            },
        )];
        for case in j2k_cases(&seeds, 400)
            .iter()
            .filter(|case| case.mutation.starts_with("payload-"))
        {
            assert_eq!(case.bytes.len(), bytes.len(), "{}", case.id);
            for (at, (old, new)) in bytes.iter().zip(&case.bytes).enumerate() {
                assert!(
                    old == new || payload.contains(&at),
                    "{} changed {at}",
                    case.id
                );
            }
        }
    }
}
