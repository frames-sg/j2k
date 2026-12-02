// SPDX-License-Identifier: MIT OR Apache-2.0

//! JPEG mutations aimed at what GPU decoders read: entropy-coded scan data,
//! restart markers and intervals, and the tables and frame fields that size
//! kernel work. Truncation, length-field, splice, and whole-file bit flips
//! cover the rest.

use std::ops::Range;

use super::{
    flip_bits_in, flip_bits_in_range, interesting_byte, parse_case_id, schedule_cases,
    MalformedCase, SplitMix64,
};

const SOI: u8 = 0xd8;
const EOI: u8 = 0xd9;
const SOS: u8 = 0xda;
const DQT: u8 = 0xdb;
const DHT: u8 = 0xc4;
const DRI: u8 = 0xdd;

/// One marker segment with a length field.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JpegSegment {
    /// Marker code (the byte after `0xFF`).
    pub marker: u8,
    /// Offset of the `0xFF` byte.
    pub at: usize,
    /// Exclusive end of the segment.
    pub end: usize,
}

/// Marker layout of a JPEG file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JpegLayout {
    /// Marker segments in file order, `SOS` headers included.
    pub segments: Vec<JpegSegment>,
    /// Entropy-coded data after each `SOS` header, restart markers included.
    pub scans: Vec<Range<usize>>,
    /// Offsets of `RSTn` markers inside scans.
    pub restarts: Vec<usize>,
}

fn be16(bytes: &[u8], at: usize) -> Option<usize> {
    Some(usize::from(u16::from_be_bytes([
        *bytes.get(at)?,
        *bytes.get(at + 1)?,
    ])))
}

fn is_sof(marker: u8) -> bool {
    matches!(marker, 0xc0..=0xcf) && !matches!(marker, 0xc4 | 0xc8 | 0xcc)
}

impl JpegLayout {
    /// Parse the marker layout, or `None` when the input does not start with
    /// `SOI` and well-formed marker segments.
    #[must_use]
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.get(..2) != Some(&[0xff, SOI]) {
            return None;
        }
        let mut layout = Self {
            segments: Vec::new(),
            scans: Vec::new(),
            restarts: Vec::new(),
        };
        let mut at = 2usize;
        while at + 1 < bytes.len() {
            if bytes[at] != 0xff {
                return None;
            }
            let marker = bytes[at + 1];
            if marker == 0xff {
                at += 1;
                continue;
            }
            if marker == EOI {
                break;
            }
            let length = be16(bytes, at + 2)?;
            let end = at.checked_add(2 + length)?;
            if length < 2 || end > bytes.len() {
                return None;
            }
            layout.segments.push(JpegSegment { marker, at, end });
            at = end;
            if marker == SOS {
                at = layout.scan_end(bytes, end);
            }
        }
        (!layout.scans.is_empty()).then_some(layout)
    }

    fn scan_end(&mut self, bytes: &[u8], start: usize) -> usize {
        let mut at = start;
        while at + 1 < bytes.len() {
            if bytes[at] != 0xff {
                at += 1;
                continue;
            }
            match bytes[at + 1] {
                0x00 => at += 2,
                0xd0..=0xd7 => {
                    self.restarts.push(at);
                    at += 2;
                }
                0xff => at += 1,
                _ => break,
            }
        }
        let end = if at + 1 < bytes.len() {
            at
        } else {
            bytes.len()
        };
        self.scans.push(start..end);
        end
    }

    fn segments_of(&self, marker: u8) -> Vec<JpegSegment> {
        self.segments
            .iter()
            .filter(|segment| segment.marker == marker)
            .cloned()
            .collect()
    }

    fn sof(&self) -> Option<JpegSegment> {
        self.segments
            .iter()
            .find(|segment| is_sof(segment.marker))
            .cloned()
    }

    /// Scan data with restart markers cut out.
    fn entropy_ranges(&self) -> Vec<Range<usize>> {
        let mut ranges = Vec::new();
        for scan in &self.scans {
            let mut cursor = scan.start;
            for &restart in self
                .restarts
                .iter()
                .filter(|restart| scan.contains(*restart))
            {
                if restart > cursor {
                    ranges.push(cursor..restart);
                }
                cursor = restart + 2;
            }
            if cursor < scan.end {
                ranges.push(cursor..scan.end);
            }
        }
        ranges
    }
}

/// A valid JPEG seed.
#[derive(Clone, Debug)]
pub struct JpegSeed {
    /// Unique name without `/`.
    pub name: String,
    /// Seed bytes.
    pub bytes: Vec<u8>,
}

impl JpegSeed {
    /// A named seed.
    ///
    /// # Panics
    ///
    /// Panics when `name` contains `/`.
    #[must_use]
    pub fn new(name: impl Into<String>, bytes: Vec<u8>) -> Self {
        let name = name.into();
        assert!(!name.contains('/'), "seed name {name} must not contain '/'");
        Self { name, bytes }
    }
}

/// JPEG mutation families.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JpegMutation {
    /// The unmodified seed.
    Identity,
    /// Flip 1-8 bits in entropy-coded data.
    ScanBitFlip,
    /// Set 1-4 entropy-coded bytes to boundary or random values.
    ScanByteSet,
    /// Replace a run with random bytes, `0xFF` stuffed with `0x00`.
    ScanStuffedRun,
    /// Fill a run with `0x00` or stuffed `0xFF` bytes.
    ScanFillRun,
    /// Delete or duplicate a run of entropy-coded bytes.
    ScanSplice,
    /// Renumber, drop, or insert an `RSTn` marker.
    Restart,
    /// Change or insert the restart interval.
    Dri,
    /// Edit quantization table entries or precision.
    Dqt,
    /// Edit Huffman code counts or symbols.
    Dht,
    /// Edit frame precision, size, component count, or sampling.
    Sof,
    /// Edit scan component selectors, table selectors, or spectral fields.
    Sos,
    /// Truncate, optionally re-terminating with `EOI`.
    Truncate,
    /// Edit a segment length.
    LengthField,
    /// Flip 1-16 bits anywhere in the file.
    FileBitFlip,
}

const JPEG_SCHEDULE: &[JpegMutation] = &[
    JpegMutation::ScanBitFlip,
    JpegMutation::Restart,
    JpegMutation::ScanByteSet,
    JpegMutation::Dqt,
    JpegMutation::ScanStuffedRun,
    JpegMutation::Dri,
    JpegMutation::ScanBitFlip,
    JpegMutation::Sof,
    JpegMutation::ScanFillRun,
    JpegMutation::Restart,
    JpegMutation::Truncate,
    JpegMutation::ScanSplice,
    JpegMutation::Dht,
    JpegMutation::ScanBitFlip,
    JpegMutation::Sos,
    JpegMutation::LengthField,
    JpegMutation::ScanByteSet,
    JpegMutation::Dqt,
    JpegMutation::FileBitFlip,
];

impl JpegMutation {
    const ALL: [Self; 15] = [
        Self::Identity,
        Self::ScanBitFlip,
        Self::ScanByteSet,
        Self::ScanStuffedRun,
        Self::ScanFillRun,
        Self::ScanSplice,
        Self::Restart,
        Self::Dri,
        Self::Dqt,
        Self::Dht,
        Self::Sof,
        Self::Sos,
        Self::Truncate,
        Self::LengthField,
        Self::FileBitFlip,
    ];

    /// Stable name used in case ids.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Identity => "identity",
            Self::ScanBitFlip => "scan-bitflip",
            Self::ScanByteSet => "scan-byteset",
            Self::ScanStuffedRun => "scan-stuffed-run",
            Self::ScanFillRun => "scan-fill-run",
            Self::ScanSplice => "scan-splice",
            Self::Restart => "restart",
            Self::Dri => "dri",
            Self::Dqt => "dqt",
            Self::Dht => "dht",
            Self::Sof => "sof",
            Self::Sos => "sos",
            Self::Truncate => "truncate",
            Self::LengthField => "length-field",
            Self::FileBitFlip => "file-bitflip",
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|mutation| mutation.name() == name)
    }

    fn applies_to(self, layout: Option<&JpegLayout>) -> bool {
        match self {
            Self::Identity | Self::Truncate | Self::FileBitFlip => true,
            Self::Restart => layout.is_some_and(|layout| !layout.restarts.is_empty()),
            _ => layout.is_some(),
        }
    }
}

/// Generate `count` cases over `seeds`.
#[must_use]
pub fn jpeg_cases(seeds: &[JpegSeed], count: usize) -> Vec<MalformedCase> {
    let layouts = seeds
        .iter()
        .map(|seed| JpegLayout::parse(&seed.bytes))
        .collect::<Vec<_>>();
    schedule_cases(
        seeds.len(),
        count,
        |seed| {
            JPEG_SCHEDULE
                .iter()
                .copied()
                .filter(|mutation| mutation.applies_to(layouts[seed].as_ref()))
                .collect()
        },
        JpegMutation::Identity,
        |seed, mutation, index| build_case(&seeds[seed], layouts[seed].as_ref(), mutation, index),
    )
}

/// Regenerate the case named `id` from `seeds`.
#[must_use]
pub fn jpeg_case_by_id(seeds: &[JpegSeed], id: &str) -> Option<MalformedCase> {
    let (codec, seed_name, mutation, index) = parse_case_id(id)?;
    if codec != "jpeg" {
        return None;
    }
    let seed = seeds.iter().find(|seed| seed.name == seed_name)?;
    let mutation = JpegMutation::from_name(mutation)?;
    let layout = JpegLayout::parse(&seed.bytes);
    Some(build_case(seed, layout.as_ref(), mutation, index))
}

fn build_case(
    seed: &JpegSeed,
    layout: Option<&JpegLayout>,
    mutation: JpegMutation,
    index: usize,
) -> MalformedCase {
    let id = format!("jpeg/{}/{}/{index}", seed.name, mutation.name());
    let mut rng = SplitMix64::from_id(&id);
    let bytes = match layout {
        Some(layout) => mutate(&seed.bytes, layout, mutation, &mut rng),
        None => mutate_unparsed(&seed.bytes, mutation, &mut rng),
    };
    MalformedCase {
        id,
        seed: seed.name.clone(),
        mutation: mutation.name(),
        bytes,
    }
}

fn mutate_unparsed(bytes: &[u8], mutation: JpegMutation, rng: &mut SplitMix64) -> Vec<u8> {
    let mut out = bytes.to_vec();
    match mutation {
        JpegMutation::Truncate => out.truncate(rng.below(bytes.len().max(1))),
        JpegMutation::Identity => {}
        _ => {
            let count = rng.range_inclusive(1, 16);
            flip_bits_in_range(&mut out, 0..bytes.len(), count, rng);
        }
    }
    out
}

fn stuffed_random(run: usize, rng: &mut SplitMix64) -> Vec<u8> {
    let mut out = Vec::with_capacity(run + run / 8);
    for _ in 0..run {
        let byte = rng.byte();
        out.push(byte);
        if byte == 0xff {
            out.push(0x00);
        }
    }
    out
}

fn mutate(
    bytes: &[u8],
    layout: &JpegLayout,
    mutation: JpegMutation,
    rng: &mut SplitMix64,
) -> Vec<u8> {
    let mut out = bytes.to_vec();
    let entropy = layout.entropy_ranges();
    match mutation {
        JpegMutation::Identity => {}
        JpegMutation::ScanBitFlip => {
            let count = rng.range_inclusive(1, 8);
            flip_bits_in(&mut out, &entropy, count, rng);
        }
        JpegMutation::ScanByteSet => {
            for _ in 0..rng.range_inclusive(1, 4) {
                if let Some(range) = rng.pick(&entropy).cloned() {
                    let at = range.start + rng.below(range.len());
                    // Keep stuffing intact so the scan still ends where it did.
                    if out[at] != 0xff && (at == 0 || out[at - 1] != 0xff) {
                        out[at] = interesting_byte(rng) & 0xfe;
                    }
                }
            }
        }
        JpegMutation::ScanStuffedRun | JpegMutation::ScanFillRun => {
            if let Some(range) = rng.pick(&entropy).cloned() {
                let at = range.start + rng.below(range.len());
                let run = rng.range_inclusive(1, 64).min(range.end - at);
                let replacement = if mutation == JpegMutation::ScanStuffedRun {
                    stuffed_random(run, rng)
                } else if rng.chance(1, 2) {
                    vec![0x00; run]
                } else {
                    [0xff, 0x00].repeat(run.div_ceil(2))
                };
                out.splice(at..at + run, replacement);
            }
        }
        JpegMutation::ScanSplice => {
            if let Some(range) = rng.pick(&entropy).cloned() {
                let at = range.start + rng.below(range.len());
                let run = rng.range_inclusive(1, 32).min(range.end - at);
                if rng.chance(1, 2) {
                    out.drain(at..at + run);
                } else {
                    let copy = out[at..at + run].to_vec();
                    out.splice(at..at, copy);
                }
            }
        }
        JpegMutation::Restart => mutate_restart(&mut out, layout, &entropy, rng),
        JpegMutation::Dri => mutate_dri(&mut out, layout, rng),
        JpegMutation::Dqt => mutate_table(&mut out, &layout.segments_of(DQT), rng),
        JpegMutation::Dht => mutate_table(&mut out, &layout.segments_of(DHT), rng),
        JpegMutation::Sof => mutate_sof(&mut out, layout, rng),
        JpegMutation::Sos => {
            if let Some(sos) = rng.pick(&layout.segments_of(SOS)).cloned() {
                let target = sos.at + 4 + rng.below((sos.end - sos.at).saturating_sub(4).max(1));
                if target < sos.end {
                    out[target] = interesting_byte(rng);
                }
            }
        }
        JpegMutation::Truncate => {
            let cut = match rng.pick(&layout.scans).cloned() {
                Some(scan) if rng.chance(3, 4) && !scan.is_empty() => {
                    scan.start + rng.below(scan.len())
                }
                _ => rng.below(bytes.len().max(1)),
            };
            out.truncate(cut);
            if rng.chance(1, 2) {
                out.extend_from_slice(&[0xff, EOI]);
            }
        }
        JpegMutation::LengthField => {
            if let Some(segment) = rng.pick(&layout.segments).cloned() {
                let length = be16(&out, segment.at + 2).unwrap_or(0);
                let value = match rng.below(5) {
                    0 => 0,
                    1 => 2,
                    2 => length.saturating_sub(rng.range_inclusive(1, 8)),
                    3 => length + rng.range_inclusive(1, 8),
                    _ => 0xffff,
                };
                let value = u16::try_from(value.min(0xffff)).expect("clamped u16");
                out[segment.at + 2..segment.at + 4].copy_from_slice(&value.to_be_bytes());
            }
        }
        JpegMutation::FileBitFlip => {
            let count = rng.range_inclusive(1, 16);
            flip_bits_in_range(&mut out, 0..bytes.len(), count, rng);
        }
    }
    out
}

fn mutate_restart(
    out: &mut Vec<u8>,
    layout: &JpegLayout,
    entropy: &[Range<usize>],
    rng: &mut SplitMix64,
) {
    let Some(&restart) = rng.pick(&layout.restarts) else {
        return;
    };
    match rng.below(3) {
        0 => {
            let current = out[restart + 1];
            let mut next = 0xd0 + u8::try_from(rng.below(8)).expect("RST index");
            if next == current {
                next = 0xd0 + ((current - 0xd0 + 1) & 7);
            }
            out[restart + 1] = next;
        }
        1 => {
            out.drain(restart..restart + 2);
        }
        _ => {
            if let Some(range) = rng.pick(entropy).cloned() {
                let at = range.start + rng.below(range.len());
                if out[at] != 0x00 || at == 0 || out[at - 1] != 0xff {
                    let marker = 0xd0 + u8::try_from(rng.below(8)).expect("RST index");
                    out.splice(at..at, [0xff, marker]);
                }
            }
        }
    }
}

fn mutate_dri(out: &mut Vec<u8>, layout: &JpegLayout, rng: &mut SplitMix64) {
    let random = rng.below(0x10000);
    let value = *rng
        .pick(&[0usize, 1, 2, 3, 7, 255, 0xffff, random])
        .expect("interval");
    let value = u16::try_from(value).expect("restart interval fits u16");
    if let Some(dri) = layout.segments_of(DRI).first() {
        out[dri.at + 4..dri.at + 6].copy_from_slice(&value.to_be_bytes());
        return;
    }
    // Insert a DRI segment before the first SOS.
    if let Some(sos) = layout.segments_of(SOS).first() {
        let mut segment = vec![0xff, DRI, 0x00, 0x04];
        segment.extend_from_slice(&value.to_be_bytes());
        out.splice(sos.at..sos.at, segment);
    }
}

fn mutate_table(out: &mut [u8], segments: &[JpegSegment], rng: &mut SplitMix64) {
    let Some(segment) = rng.pick(segments).cloned() else {
        return;
    };
    let body = segment.at + 4..segment.end;
    if body.is_empty() {
        return;
    }
    for _ in 0..rng.range_inclusive(1, 3) {
        let at = body.start + rng.below(body.len());
        out[at] = interesting_byte(rng);
    }
}

fn mutate_sof(out: &mut [u8], layout: &JpegLayout, rng: &mut SplitMix64) {
    let Some(sof) = layout.sof() else {
        return;
    };
    let at = sof.at;
    let components = usize::from(out.get(at + 9).copied().unwrap_or(0));
    match rng.below(5) {
        0 => out[at + 4] = *rng.pick(&[0, 2, 8, 12, 16, 255]).expect("precision"),
        1 | 2 if components > 0 && at + 10 + 3 * components <= sof.end => {
            let component = rng.below(components);
            let sampling = *rng
                .pick(&[
                    0x00, 0x11, 0x12, 0x21, 0x22, 0x14, 0x41, 0x44, 0x13, 0x31, 0xff,
                ])
                .expect("sampling");
            out[at + 11 + 3 * component] = sampling;
        }
        3 => {
            // Height or width.
            let field = at + 5 + 2 * rng.below(2);
            let value = be16(out, field).unwrap_or(0);
            let next = match rng.below(4) {
                0 => 0,
                1 => value + rng.range_inclusive(1, 17),
                2 => value.saturating_sub(rng.range_inclusive(1, 17)),
                _ => 0xffff,
            };
            let next = u16::try_from(next.min(0xffff)).expect("clamped u16");
            out[field..field + 2].copy_from_slice(&next.to_be_bytes());
        }
        _ if components > 0 && at + 10 + 3 * components <= sof.end => {
            // Quantization table selector.
            let component = rng.below(components);
            out[at + 12 + 3 * component] = *rng.pick(&[1, 2, 3, 4, 255]).expect("table");
        }
        _ => out[at + 9] = *rng.pick(&[0, 2, 4, 255]).expect("components"),
    }
}

#[cfg(test)]
mod tests {
    use super::{jpeg_case_by_id, jpeg_cases, JpegLayout, JpegSeed};
    use crate::{JPEG_BASELINE_444_RESTART_67X45, JPEG_GRAYSCALE_8X8};

    #[test]
    fn layout_finds_scans_and_restart_markers() {
        let layout = JpegLayout::parse(JPEG_BASELINE_444_RESTART_67X45).expect("layout");
        assert_eq!(layout.scans.len(), 1);
        assert_ne!(layout.restarts.len(), 0);
        for &restart in &layout.restarts {
            assert_eq!(JPEG_BASELINE_444_RESTART_67X45[restart], 0xff);
            assert!(matches!(
                JPEG_BASELINE_444_RESTART_67X45[restart + 1],
                0xd0..=0xd7
            ));
        }
        let scan = layout.scans[0].clone();
        assert_eq!(
            &JPEG_BASELINE_444_RESTART_67X45[scan.end..scan.end + 2],
            &[0xff, 0xd9]
        );
    }

    #[test]
    fn cases_regenerate_from_their_ids() {
        let seeds = [
            JpegSeed::new("restart", JPEG_BASELINE_444_RESTART_67X45.to_vec()),
            JpegSeed::new("gray", JPEG_GRAYSCALE_8X8.to_vec()),
        ];
        let cases = jpeg_cases(&seeds, 300);
        assert_eq!(cases.len(), 300);
        for case in &cases {
            let again = jpeg_case_by_id(&seeds, &case.id).expect("regenerate");
            assert_eq!(again.bytes, case.bytes, "{}", case.id);
        }
        assert!(cases.iter().any(|case| case.mutation == "restart"));
    }
}
