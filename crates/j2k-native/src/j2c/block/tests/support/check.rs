// SPDX-License-Identifier: MIT OR Apache-2.0

//! Runs the crate and the reference on the same data and compares everything
//! they return.

use std::fmt::Debug;

use crate::j2c::block::{Block, BlockDecoder, Coded, Error, Mode, Orientation, Sample, Segment};

use super::reference;

pub(crate) const ORIENTATIONS: [Orientation; 4] = [
    Orientation::LL,
    Orientation::HL,
    Orientation::LH,
    Orientation::HH,
];

/// Bytes and pass count of each segment.
pub(crate) type Segments = Vec<(Vec<u8>, u32)>;

/// Number of passes for a block with `bitplanes` bit-planes.
pub(crate) fn all_passes(bitplanes: u32) -> u32 {
    (3 * bitplanes).saturating_sub(2)
}

/// What strict mode has to report: the first thing that is wrong. A pass is
/// either raw or has a symbol, so the two never have the same number.
fn expected_error(model: &reference::Model) -> Option<Error> {
    let stuffing = model.bad_stuffing.first().map(|&pass| {
        let pass = pass as u8;
        (pass, Error::RawStuffing { pass })
    });
    let symbol = model.bad_symbols.first().map(|&pass| {
        let pass = pass as u8;
        (pass, Error::SegmentationSymbol { pass })
    });
    let first = stuffing
        .into_iter()
        .chain(symbol)
        .min_by_key(|error| error.0);
    first.map(|error| error.1)
}

/// Decodes with the crate in both modes and with the reference.
pub(crate) fn compare<T: Sample + PartialEq + Debug>(
    decoder: &mut BlockDecoder,
    block: &Block,
    bitplanes: u32,
    passes: u32,
    segments: &Segments,
) {
    let context = || format!("{block:?} bitplanes {bitplanes} passes {passes}");
    let borrowed: Vec<(&[u8], u32)> = segments.iter().map(|(d, n)| (&d[..], *n)).collect();
    let model = reference::decode(
        block.width,
        block.height,
        block.orientation,
        block.style,
        bitplanes,
        passes,
        &borrowed,
    );
    let error = expected_error(&model);
    let segments: Vec<Segment> = borrowed
        .iter()
        .map(|&(data, passes)| Segment {
            data,
            passes: passes as u8,
        })
        .collect();
    let coded = Coded {
        bitplanes: bitplanes as u8,
        passes: passes as u8,
        segments: segments.iter().copied(),
    };

    // A few unused samples after each row must stay untouched.
    let stride = block.width + 3;
    let marker = T::new(true, 0x5A5A);
    for mode in [Mode::Lenient, Mode::Strict] {
        let mut out = vec![marker; stride * block.height];
        let decoded = match (
            decoder.decode(block, coded.clone(), mode, &mut out, stride),
            error,
        ) {
            (Err(found), Some(expected)) if mode == Mode::Strict => {
                assert_eq!(found, expected, "{}", context());
                assert!(out.iter().all(|sample| *sample == marker));
                continue;
            }
            (result, None) => result.unwrap(),
            (result, _) => {
                assert_eq!(
                    mode,
                    Mode::Lenient,
                    "strict mode missed {error:?}: {}",
                    context()
                );
                result.unwrap()
            }
        };
        assert_eq!(
            usize::from(decoded.wrong_segmentation_symbols()),
            model.bad_symbols.len(),
            "{}",
            context()
        );
        for (at, sample) in out.iter().enumerate() {
            let (x, y) = (at % stride, at / stride);
            if x >= block.width {
                assert_eq!(*sample, marker);
                continue;
            }
            let from = y * block.width + x;
            let expected = T::new(model.negative()[from], model.magnitude[from]);
            assert_eq!(*sample, expected, "({x}, {y}) in {}", context());
            let lowest = decoded.lowest_plane(x, y).map(u32::from);
            assert_eq!(
                lowest,
                Some(model.lowest[from]),
                "lowest plane of ({x}, {y}) in {}",
                context()
            );
            if let Some(uniform) = decoded.uniform_lowest_plane() {
                assert_eq!(u32::from(uniform), model.lowest[from]);
            }
        }
        assert_eq!(decoded.lowest_plane(block.width, 0), None);
        assert_eq!(decoded.lowest_plane(0, block.height), None);
    }
}

/// Cuts `data` into segments for `passes` passes as the style demands, with the
/// given lengths.
pub(crate) fn cut_segments(
    block: &Block,
    passes: u32,
    mut next: impl FnMut() -> Vec<u8>,
) -> Segments {
    let mut segments = Vec::new();
    let mut count = 0;
    for pass in 0..passes {
        count += 1;
        if reference::segment_ends(block.style, pass) || pass + 1 == passes {
            segments.push((next(), count));
            count = 0;
        }
    }
    segments
}
