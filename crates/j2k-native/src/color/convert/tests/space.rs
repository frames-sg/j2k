// SPDX-License-Identifier: MIT OR Apache-2.0

//! The decision about the colour space against a second version, over all small inputs.

use crate::color::convert::{
    decide, Decision, Definitions, Enumerated, Header, Palette, Space, SpaceError, Specification,
};
use std::prelude::rust_2021::*;

/// The rules in the order and in the words of the description, with nothing shared.
fn literal(h: &Header) -> Result<Decision, SpaceError> {
    let n = u64::from(h.components);
    let answer = |space, alpha, ignored: u64, recovered| {
        Ok(Decision {
            space,
            alpha,
            ignored: u32::try_from(ignored).unwrap(),
            recovered,
        })
    };
    let unknown = |count: u64| Space::Unknown {
        channels: count.min(65535).try_into().unwrap(),
    };

    // 1.
    if let Some(palette) = h.palette {
        if !palette.resolve {
            return answer(Space::Gray, false, 0, false);
        }
    }
    let alpha = h.definitions == Definitions::WithOpacity;
    let count = if let Some(palette) = h.palette {
        u64::from(palette.columns)
    } else {
        n
    };
    let (space, channels) = match h.specification {
        Specification::Enumerated(Enumerated::Greyscale) => (Space::Gray, 1),
        Specification::Enumerated(Enumerated::Srgb | Enumerated::Esrgb | Enumerated::Sycc)
        | Specification::Icc { channels: None } => (Space::Rgb, 3),
        Specification::Enumerated(Enumerated::Cmyk) => (Space::Cmyk, 4),
        Specification::Enumerated(Enumerated::Cielab) => (Space::Lab, 3),
        Specification::Enumerated(Enumerated::RommRgb) => (Space::Romm, 3),
        Specification::Enumerated(Enumerated::Unsupported) => return Err(SpaceError::Unsupported),
        Specification::Icc {
            channels: Some(channels),
        } => (Space::Icc { channels }, u64::from(channels)),
        Specification::Unknown => match count {
            1 => (Space::Gray, 1),
            3 => (Space::Rgb, 3),
            4 => (Space::Cmyk, 4),
            _ => (unknown(count), count.min(65535)),
        },
    };
    let a = u64::from(alpha);

    // 2.
    if h.palette.is_some() || n == channels + a {
        return answer(space, alpha, 0, false);
    }

    // 3.
    if h.lenient && !alpha && n == channels + 1 {
        return answer(space, true, 0, true);
    }
    let enumerated_or_icc = !matches!(h.specification, Specification::Unknown);
    let no_definitions = matches!(h.definitions, Definitions::Absent);
    if h.declared && no_definitions && enumerated_or_icc && n > channels + a {
        return answer(space, alpha, n - channels - a, false);
    }
    if n == 1 || (n == 2 && alpha) {
        return answer(Space::Gray, alpha, 0, false);
    }
    if n == 3 {
        return answer(Space::Rgb, alpha, 0, false);
    }
    if n == 4 {
        return answer(
            if alpha { Space::Rgb } else { Space::Cmyk },
            alpha,
            0,
            false,
        );
    }
    answer(unknown(n), alpha, 0, false)
}

fn specifications() -> Vec<Specification> {
    use Enumerated::{Cielab, Cmyk, Esrgb, Greyscale, RommRgb, Srgb, Sycc, Unsupported};
    let enumerated = [
        Greyscale,
        Srgb,
        Esrgb,
        Sycc,
        Cmyk,
        Cielab,
        RommRgb,
        Unsupported,
    ];
    let profiles = (0..=6).chain([15, 254, 255]).map(Some).chain([None]);
    core::iter::once(Specification::Unknown)
        .chain(enumerated.map(Specification::Enumerated))
        .chain(profiles.map(|channels| Specification::Icc { channels }))
        .collect()
}

fn palettes() -> Vec<Option<Palette>> {
    let columns = (0..=6).chain([254, 255, 65_534, 65_535, 65_536, u32::MAX]);
    let some =
        columns.flat_map(|columns| [true, false].map(|resolve| Some(Palette { columns, resolve })));
    core::iter::once(None).chain(some).collect()
}

#[test]
fn exhaustive() {
    let numbers = (0..=20).chain([254, 255, 256, 257, 16_384, 65_534, 65_535, 65_536, 65_537]);
    let mut count = 0;
    for components in numbers.chain([u32::MAX - 1, u32::MAX]) {
        for palette in palettes() {
            for specification in specifications() {
                for definitions in [
                    Definitions::Absent,
                    Definitions::WithoutOpacity,
                    Definitions::WithOpacity,
                ] {
                    for flags in 0..4 {
                        let main_header = Header {
                            components,
                            palette,
                            specification,
                            declared: flags & 1 != 0,
                            definitions,
                            lenient: flags & 2 != 0,
                        };
                        assert_eq!(
                            decide(&main_header),
                            literal(&main_header),
                            "{main_header:?}"
                        );
                        count += 1;
                    }
                }
            }
        }
    }
    assert_eq!(count, 32 * 27 * 20 * 3 * 4);
}

fn file(components: u32, space: Enumerated) -> Header {
    Header {
        components,
        specification: Specification::Enumerated(space),
        declared: true,
        ..Header::default()
    }
}

#[test]
fn ordinary_images() {
    let plain = |space| {
        Ok(Decision {
            space,
            alpha: false,
            ignored: 0,
            recovered: false,
        })
    };
    assert_eq!(decide(&file(1, Enumerated::Greyscale)), plain(Space::Gray));
    assert_eq!(decide(&file(3, Enumerated::Sycc)), plain(Space::Rgb));
    assert_eq!(decide(&file(4, Enumerated::Cmyk)), plain(Space::Cmyk));
    assert_eq!(decide(&file(3, Enumerated::Cielab)), plain(Space::Lab));
    assert_eq!(decide(&file(3, Enumerated::RommRgb)), plain(Space::Romm));
    let stream = Header {
        components: 5,
        ..Header::default()
    };
    assert_eq!(decide(&stream), plain(Space::Unknown { channels: 5 }));
}

#[test]
fn additional_components() {
    let main_header = file(4, Enumerated::Srgb);
    let want = Decision {
        space: Space::Rgb,
        alpha: false,
        ignored: 1,
        recovered: false,
    };
    assert_eq!(decide(&main_header), Ok(want));
    let lenient = Header {
        lenient: true,
        ..main_header
    };
    assert_eq!(
        decide(&lenient),
        Ok(Decision {
            alpha: true,
            ignored: 0,
            recovered: true,
            ..want
        })
    );
    let defined = Header {
        definitions: Definitions::WithOpacity,
        ..main_header
    };
    assert_eq!(
        decide(&defined),
        Ok(Decision {
            alpha: true,
            ignored: 0,
            ..want
        })
    );
    let made_up = Header {
        declared: false,
        ..main_header
    };
    assert_eq!(
        decide(&made_up),
        Ok(Decision {
            space: Space::Cmyk,
            ignored: 0,
            ..want
        })
    );
}

#[test]
fn unsupported_space() {
    let main_header = file(3, Enumerated::Unsupported);
    assert_eq!(decide(&main_header), Err(SpaceError::Unsupported));
    let palette = |resolve| Header {
        palette: Some(Palette {
            columns: 3,
            resolve,
        }),
        ..main_header
    };
    assert_eq!(decide(&palette(true)), Err(SpaceError::Unsupported));
    assert_eq!(
        decide(&palette(false)).map(|decision| decision.space),
        Ok(Space::Gray)
    );
}
