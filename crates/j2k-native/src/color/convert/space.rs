// SPDX-License-Identifier: MIT OR Apache-2.0

//! Which colour space the channels of an image have, and whether one of them is alpha.
//!
//! The terms are those of Rec. ITU-T T.800, I.5.3.3 to I.5.3.6. The rules are those of the
//! behaviour description, which also covers images that contradict their file header.

/// Whether an image has channel definitions (I.5.3.6), and of which type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum Definitions {
    /// There are none.
    #[default]
    Absent,
    /// There are some, none of them for opacity.
    WithoutOpacity,
    /// At least one has the type opacity or premultiplied opacity.
    WithOpacity,
}

/// An enumerated colour space (I.5.3.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Enumerated {
    /// Greyscale.
    Greyscale,
    /// sRGB.
    Srgb,
    /// e-sRGB.
    Esrgb,
    /// sYCC.
    Sycc,
    /// CMYK.
    Cmyk,
    /// `CIELab`.
    Cielab,
    /// ROMM-RGB.
    RommRgb,
    /// Any other.
    Unsupported,
}

/// The primary colour specification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum Specification {
    /// There is none, or its method is unknown.
    #[default]
    Unknown,
    /// An enumerated colour space.
    Enumerated(Enumerated),
    /// An ICC profile.
    Icc {
        /// The number of channels of the colour space that the profile's header names.
        /// `None` if the header names no known space.
        channels: Option<u8>,
    },
}

/// A palette (I.5.3.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Palette {
    /// The number of columns, which are the channels it makes.
    pub(crate) columns: u32,
    /// Whether the samples are to be replaced by the entries of the palette.
    pub(crate) resolve: bool,
}

/// What [`decide`] looks at.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) struct Header {
    /// The number of components of the codestream.
    pub(crate) components: u32,
    /// The palette, if there is one.
    pub(crate) palette: Option<Palette>,
    /// The primary colour specification.
    pub(crate) specification: Specification,
    /// Whether the specification was read from a file. It is not if there is only a codestream
    /// and the specification was made up for it.
    pub(crate) declared: bool,
    /// The channel definitions.
    pub(crate) definitions: Definitions,
    /// Whether an additional channel without a definition is taken for alpha.
    pub(crate) lenient: bool,
}

/// The colour space of the decoded channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Space {
    /// One channel of grey, or of palette indices.
    Gray,
    /// Red, green and blue.
    Rgb,
    /// Cyan, magenta, yellow and black.
    Cmyk,
    /// The three channels of a ROMM-RGB profile.
    Romm,
    /// The three channels of a `CIELab` profile.
    Lab,
    /// The profile in the file.
    Icc {
        /// Its number of channels.
        channels: u8,
    },
    /// Nothing is known but the number of channels.
    Unknown {
        /// The number of channels, at most 65535.
        channels: u16,
    },
}

impl Space {
    /// The number of channels without alpha.
    #[must_use]
    pub(crate) const fn channels(self) -> u16 {
        match self {
            Self::Gray => 1,
            Self::Rgb | Self::Romm | Self::Lab => 3,
            Self::Cmyk => 4,
            Self::Icc { channels } => channels as u16,
            Self::Unknown { channels } => channels,
        }
    }

    /// The space that a number of channels suggests.
    fn of_count(channels: u32) -> Self {
        match channels {
            1 => Self::Gray,
            3 => Self::Rgb,
            4 => Self::Cmyk,
            _ => Self::unknown(channels),
        }
    }

    fn unknown(channels: u32) -> Self {
        Self::Unknown {
            channels: u16::try_from(channels).unwrap_or(u16::MAX),
        }
    }
}

/// The result of [`decide`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Decision {
    /// The colour space.
    pub(crate) space: Space,
    /// Whether there is an alpha channel after the colours.
    pub(crate) alpha: bool,
    /// How many components at the end are to be ignored.
    pub(crate) ignored: u32,
    /// Whether a component was taken for alpha only because the decoder is lenient.
    pub(crate) recovered: bool,
}

/// Why [`decide`] has no answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub(crate) enum SpaceError {
    /// The enumerated colour space is not supported.
    Unsupported,
}

/// Finds the colour space, whether there is alpha, and what to ignore.
///
/// # Errors
///
/// Only for an unsupported enumerated colour space, and not if there is a palette that is not
/// to be resolved: palette indices are grey whatever the colours are.
pub(crate) fn decide(header: &Header) -> Result<Decision, SpaceError> {
    if matches!(header.palette, Some(Palette { resolve: false, .. })) {
        return Ok(Decision::plain(Space::Gray, false));
    }
    let alpha = header.definitions == Definitions::WithOpacity;
    let stated = Decision::plain(stated_space(header)?, alpha);
    let expected = u32::from(stated.space.channels()) + u32::from(alpha);
    if header.palette.is_some() || header.components == expected {
        return Ok(stated);
    }
    Ok(reconcile(header, stated, expected))
}

impl Decision {
    const fn plain(space: Space, alpha: bool) -> Self {
        Self {
            space,
            alpha,
            ignored: 0,
            recovered: false,
        }
    }
}

/// The space of the specification alone.
fn stated_space(header: &Header) -> Result<Space, SpaceError> {
    Ok(match header.specification {
        Specification::Unknown => Space::of_count(
            header
                .palette
                .map_or(header.components, |palette| palette.columns),
        ),
        Specification::Icc {
            channels: Some(channels),
        } => Space::Icc { channels },
        Specification::Icc { channels: None } => Space::Rgb,
        Specification::Enumerated(space) => match space {
            Enumerated::Greyscale => Space::Gray,
            Enumerated::Srgb | Enumerated::Esrgb | Enumerated::Sycc => Space::Rgb,
            Enumerated::Cmyk => Space::Cmyk,
            Enumerated::Cielab => Space::Lab,
            Enumerated::RommRgb => Space::Romm,
            Enumerated::Unsupported => return Err(SpaceError::Unsupported),
        },
    })
}

/// The decision if the number of components is not the `expected` one.
fn reconcile(header: &Header, stated: Decision, expected: u32) -> Decision {
    let components = header.components;
    if header.lenient && !stated.alpha && components == expected + 1 {
        return Decision {
            alpha: true,
            recovered: true,
            ..stated
        };
    }
    let certain = header.declared
        && header.definitions == Definitions::Absent
        && header.specification != Specification::Unknown;
    if certain && components > expected {
        return Decision {
            ignored: components - expected,
            ..stated
        };
    }
    let space = match (components, stated.alpha) {
        (1, _) | (2, true) => Space::Gray,
        (3, _) | (4, true) => Space::Rgb,
        (4, false) => Space::Cmyk,
        _ => Space::unknown(components),
    };
    Decision { space, ..stated }
}
