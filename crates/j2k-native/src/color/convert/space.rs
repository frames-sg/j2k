// SPDX-License-Identifier: MIT OR Apache-2.0

//! T.800 I.5.3.3–I.5.3.6 define colour spaces, palettes and channel mappings.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum Definitions {
    #[default]
    Absent,
    WithoutOpacity,
    /// Includes both straight and premultiplied opacity.
    WithOpacity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Enumerated {
    Greyscale,
    Srgb,
    Esrgb,
    Sycc,
    Cmyk,
    Cielab,
    RommRgb,
    Unsupported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum Specification {
    /// Also covers a missing colour specification.
    #[default]
    Unknown,
    Enumerated(Enumerated),
    Icc {
        /// `None` means the ICC header names an unknown colour space.
        channels: Option<u8>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Palette {
    /// Each palette column produces one channel.
    pub(crate) columns: u32,
    pub(crate) resolve: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) struct Header {
    pub(crate) components: u32,
    pub(crate) palette: Option<Palette>,
    pub(crate) specification: Specification,
    /// Raw codestreams have no file header to declare a colour space.
    pub(crate) declared: bool,
    pub(crate) definitions: Definitions,
    /// Allow an unlabelled extra channel to supply alpha.
    pub(crate) lenient: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Space {
    Gray,
    Rgb,
    Cmyk,
    Romm,
    Lab,
    Icc {
        /// Excludes any separate alpha channel.
        channels: u8,
    },
    Unknown {
        /// Counts above `u16::MAX` saturate.
        channels: u16,
    },
}

impl Space {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Decision {
    pub(crate) space: Space,
    pub(crate) alpha: bool,
    /// Only trailing components may be ignored.
    pub(crate) ignored: u32,
    /// Set for alpha inferred in lenient mode.
    pub(crate) recovered: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub(crate) enum SpaceError {
    Unsupported,
}

/// Unresolved palette indices use greyscale even if the palette declares an
/// unsupported colour space.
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
