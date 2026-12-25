// SPDX-License-Identifier: MIT OR Apache-2.0

mod planes;
mod progressive;
mod rgba;
mod sampling;
mod scaled;
mod sequential;
mod state;
mod upsample;
mod writers;

pub(super) use self::sampling::lossless_color_sampling;
#[cfg(test)]
use self::upsample::upsample_h2v2_rows_at;

#[cfg(test)]
mod tests;
