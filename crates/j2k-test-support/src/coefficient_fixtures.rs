// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-valued, one-level wavelet inputs for coefficient-encoder tests.

use j2k_types::{
    J2kForwardDwt53Level, J2kForwardDwt53Output, J2kForwardDwt97Level, J2kForwardDwt97Output,
};

macro_rules! zero_dwt {
    ($name:ident, $output:ident, $level:ident) => {
        /// Create one decomposition level for an all-zero image.
        pub fn $name(width: u32, height: u32) -> $output {
            let low_width = width.div_ceil(2);
            let low_height = height.div_ceil(2);
            let high_width = width / 2;
            let high_height = height / 2;

            $output {
                ll: vec![0.0; (low_width * low_height) as usize],
                ll_width: low_width,
                ll_height: low_height,
                levels: vec![$level {
                    hl: vec![0.0; (high_width * low_height) as usize],
                    lh: vec![0.0; (low_width * high_height) as usize],
                    hh: vec![0.0; (high_width * high_height) as usize],
                    width,
                    height,
                    low_width,
                    low_height,
                    high_width,
                    high_height,
                }],
            }
        }
    };
}

zero_dwt!(zero_dwt53, J2kForwardDwt53Output, J2kForwardDwt53Level);
zero_dwt!(zero_dwt97, J2kForwardDwt97Output, J2kForwardDwt97Level);
