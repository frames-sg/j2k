// SPDX-License-Identifier: MIT OR Apache-2.0

use j2k::BatchLayout;
use j2k_cuda_j2k_engine::{CudaJ2kStoreRgbNativeJob, CudaJ2kStoreRgbaNativeJob};

use crate::decoder::CudaHtj2kTransform;

/// The exact-native store's transform selector. The wavelet, not `mct`,
/// decides whether centered samples round before the level shift: 9/7 output
/// without MCT still rounds ties-to-even first, as the CPU store does.
pub(super) fn transform_selector(mct: bool, transform: CudaHtj2kTransform) -> u32 {
    match (mct, transform) {
        (false, CudaHtj2kTransform::Reversible53) => 0,
        (true, CudaHtj2kTransform::Reversible53) => 1,
        (true, CudaHtj2kTransform::Irreversible97) => 2,
        (false, CudaHtj2kTransform::Irreversible97) => 3,
    }
}

// RGB and RGBA retain their distinct kernel ABI records. The three color
// channels and the destination are described identically in both records.
macro_rules! define_native_color_store_job {
    ($name:ident, $job:ident, $channels:literal $(, alpha = $alpha:literal)?) => {
        pub(super) fn $name(
            stores: [&crate::CudaHtj2kStoreStep; $channels],
            bit_depths: [u8; $channels],
            addends: [f32; $channels],
            layout: BatchLayout,
            transform: u32,
        ) -> $job {
            let width = |store: &crate::CudaHtj2kStoreStep| {
                store.input_rect.x1.saturating_sub(store.input_rect.x0)
            };
            $job {
                input_width0: width(stores[0]),
                input_width1: width(stores[1]),
                input_width2: width(stores[2]),
                source_x0: stores[0].source_x,
                source_y0: stores[0].source_y,
                source_x1: stores[1].source_x,
                source_y1: stores[1].source_y,
                source_x2: stores[2].source_x,
                source_y2: stores[2].source_y,
                addend0: addends[0],
                addend1: addends[1],
                addend2: addends[2],
                bit_depth0: u32::from(bit_depths[0]),
                bit_depth1: u32::from(bit_depths[1]),
                bit_depth2: u32::from(bit_depths[2]),
                $(
                    input_width3: width(stores[$alpha]),
                    source_x3: stores[$alpha].source_x,
                    source_y3: stores[$alpha].source_y,
                    addend3: addends[$alpha],
                    bit_depth3: u32::from(bit_depths[$alpha]),
                )?
                copy_width: stores[0].copy_width,
                copy_height: stores[0].copy_height,
                output_width: stores[0].output_width,
                output_height: stores[0].output_height,
                output_x: stores[0].output_x,
                output_y: stores[0].output_y,
                layout: match layout {
                    BatchLayout::Nhwc => 0,
                    BatchLayout::Nchw => 1,
                    _ => u32::MAX,
                },
                transform,
                reserved: 0,
            }
        }
    };
}

define_native_color_store_job!(native_store_job, CudaJ2kStoreRgbNativeJob, 3);
define_native_color_store_job!(
    native_rgba_store_job,
    CudaJ2kStoreRgbaNativeJob,
    4,
    alpha = 3
);

pub(super) fn native_level_shift(bit_depth: u8) -> f32 {
    f32::from(1_u16 << bit_depth.saturating_sub(1).min(15))
}
