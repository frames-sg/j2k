// SPDX-License-Identifier: MIT OR Apache-2.0

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kValidateBytesParams {
    pub(crate) byte_len: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct J2kValidateBytesStatus {
    pub(crate) code: u32,
    pub(crate) index: u32,
    pub(crate) expected: u32,
    pub(crate) actual: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kCopyInterleavedParams {
    pub(crate) src_width: u32,
    pub(crate) src_height: u32,
    pub(crate) src_stride: u32,
    pub(crate) dst_width: u32,
    pub(crate) dst_height: u32,
    pub(crate) dst_stride: u32,
    pub(crate) bytes_per_pixel: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kCopyRowsParams {
    pub(crate) row_bytes: u32,
    pub(crate) rows: u32,
    pub(crate) src_offset: u32,
    pub(crate) src_stride: u32,
    pub(crate) dst_offset: u32,
    pub(crate) dst_stride: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kLosslessDeinterleaveParams {
    pub(crate) src_width: u32,
    pub(crate) src_height: u32,
    pub(crate) src_stride: u32,
    pub(crate) dst_width: u32,
    pub(crate) dst_height: u32,
    pub(crate) components: u32,
    pub(crate) bytes_per_sample: u32,
    pub(crate) bit_depth: u32,
    pub(crate) sample_offset: u32,
    pub(crate) signed_samples: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kFusedInputMctParams {
    pub(crate) len: u32,
    pub(crate) bytes_per_sample: u32,
    pub(crate) bit_depth: u32,
    pub(crate) sample_offset: u32,
    pub(crate) signed_samples: u32,
    pub(crate) reversible: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct J2kLosslessCoefficientJob {
    pub(crate) coefficient_offset: u32,
    pub(crate) component: u32,
    pub(crate) subband_x: u32,
    pub(crate) subband_y: u32,
    pub(crate) block_x: u32,
    pub(crate) block_y: u32,
    pub(crate) block_width: u32,
    pub(crate) block_height: u32,
    pub(crate) full_width: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kPackParams {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) out_stride: u32,
    pub(crate) output_channels: u32,
    pub(crate) opaque_alpha: u32,
    pub(crate) max_values: [f32; 4],
    pub(crate) u8_scales: [f32; 4],
    pub(crate) u16_scales: [f32; 4],
    /// Bit `c` is set when channel `c` stores signed samples.
    pub(crate) signed_mask: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kMctRgb8PackParams {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) out_stride: u32,
    pub(crate) transform: u32,
    pub(crate) addends: [f32; 3],
    pub(crate) max_values: [f32; 3],
    pub(crate) u8_scales: [f32; 3],
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kBatchedMctRgb8PackParams {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) out_stride: u32,
    pub(crate) transform: u32,
    pub(crate) batch_count: u32,
    pub(crate) plane_stride: u32,
    pub(crate) output_stride: u32,
    pub(crate) addends: [f32; 3],
    pub(crate) max_values: [f32; 3],
    pub(crate) u8_scales: [f32; 3],
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kRepeatedGrayPackParams {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) out_stride: u32,
    pub(crate) batch_count: u32,
    pub(crate) max_value: f32,
    pub(crate) u8_scale: f32,
    pub(crate) u16_scale: f32,
    pub(crate) is_signed: u32,
}
#[cfg(target_os = "macos")]
pub(crate) const J2K_CLASSIC_STATUS_OK: u32 = 0;
#[cfg(target_os = "macos")]
pub(crate) const J2K_CLASSIC_STATUS_FAIL: u32 = 1;
#[cfg(target_os = "macos")]
pub(crate) const J2K_CLASSIC_STATUS_UNSUPPORTED: u32 = 2;
#[cfg(target_os = "macos")]
pub(crate) const J2K_CLASSIC_STYLE_RESET_CONTEXT_PROBABILITIES: u32 = 1 << 0;
#[cfg(target_os = "macos")]
pub(crate) const J2K_CLASSIC_STYLE_TERMINATION_ON_EACH_PASS: u32 = 1 << 1;
#[cfg(target_os = "macos")]
pub(crate) const J2K_CLASSIC_STYLE_VERTICALLY_CAUSAL_CONTEXT: u32 = 1 << 2;
#[cfg(target_os = "macos")]
pub(crate) const J2K_CLASSIC_STYLE_SEGMENTATION_SYMBOLS: u32 = 1 << 3;
#[cfg(target_os = "macos")]
pub(crate) const J2K_CLASSIC_STYLE_SELECTIVE_ARITHMETIC_CODING_BYPASS: u32 = 1 << 4;
#[cfg(target_os = "macos")]
pub(crate) const J2K_CLASSIC_MAX_WIDTH: u32 = 64;
#[cfg(target_os = "macos")]
pub(crate) const J2K_CLASSIC_MAX_HEIGHT: u32 = 64;
#[cfg(target_os = "macos")]
pub(crate) const J2K_CLASSIC_MAX_COEFF_COUNT: usize =
    (J2K_CLASSIC_MAX_WIDTH as usize + 2) * (J2K_CLASSIC_MAX_HEIGHT as usize + 2);
#[cfg(target_os = "macos")]
pub(crate) const J2K_CLASSIC_ENCODE_32_MAX_WIDTH: u32 = 32;
#[cfg(target_os = "macos")]
pub(crate) const J2K_CLASSIC_ENCODE_32_MAX_HEIGHT: u32 = 32;

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kClassicCleanupBatchJob {
    pub(crate) coded_offset: u32,
    pub(crate) coded_len: u32,
    pub(crate) segment_offset: u32,
    pub(crate) segment_count: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) output_stride: u32,
    pub(crate) output_offset: u32,
    pub(crate) missing_msbs: u32,
    pub(crate) total_bitplanes: u32,
    pub(crate) roi_shift: u32,
    pub(crate) number_of_coding_passes: u32,
    pub(crate) sub_band_type: u32,
    pub(crate) style_flags: u32,
    pub(crate) strict: u32,
    pub(crate) irreversible_midpoint: u32,
    pub(crate) dequantization_step: f32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kClassicSegment {
    pub(crate) data_offset: u32,
    pub(crate) data_length: u32,
    pub(crate) start_coding_pass: u32,
    pub(crate) end_coding_pass: u32,
    pub(crate) use_arithmetic: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct J2kClassicStatus {
    pub(crate) code: u32,
    pub(crate) detail: u32,
    pub(crate) reserved0: u32,
    pub(crate) reserved1: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kIdwtSingleDecompositionParams {
    pub(crate) x0: u32,
    pub(crate) y0: u32,
    pub(crate) output_x: u32,
    pub(crate) output_y: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) ll_x: u32,
    pub(crate) ll_y: u32,
    pub(crate) ll_width: u32,
    pub(crate) ll_height: u32,
    pub(crate) hl_x: u32,
    pub(crate) hl_y: u32,
    pub(crate) hl_width: u32,
    pub(crate) hl_height: u32,
    pub(crate) lh_x: u32,
    pub(crate) lh_y: u32,
    pub(crate) lh_width: u32,
    pub(crate) lh_height: u32,
    pub(crate) hh_x: u32,
    pub(crate) hh_y: u32,
    pub(crate) hh_width: u32,
    pub(crate) hh_height: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kRepeatedIdwtSingleDecompositionParams {
    /// The shader reads the single-image geometry before the per-band strides.
    pub(crate) geometry: J2kIdwtSingleDecompositionParams,
    pub(crate) ll_instance_stride: u32,
    pub(crate) hl_instance_stride: u32,
    pub(crate) lh_instance_stride: u32,
    pub(crate) hh_instance_stride: u32,
    pub(crate) batch_count: u32,
}

#[cfg(target_os = "macos")]
const _: () = {
    use core::mem::{offset_of, size_of};
    assert!(size_of::<J2kIdwtSingleDecompositionParams>() == 22 * size_of::<u32>());
    assert!(
        offset_of!(J2kRepeatedIdwtSingleDecompositionParams, ll_instance_stride)
            == size_of::<J2kIdwtSingleDecompositionParams>()
    );
    assert!(size_of::<J2kRepeatedIdwtSingleDecompositionParams>() == 27 * size_of::<u32>());
};

/// One lifting step of the original per-step 9/7 kernels, now used only by
/// the full-grid reference oracle in the lifting parity tests.
#[cfg(all(test, target_os = "macos"))]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kIdwt97StepParams {
    pub(crate) coefficient: f32,
    pub(crate) parity: u32,
    pub(crate) _reserved0: u32,
    pub(crate) _reserved1: u32,
}

/// All four lifting steps of one 9/7 axis; mirrors `J2kIdwt97LiftSteps` in
/// `idwt.metal`. `first_parity` is the parity step 0 updates; later steps
/// alternate. `high_pass_bits` carries the vertical high-pass scale.
#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kIdwt97LiftSteps {
    pub(crate) coefficients: [f32; 4],
    pub(crate) first_parity: u32,
    pub(crate) high_pass_bits: u32,
    pub(crate) _reserved0: u32,
    pub(crate) _reserved1: u32,
}

#[cfg(target_os = "macos")]
pub(crate) const J2K_MCT_STATUS_OK: u32 = 0;
#[cfg(target_os = "macos")]
pub(crate) const J2K_MCT_STATUS_FAIL: u32 = 1;

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kInverseMctParams {
    pub(crate) _len: u32,
    pub(crate) _transform: u32,
    pub(crate) _addend0: f32,
    pub(crate) _addend1: f32,
    pub(crate) _addend2: f32,
    /// Nonzero rounds irreversible samples ties-to-even before the addend,
    /// as integer output requires; zero keeps float-plane semantics.
    pub(crate) _round_centered: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kForwardRctParams {
    pub(crate) _len: u32,
    pub(crate) _reserved0: u32,
    pub(crate) _reserved1: u32,
    pub(crate) _reserved2: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kForwardIctParams {
    pub(crate) _len: u32,
    pub(crate) _reserved0: u32,
    pub(crate) _reserved1: u32,
    pub(crate) _reserved2: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kQuantizeSubbandParams {
    pub(crate) _len: u32,
    pub(crate) _step_exponent: u32,
    pub(crate) _step_mantissa: u32,
    pub(crate) _range_bits: u32,
    pub(crate) _reversible: u32,
    pub(crate) _reserved0: u32,
    pub(crate) _reserved1: u32,
    pub(crate) _reserved2: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kLossyCoefficientJob {
    pub(crate) coefficient_offset: u32,
    pub(crate) component: u32,
    pub(crate) source_x: u32,
    pub(crate) source_y: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) full_width: u32,
    pub(crate) quantize: J2kQuantizeSubbandParams,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kForwardDwt53Params {
    pub(crate) full_width: u32,
    pub(crate) current_width: u32,
    pub(crate) current_height: u32,
    pub(crate) low_width: u32,
    pub(crate) low_height: u32,
    pub(crate) x_phase: u32,
    pub(crate) y_phase: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kForwardDwt53BatchedParams {
    pub(crate) full_width: u32,
    pub(crate) current_width: u32,
    pub(crate) current_height: u32,
    pub(crate) low_width: u32,
    pub(crate) low_height: u32,
    pub(crate) component_count: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kFusedDwt53LevelParams {
    pub(crate) input: J2kLosslessDeinterleaveParams,
    pub(crate) current_width: u32,
    pub(crate) current_height: u32,
    pub(crate) code_block_width_log2: u32,
    pub(crate) code_block_height_log2: u32,
    pub(crate) first_band: u32,
    pub(crate) from_samples: u32,
    pub(crate) low_to_coefficients: u32,
    pub(crate) forward_rct: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kFusedDwt53Band {
    pub(crate) coefficient_offset: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct J2kMctStatus {
    pub(crate) code: u32,
    pub(crate) detail: u32,
    pub(crate) _reserved0: u32,
    pub(crate) _reserved1: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kStoreParams {
    pub(crate) input_width: u32,
    pub(crate) source_x: u32,
    pub(crate) source_y: u32,
    pub(crate) copy_width: u32,
    pub(crate) copy_height: u32,
    pub(crate) output_width: u32,
    pub(crate) output_x: u32,
    pub(crate) output_y: u32,
    pub(crate) addend: f32,
    /// Nonzero rounds the centered sample ties-to-even before the addend, as
    /// the CPU does for irreversible integer output.
    pub(crate) round_centered: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kRepeatedStoreParams {
    pub(crate) input_width: u32,
    pub(crate) input_height: u32,
    pub(crate) input_instance_stride: u32,
    pub(crate) source_x: u32,
    pub(crate) source_y: u32,
    pub(crate) copy_width: u32,
    pub(crate) copy_height: u32,
    pub(crate) output_width: u32,
    pub(crate) output_height: u32,
    pub(crate) output_x: u32,
    pub(crate) output_y: u32,
    pub(crate) addend: f32,
    pub(crate) batch_count: u32,
    /// See [`J2kStoreParams::round_centered`].
    pub(crate) round_centered: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kRepeatedGrayStoreParams {
    pub(crate) input_width: u32,
    pub(crate) input_height: u32,
    pub(crate) source_x: u32,
    pub(crate) source_y: u32,
    pub(crate) copy_width: u32,
    pub(crate) copy_height: u32,
    pub(crate) output_width: u32,
    pub(crate) output_height: u32,
    pub(crate) output_x: u32,
    pub(crate) output_y: u32,
    pub(crate) addend: f32,
    pub(crate) batch_count: u32,
    pub(crate) max_value: f32,
    pub(crate) u8_scale: f32,
    pub(crate) u16_scale: f32,
    pub(crate) is_signed: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kGrayStoreParams {
    pub(crate) input_width: u32,
    pub(crate) source_x: u32,
    pub(crate) source_y: u32,
    pub(crate) copy_width: u32,
    pub(crate) copy_height: u32,
    pub(crate) output_width: u32,
    pub(crate) output_stride: u32,
    pub(crate) output_item_offset: u32,
    pub(crate) output_x: u32,
    pub(crate) output_y: u32,
    pub(crate) addend: f32,
    pub(crate) max_value: f32,
    pub(crate) u8_scale: f32,
    pub(crate) u16_scale: f32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kNativeColorBatchStoreParams {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) plane_stride: u32,
    pub(crate) output_row_stride: u32,
    pub(crate) output_item_stride: u32,
    pub(crate) batch_count: u32,
    pub(crate) layout: u32,
    pub(crate) mct: u32,
    pub(crate) transform: u32,
    pub(crate) signed: u32,
    pub(crate) bit_depths: [u32; 4],
}

pub(crate) const J2K_HT_STATUS_OK: u32 = 0;
#[cfg(target_os = "macos")]
pub(crate) const J2K_HT_STATUS_FAIL: u32 = 1;
#[cfg(target_os = "macos")]
pub(crate) const J2K_HT_STATUS_UNSUPPORTED: u32 = 2;

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kHtCleanupParams {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) coded_len: u32,
    pub(crate) cleanup_length: u32,
    pub(crate) refinement_length: u32,
    pub(crate) missing_msbs: u32,
    pub(crate) num_bitplanes: u32,
    pub(crate) roi_shift: u32,
    pub(crate) number_of_coding_passes: u32,
    pub(crate) output_stride: u32,
    pub(crate) output_offset: u32,
    pub(crate) dequantization_step: f32,
    pub(crate) stripe_causal: u32,
    pub(crate) irreversible_midpoint: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kHtCleanupBatchJob {
    pub(crate) coded_offset: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) coded_len: u32,
    pub(crate) cleanup_length: u32,
    pub(crate) refinement_length: u32,
    pub(crate) missing_msbs: u32,
    pub(crate) num_bitplanes: u32,
    pub(crate) roi_shift: u32,
    pub(crate) number_of_coding_passes: u32,
    pub(crate) output_stride: u32,
    pub(crate) output_offset: u32,
    pub(crate) dequantization_step: f32,
    pub(crate) stripe_causal: u32,
    pub(crate) irreversible_midpoint: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kHtRepeatedBatchParams {
    pub(crate) job_count: u32,
    pub(crate) output_plane_len: u32,
    pub(crate) batch_count: u32,
}

/// `height` rows of `width` 32-bit words, `stride` words apart, starting at
/// word `offset`, to zero; mirrors `J2kZeroRect` in `buffer_ops.metal`.
#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct J2kZeroRect {
    pub(crate) offset: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) stride: u32,
}

/// Which Tier-1 statuses `j2k_flag_failed_statuses` reads; mirrors
/// `J2kFailedStatusScanParams` in `buffer_ops.metal`.
#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct J2kFailedStatusScanParams {
    pub(crate) count: u32,
    pub(crate) stride_words: u32,
    pub(crate) indexed: u32,
    pub(crate) reserved: u32,
}

/// The pixel bytes of an image group, relative to its first row; mirrors
/// `J2kZeroImageRowsParams` in `buffer_ops.metal`.
#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct J2kZeroImageRowsParams {
    pub(crate) image_stride: u64,
    pub(crate) row_pitch: u64,
    pub(crate) row_bytes: u32,
    pub(crate) rows: u32,
    pub(crate) images: u32,
    pub(crate) reserved: u32,
}

/// One sub-band's cell map for the fused last-level colour kernels: one byte
/// per `1 << shift` square cell from byte `offset`, `row_cells` per row;
/// mirrors `J2kBandCells` in `idwt.metal`.
#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct J2kBandCells {
    pub(crate) offset: u32,
    pub(crate) row_cells: u32,
    pub(crate) shift: u32,
    pub(crate) reserved: u32,
}

/// A stacked grayscale group's final store applied by its last wavelet level;
/// mirrors `J2kStackedGrayStoreParams` in `idwt_store.metal`.
#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct J2kStackedGrayStoreParams {
    pub(crate) source_x: u32,
    pub(crate) source_y: u32,
    pub(crate) copy_width: u32,
    pub(crate) copy_height: u32,
    pub(crate) output_stride: u32,
    pub(crate) image_stride: u32,
    pub(crate) addend: f32,
    pub(crate) round_centered: u32,
    pub(crate) max_value: f32,
    pub(crate) u8_scale: f32,
    pub(crate) u16_scale: f32,
    pub(crate) reserved: u32,
}

/// Blocks per SIMD group for the cooperative HT VLC kernels; mirrors
/// `J2kHtVlcDispatchParams` in `ht_cleanup_simd.metal`.
#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kHtVlcDispatchParams {
    pub(crate) job_count: u32,
    pub(crate) lanes_per_simd: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kClassicRepeatedBatchParams {
    pub(crate) job_count: u32,
    pub(crate) output_plane_len: u32,
    pub(crate) batch_count: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct J2kHtStatus {
    pub(crate) code: u32,
    pub(crate) detail: u32,
    pub(crate) reserved0: u32,
    pub(crate) reserved1: u32,
}

#[cfg(target_os = "macos")]
pub(crate) const J2K_ENCODE_STATUS_OK: u32 = 0;
#[cfg(target_os = "macos")]
pub(crate) const J2K_ENCODE_STATUS_FAIL: u32 = 1;
#[cfg(target_os = "macos")]
pub(crate) const J2K_ENCODE_STATUS_UNSUPPORTED: u32 = 2;
/// Failure details that mean an output buffer was too small, as
/// `encode_bitstream_shared.metal` defines them.
#[cfg(target_os = "macos")]
pub(crate) const J2K_CLASSIC_TIER1_FAIL_PASS_CAPACITY: u32 = 4;
#[cfg(target_os = "macos")]
pub(crate) const J2K_CLASSIC_TIER1_FAIL_SEGMENT_CAPACITY: u32 = 5;
#[cfg(target_os = "macos")]
pub(crate) const J2K_CODESTREAM_FAIL_TILE_CAPACITY: u32 = 2;
#[cfg(target_os = "macos")]
pub(crate) const J2K_CODESTREAM_FAIL_EOC_CAPACITY: u32 = 3;
#[cfg(target_os = "macos")]
pub(crate) const J2K_PACKET_FAIL_HEADER_CAPACITY: u32 = 3;
#[cfg(target_os = "macos")]
pub(crate) const J2K_PACKET_FAIL_STUFFING_CAPACITY: u32 = 4;
#[cfg(target_os = "macos")]
pub(crate) const J2K_PACKET_FAIL_BODY_CAPACITY: u32 = 5;
#[cfg(target_os = "macos")]
pub(crate) const J2K_PACKET_FAIL_TIER1: u32 = 7;

#[cfg(target_os = "macos")]
pub(crate) const J2K_HT_ENCODE_MEL_SIZE: usize = 192;
#[cfg(target_os = "macos")]
pub(crate) const J2K_HT_ENCODE_VLC_SIZE: usize = 3072 - J2K_HT_ENCODE_MEL_SIZE;
#[cfg(target_os = "macos")]
pub(crate) const J2K_HT_ENCODE_MS_SIZE: usize = (16_384usize * 16).div_ceil(15);
#[cfg(target_os = "macos")]
pub(crate) const J2K_HT_ENCODE_BASE_OUTPUT_SIZE: usize = J2K_HT_ENCODE_MS_SIZE
    + J2K_HT_ENCODE_MEL_SIZE
    + J2K_HT_ENCODE_VLC_SIZE
    + J2K_HT_ENCODE_MAX_SAMPLES.div_ceil(8)
    + J2K_HT_ENCODE_MAX_SAMPLES.div_ceil(7);
#[cfg(target_os = "macos")]
pub(crate) const J2K_HT_ENCODE_MAX_SAMPLES: usize = 16_384;
#[cfg(target_os = "macos")]
pub(crate) const J2K_HT_ENCODE_MS_BYTES_PER_SAMPLE_FLOOR: usize = 5;
#[cfg(target_os = "macos")]
pub(crate) const PACKET_PAYLOAD_COPY_BYTES_PER_STRIPE: u32 = 256;
#[cfg(target_os = "macos")]
pub(crate) const PACKET_PAYLOAD_COPY_STRIPES_PER_JOB: u32 = 4;

#[cfg(target_os = "macos")]
pub(crate) const HT_PACKET_CAPACITY_ENV: &str = "J2K_METAL_HT_PACKET_CAPACITY";
#[cfg(target_os = "macos")]
pub(crate) const CLASSIC_TIER1_TOKEN_ARENA_BYTES: usize = 4096;
#[cfg(target_os = "macos")]
pub(crate) const CLASSIC_TIER1_MQ_BYTE_TOKEN_ARENA_BYTES: usize = 8192;
#[cfg(target_os = "macos")]
pub(crate) const CLASSIC_TIER1_TOKEN_SEGMENT_CAPACITY: usize = 48;
#[cfg(target_os = "macos")]
pub(crate) const CLASSIC_TIER1_PASS_PLAN_CAPACITY: usize = 48;
#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kClassicEncodeParams {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) sub_band_type: u32,
    pub(crate) total_bitplanes: u32,
    pub(crate) style_flags: u32,
    pub(crate) output_capacity: u32,
    pub(crate) segment_capacity: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct J2kClassicEncodeBatchJob {
    pub(crate) coefficient_offset: u32,
    pub(crate) output_offset: u32,
    pub(crate) segment_offset: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) sub_band_type: u32,
    pub(crate) total_bitplanes: u32,
    pub(crate) style_flags: u32,
    pub(crate) output_capacity: u32,
    pub(crate) segment_capacity: u32,
}
#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct J2kClassicEncodeStatus {
    pub(crate) code: u32,
    pub(crate) detail: u32,
    pub(crate) data_len: u32,
    pub(crate) number_of_coding_passes: u32,
    pub(crate) missing_bit_planes: u32,
    pub(crate) segment_count: u32,
    pub(crate) reserved0: u32,
    pub(crate) reserved1: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct J2kClassicTier1DensityCounters {
    pub(crate) sigprop_active_candidates: u32,
    pub(crate) sigprop_new_significant: u32,
    pub(crate) magref_active_candidates: u32,
    pub(crate) cleanup_active_candidates: u32,
    pub(crate) cleanup_new_significant: u32,
    pub(crate) cleanup_rlc_stripes: u32,
    pub(crate) cleanup_rlc_zero_stripes: u32,
    pub(crate) arithmetic_sigprop_active_candidates: u32,
    pub(crate) arithmetic_sigprop_new_significant: u32,
    pub(crate) raw_sigprop_active_candidates: u32,
    pub(crate) raw_sigprop_new_significant: u32,
    pub(crate) arithmetic_magref_active_candidates: u32,
    pub(crate) raw_magref_active_candidates: u32,
    pub(crate) reserved0: u32,
    pub(crate) reserved1: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct J2kClassicTier1SymbolPlanCounters {
    pub(crate) code: u32,
    pub(crate) detail: u32,
    pub(crate) coding_passes: u32,
    pub(crate) missing_bit_planes: u32,
    pub(crate) segment_count: u32,
    pub(crate) mq_symbol_count: u32,
    pub(crate) raw_bit_count: u32,
    pub(crate) cleanup_mq_symbol_count: u32,
    pub(crate) sigprop_mq_symbol_count: u32,
    pub(crate) magref_mq_symbol_count: u32,
    pub(crate) raw_sigprop_bit_count: u32,
    pub(crate) raw_magref_bit_count: u32,
    pub(crate) cleanup_sign_symbol_count: u32,
    pub(crate) sigprop_sign_symbol_count: u32,
    pub(crate) mq_symbol_hash: u32,
    pub(crate) raw_bit_hash: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kClassicTier1PassPlanCounters {
    pub(crate) code: u32,
    pub(crate) detail: u32,
    pub(crate) coding_passes: u32,
    pub(crate) missing_bit_planes: u32,
    pub(crate) segment_count: u32,
    pub(crate) mq_symbol_count: u32,
    pub(crate) raw_bit_count: u32,
    pub(crate) nonempty_mq_passes: u32,
    pub(crate) nonempty_raw_passes: u32,
    pub(crate) max_mq_symbols_per_pass: u32,
    pub(crate) max_raw_bits_per_pass: u32,
    pub(crate) reserved0: u32,
    pub(crate) reserved1: u32,
    pub(crate) reserved2: u32,
    pub(crate) reserved3: u32,
    pub(crate) reserved4: u32,
    pub(crate) mq_symbols_by_pass: [u32; CLASSIC_TIER1_PASS_PLAN_CAPACITY],
    pub(crate) raw_bits_by_pass: [u32; CLASSIC_TIER1_PASS_PLAN_CAPACITY],
}

#[cfg(target_os = "macos")]
impl Default for J2kClassicTier1PassPlanCounters {
    fn default() -> Self {
        Self {
            code: 0,
            detail: 0,
            coding_passes: 0,
            missing_bit_planes: 0,
            segment_count: 0,
            mq_symbol_count: 0,
            raw_bit_count: 0,
            nonempty_mq_passes: 0,
            nonempty_raw_passes: 0,
            max_mq_symbols_per_pass: 0,
            max_raw_bits_per_pass: 0,
            reserved0: 0,
            reserved1: 0,
            reserved2: 0,
            reserved3: 0,
            reserved4: 0,
            mq_symbols_by_pass: [0; CLASSIC_TIER1_PASS_PLAN_CAPACITY],
            raw_bits_by_pass: [0; CLASSIC_TIER1_PASS_PLAN_CAPACITY],
        }
    }
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct J2kClassicTier1TokenSegment {
    pub(crate) token_bit_offset: u32,
    pub(crate) token_bit_count: u32,
    pub(crate) pass_range: u32,
    pub(crate) flags: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kHtUvlcEncodeTableEntry {
    pub(crate) pre: u8,
    pub(crate) pre_len: u8,
    pub(crate) suf: u8,
    pub(crate) suf_len: u8,
    pub(crate) ext: u8,
    pub(crate) ext_len: u8,
}

#[cfg(target_os = "macos")]
impl From<j2k_native::HtUvlcTableEntry> for J2kHtUvlcEncodeTableEntry {
    fn from(entry: j2k_native::HtUvlcTableEntry) -> Self {
        Self {
            pre: entry.pre,
            pre_len: entry.pre_len,
            suf: entry.suf,
            suf_len: entry.suf_len,
            ext: entry.ext,
            ext_len: entry.ext_len,
        }
    }
}

#[cfg(target_os = "macos")]
const _: [(); 0] = [(); core::mem::offset_of!(J2kHtUvlcEncodeTableEntry, pre)];
#[cfg(target_os = "macos")]
const _: [(); 1] = [(); core::mem::offset_of!(J2kHtUvlcEncodeTableEntry, pre_len)];
#[cfg(target_os = "macos")]
const _: [(); 2] = [(); core::mem::offset_of!(J2kHtUvlcEncodeTableEntry, suf)];
#[cfg(target_os = "macos")]
const _: [(); 3] = [(); core::mem::offset_of!(J2kHtUvlcEncodeTableEntry, suf_len)];
#[cfg(target_os = "macos")]
const _: [(); 4] = [(); core::mem::offset_of!(J2kHtUvlcEncodeTableEntry, ext)];
#[cfg(target_os = "macos")]
const _: [(); 5] = [(); core::mem::offset_of!(J2kHtUvlcEncodeTableEntry, ext_len)];
#[cfg(target_os = "macos")]
const _: [(); core::mem::size_of::<J2kHtUvlcEncodeTableEntry>()] =
    [(); core::mem::offset_of!(J2kHtUvlcEncodeTableEntry, ext_len) + core::mem::size_of::<u8>()];

#[cfg(target_os = "macos")]
// SAFETY: The compile-time field-offset and final-field-end equalities above
// prove this six-u8 upload row has no internal or tail padding. Every u8 bit
// pattern is valid, and the Metal kernel indexes the table as six bytes/row.
unsafe impl j2k_core::accelerator::GpuAbi for J2kHtUvlcEncodeTableEntry {
    const NAME: &'static str = "J2kHtUvlcEncodeTableEntry";
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kHtEncodeParams {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) total_bitplanes: u32,
    pub(crate) cleanup_bitplane: u32,
    pub(crate) target_coding_passes: u32,
    pub(crate) output_capacity: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct J2kHtEncodeBatchJob {
    pub(crate) coefficient_offset: u32,
    pub(crate) output_offset: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) total_bitplanes: u32,
    pub(crate) cleanup_bitplane: u32,
    pub(crate) target_coding_passes: u32,
    pub(crate) output_capacity: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct J2kHtEncodeStatus {
    pub(crate) code: u32,
    pub(crate) detail: u32,
    pub(crate) data_len: u32,
    pub(crate) num_coding_passes: u32,
    pub(crate) num_zero_bitplanes: u32,
    pub(crate) cleanup_length: u32,
    pub(crate) sigprop_length: u32,
    pub(crate) magref_length: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kPacketEncodeParams {
    pub(crate) resolution_count: u32,
    pub(crate) num_layers: u32,
    pub(crate) num_components: u32,
    pub(crate) code_block_count: u32,
    pub(crate) subband_count: u32,
    pub(crate) descriptor_count: u32,
    pub(crate) output_capacity: u32,
    pub(crate) header_capacity: u32,
    pub(crate) scratch_node_capacity: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kBatchedPacketEncodeJob {
    pub(crate) resolution_offset: u32,
    pub(crate) subband_offset: u32,
    pub(crate) block_offset: u32,
    pub(crate) descriptor_offset: u32,
    pub(crate) state_block_offset: u32,
    pub(crate) output_offset: u32,
    pub(crate) header_offset: u32,
    pub(crate) scratch_offset: u32,
    pub(crate) payload_copy_offset: u32,
    pub(crate) payload_copy_capacity: u32,
    pub(crate) resolution_count: u32,
    pub(crate) num_layers: u32,
    pub(crate) num_components: u32,
    pub(crate) code_block_count: u32,
    pub(crate) subband_count: u32,
    pub(crate) descriptor_count: u32,
    pub(crate) output_capacity: u32,
    pub(crate) header_capacity: u32,
    pub(crate) scratch_node_capacity: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kPacketPayloadCopyJob {
    pub(crate) src_offset: u32,
    pub(crate) dst_offset: u32,
    pub(crate) byte_len: u32,
    pub(crate) reserved0: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct J2kPacketPayloadCopyParams {
    pub(crate) bytes_per_thread: u32,
    pub(crate) stripes_per_job: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kPacketDescriptor {
    pub(crate) packet_index: u32,
    pub(crate) state_index: u32,
    pub(crate) layer: u32,
    pub(crate) resolution: u32,
    pub(crate) component: u32,
    pub(crate) precinct_lo: u32,
    pub(crate) precinct_hi: u32,
    pub(crate) state_block_offset: u32,
}

#[cfg(target_os = "macos")]
pub(super) const fn split_u64_words(value: u64) -> (u32, u32) {
    let bytes = value.to_le_bytes();
    (
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
    )
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kPacketResolution {
    pub(crate) subband_offset: u32,
    pub(crate) subband_count: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kPacketSubband {
    pub(crate) block_offset: u32,
    pub(crate) block_count: u32,
    pub(crate) num_cbs_x: u32,
    pub(crate) num_cbs_y: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kPacketBlock {
    pub(crate) data_offset: u32,
    pub(crate) data_len: u32,
    pub(crate) num_coding_passes: u32,
    pub(crate) num_zero_bitplanes: u32,
    pub(crate) previously_included: u32,
    pub(crate) l_block: u32,
    pub(crate) block_coding_mode: u32,
    /// Tier-1 failure detail when `block_coding_mode` is invalid; otherwise a
    /// resident HT block's cleanup magnitude bit width, zero for host blocks.
    pub(crate) aux: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kResidentPacketBlock {
    pub(crate) tier1_job_index: u32,
    pub(crate) previously_included: u32,
    pub(crate) l_block: u32,
    pub(crate) block_coding_mode: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kResidentPacketBlockParams {
    pub(crate) block_count: u32,
    pub(crate) tier1_job_count: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct J2kPacketStateBlock {
    pub(crate) previously_included: u32,
    pub(crate) l_block: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct J2kPacketEncodeStatus {
    pub(crate) code: u32,
    pub(crate) detail: u32,
    pub(crate) data_len: u32,
    pub(crate) reserved0: u32,
    pub(crate) payload_copy_bytes: u32,
    pub(crate) payload_copy_small_jobs: u32,
    pub(crate) payload_copy_medium_jobs: u32,
    pub(crate) payload_copy_large_jobs: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct J2kLosslessCodestreamAssemblyParams {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) num_components: u32,
    pub(crate) bit_depth: u32,
    pub(crate) signed_samples: u32,
    pub(crate) num_decomposition_levels: u32,
    pub(crate) use_mct: u32,
    pub(crate) guard_bits: u32,
    pub(crate) progression_order: u32,
    pub(crate) write_tlm: u32,
    pub(crate) high_throughput: u32,
    pub(crate) code_block_style: u32,
    pub(crate) code_block_width_exp: u32,
    pub(crate) code_block_height_exp: u32,
    pub(crate) output_capacity: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct J2kBatchedCodestreamAssemblyJob {
    pub(crate) tile_data_offset: u32,
    pub(crate) codestream_offset: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) num_components: u32,
    pub(crate) bit_depth: u32,
    pub(crate) signed_samples: u32,
    pub(crate) num_decomposition_levels: u32,
    pub(crate) use_mct: u32,
    pub(crate) guard_bits: u32,
    pub(crate) progression_order: u32,
    pub(crate) write_tlm: u32,
    pub(crate) high_throughput: u32,
    pub(crate) code_block_style: u32,
    pub(crate) code_block_width_exp: u32,
    pub(crate) code_block_height_exp: u32,
    pub(crate) output_capacity: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct J2kCodestreamAssemblyStatus {
    pub(crate) code: u32,
    pub(crate) detail: u32,
    pub(crate) data_len: u32,
    pub(crate) reserved0: u32,
}

#[cfg(target_os = "macos")]
macro_rules! impl_gpu_readback_abi {
    ($($ty:ty),+ $(,)?) => {
        $(
            // SAFETY: Each listed type is `#[repr(C)]`, `Copy`, and contains
            // only numeric scalar/array fields mirrored by the Metal shader
            // declarations, so every bit pattern is a valid value. The tests
            // below assert the host-read status layouts; Metal compilation and
            // route-specific runtime parity provide additional coverage for
            // parameter and job layouts.
            unsafe impl j2k_core::accelerator::GpuAbi for $ty {
                const NAME: &'static str = stringify!($ty);
            }
        )+
    };
}

#[cfg(target_os = "macos")]
impl_gpu_readback_abi!(
    J2kValidateBytesParams,
    J2kValidateBytesStatus,
    J2kCopyInterleavedParams,
    J2kCopyRowsParams,
    J2kLosslessDeinterleaveParams,
    J2kFusedInputMctParams,
    J2kLosslessCoefficientJob,
    J2kPackParams,
    J2kMctRgb8PackParams,
    J2kBatchedMctRgb8PackParams,
    J2kRepeatedGrayPackParams,
    J2kClassicCleanupBatchJob,
    J2kClassicSegment,
    J2kClassicStatus,
    J2kIdwtSingleDecompositionParams,
    J2kRepeatedIdwtSingleDecompositionParams,
    J2kIdwt97LiftSteps,
    J2kInverseMctParams,
    J2kForwardRctParams,
    J2kForwardIctParams,
    J2kQuantizeSubbandParams,
    J2kLossyCoefficientJob,
    J2kForwardDwt53Params,
    J2kForwardDwt53BatchedParams,
    J2kFusedDwt53LevelParams,
    J2kFusedDwt53Band,
    J2kMctStatus,
    J2kStoreParams,
    J2kRepeatedStoreParams,
    J2kRepeatedGrayStoreParams,
    J2kGrayStoreParams,
    J2kNativeColorBatchStoreParams,
    J2kHtCleanupParams,
    J2kHtCleanupBatchJob,
    J2kHtRepeatedBatchParams,
    J2kHtVlcDispatchParams,
    J2kZeroRect,
    J2kFailedStatusScanParams,
    J2kZeroImageRowsParams,
    J2kBandCells,
    J2kStackedGrayStoreParams,
    J2kClassicRepeatedBatchParams,
    J2kHtStatus,
    J2kClassicEncodeParams,
    J2kClassicEncodeBatchJob,
    J2kClassicEncodeStatus,
    J2kClassicTier1DensityCounters,
    J2kClassicTier1SymbolPlanCounters,
    J2kClassicTier1PassPlanCounters,
    J2kClassicTier1TokenSegment,
    J2kHtEncodeParams,
    J2kHtEncodeBatchJob,
    J2kHtEncodeStatus,
    J2kPacketEncodeParams,
    J2kBatchedPacketEncodeJob,
    J2kPacketPayloadCopyJob,
    J2kPacketPayloadCopyParams,
    J2kPacketDescriptor,
    J2kPacketResolution,
    J2kPacketSubband,
    J2kPacketBlock,
    J2kResidentPacketBlock,
    J2kResidentPacketBlockParams,
    J2kPacketStateBlock,
    J2kPacketEncodeStatus,
    J2kLosslessCodestreamAssemblyParams,
    J2kBatchedCodestreamAssemblyJob,
    J2kCodestreamAssemblyStatus,
);

#[cfg(all(test, target_os = "macos"))]
impl_gpu_readback_abi!(J2kIdwt97StepParams);

#[cfg(all(test, target_os = "macos"))]
mod gpu_readback_abi_tests {
    use core::mem::{align_of, offset_of, size_of};

    use super::*;

    macro_rules! assert_u32_abi {
        ($ty:ty, $size:expr) => {{
            assert_eq!(size_of::<$ty>(), $size, "{} size", stringify!($ty));
            assert_eq!(align_of::<$ty>(), 4, "{} alignment", stringify!($ty));
        }};
    }

    #[test]
    fn readback_layouts_match_metal_shader_abi() {
        assert_u32_abi!(J2kValidateBytesStatus, 16);
        assert_u32_abi!(J2kClassicSegment, 20);
        assert_u32_abi!(J2kClassicStatus, 16);
        assert_u32_abi!(J2kMctStatus, 16);
        assert_u32_abi!(J2kHtStatus, 16);
        assert_u32_abi!(J2kClassicEncodeStatus, 32);
        assert_u32_abi!(J2kClassicTier1DensityCounters, 60);
        assert_u32_abi!(J2kClassicTier1SymbolPlanCounters, 64);
        assert_u32_abi!(J2kClassicTier1PassPlanCounters, 448);
        assert_u32_abi!(J2kClassicTier1TokenSegment, 16);
        assert_u32_abi!(J2kHtEncodeStatus, 32);
        assert_u32_abi!(J2kPacketEncodeStatus, 32);
        assert_u32_abi!(J2kCodestreamAssemblyStatus, 16);

        assert_eq!(offset_of!(J2kValidateBytesStatus, actual), 12);
        assert_eq!(offset_of!(J2kClassicSegment, use_arithmetic), 16);
        assert_eq!(offset_of!(J2kClassicEncodeStatus, reserved1), 28);
        assert_eq!(offset_of!(J2kClassicTier1DensityCounters, reserved1), 56);
        assert_eq!(
            offset_of!(J2kClassicTier1SymbolPlanCounters, raw_bit_hash),
            60
        );
        assert_eq!(
            offset_of!(J2kClassicTier1PassPlanCounters, mq_symbols_by_pass),
            64
        );
        assert_eq!(
            offset_of!(J2kClassicTier1PassPlanCounters, raw_bits_by_pass),
            256
        );
        assert_eq!(offset_of!(J2kHtEncodeStatus, magref_length), 28);
        assert_eq!(
            offset_of!(J2kPacketEncodeStatus, payload_copy_large_jobs),
            28
        );
        assert_eq!(offset_of!(J2kCodestreamAssemblyStatus, reserved0), 12);
    }

    #[test]
    fn ht_uvlc_upload_rows_match_the_canonical_packed_table() {
        let rows = (*j2k_native::ht_uvlc_encode_table()).map(J2kHtUvlcEncodeTableEntry::from);
        let bytes =
            <J2kHtUvlcEncodeTableEntry as j2k_core::accelerator::GpuAbi>::slice_as_bytes(&rows);

        assert_eq!(size_of::<J2kHtUvlcEncodeTableEntry>(), 6);
        assert_eq!(align_of::<J2kHtUvlcEncodeTableEntry>(), 1);
        assert_eq!(bytes, j2k_native::ht_uvlc_encode_table_bytes());
    }
}

#[cfg(test)]
mod shared_shader_constants {
    use super::{
        J2K_CLASSIC_TIER1_FAIL_PASS_CAPACITY, J2K_CLASSIC_TIER1_FAIL_SEGMENT_CAPACITY,
        J2K_CODESTREAM_FAIL_EOC_CAPACITY, J2K_CODESTREAM_FAIL_TILE_CAPACITY,
        J2K_PACKET_FAIL_BODY_CAPACITY, J2K_PACKET_FAIL_HEADER_CAPACITY,
        J2K_PACKET_FAIL_STUFFING_CAPACITY, J2K_PACKET_FAIL_TIER1,
    };

    /// The host classifies kernel failures by these details, so each must
    /// equal the shader constant of its name, and the kernels must write the
    /// name rather than a bare number.
    #[test]
    fn encode_failure_details_match_the_shared_shader_constants() {
        let shared = include_str!("../encode_bitstream_shared.metal");
        let kernels = [
            include_str!("../encode_bitstream_classic_core.metal"),
            include_str!("../encode_bitstream_packetize.metal"),
        ]
        .concat();
        for (name, value) in [
            (
                "J2K_CLASSIC_TIER1_FAIL_PASS_CAPACITY",
                J2K_CLASSIC_TIER1_FAIL_PASS_CAPACITY,
            ),
            (
                "J2K_CLASSIC_TIER1_FAIL_SEGMENT_CAPACITY",
                J2K_CLASSIC_TIER1_FAIL_SEGMENT_CAPACITY,
            ),
            (
                "J2K_CODESTREAM_FAIL_TILE_CAPACITY",
                J2K_CODESTREAM_FAIL_TILE_CAPACITY,
            ),
            (
                "J2K_CODESTREAM_FAIL_EOC_CAPACITY",
                J2K_CODESTREAM_FAIL_EOC_CAPACITY,
            ),
            (
                "J2K_PACKET_FAIL_HEADER_CAPACITY",
                J2K_PACKET_FAIL_HEADER_CAPACITY,
            ),
            (
                "J2K_PACKET_FAIL_STUFFING_CAPACITY",
                J2K_PACKET_FAIL_STUFFING_CAPACITY,
            ),
            (
                "J2K_PACKET_FAIL_BODY_CAPACITY",
                J2K_PACKET_FAIL_BODY_CAPACITY,
            ),
            ("J2K_PACKET_FAIL_TIER1", J2K_PACKET_FAIL_TIER1),
        ] {
            let declaration = format!("constant uint {name} = {value}u;");
            assert!(shared.contains(&declaration), "missing `{declaration}`");
            assert!(kernels.contains(name), "no kernel writes {name}");
        }
    }
}
