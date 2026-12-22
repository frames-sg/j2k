/*!
Internal pure-Rust JPEG 2000 codec engine for `j2k`.

This module tree was imported from the `dicom-toolkit-jpeg2000` 0.5.0 crate and
adapted in-repo so `j2k` no longer depends on an external production decoder crate.

`dicom-toolkit-jpeg2000` is the JPEG 2000 engine used by `dicom-toolkit-rs`.
It is a maintained fork of the original `hayro-jpeg2000` project with
DICOM-focused extensions, including native-bit-depth decode for 8/12/16-bit
images and pure-Rust JPEG 2000 encoding.

The crate can decode raw JPEG 2000 codestreams (`.j2c`) and still-image JP2/JPH
wrappers. It implements the JPEG 2000 core coding system (ISO/IEC 15444-1) and
HTJ2K block coding (ISO/IEC 15444-15) through the support boundary documented in
`book/format-support.md`. The remaining declared gaps are tracked there.

The crate offers both a high-level 8-bit decode path for general image use and
a native-bit-depth decode path for integrations such as DICOM, plus encoder APIs
for emitting raw JPEG 2000 and HTJ2K codestreams.

# Example
```rust,no_run
use j2k_native::{DecodeSettings, Image};

let data = std::fs::read("image.jp2").unwrap();
let image = Image::new(&data, &DecodeSettings::default()).unwrap();

println!(
    "{}x{} image in {:?} with alpha={}",
    image.width(),
    image.height(),
    image.color_space(),
    image.has_alpha(),
);

let bitmap = image.decode().unwrap();
```

# Testing
What this crate supports, and the tests behind each entry, are listed in
`book/format-support.md`. ITU-T T.803 conformance results are in
`book/conformance.md`.

# Performance
Benchmark commands, results, and the machines they ran on are in
`book/performance.md`.

# Safety
Unsafe code is forbidden in this crate via a crate-level attribute. Its
dependencies are not all free of it: the default `simd` feature uses the
[`fearless_simd`](https://github.com/linebender/fearless_simd) crate and the
default `parallel` feature uses `rayon`. Disabling them selects the scalar and
serial paths, at the cost of worse performance.

The crate is `no_std` compatible but requires an allocator to be available.
*/

#![cfg_attr(all(not(feature = "std"), not(test)), no_std)]
#![forbid(unsafe_code)]
#![forbid(missing_docs)]
extern crate alloc;

#[cfg(test)]
use alloc::vec;
use alloc::vec::Vec;

use crate::error::bail;
#[cfg(test)]
use crate::jp2::colr::CieLab;

macro_rules! define_ht_code_block_job {
    (
        $(#[$meta:meta])*
        pub struct $name:ident $(<$lt:lifetime>)? {
            $($prefix:tt)*
        }
    ) => {
        $(#[$meta])*
        pub struct $name $(<$lt>)? {
            $($prefix)*
            /// Cleanup segment length in bytes.
            pub cleanup_length: u32,
            /// Refinement segment length in bytes.
            pub refinement_length: u32,
            /// Code-block width in samples.
            pub width: u32,
            /// Code-block height in samples.
            pub height: u32,
            /// Output row stride, in samples, for the target sub-band storage.
            pub output_stride: usize,
            /// Missing most-significant bit planes for this code block.
            pub missing_bit_planes: u8,
            /// Number of coding passes present for this code block.
            pub number_of_coding_passes: u8,
            /// Total coded bitplanes for the parent sub-band.
            pub num_bitplanes: u8,
            /// Region-of-interest maxshift value from RGN marker metadata.
            pub roi_shift: u8,
            /// Whether vertically causal context was enabled.
            pub stripe_causal: bool,
            /// Whether strict decode validation is enabled for the parent image.
            pub strict: bool,
            /// Dequantization step to apply to decoded coefficients.
            pub dequantization_step: f32,
        }
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __j2k_component_plane_metadata_accessors {
    () => {
        /// Width and height of this decoded plane in output samples.
        #[must_use]
        pub fn dimensions(&self) -> (u32, u32) {
            self.dimensions
        }

        /// Horizontal and vertical SIZ sampling factors (`XRsiz`, `YRsiz`).
        #[must_use]
        pub fn sampling(&self) -> (u8, u8) {
            self.sampling
        }

        /// Bit depth of this component plane.
        #[must_use]
        pub fn bit_depth(&self) -> u8 {
            self.bit_depth
        }

        /// Whether this component plane stores signed sample values.
        #[must_use]
        pub fn signed(&self) -> bool {
            self.signed
        }
    };
}
mod backend;
mod color;
mod control;
mod error;
#[doc(hidden)]
pub use control::DecodeOperationControl;
mod ht_adapter;
mod inspect;
#[macro_use]
pub(crate) mod log;
mod direct_cpu;
mod direct_plan;
mod direct_roi;
#[doc(hidden)]
pub mod encode_rules;
pub(crate) mod math;
#[doc(hidden)]
pub mod packet_math;
pub(crate) mod profile;
mod roi;
pub(crate) mod writer;
#[cfg(test)]
use crate::math::{dispatch, Level};
#[cfg(test)]
use color::cielab_to_rgb;
#[doc(hidden)]
pub use color::pack_rgb8;
pub(crate) use color::{
    convert_color_space, interleave_and_convert_after_mct, interleave_and_convert_region,
    resolve_alpha_and_color_space, resolve_palette_indices, validate_and_reorder_channels,
    validate_interleaved_output_buffer, ResolvedColor,
};
pub use color::{
    Bitmap, ColorSpace, ComponentPlane, DecodedComponents, DecodedNativeComponents,
    NativeComponentPlane, RawBitmap,
};
#[doc(hidden)]
pub use color::{
    ComponentPlaneParts, ComponentRowSink, IntegerComponentRows, NativeComponentPlaneParts,
};
#[doc(hidden)]
pub use color::{DecodedComponentsParts, DecodedNativeComponentsParts};
#[doc(hidden)]
pub use direct_cpu::{
    execute_direct_color_plan_rgb8_into, execute_direct_color_plan_rgba8_into,
    execute_referenced_classic_entropy_job, execute_referenced_classic_native,
    execute_referenced_classic_plan, execute_referenced_classic_plan_from_payloads,
    execute_referenced_htj2k_entropy_job, execute_referenced_htj2k_native,
    execute_referenced_htj2k_plan, execute_referenced_htj2k_plan_from_payloads,
    finish_referenced_classic_staged, finish_referenced_classic_tile_staged,
    finish_referenced_htj2k_staged, finish_referenced_htj2k_tile_staged,
    prepare_referenced_classic_entropy_workspace, prepare_referenced_classic_staged,
    prepare_referenced_classic_tile_staged, prepare_referenced_htj2k_entropy_workspace,
    prepare_referenced_htj2k_staged, prepare_referenced_htj2k_tile_staged,
    referenced_classic_native_output_execution_bytes, referenced_classic_plan_execution_bytes,
    referenced_htj2k_native_output_execution_bytes, referenced_htj2k_plan_execution_bytes,
    J2kDirectCodeBlockIndex, J2kDirectCpuEntropyWorkspace, J2kDirectCpuScratch,
    J2kDirectDecodedComponents, J2kDirectDecodedPlane,
};
#[doc(hidden)]
pub use direct_plan::{
    HtCodeBlockPayloadRanges, HtOwnedCodeBlockBatchJob, HtOwnedSubBandPlan,
    J2kClassicCodeBlockPayload, J2kCodestreamRange, J2kDirectBandId, J2kDirectColorPlan,
    J2kDirectGrayscalePlan, J2kDirectGrayscaleStep, J2kDirectIdwtStep, J2kDirectRgbaPlan,
    J2kDirectStoreStep, J2kOwnedCodeBlockBatchJob, J2kOwnedSubBandPlan, J2kReferencedClassicPlan,
    J2kReferencedHtj2kPlan, J2kReferencedImageGeometry, J2kReferencedPayloadRecordSpan,
    J2kReferencedTileGeometry, J2kReferencedTilePlan,
};
#[doc(hidden)]
pub use direct_roi::{
    idwt_required_input_window_for_rects, idwt_required_input_windows, idwt_required_output_margin,
    idwt_required_regions, window_referenced_classic_plan_to_stores,
    window_referenced_classic_plan_to_stores_with_retained_baseline,
    window_referenced_htj2k_plan_to_stores,
    window_referenced_htj2k_plan_to_stores_with_retained_baseline, J2kIdwtRequiredInputWindows,
    J2kRequiredBandRegion,
};
#[doc(hidden)]
pub use inspect::ParsedCodestreamHeader;
pub use inspect::{
    inspect_htj2k_capabilities, inspect_j2k_codestream_header, inspect_j2k_coding_style,
    inspect_j2k_reference_grid, looks_like_j2k_codestream, J2kCodestreamCodingStyle,
    J2kCodestreamComponentHeader, J2kCodestreamHeaderError, J2kCodestreamHeaderMetadata,
    J2kCodestreamReferenceGrid,
};
#[doc(hidden)]
pub use j2c::capabilities::required_magnitude_bound as htj2k_required_magnitude_bound;
pub use j2c::capabilities::{Htj2kCapabilities, Htj2kCapabilityMode, J2kCorrespondingProfile};
#[doc(hidden)]
pub use jp2::{
    extract_jp2_codestream_payload, inspect_jp2_container,
    inspect_jp2_container_with_operation_control, inspect_jp2_container_with_settings,
    Jp2ChannelAssociation, Jp2ChannelDefinition, Jp2ChannelType, Jp2ColorSpec, Jp2ComponentMapping,
    Jp2ComponentMappingType, Jp2ComponentMetadata, Jp2Container, Jp2FileKind, Jp2FileMetadata,
    Jp2ImageHeaderMetadata, Jp2OutputMetadata, Jp2PaletteColumn, Jp2PaletteMetadata,
};
#[doc(hidden)]
pub use math::{
    at_simd_level, round_clamped_native, sample_as_u8_native, signed_native_bounds,
    unsigned_native_max,
};
#[doc(hidden)]
pub use roi::idwt_band_index;
pub(crate) use roi::{add_roi_shift_to_bitplanes, apply_roi_maxshift_inverse_i64, validate_roi};
#[cfg(test)]
pub(crate) use roi::{apply_roi_maxshift_inverse_f32, apply_roi_maxshift_inverse_i32};

pub use error::{
    ColorError, DecodeError, DecodeErrorClass, DecodingError, DirectPlanUnsupportedReason,
    EncodeError, EncodeResult, FormatError, MarkerError, Result, TileError, ValidationError,
};
#[cfg(test)]
pub(crate) use j2c::encode::NativeEncodeRetainedInput;
pub use j2c::encode::{
    encode, encode_component_planes_53, encode_htj2k, encode_htj2k_with_qfactor,
    encode_htj2k_with_qfactor_and_accelerator, encode_precomputed_htj2k_53,
    encode_precomputed_htj2k_53_with_accelerator,
    encode_precomputed_htj2k_53_with_accelerator_and_max_host_bytes,
    encode_precomputed_htj2k_53_with_mct, encode_precomputed_htj2k_53_with_mct_and_accelerator,
    encode_precomputed_htj2k_97, encode_precomputed_htj2k_97_batch_owned_with_accelerator,
    encode_precomputed_htj2k_97_batch_owned_with_accelerator_and_max_host_bytes,
    encode_precomputed_htj2k_97_batch_with_accelerator,
    encode_precomputed_htj2k_97_with_accelerator,
    encode_precomputed_htj2k_97_with_accelerator_and_max_host_bytes, encode_precomputed_j2k_53,
    encode_precomputed_j2k_53_with_accelerator, encode_precomputed_j2k_53_with_mct,
    encode_precomputed_j2k_53_with_mct_and_accelerator, encode_preencoded_htj2k_97,
    encode_preencoded_htj2k_97_compact_owned_with_accelerator,
    encode_preencoded_htj2k_97_compact_owned_with_accelerator_and_max_host_bytes,
    encode_preencoded_htj2k_97_compact_owned_with_accelerator_and_max_host_bytes_and_required_magnitude_bound,
    encode_preencoded_htj2k_97_owned_with_accelerator,
    encode_preencoded_htj2k_97_owned_with_accelerator_and_max_host_bytes,
    encode_preencoded_htj2k_97_owned_with_accelerator_and_max_host_bytes_and_required_magnitude_bound,
    encode_preencoded_htj2k_97_with_accelerator, encode_prequantized_htj2k_97,
    encode_prequantized_htj2k_97_with_accelerator,
    encode_prequantized_htj2k_97_with_accelerator_and_max_host_bytes,
    encode_resident_htj2k_with_accelerator, encode_typed_component_planes_53,
    encode_with_accelerator, encode_with_accelerator_and_roi_regions, encode_with_roi_regions,
    irreversible_quantization_profile_scale_ceiling, irreversible_quantization_scale_bounds,
    irreversible_quantization_step_for_subband, EncodeComponentPlane, EncodeOptions,
    EncodeProgressionOrder, EncodeRoiRegion, EncodeTypedComponentPlane, IrreversibleScaleEncoder,
    ResidentHtj2kEncodeError,
};
pub use j2c::{
    CodestreamCompleteness, CpuDecodeParallelism, DecoderContext, DecoderWorkspace,
    DecoderWorkspaceStats, Reversible53CoefficientImage,
};
#[doc(hidden)]
pub use j2k_types::{
    sort_packet_descriptors_for_progression, CpuOnlyJ2kEncodeStageAccelerator,
    EncodedHtJ2kCodeBlock, EncodedHtJ2kCodeBlockSet, EncodedJ2kCodeBlock,
    IrreversibleQuantizationStep, IrreversibleQuantizationSubbandScales, J2kCodeBlockSegment,
    J2kCodeBlockStyle, J2kDeinterleaveMctToF32Job, J2kDeinterleaveToF32Job, J2kEncodeContext,
    J2kEncodeDispatchReport, J2kEncodeStageAccelerator, J2kEncodeStageError,
    J2kEncodeStageErrorKind, J2kEncodeStageResult, J2kForwardDwt53Job, J2kForwardDwt53Level,
    J2kForwardDwt53Output, J2kForwardDwt97Job, J2kForwardDwt97Level, J2kForwardDwt97Output,
    J2kForwardIctJob, J2kForwardRctJob, J2kHtCodeBlockEncodeJob, J2kHtCodeBlockSetEncodeJob,
    J2kHtSubbandEncodeJob, J2kHtj2kTileEncodeJob, J2kPacketizationBlockCodingMode,
    J2kPacketizationCodeBlock, J2kPacketizationEncodeJob, J2kPacketizationPacketDescriptor,
    J2kPacketizationProgressionOrder, J2kPacketizationResolution, J2kPacketizationSubband,
    J2kQuantizeSubbandJob, J2kResidentEncodeInput, J2kResidentEncodeInputError,
    J2kResidentHtj2kTileEncodeJob, J2kSubBandType, J2kTier1CodeBlockEncodeJob,
    PrecomputedHtj2k53Component, PrecomputedHtj2k53Image, PrecomputedHtj2k97Component,
    PrecomputedHtj2k97Image, PreencodedHtj2k97CodeBlock, PreencodedHtj2k97CompactCodeBlock,
    PreencodedHtj2k97CompactComponent, PreencodedHtj2k97CompactImage,
    PreencodedHtj2k97CompactResolution, PreencodedHtj2k97CompactSubband,
    PreencodedHtj2k97Component, PreencodedHtj2k97Image, PreencodedHtj2k97Resolution,
    PreencodedHtj2k97Subband, PrequantizedHtj2k97CodeBlock, PrequantizedHtj2k97Component,
    PrequantizedHtj2k97Image, PrequantizedHtj2k97Resolution, PrequantizedHtj2k97Subband,
};
pub use j2k_types::{
    WaveletBand, WaveletBandKind, WaveletComponent, WaveletImage, WaveletRect, WaveletSamples,
    WaveletSelection, WaveletTile, WaveletTransform,
};

mod j2c;
mod jp2;
pub(crate) mod reader;
#[doc(hidden)]
pub use j2c::ht_encode_tables::HtUvlcTableEntry;

const MAX_CLASSIC_DECODE_BITPLANES: u8 = j2c::MAX_BITPLANE_COUNT;
const MAX_DEINTERLEAVE_REFERENCE_BIT_DEPTH: u8 = j2k_types::MAX_JPEG2000_PART1_SAMPLE_BIT_DEPTH;
pub(crate) use j2k_types::MAX_JPEG2000_PART1_COMPONENTS as MAX_J2K_SPEC_COMPONENTS;
pub(crate) const MAX_J2K_TILE_COUNT: u64 = u16::MAX as u64 + 1;
#[doc(hidden)]
pub use j2k_types::{DEFAULT_MAX_CODEC_BYTES, DEFAULT_MAX_DECODE_BYTES};

/// The threads a [`CpuDecodeParallelism::Auto`] decode runs on: the global
/// worker pool's size with the `parallel` feature, else one.
#[doc(hidden)]
#[must_use]
pub fn cpu_decode_pool_threads() -> usize {
    #[cfg(feature = "parallel")]
    return rayon::current_num_threads();
    #[cfg(not(feature = "parallel"))]
    1
}

#[inline]
pub(crate) fn checked_decode_usize_product2(left: usize, right: usize) -> Result<usize> {
    left.checked_mul(right)
        .ok_or(ValidationError::ImageTooLarge.into())
}

#[inline]
pub(crate) fn include_decode_elements<T>(bytes: &mut usize, count: usize) -> Result<()> {
    let additional = count
        .checked_mul(core::mem::size_of::<T>())
        .ok_or(ValidationError::ImageTooLarge)?;
    *bytes = bytes
        .checked_add(additional)
        .ok_or(ValidationError::ImageTooLarge)?;
    checked_decode_byte_cap(*bytes)?;
    Ok(())
}

#[inline]
fn checked_decode_byte_cap(len: usize) -> Result<usize> {
    if len > DEFAULT_MAX_DECODE_BYTES {
        bail!(ValidationError::ImageTooLarge);
    }
    Ok(len)
}

#[inline]
pub(crate) fn checked_decode_byte_len2(left: usize, right: usize) -> Result<usize> {
    checked_decode_byte_cap(checked_decode_usize_product2(left, right)?)
}

#[inline]
pub(crate) fn checked_decode_byte_len3(first: usize, second: usize, third: usize) -> Result<usize> {
    let partial = checked_decode_usize_product2(first, second)?;
    checked_decode_byte_cap(checked_decode_usize_product2(partial, third)?)
}

#[inline]
pub(crate) fn try_reserve_decode_elements<T>(values: &mut Vec<T>, target_len: usize) -> Result<()> {
    checked_decode_byte_len2(target_len, core::mem::size_of::<T>())?;
    if target_len > values.capacity() {
        values
            .try_reserve_exact(target_len - values.len())
            .map_err(|_| DecodingError::HostAllocationFailed)?;
    }
    Ok(())
}

#[inline]
pub(crate) fn try_resize_decode_elements<T: Clone>(
    values: &mut Vec<T>,
    target_len: usize,
    value: T,
) -> Result<()> {
    try_reserve_decode_elements(values, target_len)?;
    values.resize(target_len, value);
    Ok(())
}

/// [`try_resize_decode_elements`] to zeros. On a pool of at most
/// [`MAX_POOL_THREADS_FOR_ZEROED_BUFFERS`] threads, an empty buffer whose
/// capacity is short of `target_len` is replaced by a zeroed allocation
/// instead of being zeroed here: memory fresh from the system is already
/// zero, so the threads that fill the buffer take its page faults, instead
/// of this thread taking every one of them first while the pool waits.
pub(crate) fn try_zero_fill_decode_elements<T: Copy + Default + bytemuck::Zeroable>(
    values: &mut Vec<T>,
    target_len: usize,
) -> Result<()> {
    zero_fill_decode_elements(values, target_len, fresh_decode_buffers_come_zeroed())
}

/// Most pool threads for which fresh decode buffers come zeroed from the
/// allocator. First-touch page faults on one allocation from many threads
/// at once contend in the kernel: on 4 to 10 threads, spreading them over
/// the pool cut a process's first decode of a 4096 x 2048 RGB image by 10 to
/// 15%, but on 18 threads the faults took about four times the system time
/// and HTJ2K images, which decode each page quickly, lost 3 to 7%.
const MAX_POOL_THREADS_FOR_ZEROED_BUFFERS: usize = 10;

/// Whether [`try_zero_fill_decode_elements`] takes an empty buffer that
/// needs a new allocation zeroed from the allocator instead of zeroing it.
pub(crate) fn fresh_decode_buffers_come_zeroed() -> bool {
    cpu_decode_pool_threads() <= MAX_POOL_THREADS_FOR_ZEROED_BUFFERS
}

/// [`try_zero_fill_decode_elements`] with the choice made. An empty buffer
/// short of capacity holds nothing that is read, so it is released rather
/// than copied into a larger allocation; the new one comes zeroed from the
/// allocator when `zeroed_allocation`, else it is zeroed here.
fn zero_fill_decode_elements<T: Copy + Default + bytemuck::Zeroable>(
    values: &mut Vec<T>,
    target_len: usize,
    zeroed_allocation: bool,
) -> Result<()> {
    checked_decode_byte_len2(target_len, core::mem::size_of::<T>())?;
    if values.is_empty() && values.capacity() < target_len {
        *values = Vec::new();
        if zeroed_allocation {
            *values = bytemuck::allocation::try_zeroed_vec(target_len)
                .map_err(|()| DecodingError::HostAllocationFailed)?;
            return Ok(());
        }
    }
    try_resize_decode_elements(values, target_len, T::default())
}

#[inline]
pub(crate) fn checked_decode_sample_count(width: u32, height: u32) -> Result<usize> {
    #[cfg(target_pointer_width = "64")]
    {
        usize::try_from(u64::from(width) * u64::from(height))
            .map_err(|_| ValidationError::ImageTooLarge.into())
    }

    #[cfg(not(target_pointer_width = "64"))]
    {
        checked_decode_usize_product2(width as usize, height as usize)
    }
}

#[inline]
fn native_bytes_per_sample(bit_depth: u8) -> Result<usize> {
    if bit_depth == 0 || bit_depth > 63 {
        bail!(ValidationError::ImageTooLarge);
    }
    Ok(usize::from(bit_depth).div_ceil(8).max(1))
}

#[doc(hidden)]
pub use backend::{
    HtCleanupEncodeDistribution, HtCodeBlockBatchJob, HtCodeBlockDecodeJob,
    HtCodeBlockDecodePhaseLimit, HtCodeBlockDecoder, HtSubBandDecodeJob, J2kClassicReconstruction,
    J2kCodeBlockBatchJob, J2kCodeBlockDecodeJob, J2kIdwtBand, J2kIdwtNormalization,
    J2kInverseMctJob, J2kRect, J2kSingleDecompositionIdwtJob, J2kStoreComponentJob,
    J2kSubBandDecodeJob, J2kTier1TokenSegment, J2kWaveletTransform,
};
#[doc(hidden)]
pub use ht_adapter::{
    decode_ht_sigprop_benchmark_state, ht_uvlc_encode_table, ht_uvlc_encode_table_bytes,
    ht_uvlc_table0, ht_uvlc_table1, ht_vlc_encode_table0, ht_vlc_encode_table1, ht_vlc_table0,
    ht_vlc_table1, prepare_ht_sigprop_benchmark_state, HtSigPropBenchmarkState,
};

mod scalar;
#[doc(hidden)]
pub use scalar::{
    collect_ht_cleanup_encode_distribution, decode_ht_code_block_scalar,
    decode_ht_code_block_scalar_until_phase, decode_ht_code_block_scalar_with_workspace,
    decode_ht_code_block_scalar_with_workspace_midpoint,
    decode_ht_code_block_scalar_with_workspace_midpoint_profiled,
    decode_ht_code_block_scalar_with_workspace_profiled, decode_j2k_code_block_scalar,
    decode_j2k_code_block_scalar_profiled, decode_j2k_code_block_scalar_with_workspace,
    decode_j2k_code_block_scalar_with_workspace_midpoint,
    decode_j2k_code_block_scalar_with_workspace_midpoint_profiled,
    decode_j2k_code_block_scalar_with_workspace_profiled, decode_j2k_sub_band_scalar,
    encode_ht_code_block_scalar, encode_ht_code_block_scalar_with_passes,
    encode_ht_code_block_scalar_with_passes_and_workspace, encode_j2k_code_block_scalar_with_style,
    encode_j2k_packetization_scalar, forward_dwt53_reference, forward_dwt97_reference,
    forward_ict_reference, forward_rct_reference, inverse_dwt97_reference, inverse_ict_reference,
    pack_j2k_code_block_scalar_from_tier1_tokens, quantize_reversible_reference,
    quantize_subband_reference, try_deinterleave_reference, HtCodeBlockDecodeProfile,
    HtCodeBlockDecodeWorkspace, HtCodeBlockEncodeWorkspace, J2kCodeBlockDecodeProfile,
    J2kCodeBlockDecodeWorkspace,
};

/// JP2 signature box: 00 00 00 0C 6A 50 20 20
pub(crate) const JP2_MAGIC: &[u8] = b"\x00\x00\x00\x0C\x6A\x50\x20\x20";
/// Codestream signature: FF 4F FF 51 (SOC + SIZ markers)
pub(crate) const CODESTREAM_MAGIC: &[u8] = b"\xFF\x4F\xFF\x51";

mod image;
#[doc(hidden)]
pub use image::RegionRowsBlocker;
#[doc(hidden)]
pub use image::TileOperation;
pub use image::{DecodeSettings, Image, PreparedRegionDecoder};

/// Whether parsed input proves every reversible transform exactly representable in `f32`.
///
/// Malformed input returns `true` so backend routing leaves parse failures to the
/// selected decode path instead of replacing them with a capability rejection.
#[doc(hidden)]
#[must_use]
pub fn input_transforms_proven_exact(bytes: &[u8]) -> bool {
    Image::new(bytes, &DecodeSettings::default())
        .ok()
        .and_then(|image| image.reversible_transforms_fit_f32().ok())
        .unwrap_or(true)
}

#[cfg(test)]
mod tests;
