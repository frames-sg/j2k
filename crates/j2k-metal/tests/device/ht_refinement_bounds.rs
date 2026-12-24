// SPDX-License-Identifier: MIT OR Apache-2.0

//! HT refinement passes must write only inside their own code block.
//!
//! The cleanup pass of a malformed block can mark samples of a quad that lies
//! across the block edge as significant. The magnitude-refinement pass used to
//! write every sample the significance map marks, so a codestream whose SIZ
//! extent was reduced after encoding (each edge block then decodes with fewer
//! rows or columns than were coded) wrote past its block into the coefficient
//! planes of whatever shared the buffer: in a batch, the next image.

use super::*;
use j2k_metal_support::{
    checked_buffer_read_vec, checked_command_buffer, checked_command_queue,
    checked_compute_command_encoder, checked_shared_buffer_with_bytes,
    checked_shared_buffer_with_slice, commit_and_wait, mtl_size, named_pipeline, shader_library,
    system_default_device,
};
use j2k_native::{
    ht_uvlc_table0, ht_uvlc_table1, ht_vlc_table0, ht_vlc_table1, DecodeSettings, DecoderContext,
    HtOwnedCodeBlockBatchJob, Image, J2kDirectGrayscaleStep,
};
use objc2_metal::{
    MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLDevice,
};

/// Byte offsets of the big-endian SIZ extents in a raw codestream that starts
/// with SOC then SIZ: `Xsiz`, `Ysiz`, `XTsiz` and `YTsiz`.
const SIZ_XSIZ: usize = 8;
const SIZ_YSIZ: usize = 12;
const SIZ_XTSIZ: usize = 24;
const SIZ_YTSIZ: usize = 28;

fn noise(width: u32, height: u32, seed: u64, amplitude: u8) -> Vec<u8> {
    let mut state = seed | 1;
    (0..width * height)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            128_u8
                .wrapping_add(state.to_le_bytes()[3] % amplitude)
                .wrapping_sub(amplitude / 2)
        })
        .collect()
}

/// One layer codes a single cleanup pass per block. Three bounded quality
/// layers make the HT encoder add `SigProp` and `MagRef` passes.
fn encode_ht_gray8(pixels: &[u8], width: u32, height: u32, levels: u8, layers: u8) -> Vec<u8> {
    let raw = u64::from(width) * u64::from(height);
    let quality_layer_byte_targets = if layers == 1 {
        Vec::new()
    } else {
        (1..=u64::from(layers))
            .map(|layer| {
                if layer == u64::from(layers) {
                    raw * 64 + 65_536
                } else {
                    (raw / 4 + 64) * layer
                }
            })
            .collect()
    };
    let options = EncodeOptions {
        reversible: false,
        guard_bits: 2,
        num_decomposition_levels: levels,
        num_layers: layers,
        quality_layer_byte_targets,
        code_block_width_exp: 4,
        code_block_height_exp: 4,
        ..EncodeOptions::default()
    };
    encode_htj2k(pixels, width, height, 1, 8, false, &options).expect("encode HTJ2K")
}

/// Rewrite one SIZ image extent, and the tile extent when the single tile
/// spanned the image, so the stream still describes a one-tile image.
fn patch_siz_extent(bytes: &mut [u8], image: usize, tile: usize, coded: u32, declared: u32) {
    assert_eq!(bytes[..4], [0xFF, 0x4F, 0xFF, 0x51], "SOC then SIZ");
    let coded = coded.to_be_bytes();
    assert_eq!(bytes[image..image + 4], coded, "coded SIZ extent");
    bytes[image..image + 4].copy_from_slice(&declared.to_be_bytes());
    if bytes[tile..tile + 4] == coded {
        bytes[tile..tile + 4].copy_from_slice(&declared.to_be_bytes());
    }
}

/// A refinement-bearing stream coded `width` x `coded_height` whose header
/// declares `height` rows: its bottom blocks hold more rows than they decode.
fn height_truncated_stream(width: u32, coded_height: u32, height: u32, levels: u8) -> Vec<u8> {
    let pixels = noise(width, coded_height, 0x000A_77AC, 200);
    let mut bytes = encode_ht_gray8(&pixels, width, coded_height, levels, 3);
    patch_siz_extent(&mut bytes, SIZ_YSIZ, SIZ_YTSIZ, coded_height, height);
    bytes
}

/// As [`height_truncated_stream`], for columns.
fn width_truncated_stream(coded_width: u32, width: u32, height: u32, levels: u8) -> Vec<u8> {
    let pixels = noise(coded_width, height, 0x5EED, 200);
    let mut bytes = encode_ht_gray8(&pixels, coded_width, height, levels, 3);
    patch_siz_extent(&mut bytes, SIZ_XSIZ, SIZ_XTSIZ, coded_width, width);
    bytes
}

fn cpu_gray8(bytes: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let mut decoder = J2kDecoder::new(bytes).map_err(|error| error.to_string())?;
    let mut pixels = [0_u8].repeat((width * height) as usize);
    decoder
        .decode_into(&mut pixels, width as usize, PixelFormat::Gray8)
        .map_err(|error| error.to_string())?;
    Ok(pixels)
}

struct MetalBatchOutput {
    /// Decoded pixels by input index; `None` for an input reported as failed.
    images: Vec<Option<Vec<u8>>>,
    ht_refinement_dispatches: usize,
}

fn new_gray_batch_decoder() -> MetalBatchDecoder {
    let mut options = BatchDecodeOptions::default();
    options.layout = BatchLayout::Nhwc;
    MetalBatchDecoder::system_default_with_options(options).expect("Metal batch decoder")
}

fn decode_metal_batch(decoder: &mut MetalBatchDecoder, inputs: &[&[u8]]) -> MetalBatchOutput {
    let batch = decoder
        .decode_batch(
            inputs
                .iter()
                .map(|bytes| EncodedImage::full(Arc::from(*bytes)))
                .collect(),
        )
        .expect("Metal batch decode");
    let mut reported_failed: Vec<usize> = batch.errors().iter().map(|error| error.index).collect();
    for error in batch.group_errors() {
        reported_failed.extend_from_slice(error.source_indices());
    }
    let mut output = MetalBatchOutput {
        images: inputs.iter().map(|_| None).collect(),
        ht_refinement_dispatches: 0,
    };
    for group in batch.groups() {
        output.ht_refinement_dispatches += group.dispatch_report().ht_refinement;
        for (surface, &source) in group.surfaces().iter().zip(group.source_indices()) {
            let pixels = surface.as_bytes().expect("decoded surface bytes");
            output.images[source] = Some(pixels.into_owned());
        }
    }
    for (index, image) in output.images.iter().enumerate() {
        assert_ne!(
            image.is_some(),
            reported_failed.contains(&index),
            "input {index} must either decode or be reported as failed, never both or neither"
        );
    }
    output
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BatchInput {
    Hostile,
    Benign,
}

#[test]
fn hostile_ht_refinement_leaves_other_batch_images_bit_identical() {
    use BatchInput::{Benign, Hostile};

    if !should_run_metal_runtime() {
        return;
    }

    for (width, coded_height, height, levels) in [
        (8, 8, 7, 1),
        (16, 16, 15, 1),
        (64, 64, 63, 1),
        (64, 64, 63, 2),
    ] {
        let case = format!("{width}x{coded_height} declared {width}x{height}, {levels} levels");
        let hostile = height_truncated_stream(width, coded_height, height, levels);
        let hostile_cpu = cpu_gray8(&hostile, width, height);
        // Bright cleanup-only content: its coefficients are large floats, so a
        // stray refinement XOR moves pixels by more than rounding.
        let benign_pixels: Vec<u8> = noise(width, height, 0xBEEF, 40)
            .iter()
            .map(|pixel| pixel.wrapping_add(100))
            .collect();
        let benign = encode_ht_gray8(&benign_pixels, width, height, levels, 1);
        let benign_cpu = cpu_gray8(&benign, width, height).expect("CPU decodes the benign image");
        let benign_solo = decode_metal_batch(&mut new_gray_batch_decoder(), &[&benign])
            .images
            .swap_remove(0)
            .expect("benign image decodes alone on Metal");
        assert_eq!(benign_solo, benign_cpu, "{case}: solo Metal decode");

        for order in [
            &[Hostile, Benign][..],
            &[Benign, Hostile, Benign],
            &[Hostile, Benign, Benign, Benign],
            &[Benign, Benign, Hostile, Benign],
        ] {
            let inputs: Vec<&[u8]> = order
                .iter()
                .map(|&input| match input {
                    Hostile => &hostile[..],
                    Benign => &benign[..],
                })
                .collect();
            let mut decoder = new_gray_batch_decoder();
            for run in 0..3 {
                let output = decode_metal_batch(&mut decoder, &inputs);
                assert!(
                    output.ht_refinement_dispatches > 0,
                    "{case} {order:?} run {run}: the hostile image must reach the Metal refinement kernel"
                );
                let slots = || order.iter().zip(&output.images).enumerate();
                for (index, (_, image)) in slots().filter(|(_, (&input, _))| input == Benign) {
                    assert_eq!(
                        image.as_ref(),
                        Some(&benign_solo),
                        "{case} {order:?} run {run}: benign input {index} must match its solo decode"
                    );
                }
                for (index, (_, image)) in slots().filter(|(_, (&input, _))| input == Hostile) {
                    // A hostile image that is not rejected decodes as on the CPU.
                    if let Some(pixels) = image {
                        assert_eq!(
                            Ok(pixels),
                            hostile_cpu.as_ref(),
                            "{case} {order:?} run {run}: hostile input {index} must match the CPU decode"
                        );
                    }
                }
            }
        }
    }
}

/// Fill for every word of the test plane the kernel must not write.
const GUARD_WORD: u32 = 0xA5A5_A5A5;
/// Guard columns right of the block and rows below it. A `MagRef` group spans
/// 8 columns by 4 rows from a sample inside the block, so an unbounded write
/// still lands on a guard word of the plane rather than outside the buffer.
const GUARD_COLUMNS: u32 = 8;
const GUARD_ROWS: u32 = 4;
const HT_STATUS_OK: u32 = 0;

struct HtBlockKernel {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

impl HtBlockKernel {
    /// The shipped `ht_cleanup.metal`, compiled as the decode library
    /// compiles it.
    fn new() -> Self {
        let source = [
            "#include <metal_stdlib>\nusing namespace metal;\n\
             #pragma METAL fp math_mode(safe)\n#pragma METAL fp contract(off)\n",
            j2k_codec_math::generated::HTJ2K_CONSTANTS_METAL,
            include_str!("../../src/ht_cleanup.metal"),
        ]
        .join("\n");
        let device = system_default_device().expect("Metal device");
        let library = shader_library(&device, &source).expect("compile ht_cleanup.metal");
        let pipeline = named_pipeline(&device, &library, "j2k_decode_ht_cleanup_batched")
            .expect("HT block decode pipeline");
        let queue = checked_command_queue(&device).expect("Metal command queue");
        Self {
            device,
            queue,
            pipeline,
        }
    }

    /// Decode `job` at the top-left of a guard-filled plane. Returns the
    /// kernel status code and every `(x, y)` outside the block that changed.
    fn decode_guarded(&self, job: &HtOwnedCodeBlockBatchJob) -> (u32, Vec<(u32, u32)>) {
        let stride = job.width + GUARD_COLUMNS;
        let rows = job.height + GUARD_ROWS;
        let plane = [GUARD_WORD].repeat((stride * rows) as usize);
        // `J2kHtCleanupBatchJob`, in declaration order.
        let descriptor: [u32; 15] = [
            0, // coded_offset
            job.width,
            job.height,
            u32::try_from(job.data.len()).expect("coded length"),
            job.cleanup_length,
            job.refinement_length,
            u32::from(job.missing_bit_planes),
            u32::from(job.num_bitplanes),
            u32::from(job.roi_shift),
            u32::from(job.number_of_coding_passes),
            stride, // output_stride
            0,      // output_offset
            job.dequantization_step.to_bits(),
            u32::from(job.stripe_causal),
            1, // irreversible_midpoint
        ];
        let device = &self.device;
        let buffers = [
            checked_shared_buffer_with_bytes(device, &job.data),
            checked_shared_buffer_with_slice(device, &plane),
            checked_shared_buffer_with_slice(device, &descriptor),
            checked_shared_buffer_with_slice(device, ht_vlc_table0()),
            checked_shared_buffer_with_slice(device, ht_vlc_table1()),
            checked_shared_buffer_with_slice(device, ht_uvlc_table0()),
            checked_shared_buffer_with_slice(device, ht_uvlc_table1()),
            checked_shared_buffer_with_slice(device, &[u32::MAX; 4]),
        ]
        .map(|buffer| buffer.expect("shared Metal buffer"));
        let command = checked_command_buffer(&self.queue).expect("command buffer");
        let encoder = checked_compute_command_encoder(&command).expect("compute encoder");
        encoder.setComputePipelineState(&self.pipeline);
        for (index, buffer) in buffers.iter().enumerate() {
            // SAFETY: indices 0..=7 are the kernel's buffer table in order:
            // coded bytes, plane, jobs, the four VLC tables, and status. Each
            // buffer outlives the completed command buffer.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreads_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(1, 1, 1));
        encoder.endEncoding();
        commit_and_wait(&command).expect("HT block decode completes");
        // SAFETY: the only command buffer writing these buffers has completed.
        let (decoded, status) = unsafe {
            (
                checked_buffer_read_vec::<u32>(&buffers[1], 0, plane.len()).expect("read plane"),
                checked_buffer_read_vec::<u32>(&buffers[7], 0, 4).expect("read status"),
            )
        };
        let mut outside = Vec::new();
        for y in 0..rows {
            for x in 0..stride {
                let in_block = x < job.width && y < job.height;
                if !in_block && decoded[(y * stride + x) as usize] != GUARD_WORD {
                    outside.push((x, y));
                }
            }
        }
        (status[0], outside)
    }
}

/// The HT code-block jobs of a single-component stream, as the direct
/// grayscale plan hands them to the GPU.
fn ht_block_jobs(bytes: &[u8]) -> Vec<HtOwnedCodeBlockBatchJob> {
    let image = Image::new(bytes, &DecodeSettings::default()).expect("parse codestream");
    let plan = image
        .build_direct_grayscale_plan_with_context(&mut DecoderContext::default())
        .expect("direct grayscale plan");
    plan.steps
        .into_iter()
        .filter_map(|step| match step {
            J2kDirectGrayscaleStep::HtSubBand(band) => Some(band.jobs),
            _ => None,
        })
        .flatten()
        .collect()
}

#[test]
fn ht_refinement_kernel_writes_only_inside_its_code_block() {
    if !should_run_metal_runtime() {
        return;
    }

    let kernel = HtBlockKernel::new();
    let cases = [
        (
            "valid 33x17",
            encode_ht_gray8(&noise(33, 17, 0x1234, 200), 33, 17, 1, 3),
        ),
        (
            "valid 40x21",
            encode_ht_gray8(&noise(40, 21, 0x1234, 200), 40, 21, 1, 3),
        ),
        (
            "valid 61x62",
            encode_ht_gray8(&noise(61, 62, 0x1234, 200), 61, 62, 1, 3),
        ),
        ("rows 8 -> 7", height_truncated_stream(8, 8, 7, 1)),
        ("rows 16 -> 15", height_truncated_stream(16, 16, 15, 1)),
        ("rows 64 -> 63", height_truncated_stream(64, 64, 63, 1)),
        ("rows 64 -> 61", height_truncated_stream(64, 64, 61, 1)),
        ("rows 64 -> 59", height_truncated_stream(64, 64, 59, 1)),
        ("columns 16 -> 15", width_truncated_stream(16, 15, 16, 1)),
        ("columns 64 -> 63", width_truncated_stream(64, 63, 64, 1)),
    ];
    for (case, bytes) in &cases {
        let mut refined_blocks = 0;
        for job in ht_block_jobs(bytes) {
            if job.number_of_coding_passes < 3 {
                continue;
            }
            for run in 0..3 {
                let (status, outside) = kernel.decode_guarded(&job);
                assert!(
                    outside.is_empty(),
                    "{case}: {}x{} block wrote outside itself at (x, y) {outside:?} (status {status}, run {run})",
                    job.width,
                    job.height
                );
                if status == HT_STATUS_OK && run == 0 {
                    refined_blocks += 1;
                }
            }
        }
        assert!(
            refined_blocks > 0,
            "{case}: at least one block must complete all three HT passes"
        );
    }
}
