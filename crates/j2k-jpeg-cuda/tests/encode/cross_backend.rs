// SPDX-License-Identifier: MIT OR Apache-2.0

//! The CUDA baseline encoder produces the CPU encoder's bytes, and both
//! produce the cross-backend golden of `j2k_test_support`.

use j2k_core::PixelFormat;
use j2k_jpeg::{
    encode_jpeg_baseline, JpegBackend, JpegEncodeOptions, JpegSamples, JpegSubsampling,
};
use j2k_jpeg_cuda::{
    encode_jpeg_baseline_batch_from_cuda_buffers, CudaSession, JpegBaselineCudaEncodeTile,
};
use j2k_test_support::{
    jpeg_encode_padded_cases,
    jpeg_encode_reference::{
        assert_baseline_encode_matrix, assert_baseline_transcode_fixtures, cpu_baseline_frame,
        jpeg_baseline_options,
    },
    replicate_edges, JpegEncodeMatrixCase, JpegEncodeMatrixSampling,
};

/// The CUDA frame of `case`'s input `data`, coded as a frame of `output`
/// size.
fn cuda_frame(
    case: JpegEncodeMatrixCase,
    data: &[u8],
    output: (u32, u32),
    context: &j2k_cuda_runtime::CudaContext,
    session: &mut CudaSession,
) -> Vec<u8> {
    let format = if case.sampling == JpegEncodeMatrixSampling::Gray {
        PixelFormat::Gray8
    } else {
        PixelFormat::Rgb8
    };
    let buffer = context.upload(data).expect("upload matrix samples");
    let tile = JpegBaselineCudaEncodeTile {
        buffer: &buffer,
        byte_offset: 0,
        width: case.width,
        height: case.height,
        pitch_bytes: case.width as usize * case.channels(),
        output_width: output.0,
        output_height: output.1,
        format,
    };
    let mut frames = encode_jpeg_baseline_batch_from_cuda_buffers(
        &[tile],
        jpeg_baseline_options(case, JpegBackend::Cuda),
        session,
    )
    .unwrap_or_else(|error| panic!("CUDA {}: {error}", case.label()));
    assert_eq!(frames.len(), 1, "{}: one frame per tile", case.label());
    frames.remove(0).data
}

#[test]
fn cuda_encoder_matches_the_cpu_encoder_and_the_cross_backend_golden() {
    if !j2k_test_support::cuda_runtime_gate(module_path!()) {
        return;
    }
    let context = j2k_cuda_runtime::CudaContext::system_default().expect("CUDA context");
    let mut session = CudaSession::default();
    assert_baseline_encode_matrix("CUDA", |case, data, output| {
        cuda_frame(case, data, output, &context, &mut session)
    });
}

/// The transcode tests' synthetic inputs, which the CPU once encoded
/// differently on aarch64 and x86-64, encode to the CPU's bytes.
#[test]
fn cuda_encodes_the_transcode_fixtures_as_the_cpu_does() {
    if !j2k_test_support::cuda_runtime_gate(module_path!()) {
        return;
    }
    let context = j2k_cuda_runtime::CudaContext::system_default().expect("CUDA context");
    let mut session = CudaSession::default();
    assert_baseline_transcode_fixtures("CUDA", |case, data, output| {
        cuda_frame(case, data, output, &context, &mut session)
    });
}

/// Three 2048x2048 4:4:4 tiles of one buffer have a worst case of 192 MiB
/// each, over the 512 MiB live host cap together. The batch encodes as a
/// chunk of two and then one, to the CPU's bytes.
#[test]
fn cuda_batch_over_the_host_cap_encodes_in_chunks_as_the_cpu_does() {
    if !j2k_test_support::cuda_runtime_gate(module_path!()) {
        return;
    }
    let (size, count) = (2048_u32, 3_usize);
    let pitch = size as usize * 3;
    let tile_bytes = pitch * size as usize;
    let rgb = j2k_test_support::patterned_rgb8_tiles(size, size, count);
    let options = |backend| JpegEncodeOptions {
        quality: 90,
        subsampling: JpegSubsampling::Ybr444,
        restart_interval: None,
        backend,
    };
    let context = j2k_cuda_runtime::CudaContext::system_default().expect("CUDA context");
    let mut session = CudaSession::default();
    let buffer = context.upload(&rgb).expect("upload batch samples");
    let tiles = (0..count)
        .map(|tile| JpegBaselineCudaEncodeTile {
            buffer: &buffer,
            byte_offset: tile * tile_bytes,
            width: size,
            height: size,
            pitch_bytes: pitch,
            output_width: size,
            output_height: size,
            format: PixelFormat::Rgb8,
        })
        .collect::<Vec<_>>();

    let frames = encode_jpeg_baseline_batch_from_cuda_buffers(
        &tiles,
        options(JpegBackend::Cuda),
        &mut session,
    )
    .expect("CUDA batch over the worst-case cap");

    assert_eq!(frames.len(), count);
    for (index, (frame, data)) in frames.iter().zip(rgb.chunks_exact(tile_bytes)).enumerate() {
        let samples = JpegSamples::Rgb8 {
            data,
            width: size,
            height: size,
        };
        let cpu = encode_jpeg_baseline(samples, options(JpegBackend::Cpu)).expect("CPU encode");
        assert!(
            frame.data == cpu.data,
            "tile {index}: CUDA and CPU bytes differ"
        );
    }
}

/// A frame beyond its input codes the input's last column and row, as the
/// CPU encoder codes the samples beyond its image.
#[test]
fn cuda_padded_frames_match_the_cpu_encoding_of_the_edge_replicated_image() {
    if !j2k_test_support::cuda_runtime_gate(module_path!()) {
        return;
    }
    let context = j2k_cuda_runtime::CudaContext::system_default().expect("CUDA context");
    let mut session = CudaSession::default();
    for (case, frame) in jpeg_encode_padded_cases() {
        let data = case.samples();
        let cuda = cuda_frame(case, &data, frame, &context, &mut session);
        let input = (case.width, case.height);
        let replicated = replicate_edges(&data, input, case.channels(), frame);
        let cpu = cpu_baseline_frame(
            JpegEncodeMatrixCase {
                width: frame.0,
                height: frame.1,
                ..case
            },
            &replicated,
        );
        assert!(
            cuda == cpu,
            "{} in a {frame:?} frame: CUDA and CPU bytes differ",
            case.label()
        );
    }
}
