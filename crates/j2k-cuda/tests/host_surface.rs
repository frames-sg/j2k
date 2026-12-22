use j2k_core::{
    BackendRequest, CodecError, CompressedTransferSyntax, DeviceSubmission, DeviceSurface,
    Downscale, ImageDecode, ImageDecodeDevice, ImageDecodeSubmit, PixelFormat, Rect,
    TileBatchDecodeDevice, TileBatchDecodeManyDevice,
};
use j2k_cuda::{Codec, CudaSession, Error, J2kDecoder, SurfaceResidency};
use j2k_native::{encode, encode_htj2k, EncodeOptions};
use j2k_test_support::{
    cuda_device_unavailable_is_skip, cuda_oxide_ptx_missing_is_skip,
    cuda_runtime_and_strict_oxide_gate, cuda_runtime_gate, htj2k_gray8_97_fixture,
    htj2k_gray8_fixture, htj2k_rgb8_97_fixture, htj2k_rgb8_fixture_with_pixels,
    htj2k_rgb8_pattern_fixture, openhtj2k_refinement_odd_fixture, rgb16ne_to_opaque_rgba16ne,
    wrap_jp2_codestream,
};

fn fixture() -> Vec<u8> {
    let pixels = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
    let options = EncodeOptions {
        reversible: true,
        num_decomposition_levels: 1,
        ..EncodeOptions::default()
    };
    encode(&pixels, 2, 2, 3, 8, false, &options).expect("encode")
}

fn fixture_classic(width: u32, height: u32, components: u16, reversible: bool) -> Vec<u8> {
    let components_u32 = u32::from(components);
    let pixels = (0..width * height * components_u32)
        .map(|index| ((index * 29 + index / components_u32) & 0xff) as u8)
        .collect::<Vec<_>>();
    let options = EncodeOptions {
        reversible,
        num_decomposition_levels: 2,
        ..EncodeOptions::default()
    };
    encode(&pixels, width, height, components, 8, false, &options)
        .expect("encode classic matrix fixture")
}

fn fixture_ht_gray8() -> Vec<u8> {
    htj2k_gray8_fixture(4, 4)
}

fn fixture_ht_gray8_irreversible_97() -> Vec<u8> {
    htj2k_gray8_97_fixture(4, 4)
}

fn fixture_ht_rgb8() -> (Vec<u8>, Vec<u8>) {
    htj2k_rgb8_fixture_with_pixels(4, 4)
}

fn fixture_ht_rgb8_pattern(width: u32, height: u32, seed: u32) -> Vec<u8> {
    htj2k_rgb8_pattern_fixture(width, height, seed)
}

fn fixture_ht_rgb8_irreversible_97() -> Vec<u8> {
    htj2k_rgb8_97_fixture(4, 4)
}

fn fixture_openhtj2k_refinement_odd() -> &'static [u8] {
    openhtj2k_refinement_odd_fixture()
}

fn fixture_openhtj2k_refinement_odd_pixels() -> &'static [u8] {
    include_bytes!("fixtures/htj2k/openhtj2k_ds0_ht_09_b11.gray")
}

#[derive(Clone, Copy, Debug)]
enum StrictDecodeCase {
    Full,
    Region(Rect),
    Scaled(Downscale),
    RegionScaled(Rect, Downscale),
}

impl StrictDecodeCase {
    fn output_dims(self, full_dims: (u32, u32)) -> (u32, u32) {
        match self {
            Self::Full => full_dims,
            Self::Region(roi) => (roi.w, roi.h),
            Self::Scaled(scale) => {
                let scaled = Rect::full(full_dims).scaled_covering(scale);
                (scaled.w, scaled.h)
            }
            Self::RegionScaled(roi, scale) => {
                let scaled = roi.scaled_covering(scale);
                (scaled.w, scaled.h)
            }
        }
    }
}

fn decode_strict_cuda_case(
    bytes: &[u8],
    format: PixelFormat,
    case: StrictDecodeCase,
) -> Result<j2k_cuda::Surface, Error> {
    let mut decoder = J2kDecoder::new(bytes).expect("decoder");
    match case {
        StrictDecodeCase::Full => decoder.decode_to_device(format, BackendRequest::Cuda),
        StrictDecodeCase::Region(roi) => {
            decoder.decode_region_to_device(format, roi, BackendRequest::Cuda)
        }
        StrictDecodeCase::Scaled(scale) => {
            decoder.decode_scaled_to_device(format, scale, BackendRequest::Cuda)
        }
        StrictDecodeCase::RegionScaled(roi, scale) => {
            decoder.decode_region_scaled_to_device(format, roi, scale, BackendRequest::Cuda)
        }
    }
}

fn expected_host_decode_case(
    bytes: &[u8],
    format: PixelFormat,
    case: StrictDecodeCase,
    full_dims: (u32, u32),
) -> Vec<u8> {
    if format == PixelFormat::Rgba16 {
        let rgb16 = expected_host_decode_case(bytes, PixelFormat::Rgb16, case, full_dims);
        return rgb16ne_to_opaque_rgba16ne(&rgb16);
    }

    let dims = case.output_dims(full_dims);
    let stride = dims.0 as usize * format.bytes_per_pixel();
    let mut expected = vec![0u8; stride * dims.1 as usize];
    let mut decoder = J2kDecoder::new(bytes).expect("host decoder");
    match case {
        StrictDecodeCase::Full => decoder
            .decode_into(&mut expected, stride, format)
            .expect("host full decode"),
        StrictDecodeCase::Region(roi) => decoder
            .decode_region_into(
                &mut j2k_cuda::J2kScratchPool::new(),
                &mut expected,
                stride,
                format,
                roi,
            )
            .expect("host ROI decode"),
        StrictDecodeCase::Scaled(scale) => decoder
            .decode_scaled_into(
                &mut j2k_cuda::J2kScratchPool::new(),
                &mut expected,
                stride,
                format,
                scale,
            )
            .expect("host scaled decode"),
        StrictDecodeCase::RegionScaled(roi, scale) => decoder
            .decode_region_scaled_into(
                &mut j2k_cuda::J2kScratchPool::new(),
                &mut expected,
                stride,
                format,
                roi,
                scale,
            )
            .expect("host region+scaled decode"),
    };
    expected
}

/// Reversible and irreversible 9/7 surfaces both match the CPU exactly.
fn assert_bytes_equal(actual: &[u8], expected: &[u8], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    let mut max_delta = 0u8;
    for (&lhs, &rhs) in actual.iter().zip(expected) {
        max_delta = max_delta.max(lhs.abs_diff(rhs));
    }
    assert_eq!(max_delta, 0, "{label} max byte delta {max_delta}");
}

#[test]
fn auto_falls_back_to_cpu_surface() {
    let bytes = fixture();
    let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
    let surface = decoder
        .decode_to_device(PixelFormat::Rgb8, BackendRequest::Auto)
        .expect("surface");
    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cpu);
    assert_eq!(surface.residency(), SurfaceResidency::Host);
    assert!(surface.as_host_bytes().is_some());
}

#[test]
fn auto_routes_only_benchmark_qualified_rgb_lossy_cells_when_runtime_required() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }
    // Single RGB8 irreversible images qualify from 2592 x 1944, the measured size.
    let bytes = fixture_classic(2592, 1944, 3, false);
    let support = j2k::J2kDecoder::inspect_support(&bytes).expect("inspect promoted workload");
    assert_eq!(support.info.dimensions, (2592, 1944));
    assert_eq!(
        support.transfer_syntax,
        CompressedTransferSyntax::Jpeg2000Lossy
    );

    let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
    let surface = decoder
        .decode_to_device(PixelFormat::Rgb8, BackendRequest::Auto)
        .expect("promoted Auto surface");
    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
    assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);

    let roi = Rect {
        x: 648,
        y: 486,
        w: 1296,
        h: 972,
    };
    let mut decoder = J2kDecoder::new(&bytes).expect("ROI decoder");
    let surface = decoder
        .decode_region_to_device(PixelFormat::Rgb8, roi, BackendRequest::Auto)
        .expect("promoted Auto ROI surface");
    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
    assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);

    let mut decoder = J2kDecoder::new(&bytes).expect("scaled decoder");
    let surface = decoder
        .decode_scaled_to_device(PixelFormat::Rgb8, Downscale::Half, BackendRequest::Auto)
        .expect("promoted Auto scaled surface");
    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
    assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);

    let mut decoder = J2kDecoder::new(&bytes).expect("quarter-scale decoder");
    let surface = decoder
        .decode_scaled_to_device(PixelFormat::Rgb8, Downscale::Quarter, BackendRequest::Auto)
        .expect("unmeasured Auto quarter-scale surface");
    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cpu);
    assert_eq!(surface.residency(), SurfaceResidency::Host);

    let mut decoder = J2kDecoder::new(&bytes).expect("tiny ROI decoder");
    let surface = decoder
        .decode_region_to_device(
            PixelFormat::Rgb8,
            Rect {
                x: 0,
                y: 0,
                w: 1,
                h: 1,
            },
            BackendRequest::Auto,
        )
        .expect("unmeasured tiny Auto ROI surface");
    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cpu);
    assert_eq!(surface.residency(), SurfaceResidency::Host);

    let jp2 = j2k::wrap_j2k_codestream(&bytes, j2k::J2kFileWrapOptions::jp2())
        .expect("wrap promoted workload as JP2");
    let mut decoder = J2kDecoder::new(&jp2).expect("JP2 decoder");
    let surface = decoder
        .decode_to_device(PixelFormat::Rgb8, BackendRequest::Auto)
        .expect("unmeasured JP2 Auto surface");
    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cpu);
    assert_eq!(surface.residency(), SurfaceResidency::Host);

    let inputs = vec![bytes.as_slice(); 16];
    let mut context = j2k_cuda::J2kContext::default();
    let mut pool = j2k_cuda::J2kScratchPool::new();
    let surfaces = Codec::decode_tiles_to_device(
        &mut context,
        &mut pool,
        &inputs,
        PixelFormat::Rgb8,
        BackendRequest::Auto,
    )
    .expect("promoted repeated Auto batch");
    assert_eq!(surfaces.len(), inputs.len());
    assert!(surfaces.iter().all(|surface| {
        surface.backend_kind() == j2k_core::BackendKind::Cuda
            && surface.residency() == SurfaceResidency::CudaResidentDecode
    }));

    // A 640 x 480 single image measured slower on CUDA and stays on the CPU.
    let retained = fixture_classic(640, 480, 3, false);
    let retained_support =
        j2k::J2kDecoder::inspect_support(&retained).expect("inspect retained workload");
    assert_eq!(retained_support.info.dimensions, (640, 480));
    assert_eq!(
        retained_support.transfer_syntax,
        CompressedTransferSyntax::Jpeg2000Lossy
    );
    let mut decoder = J2kDecoder::new(&retained).expect("retained decoder");
    let surface = decoder
        .decode_to_device(PixelFormat::Rgb8, BackendRequest::Auto)
        .expect("retained Auto surface");
    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cpu);
    assert_eq!(surface.residency(), SurfaceResidency::Host);
}

#[test]
fn explicit_cuda_classic_j2k_request_matches_native() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }
    let bytes = fixture();
    let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
    let surface = decoder
        .decode_to_device(PixelFormat::Rgb8, BackendRequest::Cuda)
        .expect("strict CUDA classic J2K surface");
    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
    assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
    assert_eq!(surface.as_host_bytes(), None);

    let mut downloaded = vec![0u8; surface.byte_len()];
    surface
        .download_into(&mut downloaded, surface.pitch_bytes())
        .expect("download CUDA classic surface");
    let mut expected = vec![0u8; downloaded.len()];
    let mut host_decoder = J2kDecoder::new(&bytes).expect("host decoder");
    host_decoder
        .decode_into(&mut expected, 2 * 3, PixelFormat::Rgb8)
        .expect("host classic decode");

    assert_eq!(downloaded, expected);
}

#[test]
fn explicit_cuda_classic_image_contract_matches_native() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }
    let dimensions = (8, 8);
    let roi = Rect {
        x: 1,
        y: 2,
        w: 6,
        h: 5,
    };
    let cases = [
        StrictDecodeCase::Full,
        StrictDecodeCase::Region(roi),
        StrictDecodeCase::Scaled(Downscale::Half),
        StrictDecodeCase::RegionScaled(roi, Downscale::Half),
    ];

    for reversible in [true, false] {
        let gray_raw = fixture_classic(dimensions.0, dimensions.1, 1, reversible);
        let gray_jp2 = wrap_jp2_codestream(&gray_raw, dimensions.0, dimensions.1, 1, 8, 17);
        let color_raw = fixture_classic(dimensions.0, dimensions.1, 3, reversible);
        let color_jp2 = wrap_jp2_codestream(&color_raw, dimensions.0, dimensions.1, 3, 8, 16);

        for bytes in [&gray_raw, &gray_jp2] {
            for format in [PixelFormat::Gray8, PixelFormat::Gray16] {
                for case in cases {
                    let surface = decode_strict_cuda_case(bytes, format, case)
                        .expect("strict CUDA classic grayscale surface");
                    assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
                    let mut actual = vec![0; surface.byte_len()];
                    surface
                        .download_into(&mut actual, surface.pitch_bytes())
                        .expect("download classic grayscale surface");
                    let expected = expected_host_decode_case(bytes, format, case, dimensions);
                    assert_bytes_equal(
                        &actual,
                        &expected,
                        &format!("classic reversible={reversible} grayscale {format:?} {case:?}"),
                    );
                }
            }
        }

        for bytes in [&color_raw, &color_jp2] {
            for format in [
                PixelFormat::Rgb8,
                PixelFormat::Rgba8,
                PixelFormat::Rgb16,
                PixelFormat::Rgba16,
            ] {
                for case in cases {
                    let surface = decode_strict_cuda_case(bytes, format, case)
                        .expect("strict CUDA classic color surface");
                    assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
                    let mut actual = vec![0; surface.byte_len()];
                    surface
                        .download_into(&mut actual, surface.pitch_bytes())
                        .expect("download classic color surface");
                    let expected = expected_host_decode_case(bytes, format, case, dimensions);
                    assert_bytes_equal(
                        &actual,
                        &expected,
                        &format!("classic reversible={reversible} color {format:?} {case:?}"),
                    );
                }
            }
        }
    }
}

#[cfg(feature = "cuda-runtime")]
#[test]
fn explicit_cuda_classic_rgba16_reaches_runtime_boundary() {
    let bytes = fixture();
    let mut decoder = J2kDecoder::new(&bytes).expect("decoder");

    match decoder.decode_to_device(PixelFormat::Rgba16, BackendRequest::Cuda) {
        Ok(surface) => assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode),
        Err(Error::CudaUnavailable | Error::CudaRuntime { .. }) => {}
        Err(error) => panic!("classic Rgba16 must reach the CUDA runtime boundary: {error}"),
    }
}

#[test]
fn explicit_cuda_request_returns_cuda_surface_when_cuda_runtime_required() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }

    let bytes = fixture_ht_gray8();
    let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
    let surface = decoder
        .decode_to_device(PixelFormat::Gray8, BackendRequest::Cuda)
        .expect("strict CUDA HTJ2K surface");
    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
    assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
    assert_eq!(surface.as_host_bytes(), None);
    assert_resident_cuda_surface(&surface);
    assert_eq!(surface.dimensions(), (4, 4));

    let mut downloaded = vec![0u8; surface.byte_len()];
    surface
        .download_into(&mut downloaded, surface.pitch_bytes())
        .expect("download cuda surface");

    let mut host_decoder = J2kDecoder::new(&bytes).expect("host decoder");
    let mut expected = [0u8; 16];
    host_decoder
        .decode_into(&mut expected, 4, PixelFormat::Gray8)
        .expect("host decode");
    assert_eq!(downloaded, expected);
}

#[test]
fn explicit_cuda_profile_reports_gpu_stage_timings_when_cuda_runtime_required() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }

    let bytes = fixture_ht_gray8();
    let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
    let mut session = CudaSession::default();
    let (surface, report) = decoder
        .decode_to_device_with_session_and_profile(PixelFormat::Gray8, &mut session)
        .expect("strict CUDA HTJ2K profiled surface");

    assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
    assert_resident_cuda_surface(&surface);
    assert!(report.dispatch_count > 0);
    assert!(report.ht_cleanup_us > 0);
    assert_eq!(report.detail.ht_refinement_dispatch_count, 0);
    assert_eq!(report.dequant_us, 0);
    assert_eq!(report.detail.dequant_dispatch_count, 0);
    assert_eq!(report.detail.fused_dequant_dispatch_count, 1);
    assert!(report.idwt_us > 0);
    assert!(report.store_us > 0);
    assert_eq!(report.residency, SurfaceResidency::CudaResidentDecode);
}

#[test]
fn explicit_cuda_classic_profile_splits_entropy_route_timings_when_cuda_runtime_required() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }

    let bytes = fixture_classic(64, 64, 1, true);
    let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
    let mut session = CudaSession::default();
    let (surface, report) = decoder
        .decode_to_device_with_session_and_profile(PixelFormat::Gray8, &mut session)
        .expect("strict CUDA classic profiled surface");

    assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
    assert_resident_cuda_surface(&surface);
    assert!(report.classic_tier1_us > 0);
    assert!(report.detail.classic_dispatch_count > 0);
    assert_eq!(
        report.detail.fused_dequant_dispatch_count,
        report.detail.classic_dispatch_count
    );
    assert_eq!(report.ht_cleanup_us, 0);
    assert!(report.detail.job_upload_us > 0);
    assert!(report.detail.table_upload_us > 0);
    assert!(report.detail.status_d2h_us > 0);
    assert!(report.h2d_us >= report.detail.job_upload_us + report.detail.table_upload_us);
}

#[test]
fn explicit_cuda_region_surface_matches_host_when_cuda_runtime_required() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }

    let bytes = fixture_ht_gray8();
    let roi = Rect {
        x: 1,
        y: 0,
        w: 2,
        h: 3,
    };
    let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
    let surface = decoder
        .decode_region_to_device(PixelFormat::Gray8, roi, BackendRequest::Cuda)
        .expect("strict CUDA HTJ2K ROI surface");
    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
    assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
    assert_eq!(surface.as_host_bytes(), None);
    assert_resident_cuda_surface(&surface);
    assert_eq!(surface.dimensions(), (roi.w, roi.h));

    let mut downloaded = vec![0u8; surface.byte_len()];
    surface
        .download_into(&mut downloaded, surface.pitch_bytes())
        .expect("download cuda ROI surface");

    let mut host_decoder = J2kDecoder::new(&bytes).expect("host decoder");
    let mut expected = vec![0u8; roi.w as usize * roi.h as usize];
    host_decoder
        .decode_region_into(
            &mut j2k_cuda::J2kScratchPool::new(),
            &mut expected,
            roi.w as usize,
            PixelFormat::Gray8,
            roi,
        )
        .expect("host ROI decode");
    assert_eq!(downloaded, expected);
}

#[test]
fn explicit_cuda_scaled_surface_matches_host_when_cuda_runtime_required() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }

    let bytes = fixture_ht_gray8();
    let scale = Downscale::Half;
    let scaled = Rect::full((4, 4)).scaled_covering(scale);
    let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
    let surface = decoder
        .decode_scaled_to_device(PixelFormat::Gray8, scale, BackendRequest::Cuda)
        .expect("strict CUDA HTJ2K scaled surface");
    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
    assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
    assert_eq!(surface.as_host_bytes(), None);
    assert_resident_cuda_surface(&surface);
    assert_eq!(surface.dimensions(), (scaled.w, scaled.h));

    let mut downloaded = vec![0u8; surface.byte_len()];
    surface
        .download_into(&mut downloaded, surface.pitch_bytes())
        .expect("download cuda scaled surface");

    let mut host_decoder = J2kDecoder::new(&bytes).expect("host decoder");
    let mut expected = vec![0u8; scaled.w as usize * scaled.h as usize];
    host_decoder
        .decode_scaled_into(
            &mut j2k_cuda::J2kScratchPool::new(),
            &mut expected,
            scaled.w as usize,
            PixelFormat::Gray8,
            scale,
        )
        .expect("host scaled decode");
    assert_eq!(downloaded, expected);
}

#[test]
fn explicit_cuda_rgb8_request_returns_resident_surface_when_cuda_runtime_required() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }

    let (bytes, pixels) = fixture_ht_rgb8();
    let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
    let surface = decoder
        .decode_to_device(PixelFormat::Rgb8, BackendRequest::Cuda)
        .expect("strict CUDA HTJ2K RGB surface");
    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
    assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
    assert_eq!(surface.as_host_bytes(), None);
    assert_resident_cuda_surface(&surface);
    assert_eq!(surface.dimensions(), (4, 4));

    let mut downloaded = vec![0u8; surface.byte_len()];
    surface
        .download_into(&mut downloaded, surface.pitch_bytes())
        .expect("download cuda surface");

    let mut host_decoder = J2kDecoder::new(&bytes).expect("host decoder");
    let mut expected = vec![0u8; pixels.len()];
    host_decoder
        .decode_into(&mut expected, 4 * 3, PixelFormat::Rgb8)
        .expect("host decode");
    assert_eq!(downloaded, expected);
}

#[test]
fn explicit_cuda_rgb8_profile_keeps_fused_mct_store_accounting_when_runtime_required() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }

    let (bytes, pixels) = fixture_ht_rgb8();
    let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
    let mut session = CudaSession::default();
    let (surface, report) = decoder
        .decode_to_device_with_session_and_profile(PixelFormat::Rgb8, &mut session)
        .expect("profiled strict CUDA HTJ2K RGB surface");

    let mut downloaded = vec![0u8; surface.byte_len()];
    surface
        .download_into(&mut downloaded, surface.pitch_bytes())
        .expect("download profiled CUDA RGB surface");
    let mut host_decoder = J2kDecoder::new(&bytes).expect("host decoder");
    let mut expected = vec![0u8; pixels.len()];
    host_decoder
        .decode_into(&mut expected, 4 * 3, PixelFormat::Rgb8)
        .expect("host RGB decode");

    assert_eq!(downloaded, expected);
    assert_eq!(report.mct_us, 0);
    assert_eq!(report.detail.mct_dispatch_count, 0);
    assert_eq!(report.detail.store_dispatch_count, 1);
}

#[cfg(feature = "cuda-runtime")]
#[test]
fn explicit_cuda_rgb8_region_request_reaches_runtime_boundary() {
    let (bytes, _) = fixture_ht_rgb8();
    let roi = Rect {
        x: 1,
        y: 0,
        w: 2,
        h: 3,
    };
    let mut decoder = J2kDecoder::new(&bytes).expect("decoder");

    match decoder.decode_region_to_device(PixelFormat::Rgb8, roi, BackendRequest::Cuda) {
        Ok(surface) => {
            assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
            assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
            assert_eq!(surface.dimensions(), (roi.w, roi.h));
        }
        Err(Error::UnsupportedCudaRequest { reason }) => {
            panic!("RGB ROI must not stop at strict unsupported before CUDA runtime: {reason}");
        }
        Err(Error::CudaUnavailable | Error::CudaRuntime { .. }) => {}
        Err(error) => panic!("unexpected RGB ROI strict CUDA error: {error}"),
    }
}

#[cfg(feature = "cuda-runtime")]
#[test]
fn explicit_cuda_rgba_requests_reach_runtime_boundary() {
    let (bytes, _) = fixture_ht_rgb8();

    for format in [PixelFormat::Rgba8, PixelFormat::Rgba16] {
        let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
        match decoder.decode_to_device(format, BackendRequest::Cuda) {
            Ok(surface) => {
                assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
                assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
                assert_eq!(surface.dimensions(), (4, 4));
            }
            Err(Error::UnsupportedCudaRequest { reason }) => {
                panic!(
                    "{format:?} must not stop at strict unsupported before CUDA runtime: {reason}"
                );
            }
            Err(Error::CudaUnavailable | Error::CudaRuntime { .. }) => {}
            Err(error) => panic!("unexpected {format:?} strict CUDA error: {error}"),
        }
    }
}

#[test]
fn explicit_cuda_rgb8_region_surface_matches_host_when_cuda_runtime_required() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }

    let (bytes, _) = fixture_ht_rgb8();
    let roi = Rect {
        x: 1,
        y: 0,
        w: 2,
        h: 3,
    };
    let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
    let surface = decoder
        .decode_region_to_device(PixelFormat::Rgb8, roi, BackendRequest::Cuda)
        .expect("strict CUDA HTJ2K RGB ROI surface");
    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
    assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
    assert_eq!(surface.as_host_bytes(), None);
    assert_resident_cuda_surface(&surface);
    assert_eq!(surface.dimensions(), (roi.w, roi.h));

    let mut downloaded = vec![0u8; surface.byte_len()];
    surface
        .download_into(&mut downloaded, surface.pitch_bytes())
        .expect("download cuda RGB ROI surface");

    let mut host_decoder = J2kDecoder::new(&bytes).expect("host decoder");
    let mut expected = vec![0u8; roi.w as usize * roi.h as usize * 3];
    host_decoder
        .decode_region_into(
            &mut j2k_cuda::J2kScratchPool::new(),
            &mut expected,
            roi.w as usize * 3,
            PixelFormat::Rgb8,
            roi,
        )
        .expect("host RGB ROI decode");
    assert_eq!(downloaded, expected);
}

#[test]
fn explicit_cuda_scaled_rgb8_surface_matches_host_when_cuda_runtime_required() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }

    let (bytes, _) = fixture_ht_rgb8();
    let scale = Downscale::Half;
    let scaled = Rect::full((4, 4)).scaled_covering(scale);
    let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
    let surface = decoder
        .decode_scaled_to_device(PixelFormat::Rgb8, scale, BackendRequest::Cuda)
        .expect("strict CUDA HTJ2K scaled RGB surface");
    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
    assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
    assert_eq!(surface.as_host_bytes(), None);
    assert_resident_cuda_surface(&surface);
    assert_eq!(surface.dimensions(), (scaled.w, scaled.h));

    let mut downloaded = vec![0u8; surface.byte_len()];
    surface
        .download_into(&mut downloaded, surface.pitch_bytes())
        .expect("download cuda scaled RGB surface");

    let mut host_decoder = J2kDecoder::new(&bytes).expect("host decoder");
    let mut expected = vec![0u8; scaled.w as usize * scaled.h as usize * 3];
    host_decoder
        .decode_scaled_into(
            &mut j2k_cuda::J2kScratchPool::new(),
            &mut expected,
            scaled.w as usize * 3,
            PixelFormat::Rgb8,
            scale,
        )
        .expect("host scaled RGB decode");
    assert_eq!(downloaded, expected);
}

#[test]
fn explicit_cuda_rgb8_region_scaled_surface_matches_host_when_cuda_runtime_required() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }

    let (bytes, _) = fixture_ht_rgb8();
    let roi = Rect {
        x: 1,
        y: 0,
        w: 2,
        h: 3,
    };
    let scale = Downscale::Half;
    let scaled = roi.scaled_covering(scale);
    let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
    let surface = decoder
        .decode_region_scaled_to_device(PixelFormat::Rgb8, roi, scale, BackendRequest::Cuda)
        .expect("strict CUDA HTJ2K RGB region+scaled surface");
    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
    assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
    assert_eq!(surface.as_host_bytes(), None);
    assert_resident_cuda_surface(&surface);
    assert_eq!(surface.dimensions(), (scaled.w, scaled.h));

    let mut downloaded = vec![0u8; surface.byte_len()];
    surface
        .download_into(&mut downloaded, surface.pitch_bytes())
        .expect("download cuda RGB region+scaled surface");

    let mut host_decoder = J2kDecoder::new(&bytes).expect("host decoder");
    let mut expected = vec![0u8; scaled.w as usize * scaled.h as usize * 3];
    host_decoder
        .decode_region_scaled_into(
            &mut j2k_cuda::J2kScratchPool::new(),
            &mut expected,
            scaled.w as usize * 3,
            PixelFormat::Rgb8,
            roi,
            scale,
        )
        .expect("host RGB region+scaled decode");
    assert_eq!(downloaded, expected);
}

#[test]
fn explicit_cuda_gray16_and_rgb16_requests_return_resident_surfaces_when_cuda_runtime_required() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }

    let gray_bytes = fixture_ht_gray8();
    let mut gray_decoder = J2kDecoder::new(&gray_bytes).expect("gray decoder");
    let gray_surface = gray_decoder
        .decode_to_device(PixelFormat::Gray16, BackendRequest::Cuda)
        .expect("strict CUDA HTJ2K Gray16 surface");
    assert_eq!(gray_surface.backend_kind(), j2k_core::BackendKind::Cuda);
    assert_eq!(
        gray_surface.residency(),
        SurfaceResidency::CudaResidentDecode
    );
    assert_resident_cuda_surface(&gray_surface);

    let mut gray_downloaded = vec![0u8; gray_surface.byte_len()];
    gray_surface
        .download_into(&mut gray_downloaded, gray_surface.pitch_bytes())
        .expect("download Gray16 cuda surface");
    let mut host_gray_decoder = J2kDecoder::new(&gray_bytes).expect("host gray decoder");
    let mut expected_gray = vec![0u8; 4 * 4 * 2];
    host_gray_decoder
        .decode_into(&mut expected_gray, 4 * 2, PixelFormat::Gray16)
        .expect("host Gray16 decode");
    assert_eq!(gray_downloaded, expected_gray);

    let (rgb_bytes, _) = fixture_ht_rgb8();
    let mut rgb_decoder = J2kDecoder::new(&rgb_bytes).expect("rgb decoder");
    let rgb_surface = rgb_decoder
        .decode_to_device(PixelFormat::Rgb16, BackendRequest::Cuda)
        .expect("strict CUDA HTJ2K Rgb16 surface");
    assert_eq!(rgb_surface.backend_kind(), j2k_core::BackendKind::Cuda);
    assert_eq!(
        rgb_surface.residency(),
        SurfaceResidency::CudaResidentDecode
    );
    assert_resident_cuda_surface(&rgb_surface);

    let mut rgb_downloaded = vec![0u8; rgb_surface.byte_len()];
    rgb_surface
        .download_into(&mut rgb_downloaded, rgb_surface.pitch_bytes())
        .expect("download Rgb16 cuda surface");
    let mut host_rgb_decoder = J2kDecoder::new(&rgb_bytes).expect("host rgb decoder");
    let mut expected_rgb = vec![0u8; 4 * 4 * 3 * 2];
    host_rgb_decoder
        .decode_into(&mut expected_rgb, 4 * 3 * 2, PixelFormat::Rgb16)
        .expect("host Rgb16 decode");
    assert_eq!(rgb_downloaded, expected_rgb);
}

#[test]
fn explicit_cuda_rgba8_and_rgba16_requests_return_resident_surfaces_when_cuda_runtime_required() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }

    let (bytes, _) = fixture_ht_rgb8();

    let mut rgba8_decoder = J2kDecoder::new(&bytes).expect("rgba8 decoder");
    let rgba8_surface = rgba8_decoder
        .decode_to_device(PixelFormat::Rgba8, BackendRequest::Cuda)
        .expect("strict CUDA HTJ2K Rgba8 surface");
    assert_eq!(rgba8_surface.backend_kind(), j2k_core::BackendKind::Cuda);
    assert_eq!(
        rgba8_surface.residency(),
        SurfaceResidency::CudaResidentDecode
    );
    assert_eq!(rgba8_surface.as_host_bytes(), None);
    assert_resident_cuda_surface(&rgba8_surface);
    assert_eq!(rgba8_surface.dimensions(), (4, 4));

    let mut rgba8_downloaded = vec![0u8; rgba8_surface.byte_len()];
    rgba8_surface
        .download_into(&mut rgba8_downloaded, rgba8_surface.pitch_bytes())
        .expect("download Rgba8 cuda surface");
    let mut host_rgba8_decoder = J2kDecoder::new(&bytes).expect("host rgba8 decoder");
    let mut expected_rgba8 = vec![0u8; 4 * 4 * 4];
    host_rgba8_decoder
        .decode_into(&mut expected_rgba8, 4 * 4, PixelFormat::Rgba8)
        .expect("host Rgba8 decode");
    assert_eq!(rgba8_downloaded, expected_rgba8);

    let mut rgba16_decoder = J2kDecoder::new(&bytes).expect("rgba16 decoder");
    let rgba16_surface = rgba16_decoder
        .decode_to_device(PixelFormat::Rgba16, BackendRequest::Cuda)
        .expect("strict CUDA HTJ2K Rgba16 surface");
    assert_eq!(rgba16_surface.backend_kind(), j2k_core::BackendKind::Cuda);
    assert_eq!(
        rgba16_surface.residency(),
        SurfaceResidency::CudaResidentDecode
    );
    assert_eq!(rgba16_surface.as_host_bytes(), None);
    assert_resident_cuda_surface(&rgba16_surface);
    assert_eq!(rgba16_surface.dimensions(), (4, 4));

    let mut rgba16_downloaded = vec![0u8; rgba16_surface.byte_len()];
    rgba16_surface
        .download_into(&mut rgba16_downloaded, rgba16_surface.pitch_bytes())
        .expect("download Rgba16 cuda surface");
    let expected_rgba16 =
        expected_host_decode_case(&bytes, PixelFormat::Rgba16, StrictDecodeCase::Full, (4, 4));
    assert_eq!(rgba16_downloaded, expected_rgba16);
}

#[cfg(feature = "cuda-runtime")]
#[test]
fn explicit_cuda_16bit_and_rgba_region_scaled_requests_reach_runtime_boundary() {
    let gray_bytes = fixture_ht_gray8();
    let (rgb_bytes, _) = fixture_ht_rgb8();
    let roi = Rect {
        x: 1,
        y: 0,
        w: 2,
        h: 3,
    };
    let cases = [
        StrictDecodeCase::Region(roi),
        StrictDecodeCase::Scaled(Downscale::Half),
        StrictDecodeCase::RegionScaled(roi, Downscale::Half),
    ];

    for case in cases {
        match decode_strict_cuda_case(&gray_bytes, PixelFormat::Gray16, case) {
            Ok(surface) => {
                assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
                assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
                assert_eq!(surface.dimensions(), case.output_dims((4, 4)));
            }
            Err(Error::UnsupportedCudaRequest { reason }) => {
                panic!("Gray16 {case:?} must reach CUDA runtime boundary: {reason}");
            }
            Err(Error::CudaUnavailable | Error::CudaRuntime { .. }) => {}
            Err(error) => panic!("unexpected Gray16 {case:?} strict CUDA error: {error}"),
        }
    }

    for format in [PixelFormat::Rgb16, PixelFormat::Rgba8, PixelFormat::Rgba16] {
        for case in cases {
            match decode_strict_cuda_case(&rgb_bytes, format, case) {
                Ok(surface) => {
                    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
                    assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
                    assert_eq!(surface.dimensions(), case.output_dims((4, 4)));
                }
                Err(Error::UnsupportedCudaRequest { reason }) => {
                    panic!("{format:?} {case:?} must reach CUDA runtime boundary: {reason}");
                }
                Err(Error::CudaUnavailable | Error::CudaRuntime { .. }) => {}
                Err(error) => panic!("unexpected {format:?} {case:?} strict CUDA error: {error}"),
            }
        }
    }
}

#[test]
fn explicit_cuda_16bit_and_rgba_region_scaled_surfaces_match_host_when_cuda_runtime_required() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }

    let gray_bytes = fixture_ht_gray8();
    let (rgb_bytes, _) = fixture_ht_rgb8();
    let roi = Rect {
        x: 1,
        y: 0,
        w: 2,
        h: 3,
    };
    let cases = [
        StrictDecodeCase::Region(roi),
        StrictDecodeCase::Scaled(Downscale::Half),
        StrictDecodeCase::RegionScaled(roi, Downscale::Half),
    ];

    for case in cases {
        let surface = decode_strict_cuda_case(&gray_bytes, PixelFormat::Gray16, case)
            .expect("strict CUDA HTJ2K Gray16 surface");
        assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
        assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
        assert_eq!(surface.as_host_bytes(), None);
        assert_resident_cuda_surface(&surface);
        assert_eq!(surface.dimensions(), case.output_dims((4, 4)));

        let mut downloaded = vec![0u8; surface.byte_len()];
        surface
            .download_into(&mut downloaded, surface.pitch_bytes())
            .expect("download Gray16 cuda surface");
        let expected = expected_host_decode_case(&gray_bytes, PixelFormat::Gray16, case, (4, 4));
        assert_eq!(downloaded, expected, "Gray16 {case:?}");
    }

    for format in [PixelFormat::Rgb16, PixelFormat::Rgba8, PixelFormat::Rgba16] {
        for case in cases {
            let surface = decode_strict_cuda_case(&rgb_bytes, format, case)
                .expect("strict CUDA HTJ2K color surface");
            assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
            assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
            assert_eq!(surface.as_host_bytes(), None);
            assert_resident_cuda_surface(&surface);
            assert_eq!(surface.dimensions(), case.output_dims((4, 4)));

            let mut downloaded = vec![0u8; surface.byte_len()];
            surface
                .download_into(&mut downloaded, surface.pitch_bytes())
                .expect("download color cuda surface");
            let expected = expected_host_decode_case(&rgb_bytes, format, case, (4, 4));
            assert_eq!(downloaded, expected, "{format:?} {case:?}");
        }
    }
}

#[cfg(feature = "cuda-runtime")]
#[test]
fn explicit_cuda_irreversible_97_requests_reach_runtime_boundary() {
    let gray_bytes = fixture_ht_gray8_irreversible_97();
    let rgb_bytes = fixture_ht_rgb8_irreversible_97();
    let roi = Rect {
        x: 1,
        y: 0,
        w: 2,
        h: 3,
    };
    let cases = [
        StrictDecodeCase::Full,
        StrictDecodeCase::Region(roi),
        StrictDecodeCase::Scaled(Downscale::Half),
        StrictDecodeCase::RegionScaled(roi, Downscale::Half),
    ];

    for case in cases {
        match decode_strict_cuda_case(&gray_bytes, PixelFormat::Gray8, case) {
            Ok(surface) => {
                assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
                assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
                assert_eq!(surface.dimensions(), case.output_dims((4, 4)));
            }
            Err(Error::UnsupportedCudaRequest { reason }) => {
                panic!("irreversible Gray8 {case:?} must reach CUDA runtime boundary: {reason}");
            }
            Err(Error::CudaUnavailable | Error::CudaRuntime { .. }) => {}
            Err(error) => panic!("unexpected irreversible Gray8 {case:?} CUDA error: {error}"),
        }
    }

    for case in cases {
        match decode_strict_cuda_case(&rgb_bytes, PixelFormat::Rgb8, case) {
            Ok(surface) => {
                assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
                assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
                assert_eq!(surface.dimensions(), case.output_dims((4, 4)));
            }
            Err(Error::UnsupportedCudaRequest { reason }) => {
                panic!("irreversible Rgb8 {case:?} must reach CUDA runtime boundary: {reason}");
            }
            Err(Error::CudaUnavailable | Error::CudaRuntime { .. }) => {}
            Err(error) => panic!("unexpected irreversible Rgb8 {case:?} CUDA error: {error}"),
        }
    }
}

#[test]
fn explicit_cuda_irreversible_97_surfaces_match_host_when_cuda_runtime_required() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }

    let gray_bytes = fixture_ht_gray8_irreversible_97();
    let rgb_bytes = fixture_ht_rgb8_irreversible_97();
    let roi = Rect {
        x: 1,
        y: 0,
        w: 2,
        h: 3,
    };
    let cases = [
        StrictDecodeCase::Full,
        StrictDecodeCase::Region(roi),
        StrictDecodeCase::Scaled(Downscale::Half),
        StrictDecodeCase::RegionScaled(roi, Downscale::Half),
    ];

    for case in cases {
        let surface = decode_strict_cuda_case(&gray_bytes, PixelFormat::Gray8, case)
            .expect("strict CUDA HTJ2K irreversible Gray8 surface");
        assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
        assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
        assert_eq!(surface.as_host_bytes(), None);
        assert_resident_cuda_surface(&surface);
        assert_eq!(surface.dimensions(), case.output_dims((4, 4)));

        let mut downloaded = vec![0u8; surface.byte_len()];
        surface
            .download_into(&mut downloaded, surface.pitch_bytes())
            .expect("download irreversible Gray8 cuda surface");
        let expected = expected_host_decode_case(&gray_bytes, PixelFormat::Gray8, case, (4, 4));
        assert_bytes_equal(
            &downloaded,
            &expected,
            &format!("irreversible Gray8 {case:?}"),
        );
    }

    for case in cases {
        let surface = decode_strict_cuda_case(&rgb_bytes, PixelFormat::Rgb8, case)
            .expect("strict CUDA HTJ2K irreversible Rgb8 surface");
        assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
        assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
        assert_eq!(surface.as_host_bytes(), None);
        assert_resident_cuda_surface(&surface);
        assert_eq!(surface.dimensions(), case.output_dims((4, 4)));

        let mut downloaded = vec![0u8; surface.byte_len()];
        surface
            .download_into(&mut downloaded, surface.pitch_bytes())
            .expect("download irreversible Rgb8 cuda surface");
        let expected = expected_host_decode_case(&rgb_bytes, PixelFormat::Rgb8, case, (4, 4));
        assert_bytes_equal(
            &downloaded,
            &expected,
            &format!("irreversible Rgb8 {case:?}"),
        );
    }
}

#[cfg(feature = "cuda-runtime")]
#[test]
fn explicit_cuda_refinement_fixture_request_reaches_runtime_boundary() {
    let mut decoder = J2kDecoder::new(fixture_openhtj2k_refinement_odd()).expect("decoder");

    match decoder.decode_to_device(PixelFormat::Gray8, BackendRequest::Cuda) {
        Ok(surface) => {
            assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
            assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
            assert_eq!(surface.dimensions(), (17, 37));
        }
        Err(Error::UnsupportedCudaRequest { reason }) => {
            panic!("refinement fixture must reach CUDA runtime boundary: {reason}");
        }
        Err(Error::CudaUnavailable | Error::CudaRuntime { .. }) => {}
        Err(error) => panic!("unexpected refinement fixture strict CUDA error: {error}"),
    }
}

#[test]
fn explicit_cuda_refinement_fixture_surface_matches_oracle_when_cuda_runtime_required() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }

    let mut decoder = J2kDecoder::new(fixture_openhtj2k_refinement_odd()).expect("decoder");
    let surface = decoder
        .decode_to_device(PixelFormat::Gray8, BackendRequest::Cuda)
        .expect("strict CUDA HTJ2K refinement surface");
    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
    assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
    assert_eq!(surface.as_host_bytes(), None);
    assert_resident_cuda_surface(&surface);
    assert_eq!(surface.dimensions(), (17, 37));

    let mut downloaded = vec![0u8; surface.byte_len()];
    surface
        .download_into(&mut downloaded, surface.pitch_bytes())
        .expect("download refinement cuda surface");
    assert_eq!(downloaded, fixture_openhtj2k_refinement_odd_pixels());
}

#[test]
fn explicit_cuda_refinement_fixture_profile_reports_refine_when_cuda_runtime_required() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }

    let mut decoder = J2kDecoder::new(fixture_openhtj2k_refinement_odd()).expect("decoder");
    let mut session = CudaSession::default();
    let (surface, report) = decoder
        .decode_to_device_with_session_and_profile(PixelFormat::Gray8, &mut session)
        .expect("strict CUDA HTJ2K profiled refinement surface");

    assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
    assert_resident_cuda_surface(&surface);
    assert_eq!(report.block_count, 14);
    assert!(report.ht_cleanup_us > 0);
    assert!(report.ht_refine_us > 0);
    assert!(report.detail.ht_refinement_dispatch_count > 0);
    assert!(report.dequant_us > 0);
    assert!(report.idwt_us > 0);
    assert!(report.store_us > 0);
}

#[test]
fn explicit_cpu_staged_cuda_api_marks_cpu_upload_residency_when_cuda_runtime_required() {
    if !cuda_runtime_gate(module_path!()) {
        return;
    }

    let bytes = fixture();
    let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
    let mut session = CudaSession::default();
    let surface = decoder
        .decode_to_cpu_staged_cuda_surface_with_session(PixelFormat::Rgb8, &mut session)
        .expect("CPU-staged CUDA surface");

    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
    assert_eq!(surface.residency(), SurfaceResidency::CpuStagedCudaUpload);
    assert_eq!(surface.as_host_bytes(), None);
    assert_cpu_staged_cuda_surface(&surface);

    let mut downloaded = vec![0u8; surface.byte_len()];
    surface
        .download_into(&mut downloaded, surface.pitch_bytes())
        .expect("download CPU-staged CUDA surface");

    let mut host_decoder = J2kDecoder::new(&bytes).expect("host decoder");
    let mut expected = [0u8; 12];
    host_decoder
        .decode_into(&mut expected, 6, PixelFormat::Rgb8)
        .expect("host decode");
    assert_eq!(downloaded, expected);
}

#[test]
fn explicit_cuda_region_scaled_surface_matches_host_when_cuda_runtime_required() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }

    let bytes = fixture_ht_gray8();
    let roi = Rect {
        x: 1,
        y: 0,
        w: 2,
        h: 3,
    };
    let scale = Downscale::Half;
    let scaled = roi.scaled_covering(scale);
    let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
    let surface = decoder
        .decode_region_scaled_to_device(PixelFormat::Gray8, roi, scale, BackendRequest::Cuda)
        .expect("strict CUDA HTJ2K region+scaled surface");
    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
    assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
    assert_eq!(surface.as_host_bytes(), None);
    assert_resident_cuda_surface(&surface);
    assert_eq!(surface.dimensions(), (scaled.w, scaled.h));

    let mut downloaded = vec![0u8; surface.byte_len()];
    surface
        .download_into(&mut downloaded, surface.pitch_bytes())
        .expect("download cuda region+scaled surface");

    let mut host_decoder = J2kDecoder::new(&bytes).expect("host decoder");
    let mut expected = vec![0u8; scaled.w as usize * scaled.h as usize];
    host_decoder
        .decode_region_scaled_into(
            &mut j2k_cuda::J2kScratchPool::new(),
            &mut expected,
            scaled.w as usize,
            PixelFormat::Gray8,
            roi,
            scale,
        )
        .expect("host region+scaled decode");
    assert_eq!(downloaded, expected);
}

#[test]
fn explicit_cuda_download_respects_padded_stride_when_cuda_runtime_required() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }

    let bytes = fixture_ht_gray8();
    let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
    let surface = decoder
        .decode_to_device(PixelFormat::Gray8, BackendRequest::Cuda)
        .expect("cuda surface");
    assert_resident_cuda_surface(&surface);
    let row_bytes = surface.pitch_bytes();
    let stride = row_bytes + 5;
    let mut downloaded = vec![0xCD; stride * surface.dimensions().1 as usize];
    surface
        .download_into(&mut downloaded, stride)
        .expect("download cuda surface");

    let mut host_decoder = J2kDecoder::new(&bytes).expect("host decoder");
    let mut expected = [0u8; 16];
    host_decoder
        .decode_into(&mut expected, row_bytes, PixelFormat::Gray8)
        .expect("host decode");
    for (row, expected_row) in expected.chunks(row_bytes).enumerate() {
        let start = row * stride;
        assert_eq!(&downloaded[start..start + row_bytes], expected_row);
        assert_eq!(&downloaded[start + row_bytes..start + stride], &[0xCD; 5]);
    }
}

fn assert_cpu_staged_cuda_surface(surface: &j2k_cuda::Surface) {
    let cuda = surface.cuda_surface().expect("cuda surface");
    assert_ne!(cuda.device_ptr(), 0);
    assert!(cuda.stats().kernel_dispatches() > 0);
    assert!(cuda.stats().copy_kernel_dispatches() > 0);
    assert_eq!(cuda.stats().decode_kernel_dispatches(), 0);
}

fn assert_resident_cuda_surface(surface: &j2k_cuda::Surface) {
    let cuda = surface.cuda_surface().expect("cuda surface");
    assert_ne!(cuda.device_ptr(), 0);
    assert!(cuda.stats().kernel_dispatches() > 0);
    assert_eq!(cuda.stats().copy_kernel_dispatches(), 0);
    assert!(cuda.stats().decode_kernel_dispatches() > 0);
}

fn assert_cuda_batch_surface(surface: &j2k_cuda::Surface) {
    let cuda = surface.cuda_surface().expect("cuda batch surface");
    assert_ne!(cuda.device_ptr(), 0);
    assert_eq!(cuda.stats().copy_kernel_dispatches(), 0);
}

#[test]
fn submit_to_device_auto_falls_back_to_cpu_surface() {
    let bytes = fixture();
    let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
    let mut session = CudaSession::default();
    let surface = <J2kDecoder<'_> as ImageDecodeSubmit<'_>>::submit_to_device(
        &mut decoder,
        &mut session,
        PixelFormat::Rgb8,
        BackendRequest::Auto,
    )
    .expect("submission")
    .wait()
    .expect("surface");
    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cpu);
    assert!(surface.as_host_bytes().is_some());
    assert!(session.submissions() >= 1);
}

#[cfg(feature = "cuda-runtime")]
#[test]
fn submit_to_device_auto_does_not_initialize_cuda_runtime() {
    let bytes = fixture();
    let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
    let mut session = CudaSession::default();
    let surface = <J2kDecoder<'_> as ImageDecodeSubmit<'_>>::submit_to_device(
        &mut decoder,
        &mut session,
        PixelFormat::Rgb8,
        BackendRequest::Auto,
    )
    .expect("submission")
    .wait()
    .expect("surface");
    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cpu);
    assert_eq!(session.submissions(), 1);
    assert!(!session.is_runtime_initialized());
}

#[cfg(feature = "cuda-runtime")]
#[test]
fn explicit_cuda_submissions_reuse_session_runtime_when_required() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }

    let bytes = fixture_ht_gray8();
    let mut session = CudaSession::default();
    assert!(!session.is_runtime_initialized());

    let mut first = J2kDecoder::new(&bytes).expect("decoder");
    let first_surface = <J2kDecoder<'_> as ImageDecodeSubmit<'_>>::submit_to_device(
        &mut first,
        &mut session,
        PixelFormat::Gray8,
        BackendRequest::Cuda,
    )
    .expect("first submission")
    .wait()
    .expect("first surface");
    assert_eq!(first_surface.backend_kind(), j2k_core::BackendKind::Cuda);
    assert_resident_cuda_surface(&first_surface);
    assert!(session.is_runtime_initialized());

    let mut second = J2kDecoder::new(&bytes).expect("decoder");
    let second_surface = <J2kDecoder<'_> as ImageDecodeSubmit<'_>>::submit_to_device(
        &mut second,
        &mut session,
        PixelFormat::Gray8,
        BackendRequest::Cuda,
    )
    .expect("second submission")
    .wait()
    .expect("second surface");
    assert_eq!(second_surface.backend_kind(), j2k_core::BackendKind::Cuda);
    assert_resident_cuda_surface(&second_surface);
    assert_eq!(session.submissions(), 2);
    assert!(session.is_runtime_initialized());
}

#[test]
fn auto_classic_full_frame_surface_matches_host_decode() {
    let bytes = fixture();
    let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
    let surface = decoder
        .decode_to_device(PixelFormat::Rgb8, BackendRequest::Auto)
        .expect("surface");
    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cpu);

    let mut host_decoder = J2kDecoder::new(&bytes).expect("host decoder");
    let mut host = [0u8; 12];
    host_decoder
        .decode_into(&mut host, 6, PixelFormat::Rgb8)
        .expect("host decode");
    assert_eq!(surface.as_host_bytes(), Some(host.as_slice()));
}

#[test]
fn auto_htj2k_full_frame_surface_matches_host_decode() {
    let bytes = fixture_ht_gray8();
    let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
    let surface = decoder
        .decode_to_device(PixelFormat::Gray8, BackendRequest::Auto)
        .expect("surface");
    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cpu);

    let mut host_decoder = J2kDecoder::new(&bytes).expect("host decoder");
    let mut host = [0u8; 16];
    host_decoder
        .decode_into(&mut host, 4, PixelFormat::Gray8)
        .expect("host decode");
    assert_eq!(surface.as_host_bytes(), Some(host.as_slice()));
}

#[test]
fn auto_region_scaled_surface_matches_host_decode() {
    let bytes = fixture_ht_gray8();
    let roi = Rect {
        x: 1,
        y: 0,
        w: 2,
        h: 3,
    };
    let scale = Downscale::Half;
    let scaled = roi.scaled_covering(scale);
    let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
    let surface = decoder
        .decode_region_scaled_to_device(PixelFormat::Gray8, roi, scale, BackendRequest::Auto)
        .expect("surface");
    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cpu);
    assert_eq!(surface.dimensions(), (scaled.w, scaled.h));

    let mut host_decoder = J2kDecoder::new(&bytes).expect("host decoder");
    let mut host = vec![0u8; scaled.w as usize * scaled.h as usize];
    host_decoder
        .decode_region_scaled_into(
            &mut j2k_cuda::J2kScratchPool::new(),
            &mut host,
            scaled.w as usize,
            PixelFormat::Gray8,
            roi,
            scale,
        )
        .expect("host decode");
    assert_eq!(surface.as_host_bytes(), Some(host.as_slice()));
}

#[test]
fn tile_batch_region_cuda_surface_matches_host_when_cuda_runtime_required() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }

    let bytes = fixture_ht_gray8();
    let roi = Rect {
        x: 1,
        y: 0,
        w: 2,
        h: 3,
    };
    let mut ctx = j2k_cuda::J2kContext::default();
    let mut pool = j2k_cuda::J2kScratchPool::new();
    let surface = Codec::decode_tile_region_to_device(
        &mut ctx,
        &mut pool,
        &bytes,
        PixelFormat::Gray8,
        roi,
        BackendRequest::Cuda,
    )
    .expect("cuda tile batch ROI surface");
    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
    assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
    assert_eq!(surface.as_host_bytes(), None);
    assert_resident_cuda_surface(&surface);
    assert_eq!(surface.dimensions(), (roi.w, roi.h));

    let mut downloaded = vec![0u8; surface.byte_len()];
    surface
        .download_into(&mut downloaded, surface.pitch_bytes())
        .expect("download cuda surface");

    let mut host_decoder = J2kDecoder::new(&bytes).expect("host decoder");
    let mut expected = vec![0u8; roi.w as usize * roi.h as usize];
    host_decoder
        .decode_region_into(
            &mut j2k_cuda::J2kScratchPool::new(),
            &mut expected,
            roi.w as usize,
            PixelFormat::Gray8,
            roi,
        )
        .expect("host decode");
    assert_eq!(downloaded, expected);
}

#[test]
fn tile_batch_region_scaled_cuda_surface_matches_host_when_cuda_runtime_required() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }

    let bytes = fixture_ht_gray8();
    let roi = Rect {
        x: 1,
        y: 0,
        w: 2,
        h: 3,
    };
    let scale = Downscale::Half;
    let scaled = roi.scaled_covering(scale);
    let mut ctx = j2k_cuda::J2kContext::default();
    let mut pool = j2k_cuda::J2kScratchPool::new();
    let surface = Codec::decode_tile_region_scaled_to_device(
        &mut ctx,
        &mut pool,
        &bytes,
        PixelFormat::Gray8,
        roi,
        scale,
        BackendRequest::Cuda,
    )
    .expect("cuda tile batch scaled ROI surface");
    assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
    assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
    assert_eq!(surface.as_host_bytes(), None);
    assert_resident_cuda_surface(&surface);
    assert_eq!(surface.dimensions(), (scaled.w, scaled.h));

    let mut downloaded = vec![0u8; surface.byte_len()];
    surface
        .download_into(&mut downloaded, surface.pitch_bytes())
        .expect("download cuda scaled ROI surface");

    let mut host_decoder = J2kDecoder::new(&bytes).expect("host decoder");
    let mut expected = vec![0u8; scaled.w as usize * scaled.h as usize];
    host_decoder
        .decode_region_scaled_into(
            &mut j2k_cuda::J2kScratchPool::new(),
            &mut expected,
            scaled.w as usize,
            PixelFormat::Gray8,
            roi,
            scale,
        )
        .expect("host scaled ROI decode");
    assert_eq!(downloaded, expected);
}

#[test]
fn decode_tiles_to_device_auto_preserves_order_and_matches_host_bytes() {
    let bytes = fixture_ht_gray8();
    let mut ctx = j2k_cuda::J2kContext::default();
    let mut pool = j2k_cuda::J2kScratchPool::new();
    let inputs = [bytes.as_slice(), bytes.as_slice()];

    let surfaces = Codec::decode_tiles_to_device(
        &mut ctx,
        &mut pool,
        &inputs,
        PixelFormat::Gray8,
        BackendRequest::Auto,
    )
    .expect("batch surfaces");

    assert_eq!(surfaces.len(), inputs.len());
    let mut expected = [0u8; 16];
    J2kDecoder::new(&bytes)
        .expect("host decoder")
        .decode_into(&mut expected, 4, PixelFormat::Gray8)
        .expect("host decode");
    for surface in surfaces {
        assert_eq!(surface.dimensions(), (4, 4));
        assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cpu);
        assert_eq!(surface.residency(), SurfaceResidency::Host);
        assert_eq!(surface.as_host_bytes(), Some(expected.as_slice()));
    }
}

#[test]
fn decode_tiles_to_device_cpu_preserves_host_residency() {
    let bytes = fixture_ht_gray8();
    let mut ctx = j2k_cuda::J2kContext::default();
    let mut pool = j2k_cuda::J2kScratchPool::new();
    let inputs = [bytes.as_slice(), bytes.as_slice()];

    let surfaces = Codec::decode_tiles_to_device(
        &mut ctx,
        &mut pool,
        &inputs,
        PixelFormat::Gray8,
        BackendRequest::Cpu,
    )
    .expect("CPU batch surfaces");

    assert_eq!(surfaces.len(), inputs.len());
    for surface in surfaces {
        assert_eq!(surface.dimensions(), (4, 4));
        assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cpu);
        assert_eq!(surface.residency(), SurfaceResidency::Host);
        assert!(surface.as_host_bytes().is_some());
    }
}

#[test]
fn decode_tiles_to_device_explicit_cuda_rgb8_batch_matches_host_bytes() {
    // Cross tile boundaries, reflected edges and the single-row fallback.
    let cases = [
        (32, 32, fixture_ht_rgb8_pattern(32, 32, 17)),
        (33, 65, fixture_ht_rgb8_pattern(33, 65, 29)),
        (127, 129, fixture_ht_rgb8_pattern(127, 129, 43)),
        (1, 65, fixture_ht_rgb8_pattern(1, 65, 51)),
        (65, 1, fixture_ht_rgb8_pattern(65, 1, 61)),
        (63, 67, fixture_classic(63, 67, 3, false)),
        (65, 63, htj2k_rgb8_97_fixture(65, 63)),
    ];
    let mut ctx = j2k_cuda::J2kContext::default();
    let mut pool = j2k_cuda::J2kScratchPool::new();
    for (width, height, first) in cases {
        let second = if width == 32 && height == 32 {
            fixture_ht_rgb8_pattern(width, height, 73)
        } else {
            first.clone()
        };
        let inputs = [first.as_slice(), second.as_slice()];

        let surfaces = match Codec::decode_tiles_to_device(
            &mut ctx,
            &mut pool,
            &inputs,
            PixelFormat::Rgb8,
            BackendRequest::Cuda,
        ) {
            Ok(surfaces) => surfaces,
            Err(Error::CudaUnavailable) if cuda_device_unavailable_is_skip(module_path!()) => {
                return;
            }
            #[cfg(feature = "cuda-runtime")]
            Err(Error::CudaRuntime { .. }) if cuda_device_unavailable_is_skip(module_path!()) => {
                return;
            }
            Err(error) => panic!("strict CUDA RGB8 batch decode failed: {error}"),
        };

        assert_eq!(surfaces.len(), inputs.len());
        for surface in &surfaces {
            assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
            assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
            assert_eq!(surface.as_host_bytes(), None);
            assert_cuda_batch_surface(surface);
        }

        // A live surface must keep its allocation out of the session pool even
        // when a later batch completes before the first batch is downloaded.
        let later = Codec::decode_tiles_to_device(
            &mut ctx,
            &mut pool,
            &[inputs[1], inputs[0]],
            PixelFormat::Rgb8,
            BackendRequest::Cuda,
        )
        .expect("decode with earlier surfaces still live");
        drop(later);
        let downloaded =
            j2k_cuda::Surface::download_batch_tight(&surfaces).expect("download tight batch");
        let expected = inputs
            .iter()
            .flat_map(|input| {
                let mut out = vec![0u8; (width * height * 3) as usize];
                J2kDecoder::new(input)
                    .expect("host decoder")
                    .decode_into(&mut out, (width * 3) as usize, PixelFormat::Rgb8)
                    .expect("host decode");
                out
            })
            .collect::<Vec<_>>();
        let mismatch = downloaded.iter().zip(&expected).position(|(a, b)| a != b);
        assert_eq!(downloaded.len(), expected.len());
        assert_eq!(
            mismatch, None,
            "{width}x{height} first mismatching byte: {mismatch:?}"
        );
    }
}

#[test]
fn decode_tiles_to_device_explicit_cuda_reused_pool_clears_empty_and_sparse_ht_bands() {
    const WIDTH: u32 = 256;
    const HEIGHT: u32 = 256;
    const BATCH_SIZE: usize = 2;
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }

    let encode_fixture = |pixels: &[u8]| {
        let options = EncodeOptions {
            reversible: true,
            num_decomposition_levels: 1,
            ..EncodeOptions::default()
        };
        encode_htj2k(pixels, WIDTH, HEIGHT, 3, 8, false, &options)
            .expect("encode HT coefficient-clear fixture")
    };

    let constant_pixels = vec![128; (WIDTH * HEIGHT * 3) as usize];
    let mut sparse_pixels = constant_pixels.clone();
    // A corner-localized patch populates one of the four code blocks in each
    // subband, leaving the other three dependent on explicit zero filling.
    for y in 16..32 {
        for x in 16..32 {
            let offset = ((y * WIDTH + x) * 3) as usize;
            sparse_pixels[offset] = ((x * 17 + y * 7) & 0xff) as u8;
            sparse_pixels[offset + 1] = ((x * 29 + y * 11) & 0xff) as u8;
            sparse_pixels[offset + 2] = ((x * 43 + y * 13) & 0xff) as u8;
        }
    }

    let dense = fixture_ht_rgb8_pattern(WIDTH, HEIGHT, 43);
    let empty = encode_fixture(&constant_pixels);
    let sparse = encode_fixture(&sparse_pixels);
    let cases = [
        ("dense before", dense.as_slice()),
        ("empty", empty.as_slice()),
        ("sparse", sparse.as_slice()),
        ("dense after", dense.as_slice()),
    ];
    let mut ctx = j2k_cuda::J2kContext::default();
    let mut pool = j2k_cuda::J2kScratchPool::new();

    for (label, bytes) in cases {
        let inputs = [bytes; BATCH_SIZE];
        let surfaces = Codec::decode_tiles_to_device(
            &mut ctx,
            &mut pool,
            &inputs,
            PixelFormat::Rgb8,
            BackendRequest::Cuda,
        )
        .unwrap_or_else(|error| panic!("{label} strict CUDA batch decode failed: {error}"));
        let actual =
            j2k_cuda::Surface::download_batch_tight(&surfaces).expect("download tight batch");

        let mut expected = vec![0; (WIDTH * HEIGHT * 3) as usize];
        J2kDecoder::new(bytes)
            .expect("host decoder")
            .decode_into(&mut expected, (WIDTH * 3) as usize, PixelFormat::Rgb8)
            .expect("host decode");
        let expected = expected.repeat(BATCH_SIZE);
        let first_mismatch = actual
            .iter()
            .zip(&expected)
            .position(|(lhs, rhs)| lhs != rhs);
        assert_eq!(
            actual.len(),
            expected.len(),
            "{label} output length mismatch"
        );
        assert_eq!(
            first_mismatch, None,
            "{label} first mismatching byte: {first_mismatch:?}"
        );
    }
}

#[test]
fn decode_tiles_to_device_explicit_cuda_mixed_classic_ht_batch_matches_host_bytes() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }
    let classic = fixture_classic(32, 32, 3, true);
    let ht = fixture_ht_rgb8_pattern(32, 32, 29);
    let inputs = [classic.as_slice(), ht.as_slice()];
    let mut ctx = j2k_cuda::J2kContext::default();
    let mut pool = j2k_cuda::J2kScratchPool::new();

    let surfaces = Codec::decode_tiles_to_device(
        &mut ctx,
        &mut pool,
        &inputs,
        PixelFormat::Rgb8,
        BackendRequest::Cuda,
    )
    .expect("strict CUDA mixed classic/HT batch");
    assert_eq!(surfaces.len(), inputs.len());
    for surface in &surfaces {
        assert_cuda_batch_surface(surface);
    }

    let actual = j2k_cuda::Surface::download_batch_tight(&surfaces).expect("download mixed batch");
    let expected = inputs
        .iter()
        .flat_map(|input| {
            let mut output = vec![0; 32 * 32 * 3];
            J2kDecoder::new(input)
                .expect("host decoder")
                .decode_into(&mut output, 32 * 3, PixelFormat::Rgb8)
                .expect("host mixed batch decode");
            output
        })
        .collect::<Vec<_>>();
    assert_eq!(actual, expected);
}

#[test]
fn decode_tiles_to_device_explicit_cuda_mixed_grayscale_batch_matches_host_bytes() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }
    let classic = fixture_classic(8, 8, 1, true);
    let ht = fixture_ht_gray8();
    let inputs = [classic.as_slice(), ht.as_slice()];
    let mut ctx = j2k_cuda::J2kContext::default();
    let mut pool = j2k_cuda::J2kScratchPool::new();

    let surfaces = Codec::decode_tiles_to_device(
        &mut ctx,
        &mut pool,
        &inputs,
        PixelFormat::Gray8,
        BackendRequest::Cuda,
    )
    .expect("strict CUDA mixed grayscale batch");
    assert_eq!(surfaces.len(), 2);
    for surface in &surfaces {
        assert_resident_cuda_surface(surface);
    }

    let actual =
        j2k_cuda::Surface::download_batch_tight(&surfaces).expect("download mixed grayscale batch");
    let expected = inputs
        .iter()
        .zip([(8usize, 8usize), (4, 4)])
        .flat_map(|(input, (width, height))| {
            let mut output = vec![0; width * height];
            J2kDecoder::new(input)
                .expect("host decoder")
                .decode_into(&mut output, width, PixelFormat::Gray8)
                .expect("host mixed grayscale decode");
            output
        })
        .collect::<Vec<_>>();
    assert_eq!(actual, expected);
}

#[test]
fn decode_tiles_to_device_explicit_cuda_repeated_large_classic_gray_matches_host_bytes() {
    const WIDTH: usize = 640;
    const HEIGHT: usize = 480;

    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }
    let width_u32 = u32::try_from(WIDTH).expect("fixture width fits u32");
    let height_u32 = u32::try_from(HEIGHT).expect("fixture height fits u32");
    let classic = fixture_classic(width_u32, height_u32, 1, true);
    let mut sparse_pixels = vec![128; WIDTH * HEIGHT];
    for y in HEIGHT / 2 - 16..HEIGHT / 2 + 16 {
        for x in WIDTH / 2 - 16..WIDTH / 2 + 16 {
            sparse_pixels[y * WIDTH + x] =
                u8::try_from((x * 29 + y * 17) & 0xff).expect("masked to one byte");
        }
    }
    let sparse = encode(
        &sparse_pixels,
        width_u32,
        height_u32,
        1,
        8,
        false,
        &EncodeOptions {
            reversible: true,
            num_decomposition_levels: 2,
            ..EncodeOptions::default()
        },
    )
    .expect("encode sparse classic grayscale fixture");
    let cases = [
        ("textured", classic.as_slice()),
        ("sparse", sparse.as_slice()),
        ("textured reuse", classic.as_slice()),
    ]
    .map(|(label, bytes)| {
        let mut expected = vec![0; WIDTH * HEIGHT];
        J2kDecoder::new(bytes)
            .expect("host decoder")
            .decode_into(&mut expected, WIDTH, PixelFormat::Gray8)
            .expect("host repeated grayscale reference");
        (label, bytes, expected)
    });

    for (profiled, batch_size) in [(true, 1), (false, 1), (false, 2), (false, 16)] {
        let mut session = CudaSession::default();
        for (label, bytes, single) in &cases {
            let inputs = vec![*bytes; batch_size];
            let surfaces = if profiled {
                J2kDecoder::decode_batch_to_device_with_session_and_profile(
                    &inputs,
                    PixelFormat::Gray8,
                    &mut session,
                )
                .map(|(surfaces, _report)| surfaces)
            } else {
                J2kDecoder::decode_batch_to_device_with_session(
                    &inputs,
                    PixelFormat::Gray8,
                    &mut session,
                )
            }
            .expect("strict CUDA repeated classic grayscale batch");
            assert_eq!(surfaces.len(), batch_size);
            for surface in &surfaces {
                assert_resident_cuda_surface(surface);
            }

            let actual = j2k_cuda::Surface::download_batch_tight(&surfaces)
                .expect("download repeated gray batch");
            let expected = single.repeat(batch_size);
            let first_mismatch = actual
                .iter()
                .zip(&expected)
                .position(|(lhs, rhs)| lhs != rhs);
            assert_eq!(
                first_mismatch, None,
                "{label}, profiled={profiled}, batch size {batch_size} first mismatch: {first_mismatch:?}"
            );
        }
    }
}

#[test]
fn decode_tiles_to_device_explicit_cuda_rgba8_batch_matches_host_bytes() {
    let first = fixture_ht_rgb8_pattern(32, 32, 31);
    let second = fixture_ht_rgb8_pattern(32, 32, 47);
    let inputs = [first.as_slice(), second.as_slice()];
    let mut ctx = j2k_cuda::J2kContext::default();
    let mut pool = j2k_cuda::J2kScratchPool::new();

    let surfaces = match Codec::decode_tiles_to_device(
        &mut ctx,
        &mut pool,
        &inputs,
        PixelFormat::Rgba8,
        BackendRequest::Cuda,
    ) {
        Ok(surfaces) => surfaces,
        Err(Error::CudaUnavailable) if cuda_device_unavailable_is_skip(module_path!()) => return,
        #[cfg(feature = "cuda-runtime")]
        Err(Error::CudaRuntime { .. }) if cuda_device_unavailable_is_skip(module_path!()) => return,
        Err(error) => panic!("strict CUDA Rgba8 batch decode failed: {error}"),
    };

    assert_eq!(surfaces.len(), inputs.len());
    for surface in &surfaces {
        assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
        assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
        assert_eq!(surface.as_host_bytes(), None);
        assert_cuda_batch_surface(surface);
    }

    let downloaded =
        j2k_cuda::Surface::download_batch_tight(&surfaces).expect("download tight batch");
    let expected = inputs
        .iter()
        .flat_map(|input| {
            let mut out = vec![0u8; 32 * 32 * 4];
            J2kDecoder::new(input)
                .expect("host decoder")
                .decode_into(&mut out, 32 * 4, PixelFormat::Rgba8)
                .expect("host decode");
            out
        })
        .collect::<Vec<_>>();
    assert_eq!(downloaded, expected);
}

#[test]
fn decode_tiles_to_device_explicit_cuda_returns_cuda_surfaces_or_clear_unavailable_error() {
    let bytes = fixture_ht_gray8();
    let mut ctx = j2k_cuda::J2kContext::default();
    let mut pool = j2k_cuda::J2kScratchPool::new();
    let inputs = [bytes.as_slice(), bytes.as_slice()];

    match Codec::decode_tiles_to_device(
        &mut ctx,
        &mut pool,
        &inputs,
        PixelFormat::Gray8,
        BackendRequest::Cuda,
    ) {
        Ok(surfaces) => {
            assert_eq!(surfaces.len(), inputs.len());
            for surface in surfaces {
                assert_eq!(surface.backend_kind(), j2k_core::BackendKind::Cuda);
                assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
                assert_eq!(surface.as_host_bytes(), None);
                assert_resident_cuda_surface(&surface);
            }
        }
        Err(error) => assert!(
            error.is_unsupported() || cuda_oxide_ptx_missing_is_skip(&error, module_path!()),
            "{error}"
        ),
    }
}

/// A 17x13 gray image sampled `sampling`, coded losslessly on its component
/// grid.
fn shared_subsampling_gray(sampling: (u8, u8)) -> Vec<u8> {
    let grid = (
        17_u32.div_ceil(u32::from(sampling.0)),
        13_u32.div_ceil(u32::from(sampling.1)),
    );
    let samples: Vec<u8> = (0..grid.0 * grid.1)
        .map(|index| u8::try_from(index * 37 % 251).expect("sample fits u8"))
        .collect();
    let planes = [j2k_native::EncodeTypedComponentPlane {
        data: &samples,
        x_rsiz: sampling.0,
        y_rsiz: sampling.1,
        bit_depth: 8,
        signed: false,
    }];
    j2k_native::encode_typed_component_planes_53(
        &planes,
        17,
        13,
        &EncodeOptions {
            num_decomposition_levels: 2,
            ..EncodeOptions::default()
        },
    )
    .expect("encode shared-subsampling gray")
}

/// The CPU decode of `bytes` at `scale` in tightly packed rows, and their
/// dimensions.
fn cpu_gray8_rows(bytes: &[u8], scale: Downscale) -> (Vec<u8>, (u32, u32)) {
    let mut cpu = j2k::J2kDecoder::new(bytes).expect("CPU decoder");
    let (width, height) = cpu.info().dimensions;
    let stride = width as usize;
    let mut out = vec![0_u8; stride * height as usize];
    let written = cpu
        .decode_scaled_into(
            &mut j2k::J2kScratchPool::new(),
            &mut out,
            stride,
            PixelFormat::Gray8,
            scale,
        )
        .expect("CPU decode")
        .decoded;
    let rows = (0..written.h as usize)
        .flat_map(|y| out[y * stride..][..written.w as usize].to_vec())
        .collect();
    (rows, (written.w, written.h))
}

/// The CPU decode of `roi` of `bytes` at `scale` in tightly packed rows,
/// and their dimensions.
fn cpu_gray8_region_rows(bytes: &[u8], roi: Rect, scale: Downscale) -> (Vec<u8>, (u32, u32)) {
    let mut cpu = j2k::J2kDecoder::new(bytes).expect("CPU decoder");
    let levels = u8::try_from(scale.denominator().trailing_zeros()).expect("levels");
    let covered = cpu
        .reference_grid()
        .reduced_region(roi, levels)
        .expect("valid region");
    let mut out = vec![0_u8; (covered.w * covered.h) as usize];
    let written = cpu
        .decode_region_scaled_into(
            &mut j2k::J2kScratchPool::new(),
            &mut out,
            covered.w as usize,
            PixelFormat::Gray8,
            roi,
            scale,
        )
        .expect("CPU region decode")
        .decoded;
    assert_eq!(written, covered, "CPU region {roi:?} at {scale:?}");
    (out, (written.w, written.h))
}

/// Components that all share one sampling other than `(1, 1)` decode to
/// their smaller component grid. CPU surfaces of full, scaled and region
/// decodes must have the size and samples the CPU decode writes: the grid,
/// or the component samples a region holds. The surfaces once kept the
/// image area's size around the grid, and regions were unsupported. An
/// explicit CUDA decode of the same requests returns the same samples on a
/// CUDA surface; it once declined these images.
#[test]
fn cpu_surfaces_of_shared_subsampling_take_the_component_grid() {
    let roi = Rect {
        x: 2,
        y: 2,
        w: 9,
        h: 7,
    };
    for sampling in [(1, 2), (2, 1), (2, 2)] {
        let bytes = shared_subsampling_gray(sampling);
        for scale in [Downscale::None, Downscale::Half] {
            let (expected, dimensions) = cpu_gray8_rows(&bytes, scale);
            let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
            let mut ctx = j2k_cuda::J2kContext::default();
            let mut pool = j2k_cuda::J2kScratchPool::new();
            let surfaces = if scale == Downscale::None {
                [
                    decoder.decode_to_device(PixelFormat::Gray8, BackendRequest::Cpu),
                    Codec::decode_tile_to_device(
                        &mut ctx,
                        &mut pool,
                        &bytes,
                        PixelFormat::Gray8,
                        BackendRequest::Cpu,
                    ),
                ]
            } else {
                [
                    decoder.decode_scaled_to_device(PixelFormat::Gray8, scale, BackendRequest::Cpu),
                    Codec::decode_tile_scaled_to_device(
                        &mut ctx,
                        &mut pool,
                        &bytes,
                        PixelFormat::Gray8,
                        scale,
                        BackendRequest::Cpu,
                    ),
                ]
            };
            for (route, surface) in ["decoder", "tile"].into_iter().zip(surfaces) {
                let label = format!("{sampling:?} {scale:?} {route}");
                let surface = surface.unwrap_or_else(|error| panic!("{label}: {error}"));
                assert_eq!(surface.dimensions(), dimensions, "{label}");
                assert_eq!(
                    surface.as_host_bytes(),
                    Some(expected.as_slice()),
                    "{label}"
                );
            }
            assert_explicit_cuda_matches(&bytes, scale, &expected, dimensions);

            let (expected, dimensions) = cpu_gray8_region_rows(&bytes, roi, scale);
            let mut ctx = j2k_cuda::J2kContext::default();
            let mut pool = j2k_cuda::J2kScratchPool::new();
            let surfaces = [
                J2kDecoder::new(&bytes)
                    .expect("decoder")
                    .decode_region_scaled_to_device(
                        PixelFormat::Gray8,
                        roi,
                        scale,
                        BackendRequest::Cpu,
                    ),
                Codec::decode_tile_region_scaled_to_device(
                    &mut ctx,
                    &mut pool,
                    &bytes,
                    PixelFormat::Gray8,
                    roi,
                    scale,
                    BackendRequest::Cpu,
                ),
            ];
            for (route, surface) in ["decoder", "tile"].into_iter().zip(surfaces) {
                let label = format!("{sampling:?} {scale:?} region {route}");
                let surface = surface.unwrap_or_else(|error| panic!("{label}: {error}"));
                assert_eq!(surface.dimensions(), dimensions, "{label}");
                assert_eq!(
                    surface.as_host_bytes(),
                    Some(expected.as_slice()),
                    "{label}"
                );
            }
            assert_explicit_cuda_region_matches(&bytes, roi, scale, &expected, dimensions);
        }
    }
}

/// An explicit CUDA decode of `roi` of `bytes` at `scale` returns the CPU's
/// `expected` rows of `dimensions`, on a CUDA surface.
fn assert_explicit_cuda_region_matches(
    bytes: &[u8],
    roi: Rect,
    scale: Downscale,
    expected: &[u8],
    dimensions: (u32, u32),
) {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }
    let label = format!("explicit CUDA region {roi:?} {scale:?}");
    let surface = J2kDecoder::new(bytes)
        .expect("decoder")
        .decode_region_scaled_to_device(PixelFormat::Gray8, roi, scale, BackendRequest::Cuda);
    let surface = surface.unwrap_or_else(|error| panic!("{label}: {error}"));
    assert!(surface.as_host_bytes().is_none(), "{label}: a CPU surface");
    assert_eq!(surface.dimensions(), dimensions, "{label}");
    let mut cuda = vec![0_u8; expected.len()];
    surface
        .download_into(&mut cuda, dimensions.0 as usize)
        .expect("download CUDA surface");
    assert_eq!(cuda, expected, "{label}");
}

/// An explicit CUDA decode of `bytes` at `scale` returns the CPU's
/// `expected` rows of `dimensions`, on a CUDA surface.
fn assert_explicit_cuda_matches(
    bytes: &[u8],
    scale: Downscale,
    expected: &[u8],
    dimensions: (u32, u32),
) {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }
    let label = format!("explicit CUDA {scale:?}");
    let mut decoder = J2kDecoder::new(bytes).expect("decoder");
    let surface = if scale == Downscale::None {
        decoder.decode_to_device(PixelFormat::Gray8, BackendRequest::Cuda)
    } else {
        decoder.decode_scaled_to_device(PixelFormat::Gray8, scale, BackendRequest::Cuda)
    };
    let surface = surface.unwrap_or_else(|error| panic!("{label}: {error}"));
    assert!(surface.as_host_bytes().is_none(), "{label}: a CPU surface");
    assert_eq!(surface.dimensions(), dimensions, "{label}");
    let mut cuda = vec![0_u8; expected.len()];
    surface
        .download_into(&mut cuda, dimensions.0 as usize)
        .expect("download CUDA surface");
    assert_eq!(cuda, expected, "{label}");
}

/// A lossless `size` image of three 8-bit components that all share
/// `sampling`, with or without the reversible colour transform.
fn shared_subsampling_rgb(sampling: (u8, u8), size: (u32, u32), ht: bool, mct: bool) -> Vec<u8> {
    let grid = (
        size.0.div_ceil(u32::from(sampling.0)),
        size.1.div_ceil(u32::from(sampling.1)),
    );
    let samples = (0..3_u32)
        .map(|component| {
            (0..grid.0 * grid.1)
                .map(|index| {
                    u8::try_from((index * 37 + component * 91 + index / grid.0 * 11) % 256)
                        .expect("sample fits u8")
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let planes = samples
        .iter()
        .map(|data| j2k_native::EncodeTypedComponentPlane {
            data,
            x_rsiz: sampling.0,
            y_rsiz: sampling.1,
            bit_depth: 8,
            signed: false,
        })
        .collect::<Vec<_>>();
    j2k_native::encode_typed_component_planes_53(
        &planes,
        size.0,
        size.1,
        &EncodeOptions {
            num_decomposition_levels: 2,
            use_mct: mct,
            use_ht_block_coding: ht,
            ..EncodeOptions::default()
        },
    )
    .expect("encode shared-subsampling RGB")
}

/// The CPU decode of `roi` of `bytes` at `scale` as tightly packed RGB8
/// rows, and their dimensions.
fn cpu_rgb8_region_rows(bytes: &[u8], roi: Rect, scale: Downscale) -> (Vec<u8>, (u32, u32)) {
    let mut cpu = j2k::J2kDecoder::new(bytes).expect("CPU decoder");
    let levels = u8::try_from(scale.denominator().trailing_zeros()).expect("levels");
    let covered = cpu
        .reference_grid()
        .reduced_region(roi, levels)
        .expect("valid region");
    let stride = covered.w as usize * 3;
    let mut out = vec![0_u8; stride * covered.h as usize];
    let written = cpu
        .decode_region_scaled_into(
            &mut j2k::J2kScratchPool::new(),
            &mut out,
            stride,
            PixelFormat::Rgb8,
            roi,
            scale,
        )
        .expect("CPU region decode")
        .decoded;
    assert_eq!(written, covered, "CPU region {roi:?} at {scale:?}");
    (out, (written.w, written.h))
}

/// Explicit CUDA decodes of RGB images whose components all share one
/// sampling return the CPU's samples of the component grid, for the whole
/// image, a region and their half-size decodes, with and without the
/// reversible colour transform, classic and HTJ2K. A region between two
/// component samples is the CPU's unsupported error.
#[test]
fn explicit_cuda_decodes_rgb_with_shared_subsampling_on_the_component_grid() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }
    let size = (45_u32, 38_u32);
    let roi = Rect {
        x: 3,
        y: 2,
        w: 30,
        h: 25,
    };
    for sampling in [(2_u8, 1_u8), (1, 2), (2, 2)] {
        for (ht, mct) in [(false, false), (false, true), (true, false), (true, true)] {
            let bytes = shared_subsampling_rgb(sampling, size, ht, mct);
            for scale in [Downscale::None, Downscale::Half] {
                for region in [Rect::full(size), roi] {
                    let label = format!("{sampling:?} ht={ht} mct={mct} {scale:?} {region:?}");
                    let (expected, dimensions) = cpu_rgb8_region_rows(&bytes, region, scale);
                    let surface = J2kDecoder::new(&bytes)
                        .expect("decoder")
                        .decode_region_scaled_to_device(
                            PixelFormat::Rgb8,
                            region,
                            scale,
                            BackendRequest::Cuda,
                        )
                        .unwrap_or_else(|error| panic!("{label}: {error}"));
                    assert!(surface.as_host_bytes().is_none(), "{label}: a CPU surface");
                    assert_eq!(surface.dimensions(), dimensions, "{label}");
                    let mut cuda = vec![0_u8; expected.len()];
                    surface
                        .download_into(&mut cuda, dimensions.0 as usize * 3)
                        .expect("download CUDA surface");
                    assert!(cuda == expected, "{label}: differs from the CPU decode");
                }
            }
            if sampling.0 > 1 {
                let between = Rect {
                    x: 1,
                    y: 0,
                    w: 1,
                    h: 1,
                };
                let error = J2kDecoder::new(&bytes)
                    .expect("decoder")
                    .decode_region_to_device(PixelFormat::Rgb8, between, BackendRequest::Cuda)
                    .expect_err("a region without samples");
                assert!(error.is_unsupported(), "{sampling:?}: {error}");
            }
        }
    }
}

/// A lossless `size` image of three unsigned components of `bit_depth` bits
/// with the given samplings, `levels` decomposition levels and no colour
/// transform.
fn sampled_rgb(
    samplings: [(u8, u8); 3],
    size: (u32, u32),
    bit_depth: u8,
    levels: u8,
    ht: bool,
) -> Vec<u8> {
    let samples = samplings
        .iter()
        .zip(0_u32..)
        .map(|(&(sx, sy), component)| {
            let grid = (
                size.0.div_ceil(u32::from(sx)),
                size.1.div_ceil(u32::from(sy)),
            );
            (0..grid.0 * grid.1)
                .flat_map(|index| {
                    let value = (index * 37 + component * 911 + index / grid.0 * 113)
                        % (1_u32 << bit_depth);
                    let bytes = u16::try_from(value).expect("sample fits u16").to_le_bytes();
                    bytes.into_iter().take(usize::from(bit_depth.div_ceil(8)))
                })
                .collect::<Vec<u8>>()
        })
        .collect::<Vec<_>>();
    let planes = samples
        .iter()
        .zip(&samplings)
        .map(
            |(data, &(x_rsiz, y_rsiz))| j2k_native::EncodeTypedComponentPlane {
                data,
                x_rsiz,
                y_rsiz,
                bit_depth,
                signed: false,
            },
        )
        .collect::<Vec<_>>();
    j2k_native::encode_typed_component_planes_53(
        &planes,
        size.0,
        size.1,
        &EncodeOptions {
            num_decomposition_levels: levels,
            use_mct: false,
            use_ht_block_coding: ht,
            ..EncodeOptions::default()
        },
    )
    .expect("encode RGB with sampled components")
}

/// The samplings of three components that differ: 4:2:2, 4:4:0, 4:2:0, a
/// factor of three, a subsampled first component, three different samplings,
/// one subsampled component between two others, and no component on the
/// image grid.
const MIXED_SAMPLINGS: [[(u8, u8); 3]; 8] = [
    [(1, 1), (2, 1), (2, 1)],
    [(1, 1), (1, 2), (1, 2)],
    [(1, 1), (2, 2), (2, 2)],
    [(1, 1), (3, 2), (3, 2)],
    [(2, 2), (1, 1), (1, 1)],
    [(1, 1), (2, 1), (1, 2)],
    [(1, 1), (4, 4), (1, 1)],
    [(2, 1), (1, 2), (2, 2)],
];

/// An explicit CUDA decode of the whole of `bytes` returns the CPU's samples
/// on a CUDA surface.
fn assert_explicit_cuda_full_decode_matches_cpu(
    bytes: &[u8],
    format: PixelFormat,
    size: (u32, u32),
    label: &str,
) {
    // The CPU's own decode to `format`: its alpha for samples deeper than
    // eight bits is the precision's maximum, not `u16::MAX`.
    let stride = size.0 as usize * format.bytes_per_pixel();
    let mut expected = vec![0_u8; stride * size.1 as usize];
    J2kDecoder::new(bytes)
        .expect("host decoder")
        .decode_into(&mut expected, stride, format)
        .unwrap_or_else(|error| panic!("{label}: CPU decode: {error}"));
    let surface = decode_strict_cuda_case(bytes, format, StrictDecodeCase::Full)
        .unwrap_or_else(|error| panic!("{label}: {error}"));
    assert!(surface.as_host_bytes().is_none(), "{label}: a CPU surface");
    assert_eq!(surface.dimensions(), size, "{label}");
    let mut cuda = vec![0_u8; expected.len()];
    surface
        .download_into(&mut cuda, stride)
        .expect("download CUDA surface");
    assert!(cuda == expected, "{label}: differs from the CPU decode");
}

/// Explicit CUDA decodes of whole RGB images whose components differ in
/// sampling return the CPU's samples: each subsampled component is
/// replicated onto the image grid on the device. Sizes that are not
/// multiples of the sampling clip the last column and row of footprints.
#[test]
fn explicit_cuda_decodes_rgb_whose_components_differ_in_sampling() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }
    for samplings in MIXED_SAMPLINGS {
        for size in [(45_u32, 38_u32), (64, 48)] {
            for ht in [false, true] {
                for (bit_depth, formats) in [
                    (
                        8_u8,
                        &[
                            PixelFormat::Rgb8,
                            PixelFormat::Rgba8,
                            PixelFormat::Rgb16,
                            PixelFormat::Rgba16,
                        ][..],
                    ),
                    (12, &[PixelFormat::Rgb16, PixelFormat::Rgba16][..]),
                ] {
                    let bytes = sampled_rgb(samplings, size, bit_depth, 2, ht);
                    for &format in formats {
                        assert_explicit_cuda_full_decode_matches_cpu(
                            &bytes,
                            format,
                            size,
                            &format!("{samplings:?} {size:?} ht={ht} {bit_depth}-bit {format:?}"),
                        );
                    }
                }
            }
        }
    }
    // Without a wavelet stage the store reads the replicated code-block
    // output; a larger image takes more than one launch block.
    for (size, levels) in [((45_u32, 38_u32), 0_u8), ((1031, 517), 3)] {
        for ht in [false, true] {
            let bytes = sampled_rgb(MIXED_SAMPLINGS[2], size, 8, levels, ht);
            assert_explicit_cuda_full_decode_matches_cpu(
                &bytes,
                PixelFormat::Rgb8,
                size,
                &format!("4:2:0 {size:?} levels={levels} ht={ht}"),
            );
        }
    }
}

/// Explicit CUDA replicates subsampled components only for whole-image
/// decodes of unsigned components. A region, a reduced decode, a tile batch,
/// or signed components of an image whose components differ in sampling is
/// an unsupported error, not a CPU decode.
#[test]
fn explicit_cuda_declines_other_decodes_of_components_that_differ_in_sampling() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }
    let size = (64_u32, 48_u32);
    let roi = Rect {
        x: 4,
        y: 2,
        w: 32,
        h: 24,
    };
    for ht in [false, true] {
        let bytes = sampled_rgb(MIXED_SAMPLINGS[2], size, 8, 2, ht);
        for case in [
            StrictDecodeCase::Region(roi),
            StrictDecodeCase::Scaled(Downscale::Half),
            StrictDecodeCase::RegionScaled(roi, Downscale::Half),
        ] {
            let error = decode_strict_cuda_case(&bytes, PixelFormat::Rgb8, case)
                .expect_err("explicit CUDA declines this decode");
            assert!(error.is_unsupported(), "ht={ht} {case:?}: {error}");
        }
        let error = Codec::decode_tiles_to_device(
            &mut j2k_cuda::J2kContext::default(),
            &mut j2k_cuda::J2kScratchPool::new(),
            &[bytes.as_slice(), bytes.as_slice()],
            PixelFormat::Rgb8,
            BackendRequest::Cuda,
        )
        .expect_err("explicit CUDA declines a tile batch of these images");
        assert!(error.is_unsupported(), "ht={ht} tile batch: {error}");
    }

    let luma = vec![0_u8; (size.0 * size.1) as usize];
    let chroma = vec![0_u8; (size.0 / 2 * size.1 / 2) as usize];
    let planes = [(&luma, 1_u8), (&chroma, 2), (&chroma, 2)].map(|(data, sampling)| {
        j2k_native::EncodeTypedComponentPlane {
            data,
            x_rsiz: sampling,
            y_rsiz: sampling,
            bit_depth: 8,
            signed: true,
        }
    });
    let signed = j2k_native::encode_typed_component_planes_53(
        &planes,
        size.0,
        size.1,
        &EncodeOptions {
            num_decomposition_levels: 2,
            use_mct: false,
            ..EncodeOptions::default()
        },
    )
    .expect("encode signed mixed-sampling RGB");
    let error = decode_strict_cuda_case(&signed, PixelFormat::Rgb16, StrictDecodeCase::Full)
        .expect_err("explicit CUDA declines signed components that differ in sampling");
    assert!(error.is_unsupported(), "signed: {error}");
}

/// `Auto` keeps images whose components differ in sampling on the CPU,
/// whatever their size: no routing measurement covers them. An explicit
/// CUDA request for the same image decodes on the device.
#[test]
fn auto_keeps_mixed_sampling_images_on_the_cpu() {
    // Large enough for a measured RGB8 lossless routing cell.
    let size = (704_u32, 512_u32);
    let luma = (0..size.0 * size.1)
        .map(|index| u8::try_from(index * 7 % 251).expect("sample"))
        .collect::<Vec<_>>();
    let chroma = (0..size.0 / 2 * size.1 / 2)
        .map(|index| u8::try_from(index * 13 % 241).expect("sample"))
        .collect::<Vec<_>>();
    let planes = [(&luma, 1_u8), (&chroma, 2), (&chroma, 2)].map(|(data, sampling)| {
        j2k_native::EncodeTypedComponentPlane {
            data,
            x_rsiz: sampling,
            y_rsiz: sampling,
            bit_depth: 8,
            signed: false,
        }
    });
    let mixed = j2k_native::encode_typed_component_planes_53(
        &planes,
        size.0,
        size.1,
        &EncodeOptions {
            num_decomposition_levels: 3,
            use_mct: false,
            ..EncodeOptions::default()
        },
    )
    .expect("encode mixed-sampling RGB");
    let full = j2k::J2kDecoder::new(&mixed)
        .expect("CPU decoder")
        .info()
        .dimensions;
    let (expected, dimensions) = cpu_rgb8_region_rows(&mixed, Rect::full(full), Downscale::None);
    let surface = J2kDecoder::new(&mixed)
        .expect("decoder")
        .decode_to_device(PixelFormat::Rgb8, BackendRequest::Auto)
        .expect("Auto CPU decode");
    assert_eq!(surface.dimensions(), dimensions);
    assert_eq!(
        surface.as_host_bytes(),
        Some(expected.as_slice()),
        "Auto decodes on the CPU"
    );
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }
    assert_explicit_cuda_full_decode_matches_cpu(&mixed, PixelFormat::Rgb8, size, "mixed");
}
