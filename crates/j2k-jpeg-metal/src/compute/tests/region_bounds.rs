// SPDX-License-Identifier: MIT OR Apache-2.0

//! A region that is empty or leaves its image never reaches a kernel.
//!
//! The decode kernels write only the samples of a window that lie inside the
//! image and the pack kernels skip pixels outside the decoded window, so an
//! unchecked window returns whatever its planes or output held before.

use super::*;

/// A region far larger than the 64x64 images these tests plan against.
const OUTSIDE: j2k_jpeg::Rect = j2k_jpeg::Rect {
    x: 0,
    y: 0,
    w: 2048,
    h: 1024,
};

const fn rect(x: u32, y: u32, w: u32, h: u32) -> j2k_jpeg::Rect {
    j2k_jpeg::Rect { x, y, w, h }
}

fn core_rect(roi: j2k_jpeg::Rect) -> Rect {
    Rect {
        x: roi.x,
        y: roi.y,
        w: roi.w,
        h: roi.h,
    }
}

fn solid_jpeg(dimensions: (u16, u16), sampling: jpeg_encoder::SamplingFactor) -> Arc<[u8]> {
    let rgb = [200_u8, 30, 90].repeat(usize::from(dimensions.0) * usize::from(dimensions.1));
    let mut jpeg = Vec::new();
    let mut encoder = jpeg_encoder::Encoder::new(&mut jpeg, 95);
    encoder.set_sampling_factor(sampling);
    encoder
        .encode(
            &rgb,
            dimensions.0,
            dimensions.1,
            jpeg_encoder::ColorType::Rgb,
        )
        .expect("encode solid JPEG");
    Arc::from(jpeg)
}

#[test]
fn fast444_region_params_reject_windows_that_leave_the_image() {
    let packet = minimal_fast444_packet((64, 64));

    for roi in [
        OUTSIDE,
        rect(0, 0, 65, 64),
        rect(32, 32, 64, 64),
        rect(64, 0, 1, 1),
        rect(u32::MAX, 0, 1, 1),
        rect(0, 0, 0, 8),
        rect(0, 0, 8, 0),
    ] {
        assert!(
            matches!(
                fast444_region_params(&packet, roi),
                Err(Error::Decode(j2k_jpeg::JpegError::RectOutOfBounds {
                    rect,
                    width: 64,
                    height: 64,
                })) if rect == roi
            ),
            "{roi:?} must be rejected"
        );
    }
    let params = fast444_region_params(&packet, rect(8, 16, 56, 48)).expect("in-image window");
    assert_eq!(
        (
            params.origin_x,
            params.origin_y,
            params.width,
            params.height
        ),
        (8, 16, 56, 48)
    );
}

#[test]
fn fast444_scaled_region_params_reject_windows_that_leave_the_scaled_image() {
    // Half scale of 64x64 is 32x32.
    let packet = minimal_fast444_packet((64, 64));
    let scale = j2k_core::Downscale::Half;

    for roi in [
        rect(0, 0, 1024, 512),
        rect(0, 0, 33, 32),
        rect(16, 16, 32, 32),
        rect(32, 0, 1, 1),
        rect(u32::MAX, 0, 1, 1),
        rect(0, 0, 0, 8),
    ] {
        assert!(
            fast444_scaled_region_params(&packet, scale, roi).is_none(),
            "{roi:?} must be rejected"
        );
    }
    let params =
        fast444_scaled_region_params(&packet, scale, rect(4, 8, 28, 24)).expect("in-image window");
    assert_eq!(
        (
            params.origin_x,
            params.origin_y,
            params.scaled_width,
            params.scaled_height
        ),
        (4, 8, 28, 24)
    );
}

#[test]
fn windowed_pack_params_reject_a_rectangle_outside_the_decoded_window() {
    let chroma = <JpegFast420PacketV1 as FastSubsampledPacket>::scaled_chroma(64, (32, 32), 1);
    let pack = |roi| {
        fast_subsampled_windowed_pack_params_for_dims::<JpegFast420PacketV1>(
            (32, 32),
            chroma,
            PixelFormat::Rgb8,
            roi,
        )
    };

    for roi in [
        rect(0, 0, 1024, 512),
        rect(0, 0, 33, 32),
        rect(1, 0, 32, 32),
        rect(u32::MAX, 0, 1, 1),
        rect(0, 0, 0, 8),
    ] {
        let Err(error) = pack(roi) else {
            panic!("{roi:?} must be rejected");
        };
        assert!(
            matches!(&error, Error::MetalKernel { message }
                if message.contains("leaves its 32x32 decoded window")),
            "{roi:?}: unexpected error: {error}"
        );
    }
    let params = pack(rect(2, 4, 30, 28)).expect("in-window rectangle");
    assert_eq!(
        (params.src_x, params.src_y, params.width, params.height),
        (2, 4, 30, 28)
    );
}

#[test]
fn region_scaled_batch_plan_declines_a_region_outside_the_image() {
    fn plan<P: FastSubsampledPacket>(packet: &P, roi: j2k_jpeg::Rect) -> Option<(u32, u32)> {
        fast_subsampled_region_scaled_batch_plan(
            packet,
            core_rect(roi),
            j2k_core::Downscale::Half,
            1,
            1,
            PlaneMode::YCbCr,
        )
        .map(|plan| plan.out_dims)
    }
    let fast420 = minimal_fast420_packet((64, 64));
    let fast422 = minimal_fast422_packet((64, 64));

    for roi in [OUTSIDE, rect(0, 0, 66, 64), rect(32, 32, 64, 64)] {
        assert_eq!(plan(&fast420, roi), None, "4:2:0 {roi:?}");
        assert_eq!(plan(&fast422, roi), None, "4:2:2 {roi:?}");
    }
    for roi in [rect(0, 0, 64, 64), rect(16, 32, 48, 32)] {
        let expected = Some((roi.w / 2, roi.h / 2));
        assert_eq!(plan(&fast420, roi), expected, "4:2:0 {roi:?}");
        assert_eq!(plan(&fast422, roi), expected, "4:2:2 {roi:?}");
    }
}

#[test]
fn fast_packet_batch_planning_declines_a_region_outside_its_image() {
    let jpeg = solid_jpeg((64, 64), jpeg_encoder::SamplingFactor::F_2_2);
    let request = |roi| {
        batch::QueuedRequest::new(
            Arc::clone(&jpeg),
            PixelFormat::Rgb8,
            BackendRequest::Metal,
            batch::BatchOp::RegionScaled {
                roi: core_rect(roi),
                scale: j2k_core::Downscale::Half,
            },
            None,
            None,
            Some(Arc::new(
                j2k_jpeg::adapter::build_fast420_packet(&jpeg).expect("fast420 packet"),
            )),
        )
    };
    let inside = rect(0, 0, 64, 64);

    let valid = [request(inside), request(inside)];
    assert!(batched_fast_packets(&valid)
        .expect("packet lookup")
        .is_some());

    // One request outside its image sends the whole batch to the per-request
    // route, which reports that request's typed error.
    let mixed = [request(inside), request(OUTSIDE)];
    assert!(batched_fast_packets(&mixed)
        .expect("packet lookup")
        .is_none());
    let empty = [request(rect(0, 0, 0, 16))];
    assert!(batched_fast_packets(&empty)
        .expect("packet lookup")
        .is_none());
}

#[test]
fn single_decode_kernels_refuse_regions_outside_the_image() {
    if !should_run_metal_runtime() {
        return;
    }
    let runtime = MetalRuntime::new().expect("runtime");
    let fmt = PixelFormat::Rgb8;
    let scale = j2k_core::Downscale::Half;
    // Scaled coordinates of `OUTSIDE` at half scale.
    let scaled_outside = rect(0, 0, 1024, 512);

    let jpeg444 = solid_jpeg((64, 64), jpeg_encoder::SamplingFactor::F_1_1);
    let decoder444 = CpuDecoder::new(&jpeg444).expect("4:4:4 decoder");
    let packet444 = j2k_jpeg::adapter::build_fast444_packet(&jpeg444).expect("fast444 packet");
    assert!(matches!(
        try_decode_fast444_region_to_surface(&runtime, &decoder444, Some(&packet444), fmt, OUTSIDE),
        Err(Error::Decode(j2k_jpeg::JpegError::RectOutOfBounds {
            width: 64,
            height: 64,
            ..
        }))
    ));
    assert!(try_decode_fast444_scaled_region_to_surface(
        &runtime,
        &decoder444,
        Some(&packet444),
        fmt,
        scaled_outside,
        scale,
    )
    .expect("an out-of-image window is declined, not decoded")
    .is_none());

    let jpeg420 = solid_jpeg((64, 64), jpeg_encoder::SamplingFactor::F_2_2);
    let decoder420 = CpuDecoder::new(&jpeg420).expect("4:2:0 decoder");
    let packet420 = j2k_jpeg::adapter::build_fast420_packet(&jpeg420).expect("fast420 packet");
    let leaves_window = |result: Result<Option<Surface>, Error>| {
        matches!(&result, Err(Error::MetalKernel { message })
            if message.contains("decoded window"))
    };
    assert!(leaves_window(try_decode_fast420_region_to_surface(
        &runtime,
        &decoder420,
        Some(&packet420),
        fmt,
        OUTSIDE,
    )));
    assert!(leaves_window(try_decode_fast420_scaled_region_to_surface(
        &runtime,
        &decoder420,
        Some(&packet420),
        fmt,
        scaled_outside,
        scale,
    )));

    let jpeg422 = solid_jpeg((64, 64), jpeg_encoder::SamplingFactor::F_2_1);
    let packet422 = j2k_jpeg::adapter::build_fast422_packet(&jpeg422).expect("fast422 packet");
    assert!(leaves_window(try_decode_fast422_region_to_surface(
        &runtime,
        Some(&packet422),
        fmt,
        OUTSIDE,
    )));
    assert!(leaves_window(try_decode_fast422_scaled_region_to_surface(
        &runtime,
        Some(&packet422),
        fmt,
        scaled_outside,
        scale,
    )));
    assert!(
        !runtime.batch_scratch_in_use_for_test(),
        "a rejected region must release its scratch"
    );
}

#[test]
fn hybrid_decode_rejects_a_region_before_sizing_its_output() {
    if !should_run_metal_runtime() {
        return;
    }
    let runtime = MetalRuntime::new().expect("runtime");
    let decoder = CpuDecoder::new(BASELINE_420).expect("decoder");

    // A 3 GiB output would be requested for this rectangle if it were sized
    // before the region was checked.
    for roi in [
        Rect {
            x: 0,
            y: 0,
            w: 32_768,
            h: 32_768,
        },
        Rect {
            x: 8,
            y: 8,
            w: 16,
            h: 16,
        },
        Rect {
            x: 0,
            y: 0,
            w: 0,
            h: 16,
        },
    ] {
        let result = hybrid::decode_hybrid_to_surface(
            &runtime,
            &decoder,
            PixelFormat::Rgb8,
            roi,
            j2k_core::Downscale::None,
        );
        assert!(
            matches!(
                result,
                Err(Error::Decode(j2k_jpeg::JpegError::RectOutOfBounds {
                    width: 16,
                    height: 16,
                    ..
                }))
            ),
            "{roi:?} must be rejected"
        );
    }
    assert_eq!(runtime.pooled_surface_outputs_for_test(), 0);
}
