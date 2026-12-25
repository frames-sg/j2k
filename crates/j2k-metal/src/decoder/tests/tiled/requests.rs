// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;

/// A region of the 200 x 136 fixture that crosses tile boundaries both
/// ways and ends inside the narrow last column.
const ROI: Rect = Rect {
    x: 40,
    y: 30,
    w: 155,
    h: 70,
};

fn tiled_requests(fmt: PixelFormat, backend: BackendRequest) -> [MetalDecodeRequest; 4] {
    [
        MetalDecodeRequest::region(fmt, ROI, backend),
        MetalDecodeRequest::scaled(fmt, Downscale::Half, backend),
        MetalDecodeRequest::scaled(fmt, Downscale::Quarter, backend),
        MetalDecodeRequest::region_scaled(fmt, ROI, Downscale::Half, backend),
    ]
}

fn cpu_request_pixels(bytes: &[u8], request: MetalDecodeRequest) -> Vec<u8> {
    J2kDecoder::new(bytes)
        .expect("CPU decoder")
        .decode_request_to_device(MetalDecodeRequest {
            backend: BackendRequest::Cpu,
            ..request
        })
        .expect("CPU decode")
        .as_bytes()
        .expect("CPU pixels")
        .into_owned()
}

fn metal_request(bytes: &[u8], request: MetalDecodeRequest) -> (Vec<u8>, usize) {
    let mut decoder = J2kDecoder::new(bytes).expect("Metal decoder");
    reset_metal_command_buffers_for_test();
    let surface = decoder
        .decode_request_to_device(request)
        .expect("explicit Metal tiled decode");
    let command_buffers = metal_command_buffers_for_test();
    assert_eq!(surface.backend_kind(), BackendKind::Metal);
    (
        surface.as_bytes().expect("Metal pixels").into_owned(),
        command_buffers,
    )
}

#[test]
fn tiled_region_and_scaled_decodes_take_the_grouped_route() {
    if !should_run_metal_runtime()
        || !j2k_test_support::run_under_metal_api_validation(
            module_path!(),
            "tiled_region_and_scaled_decodes_take_the_grouped_route",
        )
    {
        return;
    }
    let cases = [
        (1, PixelFormat::Gray8),
        (1, PixelFormat::Gray16),
        (3, PixelFormat::Rgb8),
        (3, PixelFormat::Rgb16),
    ];
    for ht in [false, true] {
        for (components, fmt) in cases {
            let bytes = tiled_fixture(components, ht);
            for request in tiled_requests(fmt, BackendRequest::Metal) {
                let label = format!("ht={ht} {fmt:?} {:?}", request.op);
                let expected = cpu_request_pixels(&bytes, request);
                let (pixels, command_buffers) = metal_request(&bytes, request);
                assert_eq!(pixels, expected, "{label}: Metal matches the CPU");
                assert!(
                    command_buffers <= 2,
                    "{label}: {command_buffers} command buffers"
                );
            }
        }
    }
}

#[test]
fn tiled_region_decode_splits_into_groups_under_the_device_budget() {
    if !should_run_metal_runtime() {
        return;
    }
    for ht in [false, true] {
        let bytes = tiled_fixture(3, ht);
        let request = MetalDecodeRequest::region(PixelFormat::Rgb8, ROI, BackendRequest::Metal);
        let expected = cpu_request_pixels(&bytes, request);
        reset_tile_groups_for_test();
        let (pixels, _) = metal_request(&bytes, request);
        assert_eq!(pixels, expected, "ht={ht}: one group");
        let budget = planned_group_bytes_for_test() / 3;
        let _budget = GroupBudget::set(budget);
        reset_tile_groups_for_test();
        reset_peak_direct_command_buffer_bytes_for_test();
        let (pixels, _) = metal_request(&bytes, request);
        assert_eq!(pixels, expected, "ht={ht}: tile groups match the CPU");
        assert!(tile_groups_for_test() >= 2, "ht={ht}: several groups");
        assert!(
            peak_direct_command_buffer_bytes_for_test() <= budget,
            "ht={ht}: a group held more than its {budget}-byte budget"
        );
    }
}

#[test]
fn tiled_rgba8_decodes_take_the_grouped_route() {
    if !should_run_metal_runtime()
        || !j2k_test_support::run_under_metal_api_validation(
            module_path!(),
            "tiled_rgba8_decodes_take_the_grouped_route",
        )
    {
        return;
    }
    let fmt = PixelFormat::Rgba8;
    for ht in [false, true] {
        let bytes = tiled_fixture(3, ht);
        let requests = [
            MetalDecodeRequest::full(fmt, BackendRequest::Metal),
            MetalDecodeRequest::region_scaled(fmt, ROI, Downscale::Half, BackendRequest::Metal),
        ];
        for request in requests {
            let label = format!("ht={ht} {:?}", request.op);
            let expected = cpu_request_pixels(&bytes, request);
            let (pixels, command_buffers) = metal_request(&bytes, request);
            assert_eq!(pixels, expected, "{label}: Metal matches the CPU");
            assert!(
                command_buffers <= 3,
                "{label}: {command_buffers} command buffers"
            );
        }
    }
}

/// The hooks keep all components in host memory. Use them only for the
/// rejected group because a whole image can exceed the native decoder's 512
/// MiB limit.
#[test]
fn tiled_decodes_take_the_hooks_for_a_rejected_group_alone() {
    if !should_run_metal_runtime() {
        return;
    }
    let backend = BackendRequest::Metal;
    for ht in [false, true] {
        for (components, fmt) in [(1, PixelFormat::Gray8), (3, PixelFormat::Rgb16)] {
            let bytes = tiled_fixture(components, ht);
            let mut requests = vec![MetalDecodeRequest::full(fmt, backend)];
            requests.extend(tiled_requests(fmt, backend));
            if components == 3 {
                requests.push(MetalDecodeRequest::full(PixelFormat::Rgba8, backend));
            }
            for request in requests {
                let label = format!("ht={ht} {:?} {:?}", request.fmt, request.op);
                let expected = cpu_request_pixels(&bytes, request);
                reset_tile_groups_for_test();
                let _ = metal_request(&bytes, request);
                let _budget = GroupBudget::set(planned_group_bytes_for_test() / 3);
                reset_tile_groups_for_test();
                let (pixels, _) = metal_request(&bytes, request);
                assert_eq!(pixels, expected, "{label}: tile groups match the CPU");
                let groups = tile_groups_for_test();
                assert!(groups >= 2, "{label}: {groups} groups");

                let _rejected = RejectedGroup::set(1);
                reset_tile_groups_for_test();
                let (pixels, _) = metal_request(&bytes, request);
                assert_eq!(
                    pixels, expected,
                    "{label}: a rejected group matches the CPU"
                );
                assert_eq!(
                    hook_tile_groups_for_test(),
                    1,
                    "{label}: only the rejected group takes the hooks"
                );
                assert_eq!(
                    tile_groups_for_test(),
                    groups - 1,
                    "{label}: the other groups keep the grouped route"
                );
            }
        }
    }
}
