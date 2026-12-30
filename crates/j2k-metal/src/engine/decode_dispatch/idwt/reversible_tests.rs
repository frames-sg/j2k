// SPDX-License-Identifier: MIT OR Apache-2.0

//! A lone sample at an odd coordinate is high-pass. Reversible 5/3 synthesis
//! halves it with floor division.

use super::super::checked_buffer_slice;
use super::*;
use crate::engine::runtime::MetalRuntime;
use j2k_test_support::{
    dwt53_bands, dwt53_interleave, dwt53_samples_f32, inverse_dwt53, Dwt53Window,
    DWT53_LONE_SAMPLE_WINDOWS,
};

/// 200 samples spans more than one 128-sample tile of the fused kernels.
const LONG: [Dwt53Window; 2] = [
    Dwt53Window::new(1, 200, 1, 1),
    Dwt53Window::new(200, 1, 1, 1),
];

const BATCH: usize = 3;

fn single_params(window: Dwt53Window) -> J2kIdwtSingleDecompositionParams {
    let [ll, hl, lh, hh] = window.band_dims();
    J2kIdwtSingleDecompositionParams {
        x0: window.x0,
        y0: window.y0,
        output_x: 0,
        output_y: 0,
        width: window.width,
        height: window.height,
        ll_x: 0,
        ll_y: 0,
        ll_width: ll.0,
        ll_height: ll.1,
        hl_x: 0,
        hl_y: 0,
        hl_width: hl.0,
        hl_height: hl.1,
        lh_x: 0,
        lh_y: 0,
        lh_width: lh.0,
        lh_height: lh.1,
        hh_x: 0,
        hh_y: 0,
        hh_width: hh.0,
        hh_height: hh.1,
    }
}

fn repeated_params(window: Dwt53Window, batch: usize) -> J2kRepeatedIdwtSingleDecompositionParams {
    let single = single_params(window);
    let strides = window
        .band_lens()
        .map(|len| u32::try_from(len).expect("band stride"));
    J2kRepeatedIdwtSingleDecompositionParams {
        geometry: single,
        ll_instance_stride: strides[0],
        hl_instance_stride: strides[1],
        lh_instance_stride: strides[2],
        hh_instance_stride: strides[3],
        packed_coefficients: 0,
        batch_count: u32::try_from(batch).expect("batch count"),
    }
}

fn buffer_of(runtime: &MetalRuntime, values: &[f32]) -> Buffer {
    let values = if values.is_empty() {
        &[0.0][..]
    } else {
        values
    };
    copied_slice_buffer(&runtime.device, values).expect("Metal buffer")
}

#[derive(Clone, Copy, Debug)]
enum Route {
    Production,
    Packed,
    InterleaveHorizontalFused,
    VerticalFused,
}

impl Route {
    const fn axes(self) -> (bool, bool) {
        match self {
            Self::Production | Self::Packed => (true, true),
            Self::InterleaveHorizontalFused => (true, false),
            Self::VerticalFused => (false, true),
        }
    }
}

/// Bypasses the height gate that keeps decode from routing one-row windows
/// here.
fn encode_vertical_fused(
    encoder: &ComputeCommandEncoderRef,
    kernels: &crate::engine::runtime::DecodeKernels,
    decoded: &Buffer,
    window: Dwt53Window,
    batch: usize,
) {
    if batch == 1 {
        encoder.setComputePipelineState(&kernels.idwt_reversible53_vertical_fused);
        encoder.set_bytes::<J2kIdwtSingleDecompositionParams>(1, &single_params(window));
    } else {
        encoder.setComputePipelineState(&kernels.idwt_reversible53_vertical_fused_batched);
        encoder.set_bytes::<J2kRepeatedIdwtSingleDecompositionParams>(
            1,
            &repeated_params(window, batch),
        );
    }
    encoder.set_buffer(0, Some(decoded), 0);
    encoder.dispatchThreadgroups_threadsPerThreadgroup(
        j2k_metal_support::mtl_size(
            u64::from(window.width.div_ceil(IDWT53_COLS_PER_GROUP)),
            1,
            batch as u64,
        ),
        j2k_metal_support::mtl_size(
            u64::from(IDWT53_COLS_PER_GROUP),
            u64::from(IDWT53_COL_ROW_THREADS),
            1,
        ),
    );
}

fn run(
    runtime: &MetalRuntime,
    window: Dwt53Window,
    items: &[[Vec<i32>; 4]],
    route: Route,
) -> Vec<f32> {
    let kernels = runtime.decode().expect("decode kernels");
    let band_buffers: [Buffer; 4] = std::array::from_fn(|band| {
        if matches!(route, Route::Packed) {
            let stride = items[0][band].len() * 2;
            let mut values = vec![0i16; stride * items.len()];
            for (slot, bands) in values.chunks_exact_mut(stride).zip(items) {
                for (target, &value) in slot.iter_mut().zip(&bands[band]) {
                    *target = i16::try_from(value).expect("bounded 5/3 input");
                }
            }
            return copied_slice_buffer(&runtime.device, &values).expect("packed coefficients");
        }
        let samples = items.iter().flat_map(|bands| bands[band].clone());
        buffer_of(runtime, &dwt53_samples_f32(&samples.collect::<Vec<_>>()))
    });
    let plane_len = (window.width * window.height) as usize;
    let initial = match route {
        Route::VerticalFused => items
            .iter()
            .flat_map(|bands| dwt53_samples_f32(&dwt53_interleave(window, bands)))
            .collect(),
        _ => vec![f32::NAN; plane_len * items.len()],
    };
    let decoded = buffer_of(runtime, &initial);
    let sub_bands = IdwtSubBandBuffers {
        ll: &band_buffers[0],
        ll_offset: 0,
        hl: &band_buffers[1],
        hl_offset: 0,
        lh: &band_buffers[2],
        lh_offset: 0,
        hh: &band_buffers[3],
        hh_offset: 0,
    };
    let single = SingleIdwtDispatch {
        kernels,
        sub_bands,
        params: single_params(window),
        decoded: &decoded,
        decoded_offset: 0,
    };
    let repeated = RepeatedIdwtDispatch {
        kernels,
        sub_bands,
        params: J2kRepeatedIdwtSingleDecompositionParams {
            packed_coefficients: u32::from(matches!(route, Route::Packed)),
            ..repeated_params(window, items.len())
        },
        decoded: &decoded,
    };

    let command = new_command_buffer(&runtime.queue).expect("command buffer");
    let encoder = new_compute_command_encoder(&command).expect("compute encoder");
    match (route, items.len()) {
        (Route::Production, 1) => {
            dispatch_reversible53_single_decomposition_buffers_in_encoder_with_offsets(
                &encoder, single,
            );
        }
        (Route::Production | Route::Packed, _) => {
            dispatch_reversible53_repeated_buffers_in_encoder_with_offsets(&encoder, repeated);
        }
        (Route::InterleaveHorizontalFused, 1) => {
            dispatch_reversible53_interleave_horizontal_fused_single(&encoder, single);
        }
        (Route::InterleaveHorizontalFused, _) => {
            dispatch_reversible53_interleave_horizontal_fused_repeated(&encoder, repeated);
        }
        (Route::VerticalFused, batch) => {
            encode_vertical_fused(&encoder, kernels, &decoded, window, batch);
        }
    }
    encoder.endEncoding();
    commit_and_wait_metal(&command).expect("completed IDWT");
    if matches!(route, Route::Packed) {
        return checked_buffer_slice::<i16>(&decoded, 2 * plane_len * items.len(), "packed IDWT")
            .expect("read packed planes")
            .chunks_exact(2 * plane_len)
            .flat_map(|plane| plane[..plane_len].iter().copied().map(f32::from))
            .collect();
    }
    checked_buffer_slice::<f32>(&decoded, plane_len * items.len(), "IDWT output")
        .expect("IDWT readback")
}

fn mismatches(runtime: &MetalRuntime, window: Dwt53Window, route: Route) -> Vec<String> {
    let (horizontal, vertical) = route.axes();
    let mut found = Vec::new();
    for batch in [1, BATCH] {
        let items = (0..batch)
            .map(|instance| dwt53_bands(window, instance))
            .collect::<Vec<_>>();
        let expected = items
            .iter()
            .flat_map(|bands| {
                let mut plane = dwt53_interleave(window, bands);
                inverse_dwt53(window, &mut plane, horizontal, vertical);
                dwt53_samples_f32(&plane)
            })
            .collect::<Vec<_>>();
        let actual = run(runtime, window, &items, route);
        if actual != expected {
            found.push(format!(
                "{route:?} {window:?} batch {batch}: {actual:?}, expected {expected:?}"
            ));
        }
    }
    found
}

#[test]
fn two_packed_levels_match_integer_lifting_at_twelve_bit_extremes() {
    if !j2k_test_support::metal_runtime_gate(module_path!()) {
        return;
    }
    with_runtime(|runtime| {
        let mut lows = [vec![4095_i32; 64 * 64], vec![-4095; 64 * 64]];
        for side in [128, 256] {
            let window = Dwt53Window::new(side, side, 0, 0);
            let items = lows.map(|low| {
                let n = low.len();
                let sign = low[0].signum();
                [
                    low,
                    vec![-4095 * sign; n],
                    vec![-4095 * sign; n],
                    vec![4095 * sign; n],
                ]
            });
            let actual = run(runtime, window, &items, Route::Packed);
            lows = items.map(|bands| {
                let mut plane = dwt53_interleave(window, &bands);
                inverse_dwt53(window, &mut plane, true, true);
                plane
            });
            let expected = lows.iter().flat_map(|plane| dwt53_samples_f32(plane));
            assert!(actual.into_iter().eq(expected), "{side}x{side}");
        }
        Ok(())
    })
    .expect("Metal runtime");
}

#[test]
fn even_grids_preserve_edges_and_partial_tiles() {
    if !j2k_test_support::metal_runtime_gate(module_path!()) {
        return;
    }
    with_runtime(|runtime| {
        for window in [
            Dwt53Window::new(2, 2, 0, 0),
            Dwt53Window::new(62, 118, 2, 4),
            Dwt53Window::new(120, 60, 0, 0),
            Dwt53Window::new(62, 118, 1, 3),
        ] {
            let found = mismatches(runtime, window, Route::Production);
            assert!(found.is_empty(), "{}", found.join("\n"));
        }
        Ok(())
    })
    .expect("Metal runtime");
}

#[test]
fn reversible53_lone_samples_match_integer_reference() {
    if !j2k_test_support::metal_runtime_gate(module_path!()) {
        return;
    }
    let found = with_runtime(|runtime| {
        let mut found = Vec::new();
        for window in DWT53_LONE_SAMPLE_WINDOWS.into_iter().chain(LONG) {
            found.extend(mismatches(runtime, window, Route::Production));
            // Decode routes the fused kernels only to windows wider or taller
            // than one tile, but each kernel handles a lone sample itself.
            if window.width == 1 {
                found.extend(mismatches(
                    runtime,
                    window,
                    Route::InterleaveHorizontalFused,
                ));
            }
            if window.height == 1 {
                found.extend(mismatches(runtime, window, Route::VerticalFused));
            }
        }
        Ok(found)
    })
    .expect("Metal runtime");
    assert!(found.is_empty(), "{}", found.join("\n"));
}
