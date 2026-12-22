// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;

mod expand_sampled;
mod forward_reference;
mod lone_sample;
mod native_store;

use forward_reference::{cpu_forward_dwt53_buffer, cpu_forward_dwt97_buffer};

#[test]
fn j2k_inverse_dwt_mixed_column_tails_match_single_when_runtime_required() {
    if !cuda_runtime_gate() {
        return;
    }
    let context = CudaContext::system_default().expect("CUDA context");
    let pool = context.buffer_pool();
    let engine = crate::J2kCudaEngine::new(&context);
    let shapes = [
        (129_u32, 131_u32, 0_u32, 0_u32),
        (129, 131, 1, 1),
        (7, 257, 1, 0),
        (8, 511, 0, 1),
        (511, 512, 1, 1),
        (1, 1, 1, 1),
        (2, 3, 0, 1),
        (3, 2, 1, 0),
        (513, 17, 1, 0),
        (129, 769, 1, 1),
    ];
    // Exercise both the whole-line and wide tiled horizontal routes.
    for shapes in [
        &shapes[..shapes.len() - 2],
        &shapes[..shapes.len() - 1],
        &shapes[..],
    ] {
        for (irreversible97, normalization) in [
            (Some(0), CudaJ2kIdwtNormalization::Standard),
            (Some(1), CudaJ2kIdwtNormalization::Standard),
            (Some(1), CudaJ2kIdwtNormalization::OpenJpegCodestream),
            (None, CudaJ2kIdwtNormalization::OpenJpegCodestream),
        ] {
            let cases = shapes
                .iter()
                .enumerate()
                .map(|(case_index, &shape)| {
                    let irreversible97 = irreversible97.unwrap_or(u32::from(case_index % 2 != 0));
                    mixed_tail_case(
                        &context,
                        &engine,
                        &pool,
                        shape,
                        irreversible97,
                        normalization,
                    )
                })
                .collect::<Vec<_>>();
            let targets = cases
                .iter()
                .map(|case| CudaJ2kIdwtTarget {
                    ll: &case.bands[0],
                    hl: &case.bands[1],
                    lh: &case.bands[2],
                    hh: &case.bands[3],
                    output: case.output.as_device_buffer().expect("output buffer"),
                    job: case.job,
                })
                .collect::<Vec<_>>();
            engine
                .j2k_inverse_dwt_batch_device_with_pool_normalized(&targets, normalization, &pool)
                .expect("cooperative mixed tail batch");
            for case in &cases {
                let mut actual = j2k_core::try_host_vec_filled(case.expected.len(), 0.0_f32)
                    .expect("tail-case readback storage");
                case.output
                    .copy_to_host(super::super::f32_slice_as_bytes_mut(&mut actual))
                    .expect("read cooperative output");
                assert_eq!(
                    actual, case.expected,
                    "tail parity for {:?}, {normalization:?}",
                    case.job
                );
            }
        }
    }
}

struct MixedTailCase {
    job: CudaJ2kIdwtJob,
    bands: [j2k_cuda_runtime::CudaDeviceBuffer; 4],
    output: j2k_cuda_runtime::CudaPooledDeviceBuffer,
    expected: Vec<f32>,
}

/// Uploads one tail-shape case and reads its single-job IDWT result as the oracle.
fn mixed_tail_case(
    context: &CudaContext,
    engine: &crate::J2kCudaEngine<'_>,
    pool: &j2k_cuda_runtime::CudaBufferPool,
    (width, height, x0, y0): (u32, u32, u32, u32),
    irreversible97: u32,
    normalization: CudaJ2kIdwtNormalization,
) -> MixedTailCase {
    let low_width = (width + 1 - (x0 & 1)) / 2;
    let low_height = (height + 1 - (y0 & 1)) / 2;
    // Absolute band rectangles: low bands start at ceil(origin / 2), high
    // bands at floor(origin / 2).
    let low = (x0.div_ceil(2), y0.div_ceil(2));
    let high = (x0 / 2, y0 / 2);
    let rects = [
        (low.0, low.1, low_width, low_height),
        (high.0, low.1, width - low_width, low_height),
        (low.0, high.1, low_width, height - low_height),
        (high.0, high.1, width - low_width, height - low_height),
    ]
    .map(|(x0, y0, w, h)| CudaJ2kRect {
        x0,
        y0,
        x1: x0 + w,
        y1: y0 + h,
    });
    let bands = rects.map(|rect| {
        let samples = (0..(rect.x1 - rect.x0) * (rect.y1 - rect.y0))
            .map(|index| f32::from(i16::try_from(index % 71).unwrap() - 35) * 0.125)
            .collect::<Vec<_>>();
        context
            .upload(super::super::f32_slice_as_bytes(&samples))
            .expect("upload tail-case band")
    });
    let job = CudaJ2kIdwtJob {
        rect: CudaJ2kRect {
            x0,
            y0,
            x1: x0 + width,
            y1: y0 + height,
        },
        ll_rect: rects[0],
        hl_rect: rects[1],
        lh_rect: rects[2],
        hh_rect: rects[3],
        irreversible97,
    };
    let single = engine
        .j2k_inverse_dwt_single_device_with_pool_normalized(
            [&bands[0], &bands[1], &bands[2], &bands[3]],
            job,
            normalization,
            pool,
        )
        .expect("generic tail-case oracle");
    let mut expected = j2k_core::try_host_vec_filled((width * height) as usize, 0.0_f32)
        .expect("tail-case reference storage");
    single
        .buffer()
        .expect("oracle buffer")
        .copy_range_to_host(0, super::super::f32_slice_as_bytes_mut(&mut expected))
        .expect("read oracle");
    let output = pool.take(expected.len() * 4).expect("tail-case output");
    MixedTailCase {
        job,
        bands,
        output,
        expected,
    }
}

fn square_idwt_job(band_side: u32, irreversible97: u32) -> CudaJ2kIdwtJob {
    let band_rect = CudaJ2kRect {
        x0: 0,
        y0: 0,
        x1: band_side,
        y1: band_side,
    };
    CudaJ2kIdwtJob {
        rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: band_side * 2,
            y1: band_side * 2,
        },
        ll_rect: band_rect,
        hl_rect: band_rect,
        lh_rect: band_rect,
        hh_rect: band_rect,
        irreversible97,
    }
}

#[test]
fn idwt_cooperative_53_selection_requires_large_reversible_batches() {
    let mut kernel_job = CudaJ2kIdwtMultiKernelJob {
        ll_ptr: 0,
        hl_ptr: 0,
        lh_ptr: 0,
        hh_ptr: 0,
        output_ptr: 0,
        job: CudaJ2kIdwtJob {
            rect: CudaJ2kRect {
                x0: 0,
                y0: 0,
                x1: 0,
                y1: 0,
            },
            ll_rect: CudaJ2kRect {
                x0: 0,
                y0: 0,
                x1: 0,
                y1: 0,
            },
            hl_rect: CudaJ2kRect {
                x0: 0,
                y0: 0,
                x1: 0,
                y1: 0,
            },
            lh_rect: CudaJ2kRect {
                x0: 0,
                y0: 0,
                x1: 0,
                y1: 0,
            },
            hh_rect: CudaJ2kRect {
                x0: 0,
                y0: 0,
                x1: 0,
                y1: 0,
            },
            irreversible97: 0,
        },
        reserved_tail: 0,
    };

    assert!(!idwt_batch_uses_cooperative_53(&[kernel_job], 127, 128));
    assert!(!idwt_batch_uses_cooperative_53(&[kernel_job], 128, 127));
    assert!(idwt_batch_uses_cooperative_53(&[kernel_job], 128, 128));
    assert!(idwt_batch_uses_cooperative_53(&[kernel_job], 512, 512));
    assert!(!idwt_batch_uses_cooperative_53(&[kernel_job], 513, 128));
    kernel_job.job.irreversible97 = 1;
    assert!(!idwt_batch_uses_cooperative_53(&[kernel_job], 128, 128));
}
#[test]
fn idwt_cooperative_97_selection_requires_large_irreversible_batches() {
    let mut kernel_job = CudaJ2kIdwtMultiKernelJob {
        ll_ptr: 0,
        hl_ptr: 0,
        lh_ptr: 0,
        hh_ptr: 0,
        output_ptr: 0,
        job: CudaJ2kIdwtJob {
            rect: CudaJ2kRect {
                x0: 0,
                y0: 0,
                x1: 0,
                y1: 0,
            },
            ll_rect: CudaJ2kRect {
                x0: 0,
                y0: 0,
                x1: 0,
                y1: 0,
            },
            hl_rect: CudaJ2kRect {
                x0: 0,
                y0: 0,
                x1: 0,
                y1: 0,
            },
            lh_rect: CudaJ2kRect {
                x0: 0,
                y0: 0,
                x1: 0,
                y1: 0,
            },
            hh_rect: CudaJ2kRect {
                x0: 0,
                y0: 0,
                x1: 0,
                y1: 0,
            },
            irreversible97: 1,
        },
        reserved_tail: 0,
    };

    assert_eq!(
        idwt_batch_kernel_mode(&[kernel_job], 128, 128),
        CudaJ2kIdwtBatchKernelMode::Cooperative97
    );
    assert_eq!(
        idwt_batch_kernel_mode(&[kernel_job], 64, 64),
        CudaJ2kIdwtBatchKernelMode::Cooperative97
    );
    assert_eq!(
        idwt_batch_kernel_mode(&[kernel_job], 512, 512),
        CudaJ2kIdwtBatchKernelMode::Cooperative97
    );
    assert_eq!(
        idwt_batch_kernel_mode(&[kernel_job], 63, 64),
        CudaJ2kIdwtBatchKernelMode::Generic
    );
    assert_eq!(
        idwt_batch_kernel_mode(&[kernel_job], 513, 128),
        CudaJ2kIdwtBatchKernelMode::Generic
    );
    kernel_job.job.irreversible97 = 0;
    assert_ne!(
        idwt_batch_kernel_mode(&[kernel_job], 128, 128),
        CudaJ2kIdwtBatchKernelMode::Cooperative97
    );
}

#[test]
fn idwt_batch_trace_row_reports_stage_shape_and_mode() {
    let kernel_jobs = [
        CudaJ2kIdwtMultiKernelJob {
            ll_ptr: 0,
            hl_ptr: 0,
            lh_ptr: 0,
            hh_ptr: 0,
            output_ptr: 0,
            job: CudaJ2kIdwtJob {
                rect: CudaJ2kRect {
                    x0: 0,
                    y0: 0,
                    x1: 128,
                    y1: 96,
                },
                ll_rect: CudaJ2kRect::default(),
                hl_rect: CudaJ2kRect::default(),
                lh_rect: CudaJ2kRect::default(),
                hh_rect: CudaJ2kRect::default(),
                irreversible97: 1,
            },
            reserved_tail: 0,
        },
        CudaJ2kIdwtMultiKernelJob {
            ll_ptr: 0,
            hl_ptr: 0,
            lh_ptr: 0,
            hh_ptr: 0,
            output_ptr: 0,
            job: CudaJ2kIdwtJob {
                rect: CudaJ2kRect {
                    x0: 0,
                    y0: 0,
                    x1: 64,
                    y1: 48,
                },
                ll_rect: CudaJ2kRect::default(),
                hl_rect: CudaJ2kRect::default(),
                lh_rect: CudaJ2kRect::default(),
                hh_rect: CudaJ2kRect::default(),
                irreversible97: 1,
            },
            reserved_tail: 0,
        },
    ];

    let row = idwt_batch_trace_row(
        3,
        &kernel_jobs,
        128,
        96,
        CudaJ2kIdwtBatchKernelMode::Cooperative97,
        CudaJ2kIdwtBatchStageProfile {
            final_stage: true,
            elapsed_us: 42,
            interleave_horizontal_us: 17,
            vertical_us: 25,
        },
    );

    assert_eq!(
        format_idwt_batch_trace_row(row),
        "j2k_profile codec=j2k op=cuda_idwt_batch path=decode stage_index=3 final_stage=true mode=Cooperative97 job_count=2 max_width=128 max_height=96 min_width=64 min_height=48 total_pixels=15360 irreversible_jobs=2 elapsed_us=42 interleave_horizontal_us=17 vertical_us=25"
    );
}

#[test]
fn j2k_inverse_dwt_batch_empty_uses_no_dispatch_when_runtime_required() {
    if !cuda_runtime_gate() {
        return;
    }

    let context = CudaContext::system_default().expect("CUDA context");
    let pool = context.buffer_pool();
    let execution = crate::J2kCudaEngine::new(&context)
        .j2k_inverse_dwt_batch_device_with_pool(&[] as &[CudaJ2kIdwtTarget<'_>], &pool)
        .expect("empty batched CUDA inverse DWT");

    assert_eq!(execution.kernel_dispatches(), 0);
    assert_eq!(execution.decode_kernel_dispatches(), 0);
}

#[test]
fn j2k_inverse_dwt_batch_matches_expected_outputs_when_runtime_required() {
    if !cuda_runtime_gate() {
        return;
    }

    let context = CudaContext::system_default().expect("CUDA context");
    let pool = context.buffer_pool();
    let ll = context
        .upload(super::super::f32_slice_as_bytes(&[10.0]))
        .expect("upload LL");
    let hl = context
        .upload(super::super::f32_slice_as_bytes(&[2.0]))
        .expect("upload HL");
    let lh = context
        .upload(super::super::f32_slice_as_bytes(&[4.0]))
        .expect("upload LH");
    let hh = context
        .upload(super::super::f32_slice_as_bytes(&[1.0]))
        .expect("upload HH");
    let first_output = pool
        .take(4 * std::mem::size_of::<f32>())
        .expect("first batched IDWT output");
    let second_output = pool
        .take(4 * std::mem::size_of::<f32>())
        .expect("second batched IDWT output");
    let job = CudaJ2kIdwtJob {
        rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 2,
            y1: 2,
        },
        ll_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 1,
            y1: 1,
        },
        hl_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 1,
            y1: 1,
        },
        lh_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 1,
            y1: 1,
        },
        hh_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 1,
            y1: 1,
        },
        irreversible97: 0,
    };

    let execution = crate::J2kCudaEngine::new(&context)
        .j2k_inverse_dwt_batch_device_with_pool(
            &[
                CudaJ2kIdwtTarget {
                    ll: &ll,
                    hl: &hl,
                    lh: &lh,
                    hh: &hh,
                    output: first_output
                        .as_device_buffer()
                        .expect("first output device buffer"),
                    job,
                },
                CudaJ2kIdwtTarget {
                    ll: &ll,
                    hl: &hl,
                    lh: &lh,
                    hh: &hh,
                    output: second_output
                        .as_device_buffer()
                        .expect("second output device buffer"),
                    job,
                },
            ],
            &pool,
        )
        .expect("batched CUDA inverse DWT");
    assert_eq!(execution.kernel_dispatches(), 2);

    let mut first_actual = vec![0.0f32; 4];
    first_output
        .copy_to_host(super::super::f32_slice_as_bytes_mut(&mut first_actual))
        .expect("download first batched IDWT");
    assert_eq!(first_actual, vec![7.0, 9.0, 10.0, 13.0]);
    let mut second_actual = vec![0.0f32; 4];
    second_output
        .copy_to_host(super::super::f32_slice_as_bytes_mut(&mut second_actual))
        .expect("download second batched IDWT");
    assert_eq!(second_actual, vec![7.0, 9.0, 10.0, 13.0]);
}

#[test]
fn j2k_inverse_dwt_batch_odd_origin_matches_single_when_runtime_required() {
    if !cuda_runtime_gate() {
        return;
    }

    let context = CudaContext::system_default().expect("CUDA context");
    let pool = context.buffer_pool();
    let ll = context
        .upload(super::super::f32_slice_as_bytes(&[10.0]))
        .expect("upload odd LL");
    let hl = context
        .upload(super::super::f32_slice_as_bytes(&[2.0, 5.0]))
        .expect("upload odd HL");
    let lh = context
        .upload(super::super::f32_slice_as_bytes(&[4.0, 7.0]))
        .expect("upload odd LH");
    let hh = context
        .upload(super::super::f32_slice_as_bytes(&[1.0, 3.0, 6.0, 8.0]))
        .expect("upload odd HH");
    let job = CudaJ2kIdwtJob {
        rect: CudaJ2kRect {
            x0: 1,
            y0: 1,
            x1: 4,
            y1: 4,
        },
        ll_rect: CudaJ2kRect {
            x0: 1,
            y0: 1,
            x1: 2,
            y1: 2,
        },
        hl_rect: CudaJ2kRect {
            x0: 0,
            y0: 1,
            x1: 2,
            y1: 2,
        },
        lh_rect: CudaJ2kRect {
            x0: 1,
            y0: 0,
            x1: 2,
            y1: 2,
        },
        hh_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 2,
            y1: 2,
        },
        irreversible97: 0,
    };

    let single = crate::J2kCudaEngine::new(&context)
        .j2k_inverse_dwt_single_device_with_pool(&ll, &hl, &lh, &hh, job, &pool)
        .expect("single CUDA inverse DWT");
    assert_eq!(single.execution().kernel_dispatches(), 3);
    let batch_output = pool
        .take(9 * std::mem::size_of::<f32>())
        .expect("odd batched IDWT output");
    let execution = crate::J2kCudaEngine::new(&context)
        .j2k_inverse_dwt_batch_device_with_pool(
            &[CudaJ2kIdwtTarget {
                ll: &ll,
                hl: &hl,
                lh: &lh,
                hh: &hh,
                output: batch_output
                    .as_device_buffer()
                    .expect("odd batch output device buffer"),
                job,
            }],
            &pool,
        )
        .expect("odd-origin batched CUDA inverse DWT");
    assert_eq!(execution.kernel_dispatches(), 2);

    let mut single_actual = vec![0.0f32; 9];
    single
        .buffer()
        .expect("single odd output device buffer")
        .copy_to_host(super::super::f32_slice_as_bytes_mut(&mut single_actual))
        .expect("download single odd IDWT");
    let mut batch_actual = vec![0.0f32; 9];
    batch_output
        .copy_to_host(super::super::f32_slice_as_bytes_mut(&mut batch_actual))
        .expect("download batch odd IDWT");
    assert_eq!(batch_actual, single_actual);
}

#[test]
#[expect(
    clippy::cast_precision_loss,
    clippy::similar_names,
    reason = "small fixture coordinates and parallel plane names mirror the CUDA API"
)]
fn j2k_inverse_dwt_batch_large_reversible_matches_single_when_runtime_required() {
    if !cuda_runtime_gate() {
        return;
    }

    let context = CudaContext::system_default().expect("CUDA context");
    let pool = context.buffer_pool();
    let band_len = 64 * 64;
    let ll_values: Vec<f32> = (0..band_len).map(|idx| (idx % 19) as f32).collect();
    let hl_values: Vec<f32> = (0..band_len).map(|idx| ((idx * 3) % 23) as f32).collect();
    let lh_values: Vec<f32> = (0..band_len).map(|idx| ((idx * 5) % 29) as f32).collect();
    let hh_values: Vec<f32> = (0..band_len).map(|idx| ((idx * 7) % 31) as f32).collect();
    let ll = context
        .upload(super::super::f32_slice_as_bytes(&ll_values))
        .expect("upload large LL");
    let hl = context
        .upload(super::super::f32_slice_as_bytes(&hl_values))
        .expect("upload large HL");
    let lh = context
        .upload(super::super::f32_slice_as_bytes(&lh_values))
        .expect("upload large LH");
    let hh = context
        .upload(super::super::f32_slice_as_bytes(&hh_values))
        .expect("upload large HH");
    let job = CudaJ2kIdwtJob {
        rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 128,
            y1: 128,
        },
        ll_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 64,
            y1: 64,
        },
        hl_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 64,
            y1: 64,
        },
        lh_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 64,
            y1: 64,
        },
        hh_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 64,
            y1: 64,
        },
        irreversible97: 0,
    };

    let single = crate::J2kCudaEngine::new(&context)
        .j2k_inverse_dwt_single_device_with_pool(&ll, &hl, &lh, &hh, job, &pool)
        .expect("large single CUDA inverse DWT");
    let batch_output = pool
        .take(128 * 128 * std::mem::size_of::<f32>())
        .expect("large batched IDWT output");
    let execution = crate::J2kCudaEngine::new(&context)
        .j2k_inverse_dwt_batch_device_with_pool(
            &[CudaJ2kIdwtTarget {
                ll: &ll,
                hl: &hl,
                lh: &lh,
                hh: &hh,
                output: batch_output
                    .as_device_buffer()
                    .expect("large batch output device buffer"),
                job,
            }],
            &pool,
        )
        .expect("large batched CUDA inverse DWT");
    assert_eq!(execution.kernel_dispatches(), 2);

    let mut single_actual = vec![0.0f32; 128 * 128];
    single
        .buffer()
        .expect("large single output device buffer")
        .copy_to_host(super::super::f32_slice_as_bytes_mut(&mut single_actual))
        .expect("download large single IDWT");
    let mut batch_actual = vec![0.0f32; 128 * 128];
    batch_output
        .copy_to_host(super::super::f32_slice_as_bytes_mut(&mut batch_actual))
        .expect("download large batch IDWT");
    assert_eq!(batch_actual, single_actual);
}

#[test]
#[expect(
    clippy::cast_precision_loss,
    clippy::similar_names,
    reason = "small fixture coordinates and parallel plane names mirror the CUDA API"
)]
fn j2k_inverse_dwt_batch_large_irreversible_matches_single_when_runtime_required() {
    if !cuda_runtime_gate() {
        return;
    }

    let context = CudaContext::system_default().expect("CUDA context");
    let pool = context.buffer_pool();
    let band_len = 128 * 128;
    let ll_values: Vec<f32> = (0..band_len)
        .map(|idx| ((idx % 43) as f32) * 0.25)
        .collect();
    let hl_values: Vec<f32> = (0..band_len)
        .map(|idx| (((idx * 3) % 47) as f32) * 0.125)
        .collect();
    let lh_values: Vec<f32> = (0..band_len)
        .map(|idx| (((idx * 5) % 53) as f32) * 0.0625)
        .collect();
    let hh_values: Vec<f32> = (0..band_len)
        .map(|idx| (((idx * 7) % 59) as f32) * 0.03125)
        .collect();
    let ll = context
        .upload(super::super::f32_slice_as_bytes(&ll_values))
        .expect("upload large irreversible LL");
    let hl = context
        .upload(super::super::f32_slice_as_bytes(&hl_values))
        .expect("upload large irreversible HL");
    let lh = context
        .upload(super::super::f32_slice_as_bytes(&lh_values))
        .expect("upload large irreversible LH");
    let hh = context
        .upload(super::super::f32_slice_as_bytes(&hh_values))
        .expect("upload large irreversible HH");
    let job = square_idwt_job(128, 1);

    let single = crate::J2kCudaEngine::new(&context)
        .j2k_inverse_dwt_single_device_with_pool_normalized(
            [&ll, &hl, &lh, &hh],
            job,
            CudaJ2kIdwtNormalization::OpenJpegCodestream,
            &pool,
        )
        .expect("large irreversible single CUDA inverse DWT");
    let batch_output = pool
        .take(256 * 256 * std::mem::size_of::<f32>())
        .expect("large irreversible batched IDWT output");
    let execution = crate::J2kCudaEngine::new(&context)
        .j2k_inverse_dwt_batch_device_with_pool_normalized(
            &[CudaJ2kIdwtTarget {
                ll: &ll,
                hl: &hl,
                lh: &lh,
                hh: &hh,
                output: batch_output
                    .as_device_buffer()
                    .expect("large irreversible batch output device buffer"),
                job,
            }],
            CudaJ2kIdwtNormalization::OpenJpegCodestream,
            &pool,
        )
        .expect("large irreversible batched CUDA inverse DWT");
    assert_eq!(execution.kernel_dispatches(), 2);

    let mut single_actual = vec![0.0f32; 256 * 256];
    single
        .buffer()
        .expect("large irreversible single output device buffer")
        .copy_to_host(super::super::f32_slice_as_bytes_mut(&mut single_actual))
        .expect("download large irreversible single IDWT");
    let mut batch_actual = vec![0.0f32; 256 * 256];
    batch_output
        .copy_to_host(super::super::f32_slice_as_bytes_mut(&mut batch_actual))
        .expect("download large irreversible batch IDWT");
    assert_eq!(batch_actual, single_actual);
}

#[test]
#[expect(
    clippy::cast_precision_loss,
    clippy::similar_names,
    reason = "small fixture coordinates and parallel plane names mirror the CUDA API"
)]
fn j2k_inverse_dwt_batch_512_reversible_matches_single_when_runtime_required() {
    if !cuda_runtime_gate() {
        return;
    }

    let context = CudaContext::system_default().expect("CUDA context");
    let pool = context.buffer_pool();
    let band_len = 256 * 256;
    let ll_values: Vec<f32> = (0..band_len).map(|idx| (idx % 43) as f32).collect();
    let hl_values: Vec<f32> = (0..band_len).map(|idx| ((idx * 3) % 47) as f32).collect();
    let lh_values: Vec<f32> = (0..band_len).map(|idx| ((idx * 5) % 53) as f32).collect();
    let hh_values: Vec<f32> = (0..band_len).map(|idx| ((idx * 7) % 59) as f32).collect();
    let ll = context
        .upload(super::super::f32_slice_as_bytes(&ll_values))
        .expect("upload 512 LL");
    let hl = context
        .upload(super::super::f32_slice_as_bytes(&hl_values))
        .expect("upload 512 HL");
    let lh = context
        .upload(super::super::f32_slice_as_bytes(&lh_values))
        .expect("upload 512 LH");
    let hh = context
        .upload(super::super::f32_slice_as_bytes(&hh_values))
        .expect("upload 512 HH");
    let job = CudaJ2kIdwtJob {
        rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 512,
            y1: 512,
        },
        ll_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 256,
            y1: 256,
        },
        hl_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 256,
            y1: 256,
        },
        lh_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 256,
            y1: 256,
        },
        hh_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 256,
            y1: 256,
        },
        irreversible97: 0,
    };

    let single = crate::J2kCudaEngine::new(&context)
        .j2k_inverse_dwt_single_device_with_pool(&ll, &hl, &lh, &hh, job, &pool)
        .expect("512 single CUDA inverse DWT");
    let batch_output = pool
        .take(512 * 512 * std::mem::size_of::<f32>())
        .expect("512 batched IDWT output");
    let execution = crate::J2kCudaEngine::new(&context)
        .j2k_inverse_dwt_batch_device_with_pool(
            &[CudaJ2kIdwtTarget {
                ll: &ll,
                hl: &hl,
                lh: &lh,
                hh: &hh,
                output: batch_output
                    .as_device_buffer()
                    .expect("512 batch output device buffer"),
                job,
            }],
            &pool,
        )
        .expect("512 batched CUDA inverse DWT");
    assert_eq!(execution.kernel_dispatches(), 2);

    let mut single_actual = vec![0.0f32; 512 * 512];
    single
        .buffer()
        .expect("512 single output device buffer")
        .copy_to_host(super::super::f32_slice_as_bytes_mut(&mut single_actual))
        .expect("download 512 single IDWT");
    let mut batch_actual = vec![0.0f32; 512 * 512];
    batch_output
        .copy_to_host(super::super::f32_slice_as_bytes_mut(&mut batch_actual))
        .expect("download 512 batch IDWT");
    assert_eq!(batch_actual, single_actual);
}

#[test]
#[expect(
    clippy::cast_precision_loss,
    clippy::similar_names,
    reason = "fixture coordinates and parallel plane names mirror the CUDA API"
)]
fn j2k_inverse_dwt_batch_2592_wide_matches_single_for_both_transforms_when_runtime_required() {
    const WIDTH: usize = 2_592;
    const HEIGHT: usize = 64;
    const BAND_WIDTH: usize = WIDTH / 2;
    const BAND_HEIGHT: usize = HEIGHT / 2;

    if !cuda_runtime_gate() {
        return;
    }

    let width_u32 = u32::try_from(WIDTH).expect("fixture width fits u32");
    let height_u32 = u32::try_from(HEIGHT).expect("fixture height fits u32");
    let band_width_u32 = u32::try_from(BAND_WIDTH).expect("fixture band width fits u32");
    let band_height_u32 = u32::try_from(BAND_HEIGHT).expect("fixture band height fits u32");
    let context = CudaContext::system_default().expect("CUDA context");
    let pool = context.buffer_pool();
    let band_len = BAND_WIDTH * BAND_HEIGHT;
    let ll_values: Vec<f32> = (0..band_len).map(|idx| (idx % 43) as f32).collect();
    let hl_values: Vec<f32> = (0..band_len).map(|idx| ((idx * 3) % 47) as f32).collect();
    let lh_values: Vec<f32> = (0..band_len).map(|idx| ((idx * 5) % 53) as f32).collect();
    let hh_values: Vec<f32> = (0..band_len).map(|idx| ((idx * 7) % 59) as f32).collect();
    let ll = context
        .upload(super::super::f32_slice_as_bytes(&ll_values))
        .expect("upload wide LL");
    let hl = context
        .upload(super::super::f32_slice_as_bytes(&hl_values))
        .expect("upload wide HL");
    let lh = context
        .upload(super::super::f32_slice_as_bytes(&lh_values))
        .expect("upload wide LH");
    let hh = context
        .upload(super::super::f32_slice_as_bytes(&hh_values))
        .expect("upload wide HH");
    for irreversible97 in [0, 1] {
        // The output starts at (1, 1): low bands start at 1, high bands at 0.
        let band_rect = |x0, y0| CudaJ2kRect {
            x0,
            y0,
            x1: x0 + band_width_u32,
            y1: y0 + band_height_u32,
        };
        let job = CudaJ2kIdwtJob {
            rect: CudaJ2kRect {
                x0: 1,
                y0: 1,
                x1: width_u32 + 1,
                y1: height_u32 + 1,
            },
            ll_rect: band_rect(1, 1),
            hl_rect: band_rect(0, 1),
            lh_rect: band_rect(1, 0),
            hh_rect: band_rect(0, 0),
            irreversible97,
        };
        let single = crate::J2kCudaEngine::new(&context)
            .j2k_inverse_dwt_single_device_with_pool(&ll, &hl, &lh, &hh, job, &pool)
            .expect("wide single CUDA inverse DWT");
        let batch_outputs = (0..16)
            .map(|_| {
                pool.take(WIDTH * HEIGHT * std::mem::size_of::<f32>())
                    .expect("wide batched IDWT output")
            })
            .collect::<Vec<_>>();
        let targets = batch_outputs
            .iter()
            .map(|output| CudaJ2kIdwtTarget {
                ll: &ll,
                hl: &hl,
                lh: &lh,
                hh: &hh,
                output: output
                    .as_device_buffer()
                    .expect("wide batch output device buffer"),
                job,
            })
            .collect::<Vec<_>>();
        let execution = crate::J2kCudaEngine::new(&context)
            .j2k_inverse_dwt_batch_device_with_pool(&targets, &pool)
            .expect("wide batched CUDA inverse DWT");
        assert_eq!(execution.kernel_dispatches(), 2);

        let mut single_actual = vec![0.0f32; WIDTH * HEIGHT];
        single
            .buffer()
            .expect("wide single output device buffer")
            .copy_to_host(super::super::f32_slice_as_bytes_mut(&mut single_actual))
            .expect("download wide single IDWT");
        for (batch_index, batch_output) in batch_outputs.iter().enumerate() {
            let mut batch_actual = vec![0.0f32; WIDTH * HEIGHT];
            batch_output
                .copy_to_host(super::super::f32_slice_as_bytes_mut(&mut batch_actual))
                .expect("download wide batch IDWT");
            let first_mismatch = batch_actual
                .iter()
                .zip(&single_actual)
                .position(|(batch, single)| batch.to_bits() != single.to_bits());
            assert_eq!(
                first_mismatch, None,
                "transform mode {irreversible97}, batch {batch_index}"
            );
        }
    }
}

#[test]
fn j2k_inverse_dwt_batch_enqueue_matches_expected_outputs_when_runtime_required() {
    if !cuda_runtime_gate() {
        return;
    }

    let context = CudaContext::system_default().expect("CUDA context");
    let pool = context.buffer_pool();
    let ll = context
        .upload(super::super::f32_slice_as_bytes(&[10.0]))
        .expect("upload LL");
    let hl = context
        .upload(super::super::f32_slice_as_bytes(&[2.0]))
        .expect("upload HL");
    let lh = context
        .upload(super::super::f32_slice_as_bytes(&[4.0]))
        .expect("upload LH");
    let hh = context
        .upload(super::super::f32_slice_as_bytes(&[1.0]))
        .expect("upload HH");
    let output = pool
        .take(4 * std::mem::size_of::<f32>())
        .expect("batched IDWT output");
    let job = CudaJ2kIdwtJob {
        rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 2,
            y1: 2,
        },
        ll_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 1,
            y1: 1,
        },
        hl_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 1,
            y1: 1,
        },
        lh_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 1,
            y1: 1,
        },
        hh_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 1,
            y1: 1,
        },
        irreversible97: 0,
    };

    // SAFETY: every target buffer remains live and untouched through the
    // queued handle's explicit `finish` completion below.
    let queued = unsafe {
        crate::J2kCudaEngine::new(&context).j2k_inverse_dwt_batch_device_enqueue_with_pool(
            &[CudaJ2kIdwtTarget {
                ll: &ll,
                hl: &hl,
                lh: &lh,
                hh: &hh,
                output: output.as_device_buffer().expect("output device buffer"),
                job,
            }],
            &pool,
        )
    }
    .expect("enqueue batched CUDA inverse DWT");
    assert_eq!(queued.execution().kernel_dispatches(), 2);
    let completed = queued.finish().expect("queued IDWT completion");
    assert_eq!(completed.kernel_dispatches(), 2);

    let mut actual = vec![0.0f32; 4];
    output
        .copy_to_host(super::super::f32_slice_as_bytes_mut(&mut actual))
        .expect("download queued batched IDWT");
    assert_eq!(actual, vec![7.0, 9.0, 10.0, 13.0]);
}

#[test]
#[expect(
    clippy::similar_names,
    clippy::too_many_lines,
    reason = "end-to-end reversible pipeline fixture keeps staged buffer assertions together"
)]
fn j2k_inverse_dwt_batch_sequence_enqueue_matches_two_stage_path_when_runtime_required() {
    if !cuda_runtime_gate() {
        return;
    }

    let context = CudaContext::system_default().expect("CUDA context");
    let pool = context.buffer_pool();
    let ll = context
        .upload(super::super::f32_slice_as_bytes(&[10.0]))
        .expect("upload LL");
    let hl = context
        .upload(super::super::f32_slice_as_bytes(&[2.0]))
        .expect("upload HL");
    let lh = context
        .upload(super::super::f32_slice_as_bytes(&[4.0]))
        .expect("upload LH");
    let hh = context
        .upload(super::super::f32_slice_as_bytes(&[1.0]))
        .expect("upload HH");
    let stage2_hl = context
        .upload(super::super::f32_slice_as_bytes(&[0.0, 1.0, 2.0, 3.0]))
        .expect("upload stage2 HL");
    let stage2_lh = context
        .upload(super::super::f32_slice_as_bytes(&[4.0, 5.0, 6.0, 7.0]))
        .expect("upload stage2 LH");
    let stage2_hh = context
        .upload(super::super::f32_slice_as_bytes(&[8.0, 9.0, 10.0, 11.0]))
        .expect("upload stage2 HH");
    let stage1_job = CudaJ2kIdwtJob {
        rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 2,
            y1: 2,
        },
        ll_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 1,
            y1: 1,
        },
        hl_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 1,
            y1: 1,
        },
        lh_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 1,
            y1: 1,
        },
        hh_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 1,
            y1: 1,
        },
        irreversible97: 0,
    };
    let stage2_job = CudaJ2kIdwtJob {
        rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 4,
            y1: 4,
        },
        ll_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 2,
            y1: 2,
        },
        hl_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 2,
            y1: 2,
        },
        lh_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 2,
            y1: 2,
        },
        hh_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: 2,
            y1: 2,
        },
        irreversible97: 0,
    };
    let legacy_stage1 = pool
        .take(4 * std::mem::size_of::<f32>())
        .expect("legacy stage1 output");
    let legacy_stage2 = pool
        .take(16 * std::mem::size_of::<f32>())
        .expect("legacy stage2 output");
    let sequence_stage1 = pool
        .take(4 * std::mem::size_of::<f32>())
        .expect("sequence stage1 output");
    let sequence_stage2 = pool
        .take(16 * std::mem::size_of::<f32>())
        .expect("sequence stage2 output");

    crate::J2kCudaEngine::new(&context)
        .j2k_inverse_dwt_batch_device_with_pool(
            &[CudaJ2kIdwtTarget {
                ll: &ll,
                hl: &hl,
                lh: &lh,
                hh: &hh,
                output: legacy_stage1
                    .as_device_buffer()
                    .expect("legacy stage1 device buffer"),
                job: stage1_job,
            }],
            &pool,
        )
        .expect("legacy stage1 IDWT");
    crate::J2kCudaEngine::new(&context)
        .j2k_inverse_dwt_batch_device_with_pool(
            &[CudaJ2kIdwtTarget {
                ll: legacy_stage1
                    .as_device_buffer()
                    .expect("legacy stage1 device buffer"),
                hl: &stage2_hl,
                lh: &stage2_lh,
                hh: &stage2_hh,
                output: legacy_stage2
                    .as_device_buffer()
                    .expect("legacy stage2 device buffer"),
                job: stage2_job,
            }],
            &pool,
        )
        .expect("legacy stage2 IDWT");

    let sequence_stage1_targets = [CudaJ2kIdwtTarget {
        ll: &ll,
        hl: &hl,
        lh: &lh,
        hh: &hh,
        output: sequence_stage1
            .as_device_buffer()
            .expect("sequence stage1 device buffer"),
        job: stage1_job,
    }];
    let sequence_stage2_targets = [CudaJ2kIdwtTarget {
        ll: sequence_stage1
            .as_device_buffer()
            .expect("sequence stage1 device buffer"),
        hl: &stage2_hl,
        lh: &stage2_lh,
        hh: &stage2_hh,
        output: sequence_stage2
            .as_device_buffer()
            .expect("sequence stage2 device buffer"),
        job: stage2_job,
    }];
    // SAFETY: both stages' buffers remain live and untouched through the
    // queued handle's explicit `finish` completion below.
    let queued = unsafe {
        crate::J2kCudaEngine::new(&context).j2k_inverse_dwt_batch_sequence_enqueue_with_pool(
            &[&sequence_stage1_targets, &sequence_stage2_targets],
            &pool,
        )
    }
    .expect("queued IDWT sequence");
    assert_eq!(queued.execution().kernel_dispatches(), 4);
    assert_eq!(queued.resource_count(), 1);
    let completed = queued.finish().expect("queued IDWT sequence completion");
    assert_eq!(completed.kernel_dispatches(), 4);

    let mut legacy_actual = vec![0.0f32; 16];
    legacy_stage2
        .copy_to_host(super::super::f32_slice_as_bytes_mut(&mut legacy_actual))
        .expect("download legacy stage2 IDWT");
    let mut sequence_actual = vec![0.0f32; 16];
    sequence_stage2
        .copy_to_host(super::super::f32_slice_as_bytes_mut(&mut sequence_actual))
        .expect("download sequence stage2 IDWT");
    assert_eq!(sequence_actual, legacy_actual);
}

#[test]
#[expect(
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::too_many_lines,
    reason = "two-stage reversible pipeline fixture keeps stage buffers explicit"
)]
fn j2k_inverse_dwt_batch_sequence_large_mixed_modes_matches_single_path_when_runtime_required() {
    const STAGE1_WIDTH: usize = 320;
    const STAGE1_HEIGHT: usize = 240;
    const STAGE2_WIDTH: usize = 640;
    const STAGE2_HEIGHT: usize = 480;

    if !cuda_runtime_gate() {
        return;
    }

    let stage1_width_u32 = u32::try_from(STAGE1_WIDTH).expect("stage 1 width fits u32");
    let stage1_height_u32 = u32::try_from(STAGE1_HEIGHT).expect("stage 1 height fits u32");
    let stage2_width_u32 = u32::try_from(STAGE2_WIDTH).expect("stage 2 width fits u32");
    let stage2_height_u32 = u32::try_from(STAGE2_HEIGHT).expect("stage 2 height fits u32");
    let context = CudaContext::system_default().expect("CUDA context");
    let pool = context.buffer_pool();
    let stage1_band_len = STAGE1_WIDTH / 2 * (STAGE1_HEIGHT / 2);
    let stage2_band_len = STAGE2_WIDTH / 2 * (STAGE2_HEIGHT / 2);
    let stage1_ll_values: Vec<f32> = (0..stage1_band_len).map(|idx| (idx % 43) as f32).collect();
    let stage1_hl_values: Vec<f32> = (0..stage1_band_len)
        .map(|idx| ((idx * 3) % 47) as f32)
        .collect();
    let stage1_lh_values: Vec<f32> = (0..stage1_band_len)
        .map(|idx| ((idx * 5) % 53) as f32)
        .collect();
    let stage1_hh_values: Vec<f32> = (0..stage1_band_len)
        .map(|idx| ((idx * 7) % 59) as f32)
        .collect();
    let stage2_hl_values: Vec<f32> = (0..stage2_band_len)
        .map(|idx| ((idx * 11) % 61) as f32)
        .collect();
    let stage2_lh_values: Vec<f32> = (0..stage2_band_len)
        .map(|idx| ((idx * 13) % 67) as f32)
        .collect();
    let stage2_hh_values: Vec<f32> = (0..stage2_band_len)
        .map(|idx| ((idx * 17) % 71) as f32)
        .collect();
    let stage1_ll = context
        .upload(super::super::f32_slice_as_bytes(&stage1_ll_values))
        .expect("upload stage1 LL");
    let stage1_hl = context
        .upload(super::super::f32_slice_as_bytes(&stage1_hl_values))
        .expect("upload stage1 HL");
    let stage1_lh = context
        .upload(super::super::f32_slice_as_bytes(&stage1_lh_values))
        .expect("upload stage1 LH");
    let stage1_hh = context
        .upload(super::super::f32_slice_as_bytes(&stage1_hh_values))
        .expect("upload stage1 HH");
    let stage2_hl = context
        .upload(super::super::f32_slice_as_bytes(&stage2_hl_values))
        .expect("upload stage2 HL");
    let stage2_lh = context
        .upload(super::super::f32_slice_as_bytes(&stage2_lh_values))
        .expect("upload stage2 LH");
    let stage2_hh = context
        .upload(super::super::f32_slice_as_bytes(&stage2_hh_values))
        .expect("upload stage2 HH");
    let job = |width: u32, height: u32| CudaJ2kIdwtJob {
        rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: width,
            y1: height,
        },
        ll_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: width / 2,
            y1: height / 2,
        },
        hl_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: width / 2,
            y1: height / 2,
        },
        lh_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: width / 2,
            y1: height / 2,
        },
        hh_rect: CudaJ2kRect {
            x0: 0,
            y0: 0,
            x1: width / 2,
            y1: height / 2,
        },
        irreversible97: 0,
    };
    let stage1_job = job(stage1_width_u32, stage1_height_u32);
    let stage2_job = job(stage2_width_u32, stage2_height_u32);

    let single_stage1 = crate::J2kCudaEngine::new(&context)
        .j2k_inverse_dwt_single_device_with_pool(
            &stage1_ll, &stage1_hl, &stage1_lh, &stage1_hh, stage1_job, &pool,
        )
        .expect("single stage1 IDWT");
    let single_stage2 = crate::J2kCudaEngine::new(&context)
        .j2k_inverse_dwt_single_device_with_pool(
            single_stage1.buffer().expect("single stage1 output"),
            &stage2_hl,
            &stage2_lh,
            &stage2_hh,
            stage2_job,
            &pool,
        )
        .expect("single stage2 IDWT");
    let sequence_stage1 = pool
        .take(STAGE1_WIDTH * STAGE1_HEIGHT * std::mem::size_of::<f32>())
        .expect("sequence stage1 output");
    let sequence_stage2 = pool
        .take(STAGE2_WIDTH * STAGE2_HEIGHT * std::mem::size_of::<f32>())
        .expect("sequence stage2 output");
    let stage1_targets = [CudaJ2kIdwtTarget {
        ll: &stage1_ll,
        hl: &stage1_hl,
        lh: &stage1_lh,
        hh: &stage1_hh,
        output: sequence_stage1
            .as_device_buffer()
            .expect("sequence stage1 device buffer"),
        job: stage1_job,
    }];
    let stage2_targets = [CudaJ2kIdwtTarget {
        ll: sequence_stage1
            .as_device_buffer()
            .expect("sequence stage1 device buffer"),
        hl: &stage2_hl,
        lh: &stage2_lh,
        hh: &stage2_hh,
        output: sequence_stage2
            .as_device_buffer()
            .expect("sequence stage2 device buffer"),
        job: stage2_job,
    }];
    // SAFETY: all inputs and outputs remain live and untouched until the
    // returned execution is explicitly finished below.
    let queued = unsafe {
        crate::J2kCudaEngine::new(&context).j2k_inverse_dwt_batch_sequence_enqueue_with_pool(
            &[&stage1_targets, &stage2_targets],
            &pool,
        )
    }
    .expect("large queued IDWT sequence");
    assert_eq!(queued.execution().kernel_dispatches(), 4);
    queued.finish().expect("finish large queued IDWT sequence");

    let mut single_stage1_actual = vec![0.0f32; STAGE1_WIDTH * STAGE1_HEIGHT];
    single_stage1
        .buffer()
        .expect("single stage1 output")
        .copy_to_host(super::super::f32_slice_as_bytes_mut(
            &mut single_stage1_actual,
        ))
        .expect("download single stage1 IDWT");
    let mut sequence_stage1_actual = vec![0.0f32; STAGE1_WIDTH * STAGE1_HEIGHT];
    sequence_stage1
        .copy_to_host(super::super::f32_slice_as_bytes_mut(
            &mut sequence_stage1_actual,
        ))
        .expect("download sequence stage1 IDWT");
    let stage1_first_mismatch = sequence_stage1_actual
        .iter()
        .zip(&single_stage1_actual)
        .position(|(sequence, single)| sequence.to_bits() != single.to_bits());
    assert_eq!(stage1_first_mismatch, None, "stage1 mismatch");

    let mut single_actual = vec![0.0f32; STAGE2_WIDTH * STAGE2_HEIGHT];
    single_stage2
        .buffer()
        .expect("single stage2 output")
        .copy_to_host(super::super::f32_slice_as_bytes_mut(&mut single_actual))
        .expect("download single two-stage IDWT");
    let mut sequence_actual = vec![0.0f32; STAGE2_WIDTH * STAGE2_HEIGHT];
    sequence_stage2
        .copy_to_host(super::super::f32_slice_as_bytes_mut(&mut sequence_actual))
        .expect("download sequence two-stage IDWT");
    let first_mismatch = sequence_actual
        .iter()
        .zip(&single_actual)
        .position(|(sequence, single)| sequence.to_bits() != single.to_bits());
    assert_eq!(first_mismatch, None);
}

#[test]
fn j2k_store_rgb8_mct_matches_inverse_mct_plus_store_when_runtime_required() {
    if !cuda_runtime_gate() {
        return;
    }

    let context = CudaContext::system_default().expect("CUDA context");
    let plane0 = [16.0f32, 18.0, 21.0, 24.0];
    let plane1 = [-3.0f32, 4.0, 5.0, -6.0];
    let plane2 = [2.0f32, -1.0, 7.0, 3.0];
    let legacy0 = context
        .upload(super::super::f32_slice_as_bytes(&plane0))
        .expect("upload legacy MCT plane 0");
    let legacy1 = context
        .upload(super::super::f32_slice_as_bytes(&plane1))
        .expect("upload legacy MCT plane 1");
    let legacy2 = context
        .upload(super::super::f32_slice_as_bytes(&plane2))
        .expect("upload legacy MCT plane 2");
    let fused0 = context
        .upload(super::super::f32_slice_as_bytes(&plane0))
        .expect("upload fused MCT plane 0");
    let fused1 = context
        .upload(super::super::f32_slice_as_bytes(&plane1))
        .expect("upload fused MCT plane 1");
    let fused2 = context
        .upload(super::super::f32_slice_as_bytes(&plane2))
        .expect("upload fused MCT plane 2");
    let addend = 128.0;

    let mct_stats = crate::J2kCudaEngine::new(&context)
        .j2k_inverse_mct_device(
            &legacy0,
            &legacy1,
            &legacy2,
            crate::j2k_decode::CudaJ2kInverseMctJob {
                len: 4,
                irreversible97: 0,
                addend0: addend,
                addend1: addend,
                addend2: addend,
            },
        )
        .expect("legacy inverse MCT");
    assert_eq!(mct_stats.kernel_dispatches(), 1);
    let store_job = crate::j2k_decode::CudaJ2kStoreRgb8Job {
        input_width0: 2,
        input_width1: 2,
        input_width2: 2,
        source_x0: 0,
        source_y0: 0,
        source_x1: 0,
        source_y1: 0,
        source_x2: 0,
        source_y2: 0,
        copy_width: 2,
        copy_height: 2,
        output_width: 2,
        output_height: 2,
        output_x: 0,
        output_y: 0,
        addend0: 0.0,
        addend1: 0.0,
        addend2: 0.0,
        bit_depth0: 8,
        bit_depth1: 8,
        bit_depth2: 8,
        rgba: 1,
    };
    let legacy_output = crate::J2kCudaEngine::new(&context)
        .j2k_store_rgb8_device(&legacy0, &legacy1, &legacy2, store_job)
        .expect("legacy RGB8 store");
    let fused_output = crate::J2kCudaEngine::new(&context)
        .j2k_store_rgb8_mct_device(
            &fused0,
            &fused1,
            &fused2,
            crate::j2k_decode::CudaJ2kStoreRgb8MctJob {
                store: crate::j2k_decode::CudaJ2kStoreRgb8Job {
                    addend0: addend,
                    addend1: addend,
                    addend2: addend,
                    ..store_job
                },
                irreversible97: 0,
            },
        )
        .expect("fused RGB8 MCT store");

    assert_eq!(legacy_output.execution().kernel_dispatches(), 1);
    assert_eq!(fused_output.execution().kernel_dispatches(), 1);
    let mut legacy_bytes = vec![0u8; 16];
    legacy_output
        .buffer()
        .copy_to_host(&mut legacy_bytes)
        .expect("download legacy RGB8");
    let mut fused_bytes = vec![0u8; 16];
    fused_output
        .buffer()
        .copy_to_host(&mut fused_bytes)
        .expect("download fused RGB8");
    assert_eq!(fused_bytes, legacy_bytes);
}

#[test]
#[expect(
    clippy::similar_names,
    clippy::too_many_lines,
    reason = "end-to-end irreversible pipeline fixture keeps staged buffer assertions together"
)]
fn j2k_store_rgb8_mct_batch_matches_separate_stores_when_runtime_required() {
    if !cuda_runtime_gate() {
        return;
    }

    let context = CudaContext::system_default().expect("CUDA context");
    let plane0_a = [16.0f32, 18.0, 21.0, 24.0];
    let plane1_a = [-3.0f32, 4.0, 5.0, -6.0];
    let plane2_a = [2.0f32, -1.0, 7.0, 3.0];
    let plane0_b = [3.0f32, 7.0, 11.0, 13.0];
    let plane1_b = [5.0f32, -2.0, 9.0, 1.0];
    let plane2_b = [-4.0f32, 6.0, 0.0, 8.0];

    let plane0_a = context
        .upload(super::super::f32_slice_as_bytes(&plane0_a))
        .expect("upload plane 0 A");
    let plane1_a = context
        .upload(super::super::f32_slice_as_bytes(&plane1_a))
        .expect("upload plane 1 A");
    let plane2_a = context
        .upload(super::super::f32_slice_as_bytes(&plane2_a))
        .expect("upload plane 2 A");
    let plane0_b = context
        .upload(super::super::f32_slice_as_bytes(&plane0_b))
        .expect("upload plane 0 B");
    let plane1_b = context
        .upload(super::super::f32_slice_as_bytes(&plane1_b))
        .expect("upload plane 1 B");
    let plane2_b = context
        .upload(super::super::f32_slice_as_bytes(&plane2_b))
        .expect("upload plane 2 B");

    let store = crate::j2k_decode::CudaJ2kStoreRgb8Job {
        input_width0: 2,
        input_width1: 2,
        input_width2: 2,
        source_x0: 0,
        source_y0: 0,
        source_x1: 0,
        source_y1: 0,
        source_x2: 0,
        source_y2: 0,
        copy_width: 2,
        copy_height: 2,
        output_width: 2,
        output_height: 2,
        output_x: 0,
        output_y: 0,
        addend0: 128.0,
        addend1: 128.0,
        addend2: 128.0,
        bit_depth0: 8,
        bit_depth1: 8,
        bit_depth2: 8,
        rgba: 1,
    };
    let separate_a = crate::J2kCudaEngine::new(&context)
        .j2k_store_rgb8_mct_device(
            &plane0_a,
            &plane1_a,
            &plane2_a,
            crate::j2k_decode::CudaJ2kStoreRgb8MctJob {
                store,
                irreversible97: 0,
            },
        )
        .expect("separate fused store A");
    let separate_b = crate::J2kCudaEngine::new(&context)
        .j2k_store_rgb8_mct_device(
            &plane0_b,
            &plane1_b,
            &plane2_b,
            crate::j2k_decode::CudaJ2kStoreRgb8MctJob {
                store,
                irreversible97: 0,
            },
        )
        .expect("separate fused store B");

    let batched = crate::J2kCudaEngine::new(&context)
        .j2k_store_rgb8_mct_batch_device(&[
            crate::j2k_decode::CudaJ2kStoreRgb8MctTarget {
                plane0: &plane0_a,
                plane1: &plane1_a,
                plane2: &plane2_a,
                job: crate::j2k_decode::CudaJ2kStoreRgb8MctJob {
                    store,
                    irreversible97: 0,
                },
            },
            crate::j2k_decode::CudaJ2kStoreRgb8MctTarget {
                plane0: &plane0_b,
                plane1: &plane1_b,
                plane2: &plane2_b,
                job: crate::j2k_decode::CudaJ2kStoreRgb8MctJob {
                    store,
                    irreversible97: 0,
                },
            },
        ])
        .expect("batched fused store");

    assert_eq!(batched.execution().kernel_dispatches(), 1);
    assert_eq!(batched.outputs().len(), 2);
    let mut separate_a_bytes = vec![0u8; 16];
    separate_a
        .buffer()
        .copy_to_host(&mut separate_a_bytes)
        .expect("download separate A");
    let mut separate_b_bytes = vec![0u8; 16];
    separate_b
        .buffer()
        .copy_to_host(&mut separate_b_bytes)
        .expect("download separate B");
    let mut batch_a_bytes = vec![0u8; 16];
    batched.outputs()[0]
        .copy_to_host(&mut batch_a_bytes)
        .expect("download batch A");
    let mut batch_b_bytes = vec![0u8; 16];
    batched.outputs()[1]
        .copy_to_host(&mut batch_b_bytes)
        .expect("download batch B");
    assert_eq!(batch_a_bytes, separate_a_bytes);
    assert_eq!(batch_b_bytes, separate_b_bytes);
}

#[test]
fn j2k_store_rgb8_mct_single_matches_one_item_batch_when_runtime_required() {
    if !cuda_runtime_gate() {
        return;
    }

    let context = CudaContext::system_default().expect("CUDA context");
    let plane0 = [16.0f32, 18.0, 21.0, 24.0];
    let plane1 = [-3.0f32, 4.0, 5.0, -6.0];
    let plane2 = [2.0f32, -1.0, 7.0, 3.0];
    let single0 = context
        .upload(super::super::f32_slice_as_bytes(&plane0))
        .expect("upload single plane 0");
    let single1 = context
        .upload(super::super::f32_slice_as_bytes(&plane1))
        .expect("upload single plane 1");
    let single2 = context
        .upload(super::super::f32_slice_as_bytes(&plane2))
        .expect("upload single plane 2");
    let batch0 = context
        .upload(super::super::f32_slice_as_bytes(&plane0))
        .expect("upload batch plane 0");
    let batch1 = context
        .upload(super::super::f32_slice_as_bytes(&plane1))
        .expect("upload batch plane 1");
    let batch2 = context
        .upload(super::super::f32_slice_as_bytes(&plane2))
        .expect("upload batch plane 2");

    let store = crate::j2k_decode::CudaJ2kStoreRgb8Job {
        input_width0: 2,
        input_width1: 2,
        input_width2: 2,
        source_x0: 0,
        source_y0: 0,
        source_x1: 0,
        source_y1: 0,
        source_x2: 0,
        source_y2: 0,
        copy_width: 2,
        copy_height: 2,
        output_width: 2,
        output_height: 2,
        output_x: 0,
        output_y: 0,
        addend0: 128.0,
        addend1: 128.0,
        addend2: 128.0,
        bit_depth0: 8,
        bit_depth1: 8,
        bit_depth2: 8,
        rgba: 1,
    };
    let job = crate::j2k_decode::CudaJ2kStoreRgb8MctJob {
        store,
        irreversible97: 0,
    };
    let single = crate::J2kCudaEngine::new(&context)
        .j2k_store_rgb8_mct_device(&single0, &single1, &single2, job)
        .expect("single RGB8 MCT store");
    let batch = crate::J2kCudaEngine::new(&context)
        .j2k_store_rgb8_mct_batch_device(&[crate::j2k_decode::CudaJ2kStoreRgb8MctTarget {
            plane0: &batch0,
            plane1: &batch1,
            plane2: &batch2,
            job,
        }])
        .expect("one-item batch RGB8 MCT store");

    assert_eq!(single.execution().kernel_dispatches(), 1);
    assert_eq!(batch.execution().kernel_dispatches(), 1);
    let mut single_bytes = vec![0u8; 16];
    single
        .buffer()
        .copy_to_host(&mut single_bytes)
        .expect("download single RGB8 MCT store");
    let mut batch_bytes = vec![0u8; 16];
    batch.outputs()[0]
        .copy_to_host(&mut batch_bytes)
        .expect("download one-item batch RGB8 MCT store");
    assert_eq!(single_bytes, batch_bytes);
}

#[test]
fn j2k_store_rgb16_mct_matches_inverse_mct_plus_store_when_runtime_required() {
    if !cuda_runtime_gate() {
        return;
    }

    let context = CudaContext::system_default().expect("CUDA context");
    let plane0 = [40.0f32, 44.0, 52.0, 55.0];
    let plane1 = [-3.5f32, 1.25, 2.75, -4.0];
    let plane2 = [5.0f32, -2.0, 1.5, 6.0];
    let legacy0 = context
        .upload(super::super::f32_slice_as_bytes(&plane0))
        .expect("upload legacy ICT plane 0");
    let legacy1 = context
        .upload(super::super::f32_slice_as_bytes(&plane1))
        .expect("upload legacy ICT plane 1");
    let legacy2 = context
        .upload(super::super::f32_slice_as_bytes(&plane2))
        .expect("upload legacy ICT plane 2");
    let fused0 = context
        .upload(super::super::f32_slice_as_bytes(&plane0))
        .expect("upload fused ICT plane 0");
    let fused1 = context
        .upload(super::super::f32_slice_as_bytes(&plane1))
        .expect("upload fused ICT plane 1");
    let fused2 = context
        .upload(super::super::f32_slice_as_bytes(&plane2))
        .expect("upload fused ICT plane 2");
    let addend = 32768.0;

    crate::J2kCudaEngine::new(&context)
        .j2k_inverse_mct_device(
            &legacy0,
            &legacy1,
            &legacy2,
            crate::j2k_decode::CudaJ2kInverseMctJob {
                len: 4,
                irreversible97: 1,
                addend0: addend,
                addend1: addend,
                addend2: addend,
            },
        )
        .expect("legacy inverse ICT");
    let store_job = crate::j2k_decode::CudaJ2kStoreRgb16Job {
        input_width0: 2,
        input_width1: 2,
        input_width2: 2,
        source_x0: 0,
        source_y0: 0,
        source_x1: 0,
        source_y1: 0,
        source_x2: 0,
        source_y2: 0,
        copy_width: 2,
        copy_height: 2,
        output_width: 2,
        output_height: 2,
        output_x: 0,
        output_y: 0,
        addend0: 0.0,
        addend1: 0.0,
        addend2: 0.0,
        bit_depth0: 16,
        bit_depth1: 16,
        bit_depth2: 16,
        rgba: 0,
        signed: 0,
    };
    let legacy_output = crate::J2kCudaEngine::new(&context)
        .j2k_store_rgb16_device(&legacy0, &legacy1, &legacy2, store_job)
        .expect("legacy RGB16 store");
    let fused_output = crate::J2kCudaEngine::new(&context)
        .j2k_store_rgb16_mct_device(
            &fused0,
            &fused1,
            &fused2,
            crate::j2k_decode::CudaJ2kStoreRgb16MctJob {
                store: crate::j2k_decode::CudaJ2kStoreRgb16Job {
                    addend0: addend,
                    addend1: addend,
                    addend2: addend,
                    ..store_job
                },
                irreversible97: 1,
            },
        )
        .expect("fused RGB16 MCT store");

    assert_eq!(legacy_output.execution().kernel_dispatches(), 1);
    assert_eq!(fused_output.execution().kernel_dispatches(), 1);
    let mut legacy_bytes = vec![0u8; 24];
    legacy_output
        .buffer()
        .copy_to_host(&mut legacy_bytes)
        .expect("download legacy RGB16");
    let mut fused_bytes = vec![0u8; 24];
    fused_output
        .buffer()
        .copy_to_host(&mut fused_bytes)
        .expect("download fused RGB16");
    assert_eq!(fused_bytes, legacy_bytes);
}

#[test]
fn j2k_forward_rct_matches_cpu_when_runtime_required() {
    if !cuda_runtime_gate() {
        return;
    }

    let mut plane0 = vec![10.0, 1.0, 0.0, 255.0, 128.0];
    let mut plane1 = vec![20.0, 2.0, 255.0, 0.0, 64.0];
    let mut plane2 = vec![30.0, 3.0, 128.0, 127.0, 32.0];
    let mut expected0 = plane0.clone();
    let mut expected1 = plane1.clone();
    let mut expected2 = plane2.clone();
    for ((r, g), b) in expected0
        .iter_mut()
        .zip(expected1.iter_mut())
        .zip(expected2.iter_mut())
    {
        let r0 = *r;
        let g0 = *g;
        let b0 = *b;
        *r = ((r0 + 2.0_f32 * g0 + b0) * 0.25_f32).floor();
        *g = b0 - g0;
        *b = r0 - g0;
    }

    let context = CudaContext::system_default().expect("CUDA context");
    let execution = crate::J2kCudaEngine::new(&context)
        .j2k_forward_rct(&mut plane0, &mut plane1, &mut plane2)
        .expect("CUDA forward RCT");

    assert_eq!(execution.kernel_dispatches(), 1);
    assert_eq!(plane0, expected0);
    assert_eq!(plane1, expected1);
    assert_eq!(plane2, expected2);
}

#[test]
fn j2k_deinterleave_to_f32_matches_cpu_when_runtime_required() {
    if !cuda_runtime_gate() {
        return;
    }

    let pixels = [0u8, 128, 255, 64, 32, 16];
    let context = CudaContext::system_default().expect("CUDA context");
    let output = crate::J2kCudaEngine::new(&context)
        .j2k_deinterleave_to_f32(&pixels, 2, 3, 8, false)
        .expect("CUDA deinterleave");

    assert_eq!(output.execution().kernel_dispatches(), 1);
    assert_eq!(
        output.components(),
        &[vec![-128.0, -64.0], vec![0.0, -96.0], vec![127.0, -112.0],]
    );
}

#[test]
fn j2k_deinterleave_then_rct_can_stay_resident_when_runtime_required() {
    if !cuda_runtime_gate() {
        return;
    }

    let pixels = [10u8, 20, 30, 40, 50, 60];
    let context = CudaContext::system_default().expect("CUDA context");
    let mut components = crate::J2kCudaEngine::new(&context)
        .j2k_deinterleave_to_f32_resident(&pixels, 2, 3, 8, false)
        .expect("resident CUDA deinterleave");

    assert_eq!(components.num_components(), 3);
    assert_eq!(components.num_pixels(), 2);
    assert_eq!(components.execution().kernel_dispatches(), 1);

    let rct_execution = crate::J2kCudaEngine::new(&context)
        .j2k_forward_rct_resident(&mut components)
        .expect("resident CUDA forward RCT");

    assert_eq!(rct_execution.kernel_dispatches(), 1);
    assert_eq!(
        components
            .download_components()
            .expect("download resident components"),
        vec![vec![-108.0, -78.0], vec![10.0, 10.0], vec![-10.0, -10.0]]
    );
}

#[test]
fn j2k_combined_input_compatibility_wrapper_uses_separate_dispatches_when_runtime_required() {
    if !cuda_runtime_gate() {
        return;
    }

    let pixels = [10u8, 20, 30, 40, 50, 60];
    let context = CudaContext::system_default().expect("CUDA context");
    let engine = crate::J2kCudaEngine::new(&context);
    let mut separate = engine
        .j2k_deinterleave_to_f32_resident(&pixels, 2, 3, 8, false)
        .expect("resident CUDA deinterleave");
    engine
        .j2k_forward_rct_resident(&mut separate)
        .expect("resident CUDA forward RCT");

    let combined = engine
        .j2k_deinterleave_mct_to_f32_resident(&pixels, 2, 8, false, true)
        .expect("combined resident CUDA deinterleave and RCT");

    assert_eq!(combined.execution().kernel_dispatches(), 2);
    assert_eq!(
        combined
            .download_components()
            .expect("download combined resident components"),
        separate
            .download_components()
            .expect("download separate resident components")
    );
}

#[test]
fn j2k_deinterleave_then_ict_can_stay_resident_when_runtime_required() {
    if !cuda_runtime_gate() {
        return;
    }

    let pixels = [10u8, 20, 30, 40, 50, 60];
    let context = CudaContext::system_default().expect("CUDA context");
    let mut components = crate::J2kCudaEngine::new(&context)
        .j2k_deinterleave_to_f32_resident(&pixels, 2, 3, 8, false)
        .expect("resident CUDA deinterleave");

    let ict_execution = crate::J2kCudaEngine::new(&context)
        .j2k_forward_ict_resident(&mut components)
        .expect("resident CUDA forward ICT");

    assert_eq!(ict_execution.kernel_dispatches(), 1);
    let actual = components
        .download_components()
        .expect("download resident components");
    let expected = [[-118.0f32, -88.0], [-108.0, -78.0], [-98.0, -68.0]];
    for idx in 0..2 {
        let r = expected[0][idx];
        let g = expected[1][idx];
        let b = expected[2][idx];
        let expected_y = 0.299 * r + 0.587 * g + 0.114 * b;
        let blue_chroma = -0.16875 * r - 0.33126 * g + 0.5 * b;
        let red_chroma = 0.5 * r - 0.41869 * g - 0.08131 * b;
        assert!((actual[0][idx] - expected_y).abs() < 0.000_1);
        assert!((actual[1][idx] - blue_chroma).abs() < 0.000_1);
        assert!((actual[2][idx] - red_chroma).abs() < 0.000_1);
    }
}

#[test]
fn j2k_resident_deinterleave_can_feed_resident_dwt53_when_runtime_required() {
    if !cuda_runtime_gate() {
        return;
    }

    let pixels = [0u8, 64, 128, 255];
    let context = CudaContext::system_default().expect("CUDA context");
    let components = crate::J2kCudaEngine::new(&context)
        .j2k_deinterleave_to_f32_resident(&pixels, 4, 1, 8, false)
        .expect("resident CUDA deinterleave");
    let host_component = components
        .download_components()
        .expect("download source component")[0]
        .clone();
    let expected = crate::J2kCudaEngine::new(&context)
        .j2k_forward_dwt53(&host_component, 2, 2, 1)
        .expect("host-staged CUDA DWT");

    let resident = crate::J2kCudaEngine::new(&context)
        .j2k_forward_dwt53_resident_component(&components, 0, 2, 2, 1)
        .expect("resident CUDA DWT");

    assert_eq!(resident.levels(), expected.levels());
    assert_eq!(resident.ll_dimensions(), expected.ll_dimensions());
    assert_eq!(resident.execution().copy_kernel_dispatches, 1);
    assert_eq!(
        resident
            .download_transformed()
            .expect("download resident DWT"),
        expected.transformed()
    );
}

#[test]
fn j2k_resident_deinterleave_can_feed_resident_dwt97_when_runtime_required() {
    if !cuda_runtime_gate() {
        return;
    }

    let pixels = [0u8, 64, 128, 255];
    let context = CudaContext::system_default().expect("CUDA context");
    let components = crate::J2kCudaEngine::new(&context)
        .j2k_deinterleave_to_f32_resident(&pixels, 4, 1, 8, false)
        .expect("resident CUDA deinterleave");
    let host_component = components
        .download_components()
        .expect("download source component")[0]
        .clone();
    let expected = crate::J2kCudaEngine::new(&context)
        .j2k_forward_dwt97(&host_component, 2, 2, 1)
        .expect("host-staged CUDA DWT");

    let resident = crate::J2kCudaEngine::new(&context)
        .j2k_forward_dwt97_resident_component(&components, 0, 2, 2, 1)
        .expect("resident CUDA DWT");

    assert_eq!(resident.levels(), expected.levels());
    assert_eq!(resident.ll_dimensions(), expected.ll_dimensions());
    assert_eq!(resident.execution().copy_kernel_dispatches, 1);
    assert_eq!(
        resident
            .download_transformed()
            .expect("download resident DWT"),
        expected.transformed()
    );
}

#[test]
fn j2k_forward_ict_matches_cpu_when_runtime_required() {
    if !cuda_runtime_gate() {
        return;
    }

    let mut plane0 = vec![10.0, 1.0, 0.0, 255.0, 128.0];
    let mut plane1 = vec![20.0, 2.0, 255.0, 0.0, 64.0];
    let mut plane2 = vec![30.0, 3.0, 128.0, 127.0, 32.0];
    let mut expected0 = plane0.clone();
    let mut expected1 = plane1.clone();
    let mut expected2 = plane2.clone();
    for ((r, g), b) in expected0
        .iter_mut()
        .zip(expected1.iter_mut())
        .zip(expected2.iter_mut())
    {
        let r0 = *r;
        let g0 = *g;
        let b0 = *b;
        *r = 0.299 * r0 + 0.587 * g0 + 0.114 * b0;
        *g = -0.16875 * r0 - 0.33126 * g0 + 0.5 * b0;
        *b = 0.5 * r0 - 0.41869 * g0 - 0.08131 * b0;
    }

    let context = CudaContext::system_default().expect("CUDA context");
    let execution = crate::J2kCudaEngine::new(&context)
        .j2k_forward_ict(&mut plane0, &mut plane1, &mut plane2)
        .expect("CUDA forward ICT");

    assert_eq!(execution.kernel_dispatches(), 1);
    for (actual, expected) in plane0.iter().zip(expected0) {
        assert!((*actual - expected).abs() < 0.0001);
    }
    for (actual, expected) in plane1.iter().zip(expected1) {
        assert!((*actual - expected).abs() < 0.0001);
    }
    for (actual, expected) in plane2.iter().zip(expected2) {
        assert!((*actual - expected).abs() < 0.0001);
    }
}

#[test]
fn j2k_forward_dwt53_matches_cpu_when_runtime_required() {
    if !cuda_runtime_gate() {
        return;
    }

    let width = 5usize;
    let height = 3usize;
    let samples: Vec<f32> = (0..width * height)
        .map(|value| {
            let sample = u16::try_from((value * 7 + 3) % 19).expect("sample fits in u16");
            f32::from(sample)
        })
        .collect();
    let expected = cpu_forward_dwt53_buffer(&samples, width, height, 1);

    let context = CudaContext::system_default().expect("CUDA context");
    let output = crate::J2kCudaEngine::new(&context)
        .j2k_forward_dwt53(
            &samples,
            u32::try_from(width).expect("width fits in u32"),
            u32::try_from(height).expect("height fits in u32"),
            1,
        )
        .expect("CUDA forward 5/3 DWT");

    assert_eq!(output.execution().kernel_dispatches(), 2);
    assert_eq!(output.transformed(), expected.as_slice());
    assert_eq!(output.ll_dimensions(), (3, 2));
}

#[test]
fn j2k_forward_dwt97_matches_cpu_when_runtime_required() {
    if !cuda_runtime_gate() {
        return;
    }

    let width = 5usize;
    let height = 3usize;
    let samples: Vec<f32> = (0..width * height)
        .map(|value| {
            let sample = u16::try_from((value * 11 + 5) % 31).expect("sample fits in u16");
            f32::from(sample) - 12.0
        })
        .collect();
    let expected = cpu_forward_dwt97_buffer(&samples, width, height, 1);

    let context = CudaContext::system_default().expect("CUDA context");
    let output = crate::J2kCudaEngine::new(&context)
        .j2k_forward_dwt97(
            &samples,
            u32::try_from(width).expect("width fits in u32"),
            u32::try_from(height).expect("height fits in u32"),
            1,
        )
        .expect("CUDA forward 9/7 DWT");

    assert_eq!(output.execution().kernel_dispatches(), 2);
    for (actual, expected) in output.transformed().iter().zip(expected) {
        assert!((*actual - expected).abs() < 0.001);
    }
    assert_eq!(output.ll_dimensions(), (3, 2));
}

#[test]
fn j2k_quantize_subband_matches_cpu_when_runtime_required() {
    if !cuda_runtime_gate() {
        return;
    }

    let samples = [-3.6f32, -2.5, -0.4, 0.0, 0.49, 1.5, 3.2, 9.9];
    let context = CudaContext::system_default().expect("CUDA context");
    let reversible = crate::J2kCudaEngine::new(&context)
        .j2k_quantize_subband(
            &samples,
            CudaJ2kQuantizeJob {
                step_exponent: 8,
                step_mantissa: 0,
                range_bits: 8,
                reversible: true,
            },
        )
        .expect("CUDA reversible quantize");
    assert_eq!(reversible.execution().kernel_dispatches(), 1);
    assert_eq!(reversible.coefficients(), &[-4, -3, 0, 0, 0, 2, 3, 10]);

    let irreversible = crate::J2kCudaEngine::new(&context)
        .j2k_quantize_subband(
            &samples,
            CudaJ2kQuantizeJob {
                step_exponent: 9,
                step_mantissa: 0,
                range_bits: 8,
                reversible: false,
            },
        )
        .expect("CUDA irreversible quantize");
    assert_eq!(irreversible.execution().kernel_dispatches(), 1);
    // delta = 2^(range_bits - step_exponent) = 2^(8 - 9) = 0.5, so q = sign*floor(|s|/0.5).
    // Matches native QuantStepSize::delta and JPEG 2000 T.800 Annex E.
    assert_eq!(irreversible.coefficients(), &[-7, -5, 0, 0, 0, 3, 6, 19]);
}

#[test]
fn j2k_quantized_coefficients_in_reused_pool_allocations_download_and_encode_when_runtime_required()
{
    if !cuda_runtime_gate() {
        return;
    }

    let samples: Vec<f32> = (0u16..16)
        .map(|value| f32::from(value) * 3.0 - 20.0)
        .collect();
    let context = CudaContext::system_default().expect("CUDA context");
    let sample_buffer = context.upload_f32(&samples).expect("resident samples");
    let region = CudaJ2kQuantizeSubbandRegionJob {
        x0: 1,
        y0: 1,
        width: 2,
        height: 2,
        stride: 4,
        quantization: CudaJ2kQuantizeJob {
            step_exponent: 8,
            step_mantissa: 0,
            range_bits: 8,
            reversible: true,
        },
    };
    let vlc_table0 = [0u16; 2048];
    let vlc_table1 = [0u16; 2048];
    let uvlc_table = vec![0u8; HTJ2K_UVLC_ENCODE_TABLE_BYTES];
    let jobs = [CudaHtj2kEncodeCodeBlockRegionJob {
        coefficient_offset: 0,
        coefficient_stride: 2,
        width: 2,
        height: 2,
        total_bitplanes: 8,
        target_coding_passes: 1,
    }];
    let quantize_and_encode = |pool: &j2k_cuda_runtime::CudaBufferPool| {
        let engine = crate::J2kCudaEngine::new(&context);
        let quantized = engine
            .j2k_quantize_subband_regions_resident(&sample_buffer, &[region], pool)
            .expect("quantize into a pool allocation");
        let coefficients = quantized
            .download_coefficients()
            .expect("download quantized coefficients");
        let encoded = engine
            .encode_htj2k_codeblock_regions_resident(
                quantized.buffer(),
                quantized.coefficient_count(),
                &jobs,
                CudaHtj2kEncodeTables {
                    vlc_table0: &vlc_table0,
                    vlc_table1: &vlc_table1,
                    uvlc_table: &uvlc_table,
                },
            )
            .expect("encode quantized coefficients");
        let blocks: Vec<_> = encoded
            .into_code_blocks()
            .into_iter()
            .map(CudaHtj2kEncodedCodeBlock::into_exact_parts)
            .collect();
        (coefficients, blocks)
    };

    let exact = quantize_and_encode(&context.buffer_pool());
    // The pool hands its one cached allocation, odd-length or oversized, to the
    // 16-byte coefficient request.
    for cached_len in [17, 32] {
        let pool = context.buffer_pool();
        pool.recycle(context.allocate(cached_len).expect("cached allocation"))
            .expect("cache allocation");
        assert_eq!(
            quantize_and_encode(&pool),
            exact,
            "coefficients in a cached {cached_len}-byte allocation"
        );
    }
}

#[test]
fn j2k_quantize_strided_resident_subbands_match_contiguous_when_runtime_required() {
    if !cuda_runtime_gate() {
        return;
    }

    let samples: Vec<f32> = (0u16..12).map(|value| f32::from(value) - 6.0).collect();
    let context = CudaContext::system_default().expect("CUDA context");
    let sample_buffer = context.upload_f32(&samples).expect("resident samples");
    let quantization = CudaJ2kQuantizeJob {
        step_exponent: 8,
        step_mantissa: 0,
        range_bits: 8,
        reversible: true,
    };
    let region = |x0, y0, width, height| CudaJ2kQuantizeSubbandRegionJob {
        x0,
        y0,
        width,
        height,
        stride: 4,
        quantization,
    };
    // Regions are stored back to back in job order; empty regions take no space.
    let resident = crate::J2kCudaEngine::new(&context)
        .j2k_quantize_subband_regions_resident(
            &sample_buffer,
            &[region(1, 1, 2, 2), region(3, 0, 0, 3), region(0, 0, 1, 3)],
            &context.buffer_pool(),
        )
        .expect("resident strided quantize");
    let contiguous = [
        samples[5],
        samples[6],
        samples[9],
        samples[10],
        samples[0],
        samples[4],
        samples[8],
    ];
    let expected = crate::J2kCudaEngine::new(&context)
        .j2k_quantize_subband(&contiguous, quantization)
        .expect("contiguous quantize");

    assert_eq!(resident.coefficient_count(), 7);
    assert_eq!(resident.execution().kernel_dispatches(), 2);
    assert_eq!(
        resident
            .download_coefficients()
            .expect("download resident quantized coefficients"),
        expected.coefficients()
    );
}
