// SPDX-License-Identifier: MIT OR Apache-2.0

use super::super::{
    append_color_payload_to_shared, build_cuda_classic_color_plans_from_referenced_with_profile,
    build_cuda_color_plan_from_bytes_for_device_plan_with_profile,
    build_cuda_htj2k_color_plans_from_referenced_with_profile, host_owners,
    CudaHtj2kColorDecodePlans, Error, NativeColorBatchInput, NativeDecoderContext, PixelFormat,
};

pub(super) fn prepare_native_color_input<'a>(
    input: &NativeColorBatchInput<'a>,
    fmt: PixelFormat,
    native_context: &mut NativeDecoderContext<'a>,
    colors: &Vec<CudaHtj2kColorDecodePlans>,
    shared_payload: &mut Vec<u8>,
) -> Result<Vec<CudaHtj2kColorDecodePlans>, Error> {
    match (input.referenced_plan, input.referenced_classic_plan) {
        (Some(referenced_plan), None) => {
            let mut budget = host_owners::color_batch_budget(
                colors,
                shared_payload,
                None,
                "j2k CUDA referenced exact RGB batch plan owners",
            )?;
            build_cuda_htj2k_color_plans_from_referenced_with_profile(
                input.bytes,
                referenced_plan,
                fmt,
                input.geometry.output_dims(),
                shared_payload,
                &mut budget,
            )
        }
        (None, Some(referenced_plan)) => {
            let mut budget = host_owners::color_batch_budget(
                colors,
                shared_payload,
                None,
                "j2k CUDA referenced classic color batch plan owners",
            )?;
            build_cuda_classic_color_plans_from_referenced_with_profile(
                input.bytes,
                referenced_plan,
                fmt,
                input.geometry.output_dims(),
                shared_payload,
                &mut budget,
            )
        }
        (None, None) => {
            prepare_native_color_from_bytes(input, fmt, native_context, colors, shared_payload)
        }
        (Some(_), Some(_)) => Err(Error::capability_rejected(
            j2k_core::CapabilityRejection::contract_violation(
                "prepared CUDA color input contains conflicting codec plans",
            ),
        )),
    }
}

fn prepare_native_color_from_bytes<'a>(
    input: &NativeColorBatchInput<'a>,
    fmt: PixelFormat,
    native_context: &mut NativeDecoderContext<'a>,
    colors: &Vec<CudaHtj2kColorDecodePlans>,
    shared_payload: &mut Vec<u8>,
) -> Result<Vec<CudaHtj2kColorDecodePlans>, Error> {
    // `j2k` withholds the offset plan of a stream whose header doesn't prove
    // the `f32` reversible transforms exact; an exact operation has no plan
    // from bytes to fall back on.
    let device_plan = input.geometry.request_plan().map_err(|error| {
        if crate::decoder::input_transforms_proven_exact(input.bytes) {
            error
        } else {
            crate::error::reversible_transforms_rejection()
        }
    })?;
    let mut color = build_cuda_color_plan_from_bytes_for_device_plan_with_profile(
        input.bytes,
        fmt,
        device_plan,
        input.settings,
        native_context,
    )?;
    let mut budget = host_owners::color_batch_budget(
        colors,
        shared_payload,
        Some(&color),
        "j2k CUDA exact classic RGB batch plan owners",
    )?;
    append_color_payload_to_shared(&mut color, shared_payload, &mut budget)?;
    let mut one = budget.try_vec_with_capacity(1)?;
    one.push(color);
    Ok(one)
}
