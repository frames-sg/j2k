// SPDX-License-Identifier: MIT OR Apache-2.0

//! Per-image metadata validation and retained native plan construction.

use super::super::batch_preparation_error as prepare_error;
use super::super::{
    Arc, BatchAlpha, BatchCodecRoute, BatchColor, BatchDecodeOptions, BatchErrorStage,
    BatchExecutionShape, BatchGroupInfo, BatchItemError, BatchWaveletTransform, BatchWorker,
    Colorspace, CompressedTransferSyntax, CpuExecution, DeviceDecodePlan, EncodedImage, J2kError,
    J2kSupportInfo, NativeSampleType, NonRepresentableReason, PreparationDepth, PrepareImageResult,
    PreparedClassicPlan, PreparedCodecPlan, PreparedHtj2kPlan, PreparedImage, PreparedImageInner,
};
use crate::J2kDecodeControl;

/// Prepare one input. With a control, every native parse and plan build runs
/// within its working allowance beside `live_bytes` of plans the call already
/// retains, stops at cooperative checkpoints, and the planned output obeys
/// its output limit.
pub(super) fn prepare_image(
    input: EncodedImage,
    source_index: usize,
    options: BatchDecodeOptions,
    worker: &mut BatchWorker,
    control: Option<&J2kDecodeControl>,
    live_bytes: usize,
) -> PrepareImageResult {
    // Parse with the caller's settings, as the native image below parses:
    // a lenient batch then plans from the metadata its decode recovers.
    let (parsed, codestream_range) =
        crate::parse::parse_batch_image(&input.bytes, options.settings, control, live_bytes)
            .map_err(prepare_error)?;
    let support = parsed.into_support_info();
    let plan = DeviceDecodePlan::for_image(support.info.dimensions, input.request.device_request())
        .map_err(|source| BatchItemError::Codec {
            stage: BatchErrorStage::Prepare,
            source: Arc::new(source),
        })?;
    // Classified now, before the native image is parsed; the dimensions are
    // set below, on the grid the decode writes.
    let mut info = batch_group_info(&support, plan.output_dims(), options)?;
    // Check the main-header ladder here. Plan construction checks tile
    // overrides and transform exactness on the same parsed tile headers.
    let native_image = native_image_at_scale(&input, options, plan.scale(), control, live_bytes)
        .map_err(prepare_error)?;
    // Size reduced outputs on the reference grid, now that the image's origin
    // is known: an origin that is not a multiple of the scale narrows them.
    let plan = DeviceDecodePlan::for_reference_grid(
        crate::J2kReferenceGrid::of_native(&native_image, support.info.dimensions),
        input.request.device_request(),
    )
    .map_err(|source| BatchItemError::Codec {
        stage: BatchErrorStage::Prepare,
        source: Arc::new(source),
    })?;
    info.dimensions = plan.output_dims();
    check_planned_output(&info, control)?;
    let used_lenient_metadata_recovery = native_image.used_lenient_metadata_recovery();
    // The planned alpha must be the alpha the native decode writes.
    if (info.alpha != BatchAlpha::None) != native_image.has_alpha() {
        return Err(nonrepresentable(NonRepresentableReason::UnsupportedColor));
    }
    let codec_plan = match info.route {
        BatchCodecRoute::Classic => prepare_classic_offset_plan(
            &native_image,
            &info,
            plan.output_rect(),
            worker,
            live_bytes,
            control,
        )?
        .map_or(PreparedCodecPlan::MetadataOnly, PreparedCodecPlan::Classic),
        BatchCodecRoute::Htj2k => prepare_htj2k_offset_plan(
            &native_image,
            &info,
            plan.output_rect(),
            worker,
            live_bytes,
            control,
        )?
        .map_or(PreparedCodecPlan::MetadataOnly, PreparedCodecPlan::Htj2k),
    };
    reconcile_codec_plan_metadata(&mut info, &codec_plan)?;
    let region_streams_rows = native_image.region_decode_streams_rows();
    let cpu_execution = choose_cpu_execution(
        &codec_plan,
        &info,
        region_streams_rows,
        options.planned_decode_bound(planned_decode_bound()),
        true,
    );
    let preparation_depth = codec_plan.preparation_depth();
    let execution_shape = batch_execution_shape(&support, plan, preparation_depth);
    let reference_grid = crate::J2kReferenceGrid::of_native(&native_image, support.info.dimensions);
    let image = PreparedImage {
        inner: Arc::new(PreparedImageInner {
            bytes: input.bytes,
            request: input.request,
            source_index,
            decode_settings: options.settings,
            used_lenient_metadata_recovery,
            reference_grid,
            support: Arc::new(support),
            plan,
            codestream_range,
            codec_plan,
            region_streams_rows,
        }),
        cpu_execution,
    };
    Ok((image, info, execution_shape))
}

/// Reject a planned output that holds no samples, or more than a control's
/// output limit. When every component shares one sampling, a region between
/// two of its samples holds none.
fn check_planned_output(
    info: &BatchGroupInfo,
    control: Option<&J2kDecodeControl>,
) -> Result<(), BatchItemError> {
    if info.dimensions.0 == 0 || info.dimensions.1 == 0 {
        return Err(super::super::batch_preparation_error(
            J2kError::Unsupported(j2k_core::Unsupported {
                what: "region has no samples at the requested reduction",
            }),
        ));
    }
    if let Some(control) = control {
        control
            .check_output(info.output_bytes(1).unwrap_or(usize::MAX))
            .map_err(prepare_error)?;
    }
    Ok(())
}

/// Reapply session admission without reparsing or changing the retained codec plan.
pub(in crate::owned_batch) fn cpu_execution_for(
    image: &PreparedImage,
    info: &BatchGroupInfo,
    options: BatchDecodeOptions,
) -> CpuExecution {
    choose_cpu_execution(
        image.codec_plan(),
        info,
        image.inner.region_streams_rows,
        options.planned_decode_bound(planned_decode_bound()),
        true,
    )
}

/// Choose the CPU execution from the planned working memory, before any
/// decode work, with the same accounting the offset plan's execution
/// enforces.
///
/// A Gray8 or RGB8 image whose planned execution exceeds
/// [`STREAM_ABOVE_PLANNED_BYTES`] streams its rows when the region decode
/// can stream them (`region_streams_rows`): the offset plan holds
/// whole-image f32 planes and coefficients (about 14 times the 8-bit
/// output), which every image in flight kept until its decode ended, while
/// the streamed route holds a band of rows. While its plan fits the
/// per-decode bound, the image keeps it for decoding alone in a Gray8 group
/// ([`CpuExecution::StreamedRowsOrPlan`]). Other outputs keep their offset
/// plan unless its serial execution exceeds the per-decode bound: a 16-bit
/// Gray or RGB image whose rows stream then streams them, and any other
/// image is rejected, as are images whose region decode would hand over
/// whole component planes instead of rows. The claim of an offset plan is
/// its parallel peak.
pub(in crate::owned_batch) fn choose_cpu_execution(
    codec_plan: &PreparedCodecPlan,
    info: &BatchGroupInfo,
    region_streams_rows: bool,
    decode_bound: usize,
    allow_native_output: bool,
) -> CpuExecution {
    if matches!(codec_plan, PreparedCodecPlan::MetadataOnly) {
        return CpuExecution::ComponentPlanes;
    }
    let planned = |parallel| {
        if allow_native_output && info.supports_prepared_native_output() {
            let native = match codec_plan {
                PreparedCodecPlan::Classic(plan) => {
                    j2k_native::referenced_classic_native_output_execution_bytes(
                        plan.cpu_plan(),
                        info.signed,
                        parallel,
                    )?
                }
                PreparedCodecPlan::Htj2k(plan) => {
                    j2k_native::referenced_htj2k_native_output_execution_bytes(
                        plan.cpu_plan(),
                        info.signed,
                        parallel,
                    )?
                }
                PreparedCodecPlan::MetadataOnly => None,
            };
            if let Some(bytes) = native {
                return Ok(bytes);
            }
        }
        match codec_plan {
            PreparedCodecPlan::Classic(plan) => {
                j2k_native::referenced_classic_plan_execution_bytes(plan.cpu_plan(), parallel)
            }
            PreparedCodecPlan::Htj2k(plan) => {
                j2k_native::referenced_htj2k_plan_execution_bytes(plan.cpu_plan(), parallel)
            }
            PreparedCodecPlan::MetadataOnly => Ok(0),
        }
    };
    let streams_rows = region_streams_rows && has_streamed_output(info);
    // Only 8-bit outputs stream by preference, where the streamed route is
    // measured to be the better one; 16-bit outputs stream only in place of
    // a plan the bound refuses.
    let prefers_streaming = streams_rows && info.sample_type == NativeSampleType::U8;
    let exceeds_bound = if streams_rows {
        CpuExecution::StreamedRows
    } else {
        CpuExecution::ExceedsDecodeBound
    };
    match (planned(false), planned(true)) {
        (
            Err(j2k_native::DecodeError::Validation(j2k_native::ValidationError::ImageTooLarge)),
            _,
        ) => exceeds_bound,
        (Ok(serial), _) if serial > decode_bound => exceeds_bound,
        (Ok(_), Ok(bytes)) if !prefers_streaming || bytes <= stream_above_planned_bytes() => {
            CpuExecution::OffsetPlan { bytes }
        }
        (Ok(_), Ok(bytes)) => CpuExecution::StreamedRowsOrPlan { bytes },
        // An 8-bit plan that fits only serially streams.
        (Ok(_), _) if prefers_streaming => CpuExecution::StreamedRows,
        // Any other plan that fits only serially, or a malformed plan, keeps
        // the worst-case claim and reports any error from execution.
        _ => CpuExecution::OffsetPlan {
            bytes: crate::batch::allocation::GENERIC_WORKER_CLAIM_BYTES,
        },
    }
}

/// Gray and RGB outputs of every sample type have a streamed route: the
/// region decode hands over finished rows of components where the image lets
/// it (see `j2k_native::Image::region_decode_streams_rows`), each sample
/// converted as the planned route converts it. RGBA outputs keep the bound:
/// their alpha needs a channel-definition box, which keeps the region decode
/// on whole component planes.
fn has_streamed_output(info: &BatchGroupInfo) -> bool {
    matches!(
        info.sample_type,
        NativeSampleType::U8 | NativeSampleType::U16 | NativeSampleType::I16
    ) && matches!(info.color, BatchColor::Gray | BatchColor::Rgb)
}

/// Planned offset-plan execution above which Gray8/RGB8 images stream
/// their rows (see [`choose_cpu_execution`]). Smaller images keep their
/// parse-free plan, whose working memory is negligible at that size.
pub(super) const STREAM_ABOVE_PLANNED_BYTES: usize = 4 << 20;

#[cfg(test)]
std::thread_local! {
    /// Test-only lower bound for [`choose_cpu_execution`] on this thread.
    pub(super) static PLANNED_DECODE_BOUND: core::cell::Cell<Option<usize>> =
        const { core::cell::Cell::new(None) };
    /// Test-only streaming threshold for [`choose_cpu_execution`] on this
    /// thread.
    pub(super) static STREAM_ABOVE_OVERRIDE: core::cell::Cell<Option<usize>> =
        const { core::cell::Cell::new(None) };
}

fn stream_above_planned_bytes() -> usize {
    #[cfg(test)]
    if let Some(bytes) = STREAM_ABOVE_OVERRIDE.with(core::cell::Cell::get) {
        return bytes;
    }
    STREAM_ABOVE_PLANNED_BYTES
}

/// The per-decode bound planned executions are held to. Native planning
/// already fails above the default, so this only lowers it in tests.
fn planned_decode_bound() -> usize {
    #[cfg(test)]
    if let Some(bound) = PLANNED_DECODE_BOUND.with(core::cell::Cell::get) {
        return bound;
    }
    j2k_native::DEFAULT_MAX_DECODE_BYTES
}

pub(super) fn batch_execution_shape(
    support: &J2kSupportInfo,
    plan: DeviceDecodePlan,
    preparation_depth: PreparationDepth,
) -> BatchExecutionShape {
    let source_rect = plan.source_rect();
    BatchExecutionShape {
        source_dimensions: plan.source_dims(),
        source_rect_dimensions: (source_rect.w, source_rect.h),
        scale: plan.scale(),
        tile_layout: support.info.tile_layout,
        resolution_levels: support.info.resolution_levels,
        preparation_depth,
    }
}

fn exceeds_tile_resolution_ladder(error: &j2k_native::DecodeError) -> bool {
    // This describes an invalid request, not a limitation of the optimized plan.
    matches!(
        error,
        j2k_native::DecodeError::Decoding(j2k_native::DecodingError::UnsupportedFeature(
            "tile coding style has fewer levels than the requested reduction"
        ))
    )
}

pub(in crate::owned_batch) fn prepare_classic_offset_plan(
    image: &j2k_native::Image<'_>,
    info: &BatchGroupInfo,
    output: j2k_core::Rect,
    worker: &mut BatchWorker,
    retained_bytes: usize,
    control: Option<&J2kDecodeControl>,
) -> Result<Option<PreparedClassicPlan>, BatchItemError> {
    if info.route != BatchCodecRoute::Classic
        || !matches!(
            info.color,
            BatchColor::Gray | BatchColor::Rgb | BatchColor::Rgba
        )
    {
        return Ok(None);
    }
    let (native_control, copy_baseline) = plan_controls(control, retained_bytes)?;
    match worker.build_prepared_classic_plan(
        image,
        (output.x, output.y, output.w, output.h),
        native_control,
    ) {
        Ok(plan) => window_copy_baseline(image, worker, copy_baseline)
            .and_then(|bytes| PreparedClassicPlan::from_native(plan, bytes))
            .map(Some)
            .map_err(|source| plan_error(source, control)),
        Err(
            source @ j2k_native::DecodeError::Decoding(
                j2k_native::DecodingError::DirectPlanUnsupported(_)
                | j2k_native::DecodingError::UnsupportedFeature(_),
            ),
        ) if !exceeds_tile_resolution_ladder(&source) => Ok(None),
        // A partial codestream lacks packets this plan reads; the decode that
        // needs them reports it, and other requests need no plan.
        Err(j2k_native::DecodeError::Decoding(j2k_native::DecodingError::IncompleteCodestream)) => {
            Ok(None)
        }
        Err(source) => Err(plan_error(source, control)),
    }
}

pub(in crate::owned_batch) fn prepare_htj2k_offset_plan(
    image: &j2k_native::Image<'_>,
    info: &BatchGroupInfo,
    output: j2k_core::Rect,
    worker: &mut BatchWorker,
    retained_bytes: usize,
    control: Option<&J2kDecodeControl>,
) -> Result<Option<PreparedHtj2kPlan>, BatchItemError> {
    if info.route != BatchCodecRoute::Htj2k
        || !matches!(
            info.color,
            BatchColor::Gray | BatchColor::Rgb | BatchColor::Rgba
        )
    {
        return Ok(None);
    }
    let (native_control, copy_baseline) = plan_controls(control, retained_bytes)?;
    match worker.build_prepared_htj2k_plan(
        image,
        (output.x, output.y, output.w, output.h),
        native_control,
    ) {
        Ok(plan) => window_copy_baseline(image, worker, copy_baseline)
            .and_then(|bytes| PreparedHtj2kPlan::from_native(plan, bytes))
            .map(Some)
            .map_err(|source| plan_error(source, control)),
        Err(source)
            if matches!(
                source.classify(),
                j2k_native::DecodeErrorClass::Unsupported { .. }
            ) && !exceeds_tile_resolution_ladder(&source) =>
        {
            Ok(None)
        }
        // A partial codestream lacks packets this plan reads; the decode that
        // needs them reports it, and other requests need no plan.
        Err(j2k_native::DecodeError::Decoding(j2k_native::DecodingError::IncompleteCodestream)) => {
            Ok(None)
        }
        Err(source) => Err(plan_error(source, control)),
    }
}

/// The native image of a scaled request, parsed within a control's working
/// allowance beside `live_bytes` when there is one.
fn native_image_at_scale<'a>(
    input: &'a EncodedImage,
    options: BatchDecodeOptions,
    scale: j2k_core::Downscale,
    control: Option<&J2kDecodeControl>,
    live_bytes: usize,
) -> Result<j2k_native::Image<'a>, J2kError> {
    let Some(control) = control else {
        return crate::backend::image_at_scale(&input.bytes, options.settings, scale);
    };
    let levels = u8::try_from(scale.denominator().trailing_zeros())
        .map_err(|_| J2kError::internal_backend("downscale level count overflow"))?;
    crate::backend::image_for_operation(
        &input.bytes,
        options.settings,
        levels,
        live_bytes,
        Some(control),
    )
}

/// The native policy a plan build runs under, and the baseline its region
/// copy is checked against: beside `retained_bytes` of live owners, and
/// within a control's working allowance when there is one.
fn plan_controls(
    control: Option<&J2kDecodeControl>,
    retained_bytes: usize,
) -> Result<(j2k_native::DecodeOperationControl, usize), BatchItemError> {
    let Some(control) = control else {
        return Ok((
            j2k_native::DecodeOperationControl::default(),
            retained_bytes,
        ));
    };
    let native = control
        .to_native()
        .beside_retained_bytes(retained_bytes)
        .map_err(|source| plan_error(source, Some(control)))?;
    Ok((
        native,
        retained_bytes.saturating_add(control.working_baseline()),
    ))
}

fn plan_error(
    source: j2k_native::DecodeError,
    control: Option<&J2kDecodeControl>,
) -> BatchItemError {
    let source = match control {
        None => J2kError::from_native_decode_error(source),
        Some(control) => control.native_error(source),
    };
    BatchItemError::Codec {
        stage: BatchErrorStage::Prepare,
        source: Arc::new(source),
    }
}

fn window_copy_baseline(
    image: &j2k_native::Image<'_>,
    worker: &mut BatchWorker,
    retained_bytes: usize,
) -> j2k_native::Result<usize> {
    Ok(retained_bytes
        .saturating_add(image.retained_allocation_bytes()?)
        .saturating_add(worker.retained_native_workspace_bytes()?))
}

pub(in crate::owned_batch) fn batch_group_info(
    support: &J2kSupportInfo,
    dimensions: (u32, u32),
    options: BatchDecodeOptions,
) -> Result<BatchGroupInfo, BatchItemError> {
    let file = support.file_metadata.as_ref().map(|metadata| {
        let mapped = metadata.has_palette
            || metadata.has_component_mapping
            || metadata.palette.is_some()
            || !metadata.component_mappings.is_empty()
            || metadata.has_icc_profile();
        file_channels(mapped, metadata.channel_definitions.iter().copied())
    });
    group_for_layout(
        &support.info,
        support.transfer_syntax,
        support.payload_kind,
        support.components.iter().copied(),
        file,
        dimensions,
        options,
    )
}

impl BatchGroupInfo {
    pub(crate) fn for_decoder(
        info: &j2k_core::Info,
        syntax: CompressedTransferSyntax,
        kind: j2k_core::CompressedPayloadKind,
        components: impl Iterator<Item = crate::J2kComponentInfo>,
        file: Option<j2k_native::Jp2OutputMetadata<'_>>,
        settings: crate::DecodeSettings,
    ) -> Result<Self, BatchItemError> {
        let file = file.map(|metadata| {
            file_channels(
                metadata.has_mapping_or_profile(),
                metadata
                    .channel_definitions()
                    .map(crate::parse::channel_definition_from_native),
            )
        });
        group_for_layout(
            info,
            syntax,
            kind,
            components,
            file,
            info.dimensions,
            BatchDecodeOptions {
                settings,
                ..BatchDecodeOptions::default()
            },
        )
    }
}

fn group_for_layout(
    info: &j2k_core::Info,
    transfer_syntax: CompressedTransferSyntax,
    payload_kind: j2k_core::CompressedPayloadKind,
    mut components: impl Iterator<Item = crate::J2kComponentInfo>,
    file: Option<FileChannels>,
    dimensions: (u32, u32),
    options: BatchDecodeOptions,
) -> Result<BatchGroupInfo, BatchItemError> {
    let Some(first) = components.next() else {
        return Err(nonrepresentable(
            NonRepresentableReason::UnsupportedComponentCount,
        ));
    };
    let mut mixed_signedness = false;
    for component in components {
        if component.bit_depth != first.bit_depth {
            return Err(nonrepresentable(NonRepresentableReason::MixedPrecision));
        }
        mixed_signedness |= component.signed != first.signed;
    }
    if mixed_signedness {
        return Err(nonrepresentable(NonRepresentableReason::MixedSignedness));
    }
    // When components use different sampling, decode replicates the
    // subsampled ones onto the reference grid, as single-image decode does.
    // When they all share one sampling other than (1, 1), decode writes the
    // grid they lie on, and `dimensions` and the planned rectangles are on
    // that grid. Offset plans reject both, so such images retain metadata
    // only and never share an execution group with unit-sampled images.
    if first.bit_depth > 16 {
        return Err(nonrepresentable(
            NonRepresentableReason::PrecisionAboveSixteen,
        ));
    }

    let (color, alpha) = representable_batch_color(info, file, options.settings)?;
    let sample_type = if first.signed {
        NativeSampleType::I16
    } else if first.bit_depth <= 8 {
        NativeSampleType::U8
    } else {
        NativeSampleType::U16
    };
    let (route, transform) = match transfer_syntax {
        CompressedTransferSyntax::Jpeg2000Lossless => (
            BatchCodecRoute::Classic,
            BatchWaveletTransform::Reversible53,
        ),
        CompressedTransferSyntax::Jpeg2000Lossy => (
            BatchCodecRoute::Classic,
            BatchWaveletTransform::Irreversible97,
        ),
        CompressedTransferSyntax::HtJpeg2000Lossless => {
            (BatchCodecRoute::Htj2k, BatchWaveletTransform::Reversible53)
        }
        CompressedTransferSyntax::HtJpeg2000Lossy => (
            BatchCodecRoute::Htj2k,
            BatchWaveletTransform::Irreversible97,
        ),
        _ => return Err(nonrepresentable(NonRepresentableReason::UnsupportedColor)),
    };

    Ok(BatchGroupInfo {
        dimensions,
        color,
        alpha,
        precision: first.bit_depth,
        signed: first.signed,
        sample_type,
        layout: options.layout,
        colorspace: info.colorspace,
        route,
        transform,
        transfer_syntax,
        payload_kind,
    })
}

pub(in crate::owned_batch) fn reconcile_codec_plan_metadata(
    info: &mut BatchGroupInfo,
    codec_plan: &PreparedCodecPlan,
) -> Result<(), BatchItemError> {
    let (route, transform) = match codec_plan {
        PreparedCodecPlan::MetadataOnly => return Ok(()),
        PreparedCodecPlan::Classic(plan) => {
            (BatchCodecRoute::Classic, plan.uniform_wavelet_transform())
        }
        PreparedCodecPlan::Htj2k(plan) => {
            (BatchCodecRoute::Htj2k, plan.uniform_wavelet_transform())
        }
    };
    let transform =
        transform.ok_or_else(|| nonrepresentable(NonRepresentableReason::MixedWaveletTransform))?;
    let transform = match transform {
        j2k_native::J2kWaveletTransform::Reversible53 => BatchWaveletTransform::Reversible53,
        j2k_native::J2kWaveletTransform::Irreversible97 => BatchWaveletTransform::Irreversible97,
    };
    info.route = route;
    info.transform = transform;
    info.transfer_syntax = match (route, transform) {
        (BatchCodecRoute::Classic, BatchWaveletTransform::Reversible53) => {
            CompressedTransferSyntax::Jpeg2000Lossless
        }
        (BatchCodecRoute::Classic, BatchWaveletTransform::Irreversible97) => {
            CompressedTransferSyntax::Jpeg2000Lossy
        }
        (BatchCodecRoute::Htj2k, BatchWaveletTransform::Reversible53) => {
            CompressedTransferSyntax::HtJpeg2000Lossless
        }
        (BatchCodecRoute::Htj2k, BatchWaveletTransform::Irreversible97) => {
            CompressedTransferSyntax::HtJpeg2000Lossy
        }
    };
    Ok(())
}

#[derive(Clone, Copy)]
enum FileChannels {
    Mapped,
    Implicit,
    Rgb,
    Rgba(BatchAlpha),
    Other,
}

fn file_channels(
    mapped: bool,
    mut definitions: impl ExactSizeIterator<Item = crate::J2kChannelDefinition> + DoubleEndedIterator,
) -> FileChannels {
    if mapped {
        return FileChannels::Mapped;
    }
    let alpha = match definitions.len() {
        0 => return FileChannels::Implicit,
        3 => None,
        4 => definitions.next_back(),
        _ => return FileChannels::Other,
    };
    if !definitions.enumerate().all(|(index, definition)| {
        definition.channel_index == u16::try_from(index).unwrap_or(u16::MAX)
            && definition.channel_type == crate::J2kChannelType::Color
            && definition.association
                == crate::J2kChannelAssociation::Color {
                    index: u16::try_from(index + 1).unwrap_or(u16::MAX),
                }
    }) {
        return FileChannels::Other;
    }
    let Some(alpha) = alpha else {
        return FileChannels::Rgb;
    };
    if alpha.channel_index != 3 || alpha.association != crate::J2kChannelAssociation::WholeImage {
        return FileChannels::Other;
    }
    match alpha.channel_type {
        crate::J2kChannelType::Opacity => FileChannels::Rgba(BatchAlpha::Straight),
        crate::J2kChannelType::PremultipliedOpacity => {
            FileChannels::Rgba(BatchAlpha::Premultiplied)
        }
        _ => FileChannels::Other,
    }
}

fn representable_batch_color(
    info: &j2k_core::Info,
    file: Option<FileChannels>,
    settings: crate::DecodeSettings,
) -> Result<(BatchColor, BatchAlpha), BatchItemError> {
    if matches!(file, Some(FileChannels::Mapped)) || info.colorspace == Colorspace::IccTagged {
        return Err(nonrepresentable(NonRepresentableReason::UnsupportedColor));
    }

    match (info.components, info.colorspace) {
        (1, Colorspace::Grayscale | Colorspace::SGray) => Ok((BatchColor::Gray, BatchAlpha::None)),
        (3, Colorspace::Rgb | Colorspace::SRgb | Colorspace::Rct | Colorspace::Ict)
            if matches!(
                file,
                None | Some(FileChannels::Implicit | FileChannels::Rgb)
            ) =>
        {
            Ok((BatchColor::Rgb, BatchAlpha::None))
        }
        (4, Colorspace::Rgb | Colorspace::SRgb | Colorspace::Rct | Colorspace::Ict) => match file {
            Some(FileChannels::Rgba(alpha)) => Ok((BatchColor::Rgba, alpha)),
            // A lenient decoder infers straight alpha only for a file without CDEF.
            Some(FileChannels::Implicit) if settings.lenient_tolerance_enabled() => {
                Ok((BatchColor::Rgba, BatchAlpha::Straight))
            }
            _ => Err(nonrepresentable(NonRepresentableReason::UnsupportedColor)),
        },
        (1 | 3 | 4, _) => Err(nonrepresentable(NonRepresentableReason::UnsupportedColor)),
        _ => Err(nonrepresentable(
            NonRepresentableReason::UnsupportedComponentCount,
        )),
    }
}

fn nonrepresentable(reason: NonRepresentableReason) -> BatchItemError {
    BatchItemError::NonRepresentableBatchOutput { reason }
}
