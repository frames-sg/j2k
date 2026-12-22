// SPDX-License-Identifier: MIT OR Apache-2.0

//! Typed grayscale final-store materialization.

use super::{
    cuda_error, cuda_range_storage, pooled_cuda_buffer, Arc, BackendKind, CudaDecodedComponent,
    CudaDeviceBufferRange, CudaExternalDeviceBufferViewMut, CudaHtj2kDecodePlan,
    CudaJ2kStoreGray16Job, CudaJ2kStoreGray16Target, CudaJ2kStoreGray8Job, CudaJ2kStoreGray8Target,
    CudaJ2kStoreGrayI16Target, CudaSurfaceStats, Error, GrayscaleBatchOutput, GrayscaleOwnedBatch,
    GrayscaleSampleConversion, PixelFormat, StoredGrayscaleBatch, Surface, SurfaceResidency,
};

enum GrayStoreTargets<'a> {
    U8(Vec<CudaJ2kStoreGray8Target<'a>>),
    U16(Vec<CudaJ2kStoreGray16Target<'a>>),
    I16(Vec<CudaJ2kStoreGrayI16Target<'a>>),
}

fn gray16_store_job(
    plan: &CudaHtj2kDecodePlan,
    component: &CudaDecodedComponent,
) -> CudaJ2kStoreGray16Job {
    let store = component.store;
    CudaJ2kStoreGray16Job {
        input_width: store.input_rect.x1.saturating_sub(store.input_rect.x0),
        source_x: store.source_x,
        source_y: store.source_y,
        copy_width: store.copy_width,
        copy_height: store.copy_height,
        output_width: store.output_width,
        output_height: store.output_height,
        output_x: store.output_x,
        output_y: store.output_y,
        addend: store.addend,
        bit_depth: u32::from(plan.bit_depth()),
        signed: u32::from(plan.signed()),
    }
}

pub(super) fn store_grayscale_batch(
    context: &j2k_cuda_runtime::CudaContext,
    prepared: &super::preparation::PreparedGrayscaleBatch,
    decoded: &[CudaDecodedComponent],
    fmt: PixelFormat,
    external: Option<&mut CudaExternalDeviceBufferViewMut<'_>>,
    enqueue: bool,
    conversion: GrayscaleSampleConversion,
) -> Result<StoredGrayscaleBatch, Error> {
    let native_samples = matches!(conversion, GrayscaleSampleConversion::Native);
    let components = prepared
        .plans
        .iter()
        .zip(decoded)
        .zip(&prepared.output_indices);
    let targets = match fmt {
        PixelFormat::Gray8 => GrayStoreTargets::U8(
            components
                .map(|((plan, component), &output_index)| {
                    let store = component.store;
                    Ok(CudaJ2kStoreGray8Target {
                        input: pooled_cuda_buffer(&component.buffer)?,
                        output_index,
                        native_samples,
                        job: CudaJ2kStoreGray8Job {
                            input_width: store.input_rect.x1.saturating_sub(store.input_rect.x0),
                            source_x: store.source_x,
                            source_y: store.source_y,
                            copy_width: store.copy_width,
                            copy_height: store.copy_height,
                            output_width: store.output_width,
                            output_height: store.output_height,
                            output_x: store.output_x,
                            output_y: store.output_y,
                            addend: store.addend,
                            bit_depth: u32::from(plan.bit_depth()),
                        },
                    })
                })
                .collect::<Result<_, Error>>()?,
        ),
        PixelFormat::Gray16 => GrayStoreTargets::U16(
            components
                .map(|((plan, component), &output_index)| {
                    Ok(CudaJ2kStoreGray16Target {
                        input: pooled_cuda_buffer(&component.buffer)?,
                        output_index,
                        native_samples,
                        job: gray16_store_job(plan, component),
                    })
                })
                .collect::<Result<_, Error>>()?,
        ),
        PixelFormat::GrayI16 => GrayStoreTargets::I16(
            components
                .map(|((plan, component), &output_index)| {
                    Ok(CudaJ2kStoreGrayI16Target {
                        input: pooled_cuda_buffer(&component.buffer)?,
                        output_index,
                        job: gray16_store_job(plan, component),
                    })
                })
                .collect::<Result<_, Error>>()?,
        ),
        _ => {
            return Err(Error::capability_rejected(
                j2k_core::CapabilityRejection::unsupported_format(
                    super::CUDA_HTJ2K_OUTPUT_FORMAT_UNSUPPORTED,
                ),
            ))
        }
    };
    targets.store(context, &prepared.output_dimensions, fmt, external, enqueue)
}

impl GrayStoreTargets<'_> {
    fn store(
        &self,
        context: &j2k_cuda_runtime::CudaContext,
        dimensions: &[(u32, u32)],
        fmt: PixelFormat,
        external: Option<&mut CudaExternalDeviceBufferViewMut<'_>>,
        enqueue: bool,
    ) -> Result<StoredGrayscaleBatch, Error> {
        let engine = j2k_cuda_j2k_engine::J2kCudaEngine::new(context);
        macro_rules! store {
            ($u8:ident, $u16:ident, $i16:ident $(, $destination:ident)?) => {
                match self {
                    Self::U8(targets) => engine.$u8(targets $(, $destination)?),
                    Self::U16(targets) => engine.$u16(targets $(, $destination)?),
                    Self::I16(targets) => engine.$i16(targets $(, $destination)?),
                }.map_err(cuda_error)
            };
        }
        if let Some(destination) = external {
            // SAFETY: the caller retains decoded coefficient owners and the external
            // allocation through completion, including quarantine on uncertain failure.
            let (ranges, queued) = unsafe {
                store!(
                    j2k_store_gray8_batch_into_external_device_enqueue,
                    j2k_store_gray16_batch_into_external_device_enqueue,
                    j2k_store_grayi16_batch_into_external_device_enqueue,
                    destination
                )?
            };
            let queued = if enqueue {
                Some(queued)
            } else {
                queued.finish().map_err(cuda_error)?;
                None
            };
            return Ok(StoredGrayscaleBatch {
                output: GrayscaleBatchOutput::External(ranges),
                queued,
            });
        }
        let (buffer, ranges, stats, queued) = if enqueue {
            let (buffer, ranges, queued) = store!(
                j2k_store_gray8_batch_contiguous_device_enqueue,
                j2k_store_gray16_batch_contiguous_device_enqueue,
                j2k_store_grayi16_batch_contiguous_device_enqueue
            )?;
            (buffer, ranges, queued.execution(), Some(queued))
        } else {
            let output = store!(
                j2k_store_gray8_batch_contiguous_device,
                j2k_store_gray16_batch_contiguous_device,
                j2k_store_grayi16_batch_contiguous_device
            )?;
            let (buffer, ranges, stats) = output.into_parts();
            (buffer, ranges, stats, None)
        };
        Ok(StoredGrayscaleBatch {
            output: GrayscaleBatchOutput::Owned(owned_batch_from_contiguous(
                dimensions, fmt, buffer, ranges, stats,
            )),
            queued,
        })
    }
}

fn owned_batch_from_contiguous(
    output_dimensions: &[(u32, u32)],
    fmt: PixelFormat,
    buffer: j2k_cuda_runtime::CudaDeviceBuffer,
    ranges: Vec<CudaDeviceBufferRange>,
    stats: j2k_cuda_runtime::CudaExecutionStats,
) -> GrayscaleOwnedBatch {
    let shared = Arc::new(buffer);
    let surfaces = output_dimensions
        .iter()
        .zip(ranges.iter().copied())
        .map(|(&dimensions, range)| Surface {
            backend: BackendKind::Cuda,
            residency: SurfaceResidency::CudaResidentDecode,
            dimensions,
            fmt,
            pitch_bytes: dimensions.0 as usize * fmt.bytes_per_pixel(),
            stats: CudaSurfaceStats {
                total: stats.kernel_dispatches(),
                copy: stats.copy_kernel_dispatches(),
                decode: stats.decode_kernel_dispatches(),
            },
            storage: cuda_range_storage(shared.clone(), range.offset, range.len),
        })
        .collect();
    GrayscaleOwnedBatch {
        surfaces,
        buffer: shared,
        ranges,
    }
}
