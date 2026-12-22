// SPDX-License-Identifier: MIT OR Apache-2.0

//! Decode into fresh private Metal storage, then transfer its sole owner to DLPack.

use std::{ffi::c_void, sync::Mutex};

use j2k::{
    BatchDecodeOptions, BatchGroupInfo, NativeSampleType, PreparedBatch, PreparedBatchGroup,
    PreparedDeviceOperationGroup, PreparedImageOperation,
};
use j2k_metal::{
    MetalBatchDecoder, MetalBatchGroupCompletion, MetalBatchGroupError,
    SubmittedMetalGroupDecodeInto,
};
use j2k_metal_support::{checked_private_buffer, MetalImageDestination, MetalImageLayout};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::MTLBuffer;
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};

use crate::{
    decode::{shape, Decoded, GroupMeta, MaterializedGroup},
    owned_items,
    tensor::{DType, Samples, Tensor},
    value_error,
};

pub(crate) struct MetalSamples {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    len: usize,
}

#[expect(
    clippy::non_send_fields_in_send_ty,
    reason = "Metal permits retain/release of the MTLBuffer on any thread, and this owner never touches its contents"
)]
// SAFETY: Metal permits retain/release on any thread. This owner never accesses
// sample contents, and it is constructed only after codec work has completed.
// Once exported, only the DLPack consumer may access the allocation.
unsafe impl Send for MetalSamples {}

impl MetalSamples {
    pub fn pointer(&self) -> *mut c_void {
        // kDLMetal stores the MTLBuffer object, not a CPU contents pointer.
        Retained::as_ptr(&self.buffer).cast::<c_void>().cast_mut()
    }

    pub fn len(&self) -> usize {
        self.len
    }
}

pub(crate) struct MetalDecoder {
    decoder: Mutex<MetalBatchDecoder>,
}

struct MetalGroupOwner<'g> {
    info: &'g BatchGroupInfo,
    source_indices: &'g [usize],
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    layout: MetalImageLayout,
    dtype: DType,
}

impl MetalDecoder {
    pub fn new(options: BatchDecodeOptions) -> PyResult<Self> {
        // Apple Silicon exposes one integrated GPU; its system-default Metal
        // device is the sole PyTorch MPS device (DLPack device index zero).
        Ok(Self {
            decoder: Mutex::new(
                MetalBatchDecoder::system_default_with_options(options).map_err(value_error)?,
            ),
        })
    }

    pub fn decode(&self, prepared: &PreparedBatch) -> PyResult<Decoded> {
        let decoded = Decoded {
            errors: prepared
                .errors()
                .iter()
                .map(|e| (e.index, e.source.to_string()))
                .collect(),
            ..Decoded::default()
        };
        let mut decoder = self
            .decoder
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Metal decoder is poisoned"))?;
        decode_groups(
            &mut decoder,
            prepared.groups(),
            decoded,
            PreparedBatchGroup::info,
            PreparedBatchGroup::source_indices,
            |_| Ok(()),
            MetalBatchDecoder::submit_prepared_groups_into,
        )
    }

    /// Decode exact region/reduction operations. Indices in the result refer
    /// to positions in `operations`.
    pub fn decode_operations(
        &self,
        operations: &[PreparedImageOperation<'_>],
        options: BatchDecodeOptions,
    ) -> PyResult<Decoded> {
        let prepared = j2k::prepare_device_operations(operations, options).map_err(value_error)?;
        let decoded = Decoded {
            errors: prepared
                .errors()
                .iter()
                .map(|e| (e.index, e.source.to_string()))
                .collect(),
            ..Decoded::default()
        };
        let mut decoder = self
            .decoder
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Metal decoder is poisoned"))?;
        decode_groups(
            &mut decoder,
            prepared.groups(),
            decoded,
            PreparedDeviceOperationGroup::info,
            PreparedDeviceOperationGroup::source_indices,
            |group| group.check_cancelled().map_err(value_error),
            MetalBatchDecoder::submit_operation_groups_into,
        )
    }
}

fn decode_groups<'g, G>(
    decoder: &mut MetalBatchDecoder,
    groups: &'g [G],
    mut decoded: Decoded,
    info: impl Copy + Fn(&'g G) -> &'g BatchGroupInfo,
    source_indices: impl Copy + Fn(&'g G) -> &'g [usize],
    preflight: impl Copy + Fn(&G) -> PyResult<()>,
    submit: impl FnOnce(
        &mut MetalBatchDecoder,
        Vec<(&'g G, MetalImageDestination)>,
    ) -> Result<
        Vec<Result<SubmittedMetalGroupDecodeInto, MetalBatchGroupError>>,
        j2k_metal::Error,
    >,
) -> PyResult<Decoded> {
    let mut owners = crate::owned_capacity(groups.len())?;
    let mut targets = crate::owned_capacity(groups.len())?;
    for group in groups {
        let prepared = preflight(group)
            .and_then(|()| prepare_group(decoder, info(group), source_indices(group)));
        match prepared {
            Ok((owner, destination)) => {
                owners.push(Ok(owner));
                targets.push((group, destination));
            }
            Err(error) => owners.push(Err(error)),
        }
    }

    let successful_count = targets.len();
    let submitted = if targets.is_empty() {
        Vec::new()
    } else {
        submit(decoder, targets).map_err(value_error)?
    };
    if submitted.len() != successful_count {
        // Dropping every returned guard safely retires any committed work.
        drop(submitted);
        return Err(PyRuntimeError::new_err(
            "Metal multi-group submission returned the wrong result count",
        ));
    }

    let mut submitted = submitted.into_iter();
    for (group, owner) in groups.iter().zip(owners) {
        let output = match owner {
            Err(error) => Err(error),
            Ok(owner) => match submitted.next().ok_or_else(|| {
                PyRuntimeError::new_err("Metal multi-group submission omitted a result")
            })? {
                Ok(submission) => submission
                    .wait()
                    .map_err(value_error)
                    .and_then(|completion| owner.materialize(completion)),
                Err(error) => {
                    let (_, source) = error.into_parts();
                    Err(value_error(source))
                }
            },
        };
        push_group(&mut decoded, output, source_indices(group))?;
    }
    Ok(decoded)
}

fn push_group(
    decoded: &mut Decoded,
    output: PyResult<MaterializedGroup>,
    source_indices: &[usize],
) -> PyResult<()> {
    match output {
        Ok(output) => decoded.groups.push(output),
        Err(error) => decoded.group_errors.push((
            owned_items(source_indices.iter().copied())?,
            error.to_string(),
        )),
    }
    Ok(())
}

fn prepare_group<'g>(
    decoder: &MetalBatchDecoder,
    info: &'g BatchGroupInfo,
    source_indices: &'g [usize],
) -> PyResult<(MetalGroupOwner<'g>, MetalImageDestination)> {
    let image_count = source_indices.len();
    let dtype = match info.sample_type {
        NativeSampleType::U8 => DType::U8,
        NativeSampleType::U16 => DType::U16,
        NativeSampleType::I16 => DType::I16,
        _ => return Err(PyValueError::new_err("unsupported Metal tensor dtype")),
    };
    let format = info
        .native_pixel_format()
        .ok_or_else(|| PyValueError::new_err("unsupported Metal pixel format"))?;
    let row_bytes = (info.dimensions.0 as usize)
        .checked_mul(format.bytes_per_pixel())
        .ok_or_else(|| PyValueError::new_err("Metal row size overflow"))?;
    let image_bytes = row_bytes
        .checked_mul(info.dimensions.1 as usize)
        .ok_or_else(|| PyValueError::new_err("Metal image size overflow"))?;
    // The group starts at offset zero and is densely packed in either layout.
    // No external buffers, suballocations, or nonzero DLPack offsets are accepted.
    let layout = MetalImageLayout::new_batch(
        0,
        info.dimensions,
        row_bytes,
        format,
        image_count,
        image_bytes,
    )
    .map_err(value_error)?;
    let buffer = checked_private_buffer(decoder.backend_session().device(), layout.byte_len())
        .map_err(value_error)?;
    // SAFETY: this fresh allocation has never been published. The submission
    // owns exclusive access until wait retires GPU work and validates status,
    // including on failure. No codec-owned resident view is created or exported.
    let destination =
        unsafe { MetalImageDestination::from_exclusive_buffer(buffer.clone(), layout) }
            .map_err(value_error)?;
    Ok((
        MetalGroupOwner {
            info,
            source_indices,
            buffer,
            layout,
            dtype,
        },
        destination,
    ))
}

impl MetalGroupOwner<'_> {
    fn materialize(self, completion: MetalBatchGroupCompletion) -> PyResult<MaterializedGroup> {
        let image_count = self.source_indices.len();
        let (rects, warnings) = completion.into_parts();
        Ok(MaterializedGroup {
            meta: GroupMeta::of(self.info),
            recovered: owned_items((0..image_count).map(|_| false))?,
            indices: owned_items(self.source_indices.iter().copied())?,
            rects,
            warnings: warnings
                .into_iter()
                .map(|v| v.iter().map(ToString::to_string).collect())
                .collect(),
            tensor: Tensor::new(
                Samples::Metal(MetalSamples {
                    buffer: self.buffer,
                    len: self.layout.byte_len() / usize::from(self.dtype.bits / 8),
                }),
                shape(self.info, image_count)?,
                self.dtype,
                (8, 0),
            )?,
        })
    }
}
