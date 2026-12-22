// SPDX-License-Identifier: MIT OR Apache-2.0

//! Host staging followed by ordinary Burn tensor materialization.

use burn_core::tensor::{backend::Backend, DType, Tensor, TensorData};
use j2k::{BatchGroupInfo, J2kDecodeWarning, NativeSampleType, Rect};

use crate::batch_contract::tensor_shape;
use crate::{BurnBatchGroup, BurnBatchTensor, BurnDecodeError};

pub(crate) fn byte_len(batch: usize, info: &BatchGroupInfo) -> Result<usize, BurnDecodeError> {
    let samples = tensor_shape(batch, info)?
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .ok_or(BurnDecodeError::SizeOverflow)?;
    let bytes_per_sample = match info.sample_type {
        NativeSampleType::U8 => 1,
        NativeSampleType::U16 | NativeSampleType::I16 => 2,
        _ => return Err(BurnDecodeError::UnsupportedCodecContract),
    };
    samples
        .checked_mul(bytes_per_sample)
        .ok_or(BurnDecodeError::SizeOverflow)
}

pub(crate) fn materialize_groups<B: Backend, G>(
    codec_groups: Vec<G>,
    errors: Vec<j2k::IndexedBatchError>,
    group_errors: impl Iterator<Item = crate::BurnBatchGroupError>,
    mut read_group: impl FnMut(G) -> Result<BurnBatchGroup<B>, BurnDecodeError>,
) -> Result<crate::BurnBatchDecode<B>, BurnDecodeError> {
    let mut groups = Vec::new();
    groups
        .try_reserve_exact(codec_groups.len())
        .map_err(|_| BurnDecodeError::SizeOverflow)?;
    for group in codec_groups {
        groups.push(read_group(group)?);
    }
    let group_errors = group_errors.collect();
    Ok(crate::BurnBatchDecode {
        groups,
        errors: crate::j2k_errors(errors)?,
        group_errors,
    })
}

pub(crate) fn materialize<B: Backend>(
    info: BatchGroupInfo,
    source_indices: Vec<usize>,
    decoded_rects: Vec<Rect>,
    warnings: Vec<Vec<J2kDecodeWarning>>,
    bytes: Vec<u8>,
    device: &B::Device,
) -> Result<BurnBatchGroup<B>, BurnDecodeError> {
    let shape = tensor_shape(source_indices.len(), &info)?;
    let expected = byte_len(source_indices.len(), &info)?;
    if bytes.len() != expected {
        return Err(BurnDecodeError::AcceleratorInterop {
            backend: "codec staging",
            message: format!(
                "staged codec output has {} bytes; expected {expected}",
                bytes.len()
            ),
        });
    }
    let tensor = match info.sample_type {
        NativeSampleType::U8 => BurnBatchTensor::U8(Tensor::from_data(
            TensorData::new(bytes, shape),
            (device, DType::U8),
        )),
        NativeSampleType::U16 => {
            let samples = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|bytes| u16::from_ne_bytes(*bytes))
                .collect();
            BurnBatchTensor::U16(Tensor::from_data(
                TensorData::new(samples, shape),
                (device, DType::U16),
            ))
        }
        NativeSampleType::I16 => {
            let samples = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|bytes| i16::from_ne_bytes(*bytes))
                .collect();
            BurnBatchTensor::I16(Tensor::from_data(
                TensorData::new(samples, shape),
                (device, DType::I16),
            ))
        }
        _ => return Err(BurnDecodeError::UnsupportedCodecContract),
    };
    Ok(BurnBatchGroup {
        tensor,
        info: crate::GroupInfo::Jpeg2000(info),
        recovered: crate::unrecovered(source_indices.len())?,
        source_indices,
        decoded_rects,
        warnings: crate::tagged_warnings(warnings, crate::ImageDecodeWarning::Jpeg2000)?,
    })
}

#[cfg(test)]
mod tests {
    #[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
    use burn_flex::{Flex, FlexDevice};
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    use burn_ndarray::NdArrayDevice::Cpu as FlexDevice;
    use j2k::{
        BatchAlpha, BatchCodecRoute, BatchColor, BatchLayout, BatchWaveletTransform,
        CompressedPayloadKind, CompressedTransferSyntax,
    };
    use j2k_core::Colorspace;

    use super::{byte_len, materialize};
    use crate::BurnDecodeError;

    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    type Flex = burn_ndarray::NdArray<f32, i64, i8>;

    fn test_info() -> j2k::BatchGroupInfo {
        j2k::BatchGroupInfo {
            dimensions: (3, 2),
            sample_type: j2k::NativeSampleType::U16,
            precision: 12,
            signed: false,
            color: BatchColor::Rgb,
            alpha: BatchAlpha::None,
            transform: BatchWaveletTransform::Reversible53,
            route: BatchCodecRoute::Htj2k,
            layout: BatchLayout::Nchw,
            colorspace: Colorspace::SRgb,
            transfer_syntax: CompressedTransferSyntax::HtJpeg2000Lossless,
            payload_kind: CompressedPayloadKind::Jpeg2000Codestream,
        }
    }

    #[test]
    fn staged_byte_length_tracks_native_width_and_layout() {
        assert_eq!(byte_len(4, &test_info()).unwrap(), 4 * 3 * 2 * 3 * 2);
    }

    #[test]
    fn staged_size_mismatch_uses_the_existing_interop_error_contract() {
        let result = materialize::<Flex>(
            test_info(),
            vec![0],
            Vec::new(),
            vec![Vec::new()],
            vec![0; 35],
            &FlexDevice,
        );

        let Err(BurnDecodeError::AcceleratorInterop { backend, message }) = result else {
            panic!("size mismatch must use the patch-compatible interop variant");
        };
        assert_eq!(backend, "codec staging");
        assert_eq!(message, "staged codec output has 35 bytes; expected 36");
    }
}
