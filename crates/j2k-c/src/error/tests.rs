// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;

#[test]
fn buffer_status_survives_each_codec_wrapper() {
    for (buffer, status) in [
        (
            BufferError::OutputTooSmall {
                required: 4,
                have: 2,
            },
            J2K_BUFFER_TOO_SMALL,
        ),
        (
            BufferError::SizeOverflow { what: "stride" },
            J2K_RESOURCE_LIMIT,
        ),
        (
            BufferError::AllocationTooLarge {
                what: "tile",
                requested: 4,
                cap: 2,
            },
            J2K_RESOURCE_LIMIT,
        ),
        (
            BufferError::HostAllocationFailed {
                what: "tile",
                bytes: 4,
            },
            J2K_ALLOCATION_FAILED,
        ),
        (
            BufferError::InputTooSmall {
                required: 4,
                have: 2,
            },
            J2K_INVALID_ARGUMENT,
        ),
        (
            BufferError::StrideTooSmall {
                row_bytes: 4,
                stride: 2,
            },
            J2K_INVALID_ARGUMENT,
        ),
        (
            BufferError::StrideNotAligned {
                stride: 3,
                align: 2,
            },
            J2K_INVALID_ARGUMENT,
        ),
        (
            BufferError::SampleTypeMismatch {
                fmt: j2k::PixelFormat::Gray8,
                sample_type: j2k::NativeSampleType::U16,
            },
            J2K_INVALID_ARGUMENT,
        ),
    ] {
        assert_eq!(Error::codec(&J2kError::Buffer(buffer.clone())).code, status);
        let tile = TileCodecError::Buffer(buffer.clone());
        for fallback in [J2K_INVALID_INPUT, J2K_ENCODE_FAILED] {
            assert_eq!(Error::tile_codec(&tile, fallback).code, status, "{tile}");
        }
        #[cfg(feature = "metal")]
        assert_eq!(Error::metal(&j2k_metal::Error::Buffer(buffer)).code, status);
    }
}

#[cfg(feature = "metal")]
#[test]
fn metal_setup_distinguishes_unavailability_runtime_and_allocation_failures() {
    use j2k_metal::Error as Metal;
    let source = Vec::<u8>::new()
        .try_reserve(usize::MAX)
        .expect_err("capacity overflow");
    for (error, status) in [
        (Metal::MetalUnavailable, J2K_UNSUPPORTED),
        (
            Metal::MetalRuntime {
                message: "device setup".into(),
            },
            J2K_DECODE_FAILED,
        ),
        (
            Metal::PreparedPlanCacheAllocation {
                context: "test",
                source,
            },
            J2K_ALLOCATION_FAILED,
        ),
        (Metal::Decode(J2kError::Cancelled), J2K_CANCELLED),
        (
            Metal::BatchInfrastructure(BatchInfrastructureError::WorkerSpawnFailed { worker: 2 }),
            J2K_ALLOCATION_FAILED,
        ),
    ] {
        assert_eq!(Error::metal(&error).code, status, "{error}");
    }
}
