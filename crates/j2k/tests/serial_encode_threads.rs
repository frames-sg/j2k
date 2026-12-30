// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(not(feature = "parallel"))]

use j2k::{
    encode_j2k_lossless, encode_j2k_lossless_components, encode_j2k_lossy, J2kBlockCodingMode,
    J2kLosslessComponentPlane, J2kLosslessComponentSamples, J2kLosslessEncodeOptions,
    J2kLosslessSamples, J2kLossyEncodeOptions, J2kLossySamples, J2kRateTarget, ReversibleTransform,
};

// WHY: Only the first attempt to initialize Rayon's global pool can succeed in a process.
#[test]
fn encoding_and_round_trip_validation_leave_the_global_pool_uninitialized() {
    let side = 256_u32;
    let pixels: Vec<_> = (0..side * side * 3)
        .map(|i| i.wrapping_mul(0x9e37_79b9).to_be_bytes()[0])
        .collect();
    let samples = J2kLosslessSamples::new(&pixels, side, side, 3, 8, false).unwrap();
    let options = J2kLosslessEncodeOptions::default().with_cpu_only_backend();
    for mode in [
        J2kBlockCodingMode::Classic,
        J2kBlockCodingMode::HighThroughput,
    ] {
        encode_j2k_lossless(samples, &options.with_block_coding_mode(mode))
            .expect("RGB round trip");
    }

    let plane = J2kLosslessComponentPlane {
        data: &pixels[..(side * side) as usize],
        x_rsiz: 1,
        y_rsiz: 1,
    };
    let planes = [plane];
    let components = J2kLosslessComponentSamples::new(&planes, side, side, 8, false).unwrap();
    encode_j2k_lossless_components(
        components,
        &options.with_reversible_transform(ReversibleTransform::None53),
    )
    .expect("component round trip");

    let gray = J2kLossySamples::new(plane.data, side, side, 1, 8, false).unwrap();
    let mut lossy = J2kLossyEncodeOptions::default()
        .with_cpu_only_backend()
        .with_rate_target(Some(J2kRateTarget::PsnrDb(28.0)));
    lossy.psnr_iteration_budget = 2;
    let result = encode_j2k_lossy(gray, &lossy).expect("quality search");
    assert!(result.report.psnr_db.is_some());

    finalize_resident_tile();

    rayon::ThreadPoolBuilder::new()
        .build_global()
        .expect("a serial encode started Rayon's global pool");
}

fn finalize_resident_tile() {
    use j2k::{
        encode_j2k_lossless_resident_with_accelerator, J2kEncodeDispatchReport,
        J2kEncodeStageAccelerator, J2kEncodeStageResult, J2kEncodeValidation,
        J2kResidentEncodeInput, J2kResidentHtj2kTileEncodeJob,
    };
    use j2k_core::BackendKind;

    #[derive(Default)]
    struct Resident(J2kEncodeDispatchReport);

    impl J2kEncodeStageAccelerator for Resident {
        fn dispatch_report(&self) -> J2kEncodeDispatchReport {
            self.0
        }

        fn encode_resident_htj2k_tile(
            &mut self,
            _job: J2kResidentHtj2kTileEncodeJob<'_>,
        ) -> J2kEncodeStageResult<Option<Vec<u8>>> {
            self.0.deinterleave += 1;
            self.0.quantize_subband += 1;
            self.0.ht_code_block += 1;
            self.0.packetization += 1;
            // WHY: A tile body this large is eligible for a parallel codestream copy.
            Ok(Some(vec![0; 4 << 20]))
        }
    }

    let options = J2kLosslessEncodeOptions::default()
        .with_block_coding_mode(J2kBlockCodingMode::HighThroughput)
        .with_strict_device_backend()
        .with_max_decomposition_levels(Some(0))
        .with_validation(J2kEncodeValidation::External);
    let encoded = encode_j2k_lossless_resident_with_accelerator(
        J2kResidentEncodeInput::new(2048, 2048, 1, 8, false).unwrap(),
        &options,
        BackendKind::Cuda,
        &mut Resident::default(),
    )
    .expect("assemble device tile");
    assert_eq!(encoded.backend, BackendKind::Cuda);
    assert!(encoded.codestream.len() > 4 << 20);
}
