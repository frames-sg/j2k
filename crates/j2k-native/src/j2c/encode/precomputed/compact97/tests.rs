// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use crate::measures::{Dimensions, HtSegmentLengths};
use crate::{
    CpuOnlyJ2kEncodeStageAccelerator, J2kPacketizationCodeBlock, J2kPacketizationSubband,
    J2kSubBandType,
};
use alloc::vec;

fn vector_with_capacity<T>(capacity: usize) -> Vec<T> {
    let mut values = Vec::new();
    assert!(values.try_reserve_exact(capacity).is_ok());
    values
}

fn basic_compact_request_image() -> PreencodedHtj2k97CompactImage {
    PreencodedHtj2k97CompactImage {
        width: 1,
        height: 1,
        bit_depth: 8,
        signed: false,
        payload: Vec::new(),
        components: vec![PreencodedHtj2k97CompactComponent {
            x_rsiz: 1,
            y_rsiz: 1,
            resolutions: Vec::new(),
        }],
    }
}

#[test]
fn compact_plan_accepts_an_observed_cleanup_bound_override() {
    let options = EncodeOptions {
        num_decomposition_levels: 0,
        reversible: false,
        guard_bits: 2,
        use_ht_block_coding: true,
        code_block_width_exp: 2,
        code_block_height_exp: 2,
        ..EncodeOptions::default()
    };
    let step_sizes = quantize::compute_step_sizes_with_irreversible_profile(
        12,
        0,
        false,
        options.guard_bits,
        options.irreversible_quantization_scale,
        options.irreversible_quantization_subband_scales,
    );
    let total_bitplanes = options
        .guard_bits
        .saturating_add(u8::try_from(step_sizes[0].exponent).expect("test exponent fits u8"))
        .saturating_sub(1);
    let encoded = crate::j2c::ht_block_encode::try_encode_code_block(&[1], 1, 1, total_bitplanes)
        .expect("encode compact test block");
    let payload_len = encoded.bytes.len();
    let image = PreencodedHtj2k97CompactImage {
        width: 1,
        height: 1,
        bit_depth: 12,
        signed: false,
        payload: encoded.bytes,
        components: vec![PreencodedHtj2k97CompactComponent {
            x_rsiz: 1,
            y_rsiz: 1,
            resolutions: vec![PreencodedHtj2k97CompactResolution {
                subbands: vec![PreencodedHtj2k97CompactSubband {
                    sub_band_type: J2kSubBandType::LowLow,
                    num_cbs_x: 1,
                    num_cbs_y: 1,
                    total_bitplanes,
                    code_blocks: vec![PreencodedHtj2k97CompactCodeBlock {
                        width: 1,
                        height: 1,
                        payload_range: 0..payload_len,
                        cleanup_length: encoded.ht_lengths.cleanup,
                        refinement_length: encoded.ht_lengths.refinement,
                        num_coding_passes: encoded.pass_count,
                        num_zero_bitplanes: encoded.zero_bit_planes,
                    }],
                }],
            }],
        }],
    };
    let retained_input_bytes = compact_image_retained_bytes(&image).expect("retained input bytes");
    {
        let session = NativeEncodeSession::try_new(NativeEncodeRetainedInput::from_owner_bytes(
            &image,
            retained_input_bytes,
        ))
        .expect("compact plan session");
        let plan = Compact97PacketPlan::try_new(&image, &options, retained_input_bytes, &session)
            .expect("build compact packet plan");

        assert_eq!(plan.params.ht_magnitude_bound, Some(8));
    }

    let codestream = encode_preencoded_htj2k_97_compact_owned_with_accelerator(
        image,
        &options,
        &mut CpuOnlyJ2kEncodeStageAccelerator,
        crate::DEFAULT_MAX_CODEC_BYTES,
        Some(9),
    )
    .expect("encode compact payload with observed magnitude bound");
    let capabilities = crate::inspect_htj2k_capabilities(&codestream)
        .expect("inspect compact HTJ2K capabilities")
        .expect("compact codestream advertises Part 15");
    assert_eq!(capabilities.magnitude_bound(), 9);
}

#[test]
fn compact_request_rejects_every_ignored_output_option() {
    let image = basic_compact_request_image();
    let mut options = EncodeOptions {
        write_ppm: true,
        ..EncodeOptions::default()
    };
    assert!(validate_compact_request(&image, &options).is_err());
    options.write_ppm = false;
    options.write_ppt = true;
    assert!(validate_compact_request(&image, &options).is_err());
    options.write_ppt = false;
    options.num_layers = 2;
    assert!(validate_compact_request(&image, &options).is_err());
    options.num_layers = 1;
    options.quality_layer_byte_targets.push(1);
    assert!(validate_compact_request(&image, &options).is_err());
    options.quality_layer_byte_targets.clear();
    options.tile_size = Some((1, 1));
    assert!(validate_compact_request(&image, &options).is_err());
    options.tile_size = None;
    options.roi_component_shifts.push(0);
    assert!(validate_compact_request(&image, &options).is_err());
    options.roi_component_shifts.clear();
    // Sampling may restate the compact image's own SIZ sampling, and nothing else.
    options.component_sampling = Some(vec![(2, 2)]);
    assert_eq!(
        compact_request(&image, &options),
        Err(EncodeError::InvalidInput {
            what: "component sampling differs from the coefficient image's sampling",
        })
    );
    options.component_sampling = Some(vec![(1, 1), (1, 1)]);
    assert!(validate_compact_request(&image, &options).is_err());
    options.component_sampling = Some(vec![(1, 1)]);
    assert_eq!(compact_request(&image, &options), Ok(()));
}

fn compact_request(
    image: &PreencodedHtj2k97CompactImage,
    options: &EncodeOptions,
) -> Result<(), EncodeError> {
    validate_compact_request(image, options).map_err(NativeEncodePipelineError::into_encode_error)
}

/// The compact route accepts exactly what the packet-input routes accept,
/// less packet markers and tile-part limits.
#[test]
fn compact_request_accepts_the_packet_input_options_without_markers() {
    let image = basic_compact_request_image();
    let sampling = || image.components.iter().map(|c| (c.x_rsiz, c.y_rsiz));
    let mut cases = vec![EncodeOptions::default()];
    for guard_bits in [0, 2, 7, 8] {
        cases.push(EncodeOptions {
            guard_bits,
            ..EncodeOptions::default()
        });
    }
    for (num_layers, targets) in [(0, vec![]), (2, vec![]), (1, vec![9]), (1, vec![1, 2])] {
        cases.push(EncodeOptions {
            num_layers,
            quality_layer_byte_targets: targets,
            ..EncodeOptions::default()
        });
    }
    for tile_size in [Some((0, 0)), Some((1, 1)), Some((64, 64))] {
        cases.push(EncodeOptions {
            tile_size,
            ..EncodeOptions::default()
        });
    }
    for component_sampling in [Some(vec![(1, 1)]), Some(vec![(2, 1)]), Some(vec![])] {
        cases.push(EncodeOptions {
            component_sampling,
            ..EncodeOptions::default()
        });
    }
    let marker_cases: [fn(&mut EncodeOptions); 9] = [
        |o| o.write_tlm = true,
        |o| o.write_plt = true,
        |o| o.write_plm = true,
        |o| o.write_ppm = true,
        |o| o.write_ppt = true,
        |o| o.write_sop = true,
        |o| o.write_eph = true,
        |o| o.tile_part_packet_limit = Some(0),
        |o| o.tile_part_packet_limit = Some(1),
    ];
    for set in marker_cases {
        let mut options = EncodeOptions::default();
        set(&mut options);
        cases.push(options);
    }
    cases.push(EncodeOptions {
        write_ppm: true,
        write_ppt: true,
        ..EncodeOptions::default()
    });

    for options in cases {
        let packet = validate_legacy_packet_options(&options, sampling())
            .map_err(NativeEncodePipelineError::into_encode_error);
        let compact = compact_request(&image, &options);
        let marker_or_tile_part = options.write_plt
            || options.write_plm
            || options.write_ppm
            || options.write_ppt
            || options.write_sop
            || options.write_eph
            || options.tile_part_packet_limit.is_some();
        match packet {
            Err(error) => assert_eq!(compact, Err(error), "{options:?}"),
            Ok(()) if marker_or_tile_part => assert_eq!(
                compact,
                Err(EncodeError::Unsupported {
                    what: "compact preencoded HTJ2K encode does not support packet marker or tile-part options",
                }),
                "{options:?}"
            ),
            Ok(()) => assert_eq!(compact, Ok(()), "{options:?}"),
        }
    }
}

#[test]
fn compact_marker_field_validation_rejects_option_overflow() {
    let options = EncodeOptions {
        code_block_width_exp: u8::MAX,
        precinct_exponents: vec![(15, 15)],
        ..EncodeOptions::default()
    };

    assert_eq!(
        validate_precinct_exponents_for_options(&options, 0),
        Err("code-block width exponent exceeds supported range")
    );

    let excessive_guard_bits = EncodeOptions {
        guard_bits: j2k_types::MAX_QUANTIZATION_GUARD_BITS + 1,
        ..EncodeOptions::default()
    };
    assert!(
        validate_compact_request(&basic_compact_request_image(), &excessive_guard_bits).is_err()
    );
}

#[test]
fn compact_image_retained_owner_counts_every_nested_actual_capacity() {
    let mut payload = vector_with_capacity::<u8>(13);
    payload.push(0x2a);
    let mut code_blocks = vector_with_capacity::<PreencodedHtj2k97CompactCodeBlock>(7);
    code_blocks.push(PreencodedHtj2k97CompactCodeBlock {
        width: 1,
        height: 1,
        payload_range: 0..1,
        cleanup_length: 1,
        refinement_length: 0,
        num_coding_passes: 1,
        num_zero_bitplanes: 0,
    });
    let code_block_capacity = code_blocks.capacity();
    let mut subbands = vector_with_capacity::<PreencodedHtj2k97CompactSubband>(5);
    subbands.push(PreencodedHtj2k97CompactSubband {
        sub_band_type: J2kSubBandType::LowLow,
        num_cbs_x: 1,
        num_cbs_y: 1,
        total_bitplanes: 1,
        code_blocks,
    });
    let subband_capacity = subbands.capacity();
    let mut resolutions = vector_with_capacity::<PreencodedHtj2k97CompactResolution>(3);
    resolutions.push(PreencodedHtj2k97CompactResolution { subbands });
    let resolution_capacity = resolutions.capacity();
    let mut components = vector_with_capacity::<PreencodedHtj2k97CompactComponent>(2);
    components.push(PreencodedHtj2k97CompactComponent {
        x_rsiz: 1,
        y_rsiz: 1,
        resolutions,
    });
    let expected = payload.capacity()
        + components.capacity() * core::mem::size_of::<PreencodedHtj2k97CompactComponent>()
        + resolution_capacity * core::mem::size_of::<PreencodedHtj2k97CompactResolution>()
        + subband_capacity * core::mem::size_of::<PreencodedHtj2k97CompactSubband>()
        + code_block_capacity * core::mem::size_of::<PreencodedHtj2k97CompactCodeBlock>();
    let image = PreencodedHtj2k97CompactImage {
        width: 1,
        height: 1,
        bit_depth: 8,
        signed: false,
        payload,
        components,
    };

    assert_eq!(
        compact_image_retained_bytes(&image).expect("compact retained image bytes"),
        expected
    );
}

#[test]
fn compact_packet_phase_counts_nested_metadata_actual_capacities() {
    let payload = [7_u8];
    let mut code_blocks = vector_with_capacity::<BorrowedHtBlock<'_>>(6);
    code_blocks.push(BorrowedHtBlock {
        bytes: &payload,
        ht_lengths: HtSegmentLengths {
            cleanup: 1,
            refinement: 0,
        },
        pass_count: 1,
        zero_bit_planes: 0,
    });
    let mut subbands = vector_with_capacity::<PreparedCompactSubband<'_>>(4);
    subbands.push(PreparedCompactSubband {
        code_blocks,
        blocks_across: 1,
        blocks_down: 1,
    });
    let mut prepared_packets = vector_with_capacity::<PreparedCompactResolutionPacket<'_>>(3);
    prepared_packets.push(PreparedCompactResolutionPacket {
        component: 0,
        resolution: 0,
        precinct: 0,
        subbands,
    });
    let packet_descriptors = vector_with_capacity::<J2kPacketizationPacketDescriptor>(5);
    let step_sizes = vector_with_capacity::<(u16, u16)>(7);
    let plan = Compact97PacketPlan {
        params: CodestreamHeaderValues::default(),
        step_sizes,
        prepared_packets,
        packet_descriptors,
        retained_input_bytes: 0,
    };
    let plan_owner_bytes = plan
        .plan_owner_retained_bytes()
        .expect("compact plan owner bytes");
    let retained_plan_bytes = plan_owner_bytes
        + plan.packet_descriptors.capacity()
            * core::mem::size_of::<J2kPacketizationPacketDescriptor>();
    let session = NativeEncodeSession::try_new(NativeEncodeRetainedInput::none())
        .expect("compact metadata session");
    let public_resolutions = construction::try_public_packet_metadata(
        &plan.prepared_packets,
        &session,
        retained_plan_bytes,
    )
    .expect("fallible compact public metadata");
    let public_code_blocks = &public_resolutions[0].subbands[0].code_blocks;
    let expected = plan.step_sizes.capacity() * core::mem::size_of::<(u16, u16)>()
        + plan.prepared_packets.capacity()
            * core::mem::size_of::<PreparedCompactResolutionPacket<'_>>()
        + plan.prepared_packets[0].subbands.capacity()
            * core::mem::size_of::<PreparedCompactSubband<'_>>()
        + plan.prepared_packets[0].subbands[0].code_blocks.capacity()
            * core::mem::size_of::<BorrowedHtBlock<'_>>()
        + plan.packet_descriptors.capacity()
            * core::mem::size_of::<J2kPacketizationPacketDescriptor>()
        + public_resolutions.capacity() * core::mem::size_of::<J2kPacketizationResolution<'_>>()
        + public_resolutions[0].subbands.capacity()
            * core::mem::size_of::<J2kPacketizationSubband<'_>>()
        + public_code_blocks.capacity() * core::mem::size_of::<J2kPacketizationCodeBlock<'_>>();
    assert_eq!(
        plan.packet_phase_retained_bytes(
            plan_owner_bytes,
            &public_resolutions,
            public_resolutions.capacity(),
        )
        .expect("compact packet phase bytes"),
        expected
    );
}

fn one_sample_image() -> CodestreamHeaderValues {
    CodestreamHeaderValues {
        image_size: Dimensions {
            width: 1,
            height: 1,
        },
        ..CodestreamHeaderValues::default()
    }
}

#[test]
fn compact_final_codestream_high_water_accepts_exact_cap_and_rejects_one_byte_over() {
    let mut tile_data = vector_with_capacity::<u8>(11);
    tile_data.extend_from_slice(&[1, 2, 3]);
    let step_sizes = vector_with_capacity::<(u16, u16)>(5);
    let packetized = Compact97Packetized {
        params: one_sample_image(),
        step_sizes,
        tile_data,
    };
    let accounted = codestream_write::write_codestream_accounted_with_peak_check(
        &packetized.params,
        &packetized.tile_data,
        &packetized.step_sizes,
        |_| Ok(()),
    )
    .expect("accounted compact codestream");
    assert_eq!(
        accounted.writer_peak_bytes,
        accounted.codestream.capacity(),
        "scratch-free single-tile writer peak is the actual output capacity"
    );
    let owner_bytes =
        compact_final_owner_retained_bytes(&packetized).expect("compact final owner bytes");
    let exact_cap = owner_bytes + accounted.writer_peak_bytes;
    let exact = NativeEncodeSession::try_with_cap(NativeEncodeRetainedInput::none(), exact_cap)
        .expect("exact compact final session");
    reconcile_compact_final_codestream(&exact, &packetized, accounted.writer_peak_bytes)
        .expect("exact compact final high-water");

    let cap = exact_cap - 1;
    let over = NativeEncodeSession::try_with_cap(NativeEncodeRetainedInput::none(), cap)
        .expect("compact final owners remain below cap");
    let error = reconcile_compact_final_codestream(&over, &packetized, accounted.writer_peak_bytes)
        .expect_err("compact final codestream is one byte over cap");
    assert_eq!(
        error,
        EncodeError::AllocationTooLarge {
            what: FINAL_HIGH_WATER,
            requested: exact_cap,
            cap,
        }
    );
}

#[test]
fn compact_accounted_finalizer_preserves_codestream_byte_parity() {
    let packetized = Compact97Packetized {
        params: one_sample_image(),
        step_sizes: Vec::new(),
        tile_data: vec![1, 3, 3, 7],
    };
    let expected = codestream_write::single_tile_codestream(
        &packetized.params,
        &packetized.tile_data,
        &packetized.step_sizes,
    )
    .expect("legacy codestream writer");
    let actual = codestream_write::write_codestream_accounted_with_peak_check(
        &packetized.params,
        &packetized.tile_data,
        &packetized.step_sizes,
        |_| Ok(()),
    )
    .expect("accounted codestream writer");

    assert_eq!(actual.codestream, expected);
}

#[test]
fn compact_final_writer_rejects_preflight_before_reservation() {
    let header_values = one_sample_image();
    let tile_data = [1_u8, 2, 3];
    let mut observed_peak = None;
    let error = codestream_write::write_codestream_accounted_with_peak_check(
        &header_values,
        &tile_data,
        &[],
        |requested| {
            observed_peak = Some(requested);
            Err(EncodeError::AllocationTooLarge {
                what: FINAL_HIGH_WATER,
                requested,
                cap: requested - 1,
            })
        },
    )
    .expect_err("writer preflight must reject before reservation");
    let requested = observed_peak.expect("preflight callback ran");
    assert_eq!(
        error,
        EncodeError::AllocationTooLarge {
            what: FINAL_HIGH_WATER,
            requested,
            cap: requested - 1,
        }
    );
}
