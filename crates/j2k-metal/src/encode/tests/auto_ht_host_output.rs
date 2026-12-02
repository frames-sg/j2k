// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;

#[test]
fn benchmark_route_uses_resident_ht_tier1_with_cpu_packetization() {
    if !should_run_metal_runtime() {
        return;
    }

    // Odd sizes put partial transform tiles and code blocks at every level.
    for (width, height, components) in [(512, 512, 1), (65, 67, 1), (97, 64, 3), (200, 133, 3)] {
        let pixels = if components == 1 {
            j2k_test_support::patterned_gray8(width, height)
        } else {
            j2k_test_support::patterned_rgb8(width, height)
        };
        assert_resident_ht_host_output_matches_cpu(
            width,
            height,
            components,
            &pixels,
            MetalEncodeStageAccelerator::for_host_output_benchmark(),
        );
    }
}

#[test]
fn auto_routes_the_verified_rgb8_2048_cell_through_resident_ht_tier1() {
    if !should_run_metal_runtime() {
        return;
    }

    assert_resident_ht_host_output_matches_cpu(
        2048,
        2048,
        3,
        &j2k_test_support::patterned_rgb8(2048, 2048),
        MetalEncodeStageAccelerator::for_auto_host_output(),
    );
}

#[test]
fn repeated_host_output_encodes_match_cpu_with_pooled_buffers() {
    if !should_run_metal_runtime() {
        return;
    }

    // Same-shape encodes on one thread reuse the previous encode's pooled
    // buffers, so stale contents must never reach the codestream. The
    // benchmark accelerator runs the Auto host-output route without its size
    // gate, so a 1024x1024 image exercises it.
    let patterned = j2k_test_support::patterned_rgb8(1024, 1024);
    let inverted: Vec<u8> = patterned.iter().map(|sample| !sample).collect();
    let flat = vec![128u8; patterned.len()];
    for pixels in [&patterned, &inverted, &flat, &patterned] {
        assert_resident_ht_host_output_matches_cpu(
            1024,
            1024,
            3,
            pixels,
            MetalEncodeStageAccelerator::for_host_output_benchmark(),
        );
    }
}

fn assert_resident_ht_host_output_matches_cpu(
    width: u32,
    height: u32,
    components: u16,
    pixels: &[u8],
    mut accelerator: MetalEncodeStageAccelerator,
) {
    let cpu_options = lossless_options! {
        backend: EncodeBackendPreference::CpuOnly,
        block_coding_mode: J2kBlockCodingMode::HighThroughput,
        max_decomposition_levels: Some(3),
        validation: J2kEncodeValidation::External,
    };
    let expected = encode_j2k_lossless(
        J2kLosslessSamples::new(pixels, width, height, components, 8, false)
            .expect("valid CPU samples"),
        &cpu_options,
    )
    .expect("CPU HTJ2K lossless encode");
    let actual = encode_j2k_lossless_with_accelerator(
        J2kLosslessSamples::new(pixels, width, height, components, 8, false)
            .expect("valid hybrid samples"),
        &cpu_options.with_backend(EncodeBackendPreference::Auto),
        BackendKind::Metal,
        &mut accelerator,
    )
    .expect("resident HTJ2K host-output encode");

    assert!(actual.dispatch_report.ht_code_block > 0);
    assert_eq!(actual.dispatch_report.tier1_code_block, 0);
    assert_eq!(actual.dispatch_report.packetization, 0);
    let decoded = Image::new(&actual.codestream, &DecodeSettings::default())
        .expect("decode resident HTJ2K host-output codestream")
        .decode_native()
        .expect("decode resident HTJ2K host-output pixels");
    assert_decoded_bytes_match(&decoded.data, pixels);
    assert_codestream_matches(&actual.codestream, &expected.codestream);
}

fn assert_codestream_matches(actual: &[u8], expected: &[u8]) {
    if actual == expected {
        return;
    }
    let differing_bytes = actual
        .iter()
        .zip(expected)
        .filter(|(actual, expected)| actual != expected)
        .count();
    let first_difference = actual
        .iter()
        .zip(expected)
        .position(|(actual, expected)| actual != expected)
        .map(|index| (index, actual[index], expected[index]));
    panic!(
        "resident HTJ2K codestream differs from CPU: actual_len={}, expected_len={}, differing_bytes={differing_bytes}, first_difference={first_difference:?}",
        actual.len(),
        expected.len()
    );
}
