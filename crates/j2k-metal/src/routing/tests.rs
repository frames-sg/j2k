use j2k_core::{
    BackendRequest, CompressedPayloadKind, CompressedTransferSyntax, Downscale, PixelFormat,
};

use crate::Error;

use super::{
    auto_full_decode_uses_metal, auto_repeated_decode_uses_metal, auto_scaled_decode_uses_metal,
    decide_route_for_precision, decision::decide_route, decision_error,
    rejection::ExplicitMetalRejection, RouteDecision,
};

#[test]
fn auto_repeated_decode_thresholds_match_verified_cells() {
    use CompressedPayloadKind::{Jpeg2000Codestream as Raw, JphFile as Jph};
    use CompressedTransferSyntax::{
        HtJpeg2000Lossless as HtLossless, HtJpeg2000Lossy as HtLossy,
        Jpeg2000Lossless as ClassicLossless, Jpeg2000Lossy as ClassicLossy,
    };
    use PixelFormat::{Gray16, Gray8, Rgb8, Rgba8};

    for (dimensions, format, batch, transfer_syntax, payload_kind, expected) in [
        // RGB8 batches qualify from the smallest measured size, 256x256.
        ((255, 256), Rgb8, 16, HtLossless, Raw, false),
        ((256, 256), Rgb8, 16, HtLossless, Raw, true),
        ((256, 255), Rgb8, 16, HtLossless, Jph, false),
        ((256, 256), Rgb8, 16, HtLossless, Jph, true),
        ((255, 256), Rgb8, 16, HtLossy, Raw, false),
        ((256, 256), Rgb8, 16, HtLossy, Raw, true),
        ((255, 256), Rgb8, 16, ClassicLossless, Raw, false),
        ((256, 256), Rgb8, 16, ClassicLossless, Raw, true),
        ((255, 256), Rgb8, 16, ClassicLossy, Raw, false),
        ((256, 256), Rgb8, 16, ClassicLossy, Raw, true),
        ((256, 256), Rgb8, 15, ClassicLossless, Raw, false),
        ((640, 480), Rgba8, 16, ClassicLossless, Raw, false),
        // Gray8 HTJ2K batches measured slower up to 1024x1024 and faster at
        // 2048x2048.
        ((1024, 1024), Gray8, 16, HtLossless, Raw, false),
        ((2047, 2048), Gray8, 16, HtLossless, Raw, false),
        ((2048, 2048), Gray8, 16, HtLossless, Raw, true),
        ((2048, 2047), Gray8, 16, HtLossless, Jph, false),
        ((2048, 2048), Gray8, 16, HtLossless, Jph, true),
        ((1024, 1024), Gray8, 16, HtLossy, Raw, false),
        ((2048, 2048), Gray8, 16, HtLossy, Raw, true),
        // Part 1 lossless Gray8 qualifies from 1024x1024.
        ((640, 480), Gray8, 16, ClassicLossless, Raw, false),
        ((1023, 1024), Gray8, 16, ClassicLossless, Raw, false),
        ((1024, 1024), Gray8, 16, ClassicLossless, Raw, true),
        ((2048, 2048), Gray16, 16, ClassicLossless, Raw, false),
        // Part 1 lossy Gray8 was under 10% faster even at 2048x2048.
        ((2048, 2048), Gray8, 16, ClassicLossy, Raw, false),
        ((4096, 4096), Gray8, 16, ClassicLossy, Raw, false),
    ] {
        assert_eq!(
                auto_repeated_decode_uses_metal(
                    dimensions,
                    format,
                    batch,
                    transfer_syntax,
                    payload_kind,
                ),
                expected,
                "unexpected repeated-decode route for {dimensions:?}/{format:?}/{transfer_syntax:?}/{payload_kind:?}",
            );
    }
}

#[test]
fn auto_repeated_decode_requires_the_measured_payload_kind() {
    use CompressedPayloadKind::{Jp2File as Jp2, Jpeg2000Codestream as Raw, JphFile as Jph};
    use CompressedTransferSyntax::{
        HtJpeg2000Lossless as HtLossless, Jpeg2000Lossless as ClassicLossless,
    };

    for (dimensions, transfer_syntax, payload_kind, expected) in [
        ((640, 480), ClassicLossless, Raw, true),
        ((640, 480), ClassicLossless, Jp2, false),
        ((256, 256), HtLossless, Raw, true),
        ((256, 256), HtLossless, Jph, true),
        ((256, 256), HtLossless, Jp2, false),
    ] {
        assert_eq!(
            auto_repeated_decode_uses_metal(
                dimensions,
                PixelFormat::Rgb8,
                16,
                transfer_syntax,
                payload_kind,
            ),
            expected,
            "{dimensions:?}/{transfer_syntax:?}/{payload_kind:?}"
        );
    }
}

#[test]
fn auto_full_decode_thresholds_match_verified_cells() {
    use CompressedPayloadKind::{Jp2File as Jp2, Jpeg2000Codestream as Raw, JphFile as Jph};
    use CompressedTransferSyntax::{
        HtJpeg2000Lossless as HtLossless, HtJpeg2000Lossy as HtLossy,
        Jpeg2000Lossless as ClassicLossless, Jpeg2000Lossy as ClassicLossy,
    };
    use PixelFormat::{Gray8, Rgb8};

    for (dimensions, components, format, transfer_syntax, payload_kind, expected) in [
        // Lossless RGB8 qualifies from 1024x1024, HTJ2K and Part 1 alike.
        ((640, 480), 3, Rgb8, HtLossless, Raw, false),
        ((1023, 1024), 3, Rgb8, HtLossless, Raw, false),
        ((1024, 1024), 3, Rgb8, HtLossless, Raw, true),
        ((1024, 1024), 3, Rgb8, HtLossless, Jph, true),
        ((1024, 1024), 3, Rgb8, HtLossless, Jp2, false),
        ((1024, 1023), 3, Rgb8, ClassicLossless, Raw, false),
        ((1024, 1024), 3, Rgb8, ClassicLossless, Raw, true),
        // Lossy RGB8 and every Gray8 HTJ2K kind qualify only at 2048x2048.
        ((1024, 1024), 3, Rgb8, HtLossy, Raw, false),
        ((2048, 2048), 3, Rgb8, HtLossy, Raw, true),
        ((1024, 1024), 3, Rgb8, ClassicLossy, Raw, false),
        ((2048, 2048), 3, Rgb8, ClassicLossy, Raw, true),
        ((1024, 1024), 1, Gray8, HtLossless, Raw, false),
        ((2047, 2048), 1, Gray8, HtLossless, Raw, false),
        ((2048, 2048), 1, Gray8, HtLossless, Raw, true),
        ((2048, 2048), 1, Gray8, HtLossless, Jph, true),
        ((2048, 2047), 1, Gray8, HtLossy, Raw, false),
        ((2048, 2048), 1, Gray8, HtLossy, Raw, true),
        // Only the measured source/output pairings qualify.
        ((2048, 2048), 3, Gray8, HtLossless, Raw, false),
        ((2048, 2048), 1, Rgb8, HtLossless, Raw, false),
        // Part 1 Gray8 full decodes measured slower on Metal.
        ((2048, 2048), 1, Gray8, ClassicLossless, Raw, false),
        ((2048, 2048), 1, Gray8, ClassicLossy, Raw, false),
    ] {
        assert_eq!(
            auto_full_decode_uses_metal(
                dimensions,
                components,
                format,
                transfer_syntax,
                payload_kind
            ),
            expected,
            "{dimensions:?}/{components}/{format:?}/{transfer_syntax:?}/{payload_kind:?}"
        );
    }
}

#[test]
fn auto_scaled_decode_thresholds_match_verified_cells() {
    use CompressedPayloadKind::{Jpeg2000Codestream as Raw, JphFile as Jph};
    use CompressedTransferSyntax::{
        HtJpeg2000Lossless as HtLossless, HtJpeg2000Lossy as HtLossy,
        Jpeg2000Lossless as ClassicLossless, Jpeg2000Lossy as ClassicLossy,
    };

    // Sizes are half-scale output sizes: a 2048x2048 source gives 1024x1024.
    for (dimensions, components, transfer_syntax, payload_kind, scale, expected) in [
        ((512, 512), 3, HtLossless, Raw, Downscale::Half, false),
        ((1023, 1024), 3, HtLossless, Raw, Downscale::Half, false),
        ((1024, 1024), 3, HtLossless, Raw, Downscale::Half, true),
        ((1024, 1024), 3, HtLossless, Jph, Downscale::Half, true),
        ((1024, 1023), 3, HtLossy, Raw, Downscale::Half, false),
        ((1024, 1024), 3, HtLossy, Raw, Downscale::Half, true),
        ((1024, 1024), 3, ClassicLossless, Raw, Downscale::Half, true),
        // Part 1 lossy half-scale measured slower on Metal.
        ((1024, 1024), 3, ClassicLossy, Raw, Downscale::Half, false),
        // Only RGB sources and half scale have cells.
        ((1024, 1024), 1, HtLossless, Raw, Downscale::Half, false),
        ((1024, 1024), 3, HtLossless, Raw, Downscale::Quarter, false),
    ] {
        assert_eq!(
            auto_scaled_decode_uses_metal(
                dimensions,
                components,
                PixelFormat::Rgb8,
                transfer_syntax,
                payload_kind,
                scale,
            ),
            expected,
            "{dimensions:?}/{components}/{transfer_syntax:?}/{payload_kind:?}/{scale:?}"
        );
    }
}

#[test]
fn cuda_route_reports_unsupported_backend() {
    assert_eq!(
        decide_route(BackendRequest::Cuda, PixelFormat::Rgba16),
        RouteDecision::RejectUnsupportedBackend {
            request: BackendRequest::Cuda
        }
    );
    assert!(matches!(
        decision_error(decide_route(BackendRequest::Cuda, PixelFormat::Rgba16)),
        Some(Error::UnsupportedBackend {
            request: BackendRequest::Cuda
        })
    ));
}

#[test]
fn explicit_metal_unsupported_format_is_rejected_before_launch() {
    assert!(matches!(
        decide_route(BackendRequest::Metal, PixelFormat::Rgba16),
        RouteDecision::RejectExplicitMetal {
            reason: ExplicitMetalRejection::UnsupportedFormat {
                fmt: PixelFormat::Rgba16
            }
        }
    ));
}

#[test]
fn components_wider_than_sixteen_bits_reject_explicit_metal_and_keep_auto_on_cpu() {
    for precision in [17, 24, 38] {
        let decision =
            decide_route_for_precision(BackendRequest::Metal, PixelFormat::Rgb8, precision);
        assert_eq!(
            decision,
            RouteDecision::RejectExplicitMetal {
                reason: ExplicitMetalRejection::PrecisionAboveSixteen
            }
        );
        let error = decision_error(decision).expect("explicit Metal rejection");
        assert!(
            error
                .to_string()
                .contains("J2K Metal decode supports component precisions of at most 16 bits"),
            "{error}"
        );
        for backend in [BackendRequest::Auto, BackendRequest::Cpu] {
            assert_eq!(
                decide_route_for_precision(backend, PixelFormat::Gray16, precision),
                RouteDecision::CpuHost
            );
        }
    }
    for precision in [1, 8, 12, 16] {
        assert_eq!(
            decide_route_for_precision(BackendRequest::Metal, PixelFormat::Rgb8, precision),
            decide_route(BackendRequest::Metal, PixelFormat::Rgb8)
        );
    }
}

#[cfg(not(target_os = "macos"))]
#[test]
fn explicit_metal_unsupported_format_is_rejected_before_host_unavailability() {
    assert!(matches!(
        decide_route(BackendRequest::Metal, PixelFormat::Rgba16),
        RouteDecision::RejectExplicitMetal {
            reason: ExplicitMetalRejection::UnsupportedFormat {
                fmt: PixelFormat::Rgba16
            }
        }
    ));
    assert!(matches!(
        decide_route(BackendRequest::Metal, PixelFormat::Rgb8),
        RouteDecision::MetalUnavailable
    ));
}
