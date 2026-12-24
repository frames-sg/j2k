// SPDX-License-Identifier: MIT OR Apache-2.0

//! A decode that fails in a kernel must not leave another image's pixels in
//! the caller's destination.
//!
//! One command buffer runs Tier-1, the inverse transforms and the final store,
//! and the host reads the Tier-1 statuses after it completes. A code block
//! whose kernel fails leaves its coefficients as the session's pooled scratch
//! held them, so the store used to write the previous image's low-pass band
//! into the destination next to the `Err`. The contract these tests pin: an
//! error returned once GPU work was committed leaves every pixel byte of the
//! destination zero, and bytes outside the image rows untouched.

use super::*;
use objc2::Message as _;

const SENTINEL: u8 = 0x5A;
const DIMENSIONS: (u32, u32) = (128, 128);
/// Bytes past each pixel row that no decode or scrub may write.
const ROW_PADDING: usize = 8;

/// Flat 16x16 tiles of distinct values: nearly all energy is in the low-pass
/// band, so the image survives in pooled coefficient scratch.
fn tiled_samples(channels: u32) -> Vec<u8> {
    let (width, height) = DIMENSIONS;
    (0..width * height * channels)
        .map(|index| {
            let (pixel, channel) = (index / channels, index % channels);
            let (x, y) = (pixel % width, pixel / width);
            u8::try_from(20 + ((x / 16) * 23 + (y / 16) * 41 + channel * 67) % 200)
                .expect("tile value fits a byte")
        })
        .collect()
}

fn flat_samples(channels: u32) -> Vec<u8> {
    let (width, height) = DIMENSIONS;
    (0..width * height * channels).map(|_| 7).collect()
}

fn encode_ht(samples: &[u8], channels: u16) -> Vec<u8> {
    let options = EncodeOptions {
        num_decomposition_levels: 1,
        ..EncodeOptions::default()
    };
    let (width, height) = DIMENSIONS;
    encode_htj2k(samples, width, height, channels, 8, false, &options).expect("encode HTJ2K")
}

/// One image, or a dense group of them, in a shared buffer whose rows carry
/// [`ROW_PADDING`] bytes of padding when it holds a single image.
struct Target {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    layout: MetalImageLayout,
}

impl Target {
    fn new(
        device: &ProtocolObject<dyn objc2_metal::MTLDevice>,
        fmt: PixelFormat,
        images: usize,
    ) -> Self {
        let row_bytes = DIMENSIONS.0 as usize * fmt.bytes_per_pixel();
        // Groups are dense, as the batch stores require.
        let pitch = if images == 1 {
            row_bytes + ROW_PADDING
        } else {
            row_bytes
        };
        let image_bytes = pitch * DIMENSIONS.1 as usize;
        let layout = MetalImageLayout::new_batch(8, DIMENSIONS, pitch, fmt, images, image_bytes)
            .expect("destination layout");
        let len = 8 + layout.byte_len() + 8;
        let buffer = j2k_metal_support::checked_shared_buffer_for_len::<u8>(device, len)
            .expect("destination buffer");
        let target = Self { buffer, layout };
        target.fill(SENTINEL);
        target
    }

    fn fill(&self, value: u8) {
        let len = self.buffer.length();
        // SAFETY: no decode is in flight between test steps.
        unsafe { j2k_metal_support::checked_buffer_fill_bytes(&self.buffer, 0, len, value) }
            .expect("preset destination bytes");
    }

    fn destination(&self) -> MetalImageDestination {
        // SAFETY: each test reads the buffer only after the decode that binds
        // this destination has completed and released it.
        unsafe { MetalImageDestination::from_exclusive_buffer(self.buffer.clone(), self.layout) }
            .expect("destination")
    }

    /// The pixel rows of every image packed tightly, and every other byte.
    fn split(&self) -> (Vec<u8>, Vec<u8>) {
        // SAFETY: called only after the decode that wrote the buffer finished.
        let bytes = unsafe {
            j2k_metal_support::checked_buffer_read_vec::<u8>(&self.buffer, 0, self.buffer.length())
        }
        .expect("read destination");
        let row_bytes = DIMENSIONS.0 as usize * self.layout.pixel_format().bytes_per_pixel();
        let (mut pixels, mut outside) = (Vec::new(), Vec::new());
        let mut cursor = 0;
        for image in 0..self.layout.image_count() {
            for row in 0..DIMENSIONS.1 as usize {
                let start = self.layout.byte_offset()
                    + image * self.layout.image_stride_bytes()
                    + row * self.layout.pitch_bytes();
                outside.extend_from_slice(&bytes[cursor..start]);
                pixels.extend_from_slice(&bytes[start..start + row_bytes]);
                cursor = start + row_bytes;
            }
        }
        outside.extend_from_slice(&bytes[cursor..]);
        (pixels, outside)
    }

    /// Asserts the contract for an error returned after GPU work was
    /// committed: every pixel byte zero, nothing else written.
    fn assert_zeroed(&self, label: &str) {
        let (pixels, outside) = self.split();
        let nonzero = pixels.iter().filter(|&&byte| byte != 0).count();
        assert_eq!(
            nonzero,
            0,
            "{label}: a failed decode left {nonzero} of {} pixel bytes nonzero",
            pixels.len()
        );
        assert!(
            outside.iter().all(|&byte| byte == SENTINEL),
            "{label}: a failed decode wrote outside the image rows"
        );
    }
}

fn decode_into(
    session: &MetalBackendSession,
    codestream: &[u8],
    target: &Target,
) -> Result<(), Error> {
    J2kDecoder::new(codestream)?.decode_into_metal_with_session(&target.destination(), session)
}

/// The bytes a successful Metal decode of `codestream` to `fmt` produces.
fn surface_pixels(codestream: &[u8], fmt: PixelFormat) -> Vec<u8> {
    J2kDecoder::new(codestream)
        .expect("parse fixture")
        .decode_request_to_device(MetalDecodeRequest::full(fmt, BackendRequest::Metal))
        .expect("surface decode")
        .as_bytes()
        .expect("surface bytes")
        .into_owned()
}

fn is_kernel_decode_failure(error: &Error) -> bool {
    matches!(error, Error::Decode(_)) && error.to_string().contains("Metal kernel decode failure")
}

/// A copy of `valid` with one byte near the end of its last packet changed so
/// that it still parses and prepares but an HT kernel reports a failure.
fn kernel_failing_corruption(valid: &[u8], fmt: PixelFormat) -> Vec<u8> {
    let body_end = valid.len() - 2;
    for back in 0..valid.len().min(400) {
        let position = body_end - 1 - back;
        for value in [0xFF_u8, 0x00, 0x55] {
            if valid[position] == value {
                continue;
            }
            let mut candidate = Vec::from(valid);
            candidate[position] = value;
            // A fresh session keeps this search from priming the scratch pool
            // of the session under test.
            let session = MetalBackendSession::system_default().expect("search session");
            let target = Target::new(session.device(), fmt, 1);
            if decode_into(&session, &candidate, &target)
                .is_err_and(|error| is_kernel_decode_failure(&error))
            {
                return candidate;
            }
        }
    }
    panic!("no single-byte corruption reached an HT kernel status failure for {fmt:?}");
}

/// Decodes `previous` on a session, then a kernel-failing image into a
/// destination preset to a sentinel, and requires zeros rather than the
/// previous image.
fn assert_failed_decode_leaves_no_previous_image(channels: u16, fmt: PixelFormat) {
    let previous = encode_ht(&tiled_samples(u32::from(channels)), channels);
    let valid = encode_ht(&flat_samples(u32::from(channels)), channels);
    let corrupt = kernel_failing_corruption(&valid, fmt);
    let previous_pixels = surface_pixels(&previous, fmt);
    assert!(
        previous_pixels.iter().any(|&byte| byte != 0),
        "{fmt:?}: the previous image must be distinguishable from a cleared destination"
    );

    let session = MetalBackendSession::system_default().expect("Metal session");
    let primed = Target::new(session.device(), fmt, 1);
    decode_into(&session, &previous, &primed).expect("decode the previous image");
    assert_eq!(primed.split().0, previous_pixels, "{fmt:?} previous image");

    let target = Target::new(session.device(), fmt, 1);
    let error = decode_into(&session, &corrupt, &target).expect_err("kernel failure");
    assert!(
        is_kernel_decode_failure(&error),
        "{fmt:?}: expected a kernel decode failure, got {error:?}"
    );
    target.assert_zeroed(&format!("{fmt:?} after the previous image"));

    // The same holds for a destination that already held the previous image.
    let error = decode_into(&session, &corrupt, &primed).expect_err("kernel failure");
    assert!(is_kernel_decode_failure(&error), "{fmt:?}: {error:?}");
    primed.assert_zeroed(&format!("{fmt:?} over the previous image"));

    // The failure poisons neither the session nor the destination.
    decode_into(&session, &valid, &target).expect("valid decode after the failure");
    let (pixels, outside) = target.split();
    assert_eq!(
        pixels,
        surface_pixels(&valid, fmt),
        "{fmt:?} valid image after the failure"
    );
    assert!(outside.iter().all(|&byte| byte == SENTINEL));
}

#[test]
fn failed_gray_kernel_decode_zeroes_the_destination_instead_of_storing_the_previous_image() {
    if !should_run_metal_runtime() {
        return;
    }
    assert_failed_decode_leaves_no_previous_image(1, PixelFormat::Gray8);
    assert_failed_decode_leaves_no_previous_image(1, PixelFormat::Gray16);
}

#[test]
fn failed_color_kernel_decode_zeroes_the_destination_instead_of_storing_the_previous_image() {
    if !should_run_metal_runtime() {
        return;
    }
    assert_failed_decode_leaves_no_previous_image(3, PixelFormat::Rgb8);
}

/// A group fails as a whole: the image that decoded is not delivered either,
/// whether the caller waits for the error or drops the submission.
#[test]
fn failed_group_decode_zeroes_every_image_of_the_external_destination() {
    if !should_run_metal_runtime() {
        return;
    }
    let fmt = PixelFormat::Gray8;
    let previous_samples = tiled_samples(1);
    let previous: Arc<[u8]> = Arc::from(encode_ht(&previous_samples, 1));
    let valid = encode_ht(&flat_samples(1), 1);
    let corrupt: Arc<[u8]> = Arc::from(kernel_failing_corruption(&valid, fmt));
    let valid: Arc<[u8]> = Arc::from(valid);

    let mut decoder = MetalBatchDecoder::system_default().expect("Metal batch decoder");
    let device = decoder.backend_session().device().retain();

    // Two different images, so the group is not decoded as one repeated plan.
    let mut shifted_samples = previous_samples.clone();
    shifted_samples.rotate_left(16);
    let shifted: Arc<[u8]> = Arc::from(encode_ht(&shifted_samples, 1));
    let primed_group = decoder
        .prepare(Vec::from([
            EncodedImage::full(previous.clone()),
            EncodedImage::full(shifted),
        ]))
        .expect("prepare the previous group");
    assert!(
        primed_group.errors().is_empty(),
        "{:?}",
        primed_group.errors()
    );
    let primed = Target::new(&device, fmt, 2);
    decoder
        .submit_prepared_group_into(&primed_group.groups()[0], primed.destination())
        .expect("submit the previous group")
        .wait()
        .expect("decode the previous group");
    let mut expected = previous_samples.clone();
    expected.extend_from_slice(&shifted_samples);
    assert_eq!(primed.split().0, expected, "previous group");

    let failing_group = decoder
        .prepare(Vec::from([
            EncodedImage::full(previous),
            EncodedImage::full(corrupt),
        ]))
        .expect("prepare the failing group");
    assert!(
        failing_group.errors().is_empty(),
        "{:?}",
        failing_group.errors()
    );
    let group = &failing_group.groups()[0];
    assert_eq!(group.images().len(), 2);

    let waited = Target::new(&device, fmt, 2);
    let error = decoder
        .submit_prepared_group_into(group, waited.destination())
        .expect("submit the failing group")
        .wait()
        .expect_err("the group reports its kernel failure");
    assert!(is_kernel_decode_failure(&error), "{error:?}");
    waited.assert_zeroed("waited group");

    let dropped = Target::new(&device, fmt, 2);
    drop(
        decoder
            .submit_prepared_group_into(group, dropped.destination())
            .expect("submit the failing group again"),
    );
    dropped.assert_zeroed("dropped group");

    let synchronous = Target::new(&device, fmt, 2);
    decoder
        .decode_prepared_group_into(group, &synchronous.destination())
        .expect_err("the synchronous group decode reports its kernel failure");
    synchronous.assert_zeroed("synchronous group");

    // The decoder still decodes a valid group afterwards.
    let valid_group = decoder
        .prepare(Vec::from([
            EncodedImage::full(valid.clone()),
            EncodedImage::full(valid),
        ]))
        .expect("prepare a valid group");
    decoder
        .submit_prepared_group_into(&valid_group.groups()[0], waited.destination())
        .expect("submit a valid group")
        .wait()
        .expect("decode a valid group after the failures");
    assert!(waited.split().0.iter().all(|&byte| byte == 7));
}
