// SPDX-License-Identifier: MIT OR Apache-2.0

//! A tiny header can claim a multi-gigabyte row. Reject it before allocation.

use j2k_c::*;
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    ffi::c_void,
    ptr,
};

/// Bound allocations even if the decoder trusts a forged width.
const MAX_ALLOCATION: usize = 64 << 20;

thread_local! {
    static LARGEST: Cell<usize> = const { Cell::new(0) };
}

struct Guarded;

impl Guarded {
    fn admit(size: usize) -> bool {
        // `try_with` fails only while the thread's locals are torn down.
        let _ = LARGEST.try_with(|largest| largest.set(largest.get().max(size)));
        size <= MAX_ALLOCATION
    }
}

// SAFETY: Every method forwards to `System` with the caller's layout, or
// returns null, which `GlobalAlloc` permits for a failed allocation.
unsafe impl GlobalAlloc for Guarded {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if !Self::admit(layout.size()) {
            return ptr::null_mut();
        }
        // SAFETY: Forwarded unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if !Self::admit(layout.size()) {
            return ptr::null_mut();
        }
        // SAFETY: Forwarded unchanged.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: `pointer` came from `System` with this layout.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if !Self::admit(size) {
            return ptr::null_mut();
        }
        // SAFETY: Forwarded unchanged.
        unsafe { System.realloc(pointer, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: Guarded = Guarded;

/// With zero workers, row buffers count toward the calling thread's largest
/// allocation.
fn largest_allocation<T>(call: impl FnOnce() -> T) -> (T, usize) {
    LARGEST.with(|largest| largest.set(0));
    let result = call();
    (result, LARGEST.with(Cell::get))
}

/// Empty packets cost one byte per 32,768 columns.
fn forged_wide_gray16(width: u32) -> Vec<u8> {
    use j2k::{
        encode_j2k_lossless, J2kBlockCodingMode, J2kLosslessEncodeOptions, J2kLosslessSamples,
    };
    // Mid-gray codes to all-zero coefficients, so every packet is empty.
    let samples: Vec<u8> = [0x00, 0x80].repeat(8 * 8);
    let options = J2kLosslessEncodeOptions::default()
        .with_cpu_only_backend()
        .with_max_decomposition_levels(Some(0))
        .with_block_coding_mode(J2kBlockCodingMode::Classic);
    let honest = encode_j2k_lossless(
        J2kLosslessSamples::new(&samples, 8, 8, 1, 16, false).unwrap(),
        &options,
    )
    .unwrap()
    .codestream;
    assert_eq!(&honest[..4], [0xFF, 0x4F, 0xFF, 0x51], "SOC then SIZ");
    let sot = honest
        .windows(2)
        .position(|marker| marker == [0xFF, 0x90])
        .expect("an SOT marker");
    let packets = usize::try_from(width.div_ceil(32_768)).unwrap();
    let mut forged = honest;
    forged.truncate(sot + 12);
    forged[8..12].copy_from_slice(&width.to_be_bytes()); // Xsiz
    forged[24..28].copy_from_slice(&width.to_be_bytes()); // XTsiz
    let psot = u32::try_from(12 + 2 + packets).unwrap();
    forged[sot + 6..sot + 10].copy_from_slice(&psot.to_be_bytes());
    forged.extend_from_slice(&[0xFF, 0x93]); // SOD
    forged.resize(forged.len() + packets, 0);
    forged.extend_from_slice(&[0xFF, 0xD9]); // EOC
    forged
}

fn message(error: &J2kCError) -> String {
    // SAFETY: The library NUL-terminates every diagnostic it writes.
    unsafe { std::ffi::CStr::from_ptr(error.message.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

struct Handle(*mut J2kCDecoder);

impl Handle {
    fn open(bytes: &[u8], max_output_bytes: u64) -> Self {
        let options = J2kCOpenOptions {
            max_output_bytes,
            ..J2kCOpenOptions::default()
        };
        let mut handle = ptr::null_mut();
        let mut error = J2kCError::default();
        // SAFETY: All buffers and output slots are valid and disjoint for this call.
        let status = unsafe {
            j2k_decoder_open(
                bytes.as_ptr(),
                bytes.len(),
                &raw const options,
                &raw mut handle,
                &raw mut error,
            )
        };
        assert_eq!(status, J2K_OK, "{}", message(&error));
        Self(handle)
    }

    fn image_width(&self) -> u32 {
        let mut info = J2kCImageInfo::default();
        // SAFETY: Handle is live; the call is exclusive; arguments are disjoint.
        let status = unsafe { j2k_decoder_info(self.0, &raw mut info, ptr::null_mut()) };
        assert_eq!(status, J2K_OK);
        info.width
    }

    fn row_info(&self) -> (u32, String) {
        let mut out = J2kCOutputInfo::default();
        let mut error = J2kCError::default();
        // SAFETY: Handle is live; the call is exclusive; arguments are disjoint.
        let status =
            unsafe { j2k_decoder_row_info(self.0, ptr::null(), &raw mut out, &raw mut error) };
        (status, message(&error))
    }

    fn decode_rows(&self) -> (u32, String, u32) {
        let mut rows = 0_u32;
        let mut error = J2kCError::default();
        // SAFETY: Handle is live; `rows` outlives the call and the callback
        // only touches it through `user_data`.
        let status = unsafe {
            j2k_decoder_decode_rows(
                self.0,
                ptr::null(),
                1,
                Some(count_row),
                ptr::from_mut(&mut rows).cast(),
                ptr::null_mut(),
                &raw mut error,
            )
        };
        (status, message(&error), rows)
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: This is the only owner and its slot is valid for writing.
        unsafe { j2k_decoder_close(&raw mut self.0, ptr::null_mut()) };
    }
}

unsafe extern "C" fn count_row(user_data: *mut c_void, _: u32, _: *const u8, _: usize) -> i32 {
    // SAFETY: `decode_rows` passes its row counter.
    unsafe { *user_data.cast::<u32>() += 1 };
    0
}

#[test]
fn a_row_over_max_output_bytes_fails_before_its_buffer_is_allocated() {
    let width = 1 << 24;
    let row_bytes = 2 * width as usize;
    let max_output_bytes = 1 << 20;
    let encoded = forged_wide_gray16(width);
    assert!(encoded.len() < 1024);
    let handle = Handle::open(&encoded, max_output_bytes);
    assert_eq!(handle.image_width(), width);

    let ((status, text), largest) = largest_allocation(|| handle.row_info());
    assert_eq!(status, J2K_RESOURCE_LIMIT, "{text}");
    assert!(text.contains("row exceeds max_output_bytes"), "{text}");
    assert!(largest < row_bytes, "row_info allocated {largest} bytes");

    let ((status, text, rows), largest) = largest_allocation(|| handle.decode_rows());
    assert_eq!(status, J2K_RESOURCE_LIMIT, "{text}");
    assert!(text.contains("row exceeds max_output_bytes"), "{text}");
    assert_eq!(rows, 0, "no row is delivered");
    assert!(
        largest < usize::try_from(max_output_bytes).unwrap(),
        "decode_rows allocated {largest} bytes before refusing a {row_bytes}-byte row"
    );
}

#[test]
fn a_row_within_max_output_bytes_still_streams() {
    // Two rows fit the limit, but the whole image does not.
    let encoded = forged_wide_gray16(1 << 16);
    let handle = Handle::open(&encoded, 256 << 10);
    let (status, text, rows) = handle.decode_rows();
    assert_eq!(status, J2K_OK, "{text}");
    assert_eq!(rows, 8);
}

#[test]
fn the_default_limit_refuses_a_forged_row_from_header_values_alone() {
    // Only the probed 16-bit layout exceeds the limit.
    let width = 1 << 29;
    let encoded = forged_wide_gray16(width);
    let handle = Handle::open(&encoded, 0);
    assert_eq!(handle.image_width(), width);
    let ((status, text), largest) = largest_allocation(|| handle.row_info());
    assert_eq!(status, J2K_RESOURCE_LIMIT, "{text}");
    assert!(
        largest < MAX_ALLOCATION,
        "row_info allocated {largest} bytes"
    );
    let ((status, text, rows), largest) = largest_allocation(|| handle.decode_rows());
    assert_eq!(status, J2K_RESOURCE_LIMIT, "{text}");
    assert_eq!(rows, 0);
    assert!(
        largest < MAX_ALLOCATION,
        "decode_rows allocated {largest} bytes"
    );

    let handle = Handle::open(&forged_wide_gray16(width + 1), 0);
    assert_eq!(handle.row_info().0, J2K_RESOURCE_LIMIT);
    assert_eq!(handle.decode_rows().0, J2K_RESOURCE_LIMIT);
}

#[test]
fn a_row_the_codec_cannot_stripe_is_refused_before_the_byte_row_is_allocated() {
    // The row alone fits. Its stripe and 16-bit scratch together exceed the codec
    // budget.
    let width = 1 << 28;
    let handle = Handle::open(&forged_wide_gray16(width), 0);
    let ((status, text, rows), largest) = largest_allocation(|| handle.decode_rows());
    assert_eq!(status, J2K_RESOURCE_LIMIT, "{text}");
    assert_eq!(rows, 0);
    assert!(
        largest < MAX_ALLOCATION,
        "decode_rows allocated {largest} bytes"
    );
}
