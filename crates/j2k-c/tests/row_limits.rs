// SPDX-License-Identifier: MIT OR Apache-2.0

//! Row streaming refuses a row larger than the output limit before it
//! allocates one. A forged header can declare a row of gigabytes in a few
//! hundred bytes of input, so these tests forge such headers and watch every
//! allocation this test binary makes.

use j2k_c::*;
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    ffi::c_void,
    ptr,
};

/// Largest single allocation this test binary allows. A regression that
/// sizes a buffer from a forged header gets a failed allocation here rather
/// than gigabytes of memory.
const MAX_ALLOCATION: usize = 64 << 20;

thread_local! {
    /// Largest allocation the current thread requested since its last reset.
    static LARGEST: Cell<usize> = const { Cell::new(0) };
}

/// The system allocator, refusing any single allocation above
/// [`MAX_ALLOCATION`] and recording the largest each thread requests.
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

/// Run `call` and return its result with the largest allocation it made on
/// this thread. With `workers` zero, row streaming allocates its row
/// buffers on the calling thread.
fn largest_allocation<T>(call: impl FnOnce() -> T) -> (T, usize) {
    LARGEST.with(|largest| largest.set(0));
    let result = call();
    (result, LARGEST.with(Cell::get))
}

/// A codestream whose header declares `width` x 8 pixels of 16-bit gray in
/// one tile, with an empty packet for every precinct. It is a few hundred
/// bytes plus one byte per 32768 columns.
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
    // Keep the main header and the SOT segment; replace the tile data.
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

    /// Stream rows, counting them: the status, message and row count.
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
    // 16 Mi columns of 16-bit gray: a 32 MiB row from about 900 bytes.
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
    // 64 Ki columns of 16-bit gray: 128 KiB rows under a 256 KiB limit,
    // with a whole image (1 MiB) over it.
    let encoded = forged_wide_gray16(1 << 16);
    let handle = Handle::open(&encoded, 256 << 10);
    let (status, text, rows) = handle.decode_rows();
    assert_eq!(status, J2K_OK, "{text}");
    assert_eq!(rows, 8);
}

#[test]
fn the_default_limit_refuses_a_forged_row_from_header_values_alone() {
    // A 1 GiB row: the width alone passes the default 512 MiB limit at one
    // byte per pixel, so the refusal comes from the probed 16-bit layout.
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

    // A width over the limit at one byte per pixel is refused before the
    // layout probe plans anything.
    let handle = Handle::open(&forged_wide_gray16(width + 1), 0);
    assert_eq!(handle.row_info().0, J2K_RESOURCE_LIMIT);
    assert_eq!(handle.decode_rows().0, J2K_RESOURCE_LIMIT);
}

#[test]
fn a_row_the_codec_cannot_stripe_is_refused_before_the_byte_row_is_allocated() {
    // A 512 MiB row passes the default limit, but the codec's own stripe and
    // 16-bit scratch for it cannot both fit its 512 MiB budget. The codec
    // refuses it before the library allocates its little-endian byte row.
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
