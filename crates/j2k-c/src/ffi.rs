// SPDX-License-Identifier: MIT OR Apache-2.0

//! Raw pointer validation, ownership transfer, and unwind containment.

use crate::{
    abi::{
        J2kCColorInfo, J2kCCompleteness, J2kCComponentInfo, J2kCDecodeOptions, J2kCEncodeOptions,
        J2kCEncodeParams, J2kCEncodeReport, J2kCError, J2kCHeader, J2kCImageInfo,
        J2kCJpegLsEncodeOptions, J2kCJpegLsInfo, J2kCOpenOptions, J2kCOperationOptions,
        J2kCOutputInfo, J2kCRegionPlan, J2kCRleLayout, J2kCRleReport, J2K_ABI_MISMATCH,
        J2K_ABI_VERSION, J2K_BUFFER_TOO_SMALL, J2K_INTERNAL_ERROR, J2K_INVALID_ARGUMENT,
        J2K_INVALID_INPUT, J2K_PANIC,
    },
    decoder::Decoder,
    encode::{encode, EncodeParams},
    error::{Error, Result},
    jpegls,
    operations::OperationRequest,
    rle,
};
use std::{
    cell::UnsafeCell,
    ffi::{c_char, c_void},
    mem::{align_of, size_of},
    panic::{catch_unwind, AssertUnwindSafe},
    ptr, slice,
    sync::atomic::{
        AtomicU8,
        Ordering::{Acquire, Release},
    },
};

/// Opaque decoder. Never instantiate, copy, dereference, or free it directly.
#[repr(C)]
pub struct J2kCDecoder {
    _private: [u8; 0],
}

/// No call is using the decoder.
const IDLE: u8 = 0;
/// A call is using the decoder; it may be blocked in a row callback.
const BUSY: u8 = 1;
/// A contained panic or invariant failure left the decoder unusable.
const POISONED: u8 = 2;

/// What a `J2kCDecoder` handle points at: the decoder and the state that
/// admits one call to it at a time. A row callback that calls back into its
/// own decoder therefore finds it busy, and is refused instead of aliasing
/// the decoder its caller is using or freeing it under that caller.
struct DecoderCell {
    state: AtomicU8,
    decoder: UnsafeCell<Decoder>,
}

impl DecoderCell {
    fn new(decoder: Decoder) -> Self {
        Self {
            state: AtomicU8::new(IDLE),
            decoder: UnsafeCell::new(decoder),
        }
    }
}

/// Leaves the decoder poisoned unless the call it admitted completes: a
/// panic unwinding out of the call poisons the decoder rather than leaving
/// it busy forever.
struct Admission<'a> {
    state: &'a AtomicU8,
    exit: u8,
}

impl Drop for Admission<'_> {
    fn drop(&mut self) {
        self.state.store(self.exit, Release);
    }
}

/// Opaque shared cancellation token. Cancel may run concurrently; free may not.
#[repr(C)]
pub struct J2kCCancellation {
    _private: [u8; 0],
}

/// Create an uncancelled token. On failure, the output slot is null.
///
/// # Safety
/// `out` is a valid writable slot that owns no live token. Optional `error`
/// storage must be valid, aligned, writable, and disjoint from the slot.
#[no_mangle]
pub unsafe extern "C" fn j2k_cancellation_create(
    out: *mut *mut J2kCCancellation,
    error: *mut J2kCError,
) -> u32 {
    if check_pointer(out).is_ok() {
        // SAFETY: Caller supplies a writable pointer slot; alignment was checked.
        unsafe { out.write(ptr::null_mut()) };
    }
    // SAFETY: The caller supplies valid disjoint storage, checked before use.
    unsafe {
        boundary(error, || {
            check_pointer(out)?;
            out.write(Box::into_raw(Box::new(j2k::J2kCancellationToken::new())).cast());
            Ok(())
        })
    }
}

/// Permanently cancel a token. This may run concurrently with decoding or cancellation.
///
/// # Safety
/// The token must be live for this call, and may not be freed concurrently.
/// Optional writable error storage must be disjoint and exclusively used.
#[no_mangle]
pub unsafe extern "C" fn j2k_cancellation_cancel(
    cancellation: *const J2kCCancellation,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: The caller keeps the token alive; a shared borrow uses atomic cancellation.
    unsafe {
        boundary(error, || {
            let token = cancellation.cast::<j2k::J2kCancellationToken>();
            check_pointer(token)?;
            (&*token).cancel();
            Ok(())
        })
    }
}

/// Free a token and null the caller's slot. A null handle is a no-op.
///
/// # Safety
/// The slot must be valid and contain null or a token created by this library.
/// No call may use or cancel the token concurrently with free. Optional error
/// storage must be valid and disjoint from the slot and token.
#[no_mangle]
pub unsafe extern "C" fn j2k_cancellation_free(
    cancellation: *mut *mut J2kCCancellation,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: The caller transfers exclusive token ownership through a valid slot.
    unsafe {
        boundary(error, || {
            check_pointer(cancellation)?;
            let token = cancellation.read().cast::<j2k::J2kCancellationToken>();
            if !token.is_null() {
                check_pointer(token)?;
                cancellation.write(ptr::null_mut());
                drop(Box::from_raw(token));
            }
            Ok(())
        })
    }
}

unsafe fn operation_request(
    options: *const J2kCOperationOptions,
    dimensions: (u32, u32),
) -> Result<OperationRequest> {
    // SAFETY: Caller guarantees a readable ABI prefix and any referenced live token.
    unsafe {
        let options = read_options(options)?;
        let cancellation = if options.cancellation.is_null() {
            None
        } else {
            let token = options.cancellation.cast::<j2k::J2kCancellationToken>();
            check_pointer(token)?;
            // Own a token clone before any long-running codec work begins.
            Some((&*token).clone())
        };
        OperationRequest::new(options, dimensions, cancellation)
    }
}

/// Prepare immutable input facts for later native exact operations.
/// This explicit input preparation is outside per-operation limits/cancellation;
/// without it, the first native operation prepares the source under its own controls.
///
/// # Safety
/// The decoder is live and exclusively used. Optional writable error storage
/// must be valid, aligned, and disjoint from the decoder.
#[no_mangle]
pub unsafe extern "C" fn j2k_decoder_prepare_operations(
    decoder: *mut J2kCDecoder,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: The caller owns a live decoder exclusively; the boundary validates it.
    unsafe { boundary(error, || with_decoder(decoder, Decoder::prepare_operations)) }
}

/// Plan an exact native or sRGB region without allocating pixel output.
///
/// # Safety
/// The decoder is live and exclusively used. Options (or null) and their token
/// are readable and live for the call. `out` is a writable initialized ABI
/// structure. Optional error storage and every argument are valid and disjoint.
#[no_mangle]
pub unsafe extern "C" fn j2k_decoder_plan_region(
    decoder: *mut J2kCDecoder,
    options: *const J2kCOperationOptions,
    out: *mut J2kCRegionPlan,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: Valid disjoint storage is the caller's contract; check ABI prefixes first.
    unsafe {
        boundary(error, || {
            validate_struct(out)?;
            with_decoder(decoder, |state| {
                let request = operation_request(options, state.image_size())?;
                out.write(state.plan_operation(&request)?);
                Ok(())
            })
        })
    }
}

/// Decode an exact region into a caller-owned strided buffer. No bytes are
/// written on failure. Optional `out` receives actual output metadata/warnings.
///
/// # Safety
/// Same handle/options/token requirements as [`j2k_decoder_plan_region`].
/// `output` covers `output_len` writable bytes. Optional `out` is an initialized
/// writable ABI structure. All input/output/diagnostic storage is disjoint.
#[no_mangle]
pub unsafe extern "C" fn j2k_decoder_decode_region_into(
    decoder: *mut J2kCDecoder,
    options: *const J2kCOperationOptions,
    output: *mut u8,
    output_len: usize,
    stride: usize,
    out: *mut J2kCOutputInfo,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: The caller supplies live non-overlapping storage; validate spans before slicing.
    unsafe {
        boundary(error, || {
            if !out.is_null() {
                validate_struct(out)?;
            }
            check_bytes(output, output_len)?;
            with_decoder(decoder, |state| {
                let request = operation_request(options, state.image_size())?;
                let input = std::sync::Arc::clone(&state.bytes);
                let prepared = state.prepare_region(&request, &input)?;
                let required = state.operation_output_span(&request, prepared.0.output, stride)?;
                if output_len < required {
                    return Err(Error::new(
                        J2K_BUFFER_TOO_SMALL,
                        "output buffer is shorter than the requested region",
                    ));
                }
                let info = state.decode_operation(
                    &request,
                    prepared,
                    slice::from_raw_parts_mut(output, required),
                    stride,
                )?;
                if !out.is_null() {
                    out.write(info);
                }
                Ok(())
            })
        })
    }
}

/// Bound derived native operation plans retained by this decoder; zero disables caching.
/// Original input preparation and encoded input are separate owners.
///
/// # Safety
/// The decoder is live and exclusively used. Optional error storage is valid,
/// aligned, writable, and disjoint from decoder storage.
#[no_mangle]
pub unsafe extern "C" fn j2k_decoder_set_operation_cache_limit(
    decoder: *mut J2kCDecoder,
    bytes: usize,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: The caller keeps the decoder live and grants exclusive access.
    unsafe {
        boundary(error, || {
            with_decoder(decoder, |state| {
                state.session.set_operation_cache_limit_bytes(bytes);
                Ok(())
            })
        })
    }
}

/// Return the C ABI revision.
#[no_mangle]
pub extern "C" fn j2k_abi_version() -> u32 {
    J2K_ABI_VERSION
}

/// Return an immutable, process-lifetime NUL-terminated library version string.
#[no_mangle]
pub extern "C" fn j2k_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

/// Inspect and copy an encoded input into a new CPU decoder.
///
/// # Safety
/// Non-null arguments must point to valid, appropriately aligned allocations.
/// `input` must cover `input_len` readable bytes. `out` must be a writable pointer
/// slot that does not own a live decoder. Options must contain a readable ABI
/// header and the prefix declared by it. All output arguments must be disjoint
/// from each other and all inputs. `options` and `error` may be null.
#[no_mangle]
pub unsafe extern "C" fn j2k_decoder_open(
    input: *const u8,
    input_len: usize,
    options: *const J2kCOpenOptions,
    out: *mut *mut J2kCDecoder,
    error: *mut J2kCError,
) -> u32 {
    if check_pointer(out).is_ok() {
        // SAFETY: `out` is a non-null, aligned, writable slot by contract. Clearing it before
        // `error` is validated keeps the null-on-failure promise for every failure.
        unsafe { out.write(ptr::null_mut()) };
    }
    // SAFETY: Caller provides the valid storage documented above; prefixes and lengths are checked before access.
    unsafe {
        boundary(error, || {
            check_pointer(out)?;
            let options = read_options(options)?;
            if input_len as u64 > Decoder::input_limit(options)? {
                return Err(Error::limit("encoded input exceeds max_input_bytes"));
            }
            check_bytes(input, input_len)?;
            if input_len == 0 {
                return Err(Error::new(J2K_INVALID_INPUT, "encoded input is empty"));
            }
            let state = Decoder::open(slice::from_raw_parts(input, input_len), options)?;
            out.write(Box::into_raw(Box::new(DecoderCell::new(state))).cast());
            Ok(())
        })
    }
}

/// Release a decoder and set the caller's slot to null. A null handle is a no-op.
/// A decoder a call is still using (closed from that call's row callback) is
/// not released: close returns `J2K_INVALID_ARGUMENT` and leaves the slot as
/// it was, and the decoder can be closed once that call returns.
///
/// # Safety
/// `decoder` must point to a writable slot containing null or a live handle from
/// this library. No other thread may use the handle during destruction, and no
/// call may use it later. `error`, if non-null, must be writable and disjoint
/// from the handle and slot.
#[no_mangle]
pub unsafe extern "C" fn j2k_decoder_close(
    decoder: *mut *mut J2kCDecoder,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: Slot ownership and exclusivity are the caller's obligations.
    unsafe {
        boundary(error, || {
            check_pointer(decoder)?;
            let handle = decoder.read().cast::<DecoderCell>();
            if !handle.is_null() {
                check_pointer(handle)?;
                // Only the atomic state is read: a busy decoder's call holds
                // the decoder itself.
                if (&*handle).state.load(Acquire) == BUSY {
                    return Err(Error::argument(
                        "decoder is in use by a call in progress; close it after that call returns",
                    ));
                }
                decoder.write(ptr::null_mut());
                drop(Box::from_raw(handle));
            }
            Ok(())
        })
    }
}

/// Read source image metadata.
///
/// # Safety
/// The handle must be live and exclusively used for this call. `out` must be a
/// writable, initialized ABI structure. `error` may be null; otherwise it must
/// be writable. Arguments must be aligned, valid, and non-overlapping.
#[no_mangle]
pub unsafe extern "C" fn j2k_decoder_info(
    decoder: *mut J2kCDecoder,
    out: *mut J2kCImageInfo,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: Caller supplies exclusive live storage; validate the output prefix before mutation.
    unsafe {
        boundary(error, || {
            validate_struct(out)?;
            with_decoder(decoder, |state| {
                out.write(state.info());
                Ok(())
            })
        })
    }
}

/// Report which reductions of the decoder's input decode exactly.
///
/// Meant for decoders opened with `J2K_OPEN_PARTIAL`. Reads the packet
/// headers of every tile without decoding samples.
///
/// # Safety
/// Same storage and exclusivity requirements as [`j2k_decoder_info`].
#[no_mangle]
pub unsafe extern "C" fn j2k_decoder_completeness(
    decoder: *mut J2kCDecoder,
    out: *mut J2kCCompleteness,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: Caller supplies exclusive live storage; validate the output prefix before mutation.
    unsafe {
        boundary(error, || {
            validate_struct(out)?;
            with_decoder(decoder, |state| {
                let report = state.completeness()?;
                out.write(report);
                Ok(())
            })
        })
    }
}

/// Read precision and sampling of a zero-based source component.
///
/// # Safety
/// Same storage and exclusivity requirements as [`j2k_decoder_info`].
#[no_mangle]
pub unsafe extern "C" fn j2k_decoder_component_info(
    decoder: *mut J2kCDecoder,
    index: u32,
    out: *mut J2kCComponentInfo,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: Caller supplies live disjoint storage; validate the output prefix before mutation.
    unsafe {
        boundary(error, || {
            validate_struct(out)?;
            with_decoder(decoder, |state| {
                out.write(state.component(index)?);
                Ok(())
            })
        })
    }
}

/// Read the colour specification decoding applies: the file's first COLR box.
///
/// # Safety
/// Same storage and exclusivity requirements as [`j2k_decoder_info`].
#[no_mangle]
pub unsafe extern "C" fn j2k_decoder_color_info(
    decoder: *mut J2kCDecoder,
    out: *mut J2kCColorInfo,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: Caller supplies exclusive live storage; validate the output prefix before mutation.
    unsafe {
        boundary(error, || {
            validate_struct(out)?;
            with_decoder(decoder, |state| {
                out.write(state.color_info());
                Ok(())
            })
        })
    }
}

/// Copy the ICC profile decoding applies into caller-owned storage.
///
/// # Safety
/// The decoder must be live and exclusively used. `output` must cover
/// `output_len` writable bytes disjoint from every other argument. `error` may
/// be null; otherwise it must be writable.
#[no_mangle]
pub unsafe extern "C" fn j2k_decoder_icc_profile(
    decoder: *mut J2kCDecoder,
    output: *mut u8,
    output_len: usize,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: Caller supplies live disjoint storage; the copy is bounded by the checked length.
    unsafe {
        boundary(error, || {
            check_bytes(output, output_len)?;
            with_decoder(decoder, |state| {
                let profile = state.icc_profile().ok_or_else(|| {
                    Error::argument("the applied colour specification has no ICC profile")
                })?;
                if output_len < profile.len() {
                    return Err(Error::new(
                        J2K_BUFFER_TOO_SMALL,
                        "output is shorter than the ICC profile",
                    ));
                }
                ptr::copy_nonoverlapping(profile.as_ptr(), output, profile.len());
                Ok(())
            })
        })
    }
}

/// Prepare a decode request and report its exact native output layout.
///
/// # Safety
/// Same requirements as [`j2k_decoder_info`]. `options` may be null, otherwise
/// it must contain a valid readable structure prefix disjoint from outputs.
#[no_mangle]
pub unsafe extern "C" fn j2k_decoder_output_info(
    decoder: *mut J2kCDecoder,
    options: *const J2kCDecodeOptions,
    out: *mut J2kCOutputInfo,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: the caller supplies a live decoder and disjoint versioned output storage.
    unsafe { write_decode_info(decoder, options, out, error, Decoder::prepare) }
}

/// # Safety
/// The decoder must be live and exclusive. All supplied pointers must meet the
/// lifetime, size and disjointness requirements of `j2k_decoder_output_info`.
unsafe fn write_decode_info(
    decoder: *mut J2kCDecoder,
    options: *const J2kCDecodeOptions,
    out: *mut J2kCOutputInfo,
    error: *mut J2kCError,
    query: impl FnOnce(&mut Decoder, J2kCDecodeOptions) -> Result<J2kCOutputInfo>,
) -> u32 {
    // SAFETY: the caller guarantees disjoint live storage; check both versioned
    // structures and the handle before writing the successful query result.
    unsafe {
        boundary(error, || {
            validate_struct(out)?;
            let options = read_options(options)?;
            with_decoder(decoder, |state| {
                out.write(query(state, options)?);
                Ok(())
            })
        })
    }
}

/// Decode native interleaved samples into a caller-owned strided byte buffer.
///
/// # Safety
/// The decoder must be live and exclusively used. `output` must cover
/// `output_len` writable bytes and must not overlap any other argument. Options
/// and optional error storage follow [`j2k_decoder_output_info`].
#[no_mangle]
pub unsafe extern "C" fn j2k_decoder_decode_into(
    decoder: *mut J2kCDecoder,
    options: *const J2kCDecodeOptions,
    output: *mut u8,
    output_len: usize,
    stride: usize,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: Caller owns the destination and handle; validate sizes before making a mutable slice.
    unsafe {
        boundary(error, || {
            let options = read_options(options)?;
            check_bytes(output, output_len)?;
            with_decoder(decoder, |state| {
                let info = state.prepare(options)?;
                let required = state.check_output_span(info, stride, output_len)?;
                state.decode_prepared(slice::from_raw_parts_mut(output, required), stride)
            })
        })
    }
}

/// Replace the codestream a persistent decoder holds, keeping
/// its threads, session, settings, and limits. Inspection fully
/// validates the new input before any state is replaced, so a failed feed
/// keeps the previous codestream inspectable and decodable. The same limits
/// and signature checks as [`j2k_decoder_open`] apply.
///
/// # Safety
/// The decoder must be live and exclusively used. `input` must cover
/// `input_len` readable bytes and must not overlap decoder storage. `error`
/// follows [`j2k_decoder_output_info`].
#[no_mangle]
pub unsafe extern "C" fn j2k_decoder_feed(
    decoder: *mut J2kCDecoder,
    input: *const u8,
    input_len: usize,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: Caller provides the readable input documented above; lengths are
    // checked before any byte is read.
    unsafe {
        boundary(error, || {
            check_bytes(input, input_len)?;
            if input_len == 0 {
                return Err(Error::new(J2K_INVALID_INPUT, "encoded input is empty"));
            }
            with_decoder(decoder, |state| {
                state.feed(slice::from_raw_parts(input, input_len))
            })
        })
    }
}

/// The compressed transfer syntax class of the held codestream,
/// one of the `J2K_SYNTAX_*` values.
///
/// # Safety
/// The decoder must be live and exclusively used. `out` must be a writable,
/// aligned `uint32_t` slot, disjoint from decoder storage. `error` follows
/// [`j2k_decoder_output_info`].
#[no_mangle]
pub unsafe extern "C" fn j2k_decoder_transfer_syntax(
    decoder: *mut J2kCDecoder,
    out: *mut u32,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: Caller provides the writable slot documented above.
    unsafe {
        boundary(error, || {
            check_pointer(out)?;
            with_decoder(decoder, |state| {
                out.write(state.transfer_syntax());
                Ok(())
            })
        })
    }
}

/// The native output layout of a full-image, full-resolution
/// request, derived from header facts alone without the batch engine's
/// per-image planning. Covers raw codestreams with one or three unsigned
/// components of equal 8- to 16-bit precision, without uniform component
/// subsampling; any other request
/// returns `J2K_UNSUPPORTED` and callers keep [`j2k_decoder_output_info`] as
/// their general route. Sub-8-bit samples stay on the batch route because the
/// core decoder widens them to the full 8-bit container range.
///
/// # Safety
/// Same requirements as [`j2k_decoder_output_info`].
#[no_mangle]
pub unsafe extern "C" fn j2k_decoder_output_info_native(
    decoder: *mut J2kCDecoder,
    options: *const J2kCDecodeOptions,
    out: *mut J2kCOutputInfo,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: the caller supplies a live decoder and disjoint versioned output storage.
    unsafe {
        write_decode_info(decoder, options, out, error, |decoder, options| {
            decoder.output_info_native(options)
        })
    }
}

/// Decode a full-image, full-resolution request through the
/// core whole-image decoder, skipping the batch engine's per-image planning.
/// For layouts [`j2k_decoder_output_info_native`] represents, the output bytes
/// equal those of [`j2k_decoder_decode_into`] on the same codestream. Any
/// other request returns `J2K_UNSUPPORTED`.
///
/// The core decoder writes directly into the caller's buffer, so a failure
/// during pixel decode may leave some output rows written. Check the returned
/// status before using any output.
///
/// # Safety
/// Same requirements as [`j2k_decoder_decode_into`].
#[no_mangle]
pub unsafe extern "C" fn j2k_decoder_decode_full_into(
    decoder: *mut J2kCDecoder,
    options: *const J2kCDecodeOptions,
    output: *mut u8,
    output_len: usize,
    stride: usize,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: the caller owns the handle and a disjoint output region of output_len bytes.
    unsafe {
        decode_full_into(
            decoder,
            options,
            output,
            output_len,
            stride,
            error,
            Decoder::decode_full_core,
        )
    }
}

/// # Safety
/// The handle and output must be exclusive, and the options and error record
/// must meet the pointer contract of `j2k_decoder_decode_full_into`.
unsafe fn decode_full_into(
    decoder: *mut J2kCDecoder,
    options: *const J2kCDecodeOptions,
    output: *mut u8,
    output_len: usize,
    stride: usize,
    error: *mut J2kCError,
    decode: impl FnOnce(&mut Decoder, J2kCDecodeOptions, &mut [u8], usize) -> Result<J2kCOutputInfo>,
) -> u32 {
    // SAFETY: validate the byte range before forming its exclusive slice.
    // The caller keeps that range and the decoder live throughout the call.
    unsafe {
        boundary(error, || {
            let options = read_options(options)?;
            check_bytes(output, output_len)?;
            with_decoder(decoder, |state| {
                decode(
                    state,
                    options,
                    slice::from_raw_parts_mut(output, output_len),
                    stride,
                )?;
                Ok(())
            })
        })
    }
}

/// Create the decoder's persistent Metal session. Idempotent; the session is
/// reused by every [`j2k_decoder_metal_decode_into`] call on this decoder.
/// Returns `J2K_UNSUPPORTED` when Metal is unavailable on this host or when
/// the build has no `metal` feature. This symbol is exported in every build.
///
/// # Safety
/// The decoder must be live and exclusively used. `error` follows
/// [`j2k_decoder_output_info`].
#[cfg(feature = "metal")]
#[no_mangle]
pub unsafe extern "C" fn j2k_decoder_metal_init(
    decoder: *mut J2kCDecoder,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: Caller guarantees a live, exclusively used decoder handle.
    unsafe { boundary(error, || with_decoder(decoder, Decoder::metal_init)) }
}

/// Create the decoder's persistent Metal session. This build has no `metal`
/// feature, so the call always reports `J2K_UNSUPPORTED`. This symbol is
/// exported in every build so the ABI does not depend on the feature.
///
/// # Safety
/// The decoder must be live and exclusively used. `error` follows
/// [`j2k_decoder_output_info`].
#[cfg(not(feature = "metal"))]
#[no_mangle]
pub unsafe extern "C" fn j2k_decoder_metal_init(
    decoder: *mut J2kCDecoder,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: Caller guarantees a live, exclusively used decoder handle.
    unsafe {
        boundary(error, || {
            with_decoder(decoder, |_state| {
                Err(Error::new(
                    crate::abi::J2K_UNSUPPORTED,
                    "this build was compiled without the Metal feature",
                ))
            })
        })
    }
}

/// Decode the full image at full resolution on the Metal GPU backend,
/// strictly without CPU fallback, into a caller-owned strided buffer through
/// the session created by [`j2k_decoder_metal_init`]. Every failure leaves the
/// output untouched, and no error path substitutes CPU output for Metal
/// output. Returns `J2K_UNSUPPORTED` without the `metal` feature; this symbol
/// is exported in every build.
///
/// # Safety
/// Same requirements as [`j2k_decoder_decode_into`].
#[cfg(feature = "metal")]
#[no_mangle]
pub unsafe extern "C" fn j2k_decoder_metal_decode_into(
    decoder: *mut J2kCDecoder,
    options: *const J2kCDecodeOptions,
    output: *mut u8,
    output_len: usize,
    stride: usize,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: the caller owns the handle and a disjoint output region of output_len bytes.
    unsafe {
        decode_full_into(
            decoder,
            options,
            output,
            output_len,
            stride,
            error,
            Decoder::metal_decode_full,
        )
    }
}

/// Decode the full image on the Metal GPU backend. This build has no `metal`
/// feature, so the call always reports `J2K_UNSUPPORTED` and leaves the output
/// untouched. This symbol is exported in every build so the ABI does not
/// depend on the feature.
///
/// # Safety
/// Same requirements as [`j2k_decoder_decode_into`].
#[cfg(not(feature = "metal"))]
#[no_mangle]
pub unsafe extern "C" fn j2k_decoder_metal_decode_into(
    decoder: *mut J2kCDecoder,
    options: *const J2kCDecodeOptions,
    output: *mut u8,
    output_len: usize,
    _stride: usize,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: Caller guarantees a live, exclusively used decoder handle; the
    // destination and options are validated before any access.
    unsafe {
        boundary(error, || {
            let _options = read_options(options)?;
            check_bytes(output, output_len)?;
            with_decoder(decoder, |_state| {
                Err(Error::new(
                    crate::abi::J2K_UNSUPPORTED,
                    "this build was compiled without the Metal feature",
                ))
            })
        })
    }
}

/// `j2k_row_callback`: receives one row of `row_bytes` bytes at `row`, valid
/// only during the call. Returns zero to continue and nonzero to stop.
pub type J2kCRowCallback = Option<
    unsafe extern "C" fn(user_data: *mut c_void, y: u32, row: *const u8, row_bytes: usize) -> i32,
>;

/// Report the layout `j2k_decoder_decode_rows` delivers: the full image at full
/// resolution in the native samples `j2k_decoder_output_info` describes.
///
/// # Safety
/// Same requirements as [`j2k_decoder_output_info`].
#[no_mangle]
pub unsafe extern "C" fn j2k_decoder_row_info(
    decoder: *mut J2kCDecoder,
    options: *const J2kCDecodeOptions,
    out: *mut J2kCOutputInfo,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: the caller supplies a live decoder and disjoint versioned output storage.
    unsafe { write_decode_info(decoder, options, out, error, Decoder::row_info) }
}

/// Decode the full image and hand its rows to `callback` in order, once each.
/// The callback must not call back into this decoder: such a call, including
/// [`j2k_decoder_close`], fails with `J2K_INVALID_ARGUMENT` and changes nothing.
///
/// # Safety
/// The decoder must be live and exclusively used. `callback` must be a valid
/// function that may be called with `user_data` from a thread of this library
/// while the call blocks, and must not unwind. `out`, if non-null, must be a
/// writable, initialized ABI structure. Options and `error` follow
/// [`j2k_decoder_output_info`].
#[no_mangle]
pub unsafe extern "C" fn j2k_decoder_decode_rows(
    decoder: *mut J2kCDecoder,
    options: *const J2kCDecodeOptions,
    max_rows_per_stripe: u32,
    callback: J2kCRowCallback,
    user_data: *mut c_void,
    out: *mut J2kCOutputInfo,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: Caller supplies live disjoint storage and a callable callback;
    // prefixes are validated before any row is decoded.
    unsafe {
        boundary(error, || {
            if !out.is_null() {
                validate_struct(out)?;
            }
            let options = read_options(options)?;
            let function = callback.ok_or_else(|| Error::argument("row callback is null"))?;
            let target = RowTarget {
                function,
                user_data,
            };
            let mut consumer = move |y: u32, row: &[u8]| target.call(y, row);
            let info = with_decoder(decoder, |state| {
                state.decode_rows(options, max_rows_per_stripe, &mut consumer)
            })?;
            if !out.is_null() {
                out.write(info);
            }
            Ok(())
        })
    }
}

/// The caller's row callback and its data.
#[derive(Clone, Copy)]
struct RowTarget {
    function: unsafe extern "C" fn(*mut c_void, u32, *const u8, usize) -> i32,
    user_data: *mut c_void,
}

// SAFETY: `j2k_decoder_decode_rows` documents that the callback and its data
// may be used from a library thread while the call blocks; rows are delivered
// one at a time, never concurrently.
unsafe impl Send for RowTarget {}

impl RowTarget {
    /// Hand one row to the callback: whether to continue.
    fn call(self, y: u32, row: &[u8]) -> bool {
        // SAFETY: The caller provides a valid callback; `row` stays valid for the call.
        unsafe { (self.function)(self.user_data, y, row.as_ptr(), row.len()) == 0 }
    }
}

/// Encode interleaved samples losslessly into a buffer this library allocates:
/// [`j2k_encode`] with default lossless parameters and no report.
///
/// # Safety
/// `samples` must cover `samples_len` readable bytes. `options` must be a valid
/// ABI structure. `out` and `out_len` must be writable and disjoint from all
/// other arguments. `error` may be null. Release a successful result with
/// [`j2k_buffer_free`] exactly once.
#[no_mangle]
pub unsafe extern "C" fn j2k_encode_lossless(
    samples: *const u8,
    samples_len: usize,
    options: *const J2kCEncodeOptions,
    out: *mut *mut u8,
    out_len: *mut usize,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: The caller's contract for this call is j2k_encode's with null
    // parameters (lossless defaults) and a null report.
    unsafe {
        j2k_encode(
            samples,
            samples_len,
            options,
            ptr::null(),
            out,
            out_len,
            ptr::null_mut(),
            error,
        )
    }
}

/// Encode interleaved samples with coding parameters into a buffer this
/// library allocates, optionally reporting what the codec measured.
///
/// # Safety
/// As [`j2k_encode_lossless`]. `params` may be null for lossless defaults;
/// otherwise it must be a valid ABI structure whose `targets` cover
/// `target_count` readable values and whose `icc_profile` covers
/// `icc_profile_len` readable bytes. `report` may be null; otherwise it must
/// be a writable, initialized ABI structure disjoint from all other arguments.
#[no_mangle]
pub unsafe extern "C" fn j2k_encode(
    samples: *const u8,
    samples_len: usize,
    options: *const J2kCEncodeOptions,
    params: *const J2kCEncodeParams,
    out: *mut *mut u8,
    out_len: *mut usize,
    report: *mut J2kCEncodeReport,
    error: *mut J2kCError,
) -> u32 {
    if check_pointer(out).is_ok() && check_pointer(out_len).is_ok() {
        // SAFETY: Both slots are non-null, aligned and writable by contract;
        // clearing them first keeps the empty-on-failure promise.
        unsafe {
            out.write(ptr::null_mut());
            out_len.write(0);
        }
    }
    // SAFETY: Caller provides the valid storage documented above; prefixes and lengths are checked before access.
    unsafe {
        boundary(error, || {
            check_pointer(out)?;
            check_pointer(out_len)?;
            if !report.is_null() {
                validate_struct(report)?;
            }
            if options.is_null() {
                return Err(Error::argument("encode options are required"));
            }
            let options = read_options(options)?;
            let params = encode_params(params)?;
            check_bytes(samples, samples_len)?;
            let encoded = encode(
                slice::from_raw_parts(samples, samples_len),
                &options,
                &params,
            )?;
            let bytes = encoded.bytes.into_boxed_slice();
            let length = bytes.len();
            out.write(Box::into_raw(bytes).cast::<u8>());
            out_len.write(length);
            if !report.is_null() {
                report.write(encoded.report);
            }
            Ok(())
        })
    }
}

/// The parameters `params` points at, with its arrays as slices, or lossless
/// defaults for a null pointer.
///
/// # Safety
/// `params` is null or a readable ABI structure whose `targets` and
/// `icc_profile` arrays are readable for their declared lengths while the
/// returned borrow is used.
unsafe fn encode_params<'a>(params: *const J2kCEncodeParams) -> Result<EncodeParams<'a>> {
    if params.is_null() {
        return Ok(EncodeParams::default());
    }
    // SAFETY: Caller supplies a readable structure prefix.
    let fields = unsafe { read_options(params)? };
    let targets = match usize::try_from(fields.target_count) {
        Ok(0) => &[][..],
        Ok(count) => {
            check_slice(fields.targets, count)?;
            // SAFETY: The checked, aligned pointer covers `count` values by contract.
            unsafe { slice::from_raw_parts(fields.targets, count) }
        }
        Err(_) => return Err(Error::argument("target count exceeds the address space")),
    };
    let icc_profile = match (fields.icc_profile.is_null(), fields.icc_profile_len) {
        (true, 0) => None,
        (true, _) => return Err(Error::argument("an ICC profile length without a profile")),
        (false, 0) => return Err(Error::argument("an empty ICC profile")),
        (false, length) => {
            check_bytes(fields.icc_profile, length)?;
            // SAFETY: The checked pointer covers `length` bytes by contract.
            Some(unsafe { slice::from_raw_parts(fields.icc_profile, length) })
        }
    };
    Ok(EncodeParams {
        fields,
        targets,
        icc_profile,
    })
}

/// Read the header metadata of a JPEG-LS codestream without decoding samples.
///
/// # Safety
/// `input` must cover `input_len` readable bytes. `out` must be a writable,
/// initialized ABI structure disjoint from the input. `error` may be null.
#[no_mangle]
pub unsafe extern "C" fn j2k_jpegls_inspect(
    input: *const u8,
    input_len: usize,
    out: *mut J2kCJpegLsInfo,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: Caller provides the valid storage documented above; the prefix
    // and the input span are checked before access.
    unsafe {
        boundary(error, || {
            validate_struct(out)?;
            check_bytes(input, input_len)?;
            out.write(jpegls::inspect(slice::from_raw_parts(input, input_len))?);
            Ok(())
        })
    }
}

/// Decode a JPEG-LS codestream into a caller-owned strided buffer of
/// interleaved samples.
///
/// # Safety
/// `input` must cover `input_len` readable bytes and `output` `output_len`
/// writable bytes; the two must not overlap. `error` may be null.
#[no_mangle]
pub unsafe extern "C" fn j2k_jpegls_decode(
    input: *const u8,
    input_len: usize,
    output: *mut u8,
    output_len: usize,
    stride: usize,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: Caller provides the disjoint storage documented above; both
    // spans are checked before the slices are made.
    unsafe {
        boundary(error, || {
            check_bytes(input, input_len)?;
            check_bytes(output, output_len)?;
            jpegls::decode(
                slice::from_raw_parts(input, input_len),
                slice::from_raw_parts_mut(output, output_len),
                stride,
            )
        })
    }
}

/// Encode interleaved samples as a JPEG-LS codestream into a buffer this
/// library allocates.
///
/// # Safety
/// `samples` must cover `samples_len` readable bytes. `options` must be a
/// valid ABI structure. `out` and `out_len` must be writable and disjoint from
/// all other arguments. `error` may be null. Release a successful result with
/// [`j2k_buffer_free`] exactly once.
#[no_mangle]
pub unsafe extern "C" fn j2k_jpegls_encode(
    samples: *const u8,
    samples_len: usize,
    options: *const J2kCJpegLsEncodeOptions,
    out: *mut *mut u8,
    out_len: *mut usize,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: Caller provides the valid storage documented above.
    unsafe { clear_buffer(out, out_len) };
    // SAFETY: Caller provides the valid storage documented above; the prefix
    // and the sample span are checked before access.
    unsafe {
        boundary(error, || {
            check_pointer(out)?;
            check_pointer(out_len)?;
            if options.is_null() {
                return Err(Error::argument("JPEG-LS encode options are required"));
            }
            let options = read_options(options)?;
            check_bytes(samples, samples_len)?;
            let encoded = jpegls::encode(slice::from_raw_parts(samples, samples_len), &options)?;
            hand_over(encoded, out, out_len);
            Ok(())
        })
    }
}

/// Decode one DICOM RLE Lossless frame into the first `rows * columns *
/// samples_per_pixel * bits_allocated / 8` bytes of a caller-owned buffer.
///
/// # Safety
/// `input` must cover `input_len` readable bytes and `output` `output_len`
/// writable bytes; the two must not overlap. `layout` must be a valid ABI
/// structure. `report` may be null; otherwise it must be a writable,
/// initialized ABI structure disjoint from all other arguments. `error` may be
/// null.
#[no_mangle]
pub unsafe extern "C" fn j2k_rle_decode(
    input: *const u8,
    input_len: usize,
    layout: *const J2kCRleLayout,
    output: *mut u8,
    output_len: usize,
    report: *mut J2kCRleReport,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: Caller provides the disjoint storage documented above; prefixes
    // and spans are checked before access.
    unsafe {
        boundary(error, || {
            if !report.is_null() {
                validate_struct(report)?;
            }
            if layout.is_null() {
                return Err(Error::argument("a DICOM RLE layout is required"));
            }
            let layout = read_options(layout)?;
            check_bytes(input, input_len)?;
            check_bytes(output, output_len)?;
            let findings = rle::decode(
                slice::from_raw_parts(input, input_len),
                &layout,
                slice::from_raw_parts_mut(output, output_len),
            )?;
            if !report.is_null() {
                report.write(findings);
            }
            Ok(())
        })
    }
}

/// Encode one frame of native samples as a DICOM RLE Lossless frame into a
/// buffer this library allocates.
///
/// # Safety
/// As [`j2k_jpegls_encode`], with `layout` a valid ABI structure.
#[no_mangle]
pub unsafe extern "C" fn j2k_rle_encode(
    samples: *const u8,
    samples_len: usize,
    layout: *const J2kCRleLayout,
    out: *mut *mut u8,
    out_len: *mut usize,
    error: *mut J2kCError,
) -> u32 {
    // SAFETY: Caller provides the valid storage documented above.
    unsafe { clear_buffer(out, out_len) };
    // SAFETY: Caller provides the valid storage documented above; the prefix
    // and the sample span are checked before access.
    unsafe {
        boundary(error, || {
            check_pointer(out)?;
            check_pointer(out_len)?;
            if layout.is_null() {
                return Err(Error::argument("a DICOM RLE layout is required"));
            }
            let layout = read_options(layout)?;
            check_bytes(samples, samples_len)?;
            let encoded = rle::encode(slice::from_raw_parts(samples, samples_len), &layout)?;
            hand_over(encoded, out, out_len);
            Ok(())
        })
    }
}

/// Empty the output slots of a buffer-returning call, so a failure leaves
/// them null and zero. Slots that are null or misaligned are left alone; the
/// call then reports them.
///
/// # Safety
/// Non-null, aligned slots must be writable.
unsafe fn clear_buffer(out: *mut *mut u8, out_len: *mut usize) {
    if check_pointer(out).is_ok() && check_pointer(out_len).is_ok() {
        // SAFETY: Both slots are non-null, aligned and writable by contract.
        unsafe {
            out.write(ptr::null_mut());
            out_len.write(0);
        }
    }
}

/// Give `bytes` to the caller, who releases them with [`j2k_buffer_free`].
///
/// # Safety
/// `out` and `out_len` are checked, writable slots.
unsafe fn hand_over(bytes: Vec<u8>, out: *mut *mut u8, out_len: *mut usize) {
    let bytes = bytes.into_boxed_slice();
    let length = bytes.len();
    // SAFETY: The caller checked both slots; `j2k_buffer_free` rebuilds the
    // boxed slice from this pointer and length.
    unsafe {
        out.write(Box::into_raw(bytes).cast::<u8>());
        out_len.write(length);
    }
}

/// Release a buffer from [`j2k_encode`], [`j2k_encode_lossless`],
/// [`j2k_jpegls_encode`] or [`j2k_rle_encode`]. A null buffer is a no-op.
///
/// # Safety
/// `data` must be null or a buffer this library returned, with the length it
/// returned, not yet released.
#[no_mangle]
pub unsafe extern "C" fn j2k_buffer_free(data: *mut u8, length: usize) {
    if !data.is_null() {
        // SAFETY: An encode function made this pointer and length from a
        // boxed slice, which the caller hands back once.
        drop(unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(data, length)) });
    }
}

fn check_pointer<T>(pointer: *const T) -> Result<()> {
    if pointer.is_null() || !(pointer as usize).is_multiple_of(align_of::<T>()) {
        return Err(Error::argument("required pointer is null or misaligned"));
    }
    Ok(())
}

fn check_bytes(pointer: *const u8, length: usize) -> Result<()> {
    check_slice(pointer, length)
}

/// A non-null, aligned pointer to `length` values within the address space.
fn check_slice<T>(pointer: *const T, length: usize) -> Result<()> {
    check_pointer(pointer)?;
    let bytes = length.saturating_mul(size_of::<T>());
    if bytes > isize::MAX as usize || (pointer as usize).checked_add(bytes).is_none() {
        return Err(Error::argument(
            "buffer length exceeds the host address space",
        ));
    }
    Ok(())
}

// T must be one of this crate's repr(C) structs starting with J2kCHeader.
unsafe fn validate_struct<T>(pointer: *const T) -> Result<()> {
    check_pointer(pointer)?;
    // SAFETY: Caller promises a readable header; all internal calls use header-prefixed ABI structs.
    let header = unsafe { pointer.cast::<J2kCHeader>().read() };
    if header.abi_version != J2K_ABI_VERSION || (header.struct_size as usize) < size_of::<T>() {
        return Err(Error::new(
            J2K_ABI_MISMATCH,
            "unsupported ABI version or structure too small",
        ));
    }
    Ok(())
}

unsafe fn read_options<T: Copy + Default>(pointer: *const T) -> Result<T> {
    if pointer.is_null() {
        return Ok(T::default());
    }
    // SAFETY: Caller supplies a readable prefix; internal uses are restricted to header-prefixed option types.
    unsafe {
        validate_struct(pointer)?;
        Ok(pointer.read())
    }
}

/// Run `operation` on the decoder behind a handle, admitting one call at a
/// time. A decoder busy with another call (one blocked in a row callback that
/// called back in) or poisoned refuses the call before the decoder is touched.
unsafe fn with_decoder<T>(
    pointer: *mut J2kCDecoder,
    operation: impl FnOnce(&mut Decoder) -> Result<T>,
) -> Result<T> {
    let pointer = pointer.cast::<DecoderCell>();
    check_pointer(pointer)?;
    // SAFETY: A live handle was allocated as Box<DecoderCell>; a shared borrow
    // touches only the atomic state until that state admits this call.
    let cell = unsafe { &*pointer };
    match cell.state.compare_exchange(IDLE, BUSY, Acquire, Acquire) {
        Ok(_) => {}
        Err(BUSY) => {
            return Err(Error::argument(
                "decoder is in use by a call in progress; a row callback must not call back into its decoder",
            ))
        }
        Err(_) => {
            return Err(Error::new(
                J2K_PANIC,
                "decoder is poisoned; close it and create a new one",
            ))
        }
    }
    let mut admission = Admission {
        state: &cell.state,
        exit: POISONED,
    };
    // SAFETY: The BUSY state this call set gives it the only access to the
    // decoder until `admission` releases that state.
    let decoder = unsafe { &mut *cell.decoder.get() };
    let result = operation(decoder);
    if !matches!(&result, Err(error) if matches!(error.code, J2K_PANIC | J2K_INTERNAL_ERROR)) {
        admission.exit = IDLE;
    }
    drop(admission);
    result
}

unsafe fn boundary(error: *mut J2kCError, operation: impl FnOnce() -> Result<()>) -> u32 {
    if !error.is_null() && check_pointer(error).is_err() {
        return J2K_INVALID_ARGUMENT;
    }
    let result = match catch_unwind(AssertUnwindSafe(operation)) {
        Ok(result) => result,
        Err(payload) => {
            // A custom panic payload may panic again during Drop.
            std::mem::forget(payload);
            Err(Error::new(
                J2K_PANIC,
                "Rust panic contained at the C ABI boundary",
            ))
        }
    };
    let diagnostic = result
        .err()
        .map_or_else(J2kCError::default, |value| value.diagnostic());
    let code = diagnostic.code;
    if !error.is_null() {
        // SAFETY: Caller provides disjoint writable error storage; alignment was checked above.
        unsafe {
            error.write(diagnostic);
        }
    }
    code
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unwinding_is_contained_and_poisoned_decoder_cannot_be_reused() {
        let samples = [1_u8; 16];
        let image = j2k::encode_j2k_lossless(
            j2k::J2kLosslessSamples::new(&samples, 4, 4, 1, 8, false).unwrap(),
            &j2k::J2kLosslessEncodeOptions::default(),
        )
        .unwrap();
        let mut cell =
            DecoderCell::new(Decoder::open(&image.codestream, J2kCOpenOptions::default()).unwrap());
        let handle = ptr::from_mut(&mut cell).cast();
        let mut error = J2kCError::default();
        // SAFETY: Stack decoder is exclusively borrowed and is not passed to close.
        let status = unsafe {
            boundary(&raw mut error, || {
                with_decoder(handle, |_| panic!("test panic"))
            })
        };
        assert_eq!(status, J2K_PANIC);
        // SAFETY: Same live exclusive stack decoder, now poisoned.
        let status = unsafe { boundary(&raw mut error, || with_decoder(handle, |_| Ok(()))) };
        assert_eq!(status, J2K_PANIC);
        assert_eq!(error.code, status);
        // SAFETY: Reset through the same raw handle so the stack borrow stays valid.
        unsafe { (*handle.cast::<DecoderCell>()).state.store(IDLE, Release) };
        // SAFETY: Same live exclusive stack decoder; an invariant failure also poisons it.
        let status = unsafe {
            boundary(&raw mut error, || {
                with_decoder(handle, |_| Err::<(), _>(Error::internal("test")))
            })
        };
        assert_eq!(status, J2K_INTERNAL_ERROR);
        // SAFETY: Same live exclusive stack decoder, now poisoned.
        let status = unsafe { boundary(&raw mut error, || with_decoder(handle, |_| Ok(()))) };
        assert_eq!(status, J2K_PANIC);
        // Diagnostics truncate at a UTF-8 boundary and stay NUL-terminated.
        let message = Error::new(J2K_INTERNAL_ERROR, "\u{e9}".repeat(200))
            .diagnostic()
            .message
            .map(|c| u8::from_ne_bytes(c.to_ne_bytes()));
        assert_eq!(
            (&message[252..254], &message[254..]),
            ("\u{e9}".as_bytes(), &[0_u8, 0][..])
        );
    }
}
