// SPDX-License-Identifier: MIT OR Apache-2.0

//! `Decoder::inspect` allocates nothing, whatever it reads or rejects.
//!
//! This binary installs a global allocator that counts the allocations made
//! on each thread, so a measurement sees only its own thread's work.

use core::cell::Cell;
use std::alloc::{GlobalAlloc, Layout, System};

use j2k_jpeg::Decoder;
use j2k_test_support as fixtures;

struct CountingAllocator;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

/// Count one allocation on this thread. A thread being torn down has no
/// counter left, and nothing measures it.
fn count_allocation() {
    ALLOCATIONS
        .try_with(|count| count.set(count.get() + 1))
        .unwrap_or_default();
}

// SAFETY: every operation forwards to `System` with the caller's pointer,
// layout, and size unchanged; the counter is a const-initialized
// thread-local `Cell` that never allocates.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count_allocation();
        // SAFETY: forwards the caller's valid layout unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count_allocation();
        // SAFETY: forwards the caller's valid layout unchanged.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: forwards the pointer and its original layout unchanged.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count_allocation();
        // SAFETY: forwards the pointer, its original layout, and the
        // requested size unchanged.
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOCATOR: CountingAllocator = CountingAllocator;

/// Inputs of every frame kind, intact, cut short, and malformed.
fn inputs() -> Vec<(String, Vec<u8>)> {
    let mut intact = vec![
        ("baseline".to_owned(), fixtures::minimal_baseline_jpeg()),
        (
            "restart".to_owned(),
            fixtures::minimal_baseline_jpeg_with_restart_interval(1),
        ),
        ("progressive".to_owned(), fixtures::progressive_8x8_jpeg()),
        (
            "12-bit progressive".to_owned(),
            fixtures::progressive_12bit_rgb_8x8_jpeg(),
        ),
        (
            "12-bit extended".to_owned(),
            fixtures::extended_12bit_grayscale_8x8_jpeg(),
        ),
        (
            "lossless".to_owned(),
            fixtures::lossless_restart_predictor_rgb_3x3_jpeg(1),
        ),
    ];
    intact.extend(
        fixtures::scaled_matrix_cases()
            .into_iter()
            .map(|case| (case.name.to_owned(), case.jpeg.to_vec())),
    );
    intact.extend(
        fixtures::lossless_matrix_cases()
            .into_iter()
            .map(|case| (case.name.to_owned(), case.jpeg.to_vec())),
    );
    let mut inputs = Vec::new();
    for (name, bytes) in intact {
        for cut in (2..bytes.len()).step_by(bytes.len() / 31 + 1) {
            inputs.push((format!("{name} cut at {cut}"), bytes[..cut].to_vec()));
        }
        let mut bad_table = bytes.clone();
        bad_table.splice(2..2, [0xff, 0xc4, 0x00, 0x05, 0x24, 0, 0]);
        inputs.push((format!("{name} with a bad DHT"), bad_table));
        inputs.push((name, bytes));
    }
    inputs
}

/// Inspection reads the header, counts scans, validates tables, and builds
/// `Info` and any error without allocating.
#[test]
fn inspect_allocates_nothing() {
    let inputs = inputs();
    let mut successes = 0usize;
    for (name, bytes) in &inputs {
        let (result, allocations) = allocations_during(|| Decoder::inspect(bytes));
        assert_eq!(allocations, 0, "{name}: {result:?}");
        successes += usize::from(result.is_ok());
    }
    assert!(
        successes > inputs.len() / 2,
        "{successes} of {}",
        inputs.len()
    );

    // The meter works: the full header parse keeps tables and scans.
    let progressive = fixtures::progressive_8x8_jpeg();
    let (parsed, allocations) = allocations_during(|| j2k_jpeg::JpegView::parse(&progressive));
    assert!(parsed.is_ok());
    assert!(allocations > 0, "the full parse allocates");
}

/// `run`'s result and the allocations it made on this thread.
fn allocations_during<T>(run: impl FnOnce() -> T) -> (T, usize) {
    let before = ALLOCATIONS.with(Cell::get);
    let result = run();
    (result, ALLOCATIONS.with(Cell::get) - before)
}
