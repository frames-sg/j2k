// SPDX-License-Identifier: MIT OR Apache-2.0

//! A binary heap in a slice: the least element is at the front, the children of
//! element i are at 2i + 1 and 2i + 2.

/// Puts elements in any order into heap order.
pub(super) fn build<T: Copy, K: Ord>(heap: &mut [T], key: impl Fn(&T) -> K) {
    for parent in (0..heap.len() / 2).rev() {
        sift_down(heap, parent, &key);
    }
}

/// Restores the heap order after the element at `at` has become larger.
pub(super) fn sift_down<T: Copy, K: Ord>(heap: &mut [T], mut at: usize, key: impl Fn(&T) -> K) {
    let Some(&moving) = heap.get(at) else {
        return;
    };
    let moving_key = key(&moving);
    while let Some((child, least)) = least_child(heap, at, &key) {
        if moving_key <= key(&least) {
            break;
        }
        heap[at] = least;
        at = child;
    }
    heap[at] = moving;
}

/// The smaller child of the element at `at` and its place.
fn least_child<T: Copy, K: Ord>(
    heap: &[T],
    at: usize,
    key: impl Fn(&T) -> K,
) -> Option<(usize, T)> {
    let left = 2 * at + 1;
    let &first = heap.get(left)?;
    match heap.get(left + 1) {
        Some(&second) if key(&second) < key(&first) => Some((left + 1, second)),
        _ => Some((left, first)),
    }
}

#[cfg(test)]
mod tests {
    use super::{build, sift_down};
    extern crate std;
    use std::vec::Vec;

    /// All lists of up to 7 numbers below 4: taken out one by one, and with the
    /// least one replaced by each larger number.
    #[test]
    fn gives_every_short_list_in_order() {
        for length in 0..=7_u32 {
            for code in 0..4_u32.pow(length) {
                let list = (0..length).map(|i| (code >> (2 * i)) & 3);
                let mut heap: Vec<u32> = list.collect();
                build(&mut heap, |&v| v);
                for larger in 0..=4 {
                    let mut heap = heap.clone();
                    if let Some(least) = heap.first_mut() {
                        *least = larger.max(*least);
                    }
                    let mut expected = heap.clone();
                    expected.sort_unstable();
                    sift_down(&mut heap, 0, |&v| v);
                    assert_eq!(empty(heap), expected);
                }
            }
        }
    }

    fn empty(mut heap: Vec<u32>) -> Vec<u32> {
        let mut found = Vec::new();
        while let Some(&least) = heap.first() {
            found.push(least);
            heap.swap_remove(0);
            sift_down(&mut heap, 0, |&v| v);
        }
        found
    }
}
