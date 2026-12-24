// SPDX-License-Identifier: MIT OR Apache-2.0

//! Lists that stay in the input and are decoded item by item.

use core::iter::FusedIterator;
use core::ops::Range;

/// A list whose items are decoded from the input when they are asked for.
///
/// The parser that made the list has already checked every item, so
/// [`get`](View::get) gives `None` only for an index past the end, and
/// [`len`](View::len) is the number of items that [`iter`](View::iter) gives.
/// A caller can reserve memory for `len` items before it copies them.
pub(crate) trait View: Copy {
    /// What the list holds.
    type Item;

    /// The number of items.
    fn len(&self) -> usize;

    /// The item at `index`, found in constant time.
    fn get(&self, index: usize) -> Option<Self::Item>;

    /// Whether there are no items.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// All items in order.
    fn iter(&self) -> Items<Self> {
        Items {
            view: *self,
            indices: 0..self.len(),
        }
    }
}

/// The iterator of every [`View`].
#[derive(Clone, Debug)]
pub(crate) struct Items<V> {
    view: V,
    indices: Range<usize>,
}

impl<V: View> Iterator for Items<V> {
    type Item = V::Item;

    fn next(&mut self) -> Option<V::Item> {
        self.indices.next().and_then(|index| self.view.get(index))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.indices.size_hint()
    }
}

impl<V: View> ExactSizeIterator for Items<V> {}

impl<V: View> FusedIterator for Items<V> {}
