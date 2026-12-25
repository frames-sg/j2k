// SPDX-License-Identifier: MIT OR Apache-2.0

use core::iter::FusedIterator;
use core::ops::Range;

/// A list decoded lazily from the input. The parser has already checked every
/// item, so [`get`](View::get) returns `None` only past the end and
/// [`iter`](View::iter) yields exactly [`len`](View::len) items.
pub(crate) trait View: Copy {
    type Item;

    fn len(&self) -> usize;

    /// The item at `index`, found in constant time.
    fn get(&self, index: usize) -> Option<Self::Item>;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn iter(&self) -> Items<Self> {
        Items {
            view: *self,
            indices: 0..self.len(),
        }
    }
}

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
