// SPDX-License-Identifier: MIT OR Apache-2.0

use core::cmp::Ordering;

use crate::j2c::transform::lanes::Lanes;
use crate::j2c::transform::lifting::{Filter, Pair};

/// Largest `Lanes::LEN` in use (`f32` with 512-bit vectors).
pub(crate) const MAX_LANES: usize = 16;
/// Samples needed beyond the end of a line, Tables F.3 and F.9.
const BEYOND: usize = 4;

/// Pair `k` starts at sample `2 * LEN * k`.
pub(crate) trait Track<L: Lanes> {
    fn sample(&self, i: usize) -> L::Sample;
    fn set_sample(&mut self, i: usize, value: L::Sample);
    fn read(&self, token: L::Token, k: usize) -> Pair<L>;
    fn write(&mut self, k: usize, pair: Pair<L>);
    /// For every `k` from `from` up to `to`: reads pair `k` and writes what `filter`
    /// makes of it as pair `k - delay`. Two pairs in one round save the copies between
    /// registers that hold the state of the filter.
    fn stream(
        &mut self,
        token: L::Token,
        from: usize,
        to: usize,
        delay: usize,
        filter: impl FnMut(Pair<L>) -> Pair<L>,
    );
}

pub(crate) struct InPlace<'a, T>(pub(crate) &'a mut [T]);

pub(crate) struct Merge<'a, T> {
    pub(crate) a: &'a [T],
    pub(crate) b: &'a [T],
    pub(crate) line: &'a mut [T],
}

#[cfg_attr(inline_wavelet, inline(always))]
pub(crate) fn load_line<L: Lanes>(token: L::Token, from: &[L::Sample]) -> Pair<L> {
    let (one, two) = from.split_at(L::LEN);
    let (a, b) = L::load(token, one).separate(L::load(token, two));
    Pair(a, b)
}

#[cfg_attr(inline_wavelet, inline(always))]
pub(crate) fn store_line<L: Lanes>(Pair(a, b): Pair<L>, to: &mut [L::Sample]) {
    let (one, two) = to.split_at_mut(L::LEN);
    let (first, second) = a.alternate(b);
    first.store(one);
    second.store(two);
}

#[cfg_attr(inline_wavelet, inline(always))]
pub(crate) fn load_rows<L: Lanes>(token: L::Token, a: &[L::Sample], b: &[L::Sample]) -> Pair<L> {
    Pair(L::load(token, a), L::load(token, b))
}

impl<L: Lanes> Track<L> for InPlace<'_, L::Sample> {
    #[cfg_attr(inline_wavelet, inline(always))]
    fn sample(&self, i: usize) -> L::Sample {
        self.0[i]
    }
    #[cfg_attr(inline_wavelet, inline(always))]
    fn set_sample(&mut self, i: usize, value: L::Sample) {
        self.0[i] = value;
    }
    #[cfg_attr(inline_wavelet, inline(always))]
    fn read(&self, token: L::Token, k: usize) -> Pair<L> {
        load_line(token, &self.0[2 * L::LEN * k..][..2 * L::LEN])
    }
    #[cfg_attr(inline_wavelet, inline(always))]
    fn write(&mut self, k: usize, pair: Pair<L>) {
        store_line(pair, &mut self.0[2 * L::LEN * k..][..2 * L::LEN]);
    }
    #[cfg_attr(inline_wavelet, inline(always))]
    fn stream(
        &mut self,
        token: L::Token,
        from: usize,
        to: usize,
        delay: usize,
        mut filter: impl FnMut(Pair<L>) -> Pair<L>,
    ) {
        let width = 2 * L::LEN;
        let line = &mut self.0[(from - delay) * width..to * width];
        let mut at = 0;
        // One range check for the places to read and to write.
        while let Some(window) = line.get_mut(at..at + (delay + 2) * width) {
            let out = filter(load_line(token, &window[delay * width..][..width]));
            store_line(out, &mut window[..width]);
            let out = filter(load_line(token, &window[(delay + 1) * width..]));
            store_line(out, &mut window[width..2 * width]);
            at += 2 * width;
        }
        if let Some(window) = line.get_mut(at..at + (delay + 1) * width) {
            let out = filter(load_line(token, &window[delay * width..]));
            store_line(out, &mut window[..width]);
        }
    }
}

impl<L: Lanes> Track<L> for Merge<'_, L::Sample> {
    #[cfg_attr(inline_wavelet, inline(always))]
    fn sample(&self, i: usize) -> L::Sample {
        if i.is_multiple_of(2) {
            self.a[i / 2]
        } else {
            self.b[i / 2]
        }
    }
    #[cfg_attr(inline_wavelet, inline(always))]
    fn set_sample(&mut self, i: usize, value: L::Sample) {
        self.line[i] = value;
    }
    #[cfg_attr(inline_wavelet, inline(always))]
    fn read(&self, token: L::Token, k: usize) -> Pair<L> {
        let at = L::LEN * k;
        load_rows(token, &self.a[at..][..L::LEN], &self.b[at..][..L::LEN])
    }
    #[cfg_attr(inline_wavelet, inline(always))]
    fn write(&mut self, k: usize, pair: Pair<L>) {
        store_line(pair, &mut self.line[2 * L::LEN * k..][..2 * L::LEN]);
    }
    #[cfg_attr(inline_wavelet, inline(always))]
    fn stream(
        &mut self,
        token: L::Token,
        from: usize,
        to: usize,
        delay: usize,
        mut filter: impl FnMut(Pair<L>) -> Pair<L>,
    ) {
        let n = L::LEN;
        let mut a = self.a[from * n..to * n].chunks_exact(2 * n);
        let mut b = self.b[from * n..to * n].chunks_exact(2 * n);
        let mut line =
            self.line[2 * (from - delay) * n..2 * (to - delay) * n].chunks_exact_mut(4 * n);
        for ((a, b), line) in a.by_ref().zip(b.by_ref()).zip(line.by_ref()) {
            let (a0, a1) = a.split_at(n);
            let (b0, b1) = b.split_at(n);
            let (l0, l1) = line.split_at_mut(2 * n);
            store_line(filter(load_rows(token, a0, b0)), l0);
            store_line(filter(load_rows(token, a1, b1)), l1);
        }
        if (to - from) % 2 == 1 {
            let out = filter(load_rows(token, a.remainder(), b.remainder()));
            store_line(out, line.into_remainder());
        }
    }
}

/// `PSE` of Equation (F-4) for a line that starts at 0.
#[cold]
fn mirrored(i: usize, len: usize) -> usize {
    let period = 2 * (len - 1);
    let i = i % period;
    i.min(period - i)
}

/// What follows the last full pair: the samples that do not fill a pair, then the
/// mirrored ones after the end of the line. Whatever comes later does not reach the line.
#[cfg_attr(inline_wavelet, inline(always))]
fn ends<L: Lanes>(token: L::Token, track: &impl Track<L>, len: usize) -> [Pair<L>; 2] {
    let width = 2 * L::LEN;
    let full = len / width;
    let rest = len % width;
    if rest == 0 {
        // The last sample is a second one. Its mirror image starts with the last first
        // sample, then come the second to last second sample and so on.
        let Pair(a, b) = track.read(token, full - 1);
        let b = b.reversed();
        let pair = Pair(a.reversed(), L::successors(b.ahead(), b));
        [pair; 2]
    } else {
        let mut buffer = [L::Sample::default(); 4 * MAX_LANES];
        let (inside, beyond) = buffer.split_at_mut(rest);
        for (i, to) in inside.iter_mut().enumerate() {
            *to = track.sample(full * width + i);
        }
        for (i, to) in beyond[..BEYOND].iter_mut().enumerate() {
            // A short line is mirrored again and again.
            let i = if len > BEYOND {
                len - 2 - i
            } else {
                mirrored(len + i, len)
            };
            *to = track.sample(i);
        }
        [
            load_line(token, &buffer[..width]),
            load_line(token, &buffer[width..2 * width]),
        ]
    }
}

#[cfg_attr(inline_wavelet, inline(always))]
fn write_rest<L: Lanes>(track: &mut impl Track<L>, full: usize, rest: usize, pair: Pair<L>) {
    let width = 2 * L::LEN;
    let mut buffer = [L::Sample::default(); 2 * MAX_LANES];
    store_line(pair, &mut buffer[..width]);
    for (i, &sample) in buffer[..rest].iter().enumerate() {
        track.set_sample(full * width + i, sample);
    }
}

#[cfg_attr(inline_wavelet, inline(always))]
fn pair<L: Lanes>(
    token: L::Token,
    track: &impl Track<L>,
    k: usize,
    full: usize,
    end: Pair<L>,
    after: Pair<L>,
) -> Pair<L> {
    match k.cmp(&full) {
        Ordering::Less => track.read(token, k),
        Ordering::Equal => end,
        Ordering::Greater => after,
    }
}

/// `len` must be at least 2.
// Without optimization every intermediate vector has its own place on the stack, and
// inlining this everywhere would need hundreds of kilobytes.
#[cfg_attr(all(inline_wavelet, not(debug_assertions)), inline(always))]
pub(crate) fn run<L: Lanes, F: Filter<L>>(
    token: L::Token,
    filter: F,
    track: &mut impl Track<L>,
    len: usize,
) {
    let width = 2 * L::LEN;
    let full = len / width;
    let rest = len % width;
    let [end, after] = ends(token, track, len);
    let zero = if full > 0 { track.read(token, 0) } else { end };
    let one = pair(token, track, 1, full, end, after);
    let two = if F::DELAY == 1 {
        one
    } else {
        pair(token, track, 2, full, end, after)
    };
    let (mut state, mut out) = filter.open([zero, one, two]);
    let mut done = 0;
    if full > F::DELAY + 1 {
        track.write(0, out);
        track.stream(
            token,
            F::DELAY + 1,
            full,
            F::DELAY,
            #[cfg_attr(inline_wavelet, inline(always))]
            |pair| filter.push(&mut state, pair),
        );
        done = full - F::DELAY;
        out = filter.push(&mut state, end);
    }
    while done < full {
        track.write(done, out);
        done += 1;
        if done == full && rest == 0 {
            return;
        }
        let next = pair(token, track, done + F::DELAY, full, end, after);
        out = filter.push(&mut state, next);
    }
    write_rest(track, full, rest, out);
}
