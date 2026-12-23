// SPDX-License-Identifier: MIT OR Apache-2.0

//! Lifting steps that run along a line, several of them in one pass.
//!
//! A line is cut into pairs of vectors: `Pair(a, b)` holds the samples at the positions
//! 0, 2, 4, ... and 1, 3, 5, ... from the start of the pair. Two lifting steps in a row
//! need one pair of look-ahead, so a `Stage` takes in pair `k` and gives out the
//! finished pair `k - 1`.

use crate::j2c::transform::lanes::{Lanes, Real, Reversible};

/// Consecutive samples, separated into every first and every second one.
#[derive(Clone, Copy)]
pub(crate) struct Pair<L>(pub(crate) L, pub(crate) L);

/// One lifting step for a sample `x`, given the sum of its two neighbours.
pub(crate) trait Step<L>: Copy {
    fn apply(self, x: L, sum: L) -> L;
}

/// Steps 3 to 6 of Equation (F-7) and 1 to 4 of Equation (F-11): `x + factor * sum`.
#[derive(Clone, Copy)]
pub(crate) struct Weighted<L>(pub(crate) L);

impl<L: Real> Step<L> for Weighted<L> {
    #[inline(always)]
    fn apply(self, x: L, sum: L) -> L {
        sum.mul_add(self.0, x)
    }
}

/// Equation (F-5).
#[derive(Clone, Copy)]
pub(crate) struct UndoUpdate;
/// Equation (F-6).
#[derive(Clone, Copy)]
pub(crate) struct UndoPredict;
/// Equation (F-9).
#[derive(Clone, Copy)]
pub(crate) struct Predict;
/// Equation (F-10).
#[derive(Clone, Copy)]
pub(crate) struct Update;

impl<L: Reversible> Step<L> for UndoUpdate {
    #[inline(always)]
    fn apply(self, x: L, sum: L) -> L {
        x.sub(sum.rounded_quarter())
    }
}

impl<L: Reversible> Step<L> for UndoPredict {
    #[inline(always)]
    fn apply(self, x: L, sum: L) -> L {
        x.add(sum.half())
    }
}

impl<L: Reversible> Step<L> for Predict {
    #[inline(always)]
    fn apply(self, x: L, sum: L) -> L {
        x.sub(sum.half())
    }
}

impl<L: Reversible> Step<L> for Update {
    #[inline(always)]
    fn apply(self, x: L, sum: L) -> L {
        x.add(sum.rounded_quarter())
    }
}

/// A filter that runs along a line, one pair of vectors at a time.
pub(crate) trait Filter<L: Lanes>: Copy {
    /// How many pairs the output is behind the input.
    const DELAY: usize;
    type State;

    /// Takes the first `DELAY + 1` pairs and gives the first finished one. Mirrors the
    /// samples at the start of the line. The last of the three pairs is ignored if `DELAY`
    /// is 1.
    fn open(self, input: [Pair<L>; 3]) -> (Self::State, Pair<L>);
    /// Takes the next pair and gives the next finished one.
    fn push(self, state: &mut Self::State, input: Pair<L>) -> Pair<L>;
}

/// Two lifting steps, of which the first changes the first sample of every two.
#[derive(Clone, Copy)]
pub(crate) struct FirstThenSecond<X, Y>(pub(crate) X, pub(crate) Y);

/// Two lifting steps, of which the first changes the second sample of every two.
#[derive(Clone, Copy)]
pub(crate) struct SecondThenFirst<X, Y>(pub(crate) X, pub(crate) Y);

/// What a pass remembers of the pairs before the one that comes in next.
pub(crate) struct Carried<L> {
    /// First samples of the last pair, in `FirstThenSecond` after its first step.
    a: L,
    /// Second samples of the last pair as they came in.
    b: L,
    /// `a.ahead()`.
    a_ahead: L,
    /// [`Lanes::behind`] of the second samples to the left of those that the first samples
    /// need next: of `b` in `FirstThenSecond`, and of the finished samples of the pair
    /// before in `SecondThenFirst`.
    b_behind: L,
}

impl<L: Lanes, X: Step<L>, Y: Step<L>> Filter<L> for FirstThenSecond<X, Y> {
    const DELAY: usize = 1;
    type State = Carried<L>;

    #[inline(always)]
    fn open(self, input: [Pair<L>; 3]) -> (Carried<L>, Pair<L>) {
        let [Pair(a, b), next, _] = input;
        // Position -1 mirrors position 1, so the vector before `b` is `b` reversed.
        let a = self
            .0
            .apply(a, b.predecessors(b.reversed().behind()).add(b));
        let mut state = Carried {
            a,
            b,
            a_ahead: a.ahead(),
            b_behind: b.behind(),
        };
        let out = self.push(&mut state, next);
        (state, out)
    }

    #[inline(always)]
    fn push(self, state: &mut Carried<L>, Pair(a, b): Pair<L>) -> Pair<L> {
        let a = self.0.apply(a, b.predecessors(state.b_behind).add(b));
        let out_b = self
            .1
            .apply(state.b, state.a.add(L::successors(state.a_ahead, a)));
        let out_a = state.a;
        *state = Carried {
            a,
            b,
            a_ahead: a.ahead(),
            b_behind: b.behind(),
        };
        Pair(out_a, out_b)
    }
}

impl<L: Lanes, X: Step<L>, Y: Step<L>> Filter<L> for SecondThenFirst<X, Y> {
    const DELAY: usize = 1;
    type State = Carried<L>;

    #[inline(always)]
    fn open(self, input: [Pair<L>; 3]) -> (Carried<L>, Pair<L>) {
        let [Pair(a, b), next, _] = input;
        let out_b = self.0.apply(b, a.add(L::successors(a.ahead(), next.0)));
        // Position -1 mirrors position 1 here too, after step one.
        let left = out_b.predecessors(out_b.reversed().behind());
        let out_a = self.1.apply(a, left.add(out_b));
        let a_ahead = next.0.ahead();
        let state = Carried {
            a: next.0,
            b: next.1,
            a_ahead,
            b_behind: out_b.behind(),
        };
        (state, Pair(out_a, out_b))
    }

    #[inline(always)]
    fn push(self, state: &mut Carried<L>, Pair(a, b): Pair<L>) -> Pair<L> {
        let out_b = self
            .0
            .apply(state.b, state.a.add(L::successors(state.a_ahead, a)));
        let out_a = self
            .1
            .apply(state.a, out_b.predecessors(state.b_behind).add(out_b));
        *state = Carried {
            a,
            b,
            a_ahead: a.ahead(),
            b_behind: out_b.behind(),
        };
        Pair(out_a, out_b)
    }
}

/// One filter after another.
#[derive(Clone, Copy)]
pub(crate) struct Chain<F, G>(pub(crate) F, pub(crate) G);

impl<L: Lanes, F: Filter<L>, G: Filter<L>> Filter<L> for Chain<F, G> {
    const DELAY: usize = F::DELAY + G::DELAY;
    type State = (F::State, G::State);

    #[inline(always)]
    fn open(self, input: [Pair<L>; 3]) -> (Self::State, Pair<L>) {
        const { assert!(F::DELAY == 1 && G::DELAY == 1) };
        let (mut first, zero) = self.0.open(input);
        let one = self.0.push(&mut first, input[2]);
        let (second, out) = self.1.open([zero, one, one]);
        ((first, second), out)
    }

    #[inline(always)]
    fn push(self, state: &mut Self::State, input: Pair<L>) -> Pair<L> {
        let between = self.0.push(&mut state.0, input);
        self.1.push(&mut state.1, between)
    }
}

/// Factors for the first and the second sample of every two.
pub(crate) trait Gain<L>: Copy {
    fn apply(self, pair: Pair<L>) -> Pair<L>;
}

#[derive(Clone, Copy)]
pub(crate) struct NoGain;

impl<L> Gain<L> for NoGain {
    #[inline(always)]
    fn apply(self, pair: Pair<L>) -> Pair<L> {
        pair
    }
}

impl<L: Real> Gain<L> for Pair<L> {
    #[inline(always)]
    fn apply(self, pair: Self) -> Self {
        Self(pair.0.mul(self.0), pair.1.mul(self.1))
    }
}

/// A filter with a multiplication before and after it.
#[derive(Clone, Copy)]
pub(crate) struct Scaled<B, F, A> {
    pub(crate) before: B,
    pub(crate) filter: F,
    pub(crate) after: A,
}

impl<L: Lanes, B: Gain<L>, F: Filter<L>, A: Gain<L>> Filter<L> for Scaled<B, F, A> {
    const DELAY: usize = F::DELAY;
    type State = F::State;

    #[inline(always)]
    fn open(self, input: [Pair<L>; 3]) -> (Self::State, Pair<L>) {
        let [zero, one, two] = input;
        let (zero, one) = (self.before.apply(zero), self.before.apply(one));
        let two = if Self::DELAY == 1 {
            one
        } else {
            self.before.apply(two)
        };
        let (state, out) = self.filter.open([zero, one, two]);
        (state, self.after.apply(out))
    }

    #[inline(always)]
    fn push(self, state: &mut Self::State, input: Pair<L>) -> Pair<L> {
        let out = self.filter.push(state, self.before.apply(input));
        self.after.apply(out)
    }
}
