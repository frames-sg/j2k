// SPDX-License-Identifier: MIT OR Apache-2.0

//! The fields of packet headers against a version that takes one bit after the
//! other, with every truncation.

use crate::tiles::header::{
    read_coding_passes, read_first_inclusion, read_included_again, read_lblock,
    read_zero_bit_planes,
};
use crate::tiles::tests::common::Random;
use crate::tiles::{
    read_code_block, read_length, CodeBlockPlace, CodeBlockState, HeaderBits, HeaderError, TagTree,
    LBLOCK_START,
};
use std::num::NonZeroU8;
use std::prelude::rust_2021::*;
use std::{format, vec};

/// Bits from a list. Panics if anything is read after the end has been met.
#[derive(Clone, Debug)]
pub(crate) struct TestBits {
    bits: Vec<bool>,
    at: usize,
    ended: bool,
}

impl TestBits {
    /// From a text of 0 and 1; anything else is ignored.
    pub(crate) fn new(text: &str) -> Self {
        let digits = text.chars().filter(|c| matches!(c, '0' | '1'));
        Self::from(digits.map(|c| c == '1').collect::<Vec<_>>())
    }

    fn random(random: &mut Random, count: usize, ones_in_ten: u32) -> Self {
        let mut bit = || random.between(1, 10) <= ones_in_ten;
        Self::from((0..count).map(|_| bit()).collect::<Vec<_>>())
    }

    /// Runs of equal bits, mostly short and now and then up to 400 long.
    fn random_runs(random: &mut Random, long_one_in: u32) -> Self {
        let mut bits = Vec::new();
        while bits.len() < 900 {
            let longest = if random.between(1, long_one_in) == 1 {
                400
            } else {
                4
            };
            let length = bits.len() + random.between(1, longest) as usize;
            let bit = bits.last().is_none_or(|&last: &bool| !last);
            bits.resize(length, bit);
        }
        Self::from(bits)
    }

    fn cut(&self, length: usize) -> Self {
        Self::from(self.bits[..length].to_vec())
    }

    pub(crate) fn left(&self) -> usize {
        self.bits.len() - self.at
    }

    fn bit(&mut self) -> Option<bool> {
        assert!(!self.ended, "read again after the end of the data");
        let bit = self.bits.get(self.at).copied();
        self.at += usize::from(bit.is_some());
        self.ended = bit.is_none();
        bit
    }
}

impl From<Vec<bool>> for TestBits {
    fn from(bits: Vec<bool>) -> Self {
        Self {
            bits,
            at: 0,
            ended: false,
        }
    }
}

impl HeaderBits for TestBits {
    fn bits(&mut self, count: u32) -> Option<u32> {
        assert!(count <= 32);
        (0..count).try_fold(0, |value, _| Some(value << 1 | u32::from(self.bit()?)))
    }
}

/// A tag tree as B.10.2 describes it: each node has a current value and whether
/// that is final.
#[derive(Clone, Debug)]
pub(crate) struct TestTree {
    /// From the leaves to the top: the width and the nodes.
    levels: Vec<(u32, Vec<(u32, bool)>)>,
}

impl TestTree {
    pub(crate) fn new(mut width: u32, mut height: u32) -> Self {
        let mut levels = Vec::new();
        loop {
            levels.push((width, vec![(0, false); (width * height) as usize]));
            if width * height <= 1 {
                return Self { levels };
            }
            (width, height) = (width.div_ceil(2), height.div_ceil(2));
        }
    }
}

impl TagTree for TestTree {
    fn below<B: HeaderBits>(
        &mut self,
        column: u32,
        row: u32,
        threshold: u32,
        bits: &mut B,
    ) -> Option<Option<u32>> {
        let mut least = 0;
        for (shift, (width, nodes)) in self.levels.iter_mut().enumerate().rev() {
            let index = (row >> shift) * *width + (column >> shift);
            let (value, is_final) = &mut nodes[index as usize];
            *value = least.max(*value);
            while !*is_final && *value < threshold {
                *is_final = bits.bits(1)? == 1;
                *value += u32::from(!*is_final);
            }
            if !*is_final || *value >= threshold {
                return Some(None);
            }
            least = *value;
        }
        Some(Some(least))
    }
}

type Outcome<T> = Result<T, HeaderError>;

/// The fields once more, one bit at a time.
mod slow {
    use super::{HeaderError, Outcome, TestBits};

    pub(crate) fn bit(bits: &mut TestBits) -> Outcome<bool> {
        bits.bit().ok_or(HeaderError::EndOfData)
    }

    /// All codewords of Table B.4 as text, for 1 to 164 passes.
    pub(crate) fn codewords() -> Vec<String> {
        let mut words: Vec<_> = ["0", "10", "1100", "1101", "1110"].map(String::from).into();
        words.extend((0..=0b11110).map(|n| format!("1111{n:05b}")));
        words.extend((0..=0b111_1111).map(|n| format!("111111111{n:07b}")));
        words
    }

    /// Adds bits to a word until it is in the table.
    pub(crate) fn passes(bits: &mut TestBits, words: &[String]) -> Outcome<u8> {
        let mut word = String::new();
        loop {
            word.push(if bit(bits)? { '1' } else { '0' });
            if let Some(index) = words.iter().position(|w| *w == word) {
                return Ok(u8::try_from(index + 1).unwrap());
            }
        }
    }

    pub(crate) fn lblock(mut lblock: u32, bits: &mut TestBits) -> Outcome<u32> {
        while bit(bits)? {
            if lblock == u32::MAX {
                return Err(HeaderError::Lblock);
            }
            lblock += 1;
        }
        Ok(lblock)
    }

    pub(crate) fn length(lblock: u32, passes: u8, bits: &mut TestBits) -> Outcome<u32> {
        // floor(log2(passes)): how often it can be halved before it is 1.
        let halvings = (0..8).filter(|&n| passes >> n > 1).count() as u64;
        let count = u64::from(lblock) + halvings;
        if count > 255 {
            return Err(HeaderError::LengthBits);
        }
        let mut value = 0_u32;
        for _ in 0..count {
            value = value.wrapping_mul(2).wrapping_add(bit(bits)?.into());
        }
        Ok(value)
    }
}

/// The result and how many bits were read.
fn both<T>(mut bits: TestBits, read: impl FnOnce(&mut TestBits) -> T) -> (T, usize) {
    let result = read(&mut bits);
    (result, bits.at)
}

#[test]
fn every_codeword_for_passes() {
    let words = slow::codewords();
    assert_eq!(words.len(), 164);
    for (count, word) in (1..).zip(&words) {
        // Something behind it stays there.
        let (found, read) = both(TestBits::new(&format!("{word}101")), read_coding_passes);
        assert_eq!(
            (found, read),
            (Ok(NonZeroU8::new(count).unwrap()), word.len())
        );
        for length in 0..word.len() {
            let (found, _) = both(TestBits::new(&word[..length]), read_coding_passes);
            assert_eq!(found, Err(HeaderError::EndOfData));
        }
    }
}

#[test]
fn lengths_of_all_sizes() {
    let mut random = Random(6);
    for lblock in (0..=260).chain([1000, u32::MAX - 7, u32::MAX - 1, u32::MAX]) {
        for passes in 1..=u8::MAX {
            let count = random.between(0, 300) as usize;
            let bits = TestBits::random(&mut random, count, 5);
            let expected = both(bits.clone(), |b| slow::length(lblock, passes, b));
            let passes = NonZeroU8::new(passes).unwrap();
            let found = both(bits, |b| read_length(lblock, passes, b));
            match expected.0 {
                Err(HeaderError::EndOfData) => assert_eq!(found.0, expected.0),
                _ => assert_eq!(found, expected),
            }
            if expected.0 == Err(HeaderError::LengthBits) {
                assert_eq!(found.1, 0, "nothing is read");
            }
        }
    }
}

/// Only ones, and it counts how many have been read.
struct Ones {
    left: u64,
}

impl HeaderBits for Ones {
    fn bits(&mut self, count: u32) -> Option<u32> {
        self.left = self.left.checked_sub(count.into())?;
        Some(u32::try_from((1_u64 << count) - 1).unwrap())
    }
}

#[test]
fn long_runs_of_ones() {
    let ones = 20_000_000;
    let mut bits = Ones { left: ones };
    assert_eq!(
        read_lblock(LBLOCK_START, &mut bits),
        Err(HeaderError::EndOfData)
    );
    assert_eq!(bits.left, 0);

    // The last value that fits, and the first that does not.
    for start in [u32::MAX, u32::MAX - 1, u32::MAX - 100] {
        let room = (u32::MAX - start) as usize;
        let text = format!("{}0", "1".repeat(room));
        assert_eq!(
            both(TestBits::new(&text), |b| read_lblock(start, b)),
            (Ok(u32::MAX), room + 1)
        );
        let mut bits = Ones { left: ones };
        assert_eq!(read_lblock(start, &mut bits), Err(HeaderError::Lblock));
        assert_eq!(ones - bits.left, room as u64 + 1, "stops at once");
    }
}

/// A run of ones up to the end of what 32 bits hold, starting with 3.
#[test]
#[ignore = "takes some seconds: reads 2^32 bits"]
fn lblock_overflows_from_its_start() {
    let mut bits = Ones { left: u64::MAX };
    assert_eq!(
        read_lblock(LBLOCK_START, &mut bits),
        Err(HeaderError::Lblock)
    );
    assert_eq!(u64::MAX - bits.left, u64::from(u32::MAX - 3) + 1);
}

#[test]
fn zero_bit_planes_up_to_255() {
    let place = CodeBlockPlace {
        layer: 0,
        column: 1,
        row: 0,
    };
    for planes in [0, 1, 37, 254, 255, 256, 257, 1000] {
        let text = format!("{}11", "0".repeat(planes));
        let read = |b: &mut TestBits| read_zero_bit_planes(&mut TestTree::new(2, 1), place, b);
        let expected = match u8::try_from(planes) {
            Ok(value) => (Ok(value), planes + 2),
            Err(_) => (Err(HeaderError::ZeroBitPlanes), 256),
        };
        assert_eq!(both(TestBits::new(&text), read), expected);
        for length in 0..(planes + 2).min(256) {
            let (found, _) = both(TestBits::new(&text).cut(length), read);
            assert_eq!(found, Err(HeaderError::EndOfData));
        }
    }
}

#[test]
fn inclusion() {
    // One leaf that is first included in layer 2: 001.
    let place = |layer| CodeBlockPlace {
        layer,
        column: 0,
        row: 0,
    };
    let (mut tree, mut bits) = (TestTree::new(1, 1), TestBits::new("001"));
    for (layer, included) in [(0, false), (1, false), (2, true)] {
        assert_eq!(
            read_first_inclusion(&mut tree, place(layer), &mut bits),
            Ok(included)
        );
        assert_eq!(bits.at, usize::from(layer) + 1);
    }
    // The last layer has threshold 256.
    let mut bits = TestBits::new(&"0".repeat(300));
    let found = read_first_inclusion(&mut TestTree::new(1, 1), place(255), &mut bits);
    assert_eq!((found, bits.at), (Ok(false), 256));

    let mut bits = TestBits::new("10");
    assert_eq!(read_included_again(&mut bits), Ok(true));
    assert_eq!(read_included_again(&mut bits), Ok(false));
    assert_eq!(read_included_again(&mut bits), Err(HeaderError::EndOfData));
}

/// Everything that reading a packet changes.
#[derive(Clone, Debug)]
struct Precinct {
    states: Vec<CodeBlockState>,
    inclusion: TestTree,
    planes: TestTree,
}

const COLUMNS: u32 = 3;

impl Precinct {
    fn new() -> Self {
        Self {
            states: vec![CodeBlockState::default(); 6],
            inclusion: TestTree::new(COLUMNS, 2),
            planes: TestTree::new(COLUMNS, 2),
        }
    }

    /// (passes, length) of all code-blocks of a packet up to the first error.
    fn read(&mut self, layer: u8, bits: &mut TestBits) -> Vec<Outcome<Option<(u8, u32)>>> {
        let mut found = Vec::new();
        for (index, state) in (0..).zip(&mut self.states) {
            let place = CodeBlockPlace {
                layer,
                column: index % COLUMNS,
                row: index / COLUMNS,
            };
            let before = *state;
            let trees = (&mut self.inclusion, &mut self.planes);
            let passes = read_code_block(state, place, trees.0, trees.1, bits);
            if passes.is_err() {
                assert_eq!(*state, before, "an error leaves the state alone");
            }
            let block = passes.and_then(|passes| {
                let length = |p: NonZeroU8| Ok((p.get(), read_length(state.lblock, p, bits)?));
                passes.map(length).transpose()
            });
            found.push(block);
            if block.is_err() {
                break;
            }
        }
        found
    }

    /// The same one bit at a time.
    fn read_slowly(
        &mut self,
        layer: u8,
        bits: &mut TestBits,
        words: &[String],
    ) -> Vec<Outcome<Option<(u8, u32)>>> {
        let mut found = Vec::new();
        for index in 0..6 {
            let block = self.block_slowly(index, layer, bits, words);
            found.push(block);
            if block.is_err() {
                break;
            }
        }
        found
    }

    fn block_slowly(
        &mut self,
        index: u32,
        layer: u8,
        bits: &mut TestBits,
        words: &[String],
    ) -> Outcome<Option<(u8, u32)>> {
        let (column, row) = (index % COLUMNS, index / COLUMNS);
        let state = &mut self.states[index as usize];
        // One threshold after the other, instead of the last one at once.
        let mut leaf = |tree: &mut TestTree, end: u32| {
            for threshold in 1..=end {
                match tree.below(column, row, threshold, bits) {
                    None => return Err(HeaderError::EndOfData),
                    Some(Some(value)) => return Ok(Some(value)),
                    Some(None) => {}
                }
            }
            Ok(None)
        };
        let planes = if let Some(planes) = state.zero_bit_planes {
            if !slow::bit(bits)? {
                return Ok(None);
            }
            planes
        } else {
            if leaf(&mut self.inclusion, u32::from(layer) + 1)?.is_none() {
                return Ok(None);
            }
            let planes = leaf(&mut self.planes, 256)?.ok_or(HeaderError::ZeroBitPlanes)?;
            u8::try_from(planes).unwrap()
        };
        let passes = slow::passes(bits, words)?;
        state.lblock = slow::lblock(state.lblock, bits)?;
        state.zero_bit_planes = Some(planes);
        let length = slow::length(state.lblock, passes, bits)?;
        Ok(Some((passes, length)))
    }
}

/// Random packets of up to three layers, and each packet cut at every bit.
#[test]
fn random_packets_with_every_truncation() {
    let mut random = Random(7);
    let words = slow::codewords();
    let mut errors = [0; 3];
    for round in 0..1000 {
        let mut precinct = Precinct::new();
        for layer in 0..3 {
            // Even rounds have from few to many ones, odd ones long runs, for
            // many zero bit-planes and a large Lblock.
            let bits = if round % 2 == 0 {
                TestBits::random(&mut random, 200, round / 2 % 11)
            } else {
                TestBits::random_runs(&mut random, 5 + round % 50)
            };
            let mut expected = precinct.clone();
            let slow = both(bits.clone(), |b| expected.read_slowly(layer, b, &words));
            let mut found = precinct.clone();
            assert_eq!(both(bits.clone(), |b| found.read(layer, b)), slow);
            assert_eq!(found.states, expected.states);
            for length in 0..slow.1 {
                let cut = bits.cut(length);
                let mut expected = precinct.clone();
                let slow = both(cut.clone(), |b| expected.read_slowly(layer, b, &words)).0;
                let mut found = precinct.clone();
                assert_eq!(both(cut, |b| found.read(layer, b)).0, slow);
                assert_eq!(slow.last(), Some(&Err(HeaderError::EndOfData)));
            }
            match slow.0.last() {
                Some(Err(HeaderError::EndOfData)) => errors[0] += 1,
                Some(Err(HeaderError::ZeroBitPlanes)) => errors[1] += 1,
                Some(Err(_)) => errors[2] += 1,
                _ => {
                    precinct = found;
                    continue;
                }
            }
            break;
        }
    }
    assert!(
        errors.iter().all(|&count| count > 10),
        "all errors occur: {errors:?}"
    );
}
