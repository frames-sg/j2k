// SPDX-License-Identifier: MIT OR Apache-2.0

//! The two literal transcriptions agree with each other.
use super::support::{annex_f, reference, Rng};
use std::prelude::rust_2021::*;
use std::vec;

fn random_block(rng: &mut Rng, w: usize, h: usize, planes: u32) -> Vec<annex_f::Sample> {
    let density = rng.below(17);
    (0..w * h)
        .map(|_| {
            let bits = rng.below(u64::from(planes) + 1);
            let m = if rng.below(16) < density {
                rng.next() & ((1 << bits) - 1)
            } else {
                0
            };
            (m, m != 0 && rng.below(2) == 1)
        })
        .collect()
}

#[test]
fn reference_decodes_what_annex_f_encodes() {
    let mut rng = Rng::new(1);
    for round in 0..3000_u32 {
        let (w, h) = (1 + rng.below(20) as usize, 1 + rng.below(20) as usize);
        let planes = 2 + rng.below(30) as u32;
        let p = rng.below(3) as u32;
        let p = p.min(planes - 1);
        let samples = random_block(&mut rng, w, h, planes);
        let mu: Vec<_> = samples
            .iter()
            .map(|s| (s.0 >> p, s.0 >> p != 0 && s.1))
            .collect();
        let cup = annex_f::cleanup(w, h, &mu, |rows| {
            rows[rng.below(rows.len() as u64) as usize]
        });
        let passes = if p == 0 { 1 } else { 1 + (round % 3) as u8 };
        let causal = round % 2 == 0;
        let refi = if passes > 1 {
            annex_f::refinement(w, h, &samples, p, causal, passes).0
        } else {
            vec![]
        };
        let out = reference::decode(&reference::Input {
            width: w,
            height: h,
            missing: (planes - 1 - p) as u8,
            passes,
            cleanup: &cup,
            refinement: &refi,
            vertically_causal: causal,
        })
        .unwrap();
        for i in 0..w * h {
            let (m, neg) = samples[i];
            let lowest = if out.refined[i] { p - 1 } else { p };
            let want = if m >> lowest == 0 {
                0
            } else {
                // Twice the magnitude, with a 1 for the half of the last bit-plane.
                let twice = (m >> lowest << 1 | 1) << lowest;
                (twice << (31 - planes) >> 1) as u32 | u32::from(neg) << 31
            };
            assert_eq!(out.words[i], want, "round {round} sample {i}");
            if passes == 3 && !refi.is_empty() && planes - 1 - p < 29 && mu[i].0 != 0 {
                assert!(out.refined[i]);
            }
        }
    }
}
