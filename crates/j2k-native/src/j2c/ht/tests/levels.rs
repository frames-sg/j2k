// SPDX-License-Identifier: MIT OR Apache-2.0

//! The functions that take a `fearless_simd` token, on every level this machine has.
use super::support::blocks::{random_coded, samples, KINDS};
use super::support::Rng;
use crate::j2c::ht::{Block, Decoder, Encoder, Parameters};
use fearless_simd::{dispatch, Level};
use std::prelude::rust_2021::*;
use std::{format, vec};

fn levels() -> Vec<Level> {
    let mut levels = vec![Level::baseline(), Level::new()];
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        levels.extend(Level::new().as_sse2().map(Level::Sse2));
        levels.extend(Level::new().as_sse4_2().map(Level::Sse4_2));
        levels.extend(Level::new().as_avx2().map(Level::Avx2));
    }
    levels.dedup_by_key(|l| format!("{l:?}"));
    levels
}

#[test]
fn all_levels_agree() {
    let mut rng = Rng::new(31);
    let (mut d, mut e) = (Decoder::new(), Encoder::new());
    for round in 0..600 {
        let size = if round % 20 == 0 {
            (64, 64)
        } else {
            (1 + rng.below(40) as usize, 1 + rng.below(20) as usize)
        };
        let coded = random_coded(&mut rng, size);
        let area = size.0 * size.1;
        let (mut want, mut want_f32) = (vec![0; area], vec![0.0; area]);
        d.decode(&coded.block(), &mut want, size.0).unwrap();
        d.decode_f32(&coded.block(), 0.3, round % 2 == 0, &mut want_f32, size.0)
            .unwrap();

        let kind = KINDS[round % KINDS.len()];
        let bitplanes = 2 + rng.below(30) as u8;
        let p = Parameters {
            width: size.0,
            height: size.1,
            bitplanes,
            plane: 1,
            passes: 1 + (round % 3) as u8,
            vertically_causal: false,
        };
        let s: Vec<i32> = samples(&mut rng, kind, size.0, size.1, bitplanes.into())
            .iter()
            .map(|s| if s.1 { -(s.0 as i32) } else { s.0 as i32 })
            .collect();
        let encoded = e.encode(&p, &s, size.0).unwrap();
        let encoded = (encoded.cleanup.to_vec(), encoded.refinement.to_vec());

        for level in levels() {
            let (mut out, mut out_f32) = (vec![1; area], vec![1.0; area]);
            let block = coded.block();
            let got = dispatch!(level, simd => d.decode_with(simd, &block, &mut out, size.0));
            assert_eq!(got, Ok(()), "{level:?}");
            assert_eq!(out, want, "{level:?}");
            // In two steps, where the first one can use other instructions than the second.
            d.decode(&Block { passes: 1, ..block }, &mut out, size.0)
                .unwrap();
            dispatch!(level, simd => d.refine_with(simd, &block, &mut out, size.0)).unwrap();
            assert_eq!(out, want, "{level:?}");
            dispatch!(level, simd => {
                d.decode_f32_with(simd, &block, 0.3, round % 2 == 0, &mut out_f32, size.0)
            })
            .unwrap();
            assert_eq!(out_f32, want_f32, "{level:?}");
            let got = dispatch!(level, simd => e.encode_with(simd, &p, &s, size.0)).unwrap();
            assert!(
                got.cleanup == encoded.0 && got.refinement == encoded.1,
                "{level:?}"
            );
        }
    }
}
