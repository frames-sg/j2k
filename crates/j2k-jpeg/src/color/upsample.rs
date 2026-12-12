// SPDX-License-Identifier: MIT OR Apache-2.0

//! Chroma upsamplers:
//!
//! - **`upsample_1x1`** (4:4:4): identity copy; no resampling.
//! - **`upsample_replicate_row`** (4:1:1 and the other layouts libjpeg-turbo
//!   has no filter for): each sample repeated across its output columns.
//! - **`upsample_h2v1_fancy`** (4:2:2): 2× horizontal triangle filter.
//! - **`upsample_h2v2_fancy`** (4:2:0): 2× horizontal + 2× vertical triangle
//!   filter (the libjpeg-turbo default for 4:2:0).
//!
//! The "fancy" name is libjpeg-turbo's; the filter weights are `(3, 1)` for
//! the two nearest chroma samples. At image edges the far sample is clamped
//! to the nearest (replicate) so the filter always has valid taps. The 4:2:2
//! path alternates `+1`/`+2` quarter-sample rounding biases, matching
//! libjpeg-turbo's ordered-dither rule instead of biasing every half-tie up.

/// Identity upsample: one output row is the input row unchanged. Output width
/// equals input width. Used for 4:4:4 where no upsample is needed.
pub(crate) fn upsample_1x1(input: &[u8], output: &mut [u8]) {
    let n = input.len().min(output.len());
    output[..n].copy_from_slice(&input[..n]);
}

/// Replicating upsample: `output[x]` is `input[x / h_ratio]`, and the columns
/// past the last input sample repeat it. This is what libjpeg-turbo's
/// `int_upsample` writes along a row. An empty `input` writes nothing.
pub(crate) fn upsample_replicate_row<T: Copy>(input: &[T], h_ratio: usize, output: &mut [T]) {
    // The common ratios get a loop whose run length the compiler knows.
    match h_ratio {
        0 | 1 => replicate_runs(input, 1, output),
        2 => replicate_runs(input, 2, output),
        4 => replicate_runs(input, 4, output),
        8 => replicate_runs(input, 8, output),
        ratio => replicate_runs(input, ratio, output),
    }
}

#[expect(
    clippy::inline_always,
    reason = "each caller's constant ratio must reach the run loop"
)]
#[inline(always)]
fn replicate_runs<T: Copy>(input: &[T], ratio: usize, output: &mut [T]) {
    let Some(&last) = input.last() else {
        return;
    };
    // Whole runs that have a source sample, then what is left: part of the
    // next sample's run, or columns past the last sample.
    let whole_runs = (output.len() / ratio).min(input.len());
    let (runs, rest) = output.split_at_mut(whole_runs * ratio);
    for (run, &sample) in runs.chunks_exact_mut(ratio).zip(input) {
        run.fill(sample);
    }
    rest.fill(input.get(whole_runs).copied().unwrap_or(last));
}

/// Horizontal fancy upsample (4:2:2). `input_row` has length `input_cols`;
/// `output_row` must have length `2 * input_cols`.
#[cfg(test)]
pub(crate) fn upsample_h2v1_fancy(input_row: &[u8], output_row: &mut [u8]) {
    let n = input_row.len();
    assert_eq!(output_row.len(), n * 2, "output row must be 2× input width");
    upsample_h2v1_fancy_row(input_row, output_row.len(), output_row);
}

/// Horizontal fancy upsample that emits only the visible output width.
#[expect(
    clippy::cast_possible_truncation,
    reason = "libjpeg-compatible weighted sums are divided back into the u8 chroma range"
)]
pub(crate) fn upsample_h2v1_fancy_row(
    input_row: &[u8],
    output_width: usize,
    output_row: &mut [u8],
) {
    let n = input_row.len();
    assert!(
        output_width <= output_row.len(),
        "output width must fit in the destination slice"
    );
    assert!(
        output_width <= n * 2,
        "visible width cannot exceed the full upsampled row"
    );
    if output_width == 0 || n == 0 {
        return;
    }
    if n == 1 {
        output_row[..output_width].fill(input_row[0]);
        return;
    }

    let visible = &mut output_row[..output_width];
    visible[0] = input_row[0];

    let (output_pairs, remainder) = visible[1..].as_chunks_mut::<2>();
    for (input_pair, output_pair) in input_row.windows(2).zip(output_pairs) {
        let left = u16::from(input_pair[0]);
        let right = u16::from(input_pair[1]);
        output_pair[0] = ((3 * left + right + 2) >> 2) as u8;
        output_pair[1] = ((3 * right + left + 1) >> 2) as u8;
    }

    if let [tail] = remainder {
        let x = output_width - 1;
        *tail = if x == n * 2 - 1 {
            input_row[n - 1]
        } else {
            let sample = x / 2;
            let curr = u16::from(input_row[sample]);
            let next = u16::from(input_row[sample + 1]);
            ((3 * curr + next + 2) >> 2) as u8
        };
    }
}

/// Produce two output rows for 4:2:0 vertical+horizontal fancy upsample.
///
/// Matches libjpeg-turbo's `h2v2_fancy_upsample` in `jdsample.c` bit-for-bit:
/// alternating `+8`/`+7` rounding across the two output columns of each
/// chroma sample, with distinct formulas at the first and last column so
/// boundary pixels stay consistent with interior pixels under the same
/// 3:1 / 1:3 blend.
#[cfg(test)]
pub(crate) fn upsample_h2v2_fancy(
    prev: &[u8],
    curr: &[u8],
    next: &[u8],
    out_top: &mut [u8],
    out_bot: &mut [u8],
) {
    let n = curr.len();
    assert_eq!(prev.len(), n);
    assert_eq!(next.len(), n);
    assert_eq!(out_top.len(), 2 * n);
    assert_eq!(out_bot.len(), 2 * n);
    if n == 0 {
        return;
    }

    upsample_h2v2_fancy_rows(prev, curr, next, 2 * n, out_top, out_bot);
}

/// Vertical+horizontal fancy upsample that emits only the visible output width.
pub(crate) fn upsample_h2v2_fancy_rows(
    prev: &[u8],
    curr: &[u8],
    next: &[u8],
    output_width: usize,
    out_top: &mut [u8],
    out_bot: &mut [u8],
) {
    let n = curr.len();
    assert_eq!(prev.len(), n);
    assert_eq!(next.len(), n);
    assert!(
        output_width <= out_top.len() && output_width <= out_bot.len(),
        "output width must fit in both destination rows"
    );
    assert!(
        output_width <= n * 2,
        "visible width cannot exceed the full upsampled rows"
    );
    if output_width == 0 || n == 0 {
        return;
    }

    emit_h2v2_row(prev, curr, output_width, out_top);
    emit_h2v2_row(next, curr, output_width, out_bot);
}

/// Emit one visible output row of a 4:4:0 (h1v2) component, as libjpeg-turbo's
/// `h1v2_fancy_upsample` does: three quarters of the nearest input row plus
/// one quarter of the next nearest, which is the row above for the top output
/// row of a pair (rounding bias 1) and the row below for the bottom (bias 2).
pub(crate) fn upsample_h1v2_fancy_row(
    prev: &[u8],
    curr: &[u8],
    next: &[u8],
    output_width: usize,
    output_is_bottom: bool,
    out: &mut [u8],
) {
    let (far, bias) = if output_is_bottom {
        (next, 2)
    } else {
        (prev, 1)
    };
    for ((slot, &near), &far) in out[..output_width]
        .iter_mut()
        .zip(&curr[..output_width])
        .zip(&far[..output_width])
    {
        let sum = 3 * u16::from(near) + u16::from(far) + bias;
        *slot = u8::try_from(sum >> 2).expect("weighted mean of u8 samples fits u8");
    }
}

/// Emit one visible output row from a 4:2:0 fancy-upsampled chroma triple.
pub(crate) fn upsample_h2v2_fancy_row(
    prev: &[u8],
    curr: &[u8],
    next: &[u8],
    output_width: usize,
    output_is_bottom: bool,
    out: &mut [u8],
) {
    let near = if output_is_bottom { next } else { prev };
    emit_h2v2_row(near, curr, output_width, out);
}

/// Blend one "near" chroma row against `curr` using libjpeg-turbo's 3:1
/// vertical weighting, then run the 3:1 horizontal blend and emit one
/// upsampled luma row. `near` = chroma row above (for the top output) or
/// below (for the bottom output) the current chroma row.
///
/// Equal to [`h2v2_fancy_sample_with_len`] at every visible column, but one
/// pass over column-sum pairs: each pair of chroma samples `(a, b)` yields the
/// odd output right of `a` and the even output left of `b`.
fn emit_h2v2_row(near: &[u8], curr: &[u8], output_width: usize, out: &mut [u8]) {
    emit_h2v2_row_with(near, curr, output_width, out, |_, _, _| 0);
}

/// [`emit_h2v2_row`] whose interior pairs may start with a SIMD prefix:
/// `vector_pairs(curr, near, interior)` fills a leading run of pairs with
/// the same arithmetic and returns its length.
#[expect(
    clippy::cast_possible_truncation,
    reason = "libjpeg-compatible weighted sums are shifted back into the u8 chroma range"
)]
pub(crate) fn emit_h2v2_row_with(
    near: &[u8],
    curr: &[u8],
    output_width: usize,
    out: &mut [u8],
    vector_pairs: impl FnOnce(&[u8], &[u8], &mut [u8]) -> usize,
) {
    let n = curr.len();
    let visible_width = output_width.min(out.len());
    let visible = &mut out[..visible_width];
    if n <= 1 || visible.is_empty() {
        for (x, slot) in visible.iter_mut().enumerate() {
            *slot = h2v2_fancy_sample_with_len(near, curr, n, n * 2, x);
        }
        return;
    }
    let colsum = |i: usize| 3 * u16::from(curr[i]) + u16::from(near[i]);
    visible[0] = ((4 * colsum(0) + 8) >> 4) as u8;
    // Interior pairs, as an indexed loop over pre-sized slices so the
    // compiler drops the bounds checks and vectorizes the interleaved stores.
    let pairs = (visible_width - 1) / 2;
    let (curr_band, near_band) = (&curr[..=pairs], &near[..=pairs]);
    let interior = &mut visible[1..=2 * pairs];
    let done = vector_pairs(curr_band, near_band, interior).min(pairs);
    for i in done..pairs {
        let left = 3 * u16::from(curr_band[i]) + u16::from(near_band[i]);
        let right = 3 * u16::from(curr_band[i + 1]) + u16::from(near_band[i + 1]);
        interior[2 * i] = ((3 * left + right + 7) >> 4) as u8;
        interior[2 * i + 1] = ((3 * right + left + 8) >> 4) as u8;
    }
    if visible_width.is_multiple_of(2) {
        // The last odd column of a full row, or an odd visible width.
        visible[visible_width - 1] =
            h2v2_fancy_sample_with_len(near, curr, n, n * 2, visible_width - 1);
    }
}

/// Loop driver for the SIMD `vector_pairs` of [`emit_h2v2_row_with`]: calls
/// `block(c0, c1, n0, n1, out)` for each run of sixteen interior pairs that
/// fits, where `c0`/`n0` are `curr`/`near` samples `i..i + 16`, `c1`/`n1`
/// samples `i + 1..i + 17`, and `out` the 32 outputs of pairs `i..i + 16`.
/// With column sums `cs(i) = 3 * curr[i] + near[i]`, pair `i` is
/// `interior[2i] = (3 * cs(i) + cs(i + 1) + 7) >> 4` and
/// `interior[2i + 1] = (3 * cs(i + 1) + cs(i) + 8) >> 4`, exactly as
/// libjpeg-turbo's `h2v2_fancy_upsample`; each ISA supplies only that
/// arithmetic. Returns how many pairs were filled.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[expect(
    clippy::inline_always,
    reason = "the driver must inline into each ISA's target-feature kernel so the block closure inlines too"
)]
#[inline(always)]
pub(crate) fn h2v2_fancy_pair_blocks(
    curr: &[u8],
    near: &[u8],
    interior: &mut [u8],
    mut block: impl FnMut(&[u8; 16], &[u8; 16], &[u8; 16], &[u8; 16], &mut [u8; 32]),
) -> usize {
    let pairs = interior.len() / 2;
    let mut done = 0;
    // Each step reads samples `done..done + 17` and writes 32 outputs.
    while done + 16 <= pairs {
        let (Some(c0), Some(c1), Some(n0), Some(n1)) = (
            curr.get(done..).and_then(<[u8]>::first_chunk::<16>),
            curr.get(done + 1..).and_then(<[u8]>::first_chunk::<16>),
            near.get(done..).and_then(<[u8]>::first_chunk::<16>),
            near.get(done + 1..).and_then(<[u8]>::first_chunk::<16>),
        ) else {
            break;
        };
        let Some(out) = interior[2 * done..].first_chunk_mut::<32>() else {
            break;
        };
        block(c0, c1, n0, n1, out);
        done += 16;
    }
    done
}

#[inline]
pub(crate) fn h2v2_fancy_sample(near: &[u8], curr: &[u8], x: usize) -> u8 {
    debug_assert_eq!(near.len(), curr.len());
    h2v2_fancy_sample_with_len(near, curr, curr.len(), curr.len() * 2, x)
}

// Only the NEON row filler samples by explicit output width; the scalar and
// x86 paths go through h2v2_fancy_sample.
#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) fn h2v2_fancy_sample_for_width(
    near: &[u8],
    curr: &[u8],
    output_width: usize,
    x: usize,
) -> u8 {
    debug_assert_eq!(near.len(), curr.len());
    h2v2_fancy_sample_with_len(near, curr, curr.len(), output_width, x)
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "libjpeg-compatible weighted sums are shifted back into the u8 chroma range"
)]
fn h2v2_fancy_sample_with_len(
    near: &[u8],
    curr: &[u8],
    n: usize,
    output_width: usize,
    x: usize,
) -> u8 {
    if n == 0 {
        return 0;
    }
    let sample = (x / 2).min(n - 1);
    // Column sums: `colsum[i] = 3 * curr[i] + near[i]`. libjpeg-turbo streams
    // these as `this/next/last` without materializing the whole array.
    let colsum = |i: usize| 3 * u32::from(curr[i]) + u32::from(near[i]);
    if n == 1 {
        return ((4 * colsum(0) + 8) >> 4) as u8;
    }

    let this = colsum(sample);
    match x {
        0 => ((this * 4 + 8) >> 4) as u8,
        _ if x == output_width - 1 => ((this * 4 + 7) >> 4) as u8,
        _ if x.is_multiple_of(2) => {
            let last = colsum(sample - 1);
            ((this * 3 + last + 8) >> 4) as u8
        }
        _ => {
            let next = colsum(sample + 1);
            ((this * 3 + next + 7) >> 4) as u8
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn upsample_1x1_is_memcpy() {
        let input = vec![1u8, 2, 3, 4];
        let mut output = vec![0u8; 4];
        upsample_1x1(&input, &mut output);
        assert_eq!(output, input);
    }

    #[test]
    fn replicate_row_repeats_each_sample_and_then_the_last() {
        // Every ratio, with outputs that stop inside a run, end on one, and
        // run past the last sample.
        for h_ratio in 1..=9usize {
            for input_len in 1..=9u8 {
                let input: alloc::vec::Vec<u8> = (0..input_len).map(|i| 10 + i * 7).collect();
                for output_len in 0..=usize::from(input_len) * h_ratio + h_ratio + 3 {
                    let expected: alloc::vec::Vec<u8> = (0..output_len)
                        .map(|x| input[(x / h_ratio).min(input.len() - 1)])
                        .collect();
                    let mut output = vec![0xAAu8; output_len];
                    upsample_replicate_row(&input, h_ratio, &mut output);
                    assert_eq!(
                        output, expected,
                        "ratio {h_ratio} input {input_len} output {output_len}"
                    );
                }
            }
        }
    }

    #[test]
    fn replicate_row_widens_sixteen_bit_samples() {
        let input = [4095u16, 0, 2048];
        let mut output = [1u16; 14];
        upsample_replicate_row(&input, 4, &mut output);
        assert_eq!(
            output,
            [4095, 4095, 4095, 4095, 0, 0, 0, 0, 2048, 2048, 2048, 2048, 2048, 2048]
        );
    }

    #[test]
    fn replicate_row_leaves_output_alone_without_samples() {
        let mut output = [7u8; 5];
        upsample_replicate_row(&[], 4, &mut output);
        assert_eq!(output, [7; 5]);
    }

    #[test]
    fn h2v1_fancy_replicates_edges_and_interpolates_middle() {
        let input = vec![10u8, 20, 30, 40];
        let mut output = vec![0u8; 8];
        upsample_h2v1_fancy(&input, &mut output);
        assert_eq!(output[0], 10);
        assert_eq!(output[1], 13);
        assert_eq!(output[2], 17);
        assert_eq!(output[3], 23);
        assert_eq!(output[4], 27);
        assert_eq!(output[5], 33);
        assert_eq!(output[6], 37);
        assert_eq!(output[7], 40);
    }

    #[test]
    fn h2v1_fancy_matches_libjpeg_ordered_rounding_at_edges_and_odd_widths() {
        let inputs = [
            vec![0u8, 1, 2],
            vec![255u8, 254, 253],
            vec![0u8, 255, 0, 255],
            vec![17u8, 64, 129, 192, 240],
        ];

        for input in inputs {
            for output_width in 1..=input.len() * 2 {
                let mut actual = vec![0u8; output_width];
                upsample_h2v1_fancy_row(&input, output_width, &mut actual);

                let expected = (0..output_width)
                    .map(|x| {
                        let sample = x / 2;
                        match x {
                            0 => input[0],
                            _ if x == input.len() * 2 - 1 => input[input.len() - 1],
                            _ if x.is_multiple_of(2) => u8::try_from(
                                (3 * u32::from(input[sample]) + u32::from(input[sample - 1]) + 1)
                                    >> 2,
                            )
                            .expect("weighted u8 interpolation stays in range"),
                            _ => u8::try_from(
                                (3 * u32::from(input[sample]) + u32::from(input[sample + 1]) + 2)
                                    >> 2,
                            )
                            .expect("weighted u8 interpolation stays in range"),
                        }
                    })
                    .collect::<Vec<_>>();

                assert_eq!(actual, expected, "input={input:?}, width={output_width}");
            }
        }
    }

    #[test]
    fn h2v1_fancy_handles_single_sample_row() {
        let input = vec![42u8];
        let mut output = vec![0u8; 2];
        upsample_h2v1_fancy(&input, &mut output);
        assert_eq!(output, vec![42, 42]);
    }

    #[test]
    fn h2v2_fancy_produces_uniform_output_for_uniform_input() {
        let row = vec![100u8; 4];
        let mut top = vec![0u8; 8];
        let mut bot = vec![0u8; 8];
        upsample_h2v2_fancy(&row, &row, &row, &mut top, &mut bot);
        assert!(top.iter().all(|&v| v == 100));
        assert!(bot.iter().all(|&v| v == 100));
    }

    #[test]
    fn h2v2_fancy_blends_toward_adjacent_row_asymmetrically() {
        let prev = vec![0u8; 2];
        let curr = vec![200u8; 2];
        let next = vec![200u8; 2];
        let mut top = vec![0u8; 4];
        let mut bot = vec![0u8; 4];
        upsample_h2v2_fancy(&prev, &curr, &next, &mut top, &mut bot);
        assert_eq!(top[0], 150);
        assert_eq!(bot[0], 200);
    }

    #[test]
    fn h2v1_fancy_row_matches_truncated_full_output() {
        let input = vec![10u8, 20, 30, 40];
        let mut full = vec![0u8; 8];
        let mut truncated = vec![0u8; 7];
        upsample_h2v1_fancy(&input, &mut full);
        upsample_h2v1_fancy_row(&input, truncated.len(), &mut truncated);
        assert_eq!(truncated, full[..truncated.len()]);
    }

    #[test]
    fn h2v2_fancy_rows_match_truncated_full_output() {
        let prev = vec![0u8, 10, 20, 30];
        let curr = vec![40u8, 50, 60, 70];
        let next = vec![80u8, 90, 100, 110];
        let mut full_top = vec![0u8; 8];
        let mut full_bot = vec![0u8; 8];
        let mut truncated_top = vec![0u8; 7];
        let mut truncated_bot = vec![0u8; 7];

        upsample_h2v2_fancy(&prev, &curr, &next, &mut full_top, &mut full_bot);
        upsample_h2v2_fancy_rows(
            &prev,
            &curr,
            &next,
            truncated_top.len(),
            &mut truncated_top,
            &mut truncated_bot,
        );

        assert_eq!(truncated_top, full_top[..truncated_top.len()]);
        assert_eq!(truncated_bot, full_bot[..truncated_bot.len()]);
    }
}
