// SPDX-License-Identifier: MIT OR Apache-2.0

use core::ops::Range;

use super::{sequential_mcu_grid, DeviceBlockGrid, McuWindow};
use crate::entropy::huffman::{FULL_PRIMARY_ENTRIES, NARROW_PRIMARY_ENTRIES};
use crate::entropy::sequential::layout::McuColumns;
use crate::entropy::sequential::restart::{enter_scan_at_mcu, finish_scan, skip_mcu};
use crate::entropy::sequential::{HuffmanPrimaryWidth, PreparedDecodePlan};
use crate::error::{JpegError, Warning};
use crate::internal::checkpoint::DeviceCheckpoint;
use alloc::vec::Vec;

/// Resume at or before the first requested MCU row, skipping outside columns in
/// entropy order. Zero unused rows within each plane's `window.cols * h` by
/// `window.rows * v` block grid. Check the scan tail only for `validate_eoi`.
pub(crate) fn decode_scan_dct_rows_into(
    plan: &PreparedDecodePlan,
    scan_bytes: &[u8],
    traversal: DctRowsTraversal<'_>,
    blocks: &mut [[i16; 64]],
) -> Result<Vec<Warning>, JpegError> {
    match plan.huffman_primary_width {
        HuffmanPrimaryWidth::Narrow8 => decode_scan_dct_rows_into_with_entries::<
            NARROW_PRIMARY_ENTRIES,
        >(plan, scan_bytes, traversal, blocks),
        HuffmanPrimaryWidth::Full12 => {
            decode_scan_dct_rows_into_with_entries::<FULL_PRIMARY_ENTRIES>(
                plan, scan_bytes, traversal, blocks,
            )
        }
    }
}

pub(crate) struct DctRowsTraversal<'a> {
    /// The MCUs whose blocks are kept.
    pub(crate) window: McuWindow,
    /// The MCU rows entropy-decoded, in scan order.
    pub(crate) rows: Range<u32>,
    pub(crate) checkpoint: Option<&'a DeviceCheckpoint>,
    /// Whether the end of the scan follows `rows` and is checked.
    pub(crate) validate_eoi: bool,
}

fn decode_scan_dct_rows_into_with_entries<const N: usize>(
    plan: &PreparedDecodePlan,
    scan_bytes: &[u8],
    traversal: DctRowsTraversal<'_>,
    blocks: &mut [[i16; 64]],
) -> Result<Vec<Warning>, JpegError> {
    let DctRowsTraversal {
        window,
        rows,
        checkpoint,
        validate_eoi,
    } = traversal;
    let (mcus_per_row, mcu_rows) = sequential_mcu_grid(plan);
    if !window.lies_within((mcus_per_row, mcu_rows)) {
        return Err(JpegError::InternalInvariant {
            reason: "sequential device DCT window lies outside the scan",
        });
    }
    if rows.is_empty() || rows.end > mcu_rows {
        return Err(JpegError::InternalInvariant {
            reason: "sequential device DCT rows lie outside the scan",
        });
    }
    let grid = DeviceBlockGrid::new(
        plan,
        (window.cols, window.rows),
        blocks.len(),
        "sequential device DCT storage disagrees with the window block grid",
    )?;
    for row in 0..window.rows {
        if !rows.contains(&(window.row + row)) {
            grid.zero_mcu_row(plan, blocks, row);
        }
    }

    let columns = McuColumns::new((mcus_per_row, mcu_rows), window.col, window.cols);
    let wide_huffman = plan.prefers_wide_huffman(scan_bytes.len());
    let mut cursor = enter_scan_at_mcu::<N>(
        plan,
        scan_bytes,
        checkpoint,
        columns.mcu_position(0, rows.start),
        wide_huffman,
    )?;

    for mcu_y in rows {
        let window_row = mcu_y
            .checked_sub(window.row)
            .filter(|&row| row < window.rows);
        for mcu_x in 0..mcus_per_row {
            if cursor
                .restart
                .begin_mcu(&mut cursor.br, columns.mcu_position(mcu_x, mcu_y))?
            {
                cursor.prev_dc = [0; 4];
            }
            match window_row {
                Some(row) if columns.contains(mcu_x) => grid.decode_mcu::<N>(
                    plan,
                    &mut cursor.br,
                    &mut cursor.prev_dc,
                    blocks,
                    (columns.local(mcu_x), row),
                )?,
                _ => skip_mcu::<N>(plan, &mut cursor.br, &mut cursor.prev_dc, wide_huffman)?,
            }
            cursor.restart.end_mcu();
        }
    }
    finish_scan(&mut cursor.br, validate_eoi)
}
