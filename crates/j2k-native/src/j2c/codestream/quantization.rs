// SPDX-License-Identifier: MIT OR Apache-2.0

//! What the decoder keeps of QCD (T.800 A.6.4) and QCC (A.6.5).

use alloc::vec::Vec;

use super::read::read_segment;
use super::ComponentQuantization;
use crate::error::Result;
use crate::headers::segments::{Qcc, Qcd, Quantization};
use crate::headers::View;
use crate::reader::BitCursor;
use crate::try_reserve_decode_elements;

/// Read QCD.
pub(crate) fn qcd_marker(reader: &mut BitCursor<'_>) -> Result<ComponentQuantization> {
    owned_quantization(&read_segment(reader, Qcd::parse)?.quantization)
}

/// Read QCC of an image with `csiz` components: the component and its steps.
pub(crate) fn qcc_marker(
    reader: &mut BitCursor<'_>,
    csiz: u16,
) -> Result<(u16, ComponentQuantization)> {
    let qcc = read_segment(reader, |bytes| Qcc::parse(bytes, csiz))?;
    Ok((qcc.component, owned_quantization(&qcc.quantization)?))
}

fn owned_quantization(quantization: &Quantization<'_>) -> Result<ComponentQuantization> {
    let steps = quantization.steps();
    let mut step_sizes = Vec::new();
    try_reserve_decode_elements(&mut step_sizes, steps.len())?;
    step_sizes.extend(steps.iter());
    Ok(ComponentQuantization {
        style: quantization.style(),
        guard_bits: quantization.guard_bits(),
        step_sizes,
    })
}
