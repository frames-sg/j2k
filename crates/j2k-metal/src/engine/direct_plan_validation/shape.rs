// SPDX-License-Identifier: MIT OR Apache-2.0

use super::super::{
    J2kDirectStoreStep, PreparedClassicSubBand, PreparedClassicSubBandGroup, PreparedDirectIdwt,
    PreparedHtSubBand, PreparedHtSubBandGroup,
};

fn group_layout_matches(
    first: (usize, usize, &[crate::engine::PreparedBandGroupMember]),
    other: (usize, usize, &[crate::engine::PreparedBandGroupMember]),
) -> bool {
    let (end, len, members) = first;
    let (other_end, other_len, other_members) = other;
    end == other_end
        && len == other_len
        && members
            .iter()
            .map(|member| member.offset_elements)
            .eq(other_members.iter().map(|member| member.offset_elements))
}

pub(in crate::engine) fn classic_group_shapes_match(
    first: &PreparedClassicSubBandGroup,
    other: &PreparedClassicSubBandGroup,
) -> bool {
    group_layout_matches(
        (first.end_step, first.total_coefficients, &first.members),
        (other.end_step, other.total_coefficients, &other.members),
    )
}

pub(in crate::engine) fn ht_group_shapes_match(
    first: &PreparedHtSubBandGroup,
    other: &PreparedHtSubBandGroup,
) -> bool {
    group_layout_matches(
        (first.end_step, first.total_coefficients, &first.members),
        (other.end_step, other.total_coefficients, &other.members),
    )
}

pub(in crate::engine) fn classic_sub_band_shapes_match(
    first: &PreparedClassicSubBand,
    other: &PreparedClassicSubBand,
) -> bool {
    first.width == other.width && first.height == other.height
}

pub(in crate::engine) fn ht_sub_band_shapes_match(
    first: &PreparedHtSubBand,
    other: &PreparedHtSubBand,
) -> bool {
    first.width == other.width && first.height == other.height
}

pub(in crate::engine) fn idwt_shapes_match(
    first: &PreparedDirectIdwt,
    other: &PreparedDirectIdwt,
) -> bool {
    first.step.transform == other.step.transform
        && first.step.rect == other.step.rect
        && first.output_window == other.output_window
        && first.step.ll == other.step.ll
        && first.step.hl == other.step.hl
        && first.step.lh == other.step.lh
        && first.step.hh == other.step.hh
}

pub(in crate::engine) fn store_shapes_match(
    first: &J2kDirectStoreStep,
    other: &J2kDirectStoreStep,
) -> bool {
    first.input_rect == other.input_rect
        && first.source_x == other.source_x
        && first.source_y == other.source_y
        && first.copy_width == other.copy_width
        && first.copy_height == other.copy_height
        && first.output_width == other.output_width
        && first.output_height == other.output_height
        && first.output_x == other.output_x
        && first.output_y == other.output_y
        && first.addend.to_bits() == other.addend.to_bits()
}
