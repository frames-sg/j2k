// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared retained-plan traversal and component assembly.

use super::{
    prepare_classic_sub_band_groups, prepare_ht_sub_band_groups,
    prepare_referenced_classic_sub_band, prepare_referenced_ht_sub_band, Arc, BandRequiredRegion,
    CpuTier1CoefficientCache, DirectTier1Mode, Error, HtCodeBlockPayloadRanges,
    J2kDirectGrayscaleStep, NativeGrayscalePlan, PreparedDirectGrayscalePlan,
    PreparedDirectGrayscaleStep, PreparedDirectIdwt, ReferencedClassicPayloadCursor,
};

#[cfg(all(test, target_os = "macos"))]
mod tests;

pub(super) fn validate_payload_record_span(
    span: j2k_native::J2kReferencedPayloadRecordSpan,
    cursor: usize,
    payload_count: usize,
    state: &'static str,
) -> Result<usize, Error> {
    if span.first_record != cursor {
        return Err(Error::MetalStateInvariant {
            state,
            reason: "tile payload-record spans are not contiguous in geometry traversal order",
        });
    }
    let end = span.end_record().ok_or(Error::MetalStateInvariant {
        state,
        reason: "tile payload-record span overflowed",
    })?;
    if end > payload_count {
        return Err(Error::MetalStateInvariant {
            state,
            reason: "tile payload-record span exceeds the retained payload table",
        });
    }
    Ok(end)
}

#[cfg(target_os = "macos")]
pub(super) fn validate_referenced_component_metadata(
    first: &NativeGrayscalePlan,
    component: &NativeGrayscalePlan,
) -> Result<(), Error> {
    if component.dimensions != first.dimensions
        || component.bit_depth != first.bit_depth
        || component.signed != first.signed
    {
        return Err(Error::MetalStateInvariant {
            state: "referenced multi-tile component metadata",
            reason: "tile component dimensions or bit depth changed within one image",
        });
    }
    Ok(())
}

#[cfg(target_os = "macos")]
pub(super) fn append_referenced_classic_component_steps(
    geometry: &NativeGrayscalePlan,
    payloads: &mut ReferencedClassicPayloadCursor<'_>,
    steps: &mut Vec<PreparedDirectGrayscaleStep>,
    _allocation_context: &'static str,
) -> Result<(), Error> {
    for step in &geometry.steps {
        match step {
            J2kDirectGrayscaleStep::ClassicSubBand(sub_band) => {
                steps.push(PreparedDirectGrayscaleStep::ClassicSubBand(
                    prepare_referenced_classic_sub_band(sub_band, payloads)?,
                ));
            }
            J2kDirectGrayscaleStep::HtSubBand(_) => {
                return Err(Error::MetalStateInvariant {
                    state: "classic J2K referenced direct plan",
                    reason: "classic referenced plan contains an HT code-block step",
                });
            }
            J2kDirectGrayscaleStep::Idwt(idwt) => {
                steps.push(PreparedDirectGrayscaleStep::Idwt(PreparedDirectIdwt {
                    step: *idwt,
                    output_window: BandRequiredRegion::full(idwt.rect.width(), idwt.rect.height()),
                }));
            }
            J2kDirectGrayscaleStep::Store(store) => {
                steps.push(PreparedDirectGrayscaleStep::Store(*store));
            }
        }
    }
    Ok(())
}

#[cfg(target_os = "macos")]
pub(super) fn finish_referenced_component_plan(
    plan: &NativeGrayscalePlan,
    steps: Vec<PreparedDirectGrayscaleStep>,
    _allocation_context: &'static str,
) -> Result<PreparedDirectGrayscalePlan, Error> {
    let tier1_prepare_mode = DirectTier1Mode::Metal;
    let classic_groups = prepare_classic_sub_band_groups(&steps, tier1_prepare_mode)?;
    let ht_groups = prepare_ht_sub_band_groups(&steps, tier1_prepare_mode)?;
    Ok(PreparedDirectGrayscalePlan {
        dimensions: plan.dimensions,
        bit_depth: plan.bit_depth,
        signed: plan.signed,
        round_centered_store: true,
        tier1_prepare_mode,
        steps,
        classic_groups,
        ht_groups,
        cpu_tier1_cache: Arc::new(CpuTier1CoefficientCache::default()),
    })
}

#[cfg(target_os = "macos")]
pub(super) fn append_referenced_htj2k_component_steps(
    geometry: &NativeGrayscalePlan,
    input: &Arc<[u8]>,
    payloads: &[HtCodeBlockPayloadRanges],
    payload_cursor: &mut usize,
    classic_payloads: &mut ReferencedClassicPayloadCursor<'_>,
    steps: &mut Vec<PreparedDirectGrayscaleStep>,
) -> Result<(), Error> {
    for step in &geometry.steps {
        match step {
            J2kDirectGrayscaleStep::ClassicSubBand(sub_band) => {
                steps.push(PreparedDirectGrayscaleStep::ClassicSubBand(
                    prepare_referenced_classic_sub_band(sub_band, classic_payloads)?,
                ));
            }
            J2kDirectGrayscaleStep::HtSubBand(sub_band) => {
                steps.push(PreparedDirectGrayscaleStep::HtSubBand(
                    prepare_referenced_ht_sub_band(sub_band, input, payloads, payload_cursor)?,
                ));
            }
            J2kDirectGrayscaleStep::Idwt(idwt) => {
                steps.push(PreparedDirectGrayscaleStep::Idwt(PreparedDirectIdwt {
                    step: *idwt,
                    output_window: BandRequiredRegion::full(idwt.rect.width(), idwt.rect.height()),
                }));
            }
            J2kDirectGrayscaleStep::Store(store) => {
                steps.push(PreparedDirectGrayscaleStep::Store(*store));
            }
        }
    }
    Ok(())
}

/// Most Tier-1 coefficients that one merged group of consecutive tiles
/// decodes; the next tile starts another group. A 4096x4096 component fits
/// in one group.
#[cfg(target_os = "macos")]
const MAX_MERGED_TILE_TIER1_COEFFICIENTS: usize = 1 << 24;

/// Reorders a multi-tile component plan so that the Tier-1 sub-band steps of
/// consecutive tiles come before those tiles' inverse transforms and stores,
/// and regroups them.
///
/// A flattened multi-tile plan otherwise holds one sub-band group per tile.
/// Its executors encode the groups into one serial compute encoder, where
/// each dispatch lasts as long as its slowest code block and the next waits
/// for it, so a 64-tile component runs 64 mostly idle Tier-1 dispatches in
/// a row. Merged, the tiles' code blocks share one dispatch, as a single-tile
/// image's do.
///
/// Every step keeps its band ids, and the inverse transforms and stores keep
/// their order, so each still reads bands written before it. A plan with one
/// tile, or whose band ids don't rise from one tile to the next as the
/// native planner allocates them, is left as it is.
#[cfg(target_os = "macos")]
pub(crate) fn merge_tile_tier1_steps(plan: &mut PreparedDirectGrayscalePlan) -> Result<(), Error> {
    merge_tile_tier1_steps_within(plan, MAX_MERGED_TILE_TIER1_COEFFICIENTS)
}

/// [`merge_tile_tier1_steps`] with groups of at most `max_coefficients`
/// Tier-1 coefficients, except that a group always takes at least one tile.
#[cfg(target_os = "macos")]
fn merge_tile_tier1_steps_within(
    plan: &mut PreparedDirectGrayscalePlan,
    max_coefficients: usize,
) -> Result<(), Error> {
    let context = "J2K MetalDirect merged tile Tier-1 order";
    let Some(order) = merged_tile_tier1_order(&plan.steps, max_coefficients, context)? else {
        return Ok(());
    };
    let mut budget = crate::batch_allocation::BatchMetadataBudget::new(context);
    let mut slots = budget.try_vec(plan.steps.len(), context)?;
    slots.extend(std::mem::take(&mut plan.steps).into_iter().map(Some));
    let mut steps = budget.try_vec(slots.len(), context)?;
    for index in order {
        steps.push(slots.get_mut(index).and_then(Option::take).ok_or(
            Error::MetalStateInvariant {
                state: context,
                reason: "merged step order does not visit every step once",
            },
        )?);
    }
    plan.steps = steps;
    plan.classic_groups = prepare_classic_sub_band_groups(&plan.steps, plan.tier1_prepare_mode)?;
    plan.ht_groups = prepare_ht_sub_band_groups(&plan.steps, plan.tier1_prepare_mode)?;
    Ok(())
}

/// [`merge_tile_tier1_steps`] for each component of a color plan.
#[cfg(target_os = "macos")]
pub(crate) fn merge_color_tile_tier1_steps(
    plan: &mut super::PreparedDirectColorPlan,
) -> Result<(), Error> {
    plan.component_plans
        .iter_mut()
        .try_for_each(merge_tile_tier1_steps)
}

#[cfg(target_os = "macos")]
fn is_tier1_step(step: &PreparedDirectGrayscaleStep) -> bool {
    matches!(
        step,
        PreparedDirectGrayscaleStep::ClassicSubBand(_) | PreparedDirectGrayscaleStep::HtSubBand(_)
    )
}

#[cfg(target_os = "macos")]
fn tier1_coefficients(step: &PreparedDirectGrayscaleStep) -> usize {
    let (width, height) = match step {
        PreparedDirectGrayscaleStep::ClassicSubBand(sub_band) => (sub_band.width, sub_band.height),
        PreparedDirectGrayscaleStep::HtSubBand(sub_band) => (sub_band.width, sub_band.height),
        PreparedDirectGrayscaleStep::Idwt(_) | PreparedDirectGrayscaleStep::Store(_) => (0, 0),
    };
    (width as usize).saturating_mul(height as usize)
}

/// The band ids `step` writes or reads.
#[cfg(target_os = "macos")]
fn step_band_ids(step: &PreparedDirectGrayscaleStep) -> [Option<j2k_native::J2kDirectBandId>; 5] {
    match step {
        PreparedDirectGrayscaleStep::ClassicSubBand(sub_band) => {
            [Some(sub_band.band_id), None, None, None, None]
        }
        PreparedDirectGrayscaleStep::HtSubBand(sub_band) => {
            [Some(sub_band.band_id), None, None, None, None]
        }
        PreparedDirectGrayscaleStep::Idwt(idwt) => [
            Some(idwt.step.ll_band_id),
            Some(idwt.step.hl_band_id),
            Some(idwt.step.lh_band_id),
            Some(idwt.step.hh_band_id),
            Some(idwt.step.output_band_id),
        ],
        PreparedDirectGrayscaleStep::Store(store) => {
            [Some(store.input_band_id), None, None, None, None]
        }
    }
}

/// The merged execution order of `steps` as indices into it, or `None` when
/// it has one tile or its band ids don't rise from tile to tile.
///
/// Each tile is the run of steps that ends at its store. Every band id of a
/// tile must be at most its store's input band and above the previous
/// tile's, so that dropping a tile's bands at its store drops none of a later
/// tile's.
#[cfg(target_os = "macos")]
fn merged_tile_tier1_order(
    steps: &[PreparedDirectGrayscaleStep],
    max_coefficients: usize,
    context: &'static str,
) -> Result<Option<Vec<usize>>, Error> {
    let mut budget = crate::batch_allocation::BatchMetadataBudget::new(context);
    let mut tile_ends = budget.try_vec(steps.len(), context)?;
    let mut previous_store_band = None;
    let mut tile_start = 0;
    for (index, step) in steps.iter().enumerate() {
        let PreparedDirectGrayscaleStep::Store(store) = step else {
            continue;
        };
        let tile = &steps[tile_start..=index];
        let in_range = |id: j2k_native::J2kDirectBandId| {
            id <= store.input_band_id && previous_store_band.is_none_or(|previous| id > previous)
        };
        if !tile.iter().flat_map(step_band_ids).flatten().all(in_range) {
            return Ok(None);
        }
        previous_store_band = Some(store.input_band_id);
        tile_ends.push(index + 1);
        tile_start = index + 1;
    }
    if tile_ends.len() < 2 || tile_start != steps.len() {
        return Ok(None);
    }

    let mut order = budget.try_vec(steps.len(), context)?;
    let mut chunk_start = 0;
    let mut tile = 0;
    while tile < tile_ends.len() {
        // Gather tiles until the next would take the group past its limit;
        // a chunk always holds at least one tile.
        let mut chunk_end = tile_ends[tile];
        let mut coefficients: usize = steps[chunk_start..chunk_end]
            .iter()
            .map(tier1_coefficients)
            .sum();
        tile += 1;
        while tile < tile_ends.len() {
            let next: usize = steps[chunk_end..tile_ends[tile]]
                .iter()
                .map(tier1_coefficients)
                .sum();
            if coefficients.saturating_add(next) > max_coefficients {
                break;
            }
            coefficients += next;
            chunk_end = tile_ends[tile];
            tile += 1;
        }
        let chunk = chunk_start..chunk_end;
        order.extend(chunk.clone().filter(|&index| is_tier1_step(&steps[index])));
        order.extend(chunk.filter(|&index| !is_tier1_step(&steps[index])));
        chunk_start = chunk_end;
    }
    Ok(Some(order))
}
