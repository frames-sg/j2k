// SPDX-License-Identifier: MIT OR Apache-2.0

//! Run retained component steps in codestream order. Both payload formats feed
//! the same wavelet, store and color-transform operations.

use crate::error::{DecodingError, Result};
use crate::{
    HtCodeBlockPayloadRanges, J2kClassicCodeBlockPayload, J2kCodestreamRange,
    J2kDirectGrayscalePlan, J2kRect, J2kWaveletTransform,
};

use super::component::{execute_ht_sub_band_referenced, HtWorkspaces};
use super::payload::ReferencedPayloadCursor;
use super::{decoded_components, J2kDirectDecodedComponents};
use crate::direct_cpu::component::{execute_component_steps, ComponentStore, SubBand};
use crate::direct_cpu::plan_view::ReferencedPlanView;
use crate::direct_cpu::referenced_classic::{
    execute_classic_sub_band_with_workspaces, ClassicPayloadCursor, ClassicWorkspaces,
};
use crate::direct_cpu::{
    apply_inverse_mct_region, plans_have_fractional_samples, rounds_at_store,
    DirectComponentBandScratch, DirectComponentPlane, DirectWorkspaceBudget, J2kDirectCpuScratch,
};

pub(in crate::direct_cpu) enum ReferencedDecoder<'a> {
    Classic(ClassicPayloadCursor<'a>),
    Htj2k(ReferencedPayloadCursor<'a>),
}

impl<'a> ReferencedDecoder<'a> {
    pub(in crate::direct_cpu) fn classic(
        input: &'a [u8],
        payloads: &'a [J2kClassicCodeBlockPayload],
        ranges: &'a [J2kCodestreamRange],
    ) -> Self {
        Self::Classic(ClassicPayloadCursor::new(payloads, ranges, input))
    }

    pub(in crate::direct_cpu) fn htj2k(
        input: &'a [u8],
        payloads: &'a [HtCodeBlockPayloadRanges],
    ) -> Self {
        Self::Htj2k(ReferencedPayloadCursor::new(input, payloads))
    }

    fn ensure_exhausted(&self) -> Result<()> {
        match self {
            Self::Classic(cursor) => cursor.ensure_exhausted(),
            Self::Htj2k(ht) => ht.ensure_exhausted(),
        }
    }

    pub(in crate::direct_cpu) fn execute_planes<'scratch>(
        mut self,
        plan: ReferencedPlanView<'a>,
        signed: bool,
        scratch: &'scratch mut J2kDirectCpuScratch,
        budget: DirectWorkspaceBudget,
    ) -> Result<J2kDirectDecodedComponents<'scratch>> {
        let mut initialized = [false; 4];
        for index in 0..plan.tile_count() {
            self.decode_tile(
                plan,
                index,
                scratch,
                budget,
                Some((signed, &mut initialized)),
            )?;
        }
        self.ensure_exhausted()?;
        decoded_components(plan, scratch)
    }

    pub(in crate::direct_cpu) fn decode_native_bands(
        mut self,
        plan: ReferencedPlanView<'a>,
        index: usize,
        scratch: &mut J2kDirectCpuScratch,
        budget: DirectWorkspaceBudget,
    ) -> Result<()> {
        self.decode_tile(plan, index, scratch, budget, None)?;
        self.ensure_exhausted()
    }

    fn decode_tile(
        &mut self,
        plan: ReferencedPlanView<'a>,
        index: usize,
        scratch: &mut J2kDirectCpuScratch,
        budget: DirectWorkspaceBudget,
        planes: Option<(bool, &mut [bool; 4])>,
    ) -> Result<()> {
        let tile = plan.tile(index)?;
        let components = plan.tile_components(index)?;
        let transform = plan.tile_color_transform(index)?;
        let mut tile_classic = None;
        let (classic, ht) = match self {
            Self::Classic(cursor) => (cursor, None),
            Self::Htj2k(ht) => {
                let local = tile_classic.insert(ClassicPayloadCursor::new(
                    tile.classic_payloads(),
                    tile.classic_ranges(),
                    ht.encoded_input,
                ));
                (local, Some(ht))
            }
        };
        let entropy = TileEntropy {
            // The HT plan budgets one serial workspace for its classic blocks.
            classic_workspace: BlockWorkspaces::new(
                &mut scratch.classic_workspace,
                &mut scratch.classic_task_workspaces,
                ht.is_none() && scratch.parallel,
                budget,
            ),
            ht_workspace: BlockWorkspaces::new(
                &mut scratch.ht_workspace,
                &mut scratch.ht_task_workspaces,
                scratch.parallel,
                budget,
            ),
            classic,
            ht,
            compressed: &mut scratch.compressed_payload,
        };
        let output = planes.map(|(signed, initialized)| PlaneOutput {
            planes: &mut scratch.component_planes,
            initialized,
            signed,
            parallel: scratch.parallel,
        });
        execute_components(
            components,
            transform,
            tile.destination_rect(),
            &mut scratch.component_band_sets,
            Some(entropy),
            output,
        )?;
        if let Some(cursor) = tile_classic {
            cursor.ensure_exhausted()?;
        }
        Ok(())
    }
}

/// One decoder workspace, plus the workers admitted for parallel code blocks.
pub(in crate::direct_cpu) struct BlockWorkspaces<'a, Main, Task> {
    pub(in crate::direct_cpu) main: &'a mut Main,
    #[cfg_attr(
        not(feature = "parallel"),
        expect(dead_code, reason = "serial builds use only the main workspace")
    )]
    pub(in crate::direct_cpu) tasks: &'a mut [Task],
    #[cfg_attr(
        not(feature = "parallel"),
        expect(dead_code, reason = "only parallel dispatch allocates task buffers")
    )]
    pub(in crate::direct_cpu) budget: DirectWorkspaceBudget,
}

impl<'a, Main, Task> BlockWorkspaces<'a, Main, Task> {
    fn new(
        main: &'a mut Main,
        tasks: &'a mut [Task],
        parallel: bool,
        budget: DirectWorkspaceBudget,
    ) -> Self {
        Self {
            main,
            tasks: if parallel { tasks } else { &mut [] },
            budget,
        }
    }
}

struct TileEntropy<'work, 'input> {
    classic: &'work mut ClassicPayloadCursor<'input>,
    ht: Option<&'work mut ReferencedPayloadCursor<'input>>,
    classic_workspace: ClassicWorkspaces<'work>,
    ht_workspace: HtWorkspaces<'work>,
    compressed: &'work mut alloc::vec::Vec<u8>,
}

struct PlaneOutput<'a> {
    planes: &'a mut [DirectComponentPlane],
    initialized: &'a mut [bool; 4],
    signed: bool,
    parallel: bool,
}

pub(in crate::direct_cpu) fn finish_tile_components(
    components: &[J2kDirectGrayscalePlan],
    transform: Option<([u8; 3], bool, J2kWaveletTransform)>,
    destination: J2kRect,
    signed: bool,
    scratch: &mut J2kDirectCpuScratch,
) -> Result<()> {
    // Staged execution has decoded the bands and initialized the destination
    // planes before the first tile. It finishes wavelet steps serially.
    let output = PlaneOutput {
        planes: &mut scratch.component_planes,
        initialized: &mut [true; 4],
        signed,
        parallel: false,
    };
    execute_components(
        components,
        transform,
        destination,
        &mut scratch.component_band_sets,
        None,
        Some(output),
    )
}

/// Consume steps in plan order. Staged tiles supply bands from the preceding
/// entropy stage. Native-output tiles hand those bands to the fused writer.
fn execute_components(
    components: &[J2kDirectGrayscalePlan],
    transform: Option<([u8; 3], bool, J2kWaveletTransform)>,
    destination: J2kRect,
    band_sets: &mut [DirectComponentBandScratch],
    mut entropy: Option<TileEntropy<'_, '_>>,
    mut output: Option<PlaneOutput<'_>>,
) -> Result<()> {
    if band_sets.len() < components.len()
        || output.as_ref().is_some_and(|out| {
            out.planes.len() < components.len() || out.initialized.len() < components.len()
        })
    {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    let writes_planes = output.is_some();
    let mct = transform.is_some_and(|(_, mct, _)| mct);
    for (channel, (component, bands)) in components.iter().zip(band_sets).enumerate() {
        if entropy.is_some() {
            bands.reset();
        }
        let plane = output.as_mut().map(|out| ComponentStore {
            plane: &mut out.planes[channel],
            initialized: &mut out.initialized[channel],
            round_before_shift: rounds_at_store(mct, channel),
            parallel: out.parallel,
        });
        execute_component_steps(component, bands, plane, |band, bands| {
            let Some(read) = &mut entropy else {
                // The staged route already decoded every band.
                return Ok(());
            };
            match band {
                SubBand::Classic(band) => execute_classic_sub_band_with_workspaces(
                    band,
                    bands,
                    read.classic,
                    read.compressed,
                    &mut read.classic_workspace,
                ),
                SubBand::Ht(band) => {
                    let cursor = read.ht.as_deref_mut().ok_or(if writes_planes {
                        DecodingError::UnsupportedFeature(
                            "referenced classic CPU plan encountered HT code blocks",
                        )
                    } else {
                        DecodingError::CodeBlockDecodeFailure
                    })?;
                    execute_ht_sub_band_referenced(
                        band,
                        bands,
                        cursor,
                        read.compressed,
                        &mut read.ht_workspace,
                    )
                }
            }
        })?;
    }
    if let (Some(out), Some((depths, true, wavelet))) = (output, transform) {
        let [r, g, b, ..] = out.planes else {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        };
        apply_inverse_mct_region(
            wavelet,
            depths,
            out.signed,
            plans_have_fractional_samples(wavelet, components),
            destination,
            [r, g, b],
        )?;
    }
    Ok(())
}
