// SPDX-License-Identifier: MIT OR Apache-2.0

//! Reconstruct a retained native-width output after entropy decoding its components.

use super::plan_view::ReferencedPlanView;
use super::referenced::ReferencedDecoder;
use super::{
    component, referenced_native_gray, referenced_native_rgb, windowed, DirectWorkspaceBudget,
    J2kDirectCpuScratch, ReferencedNativeGray, ReferencedNativeRgb,
};
use crate::error::{DecodingError, Result};
use crate::image::IntegerRgbFormat;
use crate::j2c::idwt::window::{WindowedImagePlan, WindowedTile, WindowedTileComponents};
use crate::measures::SampleFormat;
use crate::J2kReferencedTilePlan;

pub(super) struct NativeOutputPlan<'a> {
    pub(super) shape: NativeOutputShape<'a>,
    pub(super) byte_len: usize,
}

pub(super) enum NativeOutputShape<'a> {
    Gray(ReferencedNativeGray<'a>),
    Rgb(ReferencedNativeRgb<'a>),
    Windowed(WindowedImagePlan<'a>),
}

impl<'a> NativeOutputPlan<'a> {
    pub(super) fn for_plan(view: ReferencedPlanView<'a>, signed: bool) -> Result<Option<Self>> {
        let geometry = view.geometry();
        if geometry.is_empty() || !(geometry.is_color() || geometry.is_grayscale()) {
            return Ok(None);
        }
        let component = view.component_plan(0, 0)?;
        let depth = component.bit_depth;
        if component.signed != signed || !(1..=16).contains(&depth) || (signed && depth <= 8) {
            return Ok(None);
        }
        let rect = geometry.output_rect();
        let pixels =
            crate::checked_decode_usize_product2(rect.width() as usize, rect.height() as usize)?;
        let byte_len = crate::checked_decode_usize_product2(
            pixels,
            view.component_count() * usize::from(depth.div_ceil(8)),
        )?;
        let shape = if let Some(full) = referenced_native_gray(geometry, signed) {
            NativeOutputShape::Gray(full)
        } else if let Some(full) = referenced_native_rgb(geometry, signed) {
            NativeOutputShape::Rgb(full)
        } else {
            let Some(image) = WindowedImagePlan::new(geometry)? else {
                return Ok(None);
            };
            for tile in image.tiles() {
                if !supports_window(&tile?, depth, signed) {
                    return Ok(None);
                }
            }
            NativeOutputShape::Windowed(image)
        };
        let record_count = if let NativeOutputShape::Windowed(windows) = &shape {
            windows.payload_record_count()
        } else {
            let span = view.tile(0)?.payload_records();
            if span.first_record != 0 {
                return Err(DecodingError::CodeBlockDecodeFailure.into());
            }
            span.record_count
        };
        let supplied = match view {
            ReferencedPlanView::Classic(plan) => plan.payloads().len(),
            ReferencedPlanView::Htj2k(plan) => plan.payloads().len(),
        };
        if supplied != record_count {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        Ok(Some(Self { shape, byte_len }))
    }
}

/// Whether the window's samples go straight to native output. That route adds
/// the level shift to integer samples and doesn't round them first, so
/// components with quantized steps take the ordinary one.
fn supports_window(tile: &WindowedTile<'_>, depth: u8, signed: bool) -> bool {
    match tile.components {
        WindowedTileComponents::Gray(component) => {
            component.bit_depth == depth
                && component.signed == signed
                && !component::has_quantized_steps(component)
        }
        WindowedTileComponents::Rgb(components) => {
            let Some(color) = tile.tile.color_geometry() else {
                return false;
            };
            let addend = super::canonical_rgb_store_addend(depth, signed, color.mct);
            color.transform == crate::J2kWaveletTransform::Reversible53
                && color.bit_depths == [depth; 3]
                && components.iter().all(|c| {
                    c.bit_depth == depth && c.signed == signed && !component::has_quantized_steps(c)
                })
                && tile
                    .stores
                    .iter()
                    .all(|s| s.addend.to_bits() == addend.to_bits())
        }
    }
}

enum TileOutput<'a> {
    FullGray(ReferencedNativeGray<'a>),
    FullRgb(ReferencedNativeRgb<'a>),
    Window(WindowedTile<'a>),
}

impl TileOutput<'_> {
    fn write(
        self,
        scratch: &mut J2kDirectCpuScratch,
        output: &mut [u8],
        planar: bool,
        budget: DirectWorkspaceBudget,
    ) -> Result<()> {
        let bands = scratch.component_band_sets.as_mut_slice();
        let planes = scratch.component_planes.as_mut_slice();
        let parallel = scratch.parallel;
        match self {
            Self::FullGray(gray) => {
                let ([band], [plane]) = (bands, planes) else {
                    return Err(DecodingError::CodeBlockDecodeFailure.into());
                };
                component::pack_native_gray_finish(
                    &gray.finish,
                    band,
                    plane,
                    output,
                    gray.component.bit_depth,
                    gray.component.signed,
                    parallel,
                )
            }
            Self::FullRgb(rgb) => {
                let ([red, green, blue], [rw, gw, bw, pack]) = (bands, planes) else {
                    return Err(DecodingError::CodeBlockDecodeFailure.into());
                };
                let [r, g, b] = &rgb.finishes;
                let jobs = [
                    component::reconstruct_native_finish(r, red, rw, parallel)?,
                    component::reconstruct_native_finish(g, green, gw, parallel)?,
                    component::reconstruct_native_finish(b, blue, bw, parallel)?,
                ];
                let format = IntegerRgbFormat {
                    sample_format: SampleFormat {
                        bits: rgb.bit_depth,
                        signed: rgb.signed,
                    },
                    multiple_component_transformation: rgb.color.mct,
                    separate_planes: planar,
                };
                crate::image::pack_direct_rgb_native(
                    &jobs,
                    format,
                    &mut pack.samples,
                    output,
                    parallel,
                )
            }
            Self::Window(tile) => match tile.components {
                WindowedTileComponents::Gray(component) => {
                    let ([band], [plane]) = (bands, planes) else {
                        return Err(DecodingError::CodeBlockDecodeFailure.into());
                    };
                    windowed::reconstruct_windowed_gray(component, band, plane, output, budget)
                }
                WindowedTileComponents::Rgb(components) => {
                    let ([red, green, blue], [rw, gw, bw]) = (bands, planes) else {
                        return Err(DecodingError::CodeBlockDecodeFailure.into());
                    };
                    let color = tile
                        .tile
                        .color_geometry()
                        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
                    let format = IntegerRgbFormat {
                        sample_format: SampleFormat {
                            bits: components[0].bit_depth,
                            signed: components[0].signed,
                        },
                        multiple_component_transformation: color.mct,
                        separate_planes: planar,
                    };
                    windowed::reconstruct_windowed_rgb(
                        components,
                        [red, green, blue],
                        [rw, gw, bw],
                        format,
                        output,
                        budget,
                    )
                }
            },
        }
    }
}

pub(super) fn tile_records<'a, T>(
    tile: &J2kReferencedTilePlan,
    records: &'a [T],
) -> Result<&'a [T]> {
    let span = tile.payload_records();
    let end = span
        .end_record()
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    records
        .get(span.first_record..end)
        .ok_or_else(|| DecodingError::CodeBlockDecodeFailure.into())
}

/// The component entropy decoder differs by codec. Destination selection, validation,
/// workspace ownership, per-tile reconstruction and result ordering are common.
pub(super) fn execute<'a>(
    plan: ReferencedPlanView<'a>,
    signed: bool,
    planar: bool,
    output: &mut [u8],
    scratch: &mut J2kDirectCpuScratch,
    validate: impl FnOnce() -> Result<()>,
    tile_payloads: impl Fn(&'a J2kReferencedTilePlan) -> Result<ReferencedDecoder<'a>>,
) -> Result<bool> {
    let Some(native) = NativeOutputPlan::for_plan(plan, signed)? else {
        return Ok(false);
    };
    if native.byte_len != output.len() {
        return Ok(false);
    }
    validate()?;
    let budget = super::allocation::prepare_native_output_scratch(plan, &native, scratch)?;
    let mut write = |idx, tile_output: TileOutput<'_>| {
        tile_payloads(plan.tile(idx)?)?.decode_native_bands(plan, idx, scratch, budget)?;
        tile_output.write(scratch, output, planar, budget)
    };
    match native.shape {
        NativeOutputShape::Gray(gray) => write(0, TileOutput::FullGray(gray))?,
        NativeOutputShape::Rgb(rgb) => write(0, TileOutput::FullRgb(rgb))?,
        NativeOutputShape::Windowed(windows) => {
            for (idx, tile) in windows.tiles().enumerate() {
                write(idx, TileOutput::Window(tile?))?;
            }
        }
    }
    Ok(true)
}
