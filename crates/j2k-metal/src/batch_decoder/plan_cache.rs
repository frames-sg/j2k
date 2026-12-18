// SPDX-License-Identifier: MIT OR Apache-2.0

//! Persistent prepared-plan caches for exact Metal batch output.

#[cfg(target_os = "macos")]
use super::budget::{budgeted_image, group_budget, tiled_group_budget, BudgetedGroup, GroupBudget};
use super::resident::{GroupImage, GroupPlans, ResidentGroupView};
use super::{Arc, Error, MetalBackendSession, MetalBatchDecoder, PixelFormat};

fn prepare_referenced_gray_plan(
    session: &MetalBackendSession,
    image: GroupImage<'_>,
) -> Result<Option<crate::engine::PreparedDirectGrayscalePlan>, Error> {
    let mut plan = if let Some(prepared) = image.htj2k_plan() {
        if !prepared.is_grayscale() {
            return Ok(None);
        }
        let referenced = prepared.geometry();
        crate::engine::with_runtime_for_session(session, |_| {
            crate::engine::prepare_referenced_htj2k_grayscale_plan(referenced, image.bytes())
        })?
    } else {
        let Some(prepared) = image.classic_plan() else {
            return Ok(None);
        };
        if !prepared.is_grayscale() {
            return Ok(None);
        }
        let referenced = prepared.geometry();
        crate::engine::with_runtime_for_session(session, |_| {
            crate::engine::prepare_referenced_classic_grayscale_plan(referenced, image.bytes())
        })?
    };
    if image.stores_a_region() {
        crate::engine::prune_prepared_direct_grayscale_plan_to_stores(&mut plan)?;
    }
    crate::engine::merge_tile_tier1_steps(&mut plan)?;
    Ok(Some(plan))
}

#[cfg(target_os = "macos")]
fn prepare_referenced_color_plan(
    session: &MetalBackendSession,
    image: GroupImage<'_>,
    fmt: PixelFormat,
) -> Result<Option<crate::engine::PreparedDirectColorPlan>, Error> {
    let rgba = matches!(
        fmt,
        PixelFormat::Rgba8 | PixelFormat::Rgba16 | PixelFormat::RgbaI16
    );
    let mut plan = if let Some(prepared) = image.htj2k_plan() {
        if (rgba && !prepared.is_rgba()) || (!rgba && !prepared.is_color()) {
            return Ok(None);
        }
        let referenced = prepared.geometry();
        crate::engine::with_runtime_for_session(session, |_| {
            if rgba {
                crate::engine::prepare_referenced_htj2k_rgba_plan(referenced, image.bytes())
            } else {
                crate::engine::prepare_referenced_htj2k_color_plan(referenced, image.bytes())
            }
        })?
    } else if let Some(prepared) = image.classic_plan() {
        if (rgba && !prepared.is_rgba()) || (!rgba && !prepared.is_color()) {
            return Ok(None);
        }
        let referenced = prepared.geometry();
        crate::engine::with_runtime_for_session(session, |_| {
            if rgba {
                crate::engine::prepare_referenced_classic_rgba_plan(referenced, image.bytes())
            } else {
                crate::engine::prepare_referenced_classic_color_plan(referenced, image.bytes())
            }
        })?
    } else if !rgba && image.is_full_resolution_image() && image.has_component_subsampling() {
        // Offset plans require unit-sampled components. Full subsampled RGB
        // decodes each component on its own grid and replicates it in the
        // group's command buffer; other geometry keeps the capability error.
        let settings = j2k_native::DecodeSettings {
            strict: image.decode_settings().is_strict(),
            ..j2k_native::DecodeSettings::strict()
        };
        return crate::engine::with_runtime_for_session(session, |_| {
            crate::engine::prepare_component_grid_color_plan(image.bytes(), &settings)
        });
    } else {
        return Ok(None);
    };
    if image.stores_a_region() {
        crate::engine::prune_prepared_direct_color_plan_to_stores(&mut plan)?;
    }
    crate::engine::merge_color_tile_tier1_steps(&mut plan)?;
    Ok(Some(plan))
}

#[cfg(target_os = "macos")]
pub(super) type PreparedGrayPlanCache =
    crate::session::PreparedPlanCache<Arc<crate::engine::PreparedDirectGrayscalePlan>>;

#[cfg(target_os = "macos")]
pub(super) type PreparedColorPlanCache =
    crate::session::PreparedPlanCache<Arc<crate::engine::PreparedDirectColorPlan>>;

#[cfg(target_os = "macos")]
pub(super) const PREPARED_BATCH_PLAN_CACHE_CAP: usize = 128;
impl MetalBatchDecoder {
    #[cfg(target_os = "macos")]
    pub(super) fn prepared_gray_group_plans(
        &mut self,
        group: ResidentGroupView<'_>,
        fmt: PixelFormat,
        asynchronous: bool,
    ) -> Result<Vec<Arc<crate::engine::PreparedDirectGrayscalePlan>>, Error> {
        let mut plans = Vec::new();
        plans.try_reserve_exact(group.len()).map_err(|source| {
            Error::PreparedPlanCacheAllocation {
                context: "J2K Metal prepared grayscale group destination",
                source,
            }
        })?;
        for image in group.images() {
            plans.push(self.gray_group_image_plan(image, fmt, asynchronous)?);
        }
        Ok(plans)
    }

    /// The plan of one image of a grayscale group.
    #[cfg(target_os = "macos")]
    fn gray_group_image_plan(
        &mut self,
        image: GroupImage<'_>,
        fmt: PixelFormat,
        asynchronous: bool,
    ) -> Result<Arc<crate::engine::PreparedDirectGrayscalePlan>, Error> {
        if let Some(plan) = self.prepared_gray_plan_for_image(image, fmt)? {
            return Ok(plan);
        }
        if !image.is_full_resolution_image() {
            // `j2k` withholds the offset plan of a stream whose header doesn't
            // prove the `f32` reversible transforms exact; say so.
            if !crate::routing::input_transforms_proven_exact(image.bytes()) {
                return Err(crate::routing::reversible_transforms_rejection());
            }
            let reason = if asynchronous {
                "J2K Metal asynchronous external ROI/reduction requires a prepared HTJ2K offset plan"
            } else {
                "J2K Metal external ROI/reduction requires a prepared HTJ2K offset plan"
            };
            return Err(Error::capability_rejected(
                j2k_core::CapabilityRejection::missing_prepared_plan(reason),
            ));
        }
        crate::decoder::prepare_full_grayscale_direct_plan_with_session(
            image.bytes(),
            fmt,
            self.backend_session(),
        )
    }

    /// [`Self::prepared_gray_group_plans`], or runs of them for a group
    /// with a tiled image that doesn't fit one command buffer. A tiled image
    /// larger than the budget builds no whole-image plan.
    #[cfg(target_os = "macos")]
    pub(super) fn budgeted_gray_group_plans(
        &mut self,
        group: ResidentGroupView<'_>,
        fmt: PixelFormat,
        asynchronous: bool,
    ) -> Result<GroupPlans, Error> {
        let Some(budget) = tiled_group_budget(self.backend_session(), group) else {
            return Ok(GroupPlans::Gray(self.prepared_gray_group_plans(
                group,
                fmt,
                asynchronous,
            )?));
        };
        let mut images =
            crate::batch_allocation::try_vec(group.len(), "J2K Metal budgeted gray images")?;
        for image in group.images() {
            images.push(budgeted_image(group.info, image, fmt, budget, || {
                self.gray_group_image_plan(image, fmt, asynchronous)
            })?);
        }
        Ok(match group_budget(images, budget)? {
            GroupBudget::Fits(plans) => GroupPlans::Gray(plans),
            GroupBudget::Runs(runs) => GroupPlans::Budgeted(BudgetedGroup::Gray(runs)),
        })
    }

    /// [`Self::budgeted_gray_group_plans`] for colour groups.
    #[cfg(target_os = "macos")]
    pub(super) fn budgeted_color_group_plans(
        &mut self,
        group: ResidentGroupView<'_>,
        fmt: PixelFormat,
    ) -> Result<GroupPlans, Error> {
        let Some(budget) = tiled_group_budget(self.backend_session(), group) else {
            return Ok(GroupPlans::Color(
                self.prepared_color_group_plans(group, fmt)?,
            ));
        };
        let mut images =
            crate::batch_allocation::try_vec(group.len(), "J2K Metal budgeted colour images")?;
        for image in group.images() {
            images.push(budgeted_image(group.info, image, fmt, budget, || {
                self.color_group_image_plan(image, fmt)
            })?);
        }
        Ok(match group_budget(images, budget)? {
            GroupBudget::Fits(plans) => GroupPlans::Color(plans),
            GroupBudget::Runs(runs) => GroupPlans::Budgeted(BudgetedGroup::Color(runs)),
        })
    }

    #[cfg(target_os = "macos")]
    pub(super) fn prepared_color_group_plans(
        &mut self,
        group: ResidentGroupView<'_>,
        fmt: PixelFormat,
    ) -> Result<Vec<Arc<crate::engine::PreparedDirectColorPlan>>, Error> {
        let mut plans = Vec::new();
        plans.try_reserve_exact(group.len()).map_err(|source| {
            Error::PreparedPlanCacheAllocation {
                context: "J2K Metal prepared exact color group destination",
                source,
            }
        })?;
        for image in group.images() {
            plans.push(self.color_group_image_plan(image, fmt)?);
        }
        Ok(plans)
    }

    /// The plan of one image of a colour group.
    #[cfg(target_os = "macos")]
    fn color_group_image_plan(
        &mut self,
        image: GroupImage<'_>,
        fmt: PixelFormat,
    ) -> Result<Arc<crate::engine::PreparedDirectColorPlan>, Error> {
        self.prepared_color_plan_for_image(image, fmt)?
            .ok_or_else(|| {
                // `j2k` withholds the offset plan of a stream whose header
                // doesn't prove the `f32` reversible transforms exact.
                if !crate::routing::input_transforms_proven_exact(image.bytes()) {
                    return crate::routing::reversible_transforms_rejection();
                }
                let reason = if matches!(
                    fmt,
                    PixelFormat::Rgba8 | PixelFormat::Rgba16 | PixelFormat::RgbaI16
                ) {
                    "J2K Metal exact RGBA final-store requires a prepared classic or HTJ2K four-component offset plan"
                } else {
                    "J2K Metal exact RGB final-store requires a prepared classic or HTJ2K three-component offset plan"
                };
                Error::capability_rejected(j2k_core::CapabilityRejection::missing_prepared_plan(
                    reason,
                ))
            })
    }

    #[cfg(target_os = "macos")]
    fn prepared_gray_plan_for_image(
        &mut self,
        image: GroupImage<'_>,
        fmt: PixelFormat,
    ) -> Result<Option<Arc<crate::engine::PreparedDirectGrayscalePlan>>, Error> {
        let key = image.plan_cache_key(fmt, false);
        if let Some(plan) = self.prepared_gray_plans.get(key) {
            return Ok(Some(plan.clone()));
        }
        let Some(plan) = prepare_referenced_gray_plan(self.backend_session(), image)? else {
            return Ok(None);
        };
        let plan = Arc::new(plan);
        self.prepared_gray_plans
            .insert(key, plan.clone())
            .map_err(|error| {
                crate::session::direct_plan_cache::prepared_plan_cache_error(
                    "J2K Metal prepared codec grayscale plan cache",
                    error,
                )
            })?;
        Ok(Some(plan))
    }

    #[cfg(target_os = "macos")]
    fn prepared_color_plan_for_image(
        &mut self,
        image: GroupImage<'_>,
        fmt: PixelFormat,
    ) -> Result<Option<Arc<crate::engine::PreparedDirectColorPlan>>, Error> {
        let key = image.plan_cache_key(fmt, true);
        if let Some(plan) = self.prepared_color_plans.get(key) {
            return Ok(Some(plan.clone()));
        }
        let Some(plan) = prepare_referenced_color_plan(self.backend_session(), image, fmt)? else {
            return Ok(None);
        };
        let plan = Arc::new(plan);
        self.prepared_color_plans
            .insert(key, plan.clone())
            .map_err(|error| {
                crate::session::direct_plan_cache::prepared_plan_cache_error(
                    "J2K Metal prepared codec color plan cache",
                    error,
                )
            })?;
        Ok(Some(plan))
    }
}
