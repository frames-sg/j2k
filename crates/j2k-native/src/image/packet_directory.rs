// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bounded packet-boundary reuse behind the existing Image decode calls.

use alloc::sync::Arc;
use core::mem::size_of;
use std::sync::Mutex;

use crate::j2c::PacketDirectory;

const MAX_DIRECTORY_BYTES: usize = 16 << 20;

#[derive(Default)]
enum State {
    #[default]
    FirstRegion,
    RepeatedRegion,
    Ready(Arc<PacketDirectory>),
    Disabled,
}

#[derive(Default)]
pub(crate) struct PacketDirectoryCache {
    state: Mutex<State>,
    #[cfg(test)]
    limit: Option<usize>,
}

impl PacketDirectoryCache {
    /// Charge a directory during execution, releasing it on an eligible
    /// capacity retry. Published rows must never be replayed.
    pub(super) fn decode_with_capacity_retry<'a>(
        &self,
        context: &mut crate::DecoderContext<'a>,
        directory: Option<Arc<PacketDirectory>>,
        (retained_image_bytes, retained_session_bytes): (usize, usize),
        mut decode: impl FnMut(
            &mut crate::DecoderContext<'a>,
            usize,
            Option<&Arc<PacketDirectory>>,
        ) -> crate::Result<()>,
    ) -> crate::Result<usize> {
        let mut run = |context: &mut crate::DecoderContext<'a>,
                       directory: Option<&Arc<PacketDirectory>>| {
            context.operation_control().check()?;
            let extra = directory.map_or(0, |value| Self::directory_bytes(value));
            let source_bytes =
                super::allocation::combine_retained_bytes(retained_image_bytes, extra)?;
            let session_bytes =
                super::allocation::combine_retained_bytes(retained_session_bytes, extra)?;
            decode(context, source_bytes, directory)?;
            Ok(session_bytes)
        };
        let result = run(context, directory.as_ref());
        if result.as_ref().is_err_and(crate::j2c::is_capacity_error)
            && context.tile_decode_context.streamed_samples == 0
            && directory
                .as_ref()
                .is_some_and(|value| self.evict_if_unshared(value))
        {
            drop(directory);
            run(context, None)
        } else {
            result
        }
    }

    pub(crate) fn for_region(
        &self,
        build: impl FnOnce(usize) -> Option<PacketDirectory>,
    ) -> Option<Arc<PacketDirectory>> {
        // Only preparation is serialized. Requests borrow immutable offsets
        // after releasing this guard and decode concurrently as before.
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match &*state {
            State::FirstRegion => {
                *state = State::RepeatedRegion;
                None
            }
            State::RepeatedRegion => {
                #[cfg(test)]
                let limit = self.limit.unwrap_or(MAX_DIRECTORY_BYTES);
                #[cfg(not(test))]
                let limit = MAX_DIRECTORY_BYTES;
                let overhead = size_of::<PacketDirectory>() + 2 * size_of::<usize>();
                if let Some(directory) = build(limit.saturating_sub(overhead)) {
                    let directory = Arc::new(directory);
                    *state = State::Ready(Arc::clone(&directory));
                    Some(directory)
                } else {
                    *state = State::Disabled;
                    None
                }
            }
            State::Ready(directory) => Some(Arc::clone(directory)),
            State::Disabled => None,
        }
    }

    pub(crate) fn snapshot(&self) -> Option<Arc<PacketDirectory>> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match &*state {
            State::Ready(directory) => Some(Arc::clone(directory)),
            _ => None,
        }
    }

    pub(crate) fn retained_bytes(&self) -> usize {
        self.snapshot().as_deref().map_or(0, Self::directory_bytes)
    }

    pub(crate) fn directory_bytes(directory: &PacketDirectory) -> usize {
        // The boundary allocation plus Arc's value and reference counters.
        directory.retained_bytes() + size_of::<PacketDirectory>() + 2 * size_of::<usize>()
    }

    pub(crate) fn evict_if_unshared(&self, directory: &Arc<PacketDirectory>) -> bool {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Only this request and the Image own it. Drop both before
        // retrying, so fallback really recovers the original headroom.
        let evict = matches!(&*state, State::Ready(retained)
            if Arc::ptr_eq(retained, directory) && Arc::strong_count(directory) == 2);
        if evict {
            *state = State::Disabled;
        }
        drop(state);
        evict
    }

    #[cfg(test)]
    pub(crate) fn disabled() -> Self {
        Self {
            state: Mutex::new(State::Disabled),
            limit: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_limit(limit: usize) -> Self {
        Self {
            state: Mutex::new(State::FirstRegion),
            limit: Some(limit),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        CpuDecodeParallelism, DecodeSettings, DecoderContext, Image, DEFAULT_MAX_DECODE_BYTES,
    };

    /// An owned native component decode beside the packet cache: one with
    /// room for its working memory and the cache keeps the cache, and one
    /// whose working memory fits only without it evicts the cache and
    /// retries. (Its planes are output, which the decode budget does not
    /// charge, so the cache competes with the working memory only.)
    #[test]
    fn packet_directory_output_allocation_retries_successfully() {
        let bytes =
            include_bytes!("../../fixtures/packet_directory/openjpeg_rgb_origin5x3_rpcl.j2k");
        let decode = |image: &Image<'_>, baseline| {
            let mut ctx = DecoderContext::default();
            ctx.set_cpu_decode_parallelism(CpuDecodeParallelism::Serial);
            image
                .decode_native_components_with_context_and_retained_baseline(&mut ctx, baseline)
                .map(|decoded| {
                    decoded
                        .planes()
                        .iter()
                        .map(|plane| plane.data().to_vec())
                        .collect::<Vec<_>>()
                })
        };
        let mut control = Image::new(bytes, &DecodeSettings::default()).unwrap();
        control.packet_cache = super::PacketDirectoryCache::disabled();
        let (mut fits, mut fails) = (0, DEFAULT_MAX_DECODE_BYTES);
        while fails - fits > 1 {
            let candidate = fits + (fails - fits) / 2;
            match decode(&control, candidate) {
                Ok(_) => fits = candidate,
                Err(error) => {
                    assert!(crate::j2c::is_capacity_error(&error), "{error:?}");
                    fails = candidate;
                }
            }
        }
        let expected = decode(&control, fits).unwrap();
        let image = Image::new(bytes, &DecodeSettings::default()).unwrap();
        let metadata = image.retained_allocation_bytes().unwrap();
        let mut ctx = DecoderContext::default();
        ctx.set_cpu_decode_parallelism(CpuDecodeParallelism::Serial);
        for _ in 0..2 {
            image
                .decode_region_components_with_context((60, 40, 16, 16), &mut ctx)
                .unwrap();
        }
        let cache = image.retained_allocation_bytes().unwrap() - metadata;
        assert!(cache > 0);
        // Room for the working memory beside the cache.
        assert_eq!(
            decode(&image, fits - cache).expect("the cache can stay"),
            expected
        );
        assert_eq!(image.retained_allocation_bytes().unwrap(), metadata + cache);
        assert_eq!(
            decode(&image, fits).expect("eviction must restore a fitting request"),
            expected
        );
        assert_eq!(image.retained_allocation_bytes().unwrap(), metadata);
    }

    #[test]
    fn packet_directory_capacity_retry_succeeds_for_existing_region_apis() {
        let bytes =
            include_bytes!("../../fixtures/packet_directory/openjpeg_rgb_origin5x3_rpcl.j2k");
        let roi = (60, 40, 16, 16);
        for prepared in [false, true] {
            let decode = |image: &Image<'_>, baseline| -> crate::Result<Vec<u32>> {
                let mut ctx = DecoderContext::default();
                ctx.set_cpu_decode_parallelism(CpuDecodeParallelism::Serial);
                if prepared {
                    let mut session = image.prepare_region_decoder_with_context(&mut ctx)?;
                    session.retained_image_bytes = baseline;
                    session.retained_session_bytes =
                        baseline + session.tiles.metadata_owner_bytes();
                    let output = session.decode_region_components(roi)?;
                    Ok(output
                        .planes()
                        .iter()
                        .flat_map(|p| p.samples().iter().map(|v| v.to_bits()))
                        .collect())
                } else {
                    image.run_decode(&mut ctx, Some(roi), None, false, baseline)?;
                    Ok(ctx
                        .tile_decode_context
                        .component_planes
                        .iter()
                        .flat_map(|p| p.samples_f32.without_padding().iter().map(|v| v.to_bits()))
                        .collect())
                }
            };
            let mut control = Image::new(bytes, &DecodeSettings::default()).unwrap();
            control.packet_cache = super::PacketDirectoryCache::disabled();
            // Locate the real capacity boundary without allocating a cap-sized
            // fixture. The baseline represents an already-live external owner.
            let (mut fits, mut fails) = (0, DEFAULT_MAX_DECODE_BYTES);
            while fails - fits > 1 {
                let candidate = fits + (fails - fits) / 2;
                match decode(&control, candidate) {
                    Ok(_) => fits = candidate,
                    Err(error) => {
                        assert!(crate::j2c::is_capacity_error(&error), "{error:?}");
                        fails = candidate;
                    }
                }
            }
            let expected = decode(&control, fits).unwrap();
            let image = Image::new(bytes, &DecodeSettings::default()).unwrap();
            let metadata = image.retained_allocation_bytes().unwrap();
            for _ in 0..2 {
                decode(&image, metadata).unwrap();
            }
            assert!(image.retained_allocation_bytes().unwrap() > metadata);
            assert_eq!(
                decode(&image, fits).expect("eviction must restore a fitting request"),
                expected
            );
            assert_eq!(image.retained_allocation_bytes().unwrap(), metadata);
        }
    }

    #[test]
    fn packet_directory_capacity_retry_releases_only_unshared_owners() {
        let bytes =
            include_bytes!("../../fixtures/packet_directory/openjpeg_rgb_origin5x3_rpcl.j2k");
        let image = Image::new(bytes, &DecodeSettings::default()).unwrap();
        let metadata = image.retained_allocation_bytes().unwrap();
        let roi = (60, 40, 16, 16);
        let mut ctx = DecoderContext::default();
        for _ in 0..2 {
            image
                .decode_region_components_with_context(roi, &mut ctx)
                .unwrap();
        }
        let reader = image.packet_cache.snapshot().unwrap();
        let retained = image.retained_allocation_bytes().unwrap();
        let directory_bytes = retained - metadata;
        let tight_baseline = DEFAULT_MAX_DECODE_BYTES - directory_bytes + 1;
        let error = image
            .run_decode(&mut ctx, Some(roi), None, false, tight_baseline)
            .unwrap_err();
        assert!(crate::j2c::is_capacity_error(&error));
        assert_eq!(
            image.retained_allocation_bytes().unwrap(),
            retained,
            "a concurrent reader still owns the directory, so its charge remains live"
        );
        drop(reader);
        let error = image
            .run_decode(&mut ctx, Some(roi), None, false, tight_baseline)
            .unwrap_err();
        assert!(crate::j2c::is_capacity_error(&error));
        assert_eq!(
            image.retained_allocation_bytes().unwrap(),
            metadata,
            "the optional directory is released before fallback retries"
        );
        image
            .decode_region_components_with_context(roi, &mut ctx)
            .unwrap();
    }

    #[test]
    fn a_previous_stream_does_not_block_a_new_directory_preflight_retry() {
        struct CountRows(usize);
        impl crate::ComponentRowSink for CountRows {
            fn write_rows(&mut self, _: u32, _: u32, _: &[crate::ComponentPlane<'_>]) {
                self.0 += 1;
            }
        }
        let pixels = (0..=250_u8).cycle().take(128 * 128).collect::<Vec<_>>();
        let bytes = crate::encode(
            &pixels,
            128,
            128,
            1,
            8,
            false,
            &crate::EncodeOptions {
                num_decomposition_levels: 3,
                code_block_height_exp: 2,
                progression_order: crate::EncodeProgressionOrder::Rpcl,
                ..crate::EncodeOptions::default()
            },
        )
        .unwrap();
        let image = Image::new(&bytes, &DecodeSettings::default()).unwrap();
        let roi = (0, 0, 128, 128);
        let mut context = DecoderContext::default();
        context.set_cpu_decode_parallelism(CpuDecodeParallelism::Serial);
        let mut sink = CountRows(0);
        for _ in 0..2 {
            image
                .decode_region_rows_for_integer_output_with_context(roi, &mut context, &mut sink)
                .unwrap();
        }
        assert!(sink.0 > 2);
        assert!(context.tile_decode_context.streamed_samples > 0);
        let directory_bytes = image.packet_cache.retained_bytes();
        assert!(directory_bytes > 0);
        let baseline = DEFAULT_MAX_DECODE_BYTES - directory_bytes + 1;
        let error = image
            .run_decode(&mut context, Some(roi), None, false, baseline)
            .unwrap_err();
        assert!(crate::j2c::is_capacity_error(&error));
        assert_eq!(
            image.packet_cache.retained_bytes(),
            0,
            "the new request published no rows and must release its optional directory"
        );
        image
            .decode_region_rows_for_integer_output_with_context(roi, &mut context, &mut sink)
            .unwrap();
    }

    #[test]
    fn packet_directory_prepared_session_releases_cache_before_capacity_retry() {
        let bytes =
            include_bytes!("../../fixtures/packet_directory/openjpeg_rgb_origin5x3_rpcl.j2k");
        let image = Image::new(bytes, &DecodeSettings::default()).unwrap();
        let metadata = image.retained_allocation_bytes().unwrap();
        let roi = (60, 40, 16, 16);
        let mut ctx = DecoderContext::default();
        for _ in 0..2 {
            image
                .decode_region_components_with_context(roi, &mut ctx)
                .unwrap();
        }
        let directory_bytes = image.retained_allocation_bytes().unwrap() - metadata;
        let mut prepared = image.prepare_region_decoder_with_context(&mut ctx).unwrap();
        prepared.retained_image_bytes = DEFAULT_MAX_DECODE_BYTES - directory_bytes + 1;
        prepared.retained_session_bytes =
            prepared.retained_image_bytes + prepared.tiles.metadata_owner_bytes();
        let error = prepared.decode_region_components(roi).err().unwrap();
        assert!(crate::j2c::is_capacity_error(&error));
        assert_eq!(image.retained_allocation_bytes().unwrap(), metadata);
    }
}
