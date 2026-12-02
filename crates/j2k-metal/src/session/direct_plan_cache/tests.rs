// SPDX-License-Identifier: MIT OR Apache-2.0

use j2k_core::CodecError;

use super::{cache, prepared_plan_cache_error};
use crate::Error;

#[test]
fn prepared_plan_cache_allocation_keeps_its_source_and_classification() {
    let source = Vec::<u8>::new()
        .try_reserve(usize::MAX)
        .expect_err("capacity overflow must fail before allocation");
    let source_message = source.to_string();
    let error = prepared_plan_cache_error(
        "Metal prepared-plan cache update failed",
        cache::PreparedPlanCacheError::Allocation(source),
    );

    assert!(matches!(
        &error,
        Error::PreparedPlanCacheAllocation {
            context: "Metal prepared-plan cache update failed",
            ..
        }
    ));
    let chained = std::error::Error::source(&error).expect("cache allocation source");
    assert_eq!(chained.to_string(), source_message);
    assert!(!error.is_unsupported());
    assert!(!error.is_buffer_error());
}

#[test]
fn prepared_plan_cache_invariant_keeps_static_reason_without_source() {
    let error = prepared_plan_cache_error(
        "Metal region-scaled prepared-plan cache update failed",
        cache::PreparedPlanCacheError::Invariant("test cache invariant"),
    );

    assert_eq!(
        error.to_string(),
        "Metal kernel error: Metal region-scaled prepared-plan cache update failed: cache invariant failed: test cache invariant"
    );
    assert!(matches!(
        &error,
        Error::PreparedPlanCacheInvariant {
            context: "Metal region-scaled prepared-plan cache update failed",
            reason: "test cache invariant",
        }
    ));
    assert!(std::error::Error::source(&error).is_none());
    assert!(!error.is_unsupported());
    assert!(!error.is_buffer_error());
}

#[cfg(target_os = "macos")]
#[test]
fn grayscale_cache_weight_counts_the_codestream_its_payload_ranges_point_into() {
    use super::DirectGrayPlanCacheEntry;
    use cache::PreparedPlanCacheValue as _;
    use std::sync::Arc;

    let pixels = j2k_test_support::gradient_u8(64, 48, 1);
    let options = j2k_native::EncodeOptions {
        reversible: true,
        num_decomposition_levels: 2,
        ..j2k_native::EncodeOptions::default()
    };
    let bytes: Arc<[u8]> = j2k_native::encode_htj2k(&pixels, 64, 48, 1, 8, false, &options)
        .expect("encode HT grayscale fixture")
        .into();
    let image = j2k_native::Image::new(&bytes, &j2k_native::DecodeSettings::default())
        .expect("parse HT grayscale fixture");
    let mut context = j2k_native::DecoderContext::default();
    let referenced = image
        .build_referenced_htj2k_plan_region_with_context(&mut context, (0, 0, 64, 48))
        .expect("referenced plan");
    let prepared = Arc::new(
        crate::engine::prepare_referenced_htj2k_grayscale_plan(&referenced, &bytes)
            .expect("prepared referenced plan"),
    );
    assert_eq!(prepared.referenced_input_bytes(), Ok(bytes.len()));

    let plan_weight = prepared.retained_cache_weight().expect("plan weight");
    let entry_weight = DirectGrayPlanCacheEntry { prepared }
        .retained_cache_weight()
        .expect("cache entry weight");
    assert_eq!(
        entry_weight.host_bytes,
        plan_weight.host_bytes + bytes.len()
    );
    assert_eq!(entry_weight.device_bytes, plan_weight.device_bytes);
}

#[cfg(target_os = "macos")]
#[test]
fn cached_referenced_plan_key_shares_the_plan_codestream_copy() {
    use super::{direct_gray_plan_cache_key, DirectGrayPlanCacheEntry};
    use cache::PreparedPlanCacheValue as _;
    use std::sync::Arc;

    let pixels = j2k_test_support::gradient_u8(64, 48, 1);
    let options = j2k_native::EncodeOptions {
        reversible: true,
        num_decomposition_levels: 2,
        ..j2k_native::EncodeOptions::default()
    };
    let caller_bytes = j2k_native::encode_htj2k(&pixels, 64, 48, 1, 8, false, &options)
        .expect("encode HT grayscale fixture");
    // The plan points into its own copy, as `J2kDecoder` builds it.
    let plan_copy: Arc<[u8]> = Arc::from(caller_bytes.as_slice());
    let image = j2k_native::Image::new(&plan_copy, &j2k_native::DecodeSettings::default())
        .expect("parse HT grayscale fixture");
    let mut context = j2k_native::DecoderContext::default();
    let referenced = image
        .build_referenced_htj2k_plan_region_with_context(&mut context, (0, 0, 64, 48))
        .expect("referenced plan");
    let prepared = Arc::new(
        crate::engine::prepare_referenced_htj2k_grayscale_plan(&referenced, &plan_copy)
            .expect("prepared referenced plan"),
    );
    let entry = DirectGrayPlanCacheEntry {
        prepared: prepared.clone(),
    };
    let entry_weight = entry.retained_cache_weight().expect("cache entry weight");
    let copies_before = Arc::strong_count(&plan_copy);

    let mut cache = cache::PreparedPlanCache::new(4);
    let key = direct_gray_plan_cache_key(&caller_bytes, j2k_core::PixelFormat::Gray8);
    cache.insert(key, entry).expect("cache the plan");

    assert_eq!(
        Arc::strong_count(&plan_copy),
        copies_before + 1,
        "the key holds the plan's codestream copy instead of a third copy"
    );
    let hit = cache.get(key).expect("cached plan");
    assert!(Arc::ptr_eq(&hit.prepared, &prepared));
    assert!(entry_weight.host_bytes >= caller_bytes.len());
}

#[cfg(target_os = "macos")]
#[test]
fn large_cached_plan_is_found_by_its_bytes_and_not_by_a_variant_outside_the_digest_sample() {
    use super::{direct_gray_plan_cache_key, DirectGrayPlanCacheEntry};
    use std::sync::Arc;

    fn key(bytes: &[u8]) -> cache::PreparedPlanCacheKey<'_> {
        direct_gray_plan_cache_key(bytes, j2k_core::PixelFormat::Gray8)
    }

    let (width, height) = (192_u32, 160_u32);
    let pixels = (0..192_usize * 160)
        .map(|index| u8::try_from(index * 7919 % 251).expect("byte"))
        .collect::<Vec<_>>();
    let options = j2k_native::EncodeOptions {
        reversible: true,
        num_decomposition_levels: 2,
        ..j2k_native::EncodeOptions::default()
    };
    let caller_bytes = j2k_native::encode_htj2k(&pixels, width, height, 1, 8, false, &options)
        .expect("encode HT grayscale fixture");
    assert!(
        caller_bytes.len() > 2 * cache::DIGEST_SAMPLED_BYTES,
        "the codestream is digested from a sample: {} bytes",
        caller_bytes.len()
    );
    let plan_copy: Arc<[u8]> = Arc::from(caller_bytes.as_slice());
    let image = j2k_native::Image::new(&plan_copy, &j2k_native::DecodeSettings::default())
        .expect("parse HT grayscale fixture");
    let mut context = j2k_native::DecoderContext::default();
    let referenced = image
        .build_referenced_htj2k_plan_region_with_context(&mut context, (0, 0, width, height))
        .expect("referenced plan");
    let prepared = Arc::new(
        crate::engine::prepare_referenced_htj2k_grayscale_plan(&referenced, &plan_copy)
            .expect("prepared referenced plan"),
    );
    let copies_before = Arc::strong_count(&plan_copy);
    let mut cache = cache::PreparedPlanCache::new(4);
    cache
        .insert(
            key(&caller_bytes),
            DirectGrayPlanCacheEntry {
                prepared: prepared.clone(),
            },
        )
        .expect("cache the plan");
    assert_eq!(
        Arc::strong_count(&plan_copy),
        copies_before + 1,
        "the key holds the plan's codestream copy"
    );

    // Another allocation of the same bytes finds the plan.
    let same = caller_bytes.clone();
    let hit = cache.get(key(&same)).expect("cached plan");
    assert!(Arc::ptr_eq(&hit.prepared, &prepared));

    // Past the digested 4 KiB prefix and the first 64-byte window of the
    // rest, so the digest is the same and only the full comparison tells
    // the inputs apart.
    let mut variant = caller_bytes.clone();
    variant[4096 + 64 + 1] ^= 0xff;
    assert_eq!(
        cache.digest_for_test(key(&variant)),
        cache.digest_for_test(key(&caller_bytes))
    );
    assert!(cache.get(key(&variant)).is_none());
}
