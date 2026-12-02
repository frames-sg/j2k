// SPDX-License-Identifier: MIT OR Apache-2.0

//! Collision-safe, byte-bounded prepared-plan cache.

use std::{collections::hash_map::RandomState, hash::BuildHasher, mem::size_of, sync::Arc};

mod key;
use key::OwnedPreparedPlanCacheKey;
pub(crate) use key::PreparedPlanCacheKey;
#[cfg(all(test, target_os = "macos"))]
pub(crate) use key::DIGEST_SAMPLED_BYTES;

pub(crate) const PREPARED_PLAN_CACHE_MAX_HOST_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const PREPARED_PLAN_CACHE_MAX_DEVICE_BYTES: usize = 256 * 1024 * 1024;
/// Most entries whose keys share one digest and input length. A lookup
/// compares the whole input of every such entry, and inputs that differ only
/// outside the digest's sample always share a digest, so this bounds a
/// lookup's work for crafted inputs.
const PREPARED_PLAN_CACHE_MAX_ENTRIES_PER_DIGEST: usize = 4;

#[derive(Debug)]
pub(crate) enum PreparedPlanCacheError {
    Allocation(std::collections::TryReserveError),
    Invariant(&'static str),
}

impl core::fmt::Display for PreparedPlanCacheError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Allocation(error) => write!(formatter, "allocation failed: {error}"),
            Self::Invariant(message) => write!(formatter, "cache invariant failed: {message}"),
        }
    }
}

impl std::error::Error for PreparedPlanCacheError {}

impl From<std::collections::TryReserveError> for PreparedPlanCacheError {
    fn from(error: std::collections::TryReserveError) -> Self {
        Self::Allocation(error)
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct PreparedPlanCacheWeight {
    pub(crate) host_bytes: usize,
    pub(crate) device_bytes: usize,
}

impl PreparedPlanCacheWeight {
    pub(crate) const fn new(host_bytes: usize, device_bytes: usize) -> Self {
        Self {
            host_bytes,
            device_bytes,
        }
    }
}

pub(crate) trait PreparedPlanCacheValue {
    fn retained_cache_weight(&self) -> Result<PreparedPlanCacheWeight, PreparedPlanCacheError>;

    /// An allocation of `len` bytes that this value owns and counts in
    /// [`Self::retained_cache_weight`], such as the codestream copy a plan's
    /// payload ranges point into. A contents key whose bytes equal it shares
    /// it instead of keeping its own copy.
    fn owned_contents_candidate(&self, len: usize) -> Option<Arc<[u8]>> {
        let _ = len;
        None
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PreparedPlanCacheInsert {
    Cached,
    SkippedDisabled,
    SkippedOversized,
    /// The cache already holds the most entries a lookup compares for this
    /// key's digest and input length.
    SkippedCollision,
}

struct PreparedPlanCacheEntry<V> {
    digest: u64,
    key: OwnedPreparedPlanCacheKey,
    value: V,
    value_weight: PreparedPlanCacheWeight,
    last_used: u64,
}

/// The key of an insertion that replaces an existing entry's value.
struct ReplacementKey<'a> {
    borrowed: PreparedPlanCacheKey<'a>,
    /// The owned key sharing the new value's copy of the key's bytes.
    shared: Option<OwnedPreparedPlanCacheKey>,
}

/// The owned key for `key` that shares `value`'s own copy of the key's
/// bytes instead of copying them, when `value` holds one.
fn key_sharing_value_contents<V: PreparedPlanCacheValue>(
    key: PreparedPlanCacheKey<'_>,
    value: &V,
) -> Option<OwnedPreparedPlanCacheKey> {
    let contents = key.compared_contents()?;
    let candidate = value.owned_contents_candidate(contents.len())?;
    OwnedPreparedPlanCacheKey::sharing_value_contents(key, candidate)
}

/// Flat LRU prepared-plan cache with randomized digests and full-key validation.
///
/// Digests are only lookup accelerators, computed from a bounded sample of a
/// contents key's bytes. Every hit compares the owned input and all semantic
/// key fields, and at most [`PREPARED_PLAN_CACHE_MAX_ENTRIES_PER_DIGEST`]
/// entries share a digest and input length. Host accounting includes copied-key capacities or retained
/// input `Arc` allocations, entry-vector capacity, and each value's nested
/// owners; a contents key that shares its value's own copy of the bytes adds
/// nothing beyond the value. Device accounting uses each retained Metal
/// buffer's reported length.
pub(crate) struct PreparedPlanCache<V, S = RandomState> {
    entries: Vec<PreparedPlanCacheEntry<V>>,
    digest_builder: S,
    entry_limit: usize,
    host_limit: usize,
    device_limit: usize,
    entry_host_bytes: usize,
    device_bytes: usize,
    access_clock: u64,
}

impl<V: PreparedPlanCacheValue> PreparedPlanCache<V> {
    pub(crate) fn new(entry_limit: usize) -> Self {
        Self::with_limits_and_digest_builder(
            entry_limit,
            PREPARED_PLAN_CACHE_MAX_HOST_BYTES,
            PREPARED_PLAN_CACHE_MAX_DEVICE_BYTES,
            RandomState::new(),
        )
    }
}

impl<V, S> PreparedPlanCache<V, S>
where
    V: PreparedPlanCacheValue,
    S: BuildHasher,
{
    #[cfg(test)]
    fn with_digest_builder(entry_limit: usize, digest_builder: S) -> Self {
        Self::with_limits_and_digest_builder(
            entry_limit,
            PREPARED_PLAN_CACHE_MAX_HOST_BYTES,
            PREPARED_PLAN_CACHE_MAX_DEVICE_BYTES,
            digest_builder,
        )
    }

    fn with_limits_and_digest_builder(
        entry_limit: usize,
        host_limit: usize,
        device_limit: usize,
        digest_builder: S,
    ) -> Self {
        Self {
            entries: Vec::new(),
            digest_builder,
            entry_limit,
            host_limit,
            device_limit,
            entry_host_bytes: 0,
            device_bytes: 0,
            access_clock: 0,
        }
    }

    pub(crate) fn get(&mut self, key: PreparedPlanCacheKey<'_>) -> Option<&V> {
        let digest = self.digest_builder.hash_one(key);
        let index = self.find_index(digest, key)?;
        let stamp = self.next_access_stamp();
        self.entries[index].last_used = stamp;
        Some(&self.entries[index].value)
    }

    pub(crate) fn insert(
        &mut self,
        key: PreparedPlanCacheKey<'_>,
        value: V,
    ) -> Result<PreparedPlanCacheInsert, PreparedPlanCacheError> {
        if self.entry_limit == 0 {
            return Ok(PreparedPlanCacheInsert::SkippedDisabled);
        }

        let value_weight = value.retained_cache_weight()?;
        if value_weight.device_bytes > self.device_limit {
            return Ok(PreparedPlanCacheInsert::SkippedOversized);
        }

        let digest = self.digest_builder.hash_one(key);
        let shared_key = key_sharing_value_contents(key, &value);
        if let Some(index) = self.find_index(digest, key) {
            return self.replace(
                index,
                ReplacementKey {
                    borrowed: key,
                    shared: shared_key,
                },
                value,
                value_weight,
            );
        }

        if self.colliding_entries(digest, key) >= PREPARED_PLAN_CACHE_MAX_ENTRIES_PER_DIGEST {
            return Ok(PreparedPlanCacheInsert::SkippedCollision);
        }

        let requested_key_bytes = shared_key.as_ref().map_or_else(
            || key.input_len(),
            OwnedPreparedPlanCacheKey::input_capacity,
        );
        let requested_metadata = self.requested_metadata_bytes()?;
        if requested_metadata
            .checked_add(requested_key_bytes)
            .and_then(|bytes| bytes.checked_add(value_weight.host_bytes))
            .is_none_or(|bytes| bytes > self.host_limit)
        {
            return Ok(PreparedPlanCacheInsert::SkippedOversized);
        }

        let owned_key = match shared_key {
            Some(shared) => shared,
            None => OwnedPreparedPlanCacheKey::try_from_borrowed(key)?,
        };
        if !self.ensure_metadata_capacity()? {
            return Ok(PreparedPlanCacheInsert::SkippedOversized);
        }
        if self
            .metadata_host_bytes()?
            .checked_add(owned_key.input_capacity())
            .and_then(|bytes| bytes.checked_add(value_weight.host_bytes))
            .is_none_or(|bytes| bytes > self.host_limit)
        {
            return Ok(PreparedPlanCacheInsert::SkippedOversized);
        }

        let new_entry_host = owned_key
            .input_capacity()
            .checked_add(value_weight.host_bytes)
            .ok_or(PreparedPlanCacheError::Invariant(
                "prepared-plan entry host byte count overflow",
            ))?;
        self.evict_until_fits(new_entry_host, value_weight.device_bytes, None)?;

        let stamp = self.next_access_stamp();
        self.entries.push(PreparedPlanCacheEntry {
            digest,
            key: owned_key,
            value,
            value_weight,
            last_used: stamp,
        });
        self.entry_host_bytes = self.entry_host_bytes.checked_add(new_entry_host).ok_or(
            PreparedPlanCacheError::Invariant("prepared-plan retained host byte count overflow"),
        )?;
        self.device_bytes = self
            .device_bytes
            .checked_add(value_weight.device_bytes)
            .ok_or(PreparedPlanCacheError::Invariant(
                "prepared-plan retained device byte count overflow",
            ))?;
        Ok(PreparedPlanCacheInsert::Cached)
    }

    fn replace(
        &mut self,
        mut index: usize,
        key: ReplacementKey<'_>,
        value: V,
        value_weight: PreparedPlanCacheWeight,
    ) -> Result<PreparedPlanCacheInsert, PreparedPlanCacheError> {
        let old_key_bytes = self.entries[index].key.input_capacity();
        // A key that shares the replaced value's copy of its bytes needs a
        // new owner: the new value's copy when it has one, else its own.
        let needs_own_copy =
            key.shared.is_none() && self.entries[index].key.shares_value_contents();
        let requested_key_bytes = match &key.shared {
            Some(shared) => shared.input_capacity(),
            None if needs_own_copy => key.borrowed.input_len(),
            None => old_key_bytes,
        };
        if !self.replacement_fits_alone(requested_key_bytes, value_weight)? {
            return Ok(PreparedPlanCacheInsert::SkippedOversized);
        }
        let new_key = match key.shared {
            Some(shared) => Some(shared),
            None if needs_own_copy => {
                Some(OwnedPreparedPlanCacheKey::try_from_borrowed(key.borrowed)?)
            }
            None => None,
        };
        let key_bytes = new_key
            .as_ref()
            .map_or(old_key_bytes, OwnedPreparedPlanCacheKey::input_capacity);
        if !self.replacement_fits_alone(key_bytes, value_weight)? {
            return Ok(PreparedPlanCacheInsert::SkippedOversized);
        }

        loop {
            let old_weight = self.entries[index].value_weight;
            let projected_host = self
                .retained_host_bytes()?
                .checked_sub(old_weight.host_bytes)
                .and_then(|bytes| bytes.checked_sub(old_key_bytes))
                .and_then(|bytes| bytes.checked_add(value_weight.host_bytes))
                .and_then(|bytes| bytes.checked_add(key_bytes));
            let projected_device = self
                .device_bytes
                .checked_sub(old_weight.device_bytes)
                .and_then(|bytes| bytes.checked_add(value_weight.device_bytes));
            if projected_host.is_some_and(|bytes| bytes <= self.host_limit)
                && projected_device.is_some_and(|bytes| bytes <= self.device_limit)
            {
                break;
            }
            let evicted =
                self.oldest_index(Some(index))
                    .ok_or(PreparedPlanCacheError::Invariant(
                        "replacement that fits alone has no evictable cache entry",
                    ))?;
            self.evict_index(evicted)?;
            if evicted < index {
                index -= 1;
            }
        }

        let old_weight = self.entries[index].value_weight;
        self.entry_host_bytes = self
            .entry_host_bytes
            .checked_sub(old_weight.host_bytes)
            .and_then(|bytes| bytes.checked_sub(old_key_bytes))
            .and_then(|bytes| bytes.checked_add(value_weight.host_bytes))
            .and_then(|bytes| bytes.checked_add(key_bytes))
            .ok_or(PreparedPlanCacheError::Invariant(
                "prepared-plan replacement host accounting overflow",
            ))?;
        self.device_bytes = self
            .device_bytes
            .checked_sub(old_weight.device_bytes)
            .and_then(|bytes| bytes.checked_add(value_weight.device_bytes))
            .ok_or(PreparedPlanCacheError::Invariant(
                "prepared-plan replacement device accounting overflow",
            ))?;
        if let Some(new_key) = new_key {
            self.entries[index].key = new_key;
        }
        self.entries[index].value = value;
        self.entries[index].value_weight = value_weight;
        self.entries[index].last_used = self.next_access_stamp();
        Ok(PreparedPlanCacheInsert::Cached)
    }

    /// Whether a replacement entry of `key_bytes` and `value_weight` fits the
    /// limits with no other entry cached.
    fn replacement_fits_alone(
        &self,
        key_bytes: usize,
        value_weight: PreparedPlanCacheWeight,
    ) -> Result<bool, PreparedPlanCacheError> {
        Ok(self
            .metadata_host_bytes()?
            .checked_add(key_bytes)
            .and_then(|bytes| bytes.checked_add(value_weight.host_bytes))
            .is_some_and(|bytes| bytes <= self.host_limit)
            && value_weight.device_bytes <= self.device_limit)
    }

    fn ensure_metadata_capacity(&mut self) -> Result<bool, PreparedPlanCacheError> {
        if self.entries.capacity() >= self.entry_limit {
            return Ok(true);
        }
        if self.requested_metadata_bytes()? > self.host_limit {
            return Ok(false);
        }

        let mut entries = Vec::new();
        entries.try_reserve_exact(self.entry_limit)?;
        let actual = entries
            .capacity()
            .checked_mul(size_of::<PreparedPlanCacheEntry<V>>())
            .ok_or(PreparedPlanCacheError::Invariant(
                "prepared-plan cache metadata capacity overflow",
            ))?;
        if actual > self.host_limit {
            return Ok(false);
        }
        if !self.entries.is_empty() {
            return Err(PreparedPlanCacheError::Invariant(
                "prepared-plan metadata capacity changed after insertion",
            ));
        }
        self.entries = entries;
        Ok(true)
    }

    fn evict_until_fits(
        &mut self,
        new_host_bytes: usize,
        new_device_bytes: usize,
        retained_index: Option<usize>,
    ) -> Result<(), PreparedPlanCacheError> {
        while self.entries.len() >= self.entry_limit
            || self
                .retained_host_bytes()?
                .checked_add(new_host_bytes)
                .is_none_or(|bytes| bytes > self.host_limit)
            || self
                .device_bytes
                .checked_add(new_device_bytes)
                .is_none_or(|bytes| bytes > self.device_limit)
        {
            let index =
                self.oldest_index(retained_index)
                    .ok_or(PreparedPlanCacheError::Invariant(
                        "prepared-plan cache has no entry available for required eviction",
                    ))?;
            self.evict_index(index)?;
        }
        Ok(())
    }

    fn oldest_index(&self, excluded: Option<usize>) -> Option<usize> {
        self.entries
            .iter()
            .enumerate()
            .filter(|(index, _)| Some(*index) != excluded)
            .min_by_key(|(index, entry)| (entry.last_used, *index))
            .map(|(index, _)| index)
    }

    fn evict_index(&mut self, index: usize) -> Result<(), PreparedPlanCacheError> {
        let entry = self.entries.remove(index);
        let entry_host = entry
            .key
            .input_capacity()
            .checked_add(entry.value_weight.host_bytes)
            .ok_or(PreparedPlanCacheError::Invariant(
                "evicted prepared-plan entry host byte count overflow",
            ))?;
        self.entry_host_bytes = self.entry_host_bytes.checked_sub(entry_host).ok_or(
            PreparedPlanCacheError::Invariant(
                "prepared-plan retained host byte count underflow on eviction",
            ),
        )?;
        self.device_bytes = self
            .device_bytes
            .checked_sub(entry.value_weight.device_bytes)
            .ok_or(PreparedPlanCacheError::Invariant(
                "prepared-plan retained device byte count underflow on eviction",
            ))?;
        Ok(())
    }

    fn find_index(&self, digest: u64, key: PreparedPlanCacheKey<'_>) -> Option<usize> {
        self.entries
            .iter()
            .position(|entry| entry.digest == digest && entry.key.matches(key))
    }

    /// Entries a lookup of `key` compares in full: those with its digest and
    /// input length.
    fn colliding_entries(&self, digest: u64, key: PreparedPlanCacheKey<'_>) -> usize {
        let len = key.compared_len();
        self.entries
            .iter()
            .filter(|entry| entry.digest == digest && entry.key.compared_len() == len)
            .count()
    }

    fn requested_metadata_bytes(&self) -> Result<usize, PreparedPlanCacheError> {
        self.entry_limit
            .checked_mul(size_of::<PreparedPlanCacheEntry<V>>())
            .ok_or(PreparedPlanCacheError::Invariant(
                "prepared-plan requested metadata byte count overflow",
            ))
    }

    fn metadata_host_bytes(&self) -> Result<usize, PreparedPlanCacheError> {
        self.entries
            .capacity()
            .checked_mul(size_of::<PreparedPlanCacheEntry<V>>())
            .ok_or(PreparedPlanCacheError::Invariant(
                "prepared-plan actual metadata byte count overflow",
            ))
    }

    fn retained_host_bytes(&self) -> Result<usize, PreparedPlanCacheError> {
        self.metadata_host_bytes()?
            .checked_add(self.entry_host_bytes)
            .ok_or(PreparedPlanCacheError::Invariant(
                "prepared-plan total retained host byte count overflow",
            ))
    }

    fn next_access_stamp(&mut self) -> u64 {
        if self.access_clock == u64::MAX {
            self.entries.sort_unstable_by_key(|entry| entry.last_used);
            for (index, entry) in self.entries.iter_mut().enumerate() {
                entry.last_used = index as u64;
            }
            self.access_clock = self.entries.len() as u64;
        }
        self.access_clock += 1;
        self.access_clock
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.entry_host_bytes = 0;
        self.device_bytes = 0;
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn digest_for_test(&self, key: PreparedPlanCacheKey<'_>) -> u64 {
        self.digest_builder.hash_one(key)
    }

    #[cfg(test)]
    fn retained_device_bytes(&self) -> usize {
        self.device_bytes
    }
}

#[cfg(test)]
mod tests;
