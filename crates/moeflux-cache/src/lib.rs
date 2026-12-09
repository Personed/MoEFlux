use moeflux_core::{ExpertKey, MoefluxError, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CacheMetrics {
    pub hits: u64,
    pub misses: u64,
    pub hit_bytes: u64,
    /// Bytes read from disk while serving use-time misses (subset of disk_read_bytes).
    pub miss_bytes: u64,
    /// All bytes actually read from disk, including prefetch and uncached pinning reads.
    /// This is the honest streaming-bandwidth number: prefetch hides latency, not traffic.
    pub disk_read_bytes: u64,
    pub evictions: u64,
    pub evicted_bytes: u64,
    pub insertions: u64,
}

#[derive(Clone)]
struct CacheEntry {
    bytes: Arc<[u8]>,
    last_access: u64,
    pins: usize,
}

struct Inner {
    entries: HashMap<ExpertKey, CacheEntry>,
    resident_bytes: usize,
    tick: u64,
    metrics: CacheMetrics,
}

/// Byte-bounded exact expert cache with pinned leases. Eviction is LRU among unpinned entries.
/// The cache stores immutable quantized bytes; it never alters routing or substitutes experts.
#[derive(Clone)]
pub struct BoundedExpertCache {
    inner: Arc<Mutex<Inner>>,
    capacity_bytes: usize,
}

impl BoundedExpertCache {
    pub fn new(capacity_bytes: usize) -> Self {
        Self {
            inner: Arc::new(Mutex::new(Inner {
                entries: HashMap::new(),
                resident_bytes: 0,
                tick: 0,
                metrics: CacheMetrics::default(),
            })),
            capacity_bytes,
        }
    }

    pub fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }

    pub fn resident_bytes(&self) -> usize {
        self.inner
            .lock()
            .expect("cache mutex poisoned")
            .resident_bytes
    }

    pub fn len(&self) -> usize {
        self.inner
            .lock()
            .expect("cache mutex poisoned")
            .entries
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn metrics(&self) -> CacheMetrics {
        self.inner
            .lock()
            .expect("cache mutex poisoned")
            .metrics
            .clone()
    }

    pub fn contains(&self, key: &ExpertKey) -> bool {
        self.inner
            .lock()
            .expect("cache mutex poisoned")
            .entries
            .contains_key(key)
    }

    pub fn get(&self, key: &ExpertKey) -> Option<Arc<[u8]>> {
        let mut inner = self.inner.lock().expect("cache mutex poisoned");
        inner.tick = inner.tick.wrapping_add(1);
        let tick = inner.tick;
        let hit = inner.entries.get_mut(key).map(|entry| {
            entry.last_access = tick;
            (entry.bytes.len() as u64, Arc::clone(&entry.bytes))
        });
        if let Some((len, bytes)) = hit {
            inner.metrics.hits += 1;
            inner.metrics.hit_bytes += len;
            return Some(bytes);
        }
        inner.metrics.misses += 1;
        None
    }

    pub fn insert(&self, key: ExpertKey, bytes: Arc<[u8]>) -> Result<()> {
        if bytes.len() > self.capacity_bytes {
            return Err(MoefluxError::BudgetExceeded(format!(
                "expert object {} bytes exceeds cache capacity {} bytes",
                bytes.len(),
                self.capacity_bytes
            )));
        }
        let mut inner = self.inner.lock().expect("cache mutex poisoned");
        if let Some(existing) = inner.entries.get(&key) {
            if existing.bytes.len() == bytes.len() && Arc::ptr_eq(&existing.bytes, &bytes) {
                return Ok(());
            }
            return Err(MoefluxError::InvalidInput(format!(
                "expert key {} already has different resident bytes",
                key.expert
            )));
        }
        while inner.resident_bytes + bytes.len() > self.capacity_bytes {
            let victim = inner
                .entries
                .iter()
                .filter(|(_, entry)| entry.pins == 0)
                .min_by_key(|(_, entry)| entry.last_access)
                .map(|(key, entry)| (key.clone(), entry.bytes.len()));
            let Some((victim_key, victim_len)) = victim else {
                return Err(MoefluxError::BudgetExceeded(
                    "cache pressure cannot be relieved because all entries are pinned".into(),
                ));
            };
            inner.entries.remove(&victim_key);
            inner.resident_bytes = inner.resident_bytes.saturating_sub(victim_len);
            inner.metrics.evictions += 1;
            inner.metrics.evicted_bytes += victim_len as u64;
        }
        inner.tick = inner.tick.wrapping_add(1);
        let tick = inner.tick;
        inner.resident_bytes += bytes.len();
        inner.metrics.insertions += 1;
        inner.entries.insert(
            key,
            CacheEntry {
                bytes,
                last_access: tick,
                pins: 0,
            },
        );
        Ok(())
    }

    pub fn pin(&self, key: &ExpertKey) -> Result<ExpertLease> {
        let mut inner = self.inner.lock().expect("cache mutex poisoned");
        let entry = inner.entries.get_mut(key).ok_or_else(|| {
            MoefluxError::InvalidInput(format!("cannot pin absent expert {}", key.expert))
        })?;
        entry.pins = entry
            .pins
            .checked_add(1)
            .ok_or_else(|| MoefluxError::InvalidInput("pin count overflow".into()))?;
        Ok(ExpertLease {
            cache: self.inner.clone(),
            key: key.clone(),
        })
    }

    pub fn record_disk_read(&self, bytes: u64) {
        self.inner
            .lock()
            .expect("cache mutex poisoned")
            .metrics
            .disk_read_bytes += bytes;
    }

    pub fn record_miss_bytes(&self, bytes: u64) {
        self.inner
            .lock()
            .expect("cache mutex poisoned")
            .metrics
            .miss_bytes += bytes;
    }
}

pub struct ExpertLease {
    cache: Arc<Mutex<Inner>>,
    key: ExpertKey,
}

impl ExpertLease {
    pub fn key(&self) -> &ExpertKey {
        &self.key
    }

    pub fn bytes(&self) -> Option<Arc<[u8]>> {
        self.cache
            .lock()
            .expect("cache mutex poisoned")
            .entries
            .get(&self.key)
            .map(|entry| Arc::clone(&entry.bytes))
    }
}

impl Drop for ExpertLease {
    fn drop(&mut self) {
        if let Ok(mut cache) = self.cache.lock() {
            if let Some(entry) = cache.entries.get_mut(&self.key) {
                entry.pins = entry.pins.saturating_sub(1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(layer: u32, expert: u32) -> ExpertKey {
        ExpertKey {
            model_fingerprint: "test".into(),
            layer,
            expert,
            quant: "MXFP4".into(),
        }
    }

    fn bytes(len: usize, fill: u8) -> Arc<[u8]> {
        vec![fill; len].into()
    }

    #[test]
    fn evicts_lru_unpinned_entry() {
        let cache = BoundedExpertCache::new(10);
        cache.insert(key(0, 0), bytes(5, 1)).unwrap();
        cache.insert(key(0, 1), bytes(5, 2)).unwrap();
        assert!(cache.get(&key(0, 0)).is_some());
        cache.insert(key(0, 2), bytes(5, 3)).unwrap();
        assert!(cache.contains(&key(0, 0)));
        assert!(!cache.contains(&key(0, 1)));
        assert!(cache.contains(&key(0, 2)));
        assert_eq!(cache.metrics().evictions, 1);
    }

    #[test]
    fn pinned_entries_are_not_evicted_until_lease_drops() {
        let cache = BoundedExpertCache::new(10);
        cache.insert(key(0, 0), bytes(5, 1)).unwrap();
        cache.insert(key(0, 1), bytes(5, 2)).unwrap();
        let lease0 = cache.pin(&key(0, 0)).unwrap();
        let _lease1 = cache.pin(&key(0, 1)).unwrap();
        assert!(cache.insert(key(0, 2), bytes(5, 3)).is_err());
        drop(lease0);
        cache.insert(key(0, 2), bytes(5, 3)).unwrap();
        assert!(!cache.contains(&key(0, 0)));
        assert!(cache.contains(&key(0, 1)));
        assert!(cache.contains(&key(0, 2)));
    }

    #[test]
    fn rejects_oversize_object() {
        let cache = BoundedExpertCache::new(4);
        assert!(cache.insert(key(0, 0), bytes(5, 1)).is_err());
    }
}
