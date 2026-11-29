//! Resolution of the 16-byte shader digests in compact pipeline records.
//!
//! The compact records a deserialized pipeline carries name the complete
//! shader container the pipeline's shader was compiled from. They do not
//! carry that container: finding one is necessarily an integration decision
//! made by the front end, which knows which user-owned title files it may
//! read. This module is the small, generic seam between the two: the front
//! end registers a resolver, and deserialization uses it without knowing
//! whether containers come from shader databases the title itself reads,
//! another user file, or a test.
//!
//! No game data lives here. A resolver must only return bytes already
//! available to the running title or otherwise owned by the user.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock};

/// The compact-record digest: bytes 4..20 of a container's `HASH` part.
pub type Digest = [u8; 16];

type Resolver = dyn Fn(&Digest) -> Option<Vec<u8>> + Send + Sync;

static RESOLVER: RwLock<Option<Arc<Resolver>>> = RwLock::new(None);
static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();

/// Containers are clustered: one pipeline library refers to the same shader
/// in bursts, but thousands of distinct digests over a run. Keep repetition
/// cheap without pinning the title's whole shader database in Rust memory.
const ENTRY_LIMIT: usize = 256;
const BYTE_LIMIT: usize = 32 << 20;
/// A container bigger than this is pathological for the shader databases
/// seen, and caching one would defeat the bound above.
const MAX_ENTRY: usize = 4 << 20;

fn cache() -> MutexGuard<'static, Cache> {
    CACHE
        .get_or_init(|| Mutex::new(Cache::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

struct Cached {
    bytes: Arc<Vec<u8>>,
    seq: u64,
}

struct Cache {
    hits: HashMap<Digest, Cached>,
    misses: HashMap<Digest, u64>,
    next_seq: u64,
    bytes: usize,
    generation: u64,
}

impl Cache {
    fn new() -> Cache {
        Cache {
            hits: HashMap::new(),
            misses: HashMap::new(),
            next_seq: 0,
            bytes: 0,
            generation: 0,
        }
    }

    fn clear(&mut self) {
        self.hits.clear();
        self.misses.clear();
        self.bytes = 0;
        self.generation += 1;
    }

    fn hit(&mut self, digest: &Digest) -> Option<Arc<Vec<u8>>> {
        self.hits.get(digest).map(|c| c.bytes.clone())
    }

    fn missed(&self, digest: &Digest) -> bool {
        self.misses.contains_key(digest)
    }

    fn insert(&mut self, digest: Digest, found: Option<Arc<Vec<u8>>>) {
        self.next_seq = self.next_seq.wrapping_add(1);
        let seq = self.next_seq;
        match found {
            Some(bytes) => {
                self.misses.remove(&digest);
                if bytes.len() > MAX_ENTRY {
                    return;
                }
                if let Some(old) = self.hits.remove(&digest) {
                    self.bytes = self.bytes.saturating_sub(old.bytes.len());
                }
                self.bytes += bytes.len();
                self.hits.insert(digest, Cached { bytes, seq });
                self.evict();
            }
            None => {
                if let Some(old) = self.hits.remove(&digest) {
                    self.bytes = self.bytes.saturating_sub(old.bytes.len());
                }
                self.misses.insert(digest, seq);
                self.evict();
            }
        }
    }

    /// Drops oldest entries while either bound is exceeded. Sequence numbers
    /// are insertion order, not use order: the point is a memory bound, not
    /// a policy clever enough to justify scanning a title archive again.
    fn evict(&mut self) {
        while self.hits.len() > ENTRY_LIMIT || self.bytes > BYTE_LIMIT {
            let Some((&oldest, _)) = self.hits.iter().min_by_key(|(_, c)| c.seq) else {
                break;
            };
            let Some(old) = self.hits.remove(&oldest) else {
                continue;
            };
            self.bytes = self.bytes.saturating_sub(old.bytes.len());
        }
        while self.misses.len() > ENTRY_LIMIT {
            let Some((&oldest, _)) = self.misses.iter().min_by_key(|(_, seq)| *seq) else {
                break;
            };
            self.misses.remove(&oldest);
        }
    }
}

/// Uses `resolver` for compact-record digests. `resolver` returns the
/// complete original shader container (`DXBC` bytes), or `None` when the
/// digest is not available. Registering a resolver clears earlier positive
/// and negative answers; resolution is otherwise cached because the same
/// digest recurs across many deserialized pipelines.
///
/// The callback runs on pipeline-creation threads and must be thread-safe.
/// It should index user-owned data beforehand and answer one digest cheaply;
/// it must not scan the title's address space or read raw memory here.
pub fn use_resolver<F>(resolver: F)
where
    F: Fn(&Digest) -> Option<Vec<u8>> + Send + Sync + 'static,
{
    *RESOLVER.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(resolver));
    cache().clear();
}

/// Whether a resolver is registered (diagnostics and tests).
pub fn has_resolver() -> bool {
    RESOLVER.read().unwrap_or_else(|e| e.into_inner()).is_some()
}

/// The container `digest` names, if the registered resolver knows it.
/// Negative answers are cached only once a resolver exists: before that the
/// answer means "no source registered yet", not "the title lacks this
/// shader", and must not poison later resolution.
pub(crate) fn resolve(digest: &Digest) -> Option<Arc<Vec<u8>>> {
    let generation = {
        let mut cache = cache();
        if let Some(bytes) = cache.hit(digest) {
            return Some(bytes);
        }
        if cache.missed(digest) {
            return None;
        }
        cache.generation
    };
    let resolver = RESOLVER.read().unwrap_or_else(|e| e.into_inner()).clone();
    let resolver = resolver?;
    let found = resolver(digest).map(Arc::new);
    // A resolver replaced while this call was running must not seed the new
    // resolver's cache with the old one's answer.
    let mut cache = cache();
    if cache.generation == generation {
        cache.insert(*digest, found.clone());
    }
    found
}

#[cfg(test)]
pub(crate) static TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
pub(crate) fn reset_for_test() {
    *RESOLVER.write().unwrap_or_else(|e| e.into_inner()) = None;
    cache().clear();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn answers_are_cached_and_replacing_the_resolver_clears_them() {
        let _guard = TEST_LOCK.lock().unwrap();
        reset_for_test();
        let digest = [0x5a; 16];
        assert!(
            resolve(&digest).is_none(),
            "no resolver is not a negative cache entry"
        );
        let calls = Arc::new(AtomicUsize::new(0));
        let counted = calls.clone();
        use_resolver(move |d| {
            counted.fetch_add(1, Ordering::Relaxed);
            (d == &[0x5a; 16]).then(|| b"container".to_vec())
        });
        assert_eq!(
            resolve(&digest).as_deref().map(Vec::as_slice),
            Some(&b"container"[..])
        );
        assert_eq!(
            resolve(&digest).as_deref().map(Vec::as_slice),
            Some(&b"container"[..])
        );
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        let missing = [0x33; 16];
        assert!(resolve(&missing).is_none());
        assert!(resolve(&missing).is_none());
        assert_eq!(calls.load(Ordering::Relaxed), 2);

        use_resolver(|_| Some(b"everything".to_vec()));
        assert_eq!(
            resolve(&missing).as_deref().map(Vec::as_slice),
            Some(&b"everything"[..])
        );
        reset_for_test();
    }
}
