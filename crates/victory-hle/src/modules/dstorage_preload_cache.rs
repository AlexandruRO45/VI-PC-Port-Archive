#[cfg(not(test))]
use std::sync::OnceLock;

use std::{
    os::windows::ffi::OsStrExt,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering::Relaxed},
};

static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static INVALID: AtomicU64 = AtomicU64::new(0);
static WRITE_REFUSED: AtomicU64 = AtomicU64::new(0);

pub(super) fn log() {
    if root().is_some() {
        tracing::info!(
            hits = HITS.load(Relaxed),
            misses = MISSES.load(Relaxed),
            checksum_failures = INVALID.load(Relaxed),
            write_refused = WRITE_REFUSED.load(Relaxed),
            "hybrid preload BC7 cache totals"
        );
    }
}

#[cfg(test)]
fn root() -> Option<&'static PathBuf> {
    // DirectStorage tests use synthetic tables and must leave user caches alone.
    None
}

#[cfg(not(test))]
fn root() -> Option<&'static PathBuf> {
    static ROOT: OnceLock<Option<PathBuf>> = OnceLock::new();
    ROOT.get_or_init(|| {
        if !victory_formats::preload::enabled()
            || !std::env::var("VICTORY_PRELOAD_CACHE").is_ok_and(|v| v.eq_ignore_ascii_case("TILL"))
        {
            return None;
        }
        victory_core::Config::load()
            .and_then(|config| config.cache_subdir("bc7-preload-v1"))
            .ok()
    })
    .as_ref()
}

pub(super) fn decode<E>(
    source: &[u8],
    out: &mut [u8],
    decode: impl FnOnce(&mut [u8]) -> Result<(), E>,
) -> Result<(), E> {
    let Some(root) =
        root().filter(|_| (16..=256 * 1024).contains(&out.len()) && out.len().is_multiple_of(16))
    else {
        return decode(out);
    };
    decode_at(root, source, out, decode)
}

fn decode_at<E>(
    root: &std::path::Path,
    source: &[u8],
    out: &mut [u8],
    decode: impl FnOnce(&mut [u8]) -> Result<(), E>,
) -> Result<(), E> {
    // The version covers the format, the built-in tables and both decoders.
    // Keep Rust-control and native-requested runs in distinct key spaces.
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"foxhound-bc7-preload-v1");
    hasher.update(&[u8::from(victory_formats::bcpack::bc7_native_enabled())]);
    hasher.update(&(out.len() as u32).to_le_bytes());
    hasher.update(source);
    let key = hasher.finalize();
    let slot = u16::from_le_bytes([key.as_bytes()[0], key.as_bytes()[1]]) & 1023;
    let path = root.join(format!("{slot:04x}.bin"));
    let path: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    let mut checksum = [0; 32];
    if victory_formats::preload::cache_read(&path, key.as_bytes(), &mut checksum, out) {
        if blake3::hash(out).as_bytes() == &checksum {
            HITS.fetch_add(1, Relaxed);
            return Ok(());
        }
        INVALID.fetch_add(1, Relaxed);
    }
    MISSES.fetch_add(1, Relaxed);
    decode(out)?;
    if !victory_formats::preload::cache_write(
        &path,
        key.as_bytes(),
        blake3::hash(out).as_bytes(),
        out,
    ) {
        WRITE_REFUSED.fetch_add(1, Relaxed);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_reads_after_async_publish_and_redecodes_corruption() {
        let cache = tempfile::tempdir().unwrap();
        let root = cache.path();
        let source = b"synthetic";
        let mut output = [0; 16];
        decode_at(root, source, &mut output, |out| {
            out.fill(43);
            Ok::<_, ()>(())
        })
        .unwrap();

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let file = loop {
            if let Some(file) = std::fs::read_dir(root)
                .unwrap()
                .flatten()
                .map(|entry| entry.path())
                .find(|path| path.extension().is_some_and(|ext| ext == "bin"))
            {
                break file;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "cache writer did not publish"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        };

        output.fill(0);
        decode_at(root, source, &mut output, |_| Err(())).unwrap();
        assert_eq!(output, [43; 16]);

        let mut entry = std::fs::read(&file).unwrap();
        *entry.last_mut().unwrap() ^= 1;
        std::fs::write(&file, entry).unwrap();
        assert_eq!(decode_at(root, source, &mut output, |_| Err(())), Err(()));
    }
}
