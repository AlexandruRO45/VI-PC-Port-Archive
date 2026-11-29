//! Digest-indexed access to the shader containers of a title archive.
//!
//! Compact pipeline records name source containers by the 16-byte digest in
//! their `HASH` part. This module builds the digest → record-location index
//! once, can persist that index in the user's cache, and later reads back
//! only the container one digest asks for. It contains no game data: every
//! byte it indexes is read from the user's own title files at runtime.

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::sgd5;

/// The compact-record digest: bytes 4..20 of a container's `HASH` part.
pub type Digest = [u8; 16];

/// Shader containers are at most a few MiB; this bound keeps a corrupt cache
/// from making resolution allocate unchecked memory.
const MAX_CONTAINER: u64 = 64 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Location {
    Packed {
        offset: u64,
        size: u64,
        unpacked: u64,
    },
    Raw {
        offset: u64,
        size: u64,
    },
}

/// Digest locations in one file. Locations are small enough to persist;
/// containers themselves are not stored in the index.
#[derive(Clone, Debug, Default)]
pub struct DigestIndex {
    entries: HashMap<Digest, Location>,
}

impl DigestIndex {
    /// Indexes every SGD5 shader record and raw shader container in `file`.
    /// Building requires inflating each record once to read its digest; the
    /// much smaller persistent form avoids doing that on later runs.
    pub fn build(file: &[u8]) -> DigestIndex {
        let mut out = DigestIndex::default();
        if sgd5::is_sgd5(file) {
            for record in sgd5::records(file) {
                let range = record.packed_range();
                let Some(container) = record.unpack() else {
                    continue;
                };
                let Some((_, digest)) = container_digest(&container) else {
                    continue;
                };
                out.entries.entry(digest).or_insert(Location::Packed {
                    offset: range.start as u64,
                    size: (range.end - range.start) as u64,
                    unpacked: record.unpacked_size() as u64,
                });
            }
        }
        for offset in memchr::memmem::find_iter(file, b"DXBC") {
            let Some((size, digest)) = container_digest(&file[offset..]) else {
                continue;
            };
            out.entries.entry(digest).or_insert(Location::Raw {
                offset: offset as u64,
                size: size as u64,
            });
        }
        out
    }

    /// Indexed digest count.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The persistent form, tagged with the caller's file fingerprint.
    /// `file_len` is explicit because it is cheap and exact; `fingerprint`
    /// can be the file's modification time. A stale or corrupt cache is not
    /// dangerous either way: every resolved container's digest is checked
    /// again before use.
    pub fn serialize(&self, file_len: u64, fingerprint: u64) -> Vec<u8> {
        let mut entries: Vec<_> = self.entries.iter().collect();
        entries.sort_by_key(|(digest, _)| **digest);
        let mut out = Vec::with_capacity(24 + entries.len() * 41);
        out.extend_from_slice(b"VSD1");
        out.extend_from_slice(&file_len.to_le_bytes());
        out.extend_from_slice(&fingerprint.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        for (digest, location) in entries {
            out.extend_from_slice(digest);
            match location {
                Location::Packed {
                    offset,
                    size,
                    unpacked,
                } => {
                    out.push(1);
                    for value in [*offset, *size, *unpacked] {
                        out.extend_from_slice(&value.to_le_bytes());
                    }
                }
                Location::Raw { offset, size } => {
                    out.push(2);
                    for value in [*offset, *size, 0] {
                        out.extend_from_slice(&value.to_le_bytes());
                    }
                }
            }
        }
        out
    }

    /// The index of a `serialize` form, if it is well-formed and belongs to
    /// the file identified by `file_len`/`fingerprint`.
    pub fn parse_cached(bytes: &[u8], file_len: u64, fingerprint: u64) -> Option<DigestIndex> {
        if bytes.get(..4) != Some(b"VSD1") {
            return None;
        }
        let u64_at = |at: usize| -> Option<u64> {
            bytes
                .get(at..at.checked_add(8)?)
                .map(|b| u64::from_le_bytes(b.try_into().expect("8 bytes")))
        };
        let u32_at = |at: usize| -> Option<u32> {
            bytes
                .get(at..at.checked_add(4)?)
                .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
        };
        if u64_at(4)? != file_len || u64_at(12)? != fingerprint {
            return None;
        }
        let count = u32_at(20)? as usize;
        if count > 1_000_000 || bytes.len() != 24usize.checked_add(count.checked_mul(41)?)? {
            return None;
        }
        let mut entries = HashMap::with_capacity(count);
        let mut at = 24;
        for _ in 0..count {
            let digest: Digest = bytes.get(at..at + 16)?.try_into().expect("16 bytes");
            let kind = *bytes.get(at + 16)?;
            let offset = u64_at(at + 17)?;
            let size = u64_at(at + 25)?;
            let unpacked = u64_at(at + 33)?;
            let in_file = offset.checked_add(size).is_some_and(|end| end <= file_len);
            let location = match kind {
                1 if in_file && size != 0 && unpacked != 0 && unpacked <= MAX_CONTAINER => {
                    Location::Packed {
                        offset,
                        size,
                        unpacked,
                    }
                }
                2 if in_file && size != 0 && size <= MAX_CONTAINER => {
                    Location::Raw { offset, size }
                }
                _ => return None,
            };
            entries.entry(digest).or_insert(location);
            at += 41;
        }
        Some(DigestIndex { entries })
    }
}

/// Lazy digest resolution against one open file. The GPU-side callback is
/// synchronous, so this object is deliberately simple: callers that share it
/// between threads put it behind a mutex.
pub struct FileResolver {
    file: std::fs::File,
    index: DigestIndex,
}

impl FileResolver {
    pub fn open(path: &Path, index: DigestIndex) -> std::io::Result<FileResolver> {
        Ok(FileResolver {
            file: std::fs::File::open(path)?,
            index,
        })
    }

    /// The complete container `digest` names, or `None` when it is unknown
    /// or its record is corrupt. The digest inside the bytes is checked, so
    /// a stale cache can produce a miss but never the wrong shader.
    pub fn resolve(&mut self, digest: &Digest) -> Option<Vec<u8>> {
        let location = *self.index.entries.get(digest)?;
        let bytes = match location {
            Location::Packed {
                offset,
                size,
                unpacked,
            } => {
                let mut packed = vec![0; usize::try_from(size).ok()?];
                self.file.seek(SeekFrom::Start(offset)).ok()?;
                self.file.read_exact(&mut packed).ok()?;
                let unpacked = usize::try_from(unpacked).ok()?;
                let out =
                    miniz_oxide::inflate::decompress_to_vec_with_limit(&packed, unpacked).ok()?;
                (out.len() == unpacked).then_some(out)?
            }
            Location::Raw { offset, size } => {
                let mut out = vec![0; usize::try_from(size).ok()?];
                self.file.seek(SeekFrom::Start(offset)).ok()?;
                self.file.read_exact(&mut out).ok()?;
                out
            }
        };
        let (_, actual) = container_digest(&bytes)?;
        (actual == *digest).then_some(bytes)
    }
}

/// `(total container size, HASH digest)` of a DXBC container prefix.
fn container_digest(data: &[u8]) -> Option<(usize, Digest)> {
    if data.len() < 0x20 || data.get(..4) != Some(b"DXBC") {
        return None;
    }
    let u32_at = |at: usize| -> Option<u32> {
        data.get(at..at.checked_add(4)?)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
    };
    let total = u32_at(0x18)? as usize;
    if total < 0x20 || total > data.len() || total as u64 > MAX_CONTAINER {
        return None;
    }
    let data = &data[..total];
    let count = u32_at(0x1c)? as usize;
    if count > 256 {
        return None;
    }
    for index in 0..count {
        let offset = u32_at(0x20 + 4 * index)? as usize;
        if data.get(offset..offset + 4) != Some(b"HASH") {
            continue;
        }
        let size = u32_at(offset + 4)? as usize;
        let body = data.get(offset + 8..offset + 8 + size)?;
        if body.len() >= 20 {
            return Some((total, body[4..20].try_into().expect("16 bytes")));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_indexes_round_trip() {
        let mut entries = HashMap::new();
        entries.insert(
            [7; 16],
            Location::Raw {
                offset: 9,
                size: 11,
            },
        );
        let index = DigestIndex { entries };
        let bytes = index.serialize(123, 456);
        let parsed = DigestIndex::parse_cached(&bytes, 123, 456).expect("cache");
        assert_eq!(parsed.len(), 1);
        assert!(DigestIndex::parse_cached(&bytes, 124, 456).is_none());
        assert!(DigestIndex::parse_cached(&bytes[..bytes.len() - 1], 123, 456).is_none());
    }
}
