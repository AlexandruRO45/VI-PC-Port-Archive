//! Opt-in dump of the console's compressed (typeless) triangle index streams,
//! the raw material for an XDXR meshlet index decoder.
//!
//! `VICTORY_NATIVE_RT_DUMP_INDICES=<dir>[,<max streams>]` (default 64): each
//! triangle geometry with index format R16_TYPELESS (53) or R32_TYPELESS (39)
//! that the builder hook sees is written once (deduplicated by index VA, index
//! count and format) as `<dir>/idx_NNNN_<index va>.bin`, and a line is added to
//! `<dir>/streams.tsv`. Read from title memory (the CPU copy the host buffers
//! are refreshed from) at record time. Unset: one `OnceLock` read per op.
//!
//! File layout, little endian: a 256-byte header, then the index bytes, the
//! vertex bytes and the transform bytes, lengths as in the header:
//! ```text
//! 0x00 magic "VRTIDX01"        0x08 u32 header size (256)  0x0c u32 version (1)
//! 0x10 u32 index format (raw)  0x14 u32 index format (pc)  0x18 u32 index count
//! 0x1c u32 vertex format (raw) 0x20 u32 vertex format (pc) 0x24 u32 vertex count
//! 0x28 u32 geometry flags      0x2c u32 geometry index     0x30 u32 geometries in BLAS
//! 0x34 u32 build flags         0x38 u64 index VA           0x40 u64 vertex VA
//! 0x48 u64 vertex stride       0x50 u64 transform VA       0x58 u64 BLAS dest VA
//! 0x60 u64 index bytes nominal (count * 2 or 4)            0x68 u64 index bytes read
//! 0x70 u64 vertex bytes nominal (span)                     0x78 u64 vertex bytes read
//! 0x80 u64 transform bytes read (0 or 48)                  rest zero
//! ```
//! The index read covers at least [`INDEX_MIN`] bytes (the header may name
//! more data than `index_count` suggests) and stops at the first unreadable
//! page; the vertex read is capped at [`VERTEX_CAP`].
use super::capture::{Geometry, Inputs, Op};
use std::collections::HashSet;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use windows_sys::Win32::System::{
    Diagnostics::Debug::ReadProcessMemory, Threading::GetCurrentProcess,
};

const HEADER: usize = 256;
const INDEX_MIN: u64 = 1 << 20;
const INDEX_CAP: u64 = 16 << 20;
const VERTEX_CAP: u64 = 4 << 20;
const PAGE: u64 = 4096;

pub(super) struct Config {
    dir: PathBuf,
    max: usize,
}

pub(super) fn parse(raw: &str) -> Option<Config> {
    let raw = raw.trim();
    if raw.is_empty() {
        return None;
    }
    // A Windows path has no comma of its own here; the last comma splits the count off.
    let (dir, max) = match raw.rsplit_once(',') {
        Some((d, n)) if n.trim().parse::<usize>().is_ok() => (d, n.trim().parse().unwrap()),
        _ => (raw, 64),
    };
    Some(Config {
        dir: PathBuf::from(dir.trim()),
        max,
    })
}

fn config() -> Option<&'static Config> {
    static CFG: OnceLock<Option<Config>> = OnceLock::new();
    CFG.get_or_init(|| {
        let c = parse(&std::env::var("VICTORY_NATIVE_RT_DUMP_INDICES").ok()?)?;
        if let Err(e) = std::fs::create_dir_all(&c.dir) {
            tracing::warn!(target:"victory_gpu::host", dir=%c.dir.display(), %e, "native RT index dump off");
            return None;
        }
        tracing::info!(target:"victory_gpu::host", dir=%c.dir.display(), max=c.max, "native RT index dump on");
        Some(c)
    })
    .as_ref()
}

static DONE: AtomicBool = AtomicBool::new(false);
static SEEN: Mutex<Option<(HashSet<(u64, u32, u32)>, usize)>> = Mutex::new(None);

/// Index element size of a compressed (typeless) index format, else `None`.
pub(super) fn typeless(format: u32) -> Option<u64> {
    match crate::resource::pc_format(format) {
        53 => Some(2),
        39 => Some(4),
        _ => None,
    }
}

/// The longest readable prefix of `len` bytes at `va` in this process.
fn read_prefix(va: u64, len: u64) -> Vec<u8> {
    let mut out = vec![0u8; len as usize];
    let mut done = 0u64;
    while done < len {
        let at = va + done;
        let chunk = (PAGE - at % PAGE).min(len - done);
        let mut got = 0;
        // SAFETY: the output slice spans `chunk` bytes; Windows checks the source.
        let ok = unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                at as _,
                out.as_mut_ptr().add(done as usize).cast(),
                chunk as usize,
                &mut got,
            )
        };
        if ok == 0 || got as u64 != chunk {
            break;
        }
        done += chunk;
    }
    out.truncate(done as usize);
    out
}

/// Called for every op at record time; returns at once unless the dump is on.
pub(super) fn observe(op: &Op) {
    let Some(cfg) = config() else { return };
    if DONE.load(Relaxed) {
        return;
    }
    let Op::Build(b) = op else { return };
    let Ok(Inputs::Blas(specs)) = &b.inputs else {
        return;
    };
    for (i, g) in specs.iter().enumerate() {
        let Geometry::Triangles(flags, t) = g else {
            continue;
        };
        let Some(elem) = typeless(t.index_format) else {
            continue;
        };
        if t.index_count == 0 || t.index_buffer == 0 {
            continue;
        }
        let n = {
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            let (set, n) = seen.get_or_insert_with(Default::default);
            if *n >= cfg.max {
                DONE.store(true, Relaxed);
                tracing::info!(target:"victory_gpu::host", streams=*n, "native RT index dump complete");
                return;
            }
            if !set.insert((t.index_buffer, t.index_count, t.index_format)) {
                continue;
            }
            *n += 1;
            *n - 1
        };
        let index_nominal = u64::from(t.index_count) * elem;
        let index = read_prefix(
            t.index_buffer,
            index_nominal.max(INDEX_MIN).min(INDEX_CAP),
        );
        let vertex_nominal = u64::from(t.vertex_count).saturating_mul(t.vertex_buffer_stride);
        let vertex = if t.vertex_buffer_va == 0 {
            vec![]
        } else {
            read_prefix(t.vertex_buffer_va, vertex_nominal.min(VERTEX_CAP))
        };
        let transform = if t.transform3x4 == 0 {
            vec![]
        } else {
            read_prefix(t.transform3x4, 48)
        };
        let mut h = Vec::with_capacity(HEADER);
        h.extend_from_slice(b"VRTIDX01");
        for v in [
            HEADER as u32,
            1,
            t.index_format,
            crate::resource::pc_format(t.index_format),
            t.index_count,
            t.vertex_format,
            crate::resource::pc_format(t.vertex_format),
            t.vertex_count,
            *flags,
            i as u32,
            specs.len() as u32,
            b.desc.inputs.flags,
        ] {
            h.extend_from_slice(&v.to_le_bytes());
        }
        for v in [
            t.index_buffer,
            t.vertex_buffer_va,
            t.vertex_buffer_stride,
            t.transform3x4,
            b.desc.dest_va,
            index_nominal,
            index.len() as u64,
            vertex_nominal,
            vertex.len() as u64,
            transform.len() as u64,
        ] {
            h.extend_from_slice(&v.to_le_bytes());
        }
        debug_assert_eq!(h.len(), 0x88);
        h.resize(HEADER, 0);
        let name = format!("idx_{n:04}_{:012x}.bin", t.index_buffer);
        let words: Vec<String> = index
            .chunks_exact(2)
            .take(16)
            .map(|w| format!("{:04x}", u16::from_le_bytes([w[0], w[1]])))
            .collect();
        let line = format!(
            "{name}\t{}\t{}\t{:#x}\t{}\t{}\t{}\t{:#x}\t{}\t{:#x}\t{}\t{}\t{}\t{}\t{}\n",
            t.index_format,
            t.index_count,
            t.index_buffer,
            t.vertex_format,
            t.vertex_count,
            t.vertex_buffer_stride,
            t.vertex_buffer_va,
            i,
            b.desc.dest_va,
            specs.len(),
            index.len(),
            vertex.len(),
            transform.len(),
            words.join(" "),
        );
        let write = || -> std::io::Result<()> {
            let mut f = std::fs::File::create(cfg.dir.join(&name))?;
            f.write_all(&h)?;
            f.write_all(&index)?;
            f.write_all(&vertex)?;
            f.write_all(&transform)?;
            let tsv = cfg.dir.join("streams.tsv");
            let fresh = !tsv.exists();
            let mut s = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(tsv)?;
            if fresh {
                s.write_all(
                    b"file\tidx_fmt\tidx_count\tidx_va\tvtx_fmt\tvtx_count\tstride\tvtx_va\tgeom\tblas_va\tgeoms\tidx_read\tvtx_read\txform_read\tfirst_u16\n",
                )?;
            }
            s.write_all(line.as_bytes())
        };
        if let Err(e) = write() {
            tracing::warn!(target:"victory_gpu::host", %e, "native RT index dump failed, off");
            DONE.store(true, Relaxed);
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dxr_dump_parse() {
        assert!(parse("").is_none());
        let c = parse(r"C:\dumps\rt").unwrap();
        assert_eq!((c.dir, c.max), (PathBuf::from(r"C:\dumps\rt"), 64));
        let c = parse(r"C:\dumps\rt, 200").unwrap();
        assert_eq!((c.dir, c.max), (PathBuf::from(r"C:\dumps\rt"), 200));
        assert_eq!(typeless(53), Some(2));
        assert_eq!(typeless(39), Some(4));
        assert_eq!(typeless(57), None);
    }

    #[test]
    fn dxr_dump_read_prefix_stops_at_unmapped() {
        let data: Vec<u8> = (0..100u8).collect();
        assert_eq!(read_prefix(data.as_ptr() as u64, 100), data);
        assert!(read_prefix(8, 16).is_empty());
    }
}
