use std::{
    cell::RefCell,
    sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
};

use super::{BUCKETS, DICTIONARY, Error, MODELS, decode_counted};

const CONTROL_OFFSET: usize = MODELS * BUCKETS * 2 + 256 + 64 + 256 + 64 + 64;
const DICTIONARY_BYTES: usize = DICTIONARY * 116;

pub(super) struct Tables {
    frequencies: [u16; MODELS * BUCKETS],
    controls: [u8; 512 * 2],
    dictionary: Box<[u8; DICTIONARY_BYTES]>,
}

impl Tables {
    pub(super) fn from_bytes(bytes: &[u8]) -> Self {
        Self {
            frequencies: std::array::from_fn(|i| {
                u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]])
            }),
            controls: bytes[CONTROL_OFFSET..][..512 * 2].try_into().unwrap(),
            dictionary: bytes[bytes.len() - DICTIONARY_BYTES..]
                .to_vec()
                .into_boxed_slice()
                .try_into()
                .unwrap(),
        }
    }
}

static DECODED: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);

pub(super) fn counts() -> [u64; 2] {
    [DECODED.load(Relaxed), FALLBACKS.load(Relaxed)]
}

pub(super) fn requested() -> bool {
    static REQUESTED: OnceLock<bool> = OnceLock::new();
    *REQUESTED.get_or_init(experimental_memory::native_bc7_requested)
}

pub(super) fn compare_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("VICTORY_BC7_COMPARE").is_ok_and(|v| v.eq_ignore_ascii_case("TILL"))
    })
}

static COMPARED: AtomicU64 = AtomicU64::new(0);
static DIFFERENT: AtomicU64 = AtomicU64::new(0);
static REJECTED: AtomicU64 = AtomicU64::new(0);
static SAMPLED: AtomicU64 = AtomicU64::new(0);

pub(super) fn compare_counts() -> [u64; 3] {
    [
        COMPARED.load(Relaxed),
        DIFFERENT.load(Relaxed),
        REJECTED.load(Relaxed),
    ]
}

pub(super) fn compare(src: &[u8], dst: &mut [u8], tables: &super::Tables) -> Result<(), Error> {
    decode_counted(7, src, dst, tables)?;
    // Limit the work and extra memory of this diagnostic during streamed play.
    if dst.len() <= 8 << 20
        && SAMPLED
            .fetch_update(Relaxed, Relaxed, |n| (n < 1024).then_some(n + 1))
            .is_ok()
    {
        let mut candidate = Vec::new();
        if candidate.try_reserve_exact(dst.len()).is_err() {
            return Ok(());
        }
        candidate.resize(dst.len(), 0);
        if try_decode(src, &mut candidate, tables).is_err() {
            let count = REJECTED.fetch_add(1, Relaxed);
            if count < 8 {
                tracing::warn!(
                    bytes = dst.len(),
                    "BC7 compare: native rejected a Rust-valid request"
                );
            }
        } else {
            if let Some(offset) = dst
                .iter()
                .zip(&candidate)
                .position(|(left, right)| left != right)
            {
                if DIFFERENT.fetch_add(1, Relaxed) < 8 {
                    tracing::warn!(
                        bytes = dst.len(),
                        offset,
                        rust = dst[offset],
                        native = candidate[offset],
                        "BC7 compare: decoded output differs"
                    );
                }
            }
            let checked = COMPARED.fetch_add(1, Relaxed) + 1;
            if checked == 1 || checked.is_multiple_of(64) {
                let [_, different, rejected] = compare_counts();
                tracing::info!(
                    checked,
                    different,
                    rejected,
                    "BC7 compare: Rust output presented"
                );
            }
        }
    }
    Ok(())
}

pub(super) fn decode(src: &[u8], dst: &mut [u8], tables: &super::Tables) -> Result<(), Error> {
    if try_decode(src, dst, tables).is_ok() {
        DECODED.fetch_add(1, Relaxed);
        return Ok(());
    }
    FALLBACKS.fetch_add(1, Relaxed);
    decode_counted(7, src, dst, tables)
}

fn try_decode(src: &[u8], dst: &mut [u8], tables: &super::Tables) -> Result<(), Error> {
    thread_local! {
        static SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }

    let size = dst
        .len()
        .checked_mul(2)
        .ok_or(Error("native BC7 scratch overflow"))?;
    SCRATCH.with_borrow_mut(|scratch| {
        if scratch.len() < size {
            scratch
                .try_reserve_exact(size - scratch.len())
                .map_err(|_| Error("native BC7 scratch allocation failed"))?;
            scratch.resize(size, 0);
        }
        experimental_memory::decode_bc7(
            true,
            src,
            experimental_memory::Tables {
                frequencies: &tables.native.frequencies,
                controls: &tables.native.controls,
                dictionary: &tables.native.dictionary,
            },
            scratch,
            dst,
            |_, _| Err(Error("native BC7 rejected the request")),
        )
    })
}
