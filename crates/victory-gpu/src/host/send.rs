//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`VICTORY_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `VICTORY_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use super::*;
use crate::shadow::Shadow;

pub(super) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at.is_multiple_of(4) && len.is_multiple_of(4)
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`VICTORY_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("VICTORY_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(SCATTER, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            name(&pso, || "victory: changed words sent to the card".into());
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
    /// When its submission came back (`crate::host::now_ms`).
    used: u64,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());

fn spare_tuning() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_SEND_SPARE_TRIM"))
}

fn slab_size(size: u64) -> u64 {
    const MIB: u64 = 1 << 20;
    if size <= 16 * MIB {
        size.max(MIB).next_power_of_two()
    } else {
        size.div_ceil(8 * MIB) * (8 * MIB)
    }
}

/// At most this much is kept (of the card's memory, with [`on_card`]).
fn kept() -> u64 {
    if spare_tuning() {
        if crate::residency::critical_commit() { return 16 << 20; }
        if crate::residency::pressured() { return 64 << 20; }
    }
    if on_card() { 256 << 20 } else { 768 << 20 }
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VICTORY_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_BAR").is_some_and(|v| v == "1"))
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare.iter().enumerate().filter(|(_, m)| m.size >= size).min_by_key(|(_, m)| m.size).map(|(i, _)| i);
        if let Some(i) = fit {
            return Some(spare.swap_remove(i));
        }
    }
    // By doubles, so that the next of about this size finds it: what
    // submissions send differs from frame to frame.
    let size = if spare_tuning() { slab_size(size) } else { size.max(8 << 20).next_power_of_two() };
    let mapped = if on_card() { host.mapped_card_buffer(size, false) } else { None };
    let (buffer, data) = match mapped {
        Some(made) => made,
        None => host.upload_buffer(size)?,
    };
    name(&buffer, || "bytes a submission sends up".into());
    Some(Memory {
        buffer,
        data: data as usize,
        size,
        used: 0,
    })
}

/// The submission has run.
pub(super) fn give_back(mut memory: Memory) {
    memory.used = super::now_ms();
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    spare.push(memory);
    spare.sort_by_key(|m| std::cmp::Reverse(m.size));
    while spare.iter().map(|m| m.size).sum::<u64>() > kept() {
        spare.remove(0);
    }
}

/// Lets go of memory no submission used for a while, past 64 MB of it
/// (`crate::vram::trim_idle`): a submission that sends more than 256 MB leaves
/// a buffer of 512 MB behind, kept for the run before.
pub(super) fn trim() {
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    let now = super::now_ms();
    let things: Vec<(u64, u64)> = spare.iter().map(|m| (m.size, now.saturating_sub(m.used))).collect();
    let mut go = crate::vram::idle_beyond(&things, kept().min(64 << 20));
    go.sort_unstable_by_key(|&i| std::cmp::Reverse(i));
    for i in go {
        // (Not in use: its submission ran.)
        let gone = spare.remove(i);
        crate::vram::TRIMMED[usize::from(!on_card())].fetch_add(gone.size, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// An aligned range of one submission-owned staging buffer.
#[derive(Clone, Copy)]
struct At {
    slab: usize,
    offset: u64,
}

fn reserve(slabs: &mut Vec<u64>, size: u64, limit: u64) -> At {
    let aligned = size.next_multiple_of(16);
    if slabs.last().is_none_or(|used| used + aligned > limit) {
        slabs.push(0);
    }
    let slab = slabs.len() - 1;
    let offset = slabs[slab];
    slabs[slab] += aligned;
    At { slab, offset }
}

/// One shadow's bulk copies and batches of offset/value words.
#[derive(Default)]
struct Copy {
    runs: Vec<(usize, At, usize)>,
    pairs: Vec<(At, u32)>,
}

/// The staging buffers and their commands, held to the submission's fence.
pub(super) struct Own {
    memory: Vec<Memory>,
    copies: Vec<Copy>,
    used: Vec<u64>,
}

const RUNS_AT_A_TIME: usize = 4096;

fn slab_limit() -> u64 {
    static LIMIT: OnceLock<u64> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        let mb = std::env::var("VICTORY_SEND_SLAB_MB").ok().and_then(|v| v.parse::<u64>().ok());
        mb.unwrap_or(1024).clamp(16, 1024) << 20
    })
}

/// Takes what `dirty` sends up out of the CPU sides.
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)]) -> Option<Own> {
    let began = std::time::Instant::now();
    pass(host)?;
    let limit = slab_limit();
    let mut used = Vec::new();
    let mut copies = Vec::with_capacity(dirty.len());
    let mut pair_plan = Vec::new();
    let mut word_count = 0u64;
    let as_words = |&(a, b): &(usize, usize)| short(a, b - a);
    for (shadow, ranges) in dirty {
        let mut copy = Copy::default();
        for &(from, end) in ranges.iter().filter(|r| !as_words(r)) {
            let mut at = from;
            while at < end {
                let bytes = (end - at).min(limit as usize);
                copy.runs.push((at, reserve(&mut used, bytes as u64, limit), bytes));
                at += bytes;
            }
        }
        let from = shadow.card_data() as usize;
        for chunk in ranges.chunks(RUNS_AT_A_TIME) {
            let words: usize = chunk.iter().filter(|r| as_words(r)).map(|r| (r.1 - r.0) / 4).sum();
            if words == 0 {
                continue;
            }
            let at = reserve(&mut used, words as u64 * 8, limit);
            match copy.pairs.last_mut() {
                Some((last, count)) if last.slab == at.slab
                    && last.offset + u64::from(*count) * 8 == at.offset =>
                {
                    *count += words as u32;
                }
                _ => copy.pairs.push((at, words as u32)),
            }
            word_count += words as u64;
            pair_plan.push((from, chunk, at));
        }
        copies.push(copy);
    }
    if used.is_empty() {
        return None;
    }
    // Allocate before taking any bytes. If a buffer cannot be obtained,
    // the caller retains its existing shared-buffer submission path.
    let mut buffers = Vec::with_capacity(used.len());
    for &bytes in &used {
        if let Some(buffer) = memory(host, bytes) {
            buffers.push(buffer);
        } else {
            for buffer in buffers {
                give_back(buffer);
            }
            return None;
        }
    }
    let address = |at: At| buffers[at.slab].data + at.offset as usize;
    let mut moves = Vec::new();
    for ((shadow, _), copy) in dirty.iter().zip(&copies) {
        let from = shadow.card_data() as usize;
        moves.extend(copy.runs.iter().map(|&(a, to, n)| (from + a, address(to), n)));
    }
    let work: Vec<_> = pair_plan.into_iter().map(|(from, ranges, at)| (from, ranges, address(at))).collect();
    let one = |i: usize| {
        let (from, ranges, to) = work[i];
        let mut to = to as *mut [u32; 2];
        for &(a, b) in ranges.iter().filter(|r| as_words(r)) {
            for offset in (a..b).step_by(4) {
                // SAFETY: inside the copy's mapping (its CPU side, which
                // the thread that asked, and waits, alone writes in these
                // ranges) and inside the memory, which has room for every
                // pair, a piece of work's behind the last one's.
                unsafe {
                    let word = ((from + offset) as *const u32).read_unaligned();
                    to.write([offset as u32, word]);
                    to = to.add(1);
                }
            }
        }
    };
    crate::land::each_under(work.len(), &one);
    STATS[0].fetch_add(moves.iter().map(|m| m.2 as u64).sum(), Ordering::Relaxed);
    STATS[1].fetch_add(moves.len() as u64, Ordering::Relaxed);
    STATS[2].fetch_add(word_count, Ordering::Relaxed);
    crate::shadow::copy_all(moves);
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some(Own { memory: buffers, copies, used })
}

impl Own {
    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those with a "before" are
    /// left readable by compute shaders.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
        looked: impl Fn(&Shadow) -> bool,
        from: Option<&ID3D12Resource>,
    ) {
        // (With `crate::host::upq`: a copy of the memory in the card's.)
        let source = |slab: usize| from.unwrap_or(&self.memory[slab].buffer);
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        // Multiple chunks of a reserved arena share one underlying `ID3D12Resource`,
        // so track transitions per unique resource pointer to avoid duplicate barriers.
        let mut by_buf: Vec<(*mut std::ffi::c_void, &ID3D12Resource, bool, bool, bool)> = Vec::new();
        for ((shadow, _), copy) in dirty.iter().zip(&self.copies) {
            let card_off = shadow.card_offset();
            for &(a, from, n) in &copy.runs {
                // SAFETY: the caller's; live buffers, ranges inside them.
                unsafe { list.CopyBufferRegion(&shadow.buffer, card_off + a as u64, source(from.slab), from.offset, n as u64) };
            }
            let has_dest = looked(shadow) || !copy.runs.is_empty();
            let has_pairs = !copy.pairs.is_empty();
            let hashed = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some())
                && (!copy.runs.is_empty() || has_pairs);
            let raw = shadow.buffer.as_raw();
            if let Some(entry) = by_buf.iter_mut().find(|e| e.0 == raw) {
                entry.2 |= has_dest;
                entry.3 |= has_pairs;
                entry.4 |= hashed;
            } else {
                by_buf.push((raw, &shadow.buffer, has_dest, has_pairs, hashed));
            }
        }
        let (mut first, mut last) = (Vec::new(), Vec::new());
        for &(_, buffer, has_dest, has_pairs, hashed) in &by_buf {
            let mut state = has_dest.then_some(dest);
            if has_pairs {
                if let Some(was) = state {
                    first.push(transition(buffer, was, write));
                }
                state = Some(write);
            }
            if let Some(was) = state
                && (hashed || has_pairs)
            {
                last.push(transition(buffer, was, read));
            }
        }
        // SAFETY: the caller's; live objects.
        unsafe {
            if !first.is_empty() {
                list.ResourceBarrier(&first);
            }
            if let Some(pass) = pass(host)
                && self.copies.iter().any(|c| !c.pairs.is_empty())
            {
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                for ((shadow, _), copy) in dirty.iter().zip(&self.copies).filter(|(_, c)| !c.pairs.is_empty()) {
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer.GetGPUVirtualAddress() + shadow.card_offset());
                    const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                    for &(at, words) in &copy.pairs {
                        list.SetComputeRootShaderResourceView(1, source(at.slab).GetGPUVirtualAddress());
                        let mut done = 0;
                        while done < words {
                            let n = (words - done).min(MOST);
                            let constants = [at.offset as u32 + done * 8, n];
                            list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                            list.Dispatch(n.div_ceil(64), 1, 1);
                            done += n;
                        }
                    }
                }
            }
            if !last.is_empty() {
                list.ResourceBarrier(&last);
            }
        }
    }

    /// The memory and the bytes of it used.
    pub(super) fn source(&self) -> Option<(&ID3D12Resource, u64)> {
        (self.memory.len() == 1).then(|| (&self.memory[0].buffer, self.used[0]))
    }

    /// The memory, to be kept until the submission has run.
    pub(super) fn memory(self) -> Vec<Memory> {
        self.memory
    }
}


#[cfg(test)]
#[test]
fn send_slabs_align_and_roll_over() {
    let mut slabs = Vec::new();
    let a = reserve(&mut slabs, 17, 64);
    let b = reserve(&mut slabs, 31, 64);
    let c = reserve(&mut slabs, 1, 64);
    assert_eq!([(a.slab, a.offset), (b.slab, b.offset), (c.slab, c.offset)], [(0, 0), (0, 32), (1, 0)]);
    assert_eq!(slabs, [64, 16]);
}
