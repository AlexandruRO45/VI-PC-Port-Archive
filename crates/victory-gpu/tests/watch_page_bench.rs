//! Synthetic benchmark: what the write-guard granularity costs and saves
//! (`VICTORY_WATCH_ADAPTIVE`, `crate::watch`), on the same writes.
//!
//! A frame of the title is modelled as writes into one large write-watched
//! region, then the refresh that follows: take the changed parts (which
//! guards them again) and copy the runs it returns, as a host copy of title
//! memory does at submission. Three write patterns, each run with three
//! guards:
//!
//! * patterns: `sparse` (K small writes at scattered offsets: the struct
//!   arrays and constants a title updates), `dense` (one sequential fill of a
//!   window, as a streamed buffer or a file read), `mixed` (the sparse
//!   writes in the lower half of the region and a sequential fill, moving
//!   from frame to frame, in the upper half);
//! * guards: `off` (64 KiB pages: the default), `fine` (4 KiB blocks always:
//!   the fixed 4 KiB baseline) and `adaptive` (`VICTORY_WATCH_ADAPTIVE=1`: pages
//!   start whole and are guarded in blocks where writes prove sparse).
//!
//! Per frame it reports `faults` (writes the guard handler took: the first
//! write to each guarded unit traps), `write_ms`, `take_ms` (finding the
//! changed units and guarding them again), `copy_ms` and `copied_kb` against
//! `written_kb`, and `total_ms`, their sum less nothing: what tracking cost the
//! frame, which is what the guards are compared by. Every frame also checks
//! that the runs cover every byte written.
//!
//! The guard is fixed per process, so the test starts one child process per
//! pattern and guard (this executable, `WATCH_BENCH_CHILD` set) and prints
//! their lines. Run (ignored in normal runs; no GPU needed; on an idle
//! machine, or the times mean nothing):
//!
//! ```text
//! cargo test --release -p victory-gpu --test watch_page_bench -- --ignored --nocapture
//! ```
//!
//! Environment: `WATCH_BENCH_PATTERNS` (`sparse,dense,mixed`),
//! `WATCH_BENCH_GUARDS` (`off,fine,adaptive`), `WATCH_BENCH_WRITES` (K, 2000),
//! `WATCH_BENCH_WRITE_BYTES` (S, 64), `WATCH_BENCH_REGION_MB` (128),
//! `WATCH_BENCH_FILL_MB` (the sequential window, 8), `WATCH_BENCH_FRAMES` (50
//! measured), `WATCH_BENCH_WARMUP` (15: the adaptive guard needs a few takes
//! to learn where writes are sparse).
#![cfg(windows)]

use std::process::Command;
use std::time::Instant;

use victory_gpu::watch_probe::{Probe, faults};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};

const MEM_WRITE_WATCH: u32 = 0x20_0000;
const PAGE: usize = 64 << 10;

fn env(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// A small deterministic generator (the writes' places must not change
/// between guards).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn alloc(len: usize, kind: u32) -> usize {
    // SAFETY: a fresh allocation, released at the end of the run.
    let p = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | kind, PAGE_READWRITE) } as usize;
    assert_ne!(p, 0, "allocation of {len} bytes failed");
    p
}

/// One frame's writes: (offset in the region, bytes).
fn frame_writes(pattern: &str, rng: &mut Rng, len: usize, writes: usize, size: usize, fill: usize) -> Vec<(usize, usize)> {
    let mut places = Vec::new();
    let mut sparse = |rng: &mut Rng, n: usize, span: usize| {
        for _ in 0..n {
            places.push(((rng.next() as usize % (span - size)) & !63, size));
        }
    };
    match pattern {
        "sparse" => sparse(rng, writes, len),
        "dense" => places.push((0, fill)),
        "mixed" => {
            sparse(rng, writes / 2, len / 2);
            // The window moves by whole pages from frame to frame.
            let room = (len / 2 - fill) / PAGE;
            places.push((len / 2 + (rng.next() as usize % room.max(1)) * PAGE, fill));
        }
        other => panic!("unknown pattern {other}"),
    }
    places
}

/// Runs the model with the guard this process was started with, and prints
/// one `RESULT` line.
fn child(pattern: &str) {
    let (writes, size) = (env("WATCH_BENCH_WRITES", 2000), env("WATCH_BENCH_WRITE_BYTES", 64));
    let (len, frames, warmup) = (env("WATCH_BENCH_REGION_MB", 128) << 20, env("WATCH_BENCH_FRAMES", 50), env("WATCH_BENCH_WARMUP", 15));
    let fill = env("WATCH_BENCH_FILL_MB", 8) << 20;
    let (region, plain, host) = (alloc(len, MEM_WRITE_WATCH), alloc(len, 0), alloc(len, 0));
    let probe = Probe::new(region, len).expect("a write-watched region is tracked");
    // Everything is changed at first: the copy of it all, not measured.
    for (a, b) in probe.take(region, region + len) {
        // SAFETY: inside both allocations (the runs are cut to the range).
        unsafe { std::ptr::copy_nonoverlapping(a as *const u8, host as *mut u8, b - a) };
    }
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut total = [0f64; 3];
    let (mut faults_sum, mut copied_sum, mut written_sum) = (0u64, 0usize, 0usize);
    for frame in 0..warmup + frames {
        let places = frame_writes(pattern, &mut rng, len, writes, size, fill);
        let write = |base: usize| {
            for (i, &(at, n)) in places.iter().enumerate() {
                // SAFETY: inside the allocation (`at + n` is below `len`).
                unsafe { std::ptr::write_bytes((base + at) as *mut u8, i as u8 | 1, n) };
            }
        };
        let before = faults();
        let started = Instant::now();
        write(region);
        let write_s = started.elapsed().as_secs_f64();
        let faulted = faults() - before;
        let started = Instant::now();
        let runs = probe.take(region, region + len);
        let take_s = started.elapsed().as_secs_f64();
        let started = Instant::now();
        let mut copied = 0;
        for &(a, b) in &runs {
            // SAFETY: inside both allocations (the runs are cut to the range).
            unsafe { std::ptr::copy_nonoverlapping(a as *const u8, (host + a - region) as *mut u8, b - a) };
            copied += b - a;
        }
        let copy_s = started.elapsed().as_secs_f64();
        // The copy holds what the title wrote: the runs cover every write.
        write(plain);
        for &(at, n) in &places {
            let covered = runs.iter().any(|&(a, b)| a <= region + at && region + at + n <= b);
            assert!(covered, "write at {at:#x} (+{n}) not in the runs");
            // SAFETY: inside the allocations.
            let (h, w) = unsafe {
                (std::slice::from_raw_parts((host + at) as *const u8, n), std::slice::from_raw_parts((plain + at) as *const u8, n))
            };
            assert_eq!(h, w, "the copy lacks the write at {at:#x}");
        }
        if frame >= warmup {
            for (t, v) in total.iter_mut().zip([write_s, take_s, copy_s]) {
                *t += v;
            }
            faults_sum += faulted as u64;
            copied_sum += copied;
            written_sum += places.iter().map(|p| p.1).sum::<usize>();
        }
    }
    let f = frames as f64;
    println!(
        "RESULT faults={:.0} write_ms={:.3} take_ms={:.3} copy_ms={:.3} total_ms={:.3} copied_kb={:.0} written_kb={:.0}",
        faults_sum as f64 / f,
        total[0] / f * 1e3,
        total[1] / f * 1e3,
        total[2] / f * 1e3,
        total.iter().sum::<f64>() / f * 1e3,
        copied_sum as f64 / f / 1024.0,
        written_sum as f64 / f / 1024.0,
    );
    drop(probe);
    for p in [region, plain, host] {
        // SAFETY: allocations of ours.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }
}

#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn watch_page_bench() {
    if let Ok(pattern) = std::env::var("WATCH_BENCH_CHILD") {
        return child(&pattern);
    }
    let list = |name: &str, default: &str| -> Vec<String> {
        std::env::var(name).unwrap_or_else(|_| default.into()).split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()
    };
    println!(
        "region={} MB, sparse: {} x {} B, dense: {} MB window, warmup={} frames={} (per frame)",
        env("WATCH_BENCH_REGION_MB", 128),
        env("WATCH_BENCH_WRITES", 2000),
        env("WATCH_BENCH_WRITE_BYTES", 64),
        env("WATCH_BENCH_FILL_MB", 8),
        env("WATCH_BENCH_WARMUP", 15),
        env("WATCH_BENCH_FRAMES", 50),
    );
    for pattern in list("WATCH_BENCH_PATTERNS", "sparse,dense,mixed") {
        for guard in list("WATCH_BENCH_GUARDS", "off,fine,adaptive") {
            let value = match guard.as_str() {
                "off" => "0",
                "fine" => "fine",
                "adaptive" => "1",
                other => panic!("unknown guard {other}"),
            };
            let out = Command::new(std::env::current_exe().expect("this executable"))
                .args(["--ignored", "--exact", "watch_page_bench", "--nocapture", "--test-threads=1"])
                .env("WATCH_BENCH_CHILD", &pattern)
                .env("VICTORY_WATCH_ADAPTIVE", value)
                .output()
                .expect("the child runs");
            let text = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success(), "{pattern}/{guard}: {text}{}", String::from_utf8_lossy(&out.stderr));
            // Libtest starts its own line ("test x ... ") before the child's.
            for line in text.lines().filter_map(|l| l.find("RESULT ").map(|i| &l[i + 7..])) {
                println!("{pattern:<7} {guard:<9} {line}");
            }
        }
    }
}
