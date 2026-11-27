//! Memory-bound work of a submission, done on several threads: its refreshes' copies
//! and the compares of its copy-backs.
//!
//! Bringing host copies of title memory up to date is a memory copy, and
//! one thread copies far below what the memory can move: on an RTX 5070 Ti
//! host (DDR5), the world's ~8,800 scattered 64 KiB pages per frame
//! (550 MB) took 60 ms on one thread, 43 on two and 37 on four, where the
//! memory is saturated. A submission's refreshes ([`queued`]) queue their
//! copies, and [`run`] copies them on a few workers with the submitting
//! thread; it returns once all are done, so what follows sees them all.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// A copy of title memory into host memory: destination, source, bytes.
pub(crate) type Piece = (usize, usize, usize);

thread_local! {
    static QUEUE: RefCell<Option<Vec<Piece>>> = const { RefCell::new(None) };
}

/// Runs `f`; the copies [`copy`] is asked for on this thread meanwhile are
/// not made but returned, for [`run`].
pub(crate) fn queued<R>(f: impl FnOnce() -> R) -> (R, Vec<Piece>) {
    let outer = QUEUE.with(|q| q.replace(Some(Vec::new())));
    let result = f();
    let pieces = QUEUE.with(|q| q.replace(outer)).unwrap_or_default();
    (result, pieces)
}

/// Copies `len` bytes of title memory at `src` into host memory at `dst`
/// ([`crate::host::copy_mapped`]), or queues the copy inside [`queued`]
/// (returns whether it did). The caller must not read the destination
/// before [`run`] then.
pub(crate) fn copy(dst: *mut u8, src: *const u8, len: usize) -> bool {
    let piece = (dst as usize, src as usize, len);
    let queued = QUEUE.with(|q| q.borrow_mut().as_mut().map(|q| q.push(piece)).is_some());
    if !queued {
        crate::host::copy_mapped(dst, src, len, false);
    }
    queued
}

/// Copies are cut to this size, so that one big copy is shared too.
const PIECE: usize = 1 << 20;
/// Below this many bytes in all, one thread copies (waking the workers
/// costs tens of microseconds; 4 MiB take about 0.4 ms).
const PARALLEL_FROM: usize = 4 << 20;
/// Workers besides the submitting thread: four threads saturated the
/// memory above, eight gained 2%.
const WORKERS: usize = 3;

/// Tests: every copy on the calling thread (to compare with the workers).
#[cfg(test)]
pub(crate) static SERIAL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn serial() -> bool {
    #[cfg(test)]
    return SERIAL.load(Ordering::Relaxed);
    #[cfg(not(test))]
    false
}

/// Tests: the submitting thread leaves every piece to the workers, and the
/// pieces they copied.
#[cfg(test)]
static WORKERS_ALONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(test)]
static WORKER_PIECES: AtomicUsize = AtomicUsize::new(0);

fn caller_helps() -> bool {
    #[cfg(test)]
    return !WORKERS_ALONE.load(Ordering::Relaxed);
    #[cfg(not(test))]
    true
}

/// Makes the copies [`queued`] returned, on several threads where they are
/// many bytes; returns once all are made.
pub(crate) fn run(pieces: Vec<Piece>) {
    let total: usize = pieces.iter().map(|p| p.2).sum();
    if total < PARALLEL_FROM || serial() {
        for (dst, src, len) in pieces {
            crate::host::copy_mapped(dst as *mut u8, src as *const u8, len, false);
        }
        return;
    }
    let mut cut = Vec::with_capacity(pieces.len() + total / PIECE);
    for (dst, src, len) in pieces {
        let mut at = 0;
        while at < len {
            let n = (len - at).min(PIECE);
            cut.push((dst + at, src + at, n));
            at += n;
        }
    }
    parallel(cut.len(), total, &|i| {
        let (dst, src, len) = cut[i];
        crate::host::copy_mapped(dst as *mut u8, src as *const u8, len, false);
    });
}

/// Runs `task(0)` to `task(n - 1)`, each once, on the workers and the
/// calling thread when the job moves or reads `bytes` of memory in all (at
/// least [`PARALLEL_FROM`]: waking the workers costs tens of microseconds),
/// else on the calling thread; returns once every index has run. The
/// indices are taken in no particular order, by whichever thread is free,
/// so `task` must do for each what it may do beside the others. The
/// refresh copies ([`run`]) and the copy-back's compares
/// (`crate::shadow::scan_ranges`) share these threads. A panic in `task` is
/// raised again here.
pub(crate) fn parallel(n: usize, bytes: usize, task: &(dyn Fn(usize) + Sync)) {
    let pool = (n > 1 && bytes >= PARALLEL_FROM && !serial())
        .then(pool)
        .flatten();
    match pool {
        Some(pool) => pool.run(n, task),
        None => (0..n).for_each(task),
    }
}

/// One [`parallel`] job: the indices of `task`, taken by whichever thread
/// is free.
struct Job {
    /// `task` of [`parallel`], its lifetime erased: [`Pool::run`] returns
    /// only when every index has run, and a thread takes no index (so
    /// calls nothing) after the last, so it is never used after `parallel`
    /// returns.
    task: *const (dyn Fn(usize) + Sync + 'static),
    n: usize,
    next: AtomicUsize,
    done: AtomicUsize,
    panicked: AtomicBool,
}

// SAFETY: `task` is `Sync` and outlives every use (see its field).
unsafe impl Send for Job {}
// SAFETY: as above.
unsafe impl Sync for Job {}

impl Job {
    /// Runs indices until none are left to take (`worker`: on a worker).
    #[cfg_attr(not(test), allow(unused_variables))]
    fn work(&self, worker: bool) {
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= self.n {
                return;
            }
            // SAFETY: see `task`: `i < n`, so the job is not over.
            let task = unsafe { &*self.task };
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| task(i))).is_err() {
                self.panicked.store(true, Ordering::Relaxed);
            }
            #[cfg(test)]
            if worker {
                WORKER_PIECES.fetch_add(1, Ordering::Relaxed);
            }
            self.done.fetch_add(1, Ordering::Release);
        }
    }
}

struct Pool {
    /// The current job and its number (workers take each job once).
    job: Mutex<(u64, Option<Arc<Job>>)>,
    wake: Condvar,
    /// Signalled as workers finish their part of a job.
    finished: Condvar,
    /// One run at a time.
    running: Mutex<()>,
}

impl Pool {
    fn run(&self, n: usize, task: &(dyn Fn(usize) + Sync)) {
        let _one = self.running.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: only the lifetime changes; `Job::task` says why that holds.
        let task: *const (dyn Fn(usize) + Sync + 'static) = unsafe { std::mem::transmute(task) };
        let job = Arc::new(Job {
            task,
            n,
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
        });
        {
            let mut slot = self.job.lock().unwrap_or_else(|e| e.into_inner());
            slot.0 += 1;
            slot.1 = Some(job.clone());
        }
        self.wake.notify_all();
        if caller_helps() {
            job.work(false);
        }
        let mut slot = self.job.lock().unwrap_or_else(|e| e.into_inner());
        while job.done.load(Ordering::Acquire) < n {
            slot = self.finished.wait(slot).unwrap_or_else(|e| e.into_inner());
        }
        slot.1 = None;
        drop(slot);
        assert!(
            !job.panicked.load(Ordering::Relaxed),
            "a task of the copy pool panicked"
        );
    }

    fn worker(&self) {
        let mut seen = 0;
        loop {
            let job = {
                let mut slot = self.job.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if slot.0 != seen
                        && let Some(job) = &slot.1
                    {
                        seen = slot.0;
                        break job.clone();
                    }
                    slot = self.wake.wait(slot).unwrap_or_else(|e| e.into_inner());
                }
            };
            job.work(true);
            // Under the lock, so the waiting thread cannot miss it.
            let _slot = self.job.lock().unwrap_or_else(|e| e.into_inner());
            self.finished.notify_all();
        }
    }
}

/// The workers, started on first use (None where threads cannot start).
fn pool() -> Option<&'static Pool> {
    static POOL: OnceLock<Option<&'static Pool>> = OnceLock::new();
    *POOL.get_or_init(|| {
        let pool: &'static Pool = Box::leak(Box::new(Pool {
            job: Mutex::new((0, None)),
            wake: Condvar::new(),
            finished: Condvar::new(),
            running: Mutex::new(()),
        }));
        let started = (0..WORKERS)
            .filter(|i| {
                std::thread::Builder::new()
                    .name(format!("victory refresh {i}"))
                    .spawn(move || pool.worker())
                    .is_ok()
            })
            .count();
        (started > 0).then_some(pool)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Past the threshold the workers copy: with the submitting thread
    /// leaving them every piece, they copy all of a run's pieces, and every
    /// byte lands where it belongs.
    #[test]
    fn the_workers_take_the_pieces_past_the_threshold() {
        let len = 8 << 20;
        let src: Vec<u8> = (0..len).map(|i| (i * 13 + i / 65536) as u8).collect();
        let mut dst = vec![0u8; len];
        let (s, d) = (src.as_ptr(), dst.as_mut_ptr());
        // 128 pieces of 64 KiB, in another order than in memory.
        let ((), pieces) = queued(|| {
            for k in 0..128usize {
                let at = (k * 37 % 128) * (64 << 10);
                // SAFETY: (both) inside the two buffers.
                copy(unsafe { d.add(at) }, unsafe { s.add(at) }, 64 << 10);
            }
        });
        assert!(pool().is_some(), "workers started");
        WORKERS_ALONE.store(true, Ordering::Relaxed);
        let before = WORKER_PIECES.load(Ordering::Relaxed);
        run(pieces);
        let copied = WORKER_PIECES.load(Ordering::Relaxed) - before;
        WORKERS_ALONE.store(false, Ordering::Relaxed);
        // At least: runs of other tests meanwhile count too.
        assert!(copied >= 128, "pieces the workers copied: {copied}");
        assert!(dst == src, "every byte where it belongs");
    }

    /// Queued copies are made by `run`, on the workers past the threshold,
    /// one big copy cut into pieces too, each byte where it belongs.
    #[test]
    fn queued_copies_are_made_on_the_workers() {
        let len = 24 << 20;
        let src: Vec<u8> = (0..len).map(|i| (i * 7 + i / 4096) as u8).collect();
        let mut dst = vec![0u8; len];
        let (s, d) = (src.as_ptr(), dst.as_mut_ptr());
        // Scattered 64 KiB pieces, then one 8 MiB copy.
        let ((), pieces) = queued(|| {
            for k in 0..128usize {
                let at = (k * 37 % 256) * (64 << 10);
                // SAFETY: (both) inside the two buffers.
                copy(unsafe { d.add(at) }, unsafe { s.add(at) }, 64 << 10);
            }
            // SAFETY: inside the two buffers.
            copy(
                unsafe { d.add(16 << 20) },
                unsafe { s.add(16 << 20) },
                8 << 20,
            );
        });
        assert_eq!(pieces.len(), 129, "queued, not made");
        assert!(dst.iter().all(|&b| b == 0));
        run(pieces);
        let mut want = vec![0u8; len];
        for k in 0..128usize {
            let at = (k * 37 % 256) * (64 << 10);
            want[at..at + (64 << 10)].copy_from_slice(&src[at..at + (64 << 10)]);
        }
        want[16 << 20..].copy_from_slice(&src[16 << 20..]);
        assert!(dst == want, "every byte where it belongs");
        // Outside `queued`, a copy is made at once.
        copy(d, s, 16);
        assert_eq!(dst[..16], src[..16]);
        // Again, to reuse the workers.
        // SAFETY: (both) inside the two buffers.
        let (at, from) = unsafe { (d.add(1 << 20), s.add(1 << 20)) };
        let (_, pieces) = queued(|| copy(at, from, 6 << 20));
        dst[1 << 20..7 << 20].fill(0);
        run(pieces);
        assert!(dst[1 << 20..7 << 20] == src[1 << 20..7 << 20]);
    }

    /// `parallel` runs each index once, on the workers past the threshold
    /// and on the calling thread below it, and raises a task's panic.
    #[test]
    fn parallel_runs_each_index_once() {
        let hits: Vec<AtomicUsize> = (0..1000).map(|_| AtomicUsize::new(0)).collect();
        parallel(hits.len(), PARALLEL_FROM, &|i| {
            hits[i].fetch_add(1, Ordering::Relaxed);
        });
        assert!(
            hits.iter().all(|h| h.load(Ordering::Relaxed) == 1),
            "each index once"
        );
        let me = std::thread::current().id();
        parallel(8, PARALLEL_FROM - 1, &|_| {
            assert_eq!(std::thread::current().id(), me)
        });
        let panicked = std::panic::catch_unwind(|| {
            parallel(64, PARALLEL_FROM, &|i| assert!(i != 33, "task 33"));
        });
        assert!(panicked.is_err(), "the panic reaches the caller");
        // The pool is still there for the next job.
        let sum = AtomicUsize::new(0);
        parallel(100, PARALLEL_FROM, &|i| {
            sum.fetch_add(i, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 4950);
    }
}
