//! Host pipelines are made by workers, not by the title thread that first
//! records a draw with them. Translating a shader and the host driver's
//! compile take from milliseconds to seconds each (structurisation of the
//! biggest compute programs ~0.4 s, some driver compiles 3.4 s), and
//! the title's first world frame wants over 1,200 new pipelines: made
//! on its recording threads, that frame took more than 30 s and the
//! title's GPU watchdog ended the run (decision 0007, "Pipelines made off
//! the title's threads").
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is.
//!
//! The default budget is half a second per title frame. A pass the title
//! runs only once and whose pipeline takes longer is lost.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queue_state: AtomicU8,
    made: OnceLock<Option<HostPipeline>>,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw or dispatch has requested it yet.
    key: String,
    used: AtomicBool,
    /// Its shaders' container bytes: the smaller first when several are requested.
    cost: usize,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        let mut key = blake3::Hasher::new();
        for s in &shaders {
            key.update(s.stage.as_bytes());
            key.update(s.hash.as_bytes());
        }
        key.update(graphics.as_ref().map(|g| g.describe()).unwrap_or_default().as_bytes());
        let cost = shaders.iter().map(|s| s.size()).sum();
        // Pipelines that do nothing while rays find nothing are never made
        // (justr4mzi 44ffef6): no driver compile for them at all.
        let made = OnceLock::new();
        if let Some(why) = left_out(&shaders) {
            let _ = made.set(None);
            tracing::info!(?shaders, why, "a pipeline left out");
        }
        Pending {
            shaders,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            made,
            key: key.finalize().to_hex()[..32].to_owned(),
            used: AtomicBool::new(false),
            cost,
        }
    }

    fn make(&self) {
        self.made.get_or_init(|| {
            // `VICTORY_SKIP_PIPELINES` with `VICTORY_SKIP_MAKE=1`: those are
            // not even made (the driver never compiles them).
            #[cfg(feature = "diagnostics")]
            if std::env::var_os("VICTORY_SKIP_MAKE").is_some_and(|v| v == "1")
                && self.shaders.iter().any(|s| super::skip_hashes().contains(&s.hash))
            {
                return None;
            }
            // `VICTORY_MAKE_LOG=1`: each make's start and end with its thread,
            // to name the shader whose compile the driver's compiler dies in
            // (`igc64.dll+0x7c6020` on a pipelines thread).
            let log = std::env::var_os("VICTORY_MAKE_LOG").is_some_and(|v| v == "1");
            let thread = std::thread::current().name().unwrap_or("").to_owned();
            if log {
                tracing::info!(thread, shaders = ?self.shaders, "make start");
            }
            let made = HostPipeline::new(&self.shaders, self.graphics.as_deref());
            if log {
                tracing::info!(thread, ok = made.is_some(), "make end");
            }
            made
        });
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads.
fn wait_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_PIPELINE_WAIT_MS")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(500);
        tracing::info!(millis, "host pipeline wait budget per frame");
        Duration::from_millis(millis)
    })
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    // A still-pending pipeline was requested by the title too. Prewarm it
    // on the next launch, even if this run never got to use it.
    if !p.used.load(Ordering::Relaxed) && !p.used.swap(true, Ordering::Relaxed) {
        super::library::note_used(&p.key);
    }
    if p.made.get().is_none() {
        start(p, REQUESTED);
        let frame = crate::frame::current();
        // A dispatch waits for its compute pipeline, capped, instead of being
        // dropped after the frame's budget: a compute pass keeps state from
        // frame to frame (a lighting map, the exposure), which a run that
        // drops it never gets back (Biskwit 0b6c0e4: the main character's
        // head without face or ponytail in 3 cold launches of 3).
        if !(is_compute(p) && compute_first() && wait_compute(p, frame)) {
            wait(p, frame);
        }
        if p.made.get().is_none() {
            INCOMPLETE.fetch_add(1, Ordering::Relaxed);
        }
    }
    p.made.get()?.as_ref()
}

/// Requests since the last [`take_incomplete`] for a pipeline still being
/// made when its wait ran out: what they draw is missing from the frame.
static INCOMPLETE: AtomicU64 = AtomicU64::new(0);

/// [`INCOMPLETE`], taken (once a frame, at its present).
pub(crate) fn take_incomplete() -> u64 {
    INCOMPLETE.swap(0, Ordering::Relaxed)
}

/// Makes `p` on this thread if it is not made yet (waiting for a worker
/// that is making it); whether it has a host pipeline.
pub(crate) fn now(p: &Arc<Pending>) -> bool {
    p.make();
    p.made.get().is_some_and(|made| made.is_some())
}

/// At the title's creation of a pipeline: starts it at once if an earlier
/// run drew with it (during loading, so the world's first frames find it).
pub(crate) fn early(p: &Arc<Pending>) {
    if !p.shaders.is_empty() && super::library::wanted_early(&p.key) {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        start(p, EARLY);
    }
}

/// Whether the frame's budget is one for all threads together: a thread
/// that waits takes what is left of it and gives back what it did not
/// use. Counted only when a wait had ended, the budget was one per thread:
/// each of the title's five recording threads began its first wait of a
/// frame with nothing counted yet and waited the whole half second, 2.5 s
/// of waiting in every frame in which pipelines were being made (runs
/// 34-49: "2504 ms waiting for pipelines" in each such frame).
/// On by default; `VICTORY_PIPELINE_WAIT_SHARED=0` counts as before.
fn shared_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT_SHARED").is_none_or(|v| v != "0"))
}

/// Waits for `p` while frame `frame` has budget left.
fn wait(p: &Pending, frame: u64) {
    let budget = wait_budget();
    if budget.is_zero() {
        return;
    }
    // The frame the budget belongs to, and what was waited of it (or is
    // taken by a thread waiting now).
    static SPENT: Mutex<(u64, Duration)> = Mutex::new((u64::MAX, Duration::ZERO));
    let shared = shared_budget();
    let left = {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        if spent.0 != frame {
            *spent = (frame, Duration::ZERO);
        }
        let left = budget.saturating_sub(spent.1);
        if shared {
            spent.1 += left;
        }
        left
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
    }
    drop(held);
    let waited = started.elapsed().min(left);
    {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        // A frame that began meanwhile has its own budget.
        if spent.0 == frame {
            if shared {
                spent.1 = spent.1.saturating_sub(left - waited);
            } else {
                spent.1 += waited;
            }
        }
    }
    crate::framelog::add(crate::framelog::T::PipelineWaitUs, started.elapsed().as_micros() as u64);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::PipelineWaitUs,
        started.elapsed().as_micros() as u64,
    );
}

const NOT_QUEUED: u8 = 0;
const EARLY: u8 = 1;
const REQUESTED: u8 = 2;
const MAKING: u8 = 3;

struct Queue {
    early: VecDeque<Arc<Pending>>,
    requested: VecDeque<Arc<Pending>>,
}

impl Queue {
    const fn new() -> Self {
        Self {
            early: VecDeque::new(),
            requested: VecDeque::new(),
        }
    }

    /// Queues an unrequested pipeline or promotes one queued at creation.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        if priority == REQUESTED {
            self.requested.push_back(p.clone());
        } else {
            self.early.push_back(p.clone());
        }
        Some(prev == NOT_QUEUED)
    }

    fn pop(&mut self) -> Option<Arc<Pending>> {
        // Requested ones, the smallest first: the world's first frames request some 2,000
        // pipelines, and the screen passes (tone mapping, composition: small programs)
        // waited behind big world programs that take seconds each on an Iris Xe, so the
        // frame stayed black for minutes while the world was drawn (run cap11: 1,600 of
        // 5,000 draws and dispatches of a frame dropped). `VICTORY_PIPELINE_FIFO=1`: in
        // request order, as before.
        let requested = if fifo() {
            self.requested.pop_front()
        } else {
            let at = self.requested.iter().enumerate().min_by_key(|(_, p)| p.cost).map(|(i, _)| i);
            at.and_then(|i| self.requested.remove(i))
        };
        let p = requested.or_else(|| {
            // An early entry can have been promoted and claimed already.
            std::iter::from_fn(|| self.early.pop_front())
                .find(|p| p.queue_state.load(Ordering::Relaxed) == EARLY)
        })?;
        p.queue_state.store(MAKING, Ordering::Relaxed);
        Some(p)
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());

/// `VICTORY_PIPELINE_FIFO=1`: requested pipelines made in request order.
fn fifo() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_FIFO").is_some_and(|v| v == "1"))
}
static AVAILABLE: Condvar = Condvar::new();

/// Start or promote work for a draw without waiting behind the entire early
/// list. Queue changes and worker claims happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    if p.queue_state.load(Ordering::Relaxed) >= priority {
        return;
    }
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            p.make();
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(new) = queue.push(p, priority) {
        if new {
            PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        }
        AVAILABLE.notify_one();
    }
}

fn next() -> Arc<Pending> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if let Some(p) = queue.pop() {
            return p;
        }
        queue = AVAILABLE.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

/// Starts the workers on first use: a quarter of the logical processors, 2
/// to 8 (`VICTORY_PIPELINE_WORKERS=<n>` sets it). Each make of one of the
/// title's big compute programs holds about 280 MB in the driver's compiler
/// for some 20 s on an Iris Xe; with half the processors (6 there) up to
/// six ran at once, and the device was lost twice with five of them
/// running (runs lz2, lz3).
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = false;
        let workers = std::env::var("VICTORY_PIPELINE_WORKERS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(2, |n| (n.get() / 4).clamp(2, 8)));
        for i in 0..workers {
            let spawned = std::thread::Builder::new()
                .name(format!("victory-pipelines-{i}"))
                // The translator recurses deep on big programs (ljm-233 8028b50).
                .stack_size(16 << 20)
                .spawn(|| {
                    // Below the title's own threads (loading, recording),
                    // and the streaming one, which is below normal itself
                    // (`VICTORY_PIPELINE_LOWEST=0`: level with it, as before).
                    let lowest = std::env::var_os("VICTORY_PIPELINE_LOWEST").is_none_or(|v| v != "0");
                    // SAFETY: a plain call on our own thread.
                    unsafe {
                        use windows::Win32::System::Threading::*;
                        let priority = if lowest { THREAD_PRIORITY_LOWEST } else { THREAD_PRIORITY_BELOW_NORMAL };
                        let _ = SetThreadPriority(GetCurrentThread(), priority);
                    }
                    loop {
                        next().make();
                        if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
                            drained();
                        } else {
                            super::library::save(false);
                        }
                    }
                });
            if let Err(e) = spawned {
                tracing::warn!(error = %e, "no pipeline worker");
            } else {
                running = true;
            }
        }
        running
    })
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (at most every 20 s).
fn drained() {
    use super::library::{EARLY, LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            "host pipelines all made"
        );
    }
    super::library::save(false);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        assert!(ready(&p).is_none());
        assert_ne!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }

    #[test]
    fn pending_pipeline_is_recorded_for_the_next_launch() {
        let mut p = Pending::new(Vec::new(), None);
        p.key = "pending-pipeline-test".to_owned();
        // Simulate a worker that has taken the job but cannot finish it yet.
        p.queue_state.store(MAKING, Ordering::Relaxed);
        let p = Arc::new(p);

        assert!(!super::super::library::wanted_early(&p.key));
        assert!(ready(&p).is_none());
        assert!(p.made.get().is_none());
        assert!(super::super::library::wanted_early(&p.key));
    }

    #[test]
    fn draws_promote_early_pipelines_without_claiming_them_twice() {
        let earlier = Arc::new(Pending::new(Vec::new(), None));
        let promoted = Arc::new(Pending::new(Vec::new(), None));
        let requested = Arc::new(Pending::new(Vec::new(), None));
        let mut queue = Queue::new();

        assert_eq!(queue.push(&earlier, EARLY), Some(true));
        assert_eq!(queue.push(&promoted, EARLY), Some(true));
        assert_eq!(queue.push(&requested, REQUESTED), Some(true));
        assert_eq!(queue.push(&promoted, REQUESTED), Some(false));
        assert_eq!(queue.push(&promoted, REQUESTED), None);

        assert!(Arc::ptr_eq(&queue.pop().unwrap(), &requested));
        assert!(Arc::ptr_eq(&queue.pop().unwrap(), &promoted));
        assert_eq!(queue.push(&promoted, REQUESTED), None);
        assert!(Arc::ptr_eq(&queue.pop().unwrap(), &earlier));
        assert!(queue.pop().is_none());
    }
}

/// Whether dispatches wait for their compute pipelines ([`wait_compute`];
/// `VICTORY_COMPUTE_FIRST=0`: they share the frame's budget, as before).
fn compute_first() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMPUTE_FIRST").is_none_or(|v| v != "0"))
}

fn is_compute(p: &Pending) -> bool {
    matches!(&p.shaders[..], [s] if s.stage == "compute")
}

/// How long a dispatch waits for its pipeline, and all of a title frame's
/// such waits (`VICTORY_COMPUTE_WAIT=<ms per pipeline>,<ms per frame>`;
/// 5,000 and 15,000: the title's watchdog is 30 s).
fn compute_wait() -> (Duration, Duration) {
    static WAIT: OnceLock<(Duration, Duration)> = OnceLock::new();
    *WAIT.get_or_init(|| {
        let value = std::env::var("VICTORY_COMPUTE_WAIT").unwrap_or_default();
        let mut parts = value.split(',').map(|v| v.trim().parse::<u64>().ok());
        let per = parts.next().flatten().unwrap_or(5000);
        let frame = parts.next().flatten().unwrap_or(15_000);
        (Duration::from_millis(per), Duration::from_millis(frame))
    })
}

/// Waits for compute pipeline `p` within [`compute_wait`]; false when the
/// frame's share is spent (then the usual budget applies).
fn wait_compute(p: &Pending, frame: u64) -> bool {
    static SPENT: Mutex<(u64, Duration, u32, u32)> = Mutex::new((u64::MAX, Duration::ZERO, 0, 0));
    let (per, cap) = compute_wait();
    let left = {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        if spent.0 != frame {
            if spent.1 >= Duration::from_secs(1) {
                tracing::info!(
                    frame = spent.0,
                    ms = spent.1.as_millis() as u64,
                    pipelines = spent.2,
                    not_in_time = spent.3,
                    "dispatches waited for their compute pipelines"
                );
            }
            *spent = (frame, Duration::ZERO, 0, 0);
        }
        per.min(cap.saturating_sub(spent.1))
    };
    if left.is_zero() {
        return false;
    }
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
    }
    drop(held);
    let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
    if spent.0 == frame {
        spent.1 += started.elapsed();
        spent.2 += 1;
        spent.3 += u32::from(p.made.get().is_none());
    }
    true
}

/// Whether a pipeline animates or draws hair strands, by its programs' names
/// (Belobug 6bca461, the hair's own programs only). On the Iris Xe the strands
/// came out as a band of lines across half the screen (runs pf94-pf102): no
/// hair is drawn instead, until `VICTORY_HAIR=1`.
fn hair_strands(shaders: &[Arc<Shader>]) -> bool {
    static RUN: OnceLock<u8> = OnceLock::new();
    // 0: none of them; 1 (`VICTORY_HAIR=1`): all; 2 (`draw`): the strands drawn but
    // not simulated (a bisection: which half breaks them on the Iris Xe).
    let run = *RUN.get_or_init(|| match std::env::var("VICTORY_HAIR").as_deref() {
        Ok("1") => 1,
        Ok("draw") => 2,
        _ => 0,
    });
    const SIMULATION: [&[u8]; 8] = [
        b"CS_InitSimBuffer",
        b"CS_PreSkinSim",
        b"CS_SolvePer",
        b"CS_WavePerSpline",
        b"CS_EstimateStartPosition",
        b"CS_CachePrev",
        b"CS_RestoreSimVelocity",
        b"CS_UpdatePosePosition",
    ];
    // `VICTORY_HAIR_SKIP=<name>,<name>...`: with `VICTORY_HAIR=1`, the programs named
    // (a part of a name is enough) are still left out, for bisecting without a rebuild.
    static SKIP: OnceLock<Vec<String>> = OnceLock::new();
    let skip = SKIP.get_or_init(|| {
        std::env::var("VICTORY_HAIR_SKIP")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .collect()
    });
    if run == 1 && !skip.is_empty() {
        return shaders
            .iter()
            .any(|s| skip.iter().any(|n| s.container.windows(n.len()).any(|w| w == n.as_bytes())));
    }
    if run == 1 {
        return false;
    }
    if run == 2 {
        return shaders
            .iter()
            .any(|s| SIMULATION.iter().any(|n| s.container.windows(n.len()).any(|w| w == *n)));
    }
    const NAMES: [&[u8]; 14] = [
        b"InterpolateStrand",
        b"HairStrand",
        b"CS_VisHair",
        b"PS_Smh",
        b"CS_InitSimBuffer",
        b"CS_PreSkinSim",
        b"CS_SolvePer",
        b"CS_WavePerSpline",
        b"CS_EstimateStartPosition",
        b"CS_CachePrev",
        b"CS_RestoreSimVelocity",
        b"CS_UpdatePosePosition",
        b"CS_GenerateAccessories",
        b"CSGenerateHair",
    ];
    shaders
        .iter()
        .any(|s| NAMES.iter().any(|n| s.container.windows(n.len()).any(|w| w == *n)))
}

/// Why a pipeline with these shaders is not made, if it is not (justr4mzi
/// 44ffef6). With `VICTORY_RT_MISS` (the default here: no ray-tracing
/// structures are built) the title's ray-tracing programs have nothing to
/// do, and each costs the Iris Xe's driver tens of seconds to compile: they
/// held the queue for minutes at the world's first frame.
fn left_out(shaders: &[Arc<Shader>]) -> Option<&'static str> {
    let on = |name: &str| std::env::var_os(name).is_some_and(|v| v == "1");
    static FLAGS: OnceLock<(bool, bool, bool)> = OnceLock::new();
    let (resolve, passes, rays) = *FLAGS.get_or_init(|| {
        let builder = on("VICTORY_BVH_BUILDER");
        (on("VICTORY_RT_RESOLVE") || builder, on("VICTORY_BVH_PASSES") || builder, on("VICTORY_ACTIVATE_RAYS"))
    });
    let named = |name: &[u8]| {
        shaders
            .iter()
            .any(|s| s.stage == "compute" && s.container.windows(name.len()).any(|w| w == name))
    };
    if !resolve && named(b"CS_RaytracingResolve") {
        // The shading of what rays hit: about 1,000 programs, bound at the
        // world's first frame (`VICTORY_RT_RESOLVE=1` makes them).
        Some("shades ray-tracing hits; rays find nothing")
    } else if !passes && (named(b"CSComputeSkinning") || named(b"CS_ScreenProbes_TraceRays") && named(b"_BVH_")) {
        // Feeds or walks the ray-tracing structures, which are not built
        // (`VICTORY_BVH_PASSES=1`).
        Some("feeds or walks ray-tracing structures, which are not built")
    } else if !rays && named(b"CS_ScreenProbes_ActivateRays") {
        // 66,501 instructions; 85 s of AMD's compiler (`VICTORY_ACTIVATE_RAYS=1`).
        Some("activates rays that find nothing; too dear to compile")
    } else if hair_strands(shaders) {
        Some("animates or draws hair strands (VICTORY_HAIR=1 makes them)")
    } else {
        None
    }
}
