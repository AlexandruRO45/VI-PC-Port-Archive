// Adapted from Northstar-AMD 6966791.
//! `VICTORY_BACK_READS=1` (a measurement, item 3 of the copy-back work in
//! `notes/Debug switches.md`): how much of what shaders wrote, copied back
//! into title memory, the CPU ever touches before it is copied back again.
//!
//! Each 4 KiB page a copy-back writes gets the guard flag. The first access
//! to it afterwards raises a guard fault, which the handler here takes (it
//! runs ahead of the layer's own): the page's bytes copied back since it
//! was guarded are put down to whoever touched it, by the code that did:
//! our own copies (`crate::safecopy`: mostly the next copy-back writing the
//! page again, before anyone read it), another module (named in the line),
//! and so on. The fault clears the flag, so the access goes on. Pages
//! nobody touches stay guarded; at each line those whose flag something
//! else cleared (a change of protection) are counted as lost.
//!
//! Costs a protection change per run of pages copied back and a fault per
//! page touched, so frame times with it are not the game's. Kernel calls
//! that read a guarded page fail as on a guard page.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

const PAGE: usize = 4096;

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BACK_READS").is_some_and(|v| v == "1"))
}

/// Who touched a guarded page.
#[derive(Clone, Copy)]
enum By {
    /// Our own copies (`crate::safecopy`).
    Ours = 0,
    /// Code of a loaded module, the base in [`State::modules`].
    Module = 1,
    /// Code outside every loaded module (generated code, stubs).
    Elsewhere = 2,
}

struct State {
    /// Guarded pages: bytes copied back into each since it was guarded.
    pending: HashMap<usize, u64>,
    /// Bytes touched since the last line, by module base: (read, written).
    modules: HashMap<usize, (u64, u64)>,
    /// Every page ever guarded here: a guard fault on one is ours to take
    /// even when its bytes were already put down (a race with a re-guard).
    armed: std::collections::HashSet<usize>,
    /// Pages our own copies read: guarded again at the next chance, their
    /// bytes still waiting for whoever touches them next.
    rearm: Vec<usize>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Since the last line: bytes copied back, bytes touched [by][read, write],
/// pages touched, bytes lost, pages a guard could not be put on.
static BACK: AtomicU64 = AtomicU64::new(0);
static TOUCHED: [[AtomicU64; 2]; 3] = [const { [const { AtomicU64::new(0) }; 2] }; 3];
static PAGES_TOUCHED: AtomicU64 = AtomicU64::new(0);
static LOST: AtomicU64 = AtomicU64::new(0);
static UNGUARDED: AtomicU64 = AtomicU64::new(0);
/// Guard faults on pages guarded here once, with nothing pending.
static UNCLAIMED: AtomicU64 = AtomicU64::new(0);
/// The same over the run: copied back, touched by others than us, by us, lost.
static RUN: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// A copy-back wrote `bytes` within `[at, at + len)` of title memory: its
/// pages are guarded (those already guarded are left so) and the bytes put
/// down to them, spread over the stretch.
pub(crate) fn wrote(at: usize, len: usize, bytes: u64) {
    if len == 0 || !on() {
        return;
    }
    if !install() {
        return;
    }
    BACK.fetch_add(bytes, Ordering::Relaxed);
    RUN[0].fetch_add(bytes, Ordering::Relaxed);
    let mut fresh = Vec::new();
    {
        let mut s = state();
        let s = s.get_or_insert_with(|| State {
            pending: HashMap::new(),
            modules: HashMap::new(),
            armed: std::collections::HashSet::new(),
            rearm: Vec::new(),
        });
        for page in std::mem::take(&mut s.rearm) {
            if s.pending.contains_key(&page) {
                fresh.push(page);
            }
        }
        let mut a = at;
        while a < at + len {
            let page = a / PAGE;
            let n = (PAGE - a % PAGE).min(at + len - a);
            let e = s.pending.entry(page).or_insert(u64::MAX);
            if *e == u64::MAX {
                *e = 0;
                fresh.push(page);
                s.armed.insert(page);
            }
            *e += bytes * n as u64 / len as u64;
            a += n;
        }
    }
    // Guard the new pages, run by run, keeping each region's protection.
    fresh.sort_unstable();
    fresh.dedup();
    let mut i = 0;
    while i < fresh.len() {
        let mut j = i + 1;
        while j < fresh.len() && fresh[j] == fresh[j - 1] + 1 {
            j += 1;
        }
        guard(fresh[i] * PAGE, (j - i) * PAGE);
        i = j;
    }
}

fn guard(at: usize, len: usize) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualProtect, VirtualQuery,
    };
    let mut a = at;
    while a < at + len {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own process.
        if unsafe { VirtualQuery(a as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let end = (info.BaseAddress as usize + info.RegionSize).min(at + len);
        let p = info.Protect;
        if p & PAGE_GUARD != 0 {
            // Guarded already (a page our copies read, queued twice): left so.
        } else if info.State == MEM_COMMIT && p != PAGE_NOACCESS && p != 0 {
            let mut old = 0;
            // SAFETY: committed title memory, its protection kept with the
            // guard flag added.
            let done = unsafe { VirtualProtect(a as *const _, end - a, p | PAGE_GUARD, &mut old) } != 0;
            if done && old != p {
                // Something changed the protection between the look and the
                // change: its protection stands, these pages are not ours.
                // SAFETY: as above.
                unsafe { VirtualProtect(a as *const _, end - a, old, &mut old) };
                forget(a, end);
            } else if !done {
                forget(a, end);
            }
        } else {
            forget(a, end);
        }
        a = end;
    }
}

fn forget(from: usize, to: usize) {
    let mut s = state();
    if let Some(s) = s.as_mut() {
        for page in from / PAGE..to.div_ceil(PAGE) {
            if s.pending.remove(&page).is_some() {
                UNGUARDED.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

fn install() -> bool {
    use windows_sys::Win32::Foundation::{NTSTATUS, STATUS_GUARD_PAGE_VIOLATION};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleHandleExW,
    };
    unsafe extern "system" fn on_guard(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        if r.ExceptionCode != STATUS_GUARD_PAGE_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let write = (r.ExceptionInformation[0] == 1) as usize;
        let page = r.ExceptionInformation[1] / PAGE;
        let code = r.ExceptionAddress as usize;
        let (by, base) = if crate::safecopy::failing_exit(code).is_some() {
            (By::Ours, 0)
        } else {
            let mut module = std::ptr::null_mut();
            // SAFETY: a lookup by address, no reference taken.
            let found = unsafe {
                GetModuleHandleExW(
                    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                    code as *const u16,
                    &mut module,
                )
            } != 0;
            if found { (By::Module, module as usize) } else { (By::Elsewhere, 0) }
        };
        let mut s = state();
        let Some(s) = s.as_mut() else {
            return EXCEPTION_CONTINUE_SEARCH;
        };
        if matches!(by, By::Ours) && write == 0 && s.pending.contains_key(&page) {
            // Our own copies looking (a snapshot, a compare): not a use of
            // the bytes. Guarded again later; the bytes wait.
            s.rearm.push(page);
            TOUCHED[By::Ours as usize][0].fetch_add(PAGE as u64, Ordering::Relaxed);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        let Some(bytes) = s.pending.remove(&page) else {
            if s.armed.contains(&page) {
                UNCLAIMED.fetch_add(1, Ordering::Relaxed);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            return EXCEPTION_CONTINUE_SEARCH;
        };
        // The fault cleared the flag: the access goes on as it was.
        TOUCHED[by as usize][write].fetch_add(bytes, Ordering::Relaxed);
        PAGES_TOUCHED.fetch_add(1, Ordering::Relaxed);
        RUN[if matches!(by, By::Ours) { 2 } else { 1 }].fetch_add(bytes, Ordering::Relaxed);
        if matches!(by, By::Module) {
            let m = s.modules.entry(base).or_insert((0, 0));
            if write == 1 {
                m.1 += bytes;
            } else {
                m.0 += bytes;
            }
        }
        EXCEPTION_CONTINUE_EXECUTION
    }
    static INSTALLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *INSTALLED.get_or_init(|| {
        // The layer's own handler first (`crate::watch`), so this one, added
        // after it at the front, runs ahead of it.
        if crate::safecopy::on() {
            crate::watch::install();
        }
        // SAFETY: the handler touches only this module's state.
        let installed = !unsafe { AddVectoredExceptionHandler(1, Some(on_guard)) }.is_null();
        if installed {
            tracing::info!("VICTORY_BACK_READS: pages copied back are guarded to see what the CPU touches");
        } else {
            tracing::warn!("VICTORY_BACK_READS: could not install the guard handler");
        }
        installed
    })
}

/// The frame-rate line's part: per frame, since the last line.
pub(crate) fn line(frames: f64) {
    use windows_sys::Win32::System::LibraryLoader::GetModuleFileNameW;
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, PAGE_GUARD, VirtualQuery};
    if !on() {
        return;
    }
    // Pages whose flag something else cleared without a touch.
    let (pending_pages, pending_bytes, modules) = {
        let mut s = state();
        let Some(s) = s.as_mut() else {
            return;
        };
        let mut lost = Vec::new();
        for &page in s.pending.keys() {
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a query of our own process.
            let known = unsafe { VirtualQuery((page * PAGE) as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } != 0;
            if !known || info.Protect & PAGE_GUARD == 0 {
                lost.push(page);
            }
        }
        for page in lost {
            if let Some(b) = s.pending.remove(&page) {
                LOST.fetch_add(b, Ordering::Relaxed);
                RUN[3].fetch_add(b, Ordering::Relaxed);
            }
        }
        let mut modules: Vec<(usize, (u64, u64))> = s.modules.drain().collect();
        modules.sort_by_key(|m| std::cmp::Reverse(m.1.0 + m.1.1));
        modules.truncate(4);
        (s.pending.len(), s.pending.values().sum::<u64>(), modules)
    };
    let mb = |v: u64| v as f64 / frames / (1 << 20) as f64;
    let t = |by: By, w: usize| TOUCHED[by as usize][w].swap(0, Ordering::Relaxed);
    let (ours_r, ours_w) = (t(By::Ours, 0), t(By::Ours, 1));
    let (mod_r, mod_w) = (t(By::Module, 0), t(By::Module, 1));
    let (else_r, else_w) = (t(By::Elsewhere, 0), t(By::Elsewhere, 1));
    let names: Vec<String> = modules
        .iter()
        .map(|&(base, (r, w))| {
            let mut name = [0u16; 260];
            // SAFETY: a module handle the loader gave, a buffer of its size.
            let n = unsafe { GetModuleFileNameW(base as _, name.as_mut_ptr(), name.len() as u32) } as usize;
            let path = String::from_utf16_lossy(&name[..n]);
            let file = path.rsplit('\\').next().unwrap_or("?").to_string();
            format!("{file} {:.2}r/{:.2}w", mb(r), mb(w))
        })
        .collect();
    let run = RUN.each_ref().map(|r| r.load(Ordering::Relaxed) as f64 / (1 << 20) as f64);
    tracing::info!(
        target: "victory_gpu::portwatch",
        "copied back and then touched, per frame (VICTORY_BACK_READS): {:.2} MB copied back; our copies looked at {:.2} MB of \
         pages (guarded again) and wrote {:.2} MB first, by modules' code {:.2} / {:.2} MB [{}], by code outside \
         modules {:.2} / {:.2} MB; {:.0} pages touched; guard lost {:.2} MB, {:.0} pages not guardable, {:.0} faults unclaimed; {} pages ({:.1} MB) \
         untouched so far. Over the run: {:.0} MB copied back, {:.0} MB touched by others, {:.0} MB by our copies, {:.0} MB lost",
        mb(BACK.swap(0, Ordering::Relaxed)),
        mb(ours_r),
        mb(ours_w),
        mb(mod_r),
        mb(mod_w),
        names.join(", "),
        mb(else_r),
        mb(else_w),
        PAGES_TOUCHED.swap(0, Ordering::Relaxed) as f64 / frames,
        mb(LOST.swap(0, Ordering::Relaxed)),
        UNGUARDED.swap(0, Ordering::Relaxed) as f64 / frames,
        UNCLAIMED.swap(0, Ordering::Relaxed) as f64 / frames,
        pending_pages,
        pending_bytes as f64 / (1 << 20) as f64,
        run[0],
        run[1],
        run[2],
        run[3],
    );
}
