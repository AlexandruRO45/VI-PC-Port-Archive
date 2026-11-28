//! Debugging aid: `VICTORY_PROBES=<rva>[:<hits>],...` (hex rva) puts an
//! `int3` at each title+rva and, the first `hits` times (default 3) any
//! thread reaches it, prints the thread, rcx/rdx/r8/r9 and the unwound
//! stack to stderr, then carries on (the original byte is put back for one
//! single-stepped instruction, then the `int3` again). Finds who calls a
//! function, or whether something runs at all; probes go on instruction
//! starts only.
//!
//! `VICTORY_RETWATCH=<rva>,...`: on the first hit of each of these probes
//! (put them on function entries; they are probes too), a hardware data
//! breakpoint watches that call's return address slot on that thread; the
//! write that changes it (a stack buffer overrun) is reported with its
//! stack.

use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::Foundation::{EXCEPTION_BREAKPOINT, EXCEPTION_SINGLE_STEP};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_POINTERS, FlushInstructionCache,
};
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentThreadId, GetCurrentThreadStackLimits,
};

use crate::crash::{MAX_FRAMES, locate, unwind_into};

const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
const TRAP_FLAG: u32 = 0x100;

struct Probe {
    rva: usize,
    original: u8,
    left: u32,
    retwatch: bool,
}

static PROBES: OnceLock<Mutex<HashMap<usize, Probe>>> = OnceLock::new();

thread_local! {
    /// A probe this thread stepped over, to re-arm on the single step.
    static REARM: Cell<usize> = const { Cell::new(0) };
}

/// Reads `VICTORY_PROBES` and arms the probes in the title image
/// `base..base + size`.
pub fn arm_probes(base: usize, size: usize) {
    let list = std::env::var("VICTORY_PROBES").unwrap_or_default();
    if list.is_empty() && std::env::var_os("VICTORY_RETWATCH").is_none() {
        return;
    }
    let watch: Vec<usize> = std::env::var("VICTORY_RETWATCH")
        .unwrap_or_default()
        .split(',')
        .filter_map(|r| usize::from_str_radix(r.trim().trim_start_matches("0x"), 16).ok())
        .collect();
    let list = format!(
        "{list},{}",
        watch.iter().map(|r| format!("{r:x}:1")).collect::<Vec<_>>().join(",")
    );
    let mut probes = HashMap::new();
    for item in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let (rva, hits) = item.split_once(':').unwrap_or((item, "3"));
        let Ok(rva) = usize::from_str_radix(rva.trim_start_matches("0x"), 16) else {
            continue;
        };
        if rva >= size {
            continue;
        }
        let address = base + rva;
        // SAFETY: inside the mapped image, checked above.
        let original = unsafe { (address as *const u8).read_volatile() };
        probes.insert(
            address,
            Probe { rva, original, left: hits.parse().unwrap_or(3), retwatch: watch.contains(&rva) },
        );
    }
    let _ = PROBES.set(Mutex::new(HashMap::new()));
    // SAFETY: registers a first-in-line handler that lives for the process.
    unsafe { AddVectoredExceptionHandler(1, Some(handler)) };
    let mut table = PROBES.get().unwrap().lock().unwrap();
    for (&address, probe) in &probes {
        write_code(address, 0xCC);
        eprintln!("VIctory: probe armed at title+{:#x}", probe.rva);
    }
    table.extend(probes);
}

fn write_code(address: usize, byte: u8) {
    let mut old = 0;
    // SAFETY: one byte of the title's code, made writable for the store.
    unsafe {
        VirtualProtect(address as *const c_void, 1, PAGE_EXECUTE_READWRITE, &mut old);
        (address as *mut u8).write_volatile(byte);
        VirtualProtect(address as *const c_void, 1, old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), address as *const c_void, 1);
    }
}

unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    // SAFETY: the system passes valid exception pointers.
    let (record, context) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
    let Some(probes) = PROBES.get() else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    match record.ExceptionCode {
        EXCEPTION_SINGLE_STEP if context.Dr6 & 1 != 0 && context.Dr7 & 1 != 0 => {
            // The watched return address slot was written.
            let slot = context.Dr0 as usize;
            // SAFETY: a slot of this thread's stack, watched while in use.
            let value = unsafe { (slot as *const u64).read() };
            let (mut low, mut high) = (0, 0);
            // SAFETY: plain out-parameters.
            unsafe { GetCurrentThreadStackLimits(&mut low, &mut high) };
            let mut frames = Vec::with_capacity(MAX_FRAMES);
            unwind_into(*context, low, high, &mut frames);
            let mut text = format!(
                "VIctory: return address slot {slot:#x} written ({value:#x}) by {}
",
                locate(context.Rip as usize)
            );
            for (i, f) in frames.iter().enumerate() {
                text += &format!("  #{i:<2} {}
", locate(*f as usize));
            }
            eprint!("{text}");
            context.Dr7 = 0;
            context.Dr6 = 0;
            EXCEPTION_CONTINUE_EXECUTION
        }
        EXCEPTION_SINGLE_STEP => {
            let address = REARM.with(|r| r.replace(0));
            if address == 0 {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            let table = probes.lock().unwrap();
            if table.get(&address).is_some_and(|p| p.left > 0) {
                write_code(address, 0xCC);
            }
            context.EFlags &= !TRAP_FLAG;
            EXCEPTION_CONTINUE_EXECUTION
        }
        EXCEPTION_BREAKPOINT => {
            let address = record.ExceptionAddress as usize;
            let mut table = probes.lock().unwrap();
            let Some(probe) = table.get_mut(&address) else {
                return EXCEPTION_CONTINUE_SEARCH;
            };
            probe.left = probe.left.saturating_sub(1);
            let (rva, original, left, retwatch) = (probe.rva, probe.original, probe.left, probe.retwatch);
            drop(table);
            let (mut low, mut high) = (0, 0);
            // SAFETY: plain out-parameters.
            unsafe { GetCurrentThreadStackLimits(&mut low, &mut high) };
            let mut frames = Vec::with_capacity(MAX_FRAMES);
            unwind_into(*context, low, high, &mut frames);
            let mut text = format!(
                "VIctory: probe title+{rva:#x} hit, thread {} rcx {:#x} rdx {:#x} r8 {:#x} r9 {:#x} ({left} more)\n",
                // SAFETY: no preconditions.
                unsafe { GetCurrentThreadId() },
                context.Rcx,
                context.Rdx,
                context.R8,
                context.R9,
            );
            for (i, f) in frames.iter().enumerate().skip(1) {
                text += &format!("  #{i:<2} {}\n", locate(*f as usize));
            }
            eprint!("{text}");
            if retwatch {
                // At a function's first instruction the return address is
                // at rsp: break on writes of its 8 bytes (local DR0).
                context.Dr0 = context.Rsp;
                context.Dr7 = 1 | (0b01 << 16) | (0b10 << 18);
                eprintln!("VIctory: watching return address slot {:#x}", context.Rsp);
            }
            // Run the real instruction once, then re-arm on the single step.
            write_code(address, original);
            context.Rip = address as u64;
            if left > 0 {
                REARM.with(|r| r.set(address));
                context.EFlags |= TRAP_FLAG;
            }
            EXCEPTION_CONTINUE_EXECUTION
        }
        _ => EXCEPTION_CONTINUE_SEARCH,
    }
}
