//! vehtest: can an exception handler edit 256-bit YMM state?
//!
//! The loader's existing handler emulates unsupported instructions by editing
//! the thread's CONTEXT, but it only touches the low 128 bits of each vector
//! register (`FltSave.XmmRegisters`). Emulating AVX2 needs the upper halves
//! too, which live in the context's extended-state (XSTATE) area. Microsoft's
//! documentation does not say whether an exception handler receives that
//! area, so this program tests it.
//!
//! The test runs a tiny routine (our own bytes) that loads two 256-bit values,
//! executes `vpaddd ymm0, ymm1, ymm2` (an AVX2 instruction, which an Ivy
//! Bridge CPU rejects with STATUS_ILLEGAL_INSTRUCTION), then stores ymm0.
//! The handler computes the sum itself, writes it into the context, and steps
//! over the instruction. The program compares the stored result with the
//! expected one and prints a verdict.
//!
//! On a CPU that has AVX2 the instruction simply runs and no exception
//! occurs; the program says so.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::SeqCst};

use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, GetXStateFeaturesMask, LocateXStateFeature, SetXStateFeaturesMask,
    EXCEPTION_POINTERS,
};
use windows_sys::Win32::System::Memory::{
    VirtualAlloc, MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE,
};

const STATUS_ILLEGAL_INSTRUCTION: u32 = 0xC000_001D;
/// CONTEXT_AMD64 | 0x40
const CONTEXT_XSTATE: u32 = 0x0010_0040;
/// XSTATE_AVX (feature id) and its bit in the feature mask.
const XSTATE_AVX: u32 = 2;
const XSTATE_MASK_AVX: u64 = 1 << XSTATE_AVX;

static CODE: AtomicUsize = AtomicUsize::new(0);
static HITS: AtomicU32 = AtomicU32::new(0);
static CTX_HAD_XSTATE_FLAG: AtomicU32 = AtomicU32::new(0);
static MASK_OK: AtomicU32 = AtomicU32::new(0);
static MASK_BEFORE: AtomicU64 = AtomicU64::new(0);
static LOCATED: AtomicU32 = AtomicU32::new(0);
static AREA_LEN: AtomicU32 = AtomicU32::new(0);

unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    let record = &*(*info).ExceptionRecord;
    let ctx = (*info).ContextRecord;
    if record.ExceptionCode as u32 != STATUS_ILLEGAL_INSTRUCTION {
        return 0; // EXCEPTION_CONTINUE_SEARCH
    }
    let at = CODE.load(SeqCst);
    // The faulting vpaddd is 9 bytes into the routine.
    if (*ctx).Rip as usize != at + 9 {
        return 0;
    }
    HITS.fetch_add(1, SeqCst);
    CTX_HAD_XSTATE_FLAG.store(
        ((*ctx).ContextFlags & CONTEXT_XSTATE == CONTEXT_XSTATE) as u32,
        SeqCst,
    );

    let mut mask = 0u64;
    let ok = GetXStateFeaturesMask(ctx, &mut mask);
    MASK_OK.store((ok != 0) as u32, SeqCst);
    MASK_BEFORE.store(mask, SeqCst);

    let mut len = 0u32;
    let hi = LocateXStateFeature(ctx, XSTATE_AVX, &mut len) as *mut [u8; 16];
    AREA_LEN.store(len, SeqCst);
    let xmm = &mut (*ctx).Anonymous.FltSave.XmmRegisters;

    // Read ymm1 and ymm2: low halves from the legacy area, high halves from
    // the AVX area (zero if that state is still in its initial state).
    let upper_valid = !hi.is_null() && mask & XSTATE_MASK_AVX != 0;
    LOCATED.store(!hi.is_null() as u32, SeqCst);
    let lane = |lo: u64, hi64: u64| -> [u32; 4] {
        [
            lo as u32,
            (lo >> 32) as u32,
            hi64 as u32,
            (hi64 >> 32) as u32,
        ]
    };
    let upper = |n: usize| -> [u32; 4] {
        if upper_valid {
            let b = *hi.add(n);
            [
                u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
                u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
                u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
            ]
        } else {
            [0; 4]
        }
    };
    let lo1 = lane(xmm[1].Low, xmm[1].High as u64);
    let lo2 = lane(xmm[2].Low, xmm[2].High as u64);
    let hi1 = upper(1);
    let hi2 = upper(2);
    let sum = |a: [u32; 4], b: [u32; 4]| -> [u32; 4] {
        [
            a[0].wrapping_add(b[0]),
            a[1].wrapping_add(b[1]),
            a[2].wrapping_add(b[2]),
            a[3].wrapping_add(b[3]),
        ]
    };
    let lo = sum(lo1, lo2);
    let up = sum(hi1, hi2);

    // Write ymm0: low half into the legacy area, high half into the AVX area.
    xmm[0].Low = lo[0] as u64 | (lo[1] as u64) << 32;
    xmm[0].High = (lo[2] as u64 | (lo[3] as u64) << 32) as i64;
    if !hi.is_null() {
        let mut bytes = [0u8; 16];
        for (i, v) in up.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        *hi = bytes;
        SetXStateFeaturesMask(ctx, mask | XSTATE_MASK_AVX);
    }

    (*ctx).Rip += 4; // step over the 4-byte vpaddd
    -1 // EXCEPTION_CONTINUE_EXECUTION
}

fn main() {
    // mov-free routine, called as f(rcx = input, rdx = output):
    //   vmovdqu ymm1, [rcx]          C5 FE 6F 09
    //   vmovdqu ymm2, [rcx+0x20]     C5 FE 6F 51 20
    //   vpaddd  ymm0, ymm1, ymm2     C5 F5 FE C2      (AVX2: faults on Ivy Bridge)
    //   vmovdqu [rdx], ymm0          C5 FE 7F 02
    //   ret                          C3
    let code: [u8; 18] = [
        0xC5, 0xFE, 0x6F, 0x09, 0xC5, 0xFE, 0x6F, 0x51, 0x20, 0xC5, 0xF5, 0xFE, 0xC2, 0xC5, 0xFE,
        0x7F, 0x02, 0xC3,
    ];
    let input: [u32; 16] = [
        0x0000_0001,
        0x1000_0002,
        0x2000_0003,
        0x3000_0004,
        0x4000_0005,
        0x5000_0006,
        0x6000_0007,
        0x7000_0008,
        0x0000_0100,
        0x0100_0200,
        0x0200_0300,
        0x0300_0400,
        0xFFFF_FFFF,
        0xF000_0000,
        0xE000_0000,
        0xD000_0000,
    ];
    let expected: Vec<u32> = (0..8)
        .map(|i| input[i].wrapping_add(input[8 + i]))
        .collect();
    let mut out = [0u32; 8];

    unsafe {
        let mem = VirtualAlloc(
            std::ptr::null(),
            4096,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_EXECUTE_READWRITE,
        ) as *mut u8;
        if mem.is_null() {
            println!("could not allocate executable memory");
            return;
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), mem, code.len());
        CODE.store(mem as usize, SeqCst);
        AddVectoredExceptionHandler(1, Some(handler));
        let f: extern "system" fn(*const u32, *mut u32) =
            std::mem::transmute::<*mut c_void, _>(mem as *mut c_void);
        f(input.as_ptr(), out.as_mut_ptr());
    }

    println!("== vehtest ==");
    let hits = HITS.load(SeqCst);
    println!("illegal-instruction exceptions handled : {hits}");
    if hits == 0 {
        println!("The vpaddd ymm ran natively: this CPU has AVX2, so the handler was not tested.");
        println!("(Run this on the i7-3770 to get the answer we need.)");
        return;
    }
    println!(
        "context had the XSTATE flag set        : {}",
        CTX_HAD_XSTATE_FLAG.load(SeqCst) != 0
    );
    println!(
        "GetXStateFeaturesMask succeeded        : {}  (mask {:#x})",
        MASK_OK.load(SeqCst) != 0,
        MASK_BEFORE.load(SeqCst)
    );
    println!(
        "LocateXStateFeature found the AVX area : {}  (length {} bytes)",
        LOCATED.load(SeqCst) != 0,
        AREA_LEN.load(SeqCst)
    );
    println!("expected result : {expected:08x?}");
    println!("actual result   : {out:08x?}");
    let low_ok = out[..4] == expected[..4];
    let high_ok = out[4..] == expected[4..];
    match (low_ok, high_ok) {
        (true, true) => println!(
            "VERDICT: PASS. A handler can read and write 256-bit YMM state. Trap-and-emulate can edit registers directly."
        ),
        (true, false) => println!(
            "VERDICT: PARTIAL. The low 128 bits were edited, the high 128 bits were not. Use the redirect-to-stub design."
        ),
        _ => println!(
            "VERDICT: FAIL. The handler's edits did not reach the registers. Use the redirect-to-stub design."
        ),
    }
}
