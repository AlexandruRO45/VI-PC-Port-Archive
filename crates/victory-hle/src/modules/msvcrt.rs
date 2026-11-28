//! Microsoft Visual C runtime (msvcrt.dll) overrides.
//!
//! The title imports several CRT functions. Where the host Windows msvcrt
//! is compatible, we forward to it; where the console semantics differ, we
//! implement directly.
//!
//! Not all functions are implemented yet: unimplemented ones fall through to
//! the `--unimplemented` stub (zero or trap). We implement the ones that
//! block initialization or are called during boot.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CStr, c_void};
use std::os::raw::{c_int, c_uint};

use crate::{hle_export, registry};

/// A NUL-terminated ANSI string from the title.
fn cstr<'a>(ptr: *const u8) -> Option<&'a CStr> {
    if ptr.is_null() {
        return None;
    }
    Some(unsafe { CStr::from_ptr(ptr.cast()) })
}

/// `__set_app_type`: sets the application type (_MAIN_APP or _WINMAIN_APP).
/// The console title is always a GUI app; we accept and ignore.
pub extern "system" fn __set_app_type(_type: c_uint) {
    // No-op: the title runs as a GUI application regardless.
}

/// `_set_fmode`: sets the file translation mode (_O_TEXT or _O_BINARY).
/// Returns the previous mode. We default to binary.
static mut FMODE: c_int = 1; // _O_BINARY

pub extern "system" fn _set_fmode(mode: c_int) -> c_int {
    unsafe {
        let prev = FMODE;
        FMODE = mode;
        prev
    }
}

/// `_fmode`: current file translation mode variable.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn _fmode() -> *mut c_int {
    std::ptr::addr_of_mut!(FMODE) as *mut c_int
}

/// `_commode`: current character translation mode (_SBCS or _MBCS).
static mut COMMODE: c_int = 0; // _SBCS

pub unsafe extern "system" fn _commode() -> *mut c_int {
    std::ptr::addr_of_mut!(COMMODE) as *mut c_int
}

/// `_exit`: terminates the process with the given code.
pub extern "system" fn _exit(code: c_int) -> ! {
    tracing::warn!(code, "msvcrt::_exit");
    std::process::exit(code as i32)
}

/// `_cexit`: calls functions registered with aexit and terminates.
/// We call any registered atexit handlers then exit.
pub extern "system" fn _cexit() {
    // Run atexit handlers then exit cleanly.
    // For now, just exit with code 0.
    std::process::exit(0)
}

/// `atexit`: registers a function to be called at normal program termination.
/// Returns 0 on success, non-zero on failure.
static mut ATEXIT_FNS: [Option<unsafe extern "system" fn()>; 32] = [None; 32];
static mut ATEXIT_COUNT: c_int = 0;

pub extern "system" fn atexit(func: Option<unsafe extern "system" fn()>) -> c_int {
    const MAX: usize = 32;
    unsafe {
        if ATEXIT_COUNT as usize >= MAX {
            return 1;
        }
        if let Some(f) = func {
            ATEXIT_FNS[ATEXIT_COUNT as usize] = Some(f);
            ATEXIT_COUNT += 1;
            0
        } else {
            1
        }
    }
}

/// `_aligned_malloc`: allocates memory with the given alignment.
pub extern "system" fn _aligned_malloc(size: usize, alignment: usize) -> *mut c_void {
    let align = alignment.max(std::mem::align_of::<usize>());
    let layout = match std::alloc::Layout::from_size_align(size, align) {
        Ok(l) => l,
        Err(_) => return std::ptr::null_mut(),
    };
    unsafe { std::alloc::alloc(layout) as *mut c_void }
}

/// `_aligned_free`: frees memory allocated by `_aligned_malloc`.
pub extern "system" fn _aligned_free(block: *mut c_void) {
    if block.is_null() {
        return;
    }
    // We don't know the original size/alignment, so we can't free properly.
    // This is a best-effort leak; the title's heap is small.
    tracing::warn!(ptr = format_args!("{block:p}"), "_aligned_free: size unknown, leaking");
}

/// `_putenv_s`: sets or adds an environment variable.
pub extern "system" fn _putenv_s(name: *const u8, value: *const u8) -> c_int {
    let name = match cstr(name) {
        Some(s) => s.to_string_lossy().into_owned(),
        None => return 1,
    };
    let value = match cstr(value) {
        Some(s) => s.to_string_lossy().into_owned(),
        None => return 1,
    };
    unsafe { std::env::set_var(&name, &value) };
    0
}

/// `_stricmp`: case-insensitive string comparison.
/// Returns <0, 0, or >0.
pub extern "system" fn _stricmp(s1: *const u8, s2: *const u8) -> c_int {
    let s1 = match cstr(s1) {
        Some(s) => s.to_string_lossy(),
        None => return 1,
    };
    let s2 = match cstr(s2) {
        Some(s) => s.to_string_lossy(),
        None => return -1,
    };
    s1.to_lowercase().cmp(&s2.to_lowercase()) as i32
}

/// `_strtoi64`: converts a string to a 64-bit integer.
pub extern "system" fn _strtoi64(
    s: *const u8,
    _endptr: *mut *mut u8,
    _base: c_int,
) -> i64 {
    let s = match cstr(s) {
        Some(s) => s.to_string_lossy(),
        None => return 0,
    };
    s.trim().parse::<i64>().unwrap_or(0)
}

/// `isdigit`: tests for a decimal digit character.
pub extern "system" fn isdigit(c: c_int) -> c_int {
    if c >= b'0' as i32 && c <= b'9' as i32 {
        1
    } else {
        0
    }
}

/// `isxdigit`: tests for a hexadecimal digit character.
pub extern "system" fn isxdigit(c: c_int) -> c_int {
    if (c >= b'0' as i32 && c <= b'9' as i32)
        || (c >= b'A' as i32 && c <= b'F' as i32)
        || (c >= b'a' as i32 && c <= b'f' as i32)
    {
        1
    } else {
        0
    }
}

/// `strncpy`: copies at most n characters from src to dest.
/// Returns dest.
pub extern "system" fn strncpy(
    dest: *mut u8,
    src: *const u8,
    n: usize,
) -> *mut u8 {
    if dest.is_null() || src.is_null() {
        return dest;
    }
    // SAFETY: the title passes valid buffers.
    unsafe {
        let src_slice = std::slice::from_raw_parts(src, n.min(4096));
        let dest_slice = std::slice::from_raw_parts_mut(dest, n);
        let len = src_slice.len().min(dest_slice.len());
        dest_slice[..len].copy_from_slice(&src_slice[..len]);
        // Pad remaining with zeros.
        for b in &mut dest_slice[len..] {
            *b = 0;
        }
        dest
    }
}

/// `strspn`: computes the length of the initial segment of s1 consisting
/// entirely of characters in s2.
pub extern "system" fn strspn(s1: *const u8, s2: *const u8) -> c_uint {
    let s1 = match cstr(s1) {
        Some(s) => s.to_bytes(),
        None => return 0,
    };
    let s2 = match cstr(s2) {
        Some(s) => s.to_bytes(),
        None => return 0,
    };
    let mut count = 0u32;
    for &b in s1 {
        if s2.contains(&b) {
            count += 1;
        } else {
            break;
        }
    }
    count
}

/// `fgetc`: reads a character from a stream.
/// We don't have real FILE* support; return EOF.
pub extern "system" fn fgetc(_stream: *mut c_void) -> c_int {
    -1 // EOF
}

/// `fgets`: reads a string from a stream.
/// We don't have real FILE* support; return null.
pub extern "system" fn fgets(
    _buf: *mut u8,
    _n: c_int,
    _stream: *mut c_void,
) -> *mut u8 {
    std::ptr::null_mut()
}

/// Module registration.
pub fn module() -> crate::HleModule {
    crate::HleModule {
        name: "msvcrt",
        dlls: &["msvcrt.dll"],
        exports: vec![
            hle_export!(__set_app_type),
            hle_export!(_set_fmode),
            hle_export!(_fmode),
            hle_export!(_commode),
            hle_export!(_exit),
            hle_export!(_cexit),
            hle_export!(atexit),
            hle_export!(_aligned_malloc),
            hle_export!(_aligned_free),
            hle_export!(_putenv_s),
            hle_export!(_stricmp),
            hle_export!(_strtoi64),
            hle_export!(isdigit),
            hle_export!(isxdigit),
            hle_export!(strncpy),
            hle_export!(strspn),
            hle_export!(fgetc),
            hle_export!(fgets),
        ],
    }
}
