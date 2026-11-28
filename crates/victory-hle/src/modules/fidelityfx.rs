//! `amd_fidelityfx_loader_xbox.dll`: AMD FidelityFX API (FSR 3.1 style:
//! `ffxCreateContext`, `ffxQuery`, `ffxDispatch`, `ffxDestroyContext`).
//!
//! The title needs an upscaler on Series S: answering "no
//! provider" left its output black. Here contexts exist, queries answer a
//! 1:1 ratio (render size = display size, FSR's "native AA"), and an upscale
//! dispatch copies the color input to the output through the title's own
//! command list (`CopyResource`), so no upscaling is ever needed.
//!
//! History: stub DLLs once placed in the title's folder cleared a structure
//! larger than the title's and overwrote a return address (jump to 0).
#![allow(non_snake_case)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::{HleModule, hle_export};

/// `ffxReturnCode_t` values.
const RETURN_OK: u32 = 0;
const RETURN_ERROR_UNKNOWN_DESCTYPE: u32 = 2;
const RETURN_ERROR_PARAMETER: u32 = 6;

/// Descriptor types (`ffx_upscale.h`).
const DISPATCH_UPSCALE: u64 = 0x0001_0001;
const QUERY_UPSCALE_RATIO: u64 = 0x0001_0002;
const QUERY_RENDER_RESOLUTION: u64 = 0x0001_0003;
const QUERY_JITTER_PHASE_COUNT: u64 = 0x0001_0004;
const QUERY_JITTER_OFFSET: u64 = 0x0001_0005;

/// `ffxApiHeader`.
#[repr(C)]
struct Header {
    kind: u64,
    next: *const Header,
}

/// `FfxApiResource`: the resource, its description, its state.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Resource {
    resource: *mut c_void,
    kind: u32,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    mips: u32,
    flags: u32,
    usage: u32,
    state: u32,
}

/// `ffxDispatchDescUpscale`, up to the sizes.
#[repr(C)]
struct DispatchUpscale {
    header: Header,
    command_list: *mut c_void,
    color: Resource,
    depth: Resource,
    motion_vectors: Resource,
    exposure: Resource,
    reactive: Resource,
    transparency: Resource,
    output: Resource,
    jitter: [f32; 2],
    motion_scale: [f32; 2],
    render_size: [u32; 2],
    upscale_size: [u32; 2],
}

/// A context: nothing to keep, but distinct non-null handles.
static CONTEXTS: AtomicU32 = AtomicU32::new(0);

fn log_once(what: &'static str, kind: u64) {
    static SEEN: std::sync::Mutex<Vec<(&str, u64)>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap();
    if !seen.contains(&(what, kind)) {
        seen.push((what, kind));
        tracing::info!(kind = format_args!("{kind:#x}"), "{what}");
    }
}

/// `ffxCreateContext(ffxContext* context, desc, allocation callbacks)`.
pub extern "system" fn ffxCreateContext(
    context: *mut *mut c_void,
    desc: *const Header,
    _callbacks: *const c_void,
) -> u32 {
    if context.is_null() || desc.is_null() {
        return RETURN_ERROR_PARAMETER;
    }
    // SAFETY: checked non-null; the title passes a header.
    log_once("ffxCreateContext", unsafe { (*desc).kind });
    let n = CONTEXTS.fetch_add(1, Ordering::Relaxed) + 1;
    // SAFETY: checked non-null.
    unsafe { context.write((0x0ff0_0000_usize + n as usize) as *mut c_void) };
    RETURN_OK
}

/// `ffxDestroyContext(ffxContext* context, allocation callbacks)`.
pub extern "system" fn ffxDestroyContext(context: *mut *mut c_void, _callbacks: *const c_void) -> u32 {
    if !context.is_null() {
        // SAFETY: checked non-null.
        unsafe { context.write(std::ptr::null_mut()) };
    }
    RETURN_OK
}

/// `ffxQuery(ffxContext* context, ffxQueryDescHeader* desc)`: 1:1 sizes,
/// one jitter phase at (0, 0).
pub extern "system" fn ffxQuery(_context: *mut *mut c_void, desc: *mut Header) -> u32 {
    if desc.is_null() {
        return RETURN_ERROR_PARAMETER;
    }
    // SAFETY: the title passes a descriptor of the type its header names;
    // each layout below follows `ffx_upscale.h`.
    unsafe {
        let kind = (*desc).kind;
        log_once("ffxQuery", kind);
        let body = desc.add(1).cast::<u8>();
        match kind {
            QUERY_UPSCALE_RATIO => {
                let out = *body.add(8).cast::<*mut f32>();
                if !out.is_null() {
                    out.write(1.0);
                }
            }
            QUERY_RENDER_RESOLUTION => {
                let (width, height) = (*body.cast::<u32>(), *body.add(4).cast::<u32>());
                let (w, h) = (*body.add(16).cast::<*mut u32>(), *body.add(24).cast::<*mut u32>());
                if !w.is_null() {
                    w.write(width);
                }
                if !h.is_null() {
                    h.write(height);
                }
            }
            QUERY_JITTER_PHASE_COUNT => {
                let out = *body.add(8).cast::<*mut i32>();
                if !out.is_null() {
                    out.write(1);
                }
            }
            QUERY_JITTER_OFFSET => {
                for at in [8, 16] {
                    let out = *body.add(at).cast::<*mut f32>();
                    if !out.is_null() {
                        out.write(0.0);
                    }
                }
            }
            _ => return RETURN_ERROR_UNKNOWN_DESCTYPE,
        }
    }
    RETURN_OK
}

/// `ffxDispatch(ffxContext* context, const ffxDispatchDescHeader* desc)`.
pub extern "system" fn ffxDispatch(_context: *mut *mut c_void, desc: *const Header) -> u32 {
    if desc.is_null() {
        return RETURN_ERROR_PARAMETER;
    }
    // SAFETY: the title passes a descriptor of the type its header names.
    let kind = unsafe { (*desc).kind };
    log_once("ffxDispatch", kind);
    if kind != DISPATCH_UPSCALE {
        return RETURN_OK;
    }
    // SAFETY: as above, an upscale dispatch.
    let d = unsafe { &*desc.cast::<DispatchUpscale>() };
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| {
        tracing::info!(
            color = ?(d.color.width, d.color.height, d.color.format),
            output = ?(d.output.width, d.output.height, d.output.format),
            render = ?d.render_size,
            upscale = ?d.upscale_size,
            "ffxDispatch upscale"
        );
    });
    if d.command_list.is_null() || d.color.resource.is_null() || d.output.resource.is_null() {
        return RETURN_OK;
    }
    // A real scaling when the sizes differ (a copy between two sizes copies
    // nothing: the game's image stayed black at 1280x720 -> 1920x1080).
    #[cfg(windows)]
    if victory_gpu::list::upscale(d.command_list, d.output.resource, d.color.resource) {
        return RETURN_OK;
    }
    // ID3D12GraphicsCommandList::CopyResource(dst, src) is vtable slot 17.
    // SAFETY: a command list object of ours, recording; both resources ours.
    unsafe {
        let vtable = *d.command_list.cast::<*const usize>();
        let copy: extern "system" fn(*mut c_void, *mut c_void, *mut c_void) =
            std::mem::transmute(*vtable.add(17));
        copy(d.command_list, d.output.resource, d.color.resource);
    }
    RETURN_OK
}

/// `ffxConfigure(ffxContext* context, const ffxConfigureDescHeader* desc)`.
pub extern "system" fn ffxConfigure(_context: *mut *mut c_void, _desc: *const c_void) -> u32 {
    RETURN_OK
}

pub fn module() -> HleModule {
    HleModule {
        name: "fidelityfx",
        dlls: &["amd_fidelityfx_loader_xbox.dll", "amd_fidelityfx_upscaler_xbox.dll"],
        exports: vec![
            hle_export!(ffxCreateContext),
            hle_export!(ffxDestroyContext),
            hle_export!(ffxQuery),
            hle_export!(ffxDispatch),
            hle_export!(ffxConfigure),
        ],
    }
}
