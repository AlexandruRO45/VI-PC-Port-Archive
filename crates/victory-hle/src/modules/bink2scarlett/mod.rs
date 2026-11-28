//! Bink2Scarlett.dll HLE implementation.
//!
//! Bink Video is used by the title for full-motion video playback.
//! VIctory runs offline by design and does not decode Bink video.
//! These stubs return sensible results so the title can proceed without
//! actually playing video.
//!
//! Reference: Bink Video SDK (Rad Game Tools)
//!
//! All functions return S_OK (0) unless otherwise noted. Video playback
//! is silently disabled: the title's video frames are replaced with a
//! blank/black frame, and audio is silent.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_void, CStr};
use std::os::raw::{c_int, c_uint};
use std::ptr;

use crate::{hle_export, registry};

/// A handle to a Bink video context.
pub type BinkHandle = *mut c_void;

/// Global Bink state: video playback disabled (offline mode).
static BINK_INITIALIZED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A stand-in `BINK`: the public fields the title reads (`Width`,
/// `Height`, `Frames`, `FrameNum`, `LastFrameNum`, `FrameRate`,
/// `FrameRateDiv` at +0x00..+0x18), zero padding for the rest of the struct.
#[repr(C)]
struct FakeBink {
    width: u32,
    height: u32,
    frames: u32,
    frame_num: u32,
    last_frame_num: u32,
    frame_rate: u32,
    frame_rate_div: u32,
    rest: [u32; 1017],
}

/// Handles we gave out, so `BinkClose` frees only ours.
static OPEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

fn fake(handle: BinkHandle) -> Option<&'static mut FakeBink> {
    let ours = OPEN.lock().ok()?.contains(&(handle as usize));
    // SAFETY: one of our live boxes.
    ours.then(|| unsafe { &mut *handle.cast::<FakeBink>() })
}

/// `BinkOpenWithOptions`: the title opens Bink 2 videos from memory
/// (`name` points at the file: "KB2" + version). No decoder: a stand-in
/// handle with the header's size, frame count and rate plays black frames.
/// Anything else fails (NULL), which the title handles.
///
/// History: a dummy handle `1` crashed the title (it reads `FrameRate` at
/// +0x14); then NULL for every video left the front end black, its menus
/// being videos.
pub extern "system" fn BinkOpenWithOptions(
    name: *const u8,
    _options: *mut c_void,
) -> BinkHandle {
    if name.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: a Bink 2 file starts with a 0x2c-byte header; checked by its
    // magic before the rest is read.
    let header = unsafe { std::slice::from_raw_parts(name, 4) };
    if &header[..3] != b"KB2" {
        return ptr::null_mut();
    }
    // SAFETY: as above.
    let word = |at: usize| unsafe { name.add(at).cast::<u32>().read_unaligned() };
    let (frames, width, height) = (word(0x08), word(0x14), word(0x18));
    let (rate, rate_div) = (word(0x1c), word(0x20));
    let sane = (1..=16384).contains(&width) && (1..=16384).contains(&height);
    let bink = Box::new(FakeBink {
        width: if sane { width } else { 1920 },
        height: if sane { height } else { 1080 },
        frames: frames.max(1),
        frame_num: 1,
        last_frame_num: 0,
        frame_rate: if rate != 0 && rate_div != 0 { rate } else { 30 },
        frame_rate_div: if rate != 0 && rate_div != 0 { rate_div } else { 1 },
        rest: [0; 1017],
    });
    tracing::debug!(width = bink.width, height = bink.height, frames = bink.frames, "Bink video opened (black stand-in)");
    let handle = Box::into_raw(bink);
    OPEN.lock().unwrap().push(handle as usize);
    handle.cast()
}

/// `BinkOpen`: open a Bink video file (legacy API). Always fails (NULL).
pub extern "system" fn BinkOpen(_name: *const u8) -> BinkHandle {
    ptr::null_mut()
}

/// `BinkDoFrame`: decode and display one frame of video.
pub extern "system" fn BinkDoFrame(_handle: BinkHandle) -> c_int {
    // No video decoding: return success with no frame displayed.
    0
}

/// `BinkDoFrameAsyncMulti`: asynchronous multi-threaded frame decode.
pub extern "system" fn BinkDoFrameAsyncMulti(
    _handle: BinkHandle,
    _frame: c_uint,
) -> c_int {
    0
}

/// `BinkDoFrameAsyncWait`: wait for asynchronous frame decode.
pub extern "system" fn BinkDoFrameAsyncWait(
    _handle: BinkHandle,
) -> c_int {
    0
}

/// `BinkFreeGlobals`: free global Bink resources.
pub extern "system" fn BinkFreeGlobals() {
    // No-op: no global resources allocated.
}

/// `BinkGetFrameBuffersInfo`: get information about frame buffers.
/// Fills the `BINKFRAMEBUFFERS` header: one frame set, Y/A planes at video
/// size, chroma at half; no planes allocated by us.
pub extern "system" fn BinkGetFrameBuffersInfo(handle: BinkHandle, info: *mut c_void) -> c_int {
    let (Some(bink), false) = (fake(handle), info.is_null()) else {
        return 0;
    };
    let header = [1, bink.width, bink.height, bink.width.div_ceil(2), bink.height.div_ceil(2), 0];
    // SAFETY: the title passes a BINKFRAMEBUFFERS, which starts with these.
    unsafe { info.cast::<[u32; 6]>().write_unaligned(header) };
    0
}

/// `BinkGetKeyFrame`: get the key frame index.
pub extern "system" fn BinkGetKeyFrame(
    _handle: BinkHandle,
    _frame: c_uint,
) -> c_uint {
    0
}

/// `BinkGetPlatformInfo`: get Bink platform information.
pub extern "system" fn BinkGetPlatformInfo(_info: *mut c_void) -> c_int {
    0
}

/// `BinkGoto`: jump to a specific frame.
pub extern "system" fn BinkGoto(handle: BinkHandle, frame: c_uint) -> c_int {
    if let Some(bink) = fake(handle) {
        bink.last_frame_num = bink.frame_num;
        bink.frame_num = frame.clamp(1, bink.frames);
    }
    0
}

/// `BinkNextFrame`: advance to the next frame.
pub extern "system" fn BinkNextFrame(handle: BinkHandle) -> c_int {
    if let Some(bink) = fake(handle) {
        bink.last_frame_num = bink.frame_num;
        bink.frame_num = bink.frame_num % bink.frames + 1;
    }
    0
}

/// `BinkPause`: pause or resume video playback.
pub extern "system" fn BinkPause(_handle: BinkHandle, _pause: c_int) -> c_int {
    0
}

/// `BinkRegisterFrameBuffers`: register frame buffers for direct rendering.
pub extern "system" fn BinkRegisterFrameBuffers(
    _handle: BinkHandle,
    _num: c_uint,
    _buffers: *mut *mut c_void,
) -> c_int {
    0
}

/// `BinkRequestStopAsyncThreadsMulti`: request async threads to stop.
pub extern "system" fn BinkRequestStopAsyncThreadsMulti() {
    // No-op: no async threads running.
}

/// `BinkSetMemory`: set Bink memory allocation functions.
pub extern "system" fn BinkSetMemory(
    _malloc: *mut c_void,
    _free: *mut c_void,
) -> c_int {
    0
}

/// `BinkSetOSFileCallbacks`: set OS file callbacks for Bink file I/O.
pub extern "system" fn BinkSetOSFileCallbacks(_callbacks: *mut c_void) -> c_int {
    0
}

/// `BinkSetSoundSystem`: set the sound system for Bink audio.
pub extern "system" fn BinkSetSoundSystem(_sound_system: *mut c_void) -> c_int {
    0
}

/// `BinkSetVolume`: set the playback volume.
pub extern "system" fn BinkSetVolume(_handle: BinkHandle, _volume: c_uint) -> c_int {
    0
}

/// `BinkSetWillLoop`: set whether the video loops.
pub extern "system" fn BinkSetWillLoop(
    _handle: BinkHandle,
    _will_loop: c_int,
) -> c_int {
    0
}

/// `BinkShouldSkip`: check whether the frame should be skipped.
pub extern "system" fn BinkShouldSkip(_handle: BinkHandle) -> c_int {
    0
}

/// `BinkStartAsyncThread`: start an async decode thread.
pub extern "system" fn BinkStartAsyncThread(_handle: BinkHandle) -> c_int {
    0
}

/// `BinkWait`: wait for video playback to complete.
pub extern "system" fn BinkWait(_handle: BinkHandle) {
    // No-op: video is disabled.
}

/// `BinkWaitStopAsyncThreadsMulti`: wait for async threads to stop.
pub extern "system" fn BinkWaitStopAsyncThreadsMulti() {
    // No-op.
}

/// `BinkClose`: close a Bink video handle.
pub extern "system" fn BinkClose(handle: BinkHandle) {
    let mut open = OPEN.lock().unwrap();
    if let Some(at) = open.iter().position(|&h| h == handle as usize) {
        open.swap_remove(at);
        // SAFETY: made by `Box::into_raw` in `BinkOpenWithOptions`.
        drop(unsafe { Box::from_raw(handle.cast::<FakeBink>()) });
    }
}

/// Module registration.
pub fn module() -> crate::HleModule {
    crate::HleModule {
        name: "bink2scarlett",
        dlls: &["bink2scarlett.dll"],
        exports: vec![
            hle_export!(BinkClose),
            hle_export!(BinkDoFrame),
            hle_export!(BinkDoFrameAsyncMulti),
            hle_export!(BinkDoFrameAsyncWait),
            hle_export!(BinkFreeGlobals),
            hle_export!(BinkGetFrameBuffersInfo),
            hle_export!(BinkGetKeyFrame),
            hle_export!(BinkGetPlatformInfo),
            hle_export!(BinkGoto),
            hle_export!(BinkNextFrame),
            hle_export!(BinkOpen),
            hle_export!(BinkOpenWithOptions),
            hle_export!(BinkPause),
            hle_export!(BinkRegisterFrameBuffers),
            hle_export!(BinkRequestStopAsyncThreadsMulti),
            hle_export!(BinkSetMemory),
            hle_export!(BinkSetOSFileCallbacks),
            hle_export!(BinkSetSoundSystem),
            hle_export!(BinkSetVolume),
            hle_export!(BinkSetWillLoop),
            hle_export!(BinkShouldSkip),
            hle_export!(BinkStartAsyncThread),
            hle_export!(BinkWait),
            hle_export!(BinkWaitStopAsyncThreadsMulti),
        ],
    }
}
