use std::sync::OnceLock;

pub fn requested() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("VICTORY_HYBRID_PRELOAD").is_ok_and(|v| v.eq_ignore_ascii_case("TILL"))
    })
}

pub fn upload_limit(depth: u32, pressure: bool, room: bool, urgent: bool) -> u64 {
    // SAFETY: the C ABI takes four integers by value and returns a byte limit.
    unsafe { fox_preload_limit(depth, pressure.into(), room.into(), urgent.into()) }
}

#[link(name = "fox_bc7_entropy", kind = "raw-dylib")]
unsafe extern "C" {
    fn fox_preload_limit(depth: u32, pressure: u32, room: u32, urgent: u32) -> u64;
}

#[cfg(windows)]
pub fn cache_read(
    path: &[u16],
    key: &[u8; 32],
    checksum: &mut [u8; 32],
    output: &mut [u8],
) -> bool {
    let Ok(size) = u32::try_from(output.len()) else {
        return false;
    };
    // SAFETY: all buffers are disjoint and live for the call. The path terminator
    // bounds the native read, and the output extent is supplied explicitly.
    path.last() == Some(&0)
        && unsafe {
            fox_preload_cache_read(
                path.as_ptr(),
                key.as_ptr(),
                checksum.as_mut_ptr(),
                output.as_mut_ptr(),
                size,
            ) != 0
        }
}

#[cfg(windows)]
pub fn cache_write(path: &[u16], key: &[u8; 32], checksum: &[u8; 32], data: &[u8]) -> bool {
    let Ok(size) = u32::try_from(data.len()) else {
        return false;
    };
    // SAFETY: the terminated path and all slices are borrowed only until the
    // native function has made its own copies.
    path.last() == Some(&0)
        && unsafe {
            fox_preload_cache_write(
                path.as_ptr(),
                key.as_ptr(),
                checksum.as_ptr(),
                data.as_ptr(),
                size,
            ) != 0
        }
}

#[link(name = "fox_bc7_entropy", kind = "raw-dylib")]
unsafe extern "C" {
    fn fox_preload_cache_read(
        path: *const u16,
        key: *const u8,
        checksum: *mut u8,
        output: *mut u8,
        size: u32,
    ) -> i32;
    fn fox_preload_cache_write(
        path: *const u16,
        key: *const u8,
        checksum: *const u8,
        data: *const u8,
        size: u32,
    ) -> i32;
}
