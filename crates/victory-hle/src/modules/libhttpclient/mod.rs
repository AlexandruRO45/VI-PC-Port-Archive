//! Microsoft libHttpClient.GDK.dll HLE implementation.
//!
//! The title imports libHttpClient for network operations. VIctory runs
//! offline by design: the title cannot reach the network. These stubs
//! return sensible offline results without fabricating authenticated
//! sessions, tokens, or authorization responses.
//!
//! Reference: https://github.com/microsoft/libHttpClient
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_void, CStr};
use std::os::raw::{c_int, c_uint};
use std::ptr;

use crate::{hle_export, registry};

/// A handle to an HTTP call. We don't manage real network state.
pub type HttpCallHandle = *mut c_void;

/// Global HTTP client state. Offline by design.
static HTTP_INITIALIZED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// `HCInitialize`: initialize the libHttpClient library.
pub extern "system" fn HCInitialize() -> c_int {
    HTTP_INITIALIZED.store(true, std::sync::atomic::Ordering::SeqCst);
    0 // S_OK
}

/// `HCCleanupAsync`: cleanup async operations.
pub extern "system" fn HCCleanupAsync() -> c_int {
    HTTP_INITIALIZED.store(false, std::sync::atomic::Ordering::SeqCst);
    0 // S_OK
}

/// `HCHttpCallCreate`: create an HTTP call handle.
pub extern "system" fn HCHttpCallCreate(
    _method: *const u8,
    _url: *const u8,
    handle: *mut HttpCallHandle,
) -> c_int {
    if !HTTP_INITIALIZED.load(std::sync::atomic::Ordering::SeqCst) {
        return -1; // E_FAIL
    }
    // Return a non-NULL handle so the title thinks it succeeded.
    unsafe { *handle = 1 as *mut c_void };
    0 // S_OK
}

/// `HCHttpCallCloseHandle`: close an HTTP call handle.
pub extern "system" fn HCHttpCallCloseHandle(_handle: HttpCallHandle) -> c_int {
    0 // S_OK
}

/// `HCHttpCallDuplicateHandle`: duplicate an HTTP call handle.
pub extern "system" fn HCHttpCallDuplicateHandle(
    _handle: HttpCallHandle,
    _new_handle: *mut HttpCallHandle,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallRequestSetUrl`: set the request URL.
pub extern "system" fn HCHttpCallRequestSetUrl(
    _handle: HttpCallHandle,
    _url: *const u8,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallRequestGetUrl`: get the request URL.
pub extern "system" fn HCHttpCallRequestGetUrl(
    _handle: HttpCallHandle,
    _url: *mut u8,
    _buffer_size: c_uint,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallGetRequestUrl`: get the request URL (alternate name).
pub extern "system" fn HCHttpCallGetRequestUrl(
    _handle: HttpCallHandle,
    _url: *mut u8,
    _buffer_size: c_uint,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallRequestSetRequestBodyString`: set the request body as a string.
pub extern "system" fn HCHttpCallRequestSetRequestBodyString(
    _handle: HttpCallHandle,
    _body: *const u8,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallRequestSetRequestBodyBytes`: set the request body as bytes.
pub extern "system" fn HCHttpCallRequestSetRequestBodyBytes(
    _handle: HttpCallHandle,
    _body: *const u8,
    _body_size: c_uint,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallRequestGetRequestBodyBytes`: get the request body bytes.
pub extern "system" fn HCHttpCallRequestGetRequestBodyBytes(
    _handle: HttpCallHandle,
    _body: *mut u8,
    _body_size: *mut c_uint,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallRequestSetHeader`: set a request header.
pub extern "system" fn HCHttpCallRequestSetHeader(
    _handle: HttpCallHandle,
    _name: *const u8,
    _value: *const u8,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallRequestGetHeaderAtIndex`: get a request header at an index.
pub extern "system" fn HCHttpCallRequestGetHeaderAtIndex(
    _handle: HttpCallHandle,
    _index: c_uint,
    _name: *mut u8,
    _name_size: *mut c_uint,
    _value: *mut u8,
    _value_size: *mut c_uint,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallRequestGetNumHeaders`: get the number of request headers.
pub extern "system" fn HCHttpCallRequestGetNumHeaders(
    _handle: HttpCallHandle,
    _count: *mut c_uint,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallRequestSetRetryAllowed`: set whether retry is allowed.
pub extern "system" fn HCHttpCallRequestSetRetryAllowed(
    _handle: HttpCallHandle,
    _allowed: c_int,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallRequestGetRetryAllowed`: get whether retry is allowed.
pub extern "system" fn HCHttpCallRequestGetRetryAllowed(
    _handle: HttpCallHandle,
    _allowed: *mut c_int,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallRequestSetRetryCacheId`: set the retry cache ID.
pub extern "system" fn HCHttpCallRequestSetRetryCacheId(
    _handle: HttpCallHandle,
    _cache_id: *const u8,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallRequestGetRetryCacheId`: get the retry cache ID.
pub extern "system" fn HCHttpCallRequestGetRetryCacheId(
    _handle: HttpCallHandle,
    _cache_id: *mut u8,
    _cache_id_size: *mut c_uint,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallRequestSetRetryDelay`: set the retry delay.
pub extern "system" fn HCHttpCallRequestSetRetryDelay(
    _handle: HttpCallHandle,
    _delay: u32,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallRequestGetRetryDelay`: get the retry delay.
pub extern "system" fn HCHttpCallRequestGetRetryDelay(
    _handle: HttpCallHandle,
    _delay: *mut u32,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallRequestSetTimeout`: set the request timeout.
pub extern "system" fn HCHttpCallRequestSetTimeout(
    _handle: HttpCallHandle,
    _timeout: u32,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallRequestGetTimeout`: get the request timeout.
pub extern "system" fn HCHttpCallRequestGetTimeout(
    _handle: HttpCallHandle,
    _timeout: *mut u32,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallRequestSetTimeoutWindow`: set the timeout window.
pub extern "system" fn HCHttpCallRequestSetTimeoutWindow(
    _handle: HttpCallHandle,
    _window: u32,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallRequestGetTimeoutWindow`: get the timeout window.
pub extern "system" fn HCHttpCallRequestGetTimeoutWindow(
    _handle: HttpCallHandle,
    _window: *mut u32,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallPerformAsync`: perform an HTTP call asynchronously.
/// Returns a pending handle; offline mode completes immediately with
/// an error (no network).
pub extern "system" fn HCHttpCallPerformAsync(
    _handle: HttpCallHandle,
    _context: *mut c_void,
) -> c_int {
    // Offline: cannot perform network requests.
    // Return E_FAIL to indicate the call cannot complete.
    -1 // E_FAIL
}

/// `HCHttpCallResponseGetStatusCode`: get the response status code.
pub extern "system" fn HCHttpCallResponseGetStatusCode(
    _handle: HttpCallHandle,
    _status_code: *mut c_uint,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallResponseGetResponseString`: get the response body as string.
pub extern "system" fn HCHttpCallResponseGetResponseString(
    _handle: HttpCallHandle,
    _body: *mut u8,
    _buffer_size: c_uint,
    _body_size: *mut c_uint,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallResponseGetResponseBodyBytes`: get the response body bytes.
pub extern "system" fn HCHttpCallResponseGetResponseBodyBytes(
    _handle: HttpCallHandle,
    _body: *mut u8,
    _body_size: *mut c_uint,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallResponseGetResponseBodyBytesSize`: get the response body size.
pub extern "system" fn HCHttpCallResponseGetResponseBodyBytesSize(
    _handle: HttpCallHandle,
    _body_size: *mut c_uint,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallResponseGetHeader`: get a response header by name.
pub extern "system" fn HCHttpCallResponseGetHeader(
    _handle: HttpCallHandle,
    _name: *const u8,
    _value: *mut u8,
    _value_size: *mut c_uint,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallResponseGetHeaderAtIndex`: get a response header at an index.
pub extern "system" fn HCHttpCallResponseGetHeaderAtIndex(
    _handle: HttpCallHandle,
    _index: c_uint,
    _name: *mut u8,
    _name_size: *mut c_uint,
    _value: *mut u8,
    _value_size: *mut c_uint,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallResponseGetNumHeaders`: get the number of response headers.
pub extern "system" fn HCHttpCallResponseGetNumHeaders(
    _handle: HttpCallHandle,
    _count: *mut c_uint,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallResponseGetNetworkErrorCode`: get the network error code.
pub extern "system" fn HCHttpCallResponseGetNetworkErrorCode(
    _handle: HttpCallHandle,
    _error_code: *mut c_uint,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallResponseGetPlatformNetworkErrorMessage`: get platform error message.
pub extern "system" fn HCHttpCallResponseGetPlatformNetworkErrorMessage(
    _handle: HttpCallHandle,
    _message: *mut u8,
    _message_size: *mut c_uint,
) -> c_int {
    0 // S_OK
}

/// `HCHttpCallSetTracing`: set tracing for HTTP calls.
pub extern "system" fn HCHttpCallSetTracing(
    _handle: HttpCallHandle,
    _enabled: c_int,
) -> c_int {
    0 // S_OK
}

/// `HCSettingsGetTraceLevel`: get the trace level.
pub extern "system" fn HCSettingsGetTraceLevel(_level: *mut c_int) -> c_int {
    0 // S_OK
}

/// `HCTraceImplMessage`: implement trace message.
pub extern "system" fn HCTraceImplMessage(
    _context: *mut c_void,
    _level: c_int,
    _message: *const u8,
) -> c_int {
    0 // S_OK
}

/// `HCTraceSetEtwEnabled`: set ETW tracing enabled.
pub extern "system" fn HCTraceSetEtwEnabled(_enabled: c_int) -> c_int {
    0 // S_OK
}

/// Module registration.
pub fn module() -> crate::HleModule {
    crate::HleModule {
        name: "libhttpclient",
        dlls: &["libhttpclient.gdk.dll"],
        exports: vec![
            hle_export!(HCInitialize),
            hle_export!(HCCleanupAsync),
            hle_export!(HCHttpCallCreate),
            hle_export!(HCHttpCallCloseHandle),
            hle_export!(HCHttpCallDuplicateHandle),
            hle_export!(HCHttpCallRequestSetUrl),
            hle_export!(HCHttpCallRequestGetUrl),
            hle_export!(HCHttpCallGetRequestUrl),
            hle_export!(HCHttpCallRequestSetRequestBodyString),
            hle_export!(HCHttpCallRequestSetRequestBodyBytes),
            hle_export!(HCHttpCallRequestGetRequestBodyBytes),
            hle_export!(HCHttpCallRequestSetHeader),
            hle_export!(HCHttpCallRequestGetHeaderAtIndex),
            hle_export!(HCHttpCallRequestGetNumHeaders),
            hle_export!(HCHttpCallRequestSetRetryAllowed),
            hle_export!(HCHttpCallRequestGetRetryAllowed),
            hle_export!(HCHttpCallRequestSetRetryCacheId),
            hle_export!(HCHttpCallRequestGetRetryCacheId),
            hle_export!(HCHttpCallRequestSetRetryDelay),
            hle_export!(HCHttpCallRequestGetRetryDelay),
            hle_export!(HCHttpCallRequestSetTimeout),
            hle_export!(HCHttpCallRequestGetTimeout),
            hle_export!(HCHttpCallRequestSetTimeoutWindow),
            hle_export!(HCHttpCallRequestGetTimeoutWindow),
            hle_export!(HCHttpCallPerformAsync),
            hle_export!(HCHttpCallResponseGetStatusCode),
            hle_export!(HCHttpCallResponseGetResponseString),
            hle_export!(HCHttpCallResponseGetResponseBodyBytes),
            hle_export!(HCHttpCallResponseGetResponseBodyBytesSize),
            hle_export!(HCHttpCallResponseGetHeader),
            hle_export!(HCHttpCallResponseGetHeaderAtIndex),
            hle_export!(HCHttpCallResponseGetNumHeaders),
            hle_export!(HCHttpCallResponseGetNetworkErrorCode),
            hle_export!(HCHttpCallResponseGetPlatformNetworkErrorMessage),
            hle_export!(HCHttpCallSetTracing),
            hle_export!(HCSettingsGetTraceLevel),
            hle_export!(HCTraceImplMessage),
            hle_export!(HCTraceSetEtwEnabled),
        ],
    }
}
