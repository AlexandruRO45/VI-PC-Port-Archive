//! DirectX Shader Compiler (DXC) integration.
//!
//! Compiles HLSL source into DXIL (DirectX Intermediate Language) for
//! host D3D12 consumption. Uses `dxcompiler.dll` from the Windows SDK.
//!
//! References:
//!   https://github.com/microsoft/DirectXShaderCompiler
//!   https://learn.microsoft.com/en-us/windows/win32/direct3d12/dxc

use std::ffi::{c_void, CString};
use std::os::raw::c_char;
use std::sync::Mutex;

/// A compiled DXIL shader blob.
#[derive(Debug, Clone)]
pub(crate) struct DxilBlob {
    pub(crate) data: Vec<u8>,
}

/// DXC compiler instance: loads `dxcompiler.dll` once and keeps the
/// compiler and library COM objects alive.
pub(crate) struct DxcCompiler {
    /// Loaded `dxcompiler.dll` handle.
    library: Mutex<*mut c_void>,
    /// DxcCreateInstance function pointer.
    create_instance: Option<unsafe extern "system" fn(*mut *mut c_void) -> i32>,
}

impl DxcCompiler {
    /// Load `dxcompiler.dll` and resolve entry points.
    pub(crate) fn new() -> Result<Self, String> {
        // Try multiple locations for dxcompiler.dll.
        let locations = [
            "dxcompiler.dll",
            "C:\\Windows\\System32\\dxcompiler.dll",
            "C:\\Program Files (x86)\\Windows Kits\\10\\bin\\10.0.26100.0\\x64\\dxcompiler.dll",
            "C:\\Program Files\\Windows Kits\\10\\bin\\10.0.26100.0\\x64\\dxcompiler.dll",
        ];

        let mut errors = Vec::new();
        for loc in &locations {
            let name = CString::new(*loc).map_err(|e| e.to_string())?;
            let library = unsafe {
                windows_sys::Win32::System::LibraryLoader::LoadLibraryA(name.as_ptr() as *const u8)
            };
            if !library.is_null() {
                // Resolve DxcCreateInstance.
                let proc_name = CString::new("DxcCreateInstance").map_err(|e| e.to_string())?;
                let ptr = unsafe {
                    windows_sys::Win32::System::LibraryLoader::GetProcAddress(
                        library,
                        proc_name.as_ptr() as *const u8,
                    )
                };
                let create_instance = if ptr.is_none() {
                    None
                } else {
                    Some(unsafe { std::mem::transmute(ptr.unwrap()) })
                };

                return Ok(Self {
                    library: Mutex::new(library),
                    create_instance,
                });
            }
            errors.push(format!("tried {}: not found", loc));
        }

        Err(format!("dxcompiler.dll not found in any location:\n{}", errors.join("\n")))
    }

    /// Compile HLSL source to DXIL.
    /// Returns the DXIL blob on success.
    pub(crate) fn compile(
        &self,
        source: &str,
        entry_point: &str,
        target_profile: &str,
    ) -> Result<DxilBlob, String> {
        let create = self.create_instance.ok_or_else(|| {
            "DxcCreateInstance not available in dxcompiler.dll".to_string()
        })?;

        // SAFETY: COM calls with valid interfaces.
        unsafe {
            let mut library: *mut c_void = std::ptr::null_mut();
            let hr = create(&mut library);
            if hr < 0 {
                return Err(format!(
                    "DxcCreateInstance failed: HRESULT 0x{:08X}", hr as u32
                ));
            }

            // DXC full COM usage requires IDxcLibrary, IDxcCompiler, IDxcBlob,
            // IDxcBlobEncoding, IDxcIncludeHandler, IDxcResult, IDxcOperationResult.
            // The windows-sys crate does not bind these interfaces directly.
            // For now, report that DXC compilation is not yet fully wired.
            Err(format!(
                "DXC HLSL compilation not yet fully implemented via COM interfaces. \
                 Source length: {} bytes, entry: {}, target: {}. \
                 Need IDxcLibrary::CreateBlobWithEncodingFromPinned, \
                 IDxcCompiler::Compile, IDxcBlob, IDxcResult.",
                source.len(),
                entry_point,
                target_profile
            ))
        }
    }

    /// Check whether DXC is available on this system.
    pub(crate) fn is_available() -> bool {
        Self::new().is_ok()
    }
}

impl Drop for DxcCompiler {
    fn drop(&mut self) {
        if let Ok(lib) = self.library.lock() {
            if !lib.is_null() {
                // Note: FreeLibrary not available in windows-sys 0.61.2
                // Library is freed when the process exits.
            }
        }
    }
}

/// Default shader model target for compiled shaders.
pub(crate) const DEFAULT_TARGET_PROFILE: &str = "ps_6_6";

/// Default entry point name.
pub(crate) const DEFAULT_ENTRY_POINT: &str = "main";

/// Try to compile a synthetic HLSL vertex shader to DXIL for validation.
/// Returns the DXIL blob on success, or an error describing what's missing.
pub(crate) fn compile_synthetic_vertex_shader() -> Result<DxilBlob, String> {
    let compiler = DxcCompiler::new()?;
    let source = r#"
struct VSInput { uint id : SV_VertexID; };
struct PSInput { float4 pos : SV_POSITION; float3 color : COLOR0; };

PSInput mainVS(VSInput input) {
    PSInput output;
    output.pos = float4(0.0, 0.0, 0.5, 1.0);
    output.color = float3(1.0, 0.0, 0.0);
    return output;
}

float4 mainPS(PSInput input) : SV_TARGET {
    return float4(input.color, 1.0);
}
"#;
    compiler.compile(source, "mainVS", "vs_6_6")
}
