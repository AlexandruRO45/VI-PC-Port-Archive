//! The D3D12 capabilities a user can report before starting a title.

use std::fmt::Write;

use windows::Win32::Foundation::E_INVALIDARG;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::{Interface, Result};

/// Describes the default D3D12 adapter or the explicitly requested WARP adapter.
pub fn gpu_info(warp: bool) -> Result<String> {
    // SAFETY: valid DXGI and D3D12 descriptors and out pointers.
    let (device, desc) = unsafe {
        let adapter: IDXGIAdapter1 = if warp {
            crate::host::warp_adapter()?.cast()?
        } else {
            CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?.EnumAdapters1(0)?
        };
        let desc = adapter.GetDesc1()?;
        let mut device = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device)?;
        (device.ok_or_else(windows::core::Error::empty)?, desc)
    };
    let name = String::from_utf16_lossy(
        &desc.Description[..desc
            .Description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(desc.Description.len())],
    );
    let kind = if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
        "software"
    } else {
        "hardware"
    };
    let levels = [
        D3D_FEATURE_LEVEL_12_2,
        D3D_FEATURE_LEVEL_12_1,
        D3D_FEATURE_LEVEL_12_0,
        D3D_FEATURE_LEVEL_11_1,
        D3D_FEATURE_LEVEL_11_0,
    ];
    let feature_level = query(
        &device,
        D3D12_FEATURE_FEATURE_LEVELS,
        D3D12_FEATURE_DATA_FEATURE_LEVELS {
            NumFeatureLevels: levels.len() as u32,
            pFeatureLevelsRequested: levels.as_ptr(),
            ..Default::default()
        },
    )
    .map(|caps| {
        let level = caps.MaxSupportedFeatureLevel.0;
        format!("{}.{}", level >> 12, (level >> 8) & 15)
    });
    let shader = highest_shader_model(|requested| {
        query(
            &device,
            D3D12_FEATURE_SHADER_MODEL,
            D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: requested,
            },
        )
        .map(|caps| caps.HighestShaderModel)
    })
    .map(|model| format!("{}.{}", model.0 >> 4, model.0 & 15));
    let binding = query(
        &device,
        D3D12_FEATURE_D3D12_OPTIONS,
        D3D12_FEATURE_DATA_D3D12_OPTIONS::default(),
    )
    .map(|caps| caps.ResourceBindingTier.0.to_string());
    let waves = query(
        &device,
        D3D12_FEATURE_D3D12_OPTIONS1,
        D3D12_FEATURE_DATA_D3D12_OPTIONS1::default(),
    )
    .map(|caps| {
        if caps.WaveOps.as_bool() {
            format!("{}-{} lanes", caps.WaveLaneCountMin, caps.WaveLaneCountMax)
        } else {
            "unsupported".to_owned()
        }
    });
    let mesh = query(
        &device,
        D3D12_FEATURE_D3D12_OPTIONS7,
        D3D12_FEATURE_DATA_D3D12_OPTIONS7::default(),
    )
    .map(|caps| match caps.MeshShaderTier {
        D3D12_MESH_SHADER_TIER_NOT_SUPPORTED => "unsupported".to_owned(),
        D3D12_MESH_SHADER_TIER_1 => "tier 1".to_owned(),
        other => format!("tier {:#x}", other.0),
    });

    let mut report = format!("Adapter: {name} ({kind})\n");
    for (label, value) in [
        ("D3D feature level", feature_level),
        ("Shader Model (up to 6.6)", shader),
        ("Resource binding tier", binding),
        ("Wave operations", waves),
        ("Mesh shaders", mesh),
    ] {
        let value = value
            .unwrap_or_else(|error| format!("query unavailable ({:#010x})", error.code().0 as u32));
        writeln!(report, "{label}: {value}").unwrap();
    }
    Ok(report)
}

fn query<T>(device: &ID3D12Device, feature: D3D12_FEATURE, mut data: T) -> Result<T> {
    // SAFETY: callers in this module supply the exact structure named by each
    // feature, with its matching size and any inner pointers kept live.
    unsafe {
        device.CheckFeatureSupport(feature, (&raw mut data).cast(), size_of::<T>() as u32)?;
    }
    Ok(data)
}

fn highest_shader_model(
    mut query: impl FnMut(D3D_SHADER_MODEL) -> Result<D3D_SHADER_MODEL>,
) -> Result<D3D_SHADER_MODEL> {
    for model in [
        D3D_SHADER_MODEL_6_6,
        D3D_SHADER_MODEL_6_5,
        D3D_SHADER_MODEL_6_4,
        D3D_SHADER_MODEL_6_3,
        D3D_SHADER_MODEL_6_2,
        D3D_SHADER_MODEL_6_1,
        D3D_SHADER_MODEL_6_0,
    ] {
        match query(model) {
            Err(error) if error.code() == E_INVALIDARG => continue,
            result => return result,
        }
    }
    query(D3D_SHADER_MODEL_5_1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_model_retries_only_versions_the_runtime_does_not_know() {
        let mut asked = Vec::new();
        let model = highest_shader_model(|max| {
            asked.push(max);
            if max == D3D_SHADER_MODEL_6_4 {
                Ok(D3D_SHADER_MODEL_6_0)
            } else {
                Err(E_INVALIDARG.into())
            }
        })
        .unwrap();
        assert_eq!(model, D3D_SHADER_MODEL_6_0);
        assert_eq!(
            asked,
            [
                D3D_SHADER_MODEL_6_6,
                D3D_SHADER_MODEL_6_5,
                D3D_SHADER_MODEL_6_4
            ]
        );

        let model = highest_shader_model(|max| {
            if max == D3D_SHADER_MODEL_5_1 {
                Ok(max)
            } else {
                Err(E_INVALIDARG.into())
            }
        })
        .unwrap();
        assert_eq!(model, D3D_SHADER_MODEL_5_1);

        let mut asked = Vec::new();
        let error = highest_shader_model(|max| {
            asked.push(max);
            Err(windows::Win32::Foundation::E_FAIL.into())
        })
        .unwrap_err();
        assert_eq!(error.code(), windows::Win32::Foundation::E_FAIL);
        assert_eq!(asked, [D3D_SHADER_MODEL_6_6]);
    }
}
