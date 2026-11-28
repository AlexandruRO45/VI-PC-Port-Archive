//! Display planes composed into one image, as the console's display
//! hardware does: `PresentX` may pass several planes (the title on
//! Series S: the game at 1920x1080, its interface at 3840x2160 on top). The
//! first plane is copied into a target of its size; each later plane is
//! drawn over it, scaled to fit with linear filtering and blended as
//! premultiplied alpha. The host window then shows the target.
//!
//! shortcut: planes fill the whole image (no source rectangles or placement)
//! and color spaces are ignored.

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{PCSTR, s};

use crate::host::{HostList, host, transition};

const SOURCE: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility=SHADER_VISIBILITY_PIXEL), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP, visibility=SHADER_VISIBILITY_PIXEL)"
Texture2D<float4> plane : register(t0);
SamplerState linear_clamp : register(s0);
struct V { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
[RootSignature(RS)]
V vs(uint id : SV_VertexID) {
    V v;
    v.uv = float2((id << 1) & 2, id & 2);
    v.pos = float4(v.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return v;
}
[RootSignature(RS)]
float4 ps(V v) : SV_Target { return plane.Sample(linear_clamp, v.uv); }
"#;

/// Planes drawn over the first at most.
const OVERLAYS: u32 = 3;
/// Compositions in the air at once ([`crate::host::own_late`]): each has its
/// own list and its own views, kept until the card has run it.
const RING: usize = 4;

struct Compositor {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    format: DXGI_FORMAT,
    views: ID3D12DescriptorHeap,
    targets: ID3D12DescriptorHeap,
    list: HostList,
    /// Lists sent ahead and the submission each was in (see [`RING`]).
    ahead: Vec<(HostList, u64)>,
    target: Option<(ID3D12Resource, u32, u32)>,
}

// SAFETY: used under the mutex below only.
unsafe impl Send for Compositor {}

static COMPOSITOR: std::sync::Mutex<Option<Compositor>> = std::sync::Mutex::new(None);

fn compile(entry: PCSTR, target: PCSTR) -> windows::core::Result<Vec<u8>> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names outlive the call; out pointers are ours.
    let compiled = unsafe {
        D3DCompile(
            SOURCE.as_ptr().cast(),
            SOURCE.len(),
            s!("compose"),
            None,
            None,
            entry,
            target,
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own buffer.
            let text = unsafe {
                std::slice::from_raw_parts(errors.GetBufferPointer().cast::<u8>(), errors.GetBufferSize())
            };
            tracing::warn!("plane compositor: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own buffer.
    Ok(unsafe { std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize()) }
        .to_vec())
}

fn make(format: DXGI_FORMAT) -> windows::core::Result<Compositor> {
    let host = host().ok_or_else(windows::core::Error::empty)?;
    let device = &host.device;
    let (vs, ps) = (compile(s!("vs"), s!("vs_5_1"))?, compile(s!("ps"), s!("ps_5_1"))?);
    // SAFETY: plain object creation from valid descriptions.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &vs)?;
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: true.into(),
            LogicOpEnable: false.into(),
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_INV_SRC_ALPHA,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
        };
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr().cast(), BytecodeLength: vs.len() },
            PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr().cast(), BytecodeLength: ps.len() },
            BlendState: blend,
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        desc.RTVFormats[0] = format;
        let pso: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc)?;
        let views: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: OVERLAYS * RING as u32,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })?;
        let targets: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            NumDescriptors: 1,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        })?;
        // New lists come open; `compose` resets before recording.
        let list = host.new_list()?;
        list.close();
        Ok(Compositor { root, pso, format, views, targets, list, ahead: Vec::new(), target: None })
    }
}

/// A view format for a texture's (possibly typeless) format.
fn typed(format: DXGI_FORMAT) -> DXGI_FORMAT {
    match format {
        DXGI_FORMAT_R8G8B8A8_TYPELESS => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_TYPELESS => DXGI_FORMAT_B8G8R8A8_UNORM,
        DXGI_FORMAT_R10G10B10A2_TYPELESS => DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
        other => other,
    }
}

/// Composes `planes` (host textures and their host states, which they are
/// left in) into the compositor's target; returns it, in the render target
/// state, to be shown. `None` when it cannot (the caller shows plane 0).
pub(crate) fn compose(planes: &[(&ID3D12Resource, u32)]) -> Option<ID3D12Resource> {
    let (base, base_state) = *planes.first()?;
    let host = host()?;
    // SAFETY: a live resource.
    let base_desc = unsafe { base.GetDesc() };
    let format = typed(base_desc.Format);
    let mut guard = COMPOSITOR.lock().unwrap_or_else(|e| e.into_inner());
    if guard.as_ref().is_none_or(|c| c.format != format) {
        *guard = match make(format) {
            Ok(c) => Some(c),
            Err(e) => {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| tracing::warn!(error = %e, "no plane compositor: showing plane 0 only"));
                return None;
            }
        };
    }
    let c = guard.as_mut()?;
    let (width, height) = (base_desc.Width as u32, base_desc.Height);
    // SAFETY: plain object creation and recording on our own list; every
    // texture is live and in the state the caller says.
    unsafe {
        if c.target.as_ref().is_none_or(|t| (t.1, t.2) != (width, height)) {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(width),
                Height: height,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: base_desc.Format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let mut target: Option<ID3D12Resource> = None;
            host.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    None,
                    &mut target,
                )
                .ok()?;
            let target = target?;
            host.device.CreateRenderTargetView(
                &target,
                Some(&D3D12_RENDER_TARGET_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
                    ..Default::default()
                }),
                c.targets.GetCPUDescriptorHandleForHeapStart(),
            );
            c.target = Some((target, width, height));
        }
        let target = c.target.as_ref()?.0.clone();
        // Sent ahead with the present (`VICTORY_COMPOSE_AHEAD`, on by default): a
        // list whose last submission has run, or a new one, never waited for.
        // A composition waited for settled every flight: 175-350 ms a frame
        // (runs pf87/pf88).
        let slot = if crate::host::own_late() {
            let finished = crate::host::finished();
            c.ahead.iter().position(|(_, flown)| *flown <= finished).or_else(|| {
                if c.ahead.len() >= RING {
                    return None;
                }
                let list = host.new_list().ok()?;
                list.close();
                c.ahead.push((list, 0));
                Some(c.ahead.len() - 1)
            })
        } else {
            None
        };
        let ring_at = slot.unwrap_or(0) * OVERLAYS as usize;
        let own = match slot {
            Some(i) => &c.ahead[i].0,
            None => &c.list,
        };
        own.reset();
        let list = &own.list;
        let state = |s: u32| D3D12_RESOURCE_STATES(s as i32);
        // Plane 0 as the background.
        list.ResourceBarrier(&[
            transition(base, state(base_state), D3D12_RESOURCE_STATE_COPY_SOURCE),
            transition(&target, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_DEST),
        ]);
        list.CopyResource(&target, base);
        list.ResourceBarrier(&[
            transition(base, D3D12_RESOURCE_STATE_COPY_SOURCE, state(base_state)),
            transition(&target, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET),
        ]);
        // The others on top.
        let stride = host
            .device
            .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let rtv = c.targets.GetCPUDescriptorHandleForHeapStart();
        list.SetGraphicsRootSignature(&c.root);
        list.SetPipelineState(&c.pso);
        list.SetDescriptorHeaps(&[Some(c.views.clone())]);
        list.OMSetRenderTargets(1, Some(&rtv), false, None);
        list.RSSetViewports(&[D3D12_VIEWPORT {
            Width: width as f32,
            Height: height as f32,
            MaxDepth: 1.0,
            ..Default::default()
        }]);
        list.RSSetScissorRects(&[windows::Win32::Foundation::RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        }]);
        list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        for (i, &(plane, plane_state)) in planes.iter().skip(1).take(OVERLAYS as usize).enumerate() {
            let desc = plane.GetDesc();
            let mut cpu = c.views.GetCPUDescriptorHandleForHeapStart();
            cpu.ptr += (ring_at + i) * stride;
            let mut gpu = c.views.GetGPUDescriptorHandleForHeapStart();
            gpu.ptr += ((ring_at + i) * stride) as u64;
            host.device.CreateShaderResourceView(
                plane,
                Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: typed(desc.Format),
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                    },
                }),
                cpu,
            );
            let read = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
            let before = state(plane_state);
            if before != read {
                list.ResourceBarrier(&[transition(plane, before, read)]);
            }
            list.SetGraphicsRootDescriptorTable(0, gpu);
            list.DrawInstanced(3, 1, 0, 0);
            if before != read {
                list.ResourceBarrier(&[transition(plane, read, before)]);
            }
        }
        own.close();
        match slot {
            Some(i) => {
                let flown = host.execute_ahead(&c.ahead[i].0);
                c.ahead[i].1 = flown;
            }
            None => host.execute(&[&c.list]),
        }
        Some(target)
    }
}

const UPSCALE_SOURCE: &str = r#"
#define RS "DescriptorTable(SRV(t0), UAV(u0)), RootConstants(num32BitConstants=2, b0), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
Texture2D<float4> src : register(t0);
RWTexture2D<float4> dst : register(u0);
SamplerState linear_clamp : register(s0);
cbuffer Size : register(b0) { uint width; uint height; };
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void cs(uint2 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height) return;
    float2 uv = (float2(id) + 0.5) / float2(width, height);
    dst[id] = src.SampleLevel(linear_clamp, uv, 0);
}
"#;

/// Descriptor pairs (source, destination) the upscaler cycles through.
const UPSCALE_SLOTS: u32 = 256;

struct Upscaler {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    views: ID3D12DescriptorHeap,
    next: u32,
}

// SAFETY: used under the mutex below only.
unsafe impl Send for Upscaler {}

static UPSCALER: std::sync::Mutex<Option<Option<Upscaler>>> = std::sync::Mutex::new(None);

fn make_upscaler() -> windows::core::Result<Upscaler> {
    let host = host().ok_or_else(windows::core::Error::empty)?;
    let device = &host.device;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names outlive the call; out pointers are ours.
    let compiled = unsafe {
        D3DCompile(
            UPSCALE_SOURCE.as_ptr().cast(),
            UPSCALE_SOURCE.len(),
            s!("upscale"),
            None,
            None,
            s!("cs"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own buffer.
            let text = unsafe {
                std::slice::from_raw_parts(errors.GetBufferPointer().cast::<u8>(), errors.GetBufferSize())
            };
            tracing::warn!("upscaler: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own buffer.
    let cs = unsafe { std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize()) }.to_vec();
    // SAFETY: plain object creation from valid descriptions.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &cs)?;
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr().cast(), BytecodeLength: cs.len() },
            ..Default::default()
        };
        let pso: ID3D12PipelineState = device.CreateComputePipelineState(&desc)?;
        let views: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 2 * UPSCALE_SLOTS,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })?;
        Ok(Upscaler { root, pso, views, next: 0 })
    }
}

/// A format a typed UAV can store to: SRGB formats as their UNORM ones.
fn storable(format: DXGI_FORMAT) -> DXGI_FORMAT {
    match typed(format) {
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => DXGI_FORMAT_B8G8R8A8_UNORM,
        other => other,
    }
}

/// Records into `list` (the host side of a title list) a bilinear scaling of
/// host texture `from` onto all of `to` (an unordered-access texture), both
/// already in the states the dispatch needs. For the title's upscaler (AMD
/// FidelityFX, `victory-hle`): the game renders below the display size and
/// asks for the image at it; a copy between two sizes does nothing.
/// The list's descriptor heaps, root signature and pipeline are ours after
/// it: the caller makes the title's state bind again.
pub(crate) fn upscale(list: &HostList, from: &ID3D12Resource, to: &ID3D12Resource) -> bool {
    let host = match host() {
        Some(h) => h,
        None => return false,
    };
    let mut guard = UPSCALER.lock().unwrap_or_else(|e| e.into_inner());
    let made = guard.get_or_insert_with(|| match make_upscaler() {
        Ok(u) => Some(u),
        Err(e) => {
            tracing::warn!(error = %e, "no upscaler: the title's upscale copies nothing");
            None
        }
    });
    let Some(u) = made.as_mut() else { return false };
    // SAFETY: live resources, our own heap and an open list.
    unsafe {
        let (src, dst) = (from.GetDesc(), to.GetDesc());
        if dst.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("the upscale output takes no unordered access: not scaled"));
            return false;
        }
        let stride = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let slot = (u.next % UPSCALE_SLOTS) as usize * 2;
        u.next = u.next.wrapping_add(1);
        let mut cpu = u.views.GetCPUDescriptorHandleForHeapStart();
        cpu.ptr += slot * stride;
        let mut gpu = u.views.GetGPUDescriptorHandleForHeapStart();
        gpu.ptr += (slot * stride) as u64;
        host.device.CreateShaderResourceView(
            from,
            Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: typed(src.Format),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                },
            }),
            cpu,
        );
        let mut cpu_uav = cpu;
        cpu_uav.ptr += stride;
        host.device.CreateUnorderedAccessView(
            to,
            None,
            Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: storable(dst.Format),
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                ..Default::default()
            }),
            cpu_uav,
        );
        let l = &list.list;
        l.SetDescriptorHeaps(&[Some(u.views.clone())]);
        l.SetComputeRootSignature(&u.root);
        l.SetPipelineState(&u.pso);
        l.SetComputeRootDescriptorTable(0, gpu);
        let (w, h) = (dst.Width as u32, dst.Height);
        let size = [w, h];
        l.SetComputeRoot32BitConstants(1, 2, size.as_ptr().cast(), 0);
        l.Dispatch(w.div_ceil(8), h.div_ceil(8), 1);
        list.keep(&u.views);
        list.keep(&u.root);
        list.keep(&u.pso);
    }
    true
}
