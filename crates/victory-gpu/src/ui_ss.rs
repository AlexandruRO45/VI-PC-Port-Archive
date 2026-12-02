//! UI supersampling on a sub-4K 16:9 output (`VICTORY_UI_SS`, on unless 0).
//!
//! The title's interface is laid out for 3840x2160 (`victory-loader`'s
//! resolution sites keep it there on another output). Scaling its viewports
//! onto a 2560x1440 target (`crate::draw`'s `ui_scale`) puts its one-pixel
//! lines and glyph edges between pixels and minifies its 4K sprites, which
//! have no mips, with a bilinear filter: soft and uneven. Here the UI draws
//! go 1:1 into a 3840x2160 layer of their own (`R16G16B16A16_FLOAT`, with a
//! `D32_FLOAT_S8X24_UINT` depth and stencil for the masks the pause menu and
//! the map draw with), coverage in its alpha, and at the end of the pass the
//! layer is filtered down with a Lanczos-2 kernel (clamped to its nearest
//! texels against ringing) straight into the title's own target, in that
//! target's own colour space, before the title's tonemapping reads it:
//! `out = layer.rgb + target * (1 - layer.a)`.
//!
//! What went wrong on Windows (klbf-lab, 29/11) is handled from the start:
//! passes with a depth-stencil target, the pre-tonemap `R11G11B10_FLOAT`
//! target the HUD is drawn into, and alpha on a transparent layer.

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{PCSTR, s};

use crate::host::{Host, HostList};

/// The UI layer's size: the space the title lays its interface out in.
pub(crate) const WIDTH: u32 = 3840;
pub(crate) const HEIGHT: u32 = 2160;

/// `VICTORY_UI_SS=0`: the UI's viewports are scaled instead.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UI_SS").is_none_or(|v| v != "0"))
        && !FAILED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Set when the layer or its filter could not be made: scaling from then on.
static FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a target of this format can take the layer: formats a pixel
/// shader blends into (float and unorm colour).
pub(crate) fn blendable(format: u32) -> bool {
    matches!(format, 2 | 10 | 11 | 24 | 26 | 28 | 29 | 87 | 91)
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0, visibility=SHADER_VISIBILITY_PIXEL), DescriptorTable(SRV(t0), visibility=SHADER_VISIBILITY_PIXEL)"
cbuffer Size : register(b0) { float2 outSize; float2 inSize; };
Texture2D<float4> layer : register(t0);
struct V { float4 at : SV_Position; };
[RootSignature(RS)]
V vs(uint id : SV_VertexID) {
    V v;
    float2 uv = float2((id << 1) & 2, id & 2);
    v.at = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return v;
}
static const float PI = 3.14159265;
float lanczos2(float x) {
    x = abs(x);
    if (x < 1e-5) return 1.0;
    if (x >= 2.0) return 0.0;
    float px = PI * x;
    return 2.0 * sin(px) * sin(px * 0.5) / (px * px);
}
[RootSignature(RS)]
float4 ps(V v) : SV_Target {
    float2 scale = inSize / outSize;               // 1.5 for 2560x1440
    float2 p = v.at.xy * scale;                     // this pixel's centre in the layer
    int2 c = int2(floor(p));
    float4 sum = 0;
    float wsum = 0;
    float4 lo = 1e30, hi = -1e30;
    [unroll] for (int j = -3; j <= 3; j++) {
        float wy = lanczos2((c.y + j + 0.5 - p.y) / scale.y);
        [unroll] for (int i = -3; i <= 3; i++) {
            float wx = lanczos2((c.x + i + 0.5 - p.x) / scale.x);
            int2 at = clamp(c + int2(i, j), int2(0, 0), int2(inSize) - 1);
            float4 t = layer.Load(int3(at, 0));
            float w = wx * wy;
            sum += t * w;
            wsum += w;
            // The texels nearest the centre bound the result (no ringing
            // halo around glyphs and lines).
            if (abs(c.x + i + 0.5 - p.x) <= 1.0 && abs(c.y + j + 0.5 - p.y) <= 1.0) {
                lo = min(lo, t);
                hi = max(hi, t);
            }
        }
    }
    float4 o = clamp(sum / wsum, lo, hi);
    o.a = saturate(o.a);
    o.rgb = max(o.rgb, 0);
    return o;
}
"#;

fn compile(entry: PCSTR, target: PCSTR) -> windows::core::Result<ID3DBlob> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; the out pointers are ours.
    let made = unsafe {
        D3DCompile(
            SOURCE.as_ptr().cast(),
            SOURCE.len(),
            s!("ui_ss"),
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
    if let Err(e) = made {
        let text = errors.map(|b| {
            // SAFETY: the blob's own bytes.
            let bytes = unsafe {
                std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())
            };
            String::from_utf8_lossy(bytes).into_owned()
        });
        tracing::warn!(error = %e, ?text, "UI supersampling: the filter does not compile");
        return Err(e);
    }
    code.ok_or_else(windows::core::Error::empty)
}

struct Layer {
    color: ID3D12Resource,
    depth: ID3D12Resource,
    root: ID3D12RootSignature,
    vs: ID3DBlob,
    ps: ID3DBlob,
    views: ID3D12DescriptorHeap,
    psos: std::collections::HashMap<i32, ID3D12PipelineState>,
    /// The frame the depth layer was last cleared in.
    depth_cleared: u64,
}
// SAFETY: D3D12 objects are free-threaded; used under `LAYER`'s lock.
unsafe impl Send for Layer {}

static LAYER: Mutex<Option<Layer>> = Mutex::new(None);

fn depth_view() -> D3D12_DEPTH_STENCIL_VIEW_DESC {
    D3D12_DEPTH_STENCIL_VIEW_DESC {
        Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
        Flags: D3D12_DSV_FLAG_NONE,
        Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_DSV { MipSlice: 0 },
        },
    }
}

fn texture(
    host: &Host,
    format: DXGI_FORMAT,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
    clear: D3D12_CLEAR_VALUE,
) -> windows::core::Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(WIDTH),
        Height: HEIGHT,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a committed texture on the default heap; the out pointer is ours.
    unsafe {
        host.device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &desc,
            state,
            Some(&clear),
            &mut made,
        )?;
    }
    made.ok_or_else(windows::core::Error::empty)
}

fn make(host: &Host) -> windows::core::Result<Layer> {
    let color = texture(
        host,
        DXGI_FORMAT_R16G16B16A16_FLOAT,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_CLEAR_VALUE {
            Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            Anonymous: D3D12_CLEAR_VALUE_0 { Color: [0.0; 4] },
        },
    )?;
    let depth = texture(
        host,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
        D3D12_CLEAR_VALUE {
            Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            Anonymous: D3D12_CLEAR_VALUE_0 {
                DepthStencil: D3D12_DEPTH_STENCIL_VALUE { Depth: 1.0, Stencil: 0 },
            },
        },
    )?;
    let (vs, ps) = (compile(s!("vs"), s!("vs_5_1"))?, compile(s!("ps"), s!("ps_5_1"))?);
    // SAFETY: the blobs' own bytes; a live device and texture.
    unsafe {
        let bytes =
            std::slice::from_raw_parts(vs.GetBufferPointer().cast::<u8>(), vs.GetBufferSize());
        let root: ID3D12RootSignature = host.device.CreateRootSignature(0, bytes)?;
        let views: ID3D12DescriptorHeap =
            host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
        let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MipLevels: 1,
                    ..Default::default()
                },
            },
        };
        host.device.CreateShaderResourceView(
            &color,
            Some(&srv),
            views.GetCPUDescriptorHandleForHeapStart(),
        );
        tracing::info!(
            "UI supersampling: a 3840x2160 layer (RGBA16F, 64 MB) and its depth-stencil (D32S8, 64 MB) made; Lanczos-2 down to the output"
        );
        Ok(Layer {
            color,
            depth,
            root,
            vs,
            ps,
            views,
            psos: std::collections::HashMap::new(),
            depth_cleared: u64::MAX,
        })
    }
}

/// The layer's colour and depth textures for a UI pass, made on first use;
/// the colour cleared to transparent if `clear`, the depth once a frame.
/// `None` (and scaling from then on) if they cannot be made.
pub(crate) fn begin(
    list: &HostList,
    color: bool,
    clear: bool,
    depth: bool,
) -> Option<(Option<ID3D12Resource>, Option<ID3D12Resource>)> {
    let host = crate::host::host()?;
    let mut guard = LAYER.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        match make(host) {
            Ok(layer) => *guard = Some(layer),
            Err(e) => {
                tracing::warn!(error = %e, "UI supersampling off: its layer could not be made; the UI is scaled");
                FAILED.store(true, std::sync::atomic::Ordering::Relaxed);
                return None;
            }
        }
    }
    let layer = guard.as_mut()?;
    let color = color.then(|| {
        list.keep(&layer.color);
        if clear {
            let rtv = host.rtv(Some(&layer.color), None);
            // SAFETY: an open list, a fresh view of the live layer (render target state).
            unsafe { list.list.ClearRenderTargetView(rtv, &[0.0; 4], None) };
        }
        layer.color.clone()
    });
    let depth = depth.then(|| {
        list.keep(&layer.depth);
        let frame = crate::frame::current();
        if layer.depth_cleared != frame {
            layer.depth_cleared = frame;
            let dsv = host.dsv(&layer.depth, Some(&depth_view()));
            // SAFETY: an open list, a fresh view of the live depth layer.
            unsafe {
                list.list.ClearDepthStencilView(
                    dsv,
                    D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
                    1.0,
                    0,
                    None,
                )
            };
        }
        layer.depth.clone()
    });
    Some((color, depth))
}

/// The views the host list draws into for a UI pass of this shape.
pub(crate) fn bind(list: &HostList, color: Option<&ID3D12Resource>, depth: Option<&ID3D12Resource>) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let rtv = color.map(|c| host.rtv(Some(c), None));
    let dsv = depth.map(|d| host.dsv(d, Some(&depth_view())));
    // SAFETY: an open list, fresh views of the live layers.
    unsafe {
        list.list.OMSetRenderTargets(
            u32::from(rtv.is_some()),
            rtv.as_ref().map(std::ptr::from_ref),
            false,
            dsv.as_ref().map(std::ptr::from_ref),
        )
    };
}

/// The title cleared a depth-stencil target of the output's size: the depth
/// layer is cleared alike (its rectangles scaled to the layer).
pub(crate) fn clear_depth(
    list: &HostList,
    (w, h): (u32, u32),
    flags: D3D12_CLEAR_FLAGS,
    depth: f32,
    stencil: u8,
    rects: Option<&[windows::Win32::Foundation::RECT]>,
) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let guard = LAYER.lock().unwrap_or_else(|e| e.into_inner());
    let Some(layer) = guard.as_ref() else {
        return;
    };
    list.keep(&layer.depth);
    let (sx, sy) = (WIDTH as f32 / w as f32, HEIGHT as f32 / h as f32);
    let scaled: Option<Vec<windows::Win32::Foundation::RECT>> = rects.map(|rects| {
        rects
            .iter()
            .map(|r| windows::Win32::Foundation::RECT {
                left: (r.left as f32 * sx).floor() as i32,
                top: (r.top as f32 * sy).floor() as i32,
                right: ((r.right as f32 * sx).ceil() as i32).min(WIDTH as i32),
                bottom: ((r.bottom as f32 * sy).ceil() as i32).min(HEIGHT as i32),
            })
            .collect()
    });
    let dsv = host.dsv(&layer.depth, Some(&depth_view()));
    // SAFETY: an open list, a fresh view of the live depth layer.
    unsafe {
        list.list
            .ClearDepthStencilView(dsv, flags, depth, stencil, scaled.as_deref())
    };
}

/// The layer filtered down into `target` (`format`, `size`), which is in the
/// render target state; the layer is in it again after.
pub(crate) fn resolve(list: &HostList, target: &ID3D12Resource, format: u32, size: (u32, u32)) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let mut guard = LAYER.lock().unwrap_or_else(|e| e.into_inner());
    let Some(layer) = guard.as_mut() else {
        return;
    };
    let format = DXGI_FORMAT(format as i32);
    let pso = match layer.psos.entry(format.0) {
        std::collections::hash_map::Entry::Occupied(e) => e.into_mut().clone(),
        std::collections::hash_map::Entry::Vacant(e) => {
            // SAFETY: live device, root signature and shader blobs.
            let made = unsafe {
                let code = |b: &ID3DBlob| D3D12_SHADER_BYTECODE {
                    pShaderBytecode: b.GetBufferPointer(),
                    BytecodeLength: b.GetBufferSize(),
                };
                let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&layer.root),
                    VS: code(&layer.vs),
                    PS: code(&layer.ps),
                    SampleMask: u32::MAX,
                    RasterizerState: D3D12_RASTERIZER_DESC {
                        FillMode: D3D12_FILL_MODE_SOLID,
                        CullMode: D3D12_CULL_MODE_NONE,
                        ..Default::default()
                    },
                    PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                    NumRenderTargets: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    ..Default::default()
                };
                desc.RTVFormats[0] = format;
                let rt = &mut desc.BlendState.RenderTarget[0];
                rt.BlendEnable = true.into();
                rt.SrcBlend = D3D12_BLEND_ONE;
                rt.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
                rt.BlendOp = D3D12_BLEND_OP_ADD;
                rt.SrcBlendAlpha = D3D12_BLEND_ONE;
                rt.DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA;
                rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
                rt.LogicOp = D3D12_LOGIC_OP_NOOP;
                rt.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
                host.device.CreateGraphicsPipelineState::<ID3D12PipelineState>(&desc)
            };
            match made {
                Ok(pso) => e.insert(pso).clone(),
                Err(err) => {
                    tracing::warn!(error = %err, format = format.0, "UI supersampling off: no filter pipeline for this target; the UI is scaled");
                    FAILED.store(true, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
            }
        }
    };
    let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_RTV { MipSlice: 0, PlaneSlice: 0 },
        },
    };
    let rtv = host.rtv(Some(target), Some(&rtv_desc));
    list.keep(&layer.color);
    list.keep(&layer.views);
    list.keep(&pso);
    let constants = [size.0 as f32, size.1 as f32, WIDTH as f32, HEIGHT as f32];
    let l = &list.list;
    // SAFETY: an open list; the layer is in the render target state and goes
    // back to it; the target is in the render target state (the caller's).
    unsafe {
        l.ResourceBarrier(&[crate::host::transition(
            &layer.color,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        )]);
        l.OMSetRenderTargets(1, Some(&rtv), false, None);
        l.SetDescriptorHeaps(&[Some(layer.views.clone())]);
        l.SetGraphicsRootSignature(&layer.root);
        l.SetPipelineState(&pso);
        l.SetGraphicsRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
        l.SetGraphicsRootDescriptorTable(1, layer.views.GetGPUDescriptorHandleForHeapStart());
        l.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        l.RSSetViewports(&[D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: size.0 as f32,
            Height: size.1 as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }]);
        l.RSSetScissorRects(&[windows::Win32::Foundation::RECT {
            left: 0,
            top: 0,
            right: size.0 as i32,
            bottom: size.1 as i32,
        }]);
        l.DrawInstanced(3, 1, 0, 0);
        l.ResourceBarrier(&[crate::host::transition(
            &layer.color,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        )]);
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::info!(
            width = size.0,
            height = size.1,
            format = format.0,
            "UI supersampling active: the 3840x2160 UI layer filtered down (Lanczos-2)"
        )
    });
}
