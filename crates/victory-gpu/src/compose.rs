//! Two presented planes as one image: the console's display puts the second
//! (the interface) over the first (the scene), each scaled to the screen.
//! The game presents so on Series S.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{PCSTR, s};

use crate::host::Host;

static NATIVE_WIDE_OUTPUT: AtomicBool = AtomicBool::new(false);

pub fn set_native_wide_output(wide: bool) {
    NATIVE_WIDE_OUTPUT.store(wide, Ordering::Relaxed);
}

pub(crate) fn native_wide_output() -> bool {
    NATIVE_WIDE_OUTPUT.load(Ordering::Relaxed)
}

pub(crate) fn center_series_x_ui() -> bool {
    crate::world_marker::canvas_size().0 > 3840
}

/// Where a plane is shown: its source rectangle (pixels of its texture,
/// left, top, right, bottom; `None`: all of it) and its place on the screen
/// (fractions of it, the same order; `None`: all of it), as
/// `pSrcViewRects` and `pDestPlacementBase` give them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Placement {
    pub source: Option<[i32; 4]>,
    pub dest: Option<[f32; 4]>,
}

impl Placement {
    pub const WHOLE: Placement = Placement {
        source: None,
        dest: None,
    };

    /// The texture shown whole over the whole screen.
    pub(crate) fn is_whole(&self, width: u64, height: u32) -> bool {
        self.uv(width, height) == [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
    }

    pub(crate) fn center_startup_ui(self, output: (u64, u32)) -> Self {
        Self {
            dest: Self::WHOLE.center_legacy_ui((3840, 2160), output).dest,
            ..self
        }
    }

    /// Keep the legacy interface canvas proportional when spanning a wider output.
    pub(crate) fn center_legacy_ui(self, canvas: (u64, u32), output: (u64, u32)) -> Self {
        let (width, height) = output;
        let (canvas_width, canvas_height) = canvas;
        if canvas_height == 0
            || canvas_width * 9 != u64::from(canvas_height) * 16
            || height == 0
            || width * 9 <= u64::from(height) * 16
            || !self.is_whole(canvas_width, canvas_height)
        {
            return self;
        }
        let band = (u64::from(height) * 16 + 4) / 9;
        let left = (width - band) / 2;
        let dest = [
            left as f32 / width as f32,
            0.0,
            (left + band) as f32 / width as f32,
            1.0,
        ];
        Self {
            dest: Some(dest),
            ..self
        }
    }

    /// The shader's constants: the source as texture coordinates, then the
    /// place on the screen.
    pub(crate) fn uv(&self, width: u64, height: u32) -> [f32; 8] {
        let [w, h] = [width as f32, height as f32];
        let source = self.source.map_or([0.0, 0.0, 1.0, 1.0], |[l, t, r, b]| {
            [l as f32 / w, t as f32 / h, r as f32 / w, b as f32 / h]
        });
        let dest = self.dest.unwrap_or([0.0, 0.0, 1.0, 1.0]);
        [
            source[0], source[1], source[2], source[3], dest[0], dest[1], dest[2], dest[3],
        ]
    }
}

/// Root constants: scene and HUD placements, optional layer bits and shadow lift.
const CONSTANTS: u32 = 19;
const VIEWS: u32 = 5;
static HUD: std::sync::OnceLock<fn() -> HudState> = std::sync::OnceLock::new();
static LOADING: std::sync::OnceLock<fn() -> bool> = std::sync::OnceLock::new();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HudState {
    Gameplay,
    Pause,
    OtherMenu,
    Startup,
}

pub fn set_gameplay_hud_probe(probe: fn() -> HudState) {
    let _ = HUD.set(probe);
}

pub fn set_loading_ui_probe(probe: fn() -> bool) {
    let _ = LOADING.set(probe);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FrameUi {
    Game,
    Pause,
    Menu,
    Startup,
    Loading,
    Video,
}

static MOVIE_UNTIL: AtomicU64 = AtomicU64::new(0);
static STARTUP: AtomicBool = AtomicBool::new(true);

pub(crate) fn note_movie_upload() {
    if crate::world_marker::enabled() {
        let until = crate::queue::presents_so_far().saturating_add(4);
        MOVIE_UNTIL.fetch_max(until, Ordering::Relaxed);
    }
}

pub(crate) fn movie_active(frame: u64) -> bool {
    frame <= MOVIE_UNTIL.load(Ordering::Relaxed)
}

impl FrameUi {
    pub(crate) fn capture(video: bool) -> Self {
        if !center_series_x_ui() {
            return Self::Menu;
        }
        let hud = HUD.get().map_or(HudState::OtherMenu, |probe| probe());
        let startup = hud == HudState::Startup;
        let ui = Self::classify(video && startup, Self::loading(), startup, || hud);
        STARTUP.store(ui == Self::Startup, Ordering::Relaxed);
        ui
    }

    pub(crate) fn startup() -> bool {
        STARTUP.load(Ordering::Relaxed)
    }

    fn loading() -> bool {
        LOADING.get().is_some_and(|probe| probe())
    }

    fn classify(video: bool, loading: bool, startup: bool, hud: impl FnOnce() -> HudState) -> Self {
        if video {
            Self::Video
        } else if loading {
            Self::Loading
        } else if startup {
            Self::Startup
        } else {
            match hud() {
                HudState::Gameplay => Self::Game,
                HudState::Pause => Self::Pause,
                HudState::OtherMenu => Self::Menu,
                HudState::Startup => Self::Startup,
            }
        }
    }

    pub(crate) fn centers_wide_overlay(self) -> bool {
        matches!(self, Self::Startup | Self::Video)
    }
}

#[derive(Clone, Copy)]
pub(crate) enum HudLayout {
    Whole,
    FromEdges([f32; 2]),
}

impl HudLayout {
    pub(crate) fn for_present(
        wide: bool,
        ui: FrameUi,
        edges: bool,
        output: (u64, u32),
    ) -> Self {
        if !wide || edges || !matches!(ui, FrameUi::Game | FrameUi::Pause) {
            return Self::Whole;
        }
        Placement::WHOLE
            .center_legacy_ui((3840, 2160), output)
            .dest
            .map_or(Self::Whole, |[left, _, right, _]| {
                Self::FromEdges([left, right])
            })
    }

    pub(crate) fn uses_split(self) -> bool {
        !matches!(self, Self::Whole)
    }
}

const STOCK_SOURCE: &str = crate::shader_sources::COMPOSE;

pub(crate) fn fit_span(source: (u32, u32), output: (u32, u32)) -> [f32; 2] {
    let (source_width, source_height) = (source.0 as f32, source.1 as f32);
    let (output_width, output_height) = (output.0 as f32, output.1 as f32);
    let source_aspect = source_width / source_height;
    let output_aspect = output_width / output_height;
    if source_aspect > output_aspect {
        [1.0, output_aspect / source_aspect]
    } else {
        [source_aspect / output_aspect, 1.0]
    }
}

/// Where a picture fitted by `span` lies in an output of `size`: top,
/// left, width, height in pixels, as the pixel shader places it.
pub(crate) fn fit_rect(span: [f32; 2], (width, height): (u32, u32)) -> [u32; 4] {
    let w = ((span[0] * width as f32).round() as u32).min(width);
    let h = ((span[1] * height as f32).round() as u32).min(height);
    [(height - h) / 2, (width - w) / 2, w, h]
}

const SOURCE: &str = crate::shader_sources::COMPOSE_WIDE;

pub(crate) struct Composer {
    wide: bool,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    views: Vec<Slot>,
    edges: std::sync::OnceLock<Option<EdgePipeline>>,
    step: u32,
}

struct Slot {
    views: ID3D12DescriptorHeap,
    splits: std::sync::OnceLock<Option<ID3D12Resource>>,
}

struct EdgePipeline {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn edge_pipeline(device: &ID3D12Device) -> windows::core::Result<EdgePipeline> {
    let blob = compile(SOURCE, s!("find_splits"), s!("cs_5_1"))?;
    // SAFETY: the shader bytecode and root signature outlive pipeline creation.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &blob)?;
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: blob.as_ptr().cast(),
                BytecodeLength: blob.len(),
            },
            ..Default::default()
        })?;
        Ok(EdgePipeline { root, pso })
    }
}

const EDGE_DATA_LEN: u32 = 3;

fn edge_buffer(device: &ID3D12Device) -> windows::core::Result<ID3D12Resource> {
    let mut buffer = None;
    // SAFETY: the default-heap buffer holds two split coordinates and the fade flag.
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: u64::from(EDGE_DATA_LEN) * size_of::<u32>() as u64,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut buffer,
        )?;
    }
    buffer.ok_or_else(|| windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL))
}

fn edge_views(
    device: &ID3D12Device,
    heap: &ID3D12DescriptorHeap,
    step: u32,
    splits: Option<&ID3D12Resource>,
) {
    // SAFETY: the caller owns the idle descriptor heap slot.
    unsafe {
        let cpu = heap.GetCPUDescriptorHandleForHeapStart();
        let at = |i| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cpu.ptr + i * step as usize,
        };
        device.CreateShaderResourceView(
            splits,
            Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_UINT,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        NumElements: EDGE_DATA_LEN,
                        ..Default::default()
                    },
                },
            }),
            at(3),
        );
        device.CreateUnorderedAccessView(
            splits,
            None,
            Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_UINT,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        NumElements: EDGE_DATA_LEN,
                        ..Default::default()
                    },
                },
            }),
            at(4),
        );
    }
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Composer {}
// SAFETY: as above.
unsafe impl Sync for Composer {}

fn compile(source: &str, entry: PCSTR, target: PCSTR) -> windows::core::Result<Vec<u8>> {
    crate::host::compile(source, entry, target)
}

impl Composer {
    pub(crate) fn new(host: &Host, format: DXGI_FORMAT) -> windows::core::Result<Self> {
        Self::for_device(&host.device, format, center_series_x_ui())
    }

    fn for_device(device: &ID3D12Device, format: DXGI_FORMAT, wide: bool) -> windows::core::Result<Self> {
        let source = if wide { SOURCE } else { STOCK_SOURCE };
        let (vs, ps) = (
            compile(source, s!("vs"), s!("vs_5_1"))?,
            compile(source, s!("ps"), s!("ps_5_1"))?,
        );
        // SAFETY: the programs' own bytes, alive through the calls.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &vs)?;
            let code = |b: &[u8]| D3D12_SHADER_BYTECODE {
                pShaderBytecode: b.as_ptr().cast(),
                BytecodeLength: b.len(),
            };
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs),
                PS: code(&ps),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            desc.RTVFormats[0] = format;
            desc.BlendState.RenderTarget[0].RenderTargetWriteMask =
                D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
            let pso = device.CreateGraphicsPipelineState(&desc)?;
            Ok(Composer {
                wide,
                root,
                pso,
                views: Vec::new(),
                edges: std::sync::OnceLock::new(),
                step: device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV),
            })
        }
    }

    /// The completion fence protects each slot's descriptors from in-flight presents.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &mut self,
        host: &Host,
        slot: usize,
        list: &ID3D12GraphicsCommandList,
        base: (&ID3D12Resource, DXGI_FORMAT, Placement),
        overlay: Option<(&ID3D12Resource, DXGI_FORMAT, Placement)>,
        markers: Option<&ID3D12Resource>,
        hud_layout: HudLayout,
        back: &ID3D12Resource,
        (width, height): (u32, u32),
        span: [f32; 2],
    ) -> windows::core::Result<()> {
        use windows::core::Interface;
        let overlay = overlay.filter(|(resource, _, _)| resource.as_raw() != base.0.as_raw());
        let mut constants = [0u32; CONSTANTS as usize];
        constants[17..].copy_from_slice(&span.map(f32::to_bits));
        let planes = [
            Some(base),
            overlay,
            markers.map(|r| (r, DXGI_FORMAT_R8G8B8A8_UNORM, Placement::WHOLE)),
        ];
        if self.wide {
            for (i, plane) in planes[..2].iter().enumerate() {
                let Some((resource, _, placement)) = plane else {
                    continue;
                };
                // SAFETY: a live resource.
                let desc = unsafe { resource.GetDesc() };
                for (k, v) in placement
                    .uv(desc.Width, desc.Height)
                    .into_iter()
                    .enumerate()
                {
                    constants[i * 8 + k] = v.to_bits();
                }
            }
            constants[16] = u32::from(overlay.is_some()) | (u32::from(markers.is_some()) << 1);
        }
        let plane_count = if self.wide { 3 } else { 2 };
        while self.views.len() <= slot {
            let heap = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: if self.wide { VIEWS } else { 2 },
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })?
            };
            if self.wide {
                edge_views(&host.device, &heap, self.step, None);
            }
            self.views.push(Slot {
                views: heap,
                splits: std::sync::OnceLock::new(),
            });
        }
        let slot = &self.views[slot];
        let views = &slot.views;
        let edges = if let HudLayout::FromEdges(bounds) = hud_layout
            && self.wide
            && overlay.is_some()
        {
            let pipeline = self.edges.get_or_init(|| {
                edge_pipeline(&host.device)
                    .inspect_err(|error| tracing::warn!(%error, "could not prepare screen-edge HUD placement"))
                    .ok()
            });
            let splits = slot.splits.get_or_init(|| {
                let buffer = edge_buffer(&host.device)
                    .inspect_err(
                        |error| tracing::warn!(%error, "could not allocate the HUD split buffer"),
                    )
                    .ok()?;
                edge_views(&host.device, views, self.step, Some(&buffer));
                Some(buffer)
            });
            pipeline
                .as_ref()
                .zip(splits.as_ref())
                .map(|(pipeline, splits)| (pipeline, splits, bounds))
        } else {
            None
        };
        // SAFETY: an open list; the views are made in slots no frame in flight
        // reads; live textures.
        unsafe {
            let (cpu, gpu) = (
                views.GetCPUDescriptorHandleForHeapStart(),
                views.GetGPUDescriptorHandleForHeapStart(),
            );
            for (i, plane) in planes[..plane_count].iter().enumerate() {
                let at = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: cpu.ptr + (i * self.step as usize),
                };
                // Inactive layers bind null so all slots in the table are valid.
                let (resource, format) =
                    plane.map_or((None, DXGI_FORMAT_R8G8B8A8_UNORM), |(r, f, _)| (Some(r), f));
                let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV {
                            MipLevels: 1,
                            ..Default::default()
                        },
                    },
                };
                host.device
                    .CreateShaderResourceView(resource, Some(&desc), at);
            }
            let rtv = host.rtv(Some(back), None);
            list.SetDescriptorHeaps(&[Some(views.clone())]);
            if let Some((pipeline, splits, [left, right])) = edges {
                constants[12] = left.to_bits();
                constants[14] = right.to_bits();
                constants[16] |= 8;
                // The slot fence covers the buffer's decay to COMMON.
                list.ResourceBarrier(&[crate::host::transition(
                    splits,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
                list.SetComputeRootSignature(&pipeline.root);
                list.SetComputeRoot32BitConstants(0, CONSTANTS, constants.as_ptr().cast(), 0);
                list.SetComputeRootDescriptorTable(1, gpu);
                list.SetPipelineState(&pipeline.pso);
                list.Dispatch(1, 1, 1);
                list.ResourceBarrier(&[crate::host::transition(
                    splits,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                )]);
            }
            list.OMSetRenderTargets(1, Some(&rtv), false, None);
            list.SetGraphicsRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            if self.wide {
                list.SetGraphicsRoot32BitConstants(0, CONSTANTS, constants.as_ptr().cast(), 0);
                list.SetGraphicsRootDescriptorTable(1, gpu);
            } else {
                list.SetGraphicsRootDescriptorTable(0, gpu);
                let fit = [
                    span[0].to_bits(),
                    span[1].to_bits(),
                    u32::from(span != [1.0, 1.0]),
                    u32::from(overlay.is_none()),
                ];
                list.SetGraphicsRoot32BitConstants(1, fit.len() as u32, fit.as_ptr().cast(), 0);
            }
            list.IASetPrimitiveTopology(
                windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
            );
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
            list.DrawInstanced(3, 1, 0, 0);
        }
        Ok(())
    }
}

/// Select a legal float-sampled view of a display plane, preserving a typed
/// resource's format. Typeless resources use the corresponding display type.
pub(crate) fn view(d: &D3D12_RESOURCE_DESC) -> Option<DXGI_FORMAT> {
    if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || d.DepthOrArraySize != 1
        || d.SampleDesc.Count != 1
        || d.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
    {
        return None;
    }
    match d.Format.0 {
        9 => Some(DXGI_FORMAT_R16G16B16A16_FLOAT),
        23 => Some(DXGI_FORMAT_R10G10B10A2_UNORM),
        27 => Some(DXGI_FORMAT_R8G8B8A8_UNORM),
        90 => Some(DXGI_FORMAT_B8G8R8A8_UNORM),
        10 | 11 | 13 | 24 | 26 | 28 | 29 | 31 | 67 | 87 | 91 => Some(d.Format),
        _ => None,
    }
}

#[cfg(all(test, feature = "diagnostics"))]
mod tests {
    use super::*;
    use windows::core::Interface;

    fn texture(host: &Host, width: u64, height: u32) -> ID3D12Resource {
        let mut resource = None;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: width,
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        unsafe {
            host.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    None,
                    &mut resource,
                )
                .unwrap()
        };
        resource.unwrap()
    }

    #[test]
    fn wide_hud_composes_inside_the_fitted_picture() {
        let Some(host) = crate::host::host() else {
            eprintln!("skipping display-plane readback: no D3D12 device");
            return;
        };
        if crate::switch::on("VICTORY_D3D12_DEBUG") {
            host.device.cast::<ID3D12InfoQueue>().expect("D3D12 debug layer");
        }
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        let mut compositor = Composer::for_device(&host.device, format, true).unwrap();
        for _ in 0..2 {
            assert_edge_frame(host, format, &mut compositor);
        }
    }

    fn assert_edge_frame(host: &Host, format: DXGI_FORMAT, compositor: &mut Composer) {
        let base = texture(host, 16, 8);
        let overlay = texture(host, 16, 8);
        let output = texture(host, 32, 8);
        let list = host.new_list().unwrap();
        let cmds = &list.list;
        let target = D3D12_RESOURCE_STATE_RENDER_TARGET;
        let read = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        // SAFETY: all resources and their views remain live through readback.
        unsafe {
            cmds.ClearRenderTargetView(host.rtv(Some(&base), None), &[0.25, 0., 0.25, 1.], None);
            let overlay_rtv = host.rtv(Some(&overlay), None);
            cmds.ClearRenderTargetView(overlay_rtv, &[0.; 4], None);
            for (x, color) in [
                (0, [1., 0., 0., 1.]),
                (7, [0., 0., 1., 1.]),
                (15, [0., 1., 0., 1.]),
            ] {
                let rect = windows::Win32::Foundation::RECT {
                    left: x,
                    right: x + 1,
                    top: 0,
                    bottom: 1,
                };
                cmds.ClearRenderTargetView(overlay_rtv, &color, Some(&[rect]));
            }
            cmds.ResourceBarrier(&[
                crate::host::transition(&base, target, read),
                crate::host::transition(
                    &overlay,
                    target,
                    read | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                ),
            ]);
            compositor
                .record(
                    host,
                    0,
                    cmds,
                    (&base, format, Placement::WHOLE),
                    Some((&overlay, format, Placement::WHOLE)),
                    None,
                    HudLayout::FromEdges([0.25, 0.75]),
                    &output,
                    (32, 8),
                    [0.5, 1.0],
                )
                .unwrap();
            cmds.ResourceBarrier(&[crate::host::transition(
                &output,
                target,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let (buffer, footprint) =
                crate::capture::read_back(&host.device, cmds, &output).unwrap();
            list.close();
            let error = host.log_messages();
            assert!(error.is_none(), "D3D12 command recording: {error:?}");
            host.execute(&[&list]);
            let error = host.log_messages();
            assert!(error.is_none(), "D3D12 command execution: {error:?}");
            host.device.GetDeviceRemovedReason().unwrap();
            let mut mapped = std::ptr::null_mut();
            buffer.Map(0, None, Some(&mut mapped)).unwrap();
            let row =
                std::slice::from_raw_parts(mapped.cast::<u8>().add(footprint.Offset as usize), 128)
                    .to_vec();
            buffer.Unmap(0, None);
            for (x, expected) in [
                (0, [0, 0, 0, 255]),
                (8, [64, 0, 64, 255]),
                (12, [255, 0, 0, 255]),
                (15, [0, 0, 255, 255]),
                (19, [0, 255, 0, 255]),
                (23, [64, 0, 64, 255]),
                (31, [0, 0, 0, 255]),
            ] {
                assert_eq!(&row[x * 4..x * 4 + 4], &expected, "pixel {x} in {row:?}");
            }
        }
    }

    #[test]
    fn composes_scaled_premultiplied_plane_on_gpu() {
        let Some(host) = crate::host::host() else {
            eprintln!("skipping display-plane readback: no D3D12 device");
            return;
        };
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        let mut compositor = Composer::new(host, format).unwrap();
        let list = host.new_list().unwrap();
        // A half-red base at one resolution. The overlay at output resolution
        // contains transparent, half-opaque green and fully opaque blue pixels.
        let base = texture(host, 1, 1);
        let overlay = texture(host, 3, 1);
        let output = texture(host, 3, 1);
        let target = D3D12_RESOURCE_STATE_RENDER_TARGET;
        let read = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        let cmds = &list.list;
        unsafe {
            cmds.ClearRenderTargetView(host.rtv(Some(&base), None), &[0.5, 0.0, 0.0, 1.0], None);
            let overlay_rtv = host.rtv(Some(&overlay), None);
            let colors = [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.5, 0.0, 0.5],
                [0.0, 0.0, 1.0, 1.0],
            ];
            for (i, color) in colors.iter().enumerate() {
                let rect = windows::Win32::Foundation::RECT {
                    left: i as i32,
                    right: i as i32 + 1,
                    top: 0,
                    bottom: 1,
                };
                cmds.ClearRenderTargetView(overlay_rtv, color, Some(&[rect]));
            }
            cmds.ResourceBarrier(&[
                crate::host::transition(&base, target, read),
                crate::host::transition(&overlay, target, read),
            ]);
            compositor
                .record(
                    host,
                    0,
                    cmds,
                    (&base, format, Placement::WHOLE),
                    Some((&overlay, format, Placement::WHOLE)),
                    None,
                    HudLayout::Whole,
                    &output,
                    (3, 1),
                    [1.0, 1.0],
                )
                .unwrap();
            cmds.ResourceBarrier(&[crate::host::transition(
                &output,
                target,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let (buffer, footprint) =
                crate::capture::read_back(&host.device, cmds, &output).unwrap();
            list.close();
            host.execute(&[&list]);
            host.device.GetDeviceRemovedReason().unwrap();
            let mut mapped = std::ptr::null_mut();
            buffer.Map(0, None, Some(&mut mapped)).unwrap();
            let start = mapped.cast::<u8>().add(footprint.Offset as usize);
            let pixels: [u8; 12] = std::slice::from_raw_parts(start, 12).try_into().unwrap();
            buffer.Unmap(0, None);
            for (actual, expected) in pixels
                .iter()
                .zip([128, 0, 0, 255, 64, 128, 0, 255, 0, 0, 255, 255])
            {
                assert!(
                    actual.abs_diff(expected) <= 1,
                    "unexpected composite {pixels:?}"
                );
            }
            eprintln!("D3D12 display-plane readback RGBA: {pixels:?}");
        }
    }
}

#[cfg(test)]
mod placement_tests {
    use super::{FrameUi, HudLayout, HudState, Placement};

    #[test]
    fn placements_are_texture_coordinates_and_screen_fractions() {
        assert!(Placement::WHOLE.is_whole(1920, 1080));
        // A source rectangle that is the whole texture is whole too.
        let all = Placement {
            source: Some([0, 0, 1920, 1080]),
            dest: Some([0.0, 0.0, 1.0, 1.0]),
        };
        assert!(all.is_whole(1920, 1080));
        // A dynamic resolution's 1280x720 of a 1920x1080 texture.
        let part = Placement {
            source: Some([0, 0, 1280, 720]),
            dest: None,
        };
        assert!(!part.is_whole(1920, 1080));
        let uv = part.uv(1920, 1080);
        assert!(
            (uv[2] - 2.0 / 3.0).abs() < 1e-6 && (uv[3] - 2.0 / 3.0).abs() < 1e-6,
            "{uv:?}"
        );
        assert_eq!(&uv[4..], &[0.0, 0.0, 1.0, 1.0]);
        let placed = Placement {
            source: None,
            dest: Some([0.25, 0.0, 0.75, 1.0]),
        };
        assert_eq!(placed.uv(8, 8), [0.0, 0.0, 1.0, 1.0, 0.25, 0.0, 0.75, 1.0]);
    }

    #[test]
    fn startup_overlays_use_the_entire_16_by_9_picture_on_ultrawide() {
        for (width, output_width) in [(5160, 3440), (7680, 5120)] {
            let source = [0, 0, width, 2160];
            let layer = Placement {
                source: Some(source),
                dest: None,
            }
            .center_startup_ui((output_width, 1440));
            let [left, top, right, bottom] = layer.dest.unwrap();
            assert_eq!(layer.source, Some(source));
            assert!(((right - left) * output_width as f32 - 2560.0).abs() < 0.001);
            assert_eq!((top, bottom), (0.0, 1.0));
        }
    }

    #[test]
    fn startup_and_reload_keep_the_loading_movies_own_viewport() {
        for startup in [false, true] {
            let loading = FrameUi::classify(false, true, startup, || unreachable!());
            assert_eq!(loading, FrameUi::Loading);
            assert!(!loading.centers_wide_overlay());
        }
        assert!(FrameUi::classify(false, false, true, || unreachable!()).centers_wide_overlay());
        assert!(FrameUi::classify(true, true, false, || unreachable!()).centers_wide_overlay());
    }

    #[test]
    fn a_queued_present_uses_the_captured_gameplay_state() {
        let output = (5120, 1440);
        let hud = std::cell::Cell::new(HudState::OtherMenu);
        let menu = FrameUi::classify(false, false, false, || hud.get());
        hud.set(HudState::Gameplay);
        let gameplay = FrameUi::classify(false, false, false, || hud.get());
        hud.set(HudState::Pause);
        let pause = FrameUi::classify(false, false, false, || hud.get());
        assert!(!HudLayout::for_present(true, menu, false, output).uses_split());
        assert!(matches!(
            HudLayout::for_present(true, gameplay, false, output),
            HudLayout::FromEdges(_)
        ));
        assert!(matches!(
            HudLayout::for_present(true, pause, false, output),
            HudLayout::FromEdges(_)
        ));
        assert!(!HudLayout::for_present(true, pause, true, output).uses_split());
        assert!(!HudLayout::for_present(false, gameplay, true, output).uses_split());
    }

    #[test]
    fn legacy_ui_preserves_its_aspect_on_wide_outputs() {
        let ui = Placement {
            source: Some([0, 0, 3840, 2160]),
            dest: Some([0.0, 0.0, 1.0, 1.0]),
        };
        let canvas = (3840, 2160);
        for (output, band) in [
            ((5120, 1440), [0.25, 0.0, 0.75, 1.0]),
            ((3840, 1080), [0.25, 0.0, 0.75, 1.0]),
            ((3440, 1440), [440.0 / 3440.0, 0.0, 3000.0 / 3440.0, 1.0]),
        ] {
            let placed = ui.center_legacy_ui(canvas, output);
            assert_eq!(placed.dest, Some(band));
            assert_eq!(placed.source, ui.source);
        }
        assert_eq!(ui.center_legacy_ui(canvas, (2560, 1440)), ui);
        assert_eq!(
            Placement::WHOLE.center_legacy_ui((5120, 1440), (5120, 1440)),
            Placement::WHOLE
        );
        let positioned = Placement {
            dest: Some([0.25, 0.0, 0.75, 1.0]),
            ..ui
        };
        assert_eq!(
            positioned.center_legacy_ui(canvas, (5120, 1440)),
            positioned
        );
    }
}

#[cfg(test)]
mod fit_tests {
    use super::{STOCK_SOURCE, SOURCE, compile, fit_span};
    use windows::core::s;

    #[test]
    fn fits_content_inside_the_output_without_distortion() {
        let close = |actual: [f32; 2], expected: [f32; 2]| {
            assert!((actual[0] - expected[0]).abs() < 1e-6);
            assert!((actual[1] - expected[1]).abs() < 1e-6);
        };
        close(fit_span((3840, 2160), (3440, 1440)), [2560.0 / 3440.0, 1.0]);
        close(fit_span((3840, 2160), (2560, 1600)), [1.0, 0.9]);
        close(fit_span((3440, 1440), (3840, 2160)), [1.0, 32.0 / 43.0]);
        assert_eq!(fit_span((3840, 2160), (2560, 1440)), [1.0, 1.0]);
    }

    #[test]
    fn the_pictures_rectangle_in_the_output() {
        use super::fit_rect;
        // 16:9 at 1440 rows on a 3440x1440 monitor: bars of 440 at the sides.
        assert_eq!(fit_rect(fit_span((2560, 1440), (3440, 1440)), (3440, 1440)), [0, 440, 2560, 1440]);
        // On 2560x1600: bars of 80 at the top and bottom.
        assert_eq!(fit_rect(fit_span((2560, 1440), (2560, 1600)), (2560, 1600)), [80, 0, 2560, 1440]);
        // No bars: the whole output.
        assert_eq!(fit_rect([1.0, 1.0], (2560, 1440)), [0, 0, 2560, 1440]);
    }

    #[test]
    fn presentation_shaders_compile() {
        for source in [STOCK_SOURCE, SOURCE] {
            compile(source, s!("vs"), s!("vs_5_1")).unwrap();
            compile(source, s!("ps"), s!("ps_5_1")).unwrap();
        }
        compile(SOURCE, s!("find_splits"), s!("cs_5_1")).unwrap();
    }
}
