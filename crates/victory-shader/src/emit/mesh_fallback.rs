//! Compute-to-draw fallback for mesh shaders on GPUs without D3D12 mesh
//! shader support (e.g. RDNA1 / FL 12_1).
//!
//! `emit_mesh_fallback` lowers a console mesh shader into a compute shader
//! (`cs_6_6`) that writes culled/active triangle indices, per-vertex outputs,
//! and per-primitive outputs into a single scratch buffer bound at
//! [`super::shader::SLOT_MESH_FALLBACK`]. `mesh_fallback_vs` generates the
//! matching `vs_6_6` that reads `SV_VertexID` from that buffer and forwards
//! the vertex (and optional primitive) outputs to the title's pixel shader.

use super::bitcode::{Attr, Bin, Cast, Term, pred};
use super::container::SigElement;
use super::lower::{self, mesh_fallback_layout};
use super::shader::{SLOT_MESH_FALLBACK, Shader};
use super::{HostShader, StaticSampler, tiled_lighting_uint_srvs};
use crate::dxbc::{Container, FourCC};
use crate::native::NativeProgram;
use crate::{HwStage, ShaderError, io, ir, resource, structure};

/// A mesh shader lowered to a compute kernel plus its output layout.
#[derive(Debug, Clone)]
pub struct MeshFallback {
    pub compute: HostShader,
    pub(crate) outputs: Vec<SigElement>,
    pub(crate) prims: Vec<SigElement>,
    pub max_vertices: u32,
    pub max_primitives: u32,
}

impl MeshFallback {
    /// Bytes per thread group in the scratch buffer at [`SLOT_MESH_FALLBACK`].
    pub fn group_bytes(&self) -> u32 {
        mesh_fallback_layout(
            self.max_vertices,
            self.max_primitives,
            self.outputs.len(),
            self.prims.len(),
        )
        .group_bytes
    }
}

/// Lowers a console mesh program into a compute shader writing to
/// [`SLOT_MESH_FALLBACK`].
pub fn emit_mesh_fallback(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<MeshFallback, ShaderError> {
    if native.stage != HwStage::Ms {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "not a mesh shader",
        });
    }
    let sig = |fourcc| -> Result<Vec<SigElement>, ShaderError> {
        match c.part(fourcc) {
            Some(part) => super::signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    let mut outputs = sig(FourCC::OSG1)?;
    for e in &mut outputs {
        e.interp = match (e.kind, e.comp) {
            (3, _) => 4,
            (0 | 6 | 7, 9) => 2,
            (0, _) => 1,
            _ => 0,
        };
    }
    let mut prims = sig(FourCC::PSG1)?;
    prims.retain(|e| !matches!(e.kind, 10 | 30));
    if !prims.is_empty() {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "mesh fallback with per-primitive outputs",
        });
    }
    let mesh_stride = match &native.io {
        crate::native::StageIo::Ms(ms) => {
            let psv = c.part(FourCC::PSV0).map(|p| p.data);
            let threads = psv
                .filter(|d| crate::dxbc::u32_at(d, 0).is_ok_and(|n| n >= 48))
                .and_then(|d| crate::dxbc::u32_at(d, 4 + 36).ok());
            threads.map_or(ms.threads, |t| {
                t.max(ms.max_vertices).max(ms.max_primitives)
            })
        }
        _ => 0,
    };
    let parts = lower::Parts {
        native,
        p,
        st,
        io,
        res,
        inputs: Vec::new(),
        outputs,
        prims,
        mesh_stride,
    };
    let lowered = lower::lower_mesh_fallback(&parts, tiled_lighting_uint_srvs(c.digest))?;
    let l = lowered.lowered;
    let compute = HostShader {
        stage: HwStage::Cs,
        dxil: l.dxil,
        user_data: l.user_data,
        static_samplers: l
            .samplers
            .iter()
            .enumerate()
            .map(|(n, &w)| {
                let mut s = StaticSampler::from_words(w);
                if l.cmp_samplers >> n & 1 != 0 {
                    s.filter |= 0x80;
                }
                s
            })
            .collect(),
        samplers: l.samplers,
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        written_root_uavs: l.written_root_uavs,
        writes_guest_memory: l.writes_guest_memory,
        root_indexed_views: res.root_indexed_views.clone(),
    };
    Ok(MeshFallback {
        compute,
        outputs: lowered.outputs,
        prims: lowered.prims,
        max_vertices: lowered.max_vertices,
        max_primitives: lowered.max_primitives,
    })
}

/// Builds the pass-through `vs_6_6` that reads vertices and indices written by
/// [`emit_mesh_fallback`] from [`SLOT_MESH_FALLBACK`].
pub fn mesh_fallback_vs(
    fallback: &MeshFallback,
    _ps: Option<&[u8]>,
) -> Result<Vec<u8>, ShaderError> {
    let layout = mesh_fallback_layout(
        fallback.max_vertices,
        fallback.max_primitives,
        fallback.outputs.len(),
        fallback.prims.len(),
    );
    let mut s = Shader::new(false);
    s.inputs = vec![SigElement {
        name: "SV_VertexID".into(),
        index: 0,
        kind: 1,
        comp: 5,
        cols: 1,
        col: 0,
        row: Some(0),
        interp: 0,
        usage: 1,
        half: false,
    }];
    let mut outputs = fallback.outputs.clone();
    for e in &mut outputs {
        e.interp = match (e.kind, e.comp) {
            (3, _) => 4,
            (0 | 6 | 7, 9) => 2,
            (0, _) => 1,
            _ => 0,
        };
        e.usage = (1 << e.cols) - 1;
    }
    s.outputs = outputs.clone();

    let b = s.entry;
    let i32t = s.t.i32;
    let iu = s.m.undef(i32t);
    let zero = s.m.i32(0);
    let z8 = s.m.i8(0);
    let vid = s.op(
        b,
        "loadInput.i32",
        Attr::ReadNone,
        i32t,
        4,
        &[zero, zero, z8, iu],
    );

    let k3 = s.m.i32(3);
    let k4 = s.m.i32(4);
    let k12 = s.m.i32(12);
    let max_p = s.m.i32(fallback.max_primitives.max(1));
    let gbytes = s.m.i32(layout.group_bytes);
    let voff = s.m.i32(layout.v_offset);
    let vstride = s.m.i32(layout.v_stride);

    let prim_global = s.m.bin(b, Bin::UDiv, vid, k3);
    let corner = s.m.bin(b, Bin::URem, vid, k3);
    let group_id = s.m.bin(b, Bin::UDiv, prim_global, max_p);
    let prim_local = s.m.bin(b, Bin::URem, prim_global, max_p);
    let group_base = s.m.bin(b, Bin::Mul, group_id, gbytes);

    let p_off = s.m.bin(b, Bin::Mul, prim_local, k12);
    let c_off = s.m.bin(b, Bin::Mul, corner, k4);
    let idx_rel = s.m.bin(b, Bin::Add, p_off, c_off);
    let idx_byte = s.m.bin(b, Bin::Add, group_base, idx_rel);

    let buf = s.root_srv_handle(SLOT_MESH_FALLBACK);
    let res_f32 = s.t.res_ret;
    let align = s.m.i32(4);
    let one_mask = s.m.i8(1);
    let loaded_idx = s.op(
        b,
        "rawBufferLoad.f32",
        Attr::ReadOnly,
        res_f32,
        139,
        &[buf, idx_byte, iu, one_mask, align],
    );
    let v_f = s.m.extract(b, loaded_idx, 0);
    let v_local = s.m.cast(b, Cast::Bitcast, v_f, i32t);
    // Clamp out-of-range indices to 0 to keep reads within the group record.
    let max_v = s.m.i32(fallback.max_vertices.max(1));
    let in_bounds = s.m.cmp(b, pred::IULT, v_local, max_v);
    let v_local = s.m.select(b, in_bounds, v_local, zero);

    let v_rel = s.m.bin(b, Bin::Mul, v_local, vstride);
    let v_base1 = s.m.bin(b, Bin::Add, group_base, voff);
    let v_base = s.m.bin(b, Bin::Add, v_base1, v_rel);

    let void = s.t.void;
    for (id, e) in outputs.iter().enumerate() {
        let attr_off = s.m.i32((id as u32) * 16);
        let byte = s.m.bin(b, Bin::Add, v_base, attr_off);
        let mask = s.m.i8(((1u32 << e.cols) - 1) as u8);
        let row = s.op(
            b,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            res_f32,
            139,
            &[buf, byte, iu, mask, align],
        );
        let id_v = s.m.i32(id as u32);
        for col in 0..e.cols {
            let f = s.m.extract(b, row, u32::from(col));
            let col_v = s.m.i8(col);
            if e.comp == 9 {
                s.op(
                    b,
                    "storeOutput.f32",
                    Attr::NoUnwind,
                    void,
                    5,
                    &[id_v, zero, col_v, f],
                );
            } else {
                let iv = s.m.cast(b, Cast::Bitcast, f, i32t);
                s.op(
                    b,
                    "storeOutput.i32",
                    Attr::NoUnwind,
                    void,
                    5,
                    &[id_v, zero, col_v, iv],
                );
            }
        }
    }
    s.m.terminate(b, Term::Ret);
    Ok(s.finish())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::{MeshIo, StageIo};

    const TRIANGLE: u32 = (2 << 20) | (1 << 10);
    const EDGE_FLAGS: u32 = (1 << 9) | (1 << 19) | (1 << 29);
    const CULL: u32 = 1 << 31;

    fn triangle_mesh_fallback(prim: u32) -> Result<MeshFallback, ShaderError> {
        let words = [
            0xD765_0001u32, // v_mbcnt_lo_u32_b32 v1, -1, 0
            0x0001_00C1,
            0x3604_0281, // v_and_b32 v2, 1, v1
            0x3606_0282, // v_and_b32 v3, 2, v1
            0x7E04_0D02, // v_cvt_f32_u32 v2, v2
            0x7E06_0D03, // v_cvt_f32_u32 v3, v3
            0x1008_04F6, // v_mul_f32 v4, 4.0, v2
            0x0608_08F3, // v_add_f32 v4, -1.0, v4
            0x100A_06F4, // v_mul_f32 v5, 2.0, v3
            0x060A_0AF3, // v_add_f32 v5, -1.0, v5
            0x7E0C_02F0, // v_mov_b32 v6, 0.5
            0x7E0E_02F2, // v_mov_b32 v7, 1.0
            0x7E12_02FF, // v_mov_b32 v9, prim
            prim,
            0xF800_0941, // exp prim v9, off, off, off done
            0x0000_0009,
            0xF800_08CF, // exp pos0 v4, v5, v6, v7 done
            0x0706_0504,
            0xBF81_0000, // s_endpgm
        ];
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 10,
            layout: vec![],
            used: vec![],
            io: StageIo::Ms(MeshIo {
                outputs: vec![],
                clip_cntl: 0,
                threads: 32,
                max_vertices: 3,
                max_primitives: 1,
                topology: 2,
                lds_bytes: 0,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let position = SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        };
        let osg1 = super::super::container::signature(&[position], false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes)?;
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
        let st = structure::structure(&p)?;
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
        let io = io::raise(&p, &native)?;
        emit_mesh_fallback(&c, &native, &p, &st, &io, &res)
    }

    #[cfg(windows)]
    fn solid_red_ps() -> HostShader {
        let mut s = Shader::new(true);
        let b = s.entry;
        let one = s.m.f32(1.0f32.to_bits());
        let zero = s.m.f32(0);
        let z32 = s.m.i32(0);
        for (col, val) in [one, zero, zero, one].into_iter().enumerate() {
            let args = [z32, z32, s.m.i8(col as u8), val];
            s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
        }
        s.outputs = vec![SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        }];
        s.m.terminate(b, Term::Ret);
        HostShader {
            stage: HwStage::Ps,
            dxil: s.finish(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            written_root_uavs: Vec::new(),
            writes_guest_memory: false,
            root_indexed_views: Vec::new(),
        }
    }

    #[test]
    fn emit_mesh_fallback_refuses_per_primitive_outputs() {
        let prim_attr = SigElement {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 1,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        };
        let psg1 = super::super::container::signature(&[prim_attr], false);
        let bytes = crate::dxbc::build(&[(FourCC::PSG1, &psg1)]);
        let c = Container::parse(&bytes).unwrap();
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 10,
            layout: vec![],
            used: vec![],
            io: StageIo::Ms(MeshIo {
                outputs: vec![],
                clip_cntl: 0,
                threads: 32,
                max_vertices: 3,
                max_primitives: 1,
                topology: 2,
                lds_bytes: 0,
            }),
            code: 0xBF81_0000u32.to_le_bytes().to_vec(),
        };
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let err = emit_mesh_fallback(&c, &native, &p, &st, &io, &res).unwrap_err();
        assert!(matches!(err, ShaderError::Unsupported { .. }), "{err:?}");
    }

    #[test]
    #[cfg(windows)]
    fn mesh_fallback_validates_and_draws_triangle() {
        use super::super::host::{Dispatch, Draw, Host, Root, View};

        let mut validator = super::super::validator::Validator::load(
            super::super::validator::Validator::default_path().as_deref(),
        )
        .ok();

        let host = Host::new(false).ok();
        let ps = solid_red_ps();

        for prim in [TRIANGLE, TRIANGLE | EDGE_FLAGS, TRIANGLE | EDGE_FLAGS | CULL] {
            let mut fb = triangle_mesh_fallback(prim).unwrap_or_else(|e| panic!("{prim:#x}: {e}"));
            let mut vs_dxil = mesh_fallback_vs(&fb, Some(&ps.dxil)).unwrap();
            if let Some(v) = validator.as_mut() {
                v.validate(&mut fb.compute.dxil)
                    .unwrap_or_else(|e| panic!("cs {prim:#x}: {e}"));
                v.validate(&mut vs_dxil)
                    .unwrap_or_else(|e| panic!("vs {prim:#x}: {e}"));
            }
            let Some(host) = host.as_ref() else {
                continue;
            };
            let (cs_root, cs_pso) = host.compute_pipeline(&fb.compute).unwrap();
            let scratch_words = vec![0u32; (fb.group_bytes() as usize).div_ceil(4)];
            let out = host
                .dispatch(
                    &cs_root,
                    &cs_pso,
                    &Dispatch {
                        roots: vec![(1, Root::Uav(0))],
                        views: &[View::RawUavData(&scratch_words)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap();

            let vs = HostShader {
                stage: HwStage::Vs,
                dxil: vs_dxil,
                user_data: Vec::new(),
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: Vec::new(),
                root_srvs: vec![SLOT_MESH_FALLBACK],
                root_uavs: Vec::new(),
                written_root_uavs: Vec::new(),
                writes_guest_memory: false,
                root_indexed_views: Vec::new(),
            };
            let (gfx_root, gfx_pso) = host.pipeline(&vs, &ps).unwrap();
            let pixels = host
                .draw(
                    &gfx_root,
                    &gfx_pso,
                &Draw {
                    size: (8, 8),
                    roots: vec![(2, Root::View { srv: true, data: out[0].clone() })],
                    textures: &[],
                    samplers: &[],
                    vertices: &[],
                    stride: 0,
                    mesh_groups: 0,
                },
            )
            .unwrap();
            let lit = pixels.iter().filter(|p| p[0] > 0.5).count();
            if prim & CULL != 0 {
                assert_eq!(lit, 0, "culled triangle drew pixels for {prim:#x}");
            } else {
                assert!(lit > 0, "triangle drew nothing for {prim:#x}");
            }
        }
    }
}
