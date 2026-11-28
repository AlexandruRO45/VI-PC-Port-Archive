//! Mesh emulation, the drawing half: a vertex program that reads what the compute form of a
//! mesh program wrote ([`super::MeshEmulation`], `lower::set_mesh_as_compute`) and hands it to
//! the pixel program, for a non-indexed triangle-list draw of `3 * groups * max_primitives`
//! vertices.
//!
//! Vertex `n` of the draw is corner `n % 3` of primitive `p = n / 3`: its vertex index is dword
//! `n` of the index buffer (already offset by its group), its vertex outputs the vertex's
//! dwords in the vertex buffer and its primitive outputs primitive `p`'s dwords in the
//! primitive buffer. A culled primitive has three equal indices: no area. The stages link by
//! semantic, so the rows here need not be the mesh program's.

use super::bitcode::{Attr, Bin, Cast, Term};
use super::container::SigElement;
use super::shader::{SLOT_MESH_IB, SLOT_MESH_PB, SLOT_MESH_VB, Shader};
use super::{HostShader, MeshElement, MeshEmulation};

/// DXIL semantic kinds a vertex program may write: arbitrary, position, clip and cull
/// distances.
fn vertex_output(kind: u8) -> bool {
    matches!(kind, 0 | 3 | 6 | 7)
}

/// `SV_CullPrimitive`.
const CULL_PRIMITIVE: u8 = 30;

/// The vertex program that draws what the compute form of a mesh program wrote.
pub fn mesh_emulation_vs(e: &MeshEmulation) -> HostShader {
    let mut s = Shader::new(false);
    let b = s.entry;
    let (i32t, f32t) = (s.t.i32, s.t.f32);
    // SV_VertexID
    s.inputs.push(SigElement {
        name: "SV_VertexID".into(),
        index: 0,
        kind: 1,
        comp: 5,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 1,
        usage: 1,
        half: false,
    });
    let args = [s.m.i32(0), s.m.i32(0), s.m.i8(0), s.m.undef(i32t)];
    let n = s.op(b, "loadInput.i32", Attr::ReadNone, i32t, 4, &args);
    let three = s.m.i32(3);
    let prim = s.m.bin(b, Bin::UDiv, n, three);
    let ib = s.root_uav_handle(SLOT_MESH_IB);
    let vb = s.root_uav_handle(SLOT_MESH_VB);
    let pb = (!e.primitive.is_empty()).then(|| s.root_uav_handle(SLOT_MESH_PB));
    // dword `word` of buffer `h`, as an f32
    let load = |s: &mut Shader, h, word| {
        let two = s.m.i32(2);
        let byte = s.m.bin(b, Bin::Shl, word, two);
        let iu = s.m.undef(i32t);
        let (mask, align) = (s.m.i8(1), s.m.i32(4));
        let res = s.t.res_ret;
        let r = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res, 139, &[h, byte, iu, mask, align]);
        s.m.extract(b, r, 0)
    };
    let vtx = load(&mut s, ib, n);
    let vtx = s.m.cast(b, Cast::Bitcast, vtx, i32t);
    // the primitive's cull bit, if the mesh program writes one
    let culled = match (pb, e.primitive.iter().position(|p| p.kind == CULL_PRIMITIVE)) {
        (Some(pb), Some(i)) => {
            let stride = s.m.i32(4 * e.primitive.len() as u32);
            let row = s.m.bin(b, Bin::Mul, prim, stride);
            let at = s.m.i32(4 * i as u32);
            let word = s.m.bin(b, Bin::Add, row, at);
            let v = load(&mut s, pb, word);
            let v = s.m.cast(b, Cast::Bitcast, v, i32t);
            let z = s.m.i32(0);
            Some(s.m.cmp(b, super::bitcode::pred::NE, v, z))
        }
        _ => None,
    };
    let mut outputs: Vec<SigElement> = Vec::new();
    // The pixel program links by register: each element keeps the row and column the mesh
    // program declared; per-primitive elements (none in the title's programs) go after the
    // vertex rows.
    let first_free = e.vertex.iter().filter_map(|v| v.row).map(|r| r + 1).max().unwrap_or(0);
    let mut next_prim_row = first_free;
    let mut emit = |s: &mut Shader, els: &[MeshElement], h, item, primitive: bool| {
        let stride = s.m.i32(4 * els.len() as u32);
        let row = s.m.bin(b, Bin::Mul, item, stride);
        for (i, el) in els.iter().enumerate() {
            if !vertex_output(el.kind) {
                continue;
            }
            let id = outputs.len() as u32;
            for c in 0..el.cols {
                let at = s.m.i32(4 * i as u32 + u32::from(c));
                let word = s.m.bin(b, Bin::Add, row, at);
                let mut v = load(s, h, word);
                // a culled primitive's position: w = 0, outside every clip plane
                if el.kind == 3 && c == 3 && let Some(cull) = culled {
                    let z = s.m.f32(0);
                    v = s.m.select(b, cull, z, v);
                }
                let (suffix, v) = if el.comp == 9 {
                    (".f32", v)
                } else {
                    (".i32", s.m.cast(b, Cast::Bitcast, v, i32t))
                };
                let args = [s.m.i32(id), s.m.i32(0), s.m.i8(c), v];
                let void = s.t.void;
                s.op(b, &format!("storeOutput{suffix}"), Attr::NoUnwind, void, 5, &args);
            }
            outputs.push(SigElement {
                name: el.name.clone(),
                index: el.index,
                kind: el.kind,
                comp: el.comp,
                // per-primitive outputs reach the pixel program unchanged
                interp: if primitive && el.kind == 0 { 1 } else { el.interp },
                row: if primitive {
                    let r = next_prim_row;
                    next_prim_row += 1;
                    Some(r)
                } else {
                    el.row
                },
                col: el.col,
                cols: el.cols,
                usage: (1 << el.cols) - 1,
                half: false,
            });
        }
    };
    emit(&mut s, &e.vertex, vb, vtx, false);
    if let Some(pb) = pb {
        emit(&mut s, &e.primitive, pb, prim, true);
    }
    let _ = f32t;
    s.flags |= super::shader::flags::UAVS_EVERY_STAGE;
    // One interpolation mode per register row: a row with an integer element is constant
    // (integers do not interpolate), its float elements with it.
    let flat_rows: Vec<u32> = outputs
        .iter()
        .filter(|o| o.comp != 9 && o.kind == 0)
        .filter_map(|o| o.row)
        .collect();
    for o in &mut outputs {
        if o.kind == 0 && o.row.is_some_and(|r| flat_rows.contains(&r)) {
            o.interp = 1;
        }
    }
    s.outputs = outputs;
    s.m.terminate(b, Term::Ret);
    HostShader {
        stage: crate::native::HwStage::Vs,
        dxil: s.finish(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        // read as unordered access: the buffers stay in that state between the compute pass
        // that writes them and the draw (UAV barriers order the two)
        root_uavs: vec![SLOT_MESH_IB, SLOT_MESH_VB]
            .into_iter()
            .chain((!e.primitive.is_empty()).then_some(SLOT_MESH_PB))
            .collect(),
        root_indexed_views: Vec::new(),
        mesh_emulation: None,
    }
}

/// Mesh emulation of an indirect mesh dispatch: one thread reads the title's record (three
/// group counts, dword 0 of the root SRV [`super::shader::SLOT_MESH_ARGS`]) and, with
/// `counted`, the record count (dword 0 of [`super::shader::SLOT_MESH_COUNT`]; none: no
/// groups), and writes to the root UAV [`super::shader::SLOT_MESH_OUT`] the dispatch of the
/// compute half (`g, 1, 1`, `g` the groups clamped to `most`) and the draw of the draw half
/// (`3 * g * prims` vertices, one instance).
pub fn mesh_args_cs(prims: u32, most: u32, counted: bool) -> HostShader {
    use super::shader::{SLOT_MESH_ARGS, SLOT_MESH_COUNT, SLOT_MESH_OUT};
    let mut s = Shader::new(false);
    s.threads = Some([1, 1, 1]);
    let b = s.entry;
    let i32t = s.t.i32;
    let load = |s: &mut Shader, h, word: u32| {
        let byte = s.m.i32(4 * word);
        let iu = s.m.undef(i32t);
        let (mask, align) = (s.m.i8(1), s.m.i32(4));
        let res = s.t.res_ret;
        let r = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res, 139, &[h, byte, iu, mask, align]);
        let v = s.m.extract(b, r, 0);
        s.m.cast(b, Cast::Bitcast, v, i32t)
    };
    let args = s.root_srv_handle(SLOT_MESH_ARGS);
    let (x, y, z) = (load(&mut s, args, 0), load(&mut s, args, 1), load(&mut s, args, 2));
    let xy = s.m.bin(b, Bin::Mul, x, y);
    let mut g = s.m.bin(b, Bin::Mul, xy, z);
    if counted {
        let count = s.root_srv_handle(SLOT_MESH_COUNT);
        let n = load(&mut s, count, 0);
        let zero = s.m.i32(0);
        let none = s.m.cmp(b, super::bitcode::pred::EQ, n, zero);
        g = s.m.select(b, none, zero, g);
    }
    let cap = s.m.i32(most);
    let g = s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[g, cap]);
    let per = s.m.i32(3 * prims);
    let vertices = s.m.bin(b, Bin::Mul, g, per);
    let out = s.root_uav_handle(SLOT_MESH_OUT);
    let (one, zero) = (s.m.i32(1), s.m.i32(0));
    for (word, v) in [g, one, one, vertices, one, zero, zero].into_iter().enumerate() {
        let byte = s.m.i32(4 * word as u32);
        let iu = s.m.undef(i32t);
        let (mask, align) = (s.m.i8(1), s.m.i32(4));
        let void = s.t.void;
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[out, byte, iu, v, iu, iu, iu, mask, align]);
    }
    s.m.terminate(b, Term::Ret);
    HostShader {
        stage: crate::native::HwStage::Cs,
        dxil: s.finish(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: if counted { vec![SLOT_MESH_ARGS, SLOT_MESH_COUNT] } else { vec![SLOT_MESH_ARGS] },
        root_uavs: vec![SLOT_MESH_OUT],
        root_indexed_views: Vec::new(),
        mesh_emulation: None,
    }
}
