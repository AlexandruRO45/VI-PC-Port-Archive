use super::barycentric_tests::{element, pixel_with_inputs};
use super::bitcode::{Attr, Term};
use super::host::{Draw, Host};
use super::shader::Shader;
use windows::Win32::Graphics::Direct3D12::D3D12_SHADER_VISIBILITY_PIXEL;

/// Pass clip-space coordinates through to SV_Position.
fn vertex() -> Vec<u8> {
    let mut vs = Shader::new(false);
    let mut input = element("POSITION", 0, 0);
    input.usage = 15;
    vs.inputs.push(input);
    let mut output = element("SV_Position", 3, 0);
    output.usage = 15;
    output.interp = 4;
    vs.outputs.push(output);
    let zero = vs.m.i32(0);
    let undef = vs.m.undef(vs.t.i32);
    for col in 0..4 {
        let col = vs.m.i8(col);
        let value = vs.op(
            vs.entry,
            "loadInput.f32",
            Attr::ReadNone,
            vs.t.f32,
            4,
            &[zero, zero, col, undef],
        );
        vs.op(
            vs.entry,
            "storeOutput.f32",
            Attr::NoUnwind,
            vs.t.void,
            5,
            &[zero, zero, col, value],
        );
    }
    vs.m.terminate(vs.entry, Term::Ret);
    vs.finish()
}

fn quad_broadcast_shader(dpp: bool) -> super::HostShader {
    // In whole-quad mode, broadcast the x coordinate of lanes 0 and 1
    // and the y coordinate of lanes 2 and 3. Helpers have interpolated
    // coordinates even where their pixel belongs to the other triangle.
    let mut words = vec![0xBEFE_097E]; // s_wqm_b32 exec_lo, exec_lo
    for (lane, src) in [(0, 0), (1, 0), (2, 1), (3, 1)] {
        let selector = lane * 0x55;
        let dst = lane + 2;
        if dpp {
            // v_mov_b32 v[dst], v[src] quad_perm:[lane,lane,lane,lane]
            words.extend([
                0x7E00_02FA | (dst << 17),
                0xFF00_0000 | (selector << 8) | src,
            ]);
        } else {
            // ds_swizzle_b32 v[dst], v[src] offset:QUAD_PERM
            words.extend([
                0xD800_0000 | (0x35 << 18) | 0x8000 | selector,
                (dst << 24) | src,
            ]);
        }
    }
    words.extend([0xF800_180F, 0x0504_0302, 0xBF81_0000]); // export v2..v5
    pixel_with_inputs(&words, (1 << 8) | (1 << 9), &[element("SV_Position", 3, 0)]).unwrap()
}

#[test]
fn pixel_quad_broadcast_reads_helper_coordinates_at_shared_triangle_edge() {
    let vs = vertex();

    const SIZE: usize = 16;
    let a = [-1.0, -1.0, 0.5, 1.0];
    let b = [-1.0, 1.0, 0.5, 1.0];
    let c = [1.0, -1.0, 0.5, 1.0];
    let d = [1.0, 1.0, 0.5, 1.0];
    let mut failures = Vec::new();
    for (name, warp) in [("WARP", true), ("hardware", false)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {name} device; skipped");
            continue;
        };
        for (instruction, dpp) in [("ds_swizzle", false), ("DPP", true)] {
            let ps = quad_broadcast_shader(dpp);
            let root = host
                .root_signature_for(&[(&ps, D3D12_SHADER_VISIBILITY_PIXEL)])
                .unwrap();
            let pso = host.pipeline_with(&root, &vs, &ps.dxil).unwrap();
            // The harness draws one triangle per call into a cleared target. Add
            // the targets so every pixel must be owned by exactly one triangle.
            let halves = [[a, b, c], [b, c, d]].map(|triangle| {
                host.draw(
                    &root,
                    &pso,
                    &Draw {
                        roots: Vec::new(),
                        textures: &[],
                        samplers: &[],
                        vertices: triangle.as_flattened(),
                        stride: 16,
                        size: (SIZE as u32, SIZE as u32),
                        mesh_groups: 0,
                    },
                )
                .unwrap()
            });
            let mut mismatches = Vec::new();
            for y in 0..SIZE {
                for x in 0..SIZE {
                    let i = y * SIZE + x;
                    let pixel: [f32; 4] =
                        std::array::from_fn(|c| halves[0][i][c] + halves[1][i][c]);
                    let left = (x & !1) as f32 + 0.5;
                    let bottom = (y & !1) as f32 + 1.5;
                    let expected = [left, left + 1.0, bottom, bottom];
                    if pixel != expected {
                        mismatches.push((x, y, pixel, expected));
                    }
                }
            }
            if let Some(first) = mismatches.first() {
                let edge = mismatches
                    .iter()
                    .filter(|(x, y, _, _)| x / 2 == y / 2)
                    .count();
                failures.push(format!("{name} {instruction}: {} incorrect pixels, {edge} in quads spanning the diagonal; first (x, y, RGBA, expected) {first:?}", mismatches.len()));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `v_mov_b32_dpp v<dst>, v<src> quad_perm:<sel>` (all rows and banks).
fn quad_perm(dst: u32, src: u32, sel: [u32; 4]) -> [u32; 2] {
    let sel = sel[0] | sel[1] << 2 | sel[2] << 4 | sel[3] << 6;
    [0x7E00_02FA | dst << 17, 0xFF00_0000 | sel << 8 | src]
}

/// A pixel program that discards the pixels whose x and y are both odd
/// (lane 3 of every quad) the way the console's compiler does: the lanes to
/// discard become EXEC, `s_andn2` takes them out of the live mask, and a
/// branch on "no lane is left" leads to a null export. Whole quads of the
/// live mask then come back on, by `s_wqm exec, live`, or (`restored`) as
/// the console's own code does it: the branch's EXEC restored, ANDed with
/// the live mask, and `s_wqm exec, exec`. So a discarded lane runs on as a
/// helper of its quad's derivatives. Before the discard v3 = 3x + 5y; after
/// it v4 = v3 * v3; the program exports (ddx_fine(v4), ddx_fine(v3), v3,
/// v4), its derivatives taken by quad permutes. In wave32 or wave64.
fn discard_then_derivatives_words(wave64: bool, restored: bool) -> Vec<u32> {
    // (wave32, wave64) forms of the mask instructions
    let pick = |w32: u32, w64: u32| if wave64 { w64 } else { w32 };
    let mut words = vec![
        pick(0xBE8A_037E, 0xBE8A_047E), // s_mov s10 (s[10:11]), exec: the live mask
        pick(0xBEFE_097E, 0xBEFE_0A7E), // s_wqm exec, exec
        0x7E04_0F00,                    // v_cvt_u32_f32 v2, v0
        0x7E06_0F01,                    // v_cvt_u32_f32 v3, v1
        0x3604_0702,                    // v_and_b32 v2, v2, v3
        0x3604_0481,                    // v_and_b32 v2, 1, v2
        0x7D8A_0480,                    // v_cmp_ne_u32 vcc, 0, v2
        0x1006_00FF,                    // v_mul_f32 v3, 3.0, v0
        0x4040_0000,
        0x1008_02FF, // v_mul_f32 v4, 5.0, v1
        0x40A0_0000,
        0x0606_0903,                    // v_add_f32 v3, v3, v4
        pick(0xBE8C_3C6A, 0xBE8C_246A), // s_and_saveexec s12 (s[12:13]), vcc
        pick(0x8A0A_7E0A, 0x8A8A_7E0A), // s_andn2 s10, s10, exec
        0xBF84_0000,                    // s_cbranch_scc0 (the null export; set below)
    ];
    let branch = words.len() - 1;
    if restored {
        words.extend([
            pick(0x887E_0C7E, 0x88FE_0C7E), // s_or exec, exec, s12: the branch's EXEC back
            pick(0x877E_0A7E, 0x87FE_0A7E), // s_and exec, exec, s10
            pick(0xBEFE_097E, 0xBEFE_0A7E), // s_wqm exec, exec
        ]);
    } else {
        words.push(pick(0xBEFE_090A, 0xBEFE_0A0A)); // s_wqm exec, s10
    }
    words.push(0x1008_0703); // v_mul_f32 v4, v3, v3
    words.extend(quad_perm(5, 4, [1, 1, 3, 3]));
    words.extend(quad_perm(6, 4, [0, 0, 2, 2]));
    words.push(0x080A_0D05); // v_sub_f32 v5, v5, v6
    words.extend(quad_perm(6, 3, [1, 1, 3, 3]));
    words.extend(quad_perm(7, 3, [0, 0, 2, 2]));
    words.extend([
        0x080C_0F06,                    // v_sub_f32 v6, v6, v7
        pick(0x877E_0A7E, 0x87FE_0A7E), // s_and exec, exec, s10
        0xF800_180F,                    // exp mrt0 v5, v6, v3, v4 done vm
        0x0403_0605,
        0xBF81_0000, // s_endpgm
    ]);
    // the null export, in dwords past the branch
    words[branch] |= (words.len() - branch - 1) as u32;
    words.extend([
        pick(0xBEFE_0380, 0xBEFE_0480), // s_mov exec, 0
        0xF800_1890,                    // exp null off, off, off, off done vm
        0x0000_0000,
        0xBF81_0000, // s_endpgm
    ]);
    words
}

fn discard_then_derivatives_shader(wave64: bool, restored: bool) -> super::HostShader {
    let words = discard_then_derivatives_words(wave64, restored);
    pixel_program(&words, wave64)
}

/// The first instruction of `p` named `name`, by block and index.
fn find(p: &crate::ir::Program, name: &str) -> (usize, usize) {
    p.blocks
        .iter()
        .enumerate()
        .find_map(|(b, block)| Some((b, block.insts.iter().position(|i| i.name() == name)?)))
        .unwrap()
}

/// The discard's `s_andn2` is found, with the lanes the compare chose to
/// discard, and its lanes stay live: the "no lane is left" branch is never
/// taken. [`crate::structure::killing`] takes them out as the console does,
/// and so does the structure of a program that never turns whole quads on.
#[test]
fn a_pixel_discard_keeps_its_lanes_live_until_the_host_discards_them() {
    use crate::structure::{Bool, LaneExit};
    for (wave64, restored) in [(false, false), (false, true), (true, false), (true, true)] {
        let case = format!("wave64 {wave64}, restored {restored}");
        let words = discard_then_derivatives_words(wave64, restored);
        let p = crate::ir::build(&code(&words), wave64, 8).unwrap();
        let (b, i) = find(&p, if wave64 { "s_andn2_b64" } else { "s_andn2_b32" });
        let (cb, ci) = find(&p, "v_cmp_ne_u32");
        let vcc = p.blocks[cb].insts[ci]
            .write(crate::ir::Reg::S(106))
            .unwrap();
        let st = crate::structure::structure(&p).unwrap();
        assert_eq!(st.discards.len(), 1, "{case}");
        assert_eq!(st.discards.get(&(b, i)), st.masks.get(&vcc), "{case}");
        assert_ne!(st.discards[&(b, i)], Bool::TRUE);
        let LaneExit::Branch { when, .. } = st.exits[b] else {
            panic!("the discard's block ends in a branch");
        };
        assert_eq!(when, Bool::FALSE, "{case}");
        let killing = crate::structure::killing(&p).unwrap();
        assert!(killing.discards.is_empty());
        let LaneExit::Branch { when, .. } = killing.exits[b] else {
            panic!("the discard's block ends in a branch");
        };
        assert_ne!(when, Bool::FALSE, "{case}");
        // an exit that runs vector code is no discard's: `v_mov_b32 v0, 0` for
        // its `s_mov exec, 0`
        let mut other = words.clone();
        let off = if wave64 { 0xBEFE_0480 } else { 0xBEFE_0380 };
        let at = other.iter().position(|&w| w == off).unwrap();
        other[at] = 0x7E00_0280;
        let p = crate::ir::build(&code(&other), wave64, 8).unwrap();
        assert!(crate::structure::structure(&p).unwrap().discards.is_empty());
        assert!(!crate::structure::finds_discards(&p));
        // every `s_wqm` an `s_mov` of the same source: the lanes stay off
        let mut exact = words.clone();
        for w in exact.iter_mut().filter(|w| **w >> 16 == 0xBEFE) {
            let op = *w >> 8 & 0xFF;
            if op == 0x09 || op == 0x0A {
                *w = (*w & !0xFF00) | ((op - 6) << 8);
            }
        }
        let p = crate::ir::build(&code(&exact), wave64, 8).unwrap();
        assert!(
            !p.blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| i.name().starts_with("s_wqm"))
        );
        let st = crate::structure::structure(&p).unwrap();
        assert!(st.discards.is_empty(), "{case}");
    }
}

/// The same discard with `s_cbranch_scc1` past its exit, which falls
/// through to it: the branch is always taken.
#[test]
fn a_pixel_discard_branching_past_its_exit_always_branches() {
    use crate::structure::{Bool, LaneExit};
    let words = [
        0xBE8A_037E, // s_mov_b32 s10, exec_lo (the live mask)
        0xBEFE_097E, // s_wqm_b32 exec_lo, exec_lo
        0x7E04_0F00, // v_cvt_u32_f32 v2, v0
        0x3604_0481, // v_and_b32 v2, 1, v2
        0x7D8A_0480, // v_cmp_ne_u32 vcc_lo, 0, v2
        0xBE8C_3C6A, // s_and_saveexec_b32 s12, vcc_lo
        0x8A0A_7E0A, // s_andn2_b32 s10, s10, exec_lo
        0xBF85_0004, // s_cbranch_scc1 (past the null export, 4 dwords on)
        0xBEFE_0380, // s_mov_b32 exec_lo, 0
        0xF800_1890, // exp null off, off, off, off done vm
        0x0000_0000,
        0xBF81_0000, // s_endpgm
        0xBEFE_090A, // s_wqm_b32 exec_lo, s10
        0x877E_0A7E, // s_and_b32 exec_lo, exec_lo, s10
        0xF800_180F, // exp mrt0 v0, v0, v1, v1 done vm
        0x0101_0000,
        0xBF81_0000, // s_endpgm
    ];
    let p = crate::ir::build(&code(&words), false, 8).unwrap();
    let (b, i) = find(&p, "s_andn2_b32");
    let st = crate::structure::structure(&p).unwrap();
    assert_eq!(st.discards.keys().copied().collect::<Vec<_>>(), [(b, i)]);
    let LaneExit::Branch { when, .. } = st.exits[b] else {
        panic!("the discard's block ends in a branch");
    };
    assert_eq!(when, Bool::TRUE);
    let LaneExit::Branch { when, .. } = crate::structure::killing(&p).unwrap().exits[b] else {
        panic!("the discard's block ends in a branch");
    };
    assert_ne!(when, Bool::TRUE);
}

/// A discard whose lanes are known only through an `s_wqm` of another mask
/// (EXEC there is "some lane of the quad" and a compare): the lowering takes
/// that as true in a lane bit, so as lanes to discard it would take live
/// pixels out. The helper form refuses it and the program is translated as
/// the console kills its lanes.
#[test]
fn a_discard_of_lanes_found_by_their_quad_is_taken_as_the_console_kills_them() {
    let words = [
        0xBE8A_037E, // s_mov_b32 s10, exec_lo (the live mask)
        0x7E04_0F00, // v_cvt_u32_f32 v2, v0
        0x3604_0481, // v_and_b32 v2, 1, v2
        0x7D8A_0480, // v_cmp_ne_u32 vcc_lo, 0, v2 (x odd)
        0xBEFE_096A, // s_wqm_b32 exec_lo, vcc_lo
        0x7E06_0F01, // v_cvt_u32_f32 v3, v1
        0x3606_0681, // v_and_b32 v3, 1, v3
        0x7D8A_0680, // v_cmp_ne_u32 vcc_lo, 0, v3 (y odd)
        0xBE8C_3C6A, // s_and_saveexec_b32 s12, vcc_lo
        0x8A0A_7E0A, // s_andn2_b32 s10, s10, exec_lo
        0xBF84_0005, // s_cbranch_scc0 (the null export, 5 dwords on)
        0xBEFE_090A, // s_wqm_b32 exec_lo, s10
        0x877E_0A7E, // s_and_b32 exec_lo, exec_lo, s10
        0xF800_180F, // exp mrt0 v0, v0, v1, v1 done vm
        0x0101_0000,
        0xBF81_0000, // s_endpgm
        0xBEFE_0380, // s_mov_b32 exec_lo, 0
        0xF800_1890, // exp null off, off, off, off done vm
        0x0000_0000,
        0xBF81_0000, // s_endpgm
    ];
    let (c, native, p, io) = pixel_parts(&words, false);
    let st = crate::structure::structure(&p).unwrap();
    assert_eq!(st.discards.len(), 1);
    let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let refused = super::emit_program(&c, &native, &p, &st, &io, &res);
    assert!(
        matches!(&refused, Err(crate::ShaderError::Unsupported { what, .. }) if what.contains("quad")),
        "{:?}",
        refused.err()
    );
    let shader = super::emit(&c, &native, &p, &st, &io, &res).unwrap();
    // every quad has a lane of odd x, so the lanes of odd y are discarded
    for (name, warp) in [("WARP", true), ("hardware", false)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {name} device; skipped");
            continue;
        };
        let pixels = draw_target(&host, &shader);
        for y in 0..SIZE {
            for x in 0..SIZE {
                let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
                let expected = if y & 1 == 1 {
                    [0.0; 4]
                } else {
                    [fx, fx, fy, fy]
                };
                assert_eq!(pixels[y * SIZE + x], expected, "{name} ({x}, {y})");
            }
        }
    }
}

/// A mask the discard's block wrote before the discard, read as data after
/// it: on the console VCC holds the lanes the compare chose, discarded or
/// not, so `s_bcnt1` counts the discarded lanes of the wave (one a quad).
/// Here the ballot is taken ahead of the host's discard, where those lanes
/// still count: each live pixel exports at least 1. (One triangle covers
/// every pixel: a host ballot leaves out the helpers a triangle edge has.
/// WARP clips it at the target into two, whose shared edge has some, so the
/// counts are only printed there.)
#[test]
fn a_mask_written_before_a_discard_counts_the_lanes_it_discards() {
    let words = [
        0xBE8A_037E, // s_mov_b32 s10, exec_lo (the live mask)
        0xBEFE_097E, // s_wqm_b32 exec_lo, exec_lo
        0x7E04_0F00, // v_cvt_u32_f32 v2, v0
        0x7E06_0F01, // v_cvt_u32_f32 v3, v1
        0x3604_0702, // v_and_b32 v2, v2, v3
        0x3604_0481, // v_and_b32 v2, 1, v2
        0x7D8A_0480, // v_cmp_ne_u32 vcc_lo, 0, v2
        0xBE8C_3C6A, // s_and_saveexec_b32 s12, vcc_lo
        0x8A0A_7E0A, // s_andn2_b32 s10, s10, exec_lo
        0xBF84_0007, // s_cbranch_scc0 (the null export, 7 dwords on)
        0xBEFE_090A, // s_wqm_b32 exec_lo, s10
        0xBE80_0F6A, // s_bcnt1_i32_b32 s0, vcc_lo
        0x7E08_0C00, // v_cvt_f32_u32 v4, s0
        0x877E_0A7E, // s_and_b32 exec_lo, exec_lo, s10
        0xF800_180F, // exp mrt0 v4, v4, v4, v4 done vm
        0x0404_0404,
        0xBF81_0000, // s_endpgm
        0xBEFE_0380, // s_mov_b32 exec_lo, 0
        0xF800_1890, // exp null off, off, off, off done vm
        0x0000_0000,
        0xBF81_0000, // s_endpgm
    ];
    let shader = pixel_program(&words, false);
    for (name, warp) in [("WARP", true), ("hardware", false)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {name} device; skipped");
            continue;
        };
        let whole = [
            [-1.0, -1.0, 0.5, 1.0],
            [-1.0, 3.0, 0.5, 1.0],
            [3.0, -1.0, 0.5, 1.0],
        ];
        let pixels = draw(&host, &shader, &[whole]);
        let mut wrong = 0;
        let mut grid = String::new();
        for y in 0..SIZE {
            for x in 0..SIZE {
                let [n, ..] = pixels[y * SIZE + x];
                let ok = if x & y & 1 == 1 { n == 0.0 } else { n >= 1.0 };
                wrong += usize::from(!ok);
                grid.push_str(&format!("{n:3}{}", if ok { ' ' } else { '!' }));
            }
            grid.push('\n');
        }
        eprintln!("{name}: lanes counted per pixel ('!' wrong):\n{grid}");
        if !warp {
            assert_eq!(wrong, 0, "{name}: {wrong} pixels wrong");
        }
    }
}

fn code(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The side of the target [`draw_target`] draws.
const SIZE: usize = 16;

/// `ps` drawn over a target of SIZE x SIZE pixels by two triangles, each into
/// a cleared target of its own, added: every pixel is one triangle's.
fn draw_target(host: &Host, ps: &super::HostShader) -> Vec<[f32; 4]> {
    let a = [-1.0, -1.0, 0.5, 1.0];
    let b = [-1.0, 1.0, 0.5, 1.0];
    let c = [1.0, -1.0, 0.5, 1.0];
    let d = [1.0, 1.0, 0.5, 1.0];
    draw(host, ps, &[[a, b, c], [b, c, d]])
}

/// `ps` drawn over a target of SIZE x SIZE pixels by each of `triangles`
/// into a cleared target of its own, the targets added.
fn draw(host: &Host, ps: &super::HostShader, triangles: &[[[f32; 4]; 3]]) -> Vec<[f32; 4]> {
    let vs = vertex();
    let root = host
        .root_signature_for(&[(ps, D3D12_SHADER_VISIBILITY_PIXEL)])
        .unwrap();
    let pso = host.pipeline_with(&root, &vs, &ps.dxil).unwrap();
    let mut sum = vec![[0.0f32; 4]; SIZE * SIZE];
    for triangle in triangles {
        let target = host
            .draw(
                &root,
                &pso,
                &Draw {
                    roots: Vec::new(),
                    textures: &[],
                    samplers: &[],
                    vertices: triangle.as_flattened(),
                    stride: 16,
                    size: (SIZE as u32, SIZE as u32),
                    mesh_groups: 0,
                },
            )
            .unwrap();
        for (s, t) in sum.iter_mut().zip(&target) {
            for (a, b) in s.iter_mut().zip(t) {
                *a += b;
            }
        }
    }
    sum
}

/// On the console a discarded pixel whose quad has a live pixel stays in
/// EXEC as a helper (`s_wqm` of the live mask), so its neighbours'
/// derivatives read what it computes, before the discard and after it.
#[test]
fn a_discarded_pixel_stays_a_helper_of_its_quads_derivatives() {
    let v = |x: usize, y: usize| 3.0 * (x as f32 + 0.5) + 5.0 * (y as f32 + 0.5);
    let mut failures = Vec::new();
    for ((name, warp), wave64, restored) in [("WARP", true), ("hardware", false)]
        .into_iter()
        .flat_map(|d| [(d, false), (d, true)])
        .flat_map(|(d, w)| [(d, w, false), (d, w, true)])
    {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {name} device; skipped");
            continue;
        };
        let wave = if wave64 { 64 } else { 32 };
        let name = format!("{name}, wave{wave}, restored {restored}");
        let pixels = draw_target(&host, &discard_then_derivatives_shader(wave64, restored));
        let (mut wrong, mut beside, mut first) = (0, 0, None);
        for y in 0..SIZE {
            for x in 0..SIZE {
                let pixel = pixels[y * SIZE + x];
                let expected = if x & y & 1 == 1 {
                    [0.0; 4]
                } else {
                    let (left, right) = (v(x & !1, y), v(x | 1, y));
                    [
                        right * right - left * left,
                        right - left,
                        v(x, y),
                        v(x, y) * v(x, y),
                    ]
                };
                if pixel != expected {
                    wrong += 1;
                    // a live pixel in the row of a discarded one
                    beside += usize::from(y & 1 == 1 && x & 1 == 0);
                    first.get_or_insert((x, y, pixel, expected));
                }
            }
        }
        if let Some(first) = first {
            failures.push(format!(
                "{name}: {wrong} of {} pixels wrong, {beside} of them live beside a discarded one; first (x, y, RGBA, expected) {first:?}",
                SIZE * SIZE
            ));
        } else {
            eprintln!("{name}: every pixel as the console's");
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A pixel program of `words` reading its position (`SPI_PS_INPUT_ADDR`
/// POS_X_FLOAT and POS_Y_FLOAT), in wave32 or wave64, lowered in the form
/// that keeps discarded lanes on as helpers (no retry in another form).
fn pixel_program(words: &[u32], wave64: bool) -> super::HostShader {
    let (c, native, p, io) = pixel_parts(words, wave64);
    let st = crate::structure::structure(&p).unwrap();
    let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    super::emit_program(&c, &native, &p, &st, &io, &res)
        .unwrap()
        .0
}

/// The pieces [`pixel_program`] lowers, as `pixel_with_inputs` builds them
/// for a wave32 program.
fn pixel_parts(
    words: &[u32],
    wave64: bool,
) -> (
    crate::dxbc::Container<'static>,
    crate::native::NativeProgram,
    crate::ir::Program,
    crate::io::Io,
) {
    use super::*;
    use crate::native::{PsInput, StageIo, Usage};
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![PsInput {
                usage: Usage::Generic,
                row: 0,
                mask: 0b1111,
                attr: 0,
                flat: false,
                fp16: false,
                pack2: false,
                row2: 0,
            }],
            input_addr: (1 << 8) | (1 << 9),
            db_shader_control: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let mut target = element("SV_Target", 16, 0);
    target.usage = 15;
    let isg1 = container::signature(&[element("SV_Position", 3, 0)], true);
    let osg1 = container::signature(&[target], false);
    let bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
    // (a test's few bytes, for a container that outlives this call)
    let c = Container::parse(Vec::leak(bytes)).unwrap();
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let io = io::raise(&p, &native).unwrap();
    (c, native, p, io)
}
