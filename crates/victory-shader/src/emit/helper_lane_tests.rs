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

/// A loop over the lanes' keys, as the console compiler's waterfall loops
/// run (read the first lane's key, run the lanes holding it, take them out
/// of EXEC), with whole-quad mode putting the helper lanes in EXEC too, then
/// each lane's key broadcast from the four lanes of its quad. The key is the
/// pixel's index, so no helper shares one with a lane of the triangle drawn.
fn first_lane_loop_shader() -> super::HostShader {
    let mut words = vec![
        0xBEFE_097E, // s_wqm_b32 exec_lo, exec_lo
        0xBE94_037E, // s_mov_b32 s20, exec_lo
        0x7E0C_0F00, // v_cvt_u32_f32 v6, v0
        0x7E0E_0F01, // v_cvt_u32_f32 v7, v1
        0x340E_0E84, // v_lshlrev_b32 v7, 4, v7
        0x4A0C_0F06, // v_add_nc_u32 v6, v6, v7: the key, x + 16 y
        0x7E0E_0280, // v_mov_b32 v7, 0
        0x7E2A_0506, // loop: v_readfirstlane_b32 s21, v6
        0x7D84_0C15, // v_cmp_eq_u32 vcc_lo, s21, v6
        0xBE96_3C6A, // s_and_saveexec_b32 s22, vcc_lo
        0x7E0E_0215, // v_mov_b32 v7, s21
        0x897E_167E, // s_xor_b32 exec_lo, exec_lo, s22
        0xBF89_FFFA, // s_cbranch_execnz loop
        0xBEFE_0314, // s_mov_b32 exec_lo, s20
        0x7E0E_0D07, // v_cvt_f32_u32 v7, v7
    ];
    for lane in 0..4u32 {
        // v_mov_b32 v[2 + lane], v7 quad_perm:[lane,lane,lane,lane]
        words.extend([
            0x7E00_02FA | ((lane + 2) << 17),
            0xFF00_0000 | ((lane * 0x55) << 8) | 7,
        ]);
    }
    words.extend([0xF800_180F, 0x0504_0302, 0xBF81_0000]); // export v2..v5
    pixel_with_inputs(&words, (1 << 8) | (1 << 9), &[element("SV_Position", 3, 0)]).unwrap()
}

/// The helper lanes of a quad at the shared edge of two triangles leave a
/// first-lane loop as the console's do: with each one's own key. The host's
/// wave operations leave helper lanes out, so once only helpers are left,
/// the first lane's key is no lane's; a helper that never matched ran to the
/// loop limit and ended (a discard), and its quad's other lanes read its
/// value from a lane that was gone.
#[test]
fn helper_lanes_leave_a_first_lane_loop_with_their_own_key() {
    let vs = vertex();
    const SIZE: usize = 16;
    let a = [-1.0, -1.0, 0.5, 1.0];
    let b = [-1.0, 1.0, 0.5, 1.0];
    let c = [1.0, -1.0, 0.5, 1.0];
    let d = [1.0, 1.0, 0.5, 1.0];
    let ps = first_lane_loop_shader();
    let mut failures = Vec::new();
    for (name, warp) in [("WARP", true), ("hardware", false)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {name} device; skipped");
            continue;
        };
        let root = host
            .root_signature_for(&[(&ps, D3D12_SHADER_VISIBILITY_PIXEL)])
            .unwrap();
        let pso = host.pipeline_with(&root, &vs, &ps.dxil).unwrap();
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
                let pixel: [f32; 4] = std::array::from_fn(|c| halves[0][i][c] + halves[1][i][c]);
                let key = |x: usize, y: usize| (x + 16 * y) as f32;
                let (x0, y0) = (x & !1, y & !1);
                let expected = [
                    key(x0, y0),
                    key(x0 + 1, y0),
                    key(x0, y0 + 1),
                    key(x0 + 1, y0 + 1),
                ];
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
            failures.push(format!("{name}: {} incorrect pixels, {edge} in quads spanning the diagonal; first (x, y, RGBA, expected) {first:?}", mismatches.len()));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A helper whose quad shares its key (the quad's index here; a primitive's
/// or a material's in a title) leaves such a loop with that key, as on the
/// console: after the loop each lane reads the key its quad's four lanes
/// left with, the same in all four.
#[test]
fn helpers_sharing_their_quads_key_leave_the_loop_with_it() {
    let vs = vertex();
    const SIZE: usize = 16;
    let mut words = vec![
        0xBEFE_097E, // s_wqm_b32 exec_lo, exec_lo
        0xBE94_037E, // s_mov_b32 s20, exec_lo
        0x7E0C_0F00, // v_cvt_u32_f32 v6, v0
        0x7E0E_0F01, // v_cvt_u32_f32 v7, v1
        0x2C0C_0C81, // v_lshrrev_b32 v6, 1, v6
        0x2C0E_0E81, // v_lshrrev_b32 v7, 1, v7
        0x340E_0E83, // v_lshlrev_b32 v7, 3, v7
        0x4A0C_0F06, // v_add_nc_u32 v6, v6, v7
        0x4A0C_0C81, // v_add_nc_u32 v6, 1, v6: the key, the quad's index + 1
        0x7E0E_0280, // v_mov_b32 v7, 0
        0x7E2A_0506, // loop: v_readfirstlane_b32 s21, v6
        0x7D84_0C15, // v_cmp_eq_u32 vcc_lo, s21, v6
        0xBE96_3C6A, // s_and_saveexec_b32 s22, vcc_lo
        0x7E0E_0215, // v_mov_b32 v7, s21
        0x897E_167E, // s_xor_b32 exec_lo, exec_lo, s22
        0xBF89_FFFA, // s_cbranch_execnz loop
        0xBEFE_0314, // s_mov_b32 exec_lo, s20
        0x7E0E_0D07, // v_cvt_f32_u32 v7, v7
    ];
    for lane in 0..4u32 {
        // v_mov_b32 v[2 + lane], v7 quad_perm:[lane,lane,lane,lane]
        words.extend([
            0x7E00_02FA | ((lane + 2) << 17),
            0xFF00_0000 | ((lane * 0x55) << 8) | 7,
        ]);
    }
    words.extend([0xF800_180F, 0x0504_0302, 0xBF81_0000]); // export v2..v5
    let ps =
        pixel_with_inputs(&words, (1 << 8) | (1 << 9), &[element("SV_Position", 3, 0)]).unwrap();
    let triangles = [
        [
            [-1.0, -1.0, 0.5, 1.0],
            [-1.0, 1.0, 0.5, 1.0],
            [1.0, -1.0, 0.5, 1.0],
        ],
        [
            [-1.0, 1.0, 0.5, 1.0],
            [1.0, -1.0, 0.5, 1.0],
            [1.0, 1.0, 0.5, 1.0],
        ],
    ];
    let mut failures = Vec::new();
    for (name, warp) in [("WARP", true), ("hardware", false)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {name} device; skipped");
            continue;
        };
        let root = host
            .root_signature_for(&[(&ps, D3D12_SHADER_VISIBILITY_PIXEL)])
            .unwrap();
        let pso = host.pipeline_with(&root, &vs, &ps.dxil).unwrap();
        for (t, triangle) in triangles.iter().enumerate() {
            let texels = host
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
            let covered: Vec<(usize, [f32; 4])> = texels
                .into_iter()
                .enumerate()
                .filter(|(_, p)| *p != [0.0; 4])
                .collect();
            let wrong: Vec<_> = covered
                .iter()
                .filter(|&&(i, p)| {
                    let key = (i % SIZE / 2 + 8 * (i / SIZE / 2) + 1) as f32;
                    p != [key; 4]
                })
                .collect();
            let edge = wrong
                .iter()
                .filter(|(i, _)| i % SIZE / 2 == i / SIZE / 2)
                .count();
            if covered.is_empty() || !wrong.is_empty() {
                failures.push(format!("{name}, triangle {t}: {} covered, {} read another key ({edge} on the edge); first {:?}", covered.len(), wrong.len(), wrong.first()));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// In such a loop the lanes of the triangle drawn still take their turns:
/// the key is the pixel's row, which lanes share, and each lane counts the
/// passes it was in the loop for. A lane leaves in the pass its row's key
/// came first, so with two rows to a quad some lane waits for a second one.
#[test]
fn drawn_lanes_take_their_turn_in_a_first_lane_loop() {
    let vs = vertex();
    const SIZE: usize = 16;
    let words = [
        0xBEFE_097E, // s_wqm_b32 exec_lo, exec_lo
        0xBE94_037E, // s_mov_b32 s20, exec_lo
        0x7E0C_0F01, // v_cvt_u32_f32 v6, v1: the key, the row
        0x7E0E_0280, // v_mov_b32 v7, 0
        0x4A0E_0E81, // loop: v_add_nc_u32 v7, 1, v7
        0x7E2A_0506, // v_readfirstlane_b32 s21, v6
        0x7D84_0C15, // v_cmp_eq_u32 vcc_lo, s21, v6
        0xBE96_3C6A, // s_and_saveexec_b32 s22, vcc_lo
        0x897E_167E, // s_xor_b32 exec_lo, exec_lo, s22
        0xBF89_FFFA, // s_cbranch_execnz loop
        0xBEFE_0314, // s_mov_b32 exec_lo, s20
        0x7E04_0D07, // v_cvt_f32_u32 v2, v7
        0x7E06_0280, // v_mov_b32 v3, 0
        0x7E08_0280, // v_mov_b32 v4, 0
        0x7E0A_02F2, // v_mov_b32 v5, 1.0
        0xF800_180F,
        0x0504_0302, // export v2..v5
        0xBF81_0000,
    ];
    let ps =
        pixel_with_inputs(&words, (1 << 8) | (1 << 9), &[element("SV_Position", 3, 0)]).unwrap();
    let triangles = [
        [
            [-1.0, -1.0, 0.5, 1.0],
            [-1.0, 1.0, 0.5, 1.0],
            [1.0, -1.0, 0.5, 1.0],
        ],
        [
            [-1.0, 1.0, 0.5, 1.0],
            [1.0, -1.0, 0.5, 1.0],
            [1.0, 1.0, 0.5, 1.0],
        ],
    ];
    let mut failures = Vec::new();
    for (name, warp) in [("WARP", true), ("hardware", false)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {name} device; skipped");
            continue;
        };
        let root = host
            .root_signature_for(&[(&ps, D3D12_SHADER_VISIBILITY_PIXEL)])
            .unwrap();
        let pso = host.pipeline_with(&root, &vs, &ps.dxil).unwrap();
        for (t, triangle) in triangles.iter().enumerate() {
            let texels = host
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
            let passes: Vec<f32> = texels
                .iter()
                .filter(|p| p[3] == 1.0)
                .map(|p| p[0])
                .collect();
            let most = passes.iter().copied().fold(0.0, f32::max);
            if passes.is_empty() || passes.iter().any(|&n| n < 1.0) || most < 2.0 {
                failures.push(format!(
                    "{name}, triangle {t}: {} covered, passes from {} to {most}",
                    passes.len(),
                    passes.iter().copied().fold(f32::INFINITY, f32::min)
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Outside a loop the helper lanes get the first lane's value, as the
/// console's do: each lane broadcasts its `v_readfirstlane_b32` result over
/// its quad, and every quad holds one value, those on the shared edge with
/// their helper lanes included. (The key is offset by 1 so that a covered
/// pixel never exports zeros.) This is the host's behaviour, which the
/// translation leaves alone outside loops: it passes without the loop rule
/// too, on WARP and an RX 7900 XT, so a failure on another host is that
/// host's.
#[test]
fn a_first_lane_read_reaches_the_helper_lanes() {
    let vs = vertex();
    const SIZE: usize = 16;
    let mut words = vec![
        0xBEFE_097E, // s_wqm_b32 exec_lo, exec_lo
        0x7E0C_0F00, // v_cvt_u32_f32 v6, v0
        0x7E0E_0F01, // v_cvt_u32_f32 v7, v1
        0x340E_0E84, // v_lshlrev_b32 v7, 4, v7
        0x4A0C_0F06, // v_add_nc_u32 v6, v6, v7
        0x4A0C_0C81, // v_add_nc_u32 v6, 1, v6: the key, x + 16 y + 1
        0x7E2A_0506, // v_readfirstlane_b32 s21, v6
        0x7E0E_0C15, // v_cvt_f32_u32 v7, s21
    ];
    for lane in 0..4u32 {
        // v_mov_b32 v[2 + lane], v7 quad_perm:[lane,lane,lane,lane]
        words.extend([
            0x7E00_02FA | ((lane + 2) << 17),
            0xFF00_0000 | ((lane * 0x55) << 8) | 7,
        ]);
    }
    words.extend([0xF800_180F, 0x0504_0302, 0xBF81_0000]); // export v2..v5
    let ps =
        pixel_with_inputs(&words, (1 << 8) | (1 << 9), &[element("SV_Position", 3, 0)]).unwrap();
    let triangles = [
        [
            [-1.0, -1.0, 0.5, 1.0],
            [-1.0, 1.0, 0.5, 1.0],
            [1.0, -1.0, 0.5, 1.0],
        ],
        [
            [-1.0, 1.0, 0.5, 1.0],
            [1.0, -1.0, 0.5, 1.0],
            [1.0, 1.0, 0.5, 1.0],
        ],
    ];
    let mut failures = Vec::new();
    for (name, warp) in [("WARP", true), ("hardware", false)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {name} device; skipped");
            continue;
        };
        let root = host
            .root_signature_for(&[(&ps, D3D12_SHADER_VISIBILITY_PIXEL)])
            .unwrap();
        let pso = host.pipeline_with(&root, &vs, &ps.dxil).unwrap();
        for (t, triangle) in triangles.iter().enumerate() {
            let texels = host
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
            let covered: Vec<(usize, [f32; 4])> = texels
                .into_iter()
                .enumerate()
                .filter(|(_, p)| *p != [0.0; 4])
                .collect();
            let mixed: Vec<_> = covered
                .iter()
                .filter(|(_, p)| p.iter().any(|&v| v != p[0]))
                .collect();
            let edge = mixed
                .iter()
                .filter(|(i, _)| i % SIZE / 2 == i / SIZE / 2)
                .count();
            if covered.is_empty() || !mixed.is_empty() {
                failures.push(format!("{name}, triangle {t}: {} covered, {} with quads that differ ({edge} on the edge); first {:?}", covered.len(), mixed.len(), mixed.first()));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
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
