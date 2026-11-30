//! Quad reads in a pixel program's lane branch whose source lane is outside
//! EXEC, on WARP and the card: the host lane has left through the branch
//! unless the branch is taken by whole quads ([`super::widen`]).

use super::barycentric_tests::{element, pixel_with_inputs};
use super::helper_lane_tests::vertex;
use super::host::{Draw, Host};
use windows::Win32::Graphics::Direct3D12::D3D12_SHADER_VISIBILITY_PIXEL;

/// A pixel program that narrows EXEC to the lanes of even x and, inside the
/// branch that skips the rest, moves v2 of each lane's horizontal neighbour
/// (`quad_perm:[1,0,3,2]`: an odd-x lane, outside EXEC) into v4 by DPP with
/// the FI and bound_ctrl bits given. v2 is x, plus 4 in the lanes that run
/// the branch; v4 starts at 2. Exports v4, v2, x, y.
fn left_lane_shader(fi: bool, bound_ctrl: bool) -> super::HostShader {
    let dpp = 0xFF00_0000 | (u32::from(bound_ctrl) << 19) | (u32::from(fi) << 18) | (0xB1 << 8) | 2;
    let words = [
        0xBEFE_097E, // s_wqm_b32 exec_lo, exec_lo
        0x7E04_0300, // v_mov_b32 v2, v0
        0x7E08_02F4, // v_mov_b32 v4, 2.0
        0x7E06_0F00, // v_cvt_u32_f32 v3, v0
        0x3606_0681, // v_and_b32 v3, 1, v3
        0x7D84_0680, // v_cmp_eq_u32 vcc_lo, 0, v3
        0xBE80_3C6A, // s_and_saveexec_b32 s0, vcc_lo
        0xBF88_0003, // s_cbranch_execz past the add and the move
        0x0604_04F6, // v_add_f32 v2, 4.0, v2
        0x7E08_02FA, // v_mov_b32_dpp v4, v2 quad_perm:[1,0,3,2]
        dpp,
        0x887E_007E, // s_or_b32 exec_lo, exec_lo, s0
        0xF800_180F, // exp mrt0 v4, v2, v0, v1 done vm
        0x0100_0204,
        0xBF81_0000, // s_endpgm
    ];
    pixel_with_inputs(&words, (1 << 8) | (1 << 9), &[element("SV_Position", 3, 0)]).unwrap()
}

/// What [`left_lane_shader`] gets wrong, on WARP and the card, for each
/// `(fi, bound_ctrl)` of `variants`: drawn as one triangle over the whole
/// target (every quad whole), and as two sharing the diagonal (quads on it
/// with helper lanes, each pixel from the triangle that owns it). On the
/// console FI reads the register of the lane outside EXEC (its v2 from
/// before the branch, x + 1); without FI that lane counts as disabled,
/// giving 0 with bound_ctrl and leaving the destination as it was without.
/// Panics when neither device opens, so a test never passes without drawing.
pub(super) fn left_lane_failures(variants: &[(bool, bool)]) -> Vec<String> {
    const SIZE: usize = 16;
    let vs = vertex();
    let (a, b, c, d) = (
        [-1.0f32, -1.0, 0.5, 1.0],
        [-1.0, 1.0, 0.5, 1.0],
        [1.0, -1.0, 0.5, 1.0],
        [1.0, 1.0, 0.5, 1.0],
    );
    let whole = [[a, [-1.0, 3.0, 0.5, 1.0], [3.0, -1.0, 0.5, 1.0]]];
    let halves = [[a, b, c], [b, c, d]];
    let mut failures = Vec::new();
    let mut ran = 0;
    for (name, warp) in [("WARP", true), ("hardware", false)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {name} device; skipped");
            continue;
        };
        for &(fi, bound_ctrl) in variants {
            let ps = left_lane_shader(fi, bound_ctrl);
            let root = host
                .root_signature_for(&[(&ps, D3D12_SHADER_VISIBILITY_PIXEL)])
                .unwrap();
            let pso = host.pipeline_with(&root, &vs, &ps.dxil).unwrap();
            for (shape, triangles) in [("whole", &whole[..]), ("diagonal", &halves[..])] {
                let draws: Vec<Vec<[f32; 4]>> = triangles
                    .iter()
                    .map(|triangle| {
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
                    })
                    .collect();
                let mut wrong = 0;
                let mut seen = Vec::new();
                for y in 0..SIZE {
                    for x in 0..SIZE {
                        let i = y * SIZE + x;
                        let pixel: [f32; 4] =
                            std::array::from_fn(|ch| draws.iter().map(|d| d[i][ch]).sum());
                        let at = x as f32 + 0.5;
                        let expected = if x % 2 == 0 {
                            let moved = if fi {
                                at + 1.0
                            } else if bound_ctrl {
                                0.0
                            } else {
                                2.0
                            };
                            [moved, at + 4.0, at, y as f32 + 0.5]
                        } else {
                            [2.0, at, at, y as f32 + 0.5]
                        };
                        if pixel != expected {
                            wrong += 1;
                            if seen.len() < 4 {
                                seen.push(((x, y), pixel, expected));
                            }
                        }
                    }
                }
                if wrong > 0 {
                    failures.push(format!(
                        "{name} {shape} fi={fi} bound_ctrl={bound_ctrl}: {wrong} of {} pixels wrong; first ((x, y), RGBA, expected) {seen:?}",
                        SIZE * SIZE
                    ));
                }
            }
        }
        ran += 1;
    }
    assert!(ran > 0, "no SM 6.6 device to draw on");
    failures
}

/// A DPP move that fetches inactive lanes (FI), inside a lane branch, from
/// a lane outside EXEC: the host lane had left through the branch, and the
/// card gave the value the branch would have computed in it (x + 5) where
/// the console reads its register (x + 1).
#[test]
fn pixel_dpp_fetching_a_lane_outside_exec_in_a_lane_branch_reads_its_register() {
    let failures = left_lane_failures(&[(true, false)]);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
