//! Overlapping fragments of a primitive-ordered pixel shader (POPS), drawn
//! with the translation's rasterizer-ordered views, beside the same image
//! accesses without POPS.

use std::collections::BTreeMap;

use super::HostShader;
use super::barycentric_tests::element;
use super::container::signature;
use super::helper_lane_tests::vertex;
use super::host::{Draw, Host, Root};
use crate::dxbc::{Container, FourCC};
use crate::native::{
    HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_DATA_D3D12_OPTIONS, D3D12_SHADER_VISIBILITY_PIXEL,
    ID3D12PipelineState, ID3D12RootSignature,
};

/// What a fragment writes where it does not read its predecessor's value
/// (negative, so that no number of layers reaches it).
const OUT_OF_ORDER: f32 = -1.0;

/// How a form of [`shader`] orders its image accesses.
#[derive(Clone, Copy, PartialEq)]
enum Form {
    /// No POPS: the accesses are not ordered.
    Unordered,
    /// POPS: the packer write before the accesses and `MSG_ORDERED_PS_DONE`
    /// after them.
    Pops,
    /// POPS with the wait for overlapped waves before the accesses, in the
    /// form Mesa's ACO compiler gives it for GFX10
    /// (`pops_await_overlapped_waves`): the overlap bit, packer ID and wave
    /// IDs of the collision SGPR, the packer write, and a loop polling
    /// `src_pops_exiting_wave_id`. The translation seeds that SGPR with the
    /// overlap bit clear, so the wait is skipped: this form shows that the
    /// sequence translates and that the seed is read from s18, not how the
    /// loop runs.
    PopsAwaitingOverlaps,
}

impl Form {
    fn name(self) -> &'static str {
        match self {
            Form::Unordered => "without POPS",
            Form::Pops => "POPS",
            Form::PopsAwaitingOverlaps => "POPS awaiting overlapped waves",
        }
    }
}

/// A pixel shader whose fragment k of a pixel (k from its depth, which is
/// (k + 0.5) / `layers`) reads the pixel's texel of an image and writes
/// k + 1 where it read k, `OUT_OF_ORDER` otherwise. Every pixel ends at
/// `layers` only if each fragment's read and write come after those of the
/// fragment before it. The target gets what the fragment read, k and what
/// it wrote. The image's table address is user data s16, so the collision
/// SGPR is s18, after the primitive mask (where the title's POPS shaders
/// read it).
fn shader(form: Form, layers: u32) -> HostShader {
    let mut words = Vec::new();
    if form == Form::Pops {
        words.push(0xB982_0019); // s_setreg_b32 hwreg(POPS_PACKER, 0, 1), s2
    }
    words.extend([
        0xBE91_0380, // s_mov_b32 s17, 0 (table address high half)
        0xF40C_0208,
        0xFA00_0000, // s_load_dwordx8 s[8:15], s[16:17], 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E06_0F00, // v_cvt_u32_f32 v3, v0 (x)
        0x7E08_0F01, // v_cvt_u32_f32 v4, v1 (y)
        0x100A_04FF,
        (layers as f32).to_bits(), // v_mul_f32 v5, layers, v2 (z)
        0x7E0A_0F05,               // v_cvt_u32_f32 v5, v5 (k)
        0x7E0A_0D05,               // v_cvt_f32_u32 v5, v5
    ]);
    if form == Form::PopsAwaitingOverlaps {
        words.extend([
            0xBF0D_9F12, // s_bitcmp1_b32 s18, 31: the wave overlaps others
            0xBF84_000E, // s_cbranch_scc0 to the image load
            0x9393_FF12,
            0x0002_001C, // s_bfe_u32 s19, s18, 0x2001c (the packer ID)
            0x9713_8113, // s_lshl1_add_u32 s19, s19, 1
            0xB993_1019, // s_setreg_b32 hwreg(POPS_PACKER, 0, 3), s19
            0x9394_FF12,
            0x000A_0010, // s_bfe_u32 s20, s18, 0xa0010 (the newest overlapped wave)
            0x8C15_FF12,
            0x0000_03FF, // s_nand_b32 s21, s18, 0x3ff
            0x8114_1514, // s_add_i32 s20, s20, s21
            0x8116_15EF, // s_add_i32 s22, src_pops_exiting_wave_id, s21
            0xBF0A_1614, // s_cmp_lt_u32 s20, s22: that wave has left
            0xBF85_0002, // s_cbranch_scc1 to the image load
            0xBF8E_FFFF, // s_sleep 0xffff
            0xBF82_FFFB, // s_branch to the s_add_i32 s22
        ]);
    }
    words.extend([
        0xF000_0F08,
        0x0002_0603, // image_load v[6:9], v[3:4], s[8:15] dmask:0xf dim:2D
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x7C04_0B06, // v_cmp_eq_f32 vcc, v6, v5
        0x0614_0AF2, // v_add_f32 v10, 1.0, v5
        0x7E16_02FF,
        OUT_OF_ORDER.to_bits(), // v_mov_b32 v11, OUT_OF_ORDER
        0x0218_150B,            // v_cndmask_b32 v12, v11, v10, vcc
        0x7E1A_0280,            // v_mov_b32 v13, 0
        0x7E1C_0280,            // v_mov_b32 v14, 0
        0x7E1E_0280,            // v_mov_b32 v15, 0
        0xF020_0F08,
        0x0002_0C03, // image_store v[12:15], v[3:4], s[8:15] dmask:0xf dim:2D
    ]);
    if form != Form::Unordered {
        words.push(0xBF90_0007); // s_sendmsg sendmsg(MSG_ORDERED_PS_DONE)
    }
    words.extend([
        0xF800_180F,
        0x0C0C_0506, // exp mrt0 v6, v5, v12, v12 done vm
        0xBF81_0000, // s_endpgm
    ]);
    // SPI_PS_INPUT_ADDR: POS_X_FLOAT, POS_Y_FLOAT and POS_Z_FLOAT in v0..v2.
    let input_addr = (1 << 8) | (1 << 9) | (1 << 10);
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 16,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 16,
            slot: 0,
        }],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr,
            // DB_SHADER_CONTROL.PRIMITIVE_ORDERED_PIXEL_SHADER.
            db_shader_control: if form == Form::Unordered { 0 } else { 1 << 16 },
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let mut target = element("SV_Target", 16, 0);
    target.usage = 15;
    let isg1 = signature(&[element("SV_Position", 3, 0)], true);
    let osg1 = signature(&[target], false);
    let bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
    let container = Container::parse(&bytes).unwrap();
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    super::emit(&container, &native, &p, &st, &io, &res).unwrap()
}

/// Whether the host runs rasterizer-ordered views.
fn rovs(host: &Host) -> bool {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: the size is that of the structure the pointer points at.
    let asked = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS,
            (&raw mut options).cast(),
            size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>() as u32,
        )
    };
    asked.is_ok() && options.ROVsSupported.as_bool()
}

/// [`shader`] translated for one form and number of layers, validated where
/// `dxil.dll` is found, and its pipeline.
struct Pipeline {
    ps: HostShader,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pipeline(host: &Host, vs: &[u8], form: Form, layers: u32) -> Pipeline {
    let ps = shader(form, layers);
    // SFI0 feature 0x1000: rasterizer-ordered views.
    let container = Container::parse(&ps.dxil).unwrap();
    let sfi0 = container.part(FourCC::SFI0).unwrap().data;
    let features = u64::from_le_bytes(sfi0.try_into().unwrap());
    let ordered = form != Form::Unordered;
    assert_eq!(features & 0x1000 != 0, ordered, "SFI0 {features:#x}");
    if let Ok(mut v) =
        super::validator::Validator::load(super::validator::Validator::default_path().as_deref())
    {
        v.validate(&mut ps.dxil.clone()).unwrap();
    }
    let root = host
        .root_signature_for(&[(&ps, D3D12_SHADER_VISIBILITY_PIXEL)])
        .unwrap();
    let pso = host.pipeline_with(&root, vs, &ps.dxil).unwrap();
    Pipeline { ps, root, pso }
}

/// One draw of a [`Pipeline`] over a `size` x `size` target.
struct Run {
    /// Pixels whose image texel did not end at `layers`.
    out_of_order: usize,
    /// Pixels whose last fragment, by the target, did not have k = `layers` - 1.
    wrong_k: usize,
    /// The final image texels by value.
    finals: BTreeMap<i64, usize>,
}

fn run(host: &Host, p: &Pipeline, layers: u32, size: u32) -> Run {
    // `layers` triangles over the whole target, the kth at depth (k + 0.5) / layers.
    let vertices: Vec<f32> = (0..layers)
        .flat_map(|k| {
            let z = (k as f32 + 0.5) / layers as f32;
            [[-1.0, -1.0], [-1.0, 3.0], [3.0, -1.0]].map(|[x, y]| [x, y, z, 1.0])
        })
        .flatten()
        .collect();
    // The table address (heap index 0) is the shader's only user data.
    let user_data = vec![0; p.ps.user_data_dwords().max(1) as usize];
    let draw = Draw {
        roots: vec![(0, Root::Constants(user_data))],
        textures: &[],
        samplers: &[],
        vertices: &vertices,
        stride: 16,
        size: (size, size),
        mesh_groups: 0,
    };
    let (target, texels) = host.draw_with_uav(&p.root, &p.pso, &draw, true).unwrap();
    let mut finals = BTreeMap::new();
    for t in &texels {
        *finals.entry(t[0] as i64).or_default() += 1;
    }
    Run {
        out_of_order: texels.iter().filter(|t| t[0] != layers as f32).count(),
        wrong_k: target
            .iter()
            .filter(|t| t[1] != (layers - 1) as f32)
            .count(),
        finals,
    }
}

/// The POPS forms must leave every pixel at its number of layers, and in
/// every form a pixel's last fragment must be the last triangle's (the
/// output merger keeps primitive order). Whether the form without POPS
/// keeps the image in order is only reported: its fragments overlap in time
/// on some devices and not on others (WARP runs them one after another).
/// Where it kept every pixel in order at a size, the POPS results at that
/// size show nothing about ordering; the test prints so, which libtest
/// shows only with `--nocapture`. A pass on WARP alone is such a case.
#[test]
fn pops_fragments_update_their_pixel_in_primitive_order() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let vs = vertex();
    let mut failures = Vec::new();
    for (name, warp) in [("WARP", true), ("hardware", false)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {name} device; skipped");
            continue;
        };
        if !rovs(&host) {
            eprintln!("{name}: no rasterizer-ordered views; skipped");
            continue;
        }
        // (layers, size, draws of each form); more on a GPU, which runs
        // overlapping fragments at once.
        let mut sizes = vec![(64, 64, 1)];
        if !host.is_software() {
            sizes.push((256, 256, 4));
        }
        for (layers, size, draws) in sizes {
            let mut unordered_raced = false;
            for form in [Form::Pops, Form::PopsAwaitingOverlaps, Form::Unordered] {
                let p = pipeline(&host, &vs, form, layers);
                for n in 0..draws {
                    let r = run(&host, &p, layers, size);
                    eprintln!(
                        "{name}, {}, {layers} layers on {size}x{size}, draw {n}: {} of {} \
                         pixels out of order, {} with another last k; final values {:?}",
                        form.name(),
                        r.out_of_order,
                        size * size,
                        r.wrong_k,
                        r.finals
                    );
                    if r.wrong_k > 0 {
                        failures.push(format!(
                            "{name}, {}, {layers} layers: {} pixels' last fragment did not \
                             have k = {}",
                            form.name(),
                            r.wrong_k,
                            layers - 1
                        ));
                    }
                    if form == Form::Unordered {
                        unordered_raced |= r.out_of_order > 0;
                    } else if r.out_of_order > 0 {
                        failures.push(format!(
                            "{name}, {}, {layers} layers: {} pixels out of order, final \
                             values {:?}",
                            form.name(),
                            r.out_of_order,
                            r.finals
                        ));
                    }
                }
            }
            if !unordered_raced {
                eprintln!(
                    "{name}, {layers} layers: the form without POPS kept every pixel in order \
                     too, so the POPS results at this size show nothing about ordering"
                );
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
