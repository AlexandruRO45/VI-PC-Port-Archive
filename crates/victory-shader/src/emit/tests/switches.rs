use super::*;

#[test]
fn the_clean_up_switch_parses_or_runs_every_pass() {
    let (all, usual) = (super::super::bitcode::opt::ALL, super::super::bitcode::opt::DEFAULT);
    assert_eq!(usual, 63, "the passes of the builds before the wide loads");
    assert_eq!(parse_shader_opt(None), usual);
    assert_eq!(parse_shader_opt(Some("0")), 0);
    assert_eq!(parse_shader_opt(Some(" 1 ")), 1);
    assert_eq!(parse_shader_opt(Some("0x1")), 1);
    assert_eq!(parse_shader_opt(Some("127")), all);
    assert_eq!(parse_shader_opt(Some("0xffffffff")), all);
    assert_eq!(parse_shader_opt(Some("on")), usual);
}

#[test]
fn the_loop_limit_switch_parses_or_falls_back() {
    assert_eq!(parse_loop_limit(None), LOOP_LIMIT);
    assert_eq!(parse_loop_limit(Some("4096")), 4096);
    assert_eq!(parse_loop_limit(Some(" 0x1000 ")), 4096);
    assert_eq!(parse_loop_limit(Some("1")), 1);
    for bad in ["", "0", "-5", "lots", "0x", "4294967296"] {
        assert_eq!(parse_loop_limit(Some(bad)), LOOP_LIMIT, "{bad:?}");
    }
}
use super::super::container::SigElement;
use crate::native::StageIo;

/// A pixel shader writing SV_StencilRef (channel y of `exp mrtz`).
/// DXC sets ShaderFlags.StencilRef (bit 11) for a pixel shader whose
/// output signature has SV_StencilRef, and the feature bit
/// D3D_SHADER_FEATURE_STENCIL_REF (0x200) in SFI0; the validator checks
/// both against the module.
#[test]
fn a_stencil_export_declares_the_stencil_ref_feature() {
    let words = [
        0x7E00_02F2u32, // v_mov_b32 v0, 1.0
        0x7E02_0285,    // v_mov_b32 v1, 5
        0xF800_1883,
        0x0000_0100, // exp mrtz v0, v1, off, off done vm
        0xBF81_0000,
    ];
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 2,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr: 0,
            db_shader_control: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let el = |name: &str, kind, comp| SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp,
        interp: 0,
        row: None,
        col: 0,
        cols: 1,
        usage: 1,
        half: false,
    };
    let osg1 =
        container::signature(&[el("SV_Depth", 17, 9), el("SV_StencilRef", 20, 5)], false);
    let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
    let c = Container::parse(&bytes).unwrap();
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let out = emit(&c, &native, &p, &st, &io, &res).unwrap();
    // dxil.dll, where there is one, checks the flags against the module.
    #[cfg(windows)]
    if let Ok(mut v) = super::super::validator::Validator::load(
        super::super::validator::Validator::default_path().as_deref(),
    ) {
        v.validate(&mut out.dxil.clone()).unwrap();
    }
    let host = Container::parse(&out.dxil).unwrap();
    let sfi0 = host.part(FourCC::SFI0).unwrap().data;
    let features = u64::from_le_bytes(sfi0.try_into().unwrap());
    assert_ne!(features & 0x200, 0, "SFI0 {features:#x}: no StencilRef");
}

/// Which pixel programs keep the console's early depth test: those whose
/// `DB_SHADER_CONTROL` asks for it and that write neither depth nor
/// stencil, with the switch on.
#[test]
fn early_depth_is_given_where_the_console_tests_before_the_program() {
    let el = |kind| SigElement {
        name: "X".into(),
        index: 0,
        kind,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 1,
        usage: 1,
        half: false,
    };
    let target = [el(16)];
    // The title's transparent pass: early Z then late Z, kill, run for
    // no-op colour writes, depth before the program.
    let glass = 0x1450;
    assert_eq!(early_depth_of(glass, &target, true), EarlyDepth::Given);
    assert_eq!(early_depth_of(glass, &target, false), EarlyDepth::Off);
    // Early Z then late Z alone is the hardware's choice, not the title's.
    assert_eq!(early_depth_of(0x50, &target, true), EarlyDepth::NotAsked);
    assert_eq!(early_depth_of(0, &target, true), EarlyDepth::NotAsked);
    // A depth or stencil export keeps the late test.
    assert_eq!(early_depth_of(glass | 1, &target, true), EarlyDepth::Exports);
    assert_eq!(early_depth_of(glass | 4, &target, true), EarlyDepth::Exports);
    for kind in 17..=20 {
        assert_eq!(early_depth_of(glass, &[el(16), el(kind)], true), EarlyDepth::Exports);
    }
}

/// A pixel program whose console code tests depth before it declares
/// D3D12's early depth-stencil test (ShaderFlags bit 3) with
/// `VICTORY_EARLY_DEPTH` on, and not with it off nor where the console
/// tests after it; dxil.dll, where there is one, takes the declaration.
#[test]
fn the_consoles_early_depth_test_is_declared_with_the_switch() {
    let translate = |db_shader_control: u32, on: bool| {
        EARLY_DEPTH_FOR_TESTS.with(|c| c.set(Some(on)));
        let words = [
            0x7E00_02F2u32, // v_mov_b32 v0, 1.0
            0xF800_180F,
            0x0000_0000, // exp mrt0, v0, v0, v0, v0 done vm
            0xBF81_0000,
        ];
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 1,
            layout: vec![],
            used: vec![],
            io: StageIo::Ps {
                inputs: vec![],
                input_addr: 0,
                db_shader_control,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let target = SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        };
        let osg1 = container::signature(&[target], false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let outputs = signature(c.part(FourCC::OSG1).unwrap().data).unwrap();
        let lowered = lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs,
            prims: vec![],
            mesh_stride: 0,
        })
        .unwrap();
        let before = early_depth_counts();
        let out = emit(&c, &native, &p, &st, &io, &res).unwrap();
        let after = early_depth_counts();
        EARLY_DEPTH_FOR_TESTS.with(|c| c.set(None));
        (lowered.early_depth, out.dxil, before, after)
    };
    let (given, dxil, before, after) = translate(0x1450, true);
    assert!(given, "asked for and switched on: declared");
    assert!(after[0] > before[0], "counted as given");
    let (off, _, before, after) = translate(0x1450, false);
    assert!(!off, "switched off: the late test, as before");
    assert!(after[1] > before[1], "counted as left late");
    let (late, _, _, _) = translate(0, true);
    assert!(!late, "the console tests after the program: the late test");
    #[cfg(windows)]
    if let Ok(mut v) = super::super::validator::Validator::load(
        super::super::validator::Validator::default_path().as_deref(),
    ) {
        v.validate(&mut dxil.clone()).unwrap();
    }
    let _ = dxil;
}
