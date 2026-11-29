










use super::*;
use crate::native::RootType::*;




mod waterfall;
// Helpers for the sibling test modules.
#[allow(unused_imports)]
pub(in crate::resource::tests) use waterfall::{BAD_RETRY, NOT_SELECTED, NO_LOOP, SPLIT, refusal, waterfall, word_at};
// Shared with the rest of the crate (original visibility).
#[allow(unused_imports)]
pub(crate) use waterfall::{WATERFALL_JOINED_BUFFER_WAVE32, WATERFALL_JOINED_MIXED_WAVE32, WATERFALL_LOOPED_WAVE32, cmpx_waterfall};
mod raw;
// Constants for the sibling test modules.
#[allow(unused_imports)]
pub(crate) use raw::{WATERFALL_FETCHED_WAVE32, WATERFALL_FETCHED_WAVE64, WATERFALL_INDEXED_WAVE32, WATERFALL_JOINED_WAVE32, WATERFALL_PICKED_WAVE32};

mod tracing;
// Helpers for the sibling test modules.
#[allow(unused_imports)]
pub(in crate::resource::tests) use tracing::{moves_anywhere};
const S_ENDPGM: u32 = 0xBF81_0000;

pub(super) fn track_words(words: &[u32], layout: &[RootParam], stage: HwStage) -> Resources {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = crate::ir::build(&code, false, 256).unwrap();
    track(&p, layout, stage, lanes(&p).as_ref()).unwrap()
}

/// `p` as one lane runs it, if it structures.
pub(super) fn lanes(p: &Program) -> Option<Structured> {
    crate::structure::structure(p).ok()
}

pub(super) fn param(root: RootType, user_data: u8, sgprs: u32) -> RootParam {
    RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot: 0,
    }
}

pub(super) fn at(param: usize, offset: u32) -> Address {
    Address {
        param,
        offset,
        dynamic: None,
    }
}




/// The block of `p` at byte `offset`.
pub(super) fn block_at(words: &[u32], offset: usize) -> usize {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = crate::ir::build(&code, false, 256).unwrap();
    p.blocks.iter().position(|b| b.offset == offset).unwrap()
}

/// The table offset of what the scalar load of `s` reads.
pub(super) fn table_offset(r: &Resources, s: &Source) -> u32 {
    match *s {
        Source::Loaded { load, first: 0 } => {
            r.scalar.iter().find(|x| x.0 == load).unwrap().1.offset
        }
        ref s => panic!("{s:?}"),
    }
}

#[test]
fn descriptors_read_from_the_first_lane_of_an_if_else_join_are_traced_per_path() {
    let words = WATERFALL_JOINED_WAVE32;
    let r = waterfall(words, false).unwrap();
    let image = r
        .descriptors
        .iter()
        .find(|d| matches!(d.source, Source::LanePhi { .. }))
        .unwrap();
    // The join after the else arm: lanes that ran it (lanes from 16 on)
    // take the second entry (0x20); the others come through the flow
    // block, whose join gives lanes that ran the then arm the first one
    // (0). No lane that skipped the then arm comes that way, so the
    // dwords they held before (the inputs) are not traced.
    let Source::LanePhi { block, args } = &image.source else {
        unreachable!()
    };
    assert_eq!(*block, block_at(words, 0x9c));
    let [Some(flow), Some(other)] = &args[..] else {
        panic!("{args:?}")
    };
    assert_eq!(table_offset(&r, other), 0x20);
    let Source::LanePhi { block, args } = flow else {
        panic!("{flow:?}")
    };
    assert_eq!(*block, block_at(words, 0x70));
    let [None, Some(then)] = &args[..] else {
        panic!("{args:?}")
    };
    assert_eq!(table_offset(&r, then), 0);
    // The loop's compares are of the joined dwords; still recognised.
    assert_eq!(r.waterfall.compares.len(), 4);
    assert_eq!(r.waterfall.reads.len(), 8);
    // Without the lanes' paths the join is refused.
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = crate::ir::build(&code, false, 256).unwrap();
    let layout = [param(Table, 0, 1), param(Table, 1, 1)];
    let err = track(&p, &layout, HwStage::Cs, None).unwrap_err();
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "a descriptor read from the first lane of a phi, without the lanes' paths",
                ..
            }
        ),
        "{err:?}"
    );
}

#[test]
fn descriptors_joined_from_a_per_lane_load_and_a_per_lane_choice_are_traced_per_path() {
    let words = WATERFALL_JOINED_MIXED_WAVE32;
    let r = waterfall(words, false).unwrap();
    let image = r
        .descriptors
        .iter()
        .find(|d| matches!(d.source, Source::LanePhi { .. }))
        .unwrap();
    let Source::LanePhi { block, args } = &image.source else {
        unreachable!()
    };
    assert_eq!(*block, block_at(words, 0xb8));
    let [
        Some(Source::LanePhi { args: flow, .. }),
        Some(Source::Lanes { args: picked, .. }),
    ] = &args[..]
    else {
        panic!("{args:?}")
    };
    // The then arm loads each lane's entry from the table at s0.
    let [None, Some(Source::Fetched { load, first: 0 })] = flow[..] else {
        panic!("{flow:?}")
    };
    let a = r.scalar.iter().find(|s| s.0 == load).unwrap().1;
    assert_eq!((a.param, a.offset), (0, 0));
    assert!(a.dynamic.is_some());
    // The else arm picks the first entry where vcc is set.
    let offsets: Vec<u32> = picked.iter().map(|s| table_offset(&r, s)).collect();
    assert_eq!(offsets, [0, 0x20]);
    assert_eq!(r.waterfall.compares.len(), 4);
}

#[test]
fn a_descriptor_read_from_the_first_lane_of_a_loop_phi_fails_naming_it() {
    let err = waterfall(WATERFALL_LOOPED_WAVE32, false).unwrap_err();
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "a descriptor read from the first lane of a phi at a loop header",
                ..
            }
        ),
        "{err:?}"
    );
}

#[test]
fn a_per_lane_descriptor_some_lanes_do_not_write_fails() {
    // The else arm of WATERFALL_JOINED_WAVE32 not skipped (its
    // s_cbranch_execz an s_nop): it runs with EXEC clear in the lanes
    // of the then arm, which keep the first entry; the second is not
    // every lane's.
    let mut words = WATERFALL_JOINED_WAVE32.to_vec();
    let skip = words.iter().rposition(|&w| w == 0xBF88_0008).unwrap();
    words[skip] = 0xBF80_0000;
    let err = waterfall(&words, false).unwrap_err();
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "a per-lane descriptor written where some lanes may keep the old one",
                ..
            }
        ),
        "{err:?}"
    );
}

#[test]
fn a_buffer_descriptor_joined_per_lane_is_traced_on_the_paths_of_lanes_that_load() {
    let words = WATERFALL_JOINED_BUFFER_WAVE32;
    let r = waterfall(words, false).unwrap();
    let buffer = r
        .descriptors
        .iter()
        .find(|d| matches!(d.source, Source::LanePhi { .. }))
        .unwrap();
    // The outer join: lanes from the else arm's inner join, or (below
    // 16) through the flow block.
    let Source::LanePhi { block, args } = &buffer.source else {
        unreachable!()
    };
    assert_eq!(*block, block_at(words, 0x78));
    let [
        Some(Source::LanePhi { args: flow, .. }),
        Some(Source::LanePhi {
            block: inner,
            args: nested,
        }),
    ] = &args[..]
    else {
        panic!("{args:?}")
    };
    let [None, Some(then)] = &flow[..] else {
        panic!("{flow:?}")
    };
    assert_eq!(table_offset(&r, then), 0);
    // Lanes from 24 on skip the inner arm and keep the inputs, but do
    // not load: that edge is not traced.
    assert_eq!(*inner, block_at(words, 0x74));
    let [None, Some(other)] = &nested[..] else {
        panic!("{nested:?}")
    };
    assert_eq!(table_offset(&r, other), 0x20);
    assert_eq!(r.waterfall.compares.len(), 2);
    assert_eq!(r.waterfall.reads.len(), 4);
}

#[test]
fn a_guarded_access_excludes_dead_lane_edges_at_a_join() {
    // Lanes failing `v_cmp_gt_u32` clear EXEC and take `s_cbranch_execz`
    // directly to the join block without initializing the immediate
    // sampler `s[8:11]`. The join's `image_sample_lz` is guarded by EXEC,
    // so only the arm where `s[8:11]` was built can execute it.
    let code: Vec<u8> = [
        0xBE84_0300u32, // s_mov_b32 s4, s0
        0xBE85_0380,    // s_mov_b32 s5, 0
        0xF40C_0302,
        0xFA00_0000,    // s_load_dwordx8 s[12:19], s[4:5], 0x0
        0x7E04_0D00,    // v_cvt_f32_u32 v2, v0
        0x7E06_0302,    // v_mov_b32 v3, v2
        0x7D88_0090,    // v_cmp_gt_u32 vcc_lo, 16, v0
        0xBF8C_C07F,    // s_waitcnt lgkmcnt(0)
        0x877E_6A7E,    // s_and_b32 exec_lo, exec_lo, vcc_lo
        0xBF88_0004,    // s_cbranch_execz -> join (skips 4 dwords)
        0xBE88_0380,    // s_mov_b32 s8, 0
        0xBE89_0380,    // s_mov_b32 s9, 0
        0xBE8A_0380,    // s_mov_b32 s10, 0
        0xBE8B_0380,    // s_mov_b32 s11, 0
        0xF09C_0F08,
        0x0043_0C02,    // image_sample_lz v[12:15], v[2:3], s[12:19], s[8:11]
        S_ENDPGM,
    ]
    .iter()
    .flat_map(|w| w.to_le_bytes())
    .collect();
    let p = crate::ir::build(&code, false, 256).unwrap();
    let structured = lanes(&p).expect("structured form");
    assert!(structured.guards[2][0].is_some(), "join access must carry an EXEC guard");
    let r = track(&p, &[param(Table, 0, 1)], HwStage::Cs, Some(&structured)).unwrap();
    assert!(
        r.descriptors
            .iter()
            .any(|d| d.role == Role::Sampler && d.source == Source::Constant(vec![0; 4])),
        "guarded join should resolve the immediate sampler from the live arm: {:?}",
        r.descriptors
    );
}
