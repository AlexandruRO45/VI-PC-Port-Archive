//! An SCC that a branch on EXEC has settled.

use crate::ir::{EXEC, Exit, Inst, Program, Reg, Value};

/// What SCC `v`, written in block `b`, holds wherever the program reads
/// it, where the branch that ends `b` settles it.
///
/// `s_*_saveexec` and `s_*_wrexec` leave SCC = (EXEC != 0) with the EXEC
/// they write, and `s_cbranch_execz` / `s_cbranch_execnz` branch on that
/// same EXEC when nothing writes it in between. Past the edge taken with
/// EXEC = 0 the SCC is clear, past the other one it is set. It is known
/// when every instruction reading it is in a block that one edge's target
/// dominates, that target is entered from `b` alone, and no join takes it:
/// every way to a reader then enters the target last from `b`, right after
/// the write.
///
/// The console compiler reads such an SCC after a waterfall loop
/// (`s_andn2_wrexec`, `s_cbranch_execnz` back to the loop):
/// `s_cselect_b32 s, exec_lo, 0` with the SCC the loop's exit leaves clear.
/// The SCC is the console wave's, the same for every lane, so this holds
/// in the per-lane form as well, where the SCC of an operation on lane
/// masks has no value of its own.
pub(super) fn settled(p: &Program, v: Value, b: usize) -> Option<bool> {
    let block = &p.blocks[b];
    let i = block
        .insts
        .iter()
        .position(|i| i.write(Reg::Scc) == Some(v))?;
    let (write, rest) = (&block.insts[i], &block.insts[i + 1..]);
    let name = write.name();
    if !(name.contains("_saveexec_") || name.contains("_wrexec_")) {
        return None;
    }
    let exec = write.write(Reg::S(EXEC))?;
    let last = rest.last()?;
    let zero_taken = match last.name() {
        "s_cbranch_execz" => true,
        "s_cbranch_execnz" => false,
        _ => return None,
    };
    let writes_exec =
        |i: &Inst| i.write(Reg::S(EXEC)).is_some() || i.write(Reg::S(EXEC + 1)).is_some();
    if last.read(Reg::S(EXEC)) != Some(exec) || rest.iter().any(writes_exec) {
        return None;
    }
    let Exit::Branch { taken, not_taken } = block.exit else {
        return None;
    };
    let joined = |q: &crate::ir::Block| q.phis.iter().any(|phi| phi.args.contains(&v));
    if taken == not_taken || p.blocks.iter().any(joined) {
        return None;
    }
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; p.blocks.len()];
    for (n, &block) in order.iter().enumerate() {
        index[block] = n;
    }
    let idom = crate::ir::idoms(&p.blocks, &order, &index);
    let dominates = |a: usize, mut d: usize| {
        while d != a && idom[d] != d && idom[d] != usize::MAX {
            d = idom[d];
        }
        d == a
    };
    let readers: Vec<usize> = (0..p.blocks.len())
        .filter(|&q| {
            let reads = |i: &Inst| i.reads.iter().any(|r| r.1 == v);
            p.blocks[q].insts.iter().any(reads)
        })
        .collect();
    [(taken, !zero_taken), (not_taken, zero_taken)]
        .into_iter()
        .find(|&(to, _)| p.blocks[to].preds == [b] && readers.iter().all(|&q| dominates(to, q)))
        .map(|(_, set)| set)
}
