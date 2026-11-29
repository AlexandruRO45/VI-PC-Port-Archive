//! Moved verbatim from the parent module (refactor phase 2).

use super::{Fields, Inst, Known, LaneExit, Operand, Reg, Site, Source, Sum, Term, Tracer};

impl<'a> Tracer<'a> {
    /// The source of the descriptor operand `op` of `inst`, at `at`.
    pub(super) fn descriptor(&self, inst: &Inst, op: &Operand, at: Site) -> Result<Source, &'static str> {
        let Operand::Scalar { code, dwords } = *op else {
            return Err("a descriptor not in SGPRs");
        };
        let mut words = (0..dwords)
            .map(|k| inst.read(Reg::S(code + k)).map(|v| self.origin(v)))
            .collect::<Option<Vec<_>>>()
            .ok_or("a descriptor not in SGPRs")?;
        // A byte access through a buffer descriptor made raw reads what the
        // descriptor's view does with a raw host view (VIctory upstream 0b35b7f).
        if !inst.name().contains("format")
            && let Some(raw) = self.made_raw(&words)
        {
            words = raw.to_vec();
        }
        // Only the lanes that reach and run the access read the descriptor.
        let mut known = Vec::new();
        if let Some(l) = self.lanes {
            known.push((l.reach[at.0], true));
            if let Some(guard) = l.guards[at.0][at.1] {
                known.push((guard, true));
            }
        }
        self.classify(&words, &mut Vec::new(), &mut known)
    }

    /// The source of a descriptor's words; `joins` are the phi blocks
    /// being resolved, `known` holds in every lane that reads them.
    pub(super) fn classify(
        &self,
        words: &[Term],
        joins: &mut Vec<usize>,
        known: &mut Known,
    ) -> Result<Source, &'static str> {
        if let Some(source) = self.phi(words, joins, known)? {
            return Ok(source);
        }
        if let Some(source) = self.select(words, joins, known)? {
            return Ok(source);
        }
        let read = |w: &Term| match *w {
            Term::Value(v) => self.first_lane_source(v),
            Term::Const(_) => None,
        };
        if let Some(sources) = words.iter().map(read).collect::<Option<Vec<_>>>() {
            // One descriptor the code keeps per lane: the lanes agree.
            if let Some(source) = self.lane_copies(words) {
                return Ok(source);
            }
            // Read from the first active lane, as a waterfall loop does: the
            // dwords each lane holds.
            let lanes: Vec<Term> = sources.into_iter().map(Term::Value).collect();
            return self.per_lane(&lanes, joins, known);
        }
        if words.iter().any(|w| read(w).is_some()) {
            return Err("a descriptor partly read from the first lane");
        }
        if let Some(consts) = words
            .iter()
            .map(|w| match *w {
                Term::Const(c) => Some(c),
                Term::Value(_) => None,
            })
            .collect::<Option<Vec<_>>>()
        {
            return Ok(Source::Constant(consts));
        }
        if let Some(source) = self.loaded(words) {
            return Ok(source);
        }
        if let [lo, hi, Term::Const(w2), Term::Const(w3)] = *words {
            let (mut hi, mut bits) = (hi, 0);
            while let Term::Value(v) = hi
                && let Some((x, more)) = self.set_bits(v)
            {
                (hi, bits) = (x, bits | more);
            }
            let address = self.address(
                lo,
                hi,
                Sum {
                    base: None,
                    offset: 0,
                    dynamic: None,
                },
            )?;
            return Ok(Source::Built {
                address,
                bits,
                words: [w2, w3],
            });
        }
        let loaded = |w: &Term| {
            matches!(*w, Term::Value(v)
                if self.def(v).is_some_and(|i| i.name().starts_with("s_load_")))
        };
        Err(if words.iter().any(loaded) {
            "a descriptor changed after loading"
        } else {
            "a descriptor neither loaded nor built"
        })
    }

    /// The one edge into the join `block` that lanes satisfying `known`
    /// can have taken, if the lanes' paths ([`Structured`]) rule out every
    /// other: the console compiler loads a descriptor (or clears an
    /// address's high half) inside a branch that skips code when no lane
    /// is left for it, and uses it after the join, where only lanes that
    /// ran the branch are left (the title's
    /// `CS_Alpha_Schedule`: the registers' values from before the branch,
    /// which the join also sees, are what a wave with no such lane holds).
    /// None at loop headers and without the lanes' paths.
    pub(super) fn only_edge(&self, block: usize, known: &mut Known) -> Option<usize> {
        let lanes = self.lanes?;
        let preds = &self.p.blocks[block].preds;
        if preds.len() < 2 || preds.iter().any(|&q| self.rpo[q] >= self.rpo[block]) {
            return None;
        }
        let mut only = None;
        for (j, &q) in preds.iter().enumerate() {
            let n = known.len();
            known.push((lanes.reach[q], true));
            if let LaneExit::Branch {
                when,
                taken,
                not_taken,
            } = lanes.exits[q]
                && taken != not_taken
            {
                known.push((when, taken == block));
            }
            let possible = self.meet(lanes, known);
            known.truncate(n);
            if possible {
                if only.is_some() {
                    return None;
                }
                only = Some(j);
            }
        }
        only
    }

    /// Whether lowering can make a handle for `source` in any block: its
    /// heap index comes from root parameters and constants alone (a table
    /// offset the code computes exists only where the load is).
    pub(super) fn anywhere(&self, source: &Source) -> bool {
        match source {
            Source::Constant(_) => true,
            Source::Built { address, .. } => address.dynamic.is_none(),
            Source::Loaded { load, .. } => {
                let inst = self.inst(*load);
                match &inst.fields {
                    Fields::Smem {
                        base,
                        offset,
                        soffset,
                        ..
                    } => self
                        .smem_address(inst, base, *offset, soffset)
                        .is_ok_and(|a| a.dynamic.is_none()),
                    _ => false,
                }
            }
            _ => false,
        }
    }
}
