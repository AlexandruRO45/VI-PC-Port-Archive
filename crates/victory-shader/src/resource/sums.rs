//! Moved verbatim from the parent module (refactor phase 2).

use super::{
    Address, Descriptor, Role, RootIndexedView, RootType, Site, Source, Sum, Term, Tracer, Value,
};

impl<'a> Tracer<'a> {
    pub(super) fn root_indexed_view(
        &self,
        descriptor: &Descriptor,
        scalar: &[(Site, Address)],
    ) -> Option<RootIndexedView> {
        if descriptor.role != Role::Resource {
            return None;
        }
        let Source::Loaded { load, first } = descriptor.source else {
            return None;
        };
        let i = scalar.binary_search_by_key(&load, |(site, _)| *site).ok()?;
        let address = scalar[i].1;
        let base = self.layout.get(address.param)?;
        if base.root != RootType::Table {
            return None;
        }
        let dynamic = address.dynamic?;
        let (input, shift) = match self.sop2(dynamic, &["s_lshl_b32"]) {
            Some((_, [Term::Value(input), Term::Const(shift)])) => (input, (shift & 31) as u8),
            _ => (dynamic, 0),
        };
        let (param, constant_dword) = self.param_of(self.inputs[input.0 as usize]?)?;
        let constant = self.layout.get(param)?;
        if constant.root != RootType::Constants {
            return None;
        }
        Some(RootIndexedView {
            table_slot: base.slot,
            constant_slot: constant.slot,
            constant_dword,
            byte_offset: address.offset.wrapping_add(u32::from(first) * 4),
            shift,
        })
    }

    pub(super) fn sum(&self, t: Term) -> Sum {
        let v = match t {
            Term::Const(c) => {
                return Sum {
                    base: None,
                    offset: c,
                    dynamic: None,
                };
            }
            Term::Value(v) => v,
        };
        let dynamic = Sum {
            base: None,
            offset: 0,
            dynamic: Some(v),
        };
        if let Some(reg) = self.inputs[v.0 as usize] {
            return match self.param_of(reg) {
                Some((_, 0)) => Sum {
                    base: Some(v),
                    offset: 0,
                    dynamic: None,
                },
                _ => dynamic,
            };
        }
        if self.getpc(v).is_some() {
            return Sum {
                base: Some(v),
                offset: 0,
                dynamic: None,
            };
        }
        // Paths that each add an index to a table in the code and meet before one
        // load: the join itself is the computed term. Lowering gives every
        // `s_getpc_b64` its own offset in the code as its value, so the join is the
        // byte in the code whichever table a path took ([`Self::address`] adds no
        // base to it).
        if let Some(pc) = self.code_join(v) {
            return Sum {
                base: Some(pc),
                offset: 0,
                dynamic: Some(v),
            };
        }
        // An address computed in VGPRs and taken from the first lane (a
        // table in the code indexed by a value held per lane, or a table
        // offset held per lane, the console's waterfall): the sum of what
        // the lanes hold. Loads at one offset in different loops (each with
        // its own `v_readfirstlane_b32`) then have one address, which is
        // what tells lowering that they read one descriptor. With
        // `read_first_lane` a first-lane read of an index alone stays the
        // computed term ([`Self::first_lane_offset`]).
        if let Some(lane) = self.first_lane(v) {
            let per_lane = self.sum(self.vorigin(lane));
            return if per_lane.base.is_some() || !self.read_first_lane.get() {
                per_lane
            } else {
                dynamic
            };
        }
        let Some([a, b]) = self
            .sop2(v, &["s_add_u32", "s_add_i32"])
            .map(|(_, t)| t)
            .or_else(|| self.vadd(v))
        else {
            return dynamic;
        };
        let (x, y) = (self.sum(a), self.sum(b));
        if x.base.is_some() && y.base.is_some() || x.dynamic.is_some() && y.dynamic.is_some() {
            return dynamic;
        }
        Sum {
            base: x.base.or(y.base),
            offset: x.offset.wrapping_add(y.offset),
            dynamic: x.dynamic.or(y.dynamic),
        }
    }

    /// For a join `v` whose every incoming value adds to an `s_getpc_b64` low
    /// dword: the first of those (one level of joins only). The paths may add
    /// to different ones: two tables in the code, one picked by control flow
    /// (the title's fog reconstruction reads its sample offsets from
    /// one of two tables, by the sample's number; refused, the lit frame was
    /// multiplied by a fog transmittance nothing had written).
    pub(super) fn code_join(&self, v: Value) -> Option<Value> {
        let (b, i) = self.phis[v.0 as usize]?;
        let mut base = None;
        for &a in &self.p.blocks[b].phis[i].args {
            let Term::Value(x) = self.vorigin(a) else {
                return None;
            };
            if x == v {
                continue;
            }
            let pc = self.code_base(x, 4)?;
            base = base.or(Some(pc));
        }
        base
    }

    /// `t` is the high dword of an `s_getpc_b64`, or `s_addc_u32`s of one:
    /// the carry may be added in steps (the counter's high dword plus 0
    /// where the table's offset is added, then plus the index's high dword).
    pub(super) fn code_high(&self, t: Term) -> bool {
        self.code_high_in(t, 4)
    }

    /// [`Self::code_high`], at most `depth` additions deep.
    pub(super) fn code_high_in(&self, t: Term, depth: u32) -> bool {
        let Term::Value(x) = t else { return false };
        if self.def(x).is_some_and(|i| {
            i.name() == "s_getpc_b64" && i.writes.get(1).is_some_and(|w| w.1 == x)
        }) {
            return true;
        }
        depth > 0
            && self.sop2(x, &["s_addc_u32"]).is_some_and(|(_, [p, q])| {
                self.code_high_in(p, depth - 1) || self.code_high_in(q, depth - 1)
            })
    }

    /// The `s_getpc_b64` low dword among the terms `v` adds up (`depth`
    /// additions deep; joins are not followed).
    pub(super) fn code_base(&self, v: Value, depth: u32) -> Option<Value> {
        if self.getpc(v).is_some() {
            return Some(v);
        }
        // Computed in VGPRs and taken from the first lane.
        if let Some(lane) = self.first_lane(v) {
            return match self.vorigin(lane) {
                Term::Value(x) => self.code_base(x, depth),
                Term::Const(_) => None,
            };
        }
        if depth == 0 || self.phis[v.0 as usize].is_some() {
            return None;
        }
        let terms = self
            .sop2(v, &["s_add_u32", "s_add_i32"])
            .map(|(_, t)| t)
            .or_else(|| self.vadd(v))?;
        terms.into_iter().find_map(|t| match t {
            Term::Value(x) => self.code_base(x, depth - 1),
            Term::Const(_) => None,
        })
    }

    /// `t` is `high` or an `s_addc_u32` of it.
    pub(super) fn is_high(&self, t: Term, high: Value) -> bool {
        match t {
            Term::Value(x) => {
                x == high
                    || self
                        .sop2(x, &["s_addc_u32"])
                        .is_some_and(|(_, [p, q])| p == Term::Value(high) || q == Term::Value(high))
            }
            Term::Const(_) => false,
        }
    }
}
