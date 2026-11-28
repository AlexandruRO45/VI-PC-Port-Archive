//! Lane masks, first-lane reads and whole-wave reductions of wave32 pixel
//! and vertex programs on hosts that run 64 lanes per wave (see
//! `MaskData::Host`), and the DXIL wave operation a reduction lowers to.

use super::{Lower, MaskData, Why};
use crate::emit::bitcode::{Attr, Bin, V, pred};
use crate::emit::shader::flags;
use crate::emit::wave::Op;

impl Lower<'_> {
    /// For a wave32 program with host lanes (pixel and vertex), whether
    /// this lane is in the upper half of a 64-lane host wave: such a host
    /// runs two console waves' worth of lanes in one, so a 32-bit lane mask
    /// is the ballot's dword of the lane's half, and lane numbers from masks
    /// (`s_ff1`, `v_mbcnt`) count within the half. Never true on a host
    /// running 32 lanes. `None` where masks are not split so.
    pub(super) fn host_half(&mut self) -> Option<V> {
        if self.mask_data != MaskData::Host || self.x.native.wave64 {
            return None;
        }
        self.s.flags |= flags::WAVE_OPS;
        let lane = self.s.op(
            self.cur,
            "waveGetLaneIndex",
            Attr::ReadOnly,
            self.s.t.i32,
            111,
            &[],
        );
        let k32 = self.s.m.i32(32);
        Some(self.s.m.cmp(self.cur, pred::IUGE, lane, k32))
    }

    /// The host lane of `lane` counted within this lane's half (see
    /// [`Lower::host_half`]): `lane` itself where masks are not split.
    pub(super) fn host_lane(&mut self, lane: V) -> V {
        let Some(upper) = self.host_half() else {
            return lane;
        };
        let (k32, z) = (self.s.m.i32(32), self.s.m.i32(0));
        let base = self.s.m.select(self.cur, upper, k32, z);
        self.s.m.bin(self.cur, Bin::Add, lane, base)
    }

    /// `v_readfirstlane`: `x` of the first active lane. With masks split
    /// by halves (see [`Lower::host_half`]), the first active lane of this
    /// lane's half: a 64-lane host wave holds two console waves, and
    /// `waveReadLaneFirst` over the whole host wave gave lanes 32-63 a value
    /// from lanes 0-31.
    pub(super) fn read_first_lane(&mut self, x: V) -> V {
        self.s.flags |= flags::WAVE_OPS;
        let i32t = self.s.t.i32;
        let Some(upper) = self.host_half() else {
            let c = self.cur;
            return self
                .s
                .op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[x]);
        };
        let c = self.cur;
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let on = self.s.m.bool(true);
        let ballot = self
            .s
            .op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[on]);
        let (lo, hi) = (
            self.s.m.extract(c, ballot, 0),
            self.s.m.extract(c, ballot, 1),
        );
        let half = self.s.m.select(c, upper, hi, lo);
        // FirstbitLo of a dword holding this lane's own bit (a helper lane,
        // left out of the ballot before 6.7, reads its own: helper_reads_own).
        let first = self
            .s
            .op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[half]);
        let (k32, z) = (self.s.m.i32(32), self.s.m.i32(0));
        let base = self.s.m.select(c, upper, k32, z);
        let lane = self.s.m.bin(c, Bin::Add, first, base);
        self.read_lane(x, lane)
    }

    /// The DXIL wave operation for a whole-wave section's `op` (a prefix
    /// when `prefix` says whether it is inclusive) over the host's active
    /// lanes' `arg`.
    pub(super) fn wave_reduce(
        &mut self,
        op: Op,
        prefix: Option<bool>,
        arg: V,
        float: bool,
    ) -> Result<V, Why> {
        let c = self.cur;
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let ty = if float { f32t } else { i32t };
        let sfx = if float { "f32" } else { "i32" };
        Ok(match (op, prefix) {
            (Op::AddU | Op::AddF, Some(inclusive)) => {
                let (k0, k1) = (self.s.m.i8(0), self.s.m.i8(1));
                let r = self.s.op(
                    c,
                    &format!("wavePrefixOp.{sfx}"),
                    Attr::NoUnwind,
                    ty,
                    121,
                    &[arg, k0, k1],
                );
                if inclusive {
                    self.s.m.bin(c, Bin::Add, r, arg)
                } else {
                    r
                }
            }
            (_, Some(_)) => return Err("a wave prefix of an operation other than a sum"),
            (Op::Or | Op::And | Op::Xor, None) => {
                let k = self.s.m.i8(match op {
                    Op::And => 0,
                    Op::Or => 1,
                    _ => 2,
                });
                self.s
                    .op(c, "waveActiveBit.i32", Attr::NoUnwind, i32t, 120, &[arg, k])
            }
            (_, None) => {
                let (code, unsigned) = match op {
                    Op::AddU => (0, 1),
                    Op::AddF => (0, 0),
                    Op::MinU => (2, 1),
                    Op::MaxU => (3, 1),
                    Op::MinI | Op::MinF => (2, 0),
                    _ => (3, 0),
                };
                let (k, u) = (self.s.m.i8(code), self.s.m.i8(unsigned));
                self.s.op(
                    c,
                    &format!("waveActiveOp.{sfx}"),
                    Attr::NoUnwind,
                    ty,
                    119,
                    &[arg, k, u],
                )
            }
        })
    }

    /// [`Lower::wave_reduce`] of `arg`; with masks split by halves (two
    /// console waves in one host wave), once per half, the other half's
    /// lanes giving `ident` (a float's bits when `float`), each lane taking
    /// its own half's result.
    pub(super) fn wave_reduce_halves(
        &mut self,
        op: Op,
        prefix: Option<bool>,
        arg: V,
        float: bool,
        ident: u32,
    ) -> Result<V, Why> {
        let Some(upper) = self.host_half() else {
            return self.wave_reduce(op, prefix, arg, float);
        };
        let c = self.cur;
        let id = self.s.m.i32(ident);
        let id = if float { self.as_float(id) } else { id };
        let lo = self.s.m.select(c, upper, id, arg);
        let hi = self.s.m.select(c, upper, arg, id);
        let lo = self.wave_reduce(op, prefix, lo, float)?;
        let hi = self.wave_reduce(op, prefix, hi, float)?;
        Ok(self.s.m.select(c, upper, hi, lo))
    }

    /// Console lane `lane` of this lane's console wave: the dword of a
    /// ballot holding its bit (bit `lane % 32`), and its host lane.
    pub(super) fn console_lane(&mut self, ballot: V, lane: u32) -> (V, V) {
        let c = self.cur;
        match self.host_half() {
            Some(upper) => {
                let (x, y) = (
                    self.s.m.extract(c, ballot, 0),
                    self.s.m.extract(c, ballot, 1),
                );
                let word = self.s.m.select(c, upper, y, x);
                let k = self.s.m.i32(lane % 32);
                (word, self.host_lane(k))
            }
            None => (self.s.m.extract(c, ballot, lane / 32), self.s.m.i32(lane)),
        }
    }
}
