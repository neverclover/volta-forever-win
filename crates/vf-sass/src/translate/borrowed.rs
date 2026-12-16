//! Borrowed registers: registers of the program that hold nothing where the translation
//! needs them. Liveness analysis of registers, homes for uniform registers, the pool at
//! each instruction, and victims for room-making at level 3.

use std::collections::{HashMap, HashSet};

use crate::decode::{LETTER_R, LETTER_U};
use crate::generated::fields::{OP_RA, OP_SA_ADDR, OP_SA_BANK, OP_SB, OP_STRIDE, OP_SZ, OP_URD};
use crate::generated::special::{STRIDED, UNIFORM_ADDRESS};

use super::context::entries;
use super::parse::FuncData;
use super::{Refused, RegSet, regset_andnot, regset_empty, regset_or, regset_set, regset_test, unannounced};

/// A read-only constant definition of a uniform register that can be folded directly into
/// consuming instructions or rematerialized from constant memory / immediate without spills.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ConstDef {
    /// `ULDC[.U8|.S8|.U16|.S16|.32]` (`sz` in `0..=4`, `addr` in bytes).
    Uldc { sz: u32, bank: u32, addr: u32 },
    /// `UMOV URd, imm32`.
    Umov { imm: u32 },
}

fn pool_need_at_pc(fd: &FuncData, i: usize) -> u32 {
    let d = &fd.src[i];
    if d.name.starts_with("imad_hi__")
        || d.name.starts_with("imad_hi_x__")
        || d.mnemonic == "I2IP"
        || (STRIDED.contains(&d.name) && d.op_or(OP_STRIDE, 0) != 0)
    {
        return 2;
    }
    if d.mnemonic == "I2I"
        || d.name == "ur2up__Imm"
        || (d.name == "f2fp__RRR" && d.op_or(OP_RA, 255) != 255)
        || (d.name == "mufu__RRR_RR" && d.op_or(crate::generated::fields::OP_MUFUOP, 0) == 9)
    {
        return 1;
    }
    if UNIFORM_ADDRESS.iter().any(|(pr, _)| d.name.starts_with(pr)) && d.op_or(OP_RA, 255) != 255 {
        let shared = UNIFORM_ADDRESS
            .iter()
            .find(|(pr, _)| d.name.starts_with(pr))
            .is_some_and(|(_, plain)| crate::generated::special::SHARED.contains(plain));
        return if shared { 1 } else { 2 };
    }
    0
}

fn extract_const_def(fd: &FuncData, pc: usize, u: u32, blocked: &HashSet<usize>) -> Option<ConstDef> {
    if blocked.contains(&pc) || fd.ampere_ops.contains_key(&pc) {
        return None;
    }
    let d = &fd.src[pc];
    if !crate::pairing::unguarded(d) {
        return None;
    }
    if d.name == "uldc_const__RCR" {
        let urd = d.op_or(OP_URD, 63);
        let sz = d.op_or(OP_SZ, 0);
        let bank = d.op_or(OP_SA_BANK, 0);
        let addr = d.op_or(OP_SA_ADDR, 0);
        if sz <= 3 && u == urd {
            let bits = if sz <= 1 { 8 } else { 16 };
            if (addr % 4) * 8 + bits <= 32 {
                return Some(ConstDef::Uldc { sz, bank, addr });
            }
        } else if sz == 4 && u == urd && addr.is_multiple_of(4) {
            return Some(ConstDef::Uldc { sz: 4, bank, addr });
        } else if sz == 5 && addr.is_multiple_of(4) && (u == urd || u == urd + 1) {
            return Some(ConstDef::Uldc {
                sz: 4,
                bank,
                addr: addr + 4 * (u - urd),
            });
        }
    } else if d.name == "umov__UI" && u == d.op_or(OP_URD, 63) {
        return Some(ConstDef::Umov {
            imm: d.op_or(OP_SB, 0),
        });
    }
    None
}

fn find_free_reg(held: &RegSet, top: u32, width: u32) -> Option<u32> {
    let upper = (top + 2).saturating_sub(width).min(255u32.saturating_sub(width) + 1);
    let step = if width == 1 { 1u32 } else { 2 };
    let mut r = 2u32;
    while r < upper {
        if (0..width).all(|k| !regset_test(held, r + k)) {
            return Some(r);
        }
        r += step;
    }
    None
}

/// Registers of the program that hold nothing where the translation needs registers: a home
/// for each uniform register through its whole life, and an even register and the next at an
/// instruction whose sequence computes into two (the pool). `docs/translator.md`, "Registers".
///
/// A register is free at an instruction when it is dead before it, dead after it, and neither
/// read nor written by it (an instruction may write a register that nothing reads).
/// The lives follow the ways of `pairing::Flow`; a write
/// under a predicate ends no life; a call within the section reads and writes what the code
/// it calls does; a call elsewhere reads every register the function names; at a return every
/// one of them is alive. R0 and R1 are never taken (R1 is the stack).
pub(super) struct Borrowed {
    /// The highest register the program uses.
    pub(super) top: u32,
    /// The function's own highest register (before any budget override).
    pub(super) highest: u32,
    /// At each instruction: a bit set of registers that are alive, read or written there.
    pub(super) busy: Vec<RegSet>,
    /// At each instruction: a bit set of registers taken by homes of uniform registers.
    pub(super) taken: Vec<RegSet>,
    /// At each instruction: a bit set of registers read or written by the instruction itself
    /// (for `victims_at`: registers the instruction does not touch can be put in the frame).
    pub(super) touch: Vec<RegSet>,
    /// At each instruction: bit set of uniform registers live-in before instruction `i`.
    pub(super) live_in_u: Vec<u64>,
    /// A bit set of registers that some instruction writes late without saying when
    /// (never borrowed as victims either).
    pub(super) never: RegSet,
    /// {uniform register: ordinary register it lives in through its whole life}.
    pub(super) homes: HashMap<u32, u32>,
    /// {uniform register with a home: the instructions of its life}.
    pub(super) spans: HashMap<u32, Vec<usize>>,
    /// Per-instruction web home map: `(pc, ur) -> ordinary reg`. Populated for every homed
    /// def-use web (including multi-web URs whose disjoint spans live in different registers).
    pub(super) web_homes: HashMap<(usize, u32), u32>,
    /// Uniform registers whose EVERY web is either homed or rematerialized (needs 0 permanent
    /// registers above `base` and 0 frame slots at Level 3/4).
    pub(super) fully_homed: HashSet<u32>,
    /// Lower `u` of any unhomed web that still requires 2-register pair alignment.
    pub(super) unhomed_pairs: HashSet<u32>,
    /// Multi-web homed lives `(u, reg, span)` not represented in single-register `homes`.
    pub(super) web_lives: Vec<(u32, u32, Vec<usize>)>,
    /// Elided pure-constant definition halves at `def_pc` (bit 0 = low/single, bit 1 = high of ULDC.64).
    pub(super) remat_def_halves: HashMap<usize, u8>,
    /// Per-use rematerialization entries: `(use_pc, u) -> (ConstDef, width)` where `width` is
    /// `1` (single), `2` (lower half of a 2-reg pair load), or `0` (upper half of a pair load).
    pub(super) remat_uses: HashMap<(usize, u32), (ConstDef, u32)>,
    /// At each instruction `i`: bitmask of homed uniform registers `u` for which EVERY path
    /// reaching `i` has already executed a `WAIT(63)` on entry to `u`'s span and stayed
    /// continuously inside `spans[&u]` (without any intervening call or host touch).
    /// Writing such a `u` at `i` needs no redundant `WAIT(63)`.
    pub(super) homed_wait_free: Vec<u64>,
    /// The ordinary registers taken for homes or for the pool.
    pub(super) used: HashSet<u32>,
    /// Level 3: everything at the instruction.
    pub(super) everything: bool,
    /// {uniform register: its word in the frame}.
    pub(super) slots: HashMap<u32, u32>,
    /// Held uniform predicates whose value must survive an interval with every register busy.
    pub(super) predicate_slots: HashMap<u32, u32>,
    /// Level-3 borrowed registers for predicate save runs `(pc, save_slot_k) -> reg`.
    pub(super) save_regs: HashMap<(usize, u32), u32>,
    /// `(i0, save_slot_k)` entries whose `P2R` must emit `WAIT(63)`.
    pub(super) save_needs_wait: HashSet<(usize, u32)>,
    /// Level-3 frame word slots for predicate saves when no register is free across the run.
    pub(super) save_frame_slots: HashMap<u32, u32>,
    /// The frame size in bytes (a multiple of 16).
    pub(super) frame_bytes: u32,
    /// Where the stack pointer is at each instruction: `depth[i]` is how far R1 is, before
    /// instruction i, under where the first instruction puts it. None when the depth is not
    /// known at that instruction. The program moves R1 by `IADD3 R1, R1, imm` only.
    pub(super) depth: Vec<Option<i32>>,
    /// Whether the depth of R1 is known everywhere the first instruction leads.
    pub(super) r1_fixed: bool,
    /// Whether room is made where no register holds nothing (VF_BORROW >= 5): registers
    /// the instruction does not touch are put in the frame and brought back.
    pub(super) room: bool,
    /// Whether the frame is addressed from R1 itself (the stack pointer), not from a base
    /// register loaded from c[0x0][0x28].
    pub(super) from_r1: bool,
    /// The most registers any single instruction put away at once (for the final frame size).
    pub(super) spill: u32,
}

impl Borrowed {
    #[cfg(test)]
    pub(super) fn new(fd: &FuncData, all_in_memory: bool, top_override: Option<u32>) -> Result<Self, Refused> {
        let empty = HashSet::new();
        Self::new_with_options(fd, all_in_memory, top_override, false, false, &empty)
    }

    pub(super) fn new_with_options(
        fd: &FuncData,
        all_in_memory: bool,
        top_override: Option<u32>,
        reserve_pool: bool,
        allow_remat: bool,
        blocked_remat_pcs: &HashSet<usize>,
    ) -> Result<Self, Refused> {
        let ent = entries(fd);
        let flow = crate::pairing::Flow::new(&fd.src, &fd.tables, &ent);
        if !flow.known {
            return Err(Refused("the ways through the function are not known".into()));
        }
        let n = fd.src.len();
        // Build the reads and writes bit sets for registers (RegSet) and uniform registers (u64)
        // at each instruction.
        let mut reads_r: Vec<RegSet> = vec![regset_empty(); n];
        let mut reads_u: Vec<u64> = vec![0u64; n];
        let mut writes_r: Vec<RegSet> = vec![regset_empty(); n];
        let mut writes_u: Vec<u64> = vec![0u64; n];
        let mut every_r: RegSet = regset_empty();
        let mut every_u: u64 = 0;
        for (i, d) in fd.src.iter().enumerate() {
            for &(letter, x, _) in &d.reads {
                if letter == LETTER_R && x != 255 {
                    regset_set(&mut reads_r[i], x);
                } else if letter == LETTER_U && x != 63 {
                    reads_u[i] |= 1u64 << x;
                }
            }
            for &(letter, x) in &d.writes {
                if letter == LETTER_R && x != 255 {
                    regset_set(&mut writes_r[i], x);
                } else if letter == LETTER_U && x != 63 {
                    writes_u[i] |= 1u64 << x;
                }
            }
            every_r = regset_or(&every_r, &regset_or(&reads_r[i], &writes_r[i]));
            every_u |= reads_u[i] | writes_u[i];
        }
        let mut kills_r = writes_r.clone();
        let mut kills_u = writes_u.clone();
        let mut leaves_r: Vec<RegSet> = vec![regset_empty(); n];
        let mut leaves_u: Vec<u64> = vec![0u64; n];
        // Distinguish internal `CALL.REL` helper returns (`ret__REL` unreachable from entry 0
        // via intra-procedural edges) from real function returns. Treating internal `ret__REL`
        // as killing/returning every register poisons both `busy` and `busy_u` for the entire
        // function and prevents homing any uniform register when the function has a software
        // math slow path (`fdiv`/`exp`).
        let mut extra_succ: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut internal_ret: Vec<bool> = vec![false; n];
        if n > 0 && !fd.entered_inside {
            let mut reach_entry = vec![false; n];
            let mut work = vec![0usize];
            while let Some(k) = work.pop() {
                if !reach_entry[k] {
                    reach_entry[k] = true;
                    work.extend(flow.succ[k].iter().copied());
                }
            }
            // Map each `ret__REL` not reachable from entry 0 to the `call_rel` sites whose
            // callee body can reach it.
            let mut ret_callers: HashMap<usize, Vec<usize>> = HashMap::new();
            let mut ret_poisoned: HashSet<usize> = HashSet::new();
            for i in 0..n {
                if flow.kind[i] == "call" && fd.src[i].name.starts_with("call_rel") {
                    let Some(entry) = flow.named[i] else {
                        continue;
                    };
                    let simple = flow.called.get(&i).is_some_and(|e| e.is_some());
                    let mut body = std::collections::BTreeSet::new();
                    let mut bwork = vec![entry];
                    while let Some(k) = bwork.pop() {
                        if body.insert(k) {
                            bwork.extend(flow.succ[k].iter().copied());
                        }
                    }
                    for &k in &body {
                        if fd.src[k].name == "ret__REL" && !reach_entry[k] {
                            if simple && i + 1 < n {
                                ret_callers.entry(k).or_default().push(i + 1);
                            } else {
                                ret_poisoned.insert(k);
                            }
                        }
                    }
                }
            }
            for (ret_pc, mut targets) in ret_callers {
                if !ret_poisoned.contains(&ret_pc) && !targets.is_empty() {
                    targets.sort_unstable();
                    targets.dedup();
                    internal_ret[ret_pc] = true;
                    extra_succ[ret_pc] = targets;
                }
            }
        }

        let mut monolithic_u: u64 = if fd.entered_inside { every_u } else { 0 };
        let mut callee_touched_u: u64 = 0;
        let mut raw_reads_r = reads_r.clone();
        let mut raw_reads_u = reads_u.clone();
        let mut unknown_call_pcs: Vec<usize> = Vec::new();
        let mut call_abs_pcs: Vec<usize> = Vec::new();

        for i in 0..n {
            if flow.kind[i] == "call" {
                let called = flow.called.get(&i);
                let is_call_abs = fd.src[i].name.starts_with("call_abs");
                match called {
                    Some(None) => {
                        // A function not known here: reads GPRs conservatively. Under the CUDA
                        // ABI, `CALL.ABS` never passes arguments in `UR0..UR62` (any callee-saved
                        // UR live after `CALL.ABS` is kept alive via `kills_u[i] = 0`).
                        reads_r[i] = regset_or(&reads_r[i], &every_r);
                        unknown_call_pcs.push(i);
                        if is_call_abs {
                            call_abs_pcs.push(i);
                        } else {
                            reads_u[i] |= every_u;
                            monolithic_u |= every_u;
                        }
                    }
                    Some(Some((alive, ws))) => {
                        for &x in alive {
                            if x < 255 {
                                regset_set(&mut reads_r[i], x);
                                regset_set(&mut raw_reads_r[i], x);
                            }
                        }
                        for &x in ws {
                            if x < 255 {
                                regset_set(&mut writes_r[i], x);
                            }
                        }
                        // And the uniform registers that the code it calls reads or writes:
                        // `flow.called` has the registers only. A uniform register set before
                        // the call and read by that code was taken for dead at the call
                        // until 2026-11-19.
                        if let Some(entry) = flow.named[i] {
                            let mut body = std::collections::BTreeSet::new();
                            let mut work = vec![entry];
                            while let Some(k) = work.pop() {
                                if body.insert(k) {
                                    work.extend(flow.succ[k].iter().copied());
                                }
                            }
                            for &k in &body {
                                for &(letter, x, _) in &fd.src[k].reads {
                                    if letter == LETTER_U && x != 63 {
                                        reads_u[i] |= 1u64 << x;
                                        raw_reads_u[i] |= 1u64 << x;
                                        callee_touched_u |= 1u64 << x;
                                    }
                                }
                                for &(letter, x) in &fd.src[k].writes {
                                    if letter == LETTER_U && x != 63 {
                                        writes_u[i] |= 1u64 << x;
                                        callee_touched_u |= 1u64 << x;
                                    }
                                }
                            }
                        }
                    }
                    None => {
                        // Not in called map means it's not a recognized call pattern.
                        reads_r[i] = regset_or(&reads_r[i], &every_r);
                        unknown_call_pcs.push(i);
                        if is_call_abs {
                            call_abs_pcs.push(i);
                        } else {
                            reads_u[i] |= every_u;
                            monolithic_u |= every_u;
                        }
                    }
                }
                kills_r[i] = regset_empty();
                kills_u[i] = 0;
            } else if !crate::pairing::unguarded(&fd.src[i]) {
                kills_r[i] = regset_empty();
                kills_u[i] = 0;
            }
            if fd.src[i].mnemonic == "RET" && !internal_ret[i] {
                leaves_r[i] = every_r;
                leaves_u[i] = every_u;
                monolithic_u |= every_u;
            }
        }
        // Backward dataflow: live_in[i] = reads[i] | (live_out[i] & ~kills[i])
        // where live_out[i] = union of live_in[t] for t in succ[i] U extra_succ[i], plus leaves[i].
        let mut live_in_r: Vec<RegSet> = vec![regset_empty(); n];
        let mut live_in_u: Vec<u64> = vec![0u64; n];
        let mut changed = true;
        while changed {
            changed = false;
            for i in (0..n).rev() {
                let mut out_r = leaves_r[i];
                let mut out_u = leaves_u[i];
                for &t in flow.succ[i].iter().chain(&extra_succ[i]) {
                    out_r = regset_or(&out_r, &live_in_r[t]);
                    out_u |= live_in_u[t];
                }
                let new_r = regset_or(&reads_r[i], &regset_andnot(&out_r, &kills_r[i]));
                let new_u = reads_u[i] | (out_u & !kills_u[i]);
                if new_r != live_in_r[i] || new_u != live_in_u[i] {
                    live_in_r[i] = new_r;
                    live_in_u[i] = new_u;
                    changed = true;
                }
            }
        }
        // Forward may-be-defined intersection when unknown calls injected `every_r`: a register
        // that has NEVER been written along any path from entry `0` to `i` (and is not genuinely
        // live-in at entry) cannot hold a value for a downstream `CALL.ABS`!
        if !unknown_call_pcs.is_empty() && !fd.entered_inside && n > 0 {
            let mut raw_live_r: Vec<RegSet> = vec![regset_empty(); n];
            let mut raw_live_u: Vec<u64> = vec![0u64; n];
            let mut rchanged = true;
            while rchanged {
                rchanged = false;
                for i in (0..n).rev() {
                    let mut out_r = regset_empty();
                    let mut out_u = 0u64;
                    for &t in flow.succ[i].iter().chain(&extra_succ[i]) {
                        out_r = regset_or(&out_r, &raw_live_r[t]);
                        out_u |= raw_live_u[t];
                    }
                    let nr = regset_or(&raw_reads_r[i], &regset_andnot(&out_r, &kills_r[i]));
                    let nu = raw_reads_u[i] | (out_u & !kills_u[i]);
                    if nr != raw_live_r[i] || nu != raw_live_u[i] {
                        raw_live_r[i] = nr;
                        raw_live_u[i] = nu;
                        rchanged = true;
                    }
                }
            }
            let mut entry_r = raw_live_r[0];
            regset_set(&mut entry_r, 0);
            regset_set(&mut entry_r, 1);
            let entry_u = raw_live_u[0];
            let mut may_def_r: Vec<RegSet> = vec![regset_empty(); n];
            let mut may_def_u: Vec<u64> = vec![0u64; n];
            let mut reached = vec![false; n];
            let unknown_set: HashSet<usize> = unknown_call_pcs.iter().copied().collect();
            may_def_r[0] = entry_r;
            may_def_u[0] = entry_u;
            reached[0] = true;
            let mut work = vec![0usize];
            while let Some(i) = work.pop() {
                let mut out_r = regset_or(&may_def_r[i], &writes_r[i]);
                let mut out_u = may_def_u[i] | writes_u[i];
                if unknown_set.contains(&i) {
                    out_r = regset_or(&out_r, &every_r);
                    out_u |= every_u;
                }
                for &s in flow.succ[i].iter().chain(&extra_succ[i]) {
                    let nr = regset_or(&may_def_r[s], &out_r);
                    let nu = may_def_u[s] | out_u;
                    if !reached[s] || nr != may_def_r[s] || nu != may_def_u[s] {
                        reached[s] = true;
                        may_def_r[s] = nr;
                        may_def_u[s] = nu;
                        work.push(s);
                    }
                }
                if flow.kind[i] == "call"
                    && let Some(entry) = flow.named[i]
                {
                    let nr = regset_or(&may_def_r[entry], &may_def_r[i]);
                    let nu = may_def_u[entry] | may_def_u[i];
                    if !reached[entry] || nr != may_def_r[entry] || nu != may_def_u[entry] {
                        reached[entry] = true;
                        may_def_r[entry] = nr;
                        may_def_u[entry] = nu;
                        work.push(entry);
                    }
                }
            }
            for i in 0..n {
                if reached[i] {
                    for w in 0..4 {
                        live_in_r[i][w] &= may_def_r[i][w];
                    }
                    live_in_u[i] &= may_def_u[i];
                }
            }
        }
        // Any UR actually live across a `CALL.ABS` stays monolithic.
        for &ci in &call_abs_pcs {
            monolithic_u |= live_in_u[ci];
        }
        // busy[i] = live_in[i] | live_out[i] | reads[i] | writes[i], register portion only.
        // busy_u[i] = same for uniform registers (for computing spans).
        let mut busy: Vec<RegSet> = Vec::with_capacity(n);
        let mut busy_u: Vec<u64> = Vec::with_capacity(n);
        for i in 0..n {
            let mut out_r = leaves_r[i];
            let mut out_u = leaves_u[i];
            for &t in flow.succ[i].iter().chain(&extra_succ[i]) {
                out_r = regset_or(&out_r, &live_in_r[t]);
                out_u |= live_in_u[t];
            }
            busy.push(regset_or(
                &regset_or(&live_in_r[i], &out_r),
                &regset_or(&reads_r[i], &writes_r[i]),
            ));
            busy_u.push(live_in_u[i] | out_u | reads_u[i] | writes_u[i]);
        }

        // Registers that some instruction writes late without saying when are not borrowed once
        // that writer can reach `i`: their result could arrive over what was written meanwhile
        // (`docs/translator.md`, "Timing rules"). Forward reachability avoids poisoning prologue
        // instructions before the first unannounced (e.g. FP64 `DADD`/`DMUL`) write ever runs!
        let mut never = regset_empty();
        let mut unann_writes_r: Vec<RegSet> = vec![regset_empty(); n];
        for (i, d) in fd.src.iter().enumerate() {
            if unannounced(d) && !super::is_matrix(d.name) {
                for &(letter, x) in &d.writes {
                    if letter == LETTER_R && x != 255 {
                        regset_set(&mut never, x);
                        regset_set(&mut unann_writes_r[i], x);
                    }
                }
            }
        }
        // To make room (`victims_at`): what each instruction reads or writes itself.
        let touch: Vec<RegSet> = (0..n).map(|i| regset_or(&reads_r[i], &writes_r[i])).collect();
        if never != regset_empty() {
            if !fd.entered_inside && n > 0 {
                let mut unann_in: Vec<RegSet> = vec![regset_empty(); n];
                let mut unann_reached = vec![false; n];
                unann_reached[0] = true;
                let mut work = vec![0usize];
                while let Some(i) = work.pop() {
                    let out = regset_or(&unann_in[i], &unann_writes_r[i]);
                    for &s in flow.succ[i].iter().chain(&extra_succ[i]) {
                        let ns = regset_or(&unann_in[s], &out);
                        if !unann_reached[s] || ns != unann_in[s] {
                            unann_reached[s] = true;
                            unann_in[s] = ns;
                            work.push(s);
                        }
                    }
                    if flow.kind[i] == "call"
                        && let Some(entry) = flow.named[i]
                    {
                        let ns = regset_or(&unann_in[entry], &unann_in[i]);
                        if !unann_reached[entry] || ns != unann_in[entry] {
                            unann_reached[entry] = true;
                            unann_in[entry] = ns;
                            work.push(entry);
                        }
                    }
                }
                for i in 0..n {
                    let block = if unann_reached[i] {
                        regset_or(&unann_in[i], &unann_writes_r[i])
                    } else {
                        never
                    };
                    busy[i] = regset_or(&busy[i], &block);
                }
            } else {
                for b in &mut busy {
                    *b = regset_or(b, &never);
                }
            }
        }

        // `top`: the highest register that may be taken. The function's own highest; or, with
        // a budget, registers above it too, which hold nothing anywhere. Never exceed 252
        // (Volta/Turing architectural ceiling: 253 usable regs R0..R252 + 2 reserved = 255),
        // or `fd.highest.min(254)` if the source already named higher registers, preventing R256 panics.
        let cap = fd.highest.clamp(252, 254);
        let top = match top_override {
            Some(t) => t.max(fd.highest).min(cap),
            None => fd.highest.min(cap),
        };
        // Where the stack pointer is at each instruction: `depth[i]` is how far R1 is, before
        // instruction i, under where the first instruction puts it. The program moves it by
        // constants only (IADD3 R1, R1, imm); known at an instruction when every way to it
        // agrees; code that is called has the depth of its calls.
        let mut depth: Vec<Option<i32>> = vec![None; n];
        let mut r1_fixed = n > 1;
        if n > 1 {
            let mut work: Vec<(usize, i32)> = flow.succ[0].iter().map(|&t| (t, 0i32)).collect();
            while let Some((i, at)) = work.pop() {
                if !r1_fixed {
                    break;
                }
                if let Some(existing) = depth[i] {
                    if existing != at {
                        r1_fixed = false;
                    }
                    continue;
                }
                depth[i] = Some(at);
                let mut after = at;
                // Check if instruction i writes R1.
                if writes_r[i]
                    .iter()
                    .enumerate()
                    .any(|(wi, &w)| if wi == 0 { w & 2 != 0 } else { false })
                {
                    // Does it write R1 by IADD3 R1, R1, imm (unguarded, Rc=255, no negate)?
                    let d = &fd.src[i];
                    if d.name == "iadd3_imm__RsIR_RIR"
                        && d.op_or(crate::generated::fields::OP_RD, 255) == 1
                        && d.op_or(crate::generated::fields::OP_RA, 255) == 1
                        && d.op_or(crate::generated::fields::OP_RC, 255) == 255
                        && crate::pairing::unguarded(d)
                        && d.op_or(crate::generated::fields::OP_RA_AT_NEGATE, 0) == 0
                        && d.op_or(crate::generated::fields::OP_RC_AT_NEGATE, 0) == 0
                    {
                        let sb = d.op_or(crate::generated::fields::OP_SB, 0);
                        let imm = sb as i32;
                        after = at - imm;
                    } else {
                        r1_fixed = false;
                    }
                }
                for &t in &flow.succ[i] {
                    work.push((t, after));
                }
                // Code that is called has the depth of its calls: of the calls whose function
                // is known whole (`called`), as in the prototype. A function that calls another
                // is not entered, and a uniform register in memory there is refused (`slot`).
                if flow.kind[i] == "call"
                    && flow.called.get(&i).is_some_and(|effect| effect.is_some())
                    && let Some(Some(entry)) = flow.named.get(i).copied()
                {
                    work.push((entry, at));
                }
            }
        }
        // Partition each uniform register into connected def-use webs so disjoint short spans
        // (e.g. `ULDC.U8 UR4 -> ISETP`, `ULDC.64 UR4 -> STG`) home independently into free
        // registers without requiring a single register (or even pair) across the whole function.
        let mut taken: Vec<RegSet> = vec![regset_empty(); n];
        let mut homes: HashMap<u32, u32> = HashMap::new();
        let mut spans: HashMap<u32, Vec<usize>> = HashMap::new();
        let mut web_homes: HashMap<(usize, u32), u32> = HashMap::new();
        let mut web_lives: Vec<(u32, u32, Vec<usize>)> = Vec::new();
        let mut used: HashSet<u32> = HashSet::new();
        let mut remat_def_halves: HashMap<usize, u8> = HashMap::new();
        let mut remat_uses: HashMap<(usize, u32), (ConstDef, u32)> = HashMap::new();

        struct Web {
            u: u32,
            span: Vec<usize>,
        }
        let mut webs: Vec<Web> = Vec::new();
        let mut pc_u_to_web: HashMap<(usize, u32), usize> = HashMap::new();
        let keep_mono = monolithic_u | callee_touched_u;

        fn uf_find(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }
        fn uf_union(p: &mut [usize], a: usize, b: usize) {
            let ra = uf_find(p, a);
            let rb = uf_find(p, b);
            if ra != rb {
                if ra < rb {
                    p[rb] = ra;
                } else {
                    p[ra] = rb;
                }
            }
        }

        for &u in &fd.uniform {
            if u >= 63 {
                continue;
            }
            let pcs: Vec<usize> = (0..n).filter(|&i| (busy_u[i] >> u) & 1 != 0).collect();
            if pcs.is_empty() {
                continue;
            }
            if (keep_mono >> u) & 1 != 0 {
                let wid = webs.len();
                for &pc in &pcs {
                    pc_u_to_web.insert((pc, u), wid);
                }
                webs.push(Web { u, span: pcs });
                continue;
            }
            let mut pc_to_idx: HashMap<usize, usize> = HashMap::with_capacity(pcs.len());
            for (idx, &pc) in pcs.iter().enumerate() {
                pc_to_idx.insert(pc, idx);
            }
            let mut parent: Vec<usize> = (0..pcs.len()).collect();
            for (idx, &pc) in pcs.iter().enumerate() {
                for &s in flow.succ[pc].iter().chain(&extra_succ[pc]) {
                    if (live_in_u[s] >> u) & 1 != 0
                        && let Some(&s_idx) = pc_to_idx.get(&s)
                    {
                        uf_union(&mut parent, idx, s_idx);
                    }
                }
            }
            let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
            for (idx, &pc) in pcs.iter().enumerate() {
                let r = uf_find(&mut parent, idx);
                groups.entry(r).or_default().push(pc);
            }
            let mut group_spans: Vec<Vec<usize>> = groups.into_values().collect();
            group_spans.sort_by_key(|s| s[0]);
            for mut span in group_spans {
                span.sort_unstable();
                let wid = webs.len();
                for &pc in &span {
                    pc_u_to_web.insert((pc, u), wid);
                }
                webs.push(Web { u, span });
            }
        }

        // Group webs that actually participate in a 2-register pair operand on Volta
        // (`ULDC.64` lowers to two independent 32-bit `MOV`s and needs no pair alignment!).
        let mut unit_parent: Vec<usize> = (0..webs.len()).collect();
        for (i, d) in fd.src.iter().enumerate() {
            if d.name == "uldc_const__RCR" {
                continue;
            }
            for (first, count) in crate::decode::uniform_operands(d) {
                if count == 2
                    && first < 62
                    && let (Some(&w0), Some(&w1)) =
                        (pc_u_to_web.get(&(i, first)), pc_u_to_web.get(&(i, first + 1)))
                {
                    uf_union(&mut unit_parent, w0, w1);
                }
            }
        }
        // Preserve monolithic pair coupling for `keep_mono` registers in `fd.pairs`.
        for &p in &fd.pairs {
            if p < 62 && ((keep_mono >> p) & 3) != 0 {
                let w0 = webs.iter().position(|w| w.u == p);
                let w1 = webs.iter().position(|w| w.u == p + 1);
                if let (Some(a), Some(b)) = (w0, w1) {
                    uf_union(&mut unit_parent, a, b);
                }
            }
        }

        enum Unit {
            Single {
                u: u32,
                span: Vec<usize>,
            },
            Pair {
                u0: u32,
                span_lo: Vec<usize>,
                span_hi: Vec<usize>,
            },
        }
        let mut unit_groups: HashMap<usize, Vec<usize>> = HashMap::new();
        for wid in 0..webs.len() {
            let r = uf_find(&mut unit_parent, wid);
            unit_groups.entry(r).or_default().push(wid);
        }
        let mut units: Vec<Unit> = Vec::new();
        let mut unhomed_u: HashSet<u32> = HashSet::new();
        let mut unhomed_pairs: HashSet<u32> = HashSet::new();
        for wids in unit_groups.into_values() {
            let mut us: Vec<u32> = wids.iter().map(|&w| webs[w].u).collect();
            us.sort_unstable();
            us.dedup();
            if us.len() == 1 {
                let mut span: Vec<usize> = wids.iter().flat_map(|&w| webs[w].span.iter().copied()).collect();
                span.sort_unstable();
                span.dedup();
                units.push(Unit::Single { u: us[0], span });
            } else if us.len() == 2 && us[1] == us[0] + 1 {
                let u0 = us[0];
                let mut span_lo: Vec<usize> = wids
                    .iter()
                    .filter(|&&w| webs[w].u == u0)
                    .flat_map(|&w| webs[w].span.iter().copied())
                    .collect();
                let mut span_hi: Vec<usize> = wids
                    .iter()
                    .filter(|&&w| webs[w].u == u0 + 1)
                    .flat_map(|&w| webs[w].span.iter().copied())
                    .collect();
                span_lo.sort_unstable();
                span_lo.dedup();
                span_hi.sort_unstable();
                span_hi.dedup();
                units.push(Unit::Pair { u0, span_lo, span_hi });
            } else {
                // Multi-UR chain (>2 distinct URs): conservatively leave unhomed.
                for &u in &us {
                    unhomed_u.insert(u);
                }
                for &p in &fd.pairs {
                    if us.contains(&p) {
                        unhomed_pairs.insert(p);
                    }
                }
            }
        }
        // Longest spans first, deterministic tie-break by UR number then first PC.
        units.sort_by(|a, b| {
            let key = |unit: &Unit| match unit {
                Unit::Single { u, span } => (span.len(), *u, span.first().copied().unwrap_or(0)),
                Unit::Pair { u0, span_lo, span_hi } => (
                    span_lo.len().max(span_hi.len()),
                    *u0,
                    span_lo.first().copied().unwrap_or(0),
                ),
            };
            let ka = key(a);
            let kb = key(b);
            kb.0.cmp(&ka.0).then(ka.1.cmp(&kb.1)).then(ka.2.cmp(&kb.2))
        });

        let mut homed_web_list: Vec<(u32, u32, Vec<usize>)> = Vec::new();
        let mut unhomed_units: Vec<Unit> = Vec::new();
        let pneeds: Vec<u32> = if reserve_pool {
            (0..n).map(|i| pool_need_at_pc(fd, i)).collect()
        } else {
            Vec::new()
        };

        if !all_in_memory {
            let can_pool_at = |i: usize, held: &RegSet| -> bool {
                let pn = pneeds[i];
                if pn == 0 {
                    return true;
                }
                if find_free_reg(held, top, pn).is_some() {
                    return true;
                }
                let d = &fd.src[i];
                if d.name.starts_with("imad_hi__") {
                    let rd = d.op_or(crate::generated::fields::OP_RD, 255);
                    if (2..255).contains(&rd) {
                        let buddy = rd ^ 1;
                        if buddy >= 2 && buddy <= top && !regset_test(held, buddy) {
                            return true;
                        }
                    }
                }
                false
            };
            let single_preserves_pool = |span: &[usize], r: u32, taken: &[RegSet]| -> bool {
                if !reserve_pool {
                    return true;
                }
                for &i in span {
                    if pneeds[i] > 0 {
                        let mut held = regset_or(&busy[i], &taken[i]);
                        regset_set(&mut held, r);
                        if !can_pool_at(i, &held) {
                            return false;
                        }
                    }
                }
                true
            };
            let pair_preserves_pool = |span_lo: &[usize], span_hi: &[usize], r: u32, taken: &[RegSet]| -> bool {
                if !reserve_pool {
                    return true;
                }
                let lo_set: HashSet<usize> = span_lo.iter().copied().collect();
                for &i in span_lo {
                    if pneeds[i] > 0 {
                        let mut held = regset_or(&busy[i], &taken[i]);
                        regset_set(&mut held, r);
                        if span_hi.binary_search(&i).is_ok() {
                            regset_set(&mut held, r + 1);
                        }
                        if !can_pool_at(i, &held) {
                            return false;
                        }
                    }
                }
                for &i in span_hi {
                    if lo_set.contains(&i) {
                        continue;
                    }
                    if pneeds[i] > 0 {
                        let mut held = regset_or(&busy[i], &taken[i]);
                        regset_set(&mut held, r + 1);
                        if !can_pool_at(i, &held) {
                            return false;
                        }
                    }
                }
                true
            };
            for unit in units {
                match unit {
                    Unit::Single { u, span } => {
                        let mut union = regset_empty();
                        for &i in &span {
                            union = regset_or(&union, &regset_or(&busy[i], &taken[i]));
                        }
                        let upper = (top + 1).min(255);
                        // When preserving even-odd pairs for pool(2), prefer a free register whose
                        // buddy `r ^ 1` is already occupied so intact pairs remain available.
                        let found = if reserve_pool {
                            (2..upper)
                                .find(|&r| {
                                    !regset_test(&union, r)
                                        && regset_test(&union, r ^ 1)
                                        && single_preserves_pool(&span, r, &taken)
                                })
                                .or_else(|| {
                                    (2..upper)
                                        .find(|&r| !regset_test(&union, r) && single_preserves_pool(&span, r, &taken))
                                })
                        } else {
                            find_free_reg(&union, top, 1)
                        };
                        if let Some(r) = found {
                            for &i in &span {
                                web_homes.insert((i, u), r);
                                regset_set(&mut taken[i], r);
                            }
                            used.insert(r);
                            homed_web_list.push((u, r, span));
                        } else {
                            unhomed_units.push(Unit::Single { u, span });
                        }
                    }
                    Unit::Pair { u0, span_lo, span_hi } => {
                        let mut union_lo = regset_empty();
                        for &i in &span_lo {
                            union_lo = regset_or(&union_lo, &regset_or(&busy[i], &taken[i]));
                        }
                        let mut union_hi = regset_empty();
                        for &i in &span_hi {
                            union_hi = regset_or(&union_hi, &regset_or(&busy[i], &taken[i]));
                        }
                        let upper = (top + 2).saturating_sub(2).min(254);
                        let mut r = 2u32;
                        let found = loop {
                            if r >= upper {
                                break None;
                            }
                            if !regset_test(&union_lo, r)
                                && !regset_test(&union_hi, r + 1)
                                && pair_preserves_pool(&span_lo, &span_hi, r, &taken)
                            {
                                break Some(r);
                            }
                            r += 2;
                        };
                        if let Some(r) = found {
                            for &i in &span_lo {
                                web_homes.insert((i, u0), r);
                                regset_set(&mut taken[i], r);
                            }
                            for &i in &span_hi {
                                web_homes.insert((i, u0 + 1), r + 1);
                                regset_set(&mut taken[i], r + 1);
                            }
                            used.insert(r);
                            used.insert(r + 1);
                            homed_web_list.push((u0, r, span_lo));
                            homed_web_list.push((u0 + 1, r + 1, span_hi));
                        } else {
                            unhomed_units.push(Unit::Pair { u0, span_lo, span_hi });
                        }
                    }
                }
            }
        } else {
            unhomed_units = units;
        }

        // Pure-constant `ULDC` / `UMOV` folding & rematerialization for unhomed webs (zero spills).
        if !all_in_memory && allow_remat && !unhomed_units.is_empty() {
            let mut remat_reserved: Vec<RegSet> = vec![regset_empty(); n];
            let mut still_unhomed: Vec<Unit> = Vec::new();
            for unit in unhomed_units {
                match &unit {
                    Unit::Single { u, span } => {
                        let u = *u;
                        let ok = (|| -> Option<(usize, u8, ConstDef, Vec<(usize, bool)>)> {
                            if (keep_mono >> u) & 1 != 0 {
                                return None;
                            }
                            if span.iter().any(|&i| flow.kind[i] == "call") {
                                return None;
                            }
                            let defs: Vec<usize> = span
                                .iter()
                                .copied()
                                .filter(|&i| (writes_u[i] >> u) & 1 != 0)
                                .collect();
                            if defs.len() != 1 {
                                return None;
                            }
                            let def_pc = defs[0];
                            if (live_in_u[def_pc] >> u) & 1 != 0 {
                                return None;
                            }
                            if n > 0 && (live_in_u[0] >> u) & 1 != 0 {
                                return None;
                            }
                            let def = extract_const_def(fd, def_pc, u, blocked_remat_pcs)?;
                            let half_bit = if fd.src[def_pc].name == "uldc_const__RCR"
                                && u == fd.src[def_pc].op_or(OP_URD, 63) + 1
                            {
                                2u8
                            } else {
                                1u8
                            };
                            let mut use_plan: Vec<(usize, bool)> = Vec::new();
                            for &pc in span {
                                if pc == def_pc || (reads_u[pc] >> u) & 1 == 0 {
                                    continue;
                                }
                                if pc == 0 || fd.ampere_ops.contains_key(&pc) {
                                    return None;
                                }
                                let can_fold = !remat_uses.keys().any(|&(p, _)| p == pc)
                                    && super::instruction::fold_const_ur_word(&fd.src[pc], u, def).is_some();
                                if !can_fold {
                                    let mut held =
                                        regset_or(&regset_or(&busy[pc], &taken[pc]), &remat_reserved[pc]);
                                    let r = find_free_reg(&held, top, 1)?;
                                    regset_set(&mut held, r);
                                    let pneed = pool_need_at_pc(fd, pc);
                                    if pneed > 0 {
                                        find_free_reg(&held, top, pneed)?;
                                    }
                                }
                                use_plan.push((pc, can_fold));
                            }
                            Some((def_pc, half_bit, def, use_plan))
                        })();
                        if let Some((def_pc, half_bit, def, use_plan)) = ok {
                            *remat_def_halves.entry(def_pc).or_insert(0) |= half_bit;
                            for (pc, can_fold) in use_plan {
                                remat_uses.insert((pc, u), (def, 1));
                                if !can_fold {
                                    let held =
                                        regset_or(&regset_or(&busy[pc], &taken[pc]), &remat_reserved[pc]);
                                    if let Some(r) = find_free_reg(&held, top, 1) {
                                        regset_set(&mut remat_reserved[pc], r);
                                    }
                                }
                            }
                        } else {
                            still_unhomed.push(unit);
                        }
                    }
                    Unit::Pair { u0, span_lo, span_hi } => {
                        let u0 = *u0;
                        let ok = (|| -> Option<(usize, u8, ConstDef, usize, u8, ConstDef, Vec<(usize, u32)>)> {
                            if ((keep_mono >> u0) & 3) != 0 {
                                return None;
                            }
                            if span_lo.iter().chain(span_hi.iter()).any(|&i| flow.kind[i] == "call") {
                                return None;
                            }
                            let defs_lo: Vec<usize> = span_lo
                                .iter()
                                .copied()
                                .filter(|&i| (writes_u[i] >> u0) & 1 != 0)
                                .collect();
                            let defs_hi: Vec<usize> = span_hi
                                .iter()
                                .copied()
                                .filter(|&i| (writes_u[i] >> (u0 + 1)) & 1 != 0)
                                .collect();
                            if defs_lo.len() != 1 || defs_hi.len() != 1 {
                                return None;
                            }
                            let (dlo, dhi) = (defs_lo[0], defs_hi[0]);
                            if (live_in_u[dlo] >> u0) & 1 != 0 || (live_in_u[dhi] >> (u0 + 1)) & 1 != 0 {
                                return None;
                            }
                            if n > 0 && ((live_in_u[0] >> u0) & 3) != 0 {
                                return None;
                            }
                            let def_lo = extract_const_def(fd, dlo, u0, blocked_remat_pcs)?;
                            let def_hi = extract_const_def(fd, dhi, u0 + 1, blocked_remat_pcs)?;
                            let hlo = if fd.src[dlo].name == "uldc_const__RCR"
                                && u0 == fd.src[dlo].op_or(OP_URD, 63) + 1
                            {
                                2u8
                            } else {
                                1u8
                            };
                            let hhi = if fd.src[dhi].name == "uldc_const__RCR"
                                && u0 + 1 == fd.src[dhi].op_or(OP_URD, 63) + 1
                            {
                                2u8
                            } else {
                                1u8
                            };
                            let mut all_pcs: Vec<usize> =
                                span_lo.iter().chain(span_hi.iter()).copied().collect();
                            all_pcs.sort_unstable();
                            all_pcs.dedup();
                            let mut use_modes: Vec<(usize, u32)> = Vec::new(); // (pc, mode: 1=lo, 2=hi, 3=pair)
                            for pc in all_pcs {
                                let rlo = pc != dlo && (reads_u[pc] >> u0) & 1 != 0;
                                let rhi = pc != dhi && (reads_u[pc] >> (u0 + 1)) & 1 != 0;
                                if !rlo && !rhi {
                                    continue;
                                }
                                if pc == 0 || fd.ampere_ops.contains_key(&pc) {
                                    return None;
                                }
                                let is_pair_op = crate::decode::uniform_operands(&fd.src[pc])
                                    .into_iter()
                                    .any(|(f, c)| f == u0 && c == 2);
                                let mode = if is_pair_op || (rlo && rhi) {
                                    3u32
                                } else if rlo {
                                    1u32
                                } else {
                                    2u32
                                };
                                let need_w = if mode == 3 { 2 } else { 1 };
                                let mut held =
                                    regset_or(&regset_or(&busy[pc], &taken[pc]), &remat_reserved[pc]);
                                let r = find_free_reg(&held, top, need_w)?;
                                for k in 0..need_w {
                                    regset_set(&mut held, r + k);
                                }
                                let pneed = pool_need_at_pc(fd, pc);
                                if pneed > 0 {
                                    find_free_reg(&held, top, pneed)?;
                                }
                                use_modes.push((pc, mode));
                            }
                            Some((dlo, hlo, def_lo, dhi, hhi, def_hi, use_modes))
                        })();
                        if let Some((dlo, hlo, def_lo, dhi, hhi, def_hi, use_modes)) = ok {
                            *remat_def_halves.entry(dlo).or_insert(0) |= hlo;
                            *remat_def_halves.entry(dhi).or_insert(0) |= hhi;
                            for (pc, mode) in use_modes {
                                let held = regset_or(&regset_or(&busy[pc], &taken[pc]), &remat_reserved[pc]);
                                match mode {
                                    3 => {
                                        remat_uses.insert((pc, u0), (def_lo, 2));
                                        remat_uses.insert((pc, u0 + 1), (def_hi, 0));
                                        if let Some(r) = find_free_reg(&held, top, 2) {
                                            regset_set(&mut remat_reserved[pc], r);
                                            regset_set(&mut remat_reserved[pc], r + 1);
                                        }
                                    }
                                    1 => {
                                        remat_uses.insert((pc, u0), (def_lo, 1));
                                        if let Some(r) = find_free_reg(&held, top, 1) {
                                            regset_set(&mut remat_reserved[pc], r);
                                        }
                                    }
                                    _ => {
                                        remat_uses.insert((pc, u0 + 1), (def_hi, 1));
                                        if let Some(r) = find_free_reg(&held, top, 1) {
                                            regset_set(&mut remat_reserved[pc], r);
                                        }
                                    }
                                }
                            }
                        } else {
                            still_unhomed.push(unit);
                        }
                    }
                }
            }
            unhomed_units = still_unhomed;
        }

        for unit in unhomed_units {
            match unit {
                Unit::Single { u, .. } => {
                    unhomed_u.insert(u);
                }
                Unit::Pair { u0, .. } => {
                    unhomed_u.insert(u0);
                    unhomed_u.insert(u0 + 1);
                    unhomed_pairs.insert(u0);
                }
            }
        }

        let mut fully_homed: HashSet<u32> = HashSet::new();
        for &u in &fd.uniform {
            if u < 63 && !unhomed_u.contains(&u) {
                fully_homed.insert(u);
            }
        }
        // Populate single-register `homes`/`spans` for fully-homed single-reg URs (for map/tests)
        // and `web_lives` for multi-register homed webs.
        let mut by_u: HashMap<u32, Vec<(u32, Vec<usize>)>> = HashMap::new();
        for (u, r, span) in homed_web_list {
            by_u.entry(u).or_default().push((r, span));
        }
        for (u, entries) in by_u {
            let first_r = entries[0].0;
            let all_same = fully_homed.contains(&u) && entries.iter().all(|&(r, _)| r == first_r);
            if all_same {
                let mut merged: Vec<usize> = entries.into_iter().flat_map(|(_, s)| s).collect();
                merged.sort_unstable();
                merged.dedup();
                homes.insert(u, first_r);
                spans.insert(u, merged);
            } else {
                for (r, span) in entries {
                    web_lives.push((u, r, span));
                }
            }
        }

        // Forward must-dataflow: which homed uniform registers already own their borrowed
        // register on EVERY path reaching instruction `i` (having already emitted WAIT(63)
        // on entry to their web and stayed continuously inside the SAME web home register).
        let mut in_span_mask: Vec<u64> = vec![0u64; n];
        let mut homed_mask: u64 = 0;
        for (&(i, u), _) in &web_homes {
            if u < 63 {
                homed_mask |= 1u64 << u;
                in_span_mask[i] |= 1u64 << u;
            }
        }
        let mut waited_in: Vec<Option<u64>> = vec![None; n];
        if n > 0 && homed_mask != 0 {
            waited_in[0] = Some(0);
            let mut work = vec![0usize];
            while let Some(i) = work.pop() {
                let before = waited_in[i].unwrap();
                let written = writes_u[i] & homed_mask;
                // A write to a homed UR either already waited or emits WAIT(63) at `i`, so
                // after `i` that UR owns its register while staying inside its web home.
                // Clear across calls conservatively.
                let after = if flow.kind[i] == "call" {
                    0
                } else {
                    (before | written) & in_span_mask[i]
                };
                for &s in &flow.succ[i] {
                    // Only keep bits that remain in the EXACT SAME homed register at `s`.
                    let mut edge = after & in_span_mask[s];
                    let mut m = edge;
                    while m != 0 {
                        let u = m.trailing_zeros();
                        m &= m - 1;
                        if web_homes.get(&(i, u)) != web_homes.get(&(s, u)) {
                            edge &= !(1u64 << u);
                        }
                    }
                    let joined = waited_in[s].map_or(edge, |old| old & edge);
                    if waited_in[s] != Some(joined) {
                        waited_in[s] = Some(joined);
                        work.push(s);
                    }
                }
            }
        }
        let homed_wait_free: Vec<u64> = waited_in.into_iter().map(|m| m.unwrap_or(0)).collect();

        Ok(Borrowed {
            top,
            highest: fd.highest,
            busy,
            taken,
            touch,
            live_in_u,
            never,
            homes,
            spans,
            web_homes,
            fully_homed,
            unhomed_pairs,
            web_lives,
            remat_def_halves,
            remat_uses,
            homed_wait_free,
            used,
            everything: false,
            slots: HashMap::new(),
            predicate_slots: HashMap::new(),
            save_regs: HashMap::new(),
            save_needs_wait: HashSet::new(),
            save_frame_slots: HashMap::new(),
            frame_bytes: 0,
            depth,
            r1_fixed,
            room: false,
            from_r1: false,
            spill: 0,
        })
    }

    /// Borrowed home register of uniform register `u` at instruction `i`, if homed there.
    pub(super) fn home_at(&self, i: usize, u: u32) -> Option<u32> {
        self.web_homes
            .get(&(i, u))
            .copied()
            .or_else(|| self.homes.get(&u).copied())
    }

    /// The lowest register that holds nothing at instruction `i`, or the lowest run of `width`
    /// registers from an even one: no home of a uniform register alive there, and not among
    /// `given` (a bit set: what the same instruction was given already). None when there is none.
    pub(super) fn free_at(&self, i: usize, width: u32, given: &RegSet) -> Option<u32> {
        let held = regset_or(&regset_or(&self.busy[i], &self.taken[i]), given);
        // Python: range(2, top + 2 - width, 1 if width == 1 else 2).
        let upper = (self.top + 2).saturating_sub(width).min(255u32.saturating_sub(width) + 1);
        let step = if width == 1 { 1u32 } else { 2 };
        let mut r = 2u32;
        loop {
            if r >= upper {
                return None;
            }
            let all_clear = (0..width).all(|k| !regset_test(&held, r + k));
            if all_clear {
                return Some(r);
            }
            r += step;
        }
    }

    /// Where no register holds nothing: the lowest register, or run of `width` from an even
    /// one, that instruction `i` neither reads nor writes itself, that is no home there, was
    /// not given already, and receives no result that nothing announces: registers that hold
    /// something for the program, to be put in the frame for the time of the sequence and
    /// brought back after it (`Ctx::make_room`). None when there is none.
    pub(super) fn victims_at(&self, i: usize, width: u32, given: &RegSet) -> Option<u32> {
        // Python: held = touch[i] | taken[i] | given | never | 3
        let mut held = regset_or(&regset_or(&self.touch[i], &self.taken[i]), given);
        held = regset_or(&held, &self.never);
        // R0 and R1 never.
        regset_set(&mut held, 0);
        regset_set(&mut held, 1);
        let _mask = (1u128 << width) - 1;
        // Python: range(2, highest + 2 - width, 1 if width == 1 else 2)
        let upper = (self.highest + 2)
            .saturating_sub(width)
            .min(255u32.saturating_sub(width) + 1);
        let step = if width == 1 { 1u32 } else { 2 };
        let mut r = 2u32;
        loop {
            if r >= upper {
                return None;
            }
            let all_clear = (0..width).all(|k| !regset_test(&held, r + k));
            if all_clear {
                return Some(r);
            }
            r += step;
        }
    }

    /// A register that holds nothing at any instruction of `span` and is no home there:
    /// taken through all of it. For a uniform predicate held in a register between the
    /// instructions that name it, at level 3. None when there is none.
    pub(super) fn kept(&mut self, span: &[usize]) -> Option<u32> {
        let mut union = regset_empty();
        for &i in span {
            union = regset_or(&union, &regset_or(&self.busy[i], &self.taken[i]));
        }
        // Python: range(2, top + 1).
        for r in 2..=self.top {
            if !regset_test(&union, r) {
                for &i in span {
                    regset_set(&mut self.taken[i], r);
                }
                self.used.insert(r);
                return Some(r);
            }
        }
        None
    }

    /// A word of the frame for each uniform register that has no home (the two of a pair
    /// side by side, the lower one first). Returns the size of the frame in bytes.
    pub(super) fn assign_slots(&mut self, uniform: &[u32], pairs: &HashSet<u32>) -> u32 {
        let mut slot = 0u32;
        for &u in uniform {
            let homed = |x: u32| self.fully_homed.contains(&x) || self.homes.contains_key(&x);
            if homed(u) || (u > 0 && pairs.contains(&(u - 1)) && !homed(u - 1)) {
                continue;
            }
            if pairs.contains(&u) && !homed(u + 1) {
                self.slots.insert(u, slot);
                self.slots.insert(u + 1, slot + 1);
                slot += 2;
            } else {
                self.slots.insert(u, slot);
                slot += 1;
            }
        }
        self.frame_bytes = 4 * slot;
        if !self.frame_bytes.is_multiple_of(16) {
            self.frame_bytes = (self.frame_bytes + 15) & !15;
        }
        self.frame_bytes
    }

    /// Where frame word `word` is, from the top of the thread's local memory (what the stack
    /// pointer starts at): the frame is right under it.
    pub(super) fn slot_offset(&self, word: u32) -> i64 {
        4 * i64::from(word) - i64::from(self.frame_bytes)
    }

    pub(super) fn slot_count(&self) -> u32 {
        (self.slots.len() + self.predicate_slots.len() + self.save_frame_slots.len()) as u32
    }
}
