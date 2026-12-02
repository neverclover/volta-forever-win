//! The main rewriting engine: the `Body` struct that holds the state of one function body
//! being lowered, its core methods for register allocation, lane management, operand
//! tracking and basic-block splitting, the top-level dispatch of each statement, and the
//! declarations and lane computations that go at the head of the rewritten body.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::ops::Range;

use crate::scan;

use super::lane::Lane;
use super::parse::{Tensor, is_branch, is_later, is_plain, is_tensor, parse};
use super::plan::Plan;
use super::types::{Declarations, Form, Key, ScopeFrame, all_ones, first_operand, is_zero};
use super::{
    Counts, NEVER, Options, SPLIT_AFTER, TANH, TRAP_FILE, TRAP_FUNCTION, Unsupported, later_only, reported_trap_form,
    trap_message_name,
};

pub(super) struct PendingCpStore {
    pub(super) guard: String,
    pub(super) guard_reg: Option<String>,
    pub(super) shape: String,
    pub(super) to_base: String,
    pub(super) to_off: u32,
    pub(super) list: String,
}

pub(super) struct ActiveInt8Chain {
    pub(super) acc: [String; 8],
    pub(super) base_zero: [bool; 8],
    pub(super) units_used: u32,
}

fn is_control_flow(opcode: &str) -> bool {
    matches!(
        opcode.split('.').next(),
        Some("bra" | "brx" | "ret" | "exit" | "trap" | "call")
    )
}

pub(super) struct Body<'a> {
    pub(super) text: &'a str,
    /// The rewritten body without its outer braces, up to `copied` in `text`.
    pub(super) out: String,
    /// Out-of-line cold slow-path blocks emitted immediately before the function's closing `}`.
    pub(super) cold_out: String,
    pub(super) copied: usize,
    /// The next generated line starts where the replaced statement started.
    pub(super) first_line: bool,
    /// Generated 32-bit, 64-bit and 16-bit registers so far.
    pub(super) registers: usize,
    pub(super) wide_registers: usize,
    pub(super) half_registers: usize,
    /// Lane values in use, in the order they must be computed.
    pub(super) lane: Vec<Lane>,
    pub(super) plan: Plan<'a>,
    /// The registers that hold the operands the plan has `ldmatrix` load for the products. They are
    /// written by that `ldmatrix` only, like the registers it loads in Turing layout, so they are
    /// valid wherever those are. Named by whichever comes first in the text, the load or a product.
    pub(super) loaded: HashMap<Key, Vec<String>>,
    /// Those that their `ldmatrix` has loaded.
    pub(super) filled: HashSet<Key>,
    /// What was derived from operands in the current basic block.
    pub(super) remembered: HashMap<Key, Vec<String>>,
    /// Register name -> what is remembered that depends on it.
    pub(super) dependents: HashMap<String, Vec<Key>>,
    pub(super) declarations: Declarations,
    /// Width of the addresses of the module.
    pub(super) address_bits: u32,
    /// One entry per open nested block: declared names, saved declaration state.
    pub(super) scopes: Vec<ScopeFrame>,
    /// Shuffles emitted since the last label or split, and splits so far.
    pub(super) shuffles: usize,
    pub(super) splits: u32,
    /// Alignment tests so far (each has its two labels).
    pub(super) checks: u32,
    /// Copies of a part of their source so far (each has its label).
    pub(super) partial_copies: u32,
    /// Atomic compare-and-swap loops so far (each has its label).
    pub(super) atomic_loops: u32,
    /// Guarded BF16 Tensor Core fast/slow branch pairs so far.
    pub(super) bf16_guards: u32,
    /// Something else used the scratch predicate `%vf_n`.
    pub(super) scratch_predicate: bool,
    /// Registers that hold all ones since an unguarded `mov` of the current basic block.
    pub(super) all_ones: HashSet<String>,
    /// Registers that hold zero in every lane here: an unguarded `mov` of the constant, or of
    /// such a register, since the last label. (An accumulator that starts from zero needs nothing
    /// from the other lanes to be put in another layout.)
    pub(super) zeros: HashSet<String>,
    /// For the A operands that the plan has every product load: the register that holds the address
    /// of the thread's row since the `ldmatrix`.
    pub(super) row_at: HashMap<String, String>,
    /// For the B operands of integer products that the plan has every product load: the two
    /// registers holding the addresses of columns `2 * thread` and `2 * thread + 1` since `ldmatrix`.
    pub(super) col_pair_at: HashMap<String, [String; 2]>,
    /// Persistent `ldmatrix` start-address slots for multi-def integer operands, keyed by group.
    pub(super) multi_start: HashMap<String, String>,
    /// For deferred `ldmatrix` operand loads: canonical destination register ->
    /// `(ldmatrix_item_index, shared_start_addr_reg, matrix_index)` within the current epoch.
    pub(super) deferred_addr: HashMap<String, (usize, String, u32)>,
    pub(super) options: Options,
    pub(super) forward_bf16: bool,
    pub(super) counts: Counts,
    /// The chains of f32 products in the single-instruction arrangement that are open here: the
    /// names of the four accumulator registers of the program, and the eight registers that hold
    /// the accumulator split in two partial sums. While a chain is open, the registers of the
    /// program do NOT hold the accumulator: every chain is ended (see `chain_end_one`) before a
    /// statement that names one of them, before a branch, at a label, at the bounds of a scope
    /// and at the end of the body. Several may be open at once (products of several accumulators
    /// in turn); ordered, for the text written not to depend on the order of a hash table.
    pub(super) active_chains: BTreeMap<[String; 4], [String; 8]>,
    /// The f16 accumulators that the registers of the program do not hold here: a product with
    /// f16 accumulators leaves its result in the Volta layout (the four registers of
    /// `Form::Half`), which the next product on it takes as it is, and the two registers of the
    /// program get it only where an open chain would end: before a statement that names one of
    /// them, before a branch, at a label, at the bounds of a scope, at the end of the body.
    pub(super) kept_halves: BTreeMap<[String; 2], Vec<String>>,
    /// Paired `.f16`-accumulator (`PairKind::Fp16Half`) registers kept open in Volta `m8n8k4`
    /// `{v0, v1, v2, v3}` layout across consecutive K-steps in a basic block.
    pub(super) kept_q_halves: BTreeMap<[String; 4], [String; 4]>,
    /// Paired `INT8` (`PairKind::Int8`) accumulators kept open in exact FP32 `{fx0..fx3, fy0..fy3}`
    /// across up to `K <= 1024` (`s8*s8`) or `K <= 256` (`u8`) within a basic block.
    pub(super) active_int8_chains: BTreeMap<[String; 8], ActiveInt8Chain>,
    /// Total distinct `(dx, dy)` INT8 pairs in the function, used to bound simultaneously open chains.
    pub(super) distinct_int8_pairs: usize,
    /// Active 2-slot cache keys for `Form::QColsByte` (`<= 16` live registers).
    pub(super) q_cols_byte_slots: Vec<Key>,
    /// Active bounded cache keys for `Form::QRowsByte`.
    pub(super) q_rows_byte_slots: Vec<Key>,
    /// Count of cached `Form::QBf16Fast` entries in the current basic block.
    pub(super) q_bf16_fast_count: usize,
    /// Count of cached `Form::Bf16Fast` entries in the current basic block.
    pub(super) bf16_fast_count: usize,
    /// Deferred `st.shared` instructions from batched `cp.async` loads (up to 4 in flight).
    pub(super) pending_cp_stores: Vec<PendingCpStore>,
    pub(super) pending_cp_kind: Option<(u32, bool)>,
    /// The index of the item being processed, for chain detection.
    pub(super) current_index: usize,
    /// The forms of the instructions replaced by a reported trap, in the order of the body.
    pub(super) reported_forms: Vec<String>,
}

impl<'a> Body<'a> {
    pub(super) fn fresh(&mut self) -> String {
        self.registers += 1;
        format!("%vf_r{}", self.registers - 1)
    }

    pub(super) fn fresh_n<const N: usize>(&mut self) -> [String; N] {
        std::array::from_fn(|_| self.fresh())
    }

    pub(super) fn fresh_half(&mut self) -> String {
        self.half_registers += 1;
        format!("%vf_x{}", self.half_registers - 1)
    }

    pub(super) fn fresh_wide(&mut self) -> String {
        self.wide_registers += 1;
        format!("%vf_q{}", self.wide_registers - 1)
    }

    /// The register that holds a lane value.
    pub(super) fn lane(&mut self, value: Lane) -> String {
        let value = value.canonical();
        if !self.lane.contains(&value) {
            for needed in value.needs() {
                self.lane(needed);
            }
            self.lane.push(value);
        }
        value.name()
    }

    pub(super) fn recall(&self, form: Form, sources: &[&str]) -> Option<Vec<String>> {
        let key = (form, sources.iter().map(|s| s.to_string()).collect());
        self.remembered.get(&key).cloned()
    }

    /// The four registers that hold `form` of `sources`, which the `ldmatrix` that loads `sources`
    /// fills (`filling` when called from there).
    pub(super) fn operand(&mut self, form: Form, sources: &[&str], filling: bool) -> Vec<String> {
        let key: Key = (form, sources.iter().map(|s| s.to_string()).collect());
        if filling {
            self.filled.insert(key.clone());
        }
        if let Some(found) = self.loaded.get(&key) {
            return found.clone();
        }
        let registers: [String; 4] = self.fresh_n();
        self.loaded.insert(key, registers.to_vec());
        registers.to_vec()
    }

    /// The address that a lane gives to `ldmatrix` for one of its rows, fetched once per instruction
    /// (`known`).
    pub(super) fn row_address(&mut self, start: &str, lane: Lane, known: &mut Vec<(Lane, String)>) -> String {
        let lane = lane.canonical();
        if let Some((_, row)) = known.iter().find(|(held, _)| *held == lane) {
            return row.clone();
        }
        let row = self.shuffle(start, lane);
        known.push((lane, row.clone()));
        row
    }

    /// Persistent `ldmatrix` start-address slot for a group of multi-def integer operands,
    /// shared across all defining `ldmatrix` sites and consuming integer `mma` sites.
    pub(super) fn multi_start_slot(&mut self, group: &str) -> String {
        if let Some(slot) = self.multi_start.get(group) {
            return slot.clone();
        }
        let slot = self.fresh();
        self.multi_start.insert(group.to_string(), slot.clone());
        slot
    }

    /// Load the 16 bytes at each address into four registers: with one instruction each if every
    /// address is a multiple of 16 (see the module documentation), word by word otherwise. The test
    /// needs an instruction after it (`followed`), for its last label to stand on.
    pub(super) fn wide_loads(&mut self, loads: &[(String, Vec<String>)], followed: bool, static_aligned: bool) {
        let words = |body: &mut Self| {
            for (address, registers) in loads {
                emit!(body, "ld.shared.u32 {}, [{address}];", registers[0]);
                for (word, register) in registers.iter().enumerate().skip(1) {
                    emit!(body, "ld.shared.u32 {register}, [{address}+{}];", 4 * word);
                }
            }
        };
        let wide = |body: &mut Self| {
            for (address, registers) in loads {
                emit!(body, "ld.shared.v4.u32 {{{}}}, [{address}];", registers.join(", "));
            }
        };
        let Some((first, rest)) = loads.split_first() else {
            return;
        };
        if self.options.aligned_rows || static_aligned {
            return wide(self);
        }
        if !followed {
            return words(self);
        }
        let bits = self.fresh();
        let mut all = first.0.as_str();
        for (address, _) in rest {
            emit!(self, "or.b32 {bits}, {all}, {address};");
            all = bits.as_str();
        }
        emit!(self, "and.b32 {bits}, {all}, 15;");
        let (unaligned, done) = (format!("$vf_u{}", self.checks), format!("$vf_a{}", self.checks));
        self.checks += 1;
        emit!(self, "setp.ne.u32 %vf_n, {bits}, 0;");
        emit!(self, "@%vf_n bra {unaligned};");
        wide(self);
        emit!(self, "bra {done};");
        let _ = write!(self.out, "\n{unaligned}:");
        words(self);
        let _ = write!(self.out, "\n{done}:");
        // The labels end the basic block; what was derived from operands before them still holds.
        self.shuffles = 0;
    }

    pub(super) fn remember(&mut self, form: Form, sources: &[&str], values: &[String]) {
        let key: Key = (form, sources.iter().map(|s| s.to_string()).collect());
        for source in sources {
            self.dependents.entry(source.to_string()).or_default().push(key.clone());
        }
        self.remembered.insert(key, values.to_vec());
    }

    /// Evict a specific cached `Form` entry from `remembered`.
    pub(super) fn forget_key(&mut self, key: &Key) {
        self.remembered.remove(key);
        self.q_cols_byte_slots.retain(|k| k != key);
        self.q_rows_byte_slots.retain(|k| k != key);
    }

    /// Emit instructions into the out-of-line `cold_out` buffer (placed at function end),
    /// preserving the hot path's `first_line`, `shuffles`, and `remembered` state.
    pub(super) fn with_cold(&mut self, f: impl FnOnce(&mut Self)) {
        std::mem::swap(&mut self.out, &mut self.cold_out);
        let saved_first_line = self.first_line;
        let saved_shuffles = self.shuffles;
        let saved_remembered = self.remembered.clone();
        let saved_dependents = self.dependents.clone();
        self.first_line = false;
        self.shuffles = 0;
        f(self);
        self.remembered = saved_remembered;
        self.dependents = saved_dependents;
        self.shuffles = saved_shuffles;
        self.first_line = saved_first_line;
        std::mem::swap(&mut self.out, &mut self.cold_out);
    }

    /// Emit all queued `st.shared` instructions from a batched `cp.async` group.
    pub(super) fn flush_pending_cp_stores(&mut self) {
        self.pending_cp_kind = None;
        let stores = std::mem::take(&mut self.pending_cp_stores);
        for s in stores {
            emit!(
                self,
                "{}st.shared{}.u32 [{}+{}], {};",
                s.guard,
                s.shape,
                s.to_base,
                s.to_off,
                s.list
            );
        }
    }

    /// Register `name` gets a new value: forget what was derived from the old one.
    pub(super) fn written(&mut self, name: &str) {
        self.all_ones.remove(name);
        self.zeros.remove(name);
        if let Some(keys) = self.dependents.remove(name) {
            for key in keys {
                self.remembered.remove(&key);
            }
            self.q_cols_byte_slots.retain(|k| self.remembered.contains_key(k));
            self.q_rows_byte_slots.retain(|k| self.remembered.contains_key(k));
        }
    }

    /// The registers `name<digits>` get a new meaning: everything known of each is forgotten,
    /// what was derived from it, that it holds a mask of all lanes, that it holds zero. (Until
    /// 2026-11-18 only the members something was derived from were looked at: a register set
    /// to -1 inside a scope that declares the family again was still taken for a full mask
    /// after the scope, where the name is the outer register's. And until 2026-11-19 the
    /// registers known to be zero were left out, a table added the day before: a chain on
    /// accumulators of the outer family began from zero where the inner one had been set to
    /// zero, and their own value was lost. So every table that goes
    /// by the name of a register is in `written`, and its names are collected here.)
    pub(super) fn family_written(&mut self, prefix: &str) {
        let members: Vec<String> = self
            .dependents
            .keys()
            .chain(self.all_ones.iter())
            .chain(self.zeros.iter())
            .filter(|name| {
                name.strip_prefix(prefix)
                    .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
            })
            .cloned()
            .collect();
        for name in members {
            self.written(&name);
        }
    }

    /// A label: what follows can be reached from elsewhere.
    pub(super) fn label(&mut self) {
        self.remembered.clear();
        self.dependents.clear();
        self.q_cols_byte_slots.clear();
        self.q_rows_byte_slots.clear();
        self.q_bf16_fast_count = 0;
        self.bf16_fast_count = 0;
        self.all_ones.clear();
        self.zeros.clear();
        self.deferred_addr.clear();
        self.shuffles = 0;
    }

    /// End the basic block here if it holds many shuffles already.
    pub(super) fn split(&mut self) {
        if self.shuffles < SPLIT_AFTER {
            return;
        }
        let lane = self.lane(Lane::Id);
        emit!(self, "setp.eq.u32 %vf_n, {lane}, {};", 32 + self.splits);
        emit!(self, "@%vf_n bra {NEVER};");
        self.splits += 1;
        self.shuffles = 0;
    }

    pub(super) fn redeclared(&mut self, names: &[(String, bool)]) {
        for (name, family) in names {
            if *family {
                self.family_written(name);
            } else {
                self.written(name);
            }
        }
    }

    pub(super) fn shuffle(&mut self, source: &str, lane: Lane) -> String {
        let (d, lane) = (self.fresh(), self.lane(lane));
        emit!(self, "shfl.sync.idx.b32 {d}, {source}, {lane}, 31, -1;");
        self.shuffles += 1;
        d
    }

    /// The value of `source` in the lane `lane ^ mask`.
    pub(super) fn exchange(&mut self, source: &str, mask: u32) -> String {
        let d = self.fresh();
        emit!(self, "shfl.sync.bfly.b32 {d}, {source}, {mask}, 31, -1;");
        self.shuffles += 1;
        d
    }

    fn emit_before_stmt(&mut self, range_start: usize, f: impl FnOnce(&mut Self)) {
        self.out.push_str(&self.text[self.copied..range_start]);
        self.copied = range_start;
        self.first_line = true;
        f(self);
        if !self.first_line {
            self.out.push_str("\n\t");
            self.first_line = true;
        }
    }

    fn flush_before_statement(&mut self, range_start: usize, opcode: &str, operands: &str) {
        let flush_cp = !self.pending_cp_stores.is_empty() && !opcode.starts_with("cp.async.") && {
            let shared_read = opcode.starts_with("ldmatrix.")
                || opcode.starts_with("wmma.load.")
                || (opcode.starts_with("ld.")
                    && !opcode
                        .split('.')
                        .any(|w| matches!(w, "global" | "local" | "param" | "const")));
            is_control_flow(opcode)
                || opcode == ".reg"
                || super::may_change_shared(opcode)
                || shared_read
                || scan::names(first_operand(operands)).any(|n| {
                    self.pending_cp_stores
                        .iter()
                        .any(|s| s.to_base == n || s.guard_reg.as_deref() == Some(n))
                })
        };

        let mut q_half_to_flush: Vec<[String; 4]> = Vec::new();
        let mut i8_to_flush: Vec<[String; 8]> = Vec::new();
        if !self.kept_q_halves.is_empty() || !self.active_int8_chains.is_empty() {
            if is_control_flow(opcode) || opcode == ".reg" {
                q_half_to_flush.extend(self.kept_q_halves.keys().cloned());
                i8_to_flush.extend(self.active_int8_chains.keys().cloned());
            } else if self.plan.pairs.first.contains(&self.current_index)
                || self.plan.pairs.bf16_group_member.contains(&self.current_index)
            {
                // Handled at the partner or coalesced group anchor.
            } else if let Some(pair) = self.plan.pairs.second.get(&self.current_index) {
                let mut keep_q: Option<[String; 4]> = None;
                let mut keep_i8: Option<[String; 8]> = None;
                let mut touched: HashSet<&str> = HashSet::new();
                let mut add_pair_regs = |p: &super::pairs::Pair<'a>| {
                    touched.extend(p.x.iter().chain(&p.y).copied());
                    touched.extend(p.cx.iter().chain(&p.cy).copied());
                    touched.extend(p.a.iter().chain(&p.bx).chain(&p.by).copied());
                };
                if let Some(grp) = self.plan.pairs.bf16_groups.get(&self.current_index) {
                    for &member_idx in grp {
                        if let Some(mp) = self.plan.pairs.second.get(&member_idx) {
                            add_pair_regs(mp);
                        }
                    }
                } else {
                    add_pair_regs(pair);
                    if pair.kind == super::pairs::PairKind::Fp16Half && pair.cx == pair.x && pair.cy == pair.y {
                        keep_q = Some([
                            pair.x[0].to_string(),
                            pair.x[1].to_string(),
                            pair.y[0].to_string(),
                            pair.y[1].to_string(),
                        ]);
                    } else if matches!(
                        pair.kind,
                        super::pairs::PairKind::Int8 { satfinite, .. } if !satfinite || self.options.fast_int8_sat
                    ) && pair.cx == pair.x
                        && pair.cy == pair.y
                    {
                        keep_i8 = Some(std::array::from_fn(|i| {
                            if i < 4 {
                                pair.x[i].to_string()
                            } else {
                                pair.y[i - 4].to_string()
                            }
                        }));
                    }
                }
                q_half_to_flush.extend(
                    self.kept_q_halves
                        .keys()
                        .filter(|k| keep_q.as_ref() != Some(*k) && k.iter().any(|r| touched.contains(r.as_str())))
                        .cloned(),
                );
                i8_to_flush.extend(
                    self.active_int8_chains
                        .keys()
                        .filter(|k| keep_i8.as_ref() != Some(*k) && k.iter().any(|r| touched.contains(r.as_str())))
                        .cloned(),
                );
            } else {
                let named: HashSet<&str> = scan::names(operands).collect();
                q_half_to_flush.extend(
                    self.kept_q_halves
                        .keys()
                        .filter(|k| k.iter().any(|r| named.contains(r.as_str())))
                        .cloned(),
                );
                i8_to_flush.extend(
                    self.active_int8_chains
                        .keys()
                        .filter(|k| k.iter().any(|r| named.contains(r.as_str())))
                        .cloned(),
                );
            }
        }

        if flush_cp || !q_half_to_flush.is_empty() || !i8_to_flush.is_empty() {
            self.emit_before_stmt(range_start, |body| {
                if flush_cp {
                    body.flush_pending_cp_stores();
                }
                for key in q_half_to_flush {
                    body.q_half_end_one(key);
                }
                for key in i8_to_flush {
                    body.int8_chain_end_one(key);
                }
            });
        }
    }

    /// Replace the statement at `range` if it is one this module rewrites. `followed`: an instruction
    /// comes after it in its block. The registers of pairs it reads are in Turing's layout while it
    /// runs (`Plan::pairs`).
    pub(super) fn statement(
        &mut self,
        range: Range<usize>,
        guarded: bool,
        opcode: &str,
        operands: &str,
        followed: bool,
    ) -> Result<(), Unsupported> {
        self.flush_before_statement(range.start, opcode, operands);
        if let Some(registers) = self.plan.pairs.before.get(&self.current_index).cloned() {
            self.out.push_str(&self.text[self.copied..range.start]);
            self.copied = range.start;
            self.first_line = true;
            self.pair_conversions(&registers, Lane::QBack);
            // (The statement starts a line of its own, copied or replaced.)
            self.out.push_str("\n\t");
            self.first_line = true;
        }
        self.rewrite(range.clone(), guarded, opcode, operands, followed)?;
        if let Some(registers) = self.plan.pairs.after.get(&self.current_index).cloned() {
            self.out.push_str(&self.text[self.copied..range.end]);
            self.copied = range.end;
            self.first_line = false;
            self.pair_conversions(&registers, Lane::QForward);
        }
        Ok(())
    }

    /// Registers of pairs shuffled in place: to Turing's layout (`Lane::QBack`) or back.
    fn pair_conversions(&mut self, registers: &[&str], index: Lane) {
        let index = self.lane(index);
        for register in registers {
            self.written(register);
            emit!(self, "shfl.sync.idx.b32 {register}, {register}, {index}, 31, -1;");
            self.shuffles += 1;
            self.split();
        }
    }

    fn rewrite(
        &mut self,
        range: Range<usize>,
        guarded: bool,
        opcode: &str,
        operands: &str,
        followed: bool,
    ) -> Result<(), Unsupported> {
        let later = later_only(opcode, operands);
        if let Some(reason) = &later
            && !(self.options.reported_traps && self.address_bits == 64 && reported_trap_form(opcode))
        {
            return Err(Unsupported(reason.clone()));
        }
        // An open chain ends before a statement that names its accumulator (a product of another
        // chain too), for the registers of the program to hold it again; and every chain before a
        // branch: the lanes that take it go where the program reads the accumulator in its own
        // layout (the back edge of a loop, a way out of it). What is written here comes before
        // the statement in the text, and before those since the last one rewritten, which are not
        // copied yet: none of them names the accumulator, or the chain would have ended there.
        if !self.active_chains.is_empty() || !self.kept_halves.is_empty() {
            if is_branch(opcode) {
                self.chain_end_all();
            } else {
                // A product of a chain, or one with f16 accumulators: it takes its accumulator
                // in the layout it is kept in.
                let product = self.plan.chain_products.contains(&self.current_index)
                    || (!guarded
                        && is_tensor(opcode)
                        && matches!(
                            parse(opcode, operands, &self.plan.constants16),
                            Ok(Tensor::Product { half: true, .. } | Tensor::Fp8Product { half: true, .. })
                        ));
                self.chain_end_touching(operands, product);
            }
        }
        if later.is_some() {
            if !self.pending_cp_stores.is_empty() {
                self.emit_before_stmt(range.start, |body| body.flush_pending_cp_stores());
            }
            self.reported_trap(range, opcode, operands);
            return Ok(());
        }
        // The two-input FP32 bounds are native. Blackwell also accepts a third input.
        let three_input_bound = matches!(opcode, "min.f32" | "max.f32" | "min.ftz.f32" | "max.ftz.f32")
            && scan::split_operands(operands).len() == 4;
        // The two FP32 results of a proven exact packed cancellation already have
        // zero low halves. A row-specialized product can use them without first
        // packing the result, shifting it and masking it again.
        if self.forward_bf16
            && !guarded
            && matches!(opcode, "shl.b32" | "and.b32")
            && let [dst, packed, bits] = scan::split_operands(operands).as_slice()
            && dst.starts_with("%bfgroup_")
            && let Some(lane) = match (opcode, *bits) {
                ("shl.b32", "16") => Some(0),
                ("and.b32", "0xffff0000") => Some(1),
                _ => None,
            }
            && let Some(pair) = self.recall(Form::Bf16Lanes, &[packed])
        {
            self.other(false, opcode, operands)?;
            self.out.push_str(&self.text[self.copied..range.start]);
            self.copied = range.end;
            self.first_line = true;
            emit!(self, "mov.b32 {dst}, {};", pair[lane]);
            return Ok(());
        }
        if let Some(alu) = self.plan.pairs.q_alu.get(&self.current_index).cloned() {
            if !alu.sources.iter().any(|(_, permute)| *permute) {
                return self.other(guarded, opcode, operands);
            }
            self.out.push_str(&self.text[self.copied..range.start]);
            self.copied = range.end;
            self.first_line = true;
            let mut mapped: Vec<String> = Vec::with_capacity(alu.sources.len());
            for &(src, permute) in &alu.sources {
                if permute {
                    if let Some(found) = self.recall(Form::QForward, &[src]) {
                        mapped.push(found[0].clone());
                    } else {
                        let reg = self.shuffle(src, Lane::QForward);
                        self.remember(Form::QForward, &[src], std::slice::from_ref(&reg));
                        self.split();
                        mapped.push(reg);
                    }
                } else {
                    mapped.push(src.to_string());
                }
            }
            emit!(self, "{opcode} {}, {};", alu.dst, mapped.join(", "));
            self.written(alu.dst);
            return Ok(());
        }
        if is_plain(opcode) || three_input_bound {
            return self.plain(range, opcode, operands, followed);
        }
        if opcode != TANH && !is_tensor(opcode) && !is_later(opcode) {
            return self.other(guarded, opcode, operands);
        }
        let tensor = if opcode == TANH {
            None
        } else {
            Some(parse(opcode, operands, &self.plan.constants16)?)
        };
        if guarded
            && !matches!(
                tensor,
                Some(Tensor::Copy { .. } | Tensor::Copied | Tensor::Store { .. })
            )
        {
            return Err(Unsupported(format!("{opcode}: guarded by a predicate")));
        }
        // The statement is `<guard><opcode><operands>;`.
        let at = opcode.as_ptr() as usize - self.text.as_ptr() as usize;
        let guard = self.text[range.start..at].to_string();
        self.out.push_str(&self.text[self.copied..range.start]);
        self.copied = range.end;
        self.first_line = true;
        match tensor {
            Some(Tensor::Copied) => {
                if !self.pending_cp_stores.is_empty() {
                    self.flush_pending_cp_stores();
                } else {
                    self.nothing(followed);
                }
                return Ok(());
            }
            Some(Tensor::Copy {
                size,
                cg,
                to,
                from,
                amount,
            }) => {
                self.copy(&guard, size, cg, to, from, amount, followed)?;
                self.counts.other += 1;
                return Ok(());
            }
            Some(Tensor::Pack { rounding, d, a, b }) => {
                self.pack(rounding, d, a, b);
                self.counts.other += 1;
                return Ok(());
            }
            Some(Tensor::Bound { plain, d, a, b, third }) => {
                if let Some(c) = third {
                    let intermediate = self.fresh();
                    self.bound(plain, &intermediate, a, b);
                    self.bound(plain, d, &intermediate, c);
                } else {
                    self.bound(plain, d, a, b);
                }
                self.counts.other += 1;
                return Ok(());
            }
            _ => {}
        }
        self.split();
        if self.plan.pairs.first.contains(&self.current_index)
            || self.plan.pairs.bf16_group_member.contains(&self.current_index)
        {
            // Computed with its partner or tile-guarded group, further on.
            self.counts.tensor += 1;
            return Ok(());
        }
        if self.plan.pairs.second.contains_key(&self.current_index) {
            self.mma_pair(followed);
            self.counts.tensor += 1;
            return Ok(());
        }
        match tensor {
            None => return self.tanh(operands),
            Some(Tensor::Copy { .. } | Tensor::Copied | Tensor::Pack { .. } | Tensor::Bound { .. }) => {
                unreachable!("handled above")
            }
            Some(Tensor::Product { half, d, a, b, c }) if half => self.mma_f16(&d, &a, &b, &c),
            Some(Tensor::Product { d, a, b, c, .. }) if self.plan.chain_products.contains(&self.current_index) => {
                // Single-instruction chain form: one m8n8k4 per m16n8k8 (two per m16n8k16).
                assert_eq!(a.len(), 2 * b.len(), "chain product must have two A registers per B register");
                for (a_half, &b_reg) in a.chunks(2).zip(&b) {
                    self.mma_f32_chain(&d, a_half, b_reg, &c);
                }
            }
            Some(Tensor::Product { d, a, b, c, .. }) => self.mma_f32(&d, &a, &b, &c),
            Some(Tensor::Bytes {
                types,
                satfinite,
                d,
                a,
                b,
                c,
            }) => self.mma_bytes(&types, satfinite, &d, a, b, &c)?,
            Some(Tensor::AmpereBytes {
                types,
                satfinite,
                d,
                a,
                b,
                c,
            }) => self.mma_ampere_bytes(&types, satfinite, &d, &a, &b, &c)?,
            Some(Tensor::Nibbles {
                a_signed,
                b_signed,
                satfinite,
                d,
                a,
                b,
                c,
            }) => self.mma_nibbles(a_signed, b_signed, satfinite, &d, &a, &b, &c),
            Some(Tensor::Wmma { kind, d, a, b, c }) => self.wmma_mma(kind, &d, &a, &b, &c, followed)?,
            Some(Tensor::Fp8Product {
                half,
                a_type,
                b_type,
                d,
                a,
                b,
                c,
            }) => self.mma_fp8(half, a_type, b_type, &d, &a, &b, &c),
            Some(Tensor::Sums { element, d, a, b, c }) => self.mma_sums(element, &d, &a, &b, &c, followed),
            Some(Tensor::BlockScaled {
                kind,
                d,
                a,
                b,
                c,
                scale_a,
                byte_id_a,
                thread_id_a,
                scale_b,
                byte_id_b,
                thread_id_b,
            }) => self.mma_block_scaled(
                kind,
                &d,
                &a,
                &b,
                &c,
                scale_a,
                byte_id_a,
                thread_id_a,
                scale_b,
                byte_id_b,
                thread_id_b,
            ),
            Some(Tensor::Load {
                transposed,
                shared,
                r,
                base,
                offset,
            }) => self.ldmatrix(opcode, transposed, shared, &r, base, offset, followed)?,
            Some(Tensor::LoadM16B8 { shared, r, base, offset }) => {
                self.ldmatrix_m16n16_trans_b8(opcode, shared, &r, base, offset)?;
            }
            Some(Tensor::Store {
                transposed,
                src,
                base,
                offset,
            }) => self.stmatrix(opcode, &guard, &src, base, offset, transposed)?,
            Some(Tensor::Transpose { d, a }) => self.movmatrix(d, a),
        }
        self.counts.tensor += 1;
        Ok(())
    }

    /// A statement that stays as it is: note what it declares or writes.
    pub(super) fn other(&mut self, guarded: bool, opcode: &str, operands: &str) -> Result<(), Unsupported> {
        if opcode == ".reg" {
            // Before declaring, save the previous width of each single so it can be restored
            // when this scope closes (a declaration inside { } shadows the outer one until }).
            let mut saved = if !self.scopes.is_empty() {
                self.declarations.save_singles(operands)
            } else {
                Vec::new()
            };
            let families = self.declarations.families.len();
            let names = self.declarations.declare(operands);
            if !self.scopes.is_empty() {
                saved.extend(self.declarations.hide_singles(families));
            }
            self.redeclared(&names);
            if let Some(scope) = self.scopes.last_mut() {
                scope.previous.extend(saved);
                scope.names.extend(names);
            }
        } else {
            // (Before the destination is forgotten: it may be its own source.)
            let mov32 = !guarded && matches!(opcode, "mov.b32" | "mov.u32" | "mov.s32" | "mov.f32");
            let mov16 = !guarded && matches!(opcode, "mov.b16" | "mov.u16" | "mov.s16");
            let parts = if mov32 || mov16 {
                scan::split_operands(operands)
            } else {
                Vec::new()
            };
            let zero = if mov32 && let [register, value] = parts.as_slice() {
                scan::register(register).is_some() && (is_zero(value) || self.zeros.contains(*value))
            } else {
                false
            };
            for name in scan::names(first_operand(operands)) {
                self.written(name);
            }
            // A member mask of all lanes is usually put in a register first.
            if mov32
                && opcode != "mov.f32"
                && let [register, value] = parts.as_slice()
                && all_ones(value)
                && scan::register(register).is_some()
            {
                self.all_ones.insert(register.to_string());
            }
            if mov16
                && let [register, value] = parts.as_slice()
                && super::types::integer(value) == Some(0x8000)
                && scan::register(register).is_some()
            {
                self.remember(Form::Bf16NegativeZero, &[register], &[]);
            }
            if zero {
                self.zeros.insert(first_operand(operands).trim().to_string());
            }
        }
        Ok(())
    }

    /// Replace the statement at `range`, an instruction that `reported_trap_form` accepts, by a
    /// reported trap (`Options::reported_traps`), under the statement's guard: a call of
    /// `__assertfail` with the message for the form (`trap_message_name`), the file `volta-forever`,
    /// the number of the trap in the body and the name of the function (`TRAP_FUNCTION`, named by
    /// the module), and a `trap`, which stops the thread if the call ever returned. Its registers and
    /// parameters are of a block of their own. What the instruction would have written is not
    /// written: nothing runs after the trap, and where the guard is false the instruction writes
    /// nothing either.
    fn reported_trap(&mut self, range: Range<usize>, opcode: &str, operands: &str) {
        let at = opcode.as_ptr() as usize - self.text.as_ptr() as usize;
        let guard = self.text[range.start..at].to_string();
        for name in scan::names(first_operand(operands)) {
            self.written(name);
        }
        self.out.push_str(&self.text[self.copied..range.start]);
        self.copied = range.end;
        self.first_line = true;
        self.counts.reported += 1;
        self.reported_forms.push(opcode.to_string());
        let site = self.counts.reported;
        let message = trap_message_name(opcode);
        emit!(self, "{{");
        emit!(self, ".reg .b64 %vf_trap_q<3>;");
        for (index, kind) in ["b64", "b64", "b32", "b64", "b64"].iter().enumerate() {
            emit!(self, ".param .{kind} %vf_trap_a{index};");
        }
        // The message, the file and the function: parameters 0, 1 and 3.
        for (register, (string, parameter)) in [(message.as_str(), 0), (TRAP_FILE, 1), (TRAP_FUNCTION, 3)]
            .into_iter()
            .enumerate()
        {
            emit!(self, "mov.u64 %vf_trap_q{register}, {string};");
            emit!(self, "cvta.global.u64 %vf_trap_q{register}, %vf_trap_q{register};");
            emit!(self, "st.param.b64 [%vf_trap_a{parameter}], %vf_trap_q{register};");
        }
        emit!(self, "st.param.b32 [%vf_trap_a2], {site};");
        emit!(self, "st.param.b64 [%vf_trap_a4], 1;");
        emit!(
            self,
            "{guard}call __assertfail, (%vf_trap_a0, %vf_trap_a1, %vf_trap_a2, %vf_trap_a3, %vf_trap_a4);"
        );
        emit!(self, "}}");
        emit!(self, "{guard}trap;");
    }

    /// Declarations of the generated registers and the computation of the lane values.
    pub(super) fn prologue(&self) -> String {
        let mut text = String::new();
        if self.registers > 0 {
            let _ = write!(text, "\n\t.reg .b32 %vf_r<{}>;", self.registers);
        }
        if self.wide_registers > 0 {
            let _ = write!(text, "\n\t.reg .b64 %vf_q<{}>;", self.wide_registers);
        }
        if self.half_registers > 0 {
            let _ = write!(text, "\n\t.reg .b16 %vf_x<{}>;", self.half_registers);
        }
        for predicate in [false, true] {
            let names: Vec<String> = self
                .lane
                .iter()
                .filter(|value| matches!(value, Lane::Has(_)) == predicate)
                .map(|value| value.name())
                .collect();
            if !names.is_empty() {
                let kind = if predicate { ".pred" } else { ".b32" };
                let _ = write!(text, "\n\t.reg {kind} {};", names.join(", "));
            }
        }
        if self.splits > 0
            || self.checks > 0
            || self.partial_copies > 0
            || self.atomic_loops > 0
            || self.scratch_predicate
        {
            text.push_str("\n\t.reg .pred %vf_n;");
        }
        for value in &self.lane {
            let _ = write!(text, "\n\t{}", value.code());
        }
        if self.splits > 0 {
            // Where the branches that end long blocks go; no thread ever does.
            let _ = write!(text, "\n\tbra $vf_body;\n{NEVER}:\n\ttrap;\n$vf_body:");
        }
        text
    }
}
