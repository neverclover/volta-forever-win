//! FP16 tensor-core products and the chain arrangement: `tanh` expansion, the two-instruction
//! Volta scheme for FP16 products (even/odd k and rows/columns), f16 and f32 accumulators,
//! and the single-instruction chain form for runs of products on the same accumulator.

use std::fmt::Write as _;

use crate::scan;

use super::body::Body;
use super::lane::Lane;
use super::pairs::PairKind;
use std::collections::HashSet;

use super::types::{ByteElement, Form, first_operand};
use super::{TANH, Unsupported};

impl<'a> Body<'a> {
    /// `tanh.approx.f32 d, s;` as instructions every target has: tanh(s) = 1 - 2 / (exp(2s) + 1), and
    /// s itself where |s| < 0.004 (the formula cancels there; the error of returning s is below
    /// s^3 / 3). Saturates to +-1 like the instruction.
    pub(super) fn tanh(&mut self, operands: &str) -> Result<(), Unsupported> {
        let (dst, src) = match scan::split_operands(operands)[..] {
            [dst, src] if scan::register(dst).is_some() => (dst, src),
            _ => return Err(Unsupported(format!("{TANH}{operands}: operands not recognised"))),
        };
        emit!(self, "{{");
        emit!(self, ".reg .f32 %vf_e, %vf_a;");
        emit!(self, ".reg .pred %vf_p;");
        emit!(self, "mul.f32 %vf_e, {src}, 0f4038AA3B;");
        emit!(self, "ex2.approx.f32 %vf_e, %vf_e;");
        emit!(self, "add.f32 %vf_e, %vf_e, 0f3F800000;");
        emit!(self, "rcp.approx.f32 %vf_e, %vf_e;");
        emit!(self, "fma.rn.f32 %vf_e, %vf_e, 0fC0000000, 0f3F800000;");
        emit!(self, "abs.f32 %vf_a, {src};");
        emit!(self, "setp.lt.f32 %vf_p, %vf_a, 0f3B83126F;");
        emit!(self, "selp.f32 {dst}, {src}, %vf_e, %vf_p;");
        self.out.push_str("\n}");
        self.written(dst);
        self.counts.tanh += 1;
        Ok(())
    }

    /// The A registers of an FP16 mma with their halves swapped.
    pub(super) fn swapped(&mut self, a: &[&str]) -> Vec<String> {
        if let Some(found) = self.recall(Form::Swapped, a) {
            return found;
        }
        let x: [String; 2] = self.fresh_n();
        for (x, a) in x.iter().zip(a) {
            emit!(self, "shf.l.wrap.b32 {x}, {a}, {a}, 16;");
        }
        self.remember(Form::Swapped, a, &x);
        x.to_vec()
    }

    /// The B operands of the two Volta instructions for the FP16 B register `b`: registers 0 and 1 for
    /// the first one, 2 and 3 for the second.
    pub(super) fn columns(&mut self, b: &str) -> Vec<String> {
        let b_canon = self.plan.origin_reg(b).to_string();
        if self.plan.columns.contains(b_canon.as_str()) {
            if self.plan.is_deferred(Form::Columns, &[&b_canon]) {
                if let Some(found) = self.recall(Form::Columns, &[&b_canon]) {
                    return found;
                }
                let (_, start, matrix) = self.deferred_addr[&b_canon].clone();
                let y: [String; 4] = self.fresh_n();
                let half = self.lane(Lane::HalfOffset);
                for (pass, other) in [false, true].into_iter().enumerate() {
                    let row = self.shuffle(&start, Lane::PassRow(matrix, other));
                    emit!(self, "add.u32 {row}, {row}, {half};");
                    emit!(self, "ld.shared.u32 {}, [{row}];", y[2 * pass]);
                    emit!(self, "ld.shared.u32 {}, [{row}+8];", y[2 * pass + 1]);
                }
                self.remember(Form::Columns, &[&b_canon], &y);
                self.split();
                return y.to_vec();
            }
            return self.operand(Form::Columns, &[&b_canon], false);
        }
        if let Some(found) = self.recall(Form::Columns, &[b]) {
            return found;
        }
        // In the lanes of an even group c: the elements (2k, c), (2k, c+1) and (2k+1, c), (2k+1, c+1)
        // of B, where k is the thread. (The lanes of odd groups compute values nobody reads.)
        // The upper half of the warp reads groups 2, 3, 6, 7 and wants the other parity.
        let next = self.exchange(b, 4);
        let [first, second] = self.fresh_n();
        let (cf, cs) = (self.lane(Lane::ColFirst), self.lane(Lane::ColSecond));
        emit!(self, "prmt.b32 {first}, {b}, {next}, {cf};");
        emit!(self, "prmt.b32 {second}, {b}, {next}, {cs};");
        let y = vec![
            self.shuffle(&first, Lane::Columns(false)),
            self.shuffle(&first, Lane::Columns(true)),
            self.shuffle(&second, Lane::Columns(false)),
            self.shuffle(&second, Lane::Columns(true)),
        ];
        self.remember(Form::Columns, &[b], &y);
        y
    }

    pub(super) fn load_rows(&mut self, a0: &str, a1: &str) -> Vec<String> {
        if !self.plan.is_deferred(Form::Rows, &[a0, a1]) {
            return self.operand(Form::Rows, &[a0, a1], false);
        }
        if let Some(found) = self.recall(Form::Rows, &[a0, a1]) {
            return found;
        }
        let (_, start, first) = self.deferred_addr[a0].clone();
        let (_, _, second) = self.deferred_addr[a1];
        let row = self.shuffle(&start, Lane::PairRow(first, second));
        let regs: [String; 4] = self.fresh_n();
        emit!(self, "ld.shared.v4.u32 {{{}}}, [{row}];", regs.join(", "));
        self.remember(Form::Rows, &[a0, a1], &regs);
        self.split();
        regs.to_vec()
    }

    pub(super) fn load_cols(&mut self, b: &str) -> Vec<String> {
        if !self.plan.is_deferred(Form::Cols, &[b]) {
            return self.operand(Form::Cols, &[b], false);
        }
        if let Some(found) = self.recall(Form::Cols, &[b]) {
            return found;
        }
        let (_, start, matrix) = self.deferred_addr[b].clone();
        let row = self.shuffle(&start, Lane::ColumnRow(matrix));
        let regs: [String; 4] = self.fresh_n();
        emit!(self, "ld.shared.v4.u32 {{{}}}, [{row}];", regs.join(", "));
        self.remember(Form::Cols, &[b], &regs);
        self.split();
        regs.to_vec()
    }

    fn gather_q_rows(&mut self, a: &[&str; 2]) -> Vec<String> {
        if let Some(found) = self.recall(Form::RegQRows, a) {
            return found;
        }
        let mut regs = Vec::with_capacity(4);
        if a[0] == a[1] {
            for word in 0..4u32 {
                regs.push(self.shuffle(a[0], Lane::QRow4(word)));
            }
        } else {
            let odd = self.lane(Lane::Has(1));
            let [cross, even_w, odd_w]: [String; 3] = self.fresh_n();
            emit!(self, "selp.b32 {cross}, {}, {}, {odd};", a[0], a[1]);
            let theirs = self.exchange(&cross, 1);
            emit!(self, "selp.b32 {even_w}, {theirs}, {}, {odd};", a[0]);
            emit!(self, "selp.b32 {odd_w}, {}, {theirs}, {odd};", a[1]);
            let r0 = self.shuffle(&even_w, Lane::QRowPair(false));
            let r1 = self.shuffle(&odd_w, Lane::QRowPair(false));
            let r2 = self.shuffle(&even_w, Lane::QRowPair(true));
            let r3 = self.shuffle(&odd_w, Lane::QRowPair(true));
            regs.extend([r0, r1, r2, r3]);
        }
        self.remember(Form::RegQRows, a, &regs);
        self.split();
        regs
    }

    fn gather_q_cols(&mut self, b: &[&str; 2]) -> Vec<String> {
        if let Some(found) = self.recall(Form::RegQCols, b) {
            return found;
        }
        let mut regs = Vec::with_capacity(4);
        if b[0] == b[1] {
            for word in 0..4u32 {
                regs.push(self.shuffle(b[0], Lane::QCol4(word)));
            }
        } else {
            let odd = self.lane(Lane::Has(1));
            let [cross, even_w, odd_w]: [String; 3] = self.fresh_n();
            emit!(self, "selp.b32 {cross}, {}, {}, {odd};", b[0], b[1]);
            let theirs = self.exchange(&cross, 1);
            emit!(self, "selp.b32 {even_w}, {theirs}, {}, {odd};", b[0]);
            emit!(self, "selp.b32 {odd_w}, {}, {theirs}, {odd};", b[1]);
            let c0 = self.shuffle(&even_w, Lane::QColPair(false));
            let c1 = self.shuffle(&odd_w, Lane::QColPair(false));
            let c2 = self.shuffle(&even_w, Lane::QColPair(true));
            let c3 = self.shuffle(&odd_w, Lane::QColPair(true));
            regs.extend([c0, c1, c2, c3]);
        }
        self.remember(Form::RegQCols, b, &regs);
        self.split();
        regs
    }

    fn load_q_rows(&mut self, a: &[&str; 2]) -> Vec<String> {
        if !self.plan.is_deferred(Form::QRows, a) {
            return self.operand(Form::QRows, a, false);
        }
        if let Some(found) = self.recall(Form::QRows, a) {
            return found;
        }
        let (_, start, first) = self.deferred_addr[a[0]].clone();
        let (_, _, second) = self.deferred_addr[a[1]];
        let row = self.shuffle(&start, Lane::QRows(first, second));
        let regs: [String; 4] = self.fresh_n();
        emit!(self, "ld.shared.v4.u32 {{{}}}, [{row}];", regs.join(", "));
        self.remember(Form::QRows, a, &regs);
        self.split();
        regs.to_vec()
    }

    fn load_q_cols(&mut self, b: &[&str; 2], trans: bool) -> Vec<String> {
        let form = if trans { Form::QTransCols } else { Form::QCols };
        if !self.plan.is_deferred(form, b) {
            return self.operand(form, b, false);
        }
        if let Some(found) = self.recall(form, b) {
            return found;
        }
        let (stmt_x, start_x, mx) = self.deferred_addr[b[0]].clone();
        let (stmt_y, start_y, my) = self.deferred_addr[b[1]].clone();
        let regs: [String; 4] = self.fresh_n();
        if !trans {
            let row = if stmt_x == stmt_y {
                self.shuffle(&start_x, Lane::QColumns(mx, my))
            } else {
                let row_x = self.shuffle(&start_x, Lane::QColumnOf(mx));
                let row_y = self.shuffle(&start_y, Lane::QColumnOf(my));
                let upper = self.lane(Lane::Has(16));
                let row = self.fresh();
                emit!(self, "selp.b32 {row}, {row_y}, {row_x}, {upper};");
                row
            };
            emit!(self, "ld.shared.v4.u32 {{{}}}, [{row}];", regs.join(", "));
        } else {
            let col_off = self.lane(Lane::QTransOffset);
            for half in 0..2u32 {
                let row = if stmt_x == stmt_y {
                    self.shuffle(&start_x, Lane::QTransRows(mx, my, half))
                } else {
                    let row_x = self.shuffle(&start_x, Lane::QTransRowOf(mx, half));
                    let row_y = self.shuffle(&start_y, Lane::QTransRowOf(my, half));
                    let upper = self.lane(Lane::Has(16));
                    let row = self.fresh();
                    emit!(self, "selp.b32 {row}, {row_y}, {row_x}, {upper};");
                    row
                };
                let addr = self.fresh();
                emit!(self, "add.u32 {addr}, {row}, {col_off};");
                emit!(
                    self,
                    "ld.shared.v2.u32 {{{}, {}}}, [{addr}];",
                    regs[2 * half as usize],
                    regs[2 * half as usize + 1]
                );
            }
        }
        self.remember(form, b, &regs);
        self.split();
        regs.to_vec()
    }

    /// The two Volta instructions of an FP16 mma: accumulators `c` in, the result in fresh registers.
    pub(super) fn volta_pair<const N: usize>(&mut self, types: &str, a: &[&str], b: &str, c: &[String]) -> [String; N] {
        // The A and B operands of the first instruction (registers 0 and 1) and of the second.
        let (layouts, x, y) = if self.plan.in_halves(a, b) {
            // k 0..3, then k 4..7: rows of A, columns of B, as their `ldmatrix` loaded them.
            let a0 = self.plan.origin_reg(a[0]).to_string();
            let a1 = self.plan.origin_reg(a[1]).to_string();
            let b_canon = self.plan.origin_reg(b).to_string();
            let x = self.load_rows(&a0, &a1);
            ("row.col", x, self.load_cols(&b_canon))
        } else {
            // Even k, then odd k.
            let mut x = vec![a[0].to_string(), a[1].to_string()];
            x.extend(self.swapped(a));
            ("col.row", x, self.columns(b))
        };
        let [middle, result]: [[String; N]; 2] = [self.fresh_n(), self.fresh_n()];
        let opcode = format!("mma.sync.aligned.m8n8k4.{layouts}.{types}");
        emit!(
            self,
            "{opcode} {{{}}}, {{{}, {}}}, {{{}, {}}}, {{{}}};",
            middle.join(", "),
            x[0],
            x[1],
            y[0],
            y[1],
            c.join(", ")
        );
        emit!(
            self,
            "{opcode} {{{}}}, {{{}, {}}}, {{{}, {}}}, {{{}}};",
            result.join(", "),
            x[2],
            x[3],
            y[2],
            y[3],
            middle.join(", ")
        );
        result
    }

    /// The two products of a pair (`Plan::pairs`), at the second: computed together in Q layout on
    /// Volta's `mma.m8n8k4.row.col` (`docs/pairs.md`, sections 2 and 13). Handles FP16, INT8-TC,
    /// FP8, and guarded BF16-TC pairs.
    pub(super) fn mma_pair(&mut self, followed: bool) {
        let Some(pair) = self.plan.pairs.second.get(&self.current_index) else {
            return;
        };
        let kind = pair.kind;
        let x_regs = pair.x.clone();
        let y_regs = pair.y.clone();
        let cx_regs = pair.cx.clone();
        let cy_regs = pair.cy.clone();
        let operands: Vec<([&str; 2], [&str; 2], bool, bool, bool)> = pair
            .a
            .chunks(2)
            .zip(pair.bx.iter().zip(&pair.by))
            .zip(pair.a_from_ld.iter().zip(&pair.b_from_ld))
            .zip(&pair.transposed)
            .map(|(((a, (&bx, &by)), (&a_ld, &b_ld)), &trans)| ([a[0], a[1]], [bx, by], a_ld, b_ld, trans))
            .collect();
        let written: Vec<&str> = x_regs.iter().chain(&y_regs).copied().collect();
        match kind {
            PairKind::Fp16 => {
                let accumulators = x_regs.iter().chain(&y_regs).copied().collect::<Vec<&str>>().join(", ");
                let initial = cx_regs.iter().chain(&cy_regs).copied().collect::<Vec<&str>>().join(", ");
                let mut first = true;
                for (a, b, a_ld, b_ld, trans) in operands {
                    let is_trans = b_ld && trans;
                    let rows = if a_ld { self.load_q_rows(&a) } else { self.gather_q_rows(&a) };
                    let cols = if b_ld {
                        self.load_q_cols(&b, is_trans)
                    } else {
                        self.gather_q_cols(&b)
                    };
                    let layout = if is_trans { "row.row" } else { "row.col" };
                    for half in 0..2 {
                        let c_in = if first { &initial } else { &accumulators };
                        first = false;
                        emit!(
                            self,
                            "mma.sync.aligned.m8n8k4.{layout}.f32.f16.f16.f32 {{{accumulators}}}, {{{}, {}}}, {{{}, {}}}, {{{c_in}}};",
                            rows[2 * half],
                            rows[2 * half + 1],
                            cols[2 * half],
                            cols[2 * half + 1]
                        );
                    }
                }
            }
            PairKind::Fp16Half => {
                self.mma_pair_f16(&x_regs, &y_regs, &cx_regs, &cy_regs, &operands);
            }
            PairKind::Int8 {
                a: a_elem,
                b: b_elem,
                satfinite,
            } => {
                self.mma_pair_byte(
                    &x_regs,
                    &y_regs,
                    &cx_regs,
                    &cy_regs,
                    &operands,
                    a_elem,
                    b_elem,
                    Some(satfinite),
                );
            }
            PairKind::Fp8 { a: a_elem, b: b_elem } => {
                self.mma_pair_byte(&x_regs, &y_regs, &cx_regs, &cy_regs, &operands, a_elem, b_elem, None);
            }
            PairKind::Bf16Tc => {
                if self.options.bf16_fast_tc {
                    self.mma_pair_bf16_fast(&x_regs, &y_regs, &cx_regs, &cy_regs, &operands);
                } else {
                    self.mma_pair_bf16_group(followed);
                }
            }
        }
        for name in written {
            self.written(name);
        }
    }

    /// Paired `.f16`-accumulator `mma.m16n8k16` / `m16n8k8` (`PairKind::Fp16Half`) in Q layout:
    /// computes two products simultaneously on two Volta `mma.m8n8k4.{row.col,row.row}.f16.f16.f16.f16`
    /// per `m16n8k8`, keeping `{v0, v1, v2, v3}` open across back-to-back K-steps in the block.
    fn mma_pair_f16(
        &mut self,
        x_regs: &[&str],
        y_regs: &[&str],
        cx_regs: &[&str],
        cy_regs: &[&str],
        operands: &[([&str; 2], [&str; 2], bool, bool, bool)],
    ) {
        let key = [
            x_regs[0].to_string(),
            x_regs[1].to_string(),
            y_regs[0].to_string(),
            y_regs[1].to_string(),
        ];
        let mut zero_reg: Option<String> = None;
        let (acc, mut first_from_zero) = if let Some(open) = self.kept_q_halves.get(&key).cloned() {
            (open, false)
        } else {
            let acc: [String; 4] = self.fresh_n();
            let all_zero = cx_regs
                .iter()
                .chain(cy_regs)
                .all(|&c| c == "0f00000000");
            if all_zero {
                let z = self.fresh();
                emit!(self, "mov.b32 {z}, 0;");
                zero_reg = Some(z);
                (acc, true)
            } else {
                let has2 = self.lane(Lane::Has(2));
                for (base, c_half) in [(0usize, cx_regs), (2usize, cy_regs)] {
                    if c_half[0] == "0f00000000" && c_half[1] == "0f00000000" {
                        emit!(self, "mov.b32 {}, 0;", acc[base]);
                        emit!(self, "mov.b32 {}, 0;", acc[base + 1]);
                    } else {
                        let materialize = |body: &mut Self, op: &str, z_slot: &mut Option<String>| -> String {
                            if op == "0f00000000" {
                                z_slot
                                    .get_or_insert_with(|| {
                                        let z = body.fresh();
                                        emit!(body, "mov.b32 {z}, 0;");
                                        z
                                    })
                                    .clone()
                            } else {
                                op.to_string()
                            }
                        };
                        let c0 = materialize(self, c_half[0], &mut zero_reg);
                        let c1 = materialize(self, c_half[1], &mut zero_reg);
                        let give = self.fresh();
                        emit!(self, "selp.b32 {give}, {c0}, {c1}, {has2};");
                        let theirs = self.exchange(&give, 2);
                        emit!(self, "selp.b32 {}, {theirs}, {c0}, {has2};", acc[base]);
                        emit!(self, "selp.b32 {}, {c1}, {theirs}, {has2};", acc[base + 1]);
                    }
                }
                (acc, false)
            }
        };

        let acc_str = acc.join(", ");
        let zero_str = zero_reg
            .as_ref()
            .map(|z| format!("{z}, {z}, {z}, {z}"))
            .unwrap_or_default();
        for &(a, b, a_ld, b_ld, trans) in operands {
            let is_trans = b_ld && trans;
            let rows = if a_ld { self.load_q_rows(&a) } else { self.gather_q_rows(&a) };
            let cols = if b_ld {
                self.load_q_cols(&b, is_trans)
            } else {
                self.gather_q_cols(&b)
            };
            let layout = if is_trans { "row.row" } else { "row.col" };
            for half in 0..2 {
                let c_in = if first_from_zero {
                    first_from_zero = false;
                    &zero_str
                } else {
                    &acc_str
                };
                emit!(
                    self,
                    "mma.sync.aligned.m8n8k4.{layout}.f16.f16.f16.f16 {{{acc_str}}}, {{{}, {}}}, {{{}, {}}}, {{{c_in}}};",
                    rows[2 * half],
                    rows[2 * half + 1],
                    cols[2 * half],
                    cols[2 * half + 1]
                );
            }
        }
        self.kept_q_halves.insert(key, acc);
    }

    /// Flush an open paired `.f16` accumulator `{v0, v1, v2, v3}` back into Q-layout `{dx0, dx1, dy0, dy1}`.
    pub(super) fn q_half_end_one(&mut self, key: [String; 4]) {
        let Some(v) = self.kept_q_halves.remove(&key) else {
            return;
        };
        let has2 = self.lane(Lane::Has(2));
        for name in &key {
            self.written(name);
        }
        for base in [0usize, 2usize] {
            let give = self.fresh();
            emit!(self, "selp.b32 {give}, {}, {}, {has2};", v[base], v[base + 1]);
            let theirs = self.exchange(&give, 2);
            emit!(self, "selp.b32 {}, {theirs}, {}, {has2};", key[base], v[base]);
            emit!(self, "selp.b32 {}, {}, {theirs}, {has2};", key[base + 1], v[base + 1]);
        }
    }

    pub(super) fn q_half_end_all(&mut self) {
        let keys: Vec<[String; 4]> = self.kept_q_halves.keys().cloned().collect();
        for key in keys {
            self.q_half_end_one(key);
        }
    }

    /// Flush an open paired `INT8` FP32 chain `{fx0..fx3, fy0..fy3}` into Q-layout `S32` `{dx0..3, dy0..3}`.
    pub(super) fn int8_chain_end_one(&mut self, key: [String; 8]) {
        let Some(chain) = self.active_int8_chains.remove(&key) else {
            return;
        };
        let mut tmp: Option<String> = None;
        for i in 0..8 {
            let dst = &key[i];
            self.written(dst);
            if chain.base_zero[i] {
                emit!(self, "cvt.rni.s32.f32 {dst}, {};", chain.acc[i]);
            } else {
                let t = tmp.get_or_insert_with(|| self.fresh()).clone();
                emit!(self, "cvt.rni.s32.f32 {t}, {};", chain.acc[i]);
                emit!(self, "add.s32 {dst}, {dst}, {t};");
            }
        }
    }

    pub(super) fn int8_chain_end_all(&mut self) {
        let keys: Vec<[String; 8]> = self.active_int8_chains.keys().cloned().collect();
        for key in keys {
            self.int8_chain_end_one(key);
        }
    }

    /// Paired byte-matrix (`INT8` or `FP8`) MMA in Q layout: 4 `mma.m8n8k4.row.col` per 16 k-elements.
    ///
    /// For INT8 (`int8_sat = Some(satfinite)`), accumulates exact dot products from `0.0f` into a
    /// transient 8-register FP32 accumulator (max single `m16n8k32` magnitude <= 2,080,800 << 2^24,
    /// 100% exact in FP32) and flushes via `cvt.rni.s32.f32` + `add{.sat}.s32` in Q layout.
    /// For FP8 (`int8_sat = None`), accumulates directly in-place into `{x, y}`.
    #[allow(clippy::too_many_arguments)]
    fn mma_pair_byte(
        &mut self,
        x_regs: &[&str],
        y_regs: &[&str],
        cx_regs: &[&str],
        cy_regs: &[&str],
        operands: &[([&str; 2], [&str; 2], bool, bool, bool)],
        a_elem: ByteElement,
        b_elem: ByteElement,
        int8_sat: Option<bool>,
    ) {
        let in_place_or_zero = cx_regs
            .iter()
            .zip(x_regs)
            .chain(cy_regs.iter().zip(y_regs))
            .all(|(&c, &d)| c == d || c == "0f00000000");
        let can_chain_i8 = in_place_or_zero
            && matches!(int8_sat, Some(satfinite) if !satfinite || self.options.fast_int8_sat);
        let mut strict_sat_acc: Option<[String; 8]> = None;
        let (accumulators, initial, mut first) = if can_chain_i8 {
            let step_k = (operands.len() as u32) * 16;
            let unit_scale = if a_elem == ByteElement::S8 && b_elem == ByteElement::S8 {
                1u32
            } else {
                4u32
            };
            let step_units = step_k * unit_scale;
            let d_key: [String; 8] = std::array::from_fn(|i| {
                if i < 4 {
                    x_regs[i].to_string()
                } else {
                    y_regs[i - 4].to_string()
                }
            });
            if let Some(existing) = self.active_int8_chains.get(&d_key)
                && existing.units_used + step_units > 1024
            {
                self.int8_chain_end_one(d_key.clone());
            }
            let max_open = if self.distinct_int8_pairs > 8 { 1 } else { 8 };
            if !self.active_int8_chains.contains_key(&d_key) && self.active_int8_chains.len() >= max_open {
                if let Some(victim) = self.active_int8_chains.keys().next().cloned() {
                    self.int8_chain_end_one(victim);
                }
            }
            if let Some(chain) = self.active_int8_chains.get_mut(&d_key) {
                chain.units_used += step_units;
                let acc_str = chain.acc.join(", ");
                (acc_str.clone(), acc_str, false)
            } else {
                let acc: [String; 8] = self.fresh_n();
                let mut base_zero = [false; 8];
                for (i, &c_in) in cx_regs.iter().chain(cy_regs).enumerate() {
                    base_zero[i] = c_in == "0f00000000";
                }
                let acc_str = acc.join(", ");
                self.active_int8_chains.insert(
                    d_key,
                    super::body::ActiveInt8Chain {
                        acc,
                        base_zero,
                        units_used: step_units,
                    },
                );
                (acc_str, ["0f00000000"; 8].join(", "), true)
            }
        } else if int8_sat.is_some() {
            let acc: [String; 8] = self.fresh_n();
            let acc_str = acc.join(", ");
            strict_sat_acc = Some(acc);
            (acc_str, ["0f00000000"; 8].join(", "), true)
        } else {
            (
                x_regs.iter().chain(y_regs).copied().collect::<Vec<&str>>().join(", "),
                cx_regs.iter().chain(cy_regs).copied().collect::<Vec<&str>>().join(", "),
                true,
            )
        };

        let max_a_slots = if self.distinct_int8_pairs > 24 { 1 } else { 4 };
        let max_b_slots = if self.distinct_int8_pairs > 12 { 1 } else { 2 };
        let cur_idx = self.current_index;
        for (f, &(a, b, a_ld, b_ld, _)) in operands.iter().enumerate() {
            let later_a = self.plan.pairs.has_later_q_rows.contains(&(cur_idx, f));
            let later_b = self.plan.pairs.has_later_q_cols.contains(&(cur_idx, f));
            let key_a = (Form::QRowsByte(a_elem), vec![a[0].to_string(), a[1].to_string()]);
            let key_b = (Form::QColsByte(b_elem), vec![b[0].to_string(), b[1].to_string()]);

            let a_cached = if let Some(found) = self.recall(Form::QRowsByte(a_elem), &a) {
                if !later_a {
                    self.forget_key(&key_a);
                }
                Some(found)
            } else if later_a && max_a_slots > 0 {
                if self.q_rows_byte_slots.len() >= max_a_slots {
                    let victim = self.q_rows_byte_slots[0].clone();
                    self.forget_key(&victim);
                }
                let words = if a_ld { self.load_q_rows(&a) } else { self.gather_q_rows(&a) };
                if !a_ld {
                    self.forget_key(&(Form::RegQRows, vec![a[0].to_string(), a[1].to_string()]));
                }
                let conv = self.byte_words_to_f16x2(a_elem, &words);
                self.remember(Form::QRowsByte(a_elem), &a, &conv);
                self.q_rows_byte_slots.push(key_a);
                Some(conv)
            } else {
                None
            };

            let b_cached = if let Some(found) = self.recall(Form::QColsByte(b_elem), &b) {
                if !later_b {
                    self.forget_key(&key_b);
                }
                Some(found)
            } else if later_b && self.q_cols_byte_slots.len() < max_b_slots {
                let words = if b_ld {
                    self.load_q_cols(&b, false)
                } else {
                    self.gather_q_cols(&b)
                };
                if !b_ld {
                    self.forget_key(&(Form::RegQCols, vec![b[0].to_string(), b[1].to_string()]));
                }
                let conv = self.byte_words_to_f16x2(b_elem, &words);
                self.remember(Form::QColsByte(b_elem), &b, &conv);
                self.q_cols_byte_slots.push(key_b);
                Some(conv)
            } else {
                None
            };

            let a_raw = if a_cached.is_none() {
                let w = if a_ld { self.load_q_rows(&a) } else { self.gather_q_rows(&a) };
                if !later_a && !a_ld {
                    self.forget_key(&(Form::RegQRows, vec![a[0].to_string(), a[1].to_string()]));
                }
                Some(w)
            } else {
                None
            };
            let b_raw = if b_cached.is_none() {
                let w = if b_ld {
                    self.load_q_cols(&b, false)
                } else {
                    self.gather_q_cols(&b)
                };
                if !later_b && !b_ld {
                    self.forget_key(&(Form::RegQCols, vec![b[0].to_string(), b[1].to_string()]));
                }
                Some(w)
            } else {
                None
            };

            let (a_c64, a_const) = if a_raw.is_some() {
                self.byte_elem_consts(a_elem)
            } else {
                (None, None)
            };
            let (b_c64, b_const) = if b_raw.is_some() {
                if a_raw.is_some() && b_elem == a_elem {
                    (a_c64.clone(), a_const.clone())
                } else {
                    self.byte_elem_consts(b_elem)
                }
            } else {
                (None, None)
            };

            for step in 0..4 {
                let [af0, af1] = match (&a_cached, &a_raw) {
                    (Some(conv), _) => [conv[2 * step].clone(), conv[2 * step + 1].clone()],
                    (None, Some(raw)) => {
                        self.byte_word_to_f16x2(a_elem, &raw[step], a_c64.as_deref(), a_const.as_deref())
                    }
                    _ => unreachable!(),
                };
                let [bf0, bf1] = match (&b_cached, &b_raw) {
                    (Some(conv), _) => [conv[2 * step].clone(), conv[2 * step + 1].clone()],
                    (None, Some(raw)) => {
                        self.byte_word_to_f16x2(b_elem, &raw[step], b_c64.as_deref(), b_const.as_deref())
                    }
                    _ => unreachable!(),
                };
                let c_in = if first { &initial } else { &accumulators };
                first = false;
                emit!(
                    self,
                    "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {{{accumulators}}}, {{{af0}, {af1}}}, {{{bf0}, {bf1}}}, {{{c_in}}};",
                );
            }
        }

        if let Some(acc) = strict_sat_acc {
            let add_op = if int8_sat == Some(true) && !self.options.fast_int8_sat {
                "add.sat.s32"
            } else {
                "add.s32"
            };
            let tmp = self.fresh();
            for (i, (&dst, &c_in)) in x_regs
                .iter()
                .chain(y_regs)
                .zip(cx_regs.iter().chain(cy_regs))
                .enumerate()
            {
                if c_in == "0f00000000" {
                    emit!(self, "cvt.rni.s32.f32 {dst}, {};", acc[i]);
                } else {
                    emit!(self, "cvt.rni.s32.f32 {tmp}, {};", acc[i]);
                    emit!(self, "{add_op} {dst}, {c_in}, {tmp};");
                }
            }
        }
    }

    /// Paired BF16 fast Tensor Core path (`Options::bf16_fast_tc`) in Q layout: converts unique
    /// BF16 `QRows` and `QCols` (`QTransCols`) words to clamped/flushed `f16x2` with bounded
    /// caching and zero `vote.sync` / slow-path blocks.
    fn mma_pair_bf16_fast(
        &mut self,
        x_regs: &[&str],
        y_regs: &[&str],
        cx_regs: &[&str],
        cy_regs: &[&str],
        operands: &[([&str; 2], [&str; 2], bool, bool, bool)],
    ) {
        let accumulators = x_regs.iter().chain(y_regs).copied().collect::<Vec<&str>>().join(", ");
        let initial = cx_regs.iter().chain(cy_regs).copied().collect::<Vec<&str>>().join(", ");
        let cur_idx = self.current_index;
        let mut first = true;
        for (f, &(a, b, a_ld, b_ld, trans)) in operands.iter().enumerate() {
            let is_trans = b_ld && trans;
            let later_a = self.plan.pairs.has_later_q_rows.contains(&(cur_idx, f));
            let later_b = self.plan.pairs.has_later_q_cols.contains(&(cur_idx, f));
            let key_a = (Form::QBf16Fast, vec![a[0].to_string(), a[1].to_string()]);
            let key_b = (Form::QBf16Fast, vec![b[0].to_string(), b[1].to_string()]);
            let a_f16 = if let Some(found) = self.recall(Form::QBf16Fast, &a) {
                if !later_a {
                    self.forget_key(&key_a);
                    self.q_bf16_fast_count = self.q_bf16_fast_count.saturating_sub(1);
                }
                found
            } else {
                let words = if a_ld { self.load_q_rows(&a) } else { self.gather_q_rows(&a) };
                if !later_a && a_ld && self.plan.is_deferred(Form::QRows, &a) {
                    self.forget_key(&(Form::QRows, vec![a[0].to_string(), a[1].to_string()]));
                }
                let conv: [String; 4] = self.fresh_n();
                for i in 0..4 {
                    self.emit_bf16_to_f16x2_clamped(&conv[i], &words[i]);
                }
                if later_a && self.q_bf16_fast_count < 12 {
                    self.q_bf16_fast_count += 1;
                    self.remember(Form::QBf16Fast, &a, &conv);
                }
                conv.to_vec()
            };
            let b_f16 = if let Some(found) = self.recall(Form::QBf16Fast, &b) {
                if !later_b {
                    self.forget_key(&key_b);
                    self.q_bf16_fast_count = self.q_bf16_fast_count.saturating_sub(1);
                }
                found
            } else {
                let words = if b_ld {
                    self.load_q_cols(&b, is_trans)
                } else {
                    self.gather_q_cols(&b)
                };
                let b_form = if is_trans { Form::QTransCols } else { Form::QCols };
                if !later_b && b_ld && self.plan.is_deferred(b_form, &b) {
                    self.forget_key(&(b_form, vec![b[0].to_string(), b[1].to_string()]));
                }
                let conv: [String; 4] = self.fresh_n();
                for i in 0..4 {
                    self.emit_bf16_to_f16x2_clamped(&conv[i], &words[i]);
                }
                if later_b && self.q_bf16_fast_count < 12 {
                    self.q_bf16_fast_count += 1;
                    self.remember(Form::QBf16Fast, &b, &conv);
                }
                conv.to_vec()
            };
            let layout = if is_trans { "row.row" } else { "row.col" };
            for half in 0..2 {
                let c_in = if first { &initial } else { &accumulators };
                first = false;
                emit!(
                    self,
                    "mma.sync.aligned.m8n8k4.{layout}.f32.f16.f16.f32 {{{accumulators}}}, {{{}, {}}}, {{{}, {}}}, {{{c_in}}};",
                    a_f16[2 * half],
                    a_f16[2 * half + 1],
                    b_f16[2 * half],
                    b_f16[2 * half + 1]
                );
            }
        }
    }

    /// Coalesced tile-guarded BF16 `PairKind::Bf16Tc` group in Q layout:
    /// - ONE deduplicated `emit_bf16_tc_guard` + ONE `vote.sync.any.pred` across up to 16 pairs
    /// - Cached `f16x2` fast-path conversions (with dead-operand eviction) + `row.col`/`row.row`
    /// - Zero `bra.uni` at end of fast path; exact scalar FMA fallback placed out-of-line in `cold_out`
    fn mma_pair_bf16_group(&mut self, followed: bool) {
        struct GroupItem<'b> {
            x: Vec<&'b str>,
            y: Vec<&'b str>,
            cx: Vec<&'b str>,
            cy: Vec<&'b str>,
            ops: Vec<([&'b str; 2], [&'b str; 2], bool, bool, bool)>,
        }
        let group_indices = self
            .plan
            .pairs
            .bf16_groups
            .get(&self.current_index)
            .cloned()
            .unwrap_or_else(|| vec![self.current_index]);
        let mut items: Vec<GroupItem<'a>> = Vec::with_capacity(group_indices.len());
        let mut a_rem: std::collections::HashMap<[&'a str; 2], usize> = std::collections::HashMap::new();
        let mut b_rem: std::collections::HashMap<([&'a str; 2], bool), usize> = std::collections::HashMap::new();
        for &idx in &group_indices {
            let Some(p) = self.plan.pairs.second.get(&idx) else {
                continue;
            };
            let ops: Vec<([&'a str; 2], [&'a str; 2], bool, bool, bool)> = p
                .a
                .chunks(2)
                .zip(p.bx.iter().zip(&p.by))
                .zip(p.a_from_ld.iter().zip(&p.b_from_ld))
                .zip(&p.transposed)
                .map(|(((a, (&bx, &by)), (&a_ld, &b_ld)), &trans)| {
                    let ak = [a[0], a[1]];
                    let bk = [bx, by];
                    let is_trans = b_ld && trans;
                    *a_rem.entry(ak).or_insert(0) += 1;
                    *b_rem.entry((bk, is_trans)).or_insert(0) += 1;
                    (ak, bk, a_ld, b_ld, is_trans)
                })
                .collect();
            items.push(GroupItem {
                x: p.x.clone(),
                y: p.y.clone(),
                cx: p.cx.clone(),
                cy: p.cy.clone(),
                ops,
            });
        }

        let saved_remembered = self.remembered.clone();
        let saved_dependents = self.dependents.clone();

        let mut a_words_map: std::collections::HashMap<[&'a str; 2], (Vec<String>, bool)> =
            std::collections::HashMap::with_capacity(a_rem.len());
        let mut b_words_map: std::collections::HashMap<([&'a str; 2], bool), (Vec<String>, bool)> =
            std::collections::HashMap::with_capacity(b_rem.len());
        let mut guard_words: Vec<String> = Vec::with_capacity((a_rem.len() + b_rem.len()) * 4);
        for item in &items {
            for &(a, b, a_ld, b_ld, is_trans) in &item.ops {
                if !a_words_map.contains_key(&a) {
                    let form = if a_ld { Form::QRows } else { Form::RegQRows };
                    let pre_cached =
                        (a_ld && !self.plan.is_deferred(Form::QRows, &a)) || self.recall(form, &a).is_some();
                    let words = if a_ld { self.load_q_rows(&a) } else { self.gather_q_rows(&a) };
                    for w in &words {
                        if !guard_words.contains(w) {
                            guard_words.push(w.clone());
                        }
                    }
                    a_words_map.insert(a, (words, pre_cached));
                }
                if !b_words_map.contains_key(&(b, is_trans)) {
                    let form = if !b_ld {
                        Form::RegQCols
                    } else if is_trans {
                        Form::QTransCols
                    } else {
                        Form::QCols
                    };
                    let pre_cached =
                        (b_ld && !self.plan.is_deferred(form, &b)) || self.recall(form, &b).is_some();
                    let words = if b_ld {
                        self.load_q_cols(&b, is_trans)
                    } else {
                        self.gather_q_cols(&b)
                    };
                    for w in &words {
                        if !guard_words.contains(w) {
                            guard_words.push(w.clone());
                        }
                    }
                    b_words_map.insert((b, is_trans), (words, pre_cached));
                }
            }
        }
        // Reset `remembered` so registers converted in-place on the hot fast path never leak out.
        self.remembered = saved_remembered.clone();
        self.dependents = saved_dependents.clone();

        let id = self.bf16_guards;
        self.bf16_guards += 1;
        let guard_refs: Vec<&str> = guard_words.iter().map(String::as_str).collect();
        self.emit_bf16_tc_guard(&guard_refs, id);

        // Hot fast path: convert each unique 4-word block to `f16x2` IN PLACE on first use (0 extra
        // registers when freshly loaded/gathered) so every unique word is converted once and dies
        // immediately after its last MMA consumer in this group (0 live words into `$vf_bfslow`).
        let tmp = self.fresh();
        let mut a_f16_map: std::collections::HashMap<[&'a str; 2], [String; 4]> =
            std::collections::HashMap::with_capacity(a_rem.len());
        let mut b_f16_map: std::collections::HashMap<([&'a str; 2], bool), [String; 4]> =
            std::collections::HashMap::with_capacity(b_rem.len());
        for item in &items {
            let accumulators = item.x.iter().chain(&item.y).copied().collect::<Vec<&str>>().join(", ");
            let initial = item
                .cx
                .iter()
                .chain(&item.cy)
                .copied()
                .collect::<Vec<&str>>()
                .join(", ");
            let mut first = true;
            for &(a, b, _, _, is_trans) in &item.ops {
                let rem_a = a_rem.get_mut(&a).unwrap();
                *rem_a -= 1;
                let keep_a = *rem_a > 0;
                let a_f16 = if let Some(c) = a_f16_map.get(&a).cloned() {
                    if !keep_a {
                        a_f16_map.remove(&a);
                    }
                    c
                } else {
                    let (aw, pre_cached) = &a_words_map[&a];
                    let conv: [String; 4] = if *pre_cached {
                        let out: [String; 4] = self.fresh_n();
                        for i in 0..4 {
                            self.emit_bf16_to_f16x2(&out[i], &tmp, &aw[i]);
                        }
                        out
                    } else {
                        for i in 0..4 {
                            self.emit_bf16_to_f16x2(&aw[i], &tmp, &aw[i]);
                        }
                        [aw[0].clone(), aw[1].clone(), aw[2].clone(), aw[3].clone()]
                    };
                    if keep_a {
                        a_f16_map.insert(a, conv.clone());
                    }
                    conv
                };

                let rem_b = b_rem.get_mut(&(b, is_trans)).unwrap();
                *rem_b -= 1;
                let keep_b = *rem_b > 0;
                let b_f16 = if let Some(c) = b_f16_map.get(&(b, is_trans)).cloned() {
                    if !keep_b {
                        b_f16_map.remove(&(b, is_trans));
                    }
                    c
                } else {
                    let (bw, pre_cached) = &b_words_map[&(b, is_trans)];
                    let conv: [String; 4] = if *pre_cached {
                        let out: [String; 4] = self.fresh_n();
                        for i in 0..4 {
                            self.emit_bf16_to_f16x2(&out[i], &tmp, &bw[i]);
                        }
                        out
                    } else {
                        for i in 0..4 {
                            self.emit_bf16_to_f16x2(&bw[i], &tmp, &bw[i]);
                        }
                        [bw[0].clone(), bw[1].clone(), bw[2].clone(), bw[3].clone()]
                    };
                    if keep_b {
                        b_f16_map.insert((b, is_trans), conv.clone());
                    }
                    conv
                };

                let layout = if is_trans { "row.row" } else { "row.col" };
                for half in 0..2 {
                    let c_in = if first { &initial } else { &accumulators };
                    first = false;
                    emit!(
                        self,
                        "mma.sync.aligned.m8n8k4.{layout}.f32.f16.f16.f32 {{{accumulators}}}, {{{}, {}}}, {{{}, {}}}, {{{c_in}}};",
                        a_f16[2 * half],
                        a_f16[2 * half + 1],
                        b_f16[2 * half],
                        b_f16[2 * half + 1],
                    );
                }
            }
        }

        // Out-of-line slow path emitted in `cold_out` right before function closing `}`:
        // reloads operands per item on demand and reuses a fixed scratch pool so ZERO fast-path
        // word registers are live across `@%vf_n bra.uni $vf_bfslow{id}`.
        let has_non_trans = items.iter().any(|it| it.ops.iter().any(|op| !op.4));
        let has_trans = items.iter().any(|it| it.ops.iter().any(|op| op.4));
        self.with_cold(|body| {
            let _ = write!(body.out, "\n$vf_bfslow{id}:");
            let has2 = body.lane(Lane::Has(2));
            let col_lanes = if has_non_trans {
                Some([
                    Lane::QSlowCol(0),
                    Lane::QSlowCol(1),
                    Lane::QSlowCol(16),
                    Lane::QSlowCol(17),
                ])
            } else {
                None
            };
            let b4 = if has_trans { Some(body.lane(Lane::Bit(4))) } else { None };
            let [
                a_partner,
                a_lo_w,
                a_hi_w,
                a_lo_hi,
                a_lo_lo,
                a_hi_hi,
                a_hi_lo,
                idx_lo,
                idx_hi,
                sh0,
                sh1,
                sh2,
                sh3,
                bx_pair,
                by_pair,
                b0_hi,
                b0_lo,
                b1_hi,
                b1_lo,
                b2_hi,
                b2_lo,
                b3_hi,
                b3_lo,
            ]: [String; 23] = body.fresh_n();
            const MAP: [(usize, usize); 8] = [
                (0, 0),
                (0, 1),
                (1, 0),
                (1, 1),
                (0, 2),
                (0, 3),
                (1, 2),
                (1, 3),
            ];
            for item in &items {
                body.remembered = saved_remembered.clone();
                body.dependents = saved_dependents.clone();
                let mut item_ops_words: Vec<(Vec<String>, Vec<String>, bool)> =
                    Vec::with_capacity(item.ops.len());
                for &(a, b, a_ld, b_ld, is_trans) in &item.ops {
                    let aw = if a_ld { body.load_q_rows(&a) } else { body.gather_q_rows(&a) };
                    let bw = if b_ld {
                        body.load_q_cols(&b, is_trans)
                    } else {
                        body.gather_q_cols(&b)
                    };
                    item_ops_words.push((aw, bw, is_trans));
                }
                let all_dst: Vec<&str> = item.x.iter().chain(&item.y).copied().collect();
                let all_init: Vec<&str> = item.cx.iter().chain(&item.cy).copied().collect();
                let mut slow_first = true;
                for (a_words, b_words, is_trans) in &item_ops_words {
                    for w in 0..4 {
                        emit!(body, "shfl.sync.bfly.b32 {a_partner}, {}, 2, 31, -1;", a_words[w]);
                        body.shuffles += 1;
                        emit!(body, "selp.b32 {a_lo_w}, {a_partner}, {}, {has2};", a_words[w]);
                        emit!(body, "selp.b32 {a_hi_w}, {}, {a_partner}, {has2};", a_words[w]);
                        emit!(body, "and.b32 {a_lo_hi}, {a_lo_w}, 0xffff0000;");
                        emit!(body, "shl.b32 {a_lo_lo}, {a_lo_w}, 16;");
                        emit!(body, "and.b32 {a_hi_hi}, {a_hi_w}, 0xffff0000;");
                        emit!(body, "shl.b32 {a_hi_lo}, {a_hi_w}, 16;");
                        let a_parts = [[&a_lo_lo, &a_hi_lo], [&a_lo_hi, &a_hi_hi]];
                        if !*is_trans {
                            let cl = col_lanes.as_ref().unwrap();
                            for (dst_sh, &ln) in [&sh0, &sh1, &sh2, &sh3].into_iter().zip(cl.iter()) {
                                let l_reg = body.lane(ln);
                                emit!(body, "shfl.sync.idx.b32 {dst_sh}, {}, {l_reg}, 31, -1;", b_words[w]);
                                body.shuffles += 1;
                            }
                            for (src_sh, (hi_r, lo_r)) in [&sh0, &sh1, &sh2, &sh3].into_iter().zip([
                                (&b0_hi, &b0_lo),
                                (&b1_hi, &b1_lo),
                                (&b2_hi, &b2_lo),
                                (&b3_hi, &b3_lo),
                            ]) {
                                emit!(body, "and.b32 {hi_r}, {src_sh}, 0xffff0000;");
                                emit!(body, "shl.b32 {lo_r}, {src_sh}, 16;");
                            }
                            let b_parts = [[&b0_lo, &b1_lo, &b2_lo, &b3_lo], [&b0_hi, &b1_hi, &b2_hi, &b3_hi]];
                            for part in 0..2 {
                                for (slot, &(a_idx, b_idx)) in MAP.iter().enumerate() {
                                    let c_in = if slow_first { all_init[slot] } else { all_dst[slot] };
                                    emit!(
                                        body,
                                        "fma.rn.f32 {}, {}, {}, {c_in};",
                                        all_dst[slot],
                                        a_parts[part][a_idx],
                                        b_parts[part][b_idx],
                                    );
                                }
                                slow_first = false;
                            }
                        } else {
                            let b4_reg = b4.as_ref().unwrap();
                            let half = w / 2;
                            for part in 0..2 {
                                let kk = (2 * (w % 2) + part) as u32;
                                if kk == 0 {
                                    emit!(body, "mov.b32 {idx_lo}, {b4_reg};");
                                } else {
                                    emit!(body, "or.b32 {idx_lo}, {b4_reg}, {kk};");
                                }
                                emit!(body, "or.b32 {idx_hi}, {b4_reg}, {};", 16 + kk);
                                emit!(body, "shfl.sync.idx.b32 {sh0}, {}, {idx_lo}, 31, -1;", b_words[2 * half]);
                                emit!(
                                    body,
                                    "shfl.sync.idx.b32 {sh1}, {}, {idx_lo}, 31, -1;",
                                    b_words[2 * half + 1]
                                );
                                emit!(body, "shfl.sync.idx.b32 {sh2}, {}, {idx_hi}, 31, -1;", b_words[2 * half]);
                                emit!(
                                    body,
                                    "shfl.sync.idx.b32 {sh3}, {}, {idx_hi}, 31, -1;",
                                    b_words[2 * half + 1]
                                );
                                body.shuffles += 4;
                                emit!(body, "selp.b32 {bx_pair}, {sh1}, {sh0}, {has2};");
                                emit!(body, "selp.b32 {by_pair}, {sh3}, {sh2}, {has2};");
                                emit!(body, "and.b32 {b0_hi}, {bx_pair}, 0xffff0000;");
                                emit!(body, "shl.b32 {b0_lo}, {bx_pair}, 16;");
                                emit!(body, "and.b32 {b1_hi}, {by_pair}, 0xffff0000;");
                                emit!(body, "shl.b32 {b1_lo}, {by_pair}, 16;");
                                let b_step = [&b0_lo, &b0_hi, &b1_lo, &b1_hi];
                                for (slot, &(a_idx, b_idx)) in MAP.iter().enumerate() {
                                    let c_in = if slow_first { all_init[slot] } else { all_dst[slot] };
                                    emit!(
                                        body,
                                        "fma.rn.f32 {}, {}, {}, {c_in};",
                                        all_dst[slot],
                                        a_parts[part][a_idx],
                                        b_step[b_idx],
                                    );
                                }
                                slow_first = false;
                            }
                        }
                    }
                    body.split();
                }
            }
            body.remembered = saved_remembered.clone();
            body.dependents = saved_dependents.clone();
            emit!(body, "bra.uni $vf_bfdone{id};");
        });

        self.remembered = saved_remembered;
        self.dependents = saved_dependents;
        let _ = write!(self.out, "\n$vf_bfdone{id}:");
        self.shuffles = 0;
        for item in &items {
            for &name in item.x.iter().chain(&item.y) {
                self.written(name);
            }
        }
        self.nothing(followed);
    }

    /// `mma.m16n8k8` with f32 accumulators, or `mma.m16n8k16` as two of them in a row (`a` and `b`
    /// hold the operands of one after the other).
    pub(super) fn mma_f32(&mut self, d: &[&str], a: &[&str], b: &[&str], c: &[&str]) {
        let mut result: Vec<String> = self.recall(Form::Wide, c).unwrap_or_else(|| {
            // Registers 0..3 are read by even threads and 4..7 by odd ones.
            c.iter().chain(c).map(|name| name.to_string()).collect()
        });
        for (a, b) in a.chunks(2).zip(b) {
            result = self.volta_pair::<8>("f32.f16.f16.f32", a, b, &result).to_vec();
        }
        let odd = self.lane(Lane::Has(1));
        for name in d {
            self.written(name);
        }
        for (at, name) in d.iter().enumerate() {
            if *name != "_" {
                emit!(self, "selp.b32 {name}, {}, {}, {odd};", result[4 + at], result[at]);
            }
        }
        if !d.contains(&"_") {
            self.remember(Form::Wide, d, &result);
        }
    }

    /// `mma.m16n8k8` with f16 accumulators.
    ///
    /// In Volta layout the thread `t` of a group holds, in registers `2 * (t & 1)` and
    /// `2 * (t & 1) + 1`, what the Turing layout puts in register `t >> 1` of the threads `t & 1` and
    /// `(t & 1) + 2` of the group: one register of its own and one of the thread two lanes away.
    pub(super) fn mma_f16(&mut self, d: &[&str], a: &[&str], b: &[&str], c: &[&str]) {
        let mut result = if let Some(found) = self.recall(Form::Half, c) {
            found
        } else if c.iter().all(|name| self.zeros.contains(*name)) {
            // Zero in every lane is zero in Volta layout too: skip the layout exchange.
            vec![c[0].to_string(), c[1].to_string(), c[0].to_string(), c[1].to_string()]
        } else {
            let high = self.lane(Lane::Has(2));
            let [mine, low, upper]: [String; 3] = self.fresh_n();
            emit!(self, "selp.b32 {mine}, {}, {}, {high};", c[0], c[1]);
            let theirs = self.exchange(&mine, 2);
            emit!(self, "selp.b32 {low}, {theirs}, {}, {high};", c[0]);
            emit!(self, "selp.b32 {upper}, {}, {theirs}, {high};", c[1]);
            vec![low.clone(), upper.clone(), low, upper]
        };
        for (a, b) in a.chunks(2).zip(b) {
            result = self.volta_pair::<4>("f16.f16.f16.f16", a, b, &result).to_vec();
        }
        // The registers of the program are not written here: `half_end_one` gives them the
        // result where something may read them. What was derived from them is no longer theirs.
        for name in d {
            self.written(name);
        }
        self.remember(Form::Half, d, &result);
        self.kept_halves.insert([d[0].to_string(), d[1].to_string()], result);
    }

    /// Give an f16 accumulator kept in Volta layout back to the two registers of the program.
    pub(super) fn half_end_one(&mut self, key: [String; 2]) {
        let Some(result) = self.kept_halves.remove(&key) else {
            return;
        };
        let (high, odd) = (self.lane(Lane::Has(2)), self.lane(Lane::Has(1)));
        let [low, upper, mine]: [String; 3] = self.fresh_n();
        emit!(self, "selp.b32 {low}, {}, {}, {odd};", result[2], result[0]);
        emit!(self, "selp.b32 {upper}, {}, {}, {odd};", result[3], result[1]);
        emit!(self, "selp.b32 {mine}, {low}, {upper}, {high};");
        let theirs = self.exchange(&mine, 2);
        for name in &key {
            self.written(name);
        }
        emit!(self, "selp.b32 {}, {theirs}, {low}, {high};", key[0]);
        emit!(self, "selp.b32 {}, {upper}, {theirs}, {high};", key[1]);
        // (The registers of the program hold it again, and the Volta ones still do.)
        self.remember(Form::Half, &[key[0].as_str(), key[1].as_str()], &result);
    }

    /// One product in a chain: the single-instruction arrangement. One `mma.m8n8k4.row.col` per
    /// Turing `mma.m16n8k8`, the accumulator kept split across octets. At chain start the split
    /// accumulator is initialised (from zero or from the existing Turing values); at chain end it
    /// is combined and extracted to Turing layout.
    pub(super) fn mma_f32_chain(&mut self, d: &[&str], a: &[&str], b: &str, c: &[&str]) {
        let d_key: [String; 4] = std::array::from_fn(|i| d[i].to_string());
        let is_start = !self.active_chains.contains_key(&d_key);

        if is_start {
            // (A chain that is still open goes on from its split registers; one that was ended
            // left the accumulator in the registers of the program, and begins again from them.)
            let split: [String; 8] = self.fresh_n();
            if c.iter().all(|name| super::plan::is_zero_literal(name) || self.zeros.contains(*name)) {
                // From zero in every lane: zero in every layout.
                for register in &split {
                    emit!(self, "mov.b32 {register}, 0;");
                }
            } else {
                // Convert Turing C values to the split Volta layout. k_half=0 octets (q=0,1) get
                // the Turing values at the right positions; k_half=1 octets (q=2,3) get zero.
                //
                // For split register i_v at thread (k, h, q):
                //   j_src = 2*(q&1) + (i_v&1): which Turing register to read.
                //   M_src = variable_part + offset[i_v]:
                //     variable_part = 4*(k&1) + 16*h + (k>>1 & 1) (same for all i_v)
                //     offset = [0, 0, 8, 8, 2, 2, 10, 10] for i_v = 0..7.
                //
                // The source register depends on row_half: c[0] or c[2] for even i_v, c[1] or c[3]
                // for odd. The shuffle reads from another lane whose row_half may differ, so the
                // selp must be AFTER the shuffle, not before it. Each shuffle pair fetches c[0] and
                // c[2] (or c[1] and c[3]) from the source lane, then selp picks the right one.
                let is_kh1 = self.lane(Lane::Has(8));
                let is_rh1 = self.lane(Lane::Has(4));
                let lane_reg = self.lane(Lane::Id);

                // variable_part = 4*(lane & 1) + (lane & 16) + ((lane & 2) >> 1)
                let vp = self.fresh();
                let vt = self.fresh();
                emit!(self, "and.b32 {vp}, {lane_reg}, 1;");
                emit!(self, "shl.b32 {vp}, {vp}, 2;"); // 4*(lane & 1)
                emit!(self, "and.b32 {vt}, {lane_reg}, 16;");
                emit!(self, "or.b32 {vp}, {vp}, {vt};"); // + (lane & 16)
                emit!(self, "and.b32 {vt}, {lane_reg}, 2;");
                emit!(self, "shr.u32 {vt}, {vt}, 1;"); // ((lane & 2) >> 1)
                emit!(self, "or.b32 {vp}, {vp}, {vt};");

                // For each pair of registers (even, odd) sharing the same M_src:
                // offsets: (i_v=0,1 → 0), (i_v=2,3 → 8), (i_v=4,5 → 2), (i_v=6,7 → 10)
                let offsets = [0u32, 8, 2, 10];
                for (pair, &offset) in offsets.iter().enumerate() {
                    let even_iv = pair * 2;
                    let odd_iv = pair * 2 + 1;
                    let m_src = if offset == 0 {
                        vp.clone()
                    } else {
                        let r = self.fresh();
                        emit!(self, "add.u32 {r}, {vp}, {offset};");
                        r
                    };
                    // Shuffle BOTH Turing registers from the source lane, then selp by row_half.
                    // Even i_v: need c[0] or c[2]. Shuffle both, selp.
                    let from_rh0 = self.fresh();
                    let from_rh1 = self.fresh();
                    emit!(self, "shfl.sync.idx.b32 {from_rh0}, {}, {m_src}, 31, -1;", c[0]);
                    self.shuffles += 1;
                    emit!(self, "shfl.sync.idx.b32 {from_rh1}, {}, {m_src}, 31, -1;", c[2]);
                    self.shuffles += 1;
                    emit!(self, "selp.b32 {}, {from_rh1}, {from_rh0}, {is_rh1};", split[even_iv]);
                    // Odd i_v: need c[1] or c[3].
                    emit!(self, "shfl.sync.idx.b32 {from_rh0}, {}, {m_src}, 31, -1;", c[1]);
                    self.shuffles += 1;
                    emit!(self, "shfl.sync.idx.b32 {from_rh1}, {}, {m_src}, 31, -1;", c[3]);
                    self.shuffles += 1;
                    emit!(self, "selp.b32 {}, {from_rh1}, {from_rh0}, {is_rh1};", split[odd_iv]);
                    // Zero the k_half=1 octets.
                    emit!(self, "selp.b32 {}, 0, {}, {is_kh1};", split[even_iv], split[even_iv]);
                    emit!(self, "selp.b32 {}, 0, {}, {is_kh1};", split[odd_iv], split[odd_iv]);
                }
            }
            self.active_chains.insert(d_key.clone(), split);
        }

        let split = self.active_chains.get(&d_key).unwrap().clone();

        // A and B: in the layout of the single instruction when the plan had their `ldmatrix`
        // load them so (the registers are those the `ldmatrix` fills, wherever it is in the text:
        // it is the only statement that writes the registers of the program, so what it loaded
        // last is what a product reads); gathered from the registers of the program otherwise.
        let a0_c = self.plan.origin_reg(a[0]).to_string();
        let a1_c = self.plan.origin_reg(a[1]).to_string();
        let (aw0, aw1) = if self.plan.chain_a.contains(&(a0_c.as_str(), a1_c.as_str())) {
            let loaded = self.operand(Form::ChainA, &[&a0_c, &a1_c], false);
            (loaded[0].clone(), loaded[1].clone())
        } else {
            // Both registers from the lane that has the row, then the one of its half of the rows.
            let is_rh1 = self.lane(Lane::Has(4));
            let a0w0 = self.shuffle(a[0], Lane::ChainW0);
            let a1w0 = self.shuffle(a[1], Lane::ChainW0);
            let w0 = self.fresh();
            emit!(self, "selp.b32 {w0}, {a1w0}, {a0w0}, {is_rh1};");
            let a0w1 = self.shuffle(a[0], Lane::ChainW1);
            let a1w1 = self.shuffle(a[1], Lane::ChainW1);
            let w1 = self.fresh();
            emit!(self, "selp.b32 {w1}, {a1w1}, {a0w1}, {is_rh1};");
            (w0, w1)
        };
        let b_c = self.plan.origin_reg(b).to_string();
        let (bw0, bw1) = if self.plan.chain_b.contains(b_c.as_str()) {
            let loaded = self.operand(Form::ChainB, &[&b_c], false);
            (loaded[0].clone(), loaded[1].clone())
        } else {
            (self.shuffle(b, Lane::ChainW0), self.shuffle(b, Lane::ChainW1))
        };

        // One m8n8k4.row.col product on the split accumulator.
        let new_split: [String; 8] = self.fresh_n();
        emit!(
            self,
            "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 \
             {{{}}}, {{{aw0}, {aw1}}}, {{{bw0}, {bw1}}}, {{{}}};",
            new_split.join(", "),
            split.join(", "),
        );
        self.active_chains.insert(d_key, new_split.clone());

        // The registers of the program are not written: they keep what they held before the chain
        // until `chain_end_one` gives them the accumulator. What was derived from them is no
        // longer the accumulator's.
        for name in d {
            self.written(name);
        }
    }

    /// End one open chain: give the accumulator back to the four registers of the program.
    ///
    /// Register `j` of the lane with bits `b4 b3 b2 b1 b0` is the sum of the two partial sums that
    /// the lanes `S` and `S ^ 8` hold in their split register `(j & 1) + 2 * b3 + 4 * b1`, where
    /// `S` has the bits `b4`, any, `j >> 1`, `b0`, `b2`. The lane read is the one of the two whose
    /// bit 3 is `b3`: it knows by its own bit 3 which register to give, and the lane 8 away which
    /// to add to it, so that one exchange and one shuffle bring what two lanes need; `b1` is
    /// chosen after the shuffle. 4 exchanges and 8 shuffles for the 4 registers.
    pub(super) fn chain_end_one(&mut self, d_key: [String; 4]) {
        let Some(split) = self.active_chains.remove(&d_key) else {
            return;
        };
        let (upper, second) = (self.lane(Lane::Has(8)), self.lane(Lane::Has(2)));
        // sums[2 * (j & 1) + b1], in the lane read.
        let mut sums = Vec::with_capacity(4);
        for parity in 0..2 {
            for pair in 0..2 {
                let (low, high) = (&split[parity + 4 * pair], &split[parity + 4 * pair + 2]);
                let [mine, given, sum]: [String; 3] = self.fresh_n();
                emit!(self, "selp.b32 {mine}, {high}, {low}, {upper};");
                // (To the lane 8 away, whose bit 3 is the other one.)
                emit!(self, "selp.b32 {given}, {low}, {high}, {upper};");
                let theirs = self.exchange(&given, 8);
                emit!(self, "add.f32 {sum}, {mine}, {theirs};");
                sums.push(sum);
            }
        }
        let from = [self.lane(Lane::ChainOut(false)), self.lane(Lane::ChainOut(true))];
        for name in &d_key {
            self.written(name);
        }
        for (j, name) in d_key.iter().enumerate() {
            let pair = [0, 1].map(|b1| {
                let fetched = self.fresh();
                emit!(
                    self,
                    "shfl.sync.idx.b32 {fetched}, {}, {}, 31, -1;",
                    sums[2 * (j & 1) + b1],
                    from[j >> 1]
                );
                self.shuffles += 1;
                fetched
            });
            emit!(self, "selp.b32 {name}, {}, {}, {second};", pair[1], pair[0]);
        }
        self.split();
    }

    /// End every open chain, give back every f16 accumulator kept in Volta layout, and flush any
    /// pending `cp.async` stores or paired INT8 / FP16-half chains.
    pub(super) fn chain_end_all(&mut self) {
        self.flush_pending_cp_stores();
        self.q_half_end_all();
        self.int8_chain_end_all();
        let keys: Vec<[String; 4]> = self.active_chains.keys().cloned().collect();
        for key in keys {
            self.chain_end_one(key);
        }
        let keys: Vec<[String; 2]> = self.kept_halves.keys().cloned().collect();
        for key in keys {
            self.half_end_one(key);
        }
    }

    /// End the open chains, and give back the f16 accumulators kept in Volta layout, whose
    /// registers `operands` names (whole names: `%f1` is not named by `%f10`), but the one the
    /// statement goes on with when it is a product that takes its accumulator as it is kept
    /// (`product`: the accumulator of the registers of its first operand).
    ///
    /// A product goes on with an accumulator only if it reads it as its C and nowhere else:
    /// its A and its B are read from the registers of the program, which do not hold the
    /// accumulator while it is kept, and a C that has some of its registers and not all is read
    /// from them too. (Until 2026-11-19 the registers of the first operand were all that was
    /// looked at: `mma {d}, {d0, a1}, {b}, {d}` read in `%d0` what it held before the chain,
    /// with f32 chains and with f16 accumulators.)
    pub(super) fn chain_end_touching(&mut self, operands: &str, product: bool) {
        let named: HashSet<&str> = scan::names(operands).collect();
        let groups = scan::split_operands(operands);
        let own: Vec<&str> = if product {
            scan::names(first_operand(operands)).collect()
        } else {
            Vec::new()
        };
        // (D, A, B, C: what stands between the first and the last is read as it is.)
        let (between, last): (HashSet<&str>, Vec<&str>) = if product && groups.len() > 2 {
            (
                groups[1..groups.len() - 1]
                    .iter()
                    .flat_map(|group| scan::names(group))
                    .collect(),
                scan::names(groups[groups.len() - 1]).collect(),
            )
        } else {
            (HashSet::new(), Vec::new())
        };
        let its_own = |key: &[String]| {
            let names = || key.iter().map(String::as_str);
            product
                && names().eq(own.iter().copied())
                && !names().any(|name| between.contains(name))
                && (names().eq(last.iter().copied()) || !names().any(|name| last.contains(&name)))
        };
        let keys: Vec<[String; 4]> = self
            .active_chains
            .keys()
            .filter(|d| d.iter().any(|name| named.contains(name.as_str())) && !its_own(&d[..]))
            .cloned()
            .collect();
        let halves: Vec<[String; 2]> = self
            .kept_halves
            .keys()
            .filter(|d| d.iter().any(|name| named.contains(name.as_str())) && !its_own(&d[..]))
            .cloned()
            .collect();
        for key in keys {
            self.chain_end_one(key);
        }
        for key in halves {
            self.half_end_one(key);
        }
    }
}
