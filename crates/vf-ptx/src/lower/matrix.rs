//! Matrix load and store sequences, integer MMA products, asynchronous copies, bf16
//! arithmetic and atomic operations: the instructions that Volta lacks and their
//! replacements built from what it has.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use crate::scan::{self, Item, Kind};

use super::Unsupported;
use super::body::Body;
use super::lane::Lane;
use super::parse::{Tensor, WmmaKind, WmmaShape, is_branch, is_tensor, parse};
use super::types::{ByteElement, Element, Form, first_operand, integer};

/// Fuse pairs of Turing `mma.sync.aligned.m8n8k16.row.col{.satfinite}.s32.{s8,u8}.{s8,u8}.s32`
/// sharing the same B operand within a straight-line basic block into Ampere `m16n8k16` products
/// (rows 0..7 from the first, rows 8..15 from the second). When `options.int8_tc` is enabled, this
/// doubles Volta Tensor Core utilization directly and allows `pairs.rs` to pair two `m16n8k16`
/// sharing A into four `mma.m8n8k4` (= 1 `mma.m8n8k4` per original `m8n8k16`, 100% TC efficiency).
pub(super) fn fuse_m8n8k16(text: &str, items: &[Item]) -> Option<(String, usize)> {
    if !text.contains(".m8n8k16.") {
        return None;
    }
    #[derive(Clone)]
    struct M8<'a> {
        types: String,
        satfinite: bool,
        d: [&'a str; 2],
        a: &'a str,
        b: &'a str,
        c: [&'a str; 2],
    }
    let empty_consts = HashMap::new();
    let mut cands: Vec<Option<M8<'_>>> = vec![None; items.len()];
    for (idx, item) in items.iter().enumerate() {
        let Kind::Statement {
            guarded: false,
            opcode,
            operands,
        } = &item.kind
        else {
            continue;
        };
        let opcode_s = &text[opcode.clone()];
        if !opcode_s.starts_with("mma.") || !opcode_s.contains(".m8n8k16.") {
            continue;
        }
        if let Ok(Tensor::Bytes {
            types,
            satfinite,
            d,
            a,
            b,
            c,
        }) = parse(opcode_s, &text[operands.clone()], &empty_consts)
            && d.len() == 2
            && c.len() == 2
            && d[0] != d[1]
            && d[0] != "_"
            && d[1] != "_"
            && !d.contains(&a)
            && !d.contains(&b)
        {
            cands[idx] = Some(M8 {
                types,
                satfinite,
                d: [d[0], d[1]],
                a,
                b,
                c: [c[0], c[1]],
            });
        }
    }
    if cands.iter().flatten().count() < 2 {
        return None;
    }
    let mut deleted: HashSet<usize> = HashSet::new();
    let mut fused: HashMap<usize, usize> = HashMap::new(); // target_idx -> source_idx
    let mut extra_all: HashMap<usize, Vec<&str>> = HashMap::new();
    let mut extra_written: HashMap<usize, Vec<&str>> = HashMap::new();

    for k in 0..items.len() {
        let Some(first) = cands[k].clone() else {
            continue;
        };
        if deleted.contains(&k) || fused.contains_key(&k) {
            continue;
        }
        let inputs_k = [first.a, first.b, first.c[0], first.c[1]];
        for j in (k + 1)..items.len().min(k + 65) {
            match &items[j].kind {
                Kind::Line => continue,
                Kind::Label | Kind::Open | Kind::Close => break,
                Kind::Statement { opcode, operands, .. } => {
                    let opcode_s = &text[opcode.clone()];
                    let operands_s = &text[operands.clone()];
                    if let Some(second) = &cands[j]
                        && !deleted.contains(&j)
                        && !fused.contains_key(&j)
                        && second.types == first.types
                        && second.satfinite == first.satfinite
                        && second.b == first.b
                        && !first.d.iter().any(|r| {
                            second.d.contains(r) || second.a == *r || second.b == *r || second.c.contains(r)
                        })
                        && !second.d.iter().any(|r| first.a == *r || first.b == *r || first.c.contains(r))
                    {
                        deleted.insert(k);
                        fused.insert(j, k);
                        extra_all
                            .entry(j)
                            .or_default()
                            .extend([first.d[0], first.d[1], first.a, first.b, first.c[0], first.c[1]]);
                        extra_written
                            .entry(j)
                            .or_default()
                            .extend([first.d[0], first.d[1]]);
                        break;
                    }
                    let head = opcode_s.split('.').next().unwrap_or("");
                    if is_branch(opcode_s) || matches!(head, "call" | "ret" | "exit" | "trap") {
                        break;
                    }
                    if opcode_s.starts_with('.') {
                        // A `.reg` declaration in the same block could shadow; don't cross it.
                        break;
                    }
                    // Moving `k` down past `j` requires `j` not to touch `k.d` and not to write
                    // any of `k`'s inputs. (If `j` itself already absorbed an earlier `m8n8k16`,
                    // include that earlier op's operands too.)
                    let touches_kd = scan::names(operands_s).any(|n| first.d.contains(&n))
                        || extra_all
                            .get(&j)
                            .is_some_and(|v| v.iter().any(|n| first.d.contains(n)));
                    let writes_kin = scan::names(first_operand(operands_s)).any(|n| inputs_k.contains(&n))
                        || extra_written
                            .get(&j)
                            .is_some_and(|v| v.iter().any(|n| inputs_k.contains(n)));
                    // Also don't reorder an unguarded mma past a statement that may be a tensor load
                    // writing k's operands (already covered by first_operand, but double-check is_tensor).
                    if touches_kd || writes_kin || (is_tensor(opcode_s) && scan::names(first_operand(operands_s)).any(|n| inputs_k.contains(&n))) {
                        break;
                    }
                }
            }
        }
    }
    if fused.is_empty() {
        return None;
    }
    let count = fused.len();
    let mut out = String::with_capacity(text.len() + count * 32);
    let mut copied = 0usize;
    for (idx, item) in items.iter().enumerate() {
        if deleted.contains(&idx) {
            out.push_str(&text[copied..item.range.start]);
            copied = item.range.end;
        } else if let Some(&src_idx) = fused.get(&idx) {
            let first = cands[src_idx].as_ref().unwrap();
            let second = cands[idx].as_ref().unwrap();
            let (ta, tb) = match first.types.as_str() {
                "s32.s32" => ("s8", "s8"),
                "s32.u32" => ("s8", "u8"),
                "u32.s32" => ("u8", "s8"),
                "u32.u32" => ("u8", "u8"),
                _ => unreachable!(),
            };
            let sat = if first.satfinite { ".satfinite" } else { "" };
            out.push_str(&text[copied..item.range.start]);
            let _ = write!(
                out,
                "mma.sync.aligned.m16n8k16.row.col{sat}.s32.{ta}.{tb}.s32 \
                 {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}}}, {{{}, {}, {}, {}}};",
                first.d[0],
                first.d[1],
                second.d[0],
                second.d[1],
                first.a,
                second.a,
                first.b,
                first.c[0],
                first.c[1],
                second.c[0],
                second.c[1],
            );
            copied = item.range.end;
        }
    }
    out.push_str(&text[copied..]);
    Some((out, count))
}

impl<'a> Body<'a> {
    /// Unpaired INT8 MMA (`m8n8k16`, `m16n8k16`, `m16n8k32`) lowered onto Volta FP16 Tensor Cores
    /// (`mma.m8n8k4.f32.f16.f16.f32`). Every `s8`/`u8` operand and every single-MMA dot product
    /// (max magnitude <= 2,080,800 << 2^24) is 100% bit-exact in FP16/FP32.
    pub(super) fn mma_int8_tc(
        &mut self,
        types: &str,
        satfinite: bool,
        d: &[&str],
        a_pairs: &[[&str; 2]],
        b: &[&str],
        c: &[&str],
    ) {
        let (a_elem, b_elem) = ByteElement::from_dp4a_types(types);
        let a_signed = a_elem == ByteElement::S8;
        let b_signed = b_elem == ByteElement::S8;
        let zero_c = ["0f00000000"; 8].join(", ");
        let mut acc: [String; 8] = self.fresh_n();
        let mut first = true;

        for (a_pair, &b_reg) in a_pairs.iter().zip(b) {
            if self.options.aligned_rows && self.plan.in_halves(a_pair, b_reg) {
                let a0 = self.plan.origin_reg(a_pair[0]).to_string();
                let a1 = self.plan.origin_reg(a_pair[1]).to_string();
                let bc = self.plan.origin_reg(b_reg).to_string();
                let a_words = self.load_rows(&a0, &a1);
                let b_words = self.load_cols(&bc);
                let (a_c64, a_const) = self.byte_elem_consts(a_elem);
                let (b_c64, b_const) = if b_elem == a_elem {
                    (a_c64.clone(), a_const.clone())
                } else {
                    self.byte_elem_consts(b_elem)
                };
                let acc_str = acc.join(", ");
                for step in 0..4 {
                    let [af0, af1] =
                        self.byte_word_to_f16x2(a_elem, &a_words[step], a_c64.as_deref(), a_const.as_deref());
                    let [bf0, bf1] =
                        self.byte_word_to_f16x2(b_elem, &b_words[step], b_c64.as_deref(), b_const.as_deref());
                    let c_in = if first { &zero_c } else { &acc_str };
                    first = false;
                    emit!(
                        self,
                        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {{{acc_str}}}, {{{af0}, {af1}}}, {{{bf0}, {bf1}}}, {{{c_in}}};",
                    );
                }
            } else {
                let a0_h = self.int8_halves(a_signed, a_pair[0]);
                let a1_h = if a_pair[1] == a_pair[0] {
                    a0_h.clone()
                } else {
                    self.int8_halves(a_signed, a_pair[1])
                };
                let b_h = self.int8_halves(b_signed, b_reg);
                for part in 0..2 {
                    let c_vec: Vec<String> = if first {
                        vec!["0f00000000".to_string(); 8]
                    } else {
                        acc.to_vec()
                    };
                    first = false;
                    acc = self.volta_pair::<8>("f32.f16.f16.f32", &[&a0_h[part], &a1_h[part]], &b_h[part], &c_vec);
                }
            }
        }

        // Extract and accumulate into fresh registers before writing `d` (safe under arbitrary aliasing).
        let odd = self.lane(Lane::Has(1));
        let add_op = if satfinite && !self.options.fast_int8_sat {
            "add.sat.s32"
        } else {
            "add.s32"
        };
        let mut sums = Vec::with_capacity(d.len());
        for i in 0..d.len() {
            let [f, s]: [String; 2] = self.fresh_n();
            emit!(self, "selp.b32 {f}, {}, {}, {odd};", acc[4 + i], acc[i]);
            emit!(self, "cvt.rni.s32.f32 {s}, {f};");
            if !self.zeros.contains(c[i]) && !super::plan::is_zero_literal(c[i]) {
                emit!(self, "{add_op} {s}, {}, {s};", c[i]);
            }
            sums.push(s);
        }
        for name in d {
            self.written(name);
        }
        for (name, sum) in d.iter().zip(&sums) {
            if *name != "_" {
                emit!(self, "mov.b32 {name}, {sum};");
            }
        }
    }

    /// Integer `mma.m8n8k16`: `types` are the `dp4a` operand types for A and B.
    pub(super) fn mma_bytes(
        &mut self,
        types: &str,
        satfinite: bool,
        d: &[&str],
        a: &str,
        b: &str,
        c: &[&str],
    ) -> Result<(), Unsupported> {
        if self.options.int8_tc {
            self.mma_int8_tc(types, satfinite, d, &[[a, a]], &[b], c);
            return Ok(());
        }
        let (row, columns) = self.byte_operands(a, b)?;
        if satfinite && !self.options.fast_int8_sat {
            // The manual: "on overflow, the accumulated value is limited to the range" of an s32.
            // The sum of the products alone cannot overflow (16 products of two bytes), so it is
            // made from zero and the accumulator added last, saturating. Both accumulators are read
            // before the first destination is written: it may be an input.
            let sums: [String; 2] = self.fresh_n();
            for (column, sum) in sums.iter().enumerate() {
                for part in 0..4 {
                    let accumulator = if part == 0 { "0" } else { sum.as_str() };
                    emit!(
                        self,
                        "dp4a.{types} {sum}, {}, {}, {accumulator};",
                        row[part],
                        columns[4 * column + part]
                    );
                }
                emit!(self, "add.sat.s32 {sum}, {}, {sum};", c[column]);
            }
            for name in d {
                self.written(name);
            }
            for (column, sum) in sums.iter().enumerate() {
                emit!(self, "mov.b32 {}, {sum};", d[column]);
            }
        } else {
            // Both sums are complete before the first destination is written: it may be an input.
            let sums: [String; 2] = self.fresh_n();
            for (column, sum) in sums.iter().enumerate() {
                for part in 0..3 {
                    let accumulator = if part == 0 { c[column] } else { sum.as_str() };
                    emit!(
                        self,
                        "dp4a.{types} {sum}, {}, {}, {accumulator};",
                        row[part],
                        columns[4 * column + part]
                    );
                }
            }
            for name in d {
                self.written(name);
            }
            for (column, sum) in sums.iter().enumerate() {
                emit!(
                    self,
                    "dp4a.{types} {}, {}, {}, {sum};",
                    d[column],
                    row[3],
                    columns[4 * column + 3]
                );
            }
        }
        Ok(())
    }

    /// Integer `mma.m16n8k16` or `mma.m16n8k32` on int8, as Turing `mma.m8n8k16` products: each
    /// register of A is the A operand of one (rows 0-7 or 8-15, 16 of the columns), each register of
    /// B the B operand for its 16 columns, and each half of the accumulators has the layout of
    /// Turing's two. For m16n8k16 (2 A, 1 B): two products. For m16n8k32 (4 A, 2 B): four, two for
    /// each half of the rows.
    pub(super) fn mma_ampere_bytes(
        &mut self,
        types: &str,
        satfinite: bool,
        d: &[&str],
        a: &[&str],
        b: &[&str],
        c: &[&str],
    ) -> Result<(), Unsupported> {
        if self.options.int8_tc {
            // For unpaired m16n8k32/m16n8k16 with >8 distinct INT8 pairs (e.g. sol_exact P×V),
            // non-ldmatrix `volta_pair` emits more SHFLs than `dp4a` and wastes half the TC.
            // Keep `mma_int8_tc` when operands come from `ldmatrix` (`in_halves`) or in smaller kernels.
            let from_ld = self.options.aligned_rows
                && a.chunks(2)
                    .zip(b)
                    .all(|(p, &br)| self.plan.in_halves(&[p[0], p[1]], br));
            if from_ld || self.distinct_int8_pairs == 0 {
                let a_pairs: Vec<[&str; 2]> = a.chunks(2).map(|p| [p[0], p[1]]).collect();
                self.mma_int8_tc(types, satfinite, d, &a_pairs, b, c);
                return Ok(());
            }
        }
        // The instruction reads all its operands before it writes a result; the products it is made
        // of here write theirs one after the other. A result register that is also an operand
        // (other than the accumulator it replaces) would be read after it was written: the results
        // then go to registers of their own first.
        let aliased = d.iter().enumerate().any(|(i, name)| {
            a.contains(name)
                || b.contains(name)
                || c.iter().enumerate().any(|(j, other)| j != i && other == name)
                || d.iter().enumerate().any(|(j, other)| j != i && other == name)
        });
        if !aliased {
            return self.ampere_bytes_into(types, satfinite, d, a, b, c);
        }
        let results: [String; 4] = self.fresh_n();
        let names: Vec<&str> = results.iter().map(String::as_str).collect();
        self.ampere_bytes_into(types, satfinite, &names, a, b, c)?;
        for (name, result) in d.iter().zip(&results) {
            self.written(name);
            emit!(self, "mov.b32 {name}, {result};");
        }
        Ok(())
    }

    /// `mma_ampere_bytes` with results in `d`, none of which is an operand of a later product.
    pub(super) fn ampere_bytes_into(
        &mut self,
        types: &str,
        satfinite: bool,
        d: &[&str],
        a: &[&str],
        b: &[&str],
        c: &[&str],
    ) -> Result<(), Unsupported> {
        if satfinite && !self.options.fast_int8_sat {
            // As in `mma_bytes`: the whole sum of the products from zero (32 products of two bytes
            // at most), then the accumulator, saturating. Saturating after each of the two products
            // of a half would give another result when the first overflows and the second brings
            // the sum back.
            let steps: Vec<(usize, bool, &str, &str)> = if a.len() == 2 {
                // m16n8k16: rows 0-7 use a[0],b[0]; rows 8-15 use a[1],b[0].
                vec![(0, true, a[0], b[0]), (1, true, a[1], b[0])]
            } else {
                // m16n8k32: group by B register so b[0]'s 8 gathered registers die before b[1] is gathered.
                vec![
                    (0, true, a[0], b[0]),
                    (1, true, a[1], b[0]),
                    (0, false, a[2], b[1]),
                    (1, false, a[3], b[1]),
                ]
            };
            let sums: [[String; 2]; 2] = [self.fresh_n(), self.fresh_n()];
            for &(half, first_step, a_reg, b_reg) in &steps {
                let (row, columns) = self.byte_operands(a_reg, b_reg)?;
                for column in 0..2 {
                    for part in 0..4 {
                        let accumulator = if first_step && part == 0 {
                            "0".to_string()
                        } else {
                            sums[half][column].clone()
                        };
                        emit!(
                            self,
                            "dp4a.{types} {}, {}, {}, {accumulator};",
                            sums[half][column],
                            row[part],
                            columns[4 * column + part]
                        );
                    }
                }
            }
            for name in d {
                self.written(name);
            }
            for half in 0..2 {
                for column in 0..2 {
                    emit!(
                        self,
                        "add.sat.s32 {}, {}, {};",
                        d[2 * half + column],
                        c[2 * half + column],
                        sums[half][column]
                    );
                }
            }
        } else if a.len() == 2 {
            // m16n8k16: two Turing m8n8k16 products.
            self.mma_bytes(types, false, &d[..2], a[0], b[0], &c[..2])?;
            self.mma_bytes(types, false, &d[2..], a[1], b[0], &c[2..])?;
        } else {
            // m16n8k32: four Turing m8n8k16 products, grouped by B register to halve peak live B regs.
            self.mma_bytes(types, false, &d[..2], a[0], b[0], &c[..2])?;
            self.mma_bytes(types, false, &d[2..], a[1], b[0], &c[2..])?;
            self.mma_bytes(types, false, &d[..2], a[2], b[1], &d[..2])?;
            self.mma_bytes(types, false, &d[2..], a[3], b[1], &d[2..])?;
        }
        Ok(())
    }

    /// 4-bit integer MMA (`m8n8k32`, `m16n8k32`, `m16n8k64` on `s4`/`u4` to `s32`): unpacks each
    /// register's 8 nibbles into two 8-bit registers `[even, odd]` and accumulates with `dp4a`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mma_nibbles(
        &mut self,
        a_signed: bool,
        b_signed: bool,
        satfinite: bool,
        d: &[&str],
        a: &[&str],
        b: &[&str],
        c: &[&str],
    ) {
        let types = format!(
            "{}.{}",
            if a_signed { "s32" } else { "u32" },
            if b_signed { "s32" } else { "u32" }
        );
        let halves = d.len() / 2;
        let strict_sat = satfinite && !self.options.fast_int8_sat;
        let a_unpacked: Vec<Vec<String>> = a.iter().map(|r| self.unpack_nibbles(a_signed, r)).collect();
        let b_unpacked: Vec<Vec<String>> = b.iter().map(|r| self.unpack_nibbles(b_signed, r)).collect();
        let sums: Vec<String> = (0..d.len()).map(|_| self.fresh()).collect();
        let mut started = false;
        for block in 0..b.len() {
            for parity in 0..2 {
                let columns = self.gathered(Form::ColumnPair, &b_unpacked[block][parity], false);
                for half in 0..halves {
                    let row = self.gathered(Form::Row, &a_unpacked[halves * block + half][parity], false);
                    for col in 0..2 {
                        let sum = &sums[2 * half + col];
                        for part in 0..4 {
                            let acc = if !started && part == 0 {
                                if strict_sat { "0" } else { c[2 * half + col] }
                            } else {
                                sum.as_str()
                            };
                            emit!(
                                self,
                                "dp4a.{types} {sum}, {}, {}, {acc};",
                                row[part],
                                columns[4 * col + part]
                            );
                        }
                    }
                }
                started = true;
                self.split();
            }
        }
        if strict_sat {
            for (sum, &ci) in sums.iter().zip(c) {
                emit!(self, "add.sat.s32 {sum}, {ci}, {sum};");
            }
        }
        for name in d {
            self.written(name);
        }
        for (name, sum) in d.iter().zip(&sums) {
            if *name != "_" {
                emit!(self, "mov.b32 {name}, {sum};");
            }
        }
    }

    /// Non-Volta `wmma.mma.sync.aligned` (`s8`/`u8`, `bf16`, `tf32`, `f64`), decomposed into the
    /// matching `mma` sub-products (matching `sm_80` fragment layouts).
    pub(super) fn wmma_mma(
        &mut self,
        kind: WmmaKind,
        d: &[&str],
        a: &[&str],
        b: &[&str],
        c: &[&str],
        followed: bool,
    ) -> Result<(), Unsupported> {
        let wide = kind == WmmaKind::F64;
        let aliased = d.iter().enumerate().any(|(i, name)| {
            a.contains(name)
                || b.contains(name)
                || c.iter().enumerate().any(|(j, other)| j != i && other == name)
                || d.iter().enumerate().any(|(j, other)| j != i && other == name)
        });
        if !aliased {
            return self.wmma_mma_into(kind, d, a, b, c, followed);
        }
        let temps: Vec<String> = (0..d.len())
            .map(|_| if wide { self.fresh_wide() } else { self.fresh() })
            .collect();
        let names: Vec<&str> = temps.iter().map(String::as_str).collect();
        self.wmma_mma_into(kind, &names, a, b, c, true)?;
        let bits = if wide { 64 } else { 32 };
        for (name, tmp) in d.iter().zip(&temps) {
            self.written(name);
            if *name != "_" {
                emit!(self, "mov.b{bits} {name}, {tmp};");
            }
        }
        Ok(())
    }

    fn wmma_mma_into(
        &mut self,
        kind: WmmaKind,
        d: &[&str],
        a: &[&str],
        b: &[&str],
        c: &[&str],
        followed: bool,
    ) -> Result<(), Unsupported> {
        match kind {
            WmmaKind::F64 => self.mma_sums(Element::F64, d, a, b, c, followed),
            WmmaKind::Tf32 => {
                self.mma_sums(Element::Tf32, &d[0..4], a, &b[0..2], &c[0..4], true);
                self.mma_sums(Element::Tf32, &d[4..8], a, &b[2..4], &c[4..8], followed);
            }
            WmmaKind::Bf16 {
                shape: WmmaShape::M16N16K16,
            } => {
                self.mma_sums(Element::Bf16, &d[0..4], a, &b[0..2], &c[0..4], true);
                self.mma_sums(Element::Bf16, &d[4..8], a, &b[2..4], &c[4..8], followed);
            }
            WmmaKind::Bf16 {
                shape: WmmaShape::M32N8K16,
            } => {
                self.mma_sums(Element::Bf16, &d[0..4], &a[0..4], b, &c[0..4], true);
                self.mma_sums(Element::Bf16, &d[4..8], &a[4..8], b, &c[4..8], followed);
            }
            WmmaKind::Bf16 {
                shape: WmmaShape::M8N32K16,
            } => {
                // On sm_80+, m8n32k16 stores D^T = B^T * A^T + C^T as two m16n8k16 products with A and B swapped.
                self.mma_sums(Element::Bf16, &d[0..4], &b[0..4], a, &c[0..4], true);
                self.mma_sums(Element::Bf16, &d[4..8], &b[4..8], a, &c[4..8], followed);
            }
            WmmaKind::Int8 {
                types,
                satfinite,
                shape: WmmaShape::M16N16K16,
            } => {
                self.mma_ampere_bytes(&types, satfinite, &d[0..4], a, &[b[0]], &c[0..4])?;
                self.mma_ampere_bytes(&types, satfinite, &d[4..8], a, &[b[1]], &c[4..8])?;
            }
            WmmaKind::Int8 {
                types,
                satfinite,
                shape: WmmaShape::M32N8K16,
            } => {
                self.mma_ampere_bytes(&types, satfinite, &d[0..4], &a[0..2], b, &c[0..4])?;
                self.mma_ampere_bytes(&types, satfinite, &d[4..8], &a[2..4], b, &c[4..8])?;
            }
            WmmaKind::Int8 {
                types,
                satfinite,
                shape: WmmaShape::M8N32K16,
            } => {
                // On sm_80+, m8n32k16 stores D^T = B^T * A^T + C^T as two m16n8k16 products with A and B swapped.
                let swapped = types
                    .split_once('.')
                    .map_or_else(|| types.clone(), |(ta, tb)| format!("{tb}.{ta}"));
                self.mma_ampere_bytes(&swapped, satfinite, &d[0..4], &b[0..2], a, &c[0..4])?;
                self.mma_ampere_bytes(&swapped, satfinite, &d[4..8], &b[2..4], a, &c[4..8])?;
            }
        }
        Ok(())
    }

    /// `ldmatrix.sync.aligned.m16n16.{x1,x2}.trans{.shared,.shared::cta}.b8`: loads 1 or 2
    /// transposed 16x16 byte matrices (2 destination `.b32` registers per matrix). For matrix `m`,
    /// lanes `16*m..16*m+15` supply the 16 row addresses; lane `4*g + t` loads bytes at column `g`
    /// (`r[2*m]`) and `g + 8` (`r[2*m+1]`) across rows `4*t..4*t+3`.
    pub(super) fn ldmatrix_m16n16_trans_b8(
        &mut self,
        opcode: &str,
        shared: bool,
        r: &[&str],
        base: &str,
        offset: Option<&str>,
    ) -> Result<(), Unsupported> {
        let start = self.matrix_address(opcode, base, offset, shared)?;
        let col = self.lane(Lane::Group);
        for (m, pair) in r.chunks(2).enumerate() {
            let mut b0: Vec<String> = Vec::with_capacity(4);
            let mut b1: Vec<String> = Vec::with_capacity(4);
            for i in 0..4u32 {
                let row = self.shuffle(&start, Lane::M16Row(4 * (m as u32) + i));
                emit!(self, "add.u32 {row}, {row}, {col};");
                let [v0, v1]: [String; 2] = self.fresh_n();
                emit!(self, "ld.shared.u8 {v0}, [{row}];");
                emit!(self, "ld.shared.u8 {v1}, [{row}+8];");
                b0.push(v0);
                b1.push(v1);
            }
            for (dst, bytes) in [(pair[0], &b0), (pair[1], &b1)] {
                let [p01, p23]: [String; 2] = self.fresh_n();
                emit!(self, "prmt.b32 {p01}, {}, {}, 0x0040;", bytes[0], bytes[1]);
                emit!(self, "prmt.b32 {p23}, {}, {}, 0x0040;", bytes[2], bytes[3]);
                self.written(dst);
                emit!(self, "prmt.b32 {dst}, {p01}, {p23}, 0x5410;");
            }
            self.split();
        }
        Ok(())
    }

    fn matrix_address(
        &mut self,
        opcode: &str,
        base: &str,
        offset: Option<&str>,
        shared: bool,
    ) -> Result<String, Unsupported> {
        let unsupported = |what: &str| Unsupported(format!("{opcode}: {what}"));
        // The row address as an offset in shared memory, which fits 32 bits. The width of the register
        // comes from its declaration; one declared outside the body (a function parameter) is taken
        // to be an address when it is used as a generic one. A bare name may be a variable.
        let width = match self.declarations.width(base) {
            None if base.starts_with('%') && !shared => Some(self.address_bits),
            Some(width) if !shared && width != self.address_bits => None,
            declared => declared,
        };
        let start = self.fresh();
        match width {
            Some(64) => {
                let wide = format!("%vf_q{}", self.wide_registers);
                self.wide_registers += 1;
                if shared {
                    emit!(self, "mov.b64 {wide}, {base};");
                } else {
                    emit!(self, "cvta.to.shared.u64 {wide}, {base};");
                }
                emit!(self, "cvt.u32.u64 {start}, {wide};");
            }
            Some(32) if shared => emit!(self, "mov.b32 {start}, {base};"),
            Some(32) => emit!(self, "cvta.to.shared.u32 {start}, {base};"),
            // A name that is no register of the body, in the address of a `.shared` instruction: a
            // variable of shared memory, as Triton writes `[global_smem]` (every lane gives the
            // same row address), or a register declared outside the body; `mov` gives the address
            // in the shared window of the one and the value of the other.
            None if shared && !base.starts_with('%') && crate::scan::names(base).next() == Some(base) => {
                emit!(self, "mov.u32 {start}, {base};")
            }
            _ => return Err(unsupported("address register not recognised")),
        }
        if let Some(offset) = offset {
            emit!(self, "add.u32 {start}, {start}, {offset};");
        }
        Ok(start)
    }

    /// For matrix m, lane 8m+r supplies its row r address, and lane 4r+c stores two
    /// 16-bit elements from its register m at byte offset 4c within that row.
    pub(super) fn stmatrix(
        &mut self,
        opcode: &str,
        guard: &str,
        src: &[&str],
        base: &str,
        offset: Option<&str>,
        transposed: bool,
    ) -> Result<(), Unsupported> {
        let start = self.matrix_address(opcode, base, offset, true)?;
        let at = self.fresh();

        // All threads that execute an aligned store participate. Keep a uniform guard on the
        // collective as well as on the store, including on paths where the instruction is skipped.
        for (matrix, source) in src.iter().enumerate() {
            if transposed {
                // In lane 4g+t the low and high halves go to rows 2t and 2t+1, column g.
                let column = self.lane(Lane::ColumnOffset);
                let halves = [self.fresh_half(), self.fresh_half()];
                emit!(self, "mov.b32 {{{}, {}}}, {source};", halves[0], halves[1]);
                for (half, value) in halves.iter().enumerate() {
                    let row = self.lane(Lane::ColumnOf((2 * matrix + half) as u32));
                    emit!(self, "{guard}shfl.sync.idx.b32 {at}, {start}, {row}, 31, -1;");
                    self.shuffles += 1;
                    emit!(self, "{guard}add.u32 {at}, {at}, {column};");
                    emit!(self, "{guard}st.shared.b16 [{at}], {value};");
                }
            } else {
                let pair = self.lane(Lane::PairOffset);
                let row = self.lane(Lane::RowOf(matrix as u32));
                emit!(self, "{guard}shfl.sync.idx.b32 {at}, {start}, {row}, 31, -1;");
                self.shuffles += 1;
                emit!(self, "{guard}add.u32 {at}, {at}, {pair};");
                emit!(self, "{guard}st.shared.b32 [{at}], {source};");
            }
        }
        emit!(self, "{guard}bar.warp.sync -1;");
        Ok(())
    }

    /// `ldmatrix`: the registers in Turing layout where something reads them so, and the operands of
    /// the products in the layouts the plan chose.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ldmatrix(
        &mut self,
        opcode: &str,
        transposed: bool,
        shared: bool,
        r: &[&str],
        base: &str,
        offset: Option<&str>,
        followed: bool,
    ) -> Result<(), Unsupported> {
        let start = self.matrix_address(opcode, base, offset, shared)?;
        // The row addresses fetched so far, and the 16-byte loads to do: address, registers.
        let mut rows: Vec<(Lane, String)> = Vec::new();
        let mut wide: Vec<(String, Vec<String>)> = Vec::new();
        if !transposed {
            let mut saved_groups: Vec<&str> = Vec::new();
            for &name in r {
                if let Some(&(group, _)) = self.plan.multi_ld.get(name)
                    && !saved_groups.contains(&group)
                {
                    saved_groups.push(group);
                    let slot = self.multi_start_slot(group);
                    emit!(self, "mov.b32 {slot}, {start};");
                }
            }
        }
        for (matrix, name) in r.iter().enumerate() {
            let matrix = matrix as u32;
            let multi = self.plan.multi_ld.contains_key(name);
            let planned = self.plan.origins.contains_key(name) || multi;
            let plain = !planned || self.plan.plain.contains(name);
            self.written(name);
            if planned && self.plan.deferred_regs.contains(name) {
                self.deferred_addr
                    .insert(name.to_string(), (self.current_index, start.clone(), matrix));
            }
            if transposed {
                if plain {
                    // Elements (2 * thread, group) and (2 * thread + 1, group).
                    let column = self.lane(Lane::ColumnOffset);
                    let halves: Vec<String> = (0..2)
                        .map(|n| {
                            let row = self.shuffle(&start, Lane::ColumnOf(2 * matrix + n));
                            emit!(self, "add.u32 {row}, {row}, {column};");
                            emit!(self, "ld.shared.u16 {row}, [{row}];");
                            row
                        })
                        .collect();
                    emit!(self, "prmt.b32 {name}, {}, {}, 0x5410;", halves[0], halves[1]);
                }
                if planned
                    && self.plan.columns.contains(name)
                    && !self.plan.is_deferred(Form::Columns, &[name])
                {
                    // As B of a product: for each Volta instruction, the row of the k this thread
                    // provides, at the columns 2h, 2h+1 and 2h+4, 2h+5 (h: half of the warp).
                    let y = self.operand(Form::Columns, &[name], true);
                    // (Two words of each row, 8 bytes apart, with one load each. The whole rows with
                    // one load of four words each, then the words chosen by the half of the warp,
                    // are half the loads and were measured 8 to 30 % SLOWER on llama.cpp's kernels
                    // for heads of 40 to 128.)
                    let half = self.lane(Lane::HalfOffset);
                    for (pass, other) in [false, true].into_iter().enumerate() {
                        let row = self.shuffle(&start, Lane::PassRow(matrix, other));
                        emit!(self, "add.u32 {row}, {row}, {half};");
                        emit!(self, "ld.shared.u32 {}, [{row}];", y[2 * pass]);
                        emit!(self, "ld.shared.u32 {}, [{row}+8];", y[2 * pass + 1]);
                    }
                }
            } else {
                let as_row = planned && !multi && self.plan.row.contains(name);
                if plain || as_row {
                    let row = self.row_address(&start, Lane::RowOf(matrix), &mut rows);
                    if as_row {
                        // As A of an integer product: where the row of the thread's group is.
                        self.row_at.insert(name.to_string(), row.clone());
                    }
                    if plain {
                        // Elements (group, 2 * thread) and (group, 2 * thread + 1).
                        let (at, pair) = (self.fresh(), self.lane(Lane::PairOffset));
                        emit!(self, "add.u32 {at}, {row}, {pair};");
                        emit!(self, "ld.shared.u32 {name}, [{at}];");
                    }
                }
                if planned && !multi && self.plan.col_pair.contains(name) {
                    // As B of an integer product: columns 2 * thread and 2 * thread + 1 are rows
                    // 2 * thread and 2 * thread + 1 of this matrix in shared memory.
                    let col0 = self.row_address(&start, Lane::ColumnOf(2 * matrix), &mut rows);
                    let col1 = self.row_address(&start, Lane::ColumnOf(2 * matrix + 1), &mut rows);
                    self.col_pair_at.insert(name.to_string(), [col0, col1]);
                }
                if planned && self.plan.cols.contains(name) && !self.plan.is_deferred(Form::Cols, &[name]) {
                    // As B of an FP16 product: a column of B is a row of the matrix in memory.
                    let row = self.row_address(&start, Lane::ColumnRow(matrix), &mut rows);
                    wide.push((row, self.operand(Form::Cols, &[name], true)));
                }
            }
        }
        if !transposed {
            // As A of an FP16 product: the row of the thread's group in one matrix or the other.
            for (first, low) in r.iter().enumerate() {
                for (second, high) in r.iter().enumerate() {
                    if !self.plan.rows.contains(&(*low, *high))
                        || self.plan.is_deferred(Form::Rows, &[low, high])
                    {
                        continue;
                    }
                    let lane = Lane::PairRow(first as u32, second as u32).canonical();
                    let held = |lane: Lane| {
                        let lane = lane.canonical();
                        rows.iter()
                            .find(|(known, _)| *known == lane)
                            .map(|(_, row)| row.clone())
                    };
                    let row = match (
                        held(lane),
                        held(Lane::RowOf(first as u32)),
                        held(Lane::RowOf(second as u32)),
                    ) {
                        (None, Some(low), Some(high)) => {
                            // Both addresses are here already.
                            let (row, upper) = (self.fresh(), self.lane(Lane::Has(2)));
                            emit!(self, "selp.b32 {row}, {high}, {low}, {upper};");
                            rows.push((lane, row.clone()));
                            row
                        }
                        _ => self.row_address(&start, lane, &mut rows),
                    };
                    wide.push((row, self.operand(Form::Rows, &[low, high], true)));
                }
            }
        }
        // Chain loading: for A pairs and B registers that only chain products read, load them
        // in the chain's single-instruction layout (2 words = 8 bytes at the right offset).
        if !transposed {
            let kh_offset = self.lane(Lane::Bit(8));
            for (first, low) in r.iter().enumerate() {
                for high in r.iter() {
                    if !self.plan.chain_a.contains(&(*low, *high)) {
                        continue;
                    }
                    // Shuffle the address from ChainARow0 + 8*first_matrix_index.
                    let chain_a_base = self.lane(Lane::ChainARow0);
                    let shuffle_lane = if first == 0 {
                        chain_a_base.clone()
                    } else {
                        let sl = self.fresh();
                        emit!(self, "add.u32 {sl}, {chain_a_base}, {};", 8 * first);
                        sl
                    };
                    let addr = self.fresh();
                    emit!(self, "shfl.sync.idx.b32 {addr}, {start}, {shuffle_lane}, 31, -1;");
                    self.shuffles += 1;
                    emit!(self, "add.u32 {addr}, {addr}, {kh_offset};");
                    let y = self.operand(Form::ChainA, &[low, high], true);
                    emit!(self, "ld.shared.v2.u32 {{{}, {}}}, [{addr}];", y[0], y[1]);
                }
            }
            for (matrix, name) in r.iter().enumerate() {
                if !self.plan.chain_b.contains(name) {
                    continue;
                }
                let chain_b_base = self.lane(Lane::ChainBCol);
                let shuffle_lane = if matrix == 0 {
                    chain_b_base.clone()
                } else {
                    let sl = self.fresh();
                    emit!(self, "add.u32 {sl}, {chain_b_base}, {};", 8 * matrix);
                    sl
                };
                let addr = self.fresh();
                emit!(self, "shfl.sync.idx.b32 {addr}, {start}, {shuffle_lane}, 31, -1;");
                self.shuffles += 1;
                emit!(self, "add.u32 {addr}, {addr}, {kh_offset};");
                let y = self.operand(Form::ChainB, &[name], true);
                emit!(self, "ld.shared.v2.u32 {{{}, {}}}, [{addr}];", y[0], y[1]);
            }
        }
        // As the rows of A and the columns of B of the products of pairs (`docs/pairs.md`, sections
        // 2 and 13): 16 bytes a lane. The columns of a pair's B are x's where `h` is clear and y's
        // where it is set; when x's and y's B come from two `ldmatrix`, each loads its half.
        let mut halves: Vec<(bool, String, Vec<String>)> = Vec::new();
        if !transposed && !self.plan.pairs.second.is_empty() {
            let at = |name: &str| r.iter().position(|loaded| *loaded == name).map(|m| m as u32);
            for (low, high) in self.plan.pairs.rows.clone() {
                if self.plan.is_deferred(Form::QRows, &[low, high]) {
                    continue;
                }
                if let (Some(first), Some(second)) = (at(low), at(high)) {
                    let row = self.row_address(&start, Lane::QRows(first, second), &mut rows);
                    wide.push((row, self.operand(Form::QRows, &[low, high], true)));
                }
            }
            for (x, y) in self.plan.pairs.cols.clone() {
                if self.plan.is_deferred(Form::QCols, &[x, y]) {
                    continue;
                }
                let (lane, upper) = match (at(x), at(y)) {
                    (Some(first), Some(second)) => (Lane::QColumns(first, second), None),
                    (Some(first), None) => (Lane::QColumnOf(first), Some(false)),
                    (None, Some(second)) => (Lane::QColumnOf(second), Some(true)),
                    (None, None) => continue,
                };
                let row = self.row_address(&start, lane, &mut rows);
                let registers = self.operand(Form::QCols, &[x, y], true);
                match upper {
                    None => wide.push((row, registers)),
                    Some(upper) => halves.push((upper, row, registers)),
                }
            }
        }
        if transposed && !self.plan.pairs.trans_cols.is_empty() {
            // As transposed B of paired products (`docs/pairs.md`, section 2): 8 bytes (4 halves)
            // per half of k from row `8*m + 4*half + (lane & 3)` at byte offset `8 * sc`.
            let at = |name: &str| r.iter().position(|loaded| *loaded == name).map(|m| m as u32);
            for (x, y) in self.plan.pairs.trans_cols.clone() {
                if self.plan.is_deferred(Form::QTransCols, &[x, y]) {
                    continue;
                }
                let (lanes, upper) = match (at(x), at(y)) {
                    (Some(first), Some(second)) => (
                        [
                            Lane::QTransRows(first, second, 0),
                            Lane::QTransRows(first, second, 1),
                        ],
                        None,
                    ),
                    (Some(first), None) => ([Lane::QTransRowOf(first, 0), Lane::QTransRowOf(first, 1)], Some(false)),
                    (None, Some(second)) => (
                        [Lane::QTransRowOf(second, 0), Lane::QTransRowOf(second, 1)],
                        Some(true),
                    ),
                    (None, None) => continue,
                };
                let col_off = self.lane(Lane::QTransOffset);
                let registers = self.operand(Form::QTransCols, &[x, y], true);
                let guard = match upper {
                    None => String::new(),
                    Some(false) => format!("@!{} ", self.lane(Lane::Has(16))),
                    Some(true) => format!("@{} ", self.lane(Lane::Has(16))),
                };
                for (half, lane) in lanes.into_iter().enumerate() {
                    let row = self.row_address(&start, lane, &mut rows);
                    let addr = self.fresh();
                    emit!(self, "add.u32 {addr}, {row}, {col_off};");
                    emit!(
                        self,
                        "{guard}ld.shared.v2.u32 {{{}, {}}}, [{addr}];",
                        registers[2 * half],
                        registers[2 * half + 1]
                    );
                }
            }
        }
        let static_aligned = self.plan.aligned_16.contains(&self.current_index);
        self.wide_loads(&wide, followed, static_aligned);
        for (upper, row, registers) in halves {
            let (not, h) = (if upper { "" } else { "!" }, self.lane(Lane::Has(16)));
            emit!(
                self,
                "@{not}{h} ld.shared.v4.u32 {{{}}}, [{row}];",
                registers.join(", ")
            );
        }
        Ok(())
    }

    pub(super) fn movmatrix(&mut self, d: &str, a: &str) {
        let low = self.shuffle(a, Lane::Transposed(false));
        let high = self.shuffle(a, Lane::Transposed(true));
        let mask = self.lane(Lane::TransposedMask);
        self.written(d);
        emit!(self, "prmt.b32 {d}, {low}, {high}, {mask};");
    }

    /// `cp.async`: the copy is made where the program starts it, which is one of the orders the
    /// program must accept (it may not read the destination, nor change the source, before it has
    /// waited for the copy). Like the instruction, the loads and stores need addresses that are
    /// multiples of `size`.
    ///
    /// `amount` bytes of the source are copied and the rest of the destination is zeroed. The two
    /// cases compilers produce, all or nothing, take one predicated load; so does an amount in a
    /// register that can only hold one of two numbers, each of them nothing or all (`Plan::choices`:
    /// Triton's `selp.b32 %r, 16, 0, %p`). Any other amount goes through a byte loop behind a
    /// branch. A false outer guard leaves both source and destination untouched.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn copy(
        &mut self,
        guard: &str,
        size: u32,
        cg: bool,
        to: (&str, u32),
        from: (&str, u32),
        amount: Option<&str>,
        followed: bool,
    ) -> Result<(), Unsupported> {
        let constant = amount.and_then(integer);
        let is_zero_const = amount.is_some() && constant == Some(0);
        let is_pred_ignore = amount.is_some_and(|ig| self.declarations.width(ig) == Some(1));
        let is_choice_all_or_zero = amount.is_some_and(|am| {
            self.plan
                .choices
                .get(am)
                .is_some_and(|values| values.iter().all(|&value| value == 0 || value == size))
        });
        let is_batchable =
            amount.is_none() || constant == Some(size) || is_pred_ignore || is_choice_all_or_zero;

        if !is_batchable && !is_zero_const {
            if let Some(am) = amount
                && constant.is_none()
                && self.declarations.width(am) != Some(32)
            {
                return Err(Unsupported(format!("cp.async: amount {am} not recognised")));
            }
        }
        if !self.pending_cp_stores.is_empty() && (!is_batchable || self.pending_cp_kind != Some((size, cg))) {
            self.flush_pending_cp_stores();
        }

        let words: Vec<String> = (0..size / 4).map(|_| self.fresh()).collect();
        let (shape, list) = match words.len() {
            1 => (String::new(), words[0].clone()),
            n => (format!(".v{n}"), format!("{{{}}}", words.join(", "))),
        };
        let cache = if cg { ".cg" } else { "" };
        let load = format!("ld.global{cache}{shape}.u32 {list}, [{}+{}];", from.0, from.1);
        let store = format!("st.shared{shape}.u32 [{}+{}], {list};", to.0, to.1);
        let zero = |body: &mut Self| {
            for word in &words {
                emit!(body, "mov.b32 {word}, 0;");
            }
        };
        match amount {
            None => emit!(self, "{guard}{load}"),
            Some(_) if constant == Some(size) => emit!(self, "{guard}{load}"),
            Some(_) if is_zero_const => {
                zero(self);
                emit!(self, "{guard}{store}");
                return Ok(());
            }
            Some(ignore) if is_pred_ignore => {
                zero(self);
                if guard.is_empty() {
                    emit!(self, "@!{ignore} {load}");
                } else {
                    self.scratch_predicate = true;
                    emit!(self, "mov.pred %vf_n, 0;");
                    emit!(self, "{guard}not.pred %vf_n, {ignore};");
                    emit!(self, "@%vf_n {load}");
                }
            }
            Some(amount) if is_choice_all_or_zero => {
                // Nothing or all, whichever of the two it is: no part of the source to copy.
                zero(self);
                self.scratch_predicate = true;
                if !guard.is_empty() {
                    emit!(self, "mov.pred %vf_n, 0;");
                }
                emit!(self, "{guard}setp.eq.u32 %vf_n, {amount}, {size};");
                emit!(self, "@%vf_n {load}");
            }
            Some(amount) => {
                let amount = match constant {
                    Some(constant) => {
                        let register = self.fresh();
                        emit!(self, "mov.b32 {register}, {constant};");
                        register
                    }
                    None if self.declarations.width(amount) == Some(32) => amount.to_string(),
                    None => unreachable!("checked above"),
                };
                let done = format!("$vf_c{}", self.partial_copies);
                self.partial_copies += 1;
                // Disabled lanes skip the zero fill, the full load and the partial byte loop.
                if let Some(predicate) = guard.trim().strip_prefix('@') {
                    let inverse = predicate
                        .strip_prefix('!')
                        .map_or_else(|| format!("!{predicate}"), str::to_owned);
                    emit!(self, "@{inverse} bra {done};");
                }
                zero(self);
                emit!(self, "setp.eq.u32 %vf_n, {amount}, {size};");
                emit!(self, "@%vf_n {load}");
                emit!(self, "{store}");
                // Neither nothing nor everything: 0 < amount < size.
                let [less, byte]: [String; 2] = self.fresh_n();
                emit!(self, "sub.u32 {less}, {amount}, 1;");
                emit!(self, "setp.lt.u32 %vf_n, {less}, {};", size - 1);
                emit!(self, "@!%vf_n bra {done};");
                for at in 0..size - 1 {
                    emit!(self, "setp.gt.u32 %vf_n, {amount}, {at};");
                    emit!(self, "@%vf_n ld.global{cache}.u8 {byte}, [{}+{}];", from.0, from.1 + at);
                    emit!(self, "@%vf_n st.shared.u8 [{}+{}], {byte};", to.0, to.1 + at);
                }
                let _ = write!(self.out, "\n{done}:");
                self.shuffles = 0;
                if !followed {
                    // Something for the label to stand on when the copy ends its block.
                    let unused = self.fresh();
                    emit!(self, "mov.b32 {unused}, 0;");
                }
                return Ok(());
            }
        }
        let guard_reg = scan::names(guard).next().map(str::to_owned);
        self.pending_cp_kind = Some((size, cg));
        self.pending_cp_stores.push(super::body::PendingCpStore {
            guard: guard.to_string(),
            guard_reg,
            shape,
            to_base: to.0.to_string(),
            to_off: to.1,
            list,
        });
        if self.pending_cp_stores.len() >= 4 {
            self.flush_pending_cp_stores();
        }
        Ok(())
    }

    /// `cvt.rn.f16x2.f32 d, a, b`.
    pub(super) fn pack(&mut self, rounding: &str, d: &str, a: &str, b: &str) {
        let [upper, lower] = [self.fresh_half(), self.fresh_half()];
        emit!(self, "cvt.{rounding}.f16.f32 {upper}, {a};");
        emit!(self, "cvt.{rounding}.f16.f32 {lower}, {b};");
        self.written(d);
        emit!(self, "mov.b32 {d}, {{{lower}, {upper}}};");
    }

    /// `min.NaN.f32` or `max.NaN.f32`: the result of `plain`, or a NaN if an input is one (the manual
    /// leaves the single-precision NaN an instruction returns unspecified).
    pub(super) fn bound(&mut self, plain: &str, d: &str, a: &str, b: &str) {
        let result = self.fresh();
        self.scratch_predicate = true;
        emit!(self, "{plain} {result}, {a}, {b};");
        emit!(self, "setp.nan.f32 %vf_n, {a}, {b};");
        self.written(d);
        emit!(self, "selp.f32 {d}, 0f7FFFFFFF, {result}, %vf_n;");
    }

    /// A statement that goes away. Something stays in its place when no instruction follows it in its
    /// block, in case a label stands before it.
    pub(super) fn nothing(&mut self, followed: bool) {
        if !followed {
            let unused = self.fresh();
            emit!(self, "mov.b32 {unused}, 0;");
        }
    }

    /// The bits of the bf16 nearest to the f32 `a` (`rounding` is `rn` or `rz`), in the upper
    /// 16 bits of a fresh 32-bit register (`0x7fff0000` for a NaN; low 16 bits unspecified).
    pub(super) fn bf16_upper(&mut self, rounding: &str, a: &str) -> String {
        let bits = self.fresh();
        self.scratch_predicate = true;
        emit!(self, "mov.b32 {bits}, {a};");
        if rounding == "rn" {
            let odd = self.fresh();
            // To nearest, ties to even: add 0x7fff and the lowest bit that stays.
            emit!(self, "shr.u32 {odd}, {bits}, 16;");
            emit!(self, "and.b32 {odd}, {odd}, 1;");
            emit!(self, "add.u32 {odd}, {odd}, 32767;");
            emit!(self, "add.u32 {bits}, {bits}, {odd};");
        }
        emit!(self, "setp.nan.f32 %vf_n, {a}, {a};");
        emit!(self, "selp.b32 {bits}, 0x7fff0000, {bits}, %vf_n;");
        bits
    }

    /// The bits of the bf16 nearest to the f32 `a` (`rounding` is `rn` or `rz`), in the low
    /// 16 bits of a fresh 32-bit register: the upper half of the f32, rounded on the lower half;
    /// `0x7fff` for a NaN.
    pub(super) fn bf16(&mut self, rounding: &str, a: &str) -> String {
        let bits = self.bf16_upper(rounding, a);
        emit!(self, "shr.u32 {bits}, {bits}, 16;");
        bits
    }

    /// A bf16 value widened to f32 exactly: the 16-bit register as the upper half of a 32-bit word.
    pub(super) fn bf16_to_f32(&mut self, a: &str) -> String {
        let f = self.fresh();
        emit!(self, "cvt.u32.u16 {f}, {a};");
        emit!(self, "shl.b32 {f}, {f}, 16;");
        f
    }

    /// Two bf16 elements of a 32-bit register widened to f32 exactly. Returns (upper, lower).
    pub(super) fn bf16x2_to_f32(&mut self, a: &str) -> (String, String) {
        let [upper, lower]: [String; 2] = self.fresh_n();
        emit!(self, "and.b32 {upper}, {a}, 0xffff0000;");
        emit!(self, "shl.b32 {lower}, {a}, 16;");
        (upper, lower)
    }

    /// `atom.add.noftz.bf16 d, [a], b`, `red.add.noftz.bf16 [a], b`, and their `bf16x2` forms
    /// (`pair`): the sum is not something Volta adds in memory, so the thread reads the word, adds,
    /// and writes the sum back if the word is still what it read (`atom.cas`), again until it is.
    /// When `d` is `Some`, it gets what the word held before the sum that went in. `addr` is the
    /// memory operand with its brackets, `space` the address space qualifier, `sem` and `scope` the
    /// memory ordering and scope qualifiers of the instruction (each with its dot, or empty), which
    /// the compare-and-swap that writes takes over. Under a guard the whole loop is jumped over: it
    /// writes memory.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn atomic_add_bf16(
        &mut self,
        guard: &str,
        pair: bool,
        space: &str,
        sem: &str,
        scope: &str,
        d: Option<&str>,
        addr: &str,
        b: &str,
        followed: bool,
    ) {
        let n = self.atomic_loops;
        self.atomic_loops += 1;
        self.scratch_predicate = true;
        let predicate = guard.trim().strip_prefix('@');
        if let Some(predicate) = predicate {
            let inverse = match predicate.strip_prefix('!') {
                Some(plain) => format!("@{plain}"),
                None => format!("@!{predicate}"),
            };
            emit!(self, "{inverse} bra $vf_as{n};");
        }
        // The sem and scope go on the atom.cas that is the actual read-modify-write, in the
        // position the PTX grammar requires: atom{.sem}{.scope}{.space}.cas.bN.
        let cas_qualifiers = format!("{sem}{scope}{space}");
        if pair {
            // The pair is one word of 32 bits and the addition one operation on it, as on the GPUs
            // that have the instruction: each thread is given the two halves the word held at one
            // moment. NVIDIA's compiler does the same for the pairs of halves that this GPU has
            // (`atom.add.noftz.f16x2` is a compare-and-swap of the word in a loop, `ATOMS.CAST.SPIN`).
            // Two loops, one for each half, were tried on 2026-11-17 for the sake of 16-bit accesses
            // of other threads: a thread then gets halves of two moments.
            let [seen, sum, now, upper_b, lower_b, upper, lower]: [String; 7] = self.fresh_n();
            emit!(self, "and.b32 {upper_b}, {b}, 0xffff0000;");
            emit!(self, "shl.b32 {lower_b}, {b}, 16;");
            emit!(self, "ld{space}.b32 {seen}, {addr};");
            let _ = write!(self.out, "\n$vf_at{n}:");
            emit!(self, "and.b32 {upper}, {seen}, 0xffff0000;");
            emit!(self, "shl.b32 {lower}, {seen}, 16;");
            emit!(self, "add.rn.f32 {upper}, {upper}, {upper_b};");
            emit!(self, "add.rn.f32 {lower}, {lower}, {lower_b};");
            let upper = self.bf16_upper("rn", &upper);
            let lower = self.bf16_upper("rn", &lower);
            emit!(self, "prmt.b32 {sum}, {lower}, {upper}, 0x7632;");
            emit!(self, "atom{cas_qualifiers}.cas.b32 {now}, {addr}, {seen}, {sum};");
            emit!(self, "setp.ne.b32 %vf_n, {now}, {seen};");
            emit!(self, "mov.b32 {seen}, {now};");
            emit!(self, "@%vf_n bra $vf_at{n};");
            if let Some(d) = d {
                self.written(d);
                emit!(self, "mov.b32 {d}, {now};");
            }
        } else {
            let [wide_b, wide, sum]: [String; 3] = self.fresh_n();
            let [seen, new, now]: [String; 3] = [self.fresh_half(), self.fresh_half(), self.fresh_half()];
            emit!(self, "cvt.u32.u16 {wide_b}, {b};");
            emit!(self, "shl.b32 {wide_b}, {wide_b}, 16;");
            emit!(self, "ld{space}.b16 {seen}, {addr};");
            let _ = write!(self.out, "\n$vf_at{n}:");
            emit!(self, "cvt.u32.u16 {wide}, {seen};");
            emit!(self, "shl.b32 {wide}, {wide}, 16;");
            emit!(self, "add.rn.f32 {sum}, {wide}, {wide_b};");
            let bits = self.bf16("rn", &sum);
            emit!(self, "cvt.u16.u32 {new}, {bits};");
            emit!(self, "atom{cas_qualifiers}.cas.b16 {now}, {addr}, {seen}, {new};");
            emit!(self, "setp.ne.b16 %vf_n, {now}, {seen};");
            emit!(self, "mov.b16 {seen}, {now};");
            emit!(self, "@%vf_n bra $vf_at{n};");
            if let Some(d) = d {
                self.written(d);
                emit!(self, "mov.b16 {d}, {now};");
            }
        }
        if predicate.is_some() {
            let _ = write!(self.out, "\n$vf_as{n}:");
            self.shuffles = 0;
            self.nothing(followed);
        }
    }

    /// The f32 that an exact result rounds to when the rounding is to odd, from that result rounded
    /// down (`down`) and up (`up`): equal when the result is an f32, neighbours otherwise, and then
    /// the one whose last bit is set. Rounding this to fewer bits gives what rounding the exact result
    /// would (a first rounding to nearest could land on a halfway point of the narrower format, and
    /// the second would then not know on which side the result was).
    pub(super) fn odd(&mut self, down: &str, up: &str) -> String {
        let [last, result]: [String; 2] = self.fresh_n();
        self.scratch_predicate = true;
        emit!(self, "and.b32 {last}, {down}, 1;");
        emit!(self, "setp.ne.b32 %vf_n, {last}, 0;");
        emit!(self, "selp.b32 {result}, {down}, {up}, %vf_n;");
        result
    }
}
