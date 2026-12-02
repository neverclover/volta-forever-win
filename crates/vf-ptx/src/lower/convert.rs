//! Type conversions and element-wise sums: gathering operands from other lanes, the sums
//! that each thread computes for bf16, tf32 and f64 products, and the decoding and encoding
//! of FP8 (e4m3, e5m2), E2M1 and UE8M0 values.

use std::fmt::Write as _;

use super::Unsupported;
use super::body::Body;
use super::lane::Lane;
use super::plan::not_loaded;
use super::types::{ByteElement, Element, Form, Fp8};

impl<'a> Body<'a> {
    /// The row of A and the columns of B for one integer `mma.m8n8k16` sub-product.
    pub(super) fn byte_operands(&mut self, a: &str, b: &str) -> Result<(Vec<String>, Vec<String>), Unsupported> {
        let a_canon = self.plan.origin_reg(a).to_string();
        let row = if self.plan.row.contains(a_canon.as_str()) {
            if let Some(&(group, matrix)) = self.plan.multi_ld.get(a_canon.as_str()) {
                // Multi-def (loop-carried) A operand: load the 16-byte row once per basic block
                // via `ld.shared.v4.u32` (non-volatile so ptxas can schedule prefetched global
                // loads freely around it) and cache in `Form::Row` across B columns.
                if let Some(found) = self.recall(Form::Row, &[a_canon.as_str()]) {
                    found
                } else {
                    let start = self.multi_start_slot(group);
                    let addr = self.shuffle(&start, Lane::RowOf(matrix));
                    let row: [String; 4] = self.fresh_n();
                    emit!(self, "ld.shared.v2.u32 {{{}, {}}}, [{addr}];", row[0], row[1]);
                    emit!(self, "ld.shared.v2.u32 {{{}, {}}}, [{addr}+8];", row[2], row[3]);
                    self.remember(Form::Row, &[a_canon.as_str()], &row);
                    row.to_vec()
                }
            } else {
                // The row of the thread's group, from where the `ldmatrix` found it. Volatile: the
                // compiler must not keep the four registers from one product to the next.
                let address = self.row_at.get(&a_canon).cloned().ok_or_else(|| not_loaded(a))?;
                let row: [String; 4] = self.fresh_n();
                emit!(self, "ld.volatile.shared.v4.u32 {{{}}}, [{address}];", row.join(", "));
                row.to_vec()
            }
        } else {
            self.gathered(Form::Row, a, false)
        };
        let b_canon = self.plan.origin_reg(b).to_string();
        let columns = if self.plan.col_pair.contains(b_canon.as_str()) {
            // Columns 2*thread and 2*thread+1 of B, each 16 contiguous bytes from shared memory,
            // cached in Form::ColumnPair so adjacent m16n8k16/m16n8k32 halves reuse them.
            if let Some(found) = self.recall(Form::ColumnPair, &[b_canon.as_str()]) {
                found
            } else {
                let c0: [String; 4] = self.fresh_n();
                let c1: [String; 4] = self.fresh_n();
                if let Some(&(group, matrix)) = self.plan.multi_ld.get(b_canon.as_str()) {
                    let start = self.multi_start_slot(group);
                    let col0 = self.shuffle(&start, Lane::ColumnOf(2 * matrix));
                    let col1 = self.shuffle(&start, Lane::ColumnOf(2 * matrix + 1));
                    emit!(self, "ld.shared.v2.u32 {{{}, {}}}, [{col0}];", c0[0], c0[1]);
                    emit!(self, "ld.shared.v2.u32 {{{}, {}}}, [{col0}+8];", c0[2], c0[3]);
                    emit!(self, "ld.shared.v2.u32 {{{}, {}}}, [{col1}];", c1[0], c1[1]);
                    emit!(self, "ld.shared.v2.u32 {{{}, {}}}, [{col1}+8];", c1[2], c1[3]);
                } else {
                    let [col0, col1] = self.col_pair_at.get(&b_canon).cloned().ok_or_else(|| not_loaded(b))?;
                    if !self.plan.multi_ld.is_empty() {
                        // In double-buffered high-register-pressure integer GEMMs, 2-register-aligned
                        // `v2` loads avoid 4-register alignment fragmentation and mainloop spill stores.
                        emit!(self, "ld.shared.v2.u32 {{{}, {}}}, [{col0}];", c0[0], c0[1]);
                        emit!(self, "ld.shared.v2.u32 {{{}, {}}}, [{col0}+8];", c0[2], c0[3]);
                        emit!(self, "ld.shared.v2.u32 {{{}, {}}}, [{col1}];", c1[0], c1[1]);
                        emit!(self, "ld.shared.v2.u32 {{{}, {}}}, [{col1}+8];", c1[2], c1[3]);
                    } else {
                        emit!(self, "ld.shared.v4.u32 {{{}}}, [{col0}];", c0.join(", "));
                        emit!(self, "ld.shared.v4.u32 {{{}}}, [{col1}];", c1.join(", "));
                    }
                }
                let mut columns = Vec::with_capacity(8);
                columns.extend(c0);
                columns.extend(c1);
                self.remember(Form::ColumnPair, &[b_canon.as_str()], &columns);
                columns
            }
        } else {
            self.gathered(Form::ColumnPair, b, false)
        };
        Ok((row, columns))
    }

    /// The register `source` of other lanes: of the four threads of the group (`Form::Row`: with a
    /// register of A, the row of the group) or of the eight threads of the groups `2 * thread` and
    /// `2 * thread + 1` (`Form::ColumnPair`: with a register of B, the two columns of the results of
    /// the thread). `wide`: the register has 64 bits, and so have the gathered ones.
    pub(super) fn gathered(&mut self, form: Form, source: &str, wide: bool) -> Vec<String> {
        if let Some(found) = self.recall(form, &[source]) {
            return found;
        }
        let lanes: Vec<Lane> = match form {
            Form::Row => (0..4).map(Lane::InGroup).collect(),
            _ => (0..8).map(Lane::InPair).collect(),
        };
        let values: Vec<String> = if wide {
            let [low, high]: [String; 2] = self.fresh_n();
            emit!(self, "mov.b64 {{{low}, {high}}}, {source};");
            lanes
                .into_iter()
                .map(|lane| {
                    let (low, high) = (self.shuffle(&low, lane), self.shuffle(&high, lane));
                    let value = self.fresh_wide();
                    emit!(self, "mov.b64 {value}, {{{low}, {high}}};");
                    value
                })
                .collect()
        } else {
            lanes.into_iter().map(|lane| self.shuffle(source, lane)).collect()
        };
        self.remember(form, &[source], &values);
        values
    }

    /// A product whose sums each thread computes itself (`Tensor::Sums`). The thread of group g and
    /// number t holds the results of rows g (and g + 8) and columns 2t and 2t + 1. The rows of A are
    /// spread over the threads of its group, the columns of B over the threads of the groups 2t and
    /// 2t + 1, the same k in the same thread of each: the sum over k is a sum over the four threads,
    /// the registers and the elements of a register.
    ///
    /// The terms are added one after the other with `fma`, in the order of k, each sum rounded to
    /// nearest. The manual does not say how the hardware adds; an RTX 5090 keeps more bits than an
    /// f32 while it adds and cuts the result toward zero, so that on values whose sums are not
    /// exact about one result in six of a bf16 product differs from this one in its last bits
    /// (`docs/emulations.md`, "bf16"). What the hardware does with a tf32 operand it does say, by its results: the
    /// 13 low bits of the mantissa are dropped, whatever the value (a NaN with nothing else is an
    /// infinity), and so they are here.
    pub(super) fn mma_sums(&mut self, element: Element, d: &[&str], a: &[&str], b: &[&str], c: &[&str], followed: bool) {
        if element == Element::Bf16 {
            if self.options.bf16_fast_tc {
                self.mma_bf16_unpaired_fast(d, a, b, c);
                return;
            }
            if self.options.bf16_ptx_tc {
                self.mma_bf16_unpaired_tc(d, a, b, c, followed);
                return;
            }
        }
        self.mma_sums_scalar(element, d, a, b, c);
    }

    /// Unpaired BF16 `m16n8k16` / `m16n8k8` fast Tensor Core path (`Options::bf16_fast_tc`):
    /// clamps finite magnitudes > 65504 to +-65504, flushes BF16 subnormals < 2^-14 to +-0,
    /// preserves NaNs, and runs unconditionally on Volta FP16 Tensor Cores with zero `vote.sync`
    /// and zero scalar fallback code.
    fn mma_bf16_unpaired_fast(&mut self, d: &[&str], a: &[&str], b: &[&str], c: &[&str]) {
        let a_h: Vec<String> = a.iter().map(|&s| self.bf16_reg_to_f16x2_fast(s)).collect();
        let b_h: Vec<String> = b.iter().map(|&s| self.bf16_reg_to_f16x2_fast(s)).collect();
        let a_refs: Vec<&str> = a_h.iter().map(String::as_str).collect();
        let b_refs: Vec<&str> = b_h.iter().map(String::as_str).collect();
        self.mma_f32(d, &a_refs, &b_refs, c);
    }

    fn bf16_reg_to_f16x2_fast(&mut self, src: &str) -> String {
        if let Some(found) = self.recall(Form::Bf16Fast, &[src]) {
            return found[0].clone();
        }
        let dst = self.fresh();
        self.emit_bf16_to_f16x2_clamped(&dst, src);
        if self.bf16_fast_count < 32 {
            self.bf16_fast_count += 1;
            self.remember(Form::Bf16Fast, &[src], std::slice::from_ref(&dst));
        }
        dst
    }

    /// Unpaired BF16 `m16n8k16` / `m16n8k8` with warp-uniform FP16 Tensor Core fast path and exact
    /// out-of-line scalar `fma.rn.f32` fallback when any operand fails normal-FP16 representability.
    fn mma_bf16_unpaired_tc(&mut self, d: &[&str], a: &[&str], b: &[&str], c: &[&str], followed: bool) {
        let mut unique: Vec<&str> = Vec::with_capacity(a.len() + b.len());
        for &src in a.iter().chain(b) {
            if !unique.contains(&src) {
                unique.push(src);
            }
        }
        let id = self.bf16_guards;
        self.bf16_guards += 1;
        self.scratch_predicate = true;
        self.emit_bf16_tc_guard(&unique, id);

        let saved_remembered = self.remembered.clone();
        let saved_dependents = self.dependents.clone();

        // Fast path: convert each unique BF16x2 register once, then run Volta FP16 Tensor Cores.
        let mut conv: std::collections::HashMap<&str, String> = std::collections::HashMap::with_capacity(unique.len());
        let tmp = self.fresh();
        for &src in &unique {
            let h = self.fresh();
            self.emit_bf16_to_f16x2(&h, &tmp, src);
            conv.insert(src, h);
        }
        let a_h: Vec<String> = a.iter().map(|s| conv[s].clone()).collect();
        let b_h: Vec<String> = b.iter().map(|s| conv[s].clone()).collect();
        let a_refs: Vec<&str> = a_h.iter().map(String::as_str).collect();
        let b_refs: Vec<&str> = b_h.iter().map(String::as_str).collect();
        let mut acc: Vec<String> = c.iter().chain(c).map(|name| name.to_string()).collect();
        for (a_pair, &b_reg) in a_refs.chunks(2).zip(&b_refs) {
            acc = self.volta_pair::<8>("f32.f16.f16.f32", a_pair, b_reg, &acc).to_vec();
        }
        let odd = self.lane(Lane::Has(1));
        for (at, name) in d.iter().enumerate() {
            if *name != "_" {
                emit!(self, "selp.b32 {name}, {}, {}, {odd};", acc[4 + at], acc[at]);
            }
        }

        // Out-of-line slow path emitted at the end of the function so it never pollutes I-cache.
        self.with_cold(|body| {
            let _ = write!(body.out, "\n$vf_bfslow{id}:");
            body.mma_sums_scalar(Element::Bf16, d, a, b, c);
            emit!(body, "bra.uni $vf_bfdone{id};");
        });

        self.remembered = saved_remembered;
        self.dependents = saved_dependents;
        let _ = write!(self.out, "\n$vf_bfdone{id}:");
        self.shuffles = 0;
        for name in d {
            self.written(name);
        }
        self.nothing(followed);
    }

    /// Pure INT32 SIMD clamped/flushed conversion of a packed BF16x2 word `src` into `f16x2` `dst`:
    /// - `|bf16| < 2^-14` (`< 0x3880`, zero and BF16 subnormals) -> `+-0.0h`
    /// - `2^-14 <= |bf16| <= 65280` (`0x3880..=0x477f`) -> exact normal `f16`
    /// - `65536 <= |bf16| <= Inf` (`0x4780..=0x7f80`) -> clamped `+-65504.0h` (`0x7bff` / `0xfbff`)
    /// - `NaN` (`|bf16| >= 0x7f81`) -> quiet `NaN` (`0x7fff` / `0xffff`)
    pub(super) fn emit_bf16_to_f16x2_clamped(&mut self, dst: &str, src: &str) {
        let [abs, ge, gt, nrm, res, nan]: [String; 6] = self.fresh_n();
        emit!(self, "and.b32 {abs}, {src}, 0x7fff7fff;");
        emit!(self, "add.u32 {ge}, {abs}, 0x47804780;");
        emit!(self, "prmt.b32 {ge}, {ge}, 0, 0xbb99;");
        emit!(self, "add.u32 {gt}, {abs}, 0x38803880;");
        emit!(self, "prmt.b32 {gt}, {gt}, 0, 0xbb99;");
        emit!(self, "shl.b32 {nrm}, {abs}, 3;");
        emit!(self, "and.b32 {nrm}, {nrm}, 0x3ff83ff8;");
        emit!(self, "lop3.b32 {nrm}, {nrm}, {abs}, 0x40004000, 0xf8;");
        emit!(self, "lop3.b32 {res}, {nrm}, {ge}, {gt}, 0x40;");
        emit!(self, "lop3.b32 {res}, {res}, {gt}, 0x7bff7bff, 0xf8;");
        emit!(self, "add.u32 {nan}, {abs}, 0x007f007f;");
        emit!(self, "shr.u32 {nan}, {nan}, 5;");
        emit!(self, "lop3.b32 {res}, {res}, {nan}, 0x04000400, 0xf8;");
        emit!(self, "lop3.b32 {dst}, {res}, {src}, 0x80008000, 0xf8;");
    }

    /// Emit the warp-uniform guard checking that every packed BF16 word in `words` is either
    /// signed zero or converts to a normal FP16 (`|bf16| in 0x3880..=0x477f`). Branches to
    /// `$vf_bfslow{id}` if any lane fails.
    pub(super) fn emit_bf16_tc_guard(&mut self, words: &[&str], id: u32) {
        let [abs, nz, ge, le, ok, any]: [String; 6] = self.fresh_n();
        self.scratch_predicate = true;
        emit!(self, "mov.b32 {any}, 0;");
        for &src in words {
            emit!(self, "and.b32 {abs}, {src}, 0x7fff7fff;");
            emit!(self, "add.u32 {nz}, {abs}, 0x7fff7fff;");
            emit!(self, "add.u32 {ge}, {abs}, 0x47804780;");
            emit!(self, "sub.u32 {le}, 0xc77fc77f, {abs};");
            emit!(self, "lop3.b32 {ok}, {ge}, {le}, {nz}, 0x2a;");
            emit!(self, "or.b32 {any}, {any}, {ok};");
        }
        emit!(self, "and.b32 {any}, {any}, 0x80008000;");
        emit!(self, "setp.ne.u32 %vf_n, {any}, 0;");
        emit!(self, "vote.sync.any.pred %vf_n, %vf_n, -1;");
        emit!(self, "@%vf_n bra.uni $vf_bfslow{id};");
    }

    /// Exact conversion of a guarded packed BF16 word (`|bf16| == 0 || in 0x3880..=0x477f`) to
    /// `f16x2` in 3 instructions.
    pub(super) fn emit_bf16_to_f16x2(&mut self, dst: &str, tmp: &str, src: &str) {
        emit!(self, "shl.b32 {tmp}, {src}, 3;");
        emit!(self, "and.b32 {tmp}, {tmp}, 0x3ff83ff8;");
        emit!(self, "lop3.b32 {dst}, {tmp}, {src}, 0xc000c000, 0xf8;");
    }

    pub(super) fn mma_sums_scalar(&mut self, element: Element, d: &[&str], a: &[&str], b: &[&str], c: &[&str]) {
        let wide = element == Element::F64;
        let (halves, kind) = (c.len() / 2, if wide { "f64" } else { "f32" });
        let fresh = |body: &mut Self| if wide { body.fresh_wide() } else { body.fresh() };
        // Each sum starts from its accumulator; all are complete before a result is written, which
        // may be an operand.
        let sums: Vec<String> = (0..c.len()).map(|_| fresh(self)).collect();
        let operands = |body: &mut Self, registers: &[&str]| -> Vec<String> {
            let as_taken = |register: &&str| match element {
                Element::Tf32 => body.tf32(register),
                _ => register.to_string(),
            };
            registers.iter().map(as_taken).collect()
        };
        let (a, b) = (operands(self, a), operands(self, b));
        let mut started = false;
        for (block, b) in b.iter().enumerate() {
            let columns = self.gathered(Form::ColumnPair, b, wide);
            let rows: Vec<Vec<String>> = (0..halves)
                .map(|half| self.gathered(Form::Row, &a[halves * block + half], wide))
                .collect();
            for thread in 0..4 {
                // The elements of the registers that this thread of the group and of the two column
                // groups holds: of a row of A for each half, of B for each of the two columns.
                let of_a: Vec<Vec<String>> = rows.iter().map(|row| self.elements(element, &row[thread])).collect();
                let of_b: Vec<Vec<String>> = (0..2)
                    .map(|column| self.elements(element, &columns[4 * column + thread]))
                    .collect();
                for part in 0..of_b[0].len() {
                    for (half, of_a) in of_a.iter().enumerate() {
                        for (column, of_b) in of_b.iter().enumerate() {
                            let sum = &sums[2 * half + column];
                            let so_far = if started { sum.as_str() } else { c[2 * half + column] };
                            emit!(self, "fma.rn.{kind} {sum}, {}, {}, {so_far};", of_a[part], of_b[part]);
                        }
                    }
                    started = true;
                }
            }
            self.split();
        }
        for name in d {
            self.written(name);
        }
        for (name, sum) in d.iter().zip(&sums) {
            emit!(self, "mov.b{} {name}, {sum};", if wide { 64 } else { 32 });
        }
    }

    /// `register`, a tf32 operand, with the 13 low bits of its mantissa cleared, made once for the
    /// products that read the register.
    pub(super) fn tf32(&mut self, register: &str) -> String {
        if let Some(found) = self.recall(Form::Tf32, &[register]) {
            return found[0].clone();
        }
        let kept = self.fresh();
        emit!(self, "and.b32 {kept}, {register}, 0xffffe000;");
        self.remember(Form::Tf32, &[register], std::slice::from_ref(&kept));
        kept
    }

    /// The elements of `register` as `fma` takes them: itself, or the two bf16 it holds as f32 (a bf16
    /// is the upper half of an f32), made once for the products of a block that read the register.
    pub(super) fn elements(&mut self, element: Element, register: &str) -> Vec<String> {
        if element != Element::Bf16 {
            return vec![register.to_string()];
        }
        if let Some(found) = self.recall(Form::Bf16, &[register]) {
            return found;
        }
        let both: [String; 2] = self.fresh_n();
        emit!(self, "shl.b32 {}, {register}, 16;", both[0]);
        emit!(self, "and.b32 {}, {register}, 0xffff0000;", both[1]);
        self.remember(Form::Bf16, &[register], &both);
        both.to_vec()
    }

    /// Convert four packed `s8` or `u8` bytes in `word` to two exact `f16x2` registers `[lo, hi]`:
    /// bytes 0-1 in `lo`, bytes 2-3 in `hi`.
    ///
    /// Every `s8` (`-128..=127`) and `u8` (`0..=255`) is exact in binary16:
    /// - For `u8`: `0x6400 | u` is exact binary16 `1024.0 + u`; adding `-1024.0h` (`0xe400`) yields `u`.
    /// - For `s8`: `t = x ^ 0x80808080` maps `v` to `u = v + 128` in `0..=255`; `0x6400 | u` is
    ///   `1152.0 + v`; adding `-1152.0h` (`0xe480`) yields `v`.
    pub(super) fn int8_word_to_f16x2(
        &mut self,
        signed: bool,
        word: &str,
        shared_c64: Option<&str>,
        shared_bias: Option<&str>,
    ) -> [String; 2] {
        let [lo, hi]: [String; 2] = self.fresh_n();
        let owned_c64;
        let c64 = match shared_c64 {
            Some(c) => c,
            None => {
                owned_c64 = self.fresh();
                emit!(self, "mov.b32 {owned_c64}, 0x64;");
                &owned_c64
            }
        };
        let owned_bias;
        let bias = match shared_bias {
            Some(b) => b,
            None => {
                owned_bias = self.fresh();
                let imm = if signed { "0xe480e480" } else { "0xe400e400" };
                emit!(self, "mov.b32 {owned_bias}, {imm};");
                &owned_bias
            }
        };
        if signed {
            let t = self.fresh();
            emit!(self, "xor.b32 {t}, {word}, 0x80808080;");
            emit!(self, "prmt.b32 {lo}, {t}, {c64}, 0x4140;");
            emit!(self, "prmt.b32 {hi}, {t}, {c64}, 0x4342;");
        } else {
            emit!(self, "prmt.b32 {lo}, {word}, {c64}, 0x4140;");
            emit!(self, "prmt.b32 {hi}, {word}, {c64}, 0x4342;");
        }
        emit!(self, "add.rn.f16x2 {lo}, {lo}, {bias};");
        emit!(self, "add.rn.f16x2 {hi}, {hi}, {bias};");
        [lo, hi]
    }

    /// The four `s8` or `u8` bytes of `register` as halves, cached in `Form::S8` / `Form::U8`.
    pub(super) fn int8_halves(&mut self, signed: bool, register: &str) -> Vec<String> {
        let form = if signed { Form::S8 } else { Form::U8 };
        if let Some(found) = self.recall(form, &[register]) {
            return found;
        }
        let halves = self.int8_word_to_f16x2(signed, register, None, None).to_vec();
        self.remember(form, &[register], &halves);
        halves
    }

    /// Convert one packed 4-byte word (`s8`, `u8`, `e4m3`, or `e5m2`) into two exact `f16x2` regs.
    pub(super) fn byte_word_to_f16x2(
        &mut self,
        elem: ByteElement,
        word: &str,
        shared_c64: Option<&str>,
        shared_const: Option<&str>,
    ) -> [String; 2] {
        match elem {
            ByteElement::S8 => self.int8_word_to_f16x2(true, word, shared_c64, shared_const),
            ByteElement::U8 => self.int8_word_to_f16x2(false, word, shared_c64, shared_const),
            ByteElement::E4m3 => [
                self.fp8_pair_selected(Fp8::E4m3, word, "0x1404", shared_const),
                self.fp8_pair_selected(Fp8::E4m3, word, "0x3424", shared_const),
            ],
            ByteElement::E5m2 => [
                self.fp8_pair_selected(Fp8::E5m2, word, "0x1404", None),
                self.fp8_pair_selected(Fp8::E5m2, word, "0x3424", None),
            ],
        }
    }

    /// Allocate shared conversion constants for `elem` once before converting multiple words.
    pub(super) fn byte_elem_consts(&mut self, elem: ByteElement) -> (Option<String>, Option<String>) {
        match elem {
            ByteElement::S8 => {
                let [c64, bias]: [String; 2] = self.fresh_n();
                emit!(self, "mov.b32 {c64}, 0x64;");
                emit!(self, "mov.b32 {bias}, 0xe480e480;");
                (Some(c64), Some(bias))
            }
            ByteElement::U8 => {
                let [c64, bias]: [String; 2] = self.fresh_n();
                emit!(self, "mov.b32 {c64}, 0x64;");
                emit!(self, "mov.b32 {bias}, 0xe400e400;");
                (Some(c64), Some(bias))
            }
            ByteElement::E4m3 => {
                let scale = self.fresh();
                emit!(self, "mov.b32 {scale}, 0x5c005c00;");
                (None, Some(scale))
            }
            ByteElement::E5m2 => (None, None),
        }
    }

    /// Convert a slice of packed 4-byte words (`words`) into `2 * words.len()` `f16x2` registers,
    /// sharing conversion constants across all words.
    pub(super) fn byte_words_to_f16x2(&mut self, elem: ByteElement, words: &[String]) -> Vec<String> {
        let (c64, cconst) = self.byte_elem_consts(elem);
        let mut out = Vec::with_capacity(words.len() * 2);
        for word in words {
            let [lo, hi] = self.byte_word_to_f16x2(elem, word, c64.as_deref(), cconst.as_deref());
            out.push(lo);
            out.push(hi);
        }
        out
    }

    /// The four FP8 bytes of `register` as halves, exactly: bytes 0 and 1 in one register, bytes 2
    /// and 3 in another.
    pub(super) fn fp8_halves(&mut self, kind: Fp8, register: &str) -> Vec<String> {
        if let Some(found) = self.recall(kind.form(), &[register]) {
            return found;
        }
        let halves = if kind == Fp8::E5m2 {
            vec![
                self.fp8_pair_selected(kind, register, "0x1404", None),
                self.fp8_pair_selected(kind, register, "0x3424", None),
            ]
        } else {
            let scale = self.fresh();
            emit!(self, "mov.b32 {scale}, 0x5c005c00;");
            vec![
                self.fp8_pair_selected(kind, register, "0x1404", Some(&scale)),
                self.fp8_pair_selected(kind, register, "0x3424", Some(&scale)),
            ]
        };
        self.remember(kind.form(), &[register], &halves);
        halves
    }

    /// The two FP8 bytes in the low 16 bits of `pair` as two halves, exactly: the lower byte in the
    /// lower half.
    pub(super) fn fp8_pair(&mut self, kind: Fp8, pair: &str) -> String {
        self.fp8_pair_selected(kind, pair, "0x1404", None)
    }

    /// Two FP8 bytes selected from `source` by `selector` (`0x1404` for bytes 0-1, `0x3424` for
    /// bytes 2-3) decoded into an `f16x2` register.
    fn fp8_pair_selected(&mut self, kind: Fp8, source: &str, selector: &str, shared_scale: Option<&str>) -> String {
        let halves = self.fresh();
        if kind == Fp8::E5m2 {
            // The byte is the upper byte of the half it equals: each selected byte goes to the
            // high byte of its half, with zero in the low byte (`PRMT`).
            emit!(self, "prmt.b32 {halves}, {source}, 0, {selector};");
            return halves;
        }
        // Place each byte in the high byte of its 16-bit half (`s_eeee_mmm_00000000`).
        // Shifting right by 1 moves the 7 magnitude bits to bits 13..7 with zero cross-lane bleed
        // (bit 16 is zero). Combining the sign bit at bit 15 gives the f16 value divided by 256,
        // subnormals included; multiplying by 256 (`0x5c005c00`) yields the exact f16 value.
        let [u, shifted, rest, placed, nan]: [String; 5] = self.fresh_n();
        emit!(self, "prmt.b32 {u}, {source}, 0, {selector};");
        emit!(self, "shr.u32 {shifted}, {u}, 1;");
        emit!(self, "and.b32 {rest}, {shifted}, 0x3f803f80;");
        emit!(self, "lop3.b32 {placed}, {rest}, {u}, 0x80008000, 0xf8;");
        let owned_scale;
        let scale = match shared_scale {
            Some(s) => s,
            None => {
                owned_scale = self.fresh();
                emit!(self, "mov.b32 {owned_scale}, 0x5c005c00;");
                &owned_scale
            }
        };
        emit!(self, "mul.rn.f16x2 {halves}, {placed}, {scale};");
        // Byte 0x7f/0xff (`rest == 0x3f80`) multiplied by 256 produces 0x5f80/0xdf80 (+-480.0h).
        // Setting bit 13 (`0x2000`) turns 0x5f80/0xdf80 into 0x7f80/0xff80 (quiet NaN of same sign).
        // `rest + 0x0080` sets bit 14 iff `rest == 0x3f80`, with zero carry across lanes.
        emit!(self, "add.u32 {nan}, {rest}, 0x00800080;");
        emit!(self, "shr.u32 {nan}, {nan}, 1;");
        emit!(self, "lop3.b32 {halves}, {halves}, {nan}, 0x20002000, 0xf8;");
        halves
    }

    /// The FP8 byte for the f32 `value` with rounding `rn` (ties to even) or `rz` (toward zero),
    /// saturating finite magnitudes (`.satfinite`), and optional `.relu` (clamping negative
    /// non-NaN inputs, including `-0.0` and `-Inf`, to `+0.0`). A NaN gives the format's NaN byte.
    pub(super) fn fp8_byte(&mut self, kind: Fp8, rounding: &str, relu: bool, value: &str) -> String {
        // The largest finite value, the low bits of the half that the byte does not have, and the
        // scale of the half.
        let (largest, low, scale) = match kind {
            Fp8::E4m3 => ("0f43E00000", 7, Some("0f3B800000")),
            Fp8::E5m2 => ("0f47600000", 8, None),
        };
        let (size, bits, byte, sign, nan, rn_scratch) = if rounding == "rz" {
            let [size, bits, byte, sign, nan]: [String; 5] = self.fresh_n();
            (size, bits, byte, sign, nan, None)
        } else {
            let [size, back, bits, sticky, odd, byte, sign, nan]: [String; 8] = self.fresh_n();
            (size, bits, byte, sign, nan, Some([back, sticky, odd]))
        };
        let half = self.fresh_half();
        self.scratch_predicate = true;
        emit!(self, "abs.f32 {size}, {value};");
        // `min` returns the other operand for a NaN, which is dealt with at the end.
        emit!(self, "min.f32 {size}, {size}, {largest};");
        if let Some(scale) = scale {
            emit!(self, "mul.f32 {size}, {size}, {scale};");
        }
        emit!(self, "cvt.rz.f16.f32 {half}, {size};");
        if let Some([back, sticky, odd]) = rn_scratch {
            emit!(self, "cvt.f32.f16 {back}, {half};");
            emit!(self, "setp.neu.f32 %vf_n, {back}, {size};");
            emit!(self, "selp.b32 {sticky}, 1, 0, %vf_n;");
            emit!(self, "cvt.u32.u16 {bits}, {half};");
            // To nearest, ties to even, on the low bits and the bit below them.
            emit!(self, "shr.u32 {odd}, {bits}, {low};");
            emit!(self, "and.b32 {odd}, {odd}, 1;");
            emit!(self, "shl.b32 {bits}, {bits}, 1;");
            emit!(self, "or.b32 {bits}, {bits}, {sticky};");
            emit!(self, "add.u32 {bits}, {bits}, {};", (1 << low) - 1);
            emit!(self, "add.u32 {bits}, {bits}, {odd};");
            emit!(self, "shr.u32 {byte}, {bits}, {};", low + 1);
        } else {
            // Two-step truncation (f32 -> f16 -> fp8) is exact because fp8 is a subset of f16.
            emit!(self, "cvt.u32.u16 {bits}, {half};");
            emit!(self, "shr.u32 {byte}, {bits}, {low};");
        }
        emit!(self, "mov.b32 {sign}, {value};");
        emit!(self, "shr.u32 {sign}, {sign}, 31;");
        emit!(self, "shl.b32 {sign}, {sign}, 7;");
        if relu {
            emit!(self, "setp.ne.u32 %vf_n, {sign}, 0;");
            emit!(self, "selp.b32 {byte}, 0, {byte}, %vf_n;");
        } else {
            emit!(self, "or.b32 {byte}, {byte}, {sign};");
        }
        emit!(self, "or.b32 {nan}, {sign}, 0x7f;");
        emit!(self, "setp.nan.f32 %vf_n, {value}, {value};");
        emit!(self, "selp.b32 {byte}, {nan}, {byte}, %vf_n;");
        byte
    }

    /// Unpack 8 packed 4-bit integers (`s4` if `signed`, `u4` otherwise) from `register` into two
    /// 8-bit packed `.b32` registers `[even, odd]` (nibbles `{0, 2, 4, 6}` and `{1, 3, 5, 7}`),
    /// cached in `Form::S4` / `Form::U4`.
    ///
    /// For `s4`, sign-extension of each nibble `u in 0..16` into `s8` uses `s = u & 0x08080808` and
    /// `mad.lo.u32 dst, s, 30, u` (`0x08 * 30 = 0xf0 < 256`, zero cross-byte carry!).
    pub(super) fn unpack_nibbles(&mut self, signed: bool, register: &str) -> Vec<String> {
        let form = if signed { Form::S4 } else { Form::U4 };
        if let Some(found) = self.recall(form, &[register]) {
            return found;
        }
        let [even, odd]: [String; 2] = self.fresh_n();
        if signed {
            let [ue, se, uo, so]: [String; 4] = self.fresh_n();
            emit!(self, "and.b32 {ue}, {register}, 0x0f0f0f0f;");
            emit!(self, "and.b32 {se}, {ue}, 0x08080808;");
            emit!(self, "mad.lo.u32 {even}, {se}, 30, {ue};");
            emit!(self, "shr.u32 {uo}, {register}, 4;");
            emit!(self, "and.b32 {uo}, {uo}, 0x0f0f0f0f;");
            emit!(self, "and.b32 {so}, {uo}, 0x08080808;");
            emit!(self, "mad.lo.u32 {odd}, {so}, 30, {uo};");
        } else {
            emit!(self, "and.b32 {even}, {register}, 0x0f0f0f0f;");
            emit!(self, "shr.u32 {odd}, {register}, 4;");
            emit!(self, "and.b32 {odd}, {odd}, 0x0f0f0f0f;");
        }
        let pair = vec![even, odd];
        self.remember(form, &[register], &pair);
        pair
    }

    /// Two E2M1 values, the nibbles of the low byte of `a` (a `.b8` or wider register), as two
    /// halves in a fresh `.b32`: the lower nibble gives the lower half. Exact: every E2M1 value is
    /// a half.
    ///
    /// Every E2M1 magnitude `0..7` has low byte `0x00` and high byte in
    /// `{0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46}` (all with bit 7 clear), looked up by
    /// `prmt.b32` without `HMUL2`. Because generic `prmt` sign-extends bit 7 of the selected byte
    /// when selector bit 3 is set (`8..15`), `.relu` automatically clamps all negative nibbles
    /// (including `-0.0`) to `+0.0` (`0x0000`). Without `.relu`, the magnitudes are looked up on
    /// `bits & 0x77` and the sign bits are inserted via `prmt.b32` + `lop3.b32` (`tests/kernels/blackwell/ref/decode_e2m1{,_relu}.bin`).
    pub(super) fn e2m1_pair(&mut self, a: &str, relu: bool) -> String {
        let width = self.declarations.width(a).unwrap_or(16);
        let bits = if width >= 32 && crate::scan::register(a).is_some() {
            a.to_string()
        } else {
            let widened = self.fresh();
            let widen = if width <= 8 { "cvt.u32.u8" } else { "cvt.u32.u16" };
            emit!(self, "{widen} {widened}, {a};");
            widened
        };
        if relu {
            let [m, halves]: [String; 2] = self.fresh_n();
            emit!(self, "prmt.b32 {m}, 0x3E3C3800, 0x46444240, {bits};");
            emit!(self, "prmt.b32 {halves}, {m}, 0, 0x1404;");
            return halves;
        }
        let [mag, m, p, sign_even, signs, halves]: [String; 6] = self.fresh_n();
        emit!(self, "and.b32 {mag}, {bits}, 0x77;");
        emit!(self, "prmt.b32 {m}, 0x3E3C3800, 0x46444240, {mag};");
        emit!(self, "prmt.b32 {p}, {m}, 0, 0x1404;");
        emit!(self, "shl.b32 {sign_even}, {bits}, 4;");
        emit!(self, "prmt.b32 {signs}, {sign_even}, {bits}, 0xC080;");
        emit!(self, "lop3.b32 {halves}, {p}, {signs}, 0x80008000, 0xF8;");
        halves
    }

    /// The E2M1 value nearest to the f32 `value`, ties to even, as a nibble in a fresh register
    /// (`cvt.rn.satfinite`): what is beyond 6 in magnitude becomes 6 with its sign, a NaN becomes
    /// +6 (the manual: "NaN results are converted to positive MAX_NORM"), and what rounds to zero
    /// keeps its sign. (An RTX 5090 gives these nibbles at every boundary and one float on each
    /// side of it: `tests/kernels/blackwell/ref/encode_e2m1.bin`.) With `relu`, a negative value,
    /// minus zero and minus infinity included, gives +0, and a NaN of either sign still +6
    /// (`encode_e2m1_relu.bin`).
    pub(super) fn e2m1_nibble(&mut self, value: &str, relu: bool) -> String {
        // The magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4 and 6, numbered 0 to 7: the number of a
        // magnitude is how many of the seven midpoints it is past. A value at a midpoint goes to
        // the neighbour whose mantissa bit is 0, the one with the even number: it counts as past
        // the midpoint when the number below is odd.
        const MIDPOINTS: [(&str, &str); 7] = [
            ("0f3E800000", "gt"), // 0.25
            ("0f3F400000", "ge"), // 0.75
            ("0f3FA00000", "gt"), // 1.25
            ("0f3FE00000", "ge"), // 1.75
            ("0f40200000", "gt"), // 2.5
            ("0f40600000", "ge"), // 3.5
            ("0f40A00000", "gt"), // 5
        ];
        let [size, nibble, sign]: [String; 3] = self.fresh_n();
        self.scratch_predicate = true;
        // (`min` of a NaN and a number is the number: `size` is never a NaN.)
        emit!(self, "abs.f32 {size}, {value};");
        emit!(self, "min.f32 {size}, {size}, 0f40C00000;"); // 6
        emit!(self, "mov.b32 {nibble}, 0;");
        for (midpoint, past) in MIDPOINTS {
            let one = self.fresh();
            emit!(self, "setp.{past}.f32 %vf_n, {size}, {midpoint};");
            emit!(self, "selp.b32 {one}, 1, 0, %vf_n;");
            emit!(self, "add.u32 {nibble}, {nibble}, {one};");
        }
        emit!(self, "mov.b32 {sign}, {value};");
        emit!(self, "shr.u32 {sign}, {sign}, 28;");
        emit!(self, "and.b32 {sign}, {sign}, 0x8;");
        emit!(self, "setp.nan.f32 %vf_n, {value}, {value};");
        emit!(self, "selp.b32 {sign}, 0, {sign}, %vf_n;");
        emit!(self, "selp.b32 {nibble}, 7, {nibble}, %vf_n;");
        if relu {
            emit!(self, "setp.ne.u32 %vf_n, {sign}, 0;");
            emit!(self, "selp.b32 {nibble}, 0, {nibble}, %vf_n;");
        } else {
            emit!(self, "or.b32 {nibble}, {nibble}, {sign};");
        }
        nibble
    }

    /// The UE8M0 byte for the magnitude of the f32 `value`, rounded toward zero (`up` false) or
    /// toward +infinity, in a fresh register (`cvt.rz.satfinite`, `cvt.rp.satfinite`).
    ///
    /// A byte e stands for 2^(e - 127), from 2^-127 (byte 0: the format has no zero) to 2^127
    /// (byte 0xfe); 0xff is NaN. The manual does not say so; an RTX 5090 does
    /// (`tests/kernels/blackwell/ref/encode_ue8m0_*.bin`): the sign is dropped; zero
    /// and whatever is at or below 2^-127 give byte 0; an infinity, and what is above 2^127,
    /// give 0xfe; a NaN gives 0xff.
    pub(super) fn ue8m0_byte(&mut self, up: bool, value: &str) -> String {
        let [bits, exponent, fraction, byte]: [String; 4] = self.fresh_n();
        self.scratch_predicate = true;
        emit!(self, "abs.f32 {bits}, {value};");
        emit!(self, "shr.u32 {exponent}, {bits}, 23;");
        emit!(self, "and.b32 {fraction}, {bits}, 0x7fffff;");
        if up {
            // The exponent field of a float is the byte of the power of two at or below it; one
            // more when the float is above that power. A subnormal float (field 0) is its
            // fraction times 2^-149: above 2^-127, the power of byte 0, when its fraction is
            // above 2^22.
            let [least, more]: [String; 2] = self.fresh_n();
            emit!(self, "setp.eq.u32 %vf_n, {exponent}, 0;");
            emit!(self, "selp.b32 {least}, 0x400000, 0, %vf_n;");
            emit!(self, "setp.gt.u32 %vf_n, {fraction}, {least};");
            emit!(self, "selp.b32 {more}, 1, 0, %vf_n;");
            emit!(self, "add.u32 {byte}, {exponent}, {more};");
        } else {
            emit!(self, "mov.b32 {byte}, {exponent};");
        }
        // (An infinity has the field 0xff and no fraction: 0xfe, as what is above 2^127. A NaN
        // has it too, and is put back.)
        emit!(self, "min.u32 {byte}, {byte}, 0xfe;");
        emit!(self, "setp.nan.f32 %vf_n, {value}, {value};");
        emit!(self, "selp.b32 {byte}, 0xff, {byte}, %vf_n;");
        byte
    }

    /// Two UE8M0 bytes, the low 16 bits of `a`, as two bf16 values in a fresh `.b32`: the lower
    /// byte gives the lower half (`cvt.rn.bf16x2.ue8m0x2`). Exact: a byte e is 2^(e - 127), whose
    /// bf16 has the exponent field e and no mantissa, for e from 1 to 254. Byte 0 is 2^-127, the
    /// subnormal 0x0040; byte 0xff is a NaN, which an RTX 5090 gives as 0x7fff
    /// (`tests/kernels/blackwell/ref/decode_ue8m0.bin`, all 65,536 pairs).
    pub(super) fn ue8m0_pair(&mut self, a: &str) -> String {
        let [bits, lower, upper, halves]: [String; 4] = self.fresh_n();
        self.scratch_predicate = true;
        emit!(self, "cvt.u32.u16 {bits}, {a};");
        emit!(self, "and.b32 {lower}, {bits}, 0xff;");
        emit!(self, "and.b32 {upper}, {bits}, 0xff00;");
        emit!(self, "shl.b32 {halves}, {lower}, 7;");
        // What the two bytes that are not a power of two with that field need besides: bit 6 of
        // the mantissa for byte 0, the whole mantissa for byte 0xff.
        for (byte, least, greatest, to) in [(&lower, "0", "0xff", 0), (&upper, "0", "0xff00", 16)] {
            let [more, place]: [String; 2] = self.fresh_n();
            emit!(self, "setp.eq.u32 %vf_n, {byte}, {least};");
            emit!(self, "selp.b32 {more}, 0x40, 0, %vf_n;");
            emit!(self, "setp.eq.u32 %vf_n, {byte}, {greatest};");
            emit!(self, "selp.b32 {more}, 0x7f, {more}, %vf_n;");
            emit!(self, "shl.b32 {place}, {more}, {to};");
            emit!(self, "or.b32 {halves}, {halves}, {place};");
        }
        emit!(self, "shl.b32 {upper}, {upper}, 15;");
        emit!(self, "or.b32 {halves}, {halves}, {upper};");
        halves
    }
}
