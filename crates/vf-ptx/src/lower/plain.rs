//! Instructions of later targets that have direct Volta equivalents: cache hints, bf16
//! conversions and arithmetic, redux, wide loads and stores, griddepcontrol, f32x2 operations,
//! and the other forms that `is_plain` recognises.

use std::fmt::Write as _;
use std::ops::Range;

use crate::scan;

use super::Unsupported;
use super::body::Body;
use super::parse::{parse_bound, wide};
use super::types::{Fp8, all_ones, first_operand, integer, place_of};

impl<'a> Body<'a> {
    /// Instructions of later targets with a plain equivalent (`is_plain`). The guard of the statement,
    /// if any, is kept on the statements that write what the program reads.
    pub(super) fn plain(
        &mut self,
        range: Range<usize>,
        opcode: &str,
        operands: &str,
        followed: bool,
    ) -> Result<(), Unsupported> {
        let unsupported = |what: &str| Unsupported(format!("{opcode}: {what}"));
        // The statement is `<guard><opcode><operands>;`.
        let at = opcode.as_ptr() as usize - self.text.as_ptr() as usize;
        let guard = self.text[range.start..at].to_string();
        let mut parts = scan::split_operands(operands);
        let mut words: Vec<&str> = opcode.split('.').collect();
        self.out.push_str(&self.text[self.copied..range.start]);
        self.copied = range.end;
        self.first_line = true;
        // Adding -0 to a product preserves even a negative zero product. Two
        // BF16 significands give at most 16 product bits. Use the ordinary BF16
        // multiplication, including its subnormal and canonical NaN handling.
        if opcode == "fma.rn.bf16"
            && let [_, _, _, addend] = parts[..]
            && self.recall(super::types::Form::Bf16NegativeZero, &[addend]).is_some()
        {
            words[0] = "mul";
            parts.pop();
        }
        let memory = matches!(words[0], "ld" | "st");
        // What a load or a store says to the second-level cache changes nothing a program can see,
        // and this target's compiler refuses it: the size of a prefetch, the eviction priority, and
        // a cache policy, which is one more operand.
        let hinted = memory && words.contains(&"L2::cache_hint");
        if memory {
            words.retain(|word| {
                !matches!(
                    *word,
                    "L2::64B"
                        | "L2::128B"
                        | "L2::256B"
                        | "L2::cache_hint"
                        | "L2::evict_normal"
                        | "L2::evict_first"
                        | "L2::evict_last"
                )
            });
            if hinted && parts.pop().is_none() {
                return Err(unsupported("operands not recognised"));
            }
        }
        let operands = if hinted {
            format!(" {}", parts.join(", "))
        } else {
            operands.to_string()
        };
        let operands = operands.as_str();
        if words[0] == "mbarrier" || opcode.starts_with("cp.async.mbarrier.") {
            self.cta_barrier(&guard, &words, &parts, followed)?;
        } else if words[0] == "fence" && words.get(1) == Some(&"mbarrier_init") {
            if !operands.trim().is_empty() {
                return Err(unsupported("operands not recognised"));
            }
            match words[..] {
                ["fence", "mbarrier_init", "release", "cta"] => emit!(self, "{guard}fence.acq_rel.cta;"),
                // .cluster does not exist on sm_70: widen to .gpu.
                ["fence", "mbarrier_init", "release", "cluster"] => emit!(self, "{guard}fence.acq_rel.gpu;"),
                _ => return Err(unsupported("no Volta sequence for this form")),
            }
        } else if words[0] == "griddepcontrol" {
            // Waits for, or releases, kernels launched as dependent on one another: without such
            // launches, which this GPU's driver does not have, there is nothing to wait for.
            self.nothing(followed);
        } else if words[0] == "createpolicy" {
            // A cache policy only ever reaches the hint of a load or a store, which is dropped.
            let Some(d) = parts.first().filter(|d| scan::register(d).is_some()) else {
                return Err(unsupported("operands not recognised"));
            };
            self.written(d);
            emit!(self, "{guard}mov.b64 {d}, 0;");
        } else if let [operation @ ("add" | "sub" | "mul" | "fma"), modifiers @ .., "f32x2"] = &words[..]
            && modifiers
                .iter()
                .all(|modifier| matches!(*modifier, "rn" | "rz" | "rm" | "rp" | "ftz"))
            && parts.len() == if *operation == "fma" { 4 } else { 3 }
            && parts.iter().all(|part| scan::register(part).is_some())
        {
            // Two f32 in a 64-bit register, each computed for itself with the same rounding.
            let single = format!("{}.f32", words[..words.len() - 1].join("."));
            let mut sources: Vec<[String; 2]> = Vec::new();
            for source in &parts[1..] {
                let pair: [String; 2] = self.fresh_n();
                emit!(self, "mov.b64 {{{}, {}}}, {source};", pair[0], pair[1]);
                sources.push(pair);
            }
            let results: [String; 2] = self.fresh_n();
            for (half, result) in results.iter().enumerate() {
                let operands: Vec<&str> = sources.iter().map(|pair| pair[half].as_str()).collect();
                emit!(self, "{single} {result}, {};", operands.join(", "));
            }
            let d = parts[0];
            self.written(d);
            emit!(self, "{guard}mov.b64 {d}, {{{}, {}}};", results[0], results[1]);
        } else if matches!(opcode, "min.f32" | "max.f32" | "min.ftz.f32" | "max.ftz.f32") {
            let [d, a, b, c] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            let pair = self.fresh();
            emit!(self, "{opcode} {pair}, {a}, {b};");
            self.written(d);
            emit!(self, "{guard}{opcode} {d}, {pair}, {c};");
        } else if let ["min" | "max", "relu", "s32"] = words[..] {
            let [d, a, b] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            let bound = self.fresh();
            emit!(self, "{}.s32 {bound}, {a}, {b};", words[0]);
            self.written(d);
            emit!(self, "{guard}max.s32 {d}, {bound}, 0;");
        } else if let ["cvt", "pack", "sat", kind @ ("s8" | "u8"), "s32", "b32"] = words[..] {
            // Convert and saturate a, b to s8/u8 and pack: d[7:0]=sat(b), d[15:8]=sat(a), d[31:16]=c[15:0].
            let [d, a, b, c] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            if scan::register(d).is_none() {
                return Err(unsupported("operands not recognised"));
            }
            let (lo, hi) = if kind == "s8" { (-128, 127) } else { (0, 255) };
            let [ta, tb]: [String; 2] = self.fresh_n();
            emit!(self, "max.s32 {ta}, {a}, {lo};");
            emit!(self, "min.s32 {ta}, {ta}, {hi};");
            emit!(self, "max.s32 {tb}, {b}, {lo};");
            emit!(self, "min.s32 {tb}, {tb}, {hi};");
            if kind == "u8" && super::types::is_zero(c) {
                // tb is in 0..=255, so byte 1 of tb is guaranteed zero.
                self.written(d);
                emit!(self, "{guard}prmt.b32 {d}, {tb}, {ta}, 0x1140;");
            } else {
                let packed = self.fresh();
                emit!(self, "prmt.b32 {packed}, {tb}, {ta}, 0x0040;");
                self.written(d);
                emit!(self, "{guard}prmt.b32 {d}, {packed}, {c}, 0x5410;");
            }
        } else if let ["cvt", "pack", "sat", kind @ ("s16" | "u16"), "s32"] = words[..] {
            // Convert and saturate a, b to s16/u16 and pack: d[15:0]=sat(b), d[31:16]=sat(a).
            let [d, a, b] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            if scan::register(d).is_none() {
                return Err(unsupported("operands not recognised"));
            }
            let (lo, hi) = if kind == "s16" { (-32768, 32767) } else { (0, 65535) };
            let [ta, tb]: [String; 2] = self.fresh_n();
            emit!(self, "max.s32 {ta}, {a}, {lo};");
            emit!(self, "min.s32 {ta}, {ta}, {hi};");
            emit!(self, "max.s32 {tb}, {b}, {lo};");
            emit!(self, "min.s32 {tb}, {tb}, {hi};");
            self.written(d);
            emit!(self, "{guard}prmt.b32 {d}, {tb}, {ta}, 0x5410;");
        } else if let ["cvt", rounding @ ("rn" | "rz"), "bf16", "f32"] = words[..] {
            let [d, a] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            let bits = self.bf16(rounding, a);
            self.written(d);
            emit!(self, "{guard}cvt.u16.u32 {d}, {bits};");
        } else if let ["cvt", rounding @ ("rn" | "rz"), "bf16x2", "f32"] = words[..] {
            let [d, a, b] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            let (upper, lower) = (self.bf16_upper(rounding, a), self.bf16_upper(rounding, b));
            self.written(d);
            emit!(self, "{guard}prmt.b32 {d}, {lower}, {upper}, 0x7632;");
        } else if let ["cvt", "f32", "bf16"] = words[..] {
            // Exact: a bf16 is the upper half of an f32.
            let [d, a] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            let bits = self.fresh();
            emit!(self, "cvt.u32.u16 {bits}, {a};");
            emit!(self, "shl.b32 {bits}, {bits}, 16;");
            self.written(d);
            emit!(self, "{guard}mov.b32 {d}, {bits};");
        } else if let ["cvt", "rn", "bf16", "f16"] = words[..] {
            let [d, a] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            let widened = self.fresh();
            emit!(self, "cvt.f32.f16 {widened}, {a};");
            let bits = self.bf16("rn", &widened);
            self.written(d);
            emit!(self, "{guard}cvt.u16.u32 {d}, {bits};");
        } else if let ["cvt", "rn", "f16", "bf16"] = words[..] {
            let [d, a] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            let widened = self.bf16_to_f32(a);
            self.written(d);
            emit!(self, "{guard}cvt.rn.f16.f32 {d}, {widened};");
        } else if let Some((relu, destination, kind)) = match words[..] {
            ["cvt", "rn", dest @ ("f16x2" | "bf16x2"), kind @ ("e4m3x2" | "e5m2x2")] => Some((false, dest, kind)),
            ["cvt", "rn", "relu", dest @ ("f16x2" | "bf16x2"), kind @ ("e4m3x2" | "e5m2x2")] => {
                Some((true, dest, kind))
            }
            _ => None,
        }
            && let Some(kind) = Fp8::named(kind)
        {
            // Exact: every FP8 value is a half. The upper byte gives the upper half.
            let [d, a] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            let pair = self.fresh();
            emit!(self, "cvt.u32.u16 {pair}, {a};");
            let mut halves = self.fp8_pair(kind, &pair);
            if relu {
                // Clamp negative non-NaN f16 lanes (including -0.0 and -Inf) to +0.0 while keeping NaNs intact.
                let [abs, nan, clamp, lo1, mask, out]: [String; 6] = self.fresh_n();
                emit!(self, "and.b32 {abs}, {halves}, 0x7fff7fff;");
                emit!(self, "add.u32 {nan}, {abs}, 0x03ff03ff;");
                emit!(self, "lop3.b32 {clamp}, {halves}, {nan}, 0x80008000, 0x20;");
                emit!(self, "shr.u32 {lo1}, {clamp}, 15;");
                emit!(self, "sub.u32 {mask}, {clamp}, {lo1};");
                emit!(self, "or.b32 {mask}, {mask}, {clamp};");
                emit!(self, "lop3.b32 {out}, {halves}, {mask}, {mask}, 0x30;");
                halves = out;
            }
            if destination == "f16x2" {
                self.written(d);
                emit!(self, "{guard}mov.b32 {d}, {halves};");
            } else {
                // All finite FP8 values are exactly representable in both f16 and bf16.
                let (lo, hi) = (self.fresh_half(), self.fresh_half());
                let [low, high]: [String; 2] = self.fresh_n();
                emit!(self, "mov.b32 {{{lo}, {hi}}}, {halves};");
                emit!(self, "cvt.f32.f16 {low}, {lo};");
                emit!(self, "cvt.f32.f16 {high}, {hi};");
                let low = self.bf16_upper("rz", &low);
                let high = self.bf16_upper("rz", &high);
                self.written(d);
                emit!(self, "{guard}prmt.b32 {d}, {low}, {high}, 0x7632;");
            }
        } else if let Some((rounding, relu, kind, source)) = match words[..] {
            [
                "cvt",
                rounding @ ("rn" | "rz"),
                "satfinite",
                kind @ ("e4m3x2" | "e5m2x2"),
                source @ ("f32" | "f16x2" | "bf16x2"),
            ] => Some((rounding, false, kind, source)),
            [
                "cvt",
                rounding @ ("rn" | "rz"),
                "satfinite",
                "relu",
                kind @ ("e4m3x2" | "e5m2x2"),
                source @ ("f32" | "f16x2" | "bf16x2"),
            ]
            | [
                "cvt",
                rounding @ ("rn" | "rz"),
                "relu",
                "satfinite",
                kind @ ("e4m3x2" | "e5m2x2"),
                source @ ("f32" | "f16x2" | "bf16x2"),
            ] => Some((rounding, true, kind, source)),
            _ => None,
        }
            && let Some(kind) = Fp8::named(kind)
        {
            // The first value (or the upper half) in the upper byte.
            let (upper, lower) = match (source, &parts[..]) {
                ("f32", [_, a, b]) => (a.to_string(), b.to_string()),
                ("bf16x2", [_, a]) => self.bf16x2_to_f32(a),
                ("f16x2", [_, a]) => {
                    // The halves as f32, exactly.
                    let halves = [self.fresh_half(), self.fresh_half()];
                    let [lower, upper]: [String; 2] = self.fresh_n();
                    emit!(self, "mov.b32 {{{}, {}}}, {a};", halves[0], halves[1]);
                    emit!(self, "cvt.f32.f16 {lower}, {};", halves[0]);
                    emit!(self, "cvt.f32.f16 {upper}, {};", halves[1]);
                    (upper, lower)
                }
                _ => return Err(unsupported("operands not recognised")),
            };
            let upper = self.fp8_byte(kind, rounding, relu, &upper);
            let lower = self.fp8_byte(kind, rounding, relu, &lower);
            emit!(self, "shl.b32 {upper}, {upper}, 8;");
            emit!(self, "or.b32 {upper}, {upper}, {lower};");
            let d = parts[0];
            self.written(d);
            emit!(self, "{guard}cvt.u16.u32 {d}, {upper};");
        } else if let ["cvt", "rn", "f16x2", "e2m1x2"] | ["cvt", "rn", "relu", "f16x2", "e2m1x2"] = words[..] {
            // Exact (`e2m1_pair`).
            let [d, a] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            let halves = self.e2m1_pair(a, words[2] == "relu");
            self.written(d);
            emit!(self, "{guard}mov.b32 {d}, {halves};");
        } else if let ["cvt", "rn", "satfinite", "e2m1x2", "f32"]
        | ["cvt", "rn", "relu", "satfinite", "e2m1x2", "f32"] = words[..]
        {
            // The nearest E2M1 value of each of two floats, the first in the upper nibble of a
            // byte (`e2m1_nibble`).
            let [_, a, b] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            let relu = words[2] == "relu";
            let upper = self.e2m1_nibble(a, relu);
            let lower = self.e2m1_nibble(b, relu);
            emit!(self, "shl.b32 {upper}, {upper}, 4;");
            emit!(self, "or.b32 {upper}, {upper}, {lower};");
            let d = parts[0];
            let narrow = if self.declarations.width(d).unwrap_or(16) <= 8 {
                "cvt.u8.u32"
            } else {
                "cvt.u16.u32"
            };
            self.written(d);
            emit!(self, "{guard}{narrow} {d}, {upper};");
        } else if let [
            "cvt",
            rounding @ ("rz" | "rp"),
            "satfinite",
            "ue8m0x2",
            source @ ("f32" | "bf16x2"),
        ] = words[..]
        {
            // The power of two at or below each of two values, or at or above it, as UE8M0 bytes,
            // the first in the upper byte (`ue8m0_byte`). (The compilers take no other rounding
            // for this type.)
            let (upper, lower) = match (source, &parts[..]) {
                ("f32", [_, a, b]) => (a.to_string(), b.to_string()),
                ("bf16x2", [_, a]) => {
                    let (hi, lo) = self.bf16x2_to_f32(a);
                    (hi, lo)
                }
                _ => return Err(unsupported("operands not recognised")),
            };
            let upper = self.ue8m0_byte(rounding == "rp", &upper);
            let lower = self.ue8m0_byte(rounding == "rp", &lower);
            emit!(self, "shl.b32 {upper}, {upper}, 8;");
            emit!(self, "or.b32 {upper}, {upper}, {lower};");
            let d = parts[0];
            self.written(d);
            emit!(self, "{guard}cvt.u16.u32 {d}, {upper};");
        } else if let ["cvt", "rn", "bf16x2", "ue8m0x2"] = words[..] {
            // Exact (`ue8m0_pair`).
            let [d, a] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            let halves = self.ue8m0_pair(a);
            self.written(d);
            emit!(self, "{guard}mov.b32 {d}, {halves};");
        } else if let ["cvt", "rn", "tf32", "f32"] = words[..] {
            // An f32 with 10 bits of mantissa: rounded on its 13 low bits, to nearest and ties to
            // even (add 0xfff and the lowest bit that stays), which carries into the exponent as it
            // must. A NaN stays one whatever its low bits.
            let [d, a] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            let [bits, odd]: [String; 2] = self.fresh_n();
            self.scratch_predicate = true;
            emit!(self, "mov.b32 {bits}, {a};");
            emit!(self, "shr.u32 {odd}, {bits}, 13;");
            emit!(self, "and.b32 {odd}, {odd}, 1;");
            emit!(self, "add.u32 {odd}, {odd}, 4095;");
            emit!(self, "add.u32 {bits}, {bits}, {odd};");
            emit!(self, "and.b32 {bits}, {bits}, 0xffffe000;");
            emit!(self, "setp.nan.f32 %vf_n, {a}, {a};");
            emit!(self, "selp.b32 {bits}, 0x7fffe000, {bits}, %vf_n;");
            self.written(d);
            emit!(self, "{guard}mov.b32 {d}, {bits};");
        } else if let ["cvt", rounding @ ("rna" | "rz"), "tf32", "f32"] = words[..] {
            // TF32 round-to-nearest-away (`.rna`: add 0x1000 = 4096) or truncate (`.rz`) on the
            // 13 low mantissa bits, flushing subnormal inputs to signed zero and keeping NaNs.
            let [d, a] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            let [bits, exp, sign]: [String; 3] = self.fresh_n();
            self.scratch_predicate = true;
            emit!(self, "mov.b32 {bits}, {a};");
            emit!(self, "and.b32 {exp}, {bits}, 0x7f800000;");
            emit!(self, "and.b32 {sign}, {bits}, 0x80000000;");
            if rounding == "rna" {
                emit!(self, "add.u32 {bits}, {bits}, 4096;");
            }
            emit!(self, "and.b32 {bits}, {bits}, 0xffffe000;");
            emit!(self, "setp.eq.u32 %vf_n, {exp}, 0;");
            emit!(self, "selp.b32 {bits}, {sign}, {bits}, %vf_n;");
            emit!(self, "setp.nan.f32 %vf_n, {a}, {a};");
            emit!(self, "selp.b32 {bits}, 0x7fffe000, {bits}, %vf_n;");
            self.written(d);
            emit!(self, "{guard}mov.b32 {d}, {bits};");
        } else if let ["neg", "bf16"] = words[..] {
            // Flip the sign bit of a bf16 (bit 15 of a 16-bit register).
            let [d, a] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            self.written(d);
            emit!(self, "{guard}xor.b16 {d}, {a}, 0x8000;");
        } else if let ["neg", "bf16x2"] = words[..] {
            // Flip both sign bits of a packed bf16x2 (bits 15 and 31 of a 32-bit register).
            let [d, a] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            self.written(d);
            emit!(self, "{guard}xor.b32 {d}, {a}, 0x80008000;");
        } else if let Some((op, ftz, nan, xorsign_abs, ty)) = parse_bound(&words) {
            let [d, a, b] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            // Helper to compute `min/max{.ftz}{.NaN}{.xorsign.abs}.f32` on widened inputs `(wa, wb)`.
            // When `xsign` is `Some`, it already holds `(sign(a) ^ sign(b)) << 31` from raw pre-cvt bits
            // (preserving the sign bit of an f16 NaN before `cvt.f32.f16` canonicalizes it).
            let compute_lane = |body: &mut Self,
                                plain: &str,
                                wa: &str,
                                wb: &str,
                                xsign: Option<String>|
             -> String {
                let result = body.fresh();
                if xorsign_abs {
                    let sign = match xsign {
                        Some(s) => s,
                        None => {
                            let s = body.fresh();
                            emit!(body, "xor.b32 {s}, {wa}, {wb};");
                            emit!(body, "and.b32 {s}, {s}, 0x80000000;");
                            s
                        }
                    };
                    let [aa, bb, mag, signed_res]: [String; 4] = body.fresh_n();
                    emit!(body, "and.b32 {aa}, {wa}, 0x7fffffff;");
                    emit!(body, "and.b32 {bb}, {wb}, 0x7fffffff;");
                    if nan {
                        body.bound(plain, &mag, &aa, &bb);
                    } else {
                        emit!(body, "{plain} {mag}, {aa}, {bb};");
                    }
                    emit!(body, "or.b32 {signed_res}, {mag}, {sign};");
                    body.scratch_predicate = true;
                    emit!(body, "setp.nan.f32 %vf_n, {mag}, {mag};");
                    emit!(body, "selp.b32 {result}, 0x7fffffff, {signed_res}, %vf_n;");
                } else if nan {
                    body.bound(plain, &result, wa, wb);
                } else {
                    emit!(body, "{plain} {result}, {wa}, {wb};");
                }
                result
            };
            let flush_f16_subnormal = |body: &mut Self, w: &str| {
                let [abs, sgn]: [String; 2] = body.fresh_n();
                body.scratch_predicate = true;
                emit!(body, "and.b32 {abs}, {w}, 0x7fffffff;");
                emit!(body, "and.b32 {sgn}, {w}, 0x80000000;");
                emit!(body, "setp.lt.u32 %vf_n, {abs}, 0x38800000;");
                emit!(body, "selp.b32 {w}, {sgn}, {w}, %vf_n;");
            };
            match ty {
                "bf16" => {
                    let plain = format!("{op}.f32");
                    let wa = self.bf16_to_f32(a);
                    let wb = self.bf16_to_f32(b);
                    let result = compute_lane(self, &plain, &wa, &wb, None);
                    emit!(self, "shr.u32 {result}, {result}, 16;");
                    self.written(d);
                    emit!(self, "{guard}cvt.u16.u32 {d}, {result};");
                }
                "bf16x2" => {
                    let plain = format!("{op}.f32");
                    let (a_hi, a_lo) = self.bf16x2_to_f32(a);
                    let (b_hi, b_lo) = self.bf16x2_to_f32(b);
                    let high = compute_lane(self, &plain, &a_hi, &b_hi, None);
                    let low = compute_lane(self, &plain, &a_lo, &b_lo, None);
                    self.written(d);
                    emit!(self, "{guard}prmt.b32 {d}, {low}, {high}, 0x7632;");
                }
                "f16" => {
                    let plain = format!("{op}.f32");
                    let xsign = xorsign_abs.then(|| {
                        let [ra, rb, s]: [String; 3] = self.fresh_n();
                        emit!(self, "cvt.u32.u16 {ra}, {a};");
                        emit!(self, "cvt.u32.u16 {rb}, {b};");
                        emit!(self, "xor.b32 {s}, {ra}, {rb};");
                        emit!(self, "shl.b32 {s}, {s}, 16;");
                        emit!(self, "and.b32 {s}, {s}, 0x80000000;");
                        s
                    });
                    let [wa, wb]: [String; 2] = self.fresh_n();
                    emit!(self, "cvt.f32.f16 {wa}, {a};");
                    emit!(self, "cvt.f32.f16 {wb}, {b};");
                    if ftz {
                        flush_f16_subnormal(self, &wa);
                        flush_f16_subnormal(self, &wb);
                    }
                    let result = compute_lane(self, &plain, &wa, &wb, xsign);
                    self.written(d);
                    emit!(self, "{guard}cvt.rn.f16.f32 {d}, {result};");
                }
                "f16x2" => {
                    let plain = format!("{op}.f32");
                    let xsigns = xorsign_abs.then(|| {
                        let [xraw, slo, shi]: [String; 3] = self.fresh_n();
                        emit!(self, "xor.b32 {xraw}, {a}, {b};");
                        emit!(self, "shl.b32 {slo}, {xraw}, 16;");
                        emit!(self, "and.b32 {slo}, {slo}, 0x80000000;");
                        emit!(self, "and.b32 {shi}, {xraw}, 0x80000000;");
                        [slo, shi]
                    });
                    let [a0, a1, b0, b1] = [(); 4].map(|_| self.fresh_half());
                    emit!(self, "mov.b32 {{{a0}, {a1}}}, {a};");
                    emit!(self, "mov.b32 {{{b0}, {b1}}}, {b};");
                    let [wa0, wb0, wa1, wb1]: [String; 4] = self.fresh_n();
                    emit!(self, "cvt.f32.f16 {wa0}, {a0};");
                    emit!(self, "cvt.f32.f16 {wb0}, {b0};");
                    emit!(self, "cvt.f32.f16 {wa1}, {a1};");
                    emit!(self, "cvt.f32.f16 {wb1}, {b1};");
                    if ftz {
                        for w in [&wa0, &wb0, &wa1, &wb1] {
                            flush_f16_subnormal(self, w);
                        }
                    }
                    let (slo, shi) = match xsigns {
                        Some([lo, hi]) => (Some(lo), Some(hi)),
                        None => (None, None),
                    };
                    let low = compute_lane(self, &plain, &wa0, &wb0, slo);
                    let high = compute_lane(self, &plain, &wa1, &wb1, shi);
                    self.written(d);
                    let [lo, hi] = [(); 2].map(|_| self.fresh_half());
                    emit!(self, "cvt.rn.f16.f32 {lo}, {low};");
                    emit!(self, "cvt.rn.f16.f32 {hi}, {high};");
                    emit!(self, "{guard}mov.b32 {d}, {{{lo}, {hi}}};");
                }
                "f32" => {
                    let plain = if ftz {
                        format!("{op}.ftz.f32")
                    } else {
                        format!("{op}.f32")
                    };
                    let result = compute_lane(self, &plain, a, b, None);
                    self.written(d);
                    emit!(self, "{guard}mov.b32 {d}, {result};");
                }
                _ => unreachable!("parse_bound only returns f16, f16x2, bf16, bf16x2, or f32"),
            }
        } else if let ["abs", kind @ ("bf16" | "bf16x2")] = words[..] {
            let [d, a] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            self.written(d);
            if kind == "bf16" {
                emit!(self, "{guard}and.b16 {d}, {a}, 0x7fff;");
            } else {
                emit!(self, "{guard}and.b32 {d}, {a}, 0x7fff7fff;");
            }
        } else if let [op @ ("add" | "sub"), "rn", "f32", "bf16"] = words[..] {
            // Only the first input is bf16. The accumulator and destination are f32.
            let [d, a, b] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            let widened = self.bf16_to_f32(a);
            self.written(d);
            emit!(self, "{guard}{op}.rn.f32 {d}, {widened}, {b};");
        } else if let [op @ ("add" | "sub" | "mul"), "bf16"] | [op @ ("add" | "sub" | "mul"), "rn", "bf16"] = words[..]
        {
            // The wider precision holds all significant product bits, and all sum bits that can
            // change a bf16 rounding decision.
            let [d, a, b] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            let a_f32 = self.bf16_to_f32(a);
            let b_f32 = self.bf16_to_f32(b);
            let result = self.fresh();
            emit!(self, "{op}.rn.f32 {result}, {a_f32}, {b_f32};");
            let bits = self.bf16("rn", &result);
            self.written(d);
            emit!(self, "{guard}cvt.u16.u32 {d}, {bits};");
        } else if let [op @ ("add" | "sub" | "mul"), "bf16x2"] | [op @ ("add" | "sub" | "mul"), "rn", "bf16x2"] =
            words[..]
        {
            let [d, a, b] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            let (a_hi, a_lo) = self.bf16x2_to_f32(a);
            let (b_hi, b_lo) = self.bf16x2_to_f32(b);
            let [high, low]: [String; 2] = self.fresh_n();
            emit!(self, "{op}.rn.f32 {high}, {a_hi}, {b_hi};");
            emit!(self, "{op}.rn.f32 {low}, {a_lo}, {b_lo};");
            let hi_bits = self.bf16_upper("rn", &high);
            let lo_bits = self.bf16_upper("rn", &low);
            self.written(d);
            emit!(self, "{guard}prmt.b32 {d}, {lo_bits}, {hi_bits}, 0x7632;");
        } else if let ["fma", "rn", "bf16"] = words[..] {
            // a * b can be a halfway point of bf16 and c anything, however small: the f32 result is
            // rounded to odd before the rounding to bf16 (`odd`).
            let [d, a, b, c] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            let a_f32 = self.bf16_to_f32(a);
            let b_f32 = self.bf16_to_f32(b);
            let c_f32 = self.bf16_to_f32(c);
            let [down, up]: [String; 2] = self.fresh_n();
            emit!(self, "fma.rm.f32 {down}, {a_f32}, {b_f32}, {c_f32};");
            emit!(self, "fma.rp.f32 {up}, {a_f32}, {b_f32}, {c_f32};");
            let result = self.odd(&down, &up);
            let bits = self.bf16("rn", &result);
            self.written(d);
            emit!(self, "{guard}cvt.u16.u32 {d}, {bits};");
        } else if let ["fma", "rn", "bf16x2"] = words[..] {
            let [d, a, b, c] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            if let Some(&sum) = self.plan.exact_bf16_sums.get(&self.current_index) {
                let [low, high] = sum.bits;
                let (c_hi, c_lo) = self.bf16x2_to_f32(sum.operand);
                emit!(self, "add.rn.f32 {c_lo}, {c_lo}, 0f{low:08x};");
                emit!(self, "add.rn.f32 {c_hi}, {c_hi}, 0f{high:08x};");
                self.written(d);
                emit!(self, "{guard}prmt.b32 {d}, {c_lo}, {c_hi}, 0x7632;");
                if self.forward_bf16 && guard.is_empty() {
                    self.remember(super::types::Form::Bf16Lanes, &[d], &[c_lo, c_hi]);
                }
                self.counts.other += 1;
                return Ok(());
            }
            let (a_hi, a_lo) = self.bf16x2_to_f32(a);
            let (b_hi, b_lo) = self.bf16x2_to_f32(b);
            let (c_hi, c_lo) = self.bf16x2_to_f32(c);
            let [down_hi, up_hi, down_lo, up_lo]: [String; 4] = self.fresh_n();
            emit!(self, "fma.rm.f32 {down_hi}, {a_hi}, {b_hi}, {c_hi};");
            emit!(self, "fma.rp.f32 {up_hi}, {a_hi}, {b_hi}, {c_hi};");
            emit!(self, "fma.rm.f32 {down_lo}, {a_lo}, {b_lo}, {c_lo};");
            emit!(self, "fma.rp.f32 {up_lo}, {a_lo}, {b_lo}, {c_lo};");
            let res_hi = self.odd(&down_hi, &up_hi);
            let res_lo = self.odd(&down_lo, &up_lo);
            let hi_bits = self.bf16_upper("rn", &res_hi);
            let lo_bits = self.bf16_upper("rn", &res_lo);
            self.written(d);
            emit!(self, "{guard}prmt.b32 {d}, {lo_bits}, {hi_bits}, 0x7632;");
        } else if let ["cvt", "rn", "bf16", "f64"] = words[..] {
            // An f64 can be next to a halfway point of bf16, nearer than an f32 can tell: to f32
            // with a rounding to odd (`odd`), then to bf16.
            let [d, a] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            let [down, up]: [String; 2] = self.fresh_n();
            emit!(self, "cvt.rm.f32.f64 {down}, {a};");
            emit!(self, "cvt.rp.f32.f64 {up}, {a};");
            let f32_val = self.odd(&down, &up);
            let bits = self.bf16("rn", &f32_val);
            self.written(d);
            emit!(self, "{guard}cvt.u16.u32 {d}, {bits};");
        } else if let [
            "setp",
            cmp @ ("eq" | "ne" | "lt" | "le" | "gt" | "ge" | "equ" | "neu" | "ltu" | "leu" | "gtu" | "geu" | "num"
            | "nan"),
            ref boolean @ ..,
            "bf16",
        ] = words[..]
        {
            // Bit-exact widening keeps subnormals, signed zeros and NaNs for ordered and
            // unordered comparisons. PTX uses the same Boolean operators on f32 predicates.
            let (d, a, b, suffix, extra) = match (boolean, parts.as_slice()) {
                ([], &[d, a, b]) => (d, a, b, String::new(), String::new()),
                ([op @ ("and" | "or" | "xor")], &[d, a, b, c]) => (d, a, b, format!(".{op}"), format!(", {c}")),
                _ => return Err(unsupported("operands or Boolean operation not recognised")),
            };
            let a_f32 = self.bf16_to_f32(a);
            let b_f32 = self.bf16_to_f32(b);
            self.written(d);
            emit!(self, "{guard}setp.{cmp}{suffix}.f32 {d}, {a_f32}, {b_f32}{extra};");
        } else if let [
            "set",
            cmp @ ("eq" | "ne" | "lt" | "le" | "gt" | "ge"),
            "bf16x2",
            "bf16x2",
        ] = words[..]
        {
            // Compare two pairs of bf16 values. For each element: bf16 1.0 (0x3f80) if the
            // comparison is true, bf16 0.0 (0x0000) if false. Result is a 32-bit register with two
            // bf16 elements.
            let [d, a, b] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            let (a_hi, a_lo) = self.bf16x2_to_f32(a);
            let (b_hi, b_lo) = self.bf16x2_to_f32(b);
            self.scratch_predicate = true;
            let [hi_result, lo_result]: [String; 2] = self.fresh_n();
            emit!(self, "setp.{cmp}.f32 %vf_n, {a_hi}, {b_hi};");
            emit!(self, "selp.u32 {hi_result}, 0x3f800000, 0, %vf_n;");
            emit!(self, "setp.{cmp}.f32 %vf_n, {a_lo}, {b_lo};");
            emit!(self, "selp.u32 {lo_result}, 0x3f80, 0, %vf_n;");
            self.written(d);
            emit!(self, "{guard}or.b32 {d}, {hi_result}, {lo_result};");
        } else if matches!(words[0], "atom" | "red")
            && words.contains(&"add")
            && words.contains(&"noftz")
            && matches!(words.last(), Some(&"bf16") | Some(&"bf16x2"))
        {
            // atom{.sem}{.scope}{.space}.add.noftz.bf16/bf16x2 d, [a], b
            // red{.sem}{.scope}{.space}.add.noftz.bf16/bf16x2 [a], b
            // Add atomically through a CAS loop. Every word of the opcode must be accounted for.
            let is_red = words[0] == "red";
            let has_policy = words.contains(&"L2::cache_hint");
            let ops = if has_policy {
                parts.split_last().map(|(_, rest)| rest).unwrap_or(&[])
            } else {
                &parts[..]
            };
            let (d, addr, b) = match (is_red, ops) {
                (false, &[d, addr, b]) => (Some(d), addr, b),
                (true, &[addr, b]) => (None, addr, b),
                _ => return Err(unsupported("operands not recognised")),
            };
            let pair = words.last() == Some(&"bf16x2");
            let mut sem = "";
            let mut scope = "";
            let mut space = "";
            for &word in &words[1..] {
                match word {
                    "relaxed" | "acquire" | "release" | "acq_rel" => sem = word,
                    "cta" | "gpu" | "sys" => scope = word,
                    // .cluster does not exist on sm_70: widen to .gpu.
                    "cluster" => scope = "gpu",
                    "global" => space = ".global",
                    "shared" => space = ".shared",
                    w if w.starts_with("shared::") => space = ".shared",
                    "add" | "noftz" | "bf16" | "bf16x2" => {}
                    w if w.contains("L2::") => {} // cache hint, dropped
                    _ => return Err(unsupported(&format!("{}.add.noftz.bf16: unknown qualifier .{word}", words[0]))),
                }
            }
            let sem_str = if sem.is_empty() {
                String::new()
            } else {
                format!(".{sem}")
            };
            let scope_str = if scope.is_empty() {
                String::new()
            } else {
                format!(".{scope}")
            };
            self.atomic_add_bf16(&guard, pair, space, &sem_str, &scope_str, d, addr, b, followed);
        } else if let [
            "redux",
            "sync",
            operation @ ("add" | "min" | "max" | "and" | "or" | "xor"),
            ref qualifiers @ ..,
            kind,
        ] = words[..]
            && (qualifiers.is_empty()
                || (kind == "f32"
                    && matches!(operation, "min" | "max")
                    && qualifiers.len() <= 2
                    && qualifiers.iter().all(|q| matches!(*q, "abs" | "NaN"))
                    && (qualifiers.len() < 2 || qualifiers[0] != qualifiers[1])))
            // The forms of the PTX ISA: `add` of floats is not one (ptxas refuses it).
            && match operation {
                "and" | "or" | "xor" => kind == "b32",
                "add" => matches!(kind, "u32" | "s32"),
                _ => matches!(kind, "u32" | "s32" | "f32"),
            }
        {
            let [d, a, mask] = parts[..] else {
                return Err(unsupported("operands not recognised"));
            };
            if scan::register(d).is_none()
                || (scan::register(mask).is_none() && !all_ones(mask) && integer(mask).is_none())
            {
                return Err(unsupported("operands not recognised"));
            }
            let abs_mod = qualifiers.contains(&"abs");
            let nan_mod = qualifiers.contains(&"NaN");
            let whole_warp = all_ones(mask) || self.all_ones.contains(mask) || self.plan.ones.contains(mask);
            let predicate = guard.trim().strip_prefix('@');
            let uniform = whole_warp && predicate.is_none();
            let bra = if uniform { "bra.uni" } else { "bra" };
            let vote_mask = if whole_warp { "-1" } else { mask };
            let instruction = match operation {
                "and" | "or" | "xor" => format!("{operation}.b32"),
                _ => format!("{operation}.{kind}"),
            };
            let n = self.current_index;
            self.scratch_predicate = true;
            if let Some(predicate) = predicate {
                let inverse = match predicate.strip_prefix('!') {
                    Some(plain) => format!("@{plain}"),
                    None => format!("@!{predicate}"),
                };
                emit!(self, "{inverse} bra $vf_rskip{n};");
            }
            let input = if abs_mod {
                let abs_reg = self.fresh();
                emit!(self, "abs.f32 {abs_reg}, {a};");
                abs_reg
            } else {
                a.to_string()
            };
            let value = self.fresh();
            let [live, remaining, peer, bit, other]: [String; 5] = self.fresh_n();
            emit!(self, "mov.b32 {value}, {input};");
            emit!(self, "vote.sync.ballot.b32 {live}, 1, {vote_mask};");
            emit!(self, "setp.ne.u32 %vf_n, {live}, -1;");
            emit!(self, "@%vf_n {bra} $vf_partial{n};");
            for distance in [16, 8, 4, 2, 1] {
                let other = self.exchange(&value, distance);
                emit!(self, "{instruction} {value}, {value}, {other};");
            }
            emit!(self, "{bra} $vf_reduced{n};");

            // The inputs of the participating lanes, from the highest lane down: in one order for
            // every lane, so that every lane computes the same result, bit for bit. Every
            // participating lane iterates popc(live) - 1 times and shuffles with the same mask.
            let _ = write!(self.out, "\n$vf_partial{n}:");
            emit!(self, "bfind.u32 {peer}, {live};");
            emit!(self, "shfl.sync.idx.b32 {value}, {input}, {peer}, 31, {live};");
            emit!(self, "shl.b32 {bit}, 1, {peer};");
            emit!(self, "xor.b32 {remaining}, {live}, {bit};");
            let _ = write!(self.out, "\n$vf_peers{n}:");
            emit!(self, "setp.eq.u32 %vf_n, {remaining}, 0;");
            emit!(self, "@%vf_n {bra} $vf_reduced{n};");
            emit!(self, "bfind.u32 {peer}, {remaining};");
            emit!(self, "shfl.sync.idx.b32 {other}, {input}, {peer}, 31, {live};");
            emit!(self, "{instruction} {value}, {value}, {other};");
            emit!(self, "shl.b32 {bit}, 1, {peer};");
            emit!(self, "xor.b32 {remaining}, {remaining}, {bit};");
            emit!(self, "{bra} $vf_peers{n};");
            let _ = write!(self.out, "\n$vf_reduced{n}:");
            self.shuffles = 0;
            self.written(d);
            if !nan_mod && kind == "f32" {
                // Without .NaN, the result is the canonical NaN when every input is a NaN (PTX ISA,
                // redux.sync), and so when there is one input: that of one lane alone is not
                // reduced with any other, and its NaN would be given as it is.
                emit!(self, "setp.nan.f32 %vf_n, {value}, {value};");
                emit!(self, "selp.f32 {d}, 0f7FFFFFFF, {value}, %vf_n;");
            } else if !nan_mod {
                emit!(self, "mov.b32 {d}, {value};");
            } else {
                // The reduction above ignores NaNs. The .NaN form propagates a NaN from any participating lane.
                let nan_mask = if uniform { "-1" } else { live.as_str() };
                emit!(self, "setp.nan.f32 %vf_n, {input}, {input};");
                emit!(self, "vote.sync.any.pred %vf_n, %vf_n, {nan_mask};");
                emit!(self, "selp.f32 {d}, 0f7FFFFFFF, {value}, %vf_n;");
            }
            if predicate.is_some() {
                let _ = write!(self.out, "\n$vf_rskip{n}:");
                self.shuffles = 0;
                self.nothing(followed);
            }
        } else if memory && wide(&words).is_some() {
            // More than 128 bits at once: two halves, each aligned as the whole was.
            let (count, bytes) = wide(&words).unwrap_or_default();
            let (registers, place) = if words[0] == "ld" {
                (parts.first(), parts.get(1))
            } else {
                (parts.get(1), parts.first())
            };
            let (Some(registers), Some((base, offset))) = (
                registers
                    .and_then(|list| scan::vector(list))
                    .filter(|list| list.len() == count),
                place.and_then(|place| place_of(place)),
            ) else {
                return Err(unsupported("operands not recognised"));
            };
            let half = words[..words.len() - 2].join(".");
            let kind = words[words.len() - 1];
            if words[0] == "ld" {
                // A vector load reads all sources then writes all destinations, but the split
                // into two instructions breaks that: the first half could overwrite the base
                // address register before the second half reads it. When the base is a
                // destination of the first half only, emit the second half first (the order of
                // elements within a vector load is unspecified, PTX ISA section 8.2.4). When it
                // is a destination of both halves, there is no safe order.
                let first_half = &registers[..count / 2];
                let second_half = &registers[count / 2..];
                let base_in_first = first_half.contains(&base);
                let base_in_second = second_half.contains(&base);
                if base_in_first && base_in_second {
                    return Err(unsupported(
                        "base address is a destination of both halves of a wide load",
                    ));
                }
                let order: [usize; 2] = if base_in_first { [1, 0] } else { [0, 1] };
                for &half_idx in &order {
                    let part = &registers[half_idx * count / 2..(half_idx + 1) * count / 2];
                    let address = format!("[{base}+{}]", offset + (half_idx * count / 2) as u32 * bytes);
                    let list = format!("{{{}}}", part.join(", "));
                    for name in part {
                        self.written(name);
                    }
                    emit!(self, "{guard}{half}.v{}.{kind} {list}, {address};", count / 2);
                }
            } else {
                for (index, part) in registers.chunks(count / 2).enumerate() {
                    let address = format!("[{base}+{}]", offset + (index * count / 2) as u32 * bytes);
                    let list = format!("{{{}}}", part.join(", "));
                    emit!(self, "{guard}{half}.v{}.{kind} {address}, {list};", count / 2);
                }
            }
        } else if memory {
            // Without the hints (above), and without `.volatile` on memory of the thread itself,
            // which this target's compiler refuses too.
            let local = words.contains(&"local");
            let kept: Vec<&str> = words
                .iter()
                .copied()
                .filter(|word| !(local && *word == "volatile"))
                .collect();
            if kept.iter().any(|word| {
                word.contains("::")
                    && !word.starts_with("shared::")
                    && !matches!(
                        *word,
                        "L1::evict_normal"
                            | "L1::evict_first"
                            | "L1::evict_last"
                            | "L1::evict_unchanged"
                            | "L1::no_allocate"
                    )
            }) {
                return Err(unsupported("no Volta sequence for this form"));
            }
            if words[0] == "ld" {
                for name in scan::names(first_operand(operands)) {
                    self.written(name);
                }
            }
            emit!(self, "{guard}{}{operands};", kept.join("."));
        } else {
            return Err(unsupported("no Volta sequence for this form"));
        }
        self.counts.other += 1;
        Ok(())
    }
}
