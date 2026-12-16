//! Per-instruction translation: `translate_one` decides what each sm_75 instruction
//! becomes (a plain rule, a sequence for a uniform operand, a matrix instruction,
//! or nothing at all), and the specific translators for IMAD_HI, IMNMX, strided
//! constants, ULDC, and ULDC at an index.

use crate::assemble;
use crate::decode::{Decoded, LETTER_Q, LETTER_U};
use crate::generated::fields::*;
use crate::generated::special::*;
use crate::rule;

use super::borrowed::ConstDef;
use super::context::{Ctx, apply_rule};
use super::matrix::{translate_imma, translate_matrix_load, translate_matrix_product, translate_movm};
use super::matrix::{translate_rule, translate_uniform_address};
use super::util::{late, put_operand, put_operand_by_class, put_operand_on_word, read_announced};
use super::{ARRIVES, Item, Refused, with_stall};

/// Try to fold a 32-bit read-only constant (`ULDC` 32-bit or `UMOV` immediate) directly into a
/// single `sm_70` constant (`RCR`/`RRC`) or immediate (`RIR`/`RRI`) instruction. Uses
/// `assemble_vf_class_strict` so no modifier bit can ever be dropped silently.
pub(super) fn fold_const_ur_word(d: &Decoded, u: u32, def: ConstDef) -> Option<u128> {
    if d.reads.iter().any(|&(l, r, _)| l == LETTER_Q || (l == LETTER_U && r != u && r != 63)) {
        return None;
    }
    if d.writes.iter().any(|&(l, _)| l == LETTER_Q || l == LETTER_U) {
        return None;
    }
    let (is_const, bank, word_addr, imm) = match def {
        ConstDef::Uldc { sz: 4, bank, addr } if addr.is_multiple_of(4) => (true, bank, addr / 4, 0),
        ConstDef::Umov { imm } => (false, 0, 0, imm),
        _ => return None,
    };
    let (target_cls, src_slot, dst_prefix): (&str, &str, &str) = match (d.name, is_const) {
        ("mov__RU", true) => ("mov__RCR_RC", "URb", "Sb"),
        ("mov__RU", false) => ("mov__RuIR_RI", "URb", "Sb"),
        ("imad__RUR_RUR", true) => ("imad__RCR_RCR", "URb", "Sb"),
        ("imad__RUR_RUR", false) => ("imad__RsIR_RIR", "URb", "Sb"),
        ("imad__RRU_RRU", true) => ("imad__RRC_RRC", "URc", "Sc"),
        ("imad__RRU_RRU", false) => ("imad__RRsI_RRI", "URc", "Sc"),
        ("imad_wide__RUR_RUR", true) => ("imad_wide__RCR_RCR", "URb", "Sb"),
        ("imad_wide__RUR_RUR", false) => ("imad_wide__RsIR_RIR", "URb", "Sb"),
        ("imad_wide__RRU_RRU", true) => ("imad_wide__RRC_RRC", "URc", "Sc"),
        ("iadd3_noimm__RUR_RUR", true) => ("iadd3_noimm__RCR_RCR", "URb", "Sb"),
        ("iadd3_noimm__RUR_RUR", false) => ("iadd3_imm__RsIR_RIR", "URb", "Sb"),
        ("isetp__RUR_RUR", true) => (
            if d.op_or_name("EX", 0) != 0 { "isetp__RCR_RCR" } else { "isetp__RCR_RC" },
            "URb",
            "Sb",
        ),
        ("isetp__RUR_RUR", false) => (
            if d.op_or_name("EX", 0) != 0 { "isetp__RsIR_RIR" } else { "isetp__RsIR_RI" },
            "URb",
            "Sb",
        ),
        ("lop3_lut__RUR_RUR", true) => ("lop3_lut__RCR_RCR", "URb", "Sb"),
        ("lop3_lut__RUR_RUR", false) => ("lop3_lut__RuIR_RIR", "URb", "Sb"),
        ("sel__RUR_RUR", true) => ("sel__RCR_RCR", "URb", "Sb"),
        ("sel__RUR_RUR", false) => ("sel__RuIR_RIR", "URb", "Sb"),
        ("shf__RUR_RUR", true) => ("shf__RCR_RCR", "URb", "Sb"),
        ("shf__RUR_RUR", false) => ("shf__RuIR_RIR", "URb", "Sb"),
        ("shf__RRU_RRU", true) => ("shf__RRC_RRC", "URc", "Sc"),
        ("shf__RRU_RRU", false) => ("shf__RRuI_RRI", "URc", "Sc"),
        ("fadd__RRU_RU", true) => ("fadd__RRC_RC", "URc", "Sc"),
        ("fadd__RRU_RU", false) => ("fadd__RRI_RI", "URc", "Sc"),
        ("fmul__RUR_RU", true) => ("fmul__RCR_RC", "URb", "Sb"),
        ("ffma__RUR_RUR", true) => ("ffma__RCR_RCR", "URb", "Sb"),
        ("ffma__RRU_RRU", true) => ("ffma__RRC_RRC", "URc", "Sc"),
        ("ffma__RRU_RRU", false) => ("ffma__RRI_RRI", "URc", "Sc"),
        _ => return None,
    };
    if d.op_or_name(src_slot, 63) != u {
        return None;
    }
    let mut ops_owned: Vec<(String, u32)> = Vec::with_capacity(d.ops.len() + 2);
    for &(name_id, val) in &d.ops {
        let oname = OP_NAMES[name_id as usize];
        if oname == src_slot
            || oname.starts_with("TABLES_opex_")
            || matches!(
                oname,
                "req_bit_set"
                    | "src_rel_sb"
                    | "dst_wr_sb"
                    | "usched_info"
                    | "batch_t"
                    | "pm_pred"
                    | "UPg"
                    | "UPg@not"
                    | "reuse_src_a"
                    | "reuse_src_b"
                    | "reuse_src_c"
                    | "reuse_src_e"
            )
        {
            continue;
        }
        if let Some(rest) = oname.strip_prefix(src_slot) {
            if rest.starts_with('@') {
                // Remap `URb@negate` -> `Sb@negate`, etc.; drop only if zero and unsupported.
                let mapped = format!("{dst_prefix}{rest}");
                if val != 0 {
                    ops_owned.push((mapped, val));
                }
                continue;
            }
        }
        if oname == "EX" && val == 0 && matches!(target_cls, "isetp__RCR_RC" | "isetp__RsIR_RI") {
            continue;
        }
        ops_owned.push((oname.to_string(), val));
    }
    if is_const {
        ops_owned.push((format!("{dst_prefix}_bank"), bank));
        ops_owned.push((format!("{dst_prefix}_addr"), word_addr));
    } else {
        ops_owned.push((dst_prefix.to_string(), imm));
    }
    let refs: Vec<(&str, u32)> = ops_owned.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    let mut word = assemble::assemble_vf_class_strict(target_cls, &refs)?;
    // Preserve scheduling/scoreboard controls (without REUSE bits).
    let keep_ctrl = (31u128 << USCHED) | (63u128 << WAIT) | (7u128 << WRITE_BARRIER) | (7u128 << READ_BARRIER);
    word = (word & !keep_ctrl) | (d.word & keep_ctrl);
    Some(word)
}

// ---- translate_one ----

pub(super) fn translate_one(ctx: &mut Ctx, i: usize, d: &Decoded) -> Result<Vec<Item>, Refused> {
    if let Some(scales) = ctx.q.and_then(|p| p.commutes.get(&i)).map(|cm| cm.scales.clone()) {
        if !scales.is_empty() {
            let (mut prefix, mapped) = ctx.emit_commute_scales(i, &scales)?;
            let mut cur_w = d.word & !REUSE;
            if !prefix.is_empty() {
                cur_w &= !(63u128 << WAIT);
            }
            for (op_name, tmp_reg) in mapped {
                let op_id = match op_name {
                    "Rb" => OP_RB,
                    "Rc" => OP_RC,
                    _ => return Err(Refused(format!("unexpected commute operand {op_name}"))),
                };
                cur_w = put_operand_on_word(d, cur_w, op_id, tmp_reg as u64, 75)?;
            }
            let mut dec75 = crate::decode::Decoder::new(75);
            let patched_d = dec75
                .decode(cur_w)
                .ok_or_else(|| Refused(format!("cannot re-decode commuted instruction at 0x{:x}", 16 * i)))?;
            let mut body = translate_one_inner(ctx, i, &patched_d)?;
            for item in &mut body {
                item.changed = true;
            }
            prefix.extend(body);
            return Ok(prefix);
        }
    }
    let mut out = translate_one_inner(ctx, i, d)?;
    if let Some(ce) = ctx.q.and_then(|p| p.copies.get(&i)).copied() {
        out.extend(ctx.emit_copy_forward(i, ce)?);
    }
    Ok(out)
}

fn translate_one_inner(ctx: &mut Ctx, i: usize, d: &Decoded) -> Result<Vec<Item>, Refused> {
    let w = d.word;
    let name = d.name;

    // 1. Already an sm_70 instruction with no uniform operands
    if ctx.dec70.decode(w).is_some()
        && !d.reads.iter().any(|&(l, _, _)| l == LETTER_U || l == LETTER_Q)
        && !d.writes.iter().any(|&(l, _)| l == LETTER_U || l == LETTER_Q)
    {
        return Ok(vec![Item::new(w, i, "same", false)]);
    }

    // 1b. Elided pure-constant UMOV (folded or rematerialized at uses).
    if name == "umov__UI" && ctx.is_remat_elided(i, 0) {
        let nop = with_stall(NOP, 1, false) | (w & (63u128 << WAIT));
        return Ok(vec![Item::new(nop, i, "remat: elided", true)]);
    }

    // 1c. Direct constant/immediate folding of a read-only ULDC/UMOV operand.
    if let Some((u, def)) = ctx.folded_ur
        && let Some(folded) = fold_const_ur_word(d, u, def)
        && ctx.dec70.decode(folded).is_some()
    {
        return Ok(vec![Item::new(folded, i, "constant folded", true)]);
    }

    let guard = if d.has_op(OP_PG) {
        vec![
            ("Pg", assemble::OpVal::Int(d.op_or(OP_PG, 7))),
            ("Pg_not", assemble::OpVal::Int(d.op_or(OP_PG_AT_NOT, 0))),
        ]
    } else {
        Vec::new()
    };
    let wait = w & (63u128 << WAIT);

    // Matrix instructions: Turing's LDSM, HMMA.1688, MOVM.16.MT88, and IMMA.8816.
    if matches!(name, "ldsm__sImmOffset" | "ldsm__URsIR") {
        if ctx.q.is_some() && ctx.q.unwrap().loads.contains_key(&i) {
            return ctx.whole_rows(i, d, wait);
        }
        return translate_matrix_load(ctx, i, d, &guard, wait);
    }
    if name == "hmma_x8_" {
        if ctx.q.is_some() && ctx.q.unwrap().sites.contains_key(&i) {
            return ctx.half_of_pair(i, d, wait);
        }
        return translate_matrix_product(ctx, i, d, wait);
    }
    if name == "movm_" {
        return translate_movm(ctx, i, d, &guard, wait);
    }
    if name == "imma_8816_8_8_" {
        return translate_imma(ctx, i, d, wait);
    }

    // 2. IMAD.HI / IMAD.HI.X
    if name.starts_with("imad_hi__") {
        return translate_imad_hi(ctx, i, d, &guard, wait);
    }
    if name.starts_with("imad_hi_x__") {
        return translate_imad_hi_x(ctx, i, d, &guard, wait);
    }

    // 3. IMNMX and I2IP
    if name.starts_with("imnmx__") {
        return translate_imnmx(ctx, i, d, &guard, wait);
    }
    if d.mnemonic == "I2IP" {
        return translate_i2ip(ctx, i, d, &guard, wait);
    }

    // 4. Memory with stride
    if STRIDED.contains(&name) && d.op_or(OP_STRIDE, 0) != 0 {
        return translate_stride(ctx, i, d, wait);
    }

    // 5. ULDC
    if name == "uldc_const__RCR" {
        return translate_uldc(ctx, i, d, w);
    }

    // A constant at a place that a uniform register gives
    if name == "uldc_ur_offset_" {
        return translate_uldc_at_index(ctx, i, d, wait);
    }

    // 6. Uniform address
    for &(prefix, plain) in UNIFORM_ADDRESS {
        if name.starts_with(prefix) {
            return translate_uniform_address(ctx, i, d, plain);
        }
    }

    // 7. R2UR, UP2UR, UR2UP, BRXU, and uniform-source F2F/F2I/I2F conversions
    if name == "r2ur__noOR" && d.op_or(OP_PU, 7) == 7 {
        let r_dest = ctx.r(d.op_or(OP_URD, 63))?;
        let mut ops = guard.clone();
        ops.push(("Rd", assemble::OpVal::Int(r_dest)));
        ops.push(("Rb", assemble::OpVal::Int(d.op_or(OP_RA, 255))));
        let mov =
            assemble::assemble("mov__RRR_RR", &ops).ok_or_else(|| Refused("cannot assemble MOV for R2UR".into()))?;
        let mov = (mov & !(31u128 << USCHED)) | (w & (31u128 << USCHED)) | wait;
        return Ok(vec![Item::new(mov, i, "move", true)]);
    }
    if name == "up2ur__Imm" {
        return translate_up2ur(ctx, i, d, wait);
    }
    if name == "ur2up__Imm" {
        return translate_ur2up(ctx, i, d, wait);
    }
    if name == "brxu_" {
        return translate_brxu(ctx, i, d, wait);
    }
    if let Some(items) = translate_ur_convert(ctx, i, d)? {
        return Ok(items);
    }
    if let Some(items) = translate_uniform_bitop(ctx, i, d)? {
        return Ok(items);
    }

    // 8. Cache hint
    if matches!(name, "ldg__sImmOffset" | "ld__sImmOffset") && d.op_or(OP_SP2, 0) != 0 {
        let cleared = put_operand(d, OP_SP2, 0, 75)?;
        if ctx.dec70.decode(cleared).is_some() {
            return Ok(vec![Item::new(cleared, i, "without its cache hint", true)]);
        }
    }
    // 8b. A Turing table with hints that sm_70's does not have (LTC128B and the like), and the
    // zero-fill predicate a Turing load may carry. Rebuild with sm_70's table, keeping its data,
    // guard and scoreboards: what changes is the cache hint.
    if name == "ldg__sImmOffset" && ctx.dec70.decode(w).is_none() {
        return translate_ldg_without_hints(ctx, i, d);
    }

    // 8c. F2FP (Turing): two f32 to two f16 in one register.
    if name == "f2fp__RRR" {
        return translate_f2fp_f16(ctx, i, d);
    }
    // 8d. MUFU.TANH (Turing): tanh of one f32, which sm_70 has no instruction for.
    if name == "mufu__RRR_RR" && d.op_or(OP_MUFUOP, 0) == 9 {
        return translate_tanh(ctx, i, d);
    }

    // 9. Rule
    if let Some(target) = rule::rule_of_target(d.class_id) {
        return translate_rule(ctx, i, d, target);
    }

    Err(Refused(format!(
        "no translation for {} ({}) at 0x{:x}",
        d.name,
        d.mnemonic,
        16 * i
    )))
}

fn translate_imad_hi(
    ctx: &mut Ctx,
    i: usize,
    d: &Decoded,
    guard: &[(&str, assemble::OpVal)],
    _wait: u128,
) -> Result<Vec<Item>, Refused> {
    let name = d.name;
    // Its carry into the predicate that guards the instruction: the move after the product
    // would go by the carry. No code seen does that.
    let carry = d.op_or(OP_PU, 7);
    if carry != 7 && carry == d.op_or(OP_PG, 7) {
        return Err(Refused(format!(
            "IMAD.HI with its carry into the predicate that guards it at 0x{:x}",
            16 * i
        )));
    }
    let suffix = &name["imad_hi__".len()..];
    let wide_target = format!("imad_wide__{}", suffix.replace("RUR_RUR", "RRR_RRR"));
    let rule_idx = rule::find_rule(name, &wide_target, "")
        .ok_or_else(|| Refused(format!("no rule from {} to {}", name, wide_target)))?;
    let wide = apply_rule(ctx, rule_idx, i, d)?;
    let wide_name70 = rule::rule_sm70_name(rule_idx);
    let rd = d.op_or(OP_RD, 255);
    // At borrowed pool levels (Level 2/3/5), if `Rd ^ 1` is dead, use `(Rd & !1, (Rd & !1) + 1)`
    // directly: needs only 1 free register instead of a free even pair, works identically for
    // predicated `@Pg IMAD.HI` (since both `IMAD.WIDE` and `MOV` carry `@Pg`, leaving `Rd`
    // untouched when `Pg` is false and only touching dead `Rd ^ 1` when `Pg` is true), and when
    // `Rd` is odd the upper half lands directly in `Rd` (1 instruction!).
    if ctx.pool_at.is_none()
        && ctx.borrow.is_some()
        && (2..255).contains(&rd)
        && ctx.try_take_exact(rd ^ 1)
    {
        let pair = rd & !1;
        let wide = put_operand_by_class(wide_name70, wide, "Rd", pair as u64, false)?;
        if rd & 1 == 1 {
            let wide = ((wide & !REUSE) & !(31u128 << USCHED)) | (d.word & (31u128 << USCHED));
            return Ok(vec![Item::new(wide, i, "product", true)]);
        }
        let mut ops = guard.to_vec();
        ops.push(("Rd", assemble::OpVal::Int(rd)));
        ops.push(("Rb", assemble::OpVal::Int(pair + 1)));
        let mov =
            assemble::assemble("mov__RRR_RR", &ops).ok_or_else(|| Refused("cannot assemble MOV for IMAD.HI".into()))?;
        let mov = (mov & !(31u128 << USCHED)) | (d.word & (31u128 << USCHED));
        return Ok(vec![
            Item::new(wide & !REUSE, i, "product", true),
            Item::new(mov, i, "upper half", true),
        ]);
    }
    let pair = ctx.pool(2)?;
    let wide = put_operand_by_class(wide_name70, wide, "Rd", pair as u64, false)?;
    let mut ops = guard.to_vec();
    ops.push(("Rd", assemble::OpVal::Int(rd)));
    ops.push(("Rb", assemble::OpVal::Int(pair + 1)));
    let mov =
        assemble::assemble("mov__RRR_RR", &ops).ok_or_else(|| Refused("cannot assemble MOV for IMAD.HI".into()))?;
    let mov = (mov & !(31u128 << USCHED)) | (d.word & (31u128 << USCHED));
    Ok(vec![
        Item::new(wide & !REUSE, i, "product", true),
        Item::new(mov, i, "upper half", true),
    ])
}

/// `IMAD.HI.X`: extended-precision multiply-add high with carry-in `Pp` and carry-out `Pu`.
/// Lowered to Volta's `IMAD.WIDE.X` into a 2-register pool pair, then `MOV Rd, pair + 1`.
fn translate_imad_hi_x(
    ctx: &mut Ctx,
    i: usize,
    d: &Decoded,
    guard: &[(&str, assemble::OpVal)],
    wait: u128,
) -> Result<Vec<Item>, Refused> {
    let carry = d.op_or(OP_PU, 7);
    if carry != 7 && carry == d.op_or(OP_PG, 7) {
        return Err(Refused(format!(
            "IMAD.HI.X with its carry into the predicate that guards it at 0x{:x}",
            16 * i
        )));
    }
    let pair = ctx.pool(2)?;
    let pg = d.op_or(OP_PG, 7);
    let pg_not = d.op_or(OP_PG_AT_NOT, 0);
    let fmt = d.op_or(OP_FMT, 0);
    let x_flag = d.op_or_name("X", 1);
    let ra = d.op_or(OP_RA, 255);
    let pp = d.op_or(OP_PP, 7);
    let pp_not = d.op_or(OP_PP_AT_NOT, 0);
    let wide = match d.name {
        "imad_hi_x__RRR_RRR" | "imad_hi_x__RUR_RUR" | "imad_hi_x__RRU_RRU" => {
            let rb = if d.has_op(OP_URB) {
                ctx.r(d.op_or(OP_URB, 63))?
            } else {
                d.op_or(OP_RB, 255)
            };
            let rc = if d.has_op(OP_URC) {
                ctx.r(d.op_or(OP_URC, 63))?
            } else {
                d.op_or(OP_RC, 255)
            };
            let rc_inv = d.op_or_name("Rc@invert", d.op_or_name("URc@invert", 0));
            assemble::assemble_vf_class(
                "imad_wide_x__RRR_RRR",
                &[
                    ("Pg", pg),
                    ("Pg@not", pg_not),
                    ("fmt", fmt),
                    ("X", x_flag),
                    ("Rd", pair),
                    ("Pu", carry),
                    ("Ra", ra),
                    ("Rb", rb),
                    ("Rc", rc),
                    ("Rc@invert", rc_inv),
                    ("Pp", pp),
                    ("Pp@not", pp_not),
                ],
            )
        }
        "imad_hi_x__RsIR_RIR" => assemble::assemble_vf_class(
            "imad_wide_x__RsIR_RIR",
            &[
                ("Pg", pg),
                ("Pg@not", pg_not),
                ("fmt", fmt),
                ("X", x_flag),
                ("Rd", pair),
                ("Pu", carry),
                ("Ra", ra),
                ("Sb", d.op_or(OP_SB, 0)),
                ("Rc", d.op_or(OP_RC, 255)),
                ("Rc@invert", d.op_or_name("Rc@invert", 0)),
                ("Pp", pp),
                ("Pp@not", pp_not),
            ],
        ),
        "imad_hi_x__RCR_RCR" => assemble::assemble_vf_class(
            "imad_wide_x__RCR_RCR",
            &[
                ("Pg", pg),
                ("Pg@not", pg_not),
                ("fmt", fmt),
                ("X", x_flag),
                ("Rd", pair),
                ("Pu", carry),
                ("Ra", ra),
                ("Sb_bank", d.op_or(OP_SB_BANK, 0)),
                ("Sb_addr", d.op_or(OP_SB_ADDR, 0)),
                ("Rc", d.op_or(OP_RC, 255)),
                ("Rc@invert", d.op_or_name("Rc@invert", 0)),
                ("Pp", pp),
                ("Pp@not", pp_not),
            ],
        ),
        "imad_hi_x__RRC_RRC" => assemble::assemble_vf_class(
            "imad_wide_x__RRC_RRC",
            &[
                ("Pg", pg),
                ("Pg@not", pg_not),
                ("fmt", fmt),
                ("X", x_flag),
                ("Rd", pair),
                ("Pu", carry),
                ("Ra", ra),
                ("Rb", d.op_or(OP_RB, 255)),
                ("Sc_bank", d.op_or_name("Sc_bank", 0)),
                ("Sc_addr", d.op_or_name("Sc_addr", 0)),
                ("Sc@invert", d.op_or_name("Sc@invert", 0)),
                ("Pp", pp),
                ("Pp@not", pp_not),
            ],
        ),
        _ => {
            return Err(Refused(format!(
                "no translation for {} (IMAD.HI.X) at 0x{:x}",
                d.name,
                16 * i
            )));
        }
    }
    .ok_or_else(|| Refused(format!("cannot assemble IMAD.WIDE.X for {} at 0x{:x}", d.name, 16 * i)))?;

    let mut ops = guard.to_vec();
    ops.push(("Rd", assemble::OpVal::Int(d.op_or(OP_RD, 255))));
    ops.push(("Rb", assemble::OpVal::Int(pair + 1)));
    let mov =
        assemble::assemble("mov__RRR_RR", &ops).ok_or_else(|| Refused("cannot assemble MOV for IMAD.HI.X".into()))?;
    let mov = (mov & !(31u128 << USCHED)) | (d.word & (31u128 << USCHED));
    Ok(vec![
        Item::new((wide & !REUSE) | wait, i, "product", true),
        Item::new(mov, i, "upper half", true),
    ])
}

/// `UP2UR URd, UPR, URa, mask`: pack uniform predicates `UP0..UP6` selected by `mask` into
/// byte `insert` of `URd`, preserving other bits from `URa`. Because each `UPq` maps to an
/// arbitrary ordinary stand-in predicate `ctx.p(q)`, we cannot emit a single `P2R` unless
/// `p == q`; `SEL` / predicated `LOP3` maps each bit to its exact target position.
fn translate_up2ur(ctx: &mut Ctx, i: usize, d: &Decoded, wait: u128) -> Result<Vec<Item>, Refused> {
    use assemble::OpVal::Int;
    let insert = d.op_or_name("insert", 0);
    if insert > 3 {
        return Err(Refused(format!("UP2UR with insert={} at 0x{:x}", insert, 16 * i)));
    }
    let shift = 8 * insert;
    let mask = d.op_or(OP_SB, 0x7f) & 0x7f;
    let urd = d.op_or(OP_URD, 63);
    let ura = d.op_or(OP_URA, 63);
    let r_dest = ctx.r(urd)?;
    let r_src = ctx.r(ura)?;
    let pg = ctx.p(d.op_or(OP_UPG, 7))?;
    let pg_not = d.op_or(OP_UPG_AT_NOT, 0);
    let guarded = pg != 7 || pg_not != 0;
    let guard = vec![("Pg", Int(pg)), ("Pg_not", Int(pg_not))];

    // Fast 1-instruction path: single predicate bit and URa == URZ (even when guarded!).
    if ura == 63 && mask.count_ones() == 1 {
        let q = mask.trailing_zeros();
        let p = ctx.p(q)?;
        let bit = 1u32 << (q + shift);
        let mut ops = guard;
        ops.extend([
            ("Rd", Int(r_dest)),
            ("Ra", Int(255)),
            ("Sb", Int(bit)),
            ("Pp", Int(p)),
            ("Pp_not", Int(1)),
        ]);
        let sel =
            assemble::assemble("sel__RuIR_RIR", &ops).ok_or_else(|| Refused("cannot assemble SEL for UP2UR".into()))?;
        let sel = ((sel & !(31u128 << USCHED)) | (d.word & (31u128 << USCHED))) | wait;
        return Ok(vec![Item::new(sel, i, "up2ur", true)]);
    }

    if mask == 0 {
        let mut ops = guard;
        ops.extend([("Rd", Int(r_dest)), ("Rb", Int(r_src))]);
        let mov =
            assemble::assemble("mov__RRR_RR", &ops).ok_or_else(|| Refused("cannot assemble MOV for UP2UR".into()))?;
        let mov = ((mov & !(31u128 << USCHED)) | (d.word & (31u128 << USCHED))) | wait;
        return Ok(vec![Item::new(mov, i, "up2ur", true)]);
    }

    let out_r = if guarded { ctx.pool(1)? } else { r_dest };
    let mut items = Vec::new();
    let clear_mask = !(mask << shift);
    let init = if ura == 63 {
        assemble::assemble("mov__RRR_RR", &[("Rd", Int(out_r)), ("Rb", Int(255))])
            .ok_or_else(|| Refused("cannot assemble MOV for UP2UR".into()))?
    } else {
        assemble::assemble(
            "lop3_lut__RuIR_RIR",
            &[
                ("Pu", Int(7)),
                ("Pp", Int(7)),
                ("Pp_not", Int(1)),
                ("Rd", Int(out_r)),
                ("Ra", Int(r_src)),
                ("Sb", Int(clear_mask)),
                ("Rc", Int(255)),
                ("imm8", Int(0xc0)),
            ],
        )
        .ok_or_else(|| Refused("cannot assemble LOP3 for UP2UR".into()))?
    };
    items.push(Item::new(init | wait, i, "up2ur: init", true));

    for q in 0..7u32 {
        if (mask >> q) & 1 != 0 {
            let p = ctx.p(q)?;
            let bit = 1u32 << (q + shift);
            let set_bit = assemble::assemble(
                "lop3_lut__RuIR_RIR",
                &[
                    ("Pg", Int(p)),
                    ("Pg_not", Int(0)),
                    ("Pu", Int(7)),
                    ("Pp", Int(7)),
                    ("Pp_not", Int(1)),
                    ("Rd", Int(out_r)),
                    ("Ra", Int(out_r)),
                    ("Sb", Int(bit)),
                    ("Rc", Int(255)),
                    ("imm8", Int(0xfc)),
                ],
            )
            .ok_or_else(|| Refused("cannot assemble LOP3 bit set for UP2UR".into()))?;
            items.push(Item::new(set_bit, i, "up2ur: bit", true));
        }
    }
    if guarded {
        let mut ops = guard;
        ops.extend([("Rd", Int(r_dest)), ("Rb", Int(out_r))]);
        let mov =
            assemble::assemble("mov__RRR_RR", &ops).ok_or_else(|| Refused("cannot assemble MOV for UP2UR".into()))?;
        items.push(Item::new(mov, i, "up2ur: store", true));
    }
    let last = items.last_mut().unwrap();
    last.word = (last.word & !(31u128 << USCHED)) | (d.word & (31u128 << USCHED));
    Ok(items)
}

/// `UR2UP URa, mask`: unpack bits of byte `ur2up_selA` of `URa` into uniform predicates `UP0..UP6`.
fn translate_ur2up(ctx: &mut Ctx, i: usize, d: &Decoded, wait: u128) -> Result<Vec<Item>, Refused> {
    use assemble::OpVal::{Int, Str};
    let sel_a = d.op_or_name("ur2up_selA", 0);
    if sel_a > 3 {
        return Err(Refused(format!("UR2UP with selA={} at 0x{:x}", sel_a, 16 * i)));
    }
    let shift = 8 * sel_a;
    let mask = d.op_or(OP_SB, 0x7f) & 0x7f;
    let r_src = ctx.r(d.op_or(OP_URA, 63))?;
    let pg = ctx.p(d.op_or(OP_UPG, 7))?;
    let pg_not = d.op_or(OP_UPG_AT_NOT, 0);
    if mask == 0 {
        let nop = assemble::assemble("nop_", &[]).ok_or_else(|| Refused("cannot assemble NOP for UR2UP".into()))?;
        let nop = ((nop & !(31u128 << USCHED)) | (d.word & (31u128 << USCHED))) | wait;
        return Ok(vec![Item::new(nop, i, "ur2up: nop", true)]);
    }
    let tmp = ctx.pool(1)?;
    let mut items = Vec::new();
    for q in 0..7u32 {
        if (mask >> q) & 1 != 0 {
            let p = ctx.p(q)?;
            let bit = 1u32 << (q + shift);
            let test = assemble::assemble(
                "lop3_lut__RuIR_RIR",
                &[
                    ("Pu", Int(7)),
                    ("Pp", Int(7)),
                    ("Pp_not", Int(1)),
                    ("Rd", Int(tmp)),
                    ("Ra", Int(r_src)),
                    ("Sb", Int(bit)),
                    ("Rc", Int(255)),
                    ("imm8", Int(0xc0)),
                ],
            )
            .ok_or_else(|| Refused("cannot assemble LOP3 for UR2UP".into()))?;
            let init_w = if items.is_empty() { wait } else { 0 };
            items.push(Item::new(test | init_w, i, "ur2up: mask", true));
            let cmp = assemble::assemble(
                "isetp__RRR_RR",
                &[
                    ("Pg", Int(pg)),
                    ("Pg_not", Int(pg_not)),
                    ("Pu", Int(p)),
                    ("Ra", Int(tmp)),
                    ("Rb", Int(255)),
                    ("icmp", Str("NE")),
                    ("fmt", Str("U32")),
                    ("bop", Str("AND")),
                ],
            )
            .ok_or_else(|| Refused("cannot assemble ISETP for UR2UP".into()))?;
            items.push(Item::new(cmp, i, "ur2up: pred", true));
        }
    }
    let last = items.last_mut().unwrap();
    last.word = (last.word & !(31u128 << USCHED)) | (d.word & (31u128 << USCHED));
    Ok(items)
}

/// `BRXU URa, offset`: indirect branch through a uniform 64-bit register pair, mapped to
/// Volta's `BRX Ra, offset` on the pair's ordinary registers.
fn translate_brxu(ctx: &mut Ctx, i: usize, d: &Decoded, wait: u128) -> Result<Vec<Item>, Refused> {
    let cond = d.op_or(OP_COND, 0);
    // 0 = none, 1 = U (uniform); refuse DIV/CONV (2/3) fail-closed since Volta BRX has no cond field.
    if !matches!(cond, 0 | 1) {
        return Err(Refused(format!("BRXU with cond={} at 0x{:x}", cond, 16 * i)));
    }
    let ura = d.op_or(OP_URA, 63);
    let r_addr = ctx.r(ura)?;
    let mut word = assemble::assemble_vf_class(
        "brx_",
        &[
            ("Pg", d.op_or(OP_PG, 7)),
            ("Pg@not", d.op_or(OP_PG_AT_NOT, 0)),
            ("depth", d.op_or_name("depth", 0)),
            ("Pp", d.op_or(OP_PP, 7)),
            ("Pp@not", d.op_or(OP_PP_AT_NOT, 0)),
            ("Ra", r_addr),
        ],
    )
    .ok_or_else(|| Refused(format!("cannot assemble BRX for BRXU at 0x{:x}", 16 * i)))?;
    // Copy raw 48-bit signed relative offset (field 47, same position on sm_75 and sm_70).
    let raw_off = crate::field::get(47, d.word);
    word = crate::field::put(47, word, raw_off);
    word = ((word & !(31u128 << USCHED)) | (d.word & (31u128 << USCHED))) | wait;
    Ok(vec![Item::new(word, i, "ordinary registers", true)])
}

/// Uniform-register source forms of `F2F`, `F2I`, and `I2F` not covered by `RULE_OF` (e.g.,
/// `f2f_f32_downconvert__RUR_RUR` because `dstfmt.srcfmt` widened from 4 bits on sm_70 to
/// 5 bits on sm_75). Rewrites directly to the matching Volta `RRR`/`Rb` class and wraps
/// with `late(...)` since `F2F`/`F2I`/`I2F` are `MioFast` late readers.
fn translate_ur_convert(ctx: &mut Ctx, i: usize, d: &Decoded) -> Result<Option<Vec<Item>>, Refused> {
    let target = match d.name {
        "f2f_f32_downconvert__RUR_RUR" => "f2f_f32_downconvert__RRR_RRR",
        "f2f_f32_upconvert__RUR_RUR" => "f2f_f32_upconvert__RRR_RRR",
        "f2f_f64_downconvert__RUR_RUR" => "f2f_f64_downconvert__RRR_RRR",
        "f2f_f64_upconvert__R_UR16_R_RUR" => "f2f_f64_upconvert__R_R16_R_RRR",
        "f2f_f64_upconvert__R_UR32_R_RUR" => "f2f_f64_upconvert__R_R32_R_RRR",
        "f2i__URb_16b" => "f2i__Rb_16b",
        "f2i__URb_32b" => "f2i__Rb_32b",
        "f2i__URb_64b" => "f2i__Rb_64b",
        "f2i_Rd64__URb_16b" => "f2i_Rd64__Rb_16b",
        "f2i_Rd64__URb_32b" => "f2i_Rd64__Rb_32b",
        "f2i_Rd64__URb_64b" => "f2i_Rd64__Rb_64b",
        "i2f_Rd64__UR_8b" => "i2f_Rd64__Rb_8b",
        _ => return Ok(None),
    };
    let w = d.word;
    let urb = d.op_or(OP_URB, 63);
    let rb = ctx.r(urb)?;
    let mut ops: Vec<(&str, u32)> = vec![
        ("Pg", d.op_or(OP_PG, 7)),
        ("Pg@not", d.op_or(OP_PG_AT_NOT, 0)),
        ("Rd", d.op_or(OP_RD, 255)),
        ("Rb", rb),
        ("rnd", d.op_or_name("rnd", 0)),
        ("src_rel_sb", ((w >> READ_BARRIER) & 7) as u32),
        ("dst_wr_sb", ((w >> WRITE_BARRIER) & 7) as u32),
    ];
    if d.mnemonic == "F2F" {
        // sm_75 field 56 = bits [85, 84, 77, 76, 75]; sm_70 field 62 = bits [85, 84, 76, 75].
        if (w >> 77) & 1 != 0 {
            return Err(Refused(format!(
                "{} at 0x{:x} uses a format sm_70 does not have",
                d.name,
                16 * i
            )));
        }
        let dst_src_fmt = crate::field::get(62, w) as u32;
        ops.push(("ftz", d.op_or_name("ftz", 0)));
        ops.push(("dstfmt.srcfmt", dst_src_fmt));
        ops.push(("Rb@absolute", d.op_or_name("URb@absolute", 0)));
        ops.push(("Rb@negate", d.op_or_name("URb@negate", 0)));
        if d.has_op_name("hsel") {
            ops.push(("hsel", d.op_or_name("hsel", 0)));
        }
    } else if d.mnemonic == "F2I" {
        ops.push(("ftz", d.op_or_name("ftz", 0)));
        ops.push(("dstfmt", d.op_or(OP_DSTFMT, 0)));
        ops.push(("srcfmt", d.op_or(OP_SRCFMT, 0)));
        ops.push(("ntz", d.op_or_name("ntz", 0)));
        ops.push(("Rb@absolute", d.op_or_name("URb@absolute", 0)));
        ops.push(("Rb@negate", d.op_or_name("URb@negate", 0)));
        if d.has_op_name("hsel") {
            ops.push(("hsel", d.op_or_name("hsel", 0)));
        }
    } else if d.mnemonic == "I2F" {
        ops.push(("dstfmt", d.op_or(OP_DSTFMT, 0)));
        ops.push(("srcfmt", d.op_or(OP_SRCFMT, 0)));
        if d.has_op_name("bsel") {
            ops.push(("bsel", d.op_or_name("bsel", 0)));
        }
    }
    let out = assemble::assemble_vf_class(target, &ops)
        .ok_or_else(|| Refused(format!("cannot assemble {} for {} at 0x{:x}", target, d.name, 16 * i)))?;
    let out = (out & !SCHEDULING) | (w & SCHEDULING);
    if ctx.dec70.decode(out).is_none() {
        return Err(Refused(format!(
            "{} at 0x{:x} has a value that sm_70 does not have",
            d.name,
            16 * i
        )));
    }
    Ok(Some(vec![late(target, out, i, "ordinary registers")?]))
}

/// Uniform bit-manipulation instructions (`UFLO`, `UBREV`, `UPOPC`) lowered to their
/// ordinary Volta equivalents (`FLO`, `BREV`, `POPC`) via `assemble_vf_class_strict`.
fn translate_uniform_bitop(ctx: &mut Ctx, i: usize, d: &Decoded) -> Result<Option<Vec<Item>>, Refused> {
    let target = match d.name {
        "uflo__URURUR_URURUR" => "flo__RRR_RRR",
        "uflo__URuIUR_URuIR" => "flo__RuIR_RIR",
        "ubrev__URURUR_URUR" => "brev__RRR_RRR",
        "ubrev__URuIUR_URI" => "brev__RuIR_RIR",
        "upopc__URURUR_URUUR" => "popc__RRR_RRR",
        "upopc__URuIUR_URIR" => "popc__RuIR_RIR",
        _ => return Ok(None),
    };
    let w = d.word;
    let mut ops_owned: Vec<(String, u32)> = Vec::with_capacity(d.ops.len() + 2);
    for &(name_id, val) in &d.ops {
        let oname = OP_NAMES[name_id as usize];
        if oname.starts_with("TABLES_opex_")
            || matches!(
                oname,
                "req_bit_set"
                    | "usched_info"
                    | "batch_t"
                    | "pm_pred"
                    | "reuse_src_a"
                    | "reuse_src_b"
                    | "reuse_src_c"
                    | "reuse_src_e"
            )
        {
            continue;
        }
        match oname {
            "URd" => ops_owned.push(("Rd".to_string(), ctx.r(val)?)),
            "URb" => ops_owned.push(("Rb".to_string(), ctx.r(val)?)),
            "UPg" => ops_owned.push(("Pg".to_string(), ctx.p(val)?)),
            "UPg@not" => ops_owned.push(("Pg@not".to_string(), val)),
            "UPu" => ops_owned.push(("Pu".to_string(), ctx.p(val)?)),
            "URb@invert" => ops_owned.push(("Rb@invert".to_string(), val)),
            "URb@not" => ops_owned.push(("Rb@not".to_string(), val)),
            "src_rel_sb" | "dst_wr_sb" => ops_owned.push((oname.to_string(), val)),
            _ => ops_owned.push((oname.to_string(), val)),
        }
    }
    let refs: Vec<(&str, u32)> = ops_owned.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    let out = assemble::assemble_vf_class_strict(target, &refs).ok_or_else(|| {
        Refused(format!(
            "cannot assemble {} for {} at 0x{:x}",
            target,
            d.name,
            16 * i
        ))
    })?;
    let mut out = (out & !SCHEDULING) | (w & SCHEDULING);
    let Some(after_d) = ctx.dec70.decode(out) else {
        return Err(Refused(format!(
            "{} at 0x{:x} has a value that sm_70 does not have",
            d.name,
            16 * i
        )));
    };
    let mut await_write = false;
    if super::LATE_WRITER_KINDS.contains(&after_d.kind) && ((out >> WRITE_BARRIER) & 7) == 7 {
        let writes_reg = after_d
            .writes
            .iter()
            .any(|&(letter, r)| letter == crate::decode::LETTER_R && r != 255);
        let writes_borrowed = ctx.borrow.as_ref().is_some_and(|b| {
            after_d
                .writes
                .iter()
                .any(|&(letter, r)| letter == crate::decode::LETTER_R && r != 255 && b.used.contains(&r))
        });
        let upgraded_writer = !super::LATE_WRITER_KINDS.contains(&d.kind) && writes_reg;
        if writes_borrowed || upgraded_writer {
            out = (out & !(7 << WRITE_BARRIER)) | (u128::from(ARRIVES) << WRITE_BARRIER);
            await_write = upgraded_writer;
        }
    }
    let reads_uniform_reg = d.reads.iter().any(|&(l, r, _)| l == LETTER_U && r != 63);
    let mut item = if after_d.kind.is_late() && reads_uniform_reg {
        late(target, out, i, "ordinary registers")?
    } else {
        Item::new(out, i, "ordinary registers", true)
    };
    if await_write {
        item.also.push(ARRIVES);
    }
    Ok(Some(vec![item]))
}

/// `I2IP.{U8,S8,U16,S16,U4,S4,U2,S2}.S32.SAT Rd, Ra, Rb/Sb/URb/Cb, Rc`:
/// saturate two signed 32-bit integers (`Ra`, `B`) to the narrow target width and pack into
/// the low bits of `Rd` (`B` lowest, then `A`, with upper bits shifted from `Rc`).
fn translate_i2ip(
    ctx: &mut Ctx,
    i: usize,
    d: &Decoded,
    guard: &[(&str, assemble::OpVal)],
    wait: u128,
) -> Result<Vec<Item>, Refused> {
    use assemble::OpVal::{Int, Str};
    let asm = assemble::assemble;
    let dstfmt = d.op_or(OP_DSTFMT, 0);
    let (bits, lo, hi): (u32, i32, i32) = match dstfmt {
        0 => (8, 0, 255),
        1 => (8, -128, 127),
        2 => (16, 0, 65535),
        3 => (16, -32768, 32767),
        4 => (2, 0, 3),
        5 => (2, -2, 1),
        6 => (4, 0, 15),
        7 => (4, -8, 7),
        _ => return Err(Refused(format!("unknown I2IP format {} at 0x{:x}", dstfmt, 16 * i))),
    };
    let extract_ok = match bits {
        8 | 16 => d.op_or_name("extract_dist_limited", 0) == 0,
        4 => d.name.starts_with("i2ip_24__") && d.op_or_name("extract_24", 0) == 2,
        2 => d.name.starts_with("i2ip_28__") && d.op_or_name("extract_28", 0) == 3,
        _ => false,
    };
    if !extract_ok {
        return Err(Refused(format!("unsupported I2IP extract form {} at 0x{:x}", d.name, 16 * i)));
    }

    let (p, saved) = ctx.predicates.scratch_at[&i];
    let pair = ctx.pool(2)?;
    let (ta, tb) = (pair, pair + 1);
    let rd = d.op_or(OP_RD, 255);
    let ra = d.op_or(OP_RA, 255);
    let rc = d.op_or(OP_RC, 255);

    let mut new: Vec<Item> = Vec::new();
    let mut push = |word: u128, what: &'static str| {
        let init_w = if new.is_empty() { wait } else { 0 };
        new.push(Item::new(word | init_w, i, what, true));
    };

    // Materialize operand B into a register (either directly Rb/r(URb) or loaded into tb).
    let b_src = if d.name.ends_with("__RRR_RRR") {
        d.op_or(OP_RB, 255)
    } else if d.name.ends_with("__RUR_RUR") {
        ctx.r(d.op_or(OP_URB, 63))?
    } else if d.name.ends_with("__RsIR_RIR") {
        let mov = assemble::assemble_vf_class("mov__RuIR_RI", &[("Rd", tb), ("Sb", d.op_or(OP_SB, 0))])
            .ok_or_else(|| Refused("cannot assemble MOV immediate for I2IP".into()))?;
        push(mov, "i2ip: imm");
        tb
    } else if d.name.ends_with("__RCR_RCR") {
        let mov = asm(
            "mov__RCR_RC",
            &[
                ("Rd", Int(tb)),
                ("Sb_bank", Int(d.op_or(OP_SB_BANK, 0))),
                ("Sb_addr", Int(d.op_or(OP_SB_ADDR, 0))),
            ],
        )
        .ok_or_else(|| Refused("cannot assemble MOV const for I2IP".into()))?;
        push(mov, "i2ip: const");
        tb
    } else {
        return Err(Refused(format!("unsupported I2IP form {} at 0x{:x}", d.name, 16 * i)));
    };

    // Helper: clamp signed 32-bit `src` to [lo, hi] into `dst`.
    let mut clamp = |dst: u32, src: u32| -> Result<(), Refused> {
        let cmp_lo = asm(
            "isetp__RsIR_RI",
            &[
                ("Pu", Int(p)),
                ("Ra", Int(src)),
                ("Sb", Int(lo as u32)),
                ("icmp", Str("LT")),
                ("fmt", Str("S32")),
                ("bop", Str("AND")),
            ],
        )
        .ok_or_else(|| Refused("cannot assemble ISETP for I2IP".into()))?;
        let sel_lo = asm(
            "sel__RuIR_RIR",
            &[
                ("Rd", Int(dst)),
                ("Ra", Int(src)),
                ("Sb", Int(lo as u32)),
                ("Pp", Int(p)),
                ("Pp_not", Int(1)),
            ],
        )
        .ok_or_else(|| Refused("cannot assemble SEL for I2IP".into()))?;
        let cmp_hi = asm(
            "isetp__RsIR_RI",
            &[
                ("Pu", Int(p)),
                ("Ra", Int(dst)),
                ("Sb", Int(hi as u32)),
                ("icmp", Str("LT")),
                ("fmt", Str("S32")),
                ("bop", Str("AND")),
            ],
        )
        .ok_or_else(|| Refused("cannot assemble ISETP for I2IP".into()))?;
        let sel_hi = asm(
            "sel__RuIR_RIR",
            &[
                ("Rd", Int(dst)),
                ("Ra", Int(dst)),
                ("Sb", Int(hi as u32)),
                ("Pp", Int(p)),
                ("Pp_not", Int(0)),
            ],
        )
        .ok_or_else(|| Refused("cannot assemble SEL for I2IP".into()))?;
        push(cmp_lo, "i2ip: clamp lo");
        push(sel_lo, "i2ip: clamp lo");
        push(cmp_hi, "i2ip: clamp hi");
        push(sel_hi, "i2ip: clamp hi");
        Ok(())
    };

    clamp(ta, ra)?;
    clamp(tb, b_src)?;

    // Pack clamped `tb` (low) and `ta` (next) + shifted `rc` into `rd` under `guard`.
    match bits {
        16 => {
            let mut ops = guard.to_vec();
            ops.extend([
                ("Rd", Int(rd)),
                ("Ra", Int(tb)),
                ("Sb", Int(0x5410)),
                ("Rc", Int(ta)),
            ]);
            let w = asm("prmt__RuIR_RIR", &ops).ok_or_else(|| Refused("cannot assemble PRMT for I2IP".into()))?;
            push(w, "i2ip: pack16");
        }
        8 => {
            let w1 = asm(
                "prmt__RuIR_RIR",
                &[("Rd", Int(ta)), ("Ra", Int(tb)), ("Sb", Int(0x0040)), ("Rc", Int(ta))],
            )
            .ok_or_else(|| Refused("cannot assemble PRMT for I2IP".into()))?;
            push(w1, "i2ip: pack8");
            let mut ops = guard.to_vec();
            ops.extend([
                ("Rd", Int(rd)),
                ("Ra", Int(ta)),
                ("Sb", Int(0x5410)),
                ("Rc", Int(rc)),
            ]);
            let w2 = asm("prmt__RuIR_RIR", &ops).ok_or_else(|| Refused("cannot assemble PRMT for I2IP".into()))?;
            push(w2, "i2ip: insert8");
        }
        4 | 2 => {
            let mask_val = (1u32 << bits) - 1;
            let mask_op = |r: u32| {
                asm(
                    "lop3_lut__RuIR_RIR",
                    &[
                        ("Pu", Int(7)),
                        ("Pp", Int(7)),
                        ("Pp_not", Int(1)),
                        ("Rd", Int(r)),
                        ("Ra", Int(r)),
                        ("Sb", Int(mask_val)),
                        ("Rc", Int(255)),
                        ("imm8", Int(0xc0)),
                    ],
                )
            };
            push(
                mask_op(ta).ok_or_else(|| Refused("cannot assemble LOP3 for I2IP".into()))?,
                "i2ip: mask",
            );
            push(
                mask_op(tb).ok_or_else(|| Refused("cannot assemble LOP3 for I2IP".into()))?,
                "i2ip: mask",
            );
            let comb = asm(
                "lea_lo_noimm__RRR_RRR",
                &[("Rd", Int(ta)), ("Ra", Int(ta)), ("Rb", Int(tb)), ("scaleU5", Int(bits))],
            )
            .ok_or_else(|| Refused("cannot assemble LEA for I2IP".into()))?;
            push(comb, "i2ip: pack narrow");
            let shf = asm(
                "shf__RuIR_RIR",
                &[
                    ("Rd", Int(tb)),
                    ("Ra", Int(rc)),
                    ("Sb", Int(2 * bits)),
                    ("Rc", Int(255)),
                    ("dir", Str("L")),
                    ("hilo", Str("LO")),
                    ("fmt", Str("U32")),
                ],
            )
            .ok_or_else(|| Refused("cannot assemble SHF for I2IP".into()))?;
            push(shf, "i2ip: shift c");
            let mut ops = guard.to_vec();
            ops.extend([
                ("Pu", Int(7)),
                ("Pp", Int(7)),
                ("Pp_not", Int(1)),
                ("Rd", Int(rd)),
                ("Ra", Int(tb)),
                ("Rb", Int(ta)),
                ("Rc", Int(255)),
                ("imm8", Int(0xfc)),
            ]);
            let fin =
                asm("lop3_lut__RRR_RRR", &ops).ok_or_else(|| Refused("cannot assemble LOP3 for I2IP".into()))?;
            push(fin, "i2ip: insert narrow");
        }
        _ => unreachable!(),
    }

    let last = new.last_mut().unwrap();
    last.word = (last.word & !(31u128 << USCHED)) | (d.word & (31u128 << USCHED));
    if let Some(k) = saved {
        new.insert(0, ctx.saved(k, p, i)?);
        new.push(ctx.given_back(k, p, i)?);
    }
    Ok(new)
}

fn translate_imnmx(
    ctx: &mut Ctx,
    i: usize,
    d: &Decoded,
    guard: &[(&str, assemble::OpVal)],
    wait: u128,
) -> Result<Vec<Item>, Refused> {
    if d.op_or(OP_PP, 7) != 7 {
        return Err(Refused(format!(
            "IMNMX under a predicate that is not constant at 0x{:x}",
            16 * i
        )));
    }
    let (p, saved) = ctx.predicates.scratch_at[&i];
    let larger = d.op_or(OP_PP_AT_NOT, 0);
    let fmt_val = d.op_or(OP_FMT, 0);
    // FMT enum for IMNMX: 0=U32, 1=S32
    let fmt_name = match fmt_val {
        0 => "U32".to_string(),
        1 => "S32".to_string(),
        _ => fmt_val.to_string(),
    };

    let name = d.name;
    let (compare, select) = if name.ends_with("__RRR_RRR") || name.ends_with("__RUR_RUR") {
        let b = if d.has_op(OP_URB) {
            ctx.r(d.op_or(OP_URB, 63))?
        } else {
            d.op_or(OP_RB, 255)
        };
        let cmp = assemble::assemble(
            "isetp__RRR_RR",
            &[
                ("Pu", assemble::OpVal::Int(p)),
                ("Ra", assemble::OpVal::Int(d.op_or(OP_RA, 255))),
                ("Rb", assemble::OpVal::Int(b)),
                ("icmp", assemble::OpVal::Str("LT")),
                ("fmt", assemble::OpVal::Str(&fmt_name)),
                ("bop", assemble::OpVal::Str("AND")),
            ],
        )
        .ok_or_else(|| Refused("cannot assemble ISETP for IMNMX".into()))?;
        let mut ops = guard.to_vec();
        ops.extend([
            ("Rd", assemble::OpVal::Int(d.op_or(OP_RD, 255))),
            ("Ra", assemble::OpVal::Int(d.op_or(OP_RA, 255))),
            ("Rb", assemble::OpVal::Int(b)),
            ("Pp", assemble::OpVal::Int(p)),
            ("Pp_not", assemble::OpVal::Int(larger)),
        ]);
        let sel =
            assemble::assemble("sel__RRR_RRR", &ops).ok_or_else(|| Refused("cannot assemble SEL for IMNMX".into()))?;
        (cmp, sel)
    } else if name.ends_with("__RsIR_RIR") {
        let cmp = assemble::assemble(
            "isetp__RsIR_RI",
            &[
                ("Pu", assemble::OpVal::Int(p)),
                ("Ra", assemble::OpVal::Int(d.op_or(OP_RA, 255))),
                ("Sb", assemble::OpVal::Int(d.op_or(OP_SB, 0))),
                ("icmp", assemble::OpVal::Str("LT")),
                ("fmt", assemble::OpVal::Str(&fmt_name)),
                ("bop", assemble::OpVal::Str("AND")),
            ],
        )
        .ok_or_else(|| Refused("cannot assemble ISETP for IMNMX".into()))?;
        let mut ops = guard.to_vec();
        ops.extend([
            ("Rd", assemble::OpVal::Int(d.op_or(OP_RD, 255))),
            ("Ra", assemble::OpVal::Int(d.op_or(OP_RA, 255))),
            ("Sb", assemble::OpVal::Int(d.op_or(OP_SB, 0))),
            ("Pp", assemble::OpVal::Int(p)),
            ("Pp_not", assemble::OpVal::Int(larger)),
        ]);
        let sel =
            assemble::assemble("sel__RuIR_RIR", &ops).ok_or_else(|| Refused("cannot assemble SEL for IMNMX".into()))?;
        (cmp, sel)
    } else if name.ends_with("__RCR_RCR") {
        let cmp_ops = vec![
            ("Pu", assemble::OpVal::Int(p)),
            ("Ra", assemble::OpVal::Int(d.op_or(OP_RA, 255))),
            ("icmp", assemble::OpVal::Str("LT")),
            ("fmt", assemble::OpVal::Str(&fmt_name)),
            ("bop", assemble::OpVal::Str("AND")),
            ("Sb_bank", assemble::OpVal::Int(d.op_or(OP_SB_BANK, 0))),
            ("Sb_addr", assemble::OpVal::Int(d.op_or(OP_SB_ADDR, 0))),
        ];
        let cmp = assemble::assemble("isetp__RCR_RC", &cmp_ops)
            .ok_or_else(|| Refused("cannot assemble ISETP for IMNMX".into()))?;
        let mut ops = guard.to_vec();
        ops.extend([
            ("Rd", assemble::OpVal::Int(d.op_or(OP_RD, 255))),
            ("Ra", assemble::OpVal::Int(d.op_or(OP_RA, 255))),
            ("Pp", assemble::OpVal::Int(p)),
            ("Pp_not", assemble::OpVal::Int(larger)),
            ("Sb_bank", assemble::OpVal::Int(d.op_or(OP_SB_BANK, 0))),
            ("Sb_addr", assemble::OpVal::Int(d.op_or(OP_SB_ADDR, 0))),
        ]);
        let sel =
            assemble::assemble("sel__RCR_RCR", &ops).ok_or_else(|| Refused("cannot assemble SEL for IMNMX".into()))?;
        (cmp, sel)
    } else {
        return Err(Refused(format!("this form of IMNMX: {}", name)));
    };

    let select = (select & !(31u128 << USCHED))
        | (d.word & (31u128 << USCHED))
        | if !name.ends_with("RUR") { d.word & REUSE } else { 0 };
    let mut new = vec![
        Item::new(compare | wait, i, "comparison", true),
        Item::new(select | wait, i, "selection", true),
    ];
    if let Some(k) = saved {
        // (Every predicate holds something there: the one it computes into is saved around it.)
        new.insert(0, ctx.saved(k, p, i)?);
        new.push(ctx.given_back(k, p, i)?);
    }
    Ok(new)
}

fn translate_stride(ctx: &mut Ctx, i: usize, d: &Decoded, wait: u128) -> Result<Vec<Item>, Refused> {
    let stride_val = d.op_or(OP_STRIDE, 0);
    let shift = match stride_val {
        1 => 2,
        2 => 3,
        3 => 4,
        _ => return Err(Refused(format!("unknown stride {}", stride_val))),
    };
    let ra = d.op_or(OP_RA, 255);
    let is_borrowed = ctx.pool_at.is_none() && ctx.borrow.is_some();
    if ra < 255
        && let Some(shadow) = ctx.reuse_scaled_addr(ra, shift)
    {
        let mut plain = put_operand(d, OP_STRIDE, 0, 75)?;
        plain = put_operand_on_word(d, plain, OP_RA, shadow as u64, 75)?;
        let announced = read_announced(d.name, plain & !REUSE, i)?;
        let mut mem_item = Item::new(announced | wait, i, "on the product", true);
        mem_item.lazy_rd_reg = Some(shadow);
        ctx.scaled_set_this_inst = Some((ra, shift, shadow, is_borrowed));
        return Ok(vec![mem_item]);
    }
    // The register times the stride in the pool, then the plain instruction on it.
    let shadow = ctx.pool(1)?;
    let scale = assemble::assemble(
        "shf__RuIR_RIR",
        &[
            ("Rd", assemble::OpVal::Int(shadow)),
            ("Ra", assemble::OpVal::Int(ra)),
            ("Sb", assemble::OpVal::Int(shift)),
            ("Rc", assemble::OpVal::Int(255)),
            ("dir", assemble::OpVal::Str("L")),
            ("fmt", assemble::OpVal::Str("U32")),
        ],
    )
    .ok_or_else(|| Refused("cannot assemble SHF for stride".into()))?;
    let mut plain = put_operand(d, OP_STRIDE, 0, 75)?;
    plain = put_operand_on_word(d, plain, OP_RA, shadow as u64, 75)?;
    let announced = read_announced(d.name, plain & !REUSE, i)?;
    let mut mem_item = Item::new(announced, i, "on the product", true);
    mem_item.lazy_rd_reg = Some(shadow);
    ctx.scaled_set_this_inst = Some((ra, shift, shadow, is_borrowed));
    Ok(vec![Item::new(scale | wait, i, "stride", true), mem_item])
}

fn translate_uldc(ctx: &mut Ctx, i: usize, d: &Decoded, w: u128) -> Result<Vec<Item>, Refused> {
    let sz_val = d.op_or(OP_SZ, 0);
    let urd = d.op_or(OP_URD, 63);
    let sa_bank = d.op_or(OP_SA_BANK, 0);
    let sa_addr = d.op_or(OP_SA_ADDR, 0);

    let upg = d.op_or(OP_UPG, 7);
    let upg_not = d.op_or(OP_UPG_AT_NOT, 0);
    let guard = vec![
        ("Pg", assemble::OpVal::Int(ctx.p(upg)?)),
        ("Pg_not", assemble::OpVal::Int(upg_not)),
    ];

    // Determine size from enum value (SZ_U8_S8_U16_S16_32_64 enum of uldc_const__RCR)
    let sizes: Vec<&str> = match sz_val {
        0 => vec!["U8"],
        1 => vec!["S8"],
        2 => vec!["U16"],
        3 => vec!["S16"],
        4 => vec!["32"],
        5 => vec!["64"],
        _ => vec![],
    };
    let small = sizes.iter().find(|&&s| matches!(s, "U8" | "S8" | "U16" | "S16"));
    if let Some(kind) = small {
        if ctx.is_remat_elided(i, 0) {
            let nop = with_stall(NOP, 1, false) | (w & (63u128 << WAIT));
            return Ok(vec![Item::new(nop, i, "remat: elided", true)]);
        }
        let bits: u32 = kind[1..].parse().unwrap_or(8);
        let at = sa_addr % 4;
        if at * 8 + bits > 32 {
            return Err(Refused(format!(
                "ULDC of bytes that straddle two words at 0x{:x}",
                16 * i
            )));
        }
        let r = ctx.r(urd)?;
        let mut out = vec![];
        let mut ops = guard.clone();
        ops.push(("Rd", assemble::OpVal::Int(r)));
        ops.push(("Sb_bank", assemble::OpVal::Int(sa_bank)));
        ops.push(("Sb_addr", assemble::OpVal::Int(sa_addr / 4)));
        out.push(Item::new(
            assemble::assemble("mov__RCR_RC", &ops).ok_or_else(|| Refused("cannot assemble MOV for ULDC".into()))?,
            i,
            "constant",
            true,
        ));
        let signed = kind.starts_with('S');
        // Extract and zero-/sign-extend in one PRMT instead of two SHFs:
        // bytes 0..=3 select from Ra (Rd), byte 4 selects 0 from Rc (RZ),
        // and bytes 8..=11 sign-extend byte (n - 8) of Ra.
        let selector = match (bits, signed) {
            (8, false) => 0x4440 | at,
            (8, true) => ((8 + at) * 0x1110) | at,
            (16, false) => 0x4400 | ((at + 1) << 4) | at,
            (16, true) => ((8 + at + 1) * 0x1100) | ((at + 1) << 4) | at,
            _ => unreachable!(),
        };
        let mut ops2 = guard.clone();
        ops2.extend([
            ("Rd", assemble::OpVal::Int(r)),
            ("Ra", assemble::OpVal::Int(r)),
            ("Sb", assemble::OpVal::Int(selector)),
            ("Rc", assemble::OpVal::Int(255)),
        ]);
        let last = assemble::assemble("prmt__RuIR_RIR", &ops2)
            .ok_or_else(|| Refused("cannot assemble PRMT for ULDC".into()))?;
        let last = (last & !(31u128 << USCHED)) | (w & (31u128 << USCHED));
        out.push(Item::new(last, i, "bytes", true));
        return Ok(out);
    }

    if !sizes.iter().any(|&s| s == "32" || s == "64") {
        return Err(Refused(format!("ULDC of {} bits at 0x{:x}", sizes.join("/"), 16 * i)));
    }
    if !sa_addr.is_multiple_of(4) {
        return Err(Refused(format!(
            "ULDC of a constant that is not at a multiple of 4 at 0x{:x}",
            16 * i
        )));
    }
    let is_64 = sizes.contains(&"64");
    let n_halves = if is_64 { 2 } else { 1 };
    let mut out = vec![];
    for half in 0..n_halves {
        if ctx.is_remat_elided(i, half) {
            continue;
        }
        let mut ops = guard.clone();
        ops.push(("Rd", assemble::OpVal::Int(ctx.r(urd + half)?)));
        ops.push(("Sb_bank", assemble::OpVal::Int(sa_bank)));
        ops.push(("Sb_addr", assemble::OpVal::Int(sa_addr / 4 + half)));
        out.push(Item::new(
            assemble::assemble("mov__RCR_RC", &ops).ok_or_else(|| Refused("cannot assemble MOV for ULDC".into()))?,
            i,
            "constant",
            true,
        ));
    }
    if out.is_empty() {
        let nop = with_stall(NOP, 1, false) | (w & (63u128 << WAIT));
        return Ok(vec![Item::new(nop, i, "remat: elided", true)]);
    }
    let last = out.last_mut().unwrap();
    last.word = (last.word & !(31u128 << USCHED)) | (w & (31u128 << USCHED));
    Ok(out)
}

/// A constant at a place that a uniform register gives. Turing has it at once. On Volta a load of
/// constants brings it some cycles later and says so on a scoreboard, which what follows was not
/// written to wait for: an instruction that does nothing waits for it there. (By then the load has
/// long read the register: it needs no copy.)
fn translate_uldc_at_index(ctx: &mut Ctx, i: usize, d: &Decoded, wait: u128) -> Result<Vec<Item>, Refused> {
    use assemble::OpVal::Int;
    if d.op_or(OP_URA, 63) == 63 {
        return Err(Refused(format!(
            "ULDC at an index that is the zero register at 0x{:x}",
            16 * i
        )));
    }
    let guard = ctx.p(d.op_or(OP_UPG, 7))?;
    let to = ctx.r(d.op_or(OP_URD, 63))?;
    let index = ctx.r(d.op_or(OP_URA, 63))?;
    let load = assemble::assemble(
        "ldc__RaNonRZ",
        &[
            ("Pg", Int(guard)),
            ("Pg_not", Int(d.op_or(OP_UPG_AT_NOT, 0))),
            ("sz", Int(d.op_or(OP_SZ, 0))),
            ("Rd", Int(to)),
            ("Ra", Int(index)),
            ("Sa_bank", Int(d.op_or(OP_SA_BANK, 0))),
            ("Ra_offset", Int(d.op_or(OP_SA_OFFSET, 0))),
            ("dst_wr_sb", Int(ARRIVES)),
        ],
    )
    .ok_or_else(|| Refused("cannot assemble LDC for ULDC".into()))?;
    let arrived =
        (with_stall(NOP, 1, false) & !(31u128 << USCHED)) | (d.word & (31u128 << USCHED)) | (1u128 << (WAIT + ARRIVES));
    Ok(vec![
        Item::new(load | wait, i, "constant at an index", true),
        Item::new(arrived, i, "until it is there", true),
    ])
}

/// The same global load as `d`, with the sm_70 cache and scope table. The e, size, weak or
/// constant state, scope and cop fields are the sm_70 ones; the data, guard and scoreboards are
/// the instruction's. None for a size or state that this does not know.
pub(super) fn sm70_ldg_without_hints(d: &Decoded) -> Option<u128> {
    sm70_ldg(d, d.op_or(OP_PG, 7), d.op_or(OP_PG_AT_NOT, 0))
}

/// The same global load as `d` with the given guard, and with the sm_70 cache and scope table.
fn sm70_ldg(d: &Decoded, pg: u32, pg_not: u32) -> Option<u128> {
    if d.op_or_name("private", 0) != 0 {
        return None;
    }
    let e = match d.op_or(OP_E, 255) {
        0 => "noe",
        1 => "E",
        _ => return None,
    };
    let sz = match d.op_or(OP_SZ, 255) {
        4 => "_32",
        5 => "_64",
        6 => "_128",
        _ => return None,
    };
    let sem = match d.op_or(OP_SEM, 255) {
        0 => "CONSTANT",
        1 => "WEAK",
        2 => "STRONG",
        3 => "MMIO",
        _ => return None,
    };
    let sco = match d.op_or(OP_SCO, 255) {
        0 => "CTA",
        1 => "SM",
        2 => "GPU",
        3 => "SYS",
        _ => return None,
    };
    let cop = match d.op_or(OP_COP, 255) {
        0 => "EF",
        1 => "EN",
        2 => "EL",
        3 => "LU",
        4 => "EU",
        5 => "NA",
        _ => return None,
    };
    let word = assemble::assemble(
        "ldg__sImmOffset",
        &[
            ("e", assemble::OpVal::Str(e)),
            ("sz", assemble::OpVal::Str(sz)),
            ("sem", assemble::OpVal::Str(sem)),
            ("sco", assemble::OpVal::Str(sco)),
            ("cop", assemble::OpVal::Str(cop)),
            ("Pu", assemble::OpVal::Int(d.op_or(OP_PU, 7))),
            ("Rd", assemble::OpVal::Int(d.op_or(OP_RD, 255))),
            ("Ra", assemble::OpVal::Int(d.op_or(OP_RA, 255))),
            ("Ra_offset", assemble::OpVal::Int(d.op_or(OP_RA_OFFSET, 0))),
            ("Pg", assemble::OpVal::Int(pg)),
            ("Pg_not", assemble::OpVal::Int(pg_not)),
            ("src_rel_sb", assemble::OpVal::Int(d.op_or(OP_SRC_REL_SB, 7))),
            ("dst_wr_sb", assemble::OpVal::Int(d.op_or(OP_DST_WR_SB, 7))),
        ],
    )?;
    // The batch and the wait hint of the original scheduling table are the load's own, and the
    // same table on both architectures: the rebuilt load keeps them.
    let table = "TABLES_opex_0(batch_t,usched_info)";
    let value = d.op_or_name(table, 0);
    if value == 0 {
        return Some(word);
    }
    put_operand_by_class("ldg__sImmOffset", word, table, u64::from(value), false).ok()
}

/// A Turing global load whose sm_70 form is not the same word: the cache/scope table it carries
/// is not sm_70's, and it may name a zero-fill predicate (Pnz). The word is rebuilt with sm_70's
/// table. When Pnz is named, the load is done where the predicate holds and the destinations
/// are set to zero elsewhere, as ptxas writes such a load for Volta itself.
fn translate_ldg_without_hints(ctx: &mut Ctx<'_>, i: usize, d: &Decoded) -> Result<Vec<Item>, Refused> {
    let fill = d.op_or_name("TABLES_Pnz_0(Pnz@not,Pnz)", 0);
    let no_translation = || {
        Refused(format!(
            "no translation for the Turing global load's cache or scope at 0x{:x}",
            16 * i
        ))
    };
    if fill == 0 {
        let word = sm70_ldg_without_hints(d).ok_or_else(no_translation)?;
        if ctx.dec70.decode(word).is_none() {
            return Err(no_translation());
        }
        return Ok(vec![Item::new(word, i, "without its cache hint", true)]);
    }
    if d.op_or(OP_PG, 7) != 7 || d.op_or(OP_PG_AT_NOT, 0) != 0 {
        return Err(Refused(format!(
            "a Turing global load with a guard and a zero-fill predicate at 0x{:x}",
            16 * i
        )));
    }
    // The table of Pnz: 0 is PT, 1 to 7 are P6 down to P0 (the table of an operand's predicate
    // and that of the instruction's guard number them differently), bit 3 negates.
    let index = fill & 7;
    let not = (fill >> 3) & 1;
    let predicate = if index == 0 { 7 } else { 7 - index };
    let word = sm70_ldg(d, predicate, not).ok_or_else(no_translation)?;
    if ctx.dec70.decode(word).is_none() {
        return Err(no_translation());
    }
    let mut items = vec![Item::new(word, i, "zero fill: load where the predicate holds", true)];
    for &(letter, register) in &d.writes {
        if letter != crate::decode::LETTER_R {
            continue;
        }
        let zero = assemble::assemble(
            "mov__RRR_RR",
            &[
                ("Pg", assemble::OpVal::Int(predicate)),
                ("Pg_not", assemble::OpVal::Int(1 - not)),
                ("Rd", assemble::OpVal::Int(register)),
                ("Rb", assemble::OpVal::Int(255)),
            ],
        )
        .ok_or_else(|| Refused("cannot assemble MOV for a zero-filled load".into()))?;
        items.push(Item::new(zero, i, "zero fill: zeros elsewhere", true));
    }
    Ok(items)
}

/// Turing's `F2FP.F16.F32` packs two f32 values into two f16 halves of one register. Volta's
/// `F2F.F16.F32` converts one value; two of them and a PRMT pack the pair. Only the plain
/// rounding to f16 (the form the half kernels use) is translated.
fn translate_f2fp_f16(ctx: &mut Ctx<'_>, i: usize, d: &Decoded) -> Result<Vec<Item>, Refused> {
    if d.op_or(OP_DSTFMT, 0) != 0
        || d.op_or(OP_SATFINITE, 0) != 0
        || d.op_or(OP_RELU, 0) != 0
        || d.op_or(OP_MERGE, 0) != 0
        || d.op_or(OP_RNDMODE, 0) != 0
    {
        return Err(Refused(format!(
            "F2FP with a destination format or a rounding that is not translated at 0x{:x}",
            16 * i
        )));
    }
    let (rd, high, low) = (d.op_or(OP_RD, 255), d.op_or(OP_RA, 255), d.op_or(OP_RB, 255));
    if rd == 255 || low == 255 {
        return Err(Refused(format!(
            "F2FP without a destination or a low source at 0x{:x}",
            16 * i
        )));
    }
    let (pg, pg_not) = (d.op_or(OP_PG, 7), d.op_or(OP_PG_AT_NOT, 0));
    let mut items = Vec::new();
    let upper = if high == 255 {
        255
    } else if let Ok(register) = ctx.pool(1) {
        register
    } else {
        // No pool: the high half is converted in the scratch register that `parse` placed for
        // it (one per function, not one for each conversion: they do not overlap). At level 3 no
        // scratch is placed; `pool(1)` already took one register at the instruction, so reaching
        // here means none was free and `scratch_n(1)` refuses likewise.
        ctx.scratch_n(1)?
    };
    let mut convert = |dest: u32, source: u32, guarded: bool, what: &'static str| -> Result<(), Refused> {
        let mut ops = vec![
            ("dstfmt.srcfmt", assemble::OpVal::Str("F16.F32")),
            ("Rd", assemble::OpVal::Int(dest)),
            ("Rb", assemble::OpVal::Int(source)),
        ];
        if guarded {
            ops.push(("Pg", assemble::OpVal::Int(pg)));
            ops.push(("Pg_not", assemble::OpVal::Int(pg_not)));
        }
        let word = assemble::assemble("f2f_f32_downconvert__RRR_RRR", &ops)
            .ok_or_else(|| Refused("cannot assemble F2F for f2fp".into()))?;
        let word = (word & !(7u128 << WRITE_BARRIER)) | (u128::from(ARRIVES) << WRITE_BARRIER) | (63u128 << WAIT);
        let mut item = Item::new(word, i, what, true);
        item.then = Some(ARRIVES);
        items.push(item);
        Ok(())
    };
    if high != 255 {
        convert(upper, high, false, "f2fp: convert high half")?;
    }
    convert(rd, low, true, "f2fp: convert low half")?;
    let permute = assemble::assemble(
        "prmt__RuIR_RIR",
        &[
            ("Rd", assemble::OpVal::Int(rd)),
            ("Ra", assemble::OpVal::Int(rd)),
            ("Sb", assemble::OpVal::Int(0x5410)),
            ("Rc", assemble::OpVal::Int(upper)),
            ("Pg", assemble::OpVal::Int(pg)),
            ("Pg_not", assemble::OpVal::Int(pg_not)),
        ],
    )
    .ok_or_else(|| Refused("cannot assemble PRMT for f2fp".into()))?;
    // The source's write barrier is the translation's last instruction's, or none.
    let permute = (permute & !(7u128 << WRITE_BARRIER)) | ((d.word >> WRITE_BARRIER) & 7) << WRITE_BARRIER;
    items.push(Item::new(permute, i, "f2fp: pack halves", true));
    Ok(items)
}

/// Turing's `MUFU.TANH Rd, Rb`: sm_70 has no tanh. The lowering is the one the PTX path uses for
/// `tanh.approx.f32`: tanh(x) = 1 - 2/(exp(2x) + 1), from `MUFU.EX2` and `MUFU.RCP` (both on
/// sm_70), through one register of the translation. Each step waits on the previous one by its
/// scoreboard; the last step, a MUFU, signals the source's scoreboard after the destination is
/// written (a fixed-latency add cannot).
fn translate_tanh(ctx: &mut Ctx<'_>, i: usize, d: &Decoded) -> Result<Vec<Item>, Refused> {
    use assemble::OpVal::{Int, Str};
    let (rd, x) = (d.op_or(OP_RD, 255), d.op_or(OP_RB, 255));
    let (x_abs, x_neg) = (d.op_or_name("Rb@absolute", 0), d.op_or_name("Rb@negate", 0));
    let (pg, pg_not) = (d.op_or(OP_PG, 7), d.op_or(OP_PG_AT_NOT, 0));
    let src_wait = d.op_or(OP_REQ_BIT_SET, 0);
    let board = d.op_or(OP_DST_WR_SB, 7);
    let mut t = match ctx.pool(1) {
        Ok(r) => r,
        Err(_) => ctx.scratch_n(1)?,
    };
    if t == rd {
        t = ctx.take(1, Some("no scratch register apart from the destination of a MUFU.TANH"))?;
    }
    let step = |name: &str, ops: &[(&str, assemble::OpVal<'_>)], what: &'static str| -> Result<Item, Refused> {
        let word =
            assemble::assemble(name, ops).ok_or_else(|| Refused(format!("cannot assemble {name} for a MUFU.TANH")))?;
        Ok(Item::new(word, i, what, true))
    };
    let wait_arrives = Int(1 << ARRIVES);
    let mut items = vec![
        step(
            "fmul__RIR_RI",
            &[
                ("Rd", Int(t)),
                ("Ra", Int(x)),
                ("Ra_absolute", Int(x_abs)),
                ("Ra_negate", Int(x_neg)),
                ("Sb", Int(0x4038AA3B)),
                ("req_bit_set", Int(src_wait)),
            ],
            "tanh: times 2 log2 e",
        )?,
        step(
            "mufu__RRR_RR",
            &[
                ("Rd", Int(t)),
                ("Rb", Int(t)),
                ("mufuop", Str("EX2")),
                ("dst_wr_sb", Int(ARRIVES)),
            ],
            "tanh: exp 2x",
        )?,
        step(
            "fadd__RRI_RI",
            &[
                ("Rd", Int(t)),
                ("Ra", Int(t)),
                ("Sc", Int(0x3F800000)),
                ("req_bit_set", wait_arrives.clone()),
            ],
            "tanh: exp 2x plus one",
        )?,
        step(
            "mufu__RRR_RR",
            &[
                ("Rd", Int(t)),
                ("Rb", Int(t)),
                ("mufuop", Str("RCP")),
                ("dst_wr_sb", Int(ARRIVES)),
            ],
            "tanh: reciprocal",
        )?,
        step(
            "fmul__RIR_RI",
            &[
                ("Rd", Int(t)),
                ("Ra", Int(t)),
                ("Sb", Int(0xC0000000)),
                ("req_bit_set", wait_arrives),
            ],
            "tanh: twice, negated",
        )?,
        step(
            "fadd__RRI_RI",
            &[
                ("Rd", Int(rd)),
                ("Ra", Int(t)),
                ("Sc", Int(0x3F800000)),
                ("Pg", Int(pg)),
                ("Pg_not", Int(pg_not)),
            ],
            "tanh: one more",
        )?,
    ];
    if board != 7 {
        items.push(step(
            "mufu__RRR_RR",
            &[
                ("Rd", Int(t)),
                ("Rb", Int(rd)),
                ("mufuop", Str("RCP")),
                ("dst_wr_sb", Int(board)),
            ],
            "tanh: say the result is there",
        )?);
    }
    Ok(items)
}
