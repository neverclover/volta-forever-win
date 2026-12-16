//! Turing's matrix instructions: `ldsm` (ldmatrix) and `hmma` (tensor-core product).
//! Volta has neither. What stands for them is what the layer already does in program text
//! (crates/vf-ptx/src/lower.rs says why each sequence is right, and tcrun checks every
//! register of every thread against a model), as the compiler writes it for sm_70.

use std::collections::HashMap;

use crate::assemble;
use crate::decode::{Decoded, LETTER_R};
use crate::field;
use crate::generated::fields::*;
use crate::generated::special::*;
use crate::rule;

use super::context::{Ctx, apply_rule};
use super::util::{late, put_operand_by_class};
use super::{ARRIVES, Item, LATE_WRITER_KINDS, REUSE_A, REUSE_B, Refused, SEQUENCE, with_no_yield, with_stall};

// ---- Turing's matrix instructions -----------------------------------------------------------------------
// Volta has neither. What stands for them is what the layer already does in program text
// (crates/vf-ptx/src/lower.rs says why each sequence is right, and tcrun checks every
// register of every thread against a model), as the compiler writes it for sm_70.
//
// A lane is 4 * group + thread (group 0 to 7, thread 0 to 3). The instructions of a sequence
// that take their time (shuffles, loads, products) say on scoreboard SEQUENCE when their
// result is there, and what reads it waits for that: by the end of a sequence each has
// written, and so has read, and its registers are free for the next one.

/// LDSM (`ldmatrix`): each thread gets one word of each of 1, 2 or 4 matrices of 8 rows of 8
/// halves in shared memory. The address of row r of matrix m is what thread r + 8m has in the
/// address register. Plain: the thread's pair of halves in the row of its group. Transposed:
/// the halves of column `group` in the rows 2 * thread and 2 * thread + 1.
///
/// The address comes by a shuffle from the lane that holds it, into the destination itself
/// (the one destination that is the address register is shuffled last: what is issued before
/// has read by then), and plain loads follow.
///
/// A store before the load may not have read a destination yet: a store reads its registers some
/// time after it is issued, and the compiler counts on the load, a memory instruction like the
/// store, to write them after that (native code writes such a register with arithmetic only after
/// a barrier or a wait for a later memory instruction). So the first instruction of the sequence
/// that writes a destination is a shuffle, and arithmetic writes one only after waiting for the
/// shuffles: the lanes of the rows are computed in registers of the sequence, and in a
/// transposed load those of the first rows go into the destinations after the shuffles of the
/// second rows are there. (Until 2026-11-23 the lanes went into the destinations first, and a
/// store of such a register just before the load could store the lane.)
pub(super) fn translate_matrix_load(
    ctx: &mut Ctx,
    i: usize,
    d: &Decoded,
    guard: &[(&str, assemble::OpVal)],
    wait: u128,
) -> Result<Vec<Item>, Refused> {
    use assemble::OpVal::Int;
    let name = d.name;
    let sz = d.op_or(OP_SZ, 0);
    let mode = d.op_or(OP_MODE, 0);
    let num = d.op_or(OP_NUM, 0);
    if sz != 0 || !matches!(mode, 0..=1) || !matches!(num, 0..=2) {
        return Err(Refused(format!("this form of LDSM at 0x{:x}", 16 * i)));
    }
    let count = 1u32 << num;
    let transposed = mode == 1;
    let rd = d.op_or(OP_RD, 255);
    let ra = d.op_or(OP_RA, 255);
    let offset = d.op_or(OP_RA_OFFSET, 0);
    if rd == 255 || rd + count > 255 {
        return Err(Refused(format!("LDSM into no register at 0x{:x}", 16 * i)));
    }
    let uniform = if name == "ldsm__URsIR" {
        let u = ctx.r(d.op_or(OP_RA_URB, 63))?;
        if u == 255 { None } else { Some(u) }
    } else {
        None
    };
    let lane = ctx.lane()?;
    let s = ctx.scratch_n(super::parse::ldsm_scratch_need(d))?;
    ctx.clear_scratch_caches();
    let (part, group) = (s, s + 1);
    let result = d.op_or(OP_DST_WR_SB, 7);
    let w = d.word;

    let mut new: Vec<Item> = Vec::new();
    let mut add = |word: u128, what: &'static str, waits: bool| {
        // The program's waits go on the first instruction only (which is unguarded), so
        // later instructions do not serialize on SEQUENCE if the original wait included it.
        let init_wait = if new.is_empty() { wait } else { 0 };
        let wait_bits = if waits { 1u128 << (WAIT + SEQUENCE) } else { 0 };
        new.push(Item::new(word | init_wait | wait_bits, i, what, true));
    };
    let asm = assemble::assemble;
    let shf = |rd_: u32, ra_: u32, sb_: u32, rc_: u32, dir_: &str, hilo_: &str, fmt_: &str| {
        asm(
            "shf__RuIR_RIR",
            &[
                ("Rd", Int(rd_)),
                ("Ra", Int(ra_)),
                ("Sb", Int(sb_)),
                ("Rc", Int(rc_)),
                ("dir", assemble::OpVal::Str(dir_)),
                ("hilo", assemble::OpVal::Str(hilo_)),
                ("fmt", assemble::OpVal::Str(fmt_)),
            ],
        )
    };
    let lut = |rd_: u32, ra_: u32, sb_: u32, rc_: u32, imm8_: u32| {
        asm(
            "lop3_lut__RuIR_RIR",
            &[
                ("Pu", Int(7)),
                ("Pp", Int(7)),
                ("Pp_not", Int(1)),
                ("Rd", Int(rd_)),
                ("Ra", Int(ra_)),
                ("Sb", Int(sb_)),
                ("Rc", Int(rc_)),
                ("imm8", Int(imm8_)),
            ],
        )
    };

    add(
        shf(group, 255, 2, lane, "R", "HI", "U32").ok_or_else(|| Refused("cannot assemble SHF for LDSM".into()))?,
        "group",
        false,
    );

    // The one destination that is the address register comes last, and has its lane in a scratch register.
    let mut order: Vec<u32> = (0..count).filter(|&m| rd + m != ra).collect();
    order.extend((0..count).filter(|&m| rd + m == ra));
    let guarded = |r: u32| -> Vec<(&str, assemble::OpVal)> {
        if rd <= r && r < rd + count {
            guard.to_vec()
        } else {
            Vec::new()
        }
    };

    if !transposed {
        let sum_ = s + 2;
        let lane_base = s + 2 + u32::from(uniform.is_some());
        add(
            lut(part, lane, 3, 255, 0xc0).ok_or_else(|| Refused("cannot assemble LOP3 for LDSM".into()))?,
            "thread",
            false,
        );
        // The lane of the row: group + 8m, in a register of the sequence.
        let mut lanes: HashMap<u32, u32> = HashMap::new();
        for &m in &order {
            if m == 0 {
                lanes.insert(m, group);
            } else {
                let dest = lane_base + m - 1;
                lanes.insert(m, dest);
                let ops = vec![
                    ("Rd", Int(dest)),
                    ("Ra", Int(group)),
                    ("Sb", Int(8 * m)),
                    ("Rc", Int(255)),
                ];
                add(
                    asm("iadd3_imm__RsIR_RIR", &ops).ok_or_else(|| Refused("cannot assemble IADD3 for LDSM".into()))?,
                    "row",
                    false,
                );
            }
        }
        for &m in &order {
            let mut ops = vec![
                ("shflmd", Int(0)),
                ("Pu", Int(7)),
                ("Rd", Int(rd + m)),
                ("Ra", Int(ra)),
                ("Rb", Int(lanes[&m])),
                ("Sc", Int(31)),
                ("dst_wr_sb", Int(SEQUENCE)),
            ];
            ops.extend(guard.iter().map(|&(k, ref v)| (k, v.clone())));
            add(
                asm("shfl__RRI", &ops).ok_or_else(|| Refused("cannot assemble SHFL for LDSM".into()))?,
                "address of the row",
                false,
            );
        }
        // The pair of the thread in its row: 4 * thread further (and the uniform part of the address).
        if let Some(uniform_r) = uniform {
            add(
                asm(
                    "lea_lo_noimm__RRR_RRR",
                    &[
                        ("Rd", Int(sum_)),
                        ("Ra", Int(part)),
                        ("Rb", Int(uniform_r)),
                        ("scaleU5", Int(2)),
                    ],
                )
                .ok_or_else(|| Refused("cannot assemble LEA for LDSM".into()))?,
                "place in the row",
                false,
            );
        }
        for (k, &m) in order.iter().enumerate() {
            let mut ops;
            if uniform.is_none() {
                ops = vec![
                    ("Rd", Int(rd + m)),
                    ("Ra", Int(part)),
                    ("Rb", Int(rd + m)),
                    ("scaleU5", Int(2)),
                ];
                ops.extend(guarded(rd + m).iter().map(|&(k, ref v)| (k, v.clone())));
                add(
                    asm("lea_lo_noimm__RRR_RRR", &ops).ok_or_else(|| Refused("cannot assemble LEA for LDSM".into()))?,
                    "address",
                    k == 0,
                );
            } else {
                ops = vec![
                    ("Rd", Int(rd + m)),
                    ("Ra", Int(rd + m)),
                    ("Rb", Int(sum_)),
                    ("Rc", Int(255)),
                ];
                ops.extend(guarded(rd + m).iter().map(|&(k, ref v)| (k, v.clone())));
                add(
                    asm("iadd3_noimm__RRR_RRR", &ops)
                        .ok_or_else(|| Refused("cannot assemble IADD3 for LDSM".into()))?,
                    "address",
                    k == 0,
                );
            }
        }
        for &m in &order {
            let mut ops = vec![
                ("sz", assemble::OpVal::Str("U.32")),
                ("Rd", Int(rd + m)),
                ("Ra", Int(rd + m)),
                ("Ra_offset", Int(offset)),
                ("dst_wr_sb", Int(if result == 7 { SEQUENCE } else { result })),
            ];
            ops.extend(guarded(rd + m).iter().map(|&(k, ref v)| (k, v.clone())));
            add(
                asm("lds__sImmOffset", &ops).ok_or_else(|| Refused("cannot assemble LDS for LDSM".into()))?,
                "word of the matrix",
                false,
            );
        }
        if result == 7 {
            new.last_mut().unwrap().then = Some(SEQUENCE);
        }
    } else {
        let other = s + 2;
        let sum_ = s + 2 + u32::from(count > 1);
        let second_base = sum_ + u32::from(uniform.is_some());
        // Transposed: twice the thread: the first of its two rows.
        add(
            shf(part, lane, 1, 255, "L", "LO", "U32").ok_or_else(|| Refused("cannot assemble SHF for LDSM".into()))?,
            "thread",
            false,
        );
        add(
            lut(part, part, 6, 255, 0xc0).ok_or_else(|| Refused("cannot assemble LOP3 for LDSM".into()))?,
            "thread",
            false,
        );
        let mut first: HashMap<u32, u32> = HashMap::new();
        let mut second: HashMap<u32, u32> = HashMap::new();
        for &m in &order {
            second.insert(m, second_base + m);
            add(
                asm(
                    "iadd3_imm__RsIR_RIR",
                    &[
                        ("Rd", Int(second_base + m)),
                        ("Ra", Int(part)),
                        ("Sb", Int(8 * m + 1)),
                        ("Rc", Int(255)),
                    ],
                )
                .ok_or_else(|| Refused("cannot assemble IADD3 for LDSM".into()))?,
                "row",
                false,
            );
        }
        for &m in &order {
            add(
                asm(
                    "shfl__RRI",
                    &[
                        ("shflmd", Int(0)),
                        ("Pu", Int(7)),
                        ("Rd", Int(second[&m])),
                        ("Ra", Int(ra)),
                        ("Rb", Int(second[&m])),
                        ("Sc", Int(31)),
                        ("dst_wr_sb", Int(SEQUENCE)),
                    ],
                )
                .ok_or_else(|| Refused("cannot assemble SHFL for LDSM".into()))?,
                "address of the row",
                false,
            );
        }
        // The lanes of the first rows, in the destinations once the shuffles above are there.
        let mut waits = true;
        for &m in &order {
            if m == 0 {
                first.insert(m, part);
            } else {
                let dest = if rd + m == ra { other } else { rd + m };
                first.insert(m, dest);
                let mut ops = vec![
                    ("Rd", Int(dest)),
                    ("Ra", Int(part)),
                    ("Sb", Int(8 * m)),
                    ("Rc", Int(255)),
                ];
                ops.extend(guarded(dest).iter().map(|&(k, ref v)| (k, v.clone())));
                add(
                    asm("iadd3_imm__RsIR_RIR", &ops).ok_or_else(|| Refused("cannot assemble IADD3 for LDSM".into()))?,
                    "row",
                    waits,
                );
                waits = false;
            }
        }
        for &m in &order {
            let mut ops = vec![
                ("shflmd", Int(0)),
                ("Pu", Int(7)),
                ("Rd", Int(rd + m)),
                ("Ra", Int(ra)),
                ("Rb", Int(first[&m])),
                ("Sc", Int(31)),
                ("dst_wr_sb", Int(SEQUENCE)),
            ];
            ops.extend(guard.iter().map(|&(k, ref v)| (k, v.clone())));
            add(
                asm("shfl__RRI", &ops).ok_or_else(|| Refused("cannot assemble SHFL for LDSM".into()))?,
                "address of the row",
                false,
            );
        }
        // The half of the thread's column in each row: 2 * group further (and the uniform part).
        if let Some(uniform_r) = uniform {
            add(
                asm(
                    "lea_lo_noimm__RRR_RRR",
                    &[
                        ("Rd", Int(sum_)),
                        ("Ra", Int(group)),
                        ("Rb", Int(uniform_r)),
                        ("scaleU5", Int(1)),
                    ],
                )
                .ok_or_else(|| Refused("cannot assemble LEA for LDSM".into()))?,
                "place in the row",
                false,
            );
        }
        for (k, &m) in order.iter().enumerate() {
            for &(r, is_guard) in &[(second[&m], false), (rd + m, true)] {
                let g = if is_guard { guard.to_vec() } else { Vec::new() };
                if uniform.is_none() {
                    let mut ops = vec![("Rd", Int(r)), ("Ra", Int(group)), ("Rb", Int(r)), ("scaleU5", Int(1))];
                    ops.extend(g.iter().map(|&(k, ref v)| (k, v.clone())));
                    add(
                        asm("lea_lo_noimm__RRR_RRR", &ops)
                            .ok_or_else(|| Refused("cannot assemble LEA for LDSM".into()))?,
                        "address",
                        k == 0 && r == second[&m],
                    );
                } else {
                    let mut ops = vec![("Rd", Int(r)), ("Ra", Int(r)), ("Rb", Int(sum_)), ("Rc", Int(255))];
                    ops.extend(g.iter().map(|&(k, ref v)| (k, v.clone())));
                    add(
                        asm("iadd3_noimm__RRR_RRR", &ops)
                            .ok_or_else(|| Refused("cannot assemble IADD3 for LDSM".into()))?,
                        "address",
                        k == 0 && r == second[&m],
                    );
                }
            }
        }
        for &m in &order {
            // Under the guard too, though it writes a register of the translation: it reads
            // memory, which the instruction does not when its guard is false. (Until 2026-11-17
            // it had none.)
            let mut ops = vec![
                ("sz", assemble::OpVal::Str("U.U16")),
                ("Rd", Int(second[&m])),
                ("Ra", Int(second[&m])),
                ("Ra_offset", Int(offset)),
                ("dst_wr_sb", Int(SEQUENCE)),
            ];
            ops.extend(guard.iter().map(|&(k, ref v)| (k, v.clone())));
            add(
                asm("lds__sImmOffset", &ops).ok_or_else(|| Refused("cannot assemble LDS for LDSM".into()))?,
                "half of the matrix",
                false,
            );
            let mut ops = vec![
                ("sz", assemble::OpVal::Str("U.U16")),
                ("Rd", Int(rd + m)),
                ("Ra", Int(rd + m)),
                ("Ra_offset", Int(offset)),
                ("dst_wr_sb", Int(SEQUENCE)),
            ];
            ops.extend(guarded(rd + m).iter().map(|&(k, ref v)| (k, v.clone())));
            add(
                asm("lds__sImmOffset", &ops).ok_or_else(|| Refused("cannot assemble LDS for LDSM".into()))?,
                "half of the matrix",
                false,
            );
        }
        // The two halves in one word: the one of the second row above the other.
        for (k, &m) in order.iter().enumerate() {
            let mut ops = vec![
                ("Rd", Int(rd + m)),
                ("Ra", Int(second[&m])),
                ("Rb", Int(rd + m)),
                ("scaleU5", Int(16)),
            ];
            ops.extend(guarded(rd + m).iter().map(|&(k, ref v)| (k, v.clone())));
            add(
                asm("lea_lo_noimm__RRR_RRR", &ops).ok_or_else(|| Refused("cannot assemble LEA for LDSM".into()))?,
                "word of the matrix",
                k == 0,
            );
        }
    }
    let last = new.last_mut().unwrap();
    last.word = (last.word & !(31u128 << USCHED)) | (w & (31u128 << USCHED));
    Ok(new)
}

/// Turing's `MOVM.16.MT88` (`movmatrix.sync.aligned.m8n8.trans.b16`): bit-exact 8×8 transpose
/// of 16-bit elements across the 32 lanes of a warp using 2× `SHFL.IDX` + `PRMT`.
///
/// Lane `4*g + t` initially holds `(M[g, 2t], M[g, 2t+1])` and must receive
/// `(M[2t, g], M[2t+1, g])`. Element `M[2t, g]` lives in lane `src0 = (t << 3) | (g >> 1)`
/// and `M[2t+1, g]` in `src1 = src0 | 4`; both sit in the low 16 bits when `g` is even
/// (`(lane & 4) == 0`, selector `0x5410`) and the high 16 bits when `g` is odd (`0x7632`).
/// Computing the selector between the two `SHFL.IDX` and the waiting `PRMT` hides its latency
/// completely inside the shuffle shadow, uses 0 predicates, and handles `Rd == Ra`.
pub(super) fn translate_movm(
    ctx: &mut Ctx,
    i: usize,
    d: &Decoded,
    guard: &[(&str, assemble::OpVal)],
    wait: u128,
) -> Result<Vec<Item>, Refused> {
    use assemble::OpVal::{Int, Str};
    let asm = assemble::assemble;
    let sz = d.op_or(OP_SZ, 0);
    let mode = d.op_or(OP_MODE, 0);
    if sz != 0 || mode != 0 {
        return Err(Refused(format!("this form of MOVM at 0x{:x}", 16 * i)));
    }
    let rd = d.op_or(OP_RD, 255);
    let ra = d.op_or(OP_RA, 255);
    let w = d.word;
    if rd == 255 {
        let nop = asm("nop_", &[]).ok_or_else(|| Refused("cannot assemble NOP for MOVM".into()))?;
        let nop = ((nop & !(31u128 << USCHED)) | (w & (31u128 << USCHED))) | wait;
        return Ok(vec![Item::new(nop, i, "movm: nop", true)]);
    }
    if ra == 255 {
        let mut ops = guard.to_vec();
        ops.push(("Rd", Int(rd)));
        ops.push(("Rb", Int(255)));
        let mov = asm("mov__RRR_RR", &ops).ok_or_else(|| Refused("cannot assemble MOV for MOVM".into()))?;
        let mov = ((mov & !(31u128 << USCHED)) | (w & (31u128 << USCHED))) | wait;
        return Ok(vec![Item::new(mov, i, "movm: zero", true)]);
    }

    let lane = ctx.lane()?;
    let s = ctx.scratch_n(super::parse::movm_scratch_need())?;
    ctx.clear_scratch_caches();
    let (s0, s1, s2, s3) = (s, s + 1, s + 2, s + 3);

    let mut new: Vec<Item> = Vec::new();
    let mut add = |word: u128, what: &'static str, waits: bool| {
        let init_wait = if new.is_empty() { wait } else { 0 };
        let wait_bits = if waits { 1u128 << (WAIT + SEQUENCE) } else { 0 };
        new.push(Item::new(word | init_wait | wait_bits, i, what, true));
    };
    let shf = |rd_: u32, ra_: u32, sb_: u32, rc_: u32, dir_: &str, hilo_: &str, fmt_: &str| {
        asm(
            "shf__RuIR_RIR",
            &[
                ("Rd", Int(rd_)),
                ("Ra", Int(ra_)),
                ("Sb", Int(sb_)),
                ("Rc", Int(rc_)),
                ("dir", Str(dir_)),
                ("hilo", Str(hilo_)),
                ("fmt", Str(fmt_)),
            ],
        )
    };
    let lut = |rd_: u32, ra_: u32, sb_: u32, rc_: u32, imm8_: u32| {
        asm(
            "lop3_lut__RuIR_RIR",
            &[
                ("Pu", Int(7)),
                ("Pp", Int(7)),
                ("Pp_not", Int(1)),
                ("Rd", Int(rd_)),
                ("Ra", Int(ra_)),
                ("Sb", Int(sb_)),
                ("Rc", Int(rc_)),
                ("imm8", Int(imm8_)),
            ],
        )
    };

    // src0 = ((lane & 3) << 3) | (lane >> 3); src1 = src0 | 4
    add(
        lut(s0, lane, 3, 255, 0xc0).ok_or_else(|| Refused("cannot assemble LOP3 for MOVM".into()))?,
        "movm: thread",
        false,
    );
    add(
        shf(s1, 255, 3, lane, "R", "HI", "U32").ok_or_else(|| Refused("cannot assemble SHF for MOVM".into()))?,
        "movm: group/2",
        false,
    );
    add(
        asm(
            "lea_lo_noimm__RRR_RRR",
            &[("Rd", Int(s0)), ("Ra", Int(s0)), ("Rb", Int(s1)), ("scaleU5", Int(3))],
        )
        .ok_or_else(|| Refused("cannot assemble LEA for MOVM".into()))?,
        "movm: src0",
        false,
    );
    add(
        lut(s1, s0, 4, 255, 0xfc).ok_or_else(|| Refused("cannot assemble LOP3 for MOVM".into()))?,
        "movm: src1",
        false,
    );
    // Two warp-wide shuffles into scratch (all lanes participate cleanly).
    add(
        asm(
            "shfl__RRI",
            &[
                ("shflmd", Int(0)),
                ("Pu", Int(7)),
                ("Rd", Int(s2)),
                ("Ra", Int(ra)),
                ("Rb", Int(s0)),
                ("Sc", Int(31)),
                ("dst_wr_sb", Int(SEQUENCE)),
            ],
        )
        .ok_or_else(|| Refused("cannot assemble SHFL for MOVM".into()))?,
        "movm: low source",
        false,
    );
    add(
        asm(
            "shfl__RRI",
            &[
                ("shflmd", Int(0)),
                ("Pu", Int(7)),
                ("Rd", Int(s3)),
                ("Ra", Int(ra)),
                ("Rb", Int(s1)),
                ("Sc", Int(31)),
                ("dst_wr_sb", Int(SEQUENCE)),
            ],
        )
        .ok_or_else(|| Refused("cannot assemble SHFL for MOVM".into()))?,
        "movm: high source",
        false,
    );
    // Selector mask in the SHFL latency shadow: (lane & 4) ? 0x7632 : 0x5410.
    add(
        shf(s0, lane, 29, 255, "L", "LO", "U32").ok_or_else(|| Refused("cannot assemble SHF for MOVM".into()))?,
        "movm: mask bit",
        false,
    );
    add(
        shf(s0, 255, 31, s0, "R", "HI", "S32").ok_or_else(|| Refused("cannot assemble SHF for MOVM".into()))?,
        "movm: mask sign",
        false,
    );
    add(
        lut(s0, s0, 0x2222, 255, 0xc0).ok_or_else(|| Refused("cannot assemble LOP3 for MOVM".into()))?,
        "movm: mask diff",
        false,
    );
    add(
        lut(s0, s0, 0x5410, 255, 0xfc).ok_or_else(|| Refused("cannot assemble LOP3 for MOVM".into()))?,
        "movm: mask",
        false,
    );
    let pg = d.op_or(OP_PG, 7);
    let pg_not = d.op_or(OP_PG_AT_NOT, 0);
    let prmt_word = assemble::assemble_vf_class(
        "prmt__RRR_RRR",
        &[
            ("Pg", pg),
            ("Pg@not", pg_not),
            ("Rd", rd),
            ("Ra", s2),
            ("Rb", s0),
            ("Rc", s3),
        ],
    )
    .ok_or_else(|| Refused("cannot assemble PRMT for MOVM".into()))?;
    add(prmt_word, "movm: transpose", true);

    let last = new.last_mut().unwrap();
    last.word = (last.word & !(31u128 << USCHED)) | (w & (31u128 << USCHED));
    Ok(new)
}

/// Emit branchless, predicate-free signed 32-bit saturating addition `dst = sat_s32(a + b)`
/// using scratch registers `t0, t1, t2` (all distinct from `a`, `b`, and `dst` may alias `a` or `b`).
pub(super) fn emit_sat_add_s32(
    out: &mut Vec<Item>,
    i: usize,
    dst: u32,
    a: u32,
    b: u32,
    temps: [u32; 3],
) -> Result<(), Refused> {
    use assemble::OpVal::{Int, Str};
    let asm = assemble::assemble;
    let [t0, t1, t2] = temps;
    let shf_s32 = |rd_: u32, rc_: u32| {
        asm(
            "shf__RuIR_RIR",
            &[
                ("Rd", Int(rd_)),
                ("Ra", Int(255)),
                ("Sb", Int(31)),
                ("Rc", Int(rc_)),
                ("dir", Str("R")),
                ("hilo", Str("HI")),
                ("fmt", Str("S32")),
            ],
        )
    };
    let words: [(Option<u128>, &'static str); 6] = [
        // t0 = a + b
        (
            asm(
                "iadd3_noimm__RRR_RRR",
                &[("Rd", Int(t0)), ("Ra", Int(a)), ("Rb", Int(b)), ("Rc", Int(255))],
            ),
            "imma: sat sum",
        ),
        // t1 = (a ^ t0) & (b ^ t0)  [imm8 = 0x42]
        (
            asm(
                "lop3_lut__RRR_RRR",
                &[
                    ("Pu", Int(7)),
                    ("Pp", Int(7)),
                    ("Pp_not", Int(1)),
                    ("imm8", Int(0x42)),
                    ("Rd", Int(t1)),
                    ("Ra", Int(a)),
                    ("Rb", Int(b)),
                    ("Rc", Int(t0)),
                ],
            ),
            "imma: sat overflow",
        ),
        // t1 = ovf_mask (sign bit replicated)
        (shf_s32(t1, t1), "imma: sat mask"),
        // t2 = (a >>_s 31) ^ 0x7fffffff  [INT32_MAX if a >= 0 else INT32_MIN]
        (shf_s32(t2, a), "imma: sat sign"),
        (
            asm(
                "lop3_lut__RuIR_RIR",
                &[
                    ("Pu", Int(7)),
                    ("Pp", Int(7)),
                    ("Pp_not", Int(1)),
                    ("imm8", Int(0x3c)),
                    ("Rd", Int(t2)),
                    ("Ra", Int(t2)),
                    ("Sb", Int(0x7fff_ffff)),
                    ("Rc", Int(255)),
                ],
            ),
            "imma: sat clamp",
        ),
        // dst = (t1 & t2) | (!t1 & t0)  [imm8 = 0xe4]
        (
            asm(
                "lop3_lut__RRR_RRR",
                &[
                    ("Pu", Int(7)),
                    ("Pp", Int(7)),
                    ("Pp_not", Int(1)),
                    ("imm8", Int(0xe4)),
                    ("Rd", Int(dst)),
                    ("Ra", Int(t2)),
                    ("Rb", Int(t0)),
                    ("Rc", Int(t1)),
                ],
            ),
            "imma: sat select",
        ),
    ];
    for (w, why) in words {
        let w = w.ok_or_else(|| Refused("cannot assemble saturating add for IMMA".into()))?;
        out.push(Item::new(w, i, why, true));
    }
    Ok(())
}

/// Core 8×8×16 integer MMA product (`IDP.4A` / `dp4a` lowering):
/// computes `(out0, out1) = (c0, c1) + A[8×16] × B[16×8]` across the 32 warp lanes using
/// 2 waves of 6 `SHFL.IDX` + 8 `IDP.4A` and 8 scratch registers `s..s+8`.
///
/// Why `IDP.4A` rather than `HMMA.884.F32.F16`: at the SASS instruction level, converting
/// packed 8-bit registers to FP16 + gathering into HMMA octets + converting F32 back to S32
/// takes ~50 instructions and >=16 scratch registers per `IMMA.8816` (and loses exactness
/// for `|C| > 2^24`), whereas 2-wave `SHFL.IDX` + `IDP.4A` takes 26 instructions, 8 scratch
/// registers, 0 predicates, and is 100% bit-exact for all `s32` accumulators and `.SAT`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_imma_8816_core(
    out: &mut Vec<Item>,
    i: usize,
    wait_first: u128,
    lane: u32,
    s: u32,
    ra: u32,
    rb: u32,
    c0: u32,
    c1: u32,
    out0: u32,
    out1: u32,
    src_a_signed: u32,
    src_b_signed: u32,
) -> Result<(), Refused> {
    use assemble::OpVal::{Int, Str};
    let asm = assemble::assemble;
    let (s0, s1, s2, s3, s4, s5, s6, s7) = (s, s + 1, s + 2, s + 3, s + 4, s + 5, s + 6, s + 7);
    let mut first_wait = wait_first;
    let mut add = |word: u128, what: &'static str, waits: bool| {
        let init_wait = first_wait;
        first_wait = 0;
        let wait_bits = if waits { 1u128 << (WAIT + SEQUENCE) } else { 0 };
        out.push(Item::new(word | init_wait | wait_bits, i, what, true));
    };
    let lut = |rd_: u32, ra_: u32, sb_: u32, imm8_: u32| {
        asm(
            "lop3_lut__RuIR_RIR",
            &[
                ("Pu", Int(7)),
                ("Pp", Int(7)),
                ("Pp_not", Int(1)),
                ("Rd", Int(rd_)),
                ("Ra", Int(ra_)),
                ("Sb", Int(sb_)),
                ("Rc", Int(255)),
                ("imm8", Int(imm8_)),
            ],
        )
    };
    let shfl_a = |rd_: u32, p: u32| {
        // Width-4 sub-warp indexed shuffle: src_lane = (lane & 28) | p.
        asm(
            "shfl__RII",
            &[
                ("shflmd", Int(0)),
                ("Pu", Int(7)),
                ("Rd", Int(rd_)),
                ("Ra", Int(ra)),
                ("Sb", Int(p)),
                ("Sc", Int(0x1c03)),
                ("dst_wr_sb", Int(SEQUENCE)),
            ],
        )
    };
    let shfl_b = |rd_: u32, idx_r: u32| {
        asm(
            "shfl__RRI",
            &[
                ("shflmd", Int(0)),
                ("Pu", Int(7)),
                ("Rd", Int(rd_)),
                ("Ra", Int(rb)),
                ("Rb", Int(idx_r)),
                ("Sc", Int(31)),
                ("dst_wr_sb", Int(SEQUENCE)),
            ],
        )
    };
    let idp = |rd_: u32, a_: u32, b_: u32, c_: u32| {
        assemble::assemble_vf_class(
            "idp_4a__R",
            &[
                ("Rd", rd_),
                ("Ra", a_),
                ("Rb", b_),
                ("Rc", c_),
                ("SrcAFmt", src_a_signed),
                ("SrcBFmt", src_b_signed),
            ],
        )
    };

    // Wave 1 (p = 0, 1): t8 = (lane & 3) << 3 in s0
    add(
        lut(s0, lane, 3, 0xc0).ok_or_else(|| Refused("cannot assemble LOP3 for IMMA".into()))?,
        "imma: thread",
        false,
    );
    add(
        asm(
            "shf__RuIR_RIR",
            &[
                ("Rd", Int(s0)),
                ("Ra", Int(s0)),
                ("Sb", Int(3)),
                ("Rc", Int(255)),
                ("dir", Str("L")),
                ("hilo", Str("LO")),
                ("fmt", Str("U32")),
            ],
        )
        .ok_or_else(|| Refused("cannot assemble SHF for IMMA".into()))?,
        "imma: t8",
        false,
    );
    add(
        lut(s1, s0, 4, 0xfc).ok_or_else(|| Refused("cannot assemble LOP3 for IMMA".into()))?,
        "imma: b lane",
        false,
    );
    add(
        lut(s2, s0, 1, 0xfc).ok_or_else(|| Refused("cannot assemble LOP3 for IMMA".into()))?,
        "imma: b lane",
        false,
    );
    add(
        lut(s3, s0, 5, 0xfc).ok_or_else(|| Refused("cannot assemble LOP3 for IMMA".into()))?,
        "imma: b lane",
        false,
    );
    for (w, why) in [
        (shfl_a(s4, 0), "imma: A p=0"),
        (shfl_a(s5, 1), "imma: A p=1"),
        (shfl_b(s6, s0), "imma: B0 p=0"),
        (shfl_b(s1, s1), "imma: B1 p=0"),
        (shfl_b(s2, s2), "imma: B0 p=1"),
        (shfl_b(s3, s3), "imma: B1 p=1"),
    ] {
        add(
            w.ok_or_else(|| Refused("cannot assemble SHFL for IMMA".into()))?,
            why,
            false,
        );
    }
    add(
        idp(s7, s4, s6, c0).ok_or_else(|| Refused("cannot assemble IDP for IMMA".into()))?,
        "imma: dp4a",
        true,
    );
    add(
        idp(s6, s4, s1, c1).ok_or_else(|| Refused("cannot assemble IDP for IMMA".into()))?,
        "imma: dp4a",
        false,
    );
    add(
        idp(s7, s5, s2, s7).ok_or_else(|| Refused("cannot assemble IDP for IMMA".into()))?,
        "imma: dp4a",
        false,
    );
    add(
        idp(s6, s5, s3, s6).ok_or_else(|| Refused("cannot assemble IDP for IMMA".into()))?,
        "imma: dp4a",
        false,
    );

    // Wave 2 (p = 2, 3): reuse s0..s5 while s7=sum0, s6=sum1 stay live.
    add(
        lut(s1, s0, 2, 0xfc).ok_or_else(|| Refused("cannot assemble LOP3 for IMMA".into()))?,
        "imma: b lane",
        false,
    );
    add(
        lut(s2, s0, 6, 0xfc).ok_or_else(|| Refused("cannot assemble LOP3 for IMMA".into()))?,
        "imma: b lane",
        false,
    );
    add(
        lut(s3, s0, 3, 0xfc).ok_or_else(|| Refused("cannot assemble LOP3 for IMMA".into()))?,
        "imma: b lane",
        false,
    );
    add(
        lut(s0, s0, 7, 0xfc).ok_or_else(|| Refused("cannot assemble LOP3 for IMMA".into()))?,
        "imma: b lane",
        false,
    );
    for (w, why) in [
        (shfl_a(s4, 2), "imma: A p=2"),
        (shfl_a(s5, 3), "imma: A p=3"),
        (shfl_b(s1, s1), "imma: B0 p=2"),
        (shfl_b(s2, s2), "imma: B1 p=2"),
        (shfl_b(s3, s3), "imma: B0 p=3"),
        (shfl_b(s0, s0), "imma: B1 p=3"),
    ] {
        add(
            w.ok_or_else(|| Refused("cannot assemble SHFL for IMMA".into()))?,
            why,
            false,
        );
    }
    add(
        idp(s7, s4, s1, s7).ok_or_else(|| Refused("cannot assemble IDP for IMMA".into()))?,
        "imma: dp4a",
        true,
    );
    add(
        idp(s6, s4, s2, s6).ok_or_else(|| Refused("cannot assemble IDP for IMMA".into()))?,
        "imma: dp4a",
        false,
    );
    add(
        idp(out0, s5, s3, s7).ok_or_else(|| Refused("cannot assemble IDP for IMMA".into()))?,
        "imma: dp4a",
        false,
    );
    add(
        idp(out1, s5, s0, s6).ok_or_else(|| Refused("cannot assemble IDP for IMMA".into()))?,
        "imma: dp4a",
        false,
    );
    Ok(())
}

/// Bit-exact INT8-in-FP16-TC (`HMMA.884.F32.F16`) engine for `8×8×(16*N)` (`K = 16` or `K = 32`):
/// packs `k_even (4B)` into top-left `[0..8, 0..8]` and `k_odd (4B)` into bottom-right `[8..16, 8..16]`
/// of Volta's `16×16×4` `HMMA.884.F32.F16` (`tnspA=0, tnspB=1`), unpacks `S8`/`U8` bytes to normal
/// FP16 via zero-MIO `PRMT(0x6400) + HADD2(-1152/-1024)` (`+ LOP3 0x80808080` for `S8`), accumulates
/// all `K` slices directly on Tensor Cores (`Rc = RZ` on pass 0, `Rc = s0/s6` on pass > 0), sums
/// `s0 += s6, s1 += s7`, shuffles via `inv` to Turing's `IMMA` lane layout, and converts to exact
/// two's-complement `S32` via `FADD.RN(0x4b400000) + IADD3(-0x4b400000, Rc)` (`12` scratch regs `s..s+12`).
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_imma_88k_tc(
    out: &mut Vec<Item>,
    i: usize,
    wait_first: u128,
    lane: u32,
    s: u32,
    slices: &[(u32, u32)],
    c0: u32,
    c1: u32,
    out0: u32,
    out1: u32,
    src_a_signed: u32,
    src_b_signed: u32,
) -> Result<(), Refused> {
    use assemble::OpVal::{Int, Str};
    let asm = assemble::assemble;
    let (s0, s1, s2, s4, s6, s7) = (s, s + 1, s + 2, s + 4, s + 6, s + 7);
    let (a0, a1, b0, b1) = (s + 8, s + 9, s + 10, s + 11);
    let mut first_wait = wait_first;
    let err = || Refused("cannot assemble instruction for IMMA FP16-TC".into());

    let push = |out: &mut Vec<Item>, first_wait: &mut u128, word: u128, what: &'static str, extra_wait: u128| {
        let w = *first_wait;
        *first_wait = 0;
        out.push(Item::new(word | w | extra_wait, i, what, true));
    };
    let shf = |rd_: u32, ra_: u32, sb_: u32, rc_: u32, dir_: &str, hilo_: &str| {
        asm(
            "shf__RuIR_RIR",
            &[
                ("Rd", Int(rd_)),
                ("Ra", Int(ra_)),
                ("Sb", Int(sb_)),
                ("Rc", Int(rc_)),
                ("dir", Str(dir_)),
                ("hilo", Str(hilo_)),
                ("fmt", Str("U32")),
            ],
        )
    };
    let lut_imm = |rd_: u32, ra_: u32, sb_: u32, imm8_: u32| {
        asm(
            "lop3_lut__RuIR_RIR",
            &[
                ("Pu", Int(7)),
                ("Pp", Int(7)),
                ("Pp_not", Int(1)),
                ("Rd", Int(rd_)),
                ("Ra", Int(ra_)),
                ("Sb", Int(sb_)),
                ("Rc", Int(255)),
                ("imm8", Int(imm8_)),
            ],
        )
    };
    let lut_or = |rd_: u32, ra_: u32, rb_: u32| {
        asm(
            "lop3_lut__RRR_RRR",
            &[
                ("Pu", Int(7)),
                ("Pp", Int(7)),
                ("Pp_not", Int(1)),
                ("Rd", Int(rd_)),
                ("Ra", Int(ra_)),
                ("Rb", Int(rb_)),
                ("Rc", Int(255)),
                ("imm8", Int(0xfc)),
            ],
        )
    };
    let hbias = |dst: u32, bias16: u32| -> Option<u128> {
        let packed = (bias16 << 16) | bias16;
        ["hadd2__RI", "hadd2__RRI_RI"]
            .into_iter()
            .find_map(|cls| assemble::assemble_vf_class(cls, &[("Rd", dst), ("Ra", dst)]))
            .map(|w| (w & !(0xffff_ffffu128 << 32)) | (u128::from(packed) << 32))
    };

    let bias_a = if src_a_signed != 0 { 0xe480u32 } else { 0xe400u32 };
    let bias_b = if src_b_signed != 0 { 0xe480u32 } else { 0xe400u32 };

    let mut pass_idx = 0usize;
    for &(ra_in, rb_in) in slices {
        for sub in 0..2u32 {
            // Wait for previous HMMA step 3 before reusing `a0..b1`.
            let mut seq_wait = if pass_idx > 0 { 1u128 << (WAIT + SEQUENCE) } else { 0 };

            // 1. Compute `src_A = 16*b3 + 8*b4 + 4*b0 + 2*sub + b1` into `a0` (using `a1` temp).
            for w in [
                shf(a0, 255, 1, lane, "R", "HI"),
                lut_imm(a0, a0, 0x09, 0xc0),
                shf(a1, lane, 1, 255, "L", "LO"),
                lut_imm(a1, a1, 0x10, 0xc0),
                lut_or(a0, a0, a1),
                shf(a1, lane, 2, 255, "L", "LO"),
                lut_imm(a1, a1, 0x04, 0xc0),
                lut_or(a0, a0, a1),
            ] {
                push(out, &mut first_wait, w.ok_or_else(err)?, "imma_tc: idx_a", seq_wait);
                seq_wait = 0;
            }
            if sub == 1 {
                push(
                    out,
                    &mut first_wait,
                    lut_imm(a0, a0, 2, 0xfc).ok_or_else(err)?,
                    "imma_tc: idx_a",
                    0,
                );
            }

            // 2. Compute `src_B = 16*b2 + 8*b1 + 4*b0 + 2*sub + b4` into `b0` (using `b1` temp).
            for w in [
                shf(b0, lane, 2, 255, "L", "LO"),
                lut_imm(b0, b0, 0x1c, 0xc0),
                shf(b1, 255, 4, lane, "R", "HI"),
                lut_or(b0, b0, b1),
            ] {
                push(out, &mut first_wait, w.ok_or_else(err)?, "imma_tc: idx_b", 0);
            }
            if sub == 1 {
                push(
                    out,
                    &mut first_wait,
                    lut_imm(b0, b0, 2, 0xfc).ok_or_else(err)?,
                    "imma_tc: idx_b",
                    0,
                );
            }

            // 3. Shuffle 4-byte INT8 slices into `a0` and `b0` on `ARRIVES`, load `0x0000_6400` in shadow.
            for (dst, src_r, idx_r) in [(a0, ra_in, a0), (b0, rb_in, b0)] {
                let shfl = asm(
                    "shfl__RRI",
                    &[
                        ("shflmd", Int(0)),
                        ("Pu", Int(7)),
                        ("Rd", Int(dst)),
                        ("Ra", Int(src_r)),
                        ("Rb", Int(idx_r)),
                        ("Sc", Int(31)),
                        ("dst_wr_sb", Int(ARRIVES)),
                    ],
                )
                .ok_or_else(err)?;
                push(out, &mut first_wait, shfl, "imma_tc: shfl", 0);
            }
            let mov_c =
                assemble::assemble_vf_class("mov__RuIR_RI", &[("Rd", a1), ("Sb", 0x0000_6400)]).ok_or_else(err)?;
            push(out, &mut first_wait, mov_c, "imma_tc: const", 0);

            // 4. Zero-MIO byte unpack to exact normal FP16 in `(a0, a1)` and `(b0, b1)`.
            let mut arr_wait = 1u128 << (WAIT + ARRIVES);
            if src_a_signed != 0 {
                let flip = lut_imm(a0, a0, 0x8080_8080, 0x3c).ok_or_else(err)?;
                push(out, &mut first_wait, flip, "imma_tc: sign_a", arr_wait);
                arr_wait = 0;
            }
            if src_b_signed != 0 {
                let flip = lut_imm(b0, b0, 0x8080_8080, 0x3c).ok_or_else(err)?;
                push(out, &mut first_wait, flip, "imma_tc: sign_b", arr_wait);
                arr_wait = 0;
            }
            // Extract `b1` (bytes 2,3 of `b0`) and `b0` (bytes 0,1 of `b0`) using `a1 = 0x0000_6400`,
            // then `a1` and `a0` using `b1` (whose byte 1 is guaranteed `0x64`!).
            for (dst, src_r, sel, rc_r) in [
                (b1, b0, 0x5352u32, a1),
                (b0, b0, 0x5150u32, a1),
                (a1, a0, 0x5352u32, b1),
                (a0, a0, 0x5150u32, b1),
            ] {
                let prmt = asm(
                    "prmt__RuIR_RIR",
                    &[("Rd", Int(dst)), ("Ra", Int(src_r)), ("Sb", Int(sel)), ("Rc", Int(rc_r))],
                )
                .ok_or_else(err)?;
                push(out, &mut first_wait, prmt, "imma_tc: prmt", arr_wait);
                arr_wait = 0;
            }
            for (dst, bias16) in [(b1, bias_b), (b0, bias_b), (a1, bias_a), (a0, bias_a)] {
                let hb = hbias(dst, bias16).ok_or_else(err)?;
                push(out, &mut first_wait, hb, "imma_tc: hbias", 0);
            }

            // 5. 4-step `HMMA.884.F32.F16` (`tnspA=0, tnspB=1`): step 0 -> `s0..s1`, step 3 -> `s6..s7`.
            let to_steps = [s0, s2, s4, s6];
            let rc_steps = if pass_idx == 0 {
                [255, 255, 255, 255]
            } else {
                [s0, 255, 255, s6]
            };
            for n in 0..4u32 {
                let mut ops = vec![
                    ("size", Int(0)),
                    ("dstfmt", Int(1)),
                    ("srcfmt", Int(1)),
                    ("step", Int(n)),
                    ("satfinite", Int(0)),
                    ("Rd", Int(to_steps[n as usize])),
                    ("Ra", Int(a0)),
                    ("tnspA", Int(0)),
                    ("Rb", Int(b0)),
                    ("tnspB", Int(1)),
                    ("Rc", Int(rc_steps[n as usize])),
                ];
                if n == 3 {
                    ops.push(("dst_wr_sb", Int(SEQUENCE)));
                }
                let word = asm("hmma__884_f32", &ops).ok_or_else(err)?;
                let reuse = if n < 3 { REUSE_A | REUSE_B } else { 0 };
                let step_wait = if n == 0 { 1u128 << (WAIT + SEQUENCE) } else { 0 };
                let mut item = Item::new(with_no_yield(word, 2, reuse) | step_wait, i, "imma_tc: hmma", true);
                item.covered = true;
                out.push(item);
            }
            pass_idx += 1;
        }
    }

    // 6. Fold diagonal blocks `s0 += s6`, `s1 += s7`, shuffle via `inv`, and convert to exact `S32`.
    {
        let last_hmma = out.last_mut().unwrap();
        last_hmma.word = with_stall(last_hmma.word & !(16u128 << USCHED), 8, true);
    }
    // Compute `inv(L) = 16*b3 + 8*b4 + 4*b1 + 2*b0 + b2` into `a0` in the 8-cycle HMMA shadow!
    for w in [
        shf(a0, lane, 1, 255, "L", "LO"),
        lut_imm(a0, a0, 0x16, 0xc0),
        shf(a1, 255, 1, lane, "R", "HI"),
        lut_imm(a1, a1, 8, 0xc0),
        lut_or(a0, a0, a1),
        shf(a1, 255, 2, lane, "R", "HI"),
        lut_imm(a1, a1, 1, 0xc0),
        lut_or(a0, a0, a1),
    ] {
        push(out, &mut first_wait, w.ok_or_else(err)?, "imma_tc: inv", 0);
    }
    let fadd0 = asm("fadd__RRR_RR", &[("Rd", Int(s0)), ("Ra", Int(s0)), ("Rc", Int(s6))]).ok_or_else(err)?;
    let fadd1 = asm("fadd__RRR_RR", &[("Rd", Int(s1)), ("Ra", Int(s1)), ("Rc", Int(s7))]).ok_or_else(err)?;
    push(out, &mut first_wait, fadd0, "imma_tc: sum", 1u128 << (WAIT + SEQUENCE));
    push(out, &mut first_wait, fadd1, "imma_tc: sum", 0);

    for (dst, src_r) in [(a1, s0), (b0, s1)] {
        let shfl = asm(
            "shfl__RRI",
            &[
                ("shflmd", Int(0)),
                ("Pu", Int(7)),
                ("Rd", Int(dst)),
                ("Ra", Int(src_r)),
                ("Rb", Int(a0)),
                ("Sc", Int(31)),
                ("dst_wr_sb", Int(ARRIVES)),
            ],
        )
        .ok_or_else(err)?;
        push(out, &mut first_wait, shfl, "imma_tc: out_shfl", 0);
    }
    let fadd_magic = |dst: u32| -> Option<u128> {
        ["fadd__RRI_RI", "fadd__RI", "fadd_imm__RRI_RI"]
            .into_iter()
            .find_map(|cls| assemble::assemble_vf_class(cls, &[("Rd", dst), ("Ra", dst)]))
            .map(|w| (w & !(0xffff_ffffu128 << 32)) | (0x4b40_0000u128 << 32))
    };
    let mag0 = fadd_magic(a1).ok_or_else(err)?;
    let mag1 = fadd_magic(b0).ok_or_else(err)?;
    push(out, &mut first_wait, mag0, "imma_tc: magic", 1u128 << (WAIT + ARRIVES));
    push(out, &mut first_wait, mag1, "imma_tc: magic", 0);

    let add_c0 = asm(
        "iadd3_imm__RsIR_RIR",
        &[
            ("Rd", Int(out0)),
            ("Ra", Int(a1)),
            ("Sb", Int(0xb4c0_0000)),
            ("Rc", Int(c0)),
        ],
    )
    .ok_or_else(err)?;
    let add_c1 = asm(
        "iadd3_imm__RsIR_RIR",
        &[
            ("Rd", Int(out1)),
            ("Ra", Int(b0)),
            ("Sb", Int(0xb4c0_0000)),
            ("Rc", Int(c1)),
        ],
    )
    .ok_or_else(err)?;
    push(out, &mut first_wait, add_c0, "imma_tc: epilogue", 0);
    push(out, &mut first_wait, add_c1, "imma_tc: epilogue", 0);
    Ok(())
}

/// Unified bit-exact INT8-in-FP16-TC (`HMMA.884.F32.F16`) engine for `IMMA.16816` / `IMMA.16832`
/// (`S8`/`U8`, with or without `.SAT`) using 16 scratch registers `s..s+16`:
/// - Hoists `idx_a` (`16*b3+8*b4+4*b0+b1`) and `idx_b` (`16*b2+8*b1+4*b0+b4`) ONCE (flipping bit 1
///   via `LOP3 XOR 2` between `sub=0/1`), eliminating ~95 redundant bit-ops per `IMMA.16832`.
/// - Shares shuffled & FP16-unpacked `B` (`b0..b1`) across top and bottom `8×8` tiles (`16` SHFLs
///   total per `IMMA.16832.SAT` vs `48` SHFLs in `IDP4A` = 3.0x MIO reduction!).
/// - Supports `.SAT` bit-exactly via `emit_sat_add_s32` when `sat && rc != RZ`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_imma_168_tc(
    out: &mut Vec<Item>,
    i: usize,
    wait_first: u128,
    lane: u32,
    s: u32,
    slices: &[(u32, u32, u32)], // (ra_top, ra_bot, rb)
    rc: u32,
    rd: u32,
    src_a_signed: u32,
    src_b_signed: u32,
    sat: bool,
) -> Result<(), Refused> {
    use assemble::OpVal::{Int, Str};
    let asm = assemble::assemble;
    let (top0, top1, top6, top7) = (s, s + 1, s + 2, s + 3);
    let (bot0, bot1, bot6, bot7) = (s + 4, s + 5, s + 6, s + 7);
    let (a0, a1, b0, b1) = (s + 8, s + 9, s + 10, s + 11);
    let (trash0, trash1, idx_a, idx_b) = (s + 12, s + 13, s + 14, s + 15);
    let mut first_wait = wait_first;
    let err = || Refused("cannot assemble instruction for IMMA.168 FP16-TC".into());

    let push = |out: &mut Vec<Item>, first_wait: &mut u128, word: u128, what: &'static str, extra_wait: u128| {
        let w = *first_wait;
        *first_wait = 0;
        out.push(Item::new(word | w | extra_wait, i, what, true));
    };
    let shf = |rd_: u32, ra_: u32, sb_: u32, rc_: u32, dir_: &str, hilo_: &str| {
        asm(
            "shf__RuIR_RIR",
            &[
                ("Rd", Int(rd_)),
                ("Ra", Int(ra_)),
                ("Sb", Int(sb_)),
                ("Rc", Int(rc_)),
                ("dir", Str(dir_)),
                ("hilo", Str(hilo_)),
                ("fmt", Str("U32")),
            ],
        )
    };
    let lut_imm = |rd_: u32, ra_: u32, sb_: u32, imm8_: u32| {
        asm(
            "lop3_lut__RuIR_RIR",
            &[
                ("Pu", Int(7)),
                ("Pp", Int(7)),
                ("Pp_not", Int(1)),
                ("Rd", Int(rd_)),
                ("Ra", Int(ra_)),
                ("Sb", Int(sb_)),
                ("Rc", Int(255)),
                ("imm8", Int(imm8_)),
            ],
        )
    };
    let lut_or = |rd_: u32, ra_: u32, rb_: u32| {
        asm(
            "lop3_lut__RRR_RRR",
            &[
                ("Pu", Int(7)),
                ("Pp", Int(7)),
                ("Pp_not", Int(1)),
                ("Rd", Int(rd_)),
                ("Ra", Int(ra_)),
                ("Rb", Int(rb_)),
                ("Rc", Int(255)),
                ("imm8", Int(0xfc)),
            ],
        )
    };
    let hbias = |dst: u32, bias16: u32| -> Option<u128> {
        let packed = (bias16 << 16) | bias16;
        ["hadd2__RI", "hadd2__RRI_RI"]
            .into_iter()
            .find_map(|cls| assemble::assemble_vf_class(cls, &[("Rd", dst), ("Ra", dst)]))
            .map(|w| (w & !(0xffff_ffffu128 << 32)) | (u128::from(packed) << 32))
    };

    let bias_a = if src_a_signed != 0 { 0xe480u32 } else { 0xe400u32 };
    let bias_b = if src_b_signed != 0 { 0xe480u32 } else { 0xe400u32 };

    // 1. Compute base shuffle indices ONCE:
    //    idx_a = 16*b3 + 8*b4 + 4*b0 + b1
    //    idx_b = 16*b2 + 8*b1 + 4*b0 + b4
    for w in [
        shf(idx_a, 255, 1, lane, "R", "HI"),
        lut_imm(idx_a, idx_a, 0x09, 0xc0),
        shf(a1, lane, 1, 255, "L", "LO"),
        lut_imm(a1, a1, 0x10, 0xc0),
        lut_or(idx_a, idx_a, a1),
        shf(a1, lane, 2, 255, "L", "LO"),
        lut_imm(a1, a1, 0x04, 0xc0),
        lut_or(idx_a, idx_a, a1),
        shf(idx_b, lane, 2, 255, "L", "LO"),
        lut_imm(idx_b, idx_b, 0x1c, 0xc0),
        shf(b1, 255, 4, lane, "R", "HI"),
        lut_or(idx_b, idx_b, b1),
    ] {
        push(out, &mut first_wait, w.ok_or_else(err)?, "imma168_tc: idx", 0);
    }

    let emit_hmma4 = |out: &mut Vec<Item>,
                      acc0: u32,
                      acc6: u32,
                      zero_acc: bool|
     -> Result<(), Refused> {
        let to_steps = [acc0, trash0, trash0, acc6];
        let rc_steps = if zero_acc {
            [255, 255, 255, 255]
        } else {
            [acc0, 255, 255, acc6]
        };
        for n in 0..4u32 {
            let mut ops = vec![
                ("size", Int(0)),
                ("dstfmt", Int(1)),
                ("srcfmt", Int(1)),
                ("step", Int(n)),
                ("satfinite", Int(0)),
                ("Rd", Int(to_steps[n as usize])),
                ("Ra", Int(a0)),
                ("tnspA", Int(0)),
                ("Rb", Int(b0)),
                ("tnspB", Int(1)),
                ("Rc", Int(rc_steps[n as usize])),
            ];
            if n == 3 {
                ops.push(("dst_wr_sb", Int(SEQUENCE)));
            }
            let word = asm("hmma__884_f32", &ops).ok_or_else(err)?;
            let reuse = if n < 3 { REUSE_A | REUSE_B } else { 0 };
            let step_wait = if n == 0 { 1u128 << (WAIT + SEQUENCE) } else { 0 };
            let mut item = Item::new(with_no_yield(word, 2, reuse) | step_wait, i, "imma168_tc: hmma", true);
            item.covered = true;
            out.push(item);
        }
        Ok(())
    };

    let mut pass_idx = 0usize;
    for &(ra_top, ra_bot, rb_in) in slices {
        for _sub in 0..2u32 {
            if pass_idx > 0 {
                // Toggle bit 1 (sub=0 <-> sub=1) in-place before the next SHFL wave
                push(
                    out,
                    &mut first_wait,
                    lut_imm(idx_a, idx_a, 2, 0x3c).ok_or_else(err)?,
                    "imma168_tc: toggle_sub",
                    0,
                );
                push(
                    out,
                    &mut first_wait,
                    lut_imm(idx_b, idx_b, 2, 0x3c).ok_or_else(err)?,
                    "imma168_tc: toggle_sub",
                    0,
                );
            }

            // 2a. TOP half: shuffle B + A_top back-to-back on ARRIVES, unpack both into (b0..b1), (a0..a1)
            let seq_wait = if pass_idx > 0 { 1u128 << (WAIT + SEQUENCE) } else { 0 };
            for (k_s, (dst, src_r, idx_r)) in [(b0, rb_in, idx_b), (a0, ra_top, idx_a)].into_iter().enumerate() {
                let shfl = asm(
                    "shfl__RRI",
                    &[
                        ("shflmd", Int(0)),
                        ("Pu", Int(7)),
                        ("Rd", Int(dst)),
                        ("Ra", Int(src_r)),
                        ("Rb", Int(idx_r)),
                        ("Sc", Int(31)),
                        ("dst_wr_sb", Int(ARRIVES)),
                    ],
                )
                .ok_or_else(err)?;
                push(out, &mut first_wait, shfl, "imma168_tc: shfl", if k_s == 0 { seq_wait } else { 0 });
            }
            let mov_c =
                assemble::assemble_vf_class("mov__RuIR_RI", &[("Rd", a1), ("Sb", 0x0000_6400)]).ok_or_else(err)?;
            push(out, &mut first_wait, mov_c, "imma168_tc: const", 0);

            let mut arr_wait = 1u128 << (WAIT + ARRIVES);
            if src_b_signed != 0 {
                push(out, &mut first_wait, lut_imm(b0, b0, 0x8080_8080, 0x3c).ok_or_else(err)?, "imma168_tc: sign_b", arr_wait);
                arr_wait = 0;
            }
            if src_a_signed != 0 {
                push(out, &mut first_wait, lut_imm(a0, a0, 0x8080_8080, 0x3c).ok_or_else(err)?, "imma168_tc: sign_a", arr_wait);
                arr_wait = 0;
            }
            for (dst, src_r, sel, rc_r) in [
                (b1, b0, 0x5352u32, a1),
                (b0, b0, 0x5150u32, a1),
                (a1, a0, 0x5352u32, b1),
                (a0, a0, 0x5150u32, b1),
            ] {
                let prmt = asm(
                    "prmt__RuIR_RIR",
                    &[("Rd", Int(dst)), ("Ra", Int(src_r)), ("Sb", Int(sel)), ("Rc", Int(rc_r))],
                )
                .ok_or_else(err)?;
                push(out, &mut first_wait, prmt, "imma168_tc: prmt", arr_wait);
                arr_wait = 0;
            }
            for (dst, bias16) in [(b1, bias_b), (b0, bias_b), (a1, bias_a), (a0, bias_a)] {
                push(out, &mut first_wait, hbias(dst, bias16).ok_or_else(err)?, "imma168_tc: hbias", 0);
            }
            emit_hmma4(out, top0, top6, pass_idx == 0)?;

            // 2b. BOT half: reuse (b0..b1) untouched! Only shuffle & unpack A_bot!
            let shfl_bot = asm(
                "shfl__RRI",
                &[
                    ("shflmd", Int(0)),
                    ("Pu", Int(7)),
                    ("Rd", Int(a0)),
                    ("Ra", Int(ra_bot)),
                    ("Rb", Int(idx_a)),
                    ("Sc", Int(31)),
                    ("dst_wr_sb", Int(ARRIVES)),
                ],
            )
            .ok_or_else(err)?;
            push(out, &mut first_wait, shfl_bot, "imma168_tc: shfl_bot", 1u128 << (WAIT + SEQUENCE));
            let mov_c_bot =
                assemble::assemble_vf_class("mov__RuIR_RI", &[("Rd", trash0), ("Sb", 0x0000_6400)]).ok_or_else(err)?;
            push(out, &mut first_wait, mov_c_bot, "imma168_tc: const_bot", 0);

            let mut arr_wait_b = 1u128 << (WAIT + ARRIVES);
            if src_a_signed != 0 {
                push(out, &mut first_wait, lut_imm(a0, a0, 0x8080_8080, 0x3c).ok_or_else(err)?, "imma168_tc: sign_a", arr_wait_b);
                arr_wait_b = 0;
            }
            for (dst, sel) in [(a1, 0x5352u32), (a0, 0x5150u32)] {
                let prmt = asm(
                    "prmt__RuIR_RIR",
                    &[("Rd", Int(dst)), ("Ra", Int(a0)), ("Sb", Int(sel)), ("Rc", Int(trash0))],
                )
                .ok_or_else(err)?;
                push(out, &mut first_wait, prmt, "imma168_tc: prmt_bot", arr_wait_b);
                arr_wait_b = 0;
            }
            for dst in [a1, a0] {
                push(out, &mut first_wait, hbias(dst, bias_a).ok_or_else(err)?, "imma168_tc: hbias_bot", 0);
            }
            emit_hmma4(out, bot0, bot6, pass_idx == 0)?;
            pass_idx += 1;
        }
    }

    // 3. Epilogue: compute inv(L) ONCE in the 8-cycle HMMA shadow, fold all 4 diagonal sums,
    //    issue all 4 output SHFLs back-to-back on ARRIVES, convert F32 -> exact S32 (+ optional .SAT).
    {
        let last_hmma = out.last_mut().unwrap();
        last_hmma.word = with_stall(last_hmma.word & !(16u128 << USCHED), 8, true);
    }
    for w in [
        shf(a0, lane, 1, 255, "L", "LO"),
        lut_imm(a0, a0, 0x16, 0xc0),
        shf(a1, 255, 1, lane, "R", "HI"),
        lut_imm(a1, a1, 8, 0xc0),
        lut_or(a0, a0, a1),
        shf(a1, 255, 2, lane, "R", "HI"),
        lut_imm(a1, a1, 1, 0xc0),
        lut_or(a0, a0, a1),
    ] {
        push(out, &mut first_wait, w.ok_or_else(err)?, "imma168_tc: inv", 0);
    }
    for (k_f, (dst, src2)) in [(top0, top6), (top1, top7), (bot0, bot6), (bot1, bot7)].into_iter().enumerate() {
        let fadd = asm("fadd__RRR_RR", &[("Rd", Int(dst)), ("Ra", Int(dst)), ("Rc", Int(src2))]).ok_or_else(err)?;
        push(out, &mut first_wait, fadd, "imma168_tc: sum", if k_f == 0 { 1u128 << (WAIT + SEQUENCE) } else { 0 });
    }
    let vals = [b0, b1, trash0, trash1];
    for (dst, src_r) in vals.into_iter().zip([top0, top1, bot0, bot1]) {
        let shfl = asm(
            "shfl__RRI",
            &[
                ("shflmd", Int(0)),
                ("Pu", Int(7)),
                ("Rd", Int(dst)),
                ("Ra", Int(src_r)),
                ("Rb", Int(a0)),
                ("Sc", Int(31)),
                ("dst_wr_sb", Int(ARRIVES)),
            ],
        )
        .ok_or_else(err)?;
        push(out, &mut first_wait, shfl, "imma168_tc: out_shfl", 0);
    }
    let fadd_magic = |dst: u32| -> Option<u128> {
        ["fadd__RRI_RI", "fadd__RI", "fadd_imm__RRI_RI"]
            .into_iter()
            .find_map(|cls| assemble::assemble_vf_class(cls, &[("Rd", dst), ("Ra", dst)]))
            .map(|w| (w & !(0xffff_ffffu128 << 32)) | (0x4b40_0000u128 << 32))
    };
    for (k_m, dst) in vals.into_iter().enumerate() {
        let mag = fadd_magic(dst).ok_or_else(err)?;
        push(out, &mut first_wait, mag, "imma168_tc: magic", if k_m == 0 { 1u128 << (WAIT + ARRIVES) } else { 0 });
    }

    let zero_c = rc == 255;
    let rc_overlaps_rd = !zero_c && rd != rc && (rd..rd + 4).any(|r| r >= rc && r < rc + 4);
    let outs = if rc_overlaps_rd {
        [top0, top1, bot0, bot1]
    } else {
        [rd, rd + 1, rd + 2, rd + 3]
    };

    if sat && !zero_c {
        for v in vals {
            let sub_m = asm(
                "iadd3_imm__RsIR_RIR",
                &[("Rd", Int(v)), ("Ra", Int(v)), ("Sb", Int(0xb4c0_0000)), ("Rc", Int(255))],
            )
            .ok_or_else(err)?;
            push(out, &mut first_wait, sub_m, "imma168_tc: unbias", 0);
        }
        for k in 0..4u32 {
            emit_sat_add_s32(out, i, outs[k as usize], rc + k, vals[k as usize], [top6, top7, a0])?;
        }
    } else {
        for k in 0..4u32 {
            let c_k = if zero_c { 255 } else { rc + k };
            let add_c = asm(
                "iadd3_imm__RsIR_RIR",
                &[
                    ("Rd", Int(outs[k as usize])),
                    ("Ra", Int(vals[k as usize])),
                    ("Sb", Int(0xb4c0_0000)),
                    ("Rc", Int(c_k)),
                ],
            )
            .ok_or_else(err)?;
            push(out, &mut first_wait, add_c, "imma168_tc: epilogue", 0);
        }
    }
    if rc_overlaps_rd {
        for k in 0..4u32 {
            let mov = asm("mov__RRR_RR", &[("Rd", Int(rd + k)), ("Rb", Int(outs[k as usize]))]).ok_or_else(err)?;
            push(out, &mut first_wait, mov, "imma168_tc: copy_d", 0);
        }
    }
    Ok(())
}

/// Turing's `IMMA.8816.{S8,U8}.{S8,U8}[.SAT]` (`mma.sync.aligned.m8n8k16.row.col.s32.*`).
pub(super) fn translate_imma(ctx: &mut Ctx, i: usize, d: &Decoded, wait: u128) -> Result<Vec<Item>, Refused> {
    if d.op_or(OP_PG, 7) != 7 || d.op_or(OP_PG_AT_NOT, 0) != 0 {
        return Err(Refused(format!("IMMA.8816 under a predicate at 0x{:x}", 16 * i)));
    }
    let size = d.op_or(OP_SIZE, 0);
    let src_a = d.op_or_name("srcFmtA", 0);
    let src_b = d.op_or_name("srcFmtB", 0);
    let row_a = d.op_or_name("row_A", 0);
    let col_b = d.op_or_name("col_B", 1);
    let sat = d.op_or_name("SAT", 0) != 0;
    if size != 0 || !matches!(src_a, 0 | 1) || !matches!(src_b, 0 | 1) || row_a != 0 || col_b != 1 {
        return Err(Refused(format!("this form of IMMA.8816 at 0x{:x}", 16 * i)));
    }
    let rd = d.op_or(OP_RD, 255);
    let ra = d.op_or(OP_RA, 255);
    let rb = d.op_or(OP_RB, 255);
    let rc = d.op_or(OP_RC, 255);
    let zero_c = rc == 255;
    if rd == 255
        || !rd.is_multiple_of(2)
        || rd + 1 >= 255
        || ra == 255
        || rb == 255
        || (!zero_c && (!rc.is_multiple_of(2) || rc + 1 >= 255))
    {
        return Err(Refused(format!("IMMA.8816 on these registers at 0x{:x}", 16 * i)));
    }

    let lane = ctx.lane()?;
    if ctx.int8_sass_tc {
        let s = ctx.scratch_n(12)?;
        ctx.clear_scratch_caches();
        let mut new: Vec<Item> = Vec::new();
        let do_sat = sat && !zero_c;
        let (c0, c1) = if zero_c || do_sat { (255, 255) } else { (rc, rc + 1) };
        let (out0, out1) = if do_sat { (s + 6, s + 7) } else { (rd, rd + 1) };
        emit_imma_88k_tc(
            &mut new,
            i,
            wait,
            lane,
            s,
            &[(ra, rb)],
            c0,
            c1,
            out0,
            out1,
            src_a,
            src_b,
        )?;
        if do_sat {
            emit_sat_add_s32(&mut new, i, rd, rc, s + 6, [s, s + 1, s + 2])?;
            emit_sat_add_s32(&mut new, i, rd + 1, rc + 1, s + 7, [s, s + 1, s + 2])?;
        }
        let last = new.last_mut().unwrap();
        last.word = (last.word & !(31u128 << USCHED)) | (d.word & (31u128 << USCHED));
        return Ok(new);
    }

    let s = ctx.scratch_n(super::parse::imma_scratch_need())?;
    ctx.clear_scratch_caches();

    let mut new: Vec<Item> = Vec::new();
    let do_sat = sat && !zero_c;
    let (c0, c1) = if zero_c || do_sat { (255, 255) } else { (rc, rc + 1) };
    let (out0, out1) = if do_sat { (s + 7, s + 6) } else { (rd, rd + 1) };
    emit_imma_8816_core(
        &mut new, i, wait, lane, s, ra, rb, c0, c1, out0, out1, src_a, src_b,
    )?;
    if do_sat {
        // Both rd and rc are even, so rd != rc + 1; writing rd leaves rc + 1 intact.
        emit_sat_add_s32(&mut new, i, rd, rc, s + 7, [s, s + 1, s + 2])?;
        emit_sat_add_s32(&mut new, i, rd + 1, rc + 1, s + 6, [s, s + 1, s + 2])?;
    }
    let last = new.last_mut().unwrap();
    last.word = (last.word & !(31u128 << USCHED)) | (d.word & (31u128 << USCHED));
    Ok(new)
}

/// HMMA.1688 (`mma.m16n8k8` on halves): D[16x8] = A[16x8] * B[8x8] + C over the warp. Volta's
/// own instruction makes four products of 8x8x4 a warp, one for each eight threads, in four
/// steps (or two) each. Two of them do it, one for the even k and one for the odd (the
/// prototype's `matrix_product` says how).
///
/// The lanes that hold what a thread gathers and the two masks are those the function keeps
/// (`Ctx::kept`). The four registers of the gathered B are kept too: a product on the same
/// register of B as the last one that gathered, with nothing since that writes it and no
/// other way to it, does not gather again (`Ctx::kept_gathering`). In floats: 25 instructions
/// when it gathers, 14 when it does not (33 every time until 2026-11-18).
pub(super) fn translate_matrix_product(ctx: &mut Ctx, i: usize, d: &Decoded, wait: u128) -> Result<Vec<Item>, Refused> {
    translate_matrix_product_slot(ctx, i, d, wait, false)
}

pub(super) fn translate_matrix_product_slot(
    ctx: &mut Ctx,
    i: usize,
    d: &Decoded,
    wait: u128,
    second_half: bool,
) -> Result<Vec<Item>, Refused> {
    use assemble::OpVal::Int;
    let w = d.word;
    let asm = assemble::assemble;
    if d.op_or(OP_PG, 7) != 7 || d.op_or(OP_PG_AT_NOT, 0) != 0 {
        return Err(Refused(format!("HMMA.1688 under a predicate at 0x{:x}", 16 * i)));
    }
    if d.op_or(OP_RA_AT_NEGATE, 0) != 0
        || d.op_or(OP_RB_AT_NEGATE, 0) != 0
        || d.op_or(OP_SATFINITE, 0) != 0
        || d.op_or(OP_SIZE, 0) != 0
        || d.op_or(OP_ALTFMT, 0) != 0
        || !matches!(d.op_or(OP_DSTFMT, 0), 0 | 1)
    {
        return Err(Refused(format!("this form of HMMA.1688 at 0x{:x}", 16 * i)));
    }
    let floats = d.op_or(OP_DSTFMT, 0) == 1; // accumulators in floats (four registers), or in halves (two)
    let rd = d.op_or(OP_RD, 255);
    let ra = d.op_or(OP_RA, 255);
    let rb = d.op_or(OP_RB, 255);
    let rc = d.op_or(OP_RC, 255);
    // (The zero register for the accumulators: a product with nothing to add to. Volta's
    // instruction takes it too. In floats only: in halves the accumulators go through an
    // exchange first, which nothing would be needed for; no code at hand has that form.)
    let zero = rc == 255;
    if rd == 255
        || ra == 255
        || rb == 255
        || !rd.is_multiple_of(2)
        || !ra.is_multiple_of(2)
        || (!rc.is_multiple_of(2) && !zero)
        || (zero && !floats)
    {
        return Err(Refused(format!("HMMA.1688 on these registers at 0x{:x}", 16 * i)));
    }
    let d_set: Vec<u32> = (rd..rd + 4).collect();
    let c_set: Vec<u32> = if zero { Vec::new() } else { (rc..rc + 4).collect() };
    // (The destination may hold the register of B: what a product reads of B it reads first, into
    // registers of the translation; a product that does not gather does not read `rb` at all,
    // and the next one on that `rb` gathers again, because `kept_gathering` finds this product's
    // own write of it; a product of a pair on whole rows reads B from the rows that the
    // translation keeps. FlashInfer's attention kernels have such products. The destinations
    // that hold A stay refused: the steps read A again.)
    if floats
        && ((rd != rc && d_set.iter().any(|r| c_set.contains(r))) || d_set.iter().any(|r| *r == ra || *r == ra + 1))
    {
        return Err(Refused(format!(
            "HMMA.1688 that writes over its operands at 0x{:x}",
            16 * i
        )));
    }
    // Level 3: everything taken at the instruction. The lane is read there, the four values
    // (low, high, half, odd) computed there, B is gathered every time.
    let level3 = ctx.borrow.as_ref().is_some_and(|b| b.everything);
    let (low, high, half, near, even, other, sums, sums_hi, swapped, pair, b1, b2, s_all, takes, takes_a);
    if level3 {
        let lane = ctx.lane()?;
        let low_r = ctx.take(1, None)?;
        let high_r = ctx.take(1, None)?;
        let half_r = ctx.take(1, None)?;
        // The scratch registers of the product, taken by their alignment need instead of
        // as one block of 8: room can then be made in small functions where 8 consecutive
        // registers are not available.
        let sums_lo_r = ctx.take(2, Some("product sums 0-1"))?;
        let sums_hi_r = ctx.take(2, Some("product sums 2-3"))?;
        let swapped_r = ctx.take(2, Some("product swapped"))?;
        let pair_r = if !floats { ctx.take(1, Some("product pair"))? } else { 0 };
        let b1_r = ctx.take(2, Some("product gathered B1"))?;
        let b2_r = ctx.take(2, Some("product gathered B2"))?;
        // Names for the existing code.
        low = low_r;
        high = high_r;
        half = half_r;
        sums = sums_lo_r;
        sums_hi = sums_hi_r;
        near = sums_lo_r;
        even = sums_lo_r + 1;
        other = sums_hi_r;
        swapped = swapped_r;
        pair = pair_r;
        b1 = b1_r;
        b2 = b2_r;
        s_all = [sums_lo_r, sums_lo_r + 1, sums_hi_r, sums_hi_r + 1];
        takes = false; // always gather at level 3
        takes_a = false;
        let _ = lane; // used below by the closures that capture ctx via &mut
    } else {
        let (Some(low_r), Some(b1_r)) = (ctx.kept_at, ctx.gathered_at) else {
            return Err(Refused(
                "a product in a function that was not given the registers it keeps".into(),
            ));
        };
        let s = ctx.scratch_n(match (second_half, floats) {
            (false, true) => 6,
            (false, false) => 8,
            (true, true) => 12,
            (true, false) => 14,
        })?;
        low = low_r;
        high = low_r + 1;
        half = low_r + 2;
        // Of the scratch registers: the four of the sums, three of which first hold what is being
        // gathered of B; A with its halves swapped; and, for halves, all ones in the threads 2
        // and 3 of a group. For an unpaired `HMMA.16816`'s second half (`second_half == true`),
        // `swapped` and `b1..b2+1` use separate scratch slots (`s+6..s+12` for F32, `s+8..s+14`
        // for F16) so the two halves never thrash `holds`/`holds_a` against each other!
        sums = s;
        sums_hi = s + 2;
        near = s;
        even = s + 1;
        other = s + 2;
        pair = s + 6;
        s_all = [s, s + 1, s + 2, s + 3];
        if second_half {
            let off = if floats { 6 } else { 8 };
            swapped = s + off;
            b1 = s + off + 2;
            b2 = s + off + 4;
            takes = ctx.kept_gathering_b2(i, rb);
            if !takes {
                ctx.holds_b2 = Some((i, rb));
            }
            takes_a = ctx.kept_swapped_a2(i, ra);
            ctx.holds_a2 = Some((i, ra));
        } else {
            swapped = s + 4;
            b1 = b1_r;
            b2 = b1_r + 2;
            takes = ctx.kept_gathering(i, rb);
            if !takes {
                ctx.holds = Some((i, rb));
            }
            takes_a = ctx.kept_swapped(i, ra);
            ctx.holds_a = Some((i, ra));
        }
    }

    let mut new: Vec<Item> = Vec::new();
    let mut add = |word: u128, what: &'static str, waits: bool| {
        // The program's waits go on the first instruction only (which is unguarded), so
        // later instructions do not serialize on SEQUENCE if the original wait included it.
        let init_wait = if new.is_empty() { wait } else { 0 };
        let wait_bits = if waits { 1u128 << (WAIT + SEQUENCE) } else { 0 };
        new.push(Item::new(word | init_wait | wait_bits, i, what, true));
    };
    let shf = |rd_: u32, ra_: u32, sb_: u32, rc_: u32, dir_: &str, hilo_: &str, fmt_: &str| {
        asm(
            "shf__RuIR_RIR",
            &[
                ("Rd", Int(rd_)),
                ("Ra", Int(ra_)),
                ("Sb", Int(sb_)),
                ("Rc", Int(rc_)),
                ("dir", assemble::OpVal::Str(dir_)),
                ("hilo", assemble::OpVal::Str(hilo_)),
                ("fmt", assemble::OpVal::Str(fmt_)),
            ],
        )
    };
    let shf_cw = |rd_: u32, ra_: u32, sb_: u32, rc_: u32, dir_: &str, cw_: &str, hilo_: &str| {
        asm(
            "shf__RuIR_RIR",
            &[
                ("Rd", Int(rd_)),
                ("Ra", Int(ra_)),
                ("Sb", Int(sb_)),
                ("Rc", Int(rc_)),
                ("dir", assemble::OpVal::Str(dir_)),
                ("cw", assemble::OpVal::Str(cw_)),
                ("hilo", assemble::OpVal::Str(hilo_)),
                ("fmt", assemble::OpVal::Str("U32")),
            ],
        )
    };
    let choose = |rd_: u32, ra_: u32, rb_: u32, rc_: u32| {
        asm(
            "lop3_lut__RRR_RRR",
            &[
                ("Pu", Int(7)),
                ("Pp", Int(7)),
                ("Pp_not", Int(1)),
                ("imm8", Int(0xe4)),
                ("Rd", Int(rd_)),
                ("Ra", Int(ra_)),
                ("Rb", Int(rb_)),
                ("Rc", Int(rc_)),
            ],
        )
    };

    // `odd`: at level 3, computed after gathering into the register that held `half`
    // (since low/high/half are dead after the final shuffles). At other levels, from `kept`.
    let odd;
    let lut = |rd_: u32, ra_: u32, sb_: u32, rc_: u32, imm8: u32| {
        asm(
            "lop3_lut__RuIR_RIR",
            &[
                ("Pu", Int(7)),
                ("Pp", Int(7)),
                ("Pp_not", Int(1)),
                ("Rd", Int(rd_)),
                ("Ra", Int(ra_)),
                ("Sb", Int(sb_)),
                ("Rc", Int(rc_)),
                ("imm8", Int(imm8)),
            ],
        )
    };
    let prmt = |rd_: u32, ra_: u32, sel_: u32, rc_: u32| {
        asm(
            "prmt__RuIR_RIR",
            &[("Rd", Int(rd_)), ("Ra", Int(ra_)), ("Sb", Int(sel_)), ("Rc", Int(rc_))],
        )
    };
    if level3 {
        // At level 3: compute low, high, half from lane, then gather B (always), then
        // compute odd into the register that held half (dead after gathering: its last use
        // is the two choose operations before the final shuffles to b1..b2+1).
        let lane = ctx.lane()?;
        add(shf(low, 255, 1, lane, "R", "HI", "U32").unwrap(), "kept: low", false);
        add(lut(low, low, 8, 255, 0xc0).unwrap(), "kept: low", false);
        add(lut(low, low, 3, lane, 0xf8).unwrap(), "kept: low", false);
        add(lut(high, low, 16, 255, 0xfc).unwrap(), "kept: high", false);
        add(shf(half, lane, 28, 255, "L", "LO", "U32").unwrap(), "kept: half", false);
        add(shf(half, 255, 31, half, "R", "HI", "S32").unwrap(), "kept: half", false);
        // Gather B.
        add(
            asm(
                "shfl__RII",
                &[
                    ("shflmd", Int(3)),
                    ("Pu", Int(7)),
                    ("Rd", Int(near)),
                    ("Ra", Int(rb)),
                    ("Sb", Int(4)),
                    ("Sc", Int(31)),
                    ("dst_wr_sb", Int(SEQUENCE)),
                ],
            )
            .unwrap(),
            "neighbour",
            false,
        );
        add(
            shf_cw(swapped, ra, 16, ra, "L", "W", "HI").unwrap(),
            "halves swapped",
            false,
        );
        add(
            shf_cw(swapped + 1, ra + 1, 16, ra + 1, "L", "W", "HI").unwrap(),
            "halves swapped",
            false,
        );
        add(prmt(even, rb, 0x5410, near).unwrap(), "columns", true);
        add(prmt(other, rb, 0x7632, near).unwrap(), "columns", false);
        add(choose(near, other, even, half).unwrap(), "columns", false);
        add(choose(even, even, other, half).unwrap(), "columns", false);
        for &(to, value, lanes) in &[
            (b1, near, low),
            (b1 + 1, near, high),
            (b2, even, low),
            (b2 + 1, even, high),
        ] {
            add(
                asm(
                    "shfl__RRI",
                    &[
                        ("shflmd", Int(0)),
                        ("Pu", Int(7)),
                        ("Rd", Int(to)),
                        ("Ra", Int(value)),
                        ("Rb", Int(lanes)),
                        ("Sc", Int(31)),
                        ("dst_wr_sb", Int(SEQUENCE)),
                    ],
                )
                .unwrap(),
                "gathered",
                false,
            );
        }
        // low, high, half are dead. Compute odd into the register that held half.
        odd = half;
        add(shf(odd, lane, 31, 255, "L", "LO", "U32").unwrap(), "kept: odd", false);
        add(shf(odd, 255, 31, odd, "R", "HI", "S32").unwrap(), "kept: odd", false);
    } else if takes {
        odd = low + 3;
        if !takes_a {
            add(
                shf_cw(swapped, ra, 16, ra, "L", "W", "HI").unwrap(),
                "halves swapped",
                false,
            );
            add(
                shf_cw(swapped + 1, ra + 1, 16, ra + 1, "L", "W", "HI").unwrap(),
                "halves swapped",
                false,
            );
        }
    } else {
        odd = low + 3;
        // The elements (2k, c), (2k, c + 1) and (2k + 1, c), (2k + 1, c + 1) of B, in the lanes of an even group c.
        add(
            asm(
                "shfl__RII",
                &[
                    ("shflmd", Int(3)),
                    ("Pu", Int(7)),
                    ("Rd", Int(near)),
                    ("Ra", Int(rb)),
                    ("Sb", Int(4)),
                    ("Sc", Int(31)),
                    ("dst_wr_sb", Int(SEQUENCE)),
                ],
            )
            .unwrap(),
            "neighbour",
            false,
        );
        if !takes_a {
            add(
                shf_cw(swapped, ra, 16, ra, "L", "W", "HI").unwrap(),
                "halves swapped",
                false,
            );
            add(
                shf_cw(swapped + 1, ra + 1, 16, ra + 1, "L", "W", "HI").unwrap(),
                "halves swapped",
                false,
            );
        }
        add(prmt(even, rb, 0x5410, near).unwrap(), "columns", true);
        add(prmt(other, rb, 0x7632, near).unwrap(), "columns", false);
        // The upper half gives the other parity: first the odd k there, then the even.
        add(choose(near, other, even, half).unwrap(), "columns", false);
        add(choose(even, even, other, half).unwrap(), "columns", false);
        for &(to, value, lanes) in &[
            (b1, near, low),
            (b1 + 1, near, high),
            (b2, even, low),
            (b2 + 1, even, high),
        ] {
            add(
                asm(
                    "shfl__RRI",
                    &[
                        ("shflmd", Int(0)),
                        ("Pu", Int(7)),
                        ("Rd", Int(to)),
                        ("Ra", Int(value)),
                        ("Rb", Int(lanes)),
                        ("Sc", Int(31)),
                        ("dst_wr_sb", Int(SEQUENCE)),
                    ],
                )
                .unwrap(),
                "gathered",
                false,
            );
        }
    }

    if !floats {
        return translate_product_in_halves(
            ctx,
            i,
            d,
            wait,
            &mut new,
            choose,
            shf,
            (rd, ra, rc),
            (pair, odd, b1, b2, swapped, sums, s_all),
            level3,
        );
    }

    let step = |n: u32, to: u32, a: u32, b: u32, c: u32, sb: Option<u32>, rel: Option<u32>| {
        let mut ops = vec![
            ("size", Int(0)),
            ("dstfmt", Int(1)),
            ("srcfmt", Int(1)),
            ("step", Int(n)),
            ("satfinite", Int(0)),
            ("Rd", Int(to)),
            ("Ra", Int(a)),
            ("tnspA", Int(1)),
            ("Rb", Int(b)),
            ("tnspB", Int(0)),
            ("Rc", Int(c)),
        ];
        if let Some(s) = sb {
            ops.push(("dst_wr_sb", Int(s)));
        }
        if let Some(r) = rel {
            ops.push(("src_rel_sb", Int(r)));
        }
        let reuse = if n < 3 { REUSE_A | REUSE_B } else { 0 };
        with_no_yield(asm("hmma__884_f32", &ops).unwrap(), 2, reuse)
    };
    // Registers 0 to 3 of Volta's eight in scratch registers, 4 to 7 in the destination.
    // (At level 3, sums may not be contiguous: s_all names the four registers.)
    // (Drop the add closure so we can borrow new directly for .covered.)
    drop(add);
    let upper = if zero { rc } else { rc + 2 };
    let (s_lo, s_hi) = (sums, sums_hi);
    for (n, (to, c)) in [(s_lo, rc), (s_hi, upper), (rd, rc), (rd + 2, upper)]
        .iter()
        .enumerate()
    {
        let sb = if n == 3 { Some(SEQUENCE) } else { None };
        let init_wait = if new.is_empty() { wait } else { 0 };
        let wait_bits = if n == 0 { 1u128 << (WAIT + SEQUENCE) } else { 0 };
        let mut item = Item::new(
            step(n as u32, *to, ra, b1, *c, sb, None) | init_wait | wait_bits,
            i,
            "product",
            true,
        );
        item.covered = true;
        new.push(item);
    }
    for (n, to) in [s_lo, s_hi, rd, rd + 2].iter().enumerate() {
        let (sb, rel) = if n == 3 {
            (Some(SEQUENCE), Some(SEQUENCE))
        } else {
            (None, None)
        };
        let wait_bits = if n == 0 { 1u128 << (WAIT + SEQUENCE) } else { 0 };
        let mut item = Item::new(
            step(n as u32, *to, swapped, b2, *to, sb, rel) | wait_bits,
            i,
            "product",
            true,
        );
        item.covered = true;
        new.push(item);
    }
    {
        let last = new.last_mut().unwrap();
        last.word = with_stall(last.word & !(16u128 << USCHED), 8, true);
    }
    for k in 0..4u32 {
        let wait_bits = if k == 0 { 1u128 << (WAIT + SEQUENCE) } else { 0 };
        new.push(Item::new(
            choose(rd + k, rd + k, s_all[k as usize], odd).unwrap() | wait_bits,
            i,
            "the thread's own",
            true,
        ));
    }
    {
        let last = new.last_mut().unwrap();
        last.word = (last.word & !(31u128 << USCHED)) | (w & (31u128 << USCHED));
    }
    Ok(new)
}

/// The end of `matrix_product` for accumulators in halves (HMMA.1688.F16): Volta's
/// instruction then writes four registers of two halves, and a thread holds one row of its
/// eight threads' product.
/// At level 3: `pair` is computed from `lane` here (after gathering: the register that held
/// `half` now holds `odd`, and `pair` goes into a scratch register).
#[allow(clippy::too_many_arguments)]
fn translate_product_in_halves(
    ctx: &mut Ctx,
    i: usize,
    d: &Decoded,
    wait: u128,
    new: &mut Vec<Item>,
    choose: impl Fn(u32, u32, u32, u32) -> Option<u128>,
    shf: impl Fn(u32, u32, u32, u32, &str, &str, &str) -> Option<u128>,
    registers: (u32, u32, u32),
    scratch: (u32, u32, u32, u32, u32, u32, [u32; 4]),
    level3: bool,
) -> Result<Vec<Item>, Refused> {
    use assemble::OpVal::Int;
    let w = d.word;
    let asm = assemble::assemble;
    let lane = ctx.lane()?;
    let (rd, ra, rc) = registers;
    let (pair, odd, b1, b2, swapped, _sums, sa) = scratch;

    let mut add = |word: u128, what: &'static str, waits: bool| {
        let init_wait = if new.is_empty() { wait } else { 0 };
        let wait_bits = if waits { 1u128 << (WAIT + SEQUENCE) } else { 0 };
        new.push(Item::new(word | init_wait | wait_bits, i, what, true));
    };

    // All ones in the threads 2 and 3 of each group (bit 1 of the lane).
    add(shf(pair, lane, 30, 255, "L", "LO", "U32").unwrap(), "pair", false);
    add(shf(pair, 255, 31, pair, "R", "HI", "S32").unwrap(), "pair", false);
    // The accumulator this thread holds for the other one, sent; then its row of the eight threads' matrix.
    add(choose(sa[2], rc, rc + 1, pair).unwrap(), "for the other", false);
    add(
        asm(
            "shfl__RII",
            &[
                ("shflmd", Int(3)),
                ("Pu", Int(7)),
                ("Rd", Int(sa[3])),
                ("Ra", Int(sa[2])),
                ("Sb", Int(2)),
                ("Sc", Int(31)),
                ("dst_wr_sb", Int(SEQUENCE)),
            ],
        )
        .unwrap(),
        "exchange",
        false,
    );
    add(choose(sa[0], sa[3], rc, pair).unwrap(), "row", true);
    add(choose(sa[1], rc + 1, sa[3], pair).unwrap(), "row", false);
    add(choose(sa[2], sa[3], rc, pair).unwrap(), "row", false);
    add(choose(sa[3], rc + 1, sa[3], pair).unwrap(), "row", false);

    let step = |n: u32, a: u32, b: u32, sb: Option<u32>, rel: Option<u32>| {
        let mut ops = vec![
            ("size", Int(0)),
            ("dstfmt", Int(0)),
            ("srcfmt", Int(0)),
            ("step", Int(n)),
            ("satfinite", Int(0)),
            ("Rd", Int(sa[2 * n as usize])),
            ("Ra", Int(a)),
            ("tnspA", Int(1)),
            ("Rb", Int(b)),
            ("tnspB", Int(0)),
            ("Rc", Int(sa[2 * n as usize])),
        ];
        if let Some(s) = sb {
            ops.push(("dst_wr_sb", Int(s)));
        }
        if let Some(r) = rel {
            ops.push(("src_rel_sb", Int(r)));
        }
        let reuse = if n == 0 { REUSE_A | REUSE_B } else { 0 };
        with_no_yield(asm("hmma__884_f16_f16", &ops).unwrap(), 4, reuse)
    };
    // As the compiler has them: four cycles apart, thirteen after the last.
    // (Drop the add closure so we can borrow new directly for .covered.)
    drop(add);
    for n in 0..2u32 {
        let sb = if n == 1 { Some(SEQUENCE) } else { None };
        let wait_bits = if n == 0 { 1u128 << (WAIT + SEQUENCE) } else { 0 };
        let mut item = Item::new(step(n, ra, b1, sb, None) | wait_bits, i, "product", true);
        item.covered = true;
        new.push(item);
    }
    for n in 0..2u32 {
        let (sb, rel) = if n == 1 {
            (Some(SEQUENCE), Some(SEQUENCE))
        } else {
            (None, None)
        };
        let wait_bits = if n == 0 { 1u128 << (WAIT + SEQUENCE) } else { 0 };
        let mut item = Item::new(step(n, swapped, b2, sb, rel) | wait_bits, i, "product", true);
        item.covered = true;
        new.push(item);
    }
    {
        let last = new.last_mut().unwrap();
        last.word = with_stall(last.word, 13, true);
    }
    // Back: the row of the thread, what it holds for the other one sent, and its own two registers.
    // (Reinstate the add helper as a function call: push with wait bits.)
    let push_item = |new: &mut Vec<Item>, word: u128, what: &'static str, waits: bool| {
        let wait_bits = if waits { 1u128 << (WAIT + SEQUENCE) } else { 0 };
        new.push(Item::new(word | wait_bits, i, what, true));
    };
    push_item(new, choose(sa[0], sa[2], sa[0], odd).unwrap(), "row", true);
    push_item(new, choose(sa[1], sa[3], sa[1], odd).unwrap(), "row", false);
    push_item(new, choose(sa[2], sa[0], sa[1], pair).unwrap(), "for the other", false);
    push_item(
        new,
        asm(
            "shfl__RII",
            &[
                ("shflmd", Int(3)),
                ("Pu", Int(7)),
                ("Rd", Int(sa[3])),
                ("Ra", Int(sa[2])),
                ("Sb", Int(2)),
                ("Sc", Int(31)),
                ("dst_wr_sb", Int(SEQUENCE)),
            ],
        )
        .unwrap(),
        "exchange",
        false,
    );
    push_item(new, choose(rd, sa[3], sa[0], pair).unwrap(), "the thread's own", true);
    push_item(
        new,
        choose(rd + 1, sa[1], sa[3], pair).unwrap(),
        "the thread's own",
        false,
    );
    {
        let last = new.last_mut().unwrap();
        last.word = (last.word & !(31u128 << USCHED)) | (w & (31u128 << USCHED));
    }
    let _ = level3;
    Ok(std::mem::take(new))
}

pub(super) fn translate_uniform_address(
    ctx: &mut Ctx,
    i: usize,
    d: &Decoded,
    plain: &str,
) -> Result<Vec<Item>, Refused> {
    let w = d.word;
    let part_id = if d.has_op(OP_RA_URB) { OP_RA_URB } else { OP_RA_URC };
    let part_name = if part_id == OP_RA_URB { "Ra_URb" } else { "Ra_URc" };
    let shared = SHARED.contains(&plain);
    let drop_key = if shared {
        format!("{},stride,Ra", part_name)
    } else {
        format!("{},sp2,TABLE,Ra", part_name)
    };
    let rule_idx = rule::find_rule(d.name, plain, &drop_key)
        .ok_or_else(|| Refused(format!("no rule from {} to {}", d.name, plain)))?;
    for &(key, fid) in rule::dropped_fields(rule_idx) {
        // (What a load says to the cache about its neighbours, `sp2`, sm_70 has no way to say: it
        // is left out, as for a load at a plain address.)
        if !matches!(key, "Ra" | "stride" | "sp2") && key != part_name && field::get(fid, w) != 0 {
            return Err(Refused(format!(
                "{} at 0x{:x} asks for something sm_70 loads do not have ({})",
                d.name,
                16 * i,
                key
            )));
        }
    }
    let out = apply_rule(ctx, rule_idx, i, d)?;
    let part_val = d.op_or(part_id, 63);
    if part_val == 63 {
        return Err(Refused(format!(
            "{} at 0x{:x} has a value that sm_70 does not have",
            d.name,
            16 * i
        )));
    }
    let uniform_r = ctx.r(part_val)?;
    let ra = d.op_or(OP_RA, 255);
    let wait = w & (63u128 << WAIT);

    if ra == 255 {
        // Nothing but the uniform part: the plain instruction on its ordinary registers.
        let out_word = put_operand_by_class(plain, out, "Ra", uniform_r as u64, false)?;
        return Ok(vec![late(plain, out_word, i, "on the uniform part")?]);
    }

    if shared {
        // In shared memory: 32 bits, the register times its stride plus the uniform part.
        // Emit FXU IADD3 (scale == 1) or LEA (scale == 4, 8, 16) instead of IMAD.
        let shift = match d.op_or(OP_STRIDE, 0) {
            0 => 0u32,
            1 => 2,
            2 => 3,
            3 => 4,
            other => return Err(Refused(format!("unknown stride {}", other))),
        };
        let shadow = ctx.pool(1)?;
        let add = if shift == 0 {
            assemble::assemble(
                "iadd3_noimm__RRR_RRR",
                &[
                    ("Rd", assemble::OpVal::Int(shadow)),
                    ("Ra", assemble::OpVal::Int(ra)),
                    ("Rb", assemble::OpVal::Int(uniform_r)),
                    ("Rc", assemble::OpVal::Int(255)),
                ],
            )
            .ok_or_else(|| Refused("cannot assemble IADD3 for address".into()))?
        } else {
            assemble::assemble(
                "lea_lo_noimm__RRR_RRR",
                &[
                    ("Rd", assemble::OpVal::Int(shadow)),
                    ("Ra", assemble::OpVal::Int(ra)),
                    ("Rb", assemble::OpVal::Int(uniform_r)),
                    ("scaleU5", assemble::OpVal::Int(shift)),
                ],
            )
            .ok_or_else(|| Refused("cannot assemble LEA for address".into()))?
        };
        let out_word = put_operand_by_class(plain, out, "Ra", shadow as u64, false)?;
        return Ok(vec![
            Item::new(add | wait, i, "address", true),
            late(plain, out_word, i, "on the sum")?,
        ]);
    }

    // The lower word of Ra, taken as unsigned, added to the 64 bits of the uniform part; then the
    // upper word of Ra if it has one.
    let wide = d.name.ends_with("Ra64");
    let shadow = ctx.pool(2)?;
    let mut items = vec![];
    let add_lo = assemble::assemble(
        "imad_wide__RsIR_RIR",
        &[
            ("Rd", assemble::OpVal::Int(shadow)),
            ("Ra", assemble::OpVal::Int(ra)),
            ("Sb", assemble::OpVal::Int(1)),
            ("Rc", assemble::OpVal::Int(uniform_r)),
            ("fmt", assemble::OpVal::Str("U32")),
        ],
    )
    .ok_or_else(|| Refused("cannot assemble IMAD.WIDE for address".into()))?;
    items.push(Item::new(add_lo | wait, i, "address", true));
    if wide {
        let add_hi = assemble::assemble(
            "iadd3_noimm__RRR_RRR",
            &[
                ("Rd", assemble::OpVal::Int(shadow + 1)),
                ("Ra", assemble::OpVal::Int(shadow + 1)),
                ("Rb", assemble::OpVal::Int(ra + 1)),
                ("Rc", assemble::OpVal::Int(255)),
            ],
        )
        .ok_or_else(|| Refused("cannot assemble IADD3 for address".into()))?;
        items.push(Item::new(add_hi | wait, i, "address", true));
    }
    let out_word = put_operand_by_class(plain, out, "Ra", shadow as u64, false)?;
    items.push(late(plain, out_word, i, "on the sum")?);
    Ok(items)
}

pub(super) fn translate_rule(ctx: &mut Ctx, i: usize, d: &Decoded, target: &str) -> Result<Vec<Item>, Refused> {
    let rule_idx =
        rule::find_rule(d.name, target, "").ok_or_else(|| Refused(format!("no rule from {} to {}", d.name, target)))?;
    let mut out = apply_rule(ctx, rule_idx, i, d)?;
    let after = ctx.dec70.decode(out);
    let mut await_write = false;
    if let Some(ref after_d) = after {
        if LATE_WRITER_KINDS.contains(&after_d.kind) && ((out >> WRITE_BARRIER) & 7) == 7 {
            let writes_reg = after_d.writes.iter().any(|&(letter, r)| letter == LETTER_R && r != 255);
            let writes_borrowed = ctx.borrow.as_ref().is_some_and(|b| {
                after_d
                    .writes
                    .iter()
                    .any(|&(letter, r)| letter == LETTER_R && r != 255 && b.used.contains(&r))
            });
            let upgraded_writer = !LATE_WRITER_KINDS.contains(&d.kind) && writes_reg;
            if writes_borrowed || upgraded_writer {
                // A rule target whose result arrives late (`MIO_FAST` / `MIO_SLOW`, such as `UFLO`
                // -> `FLO` or `S2UR` -> `S2R`) must name a write scoreboard when writing a borrowed
                // register or when translated from a fixed-latency instruction (`!LATE_WRITER_KINDS`,
                // whose readers in the program wait on no scoreboard), before `late()` chooses the
                // read scoreboard so the two barriers stay distinct (`read_announced`).
                out = (out & !(7 << WRITE_BARRIER)) | (u128::from(ARRIVES) << WRITE_BARRIER);
                await_write = upgraded_writer;
            }
        }
        if after_d.kind.is_late() {
            let cls = &crate::generated::classes::VF_CLASSES[after_d.class_id as usize];
            let reads = &crate::generated::classes::VF_READS[cls.12 as usize..(cls.12 + cls.13) as usize];
            // Whether an operand of the result stands for a uniform operand of the instruction: the
            // register that stands for it in the whole function, or the one it was loaded into from
            // the frame for this instruction.
            let from_uniform = |name_id: u16| {
                let back = ordinary_back(OP_NAMES[name_id as usize], &d.ops);
                back != name_id
                    && d.op(back)
                        .is_some_and(|u| ctx.place.contains_key(&u) || ctx.mem_regs.contains_key(&u))
            };
            if reads
                .iter()
                .any(|&(letter, name_id, _)| letter == LETTER_R && after_d.has_op(name_id) && from_uniform(name_id))
            {
                // It reads a uniform register, and reads its operands late (`late`).
                let mut item = late(after_d.name, out, i, "ordinary registers")?;
                if await_write {
                    item.also.push(ARRIVES);
                }
                return Ok(vec![item]);
            }
        }
    }
    let mut item = Item::new(out, i, "ordinary registers", true);
    if await_write {
        item.also.push(ARRIVES);
    }
    Ok(vec![item])
}

fn ordinary_back(operand: &str, ops: &[(u16, u32)]) -> u16 {
    // Map back: for "Ra" check "URa", etc.
    let u_name = format!("U{}", operand);
    let ur_name = operand.replace("_R", "_UR");
    for &(nid, _) in ops {
        let name = OP_NAMES[nid as usize];
        if name == u_name || name == ur_name {
            return nid;
        }
    }
    // Return the original name ID
    OP_NAMES.iter().position(|&n| n == operand).unwrap_or(0) as u16
}
