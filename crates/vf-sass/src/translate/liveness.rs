//! Predicate liveness: which predicates (ordinary and uniform) hold a value that may
//! still be read, before and after each instruction. Used by `stand_ins` to assign
//! ordinary predicates to uniform ones.

use std::collections::{HashMap, HashSet};

use crate::decode::{Decoded, Kind, LETTER_P, LETTER_Q, LETTER_U};
use crate::field;
use crate::generated::fields::*;
use crate::generated::special::{UNIFORM_ADDRESS, WRITE_BARRIER};

use super::parse::FuncData;
use super::util::find_relative;

// ---- Liveness ----

/// Which predicates hold a value that may still be read, before and after each instruction: bits 0
/// to 6 the ordinary ones, bits 7 to 13 the uniform ones; and where each instruction leads.
pub(super) struct Liveness {
    pub(super) live_in: Vec<u64>,
    pub(super) live_out: Vec<u64>,
    pub(super) defs: Vec<u64>,
    pub(super) uses: Vec<u64>,
    pub(super) kills: Vec<u64>,
    pub(super) external: Vec<bool>,
    pub(super) successors: Vec<Vec<usize>>,
}

pub(super) fn compute_liveness(fd: &FuncData) -> Liveness {
    let n = fd.src.len();
    let returns_to: Vec<usize> = fd
        .src
        .iter()
        .enumerate()
        .filter(|(i, d)| d.name.starts_with("call_rel") && *i + 1 < n)
        .map(|(i, _)| i + 1)
        .collect();

    let mut defs = vec![0u64; n];
    let mut uses = vec![0u64; n];
    let mut external = vec![false; n];
    let mut kills = vec![0u64; n];
    let mut successors: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut ends = vec![0u64; n];
    let everything: u64 = (1 << 14) - 1;

    for (i, d) in fd.src.iter().enumerate() {
        let pg_true = d.op_or(OP_PG, 7) == 7 && d.op_or(OP_PG_AT_NOT, 0) == 0;
        let upg_true = d.op_or(OP_UPG, 7) == 7 && d.op_or(OP_UPG_AT_NOT, 0) == 0;
        let unguarded = pg_true && upg_true;

        for &(letter, reg, _) in &d.reads {
            match letter {
                LETTER_P => {
                    uses[i] |= 1 << reg;
                }
                LETTER_Q => {
                    uses[i] |= 1 << (reg + 7);
                }
                _ => {}
            }
        }
        for &(letter, reg) in &d.writes {
            match letter {
                LETTER_P => {
                    defs[i] |= 1 << reg;
                }
                LETTER_Q => {
                    defs[i] |= 1 << (reg + 7);
                }
                _ => {}
            }
        }
        // The predicates that P2R reads and R2P writes are in a mask: a number, or else any.
        // (What R2P writes is not taken to end the life of what the predicate held: nvdisasm,
        // which validate.py checks the predicates against, does not take it so either.)
        let mask = if matches!(d.name, "p2r__RsIR_RIR" | "r2p__RIR") {
            d.op_or(OP_SB, 0x7f) as u64 & 0x7f
        } else {
            0x7f
        };
        if d.mnemonic == "P2R" {
            uses[i] |= mask;
        }
        if d.name == "up2ur__Imm" {
            uses[i] |= ((d.op_or(OP_SB, 0x7f) & 0x7f) as u64) << 7;
        }
        if d.name == "ur2up__Imm" {
            defs[i] |= ((d.op_or(OP_SB, 0x7f) & 0x7f) as u64) << 7;
        }
        if d.mnemonic == "R2P" {
            defs[i] |= mask;
        } else if unguarded {
            kills[i] = defs[i];
        }

        let rel = find_relative(d, 75);
        let target = rel.map(|(fid, scale)| (16 * i as i64 + 16 + field::signed(fid, d.word) * scale as i64) as u64);
        let mut falls = true;
        if d.mnemonic == "EXIT" && unguarded {
            falls = false;
        } else if d.name == "ret__REL" {
            // (A return under its second predicate is a conditional one: `unconditional`.)
            falls = !crate::pairing::unconditional(d);
            successors[i].extend_from_slice(&returns_to);
        } else if matches!(d.name, "brx_" | "brxu_")
            && let Some(places) = fd.table_at(16 * i as u64)
        {
            // To one of the places its table lists.
            falls = !unguarded;
            successors[i].extend(
                places
                    .iter()
                    .filter(|&&t| t % 16 == 0 && t < (16 * n) as u64)
                    .map(|&t| (t / 16) as usize),
            );
        } else if d.mnemonic == "RET" || matches!(d.mnemonic, "BRX" | "BRXU" | "JMX" | "JMP") {
            falls = if d.mnemonic == "RET" {
                !crate::pairing::unconditional(d)
            } else {
                !unguarded
            };
            ends[i] = everything;
        } else if d.mnemonic == "BRA" && unguarded {
            // (BRA.DIV and BRA.CONV go by whether the threads of the warp are together: the code
            // after them is where the others go. Taken as always taken until 2026-11-17: the
            // helper that a warp calls when it is not together was left out of the lives.)
            let pp_true = d.op_or(OP_PP, 7) == 7 && d.op_or(OP_PP_AT_NOT, 0) == 0;
            if pp_true && d.op_or(OP_COND, 0) == 0 {
                falls = false;
            }
        } else if d.name.starts_with("call_abs") {
            external[i] = true;
        }

        if falls && i + 1 < n {
            successors[i].push(i + 1);
        }
        if let Some(t) = target
            && d.name != "ret__REL"
            && d.mnemonic != "RET"
            && !matches!(d.mnemonic, "BRX" | "BRXU" | "JMX" | "JMP")
            && t % 16 == 0
            && t < (16 * n) as u64
        {
            successors[i].push((t / 16) as usize);
        }
    }

    let mut live_in = vec![0u64; n];
    let mut live_out: Vec<u64> = ends.clone();
    let mut changed = true;
    while changed {
        changed = false;
        for i in (0..n).rev() {
            let mut out = ends[i];
            for &s in &successors[i] {
                out |= live_in[s];
            }
            let into = uses[i] | (out & !kills[i]);
            if out != live_out[i] || into != live_in[i] {
                live_out[i] = out;
                live_in[i] = into;
                changed = true;
            }
        }
    }
    Liveness {
        live_in,
        live_out,
        defs,
        uses,
        kills,
        external,
        successors,
    }
}

/// Virtual slot assigned to a uniform register by Level-0 interference coloring.
#[derive(Clone, Copy, Debug)]
pub(super) enum UrSlot {
    /// Half (`0` = low, `1` = high) of virtual 2-aligned pair `vp`.
    PairHalf(u32, u32),
    /// Standalone virtual single `vs`.
    Single(u32),
}

/// Result of coloring non-interfering uniform register live ranges in a single function.
pub(super) struct UrColoring {
    pub(super) num_pairs: u32,
    pub(super) num_singles: u32,
    pub(super) slots: HashMap<u32, UrSlot>,
}

/// Whether `d` reads/writes uniform registers exclusively through fast fixed-latency sm_70
/// instructions (or `late`-guarded uniform-address ops), so non-interfering URs can safely
/// share a physical register without late-reader WAR or scoreboarded-writer WAW hazards.
fn is_fast_ur_op(d: &Decoded) -> bool {
    if d.mnemonic == "ULDC" || d.name == "ldsm__URsIR" {
        return true;
    }
    if UNIFORM_ADDRESS.iter().any(|(prefix, _)| d.name.starts_with(prefix)) {
        return true;
    }
    if d.name.starts_with("call")
        || matches!(d.mnemonic, "R2P" | "S2UR" | "VOTEU" | "UFLO" | "UPOPC" | "UBREV" | "UR2UP")
    {
        return false;
    }
    if ((d.word >> WRITE_BARRIER) & 7) != 7 {
        return false;
    }
    if matches!(
        d.mnemonic,
        "UMOV"
            | "R2UR"
            | "UIADD3"
            | "UIMAD"
            | "ULOP3"
            | "USHF"
            | "ULEA"
            | "USEL"
            | "UPRMT"
            | "UISETP"
            | "USGXT"
            | "UBMSK"
    ) {
        return true;
    }
    matches!(d.kind, Kind::FXU | Kind::IMAD | Kind::FMAI)
}

/// Color non-interfering uniform registers in `unhomed` (with 64-bit pairs `pairs`) into a
/// minimal number of virtual 2-aligned pairs and single registers using exact CFG liveness.
pub(super) fn color_uniforms(fd: &FuncData, unhomed: &[u32], pairs: &[u32]) -> UrColoring {
    if unhomed.is_empty() {
        return UrColoring {
            num_pairs: 0,
            num_singles: 0,
            slots: HashMap::new(),
        };
    }
    let n = fd.src.len();
    let pred_live = compute_liveness(fd);

    let mut reads_u = vec![0u64; n];
    let mut writes_u = vec![0u64; n];
    let mut kills_u = vec![0u64; n];
    let mut all_u = 0u64;
    let mut unmergeable_u = 0u64;
    for (i, d) in fd.src.iter().enumerate() {
        let pg_true = d.op_or(OP_PG, 7) == 7 && d.op_or(OP_PG_AT_NOT, 0) == 0;
        let upg_true = d.op_or(OP_UPG, 7) == 7 && d.op_or(OP_UPG_AT_NOT, 0) == 0;
        for &(letter, reg, _) in &d.reads {
            if letter == LETTER_U && reg < 63 {
                reads_u[i] |= 1u64 << reg;
            }
        }
        for &(letter, reg) in &d.writes {
            if letter == LETTER_U && reg < 63 {
                writes_u[i] |= 1u64 << reg;
            }
        }
        let touched = reads_u[i] | writes_u[i];
        all_u |= touched;
        if touched != 0 && (fd.ampere_ops.contains_key(&i) || !is_fast_ur_op(d)) {
            unmergeable_u |= touched;
        }
        if pg_true && upg_true && !d.name.starts_with("call") {
            kills_u[i] = writes_u[i];
        }
    }

    // Conservatively treat all URs as live at external calls or unknown indirect exits.
    let mut ends = vec![0u64; n];
    for (i, d) in fd.src.iter().enumerate() {
        if pred_live.external[i] {
            reads_u[i] |= all_u;
            kills_u[i] = 0;
        }
        let has_table = matches!(d.name, "brx_" | "brxu_") && fd.table_at(16 * i as u64).is_some();
        if (d.mnemonic == "RET" && d.name != "ret__REL")
            || (matches!(d.mnemonic, "BRX" | "BRXU" | "JMX" | "JMP") && !has_table)
        {
            ends[i] = all_u;
        }
    }

    let mut live_in = vec![0u64; n];
    let mut live_out = ends.clone();
    let mut changed = true;
    while changed {
        changed = false;
        for i in (0..n).rev() {
            let mut out = ends[i];
            for &s in &pred_live.successors[i] {
                out |= live_in[s];
            }
            let into = reads_u[i] | (out & !kills_u[i]);
            if out != live_out[i] || into != live_in[i] {
                live_out[i] = out;
                live_in[i] = into;
                changed = true;
            }
        }
    }

    let busy_u: Vec<u64> = (0..n)
        .map(|i| live_in[i] | live_out[i] | reads_u[i] | writes_u[i])
        .collect();

    let pairs_set: HashSet<u32> = pairs.iter().copied().collect();
    let mut pair_units: Vec<(u32, Vec<usize>, bool)> = Vec::new();
    let mut single_units: Vec<(u32, Vec<usize>, bool)> = Vec::new();
    for &u in unhomed {
        if u > 0 && pairs_set.contains(&(u - 1)) {
            continue;
        }
        if pairs_set.contains(&u) {
            let mask = 3u64 << u;
            let mergeable = (unmergeable_u & mask) == 0;
            let span: Vec<usize> = if mergeable {
                (0..n).filter(|&i| busy_u[i] & mask != 0).collect()
            } else {
                (0..n).collect()
            };
            pair_units.push((u, span, mergeable));
        } else {
            let mask = 1u64 << u;
            let mergeable = (unmergeable_u & mask) == 0;
            let span: Vec<usize> = if mergeable {
                (0..n).filter(|&i| busy_u[i] & mask != 0).collect()
            } else {
                (0..n).collect()
            };
            single_units.push((u, span, mergeable));
        }
    }
    // Longest live ranges first (standard greedy graph-coloring order).
    pair_units.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then(a.0.cmp(&b.0)));
    single_units.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then(a.0.cmp(&b.0)));

    let mut slots: HashMap<u32, UrSlot> = HashMap::new();
    // Per-half occupancy for virtual pairs: index `2 * vp + half`.
    let mut pair_half_occ: Vec<Vec<bool>> = Vec::new();
    for (u, span, mergeable) in pair_units {
        let num_vp = pair_half_occ.len() / 2;
        let chosen = if mergeable {
            (0..num_vp).find(|&vp| {
                span.iter()
                    .all(|&i| !pair_half_occ[2 * vp][i] && !pair_half_occ[2 * vp + 1][i])
            })
        } else {
            None
        };
        let vp = match chosen {
            Some(vp) => vp,
            None => {
                pair_half_occ.push(vec![!mergeable; n]);
                pair_half_occ.push(vec![!mergeable; n]);
                num_vp
            }
        };
        for &i in &span {
            pair_half_occ[2 * vp][i] = true;
            pair_half_occ[2 * vp + 1][i] = true;
        }
        slots.insert(u, UrSlot::PairHalf(vp as u32, 0));
        slots.insert(u + 1, UrSlot::PairHalf(vp as u32, 1));
    }

    let mut single_occ: Vec<Vec<bool>> = Vec::new();
    for (u, span, mergeable) in single_units {
        if mergeable {
            // First try to pack into an existing virtual single slot.
            if let Some(vs) = (0..single_occ.len()).find(|&vs| span.iter().all(|&i| !single_occ[vs][i])) {
                for &i in &span {
                    single_occ[vs][i] = true;
                }
                slots.insert(u, UrSlot::Single(vs as u32));
                continue;
            }
            // Next try to tuck into a free half of an existing virtual pair.
            if let Some(h) = (0..pair_half_occ.len()).find(|&h| span.iter().all(|&i| !pair_half_occ[h][i])) {
                for &i in &span {
                    pair_half_occ[h][i] = true;
                }
                slots.insert(u, UrSlot::PairHalf((h / 2) as u32, (h % 2) as u32));
                continue;
            }
        }
        // Otherwise open a new virtual single.
        let vs = single_occ.len();
        let mut occ = vec![!mergeable; n];
        for &i in &span {
            occ[i] = true;
        }
        single_occ.push(occ);
        slots.insert(u, UrSlot::Single(vs as u32));
    }

    UrColoring {
        num_pairs: (pair_half_occ.len() / 2) as u32,
        num_singles: single_occ.len() as u32,
        slots,
    }
}
