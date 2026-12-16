//! Function parsing: decode a section of machine code, find the uniform registers
//! and predicates it uses, and decide what the translation needs. The jump tables
//! of the function's attributes.

use std::collections::HashMap;

use crate::decode::{Decoded, Decoder, LETTER_Q, LETTER_R};
use crate::generated::fields::*;
use crate::generated::special::*;

use super::{GATHERED, KEPT, Refused, RegSet, is_matrix, regset_set, regset_test};

/// The jump tables of a function, from its attributes: for each branch through a register, its
/// offset and the offsets it may lead to, in the order of the record (0x34), which is, for each:
/// the branch, a zero, how many places, the places.
pub(super) fn tables_of(data: &[u8]) -> Result<Vec<(u64, Vec<u64>)>, Refused> {
    let mut out: Vec<(u64, Vec<u64>)> = Vec::new();
    let mut pos = 0;
    while pos + 4 <= data.len() {
        let fmt = data[pos];
        let attr = data[pos + 1];
        let val = u16::from_le_bytes(data[pos + 2..pos + 4].try_into().unwrap()) as usize;
        if fmt == 4 && attr == 0x34 {
            let whole = ((pos + 4 + val).min(data.len()) - (pos + 4)) / 4;
            let words: Vec<u64> = (0..whole)
                .map(|j| u32::from_le_bytes(data[pos + 4 + 4 * j..pos + 8 + 4 * j].try_into().unwrap()) as u64)
                .collect();
            let mut at = 0;
            while at < words.len() {
                if at + 3 > words.len() || words[at + 1] != 0 || at + 3 + words[at + 2] as usize > words.len() {
                    return Err(Refused("a record of jump tables that is not understood".into()));
                }
                let places = words[at + 3..at + 3 + words[at + 2] as usize].to_vec();
                match out.iter_mut().find(|(branch, _)| *branch == words[at]) {
                    Some(entry) => entry.1 = places,
                    None => out.push((words[at], places)),
                }
                at += 3 + words[at + 2] as usize;
            }
        }
        pos += if fmt == 4 { 4 + val } else { 4 };
    }
    Ok(out)
}

// ---- Function parsing ----
pub(super) struct FuncData {
    pub(super) name: String,
    pub(super) registers: u32,
    /// Its jump tables (`tables_of`).
    pub(super) tables: Vec<(u64, Vec<u64>)>,
    pub(super) src: Vec<Decoded>,
    /// The uniform registers it reads or writes, in order.
    pub(super) uniform: Vec<u32>,
    /// The lower one of each two that an instruction takes as one value (a constant of 64 bits,
    /// an address, a product).
    pub(super) pairs: Vec<u32>,
    /// How many registers the pool needs (0, 1, or 2) (`Ctx::pool`).
    pub(super) pool_need: u32,
    pub(super) uniform_predicates: Vec<u32>,
    pub(super) highest: u32,
    /// How many scratch registers the expanded instruction sequences need (without pairing).
    pub(super) scratch_need: u32,
    /// Minimum scratch registers required by Ampere-emulated ops (`GlobalToShared`, `Bf16*`, `IncrementShared`).
    pub(super) ampere_scratch_need: u32,
    /// Required alignment (2 or 4) for `scratch_at` (4 when `GlobalToShared` is present).
    pub(super) scratch_align: u32,
    /// Whether a register for the lane of the thread is needed.
    pub(super) needs_lane: bool,
    /// How many instructions are tensor-core products (HMMA.1688).
    pub(super) product_count: u32,
    /// A symbol of another function points into it: it can be entered elsewhere than at its start.
    pub(super) entered_inside: bool,
    pub(super) ampere: bool,
    pub(super) ampere_ops: HashMap<usize, super::ampere::Operation>,
    /// Mapping from normalized `src` instruction index back to original cubin instruction index
    /// when `ampere` expands `HMMA.16816` pairs into `HMMA.1688` instructions.
    pub(super) norm_to_orig: Option<Vec<usize>>,
}

/// Exact scratch registers (even: 2, 4, 6, or 8) required by `translate_matrix_load` for `d`.
pub(super) fn ldsm_scratch_need(d: &Decoded) -> u32 {
    let count = 1u32 << d.op_or(OP_NUM, 0);
    let transposed = d.op_or(OP_MODE, 0) == 1;
    let has_uniform = d.name == "ldsm__URsIR" && d.op_or(OP_RA_URB, 63) != 63;
    let regs = if !transposed {
        // part(0), group(1), optional sum_(2), lanes[1..count]
        2 + u32::from(has_uniform) + count.saturating_sub(1)
    } else {
        // part(0), group(1), optional other(2 when count > 1), optional sum_, second[0..count]
        2 + u32::from(count > 1) + u32::from(has_uniform) + count
    };
    regs.next_multiple_of(2)
}

/// Exact scratch registers (6 for F32, 8 for F16) required by unpaired `translate_matrix_product`.
pub(super) fn hmma_scratch_need(d: &Decoded) -> u32 {
    if d.op_or(OP_DSTFMT, 0) == 1 { 6 } else { 8 }
}

/// Exact scratch registers required by `translate_movm`.
pub(super) fn movm_scratch_need() -> u32 {
    4
}

/// Exact scratch registers required by `translate_imma`.
pub(super) fn imma_scratch_need() -> u32 {
    8
}

impl FuncData {
    /// The places the branch through a register at `branch` may lead to, if it has a table.
    pub(super) fn table_at(&self, branch: u64) -> Option<&Vec<u64>> {
        self.tables
            .iter()
            .find(|(at, _)| *at == branch)
            .map(|(_, places)| places)
    }
}

pub(super) fn parse_function(
    dec75: &mut Decoder,
    name: &str,
    code: &[u8],
    registers: u32,
    tables: Vec<(u64, Vec<u64>)>,
) -> Result<FuncData, Refused> {
    if !code.len().is_multiple_of(16) {
        return Err(Refused("code that is not a whole number of instructions".into()));
    }
    let words: Vec<u128> = (0..code.len() / 16)
        .map(|i| u128::from_le_bytes(code[i * 16..(i + 1) * 16].try_into().unwrap()))
        .collect();
    let mut src = Vec::with_capacity(words.len());
    for (i, &w) in words.iter().enumerate() {
        match dec75.decode(w) {
            Some(d) => src.push(d),
            None => {
                return Err(Refused(format!(
                    "the instruction {:032x} at 0x{:x} is not one of the sm_75 description",
                    w,
                    16 * i
                )));
            }
        }
    }

    let mut uniform_set: Vec<u32> = Vec::new();
    let mut pairs: Vec<u32> = Vec::new();
    let mut pool_need: u32 = 0;
    for d in &src {
        for (first, count) in crate::decode::uniform_operands(d) {
            for r in first..first + count {
                if r != 63 && !uniform_set.contains(&r) {
                    uniform_set.push(r);
                }
            }
            match count {
                1 => {}
                2 => {
                    if !pairs.contains(&first) {
                        pairs.push(first);
                    }
                }
                _ => return Err(Refused(format!("a uniform operand of {count} registers"))),
            }
        }
        let name = d.name;
        if name.starts_with("imad_hi__") || name.starts_with("imad_hi_x__") || d.mnemonic == "I2IP" {
            pool_need = pool_need.max(2);
        } else if d.mnemonic == "I2I" || name == "ur2up__Imm" {
            pool_need = pool_need.max(1);
        } else if name == "up2ur__Imm" {
            let mask = d.op_or(OP_SB, 0x7f) & 0x7f;
            let guarded = d.op_or(OP_UPG, 7) != 7 || d.op_or(OP_UPG_AT_NOT, 0) != 0;
            let ura = d.op_or(OP_URA, 63);
            if guarded && (mask.count_ones() > 1 || (mask != 0 && ura != 63)) {
                pool_need = pool_need.max(1);
            }
        } else if STRIDED.contains(&name) && d.op_or(OP_STRIDE, 0) != 0 {
            pool_need = pool_need.max(1);
        } else if let Some(&(_, plain)) = UNIFORM_ADDRESS.iter().find(|(prefix, _)| name.starts_with(prefix))
            && d.op_or(OP_RA, 255) != 255
        {
            pool_need = pool_need.max(if SHARED.contains(&plain) { 1 } else { 2 });
        }
    }
    uniform_set.sort_unstable();
    pairs.sort_unstable();

    let mut unif_pred: Vec<u32> = Vec::new();
    for d in &src {
        for &(letter, reg, _) in &d.reads {
            if letter == LETTER_Q && reg != ZERO_Q && !unif_pred.contains(&reg) {
                unif_pred.push(reg);
            }
        }
        for &(letter, reg) in &d.writes {
            if letter == LETTER_Q && reg != ZERO_Q && !unif_pred.contains(&reg) {
                unif_pred.push(reg);
            }
        }
        if matches!(d.name, "up2ur__Imm" | "ur2up__Imm") {
            let mask = d.op_or(OP_SB, 0x7f) & 0x7f;
            for q in 0..7u32 {
                if (mask >> q) & 1 != 0 && !unif_pred.contains(&q) {
                    unif_pred.push(q);
                }
            }
        }
    }
    unif_pred.sort_unstable();

    let highest = src
        .iter()
        .flat_map(|d| {
            d.reads
                .iter()
                .filter(|&&(l, _, _)| l == LETTER_R)
                .map(|&(_, r, _)| r)
                .chain(d.writes.iter().filter(|&&(l, _)| l == LETTER_R).map(|&(_, r)| r))
        })
        .max()
        .unwrap_or(0);

    // Turing's matrix instructions become sequences that go by the lane of the thread, read
    // once when the function is entered, and compute into exact-sized scratch registers.
    // Turing's F2FP converts its high half in a register of its own (the pool's first one when
    // the function has a pool), which is placed with the scratch registers. Turing's MUFU.TANH
    // keeps its intermediate in one too.
    let needs_lane = src.iter().any(|d| is_matrix(d.name));
    let mut scratch_need: u32 = 0;
    for d in &src {
        if matches!(d.name, "ldsm__sImmOffset" | "ldsm__URsIR") {
            scratch_need = scratch_need.max(ldsm_scratch_need(d));
        } else if d.name == "hmma_x8_" {
            scratch_need = scratch_need.max(hmma_scratch_need(d));
        } else if d.name == "movm_" {
            scratch_need = scratch_need.max(movm_scratch_need());
        } else if d.name == "imma_8816_8_8_" {
            scratch_need = scratch_need.max(imma_scratch_need());
        }
    }
    let needs_f2fp_temp = src.iter().any(|d| d.name == "f2fp__RRR" && d.op_or(OP_RA, 255) != 255);
    let needs_tanh_temp = src
        .iter()
        .any(|d| d.name == "mufu__RRR_RR" && d.op_or(OP_MUFUOP, 0) == 9);
    if scratch_need == 0 && (needs_f2fp_temp || needs_tanh_temp) && pool_need == 0 {
        scratch_need = 1;
    }
    let scratch_align = if scratch_need == 1 && !needs_lane { 1 } else { 2 };
    let product_count = src.iter().filter(|d| d.name == "hmma_x8_").count() as u32;

    Ok(FuncData {
        name: name.to_string(),
        registers,
        tables,
        src,
        uniform: uniform_set,
        pairs,
        pool_need,
        uniform_predicates: unif_pred,
        highest,
        scratch_need,
        ampere_scratch_need: 0,
        scratch_align,
        needs_lane,
        product_count,
        entered_inside: false,
        ampere: false,
        ampere_ops: HashMap::new(),
        norm_to_orig: None,
    })
}

/// Where the uniform registers of a function go, or of functions that call one another: ordinary
/// registers from `base` on, the first one that none of them uses. `uniform`: the registers, in
/// order; `pairs`: the lower one of each two that an instruction takes as one value of 64 bits, in
/// order; `pool`: whether two registers are wanted for what the translation computes
/// (`Ctx::pool`); `saves`: how many registers are wanted to save predicates in (`stand_ins`).
///
/// The ordinary register of each, the first of the two registers of the pool, the first of the
/// registers to save predicates in, the register of the lane, the first of the scratch registers
/// and the first register left free. Two registers that are one value stay side by side, the lower
/// one even: all native code of both architectures has them so. The others fill what that leaves:
/// at most one register is lost.
pub(super) type Placement = (
    HashMap<u32, u32>,
    Option<u32>,
    Option<u32>,
    Option<u32>,
    Option<u32>,
    Option<u32>,
    Option<u32>,
    u32,
    HashMap<u32, u32>,          // rows_at
    HashMap<&'static str, u32>, // kept_rows
    HashMap<u32, u32>,          // hold_at
);

pub(super) fn alloc_from_holes(holes: &mut RegSet, limit: u32, width: u32, align: u32) -> Option<u32> {
    if width == 0 {
        return None;
    }
    let limit = limit.min(255);
    let align = align.max(1);
    let mut best: Option<(u32, u32)> = None;
    let mut r = 2u32.next_multiple_of(align);
    while r + width <= limit {
        if (0..width).all(|k| regset_test(holes, r + k)) {
            let mut lo = r;
            while lo > 2 && regset_test(holes, lo - 1) {
                lo -= 1;
            }
            let mut hi = r + width;
            while hi < limit && regset_test(holes, hi) {
                hi += 1;
            }
            let run_len = hi - lo;
            if best.is_none_or(|(best_len, _)| run_len < best_len) {
                best = Some((run_len, r));
                if run_len == width {
                    break;
                }
            }
        }
        r += align;
    }
    if let Some((_, chosen)) = best {
        for k in 0..width {
            let reg = chosen + k;
            holes[(reg / 64) as usize] &= !(1u64 << (reg % 64));
        }
        Some(chosen)
    } else {
        None
    }
}

fn alloc_block(holes: &mut RegSet, free: &mut u32, width: u32, align: u32) -> u32 {
    if let Some(r) = alloc_from_holes(holes, *free, width, align) {
        return r;
    }
    let align = align.max(1);
    let aligned = free.next_multiple_of(align);
    for pad in *free..aligned {
        if (2..255).contains(&pad) {
            regset_set(holes, pad);
        }
    }
    *free = aligned + width;
    aligned
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(super) fn placement(
    base: u32,
    uniform: &[u32],
    pairs: &[u32],
    pool: bool,
    saves: u32,
    lane: bool,
    scratch: u32,
    product: bool,
    rows: Option<&std::collections::BTreeMap<u32, u32>>,
    row_kept: &[&'static str],
    held: &[u32],
) -> Result<Placement, Refused> {
    let mut holes = super::regset_empty();
    placement_with_holes(
        base,
        &mut holes,
        uniform,
        pairs,
        if pool { 2 } else { 0 },
        saves,
        lane,
        scratch,
        2,
        product,
        rows,
        row_kept,
        held,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn placement_with_holes(
    base: u32,
    holes: &mut RegSet,
    uniform: &[u32],
    pairs: &[u32],
    pool_need: u32,
    saves: u32,
    lane: bool,
    scratch: u32,
    scratch_align: u32,
    product: bool,
    rows: Option<&std::collections::BTreeMap<u32, u32>>,
    row_kept: &[&'static str],
    held: &[u32],
) -> Result<Placement, Refused> {
    if pairs.iter().any(|u| pairs.contains(&(u + 1))) {
        return Err(Refused("uniform registers in pairs that overlap".into()));
    }
    let singles: Vec<u32> = uniform
        .iter()
        .copied()
        .filter(|&u| !pairs.contains(&u) && !(u > 0 && pairs.contains(&(u - 1))))
        .collect();
    let mut place = HashMap::new();
    let mut free = base;

    // Allocate strictest alignment & largest blocks first, turning any alignment padding into
    // holes that smaller allocations (pairs, pool(1), singles, lane, kept_rows) backfill.
    let mut rows_at = HashMap::new();
    let mut small_rows: Vec<(u32, u32)> = Vec::new();
    if let Some(rows) = rows {
        for (&rd, &count) in rows {
            if count >= 4 {
                let r = alloc_block(holes, &mut free, count, 4);
                rows_at.insert(rd, r);
            } else {
                small_rows.push((rd, count));
            }
        }
    }

    let scratch_is_4 = scratch > 0 && scratch_align >= 4;
    let scratch_is_even = scratch > 0 && !scratch_is_4 && scratch.is_multiple_of(2);
    let scratch_is_odd = scratch > 0 && !scratch_is_4 && !scratch_is_even;

    let mut scratch_at = if scratch_is_4 {
        Some(alloc_block(holes, &mut free, scratch, scratch_align))
    } else if scratch_is_even {
        Some(alloc_block(holes, &mut free, scratch, scratch_align.max(2)))
    } else {
        None
    };

    let gathered_at = if product {
        Some(alloc_block(holes, &mut free, GATHERED, 2))
    } else {
        None
    };

    for (rd, count) in small_rows {
        let r = alloc_block(holes, &mut free, count, 2);
        rows_at.insert(rd, r);
    }

    for &u in pairs {
        let r = alloc_block(holes, &mut free, 2, 2);
        place.insert(u, r);
        place.insert(u + 1, r + 1);
    }

    let mut pool_at = if pool_need >= 2 {
        Some(alloc_block(holes, &mut free, 2, 2))
    } else {
        None
    };

    if scratch_is_odd {
        scratch_at = Some(alloc_block(holes, &mut free, scratch, 1));
    }

    let kept_at = if product {
        Some(alloc_block(holes, &mut free, KEPT, 1))
    } else {
        None
    };

    let save_at = if saves > 0 {
        Some(alloc_block(holes, &mut free, saves, 1))
    } else {
        None
    };

    // Single-register allocations backfill all holes (< base and any alignment padding).
    if pool_need == 1 {
        pool_at = Some(alloc_block(holes, &mut free, 1, 1));
    }

    for u in singles {
        let r = alloc_block(holes, &mut free, 1, 1);
        place.insert(u, r);
    }

    let mut hold_at = HashMap::new();
    for &q in held {
        let r = alloc_block(holes, &mut free, 1, 1);
        hold_at.insert(q, r);
    }

    let lane_at = if lane {
        Some(alloc_block(holes, &mut free, 1, 1))
    } else {
        None
    };

    let mut kept_rows = HashMap::new();
    for &name in row_kept {
        let r = alloc_block(holes, &mut free, 1, 1);
        kept_rows.insert(name, r);
    }

    if free > 253 {
        // The register count is two more than the registers used, and has eight bits.
        return Err(Refused("more registers than there are".into()));
    }
    Ok((
        place,
        pool_at,
        save_at,
        lane_at,
        kept_at,
        gathered_at,
        scratch_at,
        free,
        rows_at,
        kept_rows,
        hold_at,
    ))
}
