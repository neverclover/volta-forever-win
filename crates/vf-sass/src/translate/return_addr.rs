//! Return addresses: find the MOV instructions in the translated code that hold return
//! addresses or jump-table entries, and rewrite them once the new offsets are known.

use std::collections::{HashMap, HashSet};

use crate::decode::{Kind, LETTER_R};
use crate::generated::fields::*;

use super::parse::FuncData;
use super::{Item, Refused, hex};

// ---- Return addresses ----

/// Also finds the jump tables to move with the code: (where in the constants of the function, the
/// places as they are), and any adjacent `(LEPC, CALL.REL)` return-address pairs.
type ReturnAddresses = (Vec<(u32, Vec<u64>)>, Vec<(u64, u64)>);

pub(super) fn return_addresses(
    items: &mut [Item],
    targets: &[u64],
    fd: &FuncData,
    reloc_origins: &HashSet<usize>,
) -> Result<ReturnAddresses, Refused> {
    let src = &fd.src;
    let mut relocate: Vec<(u32, Vec<u64>)> = Vec::new();
    let mut lepc_pairs: Vec<(u64, u64)> = Vec::new();
    // Build MOV immediate index: immediate value -> list of item indices
    let mut movs: HashMap<u32, Vec<usize>> = HashMap::new();
    for (k, item) in items.iter().enumerate() {
        if let Some(v) = immediate_of(item) {
            movs.entry(v).or_default().push(k);
        }
    }

    // A LEPC immediately before a direct call is that call's return address: both instructions
    // move with the code, so the address the LEPC reads stays the instruction after the call.
    let mut link_lepc: HashSet<usize> = HashSet::new();
    for k in 1..items.len() {
        let d = items[k].d.as_ref().unwrap();
        if !d.name.starts_with("call_rel") || targets.contains(&(16 * items[k].origin as u64)) {
            continue;
        }
        let p = items[k - 1].d.as_ref().unwrap();
        if p.mnemonic == "LEPC" {
            link_lepc.insert(k - 1);
        }
    }

    // The callee of a direct call is the judge of whether an adjacent LEPC is its return
    // address: the ways of the source say what it returns through. The flow is built only when
    // there is such a pair to judge.
    let flow = if link_lepc.is_empty() {
        None
    } else {
        Some(crate::pairing::Flow::new(src, &fd.tables, &super::context::entries(fd)))
    };
    let mut accepted_lepc: HashSet<usize> = HashSet::new();
    let mut accepted_call: HashSet<usize> = HashSet::new();
    if let Some(flow) = &flow {
        for k in 1..items.len() {
            if !link_lepc.contains(&(k - 1)) {
                continue;
            }
            let d = items[k].d.as_ref().unwrap();
            if !d.name.starts_with("call_rel") {
                continue;
            }
            let lepc = items[k - 1].d.as_ref().unwrap();
            let pair = flow.known
                && lepc_premise(lepc, d)
                && items[k].target.is_some_and(|target| {
                    callee_returns_through_lepc(src, flow, (target / 16) as usize, lepc.op_or(OP_RD, 255))
                });
            if pair {
                accepted_lepc.insert(k - 1);
                accepted_call.insert(k);
            }
        }
    }

    // First pass: collect fixups
    let mut fixups: Vec<(usize, u64)> = Vec::new(); // (item_index, old_offset_it_stands_for)

    for k in 0..items.len() {
        let d_name = items[k].d.as_ref().unwrap().name;
        let d_mnemonic = items[k].d.as_ref().unwrap().mnemonic;
        let origin = items[k].origin;

        if d_name == "brx_"
            && let Some(places) = fd.table_at(16 * origin as u64)
        {
            // Its table is constants of the function (bank 2), read into the register by an LDC
            // before it: first try a straight-line backward scan, then fall back to exact
            // forward reaching-definitions dataflow across intervening control-flow diamonds.
            let register = items[k].d.as_ref().unwrap().op_or(OP_RA, 255);
            let define = (0..k).rev().find(|&j| {
                let writes = &items[j].d.as_ref().unwrap().writes;
                writes.iter().any(|&(l, r)| l == LETTER_R && r == register)
            });
            let load = define.map(|j| items[j].d.as_ref().unwrap()).filter(|load| {
                load.name.starts_with("ldc__") && load.op(OP_SA_BANK) == Some(2) && load.op(OP_SZ) == Some(4)
            });
            let straight = define.is_some_and(|define| {
                !(define + 1..k).any(|j| {
                    let between = items[j].d.as_ref().unwrap();
                    (items[j].first && targets.contains(&(16 * items[j].origin as u64)))
                        || (between.kind == Kind::BRU && !matches!(between.mnemonic, "BSSY" | "BMOV"))
                })
            });
            let base = if let Some(load) = load.filter(|_| straight) {
                Some(load.op_or(OP_RA_OFFSET, 0))
            } else {
                prove_brx_table_offset(items, fd, k, register)
            };
            let Some(base) = base else {
                return Err(Refused(format!(
                    "BRX at 0x{:x}: its table is not read by an LDC before it",
                    16 * origin
                )));
            };
            relocate.push((base, places.clone()));
        } else if d_name.starts_with("call_rel")
            || d_name.starts_with("jmp")
            || matches!(d_mnemonic, "BRX" | "JMX" | "JMP")
        {
            if !d_name.starts_with("call_rel") {
                return Err(Refused(format!(
                    "{} at 0x{:x}: a jump that is not understood",
                    d_mnemonic,
                    16 * origin
                )));
            }
            let back = (16 * origin + 16) as u32;
            // The callee decides: when every one of its RETs returns with RET.ABS on the
            // register of the LEPC immediately before the call, and nothing of it writes that
            // register, the pair is this call's return address and no MOV of the same number is
            // one (it may be data). Otherwise the call is an ordinary one: exactly one MOV of
            // the return address before it, reaching it in a straight line, is fixed up, as
            // without a LEPC; none or several are refused.
            if accepted_call.contains(&k) {
                lepc_pairs.push((16 * items[k - 1].origin as u64, 16 * origin as u64));
            } else {
                let found: Vec<usize> = movs.get(&back).cloned().unwrap_or_default();
                if found.is_empty() {
                    return Err(Refused(format!(
                        "the return address of the call at 0x{:x} is not given by exactly one MOV",
                        16 * origin
                    )));
                }
                let straight_to_k = |j: usize| -> bool {
                    if j >= k {
                        return false;
                    }
                    let register = items[j].d.as_ref().unwrap().op_or(OP_RD, 255);
                    !items[j + 1..k].iter().any(|between| {
                        let bd = between.d.as_ref().unwrap();
                        bd.writes.iter().any(|&(l, r)| l == LETTER_R && r == register)
                            || (between.first && targets.contains(&(16 * between.origin as u64)))
                            || bd.kind == Kind::BRU
                    })
                };
                let chosen = if found.len() == 1 {
                    let j = found[0];
                    if j > k {
                        return Err(Refused(format!(
                            "the return address of the call at 0x{:x} is not given by exactly one MOV",
                            16 * origin
                        )));
                    }
                    if !straight_to_k(j) {
                        return Err(Refused(format!(
                            "the return address of the call at 0x{:x} does not reach it in a straight line",
                            16 * origin
                        )));
                    }
                    j
                } else {
                    // Another instruction elsewhere in the function happens to load the same numeric
                    // constant (e.g., 0x7fc0 = BF16 quiet NaN). Disambiguate using straight-line
                    // reachability to this call and, if needed, the callee's RET.REL register.
                    let mut candidates: Vec<usize> = found.into_iter().filter(|&j| straight_to_k(j)).collect();
                    if candidates.len() > 1
                        && let Some(ret_reg) = callee_return_register(items, items[k].target)
                    {
                        candidates.retain(|&j| items[j].d.as_ref().unwrap().op_or(OP_RD, 255) == ret_reg);
                    }
                    if candidates.len() != 1 {
                        return Err(Refused(format!(
                            "the return address of the call at 0x{:x} is not given by exactly one MOV",
                            16 * origin
                        )));
                    }
                    candidates[0]
                };
                fixups.push((chosen, (16 * origin + 16) as u64));
            }
        } else if d_name.starts_with("call_abs") {
            if reloc_origins.contains(&origin) {
                // Direct `CALL.ABS` with ELF `R_CUDA_ABS47_34` entry relocation; its return PC
                // is carried by paired `SHT_RELA` `R_CUDA_ABS32_LO/HI_32` relocations remapped
                // via `tr.new_of` rather than an inline `LEPC + IADD3` sequence.
                continue;
            }
            // Through a register: LEPC + IADD3 + two MOVs
            let lepc = (k.saturating_sub(15)..k)
                .rev()
                .find(|&j| items[j].d.as_ref().unwrap().mnemonic == "LEPC");
            let lepc = match lepc {
                Some(j) => j,
                None => {
                    return Err(Refused(format!(
                        "a call through a register at 0x{:x} without LEPC before it",
                        16 * origin
                    )));
                }
            };
            let pc_reg = items[lepc].d.as_ref().unwrap().op_or(OP_RD, 255);
            let add = (lepc + 1..k).find(|&j| {
                let d = items[j].d.as_ref().unwrap();
                d.name == "iadd3_noimm__RRR_RRR" && d.reads.iter().any(|&(l, r, _)| l == LETTER_R && r == pc_reg)
            });
            let add = match add {
                Some(j) => j,
                None => {
                    return Err(Refused(format!(
                        "the call at 0x{:x}: no addition on the program counter",
                        16 * origin
                    )));
                }
            };
            let add_d = items[add].d.as_ref().unwrap();
            let ra = add_d.op_or(OP_RA, 255);
            let rb = add_d.op_or(OP_RB, 255);
            let rc = add_d.op_or(OP_RC, 255);
            let ra_neg = add_d.op_or(OP_RA_AT_NEGATE, 0);
            let rb_neg = add_d.op_or(OP_RB_AT_NEGATE, 0);
            let rc_neg = add_d.op_or(OP_RC_AT_NEGATE, 0);
            let terms: Vec<(u32, u32)> = [(ra, ra_neg), (rb, rb_neg), (rc, rc_neg)]
                .iter()
                .filter(|&&(r, _)| r != pc_reg)
                .cloned()
                .collect();
            if terms.len() != 2 || {
                let mut negs: Vec<u32> = terms.iter().map(|&(_, n)| n).collect();
                negs.sort();
                negs != vec![0, 1]
            } {
                return Err(Refused(format!(
                    "the call at 0x{:x}: the addition on the program counter has another shape",
                    16 * origin
                )));
            }
            let mut values: HashMap<u32, usize> = HashMap::new(); // negated -> define index
            for &(register, negated) in &terms {
                let define = (0..add).rev().find(|&j| {
                    items[j]
                        .d
                        .as_ref()
                        .unwrap()
                        .writes
                        .iter()
                        .any(|&(l, r)| l == LETTER_R && r == register)
                });
                let define = match define {
                    Some(j) if immediate_of(&items[j]).is_some() => j,
                    _ => {
                        return Err(Refused(format!(
                            "the call at 0x{:x}: a term of its return address is not a MOV before it",
                            16 * origin
                        )));
                    }
                };
                // Check no branch target between define and call
                if (define + 1..=k).any(|j| items[j].first && targets.contains(&(16 * items[j].origin as u64))) {
                    return Err(Refused(format!(
                        "the call at 0x{:x}: a term of its return address is not a MOV before it",
                        16 * origin
                    )));
                }
                values.insert(negated, define);
            }
            if (lepc + 1..=k).any(|j| items[j].first && targets.contains(&(16 * items[j].origin as u64))) {
                return Err(Refused(format!(
                    "the call at 0x{:x}: a branch arrives between LEPC and the call",
                    16 * origin
                )));
            }
            let pos_val = immediate_of(&items[values[&0]]).unwrap_or(0) as i64;
            let neg_val = immediate_of(&items[values[&1]]).unwrap_or(0) as i64;
            let lepc_origin = items[lepc].origin;
            let back = 16 * lepc_origin as i64 + pos_val - neg_val;
            if back % 16 != 0 || back < 0 || back >= 16 * src.len() as i64 {
                return Err(Refused(format!(
                    "the call at 0x{:x}: its return address {} is not an instruction",
                    16 * origin,
                    hex(back)
                )));
            }
            fixups.push((values[&0], back as u64));
            fixups.push((values[&1], 16 * lepc_origin as u64));
        } else if d_mnemonic == "LEPC" {
            let has_call = (k + 1..std::cmp::min(items.len(), k + 16))
                .any(|j| items[j].d.as_ref().unwrap().name.starts_with("call_abs"))
                || accepted_lepc.contains(&k);
            if !has_call {
                return Err(Refused(format!("LEPC at 0x{:x} without a call after it", 16 * origin)));
            }
        }
    }

    // Apply fixups
    for (idx, old_offset) in fixups {
        items[idx].fix = Some(old_offset);
    }

    Ok((relocate, lepc_pairs))
}

/// What a LEPC and the direct call after it must be for the callee to be asked whether the
/// LEPC is the call's return address: both under no predicate. A guarded LEPC leaves its
/// register as it was in the lanes it skips, which then call with something else there; a call
/// under a guard or under its second predicate is not made in some lanes, which go on past it.
/// And the LEPC's register is the first of a pair of general registers, `Rd:Rd+1`, which is
/// what `LEPC Rd` writes and `RET.ABS Ra` reads: an even one below R254. RZ holds no address,
/// and an odd register or R254 is no such pair (the descriptions make them illegal; the
/// decoders do not enforce that).
fn lepc_premise(lepc: &crate::decode::Decoded, call: &crate::decode::Decoded) -> bool {
    let register = lepc.op_or(OP_RD, 255);
    crate::pairing::unconditional(lepc)
        && crate::pairing::unconditional(call)
        && register.is_multiple_of(2)
        && register < 254
}

/// The whole value of the operand `name_id` of the sm_75 instruction `d`, scaled as the decoder
/// scales it. The decoder keeps 32 bits of each operand, and the number that `RET.ABS` adds
/// (`Ra_offset`) has 48 bits, times 4: `RET.ABS.NODEC R6 0x800000020` read as adding 0x20.
fn whole_operand(d: &crate::decode::Decoded, name_id: u16) -> Option<u64> {
    let class = &crate::generated::classes::SM75_CLASSES[d.class_id as usize];
    let operands = &crate::generated::classes::SM75_OPERANDS[class.10 as usize..(class.10 + class.11) as usize];
    operands
        .iter()
        .find(|&&(nid, _, _, _)| nid == name_id)
        .map(|&(_, fid, scale, kind)| {
            let raw = crate::field::get(fid, d.word);
            if kind == 2 && scale > 0 {
                raw * u64::from(scale)
            } else {
                raw
            }
        })
}

/// Whether every RET the callee can reach is `RET.ABS` on `register`, adding 0x20 (the call is
/// two instructions after the LEPC), and nothing of the callee writes `register`. A callee that
/// calls others, exits, or has an unreachable RET is not shown to return through it.
fn callee_returns_through_lepc(
    src: &[crate::decode::Decoded],
    flow: &crate::pairing::Flow,
    target: usize,
    register: u32,
) -> bool {
    if target >= src.len() {
        return false;
    }
    let mut seen = HashSet::new();
    let mut work = vec![target];
    let mut rets = 0;
    while let Some(i) = work.pop() {
        if !seen.insert(i) {
            continue;
        }
        let d = &src[i];
        if d.name.starts_with("call") || d.name == "exit_" {
            return false;
        }
        if d.mnemonic == "RET" {
            if !matches!(d.name, "ret__ABS" | "ret__ABS_UR")
                || d.op_or(OP_RA, 255) != register
                || whole_operand(d, OP_RA_OFFSET) != Some(0x20)
            {
                return false;
            }
            rets += 1;
            if crate::pairing::unconditional(d) {
                continue;
            }
            // A guarded return is one way out; the other falls through, and must be a way
            // back through the pair too. So is a return under its second predicate.
        }
        // LEPC Rd writes the pair Rd:Rd+1, and RET.ABS Ra reads the pair: a write of either
        // half between them makes the return address wrong.
        let upper = (register != 255).then(|| register + 1);
        if d.writes
            .iter()
            .any(|&(l, r)| l == LETTER_R && r != 255 && (r == register || Some(r) == upper))
        {
            return false;
        }
        for &t in &flow.succ[i] {
            if t < src.len() {
                work.push(t);
            }
        }
    }
    rets > 0
}

/// The scheduling may put fillers between items: the LEPC and the call it gives the return
/// address of must still be next to each other, or the callee returns into the filler.
pub(super) fn lepc_pairs_adjacent(items: &[Item], pairs: &[(u64, u64)]) -> Result<(), Refused> {
    for &(lepc_old, call_old) in pairs {
        let lepc = items.iter().position(|item| {
            16 * item.origin as u64 == lepc_old && item.d.as_ref().is_some_and(|d| d.mnemonic == "LEPC")
        });
        let call = items.iter().position(|item| {
            16 * item.origin as u64 == call_old && item.d.as_ref().is_some_and(|d| d.name.starts_with("call_rel"))
        });
        match (lepc, call) {
            (Some(l), Some(c)) if c == l + 1 => {}
            _ => {
                return Err(Refused(format!(
                    "the LEPC at 0x{:x} and the call it gives the return address of are not adjacent after scheduling",
                    lepc_old
                )));
            }
        }
    }
    Ok(())
}

fn immediate_of(item: &Item) -> Option<u32> {
    let d = item.d.as_ref()?;
    if d.name == "mov__RuIR_RI" || (d.mnemonic == "MOV" && d.has_op(OP_SB) && !d.has_op(OP_RB) && !d.has_op(OP_SB_BANK))
    {
        return d.op(OP_SB);
    }
    None
}

/// Forward reaching-definitions proof that `register` at `brx_idx` ALWAYS holds a 32-bit value
/// loaded from constant bank 2 at a single fixed offset `base` (`LDC R, c[0x2][...+base]`),
/// even across intervening guarded branches / `BSYNC` diamonds that do not overwrite `register`.
fn prove_brx_table_offset(items: &[Item], fd: &FuncData, brx_idx: usize, register: u32) -> Option<u32> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Def {
        Uninit,
        Ldc(u32),
        Top,
    }
    fn join(a: Def, b: Def) -> Def {
        match (a, b) {
            (Def::Uninit, x) | (x, Def::Uninit) => x,
            (Def::Ldc(x), Def::Ldc(y)) if x == y => Def::Ldc(x),
            _ => Def::Top,
        }
    }

    let n = items.len();
    let mut first_by_origin: HashMap<u64, usize> = HashMap::new();
    for (j, item) in items.iter().enumerate() {
        if item.first {
            first_by_origin.insert(16 * item.origin as u64, j);
        }
    }
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (j, item) in items.iter().enumerate() {
        let d = item.d.as_ref()?;
        let unguarded = d.op_or(OP_PG, 7) == 7 && d.op_or(OP_PG_AT_NOT, 0) == 0;
        let next = (j + 1 < n).then_some(j + 1);
        match d.mnemonic {
            "EXIT" => {
                if !unguarded && let Some(nx) = next {
                    succs[j].push(nx);
                }
            }
            "BRA" => {
                if let Some(t) = item.target
                    && let Some(&ti) = first_by_origin.get(&t)
                {
                    succs[j].push(ti);
                }
                let always = unguarded
                    && d.op_or(OP_PP, 7) == 7
                    && d.op_or(OP_PP_AT_NOT, 0) == 0
                    && matches!(d.op_or(OP_COND, 0), 0 | 1);
                if !always && let Some(nx) = next {
                    succs[j].push(nx);
                }
            }
            "BSSY" | "SSY" | "PBK" | "PCNT" => {
                // BSSY/SSY/PBK/PCNT only push/set a convergence target and fall straight through;
                // control only transfers to their target on a matching BREAK (tracked below).
                if let Some(nx) = next {
                    succs[j].push(nx);
                }
            }
            "BREAK" => {
                // Handled dynamically in the forward worklist using reaching BSSY targets per barrier.
                if !unguarded && let Some(nx) = next {
                    succs[j].push(nx);
                }
            }
            "BRX" => {
                if let Some(places) = fd.table_at(16 * item.origin as u64) {
                    for &p in places {
                        if let Some(&ti) = first_by_origin.get(&p) {
                            succs[j].push(ti);
                        }
                    }
                }
                if !unguarded && let Some(nx) = next {
                    succs[j].push(nx);
                }
            }
            "RET" => {
                if !unguarded && let Some(nx) = next {
                    succs[j].push(nx);
                }
            }
            _ => {
                if let Some(nx) = next {
                    succs[j].push(nx);
                }
            }
        }
    }

    // Collect all BSSY/SSY/PBK/PCNT targets per barrier id (0..16) so BREAK can accurately
    // propagate state only to the reaching convergence target of its barrier.
    let mut all_bssy_targets: [Vec<usize>; 16] = std::array::from_fn(|_| Vec::new());
    let mut has_break = false;
    for item in items.iter() {
        let d = item.d.as_ref()?;
        if matches!(d.mnemonic, "BSSY" | "SSY" | "PBK" | "PCNT")
            && let Some(t) = item.target
            && let Some(&ti) = first_by_origin.get(&t)
        {
            let bid = d.op_or_name("Bd", d.op_or_name("Ba", 0)) as usize;
            if bid < 16 && !all_bssy_targets[bid].contains(&ti) {
                all_bssy_targets[bid].push(ti);
            }
        } else if d.mnemonic == "BREAK" {
            has_break = true;
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum BssyTarget {
        Uninit,
        One(usize),
        Many,
    }
    fn join_bssy(a: BssyTarget, b: BssyTarget) -> BssyTarget {
        match (a, b) {
            (BssyTarget::Uninit, x) | (x, BssyTarget::Uninit) => x,
            (BssyTarget::One(x), BssyTarget::One(y)) if x == y => BssyTarget::One(x),
            _ => BssyTarget::Many,
        }
    }

    let mut in_state = vec![Def::Uninit; n];
    let mut in_bssy = if has_break {
        vec![[BssyTarget::Uninit; 16]; n]
    } else {
        Vec::new()
    };
    in_state[0] = Def::Top;
    let mut work = vec![0usize];
    while let Some(j) = work.pop() {
        let d = items[j].d.as_ref()?;
        let unguarded = d.op_or(OP_PG, 7) == 7 && d.op_or(OP_PG_AT_NOT, 0) == 0;
        let out = if d.mnemonic == "CALL" {
            Def::Top
        } else if d.writes.iter().any(|&(l, r)| l == LETTER_R && r == register) {
            if unguarded
                && d.name.starts_with("ldc__")
                && d.op(OP_SA_BANK) == Some(2)
                && d.op(OP_SZ) == Some(4)
            {
                Def::Ldc(d.op_or(OP_RA_OFFSET, 0))
            } else {
                Def::Top
            }
        } else {
            in_state[j]
        };

        let mut out_bssy = if has_break {
            in_bssy[j]
        } else {
            [BssyTarget::Uninit; 16]
        };
        if has_break
            && matches!(d.mnemonic, "BSSY" | "SSY" | "PBK" | "PCNT")
            && let Some(t) = items[j].target
            && let Some(&ti) = first_by_origin.get(&t)
        {
            let bid = d.op_or_name("Bd", d.op_or_name("Ba", 0)) as usize;
            if bid < 16 {
                out_bssy[bid] = if unguarded {
                    BssyTarget::One(ti)
                } else {
                    join_bssy(out_bssy[bid], BssyTarget::One(ti))
                };
            }
        }

        let mut extra_succs: Vec<usize> = Vec::new();
        if has_break && d.mnemonic == "BREAK" {
            let bid = d.op_or_name("Ba", d.op_or_name("Bd", 0)) as usize;
            if bid < 16 {
                match out_bssy[bid] {
                    BssyTarget::One(ti) => extra_succs.push(ti),
                    BssyTarget::Many => extra_succs.extend_from_slice(&all_bssy_targets[bid]),
                    BssyTarget::Uninit => {}
                }
            }
        }

        for &s in succs[j].iter().chain(extra_succs.iter()) {
            let mut changed = false;
            let joined = join(in_state[s], out);
            if joined != in_state[s] {
                in_state[s] = joined;
                changed = true;
            }
            if has_break {
                for b in 0..16 {
                    let jb = join_bssy(in_bssy[s][b], out_bssy[b]);
                    if jb != in_bssy[s][b] {
                        in_bssy[s][b] = jb;
                        changed = true;
                    }
                }
            }
            if changed {
                work.push(s);
            }
        }
    }
    match in_state[brx_idx] {
        Def::Ldc(base) => Some(base),
        _ => None,
    }
}

/// If a relative callee's reachable `RET.REL` instructions all return through the same
/// register `Ra`, return that register to disambiguate colliding return-address constants.
fn callee_return_register(items: &[Item], target: Option<u64>) -> Option<u32> {
    let target = target?;
    let mut first_by_origin: HashMap<u64, usize> = HashMap::new();
    for (j, item) in items.iter().enumerate() {
        if item.first {
            first_by_origin.insert(16 * item.origin as u64, j);
        }
    }
    let start = *first_by_origin.get(&target)?;
    let n = items.len();
    let mut seen = vec![false; n];
    let mut work = vec![start];
    let mut ret_reg: Option<u32> = None;
    while let Some(j) = work.pop() {
        if seen[j] {
            continue;
        }
        seen[j] = true;
        let d = items[j].d.as_ref()?;
        if d.name == "ret__REL" {
            let r = d.op(OP_RA)?;
            match ret_reg {
                None => ret_reg = Some(r),
                Some(prev) if prev != r => return None,
                _ => {}
            }
            continue;
        }
        if matches!(d.mnemonic, "EXIT" | "RET" | "BRX" | "JMX" | "JMP") {
            continue;
        }
        if let Some(t) = item_target(items, j)
            && let Some(&ti) = first_by_origin.get(&t)
            && d.mnemonic != "CALL"
        {
            work.push(ti);
        }
        let unguarded = d.op_or(OP_PG, 7) == 7 && d.op_or(OP_PG_AT_NOT, 0) == 0;
        let always_bra = d.mnemonic == "BRA"
            && unguarded
            && d.op_or(OP_PP, 7) == 7
            && d.op_or(OP_PP_AT_NOT, 0) == 0
            && matches!(d.op_or(OP_COND, 0), 0 | 1);
        if !always_bra && j + 1 < n {
            work.push(j + 1);
        }
    }
    ret_reg
}

fn item_target(items: &[Item], j: usize) -> Option<u64> {
    items[j].target
}
