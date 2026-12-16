//! Scheduling: set the stall of each item so that every instruction waits long enough
//! for the registers it reads and the scoreboards it depends on. The schedule handles
//! what the translation added (saves, restores, waits for borrowed registers) in the
//! same pass as the program's own instructions.

use std::collections::{HashMap, HashSet};

use crate::decode::{Decoded, Kind, LETTER_P, LETTER_R};
use crate::generated::fields::*;
use crate::generated::special::*;

use super::{
    Item, Refused, RegSet, drains, marked, regset_andnot, regset_or, regset_set, regset_test, stall_of, with_stall,
};

// ---- Block-exit liveness for tail stalls ----

#[derive(Clone, Copy, PartialEq, Eq)]
struct LiveSet {
    regs: RegSet,
    preds: u8,
}

impl LiveSet {
    const fn empty() -> Self {
        Self {
            regs: [0u64; 4],
            preds: 0,
        }
    }

    const fn all() -> Self {
        Self {
            regs: [u64::MAX; 4],
            preds: 0x7f,
        }
    }

    fn set(&mut self, letter: u8, reg: u32) {
        match letter {
            LETTER_R if reg < 255 => regset_set(&mut self.regs, reg),
            LETTER_P if reg < 7 => self.preds |= 1u8 << reg,
            _ => {}
        }
    }

    fn contains(&self, letter: u8, reg: u32) -> bool {
        match letter {
            LETTER_R => reg < 255 && regset_test(&self.regs, reg),
            LETTER_P => reg < 7 && (self.preds >> reg) & 1 != 0,
            _ => true,
        }
    }

    fn or(&self, other: &Self) -> Self {
        Self {
            regs: regset_or(&self.regs, &other.regs),
            preds: self.preds | other.preds,
        }
    }

    fn andnot(&self, kill: &Self) -> Self {
        Self {
            regs: regset_andnot(&self.regs, &kill.regs),
            preds: self.preds & !kill.preds,
        }
    }
}

fn is_unguarded_item(d: &Decoded) -> bool {
    d.op_or(OP_PG, 7) == 7 && d.op_or(OP_PG_AT_NOT, 0) == 0
}

fn is_unconditional_bra(d: &Decoded) -> bool {
    is_unguarded_item(d)
        && d.op_or(OP_PP, 7) == 7
        && d.op_or(OP_PP_AT_NOT, 0) == 0
        && matches!(d.op_or(OP_COND, 0), 0 | 1)
}

/// Compute per-block `live_out` sets and whether each block terminates unconditionally
/// (unguarded `EXIT`) directly on the translated `items` CFG. Unknown control-flow edges
/// (indirect jumps, calls, returns, or falling off the end of a snippet) are conservatively
/// marked `LiveSet::all()`.
fn compute_block_liveness(
    items: &[Item],
    blocks: &[(usize, usize)],
    tables: &[(u64, Vec<u64>)],
) -> (Vec<LiveSet>, Vec<bool>) {
    let nb = blocks.len();
    let mut block_by_origin: HashMap<u64, usize> = HashMap::new();
    for (bi, &(a, _)) in blocks.iter().enumerate() {
        if items[a].first {
            block_by_origin.insert(16 * items[a].origin as u64, bi);
        }
    }

    // Collect convergence points (targets of BSSY / SSY / PBK / PCNT) for BSYNC/SYNC edges.
    let mut meets: Vec<usize> = Vec::new();
    for item in items {
        let d = item.d.as_ref().unwrap();
        if matches!(d.mnemonic, "BSSY" | "SSY" | "PBK" | "PCNT")
            && let Some(t) = item.target
            && let Some(&tb) = block_by_origin.get(&t)
            && !meets.contains(&tb)
        {
            meets.push(tb);
        }
    }

    let mut use_b = vec![LiveSet::empty(); nb];
    let mut kill_b = vec![LiveSet::empty(); nb];
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); nb];
    let mut ends = vec![LiveSet::empty(); nb];
    let mut exits_only = vec![false; nb];

    for (bi, &(a, b)) in blocks.iter().enumerate() {
        for item in &items[a..b] {
            let d = item.d.as_ref().unwrap();
            let reads: Vec<(u8, u32, u8)> = d.reads.iter().chain(&item.more_reads).copied().collect();
            let through = all_predicates(d, &reads);
            for &(letter, reg, _) in reads.iter().chain(&through) {
                if !kill_b[bi].contains(letter, reg) {
                    use_b[bi].set(letter, reg);
                }
            }
            if is_unguarded_item(d) && !matches!(d.mnemonic, "R2P" | "CALL") {
                for &(letter, reg) in d.writes.iter().chain(&item.more_writes) {
                    kill_b[bi].set(letter, reg);
                }
            }
        }

        let last_item = &items[b - 1];
        let d = last_item.d.as_ref().unwrap();
        let next = (bi + 1 < nb).then_some(bi + 1);
        let add_fall = |succs: &mut Vec<usize>, ends: &mut LiveSet| {
            if let Some(nxt) = next {
                succs.push(nxt);
            } else {
                *ends = LiveSet::all();
            }
        };

        if d.kind != Kind::BRU {
            add_fall(&mut succs[bi], &mut ends[bi]);
        } else {
            match d.mnemonic {
                "EXIT" => {
                    if is_unguarded_item(d) {
                        exits_only[bi] = true;
                    } else {
                        add_fall(&mut succs[bi], &mut ends[bi]);
                    }
                }
                "BRA" => {
                    if let Some(t) = last_item.target {
                        if let Some(&tb) = block_by_origin.get(&t) {
                            succs[bi].push(tb);
                        } else {
                            ends[bi] = LiveSet::all();
                        }
                    } else {
                        ends[bi] = LiveSet::all();
                    }
                    if !is_unconditional_bra(d) {
                        add_fall(&mut succs[bi], &mut ends[bi]);
                    }
                }
                "BSSY" | "SSY" | "PBK" | "PCNT" | "BMOV" => {
                    add_fall(&mut succs[bi], &mut ends[bi]);
                    if let Some(t) = last_item.target {
                        if let Some(&tb) = block_by_origin.get(&t) {
                            succs[bi].push(tb);
                        } else {
                            ends[bi] = LiveSet::all();
                        }
                    }
                }
                "BSYNC" | "SYNC" => {
                    add_fall(&mut succs[bi], &mut ends[bi]);
                    succs[bi].extend_from_slice(&meets);
                }
                "BRX" => {
                    let orig = 16 * last_item.origin as u64;
                    if let Some((_, places)) = tables.iter().find(|(at, _)| *at == orig) {
                        for &t in places {
                            if let Some(&tb) = block_by_origin.get(&t) {
                                succs[bi].push(tb);
                            } else {
                                ends[bi] = LiveSet::all();
                            }
                        }
                    } else {
                        ends[bi] = LiveSet::all();
                    }
                    if !is_unguarded_item(d) {
                        add_fall(&mut succs[bi], &mut ends[bi]);
                    }
                }
                _ => {
                    // CALL, RET, JMX, JMP, BREAK, BPT, etc.: conservatively all-live.
                    ends[bi] = LiveSet::all();
                }
            }
        }
    }

    let mut live_in = vec![LiveSet::empty(); nb];
    let mut live_out = ends.clone();
    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..nb).rev() {
            let mut out = ends[bi];
            for &s in &succs[bi] {
                out = out.or(&live_in[s]);
            }
            let into = use_b[bi].or(&out.andnot(&kill_b[bi]));
            if out != live_out[bi] || into != live_in[bi] {
                live_out[bi] = out;
                live_in[bi] = into;
                changed = true;
            }
        }
    }
    (live_out, exits_only)
}

// ---- Intra-basic-block DAG local list scheduler ----

fn is_mem_read(mnem: &str) -> bool {
    matches!(
        mnem,
        "LDG" | "LD" | "LDS" | "LDL" | "LDC" | "TLD" | "TLD4" | "TEX" | "TXQ" | "SULD"
    )
}

fn is_mem_write(mnem: &str) -> bool {
    matches!(
        mnem,
        "STG" | "ST" | "STS" | "STL" | "ATOM" | "ATOMG" | "ATOMS" | "RED" | "SUST" | "SURED" | "SUATOM"
    )
}

/// Items that act as hard scheduling barriers (never moved across): control flow, syncs,
/// atomics/reductions, special-register reads, `WAIT(63)`, `batch_t` encodings, relocations,
/// or explicit wait/fix/target items.
fn is_schedule_barrier(item: &Item, reloc_origins: &HashSet<usize>) -> bool {
    if item.target.is_some()
        || item.fix.is_some()
        || item.says
        || item.late
        || item.then.is_some()
        || !item.also.is_empty()
        || !item.borrows.is_empty()
        || reloc_origins.contains(&item.origin)
        || item.what == "wait"
        || item.what == "late predicate"
    {
        return true;
    }
    let d = item.d.as_ref().unwrap();
    if matches!(d.kind, Kind::BRU | Kind::OTHER) {
        return true;
    }
    if matches!(
        d.mnemonic,
        "BAR"
            | "MEMBAR"
            | "DEPBAR"
            | "ERRBAR"
            | "CCTL"
            | "CCTLL"
            | "NANOSLEEP"
            | "BPT"
            | "S2R"
            | "CS2R"
            | "B2R"
            | "R2B"
            | "LEPC"
            | "WARPSYNC"
            | "VOTE"
            | "MATCH"
            | "P2R"
            | "R2P"
            | "ATOM"
            | "ATOMG"
            | "ATOMS"
            | "RED"
            | "SUATOM"
            | "SURED"
            | "NOP"
    ) {
        return true;
    }
    let wait_mask = ((item.word >> WAIT) & 63) as u32;
    if wait_mask == 63 {
        return true;
    }
    // Preserve `batch_t` encodings (`REUSE` bits set while `USCHED` is outside `17..=27`) and DRAIN (`usched == 0`).
    let usched = ((item.word >> USCHED) & 31) as u32;
    if usched == 0 || ((item.word & super::REUSE) != 0 && !(17..=27).contains(&usched)) {
        return true;
    }
    false
}

/// Estimated Volta latency (in cycles) for a scoreboard-announced producer, used solely as the
/// list-scheduler priority/critical-path model so independent ALU work fills long `LDS`/`SHFL`/
/// `HMMA`/`LDG` slots. Exact legal stalls are enforced afterward by `schedule_with_tables`.
fn est_sb_latency(d: &Decoded, is_read_barrier: bool) -> i32 {
    if is_read_barrier {
        return 4;
    }
    if d.kind == Kind::HMMA {
        return 10;
    }
    match d.mnemonic {
        "LDS" | "SHFL" | "MUFU" | "LDC" => 20,
        "LDG" | "LD" | "LDL" | "TEX" | "TLD" | "TLD4" | "SULD" => 24,
        "I2F" | "F2I" | "F2F" | "FRND" => 6,
        _ => 12,
    }
}

struct SchedNode {
    /// Contiguous slice of original item indices `[start..end)` (length 4 for atomic HMMA, else 1).
    start: usize,
    end: usize,
    /// Estimated issue duration (1 for normal item, 8 for 4-step HMMA group).
    width: i32,
    is_hmma_group: bool,
    /// Uses the Volta MIO pipe (LDS/STS/LDG/STG/SHFL/MUFU/I2F/F2F/etc.); keep MIO FIFO order.
    is_mio: bool,
    /// Registers & predicates read by this node: `(letter, reg, role)`.
    reads: Vec<(u8, u32, u8)>,
    /// Registers & predicates written by this node: `(letter, reg)`.
    writes: Vec<(u8, u32)>,
    /// Scoreboard bitmasks `0..6`.
    wr_sb: u8,
    rd_sb: u8,
    wt_sb: u8,
    mem_read: bool,
    mem_write: bool,
    /// Minimum simulated time from sub-region start to preserve cross-block live-in latency.
    entry_floor: i32,
    /// Producer priority boost (loads, shuffles, HMMAs issue early to hide latency).
    starts_long_lat: bool,
}

/// Conservative, hazard-exact intra-basic-block DAG list scheduler.
///
/// Reorders straight-line sub-regions containing translated instructions when doing so strictly
/// reduces simulated critical-path cycles (e.g., interleaving independent `MOV`/`LOP3`/`IADD3`/
/// `ISETP` into `LDS`/`SHFL`/`HMMA.884` latency slots). Preserves all RAW/WAR/WAW register and
/// predicate dependencies, MIO FIFO ordering, scoreboard producer/waiter and covered/cross-block
/// `sb_regs` dependencies, memory ordering, atomic 4-step `HMMA` groups, branch target pinning,
/// cross-block live-in minimum entry cycles, and `item.first` / `new_of` offset mappings.
///
/// Returns `(reordered, min_entry_t)` arrays parallel to `items` so `schedule_with_options`
/// enforces full WAR stalls after late readers and cross-block entry floors on reordered regions.
fn list_schedule_blocks(
    items: &mut [Item],
    targets: &[u64],
    reloc_origins: &HashSet<usize>,
) -> (Vec<bool>, Vec<i32>) {
    let n = items.len();
    let mut reordered = vec![false; n];
    let mut min_entry_t = vec![0i32; n];
    if n < 3 {
        return (reordered, min_entry_t);
    }

    // Global per-scoreboard register footprint: every `(letter, reg)` ever written with
    // `WRITE_BARRIER == b` (or covered by a later covering item's `WRITE_BARRIER`), or read with
    // `READ_BARRIER == b` anywhere in the function. Prevents any later instruction touching a
    // scoreboard's registers from moving before a `WAIT(b)`.
    let mut sb_regs: [LiveSet; 6] = [LiveSet::empty(); 6];
    let mut sb_has_mem_write = [false; 6];
    for (idx, item) in items.iter().enumerate() {
        let d = item.d.as_ref().unwrap();
        let wb = ((item.word >> WRITE_BARRIER) & 7) as usize;
        if wb < 6 {
            for &(l, r) in d.writes.iter().chain(&item.more_writes) {
                sb_regs[wb].set(l, r);
            }
            for (l, r) in masked(d, &d.writes) {
                sb_regs[wb].set(l, r);
            }
        } else if item.covered {
            // Covered steps (e.g. HMMA STEP0..STEP2) are announced by a later covering step's
            // WRITE_BARRIER (usually STEP3 on SEQUENCE).
            let cov_wb = items[idx + 1..]
                .iter()
                .take(8)
                .find_map(|nxt| {
                    let b = ((nxt.word >> WRITE_BARRIER) & 7) as usize;
                    (b < 6).then_some(b)
                })
                .unwrap_or(super::SEQUENCE as usize);
            for &(l, r) in d.writes.iter().chain(&item.more_writes) {
                sb_regs[cov_wb].set(l, r);
            }
        }
        let rb = ((item.word >> READ_BARRIER) & 7) as usize;
        if rb < 6 {
            for &(l, r, _) in d.reads.iter().chain(&item.more_reads) {
                sb_regs[rb].set(l, r);
            }
            if is_mem_write(d.mnemonic) {
                sb_has_mem_write[rb] = true;
            }
        }
    }

    // Split into basic blocks identically to `schedule_with_tables`.
    let mut blocks: Vec<(usize, usize)> = Vec::new();
    let mut start = 0;
    for (k, item) in items.iter().enumerate() {
        if k > start && item.first && targets.contains(&(16 * item.origin as u64)) {
            blocks.push((start, k));
            start = k;
        }
        if item.d.as_ref().unwrap().kind == Kind::BRU {
            blocks.push((start, k + 1));
            start = k + 1;
        }
    }
    if start < n {
        blocks.push((start, n));
    }

    for (a, b) in blocks {
        if b - a < 3 {
            continue;
        }
        let block_continued = goes_on(items, a);
        let is_branch_target = a > 0 && items[a].first && targets.contains(&(16 * items[a].origin as u64));
        let has_unknown_pred = !block_continued || is_branch_target;
        // Cumulative original stall cycles from block entry `a` (for cross-block live-in floors).
        let mut orig_t_from_a: Vec<i32> = Vec::with_capacity(b - a);
        let mut acc_t = 0i32;
        for item in &items[a..b] {
            orig_t_from_a.push(acc_t);
            acc_t += stall_of(item.word) as i32;
        }

        // Partition `[a..b]` into straight-line sub-regions separated by hard barriers.
        let mut r_start = a;
        let mut idx = a;
        while idx <= b {
            let at_end = idx == b || is_schedule_barrier(&items[idx], reloc_origins);
            if at_end {
                if idx - r_start >= 3 {
                    let pin_first = r_start == a && (a == 0 || is_branch_target);
                    schedule_subregion(
                        items,
                        r_start,
                        idx,
                        a,
                        &orig_t_from_a,
                        has_unknown_pred,
                        pin_first,
                        &sb_regs,
                        &sb_has_mem_write,
                        &mut reordered,
                        &mut min_entry_t,
                    );
                }
                r_start = idx + 1;
            }
            idx += 1;
        }
    }
    (reordered, min_entry_t)
}

#[allow(clippy::too_many_arguments)]
fn schedule_subregion(
    items: &mut [Item],
    r_start: usize,
    r_end: usize,
    block_a: usize,
    orig_t_from_a: &[i32],
    has_unknown_pred: bool,
    pin_first: bool,
    sb_regs: &[LiveSet; 6],
    sb_has_mem_write: &[bool; 6],
    reordered: &mut [bool],
    min_entry_t: &mut [i32],
) {
    // Only list-schedule sub-regions that actually contain translated/expanded instructions;
    // untouched native compiler sub-regions already have optimal RF-bank / REUSE / dual-issue
    // schedules.
    if items[r_start..r_end].iter().all(|it| !it.changed) {
        return;
    }

    // Group atomic 4-step HMMA sequences (STEP0..STEP3 with no inner WAIT) into single supernodes.
    let mut nodes: Vec<SchedNode> = Vec::new();
    let mut k = r_start;
    let mut written_in_block = LiveSet::empty();
    // Track registers written earlier in `[block_a..r_start]` too (for entry_floor).
    for item in &items[block_a..r_start] {
        let d = item.d.as_ref().unwrap();
        for &(l, r) in d.writes.iter().chain(&item.more_writes) {
            written_in_block.set(l, r);
        }
    }

    while k < r_end {
        let is_hmma = items[k].d.as_ref().unwrap().kind == Kind::HMMA;
        let end = if is_hmma {
            let mut e = k + 1;
            while e < r_end
                && e - k < 4
                && items[e].d.as_ref().unwrap().kind == Kind::HMMA
                && ((items[e].word >> WAIT) & 63) == 0
            {
                e += 1;
            }
            // If the final HMMA step carries REUSE bits (feeding the following instruction),
            // abort reordering this subregion so we never break the reuse cache contract.
            if (items[e - 1].word & super::REUSE) != 0 {
                return;
            }
            e
        } else {
            k + 1
        };
        let mut reads: Vec<(u8, u32, u8)> = Vec::new();
        let mut writes: Vec<(u8, u32)> = Vec::new();
        let mut wr_sb = 0u8;
        let mut rd_sb = 0u8;
        let mut wt_sb = 0u8;
        let mut mem_read = false;
        let mut mem_write = false;
        let mut is_mio = false;
        let mut starts_long_lat = is_hmma;

        for item in &items[k..end] {
            let d = item.d.as_ref().unwrap();
            let base_reads: Vec<(u8, u32, u8)> = d.reads.iter().chain(&item.more_reads).copied().collect();
            let through_mask = all_predicates(d, &base_reads);
            for &rd in base_reads.iter().chain(&through_mask) {
                if !reads.contains(&rd) {
                    reads.push(rd);
                }
            }
            let base_writes: Vec<(u8, u32)> = d.writes.iter().chain(&item.more_writes).copied().collect();
            let m_writes = masked(d, &base_writes);
            for &wr in base_writes.iter().chain(&m_writes) {
                if !writes.contains(&wr) {
                    writes.push(wr);
                }
            }
            let wb = ((item.word >> WRITE_BARRIER) & 7) as u8;
            if wb < 6 {
                wr_sb |= 1u8 << wb;
                starts_long_lat = true;
            }
            let rb = ((item.word >> READ_BARRIER) & 7) as u8;
            if rb < 6 {
                rd_sb |= 1u8 << rb;
            }
            wt_sb |= ((item.word >> WAIT) & 63) as u8;
            if is_mem_read(d.mnemonic) {
                mem_read = true;
                starts_long_lat = true;
            }
            if is_mem_write(d.mnemonic) {
                mem_write = true;
            }
            if matches!(d.kind, Kind::MioFast | Kind::MioSlow) || mem_read || mem_write {
                is_mio = true;
            }
        }

        // Cross-block live-in safety floor: if this node reads or writes a register not yet
        // written in this block (when block entry is not a known straight fall-through), do not
        // issue it earlier than its original cycle offset from block entry (capped at Volta's 14c).
        let mut entry_floor = 0i32;
        if has_unknown_pred {
            let reads_ext = reads.iter().any(|&(l, r, _)| !written_in_block.contains(l, r));
            let writes_ext = writes.iter().any(|&(l, r)| !written_in_block.contains(l, r));
            let cap = if reads_ext {
                14
            } else if writes_ext {
                9
            } else {
                0
            };
            if cap > 0 {
                let ext_floor = orig_t_from_a[k - block_a].min(cap);
                entry_floor = (ext_floor - orig_t_from_a[r_start - block_a]).max(0);
            }
        }
        for &(l, r) in &writes {
            written_in_block.set(l, r);
        }

        nodes.push(SchedNode {
            start: k,
            end,
            width: if is_hmma { 2 * (end - k) as i32 } else { 1 },
            is_hmma_group: is_hmma,
            is_mio,
            reads,
            writes,
            wr_sb,
            rd_sb,
            wt_sb,
            mem_read,
            mem_write,
            entry_floor,
            starts_long_lat,
        });
        k = end;
    }

    let m = nodes.len();
    if m < 3 {
        return;
    }

    // Build exact dependency DAG over `0..m`.
    let mut succs: Vec<Vec<(usize, i32)>> = vec![Vec::new(); m];
    let mut indeg: Vec<u32> = vec![0; m];
    let mut add_edge = |u: usize, v: usize, lat: i32| {
        if let Some(existing) = succs[u].iter_mut().find(|(dst, _)| *dst == v) {
            if lat > existing.1 {
                existing.1 = lat;
            }
        } else {
            succs[u].push((v, lat));
            indeg[v] += 1;
        }
    };

    if pin_first {
        for v in 1..m {
            add_edge(0, v, nodes[0].width);
        }
    }

    // Track registers read by late instructions (MIO / HMMA) before each node `u`, so a `WAIT`
    // acting as an implicit MIO-FIFO drain (e.g. STS -> SHFL(WR=SEQUENCE) -> WAIT(SEQUENCE) ->
    // IADD3 overwriting STS's source) never lets a later writer hoist before the WAIT.
    let mut late_reads_before: Vec<LiveSet> = Vec::with_capacity(m);
    let mut acc_late_reads = LiveSet::empty();
    for item in &items[block_a..r_start] {
        let d = item.d.as_ref().unwrap();
        if d.kind.is_late() {
            for &(l, r, _) in d.reads.iter().chain(&item.more_reads) {
                acc_late_reads.set(l, r);
            }
        }
    }
    for nd in &nodes {
        late_reads_before.push(acc_late_reads);
        if nd.is_mio || nd.is_hmma_group {
            for &(l, r, _) in &nd.reads {
                acc_late_reads.set(l, r);
            }
        }
    }

    for u in 0..m {
        let nu = &nodes[u];
        let u_first_d = items[nu.start].d.as_ref().unwrap();
        let u_last_d = items[nu.end - 1].d.as_ref().unwrap();
        for v in (u + 1)..m {
            let nv = &nodes[v];
            let v_first_d = items[nv.start].d.as_ref().unwrap();
            let mut lat = 0i32;

            // 1. Register & predicate RAW
            for &(ul, ur) in &nu.writes {
                for &(vl, vr, vrole) in &nv.reads {
                    if ul == vl && ur == vr {
                        let d_lat = if nu.wr_sb != 0 || nu.is_hmma_group {
                            if nu.is_hmma_group {
                                let floor = crate::distance::waited(ul, vrole, u_last_d, v_first_d.kind)
                                    .map_or(2, |f| f as i32);
                                // HMMA group has duration `width - 2` before final step + floor.
                                (nu.width - 2) + floor.max(2)
                            } else {
                                est_sb_latency(u_last_d, false)
                            }
                        } else {
                            crate::distance::least(ul, vrole, u_last_d, v_first_d.kind) as i32
                        };
                        lat = lat.max(d_lat);
                    }
                }
            }

            // 2. Register & predicate WAR
            for &(ul, ur, _) in &nu.reads {
                for &(vl, vr) in &nv.writes {
                    if ul == vl && ur == vr {
                        let war = if v_first_d.mnemonic == "R2P"
                            || (u_first_d.kind.is_late()
                                && !(v_first_d.kind == Kind::HMMA && u_first_d.kind == Kind::HMMA))
                        {
                            9
                        } else {
                            nu.width
                        };
                        lat = lat.max(war);
                    }
                }
            }

            // 3. Register & predicate WAW
            for &(ul, ur) in &nu.writes {
                for &(vl, vr) in &nv.writes {
                    if ul == vl && ur == vr {
                        let waw = if nu.is_hmma_group && !nv.is_hmma_group {
                            (nu.width - 2) + crate::distance::waited_longest(ul, u_last_d).map_or(8, |f| f as i32)
                        } else {
                            nu.width
                        };
                        lat = lat.max(waw);
                    }
                }
            }

            // 4. Scoreboard ordering (Producer->Waiter, Waiter->Producer, Producer->Producer,
            //    Waiter->Consumer of any register in global `sb_regs[b]`, and Waiter->Writer of
            //    any register read by an earlier late/MIO op drained through the MIO FIFO).
            let u_prod = nu.wr_sb | nu.rd_sb;
            let v_prod = nv.wr_sb | nv.rd_sb;
            if (u_prod & nv.wt_sb) != 0 {
                let sb_l = if (nu.wr_sb & nv.wt_sb) != 0 {
                    if nu.is_hmma_group {
                        10
                    } else {
                        est_sb_latency(u_last_d, false)
                    }
                } else {
                    est_sb_latency(u_last_d, true)
                };
                lat = lat.max(sb_l.max(nu.width + 1));
            }
            if (nu.wt_sb & v_prod) != 0 || (u_prod & v_prod) != 0 {
                lat = lat.max(nu.width);
            }
            if nu.wt_sb != 0 {
                let mut touched_sb = false;
                for b in 0..6usize {
                    if (nu.wt_sb >> b) & 1 != 0 {
                        if nv.reads.iter().any(|&(l, r, _)| sb_regs[b].contains(l, r))
                            || nv.writes.iter().any(|&(l, r)| sb_regs[b].contains(l, r))
                            || (sb_has_mem_write[b] && (nv.mem_read || nv.mem_write))
                        {
                            touched_sb = true;
                            break;
                        }
                    }
                }
                if !touched_sb && nv.writes.iter().any(|&(l, r)| late_reads_before[u].contains(l, r)) {
                    touched_sb = true;
                }
                if touched_sb {
                    lat = lat.max(nu.width);
                }
            }

            // 5. Preserve Volta MIO FIFO & memory ordering (prevents e.g. SHFL/LDS overtaking
            //    an earlier STS and breaking implicit MIO-FIFO drain on a later WRITE_BARRIER).
            if (nu.is_mio && nv.is_mio)
                || (nu.mem_write && (nv.mem_write || nv.mem_read))
                || (nu.mem_read && nv.mem_write)
            {
                lat = lat.max(nu.width);
            }

            if lat > 0 {
                add_edge(u, v, lat);
            }
        }
    }

    // Compute simulated cycle cost of the ORIGINAL order under this exact DAG.
    let sim_cycles = |order: &[usize]| -> i32 {
        let mut issue = vec![0i32; m];
        let mut ready = vec![0i32; m];
        for (i, nd) in nodes.iter().enumerate() {
            ready[i] = nd.entry_floor;
        }
        let mut now = 0i32;
        for &u in order {
            let t = now.max(ready[u]);
            issue[u] = t;
            for &(v, lat) in &succs[u] {
                ready[v] = ready[v].max(t + lat);
            }
            now = t + nodes[u].width;
        }
        now
    };
    let orig_order: Vec<usize> = (0..m).collect();
    let orig_cycles = sim_cycles(&orig_order);

    // Backward critical-path height `cp[u]`.
    let mut cp = vec![0i32; m];
    for u in (0..m).rev() {
        let mut best = nodes[u].width;
        for &(v, lat) in &succs[u] {
            best = best.max(lat + cp[v]);
        }
        cp[u] = best;
    }

    // Greedy critical-path list scheduling.
    let mut rem_indeg = indeg;
    let mut earliest: Vec<i32> = nodes.iter().map(|nd| nd.entry_floor).collect();
    let mut ready_list: Vec<usize> = (0..m).filter(|&u| rem_indeg[u] == 0).collect();
    let mut new_order: Vec<usize> = Vec::with_capacity(m);
    let mut now = 0i32;

    while !ready_list.is_empty() {
        let best_pos = (0..ready_list.len())
            .min_by(|&a, &b| {
                let ua = ready_list[a];
                let ub = ready_list[b];
                let eff_a = earliest[ua].max(now);
                let eff_b = earliest[ub].max(now);
                eff_a
                    .cmp(&eff_b)
                    .then(cp[ub].cmp(&cp[ua]))
                    .then(nodes[ub].starts_long_lat.cmp(&nodes[ua].starts_long_lat))
                    .then(ua.cmp(&ub))
            })
            .unwrap();
        let u = ready_list.swap_remove(best_pos);
        let t = now.max(earliest[u]);
        new_order.push(u);
        for &(v, lat) in &succs[u] {
            earliest[v] = earliest[v].max(t + lat);
            rem_indeg[v] -= 1;
            if rem_indeg[v] == 0 {
                ready_list.push(v);
            }
        }
        now = t + nodes[u].width;
    }

    if new_order.len() != m || new_order == orig_order {
        return;
    }
    let new_cycles = sim_cycles(&new_order);
    // Require a meaningful simulated gain (>= 2 cycles) before stripping native REUSE/usched.
    if new_cycles + 2 > orig_cycles {
        return;
    }

    // Guard REUSE cache boundary from the barrier instruction immediately preceding `r_start`.
    if r_start > block_a && (items[r_start - 1].word & super::REUSE) != 0 {
        let prev_usched = ((items[r_start - 1].word >> USCHED) & 31) as u32;
        if (17..=27).contains(&prev_usched) {
            items[r_start - 1].word &= !super::REUSE;
        } else {
            return;
        }
    }

    // Commit the strictly better schedule and preserve `first` on each origin's earliest item.
    let mut origins_with_first: HashSet<usize> = HashSet::new();
    for item in &items[r_start..r_end] {
        if item.first {
            origins_with_first.insert(item.origin);
        }
    }

    let r_start_orig_t = orig_t_from_a[r_start - block_a];
    // Move items out in node order without cloning `Decoded` unnecessarily.
    let mut slots: Vec<Option<Item>> = items[r_start..r_end]
        .iter_mut()
        .map(|it| Some(std::mem::replace(it, Item::new(NOP, 0, "tmp", false))))
        .collect();
    let mut out_idx = r_start;
    for &u in &new_order {
        let nd = &nodes[u];
        let floor_abs = if nd.entry_floor > 0 {
            r_start_orig_t + nd.entry_floor
        } else {
            0
        };
        for orig_k in nd.start..nd.end {
            let mut item = slots[orig_k - r_start].take().unwrap();
            item.first = false;
            item.changed = true;
            if !nd.is_hmma_group {
                // Reset stale stall/NO-YIELD/REUSE hints on reordered non-HMMA items so
                // `schedule_with_tables` below assigns exact minimum legal Volta stalls.
                let usched = ((item.word >> USCHED) & 31) as u32;
                if (17..=27).contains(&usched) {
                    item.word &= !super::REUSE;
                }
                item.word = (item.word & !(31u128 << USCHED)) | (1u128 << USCHED);
            }
            reordered[out_idx] = true;
            if orig_k == nd.start {
                min_entry_t[out_idx] = floor_abs;
            }
            items[out_idx] = item;
            out_idx += 1;
        }
    }
    for item in &mut items[r_start..r_end] {
        if origins_with_first.remove(&item.origin) {
            item.first = true;
        }
    }
}

// ---- Scheduling ----

#[cfg(test)]
pub(super) fn schedule(items: &mut Vec<Item>, targets: &[u64]) -> Result<(), Refused> {
    schedule_with_tables(items, targets, &[])
}

#[cfg(test)]
pub(super) fn schedule_with_tables(
    items: &mut Vec<Item>,
    targets: &[u64],
    tables: &[(u64, Vec<u64>)],
) -> Result<(), Refused> {
    let empty = HashSet::new();
    schedule_with_options(items, targets, tables, false, &empty)
}

pub(super) fn schedule_with_options(
    items: &mut Vec<Item>,
    targets: &[u64],
    tables: &[(u64, Vec<u64>)],
    list_schedule: bool,
    reloc_origins: &HashSet<usize>,
) -> Result<(), Refused> {
    let (reordered, min_entry_t) = if list_schedule {
        list_schedule_blocks(items, targets, reloc_origins)
    } else {
        (vec![false; items.len()], vec![0i32; items.len()])
    };
    // Split into basic blocks
    let mut blocks: Vec<(usize, usize)> = Vec::new();
    let mut start = 0;
    for (k, item) in items.iter().enumerate() {
        if k > start && item.first && targets.contains(&(16 * item.origin as u64)) {
            blocks.push((start, k));
            start = k;
        }
        if item.d.as_ref().unwrap().kind == Kind::BRU {
            blocks.push((start, k + 1));
            start = k + 1;
        }
    }
    if start < items.len() {
        blocks.push((start, items.len()));
    }

    let (block_live_out, block_exits_only) = compute_block_liveness(items, &blocks, tables);

    let mut inserted: Vec<(usize, u128)> = Vec::new();
    let mut t: i32 = 0;
    // When each register or predicate was last written, by which item, and whether through the
    // mask of an R2P of the program (`masked`).
    let mut last: HashMap<(u8, u32), (i32, usize, bool)> = HashMap::new();
    // The writers whose scoreboard an instruction since has waited for.
    let mut waited: HashSet<usize> = HashSet::new();
    // Late readers whose READ_BARRIER scoreboard an instruction since has waited for.
    let mut waited_rd: HashSet<usize> = HashSet::new();
    // Issue time of the most recent HMMA step in the current straight-line run, so non-HMMA
    // readers of any step (STEP0..3) keep >= 8c (F32) / >= 13c (F16) after the LAST step.
    let mut last_hmma_t: Option<i32> = None;
    for (bi, &(a, b)) in blocks.iter().enumerate() {
        // What was written before this block, and when, is known where the code before it goes
        // on into it (past a label, a branch not taken, the mark of a region): an instruction
        // the translation changed or added here is as far from those writers as from the ones
        // of its own block. Where the code before does not go on (or goes through other code
        // first: a call), nothing is known, as for what jumps here.
        let continued = goes_on(items, a);
        if !continued {
            t = 0;
            last.clear();
            waited.clear();
            waited_rd.clear();
            last_hmma_t = None;
        }
        let block_t0 = t;
        // The time, kind, and item index of the last reader of each register.
        let mut read_at: HashMap<(u8, u32), (i32, Kind, usize)> = HashMap::new();
        for k in a..b {
            // Collect what we need from items[k] before potentially modifying items
            let item_changed = items[k].changed;
            let item_origin = items[k].origin;
            let d = items[k].d.as_ref().unwrap().clone();
            // (With what it reads and writes that its operands do not say.)
            let reads: Vec<(u8, u32, u8)> = d.reads.iter().chain(&items[k].more_reads).copied().collect();
            let writes: Vec<(u8, u32)> = d.writes.iter().chain(&items[k].more_writes).copied().collect();
            // The reads that the translation made up, and those of a mask: nothing of the
            // program's instruction says them.
            let through_mask = all_predicates(&d, &reads);
            let made_up: Vec<(u8, u32, u8)> = items[k]
                .more_reads
                .iter()
                .copied()
                .chain(through_mask.iter().copied())
                .collect();
            let mut need: i32 = 0;
            // Enforce cross-block live-in minimum entry cycles on list-scheduled subregions
            // (handles both `!continued` blocks and loop headers / branch targets).
            if k > a && min_entry_t[k] > 0 {
                need = need.max(block_t0 + min_entry_t[k] - t);
            }
            for &(letter, register, role) in d.reads.iter().chain(&made_up) {
                if let Some(&(wt, wi, through)) = last.get(&(letter, register)) {
                    let wr_changed = items[wi].changed;
                    let wr_word = items[wi].word;
                    if !(wr_changed || item_changed) {
                        continue;
                    }
                    if through && !made_up.contains(&(letter, register, role)) {
                        // (Written through the mask of an R2P of the program, and read by what
                        // the program's instruction read: as far as the compiler had them.)
                        continue;
                    }
                    if ((wr_word >> WRITE_BARRIER) & 7) != 7 || items[wi].covered {
                        // Announced on a scoreboard: the reader waits for it. What the program's
                        // instruction waited for, its translation waits for; a read that the
                        // translation made up (a predicate saved, written down, or all of them
                        // for R2P) has nothing of the program that waits for it: it does here,
                        // unless an instruction since has waited for that scoreboard (`waited`).
                        if made_up.contains(&(letter, register, role))
                            && ((wr_word >> WRITE_BARRIER) & 7) != 7
                            && !waited.contains(&wi)
                        {
                            if !item_changed {
                                return Err(Refused(format!(
                                    "the {} at 0x{:x} reads a predicate of the translation that a scoreboard announces",
                                    d.mnemonic,
                                    16 * item_origin
                                )));
                            }
                            items[k].word |= 1u128 << (WAIT + ((wr_word >> WRITE_BARRIER) & 7) as u32);
                        }
                        // (A result of double precision is not read earlier than Volta's own
                        // code reads one, whatever is waited for: `distance::waited`.)
                        let wd = items[wi].d.as_ref().unwrap();
                        if let Some(floor) = crate::distance::waited(letter, role, wd, d.kind) {
                            let base_t = if wd.kind == Kind::HMMA {
                                last_hmma_t.map_or(wt, |ht| ht.max(wt))
                            } else {
                                wt
                            };
                            need = need.max(base_t + floor as i32 - t);
                        }
                        continue;
                    }
                    let wd = items[wi].d.as_ref().unwrap();
                    let dist = crate::distance::least(letter, role, wd, d.kind) as i32;
                    need = need.max(wt + dist - t);
                }
            }
            let boards = (items[k].word >> WAIT) & 63;
            // A writer that is not plain arithmetic, after a reader of what it writes: the
            // compiler's tables ask for up to 9 cycles between them (2 in most cases); the
            // original had another kind of writer here, with its own distance. (Not a
            // product after a product: they are done in order, and the compiler has the
            // steps of one product two cycles apart, the third writing what the first read.)
            // R2P is kept to this too, for another reason than the one first given for it
            // (2026-11-18, the same day: a reader does NOT go by what an R2P issued after it
            // gives back, at any distance): the instruction before a restore reads
            // what stood in the predicate, so the restore is nine cycles into its block or
            // more, and no writer of a predicate that ran before the block, on a path the
            // schedule does not see, is close enough for the R2P to undo (`all_predicates`).
            // What R2P writes is in a mask: `more_writes`.
            //
            // On list-scheduled subregions whose native stalls were reset, also guard fast
            // writers (`FXU`/`IMAD`/`FMAI`) against overwriting operands of unwaited late readers.
            for &(letter, register) in &writes {
                if let Some(&(rt, reader_kind, ri)) = read_at.get(&(letter, register)) {
                    let orig_war = item_changed
                        && (!matches!(d.kind, Kind::FXU | Kind::IMAD | Kind::FMAI) || d.mnemonic == "R2P")
                        && (d.mnemonic == "R2P"
                            || (reader_kind.is_late() && !(d.kind == Kind::HMMA && reader_kind == Kind::HMMA)));
                    let rd_waited = waited_rd.contains(&ri) || {
                        let rb = (items[ri].word >> READ_BARRIER) & 7;
                        rb < 6 && ((boards >> rb) & 1) != 0
                    };
                    let reordered_war = (reordered[k] || reordered[ri])
                        && reader_kind.is_late()
                        && !(d.kind == Kind::HMMA && reader_kind == Kind::HMMA)
                        && !rd_waited;
                    if orig_war || reordered_war {
                        need = need.max(rt + 9 - t);
                    }
                }
            }
            // WAW guard for deep HMMA writes: any non-HMMA instruction overwriting an
            // HMMA destination must wait out the same §7 floor as a reader.
            if d.kind != Kind::HMMA {
                for &(letter, register) in &writes {
                    if let Some(&(wt, wi, _)) = last.get(&(letter, register))
                        && (items[wi].changed || item_changed)
                    {
                        let wd = items[wi].d.as_ref().unwrap();
                        if wd.kind == Kind::HMMA
                            && let Some(floor) = crate::distance::waited_longest(letter, wd)
                        {
                            let base_t = last_hmma_t.map_or(wt, |ht| ht.max(wt));
                            need = need.max(base_t + floor as i32 - t);
                        }
                    }
                }
            }
            if need > 0 {
                if k == 0 || (k == a && !continued) {
                    return Err(Refused(format!(
                        "scheduling: nothing before 0x{:x} to wait on",
                        16 * item_origin
                    )));
                }
                t += delay(items, k - 1, need as u32, &mut inserted) as i32;
            }
            // (As a reader for the nine cycles above: a P2R with the predicates of its mask; not
            // an R2P with those it only writes back.)
            for &(letter, register, _) in &reads {
                read_at.insert((letter, register), (t, d.kind, k));
            }
            if d.mnemonic == "P2R" {
                for &(letter, register, _) in &through_mask {
                    read_at.insert((letter, register), (t, d.kind, k));
                }
            }
            // (What this instruction waits for is there when it is issued: the writers that
            // announced on those scoreboards are waited for.)
            let boards = (items[k].word >> WAIT) & 63;
            if boards != 0 {
                for &(_, wi, _) in last.values() {
                    if (boards >> ((items[wi].word >> WRITE_BARRIER) & 7)) & 1 != 0 {
                        waited.insert(wi);
                    }
                }
                for &(_, _, ri) in read_at.values() {
                    let rb = (items[ri].word >> READ_BARRIER) & 7;
                    if rb < 6 && ((boards >> rb) & 1) != 0 {
                        waited_rd.insert(ri);
                    }
                }
            }
            for &(letter, register) in &writes {
                last.insert((letter, register), (t, k, false));
            }
            for (letter, register) in masked(&d, &writes) {
                last.insert((letter, register), (t, k, true));
            }
            if d.kind == Kind::HMMA {
                last_hmma_t = Some(t);
            }
            t += stall_of(items[k].word) as i32;
        }
        // Tail: ensure enough distance for the last writer of any register/predicate that is
        // live at block exit (or written by a deep pipe at a non-EXIT block, to prevent WAW
        // clobber against a faster writer in a successor block).
        let live_out = &block_live_out[bi];
        let exits_only = block_exits_only[bi];
        let needs_tail = |letter: u8, register: u32, wd: &Decoded| -> bool {
            if exits_only {
                return false;
            }
            if wd.mnemonic == "R2P" {
                return live_out.preds != 0;
            }
            if live_out.contains(letter, register) {
                return true;
            }
            // Dead at block exit: safe to skip for fast fixed-latency pipes (no WAW risk);
            // keep for deeper writers (HMMA / FMALITE / MIO) in case a successor overwrites
            // the same register with a faster instruction.
            !matches!(wd.kind, Kind::FXU | Kind::IMAD | Kind::FMAI)
        };
        let mut tail_idx = if items[b - 1].d.as_ref().unwrap().kind != Kind::BRU || b - a == 1 {
            b - 1
        } else {
            b - 2
        };
        let mut need: i32 = 0;
        for (&(letter, register), &(when, wi, _)) in &last {
            let wr_changed = items[wi].changed;
            let wr_word = items[wi].word;
            let wd = items[wi].d.as_ref().unwrap();
            if !needs_tail(letter, register, wd) {
                continue;
            }
            if wr_changed && ((wr_word >> WRITE_BARRIER) & 7) == 7 && !items[wi].covered && wi != b - 1 {
                need = need.max(when + crate::distance::longest(letter, wd) as i32 - t);
            }
            // (A result of double precision of code for sm_80, scoreboard or not: its reader
            // may be the first instruction where a branch goes, which waits and is still too
            // early. Code for sm_75 keeps Volta's distances along its branches too: none shorter
            // in the 475 cubins of PyTorch, and the translation shortens none.)
            if (items[wi].anew || (wr_changed && wd.kind == Kind::HMMA))
                && wi != b - 1
                && let Some(floor) = crate::distance::waited_longest(letter, wd)
            {
                let base_t = if wd.kind == Kind::HMMA {
                    last_hmma_t.map_or(when, |ht| ht.max(when))
                } else {
                    when
                };
                need = need.max(base_t + floor as i32 - t);
            }
        }
        let wd = items[b - 1].d.as_ref().unwrap().clone();
        let writes: Vec<(u8, u32)> = wd.writes.iter().chain(&items[b - 1].more_writes).copied().collect();
        if items[b - 1].changed && !writes.is_empty() && ((items[b - 1].word >> WRITE_BARRIER) & 7) == 7 {
            for &(l, r) in &writes {
                if needs_tail(l, r, &wd) {
                    tail_idx = b - 1;
                    need = need.max(crate::distance::longest(l, &wd) as i32 - stall_of(items[b - 1].word) as i32);
                }
            }
        }
        if items[b - 1].anew || (items[b - 1].changed && wd.kind == Kind::HMMA) {
            for &(l, r) in &wd.writes {
                if needs_tail(l, r, &wd)
                    && let Some(floor) = crate::distance::waited_longest(l, &wd)
                {
                    tail_idx = b - 1;
                    need = need.max(floor as i32 - stall_of(items[b - 1].word) as i32);
                }
            }
        }
        if need > 0 {
            t += delay(items, tail_idx, need as u32, &mut inserted) as i32;
        }
    }

    // Insert NOP fillers
    inserted.sort_by(|a, b| b.cmp(a));
    for (k, word) in inserted {
        let origin = items[k].origin;
        // `finish` decodes it.
        items.insert(k + 1, Item::new(word, origin, "wait", true));
    }
    // A wait for a scoreboard comes two cycles or more after the instruction that names it, for
    // its result or for having read: native code of both architectures never has less. The
    // translation adds waits and names.
    for k in 1..items.len() {
        let mask = (items[k].word >> WAIT) & 63;
        if mask == 0 {
            continue;
        }
        let mut distance = 0;
        for j in (0..k).rev() {
            distance += stall_of(items[j].word);
            if distance >= 2 {
                break;
            }
            let named = [
                (items[j].word >> WRITE_BARRIER) & 7,
                (items[j].word >> READ_BARRIER) & 7,
            ];
            if (items[j].changed || items[k].changed || items[j].says)
                && named.iter().any(|&s| s != 7 && (mask >> s) & 1 != 0)
            {
                // (On the instruction before the wait; before that one where it drains: an
                // ERRBAR keeps its field, `delay`.)
                let mut m = k - 1;
                while m > j && drains(items[m].word) {
                    m -= 1;
                }
                let before = items[m].word;
                items[m].word = with_stall(before, stall_of(before) + 2 - distance, marked(&items[m].d));
                break;
            }
        }
    }
    // Emit NO-YIELD (bit 109 = 1, REUSE = 0) on translated short-latency ALU chains
    // (`stall <= 4`, no scoreboard wait or barrier) so the sub-core keeps issuing tightly
    // coupled sequences without spurious warp yields. Only set when `REUSE == 0` so a
    // `batch_t` encoding on a program instruction is never reinterpreted as reuse marks.
    for item in items.iter_mut() {
        if !item.changed || item.what == "same" {
            continue;
        }
        let Some(ref d) = item.d else {
            continue;
        };
        if matches!(d.kind, Kind::FXU | Kind::IMAD | Kind::FMAI)
            && d.mnemonic != "NOP"
            && ((item.word >> WAIT) & 63) == 0
            && ((item.word >> WRITE_BARRIER) & 7) == 7
            && ((item.word >> READ_BARRIER) & 7) == 7
            && (item.word & REUSE) == 0
            && (1..=4).contains(&stall_of(item.word))
        {
            item.word |= 16u128 << USCHED;
        }
    }
    Ok(())
}

/// Whether the item before item `a`, the first of a block of the schedule, goes on into it with
/// nothing else run between: an instruction that is not a branch, a branch that may not be taken,
/// the mark of a region (BSSY, BMOV). Not a call (other code runs first), nor anything that leaves.
fn goes_on(items: &[Item], a: usize) -> bool {
    if a == 0 {
        return false;
    }
    let d = items[a - 1].d.as_ref().unwrap();
    if d.kind != Kind::BRU || matches!(d.mnemonic, "BSSY" | "BMOV") {
        return true;
    }
    let always = d.op_or(OP_PG, 7) == 7
        && d.op_or(OP_PG_AT_NOT, 0) == 0
        && d.op_or(OP_PP, 7) == 7
        && d.op_or(OP_PP_AT_NOT, 0) == 0
        && d.op_or(OP_COND, 0) == 0;
    d.mnemonic == "BRA" && !always
}

/// What a P2R or an R2P reads of the predicates, which its operands (`reads`) do not say (they
/// are a mask, a number).
///
/// A P2R reads those of its mask.
///
/// An R2P reads all seven and writes them all back, those of its mask from its register and the
/// others as it read them; so a predicate outside its mask that an instruction wrote less than 4
/// cycles before it (5 for another R2P) gets its former value back. Measured on a V100,
/// 2026-11-18 (ISETP, PLOP3 or the carries of IADD3 1 to 3 cycles before an R2P of
/// another predicate are undone; two R2P of one predicate each, 1 to 4 cycles apart, lose the
/// first). Native sm_70 code has no writer of any predicate closer than 4 cycles before an R2P
/// (8,101 of them in PyTorch's and cuBLAS's). The translation had restores one cycle apart (two
/// predicates saved around one instruction) and so lost the first. (Not the predicates of its
/// mask, which get the register's bits whatever they held; a mask that is not a number: any of
/// them may be left as it was.)
fn all_predicates(d: &Decoded, reads: &[(u8, u32, u8)]) -> Vec<(u8, u32, u8)> {
    let named = |p: u32| reads.iter().any(|&(l, r, _)| l == LETTER_P && r == p);
    let wanted: u32 = match d.mnemonic {
        "P2R" => d.op_or(OP_SB, 0x7f) & 0x7f,
        "R2P" => {
            !(if d.name == "r2p__RIR" {
                d.op_or(OP_SB, 0) & 0x7f
            } else {
                0
            }) & 0x7f
        }
        _ => 0,
    };
    (0..7u32)
        .filter(|&p| (wanted >> p) & 1 != 0 && !named(p))
        .map(|p| (LETTER_P, p, 0u8))
        .collect()
}

/// What an R2P writes of the predicates, which its operands (`writes`) do not say: those of its
/// mask (any of them when the mask is not a number). The program's own R2P is a writer like any
/// other for what the translation reads after it: a predicate saved (P2R) one to four cycles
/// after the program's R2P gave it a value was saved as it was before (cuDNN's kernels had the
/// case, found by validate.py on the held-out corpus the day R2P was measured).
pub(super) fn masked(d: &Decoded, writes: &[(u8, u32)]) -> Vec<(u8, u32)> {
    if d.mnemonic != "R2P" {
        return Vec::new();
    }
    let mask = if d.name == "r2p__RIR" {
        d.op_or(OP_SB, 0x7f) & 0x7f
    } else {
        0x7f
    };
    (0..7u32)
        .filter(|&p| (mask >> p) & 1 != 0 && !writes.contains(&(LETTER_P, p)))
        .map(|p| (LETTER_P, p))
        .collect()
}

fn delay(items: &mut [Item], k: usize, cycles: u32, inserted: &mut Vec<(usize, u128)>) -> u32 {
    // An instruction that drains (ERRBAR) keeps its field, and the cycles are all in
    // instructions that do nothing after it: NVIDIA's code has no ERRBAR that does not drain.
    let room = if drains(items[k].word) {
        0
    } else {
        15 - stall_of(items[k].word)
    };
    let take = room.min(cycles);
    if take > 0 {
        items[k].word = with_stall(items[k].word, stall_of(items[k].word) + take, marked(&items[k].d));
    }
    let mut left = cycles as i32 - take as i32;
    while left > 0 {
        let step = (left as u32).min(15);
        inserted.push((k, with_stall(NOP, step, false)));
        left -= step as i32;
    }
    cycles
}
