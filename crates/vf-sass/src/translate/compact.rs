//! Occupancy-cliff compact translation planner: combines Level-1 UR homing,
//! selective cold-UR frame spilling, at-instruction pool borrowing, frame-backed
//! `kept_rows`, borrowed predicate saves, and single-entry single-exit (`SESE`)
//! hot-loop register parking (`STL.128` / `LDL.128`) so register-heavy matrix
//! kernels (e.g., FP16 attention) stay within their source Volta occupancy tier
//! with zero inner-loop memory spills.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::decode::{LETTER_R, LETTER_U};
use crate::generated::fields::OP_RA;
use crate::generated::special::{STRIDED, UNIFORM_ADDRESS};
use crate::pairing::{LoadRole, Plan, RowLayout, ROW_KEPT};

use super::borrowed::Borrowed;
use super::context::{entries, Predicates};
use super::parse::{alloc_from_holes, FuncData};
use super::{
    regset_empty, regset_or, regset_set, regset_test, stack_top, RegSet,
};

/// Maximum resident warps per SM on Volta (GV100: 4 subpartitions × 16,384 regs,
/// allocated per warp in multiples of 256 regs = 8 regs/thread).
pub(super) fn volta_warps_per_sm(regs: u32) -> u32 {
    let regs_per_warp = (32 * regs.max(1)).next_multiple_of(256);
    ((16_384 / regs_per_warp) * 4).min(64)
}

/// Highest register count that achieves at least the same Volta warps/SM as `src_regs`.
/// Thresholds: `32, 40, 48, 56, 64, 72, 80, 96, 128, 168, 255`.
pub(super) fn volta_tier_ceiling(src_regs: u32) -> u32 {
    let warps_per_sub = (volta_warps_per_sm(src_regs) / 4).max(1);
    ((16_384 / warps_per_sub) / 32 / 8 * 8).min(255)
}

/// One 4-aligned block of untouched program registers saved via `STL.128` at a
/// SESE region entry and restored via `LDL.128` at its unique exit.
#[derive(Debug, Clone)]
pub(super) struct ParkedBlock {
    pub(super) reg: u32,
    pub(super) slot_word: u32,
}

/// Prologue/epilogue plan for one validated SESE hot-loop region `lo..=hi` with
/// unique post-exit target `exit`.
#[derive(Debug, Clone)]
pub(super) struct RegionPlan {
    /// Untouched 4-aligned blocks saved at `lo` and restored at `exit`.
    pub(super) parked: Vec<ParkedBlock>,
    /// `kept_rows` values loaded from the `R1` frame at `lo`: `(slot_word, reg, name)`.
    pub(super) kept_loads: Vec<(u32, u32, &'static str)>,
    /// Promoted URs loaded from the `R1` frame at `lo`: `(slot_word, reg, u)`.
    pub(super) ur_loads: Vec<(u32, u32, u32)>,
    /// Promoted URs written in `lo..=hi` and live at `exit`, stored back at `exit`: `(slot_word, reg, u)`.
    pub(super) ur_stores: Vec<(u32, u32, u32)>,
    /// Whether the region allocates any dead or parked program registers (so `lo` must drain scoreboards).
    pub(super) needs_entry_wait: bool,
}

/// Compact-mode overlays passed into `Ctx` / `translate_function`.
#[derive(Default)]
pub(super) struct CompactOverlay {
    /// Per-instruction `rows_at`: `(pc, rd) -> base_reg`.
    pub(super) region_rows_at: HashMap<(usize, u32), u32>,
    /// Per-instruction `kept_rows`: `(pc, name) -> reg`.
    pub(super) region_kept_rows: HashMap<(usize, &'static str), u32>,
    /// Per-instruction region `lane` register (for `load.also` inside SESE regions).
    pub(super) region_lane_at: HashMap<usize, u32>,
    /// Per-instruction region `scratch` base register (for `whole_rows` / `converted` inside SESE regions).
    pub(super) region_scratch_at: HashMap<usize, u32>,
    /// Frame word slots for `kept_rows` (and `"lane"` if needed) computed at `i == 0` into the `R1` frame.
    pub(super) kept_frame_slots: HashMap<&'static str, u32>,
    /// Per-instruction promoted UR map: `(pc, u) -> reg`.
    pub(super) region_ur_map: HashMap<(usize, u32), u32>,
    /// Per-instruction borrowed predicate save register: `(pc, save_slot_k) -> reg`.
    pub(super) save_reg_at: HashMap<(usize, u32), u32>,
    /// `(i0, save_slot_k)` entries outside SESE regions whose `P2R` must emit `WAIT(63)`.
    pub(super) save_needs_wait: HashSet<(usize, u32)>,
    /// SESE regions indexed by `entry` (`lo`).
    pub(super) regions_by_entry: HashMap<usize, usize>,
    /// SESE regions indexed by `exit`.
    pub(super) regions_by_exit: HashMap<usize, Vec<usize>>,
    /// All SESE region plans.
    pub(super) regions: Vec<RegionPlan>,
    /// All source instruction indices strictly inside validated SESE regions (`lo..=hi`).
    pub(super) in_sese_region: HashSet<usize>,
}

/// Result of `plan_compact`: the overlay plus the reduced resources that still need
/// permanent placement above `base`.
pub(super) struct CompactPlan {
    pub(super) overlay: CompactOverlay,
    /// Unhomed URs that still need permanent registers above `base`.
    pub(super) kept_uniform: Vec<u32>,
    pub(super) kept_pairs: Vec<u32>,
    /// Any `rows_at` entries not covered by a SESE region.
    pub(super) remaining_rows: BTreeMap<u32, u32>,
    /// Any `kept_rows` names not stored in the `R1` frame.
    pub(super) remaining_row_kept: Vec<&'static str>,
    /// Remaining permanent predicate save slots (`0` when all runs were borrowed).
    pub(super) remaining_saves: u32,
    /// Remaining permanent held-predicate registers (`0` when stored in `predicate_slots`).
    pub(super) remaining_held: Vec<u32>,
    /// Remaining permanent scratch register count above `base`.
    pub(super) remaining_scratch: u32,
    /// Whether `lane` can be omitted from permanent placement (only needed at `i == 0` / in regions).
    pub(super) omit_lane: bool,
}

fn pool_need_at(fd: &FuncData, i: usize) -> u32 {
    let d = &fd.src[i];
    if d.name.starts_with("imad_hi__")
        || d.name.starts_with("imad_hi_x__")
        || d.mnemonic == "I2IP"
        || (STRIDED.contains(&d.name) && d.op_or(crate::generated::fields::OP_STRIDE, 0) != 0)
    {
        return 2;
    }
    if d.mnemonic == "I2I"
        || d.name == "ur2up__Imm"
        || (d.name == "f2fp__RRR" && d.op_or(OP_RA, 255) != 255)
        || (d.name == "mufu__RRR_RR" && d.op_or(crate::generated::fields::OP_MUFUOP, 0) == 9)
    {
        return 1;
    }
    if UNIFORM_ADDRESS.iter().any(|(pr, _)| d.name.starts_with(pr)) && d.op_or(OP_RA, 255) != 255 {
        return 1;
    }
    0
}

/// On-demand register allocator inside one SESE region: prefers already-dead registers,
/// and only parks 4-aligned untouched program blocks when needed.
struct RegionAlloc {
    top: u32,
    avail: RegSet,
    used_regs: RegSet,
    untouched_4blks: Vec<u32>,
    parked_regs: Vec<u32>,
}

impl RegionAlloc {
    fn open_parked(&mut self, r: u32) {
        if let Some(pos) = self.untouched_4blks.iter().position(|&x| x == r) {
            self.untouched_4blks.remove(pos);
            self.parked_regs.push(r);
            for k in 0..4 {
                if !regset_test(&self.used_regs, r + k) {
                    regset_set(&mut self.avail, r + k);
                }
            }
        }
    }

    fn block_free_or_untouched(&self, r: u32) -> bool {
        if r < 4 || r + 4 > self.top + 1 {
            return false;
        }
        if (0..4).any(|k| regset_test(&self.used_regs, r + k)) {
            return false;
        }
        let all_avail = (0..4).all(|k| regset_test(&self.avail, r + k));
        all_avail || self.untouched_4blks.contains(&r)
    }

    fn alloc(&mut self, width: u32, align: u32) -> Option<u32> {
        if let Some(r) = alloc_from_holes(&mut self.avail, self.top + 1, width, align) {
            for k in 0..width {
                regset_set(&mut self.used_regs, r + k);
            }
            return Some(r);
        }
        if width > 4 {
            // Need two adjacent 4-aligned blocks (r, r + 4) to fit width in 5..=8.
            let mut candidates: Vec<u32> = self.untouched_4blks.clone();
            for &r in &self.untouched_4blks {
                if r >= 8 {
                    candidates.push(r - 4);
                }
            }
            candidates.sort_unstable();
            candidates.dedup();
            for r in candidates {
                if self.block_free_or_untouched(r) && self.block_free_or_untouched(r + 4) {
                    if !(0..4).all(|k| regset_test(&self.avail, r + k)) {
                        self.open_parked(r);
                    }
                    if !(0..4).all(|k| regset_test(&self.avail, r + 4 + k)) {
                        self.open_parked(r + 4);
                    }
                    if let Some(got) = alloc_from_holes(&mut self.avail, self.top + 1, width, align) {
                        for k in 0..width {
                            regset_set(&mut self.used_regs, got + k);
                        }
                        return Some(got);
                    }
                }
            }
            return None;
        }
        // width <= 4: open one untouched 4-block and allocate from it (leftovers stay in `avail`).
        let pick = self
            .untouched_4blks
            .iter()
            .copied()
            .find(|&r| (0..4).all(|k| !regset_test(&self.used_regs, r + k)))?;
        self.open_parked(pick);
        let r = alloc_from_holes(&mut self.avail, self.top + 1, width, align)?;
        for k in 0..width {
            regset_set(&mut self.used_regs, r + k);
        }
        Some(r)
    }
}

/// Build a compact occupancy-recovery plan for a single standalone function, or `None`
/// if preconditions are not met.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_compact(
    fd: &FuncData,
    predicates: &Predicates,
    plan: Option<&Plan>,
    borrow: &mut Borrowed,
    target_regs: u32,
    effective_scratch_need: u32,
    scratch_align: u32,
    has_product_non_pair: bool,
    base_rows: &BTreeMap<u32, u32>,
    base_row_kept: &[&'static str],
) -> Option<CompactPlan> {
    let n = fd.src.len();
    if n < 2 || !borrow.r1_fixed || fd.entered_inside {
        return None;
    }
    let entry_sets_r1 =
        stack_top(&fd.src[0]) && fd.src[0].writes == [(LETTER_R, 1)] && crate::pairing::unguarded(&fd.src[0]);
    if !entry_sets_r1 || fd.src[1..].iter().any(stack_top) {
        return None;
    }
    if fd.src.iter().any(|d| d.name.starts_with("call_abs")) {
        return None;
    }

    let ent = entries(fd);
    let flow = crate::pairing::Flow::new(&fd.src, &fd.tables, &ent);
    if !flow.known {
        return None;
    }
    let mut preds_flow: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut call_targets: HashSet<usize> = HashSet::new();
    for i in 0..n {
        for &s in &flow.succ[i] {
            preds_flow[s].push(i);
        }
        if flow.kind[i] == "call"
            && let Some(t) = flow.named[i]
        {
            call_targets.insert(t);
        }
    }

    // 1. Discover and validate disjoint SESE matrix regions.
    struct RawRegion {
        lo: usize,
        hi: usize,
        exit: usize,
        rds: BTreeSet<u32>,
        row_alive: BTreeMap<u32, Vec<bool>>,
    }
    let mut raw_regions: Vec<RawRegion> = Vec::new();
    if let Some(p) = plan
        && (!p.loads.is_empty() || !p.reg_a_packs.is_empty())
    {
        let mut per_rd_alive: BTreeMap<u32, Vec<bool>> = BTreeMap::new();
        let mut any_row_active = vec![false; n];
        let mut rds_at: Vec<Vec<u32>> = vec![Vec::new(); n];
        for (&rd, &layout) in &p.layouts {
            let mut r_reads = vec![false; n];
            let mut r_kills = vec![false; n];
            let mut r_defs = vec![false; n];
            for (&i, s) in &p.sites {
                for &(srd, q_idx) in &[(s.ra, s.a), (s.rb, s.p)] {
                    if srd == rd {
                        let reads_extra = match layout {
                            RowLayout::Half2 | RowLayout::Pair4Half => s.half == 1,
                            RowLayout::Pair4 => q_idx != 0,
                            RowLayout::Copy4 | RowLayout::Copy8 => true,
                        };
                        if reads_extra {
                            r_reads[i] = true;
                        }
                    }
                }
            }
            for (&m, ce) in &p.copies {
                if ce.src_rd == rd {
                    r_reads[m] = true;
                }
                if ce.dst_rd == rd {
                    r_defs[m] = true;
                }
            }
            for (&j, le) in &p.loads {
                if le.rd == rd {
                    r_kills[j] = true;
                    r_defs[j] = true;
                }
            }
            for (&pk, &ra) in &p.reg_a_packs {
                if ra == rd {
                    r_kills[pk] = true;
                    r_defs[pk] = true;
                }
            }
            let mut out_l = vec![false; n];
            let mut ch = true;
            while ch {
                ch = false;
                for i in (0..n).rev() {
                    let nw = flow.succ[i]
                        .iter()
                        .any(|&t| r_reads[t] || (out_l[t] && !r_kills[t]));
                    if nw != out_l[i] {
                        out_l[i] = nw;
                        ch = true;
                    }
                }
            }
            let mut act = vec![false; n];
            for i in 0..n {
                if r_reads[i] || r_defs[i] || out_l[i] {
                    act[i] = true;
                    any_row_active[i] = true;
                    rds_at[i].push(rd);
                }
            }
            per_rd_alive.insert(rd, act);
        }
        // Also keep any paired site whose `q == 0` / `half == 0` reads `rd` directly inside
        // its region so `half_row` lookup and `all_matrix_in_regions` always see every site.
        for (&i, s) in &p.sites {
            any_row_active[i] = true;
            if p.layouts.contains_key(&s.ra) && !rds_at[i].contains(&s.ra) {
                rds_at[i].push(s.ra);
            }
            if p.layouts.contains_key(&s.rb) && !rds_at[i].contains(&s.rb) {
                rds_at[i].push(s.rb);
            }
        }
        for (&m, ce) in &p.copies {
            any_row_active[m] = true;
            for rd in [ce.src_rd, ce.dst_rd] {
                if p.layouts.contains_key(&rd) && !rds_at[m].contains(&rd) {
                    rds_at[m].push(rd);
                }
            }
        }

        let mut visited = vec![false; n];
        for start in 0..n {
            if !any_row_active[start] || visited[start] {
                continue;
            }
            let mut comp = BTreeSet::new();
            let mut q = vec![start];
            while let Some(u) = q.pop() {
                if !visited[u] && any_row_active[u] {
                    visited[u] = true;
                    comp.insert(u);
                    for &v in flow.succ[u].iter().chain(&preds_flow[u]) {
                        if any_row_active[v] && !visited[v] {
                            q.push(v);
                        }
                    }
                }
            }
            let lo = *comp.iter().next().unwrap();
            let hi = *comp.iter().next_back().unwrap();
            if lo == 0 || hi + 1 >= n {
                continue;
            }
            // Strict SESE checks over closed interval `lo..=hi`.
            let mut in_targets = BTreeSet::new();
            let mut out_targets = BTreeSet::new();
            let mut bad_region = false;
            let Some(d0) = borrow.depth[lo] else {
                continue;
            };
            if d0 % 16 != 0 {
                continue;
            }
            let mut rds = BTreeSet::new();
            for i in lo..=hi {
                if borrow.depth[i] != Some(d0)
                    || flow.kind[i] == "call"
                    || matches!(fd.src[i].mnemonic, "RET" | "EXIT")
                {
                    bad_region = true;
                    break;
                }
                for &rd in &rds_at[i] {
                    rds.insert(rd);
                }
                for &pr in &preds_flow[i] {
                    if pr < lo || pr > hi {
                        in_targets.insert(i);
                    }
                }
                for &su in &flow.succ[i] {
                    if su < lo || su > hi {
                        out_targets.insert(su);
                    }
                }
            }
            if bad_region || in_targets.len() != 1 || !in_targets.contains(&lo) || out_targets.len() != 1 {
                continue;
            }
            // No internal back-edge into `lo` (entry prologue must execute once per region entry).
            if preds_flow[lo].iter().any(|&pr| pr >= lo && pr <= hi) {
                continue;
            }
            let exit = *out_targets.iter().next().unwrap();
            if exit == 0
                || call_targets.contains(&exit)
                || borrow.depth[exit] != Some(d0)
                || preds_flow[exit].iter().any(|&pr| pr < lo || pr > hi)
            {
                continue;
            }
            let mut region_alive = BTreeMap::new();
            for &rd in &rds {
                region_alive.insert(rd, per_rd_alive[&rd].clone());
            }
            raw_regions.push(RawRegion {
                lo,
                hi,
                exit,
                rds,
                row_alive: region_alive,
            });
        }
        raw_regions.sort_by_key(|r| r.lo);
        // Ensure strictly disjoint intervals (discard any overlapping pair conservatively).
        let mut disjoint: Vec<RawRegion> = Vec::new();
        for r in raw_regions {
            if disjoint.last().is_some_and(|prev| prev.hi >= r.lo || prev.exit > r.lo) {
                continue;
            }
            disjoint.push(r);
        }
        raw_regions = disjoint;
    }

    let mut in_region_id: Vec<Option<usize>> = vec![None; n];
    for (rid, r) in raw_regions.iter().enumerate() {
        for i in r.lo..=r.hi {
            in_region_id[i] = Some(rid);
        }
    }

    // Detect short backward-branch loops for UR hotness ranking.
    let mut in_hot_loop = vec![false; n];
    for i in 0..n {
        for &s in &flow.succ[i] {
            if s <= i && i - s < 300 {
                for k in s..=i {
                    in_hot_loop[k] = true;
                }
            }
        }
    }

    // 2. Decide which unhomed URs stay above `base` vs go into `borrow.slots` (`R1` frame).
    let target_next_reg = target_regs.saturating_sub(2);
    let base = fd.highest + 1;
    let pairs_set: HashSet<u32> = borrow.unhomed_pairs.clone();

    // Check if all paired loads and sites lie inside validated SESE regions so `kept_rows`,
    // `rows_at`, `lane`, and region `scratch` can be handled entirely by the regions + R1 frame.
    let all_loads_in_regions = plan.is_some_and(|p| {
        (!p.loads.is_empty() || !p.reg_a_packs.is_empty())
            && p.loads.keys().all(|&i| in_region_id[i].is_some())
            && p.sites.keys().all(|&i| in_region_id[i].is_some())
            && p.copies.keys().all(|&i| in_region_id[i].is_some())
            && p.reg_a_packs.keys().all(|&i| in_region_id[i].is_some())
    });
    let all_matrix_in_regions = all_loads_in_regions
        && !has_product_non_pair
        && fd.ampere_scratch_need == 0
        && fd.src.iter().enumerate().all(|(i, d)| {
            !super::is_matrix(d.name) || in_region_id[i].is_some()
        });
    let frame_back_kept = all_loads_in_regions && !base_row_kept.is_empty();
    let region_scratch = all_matrix_in_regions && effective_scratch_need > 0;
    // Check if `i == 0` (`kept_for_rows_to_frame`) and every `converted()`/`commutes` site can get scratch
    // without reserving permanent scratch registers above `base`.
    let entry_scratch_r = if region_scratch && frame_back_kept {
        let mut blocked0 = regset_or(&borrow.busy[0], &borrow.taken[0]);
        blocked0 = regset_or(&blocked0, &borrow.never);
        let mut avail0 = regset_empty();
        for r in 2..=borrow.top {
            if !regset_test(&blocked0, r) {
                regset_set(&mut avail0, r);
            }
        }
        alloc_from_holes(&mut avail0, borrow.top + 1, 3, 1)
    } else {
        None
    };
    let all_conv_in_regions = plan.is_none_or(|p| {
        p.before
            .keys()
            .chain(p.after.keys())
            .chain(p.commutes.keys())
            .all(|&i| in_region_id[i].is_some())
    });
    let out_of_region_temp = fd.pool_need == 0
        && fd.src.iter().enumerate().any(|(i, d)| {
            in_region_id[i].is_none()
                && ((d.name == "f2fp__RRR" && d.op_or(OP_RA, 255) != 255)
                    || (d.name == "mufu__RRR_RR" && d.op_or(crate::generated::fields::OP_MUFUOP, 0) == 9))
        });
    let zero_perm_scratch = region_scratch
        && all_conv_in_regions
        && !out_of_region_temp
        && (!frame_back_kept || entry_scratch_r.is_some());
    let remaining_scratch = if zero_perm_scratch {
        0
    } else if region_scratch {
        if frame_back_kept { 3 } else { 2 }
    } else if frame_back_kept {
        effective_scratch_need.max(3)
    } else {
        effective_scratch_need
    };
    let need_lane_in_frame = frame_back_kept
        && all_matrix_in_regions
        && plan.is_some_and(|p| p.loads.values().any(|le| le.also));
    let omit_lane = all_matrix_in_regions && frame_back_kept;

    // Estimate scratch + permanent lane footprint above `base` to determine remaining UR register budget.
    let scratch_end = if remaining_scratch > 0 {
        let aligned = base.next_multiple_of(scratch_align.max(1));
        aligned + remaining_scratch
    } else {
        base
    };
    let lane_extra = if fd.needs_lane && !omit_lane { 1 } else { 0 };
    let mut ur_reg_budget = target_next_reg.saturating_sub(scratch_end + lane_extra);
    if !all_loads_in_regions {
        // Uncovered rows + kept_rows still need permanent registers above `base`.
        let rows_sum: u32 = base_rows.values().sum();
        let kept_sum = base_row_kept.len() as u32;
        ur_reg_budget = ur_reg_budget.saturating_sub(rows_sum + kept_sum);
    }

    // Rank unhomed UR units by touches OUTSIDE validated SESE regions per register!
    // Inside SESE regions, spilled URs are promoted to dead/parked registers (0 inner-loop spills),
    // so permanent registers above `base` give maximum speedup when assigned to URs heavily read
    // outside SESE regions (e.g. Softmax constants/pointers in outer KV-tile loops).
    let mut u_at_zero = 0u64;
    for &(l, u, _) in &fd.src[0].reads {
        if l == LETTER_U && u < 63 {
            u_at_zero |= 1u64 << u;
        }
    }
    for &(l, u) in &fd.src[0].writes {
        if l == LETTER_U && u < 63 {
            u_at_zero |= 1u64 << u;
        }
    }

    struct UrUnit {
        u: u32,
        width: u32,
        must_reg: bool,
        uncovered_hot: u32,
        outside_touches: u32,
        total_touches: u32,
    }
    let is_elided_write = |i: usize, d: &crate::decode::Decoded, x: u32| -> bool {
        let half = if d.name == "uldc_const__RCR"
            && x == d.op_or(crate::generated::fields::OP_URD, 63) + 1
        {
            1u8
        } else {
            0u8
        };
        borrow.remat_def_halves.get(&i).is_some_and(|&m| (m >> half) & 1 != 0)
    };
    let mut unhomed_units: Vec<UrUnit> = Vec::new();
    for &u in &fd.uniform {
        let is_homed = |x: u32| borrow.fully_homed.contains(&x) || borrow.homes.contains_key(&x);
        if is_homed(u) || (u > 0 && pairs_set.contains(&(u - 1)) && !is_homed(u - 1)) {
            continue;
        }
        let width = if pairs_set.contains(&u) && !is_homed(u + 1) {
            2
        } else {
            1
        };
        let mask = (1u64 << width) - 1;
        let must_reg = ((u_at_zero >> u) & mask) != 0;
        let mut uncovered_hot = 0u32;
        let mut outside_touches = 0u32;
        let mut total_touches = 0u32;
        for (i, d) in fd.src.iter().enumerate() {
            let touched = d.reads.iter().any(|&(l, x, _)| {
                l == LETTER_U
                    && x >= u
                    && x < u + width
                    && borrow.home_at(i, x).is_none()
                    && !borrow.remat_uses.contains_key(&(i, x))
            }) || d.writes.iter().any(|&(l, x)| {
                l == LETTER_U
                    && x >= u
                    && x < u + width
                    && borrow.home_at(i, x).is_none()
                    && !is_elided_write(i, d, x)
            });
            if touched {
                total_touches += 1;
                if in_region_id[i].is_none() {
                    outside_touches += 1;
                    if in_hot_loop[i] {
                        uncovered_hot += 1;
                    }
                }
            }
        }
        unhomed_units.push(UrUnit {
            u,
            width,
            must_reg,
            uncovered_hot,
            outside_touches,
            total_touches,
        });
    }
    unhomed_units.sort_by(|a, b| {
        let a_hot_density = a.uncovered_hot * 2 / a.width;
        let b_hot_density = b.uncovered_hot * 2 / b.width;
        let a_out_density = a.outside_touches * 2 / a.width;
        let b_out_density = b.outside_touches * 2 / b.width;
        b.must_reg
            .cmp(&a.must_reg)
            .then(b_hot_density.cmp(&a_hot_density))
            .then(b_out_density.cmp(&a_out_density))
            .then(b.total_touches.cmp(&a.total_touches))
            .then(a.u.cmp(&b.u))
    });

    // Account for 2-alignment pad when `scratch_end` is odd and pairs are placed above `base`.
    let pad_odd = scratch_end % 2;
    let regs_used = |n_pairs: u32, n_singles: u32| -> u32 {
        if n_pairs == 0 {
            n_singles
        } else {
            pad_odd + 2 * n_pairs + n_singles.saturating_sub(pad_odd)
        }
    };
    let mut kept_uniform: Vec<u32> = Vec::new();
    let mut kept_pairs: Vec<u32> = Vec::new();
    let mut n_kept_pairs = 0u32;
    let mut n_kept_singles = 0u32;
    let mut next_slot = 0u32;
    for unit in unhomed_units {
        let cand_p = n_kept_pairs + u32::from(unit.width == 2);
        let cand_s = n_kept_singles + u32::from(unit.width == 1);
        if unit.must_reg || regs_used(cand_p, cand_s) <= ur_reg_budget {
            n_kept_pairs = cand_p;
            n_kept_singles = cand_s;
            for k in 0..unit.width {
                kept_uniform.push(unit.u + k);
            }
            if unit.width == 2 {
                kept_pairs.push(unit.u);
            }
        } else {
            for k in 0..unit.width {
                borrow.slots.insert(unit.u + k, next_slot);
                next_slot += 1;
            }
        }
    }
    kept_uniform.sort_unstable();
    kept_pairs.sort_unstable();

    // 3. Put held uniform predicates in the R1 frame unless touched inside a SESE region.
    let mut remaining_held: Vec<u32> = Vec::new();
    for &q in &predicates.held_predicates {
        let in_sese = (0..n).any(|i| {
            in_region_id[i].is_some()
                && predicates
                    .held
                    .get(&i)
                    .is_some_and(|hs| hs.iter().any(|&(hq, _, _, _)| hq == q))
        });
        if in_sese {
            remaining_held.push(q);
        } else {
            borrow.predicate_slots.insert(q, next_slot);
            next_slot += 1;
        }
    }

    // 4. Put `kept_rows` (and `"lane"` if needed by `load.also`) in the R1 frame when all paired loads are covered.
    let mut overlay = CompactOverlay::default();
    for r in &raw_regions {
        for i in r.lo..=r.hi {
            overlay.in_sese_region.insert(i);
        }
    }
    if zero_perm_scratch
        && let Some(r0) = entry_scratch_r
    {
        overlay.region_scratch_at.insert(0, r0);
        let entry_is_target = ent.as_ref().is_some_and(|e| e.contains(&0));
        for k in 0..3 {
            regset_set(&mut borrow.taken[0], r0 + k);
            if entry_is_target {
                borrow.used.insert(r0 + k);
            }
        }
    }
    let remaining_row_kept: Vec<&'static str> = if frame_back_kept {
        if need_lane_in_frame {
            overlay.kept_frame_slots.insert("lane", next_slot);
            next_slot += 1;
        }
        for &name in ROW_KEPT {
            if base_row_kept.contains(&name) {
                overlay.kept_frame_slots.insert(name, next_slot);
                next_slot += 1;
            }
        }
        Vec::new()
    } else {
        base_row_kept.to_vec()
    };

    // 5. Allocate dead/parked registers inside each validated SESE region for:
    //    (a) `rows_at`, (b) promoted `borrow.slots` URs touched inside the region,
    //    (c) region `kept_rows`, and (d) region-contained `save_runs`.
    let mut covered_save_runs: HashSet<usize> = HashSet::new();
    let mut all_regions_ok = true;
    for (rid, reg) in raw_regions.iter().enumerate() {
        let (lo, hi, exit) = (reg.lo, reg.hi, reg.exit);
        let p = plan.unwrap();

        // Registers touched by `converted()` / `commutes` inside `lo..=hi` must never be treated as dead/untouched.
        let mut conv_regs = regset_empty();
        for i in lo..=hi {
            for &(r, _) in p.before.get(&i).into_iter().flatten().chain(p.after.get(&i).into_iter().flatten()) {
                if r < 255 {
                    regset_set(&mut conv_regs, r);
                }
            }
            if let Some(cm) = p.commutes.get(&i) {
                for &(_, sr) in &cm.scales {
                    if sr < 255 {
                        regset_set(&mut conv_regs, sr);
                    }
                }
            }
            if let Some(&ra) = p.reg_a_packs.get(&i) {
                for r in [ra, ra + 1] {
                    if r < 255 {
                        regset_set(&mut conv_regs, r);
                    }
                }
            }
        }

        let mut u_busy = conv_regs;
        let mut u_touch = conv_regs;
        for i in lo..=hi {
            u_busy = regset_or(&u_busy, &regset_or(&borrow.busy[i], &borrow.taken[i]));
            u_touch = regset_or(&u_touch, &regset_or(&borrow.touch[i], &borrow.taken[i]));
        }
        u_touch = regset_or(&u_touch, &borrow.never);
        u_busy = regset_or(&u_busy, &borrow.never);

        let mut dead_mask = regset_empty();
        for r in 2..=borrow.top {
            if !regset_test(&u_busy, r) {
                regset_set(&mut dead_mask, r);
            }
        }

        // If any instruction inside `lo..=hi` needs `pool`, reserve one even-aligned dead pair
        // (when available) so region allocation cannot starve `pool` inside the loop.
        let max_pool_in_region = (lo..=hi).map(|i| pool_need_at(fd, i)).max().unwrap_or(0);
        if max_pool_in_region > 0 {
            let mut min_other_free = u32::MAX;
            for i in lo..=hi {
                let need = pool_need_at(fd, i);
                if need == 0 {
                    continue;
                }
                let held = regset_or(&borrow.busy[i], &borrow.taken[i]);
                let other_free = (2..=borrow.top)
                    .filter(|&r| !regset_test(&held, r) && !regset_test(&dead_mask, r))
                    .count() as u32;
                min_other_free = min_other_free.min(other_free);
            }
            if min_other_free < max_pool_in_region + 2 {
                let _ = alloc_from_holes(&mut dead_mask, borrow.top + 1, max_pool_in_region.max(2), 2);
            }
        }

        let mut untouched_4blks = Vec::new();
        let mut r = 4u32;
        while r + 4 <= borrow.top + 1 {
            let all_untouched = (0..4).all(|k| !regset_test(&u_touch, r + k));
            let all_already_dead = (0..4).all(|k| regset_test(&dead_mask, r + k));
            if all_untouched && !all_already_dead {
                untouched_4blks.push(r);
            }
            r += 4;
        }

        let mut alloc = RegionAlloc {
            top: borrow.top,
            avail: dead_mask,
            used_regs: regset_empty(),
            untouched_4blks,
            parked_regs: Vec::new(),
        };

        // 5a. Local `rows_at` interference coloring within `lo..=hi`.
        let mut clash: BTreeMap<u32, BTreeSet<u32>> = reg.rds.iter().map(|&rd| (rd, BTreeSet::new())).collect();
        let mut writes_in: BTreeMap<u32, Vec<usize>> = reg.rds.iter().map(|&rd| (rd, Vec::new())).collect();
        for (&j, le) in &p.loads {
            if j >= lo && j <= hi && reg.rds.contains(&le.rd) {
                writes_in.get_mut(&le.rd).unwrap().push(j);
            }
        }
        for (&pk, &ra) in &p.reg_a_packs {
            if pk >= lo && pk <= hi && reg.rds.contains(&ra) {
                writes_in.get_mut(&ra).unwrap().push(pk);
            }
        }
        for (&m, ce) in &p.copies {
            if m >= lo && m <= hi && reg.rds.contains(&ce.dst_rd) {
                writes_in.get_mut(&ce.dst_rd).unwrap().push(m);
            }
        }
        for &a in &reg.rds {
            for &b in &reg.rds {
                if a != b && writes_in[&a].iter().any(|&j| reg.row_alive[&b][j]) {
                    clash.get_mut(&a).unwrap().insert(b);
                    clash.get_mut(&b).unwrap().insert(a);
                }
            }
        }
        let mut rd_order: Vec<u32> = reg.rds.iter().copied().collect();
        rd_order.sort_by(|a, b| {
            p.layouts[b]
                .regs()
                .cmp(&p.layouts[a].regs())
                .then(a.cmp(b))
        });
        let mut classes: Vec<Vec<u32>> = Vec::new();
        for rd in rd_order {
            if let Some(members) = classes
                .iter_mut()
                .find(|members| !clash[&rd].iter().any(|c| members.contains(c)))
            {
                members.push(rd);
            } else {
                classes.push(vec![rd]);
            }
        }
        for members in &classes {
            let max_width = members.iter().map(|rd| p.layouts[rd].regs()).max().unwrap_or(4);
            let needs_align4 = members
                .iter()
                .any(|rd| matches!(p.layouts[rd], RowLayout::Pair4 | RowLayout::Copy4 | RowLayout::Copy8));
            let align = if needs_align4 { 4 } else { 2 };
            let Some(base_r) = alloc.alloc(max_width, align) else {
                all_regions_ok = false;
                break;
            };
            for &rd in members {
                for i in lo..=hi {
                    if p.loads.get(&i).is_some_and(|le| le.rd == rd)
                        || p.sites.get(&i).is_some_and(|s| s.ra == rd || s.rb == rd)
                        || p.copies.get(&i).is_some_and(|ce| ce.src_rd == rd || ce.dst_rd == rd)
                        || p.reg_a_packs.get(&i) == Some(&rd)
                    {
                        overlay.region_rows_at.insert((i, rd), base_r);
                    }
                }
            }
        }
        if !all_regions_ok {
            break;
        }

        // 5b0. Region scratch block (for `whole_rows`, `load.also`, `reg_a_packs`, `commutes`, and `converted()`).
        if region_scratch {
            let mut reg_need = 2u32;
            for i in lo..=hi {
                if p.commutes.contains_key(&i) {
                    reg_need = reg_need.max(4);
                }
                if let Some(le) = p.loads.get(&i) {
                    let d = &fd.src[i];
                    let wr = match le.role {
                        LoadRole::A | LoadRole::B | LoadRole::B2 => 2,
                        LoadRole::BT | LoadRole::BT2 => {
                            let has_u = d.name == "ldsm__URsIR"
                                && d.op_or(crate::generated::fields::OP_RA_URB, 63) != 63;
                            let q_cnt = if matches!(le.role, LoadRole::BT2) {
                                2
                            } else {
                                le.count / 2
                            };
                            if q_cnt <= 1 {
                                if has_u { 4 } else { 2 }
                            } else if has_u {
                                6
                            } else {
                                4
                            }
                        }
                    };
                    reg_need = reg_need.max(wr);
                    if le.also {
                        reg_need = reg_need.max(super::parse::ldsm_scratch_need(d));
                    }
                }
            }
            let Some(s_r) = alloc.alloc(reg_need, scratch_align.max(2)) else {
                all_regions_ok = false;
                break;
            };
            for i in lo..=hi {
                overlay.region_scratch_at.insert(i, s_r);
            }
        }

        // 5b. Promote all `borrow.slots` URs touched inside `lo..=hi` into region dead/parked regs!
        let is_elided_reg_write = |i: usize, x: u32| -> bool {
            let d = &fd.src[i];
            let half = if d.name == "uldc_const__RCR"
                && x == d.op_or(crate::generated::fields::OP_URD, 63) + 1
            {
                1u8
            } else {
                0u8
            };
            borrow.remat_def_halves.get(&i).is_some_and(|&m| (m >> half) & 1 != 0)
        };
        let mut touched_slots: BTreeSet<u32> = BTreeSet::new();
        let mut written_slots: HashSet<u32> = HashSet::new();
        for i in lo..=hi {
            for &(l, u, _) in &fd.src[i].reads {
                if l == LETTER_U
                    && borrow.slots.contains_key(&u)
                    && borrow.home_at(i, u).is_none()
                    && !borrow.remat_uses.contains_key(&(i, u))
                {
                    touched_slots.insert(u);
                }
            }
            for &(l, u) in &fd.src[i].writes {
                if l == LETTER_U
                    && borrow.slots.contains_key(&u)
                    && borrow.home_at(i, u).is_none()
                    && !is_elided_reg_write(i, u)
                {
                    touched_slots.insert(u);
                    written_slots.insert(u);
                }
            }
        }
        // Promote whole units (2-aligned pairs together, then singles).
        let mut promo_units: Vec<(u32, u32)> = Vec::new();
        let mut seen_u: HashSet<u32> = HashSet::new();
        for &u in &touched_slots {
            let base_u = if u > 0 && pairs_set.contains(&(u - 1)) {
                u - 1
            } else {
                u
            };
            if seen_u.insert(base_u) {
                let width = if pairs_set.contains(&base_u) { 2 } else { 1 };
                promo_units.push((base_u, width));
            }
        }
        promo_units.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));

        let mut ur_loads: Vec<(u32, u32, u32)> = Vec::new();
        let mut ur_stores: Vec<(u32, u32, u32)> = Vec::new();
        for (u, width) in promo_units {
            let Some(r) = alloc.alloc(width, width) else {
                all_regions_ok = false;
                break;
            };
            for k in 0..width {
                let uk = u + k;
                let rk = r + k;
                let Some(&slot_w) = borrow.slots.get(&uk) else {
                    continue;
                };
                for i in lo..=hi {
                    if borrow.home_at(i, uk).is_none()
                        && !borrow.remat_uses.contains_key(&(i, uk))
                        && !is_elided_reg_write(i, uk)
                    {
                        overlay.region_ur_map.insert((i, uk), rk);
                    }
                }
                if (borrow.live_in_u[lo] >> uk) & 1 != 0 && borrow.home_at(lo, uk).is_none() {
                    ur_loads.push((slot_w, rk, uk));
                }
                if written_slots.contains(&uk)
                    && (borrow.live_in_u[exit] >> uk) & 1 != 0
                    && borrow.home_at(exit, uk).is_none()
                {
                    ur_stores.push((slot_w, rk, uk));
                }
            }
        }
        if !all_regions_ok {
            break;
        }

        // 5c. Region-cached `kept_rows` (including `"pi"`/`"inv"`/`"kRA"`/`"kB_s2"`/...) inside `lo..=hi`.
        let mut kept_loads: Vec<(u32, u32, &'static str)> = Vec::new();
        if frame_back_kept {
            let mut needed_kept: BTreeSet<&'static str> = BTreeSet::new();
            let mut needs_lane_here = false;
            for i in lo..=hi {
                if let Some(le) = p.loads.get(&i) {
                    if le.also {
                        needs_lane_here = true;
                    }
                    match le.role {
                        LoadRole::A => {
                            needed_kept.insert("kA");
                            if le.count == 4 {
                                needed_kept.insert("kA2");
                            }
                        }
                        LoadRole::B => {
                            needed_kept.insert("kB");
                            if le.count == 4 {
                                needed_kept.insert("kB2");
                            }
                        }
                        LoadRole::BT => {
                            needed_kept.insert("kBT");
                            needed_kept.insert("cB");
                        }
                        LoadRole::B2 => {
                            needed_kept.insert("kB_s2");
                            needed_kept.insert("kB2_s2");
                        }
                        LoadRole::BT2 => {
                            needed_kept.insert("kBT_s2");
                            needed_kept.insert("cB");
                        }
                    }
                }
                if p.reg_a_packs.contains_key(&i) {
                    needed_kept.insert("kRA");
                }
                if p.commutes.get(&i).is_some_and(|cm| !cm.scales.is_empty()) {
                    needed_kept.insert("pi");
                }
                for &(_, to) in p.before.get(&i).into_iter().flatten().chain(p.after.get(&i).into_iter().flatten()) {
                    needed_kept.insert(if to == crate::pairing::State::Q { "pi" } else { "inv" });
                }
            }
            if needs_lane_here
                && let Some(&slot_w) = overlay.kept_frame_slots.get("lane")
            {
                let Some(lr) = alloc.alloc(1, 1) else {
                    all_regions_ok = false;
                    break;
                };
                kept_loads.push((slot_w, lr, "lane"));
                for i in lo..=hi {
                    overlay.region_lane_at.insert(i, lr);
                }
            }
            for &name in ROW_KEPT {
                if !needed_kept.contains(name) {
                    continue;
                }
                let Some(&slot_w) = overlay.kept_frame_slots.get(name) else {
                    continue;
                };
                let Some(r) = alloc.alloc(1, 1) else {
                    all_regions_ok = false;
                    break;
                };
                kept_loads.push((slot_w, r, name));
                for i in lo..=hi {
                    overlay.region_kept_rows.insert((i, name), r);
                }
            }
            if !all_regions_ok {
                break;
            }
        }

        // 5d. Predicate save runs strictly contained inside `lo..=hi`.
        let mut region_save_slot_reg: HashMap<u32, u32> = HashMap::new();
        for (run_idx, &(i0, i1, k)) in predicates.save_runs.iter().enumerate() {
            if i0 >= lo && i1 <= hi {
                let r = if let Some(&existing) = region_save_slot_reg.get(&k) {
                    existing
                } else {
                    let Some(fresh) = alloc.alloc(1, 1) else {
                        all_regions_ok = false;
                        break;
                    };
                    region_save_slot_reg.insert(k, fresh);
                    fresh
                };
                overlay.save_reg_at.insert((i0, k), r);
                overlay.save_reg_at.insert((i1, k), r);
                covered_save_runs.insert(run_idx);
            }
        }
        if !all_regions_ok {
            break;
        }

        // Commit all used and parked registers of this region into `borrow.taken[lo..=hi]` & `borrow.used`.
        let mut region_taken = alloc.used_regs;
        for &pr in &alloc.parked_regs {
            for k in 0..4 {
                regset_set(&mut region_taken, pr + k);
            }
        }
        let needs_entry_wait = region_taken != regset_empty();
        for r in 2..=borrow.top {
            if regset_test(&region_taken, r) {
                borrow.used.insert(r);
                for i in lo..=hi {
                    regset_set(&mut borrow.taken[i], r);
                }
            }
        }

        let parked: Vec<ParkedBlock> = alloc
            .parked_regs
            .into_iter()
            .map(|reg| ParkedBlock { reg, slot_word: 0 })
            .collect();
        overlay.regions_by_entry.insert(lo, rid);
        overlay.regions_by_exit.entry(exit).or_default().push(rid);
        overlay.regions.push(RegionPlan {
            parked,
            kept_loads,
            ur_loads,
            ur_stores,
            needs_entry_wait,
        });
    }
    if !all_regions_ok {
        return None;
    }

    // 6. Borrow outside-region predicate save runs via `borrow.kept`.
    let mut all_saves_borrowed = true;
    for (run_idx, &(i0, i1, k)) in predicates.save_runs.iter().enumerate() {
        if covered_save_runs.contains(&run_idx) {
            continue;
        }
        let span: Vec<usize> = (i0..=i1).collect();
        if let Some(r) = borrow.kept(&span) {
            overlay.save_reg_at.insert((i0, k), r);
            overlay.save_reg_at.insert((i1, k), r);
            overlay.save_needs_wait.insert((i0, k));
        } else {
            all_saves_borrowed = false;
            break;
        }
    }
    let remaining_saves = if all_saves_borrowed {
        0
    } else {
        overlay.save_reg_at.clear();
        overlay.save_needs_wait.clear();
        predicates.save_slots
    };

    // 7. Assign 16-byte-aligned frame slots for parked 4-blocks (shared across disjoint regions).
    let park_base = next_slot.next_multiple_of(4);
    let mut max_parked = 0u32;
    for r in &mut overlay.regions {
        for (idx, blk) in r.parked.iter_mut().enumerate() {
            blk.slot_word = park_base + 4 * idx as u32;
        }
        max_parked = max_parked.max(r.parked.len() as u32);
    }
    let total_words = if max_parked > 0 {
        park_base + 4 * max_parked
    } else {
        next_slot
    };
    borrow.frame_bytes = (4 * total_words + 15) & !15;
    borrow.from_r1 = true;

    let remaining_rows = if all_loads_in_regions {
        BTreeMap::new()
    } else {
        base_rows.clone()
    };

    Some(CompactPlan {
        overlay,
        kept_uniform,
        kept_pairs,
        remaining_rows,
        remaining_row_kept,
        remaining_saves,
        remaining_held,
        remaining_scratch,
        omit_lane,
    })
}
