//! Cubin-level translation: parse the ELF, group functions by call edges, translate
//! each group, rewrite attributes and relocations, and re-tag for sm_70.

use std::collections::{HashMap, HashSet};

use crate::assemble;
use crate::decode::{Decoder, LETTER_P, LETTER_R};
use crate::elf::Elf;
use crate::generated::fields::{OP_RA, OP_RA_URB, OP_RB, OP_RC, OP_RD};
use crate::generated::special::*;

use super::attributes::{check_attributes, find_exits, rewrite_attributes, strip_attributes, strip_attrs_by_kind};
use super::borrowed::Borrowed;
use super::context::{Predicates, entries, stand_ins};
use super::function::{follow, translate_function_with_options};
use super::liveness::{UrSlot, color_uniforms, compute_liveness};
use super::parse::{
    FuncData, hmma_scratch_need, imma_scratch_need, ldsm_scratch_need, movm_scratch_need, parse_function,
    placement_with_holes, tables_of,
};
use super::{
    FunctionReport, LifeEntry, MapEntry, Options, Refused, Relocation, STAY, TRAP, TransResult, TranslateResult,
    regset_empty, regset_set, regset_test, with_stall,
};

/// The words a top-addressed frame keeps for the registers room-making may put away at once.
const TOP_FRAME_ROOM: u32 = 16;

/// Translate an sm_75 or supported sm_80 cubin to sm_70.
pub fn translate(data: &[u8], want_map: bool) -> Result<TranslateResult, String> {
    translate_with_options(data, want_map, &Options::default())
}

/// Translate an sm_75 or supported sm_80 cubin to sm_70 with the given options.
pub fn translate_with_options(data: &[u8], want_map: bool, opts: &Options) -> Result<TranslateResult, String> {
    let mut dec75 = Decoder::new(75);
    let mut dec70 = Decoder::new(70);
    let mut e = Elf::parse(data)?;
    let arch = super::ampere::source(&e.header, opts.ampere_extended)?;
    let symbols = e.symbols()?;

    let texts: Vec<usize> = e
        .sections
        .iter()
        .enumerate()
        .filter(|(_, s)| s.name.starts_with(".text.") && s.stype == 1)
        .map(|(i, _)| i)
        .collect();
    for (k, &si) in texts.iter().enumerate() {
        if texts[..k]
            .iter()
            .any(|&other| e.sections[other].name == e.sections[si].name)
        {
            return Err("two sections of code with the same name".into());
        }
    }

    // Union-find for call groups
    let mut group: HashMap<usize, usize> = texts.iter().map(|&i| (i, i)).collect();
    fn find(group: &mut HashMap<usize, usize>, mut x: usize) -> usize {
        while group[&x] != x {
            x = group[&x];
        }
        x
    }
    let by_symbol: HashMap<usize, usize> = symbols
        .iter()
        .enumerate()
        .filter(|(_, sym)| group.contains_key(&(sym.shndx as usize)))
        .map(|(i, sym)| (i, sym.shndx as usize))
        .collect();

    // Relocations: the driver, or a linker, writes addresses into the instructions and the data
    // they name once it knows them. Those on code are kept by the function they are on (`follow`);
    // the functions whose code one names, and the functions that hold such a one, are noted: the
    // place it names moves with the translation, and nothing here carries it over. (Those of the
    // debug sections are for a debugger.)
    let mut relocations: HashMap<usize, Vec<Relocation>> = HashMap::new();
    let (mut holders, mut named) = (HashSet::new(), HashSet::new());
    let mut edges: Vec<(usize, usize)> = Vec::new();
    for (section, s) in e.sections.iter().enumerate() {
        let on = s.info as usize;
        if (s.stype != 4 && s.stype != 9) || on >= e.sections.len() {
            continue;
        }
        if e.sections[on].name.starts_with(".debug") || e.sections[on].name.starts_with(".nv_debug") {
            continue;
        }
        let step = if s.stype == 4 { 24 } else { 16 };
        for at in (0..s.data.len().saturating_sub(step - 1)).step_by(step) {
            let offset = u64::from_le_bytes(s.data[at..at + 8].try_into().unwrap());
            let info = u64::from_le_bytes(s.data[at + 8..at + 16].try_into().unwrap());
            let kind = info as u32;
            let sym_opt = symbols.get((info >> 32) as usize);
            let names = sym_opt
                .map(|sym| sym.shndx as usize)
                .filter(|place| group.contains_key(place));
            let sym_val = sym_opt.map_or(0, |sym| sym.value);
            let addend = if s.stype == 4 {
                i64::from_le_bytes(s.data[at + 16..at + 24].try_into().unwrap())
            } else {
                0
            };
            // Safe code-targeting relocations emitted by nvlink/nvcc for sm_75+ device calls:
            // 1) `CALL.ABS` (`R_CUDA_ABS47_34` = 58) targeting a function entry point (`sym.value == 0`, `addend == 0`):
            //    offset 0 of a translated function never moves relative to its section start.
            // 2) Return-PC immediate loads (`R_CUDA_ABS32_LO_32` / `HI_32` = 56 / 57) in `SHT_RELA` targeting
            //    an aligned instruction offset inside the same function (`place == on`, `sym.value == 0`, `addend > 0`):
            //    `tr.new_of` remaps `r_addend` to the exact translated byte offset.
            let is_entry_call = group.contains_key(&on)
                && names.is_some()
                && kind == 58
                && sym_val == 0
                && addend == 0;
            let self_addend = if group.contains_key(&on)
                && names == Some(on)
                && s.stype == 4
                && super::HALVES.contains(&kind)
                && sym_val == 0
                && addend > 0
                && (addend as u64).is_multiple_of(16)
            {
                Some(addend as u64)
            } else {
                None
            };
            let safe_code_reloc = is_entry_call || self_addend.is_some();
            if group.contains_key(&on) {
                relocations.entry(on).or_default().push(Relocation {
                    section,
                    at,
                    offset,
                    kind,
                    self_addend,
                });
                if names.is_some() && !safe_code_reloc {
                    holders.insert(on);
                }
                if is_entry_call
                    && let Some(place) = names
                    && place != on
                {
                    edges.push((on, place));
                }
            }
            if let Some(place) = names
                && !safe_code_reloc
            {
                named.insert(place);
            }
        }
    }

    // Edges from .nv.callgraph
    if let Some(gi) = e.section(".nv.callgraph") {
        let gdata = &e.sections[gi].data;
        let mut at = 0;
        while at + 8 <= gdata.len() {
            let a = u32::from_le_bytes(gdata[at..at + 4].try_into().unwrap()) as usize;
            let b = i32::from_le_bytes(gdata[at + 4..at + 8].try_into().unwrap());
            if b >= 0
                && let (Some(&sa), Some(&sb)) = (by_symbol.get(&a), by_symbol.get(&(b as usize)))
            {
                edges.push((sa, sb));
            }
            at += 8;
        }
    }
    // Edges from .nv.info.* attribute 0x0f
    for si in 0..e.sections.len() {
        if !e.sections[si].name.starts_with(".nv.info.") {
            continue;
        }
        let fn_name = e.sections[si].name[".nv.info.".len()..].to_string();
        let text_idx = match e.section(&format!(".text.{}", fn_name)) {
            Some(i) => i,
            None => continue,
        };
        let sdata = e.sections[si].data.clone();
        let mut pos = 0;
        while pos + 4 <= sdata.len() {
            let fmt = sdata[pos];
            let attr = sdata[pos + 1];
            let val = u16::from_le_bytes(sdata[pos + 2..pos + 4].try_into().unwrap()) as usize;
            if fmt == 4 && attr == 0x0f {
                let mut at = pos + 4;
                while at + 4 <= (pos + 4 + val).min(sdata.len()) {
                    let callee = u32::from_le_bytes(sdata[at..at + 4].try_into().unwrap()) as usize;
                    if let Some(&cs) = by_symbol.get(&callee) {
                        edges.push((text_idx, cs));
                    }
                    at += 4;
                }
            }
            pos += if fmt == 4 { 4 + val } else { 4 };
        }
    }
    for &(a, b) in &edges {
        let fa = find(&mut group, a);
        let fb = find(&mut group, b);
        if fa != fb {
            group.insert(fa, fb);
        }
    }
    let only_root: Option<usize> = opts.only_kernel.as_ref().and_then(|kname| {
        let target_sec = format!(".text.{kname}");
        texts
            .iter()
            .copied()
            .find(|&si| e.sections[si].name == target_sec)
            .map(|si| find(&mut group, si))
    });

    // Parse each function (parallelized across `opts.threads` when multiple sections exist).
    let before: Vec<usize> = texts.iter().map(|&si| e.sections[si].data.len() / 16).collect();
    let parse_one = |si: usize, dec75: &mut Decoder| -> (usize, String, Result<FuncData, Refused>) {
        let name = e.sections[si].name[".text.".len()..].to_string();
        if let Some(ref kname) = opts.only_kernel {
            let mut root = si;
            while group[&root] != root {
                root = group[&root];
            }
            if only_root != Some(root) {
                return (si, name, Err(Refused(format!("skipped (only_kernel={kname})"))));
            }
        }
        let registers = e.sections[si].info >> 24;
        let tables = match e.section(&format!(".nv.info.{}", name)) {
            Some(ii) => tables_of(&e.sections[ii].data),
            None => Ok(Vec::new()),
        };
        let parsed = tables.and_then(|tables| {
            let code = &e.sections[si].data;
            if arch == 75 {
                return parse_function(dec75, &name, code, registers, tables);
            }
            let mut helpers_list: Vec<(usize, u64, u64, u8, u8)> = symbols
                .iter()
                .enumerate()
                .filter(|(_, s)| s.shndx as usize == si && s.info & 15 == 2 && s.value != 0)
                .map(|(index, s)| (index, s.value, s.size, s.info, s.other))
                .collect();
            helpers_list.sort_by_key(|&(_, v, _, _, _)| v);
            let mut helper_ranges: Vec<(usize, usize)> = Vec::new();
            if !helpers_list.is_empty() {
                if !opts.ampere_extended && helpers_list.len() > 1 {
                    return Err(Refused("unsupported secondary entry in sm_80 code".into()));
                }
                for (k, &(index, value, size, info, other)) in helpers_list.iter().enumerate() {
                    let next_end = if k + 1 < helpers_list.len() {
                        helpers_list[k + 1].1
                    } else {
                        code.len() as u64
                    };
                    if (info >> 4 != 0 && !vf_fatbin::cubin_has_assembler_helper(data, index))
                        || other & 0x10 != 0
                        || size == 0
                        || !value.is_multiple_of(16)
                        || value.checked_add(size) != Some(next_end)
                    {
                        return Err(Refused("unsupported secondary entry in sm_80 code".into()));
                    }
                    helper_ranges.push((value as usize / 16, next_end as usize / 16));
                }
            }
            if relocations.contains_key(&si) {
                return Err(Refused("a relocation in sm_80 code".into()));
            }
            let expand_hmma16816 = opts.pairs && tables.is_empty() && helper_ranges.is_empty();
            let normalized = super::ampere::normalize_with_all_options(
                code,
                dec75,
                &helper_ranges,
                opts.ampere_extended,
                expand_hmma16816,
            )?;
            let mut fd = parse_function(dec75, &name, &normalized.words, registers, tables)?;
            fd.ampere_ops = normalized.operations;
            fd.norm_to_orig = normalized.norm_to_orig;
            if opts.int8_sass_tc
                && fd
                    .src
                    .iter()
                    .enumerate()
                    .any(|(idx, d)| !fd.ampere_ops.contains_key(&idx) && d.name == "imma_8816_8_8_")
            {
                fd.scratch_need = fd.scratch_need.max(12);
            }
            let bump_highest = |highest: &mut u32, r: u32, w: u32| {
                if r < 255 {
                    let top = (r + w - 1).min(254);
                    if top > *highest {
                        *highest = top;
                    }
                }
            };
            for (&i, op) in &fd.ampere_ops {
                match op {
                    super::ampere::Operation::GlobalToShared { .. } => {
                        fd.ampere_scratch_need = fd.ampere_scratch_need.max(4);
                        fd.scratch_align = fd.scratch_align.max(4);
                    }
                    super::ampere::Operation::GlobalToSharedExt { size, ps, .. } => {
                        let words = match *size {
                            4 => 1u32,
                            5 => 2,
                            _ => 4,
                        };
                        fd.ampere_scratch_need = fd.ampere_scratch_need.max(words);
                        fd.scratch_align = fd.scratch_align.max(words);
                        if *ps < 7 {
                            fd.src[i].reads.push((LETTER_P, *ps, 1));
                        }
                    }
                    super::ampere::Operation::Global256 { is_store, .. } => {
                        if *is_store {
                            let rb = fd.src[i].op_or(OP_RB, 255);
                            if rb < 255 {
                                for k in 0..8u32 {
                                    fd.src[i].reads.push((LETTER_R, rb + k, 0));
                                }
                                bump_highest(&mut fd.highest, rb, 8);
                            }
                        } else {
                            let rd = fd.src[i].op_or(OP_RD, 255);
                            if rd < 255 {
                                for k in 4..8u32 {
                                    fd.src[i].writes.push((LETTER_R, rd + k));
                                }
                                bump_highest(&mut fd.highest, rd, 8);
                            }
                        }
                    }
                    super::ampere::Operation::IncrementShared { .. } => {
                        fd.ampere_scratch_need = fd.ampere_scratch_need.max(2);
                    }
                    super::ampere::Operation::Bf16Add | super::ampere::Operation::Bf16Pack => {
                        fd.ampere_scratch_need = fd.ampere_scratch_need.max(3);
                    }
                    super::ampere::Operation::Bf16PackExt { .. } | super::ampere::Operation::FmnmxNan => {
                        fd.ampere_scratch_need = fd.ampere_scratch_need.max(4);
                    }
                    super::ampere::Operation::Bf16FromF32 { .. } => {
                        fd.ampere_scratch_need = fd.ampere_scratch_need.max(3);
                    }
                    super::ampere::Operation::F32FromBf16 { .. } => {
                        fd.ampere_scratch_need = fd.ampere_scratch_need.max(1);
                    }
                    super::ampere::Operation::I2fp => {}
                    super::ampere::Operation::Bf16Alu { .. } => {
                        fd.ampere_scratch_need = fd.ampere_scratch_need.max(6);
                    }
                    super::ampere::Operation::MufuImm { .. } => {
                        fd.ampere_scratch_need = fd.ampere_scratch_need.max(1);
                    }
                    super::ampere::Operation::Redux { .. } => {
                        fd.pool_need = fd.pool_need.max(1);
                    }
                    super::ampere::Operation::Pack => {
                        let lo = fd.src[i].op_or(OP_RA, 255);
                        let hi = fd.src[i].op_or(OP_RC, 255);
                        if hi != 255 && hi != lo {
                            fd.pool_need = fd.pool_need.max(1);
                        }
                    }
                    super::ampere::Operation::Hmma16816 {
                        f32_acc,
                        ra,
                        rb,
                        rc,
                        rd,
                    } => {
                        let d_w = if *f32_acc { 4u32 } else { 2 };
                        for k in 0..4u32 {
                            fd.src[i].reads.push((LETTER_R, *ra + k, 0));
                        }
                        for k in 0..2u32 {
                            fd.src[i].reads.push((LETTER_R, *rb + k, 0));
                        }
                        if *rc != 255 {
                            for k in 0..d_w {
                                fd.src[i].reads.push((LETTER_R, *rc + k, 0));
                            }
                            bump_highest(&mut fd.highest, *rc, d_w);
                        }
                        for k in 0..d_w {
                            fd.src[i].writes.push((LETTER_R, *rd + k));
                        }
                        bump_highest(&mut fd.highest, *ra, 4);
                        bump_highest(&mut fd.highest, *rb, 2);
                        bump_highest(&mut fd.highest, *rd, d_w);
                        let overlaps = |base: u32, len: u32| (base..base + len).any(|r| r >= *rd && r < *rd + d_w);
                        let need_extra = overlaps(*ra, 4)
                            || overlaps(*rb, 2)
                            || (*rc != 255 && *rd != *rc && overlaps(*rc, d_w))
                            || (!*f32_acc && *rc == 255);
                        let base_s = if *f32_acc { 12 } else { 14 };
                        fd.ampere_scratch_need = fd.ampere_scratch_need.max(if need_extra { 16 } else { base_s });
                    }
                    super::ampere::Operation::Imma168 {
                        k32,
                        sat,
                        ra,
                        rb,
                        rc,
                        rd,
                        ..
                    } => {
                        let a_w = if *k32 { 4u32 } else { 2 };
                        let b_w = if *k32 { 2u32 } else { 1 };
                        for k in 0..a_w {
                            fd.src[i].reads.push((LETTER_R, *ra + k, 0));
                        }
                        for k in 0..b_w {
                            fd.src[i].reads.push((LETTER_R, *rb + k, 0));
                        }
                        if *rc != 255 {
                            for k in 0..4u32 {
                                fd.src[i].reads.push((LETTER_R, *rc + k, 0));
                            }
                            bump_highest(&mut fd.highest, *rc, 4);
                        }
                        for k in 2..4u32 {
                            fd.src[i].writes.push((LETTER_R, *rd + k));
                        }
                        bump_highest(&mut fd.highest, *ra, a_w);
                        bump_highest(&mut fd.highest, *rb, b_w);
                        bump_highest(&mut fd.highest, *rd, 4);
                        let overlaps = |base: u32, len: u32| (base..base + len).any(|r| r >= *rd && r < *rd + 4);
                        let need_extra = overlaps(*ra, a_w)
                            || overlaps(*rb, b_w)
                            || (*rc != 255 && *rd != *rc && overlaps(*rc, 4))
                            || (*sat && *rc != 255);
                        fd.ampere_scratch_need = fd.ampere_scratch_need.max(if need_extra { 12 } else { 8 });
                    }
                }
            }
            fd.scratch_need = fd.scratch_need.max(fd.ampere_scratch_need);
            fd.ampere = true;
            Ok(fd)
        });
        (si, name, parsed)
    };
    let parsed_sections: Vec<(usize, String, Result<FuncData, Refused>)> = if opts.threads > 1 && texts.len() > 1 {
        let n_workers = opts.threads.min(texts.len());
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        let mut slots: Vec<Option<(usize, String, Result<FuncData, Refused>)>> =
            (0..texts.len()).map(|_| None).collect();
        let worker_batches: Vec<Vec<(usize, (usize, String, Result<FuncData, Refused>))>> =
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..n_workers)
                    .map(|_| {
                        let next_ref = &next_idx;
                        let texts_ref = &texts;
                        scope.spawn(move || {
                            let mut local_dec75 = Decoder::new(75);
                            let mut out = Vec::new();
                            loop {
                                let k = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if k >= texts_ref.len() {
                                    break;
                                }
                                out.push((k, parse_one(texts_ref[k], &mut local_dec75)));
                            }
                            out
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
        for batch in worker_batches {
            for (k, item) in batch {
                slots[k] = Some(item);
            }
        }
        slots.into_iter().map(|s| s.unwrap()).collect()
    } else {
        texts.iter().map(|&si| parse_one(si, &mut dec75)).collect()
    };
    let mut report: Vec<(String, Option<String>)> = Vec::with_capacity(texts.len());
    let mut functions: HashMap<usize, FuncData> = HashMap::with_capacity(texts.len());
    for (si, name, parsed) in parsed_sections {
        match parsed {
            Ok(fd) => {
                functions.insert(si, fd);
                report.push((name, None));
            }
            Err(why) => {
                report.push((name, Some(why.0)));
            }
        }
    }

    // The sections that are kernels: a function symbol with the mark of an entry point.
    let entries: HashSet<usize> = symbols
        .iter()
        .filter(|sym| sym.info & 0xf == 2 && sym.other & 0x10 != 0)
        .map(|sym| sym.shndx as usize)
        .collect();

    // A function of its own within the section of another (the helpers that the code of the
    // section calls are weak symbols): it is entered there, not at the start of the section.
    for sym in &symbols {
        if sym.info & 0xf == 2 && sym.info >> 4 == 1 && sym.value != 0 {
            let si = sym.shndx as usize;
            if let Some(fd) = functions.get_mut(&si) {
                fd.entered_inside = true;
            }
        }
    }

    // A relocation that names a place in code: the function it names and the function it is in.
    for &si in &texts {
        if (holders.contains(&si) || named.contains(&si))
            && let Some(fd) = functions.remove(&si)
        {
            let why = if holders.contains(&si) {
                "a relocation in its code names a place in code"
            } else {
                "a relocation names a place in its code"
            };
            set_report(&mut report, &fd.name, why);
        }
    }

    // Group into connected components sorted deterministically by first section index.
    let mut members: HashMap<usize, Vec<usize>> = HashMap::new();
    for &si in &texts {
        let root = find(&mut group, si);
        members.entry(root).or_default().push(si);
    }
    let mut component_list: Vec<Vec<usize>> = Vec::with_capacity(members.len());
    for indices in members.into_values() {
        if indices.iter().any(|i| !functions.contains_key(i)) {
            for i in &indices {
                if functions.contains_key(i) {
                    let name = e.sections[*i].name[".text.".len()..].to_string();
                    set_report(&mut report, &name, "a function it calls, or that calls it, is refused");
                }
            }
            continue;
        }
        component_list.push(indices);
    }
    component_list.sort_by_key(|v| v[0]);

    let translate_group = |indices: &[usize], dec70: &mut Decoder| -> Result<Vec<(usize, TransResult)>, String> {
        let fs: Vec<&FuncData> = indices.iter().map(|i| &functions[i]).collect();

        // Where the registers of the translation go, every function of the group, then the
        // attributes of each: the first refusal is the group's.
        let mut done: Vec<(usize, TransResult)> = Vec::new();
        let mut why: Option<String> = None;
        let declared = fs.iter().map(|f| f.registers).max().unwrap();
        // The fewest registers that the block a kernel of the group requires allows, and that block.
        let required = fs
            .iter()
            .filter_map(|f| {
                let info = e
                    .section(&format!(".nv.info.{}", f.name))
                    .map_or(&[][..], |i| e.sections[i].data.as_slice());
                let threads = super::block_registers::required_threads(info)?;
                Some((super::block_registers::registers_for(threads), threads))
            })
            .min();
        let total_ldgsts_words: u32 = fs
            .iter()
            .map(|f| {
                f.ampere_ops
                    .values()
                    .map(|op| match *op {
                        super::ampere::Operation::GlobalToShared { .. } => 4u32,
                        super::ampere::Operation::GlobalToSharedExt { size, .. } => match size {
                            4 => 1,
                            5 => 2,
                            _ => 4,
                        },
                        _ => 0,
                    })
                    .sum::<u32>()
            })
            .max()
            .unwrap_or(0);
        let unsafe_group_up = if fs.len() > 1 && fs.iter().any(|f| !f.uniform_predicates.is_empty()) {
            // Uniform predicates in a multi-function call group are safe when no callee uses
            // uniform predicates and no caller has a uniform predicate (bits 7..14) live across
            // any CALL instruction: every UP lifetime is strictly intra-procedural.
            let callees: HashSet<usize> = edges.iter().map(|&(_, b)| b).collect();
            indices.iter().zip(fs.iter()).any(|(&si, f)| {
                if f.uniform_predicates.is_empty() {
                    return false;
                }
                if callees.contains(&si) {
                    return true;
                }
                let live = super::liveness::compute_liveness(f);
                f.src.iter().enumerate().any(|(i, d)| {
                    d.mnemonic == "CALL"
                        && (((live.live_in[i] & live.live_out[i]) >> 7) & 0x7f) != 0
                })
            })
        } else {
            false
        };
        if unsafe_group_up {
            why = Some("uniform predicates in functions that call one another".into());
        } else if let Some(f) = fs.iter().find(|f| f.highest >= declared) {
            why = Some(format!(
                "register R{} is used and the function declares {}",
                f.highest, declared
            ));
        } else {
            // The predicates of each, then the registers of the translation, which start after
            // the last one any of them uses.
            let predicates: Result<Vec<Predicates>, Refused> = fs.iter().map(|f| stand_ins(f)).collect();
            let int8_tc_scratch_for = |f: &FuncData| -> u32 {
                if f.ampere_ops
                    .values()
                    .any(|o| matches!(o, super::ampere::Operation::Imma168 { .. }))
                {
                    16
                } else if f.src.iter().enumerate().any(|(i, d)| {
                    d.name == "imma_8816_8_8_" && !f.ampere_ops.contains_key(&i) && d.op_or_name("SAT", 0) == 0
                }) {
                    12
                } else {
                    0
                }
            };
            let has_int8_imma = fs.iter().any(|f| int8_tc_scratch_for(f) > 0);
            let mut run_group = |predicates: &[Predicates], use_int8_sass_tc: bool| -> Result<Vec<(usize, TransResult)>, Refused> {
                let saves = predicates.iter().map(|p| p.save_slots).max().unwrap_or(0);
                // A function's pairing plan depends on the original instructions and control
                // flow. Register-placement retries and budget alternatives can reuse it.
                let paired = std::cell::LazyCell::new(|| {
                    fs.iter()
                        .map(|f| {
                            let has_ampere_hmma16816 = f
                                .ampere_ops
                                .values()
                                .any(|o| matches!(o, super::ampere::Operation::Hmma16816 { .. }));
                            if opts.pairs && f.needs_lane && !f.entered_inside && !has_ampere_hmma16816 {
                                crate::pairing::plan_with_options(
                                    &f.src,
                                    &f.tables,
                                    &self::entries(f),
                                    opts.pair_trans_b,
                                )
                            } else {
                                None
                            }
                        })
                        .collect::<Vec<_>>()
                });
                let unpaired: Vec<_> = fs.iter().map(|_| None).collect();
                let alone = fs.len() == 1 && indices.iter().any(|si| entries.contains(si));
                let can_use_holes = alone
                    && !fs[0].entered_inside
                    && !compute_liveness(fs[0]).external.iter().any(|&ext| ext);
                // `borrow_level`: 2, the uniform registers that find a home in the function's
                // own registers have it and the pool is taken there at each instruction; 1, the
                // homes only, the pool above; 0, everything above, as it was.
                let mut attempt = |do_pairs: bool, borrow_level: u32, top_override: Option<u32>, gave_up: &[String]| -> Result<Vec<(usize, TransResult)>, Refused> {
                    let plans = if do_pairs { &*paired } else { &unpaired };
                    // has_product when not in a pair site.
                    let has_product_flags: Vec<bool> = fs
                        .iter()
                        .zip(plans.iter())
                        .map(|(f, q)| {
                            let sites: std::collections::BTreeSet<usize> = q
                                .as_ref()
                                .map_or_else(Default::default, |p| p.sites.keys().copied().collect());
                            f.src
                                .iter()
                                .enumerate()
                                .any(|(i, d)| d.name == "hmma_x8_" && !sites.contains(&i))
                        })
                        .collect();
                    // The rows and their sharing.
                    let mut rows: std::collections::BTreeMap<u32, u32> = std::collections::BTreeMap::new();
                    let mut shares: HashMap<u32, u32> = HashMap::new();
                    for plan in plans.iter().flatten() {
                        for (&rd, &count) in &plan.rows() {
                            let to = if fs.len() == 1 {
                                plan.share.get(&rd).copied().unwrap_or(rd)
                            } else {
                                rd
                            };
                            shares.insert(rd, to);
                            let entry = rows.entry(to).or_insert(0);
                            *entry = (*entry).max(count);
                        }
                    }
                    let row_kept: Vec<&'static str> = crate::pairing::ROW_KEPT
                        .iter()
                        .copied()
                        .filter(|&name| {
                            plans
                                .iter()
                                .any(|q| q.as_ref().is_some_and(|p| p.kept().contains(name)))
                        })
                        .collect();
                    let held_preds = {
                        let mut s: Vec<u32> = predicates
                            .iter()
                            .flat_map(|p| p.held_predicates.iter().copied())
                            .collect::<HashSet<_>>()
                            .into_iter()
                            .collect();
                        s.sort();
                        s
                    };
                    // When borrowing: compute Borrowed for the single kernel.
                    let mut borrowed = if borrow_level > 0 {
                        let all_in_memory = borrow_level == 3 && (opts.borrow == 3 || opts.borrow == 8);
                        let borrow_top = if borrow_level == 4 { None } else { top_override };
                        let allow_remat = borrow_level == 5;
                        let reserve_pool = matches!(borrow_level, 2 | 5);
                        let blocked_remat: HashSet<usize> = relocations
                            .get(&indices[0])
                            .into_iter()
                            .flatten()
                            .map(|r| (r.offset / 16) as usize)
                            .collect();
                        Some(Borrowed::new_with_options(
                            fs[0],
                            all_in_memory,
                            borrow_top,
                            reserve_pool,
                            allow_remat,
                            &blocked_remat,
                        )?)
                    } else {
                        None
                    };
                    if borrow_level == 3 {
                        let f = &fs[0];
                        if f.product_count > 0 && opts.borrow < 7 {
                            return Err(Refused("a matrix product in a function at level 3".into()));
                        }
                        let b = borrowed.as_mut().unwrap();
                        b.everything = true;
                        let pairs_set: HashSet<u32> = f.pairs.iter().copied().collect();
                        let mut sorted_uniform = f.uniform.clone();
                        sorted_uniform.sort();
                        b.assign_slots(&sorted_uniform, &pairs_set);
                        if opts.borrow >= 5 && b.r1_fixed {
                            let first = &fs[0].src[0];
                            let entry_sets_r1 = super::stack_top(first)
                                && first.writes == [(LETTER_R, 1)]
                                && crate::pairing::unguarded(first);
                            let uses_r1 = fs[0].src.iter().any(|d| {
                                d.reads
                                    .iter()
                                    .any(|&(letter, register, _)| letter == LETTER_R && register == 1)
                                    || d.writes
                                        .iter()
                                        .any(|&(letter, register)| letter == LETTER_R && register == 1)
                            });
                            if entry_sets_r1 || uses_r1 {
                                b.room = true;
                                b.from_r1 = true;
                            }
                        }
                        // A top-addressed frame (a kernel that does not use R1 as its stack
                        // pointer) can make room too, with one free register above the kernel's own
                        // for the frame's base. Selected before `held_at` and `level3_saves` and
                        // checked against `b.used` (already homed URs) so it never aliases live state.
                        let first_free = (b.highest + 1).max(f.registers);
                        let frame_base = if opts.borrow >= 5 && !b.from_r1 && b.top > b.highest {
                            (first_free..=b.top.min(252)).find(|r| !b.used.contains(r)).map(|base| {
                                b.room = true;
                                b.used.insert(base);
                                for regs in b.taken.iter_mut() {
                                    regset_set(regs, base);
                                }
                                b.frame_bytes = (4 * (b.slot_count() + TOP_FRAME_ROOM) + 15) & !15;
                                base
                            })
                        } else {
                            None
                        };
                        let mut spans_by_q: std::collections::BTreeMap<u32, std::collections::BTreeSet<usize>> =
                            std::collections::BTreeMap::new();
                        for &(q, ref part) in &predicates[0].held_lives {
                            spans_by_q.entry(q).or_default().extend(part.iter().copied());
                        }
                        let mut held_at: HashMap<u32, u32> = HashMap::new();
                        for (&q, span_set) in &spans_by_q {
                            let span_sorted: Vec<usize> = span_set.iter().copied().collect();
                            if let Some(r) = b.kept(&span_sorted) {
                                held_at.insert(q, r);
                            } else if b.from_r1 {
                                let slot = b.slot_count();
                                b.predicate_slots.insert(q, slot);
                                b.frame_bytes = (4 * b.slot_count()).next_multiple_of(16);
                            } else {
                                return Err(Refused(format!("no register holds nothing through the lives of uniform predicate UP{q}")));
                            }
                        }
                        let mut level3_saves = saves;
                        if saves > 0 && b.top + 1 + saves > 253 {
                            let mut all_handled = true;
                            for &(i0, i1, k) in &predicates[0].save_runs {
                                let span: Vec<usize> = (i0..=i1).collect();
                                if let Some(r) = b.kept(&span) {
                                    for j in i0..=i1 {
                                        b.save_regs.insert((j, k), r);
                                    }
                                    b.save_needs_wait.insert((i0, k));
                                } else if b.from_r1 {
                                    let slot = b.slot_count();
                                    b.save_frame_slots.entry(k).or_insert(slot);
                                    b.frame_bytes = (4 * b.slot_count()).next_multiple_of(16);
                                } else {
                                    all_handled = false;
                                    break;
                                }
                            }
                            if all_handled {
                                level3_saves = 0;
                            }
                        }
                        let mut no_holes = regset_empty();
                        let placed = placement_with_holes(
                            b.top + 1,
                            &mut no_holes,
                            &[],
                            &[],
                            0,
                            level3_saves,
                            false,
                            0,
                            2,
                            false,
                            None,
                            &[],
                            &[],
                        )?;
                        let si = indices[0];
                        let place_map: HashMap<u32, u32> = b.homes.clone();
                        let reloc_origins: HashSet<usize> = relocations
                            .get(&si)
                            .into_iter()
                            .flatten()
                            .map(|r| (r.offset / 16) as usize)
                            .collect();
                        match translate_function_with_options(
                            dec70,
                            &functions[&si],
                            &predicates[0],
                            &place_map,
                            None,
                            placed.2, // save
                            None,     // no lane (taken at instruction)
                            None,     // no kept
                            None,     // no gathered
                            None,     // no scratch (taken at instruction)
                            placed.7, // free
                            None,     // no pairs plan
                            HashMap::new(),
                            HashMap::new(),
                            opts.aligned_rows,
                            false, // no has_product_non_pair
                            &held_at,
                            borrowed.as_mut(),
                            frame_base,
                            None,
                            opts.list_schedule,
                            use_int8_sass_tc,
                            0,
                            &reloc_origins,
                        ) {
                            Ok(tr) => {
                                if std::env::var("VF_BORROW_SAY").is_ok() {
                                    let f = &fs[0];
                                    let b = borrowed.as_ref().unwrap();
                                    let gu = if gave_up.is_empty() { "-".to_string() } else { gave_up.join("; ") };
                                    eprintln!(
                                        "  registers\t{}\t{}\t{}\tlevel 3\tuniform {}\thomed {}\tin memory {}\tframe {}\tsaves {}\theld {}\tproducts {}\tgave up: {}",
                                        f.name, f.registers, tr.count,
                                        f.uniform.len(), b.homes.len(),
                                        b.slots.len(), b.frame_bytes,
                                        predicates[0].save_slots, held_at.len(),
                                        f.product_count, gu
                                    );
                                }
                                return Ok(vec![(si, tr)]);
                            }
                            Err(refused) => return Err(refused),
                        }
                    }
                    let homes: HashMap<u32, u32> = borrowed.as_ref().map_or_else(HashMap::new, |b| b.homes.clone());
                    let homed_set: HashSet<u32> =
                        borrowed.as_ref().map_or_else(HashSet::new, |b| b.fully_homed.clone());
                    let mut uniform_for_placement: Vec<u32> = {
                        let mut all: Vec<u32> = fs.iter().flat_map(|f| f.uniform.iter().copied()).collect();
                        all.sort_unstable();
                        all.dedup();
                        all.into_iter().filter(|u| !homed_set.contains(u)).collect()
                    };
                    let mut pairs_for_placement: Vec<u32> = if let Some(ref b) = borrowed {
                        let mut v: Vec<u32> = b
                            .unhomed_pairs
                            .iter()
                            .copied()
                            .filter(|u| !homed_set.contains(u) && !homed_set.contains(&(u + 1)))
                            .collect();
                        v.sort_unstable();
                        v
                    } else {
                        let mut all: Vec<u32> = fs.iter().flat_map(|f| f.pairs.iter().copied()).collect();
                        all.sort_unstable();
                        all.dedup();
                        all.into_iter().filter(|u| !homed_set.contains(u)).collect()
                    };
                    let base = fs
                        .iter()
                        .map(|f| f.highest)
                        .max()
                        .unwrap()
                        .max(borrowed.as_ref().and_then(|b| b.used.iter().copied().max()).unwrap_or(0))
                        + 1;
                    // Exact scratch requirement under the active pairing plan.
                    let mut effective_scratch_need = 0u32;
                    let mut lane_needed_after_entry = false;
                    for (k, (f, plan)) in fs.iter().zip(plans.iter()).enumerate() {
                        let mut need = f.ampere_scratch_need;
                        if use_int8_sass_tc {
                            need = need.max(int8_tc_scratch_for(f));
                        }
                        if let Some(plan) = plan {
                            if !plan.kept().is_empty() {
                                need = need.max(2);
                            }
                            if !plan.commutes.is_empty() {
                                need = need.max(4);
                                if !plan.kept().contains("pi") {
                                    lane_needed_after_entry = true;
                                }
                            }
                            if !plan.reg_a_packs.is_empty() {
                                need = need.max(2);
                                lane_needed_after_entry = true;
                            }
                            if has_product_flags[k] {
                                lane_needed_after_entry = true;
                            }
                            for (i, d) in f.src.iter().enumerate() {
                                if d.name == "hmma_x8_" && !plan.sites.contains_key(&i) {
                                    need = need.max(hmma_scratch_need(d));
                                } else if d.name == "movm_" {
                                    need = need.max(movm_scratch_need());
                                    lane_needed_after_entry = true;
                                } else if d.name == "imma_8816_8_8_" && !f.ampere_ops.contains_key(&i) {
                                    let imma_s = if use_int8_sass_tc && d.op_or_name("SAT", 0) == 0 {
                                        12
                                    } else {
                                        imma_scratch_need()
                                    };
                                    need = need.max(imma_s);
                                    lane_needed_after_entry = true;
                                } else if matches!(d.name, "ldsm__sImmOffset" | "ldsm__URsIR") {
                                    if let Some(load) = plan.loads.get(&i) {
                                        let wr = match load.role {
                                            crate::pairing::LoadRole::A
                                            | crate::pairing::LoadRole::B
                                            | crate::pairing::LoadRole::B2 => 2,
                                            crate::pairing::LoadRole::BT | crate::pairing::LoadRole::BT2 => {
                                                let has_u = d.name == "ldsm__URsIR" && d.op_or(OP_RA_URB, 63) != 63;
                                                let q_cnt = if matches!(load.role, crate::pairing::LoadRole::BT2) {
                                                    2
                                                } else {
                                                    load.count / 2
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
                                        need = need.max(wr);
                                        if load.also {
                                            need = need.max(ldsm_scratch_need(d));
                                            lane_needed_after_entry = true;
                                        }
                                    } else {
                                        need = need.max(ldsm_scratch_need(d));
                                        lane_needed_after_entry = true;
                                    }
                                } else if f.pool_need == 0
                                    && ((d.name == "f2fp__RRR" && d.op_or(OP_RA, 255) != 255)
                                        || (d.name == "mufu__RRR_RR"
                                            && d.op_or(crate::generated::fields::OP_MUFUOP, 0) == 9))
                                {
                                    need = need.max(1);
                                }
                            }
                        } else {
                            need = need.max(f.scratch_need);
                            if f.needs_lane {
                                lane_needed_after_entry = true;
                            }
                        }
                        effective_scratch_need = effective_scratch_need.max(need);
                    }
                    let mut needs_lane = fs.iter().any(|f| f.needs_lane);
                    let mut share_lane_with_scratch =
                        needs_lane && !lane_needed_after_entry && effective_scratch_need >= 2;
                    let mut scratch_align = fs.iter().map(|f| f.scratch_align).max().unwrap_or(2);
                    let mut rows_for_place = rows;
                    let mut row_kept_for_place = row_kept;
                    let mut saves_for_place = saves;
                    let mut held_preds_for_place = held_preds.clone();
                    let mut compact_overlay: Option<super::compact::CompactOverlay> = None;
                    if borrow_level == 4 {
                        let target_regs = top_override.unwrap_or(255);
                        let b = borrowed.as_mut().unwrap();
                        let cp = super::compact::plan_compact(
                            fs[0],
                            &predicates[0],
                            plans[0].as_ref(),
                            b,
                            target_regs,
                            effective_scratch_need,
                            scratch_align,
                            has_product_flags[0],
                            &rows_for_place,
                            &row_kept_for_place,
                        )
                        .ok_or_else(|| Refused("compact occupancy recovery not applicable".into()))?;
                        uniform_for_placement = cp.kept_uniform;
                        pairs_for_placement = cp.kept_pairs;
                        rows_for_place = cp.remaining_rows;
                        row_kept_for_place = cp.remaining_row_kept;
                        saves_for_place = cp.remaining_saves;
                        held_preds_for_place = cp.remaining_held;
                        effective_scratch_need = cp.remaining_scratch;
                        if cp.omit_lane {
                            needs_lane = false;
                            share_lane_with_scratch = false;
                        }
                        compact_overlay = Some(cp.overlay);
                    }

                    // Collect unused register holes in 2..base for standalone entry kernels
                    // without external calls, excluding any register already used by Borrowed.
                    let mut holes = regset_empty();
                    if can_use_holes && base > 2 {
                        let mut touched = regset_empty();
                        for f in &fs {
                            for d in &f.src {
                                for &(l, r, _) in &d.reads {
                                    if l == LETTER_R && r < 255 {
                                        regset_set(&mut touched, r);
                                    }
                                }
                                for &(l, r) in &d.writes {
                                    if l == LETTER_R && r < 255 {
                                        regset_set(&mut touched, r);
                                    }
                                }
                            }
                        }
                        for r in 2..base.min(255) {
                            if !regset_test(&touched, r)
                                && !borrowed.as_ref().is_some_and(|b| b.used.contains(&r))
                            {
                                regset_set(&mut holes, r);
                            }
                        }
                    }
                    let initial_holes = holes;

                    let coloring = if fs.len() == 1 && !fs[0].entered_inside && !uniform_for_placement.is_empty() {
                        Some(color_uniforms(fs[0], &uniform_for_placement, &pairs_for_placement))
                    } else {
                        None
                    };
                    let (place_uniform, place_pairs): (Vec<u32>, Vec<u32>) = if let Some(ref c) = coloring {
                        let v_pairs: Vec<u32> = (0..c.num_pairs).map(|vp| 2 * vp).collect();
                        let v_uniform: Vec<u32> = (0..2 * c.num_pairs + c.num_singles).collect();
                        (v_uniform, v_pairs)
                    } else {
                        (uniform_for_placement.clone(), pairs_for_placement.clone())
                    };

                    let pool_need = if matches!(borrow_level, 2 | 4 | 5) {
                        0
                    } else {
                        fs.iter().map(|f| f.pool_need).max().unwrap_or(0)
                    };
                    let has_any_non_pair_product = fs.iter().zip(has_product_flags.iter()).any(|(_, &hp)| hp);
                    let rows_opt = if rows_for_place.is_empty() {
                        None
                    } else {
                        Some(&rows_for_place)
                    };
                    // Opportunistically widen `LDGSTS` scratch to 8 or 16 registers when multiple
                    // `LDGSTS` copies exist AND doing so crosses ZERO Volta warp/CTA occupancy cliffs!
                    if borrow_level != 4 && total_ldgsts_words > effective_scratch_need {
                        let mut dry_h = initial_holes;
                        if let Ok(cur_p) = placement_with_holes(
                            base,
                            &mut dry_h,
                            &place_uniform,
                            &place_pairs,
                            pool_need,
                            saves_for_place,
                            needs_lane && !share_lane_with_scratch,
                            effective_scratch_need,
                            scratch_align,
                            has_any_non_pair_product,
                            rows_opt,
                            &row_kept_for_place,
                            &held_preds_for_place,
                        ) {
                            let cta_threads = fs
                                .iter()
                                .filter_map(|f| {
                                    e.section(&format!(".nv.info.{}", f.name))
                                        .and_then(|ii| super::block_registers::explicit_cta_threads(&e.sections[ii].data))
                                })
                                .max()
                                .unwrap_or(128);
                            let regs_cur = cur_p.7.max(declared);
                            let w_cur = super::compact::volta_warps_per_sm(regs_cur);
                            let c_cur = super::block_registers::volta_ctas_per_sm(regs_cur, cta_threads);
                            let cap = total_ldgsts_words.next_power_of_two().min(16);
                            for cand_s in [8u32, 16] {
                                if cand_s <= effective_scratch_need || cand_s > cap {
                                    continue;
                                }
                                let cand_align = scratch_align.max(4);
                                let cand_share = needs_lane && !lane_needed_after_entry && cand_s >= 2;
                                let mut cand_h = initial_holes;
                                if let Ok(cand_p) = placement_with_holes(
                                    base,
                                    &mut cand_h,
                                    &place_uniform,
                                    &place_pairs,
                                    pool_need,
                                    saves_for_place,
                                    needs_lane && !cand_share,
                                    cand_s,
                                    cand_align,
                                    has_any_non_pair_product,
                                    rows_opt,
                                    &row_kept_for_place,
                                    &held_preds_for_place,
                                ) {
                                    let regs_cand = cand_p.7.max(declared);
                                    if cand_p.7 <= 253
                                        && required.is_none_or(|(lim, _)| regs_cand <= lim)
                                        && super::compact::volta_warps_per_sm(regs_cand) == w_cur
                                        && super::block_registers::volta_ctas_per_sm(regs_cand, cta_threads) == c_cur
                                    {
                                        effective_scratch_need = cand_s;
                                        scratch_align = cand_align;
                                        share_lane_with_scratch = cand_share;
                                    }
                                }
                            }
                        }
                    }
                    let ldgsts_scratch_regs = if total_ldgsts_words > 0 {
                        effective_scratch_need
                    } else {
                        0
                    };
                    let placed = placement_with_holes(
                        base,
                        &mut holes,
                        &place_uniform,
                        &place_pairs,
                        pool_need,
                        saves_for_place,
                        needs_lane && !share_lane_with_scratch,
                        effective_scratch_need,
                        scratch_align,
                        has_any_non_pair_product,
                        rows_opt,
                        &row_kept_for_place,
                        &held_preds_for_place,
                    )?;
                    let (
                        virt_place,
                        pool,
                        save,
                        lane_placed,
                        kept,
                        gathered,
                        scratch,
                        free,
                        rows_at_base,
                        kept_rows_base,
                        hold_at,
                    ) = placed;
                    if let Some(ref mut b) = borrowed {
                        for r in 2..base.min(255) {
                            if regset_test(&initial_holes, r) && !regset_test(&holes, r) {
                                for t in &mut b.taken {
                                    regset_set(t, r);
                                }
                            }
                        }
                        for r in base..free.min(255) {
                            for t in &mut b.taken {
                                regset_set(t, r);
                            }
                        }
                    }
                    let lane = if share_lane_with_scratch {
                        scratch.map(|s| s + 1)
                    } else {
                        lane_placed
                    };
                    let mut place: HashMap<u32, u32> = if let Some(ref c) = coloring {
                        let mut m = HashMap::with_capacity(uniform_for_placement.len());
                        for &u in &uniform_for_placement {
                            let virt = match c.slots[&u] {
                                UrSlot::PairHalf(vp, half) => 2 * vp + half,
                                UrSlot::Single(vs) => 2 * c.num_pairs + vs,
                            };
                            m.insert(u, virt_place[&virt]);
                        }
                        m
                    } else {
                        virt_place
                    };
                    for (&u, &r) in &homes {
                        place.insert(u, r);
                    }
                    let mut result = Vec::new();
                    for (k, (&si, predicates)) in indices.iter().zip(predicates.iter()).enumerate() {
                        let plan = &plans[k];
                        let mut func_rows_at = HashMap::new();
                        if let Some(plan) = plan {
                            for &rd in plan.rows().keys() {
                                let to = shares.get(&rd).copied().unwrap_or(rd);
                                if let Some(&at) = rows_at_base.get(&to) {
                                    func_rows_at.insert(rd, at);
                                }
                            }
                        }
                        let reloc_origins: HashSet<usize> = relocations
                            .get(&si)
                            .into_iter()
                            .flatten()
                            .map(|r| (r.offset / 16) as usize)
                            .collect();
                        match translate_function_with_options(
                            dec70,
                            &functions[&si],
                            predicates,
                            &place,
                            pool,
                            save,
                            lane,
                            kept,
                            gathered,
                            scratch,
                            free,
                            plan.as_ref(),
                            func_rows_at,
                            kept_rows_base.clone(),
                            opts.aligned_rows,
                            has_product_flags[k],
                            &hold_at,
                            borrowed.as_mut(),
                            None,
                            compact_overlay.as_ref(),
                            opts.list_schedule,
                            use_int8_sass_tc,
                            ldgsts_scratch_regs,
                            &reloc_origins,
                        ) {
                            Ok(tr) => result.push((si, tr)),
                            Err(refused) => return Err(refused),
                        }
                    }
                    if std::env::var("VF_BORROW_SAY").is_ok() && fs.len() == 1 {
                        let f = &fs[0];
                        let count = result.iter().map(|(_, tr)| tr.count).max().unwrap_or(0);
                        let n_homes = borrowed.as_ref().map_or(0, |b| b.fully_homed.len());
                        let pool_count = if !matches!(borrow_level, 2 | 4 | 5) { f.pool_need } else { 0 };
                        let gu = if gave_up.is_empty() { "-".to_string() } else { gave_up.join("; ") };
                        eprintln!(
                            "  registers\t{}\t{}\t{}\tlevel {}\tuniform {}\thomed {}\tpool {}\tsaves {}\theld {}\tproducts {}\tgave up: {}",
                            f.name, f.registers, count, borrow_level,
                            f.uniform.len(), n_homes, pool_count,
                            saves, held_preds.len(), f.product_count,
                            gu
                        );
                    }
                    Ok(result)
                };
                let has_pairs_to_drop = || paired.iter().any(Option::is_some);
                type Tried = Result<Vec<(usize, TransResult)>, Refused>;
                type AttemptFn<'a> = dyn FnMut(bool, u32, Option<u32>, &[String]) -> Tried + 'a;
                let empty_gave_up: Vec<String> = Vec::new();
                let usual = |attempt: &mut AttemptFn<'_>| {
                    let r = if opts.borrow > 0 && alone {
                        attempt(true, 2, None, &[])
                            .or_else(|_| attempt(true, 1, None, &[]))
                            .or_else(|_| attempt(true, 0, None, &[]))
                    } else {
                        attempt(true, 0, None, &[])
                    };
                    r.or_else(|refused| {
                        if has_pairs_to_drop() {
                            attempt(false, 0, None, &[])
                        } else {
                            Err(refused)
                        }
                    })
                };
                // At level 3, when the registers of the program are not enough, a kernel that is
                // entered from outside may take those above the ones the program names: no
                // caller keeps anything there, and the V100 has them (up to R252).
                let extend_level3 = |attempt: &mut AttemptFn<'_>, gave_up: &[String]| -> Tried {
                    if required.is_none() && alone {
                        attempt(false, 3, Some(252u32.saturating_sub(saves)), gave_up)
                    } else {
                        Err(Refused(String::new()))
                    }
                };
                let plain = |attempt: &mut AttemptFn<'_>, gave_up: &[String]| {
                    attempt(true, 0, None, gave_up).or_else(|refused| {
                        if has_pairs_to_drop() {
                            attempt(false, 0, None, gave_up)
                        } else {
                            Err(refused)
                        }
                    })
                };
                let chosen: Tried = 'chain: { if opts.borrow == 8 && alone {
                    let f = &fs[0];
                    let extra: u32 = if f.product_count > 0 { 16 } else { 0 };
                    let top_for_8 = if extra > 0 {
                        Some((f.highest + extra).min(252))
                    } else {
                        None
                    };
                    match attempt(false, 3, top_for_8, &empty_gave_up) {
                        Ok(d) => Ok(d),
                        Err(ref e) => {
                            eprintln!("level 3 failed for {}: {}", fs[0].name, e.0);
                            usual(&mut attempt)
                        }
                    }
                } else if matches!(opts.borrow, 7 | 9) && alone {
                    let mut gave_up: Vec<String> = Vec::new();
                    let plain_result = plain(&mut attempt, &gave_up);
                    let sym_for_frame = e.sections[indices[0]].info & 0xffffff;
                    let can_add_frame = has_frame_attrs(&e, sym_for_frame);
                    let normal = match plain_result {
                        Ok(d) => Ok(d),
                        Err(original_why) if original_why.0 == "more registers than there are" => {
                            gave_up.push(original_why.0.clone());
                            let original_msg = original_why.0.clone();
                            let mut done = None;
                            for (do_p, bl, bound) in [
                                (true, 1u32, None),
                                (true, 2, None),
                                (true, 4, Some(255)),
                                (false, 3, None),
                            ] {
                                if bl == 4 && !can_add_frame {
                                    continue;
                                }
                                let mut result = attempt(do_p, bl, bound, &gave_up);
                                if bl == 3
                                    && result.is_err()
                                    && let Ok(d) = extend_level3(&mut attempt, &gave_up)
                                {
                                    result = Ok(d);
                                }
                                match result {
                                    Ok(d) => { done = Some(d); break; }
                                    Err(e) => { gave_up.push(e.0); }
                                }
                            }
                            match done {
                                Some(d) => Ok(d),
                                None => {
                                    if std::env::var("VF_BORROW_SAY").is_ok() {
                                        eprintln!(
                                            "  refused\t{}\t{}\tand with borrowed registers: {}",
                                            fs[0].name, original_msg,
                                            gave_up[1..].join("; ")
                                        );
                                    }
                                    Err(Refused(original_msg))
                                }
                            }
                        }
                        Err(e) => Err(e),
                    }?;
                    if opts.borrow == 9 {
                        let f = fs[0];
                        let info = e.section(&format!(".nv.info.{}", f.name))
                            .map_or(&[][..], |i| e.sections[i].data.as_slice());
                        let limit = super::block_registers::budget(f.registers, info);
                        if normal[0].1.count > limit && !relocations.contains_key(&indices[0]) && f.tables.is_empty() {
                            let top = limit.saturating_sub(3).saturating_sub(saves);
                            for (pairs, level, bound) in [
                                (true, 1, None),
                                (true, 2, None),
                                (true, 4, Some(limit)),
                                (false, 3, Some(top)),
                            ] {
                                if level == 4 && !can_add_frame {
                                    continue;
                                }
                                if let Ok(candidate) = attempt(pairs, level, bound, &gave_up)
                                    && candidate[0].1.count <= limit
                                {
                                    let old = &normal[0].1.new_of;
                                    let new = &candidate[0].1.new_of;
                                    if old.len() == new.len() && old.keys().all(|offset| new.contains_key(offset)) {
                                        break 'chain Ok(candidate);
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    // Automatic occupancy-cliff recovery: Levels 1, 2, 5, plus Compact SESE Frame
                    // Parking (`level = 4`) when `(opts.compact_occupancy || VF_COMPACT_SPILL=1)`
                    // recovers a CTA/SM cliff (`<= 2` CTAs/SM -> `> cur_ctas` for `<= 128`-thread
                    // CTAs) with strictly zero inner-loop SESE spills!
                    {
                        let f = fs[0];
                        let tier_ceiling = super::compact::volta_tier_ceiling(f.registers);
                        let normal_warps = super::compact::volta_warps_per_sm(normal[0].1.count);
                        if normal[0].1.count > tier_ceiling
                            && (!f.uniform.is_empty() || f.product_count > 0 || f.pool_need > 0)
                            && !f.entered_inside
                            && !relocations.contains_key(&indices[0])
                            && f.tables.is_empty()
                        {
                            let normal_paired = normal[0].1.paired;
                            let preserves = |cand: &[(usize, TransResult)]| {
                                let old = &normal[0].1.new_of;
                                let new = &cand[0].1.new_of;
                                (!normal_paired || cand[0].1.paired)
                                    && old.len() == new.len()
                                    && old.keys().all(|offset| new.contains_key(offset))
                            };
                            let tier_top = tier_ceiling.saturating_sub(3).saturating_sub(saves).min(252);
                            let tier_top_l1 = tier_top.saturating_sub(f.pool_need);
                            let mut best_cand: Option<Vec<(usize, TransResult)>> = None;
                            let mut best_warps = normal_warps;
                            for (level, top_lim) in [(1u32, tier_top_l1), (2, tier_top), (5, tier_top)] {
                                if best_cand
                                    .as_ref()
                                    .is_some_and(|c| c[0].1.count <= tier_ceiling)
                                {
                                    break;
                                }
                                match attempt(true, level, Some(top_lim), &gave_up) {
                                    Ok(cand) if preserves(&cand) => {
                                        let w = super::compact::volta_warps_per_sm(cand[0].1.count);
                                        if w > best_warps {
                                            best_warps = w;
                                            best_cand = Some(cand);
                                        }
                                    }
                                    Ok(_) => {}
                                    Err(e) => {
                                        if std::env::var("VF_BORROW_SAY").is_ok() {
                                            eprintln!("  cliff-fail\t{}\tlevel {}\t{}", f.name, level, e.0);
                                        }
                                    }
                                }
                            }
                            let env_compact_spill = std::env::var("VF_COMPACT_SPILL").as_deref() == Ok("1");
                            let info = e
                                .section(&format!(".nv.info.{}", f.name))
                                .map_or(&[][..], |i| e.sections[i].data.as_slice());
                            let cta_threads = super::block_registers::explicit_cta_threads(info).unwrap_or(128);
                            let cur_regs = best_cand.as_ref().map_or(normal[0].1.count, |c| c[0].1.count);
                            let cur_ctas = super::block_registers::volta_ctas_per_sm(cur_regs, cta_threads);
                            let tier_ctas = super::block_registers::volta_ctas_per_sm(tier_ceiling, cta_threads);
                            let auto_compact = opts.compact_occupancy
                                && cta_threads <= 128
                                && cur_ctas <= 2
                                && tier_ctas > cur_ctas;
                            if can_add_frame
                                && (env_compact_spill || auto_compact)
                                && cur_regs > tier_ceiling
                                && let Ok(cand) = attempt(true, 4, Some(tier_ceiling), &gave_up)
                                && preserves(&cand)
                            {
                                let w = super::compact::volta_warps_per_sm(cand[0].1.count);
                                let cand_ctas =
                                    super::block_registers::volta_ctas_per_sm(cand[0].1.count, cta_threads);
                                let ok_auto = cand[0].1.sese_zero_inner_spills && cand_ctas > cur_ctas;
                                if w > best_warps && (env_compact_spill || ok_auto) {
                                    best_cand = Some(cand);
                                }
                            }
                            if let Some(cand) = best_cand {
                                break 'chain Ok(cand);
                            }
                        }
                    }
                    Ok(normal)
                } else if opts.borrow == 6 && alone {
                    let mut gave_up: Vec<String> = Vec::new();
                    let plain_result = plain(&mut attempt, &gave_up);
                    match plain_result {
                        Ok(d) => Ok(d),
                        Err(original_why) if original_why.0 == "more registers than there are" => {
                            gave_up.push(original_why.0.clone());
                            let original_msg = original_why.0.clone();
                            match attempt(true, 1, None, &gave_up) {
                                Ok(d) => Ok(d),
                                Err(e1) => {
                                    gave_up.push(e1.0);
                                    match attempt(true, 2, None, &gave_up) {
                                        Ok(d) => Ok(d),
                                        Err(e2) => {
                                            gave_up.push(e2.0);
                                            match attempt(false, 3, None, &gave_up) {
                                                Ok(d) => Ok(d),
                                                Err(e3) => {
                                                    gave_up.push(e3.0);
                                                    match extend_level3(&mut attempt, &gave_up) {
                                                        Ok(d) => Ok(d),
                                                        Err(_) => {
                                                            if std::env::var("VF_BORROW_SAY").is_ok() {
                                                                eprintln!(
                                                                    "  refused\t{}\t{}\tand with borrowed registers: {}",
                                                                    fs[0].name, original_msg,
                                                                    gave_up[1..].join("; ")
                                                                );
                                                            }
                                                            Err(Refused(original_msg))
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        Err(e) => Err(e),
                    }
                } else if opts.borrow >= 4 && alone {
                    let f = &fs[0];
                    let budget = (f.registers.div_ceil(8) * 8).clamp(32, 255);
                    let top_for_l3 = Some(budget.saturating_sub(3).saturating_sub(saves));
                    struct Best {
                        count: u32,
                        level: u32,
                        result: Vec<(usize, TransResult)>,
                        within: bool,
                    }
                    let mut best: Option<Best> = None;
                    let mut first_why: Option<Refused> = None;
                    let mut gave_up: Vec<String> = Vec::new();
                    match plain(&mut attempt, &gave_up) {
                        Ok(d) => {
                            let count = d.iter().map(|(_, tr)| tr.count).max().unwrap_or(0);
                            if count <= budget {
                                best = Some(Best { count, level: 0, result: d, within: true });
                            } else {
                                best = Some(Best { count, level: 0, result: d, within: false });
                            }
                        }
                        Err(refused) => {
                            gave_up.push(refused.0.clone());
                            first_why = Some(refused);
                        }
                    }
                    if !best.as_ref().is_some_and(|b| b.within) {
                        match attempt(true, 1, None, &gave_up) {
                            Ok(d) => {
                                let count = d.iter().map(|(_, tr)| tr.count).max().unwrap_or(0);
                                if count <= budget {
                                    best = Some(Best { count, level: 1, result: d, within: true });
                                } else if best.is_none() || count < best.as_ref().unwrap().count {
                                    best = Some(Best { count, level: 1, result: d, within: false });
                                }
                            }
                            Err(refused) => {
                                gave_up.push(refused.0.clone());
                                if first_why.is_none() { first_why = Some(refused); }
                            }
                        }
                    }
                    if !best.as_ref().is_some_and(|b| b.within) {
                        match attempt(true, 2, None, &gave_up) {
                            Ok(d) => {
                                let count = d.iter().map(|(_, tr)| tr.count).max().unwrap_or(0);
                                if count <= budget {
                                    best = Some(Best { count, level: 2, result: d, within: true });
                                } else if best.is_none() || count < best.as_ref().unwrap().count {
                                    best = Some(Best { count, level: 2, result: d, within: false });
                                }
                            }
                            Err(refused) => {
                                gave_up.push(refused.0.clone());
                                if first_why.is_none() { first_why = Some(refused); }
                            }
                        }
                    }
                    if !best.as_ref().is_some_and(|b| b.within) {
                        match attempt(false, 3, top_for_l3, &gave_up) {
                            Ok(d) => {
                                let count = d.iter().map(|(_, tr)| tr.count).max().unwrap_or(0);
                                if count <= budget {
                                    best = Some(Best { count, level: 3, result: d, within: true });
                                } else if best.is_none() || count < best.as_ref().unwrap().count {
                                    best = Some(Best { count, level: 3, result: d, within: false });
                                }
                            }
                            Err(refused) => {
                                gave_up.push(refused.0.clone());
                                if first_why.is_none() { first_why = Some(refused); }
                            }
                        }
                    }
                    match best {
                        None => Err(first_why.unwrap()),
                        Some(mut b) => {
                            if !b.within {
                                b.result = match b.level {
                                    0 => plain(&mut attempt, &gave_up)?,
                                    1 => attempt(true, 1, None, &gave_up)?,
                                    2 => attempt(true, 2, None, &gave_up)?,
                                    3 => attempt(false, 3, top_for_l3, &gave_up)?,
                                    _ => unreachable!(),
                                };
                            }
                            if std::env::var("VF_BORROW_SAY").is_ok() {
                                eprintln!(
                                    "  budget\t{}\t{}\t{}\t{}\tlevel {}\t{}",
                                    f.name, f.registers, b.count, budget, b.level,
                                    if b.within { "within" } else { "over" }
                                );
                            }
                            Ok(b.result)
                        }
                    }
                } else if opts.borrow >= 3 && alone {
                    match attempt(false, 3, None, &empty_gave_up) {
                        Ok(d) => Ok(d),
                        Err(ref e) => {
                            eprintln!("level 3 failed for {}: {}", fs[0].name, e.0);
                            usual(&mut attempt)
                        }
                    }
                } else if opts.borrow >= 2 && alone {
                    match usual(&mut attempt) {
                        Ok(d) => Ok(d),
                        Err(original_why) => match attempt(false, 3, None, &empty_gave_up) {
                            Ok(d) => Ok(d),
                            Err(also) => {
                                if std::env::var("VF_BORROW_SAY").is_ok() {
                                    eprintln!(
                                        "  refused\t{}\t{}\tat level 3: {}",
                                        fs[0].name, original_why.0, also.0
                                    );
                                }
                                Err(original_why)
                            }
                        },
                    }
                } else {
                    usual(&mut attempt)
                } };
                let Some((limit, threads)) = required else {
                    return chosen;
                };
                let count = |d: &[(usize, TransResult)]| d.iter().map(|(_, tr)| tr.count).max().unwrap_or(0);
                let chosen = chosen?;
                if count(&chosen) <= limit {
                    return Ok(chosen);
                }
                if opts.borrow > 0 && alone {
                    let top = limit.saturating_sub(3).saturating_sub(saves);
                    let can_add_frame = has_frame_attrs(&e, e.sections[indices[0]].info & 0xffffff);
                    for (pairs, level, bound) in [
                        (true, 1, None),
                        (true, 2, None),
                        (true, 4, Some(limit)),
                        (false, 3, Some(top)),
                    ] {
                        if level == 4 && !can_add_frame {
                            continue;
                        }
                        if let Ok(candidate) = attempt(pairs, level, bound, &empty_gave_up)
                            && count(&candidate) <= limit
                        {
                            return Ok(candidate);
                        }
                    }
                }
                Err(Refused(format!(
                    "more registers than its required block of {threads} threads allows ({limit})"
                )))
            };
            let attempt_result = predicates.and_then(|predicates| {
                if opts.int8_sass_tc && has_int8_imma {
                    run_group(&predicates, true).or_else(|_| run_group(&predicates, false))
                } else {
                    run_group(&predicates, opts.int8_sass_tc)
                }
            });
            match attempt_result {
                Ok(d) => done = d,
                Err(refused) => why = Some(refused.0),
            }
        }
        if why.is_none() {
            let count = done.iter().map(|(_, tr)| tr.count).max().unwrap_or(0);
            if count > declared && !indices.iter().any(|si| entries.contains(si)) {
                why = Some(
                    "called from code that is not in the file, and the translation needs registers above its own"
                        .into(),
                );
            }
        }
        if why.is_none() {
            for (si, tr) in &mut done {
                if let Some(list) = relocations.get(si) {
                    match follow(&functions[si], tr, list) {
                        Ok(moved) => tr.moved = moved,
                        Err(refused) => {
                            why = Some(refused.0);
                            break;
                        }
                    }
                }
            }
        }
        if why.is_none() {
            for (si, tr) in &done {
                let info_name = format!(".nv.info.{}", functions[si].name);
                if let Some(ii) = e.section(&info_name)
                    && let Err(refused) = check_attributes(&e.sections[ii].data, &tr.new_of)
                {
                    why = Some(refused.0);
                    break;
                }
                let bank = e.section(&format!(".nv.constant2.{}", functions[si].name));
                let found = |base: usize, places: &[u64]| {
                    bank.is_some_and(|bi| {
                        let data = &e.sections[bi].data;
                        base + 4 * places.len() <= data.len()
                            && places.iter().enumerate().all(|(j, &place)| {
                                let at = base + 4 * j;
                                u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as u64 == place
                            })
                    })
                };
                if tr.relocate.iter().any(|(base, places)| !found(*base as usize, places)) {
                    why = Some("a jump table is not in the constants where its load reads it".into());
                    break;
                }
            }
        }
        match why {
            Some(why) => Err(why),
            None => Ok(done),
        }
    };

    let group_outcomes: Vec<Result<Vec<(usize, TransResult)>, String>> =
        if opts.threads > 1 && component_list.len() > 1 {
            let n_workers = opts.threads.min(component_list.len());
            let next_idx = std::sync::atomic::AtomicUsize::new(0);
            let mut slots: Vec<Option<Result<Vec<(usize, TransResult)>, String>>> =
                (0..component_list.len()).map(|_| None).collect();
            let worker_batches: Vec<Vec<(usize, Result<Vec<(usize, TransResult)>, String>)>> =
                std::thread::scope(|scope| {
                    let handles: Vec<_> = (0..n_workers)
                        .map(|_| {
                            let next_ref = &next_idx;
                            let comps_ref = &component_list;
                            scope.spawn(move || {
                                let mut local_dec70 = Decoder::new(70);
                                let mut out = Vec::new();
                                loop {
                                    let k = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    if k >= comps_ref.len() {
                                        break;
                                    }
                                    out.push((k, translate_group(&comps_ref[k], &mut local_dec70)));
                                }
                                out
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
            for batch in worker_batches {
                for (k, outcome) in batch {
                    slots[k] = Some(outcome);
                }
            }
            slots.into_iter().map(|s| s.unwrap()).collect()
        } else {
            component_list
                .iter()
                .map(|indices| translate_group(indices, &mut dec70))
                .collect()
        };

    let mut results: HashMap<usize, TransResult> = HashMap::with_capacity(texts.len());
    for (indices, outcome) in component_list.iter().zip(group_outcomes) {
        match outcome {
            Err(why) => {
                for i in indices {
                    set_report(&mut report, &functions[i].name, &why);
                }
            }
            Ok(done) => {
                let count = done.iter().map(|(_, tr)| tr.count).max().unwrap_or(0);
                for (si, mut tr) in done {
                    tr.count = count;
                    results.insert(si, tr);
                }
            }
        }
    }

    // Build the listing, and what the validator is told beside it
    let mut listing: Option<Vec<MapEntry>> = if want_map { Some(Vec::new()) } else { None };
    let mut lives: Option<Vec<LifeEntry>> = if want_map { Some(Vec::new()) } else { None };

    // Update the container
    let mut counts: HashMap<u32, u32> = HashMap::new();
    let mut frames: HashMap<u32, u32> = HashMap::new();
    let mut symbols = symbols;

    for &si in &texts {
        let name = e.sections[si].name[".text.".len()..].to_string();
        if let Some(tr) = results.get(&si) {
            if let Some(ref mut map) = listing {
                for (k, item) in tr.items.iter().enumerate() {
                    map.push((
                        name.clone(),
                        (16 * k) as u64,
                        (16 * item.origin) as u64,
                        item.what_str().to_string(),
                    ));
                }
            }
            if let Some(ref mut lives) = lives {
                for (first, second, how, offsets) in &tr.lives {
                    lives.push((name.clone(), *first, *second, how, offsets.clone()));
                }
            }
            e.sections[si].data = tr.code.clone();
            e.sections[si].info = (tr.count << 24) | (e.sections[si].info & 0xffffff);
            counts.insert(e.sections[si].info & 0xffffff, tr.count);
            if tr.frame_bytes > 0 {
                frames.insert(e.sections[si].info & 0xffffff, tr.frame_bytes);
            }
            let info_name = format!(".nv.info.{}", name);
            if let Some(ii) = e.section(&info_name) {
                e.sections[ii].data = rewrite_attributes(&e.sections[ii].data, &tr.new_of);
            }
            if let Some(list) = relocations.get(&si) {
                // Relocations: each one to where its instruction is now, plus remapped self return-PC addends.
                for (r, now) in list.iter().zip(&tr.moved) {
                    e.sections[r.section].data[r.at..r.at + 8].copy_from_slice(&now.to_le_bytes());
                    if let Some(old_target) = r.self_addend {
                        let new_target = tr.new_of[&old_target] as i64;
                        e.sections[r.section].data[r.at + 16..r.at + 24]
                            .copy_from_slice(&new_target.to_le_bytes());
                    }
                }
            }
            if let Some(bi) = e.section(&format!(".nv.constant2.{}", name)) {
                // Jump tables: their places as they were, to where they are now.
                for (base, places) in &tr.relocate {
                    for (j, place) in places.iter().enumerate() {
                        let at = *base as usize + 4 * j;
                        e.sections[bi].data[at..at + 4].copy_from_slice(&(tr.new_of[place] as u32).to_le_bytes());
                    }
                }
            }
            let mut sec_helper_starts: Vec<u64> = Vec::new();
            for sym in &mut symbols {
                if sym.shndx as usize == si {
                    if let Some(&new_off) = tr.new_of.get(&sym.value) {
                        sym.value = new_off;
                    } else if sym.value != 0 {
                        set_report(
                            &mut report,
                            &name,
                            &format!("a symbol at 0x{:x}, which is not an instruction", sym.value),
                        );
                    }
                    if arch >= 80 && sym.info & 0xf == 2 && sym.value != 0 {
                        sec_helper_starts.push(sym.value);
                    }
                }
            }
            sec_helper_starts.sort_unstable();
            sec_helper_starts.dedup();
            for sym in &mut symbols {
                if sym.shndx as usize == si && sym.info & 0xf == 2 {
                    if arch >= 80 && sym.value != 0 {
                        let next_end = sec_helper_starts
                            .iter()
                            .copied()
                            .find(|&v| v > sym.value)
                            .unwrap_or(tr.code.len() as u64);
                        sym.size = next_end.saturating_sub(sym.value);
                    } else {
                        sym.size = tr.code.len() as u64;
                    }
                }
            }
        } else {
            // Refused function. Never to run: the proxy refuses its kernels. What reads the file
            // must still find valid sm_70 code that agrees with its attributes (the driver visits
            // the instructions they list): instructions that do nothing, an EXIT wherever one is
            // recorded, and no other record of an instruction. Should it be launched all the same,
            // it must not pass for a kernel that ran: it starts with a trap, as the compiler
            // writes one.
            let info_name = format!(".nv.info.{}", name);
            let mut exits = Vec::new();
            if let Some(ii) = e.section(&info_name) {
                exits = find_exits(&e.sections[ii].data);
                e.sections[ii].data = strip_attributes(&e.sections[ii].data);
            }
            let nop_bytes = NOP.to_le_bytes();
            let n_insns = e.sections[si].data.len() / 16;
            let mut code = vec![0u8; n_insns * 16];
            for i in 0..n_insns {
                code[i * 16..(i + 1) * 16].copy_from_slice(&nop_bytes[..16]);
            }
            if let Some(leave) = assemble::assemble("exit_", &[]) {
                let leave = with_stall(leave, 5, false) | (16u128 << USCHED);
                let lb = leave.to_le_bytes();
                for &at in if exits.is_empty() {
                    &[0u32][..]
                } else {
                    exits.as_slice()
                } {
                    let off = at as usize;
                    if off + 16 <= code.len() {
                        code[off..off + 16].copy_from_slice(&lb[..16]);
                    }
                }
            }
            for (at, word) in [(0usize, TRAP), (16, STAY)] {
                if at + 16 <= code.len() && !exits.contains(&(at as u32)) {
                    code[at..at + 16].copy_from_slice(&word.to_le_bytes());
                }
            }
            e.sections[si].data = code;
        }
    }

    e.set_symbols(&symbols);

    // Update global info
    if let Some(ii) = e.section(".nv.info") {
        let d = &mut e.sections[ii].data;
        let mut raised: HashSet<(u32, u8)> = HashSet::new();
        let mut pos = 0;
        while pos + 4 <= d.len() {
            let fmt = d[pos];
            let attr = d[pos + 1];
            let val = u16::from_le_bytes(d[pos + 2..pos + 4].try_into().unwrap()) as usize;
            if fmt == 4 && attr == 0x2f && pos + 12 <= d.len() {
                let symbol = u32::from_le_bytes(d[pos + 4..pos + 8].try_into().unwrap());
                if let Some(&count) = counts.get(&symbol) {
                    d[pos + 8..pos + 12].copy_from_slice(&count.to_le_bytes());
                }
            }
            // The frame of a function: more by the frame the translation added (level 3).
            if fmt == 4 && (attr == 0x11 || attr == 0x12 || attr == 0x23) && pos + 12 <= d.len() {
                let symbol = u32::from_le_bytes(d[pos + 4..pos + 8].try_into().unwrap());
                if let Some(&frame) = frames.get(&symbol) {
                    let old = u32::from_le_bytes(d[pos + 8..pos + 12].try_into().unwrap());
                    d[pos + 8..pos + 12].copy_from_slice(&(old + frame).to_le_bytes());
                    raised.insert((symbol, attr));
                }
            }
            pos += if fmt == 4 { 4 + val } else { 4 };
        }
        // Check that every function with a frame has both 0x11 and 0x12 raised.
        for &symbol in frames.keys() {
            if !raised.contains(&(symbol, 0x11)) || !raised.contains(&(symbol, 0x12)) {
                return Err("a frame was added to a function that has no frame attributes to raise".into());
            }
        }
    }

    // Retag as sm_70
    if e.header[7] == 0x41 {
        e.header[7] = 0x33;
        e.header[8] = 7;
        e.header[0x14..0x18].copy_from_slice(&0x80u32.to_le_bytes());
        // Machine code for sm_70 that still says it was compiled for the architecture 7.5 (what
        // `cudaFuncGetAttributes` gives as `ptxVersion`): a program chooses by it among what it
        // was built with (the algorithms of Thrust and CUB answer "invalid device function" to an
        // architecture below the lowest of theirs), and it was built for nothing below.
        let elf_flags = (u32::from(arch) << 16) | 0x0500 | 70;
        e.header[0x30..0x34].copy_from_slice(&elf_flags.to_le_bytes());
        for s in &mut e.sections {
            if s.name == ".note.nv.tkinfo" || s.name == ".note.nv.cuinfo" {
                s.stype = 0;
                s.data.clear();
                s.size = 0;
            } else if s.name.starts_with(".nv.info") {
                s.data = strip_attrs_by_kind(&s.data, &[0x5f, 0x66]);
            }
        }
    } else {
        e.header[0x30] = 70;
    }

    let ordered_report: Vec<FunctionReport> = texts
        .iter()
        .zip(before)
        .map(|(&si, before)| {
            let name = e.sections[si].name[".text.".len()..].to_string();
            let refused = report.iter().find(|(n, _)| n == &name).and_then(|(_, r)| r.clone());
            FunctionReport {
                name,
                paired: refused.is_none() && results.get(&si).is_some_and(|tr| tr.paired),
                refused,
                before,
                after: e.sections[si].data.len() / 16,
            }
        })
        .collect();

    Ok(TranslateResult {
        bytes: e.write(),
        report: ordered_report,
        map: listing,
        lives,
    })
}

/// Whether `.nv.info` carries both `EIATTR_FRAME_SIZE` (0x11) and `EIATTR_MIN_STACK_SIZE` (0x12)
/// for `symbol`, so raising a local-memory frame will succeed when writing the ELF.
fn has_frame_attrs(e: &Elf, symbol: u32) -> bool {
    let Some(ii) = e.section(".nv.info") else {
        return false;
    };
    let d = &e.sections[ii].data;
    let (mut has_11, mut has_12) = (false, false);
    let mut pos = 0;
    while pos + 4 <= d.len() {
        let fmt = d[pos];
        let attr = d[pos + 1];
        let val = u16::from_le_bytes(d[pos + 2..pos + 4].try_into().unwrap()) as usize;
        if fmt == 4 && (attr == 0x11 || attr == 0x12) && pos + 12 <= d.len() {
            let sym = u32::from_le_bytes(d[pos + 4..pos + 8].try_into().unwrap());
            if sym == symbol {
                if attr == 0x11 {
                    has_11 = true;
                } else {
                    has_12 = true;
                }
            }
        }
        pos += if fmt == 4 { 4 + val } else { 4 };
    }
    has_11 && has_12
}

fn set_report(report: &mut [(String, Option<String>)], name: &str, reason: &str) {
    if let Some(entry) = report.iter_mut().find(|(n, _)| n == name) {
        entry.1 = Some(reason.to_string());
    }
}
