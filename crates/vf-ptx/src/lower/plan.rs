//! First-pass analysis of a function body: which operands of tensor-core products are loaded
//! from shared memory in the layout the Volta sequence takes, which registers are read in
//! Turing layout, and which products form chains.

use std::collections::{HashMap, HashSet};

use crate::scan::{self, Kind};

use super::parse::{Tensor, is_branch, is_tensor, parse};
use super::types::{Declarations, Form, all_ones, first_operand, integer};
use super::{Options, Unsupported, may_change_shared};

/// What one `ldmatrix` loads into a register that nothing else writes (or a single-def `mov` alias
/// of such a register).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Origin<'a> {
    /// Index of the instruction among the items of the body.
    pub(super) statement: usize,
    pub(super) matrix: u32,
    pub(super) transposed: bool,
    /// Canonical destination register written by the `ldmatrix` instruction itself.
    pub(super) register: &'a str,
}

/// What a first pass over the body decides: which operands of the products are loaded from shared
/// memory in the layout the Volta sequence takes, by the `ldmatrix` that loads them in Turing layout,
/// and which registers are read in Turing layout at all.
///
/// A register qualifies when one `ldmatrix` is the only statement of the function that writes it and
/// the body declares it once: whatever the control flow, a product that reads it reads what the last
/// execution of that `ldmatrix` loaded, and so does it read the registers loaded beside it.
#[derive(Debug, Default)]
pub(super) struct Plan<'a> {
    pub(super) origins: HashMap<&'a str, Origin<'a>>,
    /// Unshadowed 32-bit registers whose every write in the function is an unguarded `mov` of zero
    /// (or of another register in this set).
    pub(super) zeros: HashSet<&'a str>,
    /// A operands of FP16 products (register pairs) to load as rows.
    pub(super) rows: HashSet<(&'a str, &'a str)>,
    /// B operands of FP16 products to load as columns, from a plain `ldmatrix`.
    pub(super) cols: HashSet<&'a str>,
    /// B operands of FP16 products to load in the layout of `Form::Columns`, from `ldmatrix.trans`.
    pub(super) columns: HashSet<&'a str>,
    /// A operands of integer products whose row every product loads from shared memory.
    pub(super) row: HashSet<&'a str>,
    /// B operands of integer products whose two columns every product loads from shared memory.
    pub(super) col_pair: HashSet<&'a str>,
    /// Multi-def (e.g. loop-carried double-buffered) registers written only by plain `ldmatrix`
    /// and proven shared-memory hazard-free across the CFG for `row` / `col_pair` direct loading:
    /// maps register -> `(group_key, matrix_index)` so all registers of a matching `ldmatrix.x4`
    /// share a single persistent `start` address slot.
    pub(super) multi_ld: HashMap<&'a str, (&'a str, u32)>,
    /// Registers that some statement reads in Turing layout.
    pub(super) plain: HashSet<&'a str>,
    /// Registers that hold all ones wherever they are read: the only statement of the function that
    /// writes them is an unguarded `mov` of that constant, and the body declares them once.
    /// Compilers put the member mask of a warp instruction in such a register, often in an earlier
    /// block than the instruction.
    pub(super) ones: HashSet<&'a str>,
    /// Labels that some statement of the function names (a branch, a list of branch targets) or
    /// that a line directive names: the only labels where control can come from elsewhere than
    /// the statement before. A label that nothing names (compilers put one before many statements,
    /// for their line tables) is reached by falling through to it alone, and what was known of
    /// the registers before it still holds after it.
    pub(super) targets: HashSet<&'a str>,
    /// Unshadowed 16-bit registers with one unconditional constant definition.
    pub(super) constants16: HashMap<&'a str, u32>,
    /// 32-bit registers that hold one of a small set of numbers wherever they are read: the only
    /// statement of the function that writes them is an unguarded `selp` of integer literals, zero
    /// registers, or other registers in this map, and the body declares them once. Triton says so
    /// how much of the source of a `cp.async` is read (`selp.b32 %r47, 16, 0, %p2;`, or chained).
    pub(super) choices: HashMap<&'a str, Vec<u32>>,
    /// Products of packed BF16 FMAs whose sums are exactly representable.
    pub(super) exact_bf16_sums: HashMap<usize, super::known_bits::ExactSum<'a>>,
    /// Registers written by `movmatrix`: their layout is transposed, not suitable for the chain
    /// form's shuffle indices.
    pub(super) transposed: HashSet<&'a str>,
    /// Item indices of `mma.m16n8k8` f32 products that are in a chain: a run of products on the same
    /// accumulator registers in straight-line code, long enough for the single-instruction
    /// arrangement to pay off. The chain form uses one Volta `mma.m8n8k4` per Turing product (not
    /// two), with the accumulator split across octets and combined at the end of the chain.
    pub(super) chain_products: HashSet<usize>,
    /// A operands (register pairs) of products of chains, loaded by their `ldmatrix` in the layout
    /// of the chain's single instruction (2 registers).
    pub(super) chain_a: HashSet<(&'a str, &'a str)>,
    /// B operands of products of chains, likewise.
    pub(super) chain_b: HashSet<&'a str>,
    /// Pairs of FP16 products computed together, and what their accumulators need (`pairs`).
    pub(super) pairs: super::pairs::Pairs<'a>,
    /// Operands (`QRows`, `QCols`, `QTransCols`, `Rows`, `Cols`, `Columns`) whose `ldmatrix` loads
    /// are deferred to their first consuming `mma` in the same shared-memory epoch to avoid
    /// register spills when many `ldmatrix` instructions are hoisted ahead of their `mma`s.
    pub(super) deferred: HashSet<(Form, Vec<&'a str>)>,
    /// Canonical `ldmatrix` destination registers participating in at least one deferred operand.
    pub(super) deferred_regs: HashSet<&'a str>,
    /// `ldmatrix` statement indices whose addresses are statically 16-byte aligned.
    pub(super) aligned_16: HashSet<usize>,
}

/// Collect labels that appear in statement operands or line directives, avoiding allocation when
/// the body contains no labels.
fn branch_targets<'a>(text: &'a str, items: &[scan::Item]) -> HashSet<&'a str> {
    if !items.iter().any(|item| item.kind == Kind::Label) {
        return HashSet::new();
    }
    let mut named: HashSet<&str> = HashSet::new();
    let mut labels: Vec<&str> = Vec::new();
    for item in items {
        match &item.kind {
            Kind::Label => labels.extend(scan::names(&text[item.range.clone()]).next()),
            Kind::Statement { operands, .. } => named.extend(scan::names(&text[operands.clone()])),
            Kind::Line => named.extend(scan::names(&text[item.range.clone()])),
            Kind::Open | Kind::Close => {}
        }
    }
    labels.into_iter().filter(|label| named.contains(label)).collect()
}

/// Whether `operand` is a positive-zero 32-bit integer or float literal (`0`, `0x0`, `0f00000000`, `0.0`).
pub(super) fn is_zero_literal(operand: &str) -> bool {
    super::types::is_zero(operand)
        || (operand.starts_with(['0', '.']) && operand.parse::<f32>().is_ok_and(|value| value.to_bits() == 0))
}

/// Whether a single-def `mov` at `mov_idx` copying from an `ldmatrix` at `ld_idx` is guaranteed
/// to hold the same execution's value as the `ldmatrix` destination at every use of `dst`.
fn alias_safe(text: &str, items: &[scan::Item], ld_idx: usize, mov_idx: usize, dst: &str) -> bool {
    if ld_idx >= mov_idx {
        return false;
    }
    for item in &items[ld_idx + 1..mov_idx] {
        match &item.kind {
            Kind::Open | Kind::Close => return false,
            Kind::Statement { opcode, operands, .. } => {
                let first = text[opcode.clone()].split('.').next().unwrap_or("");
                if matches!(first, "bra" | "brx" | "ret" | "exit" | "trap" | "call") {
                    return false;
                }
                if scan::names(&text[operands.clone()]).any(|name| name == dst) {
                    return false;
                }
            }
            Kind::Label | Kind::Line => {}
        }
    }
    true
}

impl<'a> Plan<'a> {
    /// The canonical `ldmatrix` destination register for `name`, or `name` itself if not an alias.
    pub(super) fn origin_reg<'b>(&'b self, name: &'b str) -> &'b str {
        self.origins.get(name).map_or(name, |origin| origin.register)
    }

    /// Like `origin_reg`, keeping the source text lifetime `'a`.
    pub(super) fn origin_reg_src(&self, name: &'a str) -> &'a str {
        self.origins.get(name).map_or(name, |origin| origin.register)
    }

    /// The FP16 `m16n8k8` product of A (two registers) and B is split in the halves of k: both
    /// registers of A come from one plain `ldmatrix` and B from a plain `ldmatrix` (or also a
    /// transposed `ldmatrix` when `allow_trans_b` is set).
    pub(super) fn in_halves_with(&self, a: &[&str], b: &str, allow_trans_b: bool) -> bool {
        match (self.origins.get(a[0]), self.origins.get(a[1]), self.origins.get(b)) {
            (Some(first), Some(second), Some(b)) => {
                first.statement == second.statement && !first.transposed && (!b.transposed || allow_trans_b)
            }
            _ => false,
        }
    }

    /// The FP16 `m16n8k8` product of A (two registers) and B is split in the halves of k: both
    /// registers of A come from one plain `ldmatrix` and B from a plain `ldmatrix`.
    pub(super) fn in_halves(&self, a: &[&str], b: &str) -> bool {
        self.in_halves_with(a, b, false)
    }

    pub(super) fn loaded_transposed(&self, register: &str) -> bool {
        self.origins.get(register).is_some_and(|origin| origin.transposed)
    }

    pub(super) fn is_deferred(&self, form: Form, regs: &[&str]) -> bool {
        !self.deferred.is_empty() && self.deferred.contains(&(form, regs.to_vec()))
    }

    pub(super) fn new(
        text: &'a str,
        items: &[scan::Item],
        options: Options,
        shared_aligned: &HashMap<String, u64>,
        whole_entry: bool,
    ) -> Plan<'a> {
        const TRIGGERS: [&str; 7] = [
            "mma.",
            "ldmatrix.",
            "movmatrix.",
            "stmatrix.",
            "cp.async.",
            "redux.sync",
            "fma.rn.bf16x2",
        ];
        if !TRIGGERS.iter().any(|needle| text.contains(needle)) {
            return Plan {
                targets: branch_targets(text, items),
                ..Plan::default()
            };
        }
        let statements = || {
            items.iter().enumerate().filter_map(|(index, item)| match &item.kind {
                Kind::Statement {
                    guarded,
                    opcode,
                    operands,
                } => Some((index, *guarded, &text[opcode.clone()], &text[operands.clone()])),
                _ => None,
            })
        };
        // Who writes what, and what is declared where.
        let mut writes: HashMap<&str, u32> = HashMap::new();
        let mut declarations = Declarations::default();
        let mut nested: Vec<(String, bool)> = Vec::new();
        let mut loads: Vec<(&str, Origin<'a>)> = Vec::new();
        let mut plain_ld_writes: HashMap<&str, u32> = HashMap::new();
        // Per-register `(expected_full_dest_tuple, matrix_index)` across plain `ldmatrix` defs:
        // `None` if two defs put the register at different matrix indices; empty `Vec` if matrix
        // matches but dest tuples differ (falls back to per-register start slot).
        let mut plain_ld_shape: HashMap<&str, Option<(Vec<&str>, u32)>> = HashMap::new();
        let mut mov_copies: Vec<(usize, &str, &str)> = Vec::new();
        let mut zero_lit_writes: HashMap<&str, u32> = HashMap::new();
        let mut zero_reg_writes: HashMap<&str, Vec<&str>> = HashMap::new();
        let mut set_to_ones: Vec<&str> = Vec::new();
        let mut constants16 = Vec::new();
        let mut constants32 = Vec::new();
        let mut selp_defs: Vec<(&'a str, &'a str, &'a str)> = Vec::new();
        let mut literals: Vec<&str> = Vec::new();
        let packed_fma = text.contains("fma.rn.bf16x2");
        let mut plan = Plan::default();
        let mut depth = 0usize;
        for (index, item) in items.iter().enumerate() {
            let (guarded, opcode, operands) = match &item.kind {
                Kind::Open => {
                    depth += 1;
                    continue;
                }
                Kind::Close => {
                    depth = depth.saturating_sub(1);
                    continue;
                }
                Kind::Statement {
                    guarded,
                    opcode,
                    operands,
                } => (*guarded, &text[opcode.clone()], &text[operands.clone()]),
                _ => continue,
            };
            if opcode == ".reg" {
                let names = declarations.declare(operands);
                if depth > 0 {
                    nested.extend(names);
                }
                continue;
            }
            for name in scan::names(first_operand(operands)) {
                *writes.entry(name).or_default() += 1;
            }
            if !guarded
                && matches!(
                    opcode,
                    "mov.b32"
                        | "mov.u32"
                        | "mov.s32"
                        | "mov.f32"
                        | "mov.b16"
                        | "mov.u16"
                        | "mov.s16"
                        | "selp.b32"
                        | "selp.u32"
                        | "selp.s32"
                )
            {
                let parts = scan::split_operands(operands);
                match (opcode, parts.as_slice()) {
                    ("mov.b32" | "mov.u32" | "mov.s32" | "mov.f32", [register, value]) => {
                        if let Some(name) = scan::register(register) {
                            if opcode != "mov.f32" {
                                if all_ones(value) {
                                    set_to_ones.push(name);
                                }
                                if packed_fma && let Some(bits) = super::known_bits::word_literal(value) {
                                    constants32.push((name, bits));
                                }
                                if let Some(src) = scan::register(value)
                                    && src != name
                                {
                                    mov_copies.push((index, name, src));
                                }
                            }
                            if is_zero_literal(value) {
                                *zero_lit_writes.entry(name).or_default() += 1;
                            } else if let Some(src) = scan::register(value) {
                                zero_reg_writes.entry(name).or_default().push(src);
                            }
                            if super::pairs::literal(value) {
                                literals.push(name);
                            }
                        }
                    }
                    ("mov.b16" | "mov.u16" | "mov.s16", [register, literal]) => {
                        if let Some(name) = scan::register(register)
                            && let Some(value) = integer(literal)
                            && u16::try_from(value).is_ok()
                        {
                            constants16.push((name, value));
                        }
                    }
                    ("selp.b32" | "selp.u32" | "selp.s32", [register, first, second, _]) => {
                        if let Some(name) = scan::register(register) {
                            selp_defs.push((name, first, second));
                        }
                    }
                    _ => {}
                }
            }
            if guarded || !is_tensor(opcode) {
                continue;
            }
            if let Ok(Tensor::Load { transposed, r, .. }) = parse(opcode, operands, &plan.constants16) {
                for (matrix, &name) in r.iter().enumerate() {
                    if !transposed {
                        *plain_ld_writes.entry(name).or_insert(0) += 1;
                        let m = matrix as u32;
                        plain_ld_shape
                            .entry(name)
                            .and_modify(|slot| {
                                if let Some((tuple, prev_m)) = slot {
                                    if *prev_m != m {
                                        *slot = None;
                                    } else if *tuple != r {
                                        tuple.clear();
                                    }
                                }
                            })
                            .or_insert_with(|| Some((r.clone(), m)));
                    }
                    loads.push((
                        name,
                        Origin {
                            statement: index,
                            matrix: matrix as u32,
                            transposed,
                            register: name,
                        },
                    ));
                }
            }
        }
        // Items so far that could change shared memory or be reached from elsewhere: between an
        // `ldmatrix` and a product with the same count, the memory the first read is what the second
        // would read.
        let mut changes = Vec::with_capacity(items.len());
        let mut so_far = 0u32;
        for item in items {
            changes.push(so_far);
            so_far += u32::from(match &item.kind {
                Kind::Label => true,
                Kind::Statement { opcode, .. } => may_change_shared(&text[opcode.clone()]),
                _ => false,
            });
        }
        let shadowed = |name: &str| {
            nested
                .iter()
                .any(|(declared, family)| match name.strip_prefix(declared.as_str()) {
                    Some(rest) if *family => !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()),
                    Some(rest) => rest.is_empty(),
                    None => false,
                })
        };
        let written_once =
            |name: &str| writes.get(name) == Some(&1) && declarations.width(name).is_some() && !shadowed(name);
        for (name, origin) in loads {
            if written_once(name) {
                plan.origins.insert(name, origin);
            }
        }
        // Propagate `ldmatrix` origins through unguarded single-def 32-bit `mov` aliases
        // (e.g. Triton `num_stages >= 2` register copies) when no control flow or use of the
        // destination lies between the `ldmatrix` and the `mov`.
        let alias_candidates: Vec<(usize, &str, &str)> = mov_copies
            .into_iter()
            .filter(|&(_, dst, _)| written_once(dst) && declarations.width(dst) == Some(32))
            .collect();
        loop {
            let mut added = false;
            for &(mov_idx, dst, src) in &alias_candidates {
                if plan.origins.contains_key(dst) {
                    continue;
                }
                if let Some(&origin) = plan.origins.get(src)
                    && alias_safe(text, items, origin.statement, mov_idx, dst)
                {
                    plan.origins.insert(dst, origin);
                    added = true;
                }
            }
            if !added {
                break;
            }
        }
        // Compute unshadowed 32-bit registers whose every write in the body is an unguarded `mov`
        // of zero (directly or transitively).
        let clean32 = |name: &str| declarations.width(name) == Some(32) && !shadowed(name);
        let zero_candidates: Vec<&str> = zero_lit_writes
            .keys()
            .chain(zero_reg_writes.keys())
            .copied()
            .filter(|name| clean32(name))
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        loop {
            let mut added = false;
            for &name in &zero_candidates {
                if plan.zeros.contains(name) {
                    continue;
                }
                let total = writes.get(name).copied().unwrap_or(0);
                if total == 0 {
                    continue;
                }
                let lit = zero_lit_writes.get(name).copied().unwrap_or(0);
                let reg = zero_reg_writes
                    .get(name)
                    .map_or(0, |srcs| srcs.iter().filter(|s| plan.zeros.contains(**s)).count() as u32);
                if lit + reg == total {
                    plan.zeros.insert(name);
                    added = true;
                }
            }
            if !added {
                break;
            }
        }
        plan.ones = set_to_ones.into_iter().filter(|name| written_once(name)).collect();
        plan.targets = branch_targets(text, items);
        plan.constants16 = constants16
            .into_iter()
            .filter(|(name, _)| written_once(name) && declarations.width(name) == Some(16))
            .collect();
        let selp_candidates: Vec<(&'a str, &'a str, &'a str)> = selp_defs
            .into_iter()
            .filter(|&(name, _, _)| written_once(name) && declarations.width(name) == Some(32))
            .collect();
        let choice_arm =
            |op: &str, choices: &HashMap<&'a str, Vec<u32>>, zeros: &HashSet<&'a str>| -> Option<Vec<u32>> {
                if let Some(v) = integer(op) {
                    Some(vec![v])
                } else if let Some(reg) = scan::register(op) {
                    if zeros.contains(reg) {
                        Some(vec![0])
                    } else {
                        choices.get(reg).cloned()
                    }
                } else {
                    None
                }
            };
        loop {
            let mut added = false;
            for &(name, first, second) in &selp_candidates {
                if plan.choices.contains_key(name) {
                    continue;
                }
                if let (Some(mut v1), Some(v2)) = (
                    choice_arm(first, &plan.choices, &plan.zeros),
                    choice_arm(second, &plan.choices, &plan.zeros),
                ) {
                    v1.extend(v2);
                    v1.sort_unstable();
                    v1.dedup();
                    if v1.len() <= 8 {
                        plan.choices.insert(name, v1);
                        added = true;
                    }
                }
            }
            if !added {
                break;
            }
        }
        if packed_fma {
            // Only unshadowed registers with one unconditional write retain constants across labels.
            let constants = constants32
                .into_iter()
                .filter(|(name, _)| written_once(name) && declarations.width(name) == Some(32))
                .collect();
            let shadowable: Vec<_> = writes.keys().copied().filter(|name| shadowed(name)).collect();
            plan.exact_bf16_sums = super::known_bits::exact_bf16_sums(text, items, &constants, &shadowable);
        }
        // Who reads what, and how.
        let mut gathered: HashSet<&str> = HashSet::new();
        let mut gathered_b: HashSet<&str> = HashSet::new();
        let mut byte_uses: Vec<(usize, Vec<&str>, Vec<&str>)> = Vec::new();
        let mut products: Vec<(usize, Vec<&str>, Vec<&str>)> = Vec::new();
        let mut int8_products: Vec<(usize, Vec<&str>, Vec<&str>)> = Vec::new();
        let mut fp8_products: Vec<(usize, Vec<&str>, Vec<&str>)> = Vec::new();
        let mut bf16_products: Vec<(usize, Vec<&str>, Vec<&str>)> = Vec::new();
        for (index, guarded, opcode, operands) in statements() {
            if opcode == ".reg" {
                continue;
            }
            let tensor = if !guarded && is_tensor(opcode) {
                parse(opcode, operands, &plan.constants16).ok()
            } else {
                None
            };
            match tensor {
                Some(Tensor::Product { a, b, c, .. }) => {
                    plan.plain.extend(c);
                    // (How its operands are loaded depends on whether it is a product of a chain,
                    // which is known below.)
                    products.push((index, a, b));
                }
                Some(Tensor::Bytes { a, b, c, .. }) if options.int8_tc => {
                    plan.plain.extend(c);
                    int8_products.push((index, vec![a, a], vec![b]));
                }
                Some(Tensor::AmpereBytes { a, b, c, .. }) if options.int8_tc => {
                    plan.plain.extend(c);
                    int8_products.push((index, a, b));
                }
                Some(Tensor::Bytes { a, b, c, .. }) => {
                    plan.plain.extend(c);
                    byte_uses.push((index, vec![a], vec![b]));
                    let a_canon = plan.origin_reg_src(a);
                    let unchanged_a = plan.origins.get(a).is_some_and(|origin| {
                        !origin.transposed && origin.statement < index && changes[origin.statement] == changes[index]
                    });
                    if options.aligned_rows && unchanged_a {
                        plan.row.insert(a_canon);
                    } else {
                        gathered.insert(a_canon);
                    }
                    let b_canon = plan.origin_reg_src(b);
                    let unchanged_b = plan.origins.get(b).is_some_and(|origin| {
                        !origin.transposed && origin.statement < index && changes[origin.statement] == changes[index]
                    });
                    if options.aligned_rows && unchanged_b {
                        plan.col_pair.insert(b_canon);
                    } else {
                        gathered_b.insert(b_canon);
                    }
                }
                Some(Tensor::AmpereBytes { a, b, c, .. }) => {
                    plan.plain.extend(c);
                    byte_uses.push((index, a.clone(), b.clone()));
                    for a_reg in a {
                        let a_canon = plan.origin_reg_src(a_reg);
                        let unchanged = plan.origins.get(a_reg).is_some_and(|origin| {
                            !origin.transposed
                                && origin.statement < index
                                && changes[origin.statement] == changes[index]
                        });
                        if options.aligned_rows && unchanged {
                            plan.row.insert(a_canon);
                        } else {
                            gathered.insert(a_canon);
                        }
                    }
                    for b_reg in b {
                        let b_canon = plan.origin_reg_src(b_reg);
                        let unchanged = plan.origins.get(b_reg).is_some_and(|origin| {
                            !origin.transposed
                                && origin.statement < index
                                && changes[origin.statement] == changes[index]
                        });
                        if options.aligned_rows && unchanged {
                            plan.col_pair.insert(b_canon);
                        } else {
                            gathered_b.insert(b_canon);
                        }
                    }
                }
                Some(Tensor::Fp8Product {
                    half: false, a, b, c, ..
                }) if options.aligned_rows => {
                    plan.plain.extend(c);
                    fp8_products.push((index, a, b));
                }
                Some(Tensor::Sums {
                    element: super::types::Element::Bf16,
                    a,
                    b,
                    c,
                    ..
                }) if (options.bf16_ptx_tc || options.bf16_fast_tc) && options.pairs => {
                    plan.plain.extend(c);
                    bf16_products.push((index, a, b));
                }
                // Read as the program has them: decoded where they are, or gathered from the lanes.
                Some(
                    Tensor::Fp8Product { a, b, c, .. }
                    | Tensor::Sums { a, b, c, .. }
                    | Tensor::Nibbles { a, b, c, .. }
                    | Tensor::Wmma { a, b, c, .. },
                ) => {
                    plan.plain.extend(a);
                    plan.plain.extend(b);
                    plan.plain.extend(c);
                }
                Some(Tensor::LoadM16B8 { base, .. }) => {
                    plan.plain.insert(base);
                }
                Some(Tensor::BlockScaled {
                    a,
                    b,
                    c,
                    scale_a,
                    scale_b,
                    ..
                }) => {
                    plan.plain.extend(a);
                    plan.plain.extend(b);
                    plan.plain.extend(c);
                    plan.plain.insert(scale_a);
                    plan.plain.insert(scale_b);
                }
                Some(Tensor::Load { base, .. }) => {
                    plan.plain.insert(base);
                }
                Some(Tensor::Store { src, base, .. }) => {
                    plan.plain.extend(src);
                    plan.plain.insert(base);
                }
                Some(Tensor::Transpose { d, a }) => {
                    plan.plain.insert(a);
                    plan.transposed.insert(d);
                }
                // Never parsed here: they are not tensor-core instructions.
                Some(Tensor::Copy { .. } | Tensor::Copied | Tensor::Pack { .. } | Tensor::Bound { .. }) => {}
                None => plan.plain.extend(scan::names(operands)),
            }
        }
        // Multi-def (loop-carried) plain `ldmatrix` registers for integer `mma`s: prove via
        // forward CFG dataflow that every path from function entry to every consuming integer
        // `mma` passes a plain `ldmatrix` defining the register with no intervening
        // `may_change_shared` instruction.
        if options.aligned_rows && !byte_uses.is_empty() {
            let mut used_in_bytes: HashSet<&'a str> = HashSet::new();
            for (_, a_regs, b_regs) in &byte_uses {
                used_in_bytes.extend(a_regs.iter().copied());
                used_in_bytes.extend(b_regs.iter().copied());
            }
            let mut cands: Vec<&'a str> = used_in_bytes
                .into_iter()
                .filter(|&r| {
                    !plan.origins.contains_key(r)
                        && clean32(r)
                        && writes.get(r).copied().unwrap_or(0) >= 2
                        && plain_ld_writes.get(r).copied().unwrap_or(0) == writes.get(r).copied().unwrap_or(0)
                })
                .collect();
            cands.sort_unstable();
            if !cands.is_empty()
                && let Some(graph) = super::pairs::Graph::new(text, items)
            {
                let n = graph.instructions.len();
                let cand_idx: HashMap<&'a str, usize> = cands.iter().enumerate().map(|(i, &r)| (r, i)).collect();
                let words = cands.len().div_ceil(64);
                let mut all_bits = vec![u64::MAX; words];
                if !cands.len().is_multiple_of(64) {
                    all_bits[words - 1] = (1u64 << (cands.len() % 64)) - 1;
                }
                let mut item_to_node: HashMap<usize, usize> = HashMap::with_capacity(n);
                let mut is_barrier = vec![false; n];
                let mut clear_mask = vec![vec![0u64; words]; n];
                for (k, instr) in graph.instructions.iter().enumerate() {
                    item_to_node.insert(instr.item, k);
                    if may_change_shared(instr.opcode) {
                        is_barrier[k] = true;
                    } else if !instr.guarded
                        && is_tensor(instr.opcode)
                        && let Ok(Tensor::Load {
                            transposed: false, r, ..
                        }) = parse(instr.opcode, instr.operands, &plan.constants16)
                    {
                        for reg in r {
                            if let Some(&bit) = cand_idx.get(reg) {
                                clear_mask[k][bit / 64] |= 1u64 << (bit % 64);
                            }
                        }
                    }
                }
                let mut reachable = vec![false; n];
                let mut tainted_in = vec![vec![0u64; words]; n];
                if n > 0 {
                    let mut stack = vec![0usize];
                    reachable[0] = true;
                    while let Some(u) = stack.pop() {
                        for &v in &graph.successors[u] {
                            if v < n && !reachable[v] {
                                reachable[v] = true;
                                stack.push(v);
                            }
                        }
                    }
                    tainted_in[0] = all_bits.clone();
                    let mut changed = true;
                    while changed {
                        changed = false;
                        for k in 0..n {
                            if !reachable[k] {
                                continue;
                            }
                            let out: Vec<u64> = if is_barrier[k] {
                                all_bits.clone()
                            } else {
                                tainted_in[k]
                                    .iter()
                                    .zip(&clear_mask[k])
                                    .map(|(&t, &c)| t & !c)
                                    .collect()
                            };
                            for &s in &graph.successors[k] {
                                if s < n {
                                    for (dst, &val) in tainted_in[s].iter_mut().zip(&out) {
                                        let next = *dst | val;
                                        if next != *dst {
                                            *dst = next;
                                            changed = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                let mut row_ok: HashSet<&'a str> = HashSet::new();
                let mut row_bad: HashSet<&'a str> = HashSet::new();
                let mut col_ok: HashSet<&'a str> = HashSet::new();
                let mut col_bad: HashSet<&'a str> = HashSet::new();
                for &(item_idx, ref a_regs, ref b_regs) in &byte_uses {
                    let node = item_to_node.get(&item_idx).copied();
                    let is_clean = |r: &str| -> bool {
                        let Some(k) = node else { return false };
                        if !reachable[k] {
                            return false;
                        }
                        let Some(&bit) = cand_idx.get(r) else { return false };
                        (tainted_in[k][bit / 64] & (1u64 << (bit % 64))) == 0
                    };
                    for &a_reg in a_regs {
                        if cand_idx.contains_key(a_reg) {
                            if is_clean(a_reg) {
                                row_ok.insert(a_reg);
                            } else {
                                row_bad.insert(a_reg);
                            }
                        }
                    }
                    for &b_reg in b_regs {
                        if cand_idx.contains_key(b_reg) {
                            if is_clean(b_reg) {
                                col_ok.insert(b_reg);
                            } else {
                                col_bad.insert(b_reg);
                            }
                        }
                    }
                }
                let shape_of = |r: &'a str| -> Option<(&'a str, u32)> {
                    let Some(Some((tuple, matrix))) = plain_ld_shape.get(r) else {
                        return None;
                    };
                    let group = tuple.first().copied().unwrap_or(r);
                    Some((group, *matrix))
                };
                for r in row_ok {
                    if !row_bad.contains(r)
                        && let Some(shape) = shape_of(r)
                    {
                        gathered.remove(r);
                        plan.row.insert(r);
                        plan.multi_ld.insert(r, shape);
                    }
                }
                for r in col_ok {
                    if !col_bad.contains(r)
                        && let Some(shape) = shape_of(r)
                    {
                        gathered_b.remove(r);
                        plan.col_pair.insert(r);
                        plan.multi_ld.insert(r, shape);
                    }
                }
            }
        }
        // One product that must gather it, and the register is gathered by all of them.
        plan.row.retain(|a| !gathered.contains(a));
        plan.plain.extend(gathered);
        plan.col_pair.retain(|b| !gathered_b.contains(b));
        plan.plain.extend(gathered_b);

        // Pairs of products (`pairs`): planned before chains so K-unrolled paired loops (e.g.
        // Triton BLOCK_K=32 with two m16n8k16 per accumulator) stay paired (0 in-loop shuffles,
        // 100% bit-exact) rather than paying chain start/end shuffles every iteration.
        if options.pairs
            && (options.aligned_rows
                || options.int8_tc
                || options.bf16_ptx_tc
                || options.bf16_fast_tc
                || options.pair_trans_b)
        {
            let clean = |name: &str| declarations.width(name) == Some(32) && !shadowed(name);
            let uniform: HashSet<&str> = literals.into_iter().filter(|name| written_once(name)).collect();
            plan.pairs = super::pairs::plan(text, items, &plan, &clean, &uniform, options, whole_entry);
            plan.plain.extend(plan.pairs.plain_operands.iter().copied());
        }

        // Chain detection: find runs of f32 mma.m16n8k8 / mma.m16n8k16 products on the same
        // accumulator in straight-line code. The minimum chain length is 4 m16n8k8 halves (four
        // m16n8k8 or two m16n8k16): the chain end costs ~44 instructions, and each m16n8k8 half
        // saves 4 HMMA steps compared to the standard form (16 HMMA steps saved at 4 halves).
        const CHAIN_MIN: usize = 4;
        struct ChainCandidate {
            indices: Vec<usize>,
            halves: usize,
        }
        // Multiple chains may be open at once: products of different accumulators interleaved.
        let mut open: HashMap<Vec<String>, ChainCandidate> = HashMap::new();
        let mut chains: Vec<ChainCandidate> = Vec::new();
        let flush_all = |open: &mut HashMap<Vec<String>, ChainCandidate>, chains: &mut Vec<ChainCandidate>| {
            for (_, c) in open.drain() {
                if c.halves >= CHAIN_MIN {
                    chains.push(c);
                }
            }
        };
        // The chains whose accumulator the statement names end there, but the one it goes on with
        // (`own`). Names are compared whole: `%f1` is not named by a statement that names `%f10`.
        let close_named = |open: &mut HashMap<Vec<String>, ChainCandidate>,
                           chains: &mut Vec<ChainCandidate>,
                           operands: &str,
                           own: Option<&Vec<String>>| {
            let named: HashSet<&str> = scan::names(operands).collect();
            let touched: Vec<Vec<String>> = open
                .keys()
                .filter(|d| Some(*d) != own && d.iter().any(|name| named.contains(name.as_str())))
                .cloned()
                .collect();
            for d in touched {
                if let Some(c) = open.remove(&d).filter(|c| c.halves >= CHAIN_MIN) {
                    chains.push(c);
                }
            }
        };
        for (index, item) in items.iter().enumerate() {
            match &item.kind {
                // A label, a branch (taken or not, under a predicate or not) and the bounds of a
                // scope end every chain: the accumulator must be in the program's layout wherever
                // the lanes may go, and a name may be another register in another scope.
                Kind::Label | Kind::Open | Kind::Close => flush_all(&mut open, &mut chains),
                Kind::Statement { opcode, .. } if is_branch(&text[opcode.clone()]) => flush_all(&mut open, &mut chains),
                Kind::Statement {
                    guarded,
                    opcode,
                    operands,
                } => {
                    let opcode_s = &text[opcode.clone()];
                    let operands_s = &text[operands.clone()];
                    let in_pair = plan.pairs.first.contains(&index) || plan.pairs.second.contains_key(&index);
                    // The accumulator of the chain this statement goes on with, or begins.
                    let product = if !in_pair && !guarded && is_tensor(opcode_s) {
                        parse(opcode_s, operands_s, &plan.constants16).ok()
                    } else {
                        None
                    };
                    let own = match product {
                        Some(Tensor::Product {
                            half: false,
                            d,
                            a,
                            b,
                            c,
                        }) if d == c
                            && d.len() == 4
                            && ((a.len() == 2 && b.len() == 1) || (a.len() == 4 && b.len() == 2))
                            && b.iter()
                                .all(|b_reg| !plan.transposed.contains(b_reg) && !plan.loaded_transposed(b_reg)) =>
                        {
                            Some((d.iter().map(|name| name.to_string()).collect::<Vec<String>>(), b.len()))
                        }
                        _ => None,
                    };
                    // Any statement, under a predicate or not, and a product of another chain too.
                    close_named(&mut open, &mut chains, operands_s, own.as_ref().map(|(d, _)| d));
                    if let Some((d, step_halves)) = own {
                        let entry = open.entry(d).or_insert_with(|| ChainCandidate {
                            indices: Vec::new(),
                            halves: 0,
                        });
                        entry.indices.push(index);
                        entry.halves += step_halves;
                    }
                }
                Kind::Line => {}
            }
        }
        flush_all(&mut open, &mut chains);
        for c in &chains {
            plan.chain_products.extend(c.indices.iter().copied());
        }
        // How the operands of each FP16 product are loaded. Split in the halves of k (both
        // registers of A from one plain `ldmatrix`, B from a plain one): by their `ldmatrix`, in
        // the layout the product takes them in, which for a product of a chain is the one of its
        // single instruction (rows where the manual wants them) and for another the rows and
        // columns of its two. A register is loaded in the layout of the program as well only when
        // something reads it there: a product of a chain whose rows may be anywhere, a product
        // that is not split so, a statement that is not a product.
        for &(index, ref a, ref b) in &products {
            if plan.pairs.first.contains(&index) || plan.pairs.second.contains_key(&index) {
                continue;
            }
            let chained = plan.chain_products.contains(&index);
            for (a, b) in a.chunks(2).zip(b) {
                let (a0, a1, b_canon) = (
                    plan.origin_reg_src(a[0]),
                    plan.origin_reg_src(a[1]),
                    plan.origin_reg_src(b),
                );
                if !plan.in_halves(a, b) {
                    plan.plain.extend(a);
                    if plan.loaded_transposed(b) {
                        plan.columns.insert(b_canon);
                    } else {
                        plan.plain.insert(b);
                    }
                } else if !chained {
                    plan.rows.insert((a0, a1));
                    plan.cols.insert(b_canon);
                } else if options.aligned_rows {
                    // The direct chain load selects the next matrix for the upper
                    // rows. Other legal pairings gather the actual A registers.
                    if plan.origins[a[1]].matrix == plan.origins[a[0]].matrix + 1 {
                        plan.chain_a.insert((a0, a1));
                    } else {
                        plan.plain.extend(a);
                    }
                    plan.chain_b.insert(b_canon);
                } else {
                    plan.plain.extend(a);
                    plan.plain.insert(b);
                }
            }
        }

        for &(index, ref a, ref b) in int8_products.iter().chain(&fp8_products) {
            if plan.pairs.first.contains(&index) || plan.pairs.second.contains_key(&index) {
                continue;
            }
            for (a_half, &b_reg) in a.chunks(2).zip(b) {
                if options.aligned_rows && plan.in_halves(a_half, b_reg) {
                    let (a0, a1, b_canon) = (
                        plan.origin_reg_src(a_half[0]),
                        plan.origin_reg_src(a_half[1]),
                        plan.origin_reg_src(b_reg),
                    );
                    plan.rows.insert((a0, a1));
                    plan.cols.insert(b_canon);
                } else {
                    plan.plain.extend(a_half);
                    plan.plain.insert(b_reg);
                }
            }
        }
        for &(index, ref a, ref b) in &bf16_products {
            if plan.pairs.first.contains(&index) || plan.pairs.second.contains_key(&index) {
                continue;
            }
            plan.plain.extend(a);
            plan.plain.extend(b);
        }

        // Defer `ldmatrix` operand loads to their first consuming `mma` when shared memory is
        // unchanged across the epoch and enough operands are live (>= DEFER_MIN, i.e. >= 32 regs)
        // to risk spilling (e.g. Triton GEMM and FlashAttention hoisting all `ldmatrix` upfront).
        if options.aligned_rows {
            const DEFER_MIN: usize = 8;
            let mut uses: HashMap<(Form, Vec<&'a str>), Vec<usize>> = HashMap::new();
            for (&mma_idx, pair) in &plan.pairs.second {
                let exec_idx = if plan.pairs.bf16_group_member.contains(&mma_idx) {
                    plan.pairs
                        .bf16_groups
                        .iter()
                        .find_map(|(&anchor, grp)| grp.contains(&mma_idx).then_some(anchor))
                        .unwrap_or(mma_idx)
                } else {
                    mma_idx
                };
                for (f, ((a_half, (&bx, &by)), &trans)) in pair
                    .a
                    .chunks(2)
                    .zip(pair.bx.iter().zip(&pair.by))
                    .zip(&pair.transposed)
                    .enumerate()
                {
                    if pair.a_from_ld[f] {
                        uses.entry((Form::QRows, vec![a_half[0], a_half[1]]))
                            .or_default()
                            .push(exec_idx);
                    }
                    if pair.b_from_ld[f] {
                        let col_form = if trans { Form::QTransCols } else { Form::QCols };
                        uses.entry((col_form, vec![bx, by])).or_default().push(exec_idx);
                    }
                }
            }
            for &(mma_idx, ref a, ref b) in products.iter().chain(&int8_products).chain(&fp8_products) {
                if plan.pairs.first.contains(&mma_idx)
                    || plan.pairs.second.contains_key(&mma_idx)
                    || plan.chain_products.contains(&mma_idx)
                {
                    continue;
                }
                for (a_half, &b_reg) in a.chunks(2).zip(b) {
                    let (a0, a1, b_canon) = (
                        plan.origin_reg_src(a_half[0]),
                        plan.origin_reg_src(a_half[1]),
                        plan.origin_reg_src(b_reg),
                    );
                    if !plan.in_halves(a_half, b_reg) {
                        if plan.columns.contains(b_canon) {
                            uses.entry((Form::Columns, vec![b_canon])).or_default().push(mma_idx);
                        }
                    } else {
                        if plan.rows.contains(&(a0, a1)) {
                            uses.entry((Form::Rows, vec![a0, a1])).or_default().push(mma_idx);
                        }
                        if plan.cols.contains(b_canon) {
                            uses.entry((Form::Cols, vec![b_canon])).or_default().push(mma_idx);
                        }
                    }
                }
            }
            let mut candidates: Vec<((Form, Vec<&'a str>), u32)> = Vec::new();
            let mut epoch_counts: HashMap<u32, usize> = HashMap::new();
            for (key, mma_indices) in uses {
                let mut epoch: Option<u32> = None;
                let mut ok = true;
                for &reg in &key.1 {
                    let Some(origin) = plan.origins.get(reg) else {
                        ok = false;
                        break;
                    };
                    let reg_epoch = changes[origin.statement];
                    if let Some(prev) = epoch {
                        if prev != reg_epoch {
                            ok = false;
                            break;
                        }
                    } else {
                        epoch = Some(reg_epoch);
                    }
                    if !mma_indices
                        .iter()
                        .all(|&mma_idx| origin.statement < mma_idx && changes[mma_idx] == reg_epoch)
                    {
                        ok = false;
                        break;
                    }
                }
                if ok && let Some(ep) = epoch {
                    *epoch_counts.entry(ep).or_insert(0) += 1;
                    candidates.push((key, ep));
                }
            }
            for (key, ep) in candidates {
                if epoch_counts.get(&ep).copied().unwrap_or(0) >= DEFER_MIN {
                    for &reg in &key.1 {
                        plan.deferred_regs.insert(reg);
                    }
                    plan.deferred.insert(key);
                }
            }
        }

        if !options.aligned_rows && text.contains("ldmatrix.") {
            plan.aligned_16 =
                super::known_bits::align::prove_aligned_16(text, items, shared_aligned, &plan.constants16);
        }

        plan
    }
}

/// The plan promised an operand loaded by its `ldmatrix` and it is not there: a defect of this
/// module. The function is refused rather than given code that reads a register nothing wrote.
pub(super) fn not_loaded(register: &str) -> Unsupported {
    Unsupported(format!(
        "{register}: operand not loaded as planned (a defect of the rewriting)"
    ))
}
