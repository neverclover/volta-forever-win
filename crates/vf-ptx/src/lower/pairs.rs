//! Pairs of FP16 products in program text (`docs/pairs.md`, section 13): two products with f32
//! accumulators and the same A, both operands from plain `ldmatrix`, are computed together on two
//! of Volta's `m8n8k4` per `m16n8k8` (each alone takes four, half of whose results are dropped),
//! with their accumulators kept in the program's own registers, permuted between lanes.
//!
//! What it rests on, each part proven here before anything is paired:
//!
//! - **The same bits.** A product by itself whose operands come from plain `ldmatrix`
//!   (`Plan::in_halves`) is two of Volta's products per `m16n8k8`, k 0..3 then k 4..7, from the
//!   accumulator in place. A pair does those same instructions on the same rows of A and columns of
//!   B, each term of k in the same slot, in the same order, for both products at once: every result
//!   is the same sum of the same terms. Products added otherwise today (B from `ldmatrix.trans`,
//!   operands gathered from other lanes, chains, f16 accumulators) are not paired.
//! - **One state, everywhere.** In the arrangement (`docs/pairs.md`, section 2) register i of lane L
//!   holds register `i & 3` of the accumulator of x (i < 4) or y as Turing's lane `pi(L)` holds it.
//!   The registers of pairs (the set S) are written by nothing but the products of pairs and by
//!   unguarded copies (`mov`) of a literal, of a register of S, or of a register that holds one
//!   literal in every lane. Each of these keeps "lane L holds what lane `pi(L)` holds in Turing's
//!   layout" true of what it writes (a literal is the same in both layouts, a copy between two
//!   registers so permuted is a copy of the permuted values): so it is true of every register of S
//!   at every place, and nothing has to follow where values flow.
//! - **Conversions.** Any other statement that reads a register of S reads it in Turing's layout:
//!   one shuffle in place before the statement (index `pi^-1(L)`), and one after it back (index
//!   `pi(L)`) where the register may still be read on some way (liveness; where it may not, it is
//!   left in Turing's layout, and nothing reads it before it is written again). A shuffle needs the 32
//!   lanes: it is put only where, whenever a lane runs that place, all 32 run it together
//!   (`whole_places`). A reader anywhere else drops the pairs of the registers it reads.
//!
//! Anything the pass cannot show leaves the products to `Body::mma_f32`, as they were.

use std::collections::{HashMap, HashSet};

use crate::scan::{self, Item, Kind};

use super::Options;
use super::parse::{Tensor, parse};
use super::plan::Plan;
use super::types::{ByteElement, Element, first_operand, integer};

/// What element type and lowering semantics a paired product uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PairKind {
    Fp16,
    Fp16Half,
    Int8 {
        a: ByteElement,
        b: ByteElement,
        satfinite: bool,
    },
    Fp8 {
        a: ByteElement,
        b: ByteElement,
    },
    Bf16Tc,
}

/// The two products of a pair, computed at the second one.
#[derive(Debug)]
pub(super) struct Pair<'a> {
    pub(super) kind: PairKind,
    /// The four accumulator registers of the first product (x) and of the second (y).
    pub(super) x: Vec<&'a str>,
    pub(super) y: Vec<&'a str>,
    /// Initial C operand for the first Volta `m8n8k4` of x and y: `x[i]` / `y[i]` when in-place,
    /// or `"0f00000000"` when that C slot is known-zero.
    pub(super) cx: Vec<&'a str>,
    pub(super) cy: Vec<&'a str>,
    /// Their A registers, two for each k-block (canonical `ldmatrix` destination names when
    /// `a_from_ld[f]` is true, else source register names).
    pub(super) a: Vec<&'a str>,
    /// Their B registers, one for each k-block (canonical `ldmatrix` destination names when
    /// `b_from_ld[f]` is true, else source register names).
    pub(super) bx: Vec<&'a str>,
    pub(super) by: Vec<&'a str>,
    /// Whether each k-block's A pair is loaded directly from plain `ldmatrix` (`QRows`) rather
    /// than gathered from Turing registers (`RegQRows`).
    pub(super) a_from_ld: Vec<bool>,
    /// Whether each k-block's B pair is loaded directly from `ldmatrix` (`QCols` / `QTransCols`)
    /// rather than gathered from Turing registers (`RegQCols`).
    pub(super) b_from_ld: Vec<bool>,
    /// Whether each `m16n8k8` half's B registers come from `ldmatrix.trans` (`row.row`).
    pub(super) transposed: Vec<bool>,
}

/// An elementwise 32-bit FP32 ALU update executed directly in Q layout on a paired accumulator.
#[derive(Debug, Clone)]
pub(super) struct QAlu<'a> {
    pub(super) dst: &'a str,
    /// Source operands, paired with whether each must be permuted into Q layout via `QForward`.
    pub(super) sources: Vec<(&'a str, bool)>,
}

/// What the plan of a function body says of pairs. Item indices, as `Body::current_index`.
#[derive(Debug, Default)]
pub(super) struct Pairs<'a> {
    /// The second product of each pair: both are computed there.
    pub(super) second: HashMap<usize, Pair<'a>>,
    /// The first product of each pair: nothing is computed there.
    pub(super) first: HashSet<usize>,
    /// A operands (the two registers of an `m16n8k8`) that their `ldmatrix` loads as the rows of
    /// pairs (`Form::QRows`), in the order of the text.
    pub(super) rows: Vec<(&'a str, &'a str)>,
    /// B operands (x's register, y's register) that their plain `ldmatrix` loads as the columns of
    /// pairs (`Form::QCols`): x's where `h` is clear, y's where it is set.
    pub(super) cols: Vec<(&'a str, &'a str)>,
    /// B operands (x's register, y's register) that their `ldmatrix.trans` loads for `row.row`
    /// pairs (`Form::QTransCols`): x's where `h` is clear, y's where it is set.
    pub(super) trans_cols: Vec<(&'a str, &'a str)>,
    /// Registers of pairs that a statement reads: put in Turing's layout before it.
    pub(super) before: HashMap<usize, Vec<&'a str>>,
    /// Those of them that may be read again: put back after it.
    pub(super) after: HashMap<usize, Vec<&'a str>>,
    /// Elementwise FP32 ALU updates on paired accumulators executed directly in Q layout.
    pub(super) q_alu: HashMap<usize, QAlu<'a>>,
    /// Operands of register-sourced pairs that must still be loaded in Turing layout if produced
    /// by `ldmatrix`.
    pub(super) plain_operands: HashSet<&'a str>,
    /// Reuse counts of each A pair `(a0, a1)` across standing pairs (for byte-to-FP16 caching).
    pub(super) q_rows_uses: HashMap<(&'a str, &'a str), usize>,
    /// Reuse counts of each B pair `(bx, by)` across standing pairs (for byte-to-FP16 caching).
    pub(super) q_cols_uses: HashMap<(&'a str, &'a str), usize>,
    /// `(second_item_idx, f)` where `(a0, a1)` has another byte-pair consumer later in the same block.
    pub(super) has_later_q_rows: HashSet<(usize, usize)>,
    /// `(second_item_idx, f)` where `(bx, by)` has another byte-pair consumer later in the same block.
    pub(super) has_later_q_cols: HashSet<(usize, usize)>,
    /// `second_item_idx` of `PairKind::Bf16Tc` pairs absorbed into a later tile-guarded group anchor.
    pub(super) bf16_group_member: HashSet<usize>,
    /// `anchor_second_item_idx` -> ordered `second_item_idx` list for a coalesced `Bf16Tc` group.
    pub(super) bf16_groups: HashMap<usize, Vec<usize>>,
}

/// How control leaves an instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Flow {
    /// To the next instruction.
    Next,
    /// To the next instruction, after a function that may do anything with the lanes.
    Call,
    /// `bra` under no predicate.
    Jump,
    /// `bra` under a predicate: to the label or to the next instruction.
    Branch,
    /// `ret`, `exit` or `trap` under no predicate.
    Leave,
    /// The same under a predicate: some lanes may leave.
    MayLeave,
}

pub(super) struct Instruction<'a> {
    pub(super) item: usize,
    pub(super) guarded: bool,
    pub(super) opcode: &'a str,
    pub(super) operands: &'a str,
    pub(super) flow: Flow,
    target: Option<&'a str>,
    /// A `{` or `}` stands between this instruction and the one before.
    scope: bool,
}

/// A predecessor that is no instruction: the entry of the function.
const ENTRY: usize = usize::MAX;

/// The instructions of the body and its control-flow graph: `None` when it cannot be known (an
/// indirect branch, a label defined twice or named and not defined).
pub(super) struct Graph<'a> {
    pub(super) instructions: Vec<Instruction<'a>>,
    /// Successors of each instruction; `n` (the number of instructions) is the end of the function.
    pub(super) successors: Vec<Vec<usize>>,
    /// Predecessors of each instruction, `ENTRY` for the first.
    predecessors: Vec<Vec<usize>>,
}

impl<'a> Graph<'a> {
    pub(super) fn new(text: &'a str, items: &[Item]) -> Option<Graph<'a>> {
        let mut instructions: Vec<Instruction> = Vec::new();
        let mut labels: HashMap<&str, usize> = HashMap::new();
        let mut pending: Vec<&str> = Vec::new();
        let mut scope = false;
        for (index, item) in items.iter().enumerate() {
            match &item.kind {
                Kind::Label => {
                    let name = scan::names(&text[item.range.clone()]).next()?;
                    if labels.contains_key(name) || pending.contains(&name) {
                        return None;
                    }
                    pending.push(name);
                }
                Kind::Open | Kind::Close => scope = true,
                Kind::Line => {}
                Kind::Statement {
                    guarded,
                    opcode,
                    operands,
                } => {
                    let opcode = &text[opcode.clone()];
                    if opcode.starts_with('.') {
                        continue;
                    }
                    let operands = &text[operands.clone()];
                    let (flow, target) = match opcode.split('.').next() {
                        Some("bra") => (
                            if *guarded { Flow::Branch } else { Flow::Jump },
                            Some(scan::register(operands.trim())?),
                        ),
                        Some("brx") => return None,
                        Some("call") => (Flow::Call, None),
                        Some("ret" | "exit" | "trap") => (if *guarded { Flow::MayLeave } else { Flow::Leave }, None),
                        _ => (Flow::Next, None),
                    };
                    for label in pending.drain(..) {
                        labels.insert(label, instructions.len());
                    }
                    instructions.push(Instruction {
                        item: index,
                        guarded: *guarded,
                        opcode,
                        operands,
                        flow,
                        target,
                        scope,
                    });
                    scope = false;
                }
            }
        }
        let n = instructions.len();
        for label in pending {
            labels.insert(label, n);
        }
        let mut successors = Vec::with_capacity(n);
        for (k, instruction) in instructions.iter().enumerate() {
            let target = || instruction.target.and_then(|label| labels.get(label).copied());
            successors.push(match instruction.flow {
                Flow::Next | Flow::Call => vec![k + 1],
                Flow::Jump => vec![target()?],
                Flow::Branch => vec![k + 1, target()?],
                Flow::Leave => vec![n],
                Flow::MayLeave => vec![k + 1, n],
            });
        }
        let mut predecessors = vec![Vec::new(); n];
        if n > 0 {
            predecessors[0].push(ENTRY);
        }
        for (k, next) in successors.iter().enumerate() {
            for &s in next {
                if s < n {
                    predecessors[s].push(k);
                }
            }
        }
        Some(Graph {
            instructions,
            successors,
            predecessors,
        })
    }

    /// Control goes from instruction k to one place, with every lane that runs it.
    fn single(&self, k: usize) -> bool {
        matches!(self.instructions[k].flow, Flow::Next | Flow::Jump)
    }
}

/// An instruction that the 32 lanes of the warp run together, by the PTX manual: `.aligned` "all
/// threads in the warp must execute the same instruction", and in conditional code only where the
/// condition is the same in every lane.
fn aligned(instruction: &Instruction) -> bool {
    !instruction.guarded
        && instruction.opcode.contains(".sync.aligned")
        && matches!(
            instruction.opcode.split('.').next(),
            Some("mma" | "ldmatrix" | "stmatrix" | "movmatrix" | "wmma")
        )
}

/// For each instruction, the nearest aligned instruction that post-dominates it: one that every path
/// from it to the end of the function passes (a call may not come back to the caller: it counts as
/// a way to the end). `None` where there is none, and where the end cannot be reached at all.
/// Immediate post-dominators by Cooper, Harvey and Kennedy's iteration on the reversed graph.
fn aligned_post_dominators(graph: &Graph) -> Vec<Option<usize>> {
    let n = graph.instructions.len();
    let successors = |k: usize| {
        let mut next = graph.successors[k].clone();
        if graph.instructions[k].flow == Flow::Call {
            next.push(n);
        }
        next
    };
    // The reversed graph from the end: its successors are the predecessors in the graph.
    let mut reversed: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    for k in 0..n {
        for s in successors(k) {
            reversed[s].push(k);
        }
    }
    let mut number = vec![usize::MAX; n + 1];
    let mut postorder: Vec<usize> = Vec::with_capacity(n + 1);
    let mut visited = vec![false; n + 1];
    let mut stack: Vec<(usize, usize)> = vec![(n, 0)];
    visited[n] = true;
    while let Some(&mut (node, ref mut next)) = stack.last_mut() {
        if let Some(&child) = reversed[node].get(*next) {
            *next += 1;
            if !visited[child] {
                visited[child] = true;
                stack.push((child, 0));
            }
        } else {
            number[node] = postorder.len();
            postorder.push(node);
            stack.pop();
        }
    }
    let mut parent = vec![usize::MAX; n + 1];
    parent[n] = n;
    let mut changed = true;
    while changed {
        changed = false;
        for &node in postorder.iter().rev().skip(1) {
            let mut found = usize::MAX;
            for s in successors(node) {
                if parent[s] == usize::MAX {
                    continue;
                }
                found = if found == usize::MAX {
                    s
                } else {
                    let (mut a, mut b) = (found, s);
                    while a != b {
                        while number[a] < number[b] {
                            a = parent[a];
                        }
                        while number[b] < number[a] {
                            b = parent[b];
                        }
                    }
                    a
                };
            }
            if found != parent[node] {
                parent[node] = found;
                changed = true;
            }
        }
    }
    // (A post-dominator comes before what it post-dominates in this order.)
    let mut nearest: Vec<Option<usize>> = vec![None; n + 1];
    for &node in postorder.iter().rev().skip(1) {
        nearest[node] = if aligned(&graph.instructions[node]) {
            Some(node)
        } else if parent[node] < n {
            nearest[parent[node]]
        } else {
            None
        };
    }
    nearest.truncate(n);
    nearest
}

/// The instructions that are whole places: whenever one lane runs one, the 32 lanes of the warp run
/// it together. The rules, `docs/pairs.md` section 7 for program text, applied until nothing changes:
///
/// - an aligned instruction is whole;
/// - **lead**: an instruction from which control goes to one place only, entered from nowhere
///   else, that is whole, is whole (every lane there goes there, and nobody joins it);
/// - **join**: an instruction is whole when every way into it comes from a whole instruction and is
///   taken by all its lanes or by none: control goes on to one place, or the way is one of a
///   uniform branch;
/// - **uniform**: a branch under a predicate at a whole place is taken by all lanes or by none when
///   an aligned instruction I depends on it: I post-dominates one way (every path from there to the
///   end passes I) and the other way can reach the end without I. The manual asks that the lanes
///   evaluate the condition of such a branch alike, and all 32 are there.
///
/// The entry of the function is not taken to be whole (a function may be called by some lanes),
/// unless `whole_entry` is true (a `.entry` kernel with `.reqntid` a positive multiple of 32).
fn whole_places(graph: &Graph, whole_entry: bool) -> Vec<bool> {
    let n = graph.instructions.len();
    let lead = aligned_post_dominators(graph);
    // For an aligned instruction I: the instructions from which the end is reached without I.
    let mut escapes: HashMap<usize, Vec<bool>> = HashMap::new();
    let mut escape = |from: usize, avoided: usize| -> bool {
        if from == n {
            return true;
        }
        let reach = escapes.entry(avoided).or_insert_with(|| {
            let mut reach = vec![false; n];
            let mut stack: Vec<usize> = (0..n)
                .filter(|&k| k != avoided && graph.successors[k].contains(&n))
                .collect();
            for &k in &stack {
                reach[k] = true;
            }
            while let Some(k) = stack.pop() {
                for &p in &graph.predecessors[k] {
                    if p != ENTRY && p != avoided && !reach[p] {
                        reach[p] = true;
                        stack.push(p);
                    }
                }
            }
            reach
        });
        reach[from]
    };
    let mut uniform: Vec<Option<bool>> = vec![None; n];
    let mut whole: Vec<bool> = graph.instructions.iter().map(aligned).collect();
    if whole_entry && n > 0 {
        whole[0] = true;
    }
    let mut changed = true;
    while changed {
        changed = false;
        for k in 0..n {
            if whole[k] || graph.predecessors[k].is_empty() {
                continue;
            }
            let mut all = true;
            for &p in &graph.predecessors[k] {
                let ok = p != ENTRY
                    && whole[p]
                    && (graph.single(p)
                        || (graph.instructions[p].flow == Flow::Branch
                            && *uniform[p].get_or_insert_with(|| {
                                let (next, taken) = (graph.successors[p][0], graph.successors[p][1]);
                                let reaches = |s: usize| if s < n { lead[s] } else { None };
                                reaches(taken).is_some_and(|i| escape(next, i))
                                    || reaches(next).is_some_and(|i| escape(taken, i))
                            })));
                if !ok {
                    all = false;
                    break;
                }
            }
            if all {
                whole[k] = true;
                changed = true;
            }
        }
        for k in (0..n).rev() {
            if !whole[k] && graph.single(k) {
                let next = graph.successors[k][0];
                if next < n && whole[next] && graph.predecessors[next] == [k] {
                    whole[k] = true;
                    changed = true;
                }
            }
        }
    }
    whole
}

/// A product that may be paired: FP16, INT8 (`int8_tc`), FP8 (`aligned_rows`), or BF16
/// (`bf16_ptx_tc`), in place or zero-initialized, not under a predicate.
struct Candidate<'a> {
    kind: PairKind,
    d: Vec<&'a str>,
    /// Initial C value for each of the four accumulator slots (a register or `"0f00000000"`).
    c_init: Vec<&'a str>,
    /// Distinct non-zero accumulator registers read from `c` (`c[i]` when not known-zero).
    c_reads: Vec<&'a str>,
    /// Canonical `ldmatrix` destination names where `a_from_ld[f]`, else raw register names.
    a: Vec<&'a str>,
    /// Raw A operand names as written in the instruction (for write-hazard checks).
    raw_a: Vec<&'a str>,
    /// Canonical `ldmatrix` destination names where `b_from_ld[f]`, else raw register names.
    b: Vec<&'a str>,
    /// Raw B operand names as written in the instruction.
    raw_b: Vec<&'a str>,
    a_from_ld: Vec<bool>,
    b_from_ld: Vec<bool>,
    /// Whether each `m16n8k8` half's B comes from `ldmatrix.trans`.
    transposed: Vec<bool>,
}

fn candidate<'a>(
    instruction: &Instruction<'a>,
    plan: &Plan<'a>,
    local_zeros: &HashSet<&'a str>,
    options: Options,
) -> Option<Candidate<'a>> {
    if instruction.guarded || !instruction.opcode.starts_with("mma.") {
        return None;
    }
    let parsed = parse(instruction.opcode, instruction.operands, &plan.constants16).ok()?;
    let (kind, d, raw_a, raw_b, c, require_ld, allow_trans_b) = match parsed {
        Tensor::Product {
            half: false,
            d,
            a,
            b,
            c,
        } if options.aligned_rows => (
            PairKind::Fp16,
            d,
            a,
            b,
            c,
            !options.pair_trans_b,
            options.pair_trans_b,
        ),
        Tensor::Product {
            half: true,
            d,
            a,
            b,
            c,
        } if options.pair_trans_b => (
            PairKind::Fp16Half,
            d,
            a,
            b,
            c,
            false,
            options.pair_trans_b,
        ),
        Tensor::AmpereBytes {
            types,
            satfinite,
            d,
            a,
            b,
            c,
        } if options.int8_tc => {
            let (a_elem, b_elem) = ByteElement::from_dp4a_types(&types);
            (
                PairKind::Int8 {
                    a: a_elem,
                    b: b_elem,
                    satfinite,
                },
                d,
                a,
                b,
                c,
                false,
                false,
            )
        }
        Tensor::Fp8Product {
            half: false,
            a_type,
            b_type,
            d,
            a,
            b,
            c,
        } if options.aligned_rows => (
            PairKind::Fp8 {
                a: ByteElement::from_fp8(a_type),
                b: ByteElement::from_fp8(b_type),
            },
            d,
            a,
            b,
            c,
            false,
            false,
        ),
        Tensor::Sums {
            element: Element::Bf16,
            d,
            a,
            b,
            c,
        } if options.bf16_ptx_tc || options.bf16_fast_tc => {
            (PairKind::Bf16Tc, d, a, b, c, false, options.pair_trans_b)
        }
        _ => return None,
    };
    let acc_len = if kind == PairKind::Fp16Half { 2 } else { 4 };
    if d.len() != acc_len || c.len() != acc_len || raw_a.len() != 2 * raw_b.len() || d.contains(&"_") {
        return None;
    }
    let distinct = d.iter().collect::<HashSet<_>>().len() == d.len();
    if !distinct || d.iter().any(|r| raw_a.contains(r) || raw_b.contains(r)) {
        return None;
    }
    let mut a_from_ld = Vec::with_capacity(raw_b.len());
    let mut b_from_ld = Vec::with_capacity(raw_b.len());
    let mut transposed = Vec::with_capacity(raw_b.len());
    for (a_pair, &b_reg) in raw_a.chunks(2).zip(&raw_b) {
        let a_ok = options.aligned_rows
            && match (plan.origins.get(a_pair[0]), plan.origins.get(a_pair[1])) {
                (Some(first), Some(second)) => first.statement == second.statement && !first.transposed,
                _ => false,
            };
        let (b_ok, b_trans) = if options.aligned_rows {
            match plan.origins.get(b_reg) {
                Some(origin) if !origin.transposed => (true, false),
                Some(origin) if origin.transposed && allow_trans_b => (true, true),
                _ => (false, false),
            }
        } else {
            (false, false)
        };
        if require_ld && !(a_ok && b_ok) {
            return None;
        }
        a_from_ld.push(a_ok);
        b_from_ld.push(b_ok);
        transposed.push(b_trans);
    }
    let mut c_init = Vec::with_capacity(4);
    let mut c_reads = Vec::with_capacity(4);
    for (i, (&di, &ci)) in d.iter().zip(&c).enumerate() {
        if di == ci {
            c_init.push(di);
            c_reads.push(di);
        } else if super::plan::is_zero_literal(ci) || plan.zeros.contains(ci) || local_zeros.contains(ci) {
            c_init.push("0f00000000");
        } else if kind != PairKind::Fp16Half
            && let Some(reg) = scan::register(ci)
            && !d.iter().enumerate().any(|(j, &dj)| j != i && dj == reg)
        {
            c_init.push(reg);
            if !c_reads.contains(&reg) {
                c_reads.push(reg);
            }
        } else {
            return None;
        }
    }
    let mut a = Vec::with_capacity(raw_a.len());
    for (f, a_pair) in raw_a.chunks(2).enumerate() {
        if a_from_ld[f] {
            a.push(plan.origin_reg_src(a_pair[0]));
            a.push(plan.origin_reg_src(a_pair[1]));
        } else {
            a.push(a_pair[0]);
            a.push(a_pair[1]);
        }
    }
    let b: Vec<&'a str> = raw_b
        .iter()
        .enumerate()
        .map(|(f, &reg)| if b_from_ld[f] { plan.origin_reg_src(reg) } else { reg })
        .collect();
    if d.iter().any(|r| a.contains(r) || b.contains(r)) {
        return None;
    }
    Some(Candidate {
        kind,
        d,
        c_init,
        c_reads,
        a,
        raw_a,
        b,
        raw_b,
        a_from_ld,
        b_from_ld,
        transposed,
    })
}

/// A literal that a `mov` can write: the same value in every lane.
pub(super) fn literal(operand: &str) -> bool {
    let digits = operand.strip_prefix('-').unwrap_or(operand);
    let float = |prefix: &str| {
        digits
            .strip_prefix(prefix)
            .is_some_and(|hex| hex.len() == 8 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
    };
    integer(digits).is_some() || float("0f") || float("0F")
}

/// The register an unguarded `mov` of 32 bits writes into S, when what it copies keeps the state of
/// S: a literal, a register of S, or a register that holds one literal in every lane (`uniform` or
/// `local_uniform`). Also the register of S it copies, if any.
fn copy_into<'a>(
    instruction: &Instruction<'a>,
    registers: &HashSet<&'a str>,
    uniform: &HashSet<&str>,
    local_uniform: &HashSet<&str>,
) -> Option<(&'a str, Option<&'a str>)> {
    if instruction.guarded || !matches!(instruction.opcode, "mov.b32" | "mov.u32" | "mov.s32" | "mov.f32") {
        return None;
    }
    let [destination, source] = scan::split_operands(instruction.operands)[..] else {
        return None;
    };
    let destination = scan::register(destination).filter(|name| registers.contains(name))?;
    match scan::register(source) {
        Some(source) if uniform.contains(source) || local_uniform.contains(source) => Some((destination, None)),
        Some(source) if registers.contains(source) => Some((destination, Some(source))),
        Some(_) => None,
        None => literal(source).then_some((destination, None)),
    }
}

/// Update `local_uniform` (registers known to hold the same 32-bit literal in every lane within
/// the current straight-line basic block) after executing `instruction`.
fn update_local_uniform<'a>(
    local_uniform: &mut HashSet<&'a str>,
    instruction: &Instruction<'a>,
    uniform: &HashSet<&str>,
) {
    if instruction.flow == Flow::Call {
        local_uniform.clear();
        return;
    }
    let set_dst = if !instruction.guarded
        && matches!(instruction.opcode, "mov.b32" | "mov.u32" | "mov.s32" | "mov.f32")
        && let [dst, src] = scan::split_operands(instruction.operands).as_slice()
        && let Some(dst) = scan::register(dst)
        && (literal(src)
            || scan::register(src).is_some_and(|r| uniform.contains(r) || local_uniform.contains(r)))
    {
        Some(dst)
    } else {
        None
    };
    for name in scan::names(first_operand(instruction.operands)) {
        local_uniform.remove(name);
    }
    if let Some(dst) = set_dst {
        local_uniform.insert(dst);
    }
}

/// Source operand count for pure lane-independent 32-bit FP32 ALU instructions that can execute
/// directly in Q layout on paired accumulators (e.g. FlashAttention `O *= alpha`).
fn q_alu_arity(opcode: &str) -> Option<usize> {
    match opcode {
        "mul.f32"
        | "mul.rn.f32"
        | "mul.rz.f32"
        | "mul.rm.f32"
        | "mul.rp.f32"
        | "mul.ftz.f32"
        | "mul.rn.ftz.f32"
        | "mul.rz.ftz.f32"
        | "mul.rm.ftz.f32"
        | "mul.rp.ftz.f32"
        | "add.f32"
        | "add.rn.f32"
        | "add.rz.f32"
        | "add.rm.f32"
        | "add.rp.f32"
        | "add.ftz.f32"
        | "add.rn.ftz.f32"
        | "add.rz.ftz.f32"
        | "add.rm.ftz.f32"
        | "add.rp.ftz.f32"
        | "sub.f32"
        | "sub.rn.f32"
        | "sub.rz.f32"
        | "sub.rm.f32"
        | "sub.rp.f32"
        | "sub.ftz.f32"
        | "sub.rn.ftz.f32"
        | "sub.rz.ftz.f32"
        | "sub.rm.ftz.f32"
        | "sub.rp.ftz.f32" => Some(2),
        "fma.rn.f32"
        | "fma.rz.f32"
        | "fma.rm.f32"
        | "fma.rp.f32"
        | "fma.rn.ftz.f32"
        | "fma.rz.ftz.f32"
        | "fma.rm.ftz.f32"
        | "fma.rp.ftz.f32" => Some(3),
        _ => None,
    }
}

fn q_alu_op<'a>(
    instruction: &Instruction<'a>,
    is_whole: bool,
    registers: &HashSet<&'a str>,
    uniform: &HashSet<&str>,
    local_uniform: &HashSet<&str>,
    clean: &dyn Fn(&str) -> bool,
) -> Option<QAlu<'a>> {
    if !is_whole || instruction.guarded || instruction.flow != Flow::Next {
        return None;
    }
    let arity = q_alu_arity(instruction.opcode)?;
    let ops = scan::split_operands(instruction.operands);
    if ops.len() != 1 + arity {
        return None;
    }
    let dst = scan::register(ops[0]).filter(|name| registers.contains(name))?;
    let mut sources = Vec::with_capacity(arity);
    for &op in &ops[1..] {
        if let Some(reg) = scan::register(op) {
            if registers.contains(reg) || uniform.contains(reg) || local_uniform.contains(reg) {
                sources.push((reg, false));
            } else if clean(reg) {
                sources.push((reg, true));
            } else {
                return None;
            }
        } else if literal(op) {
            sources.push((op, false));
        } else {
            return None;
        }
    }
    Some(QAlu { dst, sources })
}

/// Returns true when the PTX instruction's first operand is a destination register written by the
/// instruction (as opposed to a read-only address, branch target, barrier, or side-effect operand).
fn writes_first_operand(instruction: &Instruction<'_>) -> bool {
    let first = first_operand(instruction.operands).trim_start();
    if first.starts_with('[') {
        return false;
    }
    let head = instruction.opcode.split('.').next().unwrap_or(instruction.opcode);
    if head == "call" {
        return first.starts_with('(');
    }
    !matches!(
        head,
        "st"
            | "stmatrix"
            | "red"
            | "prefetch"
            | "prefetchu"
            | "bra"
            | "brx"
            | "cp"
            | "bar"
            | "barrier"
            | "mbarrier"
            | "fence"
            | "membar"
            | "discard"
            | "applypriority"
            | "trap"
            | "exit"
            | "ret"
            | "brkpt"
            | "nanosleep"
            | "pmevent"
            | "setmaxnreg"
            | "wgmma"
    )
}

/// The registers of S that the instruction reads. For instructions that write their first operand,
/// reads are everything after the first operand; for instructions whose first operand is read-only
/// (e.g. stores, reductions, prefetches, branches), all operands are scanned. Registers currently
/// known to hold a lane-uniform literal (`local_uniform`) have the same value in both layouts and
/// need no conversion.
fn read<'a>(
    instruction: &Instruction<'a>,
    registers: &HashSet<&'a str>,
    local_uniform: &HashSet<&str>,
) -> Vec<&'a str> {
    let rest = if writes_first_operand(instruction) {
        let first = first_operand(instruction.operands);
        &instruction.operands[first.len()..]
    } else {
        instruction.operands
    };
    let mut found: Vec<&str> = Vec::new();
    for name in scan::names(rest) {
        if registers.contains(name) && !local_uniform.contains(name) && !found.contains(&name) {
            found.push(name);
        }
    }
    found
}

/// The pairs of a function body, from the plan of its products and operands. `clean`: the register
/// is declared in the body with 32 bits and not declared again in a block. `uniform`: registers that
/// hold one literal wherever they are read (written once, by an unguarded `mov` of it).
pub(super) fn plan<'a>(
    text: &'a str,
    items: &[Item],
    plan: &Plan<'a>,
    clean: &dyn Fn(&str) -> bool,
    uniform: &HashSet<&str>,
    options: Options,
    whole_entry: bool,
) -> Pairs<'a> {
    let allow_trans_b = options.pair_trans_b;
    let Some(graph) = Graph::new(text, items) else {
        return Pairs::default();
    };
    let n = graph.instructions.len();
    let mut local_zeros: HashSet<&'a str> = HashSet::new();
    let mut candidates: Vec<Option<Candidate>> = Vec::with_capacity(n);
    for (k, instruction) in graph.instructions.iter().enumerate() {
        if k == 0 || graph.predecessors[k] != [k - 1] || instruction.scope {
            local_zeros.clear();
        }
        candidates.push(candidate(instruction, plan, &local_zeros, options));
        let zero_mov = if !instruction.guarded
            && matches!(instruction.opcode, "mov.b32" | "mov.u32" | "mov.s32" | "mov.f32")
            && let [dst, val] = scan::split_operands(instruction.operands).as_slice()
            && let Some(dst) = scan::register(dst)
            && (super::plan::is_zero_literal(val) || plan.zeros.contains(val) || local_zeros.contains(val))
        {
            Some(dst)
        } else {
            None
        };
        for name in scan::names(first_operand(instruction.operands)) {
            local_zeros.remove(name);
        }
        if let Some(dst) = zero_mov {
            local_zeros.insert(dst);
        }
    }
    if candidates.iter().flatten().count() < 2 {
        return Pairs::default();
    }
    // Two products (or matching K-accumulation chains on the same D_x / D_y) with the same A,
    // the first computed at the second: straight-line code between them, nothing between that
    // names D_x (except later steps of the same K-chain) or writes/loads its operands again.
    let mut partner: Vec<Option<usize>> = vec![None; n];
    let mut found: Vec<(usize, usize)> = Vec::new();
    let operands_match = |x: &Candidate<'_>, y: &Candidate<'_>| {
        y.kind == x.kind
            && y.a == x.a
            && y.a_from_ld == x.a_from_ld
            && y.b.len() == x.b.len()
            && y.transposed == x.transposed
            && y.d.iter().all(|register| {
                !x.d.contains(register)
                    && !x.c_reads.contains(register)
                    && !x.raw_a.contains(register)
                    && !x.raw_b.contains(register)
                    && !x.a.contains(register)
                    && !x.b.contains(register)
            })
            && x.d.iter().all(|register| {
                !y.c_reads.contains(register) && !y.raw_b.contains(register) && !y.b.contains(register)
            })
    };
    let collect_loads = |c: &Candidate<'_>, loads: &mut HashSet<usize>| {
        for register in c.a.iter().chain(&c.b) {
            if let Some(origin) = plan.origins.get(register) {
                loads.insert(origin.statement);
            }
        }
    };
    for k in 0..n {
        let Some(x0) = &candidates[k] else { continue };
        if partner[k].is_some() {
            continue;
        }
        let mut xs: Vec<usize> = vec![k];
        let mut loads: HashSet<usize> = HashSet::new();
        collect_loads(x0, &mut loads);
        let allow_chain = x0.c_reads.is_empty() || x0.c_reads == x0.d;
        for j in k + 1..n {
            if graph.predecessors[j] != [j - 1] || graph.instructions[j].scope {
                break;
            }
            if let Some(y0) = &candidates[j]
                && partner[j].is_none()
                && operands_match(x0, y0)
            {
                if xs.len() == 1 {
                    partner[k] = Some(j);
                    partner[j] = Some(k);
                    found.push((k, j));
                    break;
                }
                // Match the remaining steps `xs[1..]` against a matching K-chain on `y0.d`.
                if y0.c_reads.is_empty() || y0.c_reads == y0.d {
                    let mut ys: Vec<usize> = vec![j];
                    let mut next_step = 1usize;
                    let mut m = j + 1;
                    while m < n && next_step < xs.len() {
                        if graph.predecessors[m] != [m - 1] || graph.instructions[m].scope {
                            break;
                        }
                        let x_cur = candidates[xs[next_step]].as_ref().unwrap();
                        if let Some(ym) = &candidates[m]
                            && partner[m].is_none()
                            && ym.d == y0.d
                            && ym.c_reads == y0.d
                            && operands_match(x_cur, ym)
                        {
                            ys.push(m);
                            next_step += 1;
                            m += 1;
                            continue;
                        }
                        let between = &graph.instructions[m];
                        if between.flow != Flow::Next
                            || scan::names(between.operands).any(|name| x0.d.contains(&name) || y0.d.contains(&name))
                            || loads.contains(&between.item)
                            || scan::names(first_operand(between.operands)).any(|name| {
                                xs[next_step..].iter().any(|&xi| {
                                    let xc = candidates[xi].as_ref().unwrap();
                                    xc.raw_a.contains(&name)
                                        || xc.raw_b.contains(&name)
                                        || xc.a.contains(&name)
                                        || xc.b.contains(&name)
                                })
                            })
                        {
                            break;
                        }
                        m += 1;
                    }
                    if ys.len() == xs.len() {
                        for (&xi, &yi) in xs.iter().zip(&ys) {
                            partner[xi] = Some(yi);
                            partner[yi] = Some(xi);
                            found.push((xi, yi));
                        }
                        break;
                    }
                }
            }
            // Check if `j` is the next K-step accumulating in-place into the same `x0.d`.
            if allow_chain
                && let Some(xm) = &candidates[j]
                && partner[j].is_none()
                && xm.kind == x0.kind
                && xm.d == x0.d
                && xm.c_reads == x0.d
                && xm.b.len() == x0.b.len()
                && xm.a_from_ld == x0.a_from_ld
                && xm.transposed == x0.transposed
            {
                xs.push(j);
                collect_loads(xm, &mut loads);
                continue;
            }
            let between = &graph.instructions[j];
            if between.flow != Flow::Next
                || scan::names(between.operands).any(|name| x0.d.contains(&name))
                || loads.contains(&between.item)
                || scan::names(first_operand(between.operands)).any(|name| {
                    xs.iter().any(|&xi| {
                        let xc = candidates[xi].as_ref().unwrap();
                        xc.c_reads.contains(&name)
                            || xc.raw_a.contains(&name)
                            || xc.raw_b.contains(&name)
                            || xc.a.contains(&name)
                            || xc.b.contains(&name)
                    })
                })
            {
                break;
            }
        }
    }
    if found.is_empty() {
        return Pairs::default();
    }
    // The registers of the pairs that stand (S), until every writer and every reader is shown to
    // keep their state; a pair that one does not is dropped, and S is looked at again.
    let whole = whole_places(&graph, whole_entry);
    let destinations = |&(k, j): &(usize, usize)| {
        let (x, y) = (candidates[k].as_ref(), candidates[j].as_ref());
        x.into_iter().chain(y).flat_map(|c| c.d.iter().copied())
    };
    // Forward layout dataflow lattice for registers in `S`:
    //   0 = Uninit, 1 = Both (lane-uniform literal), 2 = Q (paired layout),
    //   3 = Normal (reused by ordinary PTX), 4 = Conflict (Q mixed with Normal).
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Layout {
        Uninit,
        Both,
        Q,
        Normal,
        Conflict,
    }
    let join_layout = |a: Layout, b: Layout| match (a, b) {
        (Layout::Uninit, x) | (x, Layout::Uninit) => x,
        (Layout::Conflict, _) | (_, Layout::Conflict) => Layout::Conflict,
        (Layout::Both, x) | (x, Layout::Both) => x,
        (Layout::Q, Layout::Q) => Layout::Q,
        (Layout::Normal, Layout::Normal) => Layout::Normal,
        (Layout::Q, Layout::Normal) | (Layout::Normal, Layout::Q) => Layout::Conflict,
    };

    let mut standing = vec![true; found.len()];
    let (registers, int8_registers, paired, numbered, number, layout_in) = loop {
        let mut registers: HashSet<&str> = HashSet::new();
        let mut int8_registers: HashSet<&str> = HashSet::new();
        let mut paired: HashSet<usize> = HashSet::new();
        for (pair, ends) in found.iter().enumerate() {
            if standing[pair] {
                registers.extend(destinations(ends));
                if candidates[ends.0]
                    .as_ref()
                    .is_some_and(|c| matches!(c.kind, PairKind::Int8 { .. } | PairKind::Fp16Half))
                {
                    int8_registers.extend(destinations(ends));
                }
                paired.extend([ends.0, ends.1]);
            }
        }
        let mut numbered: Vec<&str> = registers.iter().copied().collect();
        numbered.sort_unstable();
        let number: HashMap<&str, usize> = numbered.iter().enumerate().map(|(at, name)| (*name, at)).collect();
        let m = numbered.len();

        // Precompute local_uniform at each instruction for copy_into / q_alu_op.
        let mut local_uni_at: Vec<HashSet<&'a str>> = Vec::with_capacity(n);
        let mut cur_lu: HashSet<&'a str> = HashSet::new();
        for (k, instruction) in graph.instructions.iter().enumerate() {
            if k == 0 || graph.predecessors[k] != [k - 1] || instruction.scope {
                cur_lu.clear();
            }
            local_uni_at.push(cur_lu.clone());
            update_local_uniform(&mut cur_lu, instruction, uniform);
        }

        // Forward fixpoint: layout_in[k][r] = layout of register r entering instruction k.
        // In PTX `.reg` registers have no live-in values at function entry (inputs enter via
        // `ld.param` / `mov`, which set `Normal` or `Both`), so entry state is `Uninit`.
        let mut layout_in: Vec<Vec<Layout>> = vec![vec![Layout::Uninit; m]; n];
        let mut layout_out: Vec<Vec<Layout>> = vec![vec![Layout::Uninit; m]; n];
        let mut changed = true;
        while changed {
            changed = false;
            for k in 0..n {
                let mut state = vec![Layout::Uninit; m];
                for &p in &graph.predecessors[k] {
                    if p < n {
                        for r in 0..m {
                            state[r] = join_layout(state[r], layout_out[p][r]);
                        }
                    }
                }
                if state != layout_in[k] {
                    layout_in[k] = state.clone();
                    changed = true;
                }
                let instruction = &graph.instructions[k];
                let lu = &local_uni_at[k];
                if paired.contains(&k) {
                    if let Some(c) = &candidates[k] {
                        for &dst in &c.d {
                            if let Some(&idx) = number.get(dst) {
                                state[idx] = Layout::Q;
                            }
                        }
                    }
                } else if let Some((dst, src)) = copy_into(instruction, &registers, uniform, lu) {
                    if let Some(&d_idx) = number.get(dst) {
                        state[d_idx] = match src {
                            None => Layout::Both,
                            Some(s) => number.get(s).map_or(Layout::Normal, |&s_idx| state[s_idx]),
                        };
                    }
                } else if allow_trans_b
                    && let Some(alu) = q_alu_op(instruction, whole[k], &registers, uniform, lu, clean)
                    && !int8_registers.contains(alu.dst)
                {
                    if let Some(&d_idx) = number.get(alu.dst) {
                        let mut acc = Layout::Both;
                        let mut has_q_src = false;
                        for &(s, perm) in &alu.sources {
                            if !perm && let Some(&s_idx) = number.get(s) {
                                if state[s_idx] == Layout::Q {
                                    has_q_src = true;
                                }
                                acc = join_layout(acc, state[s_idx]);
                            }
                        }
                        state[d_idx] = match acc {
                            Layout::Conflict => Layout::Conflict,
                            Layout::Q if has_q_src => Layout::Q,
                            _ => Layout::Normal,
                        };
                    }
                } else if writes_first_operand(instruction) {
                    for name in scan::names(first_operand(instruction.operands)) {
                        if let Some(&idx) = number.get(name) {
                            state[idx] = if instruction.guarded {
                                join_layout(state[idx], Layout::Normal)
                            } else {
                                Layout::Normal
                            };
                        }
                    }
                }
                if state != layout_out[k] {
                    layout_out[k] = state;
                    changed = true;
                }
            }
        }

        let mut bad: HashSet<&str> = registers.iter().copied().filter(|name| !clean(name)).collect();
        let mut bad_pair = vec![false; found.len()];
        for (pair, &(k, j)) in found.iter().enumerate() {
            if !standing[pair] {
                continue;
            }
            for idx_i in [k, j] {
                if let Some(c) = &candidates[idx_i] {
                    for &cr in &c.c_reads {
                        let ok = if let Some(&r_idx) = number.get(cr) {
                            matches!(layout_in[idx_i][r_idx], Layout::Uninit | Layout::Q | Layout::Both)
                        } else {
                            uniform.contains(cr) || local_uni_at[idx_i].contains(cr)
                        };
                        if !ok {
                            bad_pair[pair] = true;
                        }
                    }
                }
            }
        }
        for (k, instruction) in graph.instructions.iter().enumerate() {
            let lu = &local_uni_at[k];
            if paired.contains(&k) || copy_into(instruction, &registers, uniform, lu).is_some() {
                continue;
            }
            if allow_trans_b
                && let Some(alu) = q_alu_op(instruction, whole[k], &registers, uniform, lu, clean)
                && !int8_registers.contains(alu.dst)
            {
                let mut acc = Layout::Both;
                for &(s, perm) in &alu.sources {
                    if !perm && let Some(&s_idx) = number.get(s) {
                        acc = join_layout(acc, layout_in[k][s_idx]);
                    }
                }
                if acc == Layout::Conflict {
                    bad.insert(alu.dst);
                }
                continue;
            }
            if !allow_trans_b && writes_first_operand(instruction) {
                bad.extend(scan::names(first_operand(instruction.operands)).filter(|name| registers.contains(name)));
            }
            for r in read(instruction, &registers, lu) {
                let st = layout_in[k][number[r]];
                if st == Layout::Conflict
                    || (matches!(st, Layout::Q | Layout::Uninit) && (!whole[k] || instruction.flow != Flow::Next))
                {
                    bad.insert(r);
                }
            }
        }
        let mut dropped = false;
        for (pair, ends) in found.iter().enumerate() {
            if standing[pair] && (bad_pair[pair] || destinations(ends).any(|name| bad.contains(name))) {
                standing[pair] = false;
                dropped = true;
            }
        }
        if !dropped {
            break (registers, int8_registers, paired, numbered, number, layout_in);
        }
    };
    if registers.is_empty() {
        return Pairs::default();
    }
    // Which registers of S may be read in Q-layout after each instruction (liveness, on every way).
    let words = numbered.len().div_ceil(64);
    let set = |names: &mut dyn Iterator<Item = &str>| {
        let mut bits = vec![0u64; words];
        for name in names {
            if let Some(&at) = number.get(name) {
                bits[at / 64] |= 1 << (at % 64);
            }
        }
        bits
    };
    let mut uses: Vec<Vec<u64>> = Vec::with_capacity(n);
    let mut defines: Vec<Vec<u64>> = Vec::with_capacity(n);
    let mut local_uniform: HashSet<&'a str> = HashSet::new();
    for (k, instruction) in graph.instructions.iter().enumerate() {
        if k == 0 || graph.predecessors[k] != [k - 1] || instruction.scope {
            local_uniform.clear();
        }
        if paired.contains(&k) {
            let mut used = candidates[k].iter().flat_map(|c| c.c_reads.iter().copied());
            let mut defined = candidates[k].iter().flat_map(|c| c.d.iter().copied());
            uses.push(set(&mut used));
            defines.push(set(&mut defined));
        } else if let Some((destination, source)) = copy_into(instruction, &registers, uniform, &local_uniform) {
            uses.push(set(&mut source.into_iter()));
            defines.push(set(&mut std::iter::once(destination)));
        } else if allow_trans_b
            && let Some(alu) = q_alu_op(instruction, whole[k], &registers, uniform, &local_uniform, clean)
            && !int8_registers.contains(alu.dst)
            && alu.sources.iter().any(|&(s, perm)| {
                !perm && number.get(s).is_some_and(|&idx| layout_in[k][idx] == Layout::Q)
            })
        {
            let mut used = alu.sources.iter().filter_map(|&(src, perm)| {
                (!perm && number.get(src).is_some_and(|&idx| layout_in[k][idx] == Layout::Q)).then_some(src)
            });
            uses.push(set(&mut used));
            defines.push(set(&mut std::iter::once(alu.dst)));
        } else {
            let mut q_reads = read(instruction, &registers, &local_uniform)
                .into_iter()
                .filter(|r| layout_in[k][number[r]] == Layout::Q);
            uses.push(set(&mut q_reads));
            if writes_first_operand(instruction) && !instruction.guarded {
                let mut normal_defs = scan::names(first_operand(instruction.operands)).filter(|r| registers.contains(r));
                defines.push(set(&mut normal_defs));
            } else {
                defines.push(vec![0u64; words]);
            }
        }
        update_local_uniform(&mut local_uniform, instruction, uniform);
    }
    let mut live_in: Vec<Vec<u64>> = vec![vec![0; words]; n + 1];
    let mut changed = true;
    while changed {
        changed = false;
        for k in (0..n).rev() {
            let mut live: Vec<u64> = vec![0; words];
            for &s in &graph.successors[k] {
                for (word, bits) in live.iter_mut().zip(&live_in[s]) {
                    *word |= bits;
                }
            }
            for ((word, used), defined) in live.iter_mut().zip(&uses[k]).zip(&defines[k]) {
                *word = (*word & !defined) | used;
            }
            if live != live_in[k] {
                live_in[k] = live;
                changed = true;
            }
        }
    }
    let mut pairs = Pairs::default();
    let mut local_uniform: HashSet<&'a str> = HashSet::new();
    for (k, instruction) in graph.instructions.iter().enumerate() {
        if k == 0 || graph.predecessors[k] != [k - 1] || instruction.scope {
            local_uniform.clear();
        }
        if paired.contains(&k) || copy_into(instruction, &registers, uniform, &local_uniform).is_some() {
            // stays in Q layout untouched
        } else if allow_trans_b
            && let Some(alu) = q_alu_op(instruction, whole[k], &registers, uniform, &local_uniform, clean)
            && !int8_registers.contains(alu.dst)
            && alu.sources.iter().any(|&(s, perm)| {
                !perm && number.get(s).is_some_and(|&idx| layout_in[k][idx] == Layout::Q)
            })
        {
            pairs.q_alu.insert(instruction.item, alu);
        } else {
            let reads: Vec<&str> = read(instruction, &registers, &local_uniform)
                .into_iter()
                .filter(|r| layout_in[k][number[r]] == Layout::Q)
                .collect();
            if !reads.is_empty() {
                // (A reader is an instruction after which control goes to the next one: see above.)
                let later = &live_in[k + 1];
                let again: Vec<&str> = reads
                    .iter()
                    .copied()
                    .filter(|name| later[number[name] / 64] & (1 << (number[name] % 64)) != 0)
                    .collect();
                pairs.before.insert(instruction.item, reads);
                if !again.is_empty() {
                    pairs.after.insert(instruction.item, again);
                }
            }
        }
        update_local_uniform(&mut local_uniform, instruction, uniform);
    }
    for (pair, &(k, j)) in found.iter().enumerate() {
        let (Some(x), Some(y)) = (&candidates[k], &candidates[j]) else {
            continue;
        };
        if !standing[pair] {
            continue;
        }
        let mut bx = Vec::with_capacity(x.b.len());
        let mut by = Vec::with_capacity(y.b.len());
        let mut b_from_ld = Vec::with_capacity(x.b.len());
        for (f, a) in x.a.chunks(2).enumerate() {
            let row = (a[0], a[1]);
            *pairs.q_rows_uses.entry(row).or_insert(0) += 1;
            if x.a_from_ld[f] {
                if !pairs.rows.contains(&row) {
                    pairs.rows.push(row);
                }
            } else {
                pairs.plain_operands.insert(a[0]);
                pairs.plain_operands.insert(a[1]);
                pairs.plain_operands.insert(plan.origin_reg_src(a[0]));
                pairs.plain_operands.insert(plan.origin_reg_src(a[1]));
            }
            let both_b_ld = x.b_from_ld[f] && y.b_from_ld[f];
            b_from_ld.push(both_b_ld);
            let (bxf, byf) = if both_b_ld {
                (x.b[f], y.b[f])
            } else {
                pairs.plain_operands.insert(x.b[f]);
                pairs.plain_operands.insert(y.b[f]);
                pairs.plain_operands.insert(x.raw_b[f]);
                pairs.plain_operands.insert(y.raw_b[f]);
                (x.raw_b[f], y.raw_b[f])
            };
            bx.push(bxf);
            by.push(byf);
            let col = (bxf, byf);
            *pairs.q_cols_uses.entry(col).or_insert(0) += 1;
            if both_b_ld {
                let target = if x.transposed[f] {
                    &mut pairs.trans_cols
                } else {
                    &mut pairs.cols
                };
                if !target.contains(&col) {
                    target.push(col);
                }
            }
        }
        pairs.first.insert(graph.instructions[k].item);
        pairs.second.insert(
            graph.instructions[j].item,
            Pair {
                kind: x.kind,
                x: x.d.clone(),
                y: y.d.clone(),
                cx: x.c_init.clone(),
                cy: y.c_init.clone(),
                a: x.a.clone(),
                bx,
                by,
                a_from_ld: x.a_from_ld.clone(),
                b_from_ld,
                transposed: x.transposed.clone(),
            },
        );
    }

    // Per-basic-block backward liveness of byte-pair `QRowsByte` and `QColsByte` operands so dead
    // `A` rows and dead `B` cols are evicted immediately after their last consumer in the block.
    let mut seen_rows: HashSet<(&'a str, &'a str)> = HashSet::new();
    let mut seen_cols: HashSet<(&'a str, &'a str)> = HashSet::new();
    for k in (0..n).rev() {
        let instr = &graph.instructions[k];
        if instr.flow != Flow::Next {
            seen_rows.clear();
            seen_cols.clear();
        }
        if let Some(p) = pairs.second.get(&instr.item)
            && matches!(p.kind, PairKind::Int8 { .. } | PairKind::Fp8 { .. } | PairKind::Bf16Tc)
        {
            for f in (0..p.bx.len()).rev() {
                let rk = (p.a[2 * f], p.a[2 * f + 1]);
                if !seen_rows.insert(rk) {
                    pairs.has_later_q_rows.insert((instr.item, f));
                }
                let ck = (p.bx[f], p.by[f]);
                if !seen_cols.insert(ck) {
                    pairs.has_later_q_cols.insert((instr.item, f));
                }
            }
        } else if !pairs.first.contains(&instr.item) {
            for written_name in scan::names(first_operand(instr.operands)) {
                seen_rows.retain(|&(r0, r1)| r0 != written_name && r1 != written_name);
                seen_cols.retain(|&(c0, c1)| c0 != written_name && c1 != written_name);
            }
        }
        if k == 0 || graph.predecessors[k] != [k - 1] || instr.scope {
            seen_rows.clear();
            seen_cols.clear();
        }
    }

    // Coalesce consecutive straight-line `PairKind::Bf16Tc` pairs (up to 16 pairs and <= 64 unique
    // 32-bit operand words) into tile-guarded groups when `bf16_ptx_tc && !bf16_fast_tc`.
    if options.bf16_ptx_tc && !options.bf16_fast_tc {
        let mut group: Vec<usize> = Vec::new();
        let mut group_acc: HashSet<&'a str> = HashSet::new();
        let mut group_src: HashSet<&'a str> = HashSet::new();
        let mut group_ld: HashSet<usize> = HashSet::new();
        let mut group_words: HashSet<(&'a str, &'a str, bool, bool)> = HashSet::new();
        let flush_group = |group: &mut Vec<usize>,
                           group_acc: &mut HashSet<&'a str>,
                           group_src: &mut HashSet<&'a str>,
                           group_ld: &mut HashSet<usize>,
                           group_words: &mut HashSet<(&'a str, &'a str, bool, bool)>,
                           pairs: &mut Pairs<'a>| {
            if let Some(&anchor) = group.last() {
                for &member in &group[..group.len() - 1] {
                    pairs.bf16_group_member.insert(member);
                }
                pairs.bf16_groups.insert(anchor, std::mem::take(group));
                group_acc.clear();
                group_src.clear();
                group_ld.clear();
                group_words.clear();
            }
        };
        for (k, instr) in graph.instructions.iter().enumerate() {
            if !group.is_empty() && (k == 0 || graph.predecessors[k] != [k - 1] || instr.scope) {
                flush_group(
                    &mut group,
                    &mut group_acc,
                    &mut group_src,
                    &mut group_ld,
                    &mut group_words,
                    &mut pairs,
                );
            }
            let bf16_info = pairs
                .second
                .get(&instr.item)
                .filter(|p| p.kind == PairKind::Bf16Tc)
                .map(|p| {
                    let mut pair_words = Vec::with_capacity(p.bx.len() * 2);
                    for f in 0..p.bx.len() {
                        pair_words.push((p.a[2 * f], p.a[2 * f + 1], false, false));
                        pair_words.push((p.bx[f], p.by[f], true, p.b_from_ld[f] && p.transposed[f]));
                    }
                    let y_cand = candidates[k].as_ref();
                    let x_cand = partner[k].and_then(|pk| candidates[pk].as_ref());
                    let src_regs: Vec<&'a str> = p
                        .a
                        .iter()
                        .chain(&p.bx)
                        .chain(&p.by)
                        .chain(y_cand.into_iter().flat_map(|c| c.raw_a.iter().chain(&c.raw_b)))
                        .chain(x_cand.into_iter().flat_map(|c| c.raw_a.iter().chain(&c.raw_b)))
                        .copied()
                        .collect();
                    let acc_regs: Vec<&'a str> = p.x.iter().chain(&p.y).copied().collect();
                    (pair_words, acc_regs, src_regs)
                });
            if let Some((pair_words, acc_regs, src_regs)) = bf16_info {
                let mut combined = group_words.clone();
                combined.extend(pair_words.iter().copied());
                let hazard = src_regs.iter().any(|r| group_acc.contains(r))
                    || acc_regs.iter().any(|r| group_src.contains(r));
                if !group.is_empty() && (group.len() >= 16 || combined.len() > 32 || hazard) {
                    flush_group(
                        &mut group,
                        &mut group_acc,
                        &mut group_src,
                        &mut group_ld,
                        &mut group_words,
                        &mut pairs,
                    );
                }
                group_words.extend(pair_words);
                group_acc.extend(acc_regs);
                for r in &src_regs {
                    group_src.insert(*r);
                    if let Some(origin) = plan.origins.get(*r) {
                        group_ld.insert(origin.statement);
                    }
                }
                group.push(instr.item);
                if instr.flow != Flow::Next {
                    flush_group(
                        &mut group,
                        &mut group_acc,
                        &mut group_src,
                        &mut group_ld,
                        &mut group_words,
                        &mut pairs,
                    );
                }
            } else if !group.is_empty() {
                let is_bf16_first = pairs.first.contains(&instr.item)
                    && candidates[k].as_ref().is_some_and(|c| c.kind == PairKind::Bf16Tc);
                let safe_other = instr.flow == Flow::Next
                    && !super::may_change_shared(instr.opcode)
                    && !super::parse::is_tensor(instr.opcode)
                    && !super::parse::is_later(instr.opcode)
                    && instr.opcode != super::TANH
                    && !pairs.before.contains_key(&instr.item)
                    && !pairs.after.contains_key(&instr.item)
                    && !pairs.q_alu.contains_key(&instr.item)
                    && !group_ld.contains(&instr.item)
                    && scan::names(instr.operands).all(|n| !group_acc.contains(n))
                    && scan::names(first_operand(instr.operands)).all(|n| !group_src.contains(n));
                if !is_bf16_first && !safe_other {
                    flush_group(
                        &mut group,
                        &mut group_acc,
                        &mut group_src,
                        &mut group_ld,
                        &mut group_words,
                        &mut pairs,
                    );
                }
            }
        }
        flush_group(
            &mut group,
            &mut group_acc,
            &mut group_src,
            &mut group_ld,
            &mut group_words,
            &mut pairs,
        );
    }

    pairs
}
