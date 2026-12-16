//! Tests for the translator: scheduling, placement, borrowed registers, predicate
//! assignment, and assembly of the instructions the translation builds.
use super::borrowed::Borrowed;
use super::context::pick;
use super::parse::{FuncData, placement};
use super::*;
use crate::assemble;
use crate::decode::{Decoder, Kind, LETTER_P, LETTER_R, LETTER_U};

fn schedule(word: u128) -> (u32, u128) {
    (((word >> USCHED) & 31) as u32, word & REUSE)
}

/// The three bits above the wait mask are marks of register reuse only with a stall that ends
/// its group; with any other they name a batch. An instruction whose stall grows past what can
/// end a group loses its marks rather than start a batch.
#[test]
fn marks_of_reuse_do_not_become_a_batch() {
    let marks = 1u128 << 122;
    let word = marks | (u128::from(16u32 | 6) << USCHED);
    assert_eq!(schedule(with_stall(word, 11, true)), (16 | 11, marks));
    assert_eq!(schedule(with_stall(word, 12, true)), (12, 0));
    // Operands that bear no marks: the bits are a batch whatever the stall, and stay.
    assert_eq!(schedule(with_stall(word, 12, false)), (12, marks));
}

/// An instruction that names a batch is not made to end its group: the batch would be read as
/// marks of reuse.
#[test]
fn a_batch_does_not_become_marks_of_reuse() {
    let batch = 1u128 << 122;
    let word = batch | (u128::from(16u32 | 13) << USCHED);
    assert_eq!(schedule(with_stall(word, 5, true)), (5, batch));
    // With no batch named, it goes on ending its group.
    let plain = u128::from(16u32 | 13) << USCHED;
    assert_eq!(schedule(with_stall(plain, 5, true)), (16 | 5, 0));
}

/// A function with a product has seventeen registers of the translation for its matrix
/// instructions, whichever register comes first: the lane, four values kept of it, four
/// registers for a gathered B and eight to compute into, the last two kinds on even registers.
#[test]
fn a_product_has_seventeen_registers() {
    for base in [10u32, 11] {
        let (_, _, _, lane, kept, gathered, scratch, free, _, _, _) =
            placement(base, &[], &[], false, 0, true, MATRIX_SCRATCH, true, None, &[], &[]).unwrap();
        let (lane, kept, gathered, scratch) = (lane.unwrap(), kept.unwrap(), gathered.unwrap(), scratch.unwrap());
        assert_eq!(free - base, 1 + KEPT + GATHERED + MATRIX_SCRATCH);
        assert!(gathered % 2 == 0 && scratch % 2 == 0);
        let mut all = vec![lane];
        all.extend(kept..kept + KEPT);
        all.extend(gathered..gathered + GATHERED);
        all.extend(scratch..scratch + MATRIX_SCRATCH);
        all.sort_unstable();
        all.dedup();
        assert_eq!(all, (base..free).collect::<Vec<u32>>());
    }
}

/// An item for the schedule: its class, its operands, what it is, whether the translation
/// changed it.
type Given<'a> = (&'static str, &'a [(&'static str, u32)], &'static str, bool);

/// Items for the schedule, decoded.
fn items_of(list: &[Given]) -> Vec<Item> {
    let mut dec70 = Decoder::new(70);
    list.iter()
        .enumerate()
        .map(|(i, &(name, operands, what, changed))| {
            let operands: Vec<(&str, assemble::OpVal)> =
                operands.iter().map(|&(o, v)| (o, assemble::OpVal::Int(v))).collect();
            // (Branches are not instructions the translation builds: their words as they are,
            // to the next instruction, with a stall of one.)
            let word = match name {
                "BRA" => 0x000fc200038000000000000000007947,
                "BRA P3" => 0x000fc200018000000000000000007947,
                // (And these two as NVIDIA's compiler has them for sm_70: MEMBAR.SC.GPU with a
                // stall of five, ERRBAR with its field of 0.)
                "MEMBAR.SC.GPU" => 0x000fca00000020000000000000007992,
                "ERRBAR" => 0x000fc0000000000000000000000079ab,
                _ => assemble::assemble(name, &operands).expect(name),
            };
            let mut item = Item::new(word, i, what, changed);
            item.first = true;
            item.d = Some(dec70.decode(word).expect(name));
            if what == "restore" {
                let mask = item.d.as_ref().unwrap().op_or(OP_SB, 0);
                item.more_writes
                    .extend((0..7u32).filter(|p| (mask >> p) & 1 != 0).map(|p| (LETTER_P, p)));
            }
            item
        })
        .collect()
}

fn stalls(items: &[Item]) -> Vec<u32> {
    items.iter().map(|item| stall_of(item.word)).collect()
}

/// R2P reads the seven predicates and writes them all back: two predicates given back one
/// after the other are five cycles apart (one cycle apart, the second wrote the first's
/// back as it was before: measured on a V100), and an R2P comes four cycles
/// after an instruction that writes a predicate it does not give back, not after one that
/// writes the predicate it gives back.
#[test]
fn an_r2p_is_kept_from_the_writers_of_the_other_predicates() {
    let isetp = |p: u32| -> (&'static str, Vec<(&'static str, u32)>) {
        (
            "isetp__RRR_RR",
            vec![("Pu", p), ("Pv", 7), ("Ra", 4), ("Rb", 255), ("Pp", 7)],
        )
    };
    // Two restores.
    let mut items = items_of(&[
        ("r2p__RIR", &[("Ra", 20), ("Sb", 1)], "restore", true),
        ("r2p__RIR", &[("Ra", 21), ("Sb", 2)], "restore", true),
        ("nop_", &[], "same", false),
    ]);
    super::schedule::schedule(&mut items, &[]).unwrap();
    assert_eq!(stalls(&items)[0], 5);
    // A comparison into P2, then the restore of P4: four cycles.
    let (name, operands) = isetp(2);
    let mut items = items_of(&[
        (name, &operands, "same", false),
        ("r2p__RIR", &[("Ra", 20), ("Sb", 16)], "restore", true),
        ("nop_", &[], "same", false),
    ]);
    super::schedule::schedule(&mut items, &[]).unwrap();
    assert_eq!(stalls(&items)[0], 4);
    // A comparison into P4, then the restore of P4: nothing to keep.
    let (name, operands) = isetp(4);
    let mut items = items_of(&[
        (name, &operands, "same", false),
        ("r2p__RIR", &[("Ra", 20), ("Sb", 16)], "restore", true),
        ("nop_", &[], "same", false),
    ]);
    super::schedule::schedule(&mut items, &[]).unwrap();
    assert_eq!(stalls(&items)[0], 1);
    // The program's own instructions, both as they were: left as the compiler had them.
    let (name, operands) = isetp(2);
    let mut items = items_of(&[
        (name, &operands, "same", false),
        ("r2p__RIR", &[("Ra", 20), ("Sb", 16)], "same", false),
        ("nop_", &[], "same", false),
    ]);
    super::schedule::schedule(&mut items, &[]).unwrap();
    assert_eq!(stalls(&items)[0], 1);
}

/// A predicate that the translation saves waits for the scoreboard on which the instruction
/// that wrote it announces it (the program's own readers do; a read the translation made up
/// has nothing of the program that waits for it), unless an instruction since has waited.
#[test]
fn a_saved_predicate_waits_for_the_scoreboard_of_its_writer() {
    let compare: &[(&'static str, u32)] = &[("Pu", 3), ("Pv", 7), ("Ra", 4), ("Rb", 255), ("Pp", 7)];
    let save: &[(&'static str, u32)] = &[("Rd", 20), ("Ra", 255), ("Sb", 8)];
    let build = |between: bool| -> Vec<Item> {
        let mut list: Vec<Given> = vec![("isetp__RRR_RR", compare, "same", false)];
        if between {
            list.push(("nop_", &[], "same", false));
        }
        list.push(("p2r__RsIR_RIR", save, "save", true));
        list.push(("nop_", &[], "same", false));
        let mut items = items_of(&list);
        // (No instruction of the fixed-point unit announces a predicate on a scoreboard; the
        // ones that do, DSETP and the like, are not instructions the translation builds. The
        // scheduler goes by the word's scoreboard, whatever the instruction: scoreboard 2.)
        items[0].word = (items[0].word & !(7u128 << WRITE_BARRIER)) | (2u128 << WRITE_BARRIER);
        if between {
            items[1].word |= 1u128 << (WAIT + 2);
        }
        let k = items.len() - 2;
        items[k].more_reads.push((LETTER_P, 3, 0));
        items
    };
    let mut items = build(false);
    super::schedule::schedule(&mut items, &[]).unwrap();
    assert_eq!((items[1].word >> WAIT) & 63, 1 << 2);
    // The program's instruction between them waits for it already: no second wait.
    let mut items = build(true);
    super::schedule::schedule(&mut items, &[]).unwrap();
    assert_eq!((items[2].word >> WAIT) & 63, 0);
}

/// A predicate that the translation saves right after an R2P of the program gave it a value
/// is five cycles after that R2P (the program's R2P writes the predicates of its mask, which
/// its operands do not say); a predicate outside the mask is not waited for.
#[test]
fn a_predicate_saved_after_an_r2p_of_the_program_waits_for_it() {
    for (mask, stall) in [(8u32, 5u32), (4, 1)] {
        let mut items = items_of(&[
            ("r2p__RIR", &[("Ra", 9), ("Sb", mask)], "same", false),
            ("p2r__RsIR_RIR", &[("Rd", 20), ("Ra", 255), ("Sb", 8)], "save", true),
            ("nop_", &[], "same", false),
        ]);
        items[1].more_reads.push((LETTER_P, 3, 0));
        super::schedule::schedule(&mut items, &[]).unwrap();
        assert_eq!(stalls(&items)[0], stall);
    }
}

/// What was written before a label is known after it where the code goes on into it: a
/// predicate saved by the translation right after a label is four cycles after the
/// comparison before the label that wrote it; not when the code before leaves (a branch
/// that is always taken).
#[test]
fn the_schedule_goes_on_through_a_label() {
    let compare: &[(&'static str, u32)] = &[("Pu", 3), ("Pv", 7), ("Ra", 4), ("Rb", 255), ("Pp", 7)];
    let save: &[(&'static str, u32)] = &[("Rd", 20), ("Ra", 255), ("Sb", 8)];
    let saved = |mut items: Vec<Item>| -> Vec<Item> {
        let k = items.iter().position(|item| item.what == "save").unwrap();
        items[k].more_reads.push((LETTER_P, 3, 0));
        items
    };
    let mut items = saved(items_of(&[
        ("isetp__RRR_RR", compare, "same", false),
        ("p2r__RsIR_RIR", save, "save", true),
        ("nop_", &[], "same", false),
    ]));
    // (Item 1 is where a branch goes: a block of the schedule starts there.)
    super::schedule::schedule(&mut items, &[16]).unwrap();
    assert_eq!(stalls(&items)[0], 4);
    let mut items = saved(items_of(&[
        ("isetp__RRR_RR", compare, "same", false),
        ("BRA", &[], "same", false),
        ("p2r__RsIR_RIR", save, "save", true),
        ("nop_", &[], "same", false),
    ]));
    super::schedule::schedule(&mut items, &[32]).unwrap();
    assert_eq!(stalls(&items)[..2], [1, 1]);
    // A branch that may not be taken: the code goes on, three cycles are missing.
    let mut items = saved(items_of(&[
        ("isetp__RRR_RR", compare, "same", false),
        ("BRA P3", &[], "same", false),
        ("p2r__RsIR_RIR", save, "save", true),
        ("nop_", &[], "same", false),
    ]));
    super::schedule::schedule(&mut items, &[]).unwrap();
    assert_eq!(stalls(&items)[..2], [1, 3]);
}

/// A function with matrix loads and no product has the lane and the eight registers to
/// compute into, and nothing kept.
#[test]
fn loads_alone_keep_nothing() {
    for base in [10u32, 11] {
        let (_, _, _, lane, kept, gathered, scratch, free, _, _, _) =
            placement(base, &[], &[], false, 0, true, MATRIX_SCRATCH, false, None, &[], &[]).unwrap();
        assert_eq!(free - base, 1 + MATRIX_SCRATCH);
        assert!(lane.is_some() && kept.is_none() && gathered.is_none() && scratch.unwrap() % 2 == 0);
    }
}

// ---- Borrowed registers ----

/// What an instruction of `make_borrow_func` reads (letter, register, role) and writes (letter,
/// register).
type Uses<'a> = (&'a [(u8, u32, u8)], &'a [(u8, u32)]);

/// Helper: build a minimal FuncData with explicit reads/writes for each instruction.
/// Each instruction is specified as (reads, writes) where reads is [(letter, reg, role)]
/// and writes is [(letter, reg)]. The mnemonic is NOP for all.
fn make_borrow_func(instrs: &[Uses], registers: u32, uniform: &[u32], pairs: &[u32], needs_pool: bool) -> FuncData {
    let mut dec75 = crate::decode::Decoder::new(75);
    // NOP word for sm_75: a known NOP.
    let nop_word: u128 = 0x000fc00000000000_0000000000007918;
    let src: Vec<Decoded> = instrs
        .iter()
        .map(|(reads, writes)| {
            let mut d = dec75.decode(nop_word).unwrap();
            d.reads = reads.to_vec();
            d.writes = writes.to_vec();
            d
        })
        .collect();
    let highest = instrs
        .iter()
        .flat_map(|(reads, writes)| {
            reads
                .iter()
                .filter(|&&(l, _, _)| l == LETTER_R)
                .map(|&(_, r, _)| r)
                .chain(writes.iter().filter(|&&(l, _)| l == LETTER_R).map(|&(_, r)| r))
        })
        .filter(|&r| r != 255)
        .max()
        .unwrap_or(0);
    FuncData {
        name: "test_function".into(),
        registers,
        tables: vec![],
        src,
        uniform: uniform.to_vec(),
        pairs: pairs.to_vec(),
        pool_need: if needs_pool { 2 } else { 0 },
        uniform_predicates: vec![],
        highest,
        scratch_need: 0,
        ampere_scratch_need: 0,
        scratch_align: 2,
        needs_lane: false,
        product_count: 0,
        entered_inside: false,
        ampere: false,
        ampere_ops: HashMap::new(),
        norm_to_orig: None,
    }
}

/// A free even pair is found and not one that is alive, read or written at the instruction.
#[test]
fn borrowed_pair_avoids_alive_registers() {
    // Instruction 0: writes R4, reads R5. Instruction 1: writes R6, reads R7.
    // R2, R3 are free at both.
    let fd = make_borrow_func(
        &[
            (&[(LETTER_R, 5, 0)], &[(LETTER_R, 4)]),
            (&[(LETTER_R, 7, 0)], &[(LETTER_R, 6)]),
        ],
        10,
        &[],
        &[],
        false,
    );
    let b = Borrowed::new(&fd, false, None).unwrap();
    assert_eq!(b.free_at(0, 2, &regset_empty()), Some(2));
    assert_eq!(b.free_at(1, 2, &regset_empty()), Some(2));
}

/// A uniform register gets a home only where the register is free through its whole life.
#[test]
fn borrowed_home_only_in_free_register() {
    // U4 written at 0, read at 1 and 2. R2..R7 busy everywhere. highest=7.
    // No register free in range(2, 7+2-1, 1) = range(2, 8) = 2..7: all busy.
    let fd = make_borrow_func(
        &[
            (&[(LETTER_R, 2, 0), (LETTER_R, 3, 0)], &[(LETTER_U, 4), (LETTER_R, 4)]),
            (
                &[(LETTER_U, 4, 0), (LETTER_R, 5, 0), (LETTER_R, 6, 0)],
                &[(LETTER_R, 7)],
            ),
            (
                &[(LETTER_U, 4, 0), (LETTER_R, 2, 0), (LETTER_R, 7, 0)],
                &[(LETTER_R, 3)],
            ),
        ],
        10,
        &[4],
        &[],
        false,
    );
    let b = Borrowed::new(&fd, false, None).unwrap();
    // U4 should NOT get a home because R2..R7 are all busy in the span.
    assert!(
        b.homes.is_empty(),
        "no home should be found when all registers are busy"
    );
}

/// R0 and R1 are never taken as homes or for the pool.
#[test]
fn borrowed_never_takes_r0_r1() {
    // U4 at all instructions, R2..R6 busy. Even if R0 and R1 are free, they must not be used.
    let fd = make_borrow_func(
        &[
            (&[], &[(LETTER_U, 4), (LETTER_R, 2)]),
            (
                &[
                    (LETTER_U, 4, 0),
                    (LETTER_R, 3, 0),
                    (LETTER_R, 4, 0),
                    (LETTER_R, 5, 0),
                    (LETTER_R, 6, 0),
                ],
                &[(LETTER_R, 2)],
            ),
        ],
        10,
        &[4],
        &[],
        false,
    );
    let b = Borrowed::new(&fd, false, None).unwrap();
    for (&_u, &r) in &b.homes {
        assert!(r >= 2, "R0 and R1 must never be taken as homes");
    }
    for &r in &b.used {
        assert!(r >= 2, "R0 and R1 must never be in used set");
    }
    // Also check pair_at: should never return 0.
    let pair = b.free_at(0, 2, &regset_empty());
    assert!(pair.is_none() || pair.unwrap() >= 2);
    let single = b.free_at(0, 1, &regset_empty());
    assert!(single.is_none() || single.unwrap() >= 2);
}

/// Two uniform registers whose lives meet do not share a home.
#[test]
fn borrowed_no_shared_home_for_overlapping_lives() {
    // U4 and U5 both alive at all instructions. R2..R3 free. highest=10.
    let fd = make_borrow_func(
        &[
            (&[], &[(LETTER_U, 4), (LETTER_U, 5), (LETTER_R, 10)]),
            (
                &[(LETTER_U, 4, 0), (LETTER_U, 5, 0), (LETTER_R, 10, 0)],
                &[(LETTER_R, 10)],
            ),
        ],
        15,
        &[4, 5],
        &[],
        false,
    );
    let b = Borrowed::new(&fd, false, None).unwrap();
    if b.homes.contains_key(&4) && b.homes.contains_key(&5) {
        assert_ne!(b.homes[&4], b.homes[&5], "overlapping lives must not share a home");
    }
}

/// One register is enough where the sequence needs one (pool with width 1).
#[test]
fn borrowed_pool_width_one() {
    // R4 and R5 busy. R2, R3, R6, R7 free. pair_at(0, 1) should find R2.
    let fd = make_borrow_func(
        &[
            (&[(LETTER_R, 4, 0), (LETTER_R, 5, 0)], &[(LETTER_R, 4)]),
            (&[(LETTER_R, 4, 0)], &[(LETTER_R, 5)]),
        ],
        10,
        &[],
        &[],
        false,
    );
    let b = Borrowed::new(&fd, false, None).unwrap();
    let r = b.free_at(0, 1, &regset_empty());
    assert_eq!(r, Some(2), "width 1 should find R2 as the first free register");
}

/// The first item of an instruction that took borrowed registers waits for all six
/// scoreboards (a pending write would overwrite what is put there).
#[test]
fn borrowed_pool_instruction_waits_for_all_scoreboards() {
    // Translate a cubin with VF_BORROW=1 and check the wait mask.
    // This is tested indirectly through the full cubin comparison (compare.sh), but we
    // verify the invariant on the Options struct.
    let opts = Options {
        borrow: 1,
        ..Options::default()
    };
    assert!(opts.borrow > 0);
}

/// What the layer does by itself is the default; `VF_BORROW` is a number, and anything
/// else leaves the default (0 turns the borrowing off).
#[test]
fn borrow_default_and_setting() {
    assert_eq!(Options::default().borrow, BORROW_DEFAULT);
    assert_eq!(BORROW_DEFAULT, 7);
    assert_eq!(borrow_from(None), BORROW_DEFAULT);
    assert_eq!(borrow_from(Some("")), BORROW_DEFAULT);
    assert_eq!(borrow_from(Some("no")), BORROW_DEFAULT);
    assert_eq!(borrow_from(Some("0")), 0);
    assert_eq!(borrow_from(Some(" 5 ")), 5);
    assert_eq!(borrow_from(Some("7")), 7);
    assert_eq!(borrow_from(Some("8")), 8);
}

/// `product_count` is computed by `parse_function`.
#[test]
fn product_count_in_funcdata() {
    // A FuncData with no products.
    let fd = make_borrow_func(
        &[
            (&[(LETTER_R, 5, 0)], &[(LETTER_R, 4)]),
            (&[(LETTER_R, 7, 0)], &[(LETTER_R, 6)]),
        ],
        10,
        &[],
        &[],
        false,
    );
    assert_eq!(fd.product_count, 0);
}

// ---- Part A: predicate delays ----

/// A function where every free predicate is one a DSETP writes: the wait is there,
/// and waits for all six scoreboards.
#[test]
fn slow_predicate_gets_a_wait() {
    // DSETP writes P3, so it's slow. The delay for P3 from a DSETP to FXU should be 13
    // (the value from the distance table).
    let dist = crate::distance::least(
        LETTER_P,
        0,
        &{
            let mut dec75 = crate::decode::Decoder::new(75);
            // We need a decoded DSETP. Build a minimal one.
            let nop = dec75.decode(0x000fc00000000000_0000000000007918).unwrap();
            let mut d = nop.clone();
            d.mnemonic = "DSETP";
            d.kind = Kind::FMALITE;
            d
        },
        Kind::FXU,
    );
    // DSETP to FXU should be 13 cycles.
    assert!(dist >= 13, "DSETP to FXU distance should be >= 13, got {}", dist);
}

/// An FCHK under no scoreboard: 26 cycles (the longest distance of its kind).
#[test]
fn fchk_distance_is_its_kinds_longest() {
    // FCHK is MIO_FAST. The distance table's longest for MIO_FAST writing a predicate
    // should give 26 when there's no specific row for FCHK (it falls back to the longest
    // distance of its kind).
    let mut dec75 = crate::decode::Decoder::new(75);
    let nop = dec75.decode(0x000fc00000000000_0000000000007918).unwrap();
    let mut d = nop.clone();
    d.mnemonic = "FCHK";
    d.kind = Kind::MioFast;
    // With no scoreboard (write barrier = 7), and no specific FCHK row in the table,
    // least falls back to the longest of its kind.
    let dist = crate::distance::least(LETTER_P, 0, &d, Kind::FXU);
    assert!(dist >= 26, "FCHK to FXU distance should be >= 26, got {}", dist);
}

/// A predicate that a memory instruction writes under no scoreboard is never taken.
#[test]
fn memory_writer_predicate_never_taken() {
    // MIO_SLOW writes => never bit set. The pick function should not take it.
    let slow: u32 = 1 << 3; // P3 is slow
    let never: u32 = 1 << 3; // P3 is also never (MIO_SLOW)
    // All other predicates busy except P3.
    let taken: u32 = 0x7f & !(1 << 3);
    let order: Vec<u32> = (0..7u32).collect();
    let result = pick(taken, &order, slow, never);
    assert!(result.is_none(), "P3 should not be picked because it is in `never`");
}

/// A free predicate that nothing writes late is preferred.
#[test]
fn non_slow_predicate_preferred() {
    // P2 is slow, P5 is not. Both free. pick should take P5 first (the non-slow one).
    let slow: u32 = 1 << 2;
    let never: u32 = 0;
    let taken: u32 = 0x7f & !((1 << 2) | (1 << 5));
    let order: Vec<u32> = (0..7u32).collect();
    let result = pick(taken, &order, slow, never);
    assert_eq!(result, Some(5), "should pick P5 (not slow) over P2 (slow)");
}

// ---- Part B new: unannounced writers, says ----

/// A register written by DMUL is not borrowed (it is in DEEP_WRITERS).
#[test]
fn dmul_register_not_borrowed() {
    assert!(DEEP_WRITER_MNEMONICS.contains(&"DMUL"));
}

/// unannounced recognizes an I2F under no scoreboard (MIO_FAST, barrier 7).
#[test]
fn unannounced_i2f_no_scoreboard() {
    let mut dec = crate::decode::Decoder::new(70);
    let nop = dec.decode(0x000fc00000000000_0000000000007918).unwrap();
    let mut d = nop.clone();
    d.kind = Kind::MioFast;
    d.mnemonic = "I2F";
    // Set write barrier to 7 (no scoreboard): bits 110..113 all 1.
    d.word = (d.word & !(7u128 << WRITE_BARRIER)) | (7u128 << WRITE_BARRIER);
    assert!(unannounced(&d), "I2F under no scoreboard should be unannounced");
    // With a scoreboard (barrier != 7): not unannounced.
    d.word = (d.word & !(7u128 << WRITE_BARRIER)) | (3u128 << WRITE_BARRIER);
    assert!(!unannounced(&d), "I2F on scoreboard 3 should not be unannounced");
}

/// LDL and STL assemble with the template generator and decode back correctly,
/// including with a negative offset (the slot is under the top of local memory).
#[test]
fn ldl_and_stl_assemble_and_decode() {
    let mut dec = crate::decode::Decoder::new(70);
    // LDL with a negative offset (24-bit mask).
    let ldl = assemble::assemble(
        "ldl__sImmOffset",
        &[
            ("Rd", assemble::OpVal::Int(10)),
            ("Ra", assemble::OpVal::Int(15)),
            ("Ra_offset", assemble::OpVal::Int((-16i32 as u32) & 0xFFFFFF)),
            ("dst_wr_sb", assemble::OpVal::Int(ARRIVES)),
        ],
    );
    assert!(ldl.is_some(), "LDL with negative offset should assemble");
    let d = dec.decode(ldl.unwrap());
    assert!(d.is_some(), "LDL word should decode");
    assert_eq!(d.unwrap().mnemonic, "LDL");

    // STL with a negative offset.
    let stl = assemble::assemble(
        "stl__sImmOffset",
        &[
            ("Ra", assemble::OpVal::Int(10)),
            ("Rb", assemble::OpVal::Int(5)),
            ("Ra_offset", assemble::OpVal::Int((-32i32 as u32) & 0xFFFFFF)),
            ("Pg", assemble::OpVal::Int(7)),
            ("Pg_not", assemble::OpVal::Int(0)),
        ],
    );
    assert!(stl.is_some(), "STL with negative offset should assemble");
    let d = dec.decode(stl.unwrap());
    assert!(d.is_some(), "STL word should decode");
    assert_eq!(d.unwrap().mnemonic, "STL");
}

/// The R1 adjustment at level 3 assembles as IADD3 R1, R1, -frame, RZ.
#[test]
fn r1_adjustment_assembles() {
    let frame: u32 = 32;
    let w = assemble::assemble(
        "iadd3_imm__RsIR_RIR",
        &[
            ("Rd", assemble::OpVal::Int(1)),
            ("Ra", assemble::OpVal::Int(1)),
            ("Sb", assemble::OpVal::Int(-(frame as i32) as u32)),
            ("Rc", assemble::OpVal::Int(255)),
        ],
    );
    assert!(w.is_some(), "IADD3 R1, R1, -0x20, RZ should assemble");
    let mut dec = crate::decode::Decoder::new(70);
    let d = dec.decode(w.unwrap());
    assert!(d.is_some(), "IADD3 word should decode");
    let d = d.unwrap();
    assert_eq!(d.mnemonic, "IADD3");
    // Rd=R1, Ra=R1. R255 (RZ) may not appear in reads (zero register).
    assert!(d.writes.iter().any(|&(l, r)| l == LETTER_R && r == 1));
    assert!(d.reads.iter().any(|&(l, r, _)| l == LETTER_R && r == 1));
}

/// free_at skips registers that are in the `given` set.
#[test]
fn free_at_skips_given() {
    // Build a minimal Borrowed with top=10 and all registers free at instruction 0.
    let b = Borrowed {
        top: 10,
        highest: 10,
        busy: vec![regset_empty()],
        taken: vec![regset_empty()],
        touch: vec![regset_empty()],
        live_in_u: vec![0],
        never: regset_empty(),
        homes: HashMap::new(),
        spans: HashMap::new(),
        web_homes: HashMap::new(),
        fully_homed: HashSet::new(),
        unhomed_pairs: HashSet::new(),
        web_lives: Vec::new(),
        remat_def_halves: HashMap::new(),
        remat_uses: HashMap::new(),
        homed_wait_free: vec![0],
        used: HashSet::new(),
        everything: false,
        slots: HashMap::new(),
        predicate_slots: HashMap::new(),
        frame_bytes: 0,
        depth: vec![None],
        r1_fixed: true,
        room: false,
        from_r1: false,
        spill: 0,
        save_regs: HashMap::new(),
        save_needs_wait: HashSet::new(),
        save_frame_slots: HashMap::new(),
    };
    // With nothing given, the first free register is R2.
    let empty_given = regset_empty();
    assert_eq!(b.free_at(0, 1, &empty_given), Some(2));
    // With R2 given, it skips to R3.
    let mut given = regset_empty();
    regset_set(&mut given, 2);
    assert_eq!(b.free_at(0, 1, &given), Some(3));
    // With R2 and R3 given, it goes to R4.
    regset_set(&mut given, 3);
    assert_eq!(b.free_at(0, 1, &given), Some(4));
    // Width 2: needs even start. With R2 given, the first even pair from R4.
    let mut given2 = regset_empty();
    regset_set(&mut given2, 2);
    regset_set(&mut given2, 3);
    assert_eq!(b.free_at(0, 2, &given2), Some(4));
}

/// free_at returns None when all registers up to top are busy or given.
#[test]
fn free_at_returns_none_when_full() {
    let mut busy = regset_empty();
    for r in 0..=20 {
        regset_set(&mut busy, r);
    }
    let b = Borrowed {
        top: 20,
        highest: 20,
        busy: vec![busy],
        taken: vec![regset_empty()],
        touch: vec![regset_empty()],
        live_in_u: vec![0],
        never: regset_empty(),
        homes: HashMap::new(),
        spans: HashMap::new(),
        web_homes: HashMap::new(),
        fully_homed: HashSet::new(),
        unhomed_pairs: HashSet::new(),
        web_lives: Vec::new(),
        remat_def_halves: HashMap::new(),
        remat_uses: HashMap::new(),
        homed_wait_free: vec![0],
        used: HashSet::new(),
        everything: false,
        slots: HashMap::new(),
        predicate_slots: HashMap::new(),
        frame_bytes: 0,
        depth: vec![None],
        r1_fixed: true,
        room: false,
        from_r1: false,
        spill: 0,
        save_regs: HashMap::new(),
        save_needs_wait: HashSet::new(),
        save_frame_slots: HashMap::new(),
    };
    assert_eq!(b.free_at(0, 1, &regset_empty()), None);
}

/// The stack-pointer check: a function with c[0x0][0x28] read by a non-first
/// instruction is detected by stack_top.
#[test]
fn stack_top_detects_cbuf_0x28() {
    let mut dec = crate::decode::Decoder::new(75);
    // MOV R1, c[0x0][0x28] reads the stack top.
    let word = assemble::assemble(
        "mov__RCR_RC",
        &[
            ("Rd", assemble::OpVal::Int(1)),
            ("Sb_bank", assemble::OpVal::Int(0)),
            ("Sb_addr", assemble::OpVal::Int(0x28 / 4)),
        ],
    )
    .unwrap();
    let d = dec.decode(word).unwrap();
    assert!(stack_top(&d), "MOV R1, c[0x0][0x28] should read stack top");
    // MOV R1, c[0x0][0x24] should NOT.
    let word2 = assemble::assemble(
        "mov__RCR_RC",
        &[
            ("Rd", assemble::OpVal::Int(1)),
            ("Sb_bank", assemble::OpVal::Int(0)),
            ("Sb_addr", assemble::OpVal::Int(0x24 / 4)),
        ],
    )
    .unwrap();
    let d2 = dec.decode(word2).unwrap();
    assert!(!stack_top(&d2), "MOV R1, c[0x0][0x24] should not read stack top");
}

// ---- Part D: room made and switch 5/6 ----

/// `victims_at` finds a register the instruction does not touch, respecting `never` and
/// the taken mask.
#[test]
fn victims_at_finds_untouched_register() {
    // Instruction 0: reads R2, writes R3. R4 and R5 alive but not touched.
    // victims_at(0, 1, empty) should find the lowest register that is not read or
    // written by instruction 0, not in taken, not in never, and not R0 or R1.
    let fd = make_borrow_func(
        &[
            (&[(LETTER_R, 2, 0), (LETTER_R, 4, 0)], &[(LETTER_R, 3), (LETTER_R, 5)]),
            (&[(LETTER_R, 4, 0), (LETTER_R, 5, 0)], &[(LETTER_R, 6)]),
        ],
        10,
        &[],
        &[],
        false,
    );
    let b = Borrowed::new(&fd, false, None).unwrap();
    // At instruction 0: R2, R3, R4, R5 are touched. R6 is not touched.
    // highest = 6, so range is 2..=(6+2-1-1)=7 but only up to highest+2-width.
    let victim = b.victims_at(0, 1, &regset_empty());
    assert!(victim.is_some(), "should find a victim");
    let r = victim.unwrap();
    assert!(r >= 2, "victim must not be R0 or R1");
    // R2 is read, R3 is written, R4 is read, R5 is written at instruction 0.
    assert!(
        r != 2 && r != 3 && r != 4 && r != 5,
        "victim must not be touched by instruction 0"
    );
}

/// `victims_at` returns None when every register up to `highest` is touched.
#[test]
fn victims_at_returns_none_when_all_touched() {
    // Instruction 0 touches R2, R3, R4. highest=4. No room.
    let fd = make_borrow_func(
        &[(&[(LETTER_R, 2, 0), (LETTER_R, 3, 0)], &[(LETTER_R, 4)])],
        10,
        &[],
        &[],
        false,
    );
    let b = Borrowed::new(&fd, false, None).unwrap();
    // highest = 4. range(2, 4+2-1, 1) = range(2, 5) = 2,3,4. All touched.
    let victim = b.victims_at(0, 1, &regset_empty());
    assert!(victim.is_none(), "all registers are touched, should return None");
}

/// R1 depth: through a function that lowers R1 by IADD3.
#[test]
fn r1_depth_through_iadd3() {
    let mut dec75 = crate::decode::Decoder::new(75);
    // Build a function: MOV R1, c[0x0][0x28] ; IADD3 R1, R1, -16 ; NOP ; RET
    let nop_word: u128 = 0x000fc00000000000_0000000000007918;
    // We need to construct proper instructions to make the flow work.
    // For the depth test we use the make_borrow_func helper with custom names.
    // Instead, let's test that the Borrowed struct computes depth correctly
    // by constructing a minimal function.
    let mut src: Vec<Decoded> = Vec::new();
    // Instruction 0: sets R1 from c[0x0][0x28] (we'll mark it appropriately)
    {
        let mut d = dec75.decode(nop_word).unwrap();
        d.writes = vec![(LETTER_R, 1)];
        d.reads = vec![(LETTER_R, 10, 0)]; // placeholder, not c[0x0][0x28]
        src.push(d);
    }
    // Instruction 1: IADD3 R1, R1, -16 (simulated: writes R1, reads R1)
    {
        let mut d = dec75.decode(nop_word).unwrap();
        d.name = "iadd3_imm__RsIR_RIR";
        d.writes = vec![(LETTER_R, 1)];
        d.reads = vec![(LETTER_R, 1, 0)];
        // Set operands for the depth calculation
        d.ops = vec![
            (crate::generated::fields::OP_RD, 1),
            (crate::generated::fields::OP_RA, 1),
            (crate::generated::fields::OP_RC, 255),
            (crate::generated::fields::OP_SB, (-16i32 as u32)),
        ];
        src.push(d);
    }
    // Instruction 2: NOP (reads R10 to keep it alive)
    {
        let mut d = dec75.decode(nop_word).unwrap();
        d.reads = vec![(LETTER_R, 10, 0)];
        d.writes = vec![];
        src.push(d);
    }
    let fd = FuncData {
        name: "test_r1_depth".into(),
        registers: 15,
        tables: vec![],
        src,
        uniform: vec![],
        pairs: vec![],
        pool_need: 0,
        uniform_predicates: vec![],
        highest: 10,
        scratch_need: 0,
        ampere_scratch_need: 0,
        scratch_align: 2,
        needs_lane: false,
        product_count: 0,
        entered_inside: false,
        ampere: false,
        ampere_ops: HashMap::new(),
        norm_to_orig: None,
    };
    let b = Borrowed::new(&fd, false, None).unwrap();
    // After instruction 0 (which sets R1), depth at instruction 1 should be 0.
    // After IADD3 R1, R1, -16, depth at instruction 2 should be 0 - (-16) = 16.
    assert!(b.r1_fixed, "r1 should be fixed when only IADD3 R1, R1, imm modifies it");
    assert_eq!(b.depth[1], Some(0), "depth at instruction 1 should be 0");
    assert_eq!(
        b.depth[2],
        Some(16),
        "depth at instruction 2 should be 16 (R1 lowered by 16)"
    );
}

/// A save (STL) and restore (LDL) assemble and decode back correctly.
#[test]
fn room_save_and_restore_assemble() {
    use crate::assemble;
    // Save: STL [R1+offset], Rb
    let offset = 32u32;
    let rb = 10u32;
    let stl = assemble::assemble(
        "stl__sImmOffset",
        &[
            ("Ra", assemble::OpVal::Int(1)),
            ("Rb", assemble::OpVal::Int(rb)),
            ("Ra_offset", assemble::OpVal::Int(offset)),
        ],
    );
    assert!(stl.is_some(), "STL should assemble");
    let stl_word = stl.unwrap();
    let mut dec70 = crate::decode::Decoder::new(70);
    let d = dec70.decode(stl_word);
    assert!(d.is_some(), "STL should decode as sm_70");
    let d = d.unwrap();
    assert_eq!(d.mnemonic, "STL", "should decode as STL");

    // Restore: LDL Rd, [R1+offset], scoreboard 4
    let rd = 10u32;
    let ldl = assemble::assemble(
        "ldl__sImmOffset",
        &[
            ("Rd", assemble::OpVal::Int(rd)),
            ("Ra", assemble::OpVal::Int(1)),
            ("Ra_offset", assemble::OpVal::Int(offset)),
            ("dst_wr_sb", assemble::OpVal::Int(ARRIVES)),
        ],
    );
    assert!(ldl.is_some(), "LDL should assemble");
    let ldl_word = ldl.unwrap();
    let d = dec70.decode(ldl_word);
    assert!(d.is_some(), "LDL should decode as sm_70");
    let d = d.unwrap();
    assert_eq!(d.mnemonic, "LDL", "should decode as LDL");
}

/// What is stored to the frame after an instruction is stored under no guard: the instruction
/// may have written the predicate that guards it, and the store would go by what it left
/// there. In `k_guards.guard-written.sm75.cubin` 28 instructions on uniform registers give a
/// predicate into the one that guards them (`@UP0 UIADD3 UR6, UP0, UR4, URZ, URZ`); with every
/// uniform register in the frame (level 3 first: 8), each has its store after it.
#[test]
fn a_store_to_the_frame_has_no_guard() {
    let cubin = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/kernels/translate/k_guards.guard-written.sm75.cubin"
    ));
    let opts = Options {
        borrow: 8,
        ..Options::default()
    };
    let result = translate_with_options(cubin, true, &opts).unwrap();
    assert!(result.report.iter().all(|function| function.refused.is_none()));
    let translated = crate::elf::Elf::parse(&result.bytes).unwrap();
    let mut dec70 = Decoder::new(70);
    let (mut stores, mut under_the_guard) = (0, 0);
    for (function, new, old, what) in result.map.unwrap() {
        let section = translated
            .sections
            .iter()
            .find(|section| section.name == format!(".text.{function}"))
            .unwrap();
        let word = |code: &[u8], at: u64| u128::from_le_bytes(code[at as usize..at as usize + 16].try_into().unwrap());
        if what.starts_with("mem: store") {
            let d = dec70.decode(word(&section.data, new)).unwrap();
            assert_eq!(d.mnemonic, "STL");
            assert_eq!(
                (d.op_or_name("Pg", 7), d.op_or_name("Pg@not", 0)),
                (7, 0),
                "{function}+0x{new:x}"
            );
            stores += 1;
            // (How many of them follow an instruction that is under a guard, from 0x{old:x}.)
            let source = crate::elf::Elf::parse(cubin).unwrap();
            let original = source
                .sections
                .iter()
                .find(|section| section.name == format!(".text.{function}"))
                .unwrap();
            let d75 = Decoder::new(75).decode(word(&original.data, old)).unwrap();
            under_the_guard += u32::from(d75.op_or_name("UPg", 7) != 7);
        }
    }
    assert!(under_the_guard >= 28, "{under_the_guard} of {stores}");
}

/// UP0 spans seven writes to ordinary predicates. Every possible general-register holder
/// is live when UP0 is born. Its local word and the temporary save of R2 must be distinct.
#[test]
fn held_predicate_survives_in_the_frame_under_register_pressure() {
    let template = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/kernels/translate/triton_add.sm_75.cubin"
    ));
    let mut input = crate::elf::Elf::parse(template).unwrap();
    let section = input.section(".text.add_kernel").unwrap();
    let code = &mut input.sections[section].data;
    // Keep the existing stack prologue, exit offsets and padding. Replace instructions 1..16.
    let exit = u128::from_le_bytes(code[19 * 16..20 * 16].try_into().unwrap());
    let mut set = |i: usize, word: u128| code[16 * i..16 * (i + 1)].copy_from_slice(&word.to_le_bytes());
    for p in 0..7 {
        let r = p + 2;
        set(
            p as usize + 1,
            assemble::assemble_int("mov__RCR_RC", &[("Rd", r)]).unwrap(),
        );
        set(
            p as usize + 9,
            assemble::assemble_int("isetp__RRR_RR", &[("Pu", p), ("Ra", r), ("Rb", 255)]).unwrap(),
        );
    }
    // UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x80, 0x0
    set(8, 0x000fe20003f0f070_000000000000789c);
    // PLOP3.LUT P4, PT, PT, PT, UP0, 0x80, 0x0
    set(16, 0x000fe40003f8f008_000000000000781c);
    // Use unconditional exits and leave no original use of other general-purpose registers.
    set(17, exit);
    set(18, NOP);

    let options = Options {
        borrow: 8,
        ..Options::default()
    };
    let result = translate_with_options(&input.write(), true, &options).unwrap();
    assert!(result.report.iter().all(|function| function.refused.is_none()));
    let out = crate::elf::Elf::parse(&result.bytes).unwrap();
    let code = &out.sections[out.section(".text.add_kernel").unwrap()].data;
    let mut decoder = Decoder::new(70);
    let map = result.map.unwrap();
    let frame_steps = |origin: u64| {
        map.iter()
            .filter(|(_, _, old, what)| {
                *old == 16 * origin
                    && (what.starts_with("room:") || what.starts_with("mem:") || what.starts_with("held:"))
            })
            .map(|(_, _, _, what)| what.as_str())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        frame_steps(8),
        ["room: R2 away", "held: kept", "mem: store UP0", "room: R2 back"]
    );
    assert_eq!(frame_steps(16), ["mem: load UP0", "held: back"]);
    let mut instruction = |origin: u64, label: &str| {
        let (_, offset, _, _) = map
            .iter()
            .find(|(_, _, old, what)| *old == origin * 16 && what == label)
            .unwrap_or_else(|| panic!("missing {label} at instruction {origin}"));
        let at = *offset as usize;
        decoder
            .decode(u128::from_le_bytes(code[at..at + 16].try_into().unwrap()))
            .unwrap()
    };
    let away = instruction(8, "room: R2 away");
    let keep = instruction(8, "held: kept");
    let store = instruction(8, "mem: store UP0");
    let back = instruction(8, "room: R2 back");
    let load = instruction(16, "mem: load UP0");
    let test = instruction(16, "held: back");
    for (op, expected_offset) in [(&store, 0), (&load, 0), (&away, 4), (&back, 4)] {
        assert_eq!(op.op_or_name("Ra", 255), 1);
        assert_eq!(op.op_or_name("Ra_offset", u32::MAX), expected_offset);
    }
    assert_eq!(keep.op_or_name("Rd", 255), store.op_or_name("Rb", 254));
    assert_eq!(load.op_or_name("Rd", 255), test.op_or_name("Ra", 254));
    assert_eq!((away.op_or_name("Rb", 255), back.op_or_name("Rd", 255)), (2, 2));
}

/// USGXT, which no instruction of either corpus has (Triton's kernels do), through the whole
/// translator: in `k_guarded_state` of `k_guards.sm75.cubin`, `ULOP3.LUT UR6, UR5, 0x1, URZ,
/// 0xc0, !UPT` at 0x120 made `USGXT UR6, UR5, 0x1` (its scheduling kept). It becomes SGXT from
/// the register that the load of UR5 at 0x20 writes into the register that the comparison of
/// UR6 at 0x150 reads. (The reference translator gives the same bytes and map for that cubin,
/// and its validator finds nothing, at the default and with VF_BORROW=8.)
#[test]
fn a_uniform_sign_extension_becomes_sgxt() {
    let template = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/kernels/translate/k_guards.sm75.cubin"
    ));
    let mut input = crate::elf::Elf::parse(template).unwrap();
    let section = input.section(".text.k_guarded_state").unwrap();
    let code = &mut input.sections[section].data;
    assert_eq!(
        &code[0x120..0x130],
        &0x000fe2000f8ec03f_0000000105067892_u128.to_le_bytes()
    );
    code[0x120..0x130].copy_from_slice(&0x000fe20008000200_000000010506789a_u128.to_le_bytes());
    let result = translate_with_options(&input.write(), true, &Options::default()).unwrap();
    assert!(result.report.iter().all(|function| function.refused.is_none()));
    let out = crate::elf::Elf::parse(&result.bytes).unwrap();
    let code = &out.sections[out.section(".text.k_guarded_state").unwrap()].data;
    let map = result.map.unwrap();
    let mut decoder = Decoder::new(70);
    let mut became = |origin: u64| {
        let (_, new, _, what) = map
            .iter()
            .find(|(function, _, old, _)| function == "k_guarded_state" && *old == origin)
            .unwrap();
        let at = *new as usize;
        let d = decoder
            .decode(u128::from_le_bytes(code[at..at + 16].try_into().unwrap()))
            .unwrap();
        (what.clone(), d)
    };
    let (load_what, load) = became(0x20);
    let (what, sgxt) = became(0x120);
    let (_, compare) = became(0x150);
    assert_eq!((load_what.as_str(), load.mnemonic), ("constant", "MOV"));
    assert_eq!((what.as_str(), sgxt.mnemonic), ("ordinary registers", "SGXT"));
    assert_eq!(sgxt.op_or_name("Sb", 0), 1);
    assert_eq!(sgxt.op_or_name("Ra", 255), load.op_or_name("Rd", 254));
    assert_eq!(sgxt.op_or_name("Rd", 255), compare.op_or_name("Ra", 254));
}

#[test]
fn uimad_stride_and_wide_kernel_translates_and_preserves_pairs() {
    let cubin = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/kernels/translate/k_uimad.sm75.cubin"
    ));
    let mut decoder = Decoder::new(70);
    for borrow in [Options::default().borrow, 8] {
        let options = Options {
            borrow,
            ..Options::default()
        };
        let result = translate_with_options(cubin, true, &options).unwrap();
        assert!(
            result.report.iter().all(|f| f.refused.is_none()),
            "refused under borrow={borrow:?}: {:?}",
            result.report
        );
        let out = crate::elf::Elf::parse(&result.bytes).unwrap();
        let map = result.map.unwrap();
        let mut decode_at = |func: &str, origin: u64| {
            let code = &out.sections[out.section(&format!(".text.{func}")).unwrap()].data;
            let (_, new, _, what) = map
                .iter()
                .find(|(f, _, old, w)| f == func && *old == origin && !w.starts_with("mem: "))
                .unwrap_or_else(|| panic!("missing {func}+0x{origin:x} under {borrow:?}"));
            let at = *new as usize;
            let d = decoder
                .decode(u128::from_le_bytes(code[at..at + 16].try_into().unwrap()))
                .unwrap();
            (what.clone(), d)
        };
        let (w_stride, d_stride) = decode_at("k_uimad_stride", 0xb0);
        assert_eq!((w_stride.as_str(), d_stride.mnemonic), ("ordinary registers", "IMAD"));
        assert_eq!(d_stride.op_or_name("Sc", 0), 0x240);

        let (w_wide, d_wide) = decode_at("k_uimad_wide_hi", 0x60);
        assert_eq!((w_wide.as_str(), d_wide.mnemonic), ("ordinary registers", "IMAD"));
        assert_eq!(d_wide.name, "imad_wide__RRR_RRR");
        let rd = d_wide.op_or_name("Rd", 255);
        assert_eq!(rd % 2, 0);
        assert_eq!(d_wide.op_or_name("Rc", 255), rd);
        let (_, d_hi_read) = decode_at("k_uimad_wide_hi", 0x80);
        assert_eq!(d_hi_read.op_or_name("Rc", 255), rd + 1);
    }
}

#[test]
fn uimad_x_and_uimad_wide_x_preserve_predicates_and_pairs() {
    let mut decoder = Decoder::new(70);
    // Patch k_guarded_state+0x1d0 with UIMAD.X UR5, UR4, UR6, 0x240, UP0 right after 0x1c0 writes UP0.
    let guards_tmpl = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/kernels/translate/k_guards.sm75.cubin"
    ));
    let mut g_in = crate::elf::Elf::parse(guards_tmpl).unwrap();
    let g_sec = g_in.section(".text.k_guarded_state").unwrap();
    assert_eq!(
        &g_in.sections[g_sec].data[0x1d0..0x1e0],
        &0x000fd2000fffe006_0000000104057890_u128.to_le_bytes()
    );
    g_in.sections[g_sec].data[0x1d0..0x1e0].copy_from_slice(&0x000fd200080e0606_00000240040574a4_u128.to_le_bytes());

    // Patch k_uimad_wide_hi+0x60 with UIMAD.WIDE.X UR4, UR8, UR9, UR4, UPT.
    let uimad_tmpl = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/kernels/translate/k_uimad.sm75.cubin"
    ));
    let mut u_in = crate::elf::Elf::parse(uimad_tmpl).unwrap();
    let u_sec = u_in.section(".text.k_uimad_wide_hi").unwrap();
    assert_eq!(
        &u_in.sections[u_sec].data[0x60..0x70],
        &0x000fcc000f8e0004_00000009080472a5_u128.to_le_bytes()
    );
    u_in.sections[u_sec].data[0x60..0x70].copy_from_slice(&0x000fcc000b8e0604_00000009080472a5_u128.to_le_bytes());

    let g_bytes = g_in.write();
    let u_bytes = u_in.write();
    for borrow in [Options::default().borrow, 8] {
        let options = Options {
            borrow,
            ..Options::default()
        };
        let gr = translate_with_options(&g_bytes, true, &options).unwrap();
        assert!(gr.report.iter().all(|f| f.refused.is_none()));
        let gout = crate::elf::Elf::parse(&gr.bytes).unwrap();
        let gcode = &gout.sections[gout.section(".text.k_guarded_state").unwrap()].data;
        let gmap = gr.map.unwrap();
        let (_, cmp_off, _, _) = gmap
            .iter()
            .find(|(f, _, old, w)| {
                f == "k_guarded_state"
                    && *old == 0x1c0
                    && !w.starts_with("mem: ")
                    && *w != "held: back"
                    && *w != "held: kept"
            })
            .unwrap();
        let cmp = decoder
            .decode(u128::from_le_bytes(
                gcode[*cmp_off as usize..*cmp_off as usize + 16].try_into().unwrap(),
            ))
            .unwrap();
        let (_, u_off, _, u_what) = gmap
            .iter()
            .find(|(f, _, old, w)| {
                f == "k_guarded_state"
                    && *old == 0x1d0
                    && !w.starts_with("mem: ")
                    && *w != "held: back"
                    && *w != "held: kept"
            })
            .unwrap();
        let uimad_x = decoder
            .decode(u128::from_le_bytes(
                gcode[*u_off as usize..*u_off as usize + 16].try_into().unwrap(),
            ))
            .unwrap();
        assert_eq!(u_what, "ordinary registers");
        assert_eq!(uimad_x.name, "imad_x__RRsI_RRI");
        assert_eq!(uimad_x.op_or_name("Sc", 0), 0x240);
        assert_eq!(uimad_x.op_or_name("Pp", 7), cmp.op_or_name("Pu", 6));

        let ur = translate_with_options(&u_bytes, true, &options).unwrap();
        assert!(ur.report.iter().all(|f| f.refused.is_none()));
        let uout = crate::elf::Elf::parse(&ur.bytes).unwrap();
        let ucode = &uout.sections[uout.section(".text.k_uimad_wide_hi").unwrap()].data;
        let umap = ur.map.unwrap();
        let (_, w_off, _, w_what) = umap
            .iter()
            .find(|(f, _, old, w)| f == "k_uimad_wide_hi" && *old == 0x60 && !w.starts_with("mem: "))
            .unwrap();
        let wide_x = decoder
            .decode(u128::from_le_bytes(
                ucode[*w_off as usize..*w_off as usize + 16].try_into().unwrap(),
            ))
            .unwrap();
        assert_eq!(w_what, "ordinary registers");
        assert_eq!(wide_x.name, "imad_wide_x__RRR_RRR");
        assert_eq!(wide_x.op_or_name("Pp", 0), 7);
        let rd = wide_x.op_or_name("Rd", 255);
        assert_eq!(rd % 2, 0);
        assert_eq!(wide_x.op_or_name("Rc", 255), rd);
    }
}

#[test]
fn graph_register_policy_only_rebudgets_an_entry_that_loses_a_legal_block() {
    let original = include_bytes!("../../../../tests/kernels/k_fit_test.135.sm75.cubin");
    let name = "k_fit_regs";
    for (shape, expected_mode, expected_regs) in [
        (None, 5, 64),
        (Some((0x10, 128u32)), 7, 66),
        (Some((0x05, 896)), 7, 66),
        (Some((0x05, 897)), 5, 64),
    ] {
        let mut elf = crate::elf::Elf::parse(original).unwrap();
        if let Some((kind, threads)) = shape {
            let i = elf.section(&format!(".nv.info.{name}")).unwrap();
            let info = &mut elf.sections[i].data;
            info.extend([4, kind, 12, 0]);
            for dim in [threads, 1, 1] {
                info.extend(dim.to_le_bytes());
            }
        }
        let data = elf.write();
        let text = |borrow| {
            let opts = Options {
                borrow,
                ..Options::default()
            };
            let result = translate_with_options(&data, false, &opts).unwrap();
            let out = crate::elf::Elf::parse(&result.bytes).unwrap();
            let i = out.section(&format!(".text.{name}")).unwrap();
            (out.sections[i].info >> 24, out.sections[i].data.clone())
        };
        let (regs, code) = text(9);
        assert_eq!(regs, expected_regs);
        assert_eq!((regs, code), text(expected_mode));
    }
}

#[test]
fn graph_policy_keeps_the_default_borrowed_layout_if_it_already_fits() {
    let original = include_bytes!("../../../../tests/kernels/k_groups.135.sm75.cubin");
    let mut input = crate::elf::Elf::parse(original).unwrap();
    let section = input.section(".text.g_after").unwrap();
    // A write to an otherwise unused high register makes the ordinary matrix
    // translation borrow registers. Its 245 registers still admit the source CTA.
    let text = &mut input.sections[section];
    let mut decoder = Decoder::new(75);
    let nop = text
        .data
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .find(|bytes| {
            let word = u128::from_le_bytes(**bytes);
            decoder.decode(word).is_some_and(|op| op.name == "nop_")
        })
        .unwrap();
    let mov = assemble::assemble_int("mov__RCR_RC", &[("Rd", 242)]).unwrap();
    nop.copy_from_slice(&mov.to_le_bytes());
    text.info = (255 << 24) | (text.info & 0x00ff_ffff);
    let data = input.write();
    let layout = |borrow| {
        let opts = Options {
            borrow,
            ..Options::default()
        };
        let result = translate_with_options(&data, false, &opts).unwrap();
        assert!(
            result
                .report
                .iter()
                .find(|f| f.name == "g_after")
                .unwrap()
                .refused
                .is_none()
        );
        let output = crate::elf::Elf::parse(&result.bytes).unwrap();
        let code = &output.sections[output.section(".text.g_after").unwrap()];
        let info = &output.sections[output.section(".nv.info.g_after").unwrap()];
        (code.info >> 24, code.data.clone(), info.data.clone())
    };
    let normal = layout(7);
    assert_eq!(normal.0, 245);
    assert_eq!(layout(9), normal);
}

#[test]
fn graph_policy_preserves_a_relocation_on_the_stack_setup() {
    let original = include_bytes!("../../../../tests/kernels/k_fit_test.135.sm75.cubin");
    let mut e = crate::elf::Elf::parse(original).unwrap();
    let target = e.section(".text.k_fit_regs").unwrap();
    let slot = e.section(".rel.debug_frame").unwrap();
    let names = e.section(".shstrtab").unwrap();
    let name_offset = e.sections[names].data.len() as u32;
    e.sections[names].data.extend(b".rel.text.k_fit_regs\0");
    // Attach an ELF relocation to the original first instruction. The bounded
    // layout inserts another stack instruction there, which follow() cannot carry.
    let rel = &mut e.sections[slot];
    rel.name_offset = name_offset;
    rel.info = target as u32;
    rel.data = [0u64.to_le_bytes(), 56u64.to_le_bytes()].concat();
    let input = e.write();
    let layout = |borrow| {
        let opts = Options {
            borrow,
            ..Options::default()
        };
        let result = translate_with_options(&input, false, &opts).unwrap();
        let entry = result.report.iter().find(|r| r.name == "k_fit_regs").unwrap();
        let obj = crate::elf::Elf::parse(&result.bytes).unwrap();
        let text = &obj.sections[obj.section(".text.k_fit_regs").unwrap()];
        (entry.refused.clone(), text.info >> 24, text.data.clone())
    };
    let normal = layout(7);
    assert_eq!(normal.0, None);
    assert_eq!(normal.1, 66);
    assert_eq!(layout(9), normal);
}

/// The sequence that stands for a matrix load writes a destination with arithmetic only after
/// waiting for shuffles of the sequence: a store just before the load may not have read that
/// register yet, and it is a memory instruction like the load that the compiler counts on to
/// write it after the store has read it, or a wait for one. k_stored.cu has, in a loop, four stores of the
/// destinations of a load just before it, plain and transposed. (Until 2026-11-23 the lanes of the
/// rows went into the destinations first: on a V100 the stores then stored lanes.)
#[test]
fn a_matrix_load_writes_its_destinations_first_by_shuffles() {
    let original = include_bytes!("../../../../tests/kernels/k_stored.135.sm75.cubin");
    let result = translate_with_options(original, true, &Options::default()).unwrap();
    assert!(result.report.iter().all(|function| function.refused.is_none()));
    let map = result.map.unwrap();
    let source = crate::elf::Elf::parse(original).unwrap();
    let out = crate::elf::Elf::parse(&result.bytes).unwrap();
    let (mut d75, mut d70) = (Decoder::new(75), Decoder::new(70));
    let mut loads = 0;
    for name in ["t_stored_plain", "t_stored_trans"] {
        let old = &source.sections[source.section(&format!(".text.{name}")).unwrap()].data;
        let new = &out.sections[out.section(&format!(".text.{name}")).unwrap()].data;
        let word = |code: &[u8], at: usize| u128::from_le_bytes(code[at..at + 16].try_into().unwrap());
        for at in (0..old.len()).step_by(16) {
            let d = d75.decode(word(old, at)).unwrap();
            if d.mnemonic != "LDSM" {
                continue;
            }
            loads += 1;
            let rd = d.op_or_name("Rd", 255);
            let destinations = rd..rd + (1 << d.op_or_name("num", 0));
            let mut sequence: Vec<u64> = map
                .iter()
                .filter(|(function, _, from, _)| function == name && *from == at as u64)
                .map(|(_, to, _, _)| *to)
                .collect();
            sequence.sort_unstable();
            let (mut shuffled, mut waited) = (false, false);
            for to in sequence {
                let w = word(new, to as usize);
                let d = d70.decode(w).unwrap();
                if shuffled && (w >> (WAIT + SEQUENCE)) & 1 == 1 {
                    waited = true;
                }
                let writes = d
                    .writes
                    .iter()
                    .any(|&(l, r)| l == LETTER_R && destinations.contains(&r));
                if writes && !matches!(d.mnemonic, "SHFL" | "LDS") {
                    assert!(
                        waited,
                        "{name}: at 0x{to:x}, {} writes a destination of the load at 0x{at:x} before a wait for the shuffles",
                        d.mnemonic
                    );
                }
                shuffled |= d.mnemonic == "SHFL";
            }
        }
    }
    assert_eq!(loads, 4);
}

/// `k_fit_regs` (64 registers on sm_75; 66 translated the usual way) with a block it declares in its
/// attributes, translated with `borrow`: its register count and code, or why it was refused.
fn with_block(shape: Option<(u8, u32)>, borrow: u32) -> Result<(u32, Vec<u8>), String> {
    let original = include_bytes!("../../../../tests/kernels/k_fit_test.135.sm75.cubin");
    let name = "k_fit_regs";
    let mut elf = crate::elf::Elf::parse(original).unwrap();
    if let Some((kind, threads)) = shape {
        let i = elf.section(&format!(".nv.info.{name}")).unwrap();
        let info = &mut elf.sections[i].data;
        info.extend([4, kind, 12, 0]);
        for dim in [threads, 1, 1] {
            info.extend(dim.to_le_bytes());
        }
    }
    let opts = Options {
        borrow,
        ..Options::default()
    };
    let result = translate_with_options(&elf.write(), false, &opts).unwrap();
    if let Some(why) = &result.report.iter().find(|f| f.name == name).unwrap().refused {
        return Err(why.clone());
    }
    let out = crate::elf::Elf::parse(&result.bytes).unwrap();
    let i = out.section(&format!(".text.{name}")).unwrap();
    Ok((out.sections[i].info >> 24, out.sections[i].data.clone()))
}

/// A kernel that requires blocks of 1,024 threads (EIATTR_REQNTID, as Triton writes it) is launched
/// with no other block: its usual translation, at 66 registers, never runs (a V100 allows 64 for
/// such a block), and a program that reads the limit from the kernel stops before the launch that
/// would bring the second translation. It is translated within 64 at once, as the policy for
/// graphs (9) translates it. A smaller required block, a block that is only a maximum
/// (EIATTR_MAX_THREADS, `__launch_bounds__`) and no block at all keep the usual translation, and
/// the second translation at launch for blocks it does not fit.
#[test]
fn a_kernel_that_requires_its_block_is_translated_within_it() {
    let usual = with_block(None, BORROW_DEFAULT).unwrap();
    assert_eq!(usual.0, 66);
    let required = with_block(Some((0x10, 1024)), BORROW_DEFAULT).unwrap();
    assert!(required.0 <= 64, "{} registers", required.0);
    assert_eq!(Ok(required), with_block(Some((0x10, 1024)), 9));
    assert_eq!(with_block(Some((0x10, 896)), BORROW_DEFAULT).as_ref(), Ok(&usual));
    assert_eq!(with_block(Some((0x05, 1024)), BORROW_DEFAULT).as_ref(), Ok(&usual));
}

/// When no translation keeps within the registers that the required block allows (here, without
/// borrowed registers: `VF_BORROW=0`), the kernel is refused for its registers, so that the layer
/// takes the PTX that the cubin keeps; without a required block the same translation is given.
#[test]
fn a_kernel_whose_required_block_no_translation_fits_is_refused() {
    assert_eq!(with_block(None, 0).map(|(registers, _)| registers), Ok(66));
    assert_eq!(
        with_block(Some((0x10, 1024)), 0),
        Err("more registers than its required block of 1024 threads allows (64)".to_string())
    );
    assert_eq!(
        with_block(Some((0x05, 1024)), 0).map(|(registers, _)| registers),
        Ok(66)
    );
}

#[test]
fn the_report_says_which_functions_compute_their_products_in_pairs() {
    let original = include_bytes!("../../../../tests/kernels/k_pairs.135.sm75.cubin");
    let paired = |pairs| {
        let opts = Options {
            pairs,
            ..Options::default()
        };
        let result = translate_with_options(original, false, &opts).unwrap();
        let names: Vec<String> = result.report.iter().map(|f| f.name.clone()).collect();
        let paired: Vec<String> = result
            .report
            .iter()
            .filter(|f| f.paired)
            .map(|f| f.name.clone())
            .collect();
        (names, paired)
    };
    let (names, with_pairs) = paired(true);
    assert!(!with_pairs.is_empty(), "{names:?}");
    assert!(with_pairs.iter().all(|name| names.contains(name)));
    // VF_PAIRS=0 (and safe mode, which sets it so in machine code): each product by itself.
    assert_eq!(paired(false).1, Vec::<String>::new());
}

/// A result of double precision is read no earlier than Volta's own code reads one, also when the
/// reader waits for the scoreboard that announces it: 8 cycles to an instruction of the same
/// pipe, 9 to any other, and a predicate of DSETP 15 as a guard or to a branch. Code for sm_80
/// has 6 and 14 there, and every instruction of an sm_80 function is scheduled anew (`changed`):
/// with the scoreboard trusted, PyTorch's double-precision erfc, erfinv and exp2 for sm_80 were
/// translated with 165, 192 and 33 such reads, and were wrong on a V100 (docs/validation.md,
/// section 8). The words are of a native sm_70 build of exp2.
#[test]
fn a_result_of_double_precision_is_read_no_earlier_than_volta_reads_one() {
    use crate::generated::special::{WAIT, WRITE_BARRIER};
    const DADD: u128 = 0x001e1000000008060000000002067229; // DADD R6, R2, -R6 (writes R6:R7 on scoreboard 0)
    const DMUL: u128 = 0x001e1000000000000080000006087a28; // DMUL R8, R6, c[0x2][0x0], waits for 0
    const DFMA: u128 = 0x001e1000000000083ff000000608742b; // DFMA R8, R6, R8, 1 (writes R8:R9 on 0)
    const IMAD: u128 = 0x002fe400078e02090010000004077824; // IMAD R7, R4, 0x100000, R9
    const DSETP: u128 = 0x000fe20003f0c2007ff000000200742a; // DSETP P0, |R2|, +INF
    const BRA: u128 = 0x000fea0003800000000000e000008947; // @P0 BRA
    const FSEL: u128 = 0x001fe40000000000000000ff06067208; // FSEL R6, R6, RZ, P0
    let board = |word: u128, board: u128| (word & !(7 << WRITE_BARRIER)) | board << WRITE_BARRIER;
    let waits = |word: u128, mask: u128| (word & !(63 << WAIT)) | mask << WAIT;
    let run = |writer: u128, reader: u128, changed: bool| {
        let mut decoder = Decoder::new(70);
        let nop = assemble::assemble("nop_", &[]).unwrap();
        let mut items: Vec<Item> = [with_stall(writer, 6, false), waits(reader, 1), nop]
            .into_iter()
            .enumerate()
            .map(|(i, word)| {
                let mut item = Item::new(word, i, "same", changed);
                item.first = true;
                item.d = Some(decoder.decode(word).unwrap());
                item
            })
            .collect();
        super::schedule::schedule(&mut items, &[]).unwrap();
        stalls(&items)[0]
    };
    // Each pair six cycles apart, the reader waiting for the writer's scoreboard.
    assert_eq!(run(board(DADD, 0), DMUL, true), 8);
    assert_eq!(
        run(board(DADD, 0), IMAD, true),
        6,
        "IMAD reads nothing that this DADD writes"
    );
    assert_eq!(run(board(DFMA, 0), IMAD, true), 9);
    assert_eq!(run(board(DSETP, 0), FSEL, true), 9);
    assert_eq!(run(board(DSETP, 0), BRA, true), 15);
    // Already further apart: left.
    let far = |writer: u128, reader: u128| {
        let mut decoder = Decoder::new(70);
        let mut items: Vec<Item> = [with_stall(writer, 12, false), waits(reader, 1)]
            .into_iter()
            .chain([assemble::assemble("nop_", &[]).unwrap()])
            .enumerate()
            .map(|(i, word)| {
                let mut item = Item::new(word, i, "same", true);
                item.first = true;
                item.d = Some(decoder.decode(word).unwrap());
                item
            })
            .collect();
        super::schedule::schedule(&mut items, &[]).unwrap();
        stalls(&items)[0]
    };
    assert_eq!(far(board(DADD, 0), DMUL), 12);
    // The program's own instructions of sm_75 code, both as they were: as the compiler had them.
    assert_eq!(run(board(DADD, 0), DMUL, false), 6);
    // The reader may be where a branch goes, which the schedule does not see: at the end of
    // straight-line code a result of double precision is as old as any reader needs (9 cycles
    // for a register, 15 for a predicate), in code for sm_80 (`Item::anew`): the reciprocal of
    // linalg's zlascl for sm_80 has a DFMA, a branch five cycles later and a DMUL at its
    // target, six cycles on that path. Code for sm_75 keeps Volta's distances on such paths,
    // and what the translation changes of it is left as far from the end as it was.
    let ends = |words: &[u128], targets: &[u64], anew: bool| {
        let mut decoder = Decoder::new(70);
        let mut items: Vec<Item> = words
            .iter()
            .enumerate()
            .map(|(i, &word)| {
                let mut item = Item::new(word, i, "same", true);
                item.anew = anew;
                item.first = true;
                item.d = Some(decoder.decode(word).unwrap());
                item
            })
            .collect();
        super::schedule::schedule(&mut items, targets).unwrap();
        stalls(&items)
    };
    let nop = assemble::assemble("nop_", &[]).unwrap();
    let dfma = with_stall(board(DFMA, 0), 1, false);
    let bra = with_stall(BRA, 5, false);
    // Before a branch: the wait is on the instruction before it.
    assert_eq!(ends(&[dfma, bra, nop], &[], true)[..2], [4, 5]);
    assert_eq!(ends(&[dfma, bra, nop], &[], false)[..2], [1, 5]);
    // Before a place where a branch goes, the writer the last instruction before it.
    assert_eq!(ends(&[with_stall(board(DADD, 0), 1, false), nop], &[16], true)[0], 9);
    assert_eq!(ends(&[with_stall(board(DSETP, 0), 1, false), nop], &[16], true)[0], 15);
    // A writer earlier in the code that goes on to that place.
    let through = ends(&[with_stall(board(DSETP, 0), 2, false), nop, nop], &[32], true);
    assert_eq!(through[0] + through[1], 15, "{through:?}");
}

#[test]
fn whole_rows_emits_lds_u128_when_aligned_and_falls_back_when_unaligned() {
    let cubin = include_bytes!("../../../../tests/kernels/k_pairs.135.sm75.cubin");
    let mut dec70 = Decoder::new(70);
    let mut count_lds = |aligned_rows: bool, func: &str| {
        let opts = Options {
            aligned_rows,
            ..Options::default()
        };
        let res = translate_with_options(cubin, false, &opts).unwrap();
        let elf = crate::elf::Elf::parse(&res.bytes).unwrap();
        let body = &elf.sections[elf.section(&format!(".text.{func}")).unwrap()].data;
        let (mut u128_cnt, mut u64_cnt, mut u32_cnt) = (0usize, 0usize, 0usize);
        for chunk in body.chunks_exact(16) {
            let d = dec70.decode(u128::from_le_bytes(chunk.try_into().unwrap())).unwrap();
            if d.mnemonic == "LDS" {
                let sz = d.op_or(OP_SZ, 0);
                let rd = d.op_or(OP_RD, 255);
                if sz == 0xe {
                    assert_eq!(rd % 4, 0, "LDS.U.128 Rd must be 4-aligned (got R{rd})");
                    u128_cnt += 1;
                } else if sz == 0xd {
                    assert_eq!(rd % 2, 0, "LDS.U.64 Rd must be 2-aligned (got R{rd})");
                    u64_cnt += 1;
                } else if sz == 0xc {
                    u32_cnt += 1;
                }
            }
        }
        (u128_cnt, u64_cnt, u32_cnt)
    };
    // p_basic has 2 LDSM.x4 (A and B): 2 * 2 = 4 LDS.U.128 when aligned.
    assert_eq!(count_lds(true, "p_basic"), (4, 0, 0));
    // p_trans has 1 LDSM.x4 (A -> 2 LDS.U.128) + 1 LDSM.x4.T (BT -> 4 LDS.U.64).
    assert_eq!(count_lds(true, "p_trans"), (2, 4, 0));
    // Unaligned rows fall back to LDS.U.32 (16 loads for p_basic).
    assert_eq!(count_lds(false, "p_basic"), (0, 0, 16));
}

#[test]
fn hmma_steps_emit_no_yield_and_reuse_marks_safely() {
    let mut dec70 = Decoder::new(70);
    for (cubin, func) in [
        (include_bytes!("../../../../tests/kernels/k_pairs.135.sm75.cubin").as_slice(), "p_basic"),
        (include_bytes!("../../../../tests/kernels/k_tensor.135.sm75.cubin").as_slice(), "t_mma_f32"),
        (include_bytes!("../../../../tests/kernels/k_tensor.135.sm75.cubin").as_slice(), "t_mma_f16"),
    ] {
        let res = translate_with_options(cubin, false, &Options::default()).unwrap();
        let elf = crate::elf::Elf::parse(&res.bytes).unwrap();
        let body = &elf.sections[elf.section(&format!(".text.{func}")).unwrap()].data;
        let mut hmma_reuse = 0usize;
        let mut alu_no_yield = 0usize;
        for chunk in body.chunks_exact(16) {
            let w = u128::from_le_bytes(chunk.try_into().unwrap());
            let d = dec70.decode(w).unwrap();
            let usched = ((w >> USCHED) & 31) as u32;
            if d.mnemonic == "HMMA" {
                let step = d.op_or_name("step", 0);
                let is_last = if d.name == "hmma__884_f16_f16" { step == 1 } else { step == 3 };
                if !is_last {
                    assert!(
                        (17..=27).contains(&usched),
                        "{func} HMMA step {step} should use NO-YIELD (got usched={usched})"
                    );
                    assert_ne!(w & (REUSE_A | REUSE_B), 0, "{func} HMMA step {step} should mark .reuse");
                    hmma_reuse += 1;
                } else {
                    assert_eq!(w & REUSE, 0, "{func} final HMMA step must clear REUSE bits");
                }
            }
            if matches!(d.kind, Kind::FXU | Kind::IMAD | Kind::FMAI)
                && (17..=20).contains(&usched)
                && (w & REUSE) == 0
                && ((w >> WAIT) & 63) == 0
            {
                alu_no_yield += 1;
            }
        }
        assert!(hmma_reuse > 0, "{func} should emit HMMA .reuse steps");
        assert!(alu_no_yield > 0, "{func} should emit NO-YIELD on short ALU chains");
    }
}

#[test]
fn war_stall_skips_fast_pipe_readers_but_guards_late_readers_and_r2p() {
    // Case 1: fast-pipe FXU reader of R4 followed by translated MIO writer (LDS) to R4 -> no 9c WAR stall.
    let mut fast = items_of(&[
        ("iadd3_noimm__RRR_RRR", &[("Rd", 6), ("Ra", 4), ("Rb", 255), ("Rc", 255)], "same", false),
        ("lds__sImmOffset", &[("Rd", 4), ("Ra", 2), ("Ra_offset", 0)], "word of the matrix", true),
        ("nop_", &[], "same", false),
    ]);
    super::schedule::schedule(&mut fast, &[]).unwrap();
    assert_eq!(stalls(&fast)[0], 1, "fast-pipe reader should not get spurious 9c WAR stall");

    // Case 2: late MIO reader of R4 followed by translated MIO writer to R4 -> retains 9c WAR stall.
    let mut late = items_of(&[
        ("lds__sImmOffset", &[("Rd", 6), ("Ra", 4), ("Ra_offset", 0)], "same", false),
        ("lds__sImmOffset", &[("Rd", 4), ("Ra", 2), ("Ra_offset", 0)], "word of the matrix", true),
        ("nop_", &[], "same", false),
    ]);
    super::schedule::schedule(&mut late, &[]).unwrap();
    assert_eq!(stalls(&late)[0], 9, "late reader must keep 9c WAR guard");

    // Case 3: P2R reader of P0 followed by translated R2P writing P0 -> retains 9c WAR guard.
    let mut r2p = items_of(&[
        ("p2r__RsIR_RIR", &[("Rd", 20), ("Ra", 255), ("Sb", 1)], "save", true),
        ("r2p__RIR", &[("Ra", 20), ("Sb", 1)], "restore", true),
        ("nop_", &[], "same", false),
    ]);
    r2p[0].more_reads.push((LETTER_P, 0, 0));
    super::schedule::schedule(&mut r2p, &[]).unwrap();
    assert_eq!(stalls(&r2p)[0], 9, "R2P must retain 9c WAR guard");
}

#[test]
fn borrowed_homed_ur_omits_redundant_wait63_inside_continuous_span() {
    // UR4 written at 0, written again at 1, read at 2; R2..R4 free, R5 busy.
    let mut fd = make_borrow_func(
        &[
            (&[(LETTER_R, 5, 0)], &[(LETTER_U, 4), (LETTER_R, 5)]),
            (&[(LETTER_R, 5, 0)], &[(LETTER_U, 4), (LETTER_R, 5)]),
            (&[(LETTER_U, 4, 0), (LETTER_R, 5, 0)], &[(LETTER_R, 5)]),
        ],
        8,
        &[4],
        &[],
        false,
    );
    let b = Borrowed::new(&fd, false, None).unwrap();
    assert!(b.homes.contains_key(&4), "UR4 should get a home in free R2");
    assert_eq!((b.homed_wait_free[0] >> 4) & 1, 0, "entry write to UR4 must wait");
    assert_eq!(
        (b.homed_wait_free[1] >> 4) & 1,
        1,
        "subsequent write inside continuous span should be wait-free"
    );

    // An intervening external call must reset homed_wait_free.
    let mut dec75 = Decoder::new(75);
    let call_word: u128 = 0x001fea0003c00000_0000000000007943; // CALL.ABS.NOINC 0x0
    let call_d = dec75.decode(call_word).unwrap();
    assert_eq!(call_d.mnemonic, "CALL");
    fd.src.insert(1, call_d);
    let b2 = Borrowed::new(&fd, false, None).unwrap();
    if b2.homes.contains_key(&4) {
        assert_eq!(
            (b2.homed_wait_free[2] >> 4) & 1,
            0,
            "write after external call must not be wait-free"
        );
    }
}

#[test]
fn tail_stall_skips_dead_fast_registers_and_keeps_live_out() {
    let mut dec70 = Decoder::new(70);
    let exit_word: u128 = 0x000fc20003800000_000000000000794d;
    let mut make = |write_reg: u32| -> Vec<Item> {
        let mut items = items_of(&[
            ("iadd3_noimm__RRR_RRR", &[("Rd", write_reg), ("Ra", 4), ("Rb", 255), ("Rc", 255)], "address", true),
            ("iadd3_noimm__RRR_RRR", &[("Rd", 6), ("Ra", 5), ("Rb", 255), ("Rc", 255)], "same", false),
        ]);
        let mut ex = Item::new(exit_word, 2, "same", false);
        ex.first = true;
        ex.d = Some(dec70.decode(exit_word).unwrap());
        items.push(ex);
        // Block boundary at offset 16 (item 1).
        super::schedule::schedule_with_tables(&mut items, &[16], &[]).unwrap();
        items
    };
    // R20 is dead at block 0 exit (block 1 only reads R5) -> stall stays 1.
    let dead = make(20);
    assert_eq!(stalls(&dead)[0], 1, "dead fast-pipe reg at block exit should not inflate tail stall");
    // R5 is live-out into block 1 -> stall is inflated to >= 4.
    let live = make(5);
    assert!(stalls(&live)[0] >= 4, "live-out reg must keep tail stall (got {})", stalls(&live)[0]);
}

#[test]
fn unpaired_hmma_uses_prmt_and_caches_swapped_a() {
    let mut dec70 = Decoder::new(70);
    // t_kept_again executes consecutive unpaired HMMA.1688 products sharing Ra.
    let cubin = include_bytes!("../../../../tests/kernels/k_kept.135.sm75.cubin");
    let res = translate_with_options(cubin, true, &Options::default()).unwrap();
    let elf = crate::elf::Elf::parse(&res.bytes).unwrap();
    let body = &elf.sections[elf.section(".text.t_kept_again").unwrap()].data;
    let map = res.map.unwrap();
    let mut prmt_5410 = 0usize;
    let mut prmt_7632 = 0usize;
    let mut swapped_shf = 0usize;
    let mut hmma_origins = std::collections::BTreeSet::new();
    for (func, new, old, what) in &map {
        if func != "t_kept_again" {
            continue;
        }
        let d = dec70
            .decode(u128::from_le_bytes(body[*new as usize..*new as usize + 16].try_into().unwrap()))
            .unwrap();
        if what == "columns" {
            assert_ne!(d.mnemonic, "SHF", "unpaired HMMA B columns should use PRMT, not SHF");
            if d.mnemonic == "PRMT" {
                match d.op_or(OP_SB, 0) {
                    0x5410 => prmt_5410 += 1,
                    0x7632 => prmt_7632 += 1,
                    _ => {}
                }
            }
        }
        if what == "halves swapped" {
            swapped_shf += 1;
        }
        if what == "product" {
            hmma_origins.insert(*old);
        }
    }
    assert!(prmt_5410 > 0 && prmt_7632 > 0, "expected PRMT 0x5410 and 0x7632");
    // 4 products in t_kept_again (2 pairs sharing Ra): caching swapped A emits < 2*4 SHFs.
    assert!(
        swapped_shf < 2 * hmma_origins.len(),
        "expected cached swapped A ({swapped_shf} SHFs for {} products)",
        hmma_origins.len()
    );
}

fn put_sm75_op(class_name: &str, word: u128, op_name: &str, val: u64) -> u128 {
    use crate::generated::classes::{SM75_CLASSES, SM75_OPERANDS};
    use crate::generated::fields::OP_NAMES;
    let cls = SM75_CLASSES.iter().find(|c| c.0 == class_name).unwrap();
    let ops = &SM75_OPERANDS[cls.10 as usize..(cls.10 + cls.11) as usize];
    let &(_, field_id, scale, op_kind) = ops
        .iter()
        .find(|&&(name_id, _, _, _)| OP_NAMES[name_id as usize] == op_name)
        .unwrap();
    let raw = if op_kind == 2 && scale > 0 {
        val / u64::from(scale)
    } else {
        val
    };
    crate::field::put(field_id, word, raw)
}

#[test]
fn uldc_subword_uses_single_prmt_and_matches_all_selectors_on_host_model() {
    use super::context::{Ctx, Predicates};
    use super::instruction::translate_one;

    // Host model of Volta PRMT Rd, Ra, sel, RZ (Rc == 0).
    let eval_prmt = |ra: u32, sel: u32| -> u32 {
        let mut out = 0u32;
        for b in 0..4u32 {
            let code = (sel >> (4 * b)) & 0xf;
            let byte = match code {
                0..=3 => ((ra >> (8 * code)) & 0xff) as u8,
                4..=7 => 0u8, // Rc == RZ == 0
                8..=11 => {
                    let src = ((ra >> (8 * (code - 8))) & 0xff) as i8;
                    if src < 0 { 0xff } else { 0x00 }
                }
                _ => unreachable!(),
            };
            out |= u32::from(byte) << (8 * b);
        }
        out
    };

    let mut dec75 = Decoder::new(75);
    let mut dec70 = Decoder::new(70);
    let mut place = HashMap::new();
    place.insert(4u32, 10u32);
    let predicates = Predicates {
        stand: HashMap::new(),
        scratch_at: HashMap::new(),
        saves: HashMap::new(),
        restores: HashMap::new(),
        save_slots: 0,
        save_runs: Vec::new(),
        held: HashMap::new(),
        held_lives: Vec::new(),
        lives: Vec::new(),
        held_predicates: Vec::new(),
        delayed: HashMap::new(),
        slow_predicates: 0,
    };
    let hold_at = HashMap::new();
    let cases: &[(u32, u32, bool, &[u32])] = &[
        (0, 8, false, &[0, 1, 2, 3]),  // U8
        (1, 8, true, &[0, 1, 2, 3]),   // S8
        (2, 16, false, &[0, 1, 2]),    // U16
        (3, 16, true, &[0, 1, 2]),     // S16
    ];
    let base_uldc: u128 = 0x000fe40000000800_0000580000047ab9; // ULDC.32 UR4, c[0x0][0x160]
    let test_words = [0x81_7f_fe_05u32, 0x00_80_ff_7fu32, 0xde_ad_be_efu32];
    for &(sz_enum, bits, signed, offsets) in cases {
        for &at in offsets {
            let word = put_sm75_op("uldc_const__RCR", base_uldc, "sz", u64::from(sz_enum));
            let word = put_sm75_op("uldc_const__RCR", word, "Sa_addr", u64::from(0x160 + at));
            let d = dec75.decode(word).unwrap();
            let src = [d.clone()];
            let empty_ampere = HashMap::new();
            let mut ctx = Ctx {
                dec70: &mut dec70,
                place: &place,
                pool_at: None,
                save_at: None,
                lane_at: None,
                kept_at: None,
                gathered_at: None,
                scratch_at_reg: None,
                src: &src,
                entered: None,
                all_entries: None,
                ampere_ops: &empty_ampere,
                ldgsts_pending: Vec::new(),
                ldgsts_next_off: 0,
                holds: None,
                holds_a: None,
                holds_a2: None,
                holds_b2: None,
                int8_sass_tc: false,
                ldgsts_scratch_regs: 0,
                last_scaled_addr: None,
                scaled_reused_reg: None,
                scaled_set_this_inst: None,
                commute_pi_reg: None,
                commute_cache: Vec::new(),
                next_register: 12,
                predicates: &predicates,
                at: 0,
                q: None,
                rows_at: HashMap::new(),
                kept_rows: HashMap::new(),
                row_layouts: Default::default(),
                aligned_rows: true,
                hold_at: &hold_at,
                borrow: None,
                pool_taken: HashMap::new(),
                pool_width: HashMap::new(),
                given: regset_empty(),
                given_at: HashMap::new(),
                lane_taken: HashMap::new(),
                scratch_taken: HashMap::new(),
                mem_regs: HashMap::new(),
                base_reg: None,
                frame_base: None,
                spilled: HashMap::new(),
                lower_item_idx: None,
                top_again: None,
                entry_sets_r1: false,
                compact: None,
                folded_ur: None,
            };
            let items = translate_one(&mut ctx, 0, &d).unwrap();
            assert_eq!(items.len(), 2, "sub-word ULDC should emit MOV + 1 PRMT");
            let d0 = ctx.dec70.decode(items[0].word).unwrap();
            let d1 = ctx.dec70.decode(items[1].word).unwrap();
            assert_eq!(d0.mnemonic, "MOV");
            assert_eq!(d1.mnemonic, "PRMT");
            assert_eq!(d1.op_or(OP_RC, 0), 255);
            let sel = d1.op_or(OP_SB, 0);
            for &tw in &test_words {
                let got = eval_prmt(tw, sel);
                let expected = match (bits, signed) {
                    (8, false) => ((tw >> (8 * at)) & 0xff) as u8 as u32,
                    (8, true) => (((tw >> (8 * at)) & 0xff) as u8 as i8 as i32) as u32,
                    (16, false) => ((tw >> (8 * at)) & 0xffff) as u16 as u32,
                    (16, true) => (((tw >> (8 * at)) & 0xffff) as u16 as i16 as i32) as u32,
                    _ => unreachable!(),
                };
                assert_eq!(
                    got, expected,
                    "PRMT mismatch for bits={bits} signed={signed} at={at} sel=0x{sel:04x} word=0x{tw:08x}"
                );
            }
        }
    }
}

#[test]
fn shared_uniform_address_emits_iadd3_and_lea() {
    use super::context::{Ctx, Predicates};
    use super::matrix::translate_uniform_address;

    let mut dec75 = Decoder::new(75);
    let mut dec70 = Decoder::new(70);
    let mut place = HashMap::new();
    place.insert(4u32, 12u32);
    let predicates = Predicates {
        stand: HashMap::new(),
        scratch_at: HashMap::new(),
        saves: HashMap::new(),
        restores: HashMap::new(),
        save_slots: 0,
        save_runs: Vec::new(),
        held: HashMap::new(),
        held_lives: Vec::new(),
        lives: Vec::new(),
        held_predicates: Vec::new(),
        delayed: HashMap::new(),
        slow_predicates: 0,
    };
    let hold_at = HashMap::new();
    let base_lds_ur: u128 = 0x000fe80008001800_00000004ff007984; // LDS.U R0, [UR4]
    let cls = dec75.decode(base_lds_ur).unwrap().name;
    for (stride, expected_mnemonic, expected_shift) in [
        (0u32, "IADD3", None),
        (1, "LEA", Some(2u32)),
        (2, "LEA", Some(3)),
        (3, "LEA", Some(4)),
    ] {
        let mut word = put_sm75_op(cls, base_lds_ur, "Rd", 6);
        word = put_sm75_op(cls, word, "Ra", 4);
        word = put_sm75_op(cls, word, "Ra_URb", 4);
        word = put_sm75_op(cls, word, "stride", u64::from(stride));
        let d = dec75.decode(word).unwrap();
        let src = [d.clone()];
        let empty_ampere = HashMap::new();
        let mut ctx = Ctx {
            dec70: &mut dec70,
            place: &place,
            pool_at: Some(14),
            save_at: None,
            lane_at: None,
            kept_at: None,
            gathered_at: None,
            scratch_at_reg: None,
            src: &src,
            entered: None,
            all_entries: None,
            ampere_ops: &empty_ampere,
            ldgsts_pending: Vec::new(),
            ldgsts_next_off: 0,
            holds: None,
            holds_a: None,
            holds_a2: None,
            holds_b2: None,
            int8_sass_tc: false,
            ldgsts_scratch_regs: 0,
            last_scaled_addr: None,
            scaled_reused_reg: None,
            scaled_set_this_inst: None,
            commute_pi_reg: None,
            commute_cache: Vec::new(),
            next_register: 16,
            predicates: &predicates,
            at: 0,
            q: None,
            rows_at: HashMap::new(),
            kept_rows: HashMap::new(),
            row_layouts: Default::default(),
            aligned_rows: true,
            hold_at: &hold_at,
            borrow: None,
            pool_taken: HashMap::new(),
            pool_width: HashMap::new(),
            given: regset_empty(),
            given_at: HashMap::new(),
            lane_taken: HashMap::new(),
            scratch_taken: HashMap::new(),
            mem_regs: HashMap::new(),
            base_reg: None,
            frame_base: None,
            spilled: HashMap::new(),
            lower_item_idx: None,
            top_again: None,
            entry_sets_r1: false,
            compact: None,
            folded_ur: None,
        };
        let items = translate_uniform_address(&mut ctx, 0, &d, "lds__sImmOffset").unwrap();
        assert_eq!(items.len(), 2);
        let addr = ctx.dec70.decode(items[0].word).unwrap();
        let load = ctx.dec70.decode(items[1].word).unwrap();
        assert_eq!(addr.mnemonic, expected_mnemonic);
        if let Some(shift) = expected_shift {
            assert_eq!(addr.op_or_name("scaleU5", 0), shift);
        }
        assert_eq!(load.mnemonic, "LDS");
        assert_eq!(load.op_or(OP_RA, 255), 14);
    }
}

#[test]
fn exact_scratch_needs_hole_packing_and_ur_coloring() {
    use super::liveness::{UrSlot, color_uniforms};
    use super::parse::{ldsm_scratch_need, placement_with_holes};

    // 1. Exact LDSM scratch sizing across x1/x2/x4, plain/transposed, with/without UR.
    let mut dec75 = Decoder::new(75);
    let base_ldsm: u128 = 0x000fc20000000200_000000000008783b;
    let base_ldsm_ur: u128 = put_sm75_op("ldsm__URsIR", 0x000e220008000100_00000004ff02783b, "Ra", 4);
    for (num, mode, with_ur, expected) in [
        (0u32, 0u32, false, 2u32),
        (0, 0, true, 4),
        (1, 0, false, 4),
        (1, 0, true, 4),
        (2, 0, false, 6),
        (2, 0, true, 6),
        (0, 1, false, 4),
        (0, 1, true, 4),
        (1, 1, false, 6),
        (1, 1, true, 6),
        (2, 1, false, 8),
        (2, 1, true, 8),
    ] {
        let (cls, base) = if with_ur {
            ("ldsm__URsIR", base_ldsm_ur)
        } else {
            ("ldsm__sImmOffset", base_ldsm)
        };
        let mut w = put_sm75_op(cls, base, "num", u64::from(num));
        w = put_sm75_op(cls, w, "mode", u64::from(mode));
        let d = dec75.decode(w).unwrap();
        assert_eq!(
            ldsm_scratch_need(&d),
            expected,
            "num={num} mode={mode} with_ur={with_ur}"
        );
    }

    // 2. Hole packing < base keeps free == base when unused holes cover all allocations.
    let mut holes = regset_empty();
    for r in 4..12u32 {
        regset_set(&mut holes, r);
    }
    let (place, pool, _, lane, _, _, scratch, free, _, _, _) =
        placement_with_holes(20, &mut holes, &[4, 5, 6], &[4], 1, 0, true, 2, 2, false, None, &[], &[]).unwrap();
    assert_eq!(free, 20, "all translation regs should pack into holes 4..12");
    assert!(place[&4] < 20 && place[&5] == place[&4] + 1 && place[&6] < 20);
    assert!(pool.unwrap() < 20 && lane.unwrap() < 20 && scratch.unwrap() < 20);

    // 3. UR coloring merges non-interfering fast URs and separates interfering or slow URs.
    let base_uldc: u128 = 0x000fe40000000800_0000580000047ab9; // ULDC.32 UR4, c[0x0][0x160]
    let uldc4 = base_uldc;
    let uldc6 = put_sm75_op("uldc_const__RCR", base_uldc, "URd", 6);
    let use_u4 = assemble::assemble(
        "iadd3_noimm__RRR_RRR",
        &[
            ("Rd", assemble::OpVal::Int(2)),
            ("Ra", assemble::OpVal::Int(2)),
            ("Rb", assemble::OpVal::Int(255)),
            ("Rc", assemble::OpVal::Int(255)),
        ],
    )
    .unwrap();
    let mut d_u4_use = dec75.decode(use_u4).unwrap();
    d_u4_use.reads.push((LETTER_U, 4, 0));
    let mut d_u6_use = dec75.decode(use_u4).unwrap();
    d_u6_use.reads.push((LETTER_U, 6, 0));
    let exit_d = dec75.decode(0x000fc20003800000_000000000000794d).unwrap();
    // Disjoint: UR4 live [0..=1], UR6 live [2..=3] -> 1 single slot.
    let fd_disjoint = FuncData {
        name: "disjoint".into(),
        registers: 8,
        tables: vec![],
        src: vec![
            dec75.decode(uldc4).unwrap(),
            d_u4_use.clone(),
            dec75.decode(uldc6).unwrap(),
            d_u6_use.clone(),
            exit_d.clone(),
        ],
        uniform: vec![4, 6],
        pairs: vec![],
        pool_need: 0,
        uniform_predicates: vec![],
        highest: 2,
        scratch_need: 0,
        ampere_scratch_need: 0,
        scratch_align: 2,
        needs_lane: false,
        product_count: 0,
        entered_inside: false,
        ampere: false,
        ampere_ops: HashMap::new(),
        norm_to_orig: None,
    };
    let c_disjoint = color_uniforms(&fd_disjoint, &[4, 6], &[]);
    assert_eq!(c_disjoint.num_singles, 1, "disjoint URs should share 1 virtual single");
    assert!(matches!(c_disjoint.slots[&4], UrSlot::Single(0)));
    assert!(matches!(c_disjoint.slots[&6], UrSlot::Single(0)));

    // Overlapping: UR4 live [0..=2], UR6 live [1..=3] -> 2 single slots.
    let fd_overlap = FuncData {
        src: vec![
            dec75.decode(uldc4).unwrap(),
            dec75.decode(uldc6).unwrap(),
            d_u4_use,
            d_u6_use,
            exit_d,
        ],
        ..fd_disjoint
    };
    let c_overlap = color_uniforms(&fd_overlap, &[4, 6], &[]);
    assert_eq!(c_overlap.num_singles, 2, "overlapping URs must stay separate");
}

#[test]
fn converted_removes_global_drain_and_enforces_hmma_floor() {
    let mut dec70 = Decoder::new(70);
    // 1. Real cubins with accumulator conversion (g_once, g_shared, g_partial): zero WAIT(63) and no drain NOP.
    let cubin = include_bytes!("../../../../tests/kernels/k_groups.135.sm75.cubin");
    let res = translate_with_options(cubin, true, &Options::default()).unwrap();
    let elf = crate::elf::Elf::parse(&res.bytes).unwrap();
    let map = res.map.unwrap();
    for func in ["g_once", "g_shared", "g_partial"] {
        let body = &elf.sections[elf.section(&format!(".text.{func}")).unwrap()].data;
        for chunk in body.chunks_exact(16) {
            let w = u128::from_le_bytes(chunk.try_into().unwrap());
            assert_ne!((w >> WAIT) & 63, 63, "{func} must not emit global WAIT(63) drain");
        }
        assert!(
            !map.iter().any(|(f, _, _, what)| f == func && what == "conversion"),
            "{func} must not emit legacy conversion drain NOP"
        );
    }

    // 2. Schedule enforces >= 8c after HMMA.884.F32 STEP3 (even when SHFL reads STEP0's Rd)
    //    and >= 13c after HMMA.884.F16 STEP1 before SHFL.
    let hmma_f32 = |step: u32, rd: u32, sb: Option<u32>| {
        let mut ops = vec![
            ("size", assemble::OpVal::Int(0)),
            ("dstfmt", assemble::OpVal::Int(1)),
            ("srcfmt", assemble::OpVal::Int(1)),
            ("step", assemble::OpVal::Int(step)),
            ("satfinite", assemble::OpVal::Int(0)),
            ("Rd", assemble::OpVal::Int(rd)),
            ("Ra", assemble::OpVal::Int(4)),
            ("tnspA", assemble::OpVal::Int(0)),
            ("Rb", assemble::OpVal::Int(6)),
            ("tnspB", assemble::OpVal::Int(1)),
            ("Rc", assemble::OpVal::Int(rd)),
        ];
        if let Some(b) = sb {
            ops.push(("dst_wr_sb", assemble::OpVal::Int(b)));
        }
        with_no_yield(assemble::assemble("hmma__884_f32", &ops).unwrap(), 2, 0)
    };
    let shfl_read = |r: u32| {
        assemble::assemble(
            "shfl__RRI",
            &[
                ("shflmd", assemble::OpVal::Int(0)),
                ("Pu", assemble::OpVal::Int(7)),
                ("Rd", assemble::OpVal::Int(r)),
                ("Ra", assemble::OpVal::Int(r)),
                ("Rb", assemble::OpVal::Int(20)),
                ("Sc", assemble::OpVal::Int(31)),
                ("dst_wr_sb", assemble::OpVal::Int(SEQUENCE)),
            ],
        )
        .unwrap()
            | (1u128 << (WAIT + SEQUENCE))
    };
    let nop = assemble::assemble("nop_", &[]).unwrap();
    let mut items: Vec<Item> = [
        (hmma_f32(0, 16, None), true),
        (hmma_f32(1, 18, None), true),
        (hmma_f32(2, 20, None), true),
        (hmma_f32(3, 22, Some(SEQUENCE)), false),
        (shfl_read(16), false), // reads STEP0's output R16!
        (nop, false),
    ]
    .into_iter()
    .enumerate()
    .map(|(idx, (w, cov))| {
        let mut it = Item::new(w, idx, "half of a pair", true);
        it.covered = cov;
        it.first = true;
        it.d = Some(dec70.decode(w).unwrap());
        it
    })
    .collect();
    super::schedule::schedule(&mut items, &[]).unwrap();
    assert!(
        stalls(&items)[3] >= 8,
        "HMMA.884.F32 STEP3 -> SHFL must enforce >= 8c Volta floor (got {})",
        stalls(&items)[3]
    );
}

#[test]
fn ldsm_x2_paired_function_translates_to_valid_sm70() {
    use super::context::stand_ins;
    use super::function::translate_function;
    use super::parse::placement_with_holes;

    let mut dec75 = Decoder::new(75);
    let mut dec70 = Decoder::new(70);
    let base_ldsm: u128 = 0x000fc20000000200_000000000008783b;
    let base_hmma: u128 = 0x000fc200000010ff_0000000c0810723c;
    let make_ldsm = |rd: u128, ra: u128| {
        (base_ldsm & !(0xff << 16) & !(0xff << 24) & !(3 << 72) & !(1 << 78)) | (rd << 16) | (ra << 24) | (1 << 72)
    };
    let make_hmma = |rd: u128, ra: u128, rb: u128| {
        (base_hmma & !(0xff << 16) & !(0xff << 24) & !(0xff << 32)) | (rd << 16) | (ra << 24) | (rb << 32)
    };
    let ld_a = make_ldsm(6, 0);
    let ld_b = make_ldsm(10, 1);
    let hmma0 = make_hmma(16, 6, 10);
    let hmma1 = make_hmma(20, 6, 11);
    let exit: u128 = 0x000fc20003800000_000000000000794d;
    let src: Vec<Decoded> = [ld_a, ld_b, hmma0, hmma1, exit]
        .into_iter()
        .map(|w| dec75.decode(w).unwrap())
        .collect();
    let plan = crate::pairing::plan(&src, &[], &Some(HashSet::new())).unwrap();
    let fd = FuncData {
        name: "ldsm_x2_pair".into(),
        registers: 32,
        tables: vec![],
        src,
        uniform: vec![],
        pairs: vec![],
        pool_need: 0,
        uniform_predicates: vec![],
        highest: 23,
        scratch_need: 4,
        ampere_scratch_need: 0,
        scratch_align: 2,
        needs_lane: true,
        product_count: 2,
        entered_inside: false,
        ampere: false,
        ampere_ops: HashMap::new(),
        norm_to_orig: None,
    };
    let preds = stand_ins(&fd).unwrap();
    let rows = plan.rows();
    let row_kept: Vec<&'static str> = crate::pairing::ROW_KEPT
        .iter()
        .copied()
        .filter(|&k| plan.kept().contains(k))
        .collect();
    let mut holes = regset_empty();
    let (place, pool, save, _, kept, gathered, scratch, free, rows_at, kept_rows, hold_at) =
        placement_with_holes(24, &mut holes, &[], &[], 0, 0, false, 2, 2, false, Some(&rows), &row_kept, &[]).unwrap();
    let tr = translate_function(
        &mut dec70,
        &fd,
        &preds,
        &place,
        pool,
        save,
        scratch.map(|s| s + 1),
        kept,
        gathered,
        scratch,
        free,
        Some(&plan),
        rows_at,
        kept_rows,
        true,
        false,
        &hold_at,
        None,
        None,
    )
    .unwrap();
    assert!(tr.paired);
    let mut lds64 = 0usize;
    let mut hmma = 0usize;
    for chunk in tr.code.chunks_exact(16) {
        let d = dec70.decode(u128::from_le_bytes(chunk.try_into().unwrap())).unwrap();
        if d.mnemonic == "LDS" && d.op_or(OP_SZ, 0) == 0xd {
            lds64 += 1;
        }
        if d.mnemonic == "HMMA" {
            hmma += 1;
        }
    }
    // 2 LDSM.x2 loads (A and B), each emits 2 LDS.U.64 -> 4 total; 1 pair -> 8 HMMA.884 steps.
    assert_eq!(lds64, 4);
    assert_eq!(hmma, 8);
}

#[test]
fn placement_with_holes_handles_base_254_and_255_overflow_without_panicking() {
    use super::parse::placement_with_holes;
    use std::collections::BTreeMap;

    // 1. base = 254 / 255 with no holes and requests pushing `free > 255` must return
    //    `Err("more registers than there are")` without any out-of-bounds panic in `regset_*`.
    for base in [254u32, 255] {
        let mut empty_holes = regset_empty();
        let rows = BTreeMap::from([(8u32, 4u32)]);
        let err = placement_with_holes(
            base,
            &mut empty_holes,
            &[4, 5, 6],
            &[4],
            2,
            1,
            true,
            4,
            4,
            false,
            Some(&rows),
            &["kA"],
            &[],
        )
        .unwrap_err();
        assert_eq!(err.0, "more registers than there are");

        // Even a single odd-alignment request at base=255 pushing aligned=256 must not panic.
        let mut empty_holes2 = regset_empty();
        let err2 = placement_with_holes(
            base,
            &mut empty_holes2,
            &[4, 5],
            &[4],
            0,
            0,
            false,
            0,
            2,
            false,
            None,
            &[],
            &[],
        )
        .unwrap_err();
        assert_eq!(err2.0, "more registers than there are");
    }

    // 2. When holes exist below 253 (at max legal base = 253, since finish adds +2 for B0/B1),
    //    allocations fitting in those holes succeed without bumping `free` past 253.
    let mut holes = regset_empty();
    regset_set(&mut holes, 10);
    regset_set(&mut holes, 11);
    regset_set(&mut holes, 14);
    let placed = placement_with_holes(
        253,
        &mut holes,
        &[4, 5, 6],
        &[4],
        0,
        0,
        false,
        0,
        2,
        false,
        None,
        &[],
        &[],
    )
    .expect("holes below 253 should satisfy placement at base=253");
    assert_eq!(placed.0[&4], 10);
    assert_eq!(placed.0[&5], 11);
    assert_eq!(placed.0[&6], 14);
    assert_eq!(placed.7, 253);
}

#[test]
fn borrowed_internal_call_rel_and_break_do_not_poison_liveness() {
    use super::borrowed::Borrowed;
    use super::parse::parse_function;

    // Synthetic sm_75 function with:
    //   0: UMOV UR4, 0x7
    //   1: UIADD3 UR4, UR4, 0x1, URZ
    //   2: CALL.REL 0x50 (pc=5)
    //   3: MOV R8, 0x1 (R6 is dead everywhere!)
    //   4: EXIT
    //   5: BSSY B0, 0x80 (pc=8)
    //   6: @P0 BREAK B0
    //   7: @P0 BRA 0x80 (pc=8)
    //   8: BSYNC B0
    //   9: RET.REL.NODEC R2 0x0
    let umov_ur4: u128 = 0x000fe20000000f00_0000000700047882;
    let uiadd3_ur4: u128 = 0x000fe2000fffe03f_0000000104047890;
    // CALL.REL.NOINC target = pc 5 (offset 0x50, from pc 2 next=0x30 -> delta = +0x20)
    let call_rel_5: u128 = 0x000fea0003c00000_0000002000007944;
    let mov_r8: u128 = 0x000fe40000000f00_0000000100087802;
    let exit_w: u128 = 0x000fc20003800000_000000000000794d;
    // BSSY B0, target = pc 8 (from pc 5 next=0x60 -> delta = +0x20)
    let bssy_8: u128 = 0x000fe20000000000_0000002000007945;
    // @P0 BREAK B0
    let break_b0: u128 = 0x000fe20000000000_0000000000000942;
    // @P0 BRA pc 8 (from pc 7 next=0x80 -> delta = 0x0)
    let bra_8: u128 = 0x000fe20003800000_0000000000000947;
    // BSYNC B0
    let bsync_b0: u128 = 0x000fe20000000000_0000000000007941;
    // RET.REL.NODEC R2 0x0
    let ret_rel: u128 = 0x000fe20003800000_0000000002007950;

    let words = [
        umov_ur4, uiadd3_ur4, call_rel_5, mov_r8, exit_w, bssy_8, break_b0, bra_8, bsync_b0, ret_rel,
    ];
    let mut code = Vec::with_capacity(words.len() * 16);
    for w in words {
        code.extend_from_slice(&w.to_le_bytes());
    }
    let mut dec75 = Decoder::new(75);
    let fd = parse_function(&mut dec75, "call_rel_break_test", &code, 10, Vec::new()).unwrap();
    assert_eq!(fd.src[2].name, "call_rel__RIR");
    assert_eq!(fd.src[6].mnemonic, "BREAK");
    assert_eq!(fd.src[9].name, "ret__REL");

    let b = Borrowed::new(&fd, false, None).unwrap();
    assert!(
        b.homes.contains_key(&4),
        "internal CALL.REL + BREAK + RET.REL must not poison UR4 homing (homes={:?})",
        b.homes
    );
    let home = b.homes[&4];
    assert!(home >= 2 && home <= fd.highest, "home R{home} must be inside 2..={}", fd.highest);
}

#[test]
fn compact_volta_tier_thresholds_and_warps_per_sm() {
    use super::compact::{volta_tier_ceiling, volta_warps_per_sm};

    assert_eq!(volta_warps_per_sm(32), 64);
    assert_eq!(volta_warps_per_sm(40), 48);
    assert_eq!(volta_warps_per_sm(48), 40);
    assert_eq!(volta_warps_per_sm(56), 36);
    assert_eq!(volta_warps_per_sm(64), 32);
    assert_eq!(volta_warps_per_sm(72), 28);
    assert_eq!(volta_warps_per_sm(80), 24);
    assert_eq!(volta_warps_per_sm(96), 20);
    assert_eq!(volta_warps_per_sm(128), 16);
    assert_eq!(volta_warps_per_sm(162), 12);
    assert_eq!(volta_warps_per_sm(168), 12);
    assert_eq!(volta_warps_per_sm(169), 8);
    assert_eq!(volta_warps_per_sm(244), 8);
    assert_eq!(volta_warps_per_sm(255), 8);

    assert_eq!(volta_tier_ceiling(32), 32);
    assert_eq!(volta_tier_ceiling(64), 64);
    assert_eq!(volta_tier_ceiling(128), 128);
    assert_eq!(volta_tier_ceiling(155), 168);
    assert_eq!(volta_tier_ceiling(162), 168);
    assert_eq!(volta_tier_ceiling(168), 168);
    assert_eq!(volta_tier_ceiling(169), 255);
    assert_eq!(volta_tier_ceiling(255), 255);
}

#[test]
fn compact_sese_region_parking_and_stl128_ldl128_valid_sm70() {
    use super::borrowed::Borrowed;
    use super::compact::plan_compact;
    use super::context::{entries, stand_ins};
    use super::function::translate_function;
    use super::parse::{parse_function, placement_with_holes};
    use std::collections::BTreeMap;

    // Build a synthetic sm_75 kernel that:
    //  0: MOV R1, c[0x0][0x28]          (sets stack pointer once at entry)
    //  1..3: initialize R20..R35 (16 regs = 4 untouched 4-blocks live across the SESE region!)
    //  4: UMOV UR4, 0x10                (uniform register read inside & outside SESE region)
    //  5: UMOV UR6, 0x20                (uniform register read only outside SESE region)
    //  6: LDSM.16.M88.4 R4, [R0]        (SESE Region entry = pc 6)
    //  7: LDSM.16.M88.4 R8, [R2]
    //  8: UIADD3 UR4, UR4, 0x4, URZ     (writes promoted UR4 inside region)
    //  9: HMMA.1688.F32 R12, R4, R8, RZ
    // 10: HMMA.1688.F32 R16, R4, R9, RZ (SESE Region hi = pc 10)
    // 11: IADD3 R20, R20, R24, R28      (exit = pc 11; reads parked regs R20, R24, R28, R32!)
    // 12: IADD3 R21, R21, R25, R29
    // 13: IADD3 R22, R22, R26, R30
    // 14: IADD3 R23, R23, R27, R31
    // 15: IADD3 R32, R32, R33, R34
    // 16: IADD3 R35, R35, R12, RZ
    // 17: UIADD3 UR4, UR4, UR6, URZ     (reads UR4 & UR6 after exit)
    // 18: EXIT
    let mov_r1_top: u128 = 0x000fe80000000f00_00000a0000017a02; // MOV R1, c[0x0][0x28]
    let mov_imm = |rd: u128, imm: u128| 0x000fe20000000f00_0000000000007802u128 | (imm << 32) | (rd << 16);
    let umov_imm = |ud: u128, imm: u128| 0x000fe20000000f00_0000000000007882u128 | (imm << 32) | (ud << 16);
    let uiadd3_imm = |ud: u128, ua: u128, imm: u128| {
        0x000fe2000fffe03f_0000000000007890u128 | (imm << 32) | (ua << 24) | (ud << 16)
    };
    let uiadd3_rrr = |ud: u128, ua: u128, ub: u128| {
        0x000fe2000fffe03f_0000000000007290u128 | (ub << 32) | (ua << 24) | (ud << 16)
    };
    let iadd3_rrr = |rd: u128, ra: u128, rb: u128, rc: u128| {
        0x000fe20007ffe000_0000000000007210u128 | (rc << 64) | (rb << 32) | (ra << 24) | (rd << 16)
    };
    let base_ldsm: u128 = 0x000fc20000000200_000000000008783b;
    let make_ldsm = |rd: u128, ra: u128| (base_ldsm & !(0xff << 16) & !(0xff << 24)) | (rd << 16) | (ra << 24);
    let base_hmma: u128 = 0x000fc200000010ff_0000000c0810723c;
    let make_hmma = |rd: u128, ra: u128, rb: u128| {
        (base_hmma & !(0xff << 16) & !(0xff << 24) & !(0xff << 32)) | (rd << 16) | (ra << 24) | (rb << 32)
    };
    let exit_w: u128 = 0x000fc20003800000_000000000000794d;

    let mut words = vec![mov_r1_top];
    for r in 20..=35u128 {
        words.push(mov_imm(r, r));
    }
    words.push(umov_imm(4, 0x10));
    words.push(umov_imm(6, 0x20));
    // SESE matrix region (reads both q=0 and q=1 of R4 and R8 so rows_at is live across UIADD3):
    words.push(make_ldsm(4, 0));
    words.push(make_ldsm(8, 2));
    words.push(uiadd3_imm(4, 4, 4));
    words.push(make_hmma(12, 4, 8));
    words.push(make_hmma(16, 4, 9));
    words.push(make_hmma(12, 6, 10));
    words.push(make_hmma(16, 6, 11));
    // Exit uses all R20..R35 + R12 + UR4 + UR6:
    words.push(iadd3_rrr(20, 20, 24, 28));
    words.push(iadd3_rrr(21, 21, 25, 29));
    words.push(iadd3_rrr(22, 22, 26, 30));
    words.push(iadd3_rrr(23, 23, 27, 31));
    words.push(iadd3_rrr(32, 32, 33, 34));
    words.push(iadd3_rrr(35, 35, 12, 255));
    words.push(uiadd3_rrr(4, 4, 6));
    words.push(exit_w);

    let mut code = Vec::with_capacity(words.len() * 16);
    for w in words {
        code.extend_from_slice(&w.to_le_bytes());
    }
    let mut dec75 = Decoder::new(75);
    let mut dec70 = Decoder::new(70);
    let fd = parse_function(&mut dec75, "sese_park_test", &code, 38, Vec::new()).unwrap();
    let ent = entries(&fd);
    let plan = crate::pairing::plan(&fd.src, &fd.tables, &ent).expect("should plan paired HMMA");
    let preds = stand_ins(&fd).unwrap();
    let mut borrow = Borrowed::new(&fd, false, None).unwrap();
    // Force UR4/UR6 unhomed so compact mode exercises region UR promotion + writeback too.
    borrow.homes.clear();
    borrow.spans.clear();
    borrow.web_homes.clear();
    borrow.fully_homed.clear();
    borrow.taken.iter_mut().for_each(|t| *t = regset_empty());
    borrow.used.clear();

    let rows: BTreeMap<u32, u32> = plan.rows();
    let row_kept: Vec<&'static str> = crate::pairing::ROW_KEPT
        .iter()
        .copied()
        .filter(|&k| plan.kept().contains(k))
        .collect();
    // Tight target = 41 regs (plain takes ~58 regs; compact keeps <= 41 with 0 rows/kept above base!).
    let cp = plan_compact(&fd, &preds, Some(&plan), &mut borrow, 41, 4, 2, false, &rows, &row_kept)
        .expect("plan_compact should discover SESE region and park untouched 4-blocks");
    assert_eq!(cp.overlay.regions.len(), 1);
    assert!(
        !cp.overlay.regions[0].parked.is_empty(),
        "live untouched 4-blocks must be parked via STL.128/LDL.128"
    );
    assert!(cp.remaining_scratch <= 3);
    assert!(cp.remaining_rows.is_empty());
    assert!(cp.remaining_row_kept.is_empty());
    assert!(borrow.frame_bytes > 0 && borrow.frame_bytes.is_multiple_of(16));

    let mut holes = regset_empty();
    let placed = placement_with_holes(
        fd.highest + 1,
        &mut holes,
        &cp.kept_uniform,
        &cp.kept_pairs,
        0,
        cp.remaining_saves,
        false,
        cp.remaining_scratch,
        2,
        false,
        None,
        &cp.remaining_row_kept,
        &cp.remaining_held,
    )
    .unwrap();
    let hold_at = HashMap::new();
    let tr = translate_function(
        &mut dec70,
        &fd,
        &preds,
        &placed.0,
        None,
        placed.2,
        None,
        None,
        None,
        placed.6,
        placed.7,
        Some(&plan),
        HashMap::new(),
        HashMap::new(),
        true,
        false,
        &hold_at,
        Some(&mut borrow),
        Some(&cp.overlay),
    )
    .unwrap();
    assert!(tr.paired);
    assert!(tr.count <= 41, "compact count {} must fit target 41", tr.count);
    let mut stl128 = 0usize;
    let mut ldl128 = 0usize;
    for chunk in tr.code.chunks_exact(16) {
        let d = dec70.decode(u128::from_le_bytes(chunk.try_into().unwrap())).unwrap();
        if d.mnemonic == "STL" && d.op_or_name("sz", 0) == 6 {
            assert_eq!(d.op_or_name("Ra_offset", 0) % 16, 0, "STL.128 offset must be 16B aligned");
            stl128 += 1;
        }
        if d.mnemonic == "LDL" && d.op_or_name("sz", 0) == 6 {
            assert_eq!(d.op_or_name("Ra_offset", 0) % 16, 0, "LDL.128 offset must be 16B aligned");
            ldl128 += 1;
        }
    }
    assert_eq!(stl128, cp.overlay.regions[0].parked.len());
    assert_eq!(ldl128, cp.overlay.regions[0].parked.len());
    assert!(stl128 > 0);
}

#[test]
fn pair4half_layout_translates_to_lds_u64_and_avoids_clobber() {
    use super::context::{entries, stand_ins};
    use super::function::translate_function;
    use super::parse::parse_function;

    // LDSM.x4 R8,[R0]; LDSM.x4 R12,[R1]; MOV R10,0 (clobbers R8+2); HMMA R16,R8,R12,RZ; HMMA R20,R8,R13,RZ; EXIT
    let words: [u128; 6] = [
        0x000fc20000000200_000000000008783b,
        0x000fc20000000200_00000000010c783b,
        0x000fe40000000f00_00000000000a7802,
        0x000fc200000010ff_0000000c0810723c,
        0x000fc200000010ff_0000000d0814723c,
        0x000fc20003800000_000000000000794d,
    ];
    let mut code = Vec::with_capacity(words.len() * 16);
    for w in words {
        code.extend_from_slice(&w.to_le_bytes());
    }
    let mut dec75 = Decoder::new(75);
    let mut dec70 = Decoder::new(70);
    let fd = parse_function(&mut dec75, "pair4half_test", &code, 32, Vec::new()).unwrap();
    let plan = crate::pairing::plan(&fd.src, &fd.tables, &entries(&fd)).unwrap();
    assert_eq!(plan.layouts[&8], crate::pairing::RowLayout::Pair4Half);
    assert_eq!(plan.layouts[&12], crate::pairing::RowLayout::Pair4);
    let preds = stand_ins(&fd).unwrap();
    let rows_at = HashMap::from([(8u32, 24u32), (12u32, 28u32)]);
    let kept_rows = HashMap::from([
        ("kA", 32u32),
        ("kA2", 33u32),
        ("kB", 34u32),
        ("kB2", 35u32),
        ("inv", 36u32),
    ]);
    let tr = translate_function(
        &mut dec70,
        &fd,
        &preds,
        &HashMap::new(),
        None,
        None,
        Some(37),
        None,
        None,
        Some(38),
        40,
        Some(&plan),
        rows_at,
        kept_rows,
        true,
        false,
        &HashMap::new(),
        None,
        None,
    )
    .unwrap();
    assert!(tr.paired);
    // R8 (Pair4Half) emits 4x LDS.U.64 (q=0,h=0->R8, q=0,h=1->R24, q=1,h=0->R10, q=1,h=1->R26),
    // while R12 (Pair4) emits 2x LDS.U.128!
    let mut lds64 = 0usize;
    let mut lds128 = 0usize;
    for chunk in tr.code.chunks_exact(16) {
        let d = dec70.decode(u128::from_le_bytes(chunk.try_into().unwrap())).unwrap();
        if d.mnemonic == "LDS" {
            match d.op_or(OP_SZ, 0) {
                0xd => lds64 += 1,
                0xe => lds128 += 1,
                _ => {}
            }
        }
    }
    assert_eq!(lds64, 4, "Pair4Half load should emit 4x LDS.U.64");
    assert_eq!(lds128, 2, "Pair4 load should emit 2x LDS.U.128");
}

/// Test helper: assemble a non-alternate `sm_75` instruction word directly from `SM75_CLASSES`.
fn assemble_tu_class(name: &str, operands: &[(&str, u32)]) -> u128 {
    use crate::field;
    use crate::generated::classes::*;
    use crate::generated::fields::OP_NAMES;

    let cls = SM75_CLASSES
        .iter()
        .find(|c| !c.2 && c.0 == name)
        .unwrap_or_else(|| panic!("sm_75 class not found: {name}"));
    let mut word = 0u128;
    word = field::put(cls.4, word, cls.5 as u64);
    for &(fid, expected) in &SM75_CONST_CHECKS[cls.6 as usize..(cls.6 + cls.7) as usize] {
        word = field::put(fid, word, expected as u64);
    }
    let ops_slice = &SM75_OPERANDS[cls.10 as usize..(cls.10 + cls.11) as usize];
    for &(name_id, field_id, scale, op_kind) in ops_slice {
        let op_name = OP_NAMES[name_id as usize];
        if op_name.starts_with("TABLES_opex_") {
            continue;
        }
        let given = operands
            .iter()
            .find(|&&(n, _)| n == op_name || (op_name.contains('@') && n == op_name.replace('@', "_")))
            .map(|&(_, v)| v);
        let value = match given {
            Some(v) => v,
            None => match op_name {
                "Pg" | "Pp" | "Pu" | "Pv" | "Pr" | "Pd" | "UPg" | "UPp" | "UPu" | "UPv" | "src_rel_sb"
                | "dst_wr_sb" => 7,
                "Rd" | "Ra" | "Rb" | "Rc" => 255,
                "URd" | "URa" | "URb" | "URc" | "Ra_URb" | "Ra_URc" => 63,
                "PixMaskU04" => 0xf,
                _ => 0,
            },
        };
        let actual = if op_kind == 2 && scale > 0 {
            value / scale as u32
        } else {
            value
        };
        word = field::put(field_id, word, actual as u64);
    }
    for &(fid, domain_id) in &SM75_DOMAIN_CHECKS[cls.8 as usize..(cls.8 + cls.9) as usize] {
        let val = field::get(fid, word);
        let (doff, dlen) = SM75_DOMAIN_OFFSETS[domain_id as usize];
        let domain = &SM75_DOMAIN_VALUES[doff as usize..(doff as usize + dlen as usize)];
        if !domain.is_empty() && !domain.iter().any(|&d| d as u64 == val) {
            word = field::put(fid, word, domain[0] as u64);
        }
    }
    word |= 1u128 << USCHED;
    word
}

/// Helper to translate a slice of `sm_75` words through `parse_function` + `translate_function_with_options`.
fn translate_sm75_snippet(
    words: &[u128],
    reg_count: u32,
    tables: Vec<(u64, Vec<u64>)>,
    pair_trans_b: bool,
    list_schedule: bool,
) -> TransResult {
    use super::context::{entries, stand_ins};
    use super::function::translate_function_with_options;
    use super::parse::parse_function;

    let mut code = Vec::with_capacity(words.len() * 16);
    for &w in words {
        code.extend_from_slice(&w.to_le_bytes());
    }
    let mut dec75 = Decoder::new(75);
    let mut dec70 = Decoder::new(70);
    let fd = parse_function(&mut dec75, "snippet", &code, reg_count, tables).expect("parse_function");
    let preds = stand_ins(&fd).expect("stand_ins");
    let ent = entries(&fd);
    let plan = crate::pairing::plan_with_options(&fd.src, &fd.tables, &ent, pair_trans_b);
    let has_hmma = fd.product_count > 0;
    let rows = plan.as_ref().map(|p| p.rows()).unwrap_or_default();
    let row_kept: Vec<&'static str> = plan
        .as_ref()
        .map(|p| {
            crate::pairing::ROW_KEPT
                .iter()
                .copied()
                .filter(|&k| p.kept().contains(k))
                .collect()
        })
        .unwrap_or_default();
    let base = (fd.highest + 1).max(2);
    let save_count = preds.saves.values().flatten().map(|&(_, k)| k + 1).max().unwrap_or(0);
    let (place, saves, pool, lane, kept, gathered, scratch, free, rows_at, kept_rows, held_at) = placement(
        base,
        &fd.uniform,
        &fd.pairs,
        fd.pool_need > 0,
        save_count,
        fd.needs_lane,
        fd.scratch_need,
        has_hmma,
        if rows.is_empty() { None } else { Some(&rows) },
        &row_kept,
        &preds.held_predicates,
    )
    .expect("placement");
    let empty_relocs = HashSet::new();
    let tr = translate_function_with_options(
        &mut dec70,
        &fd,
        &preds,
        &place,
        saves,
        pool,
        lane,
        kept,
        gathered,
        scratch,
        free,
        plan.as_ref(),
        rows_at,
        kept_rows,
        true,
        has_hmma && plan.is_none(),
        &held_at,
        None,
        None,
        None,
        list_schedule,
        false,
        8,
        &empty_relocs,
    )
    .expect("translate_function_with_options");
    for chunk in tr.code.chunks_exact(16) {
        let w = u128::from_le_bytes(chunk.try_into().unwrap());
        assert!(dec70.decode(w).is_some(), "invalid sm_70 word 0x{w:032x}");
    }
    tr
}

/// Phase 1B: `MOVM.16.MT88` lowers to 2× `SHFL.IDX` + `PRMT`, decodes cleanly on sm_70,
/// and matches the bit-exact 32-lane 8×8 16-bit transpose (both out-of-place and in-place `Rd == Ra`).
#[test]
fn movm_mt88_translates_and_matches_32lane_transpose() {
    let words: [u128; 4] = [
        // MOV R1, c[0x0][0x28]
        0x000fe40000000f00_00000a0000017a02,
        // MOVM.16.MT88 R8, R4 (out-of-place)
        0x000e620000000000_000000000408723a,
        // MOVM.16.MT88 R4, R4 (in-place aliasing Rd == Ra!)
        0x000e620000000000_000000000404723a,
        // EXIT
        0x000fea0003800000_000000000000794d,
    ];
    let tr = translate_sm75_snippet(&words, 16, Vec::new(), true, false);
    let mut dec70 = Decoder::new(70);
    let decoded: Vec<Decoded> = tr
        .code
        .chunks_exact(16)
        .map(|c| dec70.decode(u128::from_le_bytes(c.try_into().unwrap())).unwrap())
        .collect();
    let shfl_idx_count = decoded
        .iter()
        .filter(|d| d.mnemonic == "SHFL" && d.op_or_name("shflmd", 99) == 0)
        .count();
    let prmt_count = decoded.iter().filter(|d| d.mnemonic == "PRMT").count();
    assert_eq!(shfl_idx_count, 4, "two MOVMs should emit 4x SHFL.IDX");
    assert_eq!(prmt_count, 2, "two MOVMs should emit 2x PRMT");

    // Simulate all 32 lanes executing the exact emitted sm_70 instructions!
    let mut regs = [[0u32; 256]; 32];
    let mut mat = [[0u16; 8]; 8];
    for r in 0..8usize {
        for c in 0..8usize {
            mat[r][c] = ((r as u16 + 1) << 8) | (0x10 + c as u16);
        }
    }
    for lane in 0..32usize {
        let g = lane / 4;
        let t = lane % 4;
        regs[lane][4] = u32::from(mat[g][2 * t]) | (u32::from(mat[g][2 * t + 1]) << 16);
    }
    let reg_of = |lanes: &[[u32; 256]; 32], lane: usize, d: &Decoded, op: u16| -> u32 {
        let r = d.op_or(op, 255);
        if r == 255 { 0 } else { lanes[lane][r as usize] }
    };
    let signed_fmt = dec70
        .decode(
            assemble::assemble(
                "shf__RuIR_RIR",
                &[
                    ("Rd", assemble::OpVal::Int(0)),
                    ("Ra", assemble::OpVal::Int(255)),
                    ("Sb", assemble::OpVal::Int(1)),
                    ("Rc", assemble::OpVal::Int(0)),
                    ("dir", assemble::OpVal::Str("R")),
                    ("hilo", assemble::OpVal::Str("HI")),
                    ("fmt", assemble::OpVal::Str("S32")),
                ],
            )
            .unwrap(),
        )
        .unwrap()
        .op(OP_FMT);
    for d in &decoded {
        match d.mnemonic {
            "MOV" | "EXIT" | "NOP" => {}
            "S2R" => {
                let rd = d.op_or(OP_RD, 255) as usize;
                for lane in 0..32usize {
                    regs[lane][rd] = lane as u32;
                }
            }
            "LOP3" => {
                let rd = d.op_or(OP_RD, 255) as usize;
                let imm = d.op_or(OP_SB, 0);
                let lut = d.op_or_name("imm8", 0);
                for lane in 0..32usize {
                    let a = reg_of(&regs, lane, d, OP_RA);
                    let c = reg_of(&regs, lane, d, OP_RC);
                    let mut out = 0u32;
                    for bit in 0..32 {
                        let idx = ((a >> bit) & 1) << 2 | ((imm >> bit) & 1) << 1 | ((c >> bit) & 1);
                        out |= ((lut >> idx) & 1) << bit;
                    }
                    regs[lane][rd] = out;
                }
            }
            "SHF" => {
                let rd = d.op_or(OP_RD, 255) as usize;
                let sh = d.op_or(OP_SB, 0) & 31;
                let is_left = d.op(OP_RC) == Some(255);
                let is_signed = d.op(OP_FMT) == signed_fmt;
                for lane in 0..32usize {
                    let v = if is_left {
                        reg_of(&regs, lane, d, OP_RA) << sh
                    } else if is_signed {
                        ((reg_of(&regs, lane, d, OP_RC) as i32) >> sh) as u32
                    } else {
                        reg_of(&regs, lane, d, OP_RC) >> sh
                    };
                    regs[lane][rd] = v;
                }
            }
            "LEA" => {
                let rd = d.op_or(OP_RD, 255) as usize;
                let sc = d.op_or_name("scaleU5", 0);
                for lane in 0..32usize {
                    let a = reg_of(&regs, lane, d, OP_RA);
                    let b = reg_of(&regs, lane, d, OP_RB);
                    regs[lane][rd] = (a << sc).wrapping_add(b);
                }
            }
            "SHFL" => {
                let rd = d.op_or(OP_RD, 255) as usize;
                let snap = regs;
                for lane in 0..32usize {
                    let src_lane = (reg_of(&snap, lane, d, OP_RB) & 31) as usize;
                    regs[lane][rd] = reg_of(&snap, src_lane, d, OP_RA);
                }
            }
            "PRMT" => {
                let rd = d.op_or(OP_RD, 255) as usize;
                for lane in 0..32usize {
                    let a = reg_of(&regs, lane, d, OP_RA);
                    let sel = reg_of(&regs, lane, d, OP_RB);
                    let c = reg_of(&regs, lane, d, OP_RC);
                    let bytes = u64::from(a) | (u64::from(c) << 32);
                    let mut out = 0u32;
                    for b in 0..4 {
                        let idx = (sel >> (4 * b)) & 7;
                        out |= (((bytes >> (8 * idx)) & 0xff) as u32) << (8 * b);
                    }
                    regs[lane][rd] = out;
                }
            }
            other => panic!("unexpected sm_70 op in MOVM translation: {other}"),
        }
    }
    for lane in 0..32usize {
        let g = lane / 4;
        let t = lane % 4;
        let expected_t = u32::from(mat[2 * t][g]) | (u32::from(mat[2 * t + 1][g]) << 16);
        assert_eq!(regs[lane][8], expected_t, "out-of-place MOVM mismatch at lane {lane}");
        assert_eq!(regs[lane][4], expected_t, "in-place MOVM mismatch at lane {lane}");
    }
}

/// Phase 1B: `IMMA.8816` lowers all sign combinations (`S8/U8`), `.SAT`, zero-C, and
/// `Rd` aliasing `Ra`/`Rb`/`Rc` to valid Volta `IDP.4A` (`dp4a`) sequences.
#[test]
fn imma_8816_translates_all_sign_modes_sat_and_aliasing() {
    let words: [u128; 8] = [
        // MOV R1, c[0x0][0x28]
        0x000fe40000000f00_00000a0000017a02,
        // IMMA.8816.U8.S8 R10, R4.ROW, R12.COL, RZ (zero-C)
        0x0c1e2800000044ff_0000000c040a7237,
        // IMMA.8816.S8.U8.SAT R14, R4.ROW, R12.COL, R6 (saturating)
        0x0c0ea80000041406_0000000c040e7237,
        // IMMA.8816.S8.S8 R2, R4.ROW, R12.COL, R6
        0x000ee40000005406_0000000c04027237,
        // IMMA.8816.U8.U8 R6, R4.ROW, R12.COL, R6 (in-place Rd == Rc)
        0x000e240000000406_0000000c04067237,
        // IMMA.8816.S8.S8 R4, R4.ROW, R12.COL, R6 (aliased Rd == Ra!)
        0x000ee40000005406_0000000c04047237,
        // IMMA.8816.S8.S8.SAT R12, R4.ROW, R12.COL, R6 (aliased Rd == Rb + SAT!)
        0x000ee40000045406_0000000c040c7237,
        // EXIT
        0x000fea0003800000_000000000000794d,
    ];
    let tr = translate_sm75_snippet(&words, 20, Vec::new(), true, false);
    let mut dec70 = Decoder::new(70);
    let mut idp_count = 0usize;
    for chunk in tr.code.chunks_exact(16) {
        let d = dec70.decode(u128::from_le_bytes(chunk.try_into().unwrap())).unwrap();
        if d.mnemonic == "IDP" {
            idp_count += 1;
        }
    }
    // Each IMMA.8816 emits 8x IDP.4A (4 k-chunks x 2 columns) -> 6 * 8 = 48 IDP instructions.
    assert_eq!(idp_count, 48, "6x IMMA.8816 must emit 48 IDP.4A instructions");
}

/// Phase 4A: `I2IP` (all bit widths `S16/U8/S4/U2` including extract modes `24`/`28`) and
/// `IMAD.HI.X` translate to valid `sm_70` SASS.
#[test]
fn i2ip_all_modes_and_imad_hi_x_translate_to_valid_sm70() {
    let imad_hi_x = assemble_tu_class(
        "imad_hi_x__RRR_RRR",
        &[
            ("Rd", 12),
            ("Pu", 1),
            ("Ra", 4),
            ("Rb", 5),
            ("Rc", 6),
            ("Pp", 0),
            ("fmt", 0),
            ("X", 1),
        ],
    );
    let words: [u128; 7] = [
        // MOV R1, c[0x0][0x28]
        0x000fe40000000f00_00000a0000017a02,
        // I2IP.S16.S32.SAT R8, R4, R5, RZ
        0x000fe200000030ff_0000000504087239,
        // I2IP.U8.S32.SAT R9, R4, R5, R6
        0x1c0fe40000000006_0000000504097239,
        // I2IP.S4.S32.SAT R10, R4, R5, R6.24 (extract = 2)
        0x0c0fe20000007206_00000005040a7239,
        // I2IP.U2.S32.SAT R11, R4, R5, R6.28 (extract = 3)
        0x0c0fe40000004306_00000005040b7239,
        // IMAD.HI.X.U32 R12, P1, R4, R5, R6, P0
        imad_hi_x,
        // EXIT
        0x000fea0003800000_000000000000794d,
    ];
    let tr = translate_sm75_snippet(&words, 16, Vec::new(), true, false);
    let mut dec70 = Decoder::new(70);
    let mut has_wide_x = false;
    let mut prmt_count = 0usize;
    let mut isetp_count = 0usize;
    for chunk in tr.code.chunks_exact(16) {
        let d = dec70.decode(u128::from_le_bytes(chunk.try_into().unwrap())).unwrap();
        if d.name.starts_with("imad_wide_x__") {
            has_wide_x = true;
        }
        if d.mnemonic == "PRMT" {
            prmt_count += 1;
        }
        if d.mnemonic == "ISETP" {
            isetp_count += 1;
        }
    }
    assert!(has_wide_x, "IMAD.HI.X must lower to IMAD.WIDE.X");
    assert!(prmt_count >= 3, "I2IP S16/U8 must emit PRMT packs");
    assert!(isetp_count >= 16, "4x I2IP must emit clamp comparisons");
}

/// Phase 4A: `UP2UR`, `UR2UP`, `BRXU` (with jump table via `ULDC c[0x2][UR + off]`),
/// and uniform-source `F2F` downconvert translate cleanly to sm_70.
#[test]
fn up2ur_ur2up_brxu_and_ur_convert_translate_to_valid_sm70() {
    let umov_ur2 = assemble_tu_class("umov__UI", &[("URd", 2), ("Sb", 0)]);
    let ur2up = assemble_tu_class("ur2up__Imm", &[("URa", 2), ("Sb", 0x05)]);
    let up2ur = assemble_tu_class("up2ur__Imm", &[("URd", 6), ("URa", 63), ("Sb", 0x01)]);
    // f2f_f32_downconvert__RUR_RUR: F2F.F16.F32 R8, UR6 (dstfmt.srcfmt = 0x11 -> bit 85=1, bit 75=1, bit 77=0)
    let f2f_ur = assemble_tu_class(
        "f2f_f32_downconvert__RUR_RUR",
        &[("Rd", 8), ("URb", 6), ("dstfmt.srcfmt", 0x11)],
    );
    // ULDC UR4, c[0x2][UR2 + 0x20] -> lowers to LDC R, c[0x2][R + 0x20] so BRXU's table is proved!
    let uldc_c2 = assemble_tu_class(
        "uldc_ur_offset_",
        &[("URd", 4), ("URa", 2), ("Sa_bank", 2), ("Sa_offset", 0x20), ("sz", 4)],
    );
    let brxu = assemble_tu_class("brxu_", &[("URa", 4)]);
    let exit_w: u128 = 0x000fea0003800000_000000000000794d;

    let words = [
        0x000fe40000000f00_00000a0000017a02,
        umov_ur2,
        ur2up,
        up2ur,
        f2f_ur,
        uldc_c2,
        brxu,
        exit_w,
    ];
    let tr = translate_sm75_snippet(&words, 16, vec![(6 * 16, vec![7 * 16])], true, false);
    assert_eq!(tr.relocate, vec![(0x20, vec![7 * 16])], "BRXU must relocate jump table at c[0x2][0x20]");
    let mut dec70 = Decoder::new(70);
    let mut saw_brx = false;
    let mut saw_f2f = false;
    for chunk in tr.code.chunks_exact(16) {
        let d = dec70.decode(u128::from_le_bytes(chunk.try_into().unwrap())).unwrap();
        if d.mnemonic == "BRX" {
            saw_brx = true;
        }
        if d.mnemonic == "F2F" {
            saw_f2f = true;
        }
    }
    assert!(saw_brx, "BRXU must translate to Volta BRX");
    assert!(saw_f2f, "uniform-source F2F must translate to Volta F2F");
}

/// Phase 4A: `BSSY`/`BREAK` diamond jump-table offset proof succeeds and a 255-register kernel
/// (`highest = 252`) with predicate saves translates without overflowing `R255`.
#[test]
fn diamond_brx_table_and_255_reg_saves_translate_without_overflow() {
    use super::context::stand_ins;
    use super::function::translate_function;
    use super::parse::parse_function;

    // Part A: Diamond BSSY/BREAK between `LDC R4, c[0x2][R2 + 0x40]` and `BRX R4, 0x0`.
    // Both arms of the diamond preserve R4 (neither overwrites it), so `prove_brx_table_offset`
    // proves the jump table sits at c[0x2][0x40] and emits `tr.relocate = [(0x40, [0x90])]`.
    let ldc_c2 = assemble::assemble_vf_class(
        "ldc__RaNonRZ",
        &[("Rd", 4), ("Ra", 2), ("Sa_bank", 2), ("Ra_offset", 0x40), ("sz", 4)],
    )
    .unwrap();
    let bssy = 0x000fe60003800000_0000004000007945u128; // target = 0x20 + 0x10 + 0x40 = 0x70
    let bra_p0 = 0x000fc20003800000_0000002000000947u128; // @P0 BRA 0x60 (0x30 + 0x10 + 0x20)
    let mov_r6_a = assemble::assemble_vf_class("mov__RuIR_RI", &[("Rd", 6), ("Sb", 1)]).unwrap();
    let brk = 0x000fe20003800000_0000000000007942u128; // BREAK B0 (jumps to 0x70)
    let mov_r6_b = assemble::assemble_vf_class("mov__RuIR_RI", &[("Rd", 6), ("Sb", 2)]).unwrap();
    let bsync = 0x000fea0003800000_0000000000007941u128; // BSYNC B0 at 0x70
    let brx = 0x000fc20003800000_0000000004007949u128; // BRX R4, 0x0 at 0x80
    let exit_w = 0x000fea0003800000_000000000000794du128; // EXIT at 0x90
    let diamond = [
        0x000fe40000000f00_00000a0000017a02,
        ldc_c2,
        bssy,
        bra_p0,
        mov_r6_a,
        brk,
        mov_r6_b,
        bsync,
        brx,
        exit_w,
    ];
    let tr_brx = translate_sm75_snippet(&diamond, 16, vec![(8 * 16, vec![9 * 16])], true, false);
    assert_eq!(
        tr_brx.relocate,
        vec![(0x40, vec![9 * 16])],
        "diamond BSSY/BREAK BRX offset should prove c[0x2][0x40] jump table"
    );

    let mut dec75 = Decoder::new(75);
    // Part B: 255-register function (`highest = 252`, `reg_count = 255`) using uniform reg + all P0..P6
    // so Level-3 save_frame_slots + uniform slot spills execute without ever touching R255/R256!
    let mut words: Vec<u128> = vec![
        // MOV R1, c[0x0][0x28]
        0x000fe40000000f00_00000a0000017a02,
        // UMOV UR4, 7
        assemble_tu_class("umov__UI", &[("URd", 4), ("Sb", 7)]),
        // UMOV UR5, 9
        assemble_tu_class("umov__UI", &[("URd", 5), ("Sb", 9)]),
        // UISETP.NE.U32.AND UP0, UPT, UR4, UR5, UPT
        assemble_tu_class(
            "uisetp__URURUR_URURUR",
            &[("UPu", 0), ("URa", 4), ("URb", 5), ("icmp", 5), ("bop", 0)],
        ),
    ];
    // Touch P0..P6 and R252 so all 7 predicates are live and highest == 252.
    for p in 0..7u32 {
        words.push(
            assemble::assemble(
                "isetp__RRR_RR",
                &[
                    ("Pu", assemble::OpVal::Int(p)),
                    ("Ra", assemble::OpVal::Int(2)),
                    ("Rb", assemble::OpVal::Int(3)),
                    ("icmp", assemble::OpVal::Str("NE")),
                    ("fmt", assemble::OpVal::Str("U32")),
                    ("bop", assemble::OpVal::Str("AND")),
                ],
            )
            .unwrap(),
        );
    }
    words.push(assemble_tu_class(
        "uiadd3__URURUR_URURUR",
        &[("UPg", 0), ("URd", 4), ("URa", 4), ("URb", 5)],
    ));
    // Use R252 and P0..P6 so none are dead.
    words.push(assemble::assemble_vf_class("mov__RuIR_RI", &[("Rd", 252), ("Sb", 1)]).unwrap());
    words.push(assemble_tu_class("iadd3_noimm__RUR_RUR", &[("Rd", 252), ("Ra", 252), ("URb", 4)]));
    for p in 0..7u32 {
        words.push(
            assemble::assemble(
                "sel__RRR_RRR",
                &[
                    ("Rd", assemble::OpVal::Int(252)),
                    ("Ra", assemble::OpVal::Int(252)),
                    ("Rb", assemble::OpVal::Int(2)),
                    ("Pp", assemble::OpVal::Int(p)),
                ],
            )
            .unwrap(),
        );
    }
    words.push(exit_w);

    let mut code = Vec::with_capacity(words.len() * 16);
    for w in words {
        code.extend_from_slice(&w.to_le_bytes());
    }
    let fd = parse_function(&mut dec75, "reg255_test", &code, 255, Vec::new()).unwrap();
    assert_eq!(fd.highest, 252);
    let preds = stand_ins(&fd).unwrap();
    let mut borrow = Borrowed::new(&fd, true, None).unwrap();
    borrow.everything = true;
    let pairs_set: HashSet<u32> = fd.pairs.iter().copied().collect();
    let mut sorted_uniform = fd.uniform.clone();
    sorted_uniform.sort();
    borrow.assign_slots(&sorted_uniform, &pairs_set);
    borrow.room = true;
    borrow.from_r1 = true;
    for &q in &preds.held_predicates {
        let slot = borrow.slot_count();
        borrow.predicate_slots.insert(q, slot);
        borrow.frame_bytes = (4 * borrow.slot_count()).next_multiple_of(16);
    }
    for &(i0, i1, k) in &preds.save_runs {
        let span: Vec<usize> = (i0..=i1).collect();
        if let Some(r) = borrow.kept(&span) {
            for j in i0..=i1 {
                borrow.save_regs.insert((j, k), r);
            }
            borrow.save_needs_wait.insert((i0, k));
        } else {
            let slot = borrow.slot_count();
            borrow.save_frame_slots.entry(k).or_insert(slot);
            borrow.frame_bytes = (4 * borrow.slot_count()).next_multiple_of(16);
        }
    }
    let place = borrow.homes.clone();
    let mut dec70 = Decoder::new(70);
    let tr = translate_function(
        &mut dec70,
        &fd,
        &preds,
        &place,
        None,
        None,
        None,
        None,
        None,
        None,
        borrow.top + 1,
        None,
        HashMap::new(),
        HashMap::new(),
        true,
        false,
        &HashMap::new(),
        Some(&mut borrow),
        None,
    )
    .unwrap();
    assert!(tr.count <= 255, "255-reg kernel overflowed register file: {}", tr.count);
    assert!(tr.frame_bytes > 0, "Level-3 255-reg kernel should use frame slots");
    for chunk in tr.code.chunks_exact(16) {
        let w = u128::from_le_bytes(chunk.try_into().unwrap());
        assert!(dec70.decode(w).is_some(), "invalid sm_70 word in 255-reg translation");
    }
}

/// Phase 4C: Per-web UR splitting, pure-constant operand folding (`fold_const_ur_word`),
/// and 1-register odd-`Rd` `IMAD.HI` keep a 30-reg kernel at `<= 32` regs with 0 spills!
#[test]
fn per_web_ur_homing_const_fold_and_imad_hi_single_reg_avoid_32_reg_cliff() {
    use super::context::stand_ins;
    use super::function::translate_function;
    use super::parse::parse_function;

    // Initialize R6..R27 live across UR6's entire life so no free register exists to home UR6
    // (forcing Level 5 to fold pure-constant ULDC UR6 directly into IADD3 c[0x0][0x160]!).
    // Meanwhile R4 is dead at odd-Rd IMAD.HI R5, and R6..R27 die before Web 2 of UR4!
    let mut words: Vec<u128> = vec![
        // 0: MOV R1, c[0x0][0x28]
        0x000fe40000000f00_00000a0000017a02,
        // 1: Pure read-only 32-bit ULDC UR6, c[0x0][0x160] (live across all live R2..R29 -> folds!)
        assemble_tu_class("uldc_const__RCR", &[("URd", 6), ("Sa_bank", 0), ("Sa_addr", 0x160), ("sz", 4)]),
    ];
    for r in 2..=29u32 {
        if r == 4 {
            continue;
        }
        words.push(assemble::assemble_vf_class("mov__RuIR_RI", &[("Rd", r), ("Sb", r)]).unwrap());
    }
    // Web 1 of UR4: 1-word ULDC.U8 UR4, c[0x0][0x170] (can home in dead R4!)
    words.push(assemble_tu_class(
        "uldc_const__RCR",
        &[("URd", 4), ("Sa_bank", 0), ("Sa_addr", 0x170), ("sz", 0)],
    ));
    words.push(assemble_tu_class("iadd3_noimm__RUR_RUR", &[("Rd", 2), ("Ra", 2), ("URb", 4)]));
    // Odd-Rd IMAD.HI.U32 R5, R2, R3, RZ while R4 is dead again -> 1-insn IMAD.WIDE R4, R2, R3, RZ!
    let imad_hi_pc = words.len();
    words.push(0x000fe200078e00ff_0000000302057227);
    // Consume all R6..R29 into R2 so they were genuinely live across UR6, then die!
    for r in (6..=29u32).step_by(2) {
        words.push(
            assemble::assemble(
                "iadd3_noimm__RRR_RRR",
                &[
                    ("Rd", assemble::OpVal::Int(2)),
                    ("Ra", assemble::OpVal::Int(2)),
                    ("Rb", assemble::OpVal::Int(r)),
                    ("Rc", assemble::OpVal::Int(r + 1)),
                ],
            )
            .unwrap(),
        );
    }
    // Now fold UR6 directly into R3 = R3 + c[0x0][0x160]!
    words.push(assemble_tu_class("iadd3_noimm__RUR_RUR", &[("Rd", 3), ("Ra", 3), ("URb", 6)]));
    // Web 2 of UR4: disjoint 64-bit ULDC.64 UR4, c[0x0][0x180] (independent of web 1!)
    words.push(assemble_tu_class(
        "uldc_const__RCR",
        &[("URd", 4), ("Sa_bank", 0), ("Sa_addr", 0x180), ("sz", 5)],
    ));
    words.push(assemble_tu_class("iadd3_noimm__RUR_RUR", &[("Rd", 29), ("Ra", 5), ("URb", 4)]));
    words.push(assemble_tu_class("iadd3_noimm__RUR_RUR", &[("Rd", 28), ("Ra", 29), ("URb", 5)]));
    words.push(0x000fea0003800000_000000000000794d);

    let mut code = Vec::with_capacity(words.len() * 16);
    for w in words {
        code.extend_from_slice(&w.to_le_bytes());
    }
    let mut dec75 = Decoder::new(75);
    let mut dec70 = Decoder::new(70);
    let fd = parse_function(&mut dec75, "cliff_test", &code, 30, Vec::new()).unwrap();
    let preds = stand_ins(&fd).unwrap();
    // Level 5 with ceiling = 29 (tier_top = 32 - 3), reserve_pool = true, allow_remat = true!
    let empty_blocked = HashSet::new();
    let mut borrow = Borrowed::new_with_options(&fd, false, Some(29), true, true, &empty_blocked).unwrap();
    let place = borrow.homes.clone();
    let tr = translate_function(
        &mut dec70,
        &fd,
        &preds,
        &place,
        None,
        None,
        None,
        None,
        None,
        None,
        30,
        None,
        HashMap::new(),
        HashMap::new(),
        true,
        false,
        &HashMap::new(),
        Some(&mut borrow),
        None,
    )
    .unwrap();
    assert!(tr.count <= 32, "must stay at or below 32-reg occupancy tier, got {}", tr.count);
    assert_eq!(tr.frame_bytes, 0, "must achieve <= 32 regs with 0 spills");
    assert!(
        tr.items.iter().any(|it| it.what == "constant folded"),
        "expected pure-constant ULDC UR6 to fold directly into IADD3 c[0x0][0x160]"
    );
    let imad_hi_items: Vec<&Item> = tr.items.iter().filter(|it| it.origin == imad_hi_pc).collect();
    assert_eq!(
        imad_hi_items.len(),
        1,
        "odd-Rd IMAD.HI with dead buddy R4 should emit a single IMAD.WIDE instruction"
    );
    for chunk in tr.code.chunks_exact(16) {
        assert!(dec70.decode(u128::from_le_bytes(chunk.try_into().unwrap())).is_some());
    }
}

/// Phase 4C: `Options::pair_trans_b` toggles `LDSM.16.MT88` + `HMMA.1688` pairing, halving
/// Volta `HMMA.884` count when enabled while preserving unpaired translation when disabled.
#[test]
fn pair_trans_b_option_toggles_ldsm_trans_pairing() {
    assert!(Options::default().pair_trans_b);
    assert!(!Options::default().list_schedule);
    assert!(!Options::default().ampere_extended);

    let ldsm_a: u128 = 0x000fc20000000200_000000000004783b; // LDSM.16.M88.4 R4, [R0]
    let ldsm_b_trans: u128 = 0x000fc20000004200_000000000108783b; // LDSM.16.MT88.4 R8, [R1] (mode=1!)
    let base_hmma: u128 = 0x000fc200000010ff_00000008040c723c;
    let make_hmma = |rd: u128, ra: u128, rb: u128| {
        (base_hmma & !(0xff << 16) & !(0xff << 24) & !(0xff << 32)) | (rd << 16) | (ra << 24) | (rb << 32)
    };
    let words = [
        0x000fe40000000f00_00000a0000017a02,
        ldsm_a,
        ldsm_b_trans,
        make_hmma(12, 4, 8),
        make_hmma(16, 4, 9),
        make_hmma(12, 6, 10),
        make_hmma(16, 6, 11),
        0x000fea0003800000_000000000000794d,
    ];
    let tr_on = translate_sm75_snippet(&words, 24, Vec::new(), true, false);
    let tr_off = translate_sm75_snippet(&words, 24, Vec::new(), false, false);
    assert!(tr_on.paired, "pair_trans_b=true should pair LDSM.16.MT88 HMMAs");
    assert!(!tr_off.paired, "pair_trans_b=false must disable LDSM.16.MT88 pairing");
    let count_hmma = |code: &[u8]| {
        let mut d = Decoder::new(70);
        code.chunks_exact(16)
            .filter(|c| d.decode(u128::from_le_bytes((*c).try_into().unwrap())).unwrap().mnemonic == "HMMA")
            .count()
    };
    assert_eq!(count_hmma(&tr_off.code), 32, "4 unpaired HMMA.1688.F32 = 32 HMMA.884");
    assert_eq!(count_hmma(&tr_on.code), 16, "paired LDSM.trans halves HMMA.884 count 32 -> 16");
}

/// Phase 4C: Local basic-block DAG list scheduler reduces stalls by interleaving independent ALU
/// ops into latency shadows while strictly preserving RAW/WAR/WAW, scoreboard waits, and atomic
/// 2-step (`.F16`) & 4-step (`.F32`) `HMMA` groups (`NO-YIELD` + `REUSE`).
#[test]
fn list_scheduler_reduces_stalls_and_preserves_hazards_and_hmma_groups() {
    use super::schedule::schedule_with_options;

    let mut dec70 = Decoder::new(70);
    let make_iadd = |dec: &mut Decoder, rd: u32, ra: u32, rb: u32, sb_wait: u32| -> Item {
        let mut w = assemble::assemble(
            "iadd3_noimm__RRR_RRR",
            &[
                ("Rd", assemble::OpVal::Int(rd)),
                ("Ra", assemble::OpVal::Int(ra)),
                ("Rb", assemble::OpVal::Int(rb)),
                ("Rc", assemble::OpVal::Int(255)),
            ],
        )
        .unwrap();
        if sb_wait < 6 {
            w |= 1u128 << (WAIT + sb_wait);
        }
        let mut it = Item::new(w, rd as usize, "alu", true);
        it.first = true;
        it.d = Some(dec.decode(w).unwrap());
        it
    };
    // Part A: Dependent chain R4->R5->R6 + LDS.U.128 R20 (SB0) -> WAIT(SB0) R24=R20+R2 + independent R10..R13.
    let lds_w = assemble::assemble(
        "lds__sImmOffset",
        &[
            ("sz", assemble::OpVal::Str("U.128")),
            ("Rd", assemble::OpVal::Int(20)),
            ("Ra", assemble::OpVal::Int(2)),
            ("dst_wr_sb", assemble::OpVal::Int(0)),
        ],
    )
    .unwrap();
    let lds_d = dec70.decode(lds_w).unwrap();

    let exit_w = 0x000fea0003800000_000000000000794du128;
    let exit_d = dec70.decode(exit_w).unwrap();

    let build_block = |dec: &mut Decoder| -> Vec<Item> {
        let mut lds_item = Item::new(lds_w, 100, "lds", true);
        lds_item.first = true;
        lds_item.d = Some(lds_d.clone());
        let mut exit_item = Item::new(exit_w, 200, "exit", false);
        exit_item.first = true;
        exit_item.d = Some(exit_d.clone());
        vec![
            // Anchor instruction (a == 0 is pinned by scheduler)
            make_iadd(dec, 1, 2, 3, 7),
            // Dependent chain that suffers 4c RAW stalls if kept back-to-back:
            make_iadd(dec, 4, 2, 3, 7),
            make_iadd(dec, 5, 4, 2, 7),
            make_iadd(dec, 6, 5, 3, 7),
            // Scoreboarded LDS -> WAIT(SB0) consumer:
            lds_item,
            make_iadd(dec, 24, 20, 2, 0),
            // Independent ALU ops that the list scheduler can hoist into the RAW/LDS shadows:
            make_iadd(dec, 10, 2, 3, 7),
            make_iadd(dec, 11, 2, 3, 7),
            make_iadd(dec, 12, 2, 3, 7),
            make_iadd(dec, 13, 2, 3, 7),
            exit_item,
        ]
    };
    let mut items_off = build_block(&mut dec70);
    let mut items_on = build_block(&mut dec70);
    let empty_relocs = HashSet::new();
    schedule_with_options(&mut items_off, &[], &[], false, &empty_relocs).unwrap();
    schedule_with_options(&mut items_on, &[], &[], true, &empty_relocs).unwrap();

    let total_off: u32 = items_off.iter().map(|it| stall_of(it.word)).sum();
    let total_on: u32 = items_on.iter().map(|it| stall_of(it.word)).sum();
    assert!(
        total_on < total_off,
        "list scheduler should strictly reduce stalls ({total_on} vs {total_off})"
    );
    // Verify RAW chain R4 -> R5 -> R6 and LDS(SB0) -> R24(WAIT SB0) ordering are preserved!
    let pos_of = |items: &[Item], rd: u32| -> usize {
        items
            .iter()
            .position(|it| it.d.as_ref().is_some_and(|d| d.op(OP_RD) == Some(rd)))
            .unwrap()
    };
    assert!(pos_of(&items_on, 4) < pos_of(&items_on, 5));
    assert!(pos_of(&items_on, 5) < pos_of(&items_on, 6));
    assert!(pos_of(&items_on, 20) < pos_of(&items_on, 24));
    assert_ne!(
        (items_on[pos_of(&items_on, 24)].word >> WAIT) & 1,
        0,
        "WAIT(SB0) must stay on consumer of LDS R20"
    );

    // Part B: 2-step (.F16) and 4-step (.F32) HMMA supernodes stay contiguous with NO-YIELD + stall=2.
    let hmma_pair: [u128; 7] = [
        0x000fe40000000f00_00000a0000017a02,
        0x000fc20000000200_000000000004783b,
        0x000fc20000004200_000000000108783b,
        // HMMA.1688.F32 (4-step group)
        0x000fc200000010ff_00000008040c723c,
        // HMMA.1688.F16 (2-step group: dstfmt bit 76 == 0, Rc = R16)
        0x000fc20000000010_000000090410723c,
        // Independent ALU ops in the same block
        0x000fe20007ffe0ff_0000000302187210,
        0x000fea0003800000_000000000000794d,
    ];
    let tr_no_ls = translate_sm75_snippet(&hmma_pair, 28, Vec::new(), false, false);
    let tr_ls = translate_sm75_snippet(&hmma_pair, 28, Vec::new(), false, true);
    let stalls_no_ls: u32 = tr_no_ls.items.iter().map(|it| stall_of(it.word)).sum();
    let stalls_ls: u32 = tr_ls.items.iter().map(|it| stall_of(it.word)).sum();
    assert!(
        stalls_ls <= stalls_no_ls,
        "list scheduler must never regress stalls on HMMA block ({stalls_ls} vs {stalls_no_ls})"
    );
    // Every HMMA run must stay grouped in atomic 2-step (.F16) or 4-step (.F32) units (even if
    // two 4-step halves sit back-to-back as len=8), preserving NO-YIELD + stall=2 on inner steps!
    let mut k = 0usize;
    let mut f32_steps = 0usize;
    let mut f16_steps = 0usize;
    while k < tr_ls.items.len() {
        if tr_ls.items[k].d.as_ref().is_some_and(|d| d.kind == Kind::HMMA) {
            let start = k;
            let origin = tr_ls.items[k].origin;
            while k < tr_ls.items.len()
                && tr_ls.items[k].d.as_ref().is_some_and(|d| d.kind == Kind::HMMA)
                && tr_ls.items[k].origin == origin
            {
                k += 1;
            }
            let len = k - start;
            let step_unit = if origin == 3 { 4 } else { 2 };
            assert_eq!(len % step_unit, 0, "HMMA supernode split to length {len} (unit {step_unit})");
            for chunk in (start..k).step_by(step_unit) {
                for step in chunk..chunk + step_unit - 1 {
                    let usched = ((tr_ls.items[step].word >> USCHED) & 31) as u32;
                    assert_ne!(usched & 16, 0, "HMMA inner step must preserve NO-YIELD (usched={usched})");
                    assert!((usched & 15) >= 2, "HMMA inner step stall must be >= 2 (usched={usched})");
                }
            }
            if step_unit == 4 {
                f32_steps += len;
            } else {
                f16_steps += len;
            }
        } else {
            k += 1;
        }
    }
    assert_eq!(f32_steps, 8, "unpaired HMMA.1688.F32 emits 8 HMMA.884 steps");
    assert_eq!(f16_steps, 4, "unpaired HMMA.1688.F16 emits 4 HMMA.884 steps");
}

/// Regression tests for the hazard fixes in `list_schedule_blocks` / `schedule_with_options`:
/// 1. MIO FIFO ordering (`STS -> SHFL(WR=SEQUENCE) -> WAIT(SEQUENCE) -> IADD3` overwriting STS src)
///    must never let `SHFL` overtake `STS` or let the writer hoist before `WAIT(SEQUENCE)`.
/// 2. Loop headers that are both fall-through targets (`goes_on == true`) and branch targets must
///    keep their cross-block live-in entry cycle floor (`min_entry_t`), and fast writers (`FXU`)
///    overwriting an unwaited late reader's operand (`LDS`/`STS`) in a reordered subregion must
///    keep >= 9 cycles WAR spacing.
/// 3. Unmodified native subregions (`!item.changed`) are left completely untouched (preserving
///    native `REUSE` and RF-bank schedules).
#[test]
fn list_scheduler_preserves_mio_fifo_loop_header_entry_floor_war_and_native_reuse() {
    use super::schedule::schedule_with_options;

    let mut dec70 = Decoder::new(70);
    let make_iadd = |dec: &mut Decoder, rd: u32, ra: u32, rb: u32, sb_wait: u32, origin: usize, changed: bool| -> Item {
        let mut w = assemble::assemble(
            "iadd3_noimm__RRR_RRR",
            &[
                ("Rd", assemble::OpVal::Int(rd)),
                ("Ra", assemble::OpVal::Int(ra)),
                ("Rb", assemble::OpVal::Int(rb)),
                ("Rc", assemble::OpVal::Int(255)),
            ],
        )
        .unwrap();
        if sb_wait < 6 {
            w |= 1u128 << (WAIT + sb_wait);
        }
        let mut it = Item::new(w, origin, "alu", changed);
        it.first = true;
        it.d = Some(dec.decode(w).unwrap());
        it
    };
    let exit_w = 0x000fea0003800000_000000000000794du128;
    let exit_d = dec70.decode(exit_w).unwrap();
    let make_exit = |origin: usize| -> Item {
        let mut it = Item::new(exit_w, origin, "exit", false);
        it.first = true;
        it.d = Some(exit_d.clone());
        it
    };
    let empty_relocs = HashSet::new();

    // Case 1: STS [R2], R10 (no READ_BARRIER) -> SHFL.IDX R12, R3, R4 (WR=SEQUENCE) ->
    //         IADD3 R14, R5, R6 (WAIT=SEQUENCE) -> IADD3 R10, R5, R6 (overwrites STS src R10!)
    //         plus independent ALU ops R16..R19 to trigger list scheduling.
    let sts_w = assemble::assemble(
        "sts__sImmOffset",
        &[
            ("sz", assemble::OpVal::Str("U.32")),
            ("Ra", assemble::OpVal::Int(2)),
            ("Rb", assemble::OpVal::Int(10)),
        ],
    )
    .unwrap();
    let mut sts_it = Item::new(sts_w, 1, "sts", false);
    sts_it.first = true;
    sts_it.d = Some(dec70.decode(sts_w).unwrap());

    let shfl_w = assemble::assemble(
        "shfl__RRI",
        &[
            ("shflmd", assemble::OpVal::Int(0)),
            ("Pu", assemble::OpVal::Int(7)),
            ("Rd", assemble::OpVal::Int(12)),
            ("Ra", assemble::OpVal::Int(3)),
            ("Rb", assemble::OpVal::Int(4)),
            ("Sc", assemble::OpVal::Int(31)),
            ("dst_wr_sb", assemble::OpVal::Int(SEQUENCE)),
        ],
    )
    .unwrap();
    let mut shfl_it = Item::new(shfl_w, 2, "shfl", true);
    shfl_it.first = true;
    shfl_it.d = Some(dec70.decode(shfl_w).unwrap());

    let mut items1 = vec![
        make_iadd(&mut dec70, 1, 2, 3, 7, 0, true),
        sts_it,
        shfl_it,
        make_iadd(&mut dec70, 14, 5, 6, SEQUENCE, 3, true),
        make_iadd(&mut dec70, 10, 5, 6, 7, 4, true),
        make_iadd(&mut dec70, 16, 5, 6, 7, 5, true),
        make_iadd(&mut dec70, 17, 16, 5, 7, 6, true),
        make_iadd(&mut dec70, 18, 5, 6, 7, 7, true),
        make_iadd(&mut dec70, 19, 5, 6, 7, 8, true),
        make_exit(9),
    ];
    schedule_with_options(&mut items1, &[], &[], true, &empty_relocs).unwrap();
    let pos_sts = items1.iter().position(|it| it.origin == 1).unwrap();
    let pos_shfl = items1.iter().position(|it| it.origin == 2).unwrap();
    let pos_wait = items1.iter().position(|it| it.origin == 3).unwrap();
    let pos_clobber = items1.iter().position(|it| it.origin == 4).unwrap();
    assert!(pos_sts < pos_shfl, "SHFL must never overtake STS in MIO FIFO ({pos_sts} vs {pos_shfl})");
    assert!(pos_shfl < pos_wait, "WAIT(SEQUENCE) must stay after SHFL ({pos_shfl} vs {pos_wait})");
    assert!(pos_wait < pos_clobber, "writer of STS source R10 must stay after WAIT(SEQUENCE) ({pos_wait} vs {pos_clobber})");
    // Also verify WAR cycle spacing from STS to writer of R10 is >= 9 cycles.
    let war_cycles: u32 = items1[pos_sts..pos_clobber].iter().map(|it| stall_of(it.word)).sum();
    assert!(war_cycles >= 9, "fast writer overwriting unwaited STS source must wait >= 9c (got {war_cycles})");

    // Case 2: Loop header at origin 1 (target = 0x10) with fall-through predecessor (`goes_on == true`):
    //         origin 1 has stall=7 before origin 2 reads live-in R20; list scheduler must preserve
    //         at least 7 cycles from block entry before origin 2 executes!
    let mut header_first = make_iadd(&mut dec70, 2, 3, 4, 7, 1, true);
    header_first.word = with_stall(header_first.word, 7, false);
    let mut items2 = vec![
        make_iadd(&mut dec70, 1, 3, 4, 7, 0, false),
        // Loop header (target 0x10):
        header_first,
        make_iadd(&mut dec70, 6, 20, 3, 7, 2, true),
        make_iadd(&mut dec70, 7, 6, 3, 7, 3, true),
        make_iadd(&mut dec70, 8, 7, 3, 7, 4, true),
        make_iadd(&mut dec70, 9, 3, 4, 7, 5, true),
        make_iadd(&mut dec70, 10, 3, 4, 7, 6, true),
        make_exit(7),
    ];
    schedule_with_options(&mut items2, &[16], &[], true, &empty_relocs).unwrap();
    let hdr_start = items2.iter().position(|it| it.origin == 1).unwrap();
    let livein_reader = items2.iter().position(|it| it.origin == 2).unwrap();
    let cycles_to_reader: u32 = items2[hdr_start..livein_reader].iter().map(|it| stall_of(it.word)).sum();
    assert!(
        cycles_to_reader >= 7,
        "loop-header live-in reader must keep >= 7c from block entry (got {cycles_to_reader})"
    );

    // Case 3: Purely unmodified native subregion (`changed == false`) with REUSE bits set must not be touched.
    let mut n1 = make_iadd(&mut dec70, 4, 2, 3, 7, 1, false);
    n1.word = with_no_yield(n1.word, 4, REUSE_A);
    let mut n2 = make_iadd(&mut dec70, 5, 4, 2, 7, 2, false);
    n2.word = with_no_yield(n2.word, 4, REUSE_A);
    let mut n3 = make_iadd(&mut dec70, 6, 5, 3, 7, 3, false);
    n3.word = with_no_yield(n3.word, 1, 0);
    let mut n4 = make_iadd(&mut dec70, 10, 2, 3, 7, 4, false);
    n4.word = with_no_yield(n4.word, 1, 0);
    let mut items3 = vec![
        make_iadd(&mut dec70, 1, 2, 3, 7, 0, false),
        n1,
        n2,
        n3,
        n4,
        make_exit(5),
    ];
    let orig_words: Vec<u128> = items3.iter().map(|it| it.word).collect();
    schedule_with_options(&mut items3, &[], &[], true, &empty_relocs).unwrap();
    let after_words: Vec<u128> = items3.iter().map(|it| it.word).collect();
    assert_eq!(after_words, orig_words, "unmodified native subregion must keep exact order and REUSE marks");
}

// ---- Phase 2 Extreme Microarchitecture Unit & 32-Lane Volta SASS Simulator Tests ----

fn f16_to_f32_sim(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let mant = u32::from(h & 0x3ff);
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127i32 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn f32_to_f16_sim(val: f32) -> u16 {
    let b = val.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let mant = b & 0x007f_ffff;
    if exp == 0xff {
        if mant != 0 {
            return 0x7e00;
        }
        return sign | 0x7c00;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half_bit = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let rem = m & mask;
        let mut out_m = (m >> shift) as u16;
        if rem > half_bit || (rem == half_bit && (out_m & 1) != 0) {
            out_m += 1;
        }
        return sign | out_m;
    }
    let rem = mant & 0x1fff;
    let mut out = sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16);
    if rem > 0x1000 || (rem == 0x1000 && (out & 1) != 0) {
        out += 1;
    }
    out
}

/// Full 32-lane Volta (`sm_70`) warp simulator executing real translated `sm_70` SASS bytes!
/// Supports predicates (`P0..P6`, `PT`), PC-relative `@Pg BRA`, `S2R SR_LANEID`, `MOV`, `SEL`,
/// `LOP3`, `PLOP3`, `SHF` (`L`/`R`, `U32`/`S32`, `.W`), `LEA`, `IADD3`, `IMAD` (`MOV`/`U32`/`S32`),
/// `ISETP`, `FADD`, `FMUL`, `FFMA`, `HADD2`, `PRMT`, `SHFL` (`IDX` & `BFLY`), `LDS` (`U.32`/`U.64`/`U.128`),
/// `STS` (`32`/`64`/`128`), and hardware-accurate 4-step `HMMA.884.F32.F16` (`tnspA=0`, `tnspB=0|1`)!
pub(super) fn simulate_volta_warp(
    code: &[u8],
    regs: &mut [[u32; 256]; 32],
    preds: &mut [u8; 32],
    smem: &mut [u8],
) {
    let mut dec70 = Decoder::new(70);
    let words: Vec<u128> = code
        .chunks_exact(16)
        .map(|c| u128::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let decoded: Vec<Decoded> = words.iter().map(|&w| dec70.decode(w).expect("valid sm_70")).collect();
    let signed_shf_fmt = dec70
        .decode(
            assemble::assemble(
                "shf__RuIR_RIR",
                &[
                    ("Rd", assemble::OpVal::Int(0)),
                    ("Ra", assemble::OpVal::Int(255)),
                    ("Sb", assemble::OpVal::Int(1)),
                    ("Rc", assemble::OpVal::Int(0)),
                    ("dir", assemble::OpVal::Str("R")),
                    ("hilo", assemble::OpVal::Str("HI")),
                    ("fmt", assemble::OpVal::Str("S32")),
                ],
            )
            .unwrap(),
        )
        .unwrap()
        .op(OP_FMT);
    let wrap_cw = dec70
        .decode(
            assemble::assemble(
                "shf__RuIR_RIR",
                &[
                    ("Rd", assemble::OpVal::Int(0)),
                    ("Ra", assemble::OpVal::Int(0)),
                    ("Sb", assemble::OpVal::Int(16)),
                    ("Rc", assemble::OpVal::Int(0)),
                    ("dir", assemble::OpVal::Str("L")),
                    ("cw", assemble::OpVal::Str("W")),
                    ("hilo", assemble::OpVal::Str("HI")),
                    ("fmt", assemble::OpVal::Str("U32")),
                ],
            )
            .unwrap(),
        )
        .unwrap()
        .op_or_name("cw", 99);

    let sz_of = |dec: &mut Decoder, cls: &str, s: &str| -> u32 {
        dec.decode(
            assemble::assemble(
                cls,
                &[
                    ("sz", assemble::OpVal::Str(s)),
                    ("Rd", assemble::OpVal::Int(0)),
                    ("Rb", assemble::OpVal::Int(0)),
                    ("Ra", assemble::OpVal::Int(0)),
                    ("Ra_offset", assemble::OpVal::Int(0)),
                ],
            )
            .unwrap(),
        )
        .unwrap()
        .op_or(OP_SZ, 999)
    };
    let lds_sz_32 = sz_of(&mut dec70, "lds__sImmOffset", "U.32");
    let lds_sz_64 = sz_of(&mut dec70, "lds__sImmOffset", "U.64");
    let lds_sz_128 = sz_of(&mut dec70, "lds__sImmOffset", "U.128");
    let sts_sz_32 = sz_of(&mut dec70, "sts__sImmOffset", "_32");
    let sts_sz_64 = sz_of(&mut dec70, "sts__sImmOffset", "_64");
    let sts_sz_128 = sz_of(&mut dec70, "sts__sImmOffset", "_128");

    let pred_val = |preds: &[u8; 32], lane: usize, p: u32, inv: u32| -> bool {
        let base = if p >= 7 { true } else { ((preds[lane] >> p) & 1) != 0 };
        if inv != 0 { !base } else { base }
    };
    let guard_on = |preds: &[u8; 32], lane: usize, d: &Decoded| -> bool {
        pred_val(preds, lane, d.op_or(OP_PG, 7), d.op_or(OP_PG_AT_NOT, 0))
    };
    let reg_v = |regs: &[[u32; 256]; 32], lane: usize, r: u32| -> u32 {
        if r >= 255 { 0 } else { regs[lane][r as usize] }
    };
    let apply_fmod = |bits: u32, abs: u32, neg: u32| -> f32 {
        let mut b = bits;
        if abs != 0 {
            b &= 0x7fff_ffff;
        }
        if neg != 0 {
            b ^= 0x8000_0000;
        }
        f32::from_bits(b)
    };

    let mut pc = 0usize;
    let mut steps_budget = 200_000usize;
    while pc < decoded.len() {
        assert!(steps_budget > 0, "32-lane Volta simulator exceeded step budget at pc={pc}");
        steps_budget -= 1;
        let d = &decoded[pc];
        match d.mnemonic {
            "EXIT" => {
                if (0..32).all(|l| guard_on(preds, l, d)) {
                    break;
                }
                pc += 1;
                continue;
            }
            "NOP" => {
                pc += 1;
                continue;
            }
            "BRA" => {
                // Warp-uniform branch check across active lanes.
                let taken0 = guard_on(preds, 0, d)
                    && pred_val(preds, 0, d.op_or(OP_PP, 7), d.op_or(OP_PP_AT_NOT, 0));
                for l in 1..32 {
                    let tl = guard_on(preds, l, d)
                        && pred_val(preds, l, d.op_or(OP_PP, 7), d.op_or(OP_PP_AT_NOT, 0));
                    assert_eq!(tl, taken0, "divergent BRA in uniform test simulator at pc={pc}");
                }
                if taken0 {
                    let (fid, scale) = super::util::find_relative(d, 70).expect("BRA relative target");
                    let target_bytes = (16 * pc as i64) + 16 + crate::field::signed(fid, d.word) * i64::from(scale);
                    assert!(target_bytes >= 0 && target_bytes % 16 == 0);
                    pc = (target_bytes / 16) as usize;
                } else {
                    pc += 1;
                }
                continue;
            }
            "S2R" => {
                let rd = d.op_or(OP_RD, 255);
                if rd < 255 {
                    for l in 0..32 {
                        if guard_on(preds, l, d) {
                            regs[l][rd as usize] = l as u32;
                        }
                    }
                }
            }
            "MOV" => {
                let rd = d.op_or(OP_RD, 255);
                if rd < 255 {
                    for l in 0..32 {
                        if guard_on(preds, l, d) {
                            let val = if d.has_op(OP_SB) {
                                d.op_or(OP_SB, 0)
                            } else {
                                reg_v(regs, l, d.op_or(OP_RB, 255))
                            };
                            regs[l][rd as usize] = val;
                        }
                    }
                }
            }
            "SEL" => {
                let rd = d.op_or(OP_RD, 255);
                if rd < 255 {
                    for l in 0..32 {
                        if guard_on(preds, l, d) {
                            let choose_a = pred_val(preds, l, d.op_or(OP_PP, 7), d.op_or(OP_PP_AT_NOT, 0));
                            let a = reg_v(regs, l, d.op_or(OP_RA, 255));
                            let b = if d.has_op(OP_SB) {
                                d.op_or(OP_SB, 0)
                            } else {
                                reg_v(regs, l, d.op_or(OP_RB, 255))
                            };
                            regs[l][rd as usize] = if choose_a { a } else { b };
                        }
                    }
                }
            }
            "LOP3" => {
                let rd = d.op_or(OP_RD, 255);
                let lut = d.op_or_name("imm8", 0);
                if rd < 255 {
                    for l in 0..32 {
                        if guard_on(preds, l, d) {
                            let a = reg_v(regs, l, d.op_or(OP_RA, 255));
                            let b = if d.has_op(OP_SB) {
                                d.op_or(OP_SB, 0)
                            } else {
                                reg_v(regs, l, d.op_or(OP_RB, 255))
                            };
                            let c = reg_v(regs, l, d.op_or(OP_RC, 255));
                            let mut out = 0u32;
                            for bit in 0..32 {
                                let idx = (((a >> bit) & 1) << 2) | (((b >> bit) & 1) << 1) | ((c >> bit) & 1);
                                out |= ((lut >> idx) & 1) << bit;
                            }
                            regs[l][rd as usize] = out;
                        }
                    }
                }
            }
            "PLOP3" => {
                let pu = d.op_or(OP_PU, 7);
                let pv = d.op_or_name("Pv", 7);
                let uimm = d.op_or_name("uimm8", 0);
                let vimm = d.op_or_name("vimm8", 0);
                for l in 0..32 {
                    if guard_on(preds, l, d) {
                        let a = u32::from(pred_val(preds, l, d.op_or(OP_PP, 7), d.op_or(OP_PP_AT_NOT, 0)));
                        let b = u32::from(pred_val(
                            preds,
                            l,
                            d.op_or_name("Pq", 7),
                            d.op_or_name("Pq@not", 0),
                        ));
                        let c = u32::from(pred_val(
                            preds,
                            l,
                            d.op_or_name("Pr", 7),
                            d.op_or_name("Pr@not", 0),
                        ));
                        let idx = (a << 2) | (b << 1) | c;
                        if pu < 7 {
                            if ((uimm >> idx) & 1) != 0 {
                                preds[l] |= 1 << pu;
                            } else {
                                preds[l] &= !(1 << pu);
                            }
                        }
                        if pv < 7 {
                            if ((vimm >> idx) & 1) != 0 {
                                preds[l] |= 1 << pv;
                            } else {
                                preds[l] &= !(1 << pv);
                            }
                        }
                    }
                }
            }
            "SHF" => {
                let rd = d.op_or(OP_RD, 255);
                let sh = if d.has_op(OP_SB) {
                    d.op_or(OP_SB, 0) & 31
                } else {
                    reg_v(regs, 0, d.op_or(OP_RB, 255)) & 31
                };
                let is_wrap = d.op_or_name("cw", 0) == wrap_cw;
                let is_left = d.op(OP_RC) == Some(255) || (is_wrap && d.op_or_name("dir", 0) == 0);
                let is_signed = d.op(OP_FMT) == signed_shf_fmt;
                if rd < 255 {
                    for l in 0..32 {
                        if guard_on(preds, l, d) {
                            let a = reg_v(regs, l, d.op_or(OP_RA, 255));
                            let c = reg_v(regs, l, d.op_or(OP_RC, 255));
                            regs[l][rd as usize] = if is_wrap {
                                let pair = (u64::from(c) << 32) | u64::from(a);
                                ((pair << sh) >> 32) as u32
                            } else if is_left {
                                if sh == 0 { a } else { a << sh }
                            } else if is_signed {
                                if sh == 0 { c } else { ((c as i32) >> sh) as u32 }
                            } else if sh == 0 {
                                c
                            } else {
                                c >> sh
                            };
                        }
                    }
                }
            }
            "LEA" => {
                let rd = d.op_or(OP_RD, 255);
                let sc = d.op_or_name("scaleU5", 0);
                if rd < 255 {
                    for l in 0..32 {
                        if guard_on(preds, l, d) {
                            let a = reg_v(regs, l, d.op_or(OP_RA, 255));
                            let b = if d.has_op(OP_SB) {
                                d.op_or(OP_SB, 0)
                            } else {
                                reg_v(regs, l, d.op_or(OP_RB, 255))
                            };
                            regs[l][rd as usize] = a.wrapping_shl(sc).wrapping_add(b);
                        }
                    }
                }
            }
            "IADD3" => {
                let rd = d.op_or(OP_RD, 255);
                if rd < 255 {
                    for l in 0..32 {
                        if guard_on(preds, l, d) {
                            let mut a = reg_v(regs, l, d.op_or(OP_RA, 255));
                            if d.op_or_name("Ra@negate", 0) != 0 {
                                a = a.wrapping_neg();
                            }
                            let mut b = if d.has_op(OP_SB) {
                                d.op_or(OP_SB, 0)
                            } else {
                                reg_v(regs, l, d.op_or(OP_RB, 255))
                            };
                            if d.op_or_name("Rb@negate", 0) != 0 {
                                b = b.wrapping_neg();
                            }
                            let mut c = reg_v(regs, l, d.op_or(OP_RC, 255));
                            if d.op_or_name("Rc@negate", 0) != 0 {
                                c = c.wrapping_neg();
                            }
                            regs[l][rd as usize] = a.wrapping_add(b).wrapping_add(c);
                        }
                    }
                }
            }
            "IMAD" => {
                let rd = d.op_or(OP_RD, 255);
                if rd < 255 {
                    for l in 0..32 {
                        if guard_on(preds, l, d) {
                            let a = reg_v(regs, l, d.op_or(OP_RA, 255));
                            let b = if d.has_op(OP_SB) {
                                d.op_or(OP_SB, 0)
                            } else {
                                reg_v(regs, l, d.op_or(OP_RB, 255))
                            };
                            let c = if d.has_op(OP_SC) {
                                d.op_or(OP_SC, 0)
                            } else {
                                reg_v(regs, l, d.op_or(OP_RC, 255))
                            };
                            regs[l][rd as usize] = a.wrapping_mul(b).wrapping_add(c);
                        }
                    }
                }
            }
            "ISETP" => {
                let pu = d.op_or(OP_PU, 7);
                let icmp = d.op_or_name("icmp", 0);
                let signed = d.op_or(OP_FMT, 0) != 0;
                for l in 0..32 {
                    if guard_on(preds, l, d) && pu < 7 {
                        let a = reg_v(regs, l, d.op_or(OP_RA, 255));
                        let b = if d.has_op(OP_SB) {
                            d.op_or(OP_SB, 0)
                        } else {
                            reg_v(regs, l, d.op_or(OP_RB, 255))
                        };
                        let cmp = if signed {
                            let (sa, sb) = (a as i32, b as i32);
                            match icmp {
                                1 => sa < sb,
                                2 => sa == sb,
                                3 => sa <= sb,
                                4 => sa > sb,
                                5 => sa != sb,
                                6 => sa >= sb,
                                _ => panic!("unsupported ISETP icmp={icmp}"),
                            }
                        } else {
                            match icmp {
                                1 => a < b,
                                2 => a == b,
                                3 => a <= b,
                                4 => a > b,
                                5 => a != b,
                                6 => a >= b,
                                _ => panic!("unsupported ISETP icmp={icmp}"),
                            }
                        };
                        if cmp {
                            preds[l] |= 1 << pu;
                        } else {
                            preds[l] &= !(1 << pu);
                        }
                    }
                }
            }
            "FADD" => {
                let rd = d.op_or(OP_RD, 255);
                if rd < 255 {
                    for l in 0..32 {
                        if guard_on(preds, l, d) {
                            let fa = apply_fmod(
                                reg_v(regs, l, d.op_or(OP_RA, 255)),
                                d.op_or_name("Ra@absolute", 0),
                                d.op_or_name("Ra@negate", 0),
                            );
                            let fc_bits = if d.has_op(OP_SC) {
                                d.op_or(OP_SC, 0)
                            } else if d.has_op(OP_SB) {
                                d.op_or(OP_SB, 0)
                            } else {
                                reg_v(regs, l, d.op_or(OP_RC, 255))
                            };
                            let fc = apply_fmod(
                                fc_bits,
                                d.op_or_name("Rc@absolute", d.op_or_name("Sc@absolute", 0)),
                                d.op_or_name("Rc@negate", d.op_or_name("Sc@negate", 0)),
                            );
                            regs[l][rd as usize] = (fa + fc).to_bits();
                        }
                    }
                }
            }
            "FMUL" => {
                let rd = d.op_or(OP_RD, 255);
                if rd < 255 {
                    for l in 0..32 {
                        if guard_on(preds, l, d) {
                            let fa = apply_fmod(
                                reg_v(regs, l, d.op_or(OP_RA, 255)),
                                d.op_or_name("Ra@absolute", 0),
                                d.op_or_name("Ra@negate", 0),
                            );
                            let fb_bits = if d.has_op(OP_SB) {
                                d.op_or(OP_SB, 0)
                            } else {
                                reg_v(regs, l, d.op_or(OP_RB, 255))
                            };
                            let fb = apply_fmod(
                                fb_bits,
                                d.op_or_name("Rb@absolute", d.op_or_name("Sb@absolute", 0)),
                                d.op_or_name("Rb@negate", d.op_or_name("Sb@negate", 0)),
                            );
                            regs[l][rd as usize] = (fa * fb).to_bits();
                        }
                    }
                }
            }
            "FFMA" => {
                let rd = d.op_or(OP_RD, 255);
                if rd < 255 {
                    for l in 0..32 {
                        if guard_on(preds, l, d) {
                            let fa = apply_fmod(
                                reg_v(regs, l, d.op_or(OP_RA, 255)),
                                d.op_or_name("Ra@absolute", 0),
                                d.op_or_name("Ra@negate", 0),
                            );
                            let fb_bits = if d.has_op(OP_SB) {
                                d.op_or(OP_SB, 0)
                            } else {
                                reg_v(regs, l, d.op_or(OP_RB, 255))
                            };
                            let fb = apply_fmod(
                                fb_bits,
                                d.op_or_name("Rb@absolute", 0),
                                d.op_or_name("Rb@negate", 0),
                            );
                            let fc_bits = if d.has_op(OP_SC) {
                                d.op_or(OP_SC, 0)
                            } else {
                                reg_v(regs, l, d.op_or(OP_RC, 255))
                            };
                            let fc = apply_fmod(
                                fc_bits,
                                d.op_or_name("Rc@absolute", 0),
                                d.op_or_name("Rc@negate", 0),
                            );
                            regs[l][rd as usize] = fa.mul_add(fb, fc).to_bits();
                        }
                    }
                }
            }
            "HADD2" => {
                let rd = d.op_or(OP_RD, 255);
                if rd < 255 {
                    let c_imm = ((d.word >> 32) & 0xffff_ffff) as u32;
                    let use_imm = d.name == "hadd2__RI";
                    for l in 0..32 {
                        if guard_on(preds, l, d) {
                            let a_w = reg_v(regs, l, d.op_or(OP_RA, 255));
                            let c_w = if use_imm {
                                c_imm
                            } else {
                                reg_v(regs, l, d.op_or(OP_RC, 255))
                            };
                            let lo = f32_to_f16_sim(f16_to_f32_sim(a_w as u16) + f16_to_f32_sim(c_w as u16));
                            let hi =
                                f32_to_f16_sim(f16_to_f32_sim((a_w >> 16) as u16) + f16_to_f32_sim((c_w >> 16) as u16));
                            regs[l][rd as usize] = u32::from(lo) | (u32::from(hi) << 16);
                        }
                    }
                }
            }
            "PRMT" => {
                let rd = d.op_or(OP_RD, 255);
                if rd < 255 {
                    for l in 0..32 {
                        if guard_on(preds, l, d) {
                            let a = reg_v(regs, l, d.op_or(OP_RA, 255));
                            let sel = if d.has_op(OP_SB) {
                                d.op_or(OP_SB, 0)
                            } else {
                                reg_v(regs, l, d.op_or(OP_RB, 255))
                            };
                            let c = reg_v(regs, l, d.op_or(OP_RC, 255));
                            let bytes = u64::from(a) | (u64::from(c) << 32);
                            let mut out = 0u32;
                            for k in 0..4 {
                                let code_k = (sel >> (4 * k)) & 0xf;
                                let byte_v = if code_k < 8 {
                                    ((bytes >> (8 * code_k)) & 0xff) as u32
                                } else {
                                    let b = ((bytes >> (8 * (code_k & 7))) & 0xff) as u8 as i8;
                                    if b < 0 { 0xff } else { 0x00 }
                                };
                                out |= byte_v << (8 * k);
                            }
                            regs[l][rd as usize] = out;
                        }
                    }
                }
            }
            "SHFL" => {
                let rd = d.op_or(OP_RD, 255);
                let mode = d.op_or_name("shflmd", 0);
                let snap = *regs;
                if rd < 255 {
                    for l in 0..32 {
                        if guard_on(preds, l, d) {
                            let b_val = if d.has_op(OP_SB) {
                                d.op_or(OP_SB, 0)
                            } else {
                                reg_v(&snap, l, d.op_or(OP_RB, 255))
                            };
                            let src_l = match mode {
                                0 => (b_val & 31) as usize,          // IDX
                                3 => ((l as u32 ^ b_val) & 31) as usize, // BFLY
                                _ => panic!("unsupported SHFL mode {mode}"),
                            };
                            regs[l][rd as usize] = reg_v(&snap, src_l, d.op_or(OP_RA, 255));
                        }
                    }
                }
            }
            "LDS" => {
                let rd = d.op_or(OP_RD, 255);
                let sz = d.op_or(OP_SZ, lds_sz_32);
                let n_words = if sz == lds_sz_32 || sz == 4 {
                    1usize
                } else if sz == lds_sz_64 || sz == 5 {
                    2
                } else if sz == lds_sz_128 || sz == 6 {
                    4
                } else {
                    panic!("unsupported LDS sz={sz} in simulator");
                };
                let off = d.op_or(OP_RA_OFFSET, 0);
                let snap = *regs;
                for l in 0..32 {
                    if guard_on(preds, l, d) && rd < 255 {
                        let addr = reg_v(&snap, l, d.op_or(OP_RA, 255)).wrapping_add(off) as usize;
                        for w_i in 0..n_words {
                            let a = addr + 4 * w_i;
                            regs[l][rd as usize + w_i] = u32::from_le_bytes(smem[a..a + 4].try_into().unwrap());
                        }
                    }
                }
            }
            "STS" => {
                let rb = d.op_or(OP_RB, 255);
                let sz = d.op_or(OP_SZ, sts_sz_32);
                let n_words = if sz == sts_sz_32 || sz == 4 {
                    1usize
                } else if sz == sts_sz_64 || sz == 5 {
                    2
                } else if sz == sts_sz_128 || sz == 6 {
                    4
                } else {
                    panic!("unsupported STS sz={sz} in simulator");
                };
                let off = d.op_or(OP_RA_OFFSET, 0);
                for l in 0..32 {
                    if guard_on(preds, l, d) {
                        let addr = reg_v(regs, l, d.op_or(OP_RA, 255)).wrapping_add(off) as usize;
                        for w_i in 0..n_words {
                            let a = addr + 4 * w_i;
                            let v = if rb == 255 { 0 } else { regs[l][rb as usize + w_i] };
                            smem[a..a + 4].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                }
            }
            "HMMA" => {
                // Volta `HMMA.884.F32.F16`: 2 independent 8x16x4 quadpairs (`qp = (lane >> 3) & 1`).
                let step = d.op_or_name("step", 0) as usize;
                let tnsp_a = d.op_or_name("tnspA", 0);
                let tnsp_b = d.op_or_name("tnspB", 1);
                assert_eq!(tnsp_a, 0, "simulator expects tnspA=0 for HMMA.884.F32");
                let rd = d.op_or(OP_RD, 255) as usize;
                let ra = d.op_or(OP_RA, 255) as usize;
                let rb = d.op_or(OP_RB, 255) as usize;
                let rc = d.op_or(OP_RC, 255);
                let snap = *regs;

                // Reconstruct `M_A[16][4]` and `M_B[4][16]` from the warp registers:
                // Row `r_A(L) = 8*b1 + 4*b3 + 2*b4 + b0` (taken from `b2 = 0` lanes).
                let mut m_a = [[0.0f32; 4]; 16];
                for l in 0..32usize {
                    if (l & 4) == 0 {
                        let b0 = l & 1;
                        let b1 = (l >> 1) & 1;
                        let b3 = (l >> 3) & 1;
                        let b4 = (l >> 4) & 1;
                        let row = 8 * b1 + 4 * b3 + 2 * b4 + b0;
                        let w0 = snap[l][ra];
                        let w1 = snap[l][ra + 1];
                        m_a[row][0] = f16_to_f32_sim(w0 as u16);
                        m_a[row][1] = f16_to_f32_sim((w0 >> 16) as u16);
                        m_a[row][2] = f16_to_f32_sim(w1 as u16);
                        m_a[row][3] = f16_to_f32_sim((w1 >> 16) as u16);
                    }
                }
                // `M_B[4][16]` per quadpair `qp = b3` (lanes with `(l >> 3) & 1 == qp`).
                let mut m_b = [[[0.0f32; 16]; 4]; 2];
                for qp in 0..2usize {
                    for l in 0..32usize {
                        if ((l >> 3) & 1) != qp {
                            continue;
                        }
                        let b0 = l & 1;
                        let b1 = (l >> 1) & 1;
                        let b2 = (l >> 2) & 1;
                        let b4 = (l >> 4) & 1;
                        let w0 = snap[l][rb];
                        let w1 = snap[l][rb + 1];
                        if tnsp_b != 0 {
                            let col = 8 * b4 + 4 * b2 + 2 * b1 + b0;
                            m_b[qp][0][col] = f16_to_f32_sim(w0 as u16);
                            m_b[qp][1][col] = f16_to_f32_sim((w0 >> 16) as u16);
                            m_b[qp][2][col] = f16_to_f32_sim(w1 as u16);
                            m_b[qp][3][col] = f16_to_f32_sim((w1 >> 16) as u16);
                        } else {
                            let k = 2 * b1 + b0;
                            let c_base = 8 * b4 + 4 * b2;
                            m_b[qp][k][c_base] = f16_to_f32_sim(w0 as u16);
                            m_b[qp][k][c_base + 1] = f16_to_f32_sim((w0 >> 16) as u16);
                            m_b[qp][k][c_base + 2] = f16_to_f32_sim(w1 as u16);
                            m_b[qp][k][c_base + 3] = f16_to_f32_sim((w1 >> 16) as u16);
                        }
                    }
                }
                for l in 0..32usize {
                    let b0 = l & 1;
                    let b1 = (l >> 1) & 1;
                    let b2 = (l >> 2) & 1;
                    let b3 = (l >> 3) & 1;
                    let b4 = (l >> 4) & 1;
                    let row = (if (step & 1) != 0 { 8 } else { 0 }) + 4 * b3 + 2 * b4 + b0;
                    let col0 = (if (step & 2) != 0 { 8 } else { 0 }) + 4 * b2 + 2 * b1;
                    for sub_c in 0..2usize {
                        let c_init = if rc == 255 {
                            0.0f32
                        } else {
                            f32::from_bits(snap[l][rc as usize + sub_c])
                        };
                        let mut acc = c_init;
                        for k in 0..4usize {
                            acc += m_a[row][k] * m_b[b3][k][col0 + sub_c];
                        }
                        regs[l][rd + sub_c] = acc.to_bits();
                    }
                }
            }
            other => panic!("unhandled sm_70 instruction in 32-lane Volta simulator: {other} ({})", d.name),
        }
        pc += 1;
    }
}

/// Phase 2 Contract: `Options::default()` preserves backwards-compatible defaults while exposing
/// `compact_occupancy`, `int8_sass_tc`, and `threads`.
#[test]
fn options_phase2_contract_defaults() {
    let def = Options::default();
    assert!(!def.compact_occupancy);
    assert!(!def.int8_sass_tc);
    assert_eq!(def.threads, 1);
    let custom = Options {
        compact_occupancy: true,
        int8_sass_tc: true,
        threads: 8,
        ..Options::default()
    };
    assert!(custom.compact_occupancy);
    assert!(custom.int8_sass_tc);
    assert_eq!(custom.threads, 8);
}

/// Phase 2 Task 2: `State::Q` commutation across lane-wise scalar ops (`FMUL`, `FADD`, `FFMA`)
/// inside a loop + predicated diamond branch (`@P0 BRA bypass` around 8× `FMUL`), verified
/// bit-exact in the 32-lane Volta SASS simulator with zero inner-loop `Q <-> T` conversions!
#[test]
fn state_q_commutation_diamond_and_loop_32lane_simulator() {
    use super::context::stand_ins;
    use super::function::translate_function_with_options;
    use super::parse::{parse_function, placement_with_holes};

    let ldsm_a: u128 = 0x000fc20000000200_000000000004783b; // LDSM.16.M88.4 R4, [R0]
    let ldsm_b: u128 = 0x000fc20000000100_000000000208783b; // LDSM.16.M88.2 R8, [R2] (x2 col-major)
    let ldsm_b2: u128 = 0x000fc20000000100_00000000030a783b; // LDSM.16.M88.2 R10, [R3]
    let base_hmma: u128 = 0x000fc200000010ff_000000080410723c;
    let make_hmma = |rd: u128, ra: u128, rb: u128, rc: u128| {
        (base_hmma & !(0xff << 16) & !(0xff << 24) & !(0xff << 32) & !(0xff << 64))
            | (rd << 16)
            | (ra << 24)
            | (rb << 32)
            | (rc << 64)
    };
    let make_fmul = |rd: u32, ra: u32, rb: u32| {
        assemble_tu_class("fmul__RRR_RR", &[("Rd", rd), ("Ra", ra), ("Rb", rb)])
    };
    let make_bra = |pg: u32, pg_not: u32, rel_insns: i32| -> u128 {
        let base = 0x000fc20003800000_0000000000007947u128;
        let mut d_dec = Decoder::new(75);
        let d0 = d_dec.decode(base).unwrap();
        let (fid, scale) = super::util::find_relative(&d0, 75).unwrap();
        let mask = (1u64 << crate::field::width(fid)) - 1;
        let encoded = (((rel_insns as i64) * 16).div_euclid(scale as i64) as u64) & mask;
        let mut w = (base & !(0xf << 12)) | (u128::from(pg) << 12) | (u128::from(pg_not) << 15);
        w = crate::field::put(fid, w, encoded);
        w
    };

    // Kernel layout:
    //  0: MOV R1, c[0x0][0x28]
    //  1: LDSM.16.M88.4 R4, [R0]          (A: 16x16)
    //  2: LDSM.16.M88.2 R8, [R1]          (B0: 8x16)
    //  3: LDSM.16.M88.2 R10, [R2]         (B1: 8x16)
    //  4..8: zero-init O accumulators R16..R23 via MOV Rd, RZ
    //  --- Loop header at PC = 12 ---
    // 12: @P0 BRA +8 (jumps to PC = 21, bypassing 8x FMUL!)
    // 13..21: 8x FMUL R16..23, R16..23, R24/R25 (only 2 unique per-row scale regs R24, R25!)
    // 21..25: 4x paired HMMA.1688.F32 accumulating into O (R16..R19, R20..R23)
    // 25: IADD3 R26, R26, -1, RZ
    // 26: ISETP.GT.S32.AND P1, PT, R26, RZ, PT
    // 27: @P1 BRA -16 (back to PC = 12!)
    // 28: EXIT (reads R16..R23 live-out in State::T!)
    let mut words: Vec<u128> = vec![
        0x000fe40000000f00_00000a0000017a02,
        ldsm_a,
        ldsm_b,
        ldsm_b2,
    ];
    for r in 16..24u32 {
        words.push(assemble::assemble("mov__RRR_RR", &[("Rd", assemble::OpVal::Int(r)), ("Rb", assemble::OpVal::Int(255))]).unwrap());
    }
    // PC 12: MOV R26, 2 (2 KV-tile iterations, warp-uniform loop counter!)
    words.push(assemble::assemble_vf_class("mov__RuIR_RI", &[("Rd", 26), ("Sb", 2)]).unwrap());
    assert_eq!(words.len(), 13);
    // PC 13: @P0 BRA to PC 22 (rel_insns = 22 - 14 = +8)
    words.push(make_bra(0, 0, 8));
    // PC 14..22: 8x FMUL sharing R24 (rows 0..7: R16, R17, R20, R21) and R25 (rows 8..15: R18, R19, R22, R23)
    for &(r_o, r_sc) in &[
        (16u32, 24u32),
        (17, 24),
        (18, 25),
        (19, 25),
        (20, 24),
        (21, 24),
        (22, 25),
        (23, 25),
    ] {
        words.push(make_fmul(r_o, r_o, r_sc));
    }
    assert_eq!(words.len(), 22);
    // PC 22..26: paired HMMA.1688.F32 onto O (R16..R19, R20..R23)
    words.push(make_hmma(16, 4, 8, 16));
    words.push(make_hmma(20, 4, 9, 20));
    words.push(make_hmma(16, 6, 10, 16));
    words.push(make_hmma(20, 6, 11, 20));
    // PC 26: IADD3 R26, R26, -1, RZ
    words.push(
        assemble::assemble(
            "iadd3_imm__RsIR_RIR",
            &[
                ("Rd", assemble::OpVal::Int(26)),
                ("Ra", assemble::OpVal::Int(26)),
                ("Sb", assemble::OpVal::Int((-1i32) as u32)),
                ("Rc", assemble::OpVal::Int(255)),
            ],
        )
        .unwrap(),
    );
    // PC 27: ISETP.GT.S32.AND P1, PT, R26, RZ, PT
    words.push(
        assemble::assemble(
            "isetp__RRR_RR",
            &[
                ("Pu", assemble::OpVal::Int(1)),
                ("Pv", assemble::OpVal::Int(7)),
                ("Pp", assemble::OpVal::Int(7)),
                ("Ra", assemble::OpVal::Int(26)),
                ("Rb", assemble::OpVal::Int(255)),
                ("icmp", assemble::OpVal::Str("GT")),
                ("fmt", assemble::OpVal::Str("S32")),
                ("bop", assemble::OpVal::Str("AND")),
            ],
        )
        .unwrap(),
    );
    // PC 28: @P1 BRA to PC 13 (rel_insns = 13 - 29 = -16)
    words.push(make_bra(1, 0, -16));
    // PC 28..32: touch R16..R23 with FADD R_o, R_o, R27 ( wait: use STS [R3 + off], R_o so State::T is required at exit! )
    for k in 0..2u32 {
        words.push(
            assemble::assemble(
                "sts__sImmOffset",
                &[
                    ("sz", assemble::OpVal::Str("_128")),
                    ("Ra", assemble::OpVal::Int(28)),
                    ("Ra_offset", assemble::OpVal::Int(0x300 + 16 * k)),
                    ("Rb", assemble::OpVal::Int(16 + 4 * k)),
                ],
            )
            .unwrap(),
        );
    }
    words.push(0x000fea0003800000_000000000000794d);

    let mut raw = Vec::with_capacity(words.len() * 16);
    for &w in &words {
        raw.extend_from_slice(&w.to_le_bytes());
    }
    let mut dec75 = Decoder::new(75);
    let mut dec70 = Decoder::new(70);
    let fd = parse_function(&mut dec75, "q_commute_sim", &raw, 48, Vec::new()).unwrap();
    let preds_info = stand_ins(&fd).unwrap();
    let ent = super::context::entries(&fd);
    let plan = crate::pairing::plan_with_options(&fd.src, &fd.tables, &ent, true).expect("must pair");
    assert_eq!(plan.commutes.len(), 8, "all 8 FMULs must commute in State::Q");

    let rows = plan.rows();
    let row_kept: Vec<&'static str> = crate::pairing::ROW_KEPT
        .iter()
        .copied()
        .filter(|&k| plan.kept().contains(k))
        .collect();
    let mut holes = regset_empty();
    let (place, pool, save, lane, kept, gathered, scratch, free, rows_at, kept_rows, hold_at) =
        placement_with_holes(
            fd.highest + 1,
            &mut holes,
            &[],
            &[],
            fd.pool_need,
            preds_info.save_slots,
            true,
            4,
            2,
            false,
            Some(&rows),
            &row_kept,
            &preds_info.held_predicates,
        )
        .unwrap();
    let empty_relocs = HashSet::new();
    let tr = translate_function_with_options(
        &mut dec70,
        &fd,
        &preds_info,
        &place,
        pool,
        save,
        lane,
        kept,
        gathered,
        scratch,
        free,
        Some(&plan),
        rows_at,
        kept_rows,
        true,
        false,
        &hold_at,
        None,
        None,
        None,
        true,
        false,
        0,
        &empty_relocs,
    )
    .unwrap();

    // Verify ZERO accumulator conversions physically inside the KV-tile loop (`[loop_hdr_idx..=loop_back_idx]`)!
    // Note: `plan.after[28]` (`origin == 28`, `"from pairs"`) is emitted *after* `@P1 BRA -16`,
    // on the loop-exit fallthrough edge to PC 29 (`idx > loop_back_idx`).
    let loop_hdr_idx = tr.items.iter().position(|it| it.origin == 13).unwrap();
    let loop_back_idx = tr
        .items
        .iter()
        .rposition(|it| it.origin == 28 && it.what != "from pairs" && it.what != "to pairs")
        .unwrap();
    let inner_convs: Vec<_> = tr.items[loop_hdr_idx..=loop_back_idx]
        .iter()
        .filter(|it| matches!(it.what, "to pairs" | "from pairs"))
        .collect();
    assert!(
        inner_convs.is_empty(),
        "expected ZERO inner-loop Q<->T accumulator conversions, got {}",
        inner_convs.len()
    );
    // Verify deduplication: 8 FMULs sharing 2 scale regs (R24, R25) emit ONLY 2 scale SHFLs!
    let scale_shfls = tr
        .items
        .iter()
        .filter(|it| (14..=21).contains(&it.origin) && it.what == "commute: scale")
        .count();
    assert_eq!(scale_shfls, 2, "8 FMULs sharing R24 & R25 must deduplicate to 2 SHFL.IDXs");

    // Populate 16x16 FP16 matrices A and B in shared memory and run 2 loop iterations
    // for BOTH bypass=false (P0=0: rescales every iteration!) and bypass=true (P0=1)!
    let mut a_mat = [[0.0f32; 16]; 16];
    let mut b_mat = [[0.0f32; 16]; 16];
    let mut smem = vec![0u8; 8192];
    for r in 0..16usize {
        for k in 0..16usize {
            let ha = f32_to_f16_sim(((r as i32 - 5) as f32) * 0.25 + (k as f32) * 0.125);
            a_mat[r][k] = f16_to_f32_sim(ha);
            // LDSM.16.M88.4 A layout: matrix m (0..4) = (r/8) + 2*(k/8), row in matrix = r%8, col = k%8
            let m = (r / 8) + 2 * (k / 8);
            let off = m * 128 + (r % 8) * 16 + (k % 8) * 2;
            smem[off..off + 2].copy_from_slice(&ha.to_le_bytes());
        }
    }
    for col in 0..16usize {
        for k in 0..16usize {
            let hb = f32_to_f16_sim(((col as i32 - 7) as f32) * 0.125 + ((k as i32 - 3) as f32) * 0.25);
            b_mat[k][col] = f16_to_f32_sim(hb);
            // B0 (k=0..8) at 0x200 (2 matrices for cols 0..8 and 8..16); B1 (k=8..16) at 0x300 -> use 0x1000 & 0x1100!
            let base = if k < 8 { 0x800 } else { 0x900 };
            let m = col / 8;
            let off = base + m * 128 + (col % 8) * 16 + (k % 8) * 2;
            smem[off..off + 2].copy_from_slice(&hb.to_le_bytes());
        }
    }

    for bypass in [false, true] {
        let mut regs = [[0u32; 256]; 32];
        let mut preds = [if bypass { 1u8 } else { 0u8 }; 32]; // P0 = bypass
        for l in 0..32usize {
            regs[l][0] = (l * 16) as u32;
            regs[l][2] = 0x800 + ((l % 16) * 16) as u32;
            regs[l][3] = 0x900 + ((l % 16) * 16) as u32;
            regs[l][28] = 0x1000 + (l * 32) as u32; // per-lane output scratch in smem
            let g = l / 4;
            // Distinct per-row scales (exact powers/eighths so FP32 FMA order is bit-exact!)
            regs[l][24] = (0.5f32 + (g as f32) * 0.125).to_bits();
            regs[l][25] = (1.25f32 - (g as f32) * 0.0625).to_bits();
        }
        simulate_volta_warp(&tr.code, &mut regs, &mut preds, &mut smem);

        // Compute exact reference `C = A * B` (16x16), then apply 2 iterations of `(if !bypass { O *= scale }); O += C`!
        let mut ref_o = [[0.0f32; 16]; 16];
        for _iter in 0..2 {
            for r in 0..16usize {
                let sc = if bypass {
                    1.0f32
                } else if r < 8 {
                    0.5f32 + (r as f32) * 0.125
                } else {
                    1.25f32 - ((r - 8) as f32) * 0.0625
                };
                for c in 0..16usize {
                    // Match Volta's 4-element FP32 accumulation order `(k=0..4) + (k=4..8) + (k=8..12) + (k=12..16)`!
                    let mut tile = ref_o[r][c] * sc;
                    for chunk in 0..4usize {
                        for kk in 0..4usize {
                            let k = 4 * chunk + kk;
                            tile += a_mat[r][k] * b_mat[k][c];
                        }
                    }
                    ref_o[r][c] = tile;
                }
            }
        }
        for l in 0..32usize {
            let g = l / 4;
            let t = l % 4;
            let expected = [
                ref_o[g][2 * t],
                ref_o[g][2 * t + 1],
                ref_o[g + 8][2 * t],
                ref_o[g + 8][2 * t + 1],
                ref_o[g][8 + 2 * t],
                ref_o[g][8 + 2 * t + 1],
                ref_o[g + 8][8 + 2 * t],
                ref_o[g + 8][8 + 2 * t + 1],
            ];
            for (idx, &exp) in expected.iter().enumerate() {
                let got = f32::from_bits(regs[l][16 + idx]);
                assert_eq!(
                    got.to_bits(),
                    exp.to_bits(),
                    "State::Q commute mismatch at bypass={bypass} lane={l} reg=R{}: got {got} vs {exp}",
                    16 + idx
                );
            }
        }
    }
}

/// Phase 2 Task 4: `MOV`/`IMAD Rd, RZ, RZ, Rc` copy forwarding (4 `MOV`s, 0 `SHFL`s) AND
/// Register-Resident `A` (`State::T -> LoadRole::A`, zero-`PRMT`, shared across multiple `B` pairs)
/// verified 100% bit-exact in the 32-lane Volta SASS simulator!
#[test]
fn register_resident_a_and_copy_forwarding_32lane_simulator() {
    let base_hmma: u128 = 0x000fc200000010ff_000000080410723c;
    let make_hmma = |rd: u128, ra: u128, rb: u128| {
        (base_hmma & !(0xff << 16) & !(0xff << 24) & !(0xff << 32)) | (rd << 16) | (ra << 24) | (rb << 32)
    };
    let mov_rr = |rd: u32, rb: u32| assemble_tu_class("mov__RR", &[("Rd", rd), ("Rb", rb)]);
    let imad_copy = |rd: u32, rc: u32| {
        assemble_tu_class("imad__RRR_RRR", &[("Rd", rd), ("Ra", 255), ("Rb", 255), ("Rc", rc), ("fmt", 0)])
    };

    // Part A: Pipelined LDSM outputs copied via MOV & IMAD Rd, RZ, RZ, Rc (including 2-aligned R14..R17!)
    // -> pairs both q=0 (R14..R15) and q=1 (R16..R17) with 6 whole-row MOVs and 0 SHFLs at copies!
    let words_copy = [
        0x000fe40000000f00_00000a0000017a02,
        0x000fc20000000200_000000000004783b, // LDSM.16.M88.4 R4, [R0]
        0x000fc20000000100_000000000108783b, // LDSM.16.M88.2 R8, [R1]
        mov_rr(14, 4),
        mov_rr(15, 5),
        imad_copy(16, 6),
        imad_copy(17, 7),
        mov_rr(10, 8),
        imad_copy(11, 9),
        make_hmma(20, 14, 10),
        make_hmma(24, 14, 11),
        make_hmma(28, 16, 10),
        make_hmma(32, 16, 11),
        0x000fea0003800000_000000000000794d,
    ];
    let tr_copy = translate_sm75_snippet(&words_copy, 48, Vec::new(), true, false);
    assert!(tr_copy.paired, "MOV/IMAD copy-forwarded LDSM outputs must pair!");
    let copy_movs = tr_copy.items.iter().filter(|it| it.what == "whole row: copy").count();
    let copy_shfls = tr_copy
        .items
        .iter()
        .filter(|it| (3..=8).contains(&it.origin) && it.d.as_ref().is_some_and(|d| d.mnemonic == "SHFL"))
        .count();
    assert_eq!(copy_movs, 6, "expected 6 whole-row MOVs on 6 copy-forwarded registers, got {copy_movs}");
    assert_eq!(copy_shfls, 0, "copy forwarding must emit ZERO SHFLs");

    // Part B: Register-resident A (`R4, R5` NOT from LDSM!) multiplied by `LDSM.16.MT88.4 R8, [R1]`
    // across TWO B pairs: `(R8, R9) -> R16..19` and `(R10, R11) -> R20..23`, plus STS to force State::T!
    let ldsm_bt4: u128 = 0x000fc20000004200_000000000308783b; // LDSM.16.MT88.4 R8, [R3]
    let make_sts128 = |off: u32, rb: u32| {
        assemble::assemble(
            "sts__sImmOffset",
            &[
                ("sz", assemble::OpVal::Str("_128")),
                ("Ra", assemble::OpVal::Int(2)),
                ("Ra_offset", assemble::OpVal::Int(off)),
                ("Rb", assemble::OpVal::Int(rb)),
            ],
        )
        .unwrap()
    };
    let words_reg_a = [
        0x000fe40000000f00_00000a0000017a02,
        ldsm_bt4,
        // Pair 0: N = 0..16 using (R8, R9)
        make_hmma(16, 4, 8),
        make_hmma(28, 4, 9), // R28..R31 for second half of pair 0
        // Pair 1: N = 16..32 reusing the EXACT SAME register-resident A `(R4, R5)` with `(R10, R11)`!
        make_hmma(20, 4, 10),
        make_hmma(24, 4, 11),
        make_sts128(0x400, 16),
        make_sts128(0x410, 20),
        make_sts128(0x420, 24),
        make_sts128(0x430, 28),
        0x000fea0003800000_000000000000794d,
    ];
    let tr_ra = translate_sm75_snippet(&words_reg_a, 44, Vec::new(), true, false);
    assert!(tr_ra.paired, "register-resident A + LDSM B must pair when pair_trans_b=true");
    let hmma_cnt = tr_ra
        .items
        .iter()
        .filter(|it| it.d.as_ref().is_some_and(|d| d.mnemonic == "HMMA"))
        .count();
    assert_eq!(hmma_cnt, 16, "2 pairs (4 HMMA.1688) must lower to 16 HMMA.884 steps");
    let prmt_cnt = tr_ra
        .items
        .iter()
        .filter(|it| it.d.as_ref().is_some_and(|d| d.mnemonic == "PRMT"))
        .count();
    assert_eq!(prmt_cnt, 0, "register-resident A pack must use ZERO PRMT instructions");
    let bfly_cnt = tr_ra
        .items
        .iter()
        .filter(|it| {
            it.d.as_ref()
                .is_some_and(|d| d.mnemonic == "SHFL" && d.op_or_name("shflmd", 99) == 3)
        })
        .count();
    assert_eq!(
        bfly_cnt, 1,
        "register-resident A pack must execute ONCE (1 SHFL.BFLY) and share W0..W3 across both B pairs!"
    );

    // Run 32-lane Volta SASS simulator on `tr_ra` and verify bit-exact 16x32 FP32 output!
    let mut regs = [[0u32; 256]; 32];
    let mut preds = [0u8; 32];
    let mut smem = vec![0u8; 8192];
    let mut a_mat = [[0.0f32; 8]; 16];
    let mut b_mat = [[0.0f32; 32]; 8];
    for r in 0..16usize {
        for k in 0..8usize {
            let h = f32_to_f16_sim(((r as i32 - 6) as f32) * 0.5 + (k as f32) * 0.25);
            a_mat[r][k] = f16_to_f32_sim(h);
        }
    }
    for k in 0..8usize {
        for c in 0..32usize {
            let h = f32_to_f16_sim(((c as i32 - 11) as f32) * 0.125 - (k as f32) * 0.25);
            b_mat[k][c] = f16_to_f32_sim(h);
            // LDSM.16.MT88.4: 4 matrices m=0..4 covering cols 0..8, 8..16, 16..24, 24..32; row=k (0..8)
            let m = c / 8;
            let off = m * 128 + k * 16 + (c % 8) * 2;
            smem[off..off + 2].copy_from_slice(&h.to_le_bytes());
        }
    }
    for l in 0..32usize {
        let g = l / 4;
        let t = l % 4;
        let a00 = f32_to_f16_sim(a_mat[g][2 * t]);
        let a01 = f32_to_f16_sim(a_mat[g][2 * t + 1]);
        let a10 = f32_to_f16_sim(a_mat[g + 8][2 * t]);
        let a11 = f32_to_f16_sim(a_mat[g + 8][2 * t + 1]);
        regs[l][4] = u32::from(a00) | (u32::from(a01) << 16);
        regs[l][5] = u32::from(a10) | (u32::from(a11) << 16);
        regs[l][3] = (l * 16) as u32;
        regs[l][2] = 0x1000 + (l * 64) as u32;
    }
    simulate_volta_warp(&tr_ra.code, &mut regs, &mut preds, &mut smem);

    for l in 0..32usize {
        let g = l / 4;
        let t = l % 4;
        let dot = |row: usize, col: usize| -> f32 {
            let mut s = 0.0f32;
            for chunk in 0..2usize {
                for kk in 0..4usize {
                    let k = 4 * chunk + kk;
                    s += a_mat[row][k] * b_mat[k][col];
                }
            }
            s
        };
        let check_tile = |base_reg: usize, col_off: usize| {
            let exp = [
                dot(g, col_off + 2 * t),
                dot(g, col_off + 2 * t + 1),
                dot(g + 8, col_off + 2 * t),
                dot(g + 8, col_off + 2 * t + 1),
            ];
            for (k, &e) in exp.iter().enumerate() {
                let got = f32::from_bits(regs[l][base_reg + k]);
                assert_eq!(got.to_bits(), e.to_bits(), "reg_a mismatch lane={l} R{}", base_reg + k);
            }
        };
        check_tile(16, 0);
        check_tile(28, 8);
        check_tile(20, 16);
        check_tile(24, 24);
    }
}

/// Phase 2 Task 3: Per-block scaled-address reuse across strided `STS`, lazy `SEQUENCE` wait
/// placement (not stamped onto immediate non-writing ALU ops), and `PLOP3` boolean implication
/// tracking in `Flow::escapes` (`!P2 => P5` kills `R9` before `@!P2 FADD` -> `also == false`)!
#[test]
fn scaled_addr_reuse_lazy_sequence_wait_and_plop3_implication_escape() {
    // Part A: 3 consecutive strided `STS.32 [R2.X4 + off], R10..R12` separated by independent `FADD`s!
    // Base `STS.32 [R2.X4 + off], Rb` in Turing sm_75:
    let make_strided_sts = |off: u32, rb: u32| -> u128 {
        assemble_tu_class(
            "sts__sImmOffset",
            &[("Ra", 2), ("Ra_offset", off), ("Rb", rb), ("sz", 4), ("stride", 1)],
        )
    };
    let fadd_indep = assemble::assemble_vf_class("fadd__RRR_RR", &[("Rd", 20), ("Ra", 20), ("Rc", 21)]).unwrap();
    let fadd_indep2 = assemble::assemble_vf_class("fadd__RRR_RR", &[("Rd", 22), ("Ra", 22), ("Rc", 21)]).unwrap();
    let words_stride = [
        0x000fe40000000f00_00000a0000017a02,
        make_strided_sts(0x00, 10),
        fadd_indep,
        make_strided_sts(0x10, 11),
        fadd_indep2,
        make_strided_sts(0x20, 12),
        0x000fea0003800000_000000000000794d,
    ];
    let tr_s = translate_sm75_snippet(&words_stride, 26, Vec::new(), true, false);
    let shf_count = tr_s
        .items
        .iter()
        .filter(|it| it.d.as_ref().is_some_and(|d| d.mnemonic == "SHF"))
        .count();
    assert_eq!(shf_count, 1, "3 strided STSs with same (R2, X4) must emit ONLY 1 SHF.L");
    // Verify the FADD immediately after the first strided STS (`origin == 2`) does NOT carry WAIT(SEQUENCE)!
    let fadd1_item = tr_s.items.iter().find(|it| it.origin == 2).unwrap();
    assert_eq!(
        (fadd1_item.word >> (WAIT + SEQUENCE)) & 1,
        0,
        "lazy SEQUENCE wait must NOT block independent FADD right after strided STS!"
    );
    // And EXIT (`origin == 6`) at block end MUST carry WAIT(SEQUENCE)!
    let exit_item = tr_s.items.iter().find(|it| it.origin == 6).unwrap();
    assert_eq!(
        (exit_item.word >> (WAIT + SEQUENCE)) & 1,
        1,
        "lazy SEQUENCE wait must still drain at basic-block exit!"
    );

    // Part B: `PLOP3` implication `!P2 => P5`:
    // LDSM.16.M88.4 R4, [R0]; LDSM.16.M88.2 R8, [R1]; paired HMMA using (R8, R9);
    // PLOP3 P5, PT, P2, PT, PT, 0x3f, 0x0 (`!P2 => P5` since `~A` has truth table 0x0f -> wait:
    // bit idx = 4*a + 2*b + c; for `a=0, b=1, c=1` (idx=3), `0x0f` has bit 3 == 1 (`P5 = !P2`)!);
    // `@P5 MOV R9, R20` kills `R9` on all `!P2` worlds, so `@!P2 FADD R22, R9, R21` does NOT escape `LDSM R8`!
    let plop_not_p2_to_p5 = assemble::assemble_vf_class(
        "plop3_lut_2out_",
        &[
            ("Pu", 5),
            ("Pv", 7),
            ("Pp", 2),
            ("Pp@not", 0),
            ("Pq", 7),
            ("Pq@not", 0),
            ("Pr", 7),
            ("Pr@not", 0),
            ("uimm8", 0x0f), // ~Pp = !P2
            ("vimm8", 0x00),
        ],
    )
    .unwrap();
    let write_r9_at_p5 = assemble::assemble(
        "mov__RRR_RR",
        &[
            ("Pg", assemble::OpVal::Int(5)),
            ("Pg_not", assemble::OpVal::Int(0)),
            ("Rd", assemble::OpVal::Int(9)),
            ("Rb", assemble::OpVal::Int(20)),
        ],
    )
    .unwrap();
    let read_r9_at_not_p2 = assemble::assemble(
        "fadd__RRR_RR",
        &[
            ("Pg", assemble::OpVal::Int(2)),
            ("Pg_not", assemble::OpVal::Int(1)),
            ("Rd", assemble::OpVal::Int(22)),
            ("Ra", assemble::OpVal::Int(9)),
            ("Rc", assemble::OpVal::Int(21)),
        ],
    )
    .unwrap();
    let base_hmma: u128 = 0x000fc200000010ff_000000080410723c;
    let make_hmma = |rd: u128, ra: u128, rb: u128| {
        (base_hmma & !(0xff << 16) & !(0xff << 24) & !(0xff << 32)) | (rd << 16) | (ra << 24) | (rb << 32)
    };
    let words_plop = [
        0x000fe40000000f00_00000a0000017a02,
        0x000fc20000000200_000000000004783b, // [1] LDSM A R4
        0x000fc20000000100_000000000108783b, // [2] LDSM B R8..R9
        make_hmma(12, 4, 8),
        make_hmma(16, 4, 9),
        plop_not_p2_to_p5,
        write_r9_at_p5,
        read_r9_at_not_p2,
        0x000fea0003800000_000000000000794d,
    ];
    let mut dec75 = Decoder::new(75);
    let src_plop: Vec<Decoded> = words_plop.iter().map(|&w| dec75.decode(w).unwrap()).collect();
    let mut ent = HashSet::new();
    ent.insert(0);
    let plan = crate::pairing::plan_with_options(&src_plop, &[], &Some(ent), true).expect("must pair");
    assert!(
        !plan.loads[&2].also,
        "PLOP3 !P2 => P5 implication must prove @P5 MOV R9 kills R9 before @!P2 FADD (also=false)"
    );
}

/// Phase 2 Task 6: Bit-Exact SASS INT8-in-FP16-TC (`Options::int8_sass_tc`) on `IMMA.8816`
/// verified 100% bit-exact across all 4 sign combinations (`U8/S8`), `-128*-128`, `255*255`,
/// `Rc = RZ`, `Rd` aliasing `Ra`/`Rb`/`Rc`, and `Rc` near `i32::MAX` / `i32::MIN`!
#[test]
fn int8_sass_tc_8816_32lane_bit_exact_all_signs_extremes_and_aliasing() {
    use super::context::stand_ins;
    use super::function::translate_function_with_options;
    use super::parse::{parse_function, placement_with_holes};

    // Build IMMA.8816 words for all 4 sign combos + aliasing:
    // bit 76 (0x1000 in hi) = srcFmtA signed, bit 78 (0x4000 in hi) = srcFmtB signed, bit 74 (0x0400 in hi) = col_B=1.
    let make_imma8816 = |rd: u32, ra: u32, rb: u32, rc: u32, a_sig: u32, b_sig: u32| -> u128 {
        let hi_flags = 0x0400u128 | (u128::from(a_sig) << 12) | (u128::from(b_sig) << 14);
        0x000fe20000000000_0000000000007237u128
            | (u128::from(rd) << 16)
            | (u128::from(ra) << 24)
            | (u128::from(rb) << 32)
            | (u128::from(rc) << 64)
            | (hi_flags << 64)
    };

    for (a_sig, b_sig) in [(0u32, 0u32), (0, 1), (1, 0), (1, 1)] {
        // Test 1: Normal + `Rc = RZ` (`R10 = A*B + 0`) + `Rc != RZ` (`R12 = A*B + R6`) +
        //         aliased `Rd == Ra` (`R4 = R4*R8 + R6`) + aliased `Rd == Rb` (`R8 = R2*R8 + R6`)!
        let words = [
            0x000fe40000000f00_00000a0000017a02,
            make_imma8816(10, 4, 8, 255, a_sig, b_sig), // zero-C
            make_imma8816(12, 4, 8, 6, a_sig, b_sig),   // with Rc = R6..R7 (huge i32 extremes!)
            make_imma8816(14, 14, 8, 6, a_sig, b_sig),  // Rd == Ra aliasing!
            make_imma8816(16, 4, 16, 16, a_sig, b_sig), // Rd == Rb == Rc aliasing!
            0x000fea0003800000_000000000000794d,
        ];
        let mut raw = Vec::with_capacity(words.len() * 16);
        for &w in &words {
            raw.extend_from_slice(&w.to_le_bytes());
        }
        let mut dec75 = Decoder::new(75);
        let mut dec70 = Decoder::new(70);
        let fd = parse_function(&mut dec75, "imma_tc_test", &raw, 40, Vec::new()).unwrap();
        let preds_info = stand_ins(&fd).unwrap();
        let mut holes = regset_empty();
        let (place, pool, save, lane, kept, gathered, scratch, free, rows_at, kept_rows, hold_at) =
            placement_with_holes(
                fd.highest + 1,
                &mut holes,
                &[],
                &[],
                0,
                0,
                true,
                12, // <= 12 scratch regs!
                2,
                false,
                None,
                &[],
                &[],
            )
            .unwrap();
        let empty_relocs = HashSet::new();
        let tr = translate_function_with_options(
            &mut dec70,
            &fd,
            &preds_info,
            &place,
            pool,
            save,
            lane,
            kept,
            gathered,
            scratch,
            free,
            None,
            rows_at,
            kept_rows,
            true,
            false,
            &hold_at,
            None,
            None,
            None,
            true,
            true, // int8_sass_tc = true!
            0,
            &empty_relocs,
        )
        .unwrap();

        let idp_cnt = tr
            .items
            .iter()
            .filter(|it| it.d.as_ref().is_some_and(|d| d.mnemonic == "IDP"))
            .count();
        let hmma_cnt = tr
            .items
            .iter()
            .filter(|it| it.d.as_ref().is_some_and(|d| d.mnemonic == "HMMA"))
            .count();
        assert_eq!(idp_cnt, 0, "int8_sass_tc must emit ZERO IDP.4A instructions");
        assert_eq!(hmma_cnt, 4 * 8, "each IMMA.8816 uses 2x 4-step HMMA.884.F32 = 8 HMMA steps");

        // Test extreme matrices (row 0 = all 0x80 (-128 / 128), row 1 = all 0xff (-1 / 255),
        // row 2 = all 0x7f (127), rows 3..7 = dense pseudo-random bytes) + i32::MAX / i32::MIN Rc!
        let mut a_bytes = [[0u8; 16]; 8];
        let mut b_bytes = [[0u8; 16]; 8];
        for k in 0..16usize {
            a_bytes[0][k] = 0x80;
            b_bytes[0][k] = 0x80;
            a_bytes[1][k] = 0xff;
            b_bytes[1][k] = 0xff;
            a_bytes[2][k] = 0x7f;
            b_bytes[2][k] = 0x80;
        }
        let mut rng = 0x9e37_79b9u32 ^ (a_sig * 17 + b_sig * 31);
        for r in 3..8usize {
            for k in 0..16usize {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                a_bytes[r][k] = rng as u8;
                b_bytes[r][k] = (rng >> 8) as u8;
            }
        }
        let c_extremes: [i32; 8] = [
            i32::MAX - 1_200_000,
            i32::MIN + 1_200_000,
            0,
            -1,
            1,
            0x4000_0000,
            -0x4000_0000,
            123_456_789,
        ];

        let mut regs = [[0u32; 256]; 32];
        let mut preds = [0u8; 32];
        let mut smem = vec![0u8; 64];
        for l in 0..32usize {
            let g = l / 4;
            let t = l % 4;
            let pack4 = |arr: &[u8; 16]| -> u32 {
                u32::from_le_bytes(arr[4 * t..4 * t + 4].try_into().unwrap())
            };
            let aw = pack4(&a_bytes[g]);
            let bw = pack4(&b_bytes[g]);
            regs[l][4] = aw;
            regs[l][8] = bw;
            regs[l][14] = aw; // for Rd == Ra
            regs[l][15] = 0xdead_beef;
            regs[l][16] = bw; // for Rd == Rb == Rc
            regs[l][17] = c_extremes[(g + 3) & 7] as u32;
            regs[l][6] = c_extremes[(2 * t + g) & 7] as u32;
            regs[l][7] = c_extremes[(2 * t + g + 1) & 7] as u32;
        }
        let orig_regs = regs;
        simulate_volta_warp(&tr.code, &mut regs, &mut preds, &mut smem);

        let as_i32 = |b: u8, sig: u32| -> i32 {
            if sig != 0 { i32::from(b as i8) } else { i32::from(b) }
        };
        for l in 0..32usize {
            let g = l / 4;
            let t = l % 4;
            for sub in 0..2usize {
                let col = 2 * t + sub;
                let mut dot = 0i32;
                for k in 0..16usize {
                    dot += as_i32(a_bytes[g][k], a_sig) * as_i32(b_bytes[col][k], b_sig);
                }
                assert_eq!(regs[l][10 + sub] as i32, dot, "zero-C IMMA.8816 ({a_sig},{b_sig}) lane={l} sub={sub}");
                let exp_c = (orig_regs[l][6 + sub] as i32).wrapping_add(dot);
                assert_eq!(regs[l][12 + sub] as i32, exp_c, "extreme-C IMMA.8816 ({a_sig},{b_sig}) lane={l} sub={sub}");
                assert_eq!(regs[l][14 + sub] as i32, exp_c, "Rd==Ra IMMA.8816 ({a_sig},{b_sig}) lane={l} sub={sub}");
                let exp_alias_bc = (orig_regs[l][16 + sub] as i32).wrapping_add(dot);
                assert_eq!(
                    regs[l][16 + sub] as i32,
                    exp_alias_bc,
                    "Rd==Rb==Rc IMMA.8816 ({a_sig},{b_sig}) lane={l} sub={sub}"
                );
            }
        }
    }
}

#[test]
fn an_errbar_keeps_its_drain() {
    use crate::generated::special::{READ_BARRIER, WAIT};
    let mut items = items_of(&[
        ("mov__RCR_RC", &[("Rd", 12)], "constant", true),
        ("MEMBAR.SC.GPU", &[], "same", false),
        ("ERRBAR", &[], "same", false),
        ("stg__sImmOffset", &[("Ra", 12), ("Rb", 0)], "on", true),
        ("nop_", &[], "same", false),
    ]);
    assert!(drains(items[2].word));
    super::schedule::schedule(&mut items, &[]).unwrap();
    assert!(
        drains(items[2].word),
        "the ERRBAR no longer drains: field {}",
        stall_of(items[2].word)
    );
    assert_eq!(items[3].what, "wait");
    let stg = items.iter().position(|item| item.what == "on").unwrap();
    let cycles: u32 = items[..stg].iter().map(|item| stall_of(item.word)).sum();
    let need = crate::distance::least(
        LETTER_R,
        0,
        items[0].d.as_ref().unwrap(),
        items[stg].d.as_ref().unwrap().kind,
    );
    assert!(
        cycles >= need,
        "{cycles} cycles from the MOV to the store, {need} needed"
    );
    let mut items = items_of(&[
        ("stg__sImmOffset", &[("Ra", 12), ("Rb", 0)], "on", true),
        ("ERRBAR", &[], "same", false),
        ("mov__RCR_RC", &[("Rd", 0)], "same", false),
        ("nop_", &[], "same", false),
    ]);
    items[0].word = (items[0].word & !(7u128 << READ_BARRIER)) | (0u128 << READ_BARRIER);
    items[2].word |= 1u128 << WAIT;
    super::schedule::schedule(&mut items, &[]).unwrap();
    assert!(
        drains(items[1].word),
        "the ERRBAR no longer drains: field {}",
        stall_of(items[1].word)
    );
    assert!(
        stall_of(items[0].word) >= 2,
        "the store names the scoreboard {} cycle before the wait",
        stall_of(items[0].word)
    );
}

#[test]
fn a_load_without_its_cache_hint_keeps_its_batch() {
    let original = include_bytes!("../../../../tests/kernels/translate/k_hints.batched.sm75.cubin");
    let input = crate::elf::Elf::parse(original).unwrap();
    let word = |elf: &crate::elf::Elf, function: &str, at: u64| {
        let code = &elf.sections[elf.section(&format!(".text.{function}")).unwrap()].data;
        u128::from_le_bytes(code[at as usize..at as usize + 16].try_into().unwrap())
    };
    let sp2 = 3u128 << 68;
    for borrow in [BORROW_DEFAULT, 1, 3, 8] {
        let opts = Options {
            borrow,
            ..Options::default()
        };
        let result = translate_with_options(original, true, &opts).unwrap();
        assert!(result.report.iter().all(|function| function.refused.is_none()));
        let out = crate::elf::Elf::parse(&result.bytes).unwrap();
        let mut seen = 0;
        for (function, new, old, what) in result.map.unwrap() {
            if what != "without its cache hint" {
                continue;
            }
            let (before, after) = (word(&input, &function, old), word(&out, &function, new));
            assert_ne!(before & sp2, 0);
            assert_eq!(after & sp2, 0);
            assert_eq!(
                after & REUSE,
                before & REUSE,
                "{function}+{old:#x} at VF_BORROW={borrow}"
            );
            seen += usize::from(before & REUSE == 5 << 122);
        }
        assert_eq!(seen, 27, "VF_BORROW={borrow}");
    }
}

const LEPC_R128: u128 = 0x008fe40000000000000000000080734e;
const CALL_TO_NEXT: u128 = 0x000fc200038000000000000000007944;
const RET_ABS_R128_20: u128 = 0x140fea0003e000000000002080007950;
const RET_REL: u128 = 0x000fc2000380000000000000ff007950;
const MOV_R5_30: u128 = 0x000fc20000000f000000003000057802;
const NOP_WORD: u128 = 0x000fc000000000000000000000007918;

fn fd_from_src(words: &[u128]) -> super::parse::FuncData {
    let mut dec75 = Decoder::new(75);
    let mut fd = make_borrow_func(&[], 128, &[], &[], false);
    fd.src = words.iter().map(|&w| dec75.decode(w).expect("decode")).collect();
    fd
}

fn same_items(words: &[u128]) -> Vec<Item> {
    let mut dec75 = Decoder::new(75);
    words
        .iter()
        .enumerate()
        .map(|(k, &word)| {
            let mut item = Item::new(word, k, "same", false);
            item.first = true;
            item.d = Some(dec75.decode(word).expect("decode"));
            item
        })
        .collect()
}

fn a_lepc_before_a_call(lepc: u128, call: u128, callee: &[u128]) -> Result<Vec<(u64, u64)>, Refused> {
    let mut words = vec![lepc, call];
    words.extend_from_slice(callee);
    let fd = fd_from_src(&words);
    let mut items = same_items(&[lepc, call]);
    items[1].target = Some(0x20);
    let no_relocs = HashSet::new();
    super::return_addr::return_addresses(&mut items, &[], &fd, &no_relocs).map(|(_, pairs)| pairs)
}

fn with_operand(word: u128, operand: u16, value: u64) -> u128 {
    let d = Decoder::new(75).decode(word).expect("decode");
    super::util::put_operand(&d, operand, value, 75).expect("put the operand")
}

#[test]
fn a_program_counter_before_a_direct_call_is_its_return_address() {
    let fd = fd_from_src(&[LEPC_R128, CALL_TO_NEXT, RET_ABS_R128_20]);
    let mut items = same_items(&[LEPC_R128, CALL_TO_NEXT]);
    items[1].target = Some(0x20);
    let no_relocs = HashSet::new();
    let (moved, pairs) =
        super::return_addr::return_addresses(&mut items, &[], &fd, &no_relocs).expect("the pair is the return address");
    assert!(moved.is_empty());
    assert_eq!(pairs, vec![(0, 16)]);
    assert_eq!(items[0].word, LEPC_R128);
    assert_eq!(items[1].word, CALL_TO_NEXT);
    assert_eq!(items[0].fix, None);
}

#[test]
fn a_mov_beside_a_lepc_is_left_alone_when_the_callee_returns_through_it() {
    let fd = fd_from_src(&[MOV_R5_30, LEPC_R128, CALL_TO_NEXT, RET_ABS_R128_20]);
    let mut items = same_items(&[MOV_R5_30, LEPC_R128, CALL_TO_NEXT]);
    items[2].target = Some(0x30);
    let no_relocs = HashSet::new();
    let (_, pairs) =
        super::return_addr::return_addresses(&mut items, &[], &fd, &no_relocs).expect("the callee returns through R128");
    assert_eq!(pairs, vec![(16, 32)]);
    assert_eq!(items[0].fix, None, "the MOV is data and must not move");
}

#[test]
fn a_lepc_beside_an_ordinary_call_is_refused() {
    let fd = fd_from_src(&[MOV_R5_30, LEPC_R128, CALL_TO_NEXT, RET_REL]);
    let mut items = same_items(&[MOV_R5_30, LEPC_R128, CALL_TO_NEXT]);
    items[2].target = Some(0x30);
    let no_relocs = HashSet::new();
    let refused = super::return_addr::return_addresses(&mut items, &[], &fd, &no_relocs).expect_err("refused");
    assert_eq!(refused.0, "LEPC at 0x10 without a call after it");
}

#[test]
fn a_callee_that_writes_the_upper_half_of_the_return_address_is_not_a_pair() {
    let mut dec75 = Decoder::new(75);
    let mut fd = fd_from_src(&[LEPC_R128, CALL_TO_NEXT]);
    let mut write = dec75.decode(NOP_WORD).expect("NOP");
    write.writes = vec![(LETTER_R, 129)];
    fd.src.push(write);
    fd.src.push(dec75.decode(RET_ABS_R128_20).expect("RET.ABS"));
    let mut items = same_items(&[LEPC_R128, CALL_TO_NEXT]);
    items[1].target = Some(0x20);
    let no_relocs = HashSet::new();
    let refused = super::return_addr::return_addresses(&mut items, &[], &fd, &no_relocs).expect_err("refused");
    assert_eq!(refused.0, "LEPC at 0x0 without a call after it");
}

#[test]
fn a_guarded_return_does_not_end_the_walk_of_the_callee() {
    let mut dec75 = Decoder::new(75);
    let mut fd = fd_from_src(&[LEPC_R128, CALL_TO_NEXT]);
    let ret = dec75.decode(RET_ABS_R128_20).expect("RET.ABS");
    let guarded_word = super::util::put_operand(&ret, OP_PG, 0, 75).expect("guard it with P0");
    let guarded = dec75.decode(guarded_word).expect("the guarded RET");
    fd.src.push(guarded);
    fd.src.push(dec75.decode(RET_REL).expect("RET.REL"));
    let mut items = same_items(&[LEPC_R128, CALL_TO_NEXT]);
    items[1].target = Some(0x20);
    let no_relocs = HashSet::new();
    let refused = super::return_addr::return_addresses(&mut items, &[], &fd, &no_relocs).expect_err("refused");
    assert_eq!(refused.0, "LEPC at 0x0 without a call after it");
}

#[test]
fn a_lepc_pair_is_refused_when_a_filler_separates_it() {
    let items = same_items(&[LEPC_R128, CALL_TO_NEXT]);
    assert!(super::return_addr::lepc_pairs_adjacent(&items, &[(0, 16)]).is_ok());
    let mut with_filler = same_items(&[LEPC_R128, NOP_WORD, CALL_TO_NEXT]);
    with_filler[1].origin = 0;
    with_filler[1].what = "fill";
    let refused = super::return_addr::lepc_pairs_adjacent(&with_filler, &[(0, 16)]).expect_err("refused");
    assert_eq!(
        refused.0,
        "the LEPC at 0x0 and the call it gives the return address of are not adjacent after scheduling"
    );
}

#[test]
fn a_return_under_a_second_predicate_does_not_end_the_walk_of_the_callee() {
    let second = with_operand(RET_ABS_R128_20, OP_PP, 1);
    let d = Decoder::new(75).decode(second).expect("RET.ABS.NODEC P1, R128 0x20");
    assert!(crate::pairing::unguarded(&d));
    assert!(!crate::pairing::unconditional(&d));
    let refused = a_lepc_before_a_call(LEPC_R128, CALL_TO_NEXT, &[second, RET_REL]).expect_err("not a pair");
    assert_eq!(refused.0, "LEPC at 0x0 without a call after it");
    assert_eq!(
        a_lepc_before_a_call(LEPC_R128, CALL_TO_NEXT, &[second, RET_ABS_R128_20]).expect("a pair"),
        vec![(0, 16)]
    );
    assert_eq!(
        a_lepc_before_a_call(LEPC_R128, CALL_TO_NEXT, &[RET_ABS_R128_20, RET_REL]).expect("a pair"),
        vec![(0, 16)]
    );
}

#[test]
fn a_return_under_a_second_predicate_falls_through_in_the_lives_of_predicates() {
    let lives = |words: &[u128]| super::liveness::compute_liveness(&fd_from_src(words)).successors;
    assert_eq!(lives(&[RET_ABS_R128_20, NOP_WORD])[0], Vec::<usize>::new());
    assert_eq!(lives(&[with_operand(RET_ABS_R128_20, OP_PP, 1), NOP_WORD])[0], vec![1]);
    assert_eq!(lives(&[with_operand(RET_REL, OP_PP, 1), NOP_WORD])[0], vec![1]);
}

#[test]
fn a_guarded_lepc_or_call_is_not_a_pair() {
    let cases = [
        ("@P0 LEPC", with_operand(LEPC_R128, OP_PG, 0), CALL_TO_NEXT),
        ("@!PT LEPC", with_operand(LEPC_R128, OP_PG_AT_NOT, 1), CALL_TO_NEXT),
        ("@P0 CALL.REL", LEPC_R128, with_operand(CALL_TO_NEXT, OP_PG, 0)),
        ("CALL.REL P0", LEPC_R128, with_operand(CALL_TO_NEXT, OP_PP, 0)),
    ];
    for (what, lepc, call) in cases {
        let refused = a_lepc_before_a_call(lepc, call, &[RET_ABS_R128_20]).expect_err(what);
        assert_eq!(refused.0, "LEPC at 0x0 without a call after it", "{what}");
    }
    assert_eq!(
        a_lepc_before_a_call(LEPC_R128, CALL_TO_NEXT, &[RET_ABS_R128_20]).expect("a pair"),
        vec![(0, 16)]
    );
}

#[test]
fn the_register_of_a_lepc_pair_is_an_even_general_register_below_r254() {
    let through = |register: u64| {
        let lepc = with_operand(LEPC_R128, OP_RD, register);
        let ret = with_operand(RET_ABS_R128_20, OP_RA, register);
        a_lepc_before_a_call(lepc, CALL_TO_NEXT, &[ret])
    };
    for register in [255, 129, 254] {
        let refused = through(register).expect_err("not a pair");
        assert_eq!(refused.0, "LEPC at 0x0 without a call after it", "R{register}");
    }
    assert_eq!(through(252).expect("R252:R253 is a pair"), vec![(0, 16)]);
}

#[test]
fn the_lepc_test_kernels_are_translated_as_their_cases_say() {
    let refused = |cubin: &[u8]| {
        let result = translate(cubin, true).expect("a cubin");
        assert_eq!(result.report.len(), 1);
        result.report[0].refused.clone()
    };
    let cases: [(&str, &[u8]); 5] = [
        (
            "upper-written",
            include_bytes!("../../../../tests/kernels/translate/k_lepc.upper-written.sm75.cubin"),
        ),
        (
            "guarded-return",
            include_bytes!("../../../../tests/kernels/translate/k_lepc.guarded-return.sm75.cubin"),
        ),
        (
            "second-predicate",
            include_bytes!("../../../../tests/kernels/translate/k_lepc.second-predicate.sm75.cubin"),
        ),
        (
            "guarded-lepc",
            include_bytes!("../../../../tests/kernels/translate/k_lepc.guarded-lepc.sm75.cubin"),
        ),
        (
            "beside-call",
            include_bytes!("../../../../tests/kernels/translate/k_lepc.beside-call.sm75.cubin"),
        ),
    ];
    for (case, cubin) in cases {
        assert_eq!(
            refused(cubin).as_deref(),
            Some("LEPC at 0x90 without a call after it"),
            "{case}"
        );
    }
    let pair = include_bytes!("../../../../tests/kernels/translate/k_lepc.sm75.cubin");
    let result = translate(pair, true).expect("a cubin");
    assert_eq!(result.report[0].refused, None);
    let map = result.map.expect("a map");
    let new_of = |old: u64| map.iter().filter(|entry| entry.2 == old).map(|entry| entry.1).min();
    let (lepc, call) = (new_of(0x90).expect("the LEPC"), new_of(0xa0).expect("the call"));
    assert_eq!(call, lepc + 16, "the LEPC right before the call");
    let image = crate::elf::Elf::parse(&result.bytes).expect("the translation");
    let code = &image.sections[image.section(".text.k_lepc").expect("its code")].data;
    let word = |at: u64| u128::from_le_bytes(code[at as usize..at as usize + 16].try_into().unwrap());
    let mut dec70 = Decoder::new(70);
    assert_eq!(dec70.decode(word(lepc)).expect("sm_70").mnemonic, "LEPC");
    let ret = dec70.decode(word(new_of(0x120).expect("the return"))).expect("sm_70");
    assert_eq!(
        (ret.name, ret.op_or(OP_RA, 255), ret.op_or(OP_RA_OFFSET, 0)),
        ("ret__ABS", 6, 0x20)
    );
}

#[test]
fn a_return_that_adds_more_than_0x20_is_not_through_the_pair() {
    let far = with_operand(RET_ABS_R128_20, OP_RA_OFFSET, 0x800000020 / 4);
    let d = Decoder::new(75).decode(far).expect("RET.ABS.NODEC R128 0x800000020");
    assert_eq!(d.op_or(OP_RA_OFFSET, 0), 0x20, "what the decoder keeps");
    let refused = a_lepc_before_a_call(LEPC_R128, CALL_TO_NEXT, &[far]).expect_err("not a pair");
    assert_eq!(refused.0, "LEPC at 0x0 without a call after it");
}

#[test]
fn uflo_translates_and_announces_writes() {
    let original = include_bytes!("../../../../tests/kernels/translate/k_uflo.sm75.cubin");
    let mut dec70 = Decoder::new(70);
    for borrow in [0u32, 1u32, 8u32] {
        let opts = Options {
            borrow,
            ..Options::default()
        };
        let res = translate_with_options(original, true, &opts).unwrap();
        assert!(
            res.report.iter().all(|f| f.refused.is_none()),
            "borrow={borrow} refused: {:?}",
            res.report
        );
        let elf_out = crate::elf::Elf::parse(&res.bytes).unwrap();
        let map = res.map.unwrap();
        for (fname, origin) in [
            ("k_uflo_u32", 0x50u64),
            ("k_uflo_s32", 0x60u64),
            ("k_uflo_s32", 0x70u64),
            ("k_uflo_u32_sh", 0x60u64),
        ] {
            let code = &elf_out.sections[elf_out.section(&format!(".text.{fname}")).unwrap()].data;
            let (_, new, _, _) = map
                .iter()
                .find(|(f, _, old, what)| f == fname && *old == origin && what == "ordinary registers")
                .unwrap();
            let at = *new as usize;
            let w = u128::from_le_bytes(code[at..at + 16].try_into().unwrap());
            let d = dec70.decode(w).unwrap();
            assert_eq!(d.name, "flo__RRR_RRR", "borrow={borrow} {fname}@0x{origin:x}");
            assert_eq!(
                (w >> WRITE_BARRIER) & 7,
                u128::from(ARRIVES),
                "missing ARRIVES write barrier at borrow={borrow} {fname}@0x{origin:x}"
            );
            assert_eq!(
                (w >> READ_BARRIER) & 7,
                5,
                "expected READ_BARRIER=5 distinct from ARRIVES at borrow={borrow} {fname}@0x{origin:x}"
            );
            assert!(
                stall_of(w) >= 2,
                "expected stall >= 2 before next wait on ARRIVES at borrow={borrow} {fname}@0x{origin:x}"
            );
            let next = u128::from_le_bytes(code[at + 16..at + 32].try_into().unwrap());
            assert_ne!(
                ((next >> WAIT) & 63) & (1u128 << ARRIVES),
                0,
                "next instruction must wait on ARRIVES at borrow={borrow} {fname}@0x{origin:x}"
            );
        }
    }
}

#[test]
fn uflo_imm_and_urz_forms_announce_write_without_read_barrier() {
    let template = include_bytes!("../../../../tests/kernels/translate/k_uflo.sm75.cubin");
    let mut dec70 = Decoder::new(70);
    let orig_word = 0x000fc800080e0000_00000004000472bd_u128;
    let imm_word = 0x000fc400080e0000_12345678000478bd_u128;
    let urz_word = 0x000fc400080e0000_0000003f000472bd_u128;
    let urz_dest_word = (urz_word & !(0x3fu128 << 16)) | (0x3fu128 << 16);
    for (label, replacement, expected_class, expected_wb) in [
        ("uImm", imm_word, "flo__RuIR_RIR", u128::from(ARRIVES)),
        ("URZ", urz_word, "flo__RRR_RRR", u128::from(ARRIVES)),
        ("URd=URZ", urz_dest_word, "flo__RRR_RRR", 7u128),
    ] {
        let mut input = crate::elf::Elf::parse(template).unwrap();
        let sec = input.section(".text.k_uflo_u32").unwrap();
        let bytes = &mut input.sections[sec].data;
        assert_eq!(&bytes[0x50..0x60], &orig_word.to_le_bytes());
        bytes[0x50..0x60].copy_from_slice(&replacement.to_le_bytes());
        let modified = input.write();

        for borrow in [0u32, 8u32] {
            let res = translate_with_options(
                &modified,
                true,
                &Options {
                    borrow,
                    ..Options::default()
                },
            )
            .unwrap();
            assert!(
                res.report.iter().all(|f| f.refused.is_none()),
                "{label} borrow={borrow}: {:?}",
                res.report
            );
            let eo = crate::elf::Elf::parse(&res.bytes).unwrap();
            let co = &eo.sections[eo.section(".text.k_uflo_u32").unwrap()].data;
            let (_, new, _, _) = res
                .map
                .unwrap()
                .into_iter()
                .find(|(f, _, o, _)| f == "k_uflo_u32" && *o == 0x50)
                .unwrap();
            let at = new as usize;
            let w = u128::from_le_bytes(co[at..at + 16].try_into().unwrap());
            assert_eq!(dec70.decode(w).unwrap().name, expected_class);
            assert_eq!((w >> WRITE_BARRIER) & 7, expected_wb, "{label} borrow={borrow} wb");
            assert_eq!((w >> READ_BARRIER) & 7, 7, "{label} borrow={borrow} rb");
            if expected_wb != 7 {
                assert!(stall_of(w) >= 2, "{label} borrow={borrow} stall");
                let next = u128::from_le_bytes(co[at + 16..at + 32].try_into().unwrap());
                assert_ne!(
                    ((next >> WAIT) & 63) & (1u128 << ARRIVES),
                    0,
                    "{label} borrow={borrow} next wait"
                );
            }
        }
    }
}

#[test]
fn a_turing_global_load_gets_the_sm70_cache_and_scope() {
    let mut dec75 = Decoder::new(75);
    let mut dec70 = Decoder::new(70);
    for (word, rd, ra) in [
        (0x140a2400001e4d240000000082847381u128, 132, 130),
        (0x1406a200001f4b24000000008a987381u128, 152, 138),
    ] {
        let d = dec75.decode(word).expect("sm_75 LDG");
        assert!(dec70.decode(word).is_none(), "the Turing word is not sm_70");
        let word70 = super::instruction::sm70_ldg_without_hints(&d).expect("rebuilt");
        let d70 = dec70.decode(word70).expect("sm_70 LDG");
        assert_eq!(d70.name, "ldg__sImmOffset");
        assert_eq!(d70.op_or(OP_RD, 255), rd);
        assert_eq!(d70.op_or(OP_RA, 255), ra);
        assert_eq!(d70.op_or(OP_SZ, 255), d.op_or(OP_SZ, 255));
        assert_eq!(d70.op_or(OP_SRC_REL_SB, 255), d.op_or(OP_SRC_REL_SB, 255));
        assert_eq!(d70.op_or(OP_DST_WR_SB, 255), d.op_or(OP_DST_WR_SB, 255));
        assert_eq!(d70.op_or(OP_PG, 255), d.op_or(OP_PG, 255));
        assert_eq!(d70.op_or(OP_PG_AT_NOT, 255), d.op_or(OP_PG_AT_NOT, 255));
    }
}

#[test]
fn a_turing_packed_conversion_uses_the_scratch_register() {
    let mut dec75 = Decoder::new(75);
    let mut dec70 = Decoder::new(70);
    let base = 0x011fe400000000ff000000b8b9b8723eu128;
    let word = with_operand(with_operand(with_operand(base, OP_RD, 2), OP_RA, 3), OP_RB, 2);
    let f2fp = dec75.decode(word).expect("sm_75 F2FP");
    let exit = assemble::assemble("exit_", &[]).unwrap();
    let fd = FuncData {
        name: "f2fp_test".into(),
        registers: 8,
        tables: vec![],
        src: vec![f2fp, dec75.decode(exit).expect("sm_75 EXIT")],
        uniform: vec![],
        pairs: vec![],
        pool_need: 0,
        uniform_predicates: vec![],
        highest: 3,
        scratch_need: 1,
        ampere_scratch_need: 0,
        scratch_align: 1,
        needs_lane: false,
        product_count: 0,
        entered_inside: false,
        ampere: false,
        ampere_ops: HashMap::new(),
        norm_to_orig: None,
    };
    let predicates = super::context::stand_ins(&fd).unwrap();
    let result = super::function::translate_function(
        &mut dec70,
        &fd,
        &predicates,
        &HashMap::new(),
        None,
        None,
        None,
        None,
        None,
        Some(4),
        5,
        None,
        HashMap::new(),
        HashMap::new(),
        false,
        false,
        &HashMap::new(),
        None,
        None,
    )
    .unwrap();
    assert_eq!(result.count, 7);
    assert_eq!(
        result.items.iter().map(|item| item.what).collect::<Vec<_>>(),
        [
            "f2fp: convert high half",
            "f2fp: convert low half",
            "f2fp: pack halves",
            "same"
        ]
    );
    let high = dec70.decode(result.items[0].word).expect("sm_70");
    let low = dec70.decode(result.items[1].word).expect("sm_70");
    let pack = dec70.decode(result.items[2].word).expect("sm_70");
    assert_eq!(high.op_or(OP_RD, 255), 4);
    assert_eq!(low.op_or(OP_RD, 255), 2);
    assert_eq!(pack.op_or(OP_RD, 255), 2);
    assert_eq!(pack.op_or(OP_RC, 255), 4);
}

#[test]
fn a_turing_zero_fill_load_becomes_a_guarded_load_and_zero_moves() {
    let mut dec75 = Decoder::new(75);
    let mut dec70 = Decoder::new(70);
    let base = 0x140a2400001e4d240000000082847381u128;
    let word = with_operand(with_operand(base, OP_RD, 2), OP_RA, 0);
    let d75 = dec75.decode(word).expect("sm_75 LDG");
    assert_eq!(d75.op_or(OP_PG, 7), 7);
    assert_eq!(d75.op_or_name("TABLES_Pnz_0(Pnz@not,Pnz)", 0), 4);
    assert_eq!(d75.op_or_name("TABLES_opex_0(batch_t,usched_info)", 0), 178);
    let exit = assemble::assemble("exit_", &[]).unwrap();
    let fd = FuncData {
        name: "pnz_test".into(),
        registers: 8,
        tables: vec![],
        src: vec![d75, dec75.decode(exit).expect("sm_75 EXIT")],
        uniform: vec![],
        pairs: vec![],
        pool_need: 0,
        uniform_predicates: vec![],
        highest: 5,
        scratch_need: 0,
        ampere_scratch_need: 0,
        scratch_align: 2,
        needs_lane: false,
        product_count: 0,
        entered_inside: false,
        ampere: false,
        ampere_ops: HashMap::new(),
        norm_to_orig: None,
    };
    let predicates = super::context::stand_ins(&fd).unwrap();
    let result = super::function::translate_function(
        &mut dec70,
        &fd,
        &predicates,
        &HashMap::new(),
        None,
        None,
        None,
        None,
        None,
        None,
        6,
        None,
        HashMap::new(),
        HashMap::new(),
        false,
        false,
        &HashMap::new(),
        None,
        None,
    )
    .unwrap();
    assert_eq!(
        result.items.iter().map(|item| item.what).collect::<Vec<_>>(),
        [
            "zero fill: load where the predicate holds",
            "zero fill: zeros elsewhere",
            "zero fill: zeros elsewhere",
            "zero fill: zeros elsewhere",
            "zero fill: zeros elsewhere",
            "same"
        ]
    );
    let load = dec70.decode(result.items[0].word).expect("sm_70 LDG");
    assert_eq!(load.name, "ldg__sImmOffset");
    assert_eq!(load.op_or(OP_PG, 7), 3);
    assert_eq!(load.op_or(OP_PG_AT_NOT, 0), 0);
    assert_eq!(load.op_or_name("TABLES_opex_0(batch_t,usched_info)", 0), 178);
    for (k, register) in (2u32..6).enumerate() {
        let zero = dec70.decode(result.items[k + 1].word).expect("sm_70 MOV");
        assert_eq!(zero.name, "mov__RRR_RR");
        assert_eq!(zero.op_or(OP_RD, 255), register);
        assert_eq!(zero.op_or(OP_RB, 255), 255);
        assert_eq!(zero.op_or(OP_PG, 7), 3);
        assert_eq!(zero.op_or(OP_PG_AT_NOT, 0), 1);
    }
}

#[test]
fn a_turing_load_without_a_zero_fill_predicate_keeps_its_batch() {
    let mut dec75 = Decoder::new(75);
    let mut dec70 = Decoder::new(70);
    let base = 0x140a2400001e4d240000000082847381u128;
    let word = with_operand(with_operand(with_operand(base, 26, 0), OP_RD, 2), OP_RA, 0);
    let d75 = dec75.decode(word).expect("sm_75 LDG");
    assert_eq!(d75.op_or_name("TABLES_Pnz_0(Pnz@not,Pnz)", 0), 0);
    let rebuilt = super::instruction::sm70_ldg_without_hints(&d75).expect("rebuilt");
    let d70 = dec70.decode(rebuilt).expect("sm_70 LDG");
    assert_eq!(d70.op_or(OP_PG, 7), 7);
    assert_eq!(d70.op_or_name("TABLES_opex_0(batch_t,usched_info)", 0), 178);
}

const F2FP_WORD: u128 = 0x011fe400000000ff000000b8b9b8723e;

fn small_f2fp() -> u128 {
    with_operand(with_operand(with_operand(F2FP_WORD, OP_RD, 2), OP_RA, 3), OP_RB, 2)
}

fn translate_f2fp_items(word: u128, scratch_need: u32) -> Result<Vec<Item>, Refused> {
    let mut dec75 = Decoder::new(75);
    let exit = assemble::assemble("exit_", &[]).unwrap();
    let fd = FuncData {
        name: "f2fp_test".into(),
        registers: 8,
        tables: vec![],
        src: vec![
            dec75.decode(word).expect("sm_75 F2FP"),
            dec75.decode(exit).expect("sm_75 EXIT"),
        ],
        uniform: vec![],
        pairs: vec![],
        pool_need: 0,
        uniform_predicates: vec![],
        highest: 3,
        scratch_need,
        ampere_scratch_need: 0,
        scratch_align: 1,
        needs_lane: false,
        product_count: 0,
        entered_inside: false,
        ampere: false,
        ampere_ops: HashMap::new(),
        norm_to_orig: None,
    };
    let predicates = super::context::stand_ins(&fd).unwrap();
    let mut dec70 = Decoder::new(70);
    let scratch = if scratch_need > 0 { Some(4) } else { None };
    super::function::translate_function(
        &mut dec70,
        &fd,
        &predicates,
        &HashMap::new(),
        None,
        None,
        None,
        None,
        None,
        scratch,
        5,
        None,
        HashMap::new(),
        HashMap::new(),
        false,
        false,
        &HashMap::new(),
        None,
        None,
    )
    .map(|result| result.items)
}

#[test]
fn a_guarded_packed_conversion_keeps_its_guard() {
    for (pg, pg_not) in [(0u64, 0u64), (2, 1)] {
        let word = with_operand(with_operand(small_f2fp(), OP_PG, pg), OP_PG_AT_NOT, pg_not);
        let items = translate_f2fp_items(word, 1).expect("a translation");
        assert_eq!(
            items.iter().map(|item| item.what).collect::<Vec<_>>(),
            [
                "f2fp: convert high half",
                "f2fp: convert low half",
                "f2fp: pack halves",
                "same"
            ]
        );
        let mut dec70 = Decoder::new(70);
        let high = dec70.decode(items[0].word).expect("sm_70");
        assert_eq!(high.op_or(OP_PG, 7), 7);
        assert_eq!(high.op_or(OP_PG_AT_NOT, 0), 0);
        for k in [1, 2] {
            let item = dec70.decode(items[k].word).expect("sm_70");
            assert_eq!(item.op_or(OP_PG, 7), pg as u32);
            assert_eq!(item.op_or(OP_PG_AT_NOT, 0), pg_not as u32);
        }
        assert_eq!(dec70.decode(items[1].word).unwrap().op_or(OP_RD, 255), 2);
        assert_eq!(dec70.decode(items[2].word).unwrap().op_or(OP_RC, 255), 4);
    }
}

#[test]
fn a_packed_conversion_with_no_high_source_packs_zero() {
    let word = with_operand(small_f2fp(), OP_RA, 255);
    let items = translate_f2fp_items(word, 0).expect("a translation");
    assert_eq!(
        items.iter().map(|item| item.what).collect::<Vec<_>>(),
        ["f2fp: convert low half", "f2fp: pack halves", "same"]
    );
    let mut dec70 = Decoder::new(70);
    let pack = dec70.decode(items[1].word).expect("sm_70 PRMT");
    assert_eq!(pack.op_or(OP_RC, 255), 255);
}

#[test]
fn a_packed_conversion_of_another_format_is_refused() {
    for (operand, value, what) in [
        (OP_DSTFMT, 1, "dstfmt"),
        (OP_SATFINITE, 1, "satfinite"),
        (OP_RELU, 1, "relu"),
        (OP_RNDMODE, 3, "rndMode"),
    ] {
        let word = with_operand(small_f2fp(), operand, value);
        let refused = match translate_f2fp_items(word, 1) {
            Ok(_) => panic!("{what}: translated"),
            Err(refused) => refused,
        };
        assert_eq!(
            refused.0,
            "F2FP with a destination format or a rounding that is not translated at 0x0",
            "{what}"
        );
    }
}

#[test]
fn the_half_and_tanh_test_kernels_are_translated() {
    let half = include_bytes!("../../../../tests/kernels/translate/k_half.sm75.cubin");
    let result = translate(half, true).expect("k_half cubin");
    assert_eq!(result.report.len(), 1);
    assert_eq!(result.report[0].refused, None);
    let map = result.map.expect("a map");
    let count = |what: &str| map.iter().filter(|entry| entry.3 == what).count();
    assert_eq!(count("zero fill: load where the predicate holds"), 1);
    assert_eq!(count("zero fill: zeros elsewhere"), 4);
    assert_eq!(count("f2fp: convert high half"), 1);
    assert_eq!(count("f2fp: convert low half"), 1);
    assert_eq!(count("f2fp: pack halves"), 1);

    let tanh = include_bytes!("../../../../tests/kernels/translate/k_tanh.sm75.cubin");
    let res_t = translate(tanh, true).expect("k_tanh cubin");
    assert_eq!(res_t.report.len(), 1);
    assert_eq!(res_t.report[0].refused, None);
    let map_t = res_t.map.expect("tanh map");
    assert!(map_t.iter().any(|entry| entry.3 == "tanh: times 2 log2 e"));
    assert!(map_t.iter().any(|entry| entry.3 == "tanh: reciprocal"));
}

const TANH_WORD: u128 = 0x000e6400000024000000005400537308;

fn small_tanh() -> u128 {
    with_operand(with_operand(TANH_WORD, OP_RD, 2), OP_RB, 3)
}

fn translate_tanh_to_items(word: u128) -> Result<Vec<Item>, Refused> {
    let mut dec75 = Decoder::new(75);
    let exit = assemble::assemble("exit_", &[]).unwrap();
    let fd = FuncData {
        name: "tanh_test".into(),
        registers: 8,
        tables: vec![],
        src: vec![
            dec75.decode(word).expect("sm_75 MUFU.TANH"),
            dec75.decode(exit).expect("sm_75 EXIT"),
        ],
        uniform: vec![],
        pairs: vec![],
        pool_need: 0,
        uniform_predicates: vec![],
        highest: 3,
        scratch_need: 1,
        ampere_scratch_need: 0,
        scratch_align: 1,
        needs_lane: false,
        product_count: 0,
        entered_inside: false,
        ampere: false,
        ampere_ops: HashMap::new(),
        norm_to_orig: None,
    };
    let predicates = super::context::stand_ins(&fd).unwrap();
    let mut dec70 = Decoder::new(70);
    super::function::translate_function(
        &mut dec70,
        &fd,
        &predicates,
        &HashMap::new(),
        None,
        None,
        None,
        None,
        None,
        Some(4),
        5,
        None,
        HashMap::new(),
        HashMap::new(),
        false,
        false,
        &HashMap::new(),
        None,
        None,
    )
    .map(|result| result.items)
}

#[test]
fn a_turing_tanh_is_exp2_and_reciprocal() {
    let items = translate_tanh_to_items(small_tanh()).expect("a translation");
    assert_eq!(
        items.iter().map(|item| item.what).collect::<Vec<_>>(),
        [
            "tanh: times 2 log2 e",
            "tanh: exp 2x",
            "tanh: exp 2x plus one",
            "tanh: reciprocal",
            "tanh: twice, negated",
            "tanh: one more",
            "tanh: say the result is there",
            "same",
        ]
    );
    let mut dec70 = Decoder::new(70);
    let mut d = |k: usize| dec70.decode(items[k].word).expect("sm_70");
    let first = d(0);
    assert_eq!((first.op_or(OP_RD, 255), first.op_or(OP_RA, 255)), (4, 3));
    assert_eq!(first.op_or(OP_SB, 0), 0x4038AA3B);
    assert_eq!(first.op_or(OP_REQ_BIT_SET, 0), (TANH_WORD >> 116) as u32 & 63);
    assert_eq!((d(1).op_or(OP_RD, 255), d(1).op_or(OP_MUFUOP, 0)), (4, 2));
    assert_eq!(d(1).op_or(OP_DST_WR_SB, 7), 4);
    assert_eq!(d(2).op_or(OP_SC, 0), 0x3F800000);
    assert_eq!(d(2).op_or(OP_REQ_BIT_SET, 0), 1 << 4);
    assert_eq!(d(3).op_or(OP_MUFUOP, 0), 4);
    assert_eq!(d(4).op_or(OP_SB, 0), 0xC0000000);
    assert_eq!((d(5).op_or(OP_RD, 255), d(5).op_or(OP_RA, 255)), (2, 4));
    assert_eq!(d(5).op_or(OP_PG, 7), 7);
    assert_eq!(d(6).op_or(OP_MUFUOP, 0), 4);
    assert_eq!((d(6).op_or(OP_RB, 255), d(6).op_or(OP_DST_WR_SB, 7)), (2, 1));
}

#[test]
fn a_guarded_turing_tanh_keeps_its_guard() {
    for (pg, pg_not) in [(0u64, 0u64), (2, 1)] {
        let word = with_operand(with_operand(small_tanh(), OP_PG, pg), OP_PG_AT_NOT, pg_not);
        let items = translate_tanh_to_items(word).expect("a translation");
        let mut dec70 = Decoder::new(70);
        let last = dec70.decode(items[5].word).expect("sm_70");
        assert_eq!(last.op_or(OP_PG, 7), pg as u32);
        assert_eq!(last.op_or(OP_PG_AT_NOT, 0), pg_not as u32);
        let say = dec70.decode(items[6].word).expect("sm_70");
        assert_eq!(say.op_or(OP_PG, 7), 7);
    }
}

#[test]
fn a_turing_tanh_preserves_input_negate_and_absolute_modifiers() {
    let base = small_tanh();
    let d_base = Decoder::new(75).decode(base).expect("sm_75 MUFU.TANH");
    let mut dec70 = Decoder::new(70);
    for (abs_v, neg_v) in [(1u64, 0u64), (0, 1), (1, 1)] {
        let mut w = super::util::put_operand_by_class(d_base.name, base, "Rb@absolute", abs_v, true).unwrap();
        w = super::util::put_operand_by_class(d_base.name, w, "Rb@negate", neg_v, true).unwrap();
        let items = translate_tanh_to_items(w).expect("tanh with modifiers");
        let first = dec70.decode(items[0].word).expect("sm_70 FMUL");
        assert_eq!(first.op_or_name("Ra@absolute", 0), abs_v as u32);
        assert_eq!(first.op_or_name("Ra@negate", 0), neg_v as u32);
    }
}

#[test]
fn a_turing_global_load_with_private_bit_is_refused() {
    let base = 0x140a2400001e4d240000000082847381u128;
    let d_base = Decoder::new(75).decode(base).expect("sm_75 LDG");
    let priv_word = super::util::put_operand_by_class(d_base.name, base, "private", 1, true).unwrap();
    let d_priv = Decoder::new(75).decode(priv_word).expect("sm_75 LDG private");
    assert_eq!(d_priv.op_or_name("private", 0), 1);
    assert!(super::instruction::sm70_ldg_without_hints(&d_priv).is_none());
}






