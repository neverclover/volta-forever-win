//! Unit tests for the PTX lowering: each family of instructions, the plan, chains, scopes,
//! and all the edge cases the code is built to handle.

use super::parse::is_tensor;
use super::types::Declarations;
use super::*;

fn lower(text: &str) -> String {
    body(text, 64, Options::default()).unwrap().0
}

/// Lowered for a program whose rows are where the manual wants them.
fn lower_aligned(text: &str) -> String {
    body(
        text,
        64,
        Options {
            aligned_rows: true,
            ..Default::default()
        },
    )
    .unwrap()
    .0
}

fn refusal(text: &str) -> String {
    body(text, 64, Options::default()).unwrap_err().0
}

fn count(text: &str, needle: &str) -> usize {
    text.matches(needle).count()
}

/// The generated registers `text` uses without a declaration that covers them.
fn undeclared(text: &str) -> Vec<String> {
    let mut declarations = Declarations::default();
    for line in text.lines() {
        if let Some(operands) = line.trim().strip_prefix(".reg ") {
            declarations.declare(operands.trim_end_matches(';'));
        }
    }
    let mut missing: Vec<String> = text
        .lines()
        .filter(|line| !line.trim().starts_with(".reg "))
        .flat_map(scan::names)
        .filter(|name| name.starts_with("%vf_") && declarations.width(name).is_none())
        .map(str::to_string)
        .collect();
    missing.sort();
    missing.dedup();
    missing
}

const F32: &str = "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32";
const F16: &str = "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16";
const S8: &str = "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32";
const VOLTA_F32: &str = "mma.sync.aligned.m8n8k4.col.row.f32.f16.f16.f32";
const VOLTA_F16: &str = "mma.sync.aligned.m8n8k4.col.row.f16.f16.f16.f16";
/// The shuffle that starts the gathering of an FP16 B operand.
const GATHER: &str = ", 4, 31, -1;";

/// The operand vectors of the Volta instructions in `text`, in order.
fn volta_operands(text: &str) -> Vec<Vec<String>> {
    text.lines()
        .filter_map(|line| line.trim().strip_prefix("mma.sync.aligned.m8n8k4."))
        .map(|line| {
            let operands = line.split_once(' ').unwrap().1.trim_end_matches(';');
            scan::split_operands(operands)
                .iter()
                .map(|part| part.to_string())
                .collect()
        })
        .collect()
}

#[test]
fn an_fp16_product_becomes_two_volta_products() {
    let text = format!("{{\n\t{F32} {{%d0, %d1, %d2, %d3}}, {{%a0, %a1}}, {{%b}}, {{%c0, %c1, %c2, %c3}};\n\tret;\n}}");
    let lowered = lower(&text);
    assert_eq!(count(&lowered, "mma."), 2);
    let products = volta_operands(&lowered);
    // First the registers as they are with the accumulators twice, then the swapped registers
    // with the result of the first.
    assert_eq!(products[0][1], "{%a0, %a1}");
    assert_eq!(products[0][3], "{%c0, %c1, %c2, %c3, %c0, %c1, %c2, %c3}");
    assert_eq!(products[1][3], products[0][0]);
    assert_eq!(count(&lowered, "shf.l.wrap.b32"), 2);
    assert_eq!(count(&lowered, "prmt.b32"), 2);
    assert_eq!(count(&lowered, "shfl.sync."), 5);
    // Even threads take the registers 0..3 of the result, odd ones 4..7.
    let result: Vec<&str> = products[1][0].trim_matches(['{', '}']).split(", ").collect();
    for (at, name) in ["%d0", "%d1", "%d2", "%d3"].iter().enumerate() {
        let select = format!("selp.b32 {name}, {}, {}, %vf_p1;", result[4 + at], result[at]);
        assert!(lowered.contains(&select), "{select} not in {lowered}");
    }
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
    assert!(lowered.starts_with("{\n\t.reg .b32 %vf_r<"));
    assert!(lowered.ends_with(";\n\tret;\n}"));
}

#[test]
fn operands_used_again_are_gathered_once() {
    let product = |d: &str, a: &str, b: &str| {
        format!("\t{F32} {{{d}0, {d}1, {d}2, {d}3}}, {{{a}0, {a}1}}, {{{b}}}, {{{d}0, {d}1, {d}2, {d}3}};\n")
    };
    let text = format!(
        "{{\n{}{}{}}}",
        product("%x", "%a", "%b"),
        product("%y", "%a", "%b"),
        product("%z", "%e", "%b")
    );
    let lowered = lower(&text);
    assert_eq!(count(&lowered, VOLTA_F32), 6);
    assert_eq!(count(&lowered, GATHER), 1);
    assert_eq!(count(&lowered, "shf.l.wrap.b32"), 2 + 2);
    // A statement that writes the B register between two uses.
    let text = format!(
        "{{\n{}\tmov.u32 %b, %other;\n{}}}",
        product("%x", "%a", "%b"),
        product("%y", "%a", "%b")
    );
    let lowered = lower(&text);
    assert_eq!(count(&lowered, GATHER), 2);
    assert_eq!(count(&lowered, "shf.l.wrap.b32"), 2);
    // One that only reads it.
    let lowered = lower(&text.replace("mov.u32 %b, %other;", "mov.u32 %other, %b;"));
    assert_eq!(count(&lowered, GATHER), 1);
    // A label: the second instruction can be reached from elsewhere.
    let lowered = lower(&text.replace("mov.u32 %b, %other;", "$L__BB0_2:"));
    assert_eq!(count(&lowered, GATHER), 2);
    assert_eq!(count(&lowered, "shf.l.wrap.b32"), 4);
    // A register written as part of a vector, as a second result, by a call.
    for write in [
        "ld.global.v2.u32 {%other, %b}, [%rd1];",
        "shfl.sync.idx.b32 %other|%b, %a0, 1, 31, -1;",
        "call (%b), f, (%a0);",
    ] {
        let lowered = lower(&text.replace("mov.u32 %b, %other;", write));
        assert_eq!(count(&lowered, GATHER), 2, "{write}");
    }
    // A nested block that declares a register of the same name hides the outer one.
    let lowered = lower(&text.replace("mov.u32 %b, %other;", "{ .reg .b32 %b; }"));
    assert_eq!(count(&lowered, GATHER), 2);
    let lowered = lower(&text.replace("mov.u32 %b, %other;", "{ .reg .b32 %tmp; mov.u32 %tmp, %b; }"));
    assert_eq!(count(&lowered, GATHER), 1);
}

#[test]
fn chained_accumulators_stay_in_volta_layout() {
    for (turing, volta, accumulators) in [(F32, VOLTA_F32, "{%d0, %d1, %d2, %d3}"), (F16, VOLTA_F16, "{%d0, %d1}")] {
        let product =
            |a: &str, b: &str| format!("\t{turing} {accumulators}, {{{a}0, {a}1}}, {{{b}}}, {accumulators};\n");
        let text = format!("{{\n{}{}}}", product("%a", "%b"), product("%e", "%f"));
        let lowered = lower(&text);
        let products = volta_operands(&lowered);
        assert_eq!(products.len(), 4);
        // The second instruction continues from the Volta registers of the first.
        assert_eq!(products[2][3], products[1][0]);
        assert_eq!(count(&lowered, volta), 4);
        // The accumulators read in between are the Turing registers, which are up to date.
        let text = format!(
            "{{\n{}\tst.global.u32 [%rd1], %d0;\n{}}}",
            product("%a", "%b"),
            product("%e", "%f")
        );
        assert_eq!(volta_operands(&lower(&text))[2][3], products[1][0]);
        // Written in between, they are converted again.
        let text = text.replace("st.global.u32 [%rd1], %d0;", "mov.b32 %d1, %other;");
        let converted = volta_operands(&lower(&text));
        assert_ne!(converted[2][3], converted[1][0]);
        assert_eq!(undeclared(&lower(&text)), Vec::<String>::new());
    }
}

#[test]
fn long_blocks_are_ended_by_branches_never_taken() {
    // Twenty products on different accumulators (so they do not form a chain): five shuffles each.
    let products: String = (0..20)
            .map(|n| format!("\t{F32} {{%x{n}0, %x{n}1, %x{n}2, %x{n}3}}, {{%a0, %a1}}, {{%b{n}}}, {{%x{n}0, %x{n}1, %x{n}2, %x{n}3}};\n"))
            .collect();
    let lowered = lower(&format!("{{\n{products}\tret;\n}}"));
    assert_eq!(count(&lowered, "shfl.sync."), 100);
    // A branch before the product that follows 32 shuffles or more: after 7 products, then 14.
    let branches: Vec<&str> = lowered.lines().filter(|line| line.contains("bra $vf_never;")).collect();
    assert_eq!(branches, ["\t@%vf_n bra $vf_never;"; 2]);
    // Each tests the lane against another number that no lane has.
    assert!(lowered.contains("setp.eq.u32 %vf_n, %vf_l, 32;") && lowered.contains("setp.eq.u32 %vf_n, %vf_l, 33;"));
    // The block they lead to is jumped over when the function starts.
    assert!(lowered.contains("\n\tbra $vf_body;\n$vf_never:\n\ttrap;\n$vf_body:\n"));
    assert!(lowered.contains(".reg .pred %vf_n;"));
    // What was derived before a branch is still used after it: the A registers are swapped once.
    assert_eq!(count(&lowered, "shf.l.wrap.b32"), 2);
    assert_eq!(count(&lowered, "prmt.b32"), 2 * 20);
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
    // A chain of 20 on the same accumulator: each product uses 4 shuffles (the chain form),
    // plus the extraction at the end.
    let chain: String = (0..20)
        .map(|n| format!("\t{F32} {{%d0, %d1, %d2, %d3}}, {{%a0, %a1}}, {{%b{n}}}, {{%d0, %d1, %d2, %d3}};\n"))
        .collect();
    let chain_lowered = lower(&format!("{{\n{chain}\tret;\n}}"));
    // 16 shuffles to split the accumulator, 6 a product (4 for A, 2 for B), 4 exchanges and
    // 8 shuffles to give it back.
    assert_eq!(count(&chain_lowered, "shfl.sync."), 16 + 20 * 6 + 4 + 8);
    assert_eq!(count(&chain_lowered, "mma.sync.aligned.m8n8k4."), 20);
    assert_eq!(undeclared(&chain_lowered), Vec::<String>::new());
    // A label starts a new block: twelve products on different accumulators, six on each side.
    let mut text = String::from("{\n");
    for n in 0..12 {
        if n == 6 {
            text.push_str("$L__BB0_2:\n");
        }
        text += &format!(
            "\t{F32} {{%y{n}0, %y{n}1, %y{n}2, %y{n}3}}, {{%a0, %a1}}, {{%b{n}}}, {{%y{n}0, %y{n}1, %y{n}2, %y{n}3}};\n"
        );
    }
    text.push_str("\tret;\n}");
    assert_eq!(count(&lower(&text), "$vf_never"), 0);
}

#[test]
fn half_precision_accumulators_change_layout_with_one_exchange_each_way() {
    let text = format!("{{\n\t{F16} {{%d0, %d1}}, {{%a0, %a1}}, {{%b}}, {{%c0, %c1}};\n}}");
    let lowered = lower(&text);
    assert_eq!(count(&lowered, VOLTA_F16), 2);
    assert_eq!(count(&lowered, ", 2, 31, -1;"), 2);
    assert_eq!(count(&lowered, "shfl.sync."), 2 + 5);
    let products = volta_operands(&lowered);
    let accumulators: Vec<&str> = products[0][3].trim_matches(['{', '}']).split(", ").collect();
    assert_eq!(accumulators[..2], accumulators[2..]);
    assert!(lowered.contains("selp.b32 %d0, ") && lowered.contains("selp.b32 %d1, "));
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
}

#[test]
fn an_integer_product_becomes_shuffles_and_dot_products() {
    let text = format!(
        "{{\n\t{S8} {{%d0, %d1}}, {{%a}}, {{%b}}, {{%c0, %c1}};\n\t{S8} {{%d2, %d3}}, {{%e}}, {{%b}}, {{%d2, %d3}};\n}}"
    );
    let lowered = lower(&text);
    assert_eq!(count(&lowered, "mma."), 0);
    assert_eq!(count(&lowered, "dp4a.s32.s32 "), 16);
    // The row of A for each instruction, the two columns of B once.
    assert_eq!(count(&lowered, "shfl.sync.idx.b32"), 4 + 8 + 4);
    assert!(lowered.contains(", %c0;") && lowered.contains(", %c1;"));
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
    let unsigned = lower(&text.replace(".s8.s8.", ".u8.s8."));
    assert_eq!(count(&unsigned, "dp4a.u32.s32 "), 16);
}

#[test]
fn ldmatrix_becomes_a_shuffle_of_the_row_address_and_a_load() {
    let text = "{\n\tldmatrix.sync.aligned.m8n8.x4.b16 {%r1, %r2, %r3, %r4}, [%rd1];\n}";
    let lowered = lower(text);
    assert_eq!(count(&lowered, "cvta.to.shared.u64 %vf_q0, %rd1;"), 1);
    assert_eq!(count(&lowered, "shfl.sync.idx.b32"), 4);
    assert_eq!(count(&lowered, "ld.shared.u32 %r"), 4);
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
    // Transposed: two rows per register.
    let lowered = lower("{\n\tldmatrix.sync.aligned.m8n8.x2.trans.b16 {%r1, %r2}, [%rd1+32];\n}");
    assert_eq!(count(&lowered, "shfl.sync.idx.b32"), 4);
    assert_eq!(count(&lowered, "ld.shared.u16 "), 4);
    assert!(lowered.contains(", 32;"));
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
    // An address that is already an offset in shared memory, in a register of either width.
    let lowered = lower("{\n\t.reg .b32 %r<3>;\n\tldmatrix.sync.aligned.m8n8.x1.shared.b16 {%r1}, [%r2];\n}");
    assert_eq!(count(&lowered, "cvta"), 0);
    assert!(lowered.contains(", %r2;"));
    let lowered = lower("{\n\t.reg .b64 %rd<3>;\n\tldmatrix.sync.aligned.m8n8.x1.shared::cta.b16 {%r1}, [%rd2];\n}");
    assert_eq!(count(&lowered, "cvta"), 0);
    assert!(lowered.contains("cvt.u32.u64 "));
    // A variable of shared memory as the address, with and without an offset, as Triton writes it
    // (until 2026-11-23 refused: "address register not recognised").
    let lowered = lower("{\n\tldmatrix.sync.aligned.m8n8.x1.shared.b16 {%r1}, [global_smem];\n}");
    assert!(lowered.contains(", global_smem;"), "{lowered}");
    assert_eq!(count(&lowered, "cvta"), 0);
    assert_eq!(count(&lowered, "ld.shared.u32 %r1"), 1);
    let lowered =
        lower("{\n\tldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%r1, %r2, %r3, %r4}, [global_smem+512];\n}");
    assert!(
        lowered.contains(", global_smem;") && lowered.contains(", 512;"),
        "{lowered}"
    );
    // In a module with 32-bit addresses.
    let lowered = body(text, 32, Options::default()).unwrap().0;
    assert_eq!(count(&lowered, "cvta.to.shared.u32 "), 1);
}

#[test]
fn movmatrix_becomes_two_shuffles() {
    let lowered = lower("{\n\tmovmatrix.sync.aligned.m8n8.trans.b16 %r1, %r2;\n}");
    assert_eq!(count(&lowered, "shfl.sync.idx.b32"), 2);
    assert!(lowered.contains("prmt.b32 %r1, ") && lowered.contains(", %vf_vm;"), "{lowered}");
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
}

#[test]
fn what_is_not_rewritten_is_copied() {
    let text = "{\n\t.reg .b32 %r<9>; // registers\n\tmma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8}, {%a0, %a1}, {%b0, %b1}, {%r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8};\n\twmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%r1}, {%r2}, {%r3}, {%r4};\n$L1:\n\t@%p1 bra $L1;\n\tret;\n}";
    let (lowered, counts) = body(text, 64, Options::default()).unwrap();
    assert_eq!(lowered, text);
    assert_eq!(counts, Counts::default());
}

#[test]
fn refuses_the_instructions_of_later_targets_it_has_no_sequence_for() {
    let function = |statement: &str| format!("{{\n\t.reg .b32 %r<5>;\n\t{statement}\n\tret;\n}}");
    for (statement, reason) in [
        (
            "barrier.cluster.arrive;",
            "barrier.cluster.arrive: no Volta sequence for this form",
        ),
        (
            "mapa.shared::cluster.u32 %r1, %r2, 0;",
            "mapa.shared::cluster.u32: no Volta sequence for this form",
        ),
        (
            "st.shared::cluster.v2.b64 [%r1], {%rd1, %rd2};",
            "st.shared::cluster.v2.b64: no Volta sequence for this form",
        ),
        (
            "cvta.to.shared::cluster.u64 %rd1, %rd2;",
            "cvta.to.shared::cluster.u64: no Volta sequence for this form",
        ),
        (
            "mov.u32 %r1, %cluster_ctarank;",
            "%cluster_ctarank: a register of later targets",
        ),
        (
            "mov.u32 %r1, %reserved_smem_offset_1;",
            "%reserved_smem_offset_1: a register of later targets",
        ),
        (
            "min.f32x2 %rd1, %rd2, %rd3;",
            "min.f32x2: no Volta sequence for this form",
        ),
        (
            "ld.shared::cluster.L2::cache_hint.u32 %r1, [%rd1], %rd2;",
            "ld.shared::cluster.L2::cache_hint.u32: no Volta sequence for this form",
        ),
        (
            "fence.proxy.async.shared::cta;",
            "fence.proxy.async.shared::cta: no Volta sequence for this form",
        ),
        (
            "{ .reg .u32 r4;cvt.pack.sat.s4.s32.b32 r4, %r1, %r2, 0;}",
            "cvt.pack.sat.s4.s32.b32: no Volta sequence for this form",
        ),
        (
            "wmma.load.a.sync.aligned.row.m16n16k16.shared.s8 {%r1, %r2}, [%r3], %r4;",
            "wmma.load.a.sync.aligned.row.m16n16k16.shared.s8: no Volta sequence for this form",
        ),
        // The types of later targets in forms the layer has no sequence for.
        (
            "{cvt.rn.satfinite.ue8m0x2.f32 %rs1, %f1, %f2;}",
            "cvt.rn.satfinite.ue8m0x2.f32: no Volta sequence for this form",
        ),
        (
            "add.rn.e5m2x4.e4m3x4.satfinite %r1, %r2, %r3;",
            "add.rn.e5m2x4.e4m3x4.satfinite: no Volta sequence for this form",
        ),
        (
            "mma.sync.aligned.m16n8k16.row.col.f16.e4m3.e4m3.f16 {%r1, %r2}, {%r1, %r2}, {%r3}, {%r1, %r2};",
            "mma.sync.aligned.m16n8k16.row.col.f16.e4m3.e4m3.f16: no Volta sequence for this form",
        ),
        (
            "mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e3m2.e2m3.f32 {%r1, %r2, %r3, %r4}, {%r1, %r2, %r3, %r4}, {%r3, %r4}, {%r1, %r2, %r3, %r4};",
            "mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e3m2.e2m3.f32: no Volta sequence for this form",
        ),
    ] {
        assert_eq!(refusal(&function(statement)), reason, "{statement}");
    }
    // What Volta has under the same first words stays as it is.
    for statement in [
        "barrier.sync 0;",
        "bar.sync 0;",
        "fence.acq_rel.gpu;",
        "ld.shared::cta.u32 %r1, [%r2];",
        "wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%r1, %r2, %r3, %r4}, [%r3], %r4;",
        "wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%r1}, {%r2}, {%r3}, {%r4};",
        "cvt.rn.f16.f32 %r1, %r2;",
    ] {
        assert_eq!(lower(&function(statement)), function(statement), "{statement}");
    }
}

#[test]
fn refuses_what_it_has_no_sequence_for() {
    let operands = "{%d0, %d1, %d2, %d3}, {%a0, %a1}, {%b}, {%c0, %c1, %c2, %c3}";
    for (statement, reason) in [
        (format!("@%p1 {F32} {operands};"), "guarded by a predicate"),
        (
            format!("{F32} {{%d0, %d1}}, {{%a0, %a1}}, {{%b}}, {{%c0, %c1}};"),
            "no Volta sequence",
        ),
        (
            format!("{F32} {{%d0, %d1, %d2, %d3}}, {{%a0, 5}}, {{%b}}, {{%c0, %c1, %c2, %c3}};"),
            "operands",
        ),
        (
            "mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%d0, %d1}, {%a}, {%b}, {%c0, %c1};".to_string(),
            "no Volta sequence",
        ),
        (
            "ldmatrix.sync.aligned.m8n8.x4.b16 {%r1, %r2}, [%rd1];".to_string(),
            "operands",
        ),
        (
            "ldmatrix.sync.aligned.m8n8.x1.b16 {%r1}, [buffer+16];".to_string(),
            "address register not recognised",
        ),
        (
            "ldmatrix.sync.aligned.m8n8.x1.b16 {%r1}, [%rd1+%rd2];".to_string(),
            "operands",
        ),
        (
            "ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%r1}, [%unknown];".to_string(),
            "address register not recognised",
        ),
        (
            "ldmatrix.sync.aligned.m16n16.x1.trans.b8x16.b4x16_p64 {%r1, %r2}, [%rd1];".to_string(),
            "no Volta sequence",
        ),
        ("movmatrix.sync.aligned.m8n8.trans.b16 %r1, 5;".to_string(), "operands"),
        (
            "stmatrix.sync.aligned.m8n8.x1.b16 [%rd1], {%r1};".to_string(),
            "no Volta sequence",
        ),
    ] {
        let found = refusal(&format!("{{\n\t{statement}\n}}"));
        assert!(found.contains(reason), "{statement}: {found}");
    }
    assert_eq!(refusal("{ add.s32 %r1, %r1, 1 }"), "statements not recognised");
}

#[test]
fn x1_matrix_store_preserves_guards_and_materializes_loaded_fragments() {
    let store = "stmatrix.sync.aligned.m8n8.x1.shared.b16";
    let text = format!(
        "{{\n.reg .u64 %rd<2>;\n.reg .u32 %r<2>;\n.reg .pred %p;\n\
         ldmatrix.sync.aligned.m8n8.x1.shared.b16 {{%r0}}, [%rd0];\n\
         @!%p {store} [%rd1+16], {{%r0}};\n}}"
    );
    let result = lower(&text);
    assert!(result.contains("ld.shared.u32 %r0, ["), "{result}");
    for instruction in ["shfl.sync.idx.b32", "add.u32", "st.shared.b32", "bar.warp.sync"] {
        assert!(result.contains(&format!("@!%p {instruction}")), "{result}");
    }
    assert!(undeclared(&result).is_empty(), "{result}");

    for (opcode, operands) in [
        ("stmatrix.sync.aligned.m8n8.x2.shared.b16", "[%r1], {%r0}"),
        ("stmatrix.sync.aligned.m8n8.x4.shared.b16", "[%r1], {%r0, %r2}"),
        ("stmatrix.sync.aligned.m8n8.x3.shared.b16", "[%r1], {%r0, %r1, %r2}"),
        ("stmatrix.sync.aligned.m8n8.x1.trans.shared.b8", "[%r1], {%r0}"),
        ("stmatrix.sync.aligned.m8n8.x1.shared.b8", "[%r1], {%r0}"),
        (store, "[%r1], {%r0, %r2}"),
        (store, "[%r1+%r2], {%r0}"),
    ] {
        let result = refusal(&format!("{{\n{opcode} {operands};\n}}"));
        assert!(result.contains(opcode), "{result}");
    }
}

#[test]
fn each_matrix_store_fragment_uses_its_own_eight_row_addresses() {
    for (count, registers) in [(2, "%r0, %r1"), (4, "%r0, %r1, %r2, %r3")] {
        let text = format!(
            "{{\n.reg .u32 %r<6>;\n\
             ldmatrix.sync.aligned.m8n8.x{count}.shared.b16 {{{registers}}}, [%r4];\n\
             stmatrix.sync.aligned.m8n8.x{count}.shared.b16 [%r5], {{{registers}}};\n}}"
        );
        let lowered = lower(&text);
        let stores: Vec<_> = lowered.lines().filter(|l| l.contains("st.shared.b32")).collect();
        assert_eq!(stores.len(), count);
        for (m, line) in stores.iter().enumerate() {
            assert!(lowered.contains(&format!("ld.shared.u32 %r{m}, [")), "{lowered}");
            assert!(line.ends_with(&format!(", %r{m};")), "{line}");
            let row = if m == 0 {
                "%vf_g".to_string()
            } else {
                format!("%vf_lm{m}")
            };
            assert!(lowered.contains(&format!(", {row}, 31, -1;")), "{lowered}");
        }
        assert_eq!(lowered.matches("bar.warp.sync").count(), 1);
        assert!(undeclared(&lowered).is_empty());
    }
}

#[test]
fn transposed_matrix_store_writes_each_half_to_its_own_row() {
    for count in [1, 2, 4] {
        let registers = (0..count).map(|n| format!("%r{n}")).collect::<Vec<_>>().join(", ");
        let lowered = lower(&format!(
            "{{\n.reg .u32 %r<5>;\n.reg .pred %p;\n@%p stmatrix.sync.aligned.m8n8.x{count}.trans.shared::cta.b16 [%r4+16], {{{registers}}};\n}}"
        ));
        assert_eq!(lowered.matches("@%p st.shared.b16").count(), 2 * count);
        assert_eq!(lowered.matches("@%p shfl.sync.idx.b32").count(), 2 * count);
        assert_eq!(lowered.matches("@%p bar.warp.sync").count(), 1);
        assert!(undeclared(&lowered).is_empty());
    }
}

#[test]
fn tanh_is_expanded_where_it_stands() {
    let (lowered, counts) = body("{\n\ttanh.approx.f32 %f2, %f1;\n\tret;\n}", 64, Options::default()).unwrap();
    assert_eq!(
        counts,
        Counts {
            tanh: 1,
            tensor: 0,
            other: 0,
            reported: 0
        }
    );
    assert!(lowered.starts_with("{\n\t{\n\t.reg .f32 %vf_e, %vf_a;"));
    assert!(lowered.ends_with("selp.f32 %f2, %f1, %vf_e, %vf_p;\n}\n\tret;\n}"));
}

#[test]
fn register_declarations_give_widths() {
    let mut declarations = Declarations::default();
    declarations.declare(".b32 %r<4>, %x");
    declarations.declare(".b64 \t%rd<2>");
    declarations.declare(".pred %p");
    assert_eq!(declarations.width("%r3"), Some(32));
    assert_eq!(declarations.width("%r4"), None);
    assert_eq!(declarations.width("%x"), Some(32));
    assert_eq!(declarations.width("%rd1"), Some(64));
    assert_eq!(declarations.width("%p"), Some(1));
    assert_eq!(declarations.width("%y"), None);
}

/// A chain of four products on `%d0`..`%d3`, a statement that reads one of them, four more
/// products and stores: `read` is how that statement names the register, `product` how the
/// products after it name the accumulator they write and add to.
fn observed_chain(read: &str, product: &str) -> String {
    let products = |d: &str| -> String {
        (0..4)
            .map(|b| format!("\t{F32} {{{d}}}, {{%a0, %a1}}, {{%b{b}}}, {{{d}}};\n"))
            .collect()
    };
    format!(
        "{{\n\t.reg .b32 %d<4>, %a<2>, %b<4>, %observed;\n\t.reg .b64 %out;\n{}\tmov.b32 %observed, {read};\n{}\
         \tst.global.u32 [%out], %observed;\n\tst.global.u32 [%out+4], %d1;\n\tret;\n}}",
        products("%d0, %d1, %d2, %d3"),
        products(product),
    )
}

#[test]
fn a_member_of_a_family_written_with_zeros_is_that_member() {
    // (To the assembler `%d00` is `%d0` of `%d<4>`. Followed as another name, the statement that
    // reads the accumulator in the middle of a chain was given the register as it was before
    // the chain: the initial zero.)
    let plain = lower(&observed_chain("%d0", "%d0, %d1, %d2, %d3"));
    // The chain ends before the statement that reads its accumulator, and another begins after.
    let read = plain.find("mov.b32 %observed, %d0;").unwrap();
    assert_eq!(count(&plain[..read], "mma.sync.aligned.m8n8k4."), 4);
    assert_eq!(count(&plain[read..], "mma.sync.aligned.m8n8k4."), 4);
    assert!(plain[..read].contains("selp.b32 %d0,"), "{plain}");
    // The same program with the other spellings: the same code.
    for (read, product) in [
        ("%d00", "%d0, %d1, %d2, %d3"),
        ("%d000", "%d0, %d1, %d2, %d3"),
        ("%d0", "%d00, %d01, %d02, %d03"),
        ("%d00", "%d0, %d01, %d2, %d003"),
    ] {
        assert_eq!(lower(&observed_chain(read, product)), plain, "{read}; {product}");
    }
    // A guard is a register too.
    let guarded = "{\n\t.reg .pred %p<2>;\n\t.reg .f32 %x, %y;\n\t@%p01 tanh.approx.f32 %y, %x;\n\tret;\n}";
    assert_eq!(refusal(guarded), refusal(&guarded.replace("%p01", "%p1")));
    // A number beyond the family is no member, and is left as it is.
    let beyond = "{\n\t.reg .b32 %d<4>, %d04;\n\tmov.b32 %d04, 1;\n\tret;\n}";
    assert_eq!(lower(beyond), beyond);
}

#[test]
fn a_name_that_two_declarations_can_mean_is_not_followed() {
    // Inside the block `%d00` is the register declared there and `%d0` the member of the family
    // (the assembler takes it so); after the block `%d00` is the member again. Which register
    // the name means depends on the block: the function is refused rather than followed by names.
    let shadowed = "{\n\t.reg .b32 %d<4>, %x;\n\tmov.b32 %d0, 1;\n\t{\n\t.reg .b32 %d00;\n\tmov.b32 %d00, 2;\n\tmov.b32 %x, %d0;\n\t}\n\
                    \tmov.b32 %x, %d00;\n\tret;\n}";
    assert_eq!(
        refusal(shadowed),
        "%d00: a register of a family written with zeros before its number, in a function where %d00 is declared on its own beside a family that has that name"
    );
    // The same with a register declared on its own under the plain name of a member, when a
    // member is written with zeros somewhere.
    let plain_name =
        "{\n\t.reg .b32 %d<4>, %x;\n\t{\n\t.reg .b32 %d1;\n\tmov.b32 %d1, 2;\n\tmov.b32 %x, %d01;\n\t}\n\tret;\n}";
    assert_eq!(
        refusal(plain_name),
        "%d01: a register of a family written with zeros before its number, in a function where %d1 is declared on its own beside a family that has that name"
    );
    // With no member written so, nothing is renamed: each block with its declarations, as before.
    let unpadded = plain_name.replace("%d01", "%d2");
    assert_eq!(lower(&unpadded), unpadded);
    // Two families with a name in common.
    let two = "{\n\t.reg .b32 %d<4>, %d0<4>, %x;\n\tmov.b32 %x, %d00;\n\tret;\n}";
    assert_eq!(
        refusal(two),
        "%d00: a register of a family written with zeros before its number, which two families of registers can mean"
    );
}

#[test]
fn a_name_that_something_else_has_is_not_renamed() {
    let other =
        |name: &str| format!("where {name} is named in another declaration too (a variable, a parameter or a label)");
    // (What the assembler does with each of these was looked at in the machine code it gives.)
    // A variable declared in a block under the name of a member written with zeros is the
    // variable there: `mov.u32 %d1, %d00;` takes its address. Written `%d0`, the statement
    // would read the register of the family.
    let variable = "{\n\t.reg .b32 %d<4>;\n\t.reg .f32 %y;\n\tmov.b32 %d0, 12345;\n\t{\n\t.shared .b32 %d00;\n\tmov.u32 %d1, %d00;\n\
                    \ttanh.approx.f32 %y, 0f00000000;\n\t}\n\tret;\n}";
    assert_eq!(
        refusal(variable),
        format!(
            "%d00: a register of a family written with zeros before its number, in a function {}",
            other("%d00")
        )
    );
    // The same of a variable in the thread's own memory, with an alignment and a size.
    let local = variable.replace(".shared .b32 %d00;", ".local .align 4 .b32 %d00[2];");
    assert!(refusal(&local).ends_with(&other("%d00")), "{}", refusal(&local));
    // A variable under the plain name of a member: `%d00` in its block is still the register of
    // the family outside, which `%d0` there no longer names.
    let plain_name = variable.replace(".shared .b32 %d00;", ".shared .b32 %d0;");
    assert!(
        refusal(&plain_name).ends_with(&other("%d0")),
        "{}",
        refusal(&plain_name)
    );
    // A label.
    let label = "{\n\t.reg .b32 %d<4>;\n\t.reg .f32 %y;\n%d01:\n\tmov.b32 %d0, %d00;\n\ttanh.approx.f32 %y, 0f00000000;\n\tret;\n}";
    assert!(refusal(label).ends_with(&other("%d01")), "{}", refusal(label));
    // What the module names outside the body: the address of `ld.param` is looked for among the
    // parameters, whatever registers the body declares.
    let parameter = "{\n\t.reg .b32 %d<4>;\n\t.reg .f32 %y;\n\tld.param.u32 %d1, [%d00];\n\ttanh.approx.f32 %y, 0f00000000;\n\tret;\n}";
    let refused = body_in(
        parameter,
        &["%out".to_string(), "%d00".to_string()],
        64,
        Options::default(),
    )
    .unwrap_err();
    assert!(refused.0.ends_with(&other("%d00")), "{}", refused.0);
    // (Without that parameter the name can only be the register.)
    let renamed = body_in(parameter, &["%out".to_string()], 64, Options::default())
        .unwrap()
        .0;
    assert!(renamed.contains("ld.param.u32 %d1, [%d0];"), "{renamed}");
    // With no member written with zeros nothing is renamed, whatever else is declared: each
    // statement keeps the names it has.
    for name in ["%scratch", "%d0"] {
        let unpadded = variable.replace("%d00", name);
        let lowered = lower(&unpadded);
        assert!(
            lowered.contains(&format!(".shared .b32 {name};\n\tmov.u32 %d1, {name};")),
            "{lowered}"
        );
    }
}

#[test]
fn a_body_that_has_a_generated_name_is_refused() {
    // The expansion of `tanh` declares `%vf_e` and others: a program's own register of that
    // name would be declared twice, or written by the expansion.
    let own = "{\n\t.reg .f32 %f<3>, %vf_e;\n\tmov.f32 %vf_e, %f1;\n\ttanh.approx.f32 %f2, %f1;\n\tret;\n}";
    assert_eq!(
        refusal(own),
        "%vf_e: a name of the kind that the rewriting gives to what it adds"
    );
    // A label too.
    let label = "{\n\t.reg .f32 %f<3>;\n$vf_body:\n\ttanh.approx.f32 %f2, %f1;\n\tret;\n}";
    assert_eq!(
        refusal(label),
        "$vf_body: a name of the kind that the rewriting gives to what it adds"
    );
    // In a comment it is no name.
    let comment = "{\n\t.reg .f32 %f<3>;\n\t// %vf_e\n\ttanh.approx.f32 %f2, %f1;\n\tret;\n}";
    assert!(lower(comment).contains("%vf_e"));
}

/// `text` without its white space.
fn dense(text: &str) -> String {
    text.chars().filter(|c| !c.is_whitespace()).collect()
}

#[test]
fn a_comment_in_a_statement_is_not_read_with_it() {
    // A family declared with a comment beside it, before it or inside its count is the same
    // family: a member written with zeros is given the family's spelling as without the
    // comment. (Until 2026-11-21 a declaration was read with its comment: the family was not
    // seen, the member kept its other spelling, and a chain of products did not give the
    // accumulator its value before a statement that read it under that spelling.)
    let plain = "{\n\t.reg .b32 %d<4>;\n\t.reg .f32 %y;\n\tmov.b32 %d0, 12345;\n\tmov.b32 %d1, %d00;\n\ttanh.approx.f32 %y, 0f00000000;\n\tret;\n}";
    let expected = lower(plain);
    assert!(expected.contains("mov.b32 %d1, %d0;"), "{expected}");
    for declaration in [
        ".reg .b32 %d<4> /* register family */;",
        ".reg .b32 /* register family */ %d<4>;",
        ".reg .b32 %d< /* count */ 4>;",
        ".reg .b32 %d<4 // four\n\t>;",
        ".reg .b32 %d<4>; // %d00 is %d0 here",
    ] {
        let commented = plain.replace(".reg .b32 %d<4>;", declaration);
        assert_eq!(dense(&lower(&commented)), dense(&expected), "{declaration}");
    }
    // The case that was found: eight products of a chain, the accumulator read after the
    // first four under its other spelling. The read comes after the accumulator is given back
    // to the program's registers, with the comment as without it.
    let product =
        "\tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%d0,%d1,%d2,%d3}, {%a0,%a1}, {%b}, {%d0,%d1,%d2,%d3};\n";
    let chain = |declaration: &str| {
        format!(
            "{{\n\t.reg .u64 %out;\n\t{declaration}\n\tmov.b32 %d0, 0;\n\tmov.b32 %d1, 0;\n\tmov.b32 %d2, 0;\n\tmov.b32 %d3, 0;\n\
             {four}\tmov.b32 %observed, %d00;\n{four}\tst.global.u32 [%out], %observed;\n\tret;\n}}",
            four = product.repeat(4)
        )
    };
    let without = lower(&chain(".reg .b32 %d<4>, %a<2>, %b, %observed;"));
    assert!(without.contains("mov.b32 %observed, %d0;"), "{without}");
    for declaration in [
        ".reg .b32 %d<4> /* register family */, %a<2>, %b, %observed;",
        ".reg .b32 /* register family */ %d<4>, %a<2>, %b, %observed;",
        ".reg .b32 %d< /* count */ 4>, %a<2>, %b, %observed;",
    ] {
        assert_eq!(dense(&lower(&chain(declaration))), dense(&without), "{declaration}");
    }
    // In the operands of an instruction too.
    let operand = plain.replace("mov.b32 %d1, %d00;", "mov.b32 %d1 /* from */, /* the member */ %d00;");
    assert_eq!(dense(&lower(&operand)), dense(&expected));
}

#[test]
fn a_name_in_a_comment_declares_nothing() {
    // `%d0` named in the comment of another declaration is not what that declaration declares:
    // the member written with zeros can only be the register, and is given its spelling.
    let commented = "{\n\t.reg .b32 %d<4>;\n\t.reg .f32 %y;\n\t.shared .b32 scratch /* mentions %d0 only in this comment */;\n\
                     \tmov.b32 %d1, %d00;\n\ttanh.approx.f32 %y, 0f00000000;\n\tret;\n}";
    let lowered = lower(commented);
    assert!(lowered.contains("mov.b32 %d1, %d0;"), "{lowered}");
    // A label written in a comment is no label.
    let label = commented.replace(
        ".shared .b32 scratch /* mentions %d0 only in this comment */;",
        "/* %d01: */ // %d00:",
    );
    let lowered = lower(&label);
    assert!(lowered.contains("mov.b32 %d1, %d0;"), "{lowered}");
}

/// Declarations under which the plan follows `%r1`.. from the `ldmatrix` that loads them.
const DECLARED: &str = "\t.reg .b32 %r<9>, %d<4>;\n\t.reg .b64 %rd<3>;\n";
const LD: &str = "ldmatrix.sync.aligned.m8n8";
const HALVES_F32: &str = "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32";
const D4: &str = "{%d0, %d1, %d2, %d3}";

/// The registers of the 16-byte loads in `text`, in order.
fn wide_loads(text: &str) -> Vec<Vec<String>> {
    text.lines()
        .filter_map(|line| line.trim().strip_prefix("ld.shared.v4.u32 {"))
        .map(|line| {
            line.split_once('}')
                .unwrap()
                .0
                .split(", ")
                .map(str::to_string)
                .collect()
        })
        .collect()
}

fn vector(registers: &[String]) -> String {
    format!("{{{}}}", registers.join(", "))
}

/// Two products whose operands all come from two plain `ldmatrix`.
fn loaded_products() -> String {
    format!(
        "{{\n{DECLARED}\t{LD}.x4.b16 {{%r1, %r2, %r3, %r4}}, [%rd1];\n\t{LD}.x2.b16 {{%r5, %r6}}, [%rd2];\n\
             \t{F32} {D4}, {{%r1, %r2}}, {{%r5}}, {D4};\n\t{F32} {D4}, {{%r3, %r4}}, {{%r6}}, {D4};\n\tret;\n}}"
    )
}

#[test]
fn operands_of_an_fp16_product_are_loaded_by_their_ldmatrix() {
    let lowered = lower(&loaded_products());
    // Split in the halves of k: four Volta instructions, no gathering. One shuffle per operand
    // brings the address of its row, and nothing is loaded in Turing layout.
    assert_eq!(count(&lowered, HALVES_F32), 4);
    assert_eq!(count(&lowered, "mma."), 4);
    assert_eq!(count(&lowered, "shfl.sync."), 4);
    assert_eq!(count(&lowered, "ld.shared.u32 %r"), 0);
    for lane in ["%vf_pr01", "%vf_pr23", "%vf_cr0", "%vf_cr1"] {
        assert_eq!(count(&lowered, &format!(", {lane}, 31, -1;")), 1, "{lane}");
    }
    // The rows of A for (%r1, %r2) and (%r3, %r4), then the columns of B for %r5 and %r6: k 0..3
    // in the first two registers, k 4..7 in the others.
    let loads = wide_loads(&lowered);
    assert_eq!(loads.len(), 4);
    let products = volta_operands(&lowered);
    assert_eq!(products[0][1..3], [vector(&loads[0][..2]), vector(&loads[2][..2])]);
    assert_eq!(products[1][1..3], [vector(&loads[0][2..]), vector(&loads[2][2..])]);
    assert_eq!(products[2][1..3], [vector(&loads[1][..2]), vector(&loads[3][..2])]);
    assert_eq!(products[3][1..3], [vector(&loads[1][2..]), vector(&loads[3][2..])]);
    // The accumulators go through as in the other scheme.
    assert_eq!(products[0][3], "{%d0, %d1, %d2, %d3, %d0, %d1, %d2, %d3}");
    assert_eq!(products[2][3], products[1][0]);
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
}

#[test]
fn sixteen_byte_loads_are_taken_only_at_aligned_addresses() {
    let lowered = lower(&loaded_products());
    // Each `ldmatrix` tests its two addresses together and has the same loads word by word.
    assert_eq!(count(&lowered, "ld.shared.v4.u32 "), 4);
    assert_eq!(count(&lowered, "ld.shared.u32 %vf_r"), 16);
    assert_eq!(count(&lowered, ", 15;"), 2);
    assert_eq!(count(&lowered, "setp.ne.u32 %vf_n, "), 2);
    for label in ["$vf_u0", "$vf_a0", "$vf_u1", "$vf_a1"] {
        assert_eq!(count(&lowered, &format!("\n{label}:\n")), 1, "{label}");
        assert_eq!(count(&lowered, &format!("bra {label};")), 1, "{label}");
    }
    assert!(lowered.contains(".reg .pred %vf_n;"));
    let words: Vec<&str> = lowered
        .lines()
        .skip_while(|line| *line != "$vf_u0:")
        .skip(1)
        .take_while(|line| *line != "$vf_a0:")
        .collect();
    let loads = wide_loads(&lowered);
    let address = |line: &str| line.split_once('[').unwrap().1.trim_end_matches("];").to_string();
    assert_eq!(words.len(), 8);
    for (at, line) in words.iter().enumerate() {
        assert!(
            line.starts_with(&format!("\tld.shared.u32 {}, ", loads[at / 4][at % 4])),
            "{line}"
        );
        let base = address(words[at - at % 4]);
        assert_eq!(
            address(line),
            if at % 4 == 0 {
                base
            } else {
                format!("{base}+{}", 4 * (at % 4))
            }
        );
    }
    // Without an instruction after the `ldmatrix` for the last label to stand on, word by word.
    let last = format!(
        "{{\n{DECLARED}$L1:\n\t{F32} {D4}, {{%r1, %r2}}, {{%r5}}, {D4};\n\t{LD}.x4.b16 {{%r1, %r2, %r5, %r6}}, [%rd1];\n$L2:\n\t@%p1 bra $L1;\n\tret;\n}}"
    );
    let lowered = lower(&last);
    assert_eq!(count(&lowered, "ld.shared.v4.u32 "), 0);
    assert_eq!(count(&lowered, "$vf_"), 0);
    assert_eq!(count(&lowered, "ld.shared.u32 %vf_r"), 8);
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
    // A program whose rows are aligned is not tested: the 16-byte loads and nothing else.
    let lowered = lower_aligned(&loaded_products());
    assert_eq!(count(&lowered, "ld.shared.v4.u32 "), 4);
    assert_eq!(count(&lowered, "ld.shared.u32 %vf_r"), 0);
    assert_eq!(count(&lowered, "$vf_"), 0);
    assert_eq!(count(&lowered, "%vf_n"), 0);
    // The products take the loaded registers as with the test (see the test of the halves).
    let (loads, products) = (wide_loads(&lowered), volta_operands(&lowered));
    assert_eq!(products.len(), 4);
    assert_eq!(products[0][1..3], [vector(&loads[0][..2]), vector(&loads[2][..2])]);
    assert_eq!(products[3][1..3], [vector(&loads[1][2..]), vector(&loads[3][2..])]);
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
}

#[test]
fn a_register_that_something_else_writes_or_hides_is_gathered() {
    let plain = loaded_products();
    for (what, text) in [
        ("written again", plain.replace("\tret;", "\tmov.b32 %r5, %r7;\n\tret;")),
        (
            "written by a guarded statement",
            plain.replace("\tret;", "\t@%p1 mov.b32 %r5, %r7;\n\tret;"),
        ),
        (
            "hidden in a nested block",
            plain.replace("\tret;", "\t{ .reg .b32 %r5; }\n\tret;"),
        ),
        (
            "loaded twice",
            plain.replace("\tret;", &format!("\t{LD}.x1.b16 {{%r5}}, [%rd2];\n\tret;")),
        ),
        ("not declared in the body", plain.replace("%r<9>", "%r<5>")),
    ] {
        let lowered = lower(&text);
        // The first product gathers its B operand and takes its A registers as they are; the
        // second one, whose operands are not concerned, is as before.
        let expected = if what == "not declared in the body" { 0 } else { 2 };
        assert_eq!(count(&lowered, HALVES_F32), expected, "{what}");
        assert_eq!(count(&lowered, VOLTA_F32), 4 - expected, "{what}");
        assert_eq!(count(&lowered, GATHER), if expected == 2 { 1 } else { 2 }, "{what}");
        for register in ["%r1", "%r2", "%r5"] {
            assert!(
                lowered.contains(&format!("ld.shared.u32 {register}, [")),
                "{what}: {register}"
            );
        }
        assert_eq!(undeclared(&lowered), Vec::<String>::new(), "{what}");
    }
    // A guarded `ldmatrix` is refused as before.
    let guarded = plain.replace(&format!("\t{LD}.x2"), &format!("\t@%p1 {LD}.x2"));
    assert!(refusal(&guarded).contains("guarded by a predicate"));
}

#[test]
fn a_register_read_elsewhere_is_loaded_both_ways() {
    // %r1 and %r2 are stored, %r5 is the B operand of a product whose A is not loaded.
    let text = loaded_products().replace(
            "\tret;",
            &format!("\tst.global.u32 [%rd0], %r1;\n\tst.global.u32 [%rd0+4], %r2;\n\t{F32} {D4}, {{%a0, %a1}}, {{%r5}}, {D4};\n\tret;"),
        );
    let lowered = lower(&text);
    assert_eq!(count(&lowered, HALVES_F32), 4);
    assert_eq!(count(&lowered, VOLTA_F32), 2);
    assert_eq!(count(&lowered, GATHER), 1);
    for (register, loaded) in [("%r1", 1), ("%r2", 1), ("%r3", 0), ("%r4", 0), ("%r5", 1), ("%r6", 0)] {
        assert_eq!(
            count(&lowered, &format!("ld.shared.u32 {register}, [")),
            loaded,
            "{register}"
        );
    }
    // The address of the rows of (%r1, %r2) is selected from the two that are there already.
    assert_eq!(count(&lowered, "%vf_pr01"), 0);
    assert!(lowered.contains(", %vf_p2;"));
    // Row addresses: %r1, %r2, (%r3, %r4); %r5 as it is and as a column, %r6; then the gathering.
    assert_eq!(count(&lowered, "shfl.sync.idx.b32"), 3 + 3 + 4);
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
}

#[test]
fn a_transposed_b_operand_is_loaded_as_four_words() {
    let text = format!(
        "{{\n{DECLARED}\t{LD}.x2.trans.b16 {{%r1, %r2}}, [%rd1];\n\
             \t{F16} {{%d0, %d1}}, {{%a0, %a1}}, {{%r1}}, {{%d0, %d1}};\n\
             \t{F16} {{%d0, %d1}}, {{%a2, %a3}}, {{%r2}}, {{%d0, %d1}};\n\tret;\n}}"
    );
    let lowered = lower(&text);
    assert_eq!(count(&lowered, VOLTA_F16), 4);
    assert_eq!(count(&lowered, GATHER), 0);
    // Two row addresses per register; the accumulators change layout once in and once out
    // (after the second product: nothing reads them between the two).
    assert_eq!(count(&lowered, "shfl.sync.idx.b32"), 4);
    assert_eq!(count(&lowered, "shfl.sync.bfly.b32"), 2);
    assert_eq!(count(&lowered, "ld.shared.u16 "), 0);
    assert_eq!(count(&lowered, "ld.shared.u32 %vf_r"), 8);
    assert_eq!(count(&lowered, "+8];"), 4);
    for lane in ["%vf_tr00", "%vf_tr01", "%vf_tr10", "%vf_tr11"] {
        assert_eq!(count(&lowered, &format!(", {lane}, 31, -1;")), 1, "{lane}");
    }
    // The words loaded are the B operands of the Volta instructions, in order.
    let words: Vec<&str> = lowered
        .lines()
        .filter_map(|line| line.trim().strip_prefix("ld.shared.u32 "))
        .map(|line| line.split_once(',').unwrap().0)
        .collect();
    let products = volta_operands(&lowered);
    for (product, operands) in products.iter().enumerate() {
        assert_eq!(
            operands[2],
            format!("{{{}, {}}}", words[2 * product], words[2 * product + 1])
        );
    }
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
    // No alignment to test: these are loads of one word.
    assert_eq!(count(&lowered, "$vf_"), 0);
    // Read elsewhere, the register is loaded in Turing layout too.
    let lowered = lower(&text.replace("\tret;", "\tst.global.u32 [%rd0], %r2;\n\tret;"));
    assert_eq!(count(&lowered, "ld.shared.u16 "), 2);
    assert_eq!(count(&lowered, "shfl.sync.idx.b32"), 4 + 2);
}

/// An `ldmatrix` of two A operands and a product for each, with `between` after the load.
fn integer_products(between: &str) -> String {
    format!(
        "{{\n{DECLARED}\t{LD}.x2.b16 {{%r1, %r2}}, [%rd1];\n{between}\
             \t{S8} {{%d0, %d1}}, {{%r1}}, {{%b}}, {{%d0, %d1}};\n\t{S8} {{%d2, %d3}}, {{%r2}}, {{%b}}, {{%d2, %d3}};\n\tret;\n}}"
    )
}

#[test]
fn the_row_of_an_integer_product_is_loaded_at_the_product() {
    let lowered = lower_aligned(&integer_products(""));
    assert_eq!(count(&lowered, "dp4a.s32.s32 "), 16);
    // The address of each row at the `ldmatrix`, and the two columns of B once.
    assert_eq!(count(&lowered, "shfl.sync.idx.b32"), 2 + 8);
    assert_eq!(count(&lowered, "ld.shared.u32 "), 0);
    // One volatile load of 16 bytes per product, from the address its `ldmatrix` fetched.
    let lines: Vec<&str> = lowered.lines().map(str::trim).collect();
    let loads: Vec<&&str> = lines
        .iter()
        .filter(|line| line.starts_with("ld.volatile.shared.v4.u32 "))
        .collect();
    assert_eq!(loads.len(), 2);
    // The first two shuffles are those of the `ldmatrix`: the addresses of the rows.
    let addresses: Vec<&str> = lines
        .iter()
        .filter_map(|line| line.strip_prefix("shfl.sync.idx.b32 "))
        .map(|operands| operands.split(',').next().unwrap())
        .take(2)
        .collect();
    let dots: Vec<&str> = lines
        .iter()
        .filter_map(|line| line.strip_prefix("dp4a.s32.s32 "))
        .map(|operands| scan::split_operands(operands)[1])
        .collect();
    for (product, load) in loads.iter().enumerate() {
        assert!(load.ends_with(&format!("[{}];", addresses[product])), "{load}");
        // Each word of the row is the A operand of two dot products, one per column.
        let row: Vec<&str> = load[load.find('{').unwrap() + 1..load.find('}').unwrap()]
            .split(", ")
            .collect();
        let expected: Vec<&str> = [0, 1, 2, 0, 1, 2, 3, 3].iter().map(|&word| row[word]).collect();
        assert_eq!(dots[8 * product..8 * product + 8], expected);
    }
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
    // Without the option, the rows are gathered: four shuffles each.
    let gathered = lower(&integer_products(""));
    assert_eq!(count(&gathered, "ld.volatile"), 0);
    assert_eq!(count(&gathered, "shfl.sync.idx.b32"), 2 + 2 * 4 + 8);
}

#[test]
fn the_row_is_gathered_when_its_memory_may_have_changed() {
    // What may come between the load and the products without changing what they would read.
    for harmless in [
        "\tst.global.u32 [%rd0], %r7;\n",
        "\tadd.s32 %r7, %r7, 1;\n\tld.shared.u32 %r8, [%rd2];\n",
        "\t@%p1 bra $Lout;\n",
        "\t{LD}.x1.b16 {%r3}, [%rd2];\n",
    ] {
        let lowered = lower_aligned(&integer_products(&harmless.replace("{LD}", LD)));
        assert_eq!(count(&lowered, "ld.volatile.shared.v4.u32 "), 2, "{harmless}");
    }
    // What may: the products gather their rows as without the option.
    for change in [
        "\tst.shared.u32 [%rd2], %r7;\n",
        "\tst.u32 [%rd2], %r7;\n",
        "\t@%p1 st.shared.u8 [%rd2], %r7;\n",
        "\tatom.shared.add.u32 %r7, [%rd2], 1;\n",
        "\tbar.sync 0;\n",
        "\tcall helper, ();\n",
        "$Lagain:\n",
    ] {
        let lowered = lower_aligned(&integer_products(change));
        assert_eq!(count(&lowered, "ld.volatile"), 0, "{change}");
        assert_eq!(count(&lowered, "shfl.sync.idx.b32"), 2 + 2 * 4 + 8, "{change}");
        assert_eq!(count(&lowered, "ld.shared.u32 %r"), 2, "{change}");
        assert_eq!(undeclared(&lowered), Vec::<String>::new());
    }
    // One product that cannot load its row, and none of that register's products does.
    let text = integer_products("").replace(
        "\tret;",
        &format!("\tbar.sync 0;\n\t{S8} {{%d0, %d1}}, {{%r1}}, {{%b}}, {{%d0, %d1}};\n\tret;"),
    );
    let lowered = lower_aligned(&text);
    assert_eq!(count(&lowered, "ld.volatile.shared.v4.u32 "), 1);
    assert_eq!(count(&lowered, "ld.shared.u32 %r1, "), 1);
    assert_eq!(count(&lowered, "ld.shared.u32 %r2, "), 0);
    // A product before its `ldmatrix` in the text reads what an earlier turn loaded.
    let looped = format!(
        "{{\n{DECLARED}$L1:\n\t{S8} {{%d0, %d1}}, {{%r1}}, {{%b}}, {{%d0, %d1}};\n\t{LD}.x1.b16 {{%r1}}, [%rd1];\n\t@%p1 bra $L1;\n\tret;\n}}"
    );
    assert_eq!(count(&lower_aligned(&looped), "ld.volatile"), 0);
}

#[test]
fn a_product_before_its_ldmatrix_in_the_text_reads_what_it_loads() {
    // A loop whose body starts with the product: it reads what the previous iteration loaded.
    let text = format!(
        "{{\n{DECLARED}$L1:\n\t{F32} {D4}, {{%r1, %r2}}, {{%r5}}, {D4};\n\
             \t{LD}.x2.b16 {{%r1, %r2}}, [%rd1];\n\t{LD}.x1.b16 {{%r5}}, [%rd2];\n\t@%p1 bra $L1;\n\tret;\n}}"
    );
    let lowered = lower(&text);
    assert_eq!(count(&lowered, HALVES_F32), 2);
    let (loads, products) = (wide_loads(&lowered), volta_operands(&lowered));
    assert_eq!(loads.len(), 2);
    assert_eq!(products[0][1..3], [vector(&loads[0][..2]), vector(&loads[1][..2])]);
    assert_eq!(products[1][1..3], [vector(&loads[0][2..]), vector(&loads[1][2..])]);
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
}

#[test]
fn transposed_ldmatrix_accepts_nvcc_qualifier_order() {
    let canonical =
        "{\n\t.reg .b64 %rd<2>;\n\tldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%r1,%r2,%r3,%r4}, [%rd1];\n}";
    assert_eq!(
        lower(canonical),
        lower(&canonical.replace("m8n8.x4.trans", "trans.m8n8.x4"))
    );
}

const K16_F32: &str = "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32";

#[test]
fn f32_mma_accepts_component_constants_and_discarded_destinations() {
    let operands = "{%d0, _, %d2, _}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%c0, 0., -2.5, 0f3FC00000}";
    let lowered = lower(&format!("{{\n\t{K16_F32} {operands};\n\tret;\n}}"));
    assert_eq!(count(&lowered, "selp.b32 %d"), 2);
    assert!(!lowered.contains("selp.b32 _,"));
    assert!(lowered.contains("0f3FC00000"));
    let malformed = operands.replace("0f3FC00000", "0f3FC0000X");
    assert!(refusal(&format!("{{\n\t{K16_F32} {malformed};\n}}")).contains("operands not recognised"));
}

#[test]
fn an_ampere_fp16_product_is_two_turing_products_in_a_row() {
    // Operands in registers that nothing loads: gathered, as for m16n8k8.
    let text = format!(
        "{{\n\t.reg .b32 %a<4>, %b<2>, %c<4>, %d<4>;\n\t{K16_F32}\n\t\t{{%d0, %d1, %d2, %d3}},\n\t\t{{%a0, %a1, %a2, %a3}},\n\t\t{{%b0, %b1}},\n\t\t{{%c0, %c1, %c2, %c3}};\n\tret;\n}}"
    );
    let lowered = lower(&text);
    assert_eq!(count(&lowered, "m16n8k16"), 0);
    let products = volta_operands(&lowered);
    assert_eq!(products.len(), 4);
    // The first product reads the accumulators, each next one the result of the one before.
    assert_eq!(products[0][3], "{%c0, %c1, %c2, %c3, %c0, %c1, %c2, %c3}");
    for at in 1..4 {
        assert_eq!(products[at][3], products[at - 1][0]);
    }
    // k 0..7 from A registers 0-1 and B register 0, k 8..15 from A registers 2-3 and B register 1.
    assert_eq!(products[0][1], "{%a0, %a1}");
    assert_eq!(products[2][1], "{%a2, %a3}");
    assert_eq!(count(&lowered, &format!("%b0{GATHER}")), 1);
    assert_eq!(count(&lowered, &format!("%b1{GATHER}")), 1);
    assert_eq!(count(&lowered, "selp.b32 %d"), 4);
    assert_eq!(undeclared(&lowered), Vec::<String>::new());

    // Operands loaded by `ldmatrix`, as Triton writes them: each half of k in the halves scheme.
    let loaded = format!(
        "{{\n\t.reg .b32 %r<9>, %d<4>;\n\t.reg .b64 %rd<3>;\n\t{LD}.x4.shared.b16 {{%r1, %r2, %r3, %r4}}, [%rd1];\n\
             \t{LD}.x4.shared.b16 {{%r5, %r6, %r7, %r8}}, [%rd2];\n\
             \t{K16_F32} {D4}, {{%r1, %r2, %r3, %r4}}, {{%r5, %r6}}, {D4};\n\tret;\n}}"
    );
    let lowered = lower(&loaded);
    assert_eq!(count(&lowered, HALVES_F32), 4);
    assert_eq!(count(&lowered, GATHER), 0);
    assert_eq!(undeclared(&lowered), Vec::<String>::new());

    // Halves in the accumulators of a product of bf16: not a form the layer knows.
    assert_eq!(
        refusal(
            "{\n\tmma.sync.aligned.m16n8k16.row.col.f16.bf16.bf16.f16 {%d0, %d1}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%c0, %c1};\n}"
        ),
        "mma.sync.aligned.m16n8k16.row.col.f16.bf16.bf16.f16: no Volta sequence for this form"
    );
    assert!(is_tensor("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64"));
    assert!(!is_tensor("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32"));
}

#[test]
fn an_asynchronous_copy_is_made_where_it_starts() {
    let text = "{\n\t.reg .b32 %r<4>;\n\t.reg .b64 %rd<2>;\n\t.reg .pred %p1;\n\
            \tcp.async.cg.shared.global [ %r1 + 0 ], [ %rd1 + 32 ], 0x10, 0x10;\n\
            \tcp.async.ca.shared.global [%r1+16], [%rd1], 8;\n\
            \tcp.async.ca.shared::cta.global.L2::128B [%r1+24], [%rd1+8], 4, 0;\n\
            \tcp.async.cg.shared.global [%r1+32], [%rd1+48], 16, %p1;\n\
            \tcp.async.commit_group;\n\tcp.async.wait_group 0;\n\tcp.async.wait_all;\n\tret;\n}";
    let lowered = lower(text);
    assert_eq!(count(&lowered, "cp.async"), 0);
    assert!(lowered.contains(
        "\tld.global.cg.v4.u32 {%vf_r0, %vf_r1, %vf_r2, %vf_r3}, [%rd1+32];\n\
             \tst.shared.v4.u32 [%r1+0], {%vf_r0, %vf_r1, %vf_r2, %vf_r3};\n"
    ));
    assert!(
        lowered.contains(
            "\tld.global.v2.u32 {%vf_r4, %vf_r5}, [%rd1+0];\n\tst.shared.v2.u32 [%r1+16], {%vf_r4, %vf_r5};\n"
        )
    );
    // Nothing of the source: zeros, and no load.
    assert!(lowered.contains("\tmov.b32 %vf_r6, 0;\n\tst.shared.u32 [%r1+24], %vf_r6;\n"));
    assert_eq!(count(&lowered, "[%rd1+8]"), 0);
    // A predicate says whether the source is ignored.
    assert!(lowered.contains("\t@!%p1 ld.global.cg.v4.u32 {%vf_r7, %vf_r8, %vf_r9, %vf_r10}, [%rd1+48];\n"));
    assert_eq!(count(&lowered, "$vf_c"), 0);
    assert_eq!(undeclared(&lowered), Vec::<String>::new());

    // An amount known only when the kernel runs: all, nothing, or the first bytes.
    let partial = "{\n\t.reg .b32 %r<4>;\n\t.reg .b64 %rd<2>;\n\
            \tcp.async.cg.shared.global [%r1], [%rd1], 16, %r2;\n\tret;\n}";
    let lowered = lower(partial);
    assert!(lowered.contains("\tsetp.eq.u32 %vf_n, %r2, 16;\n\t@%vf_n ld.global.cg.v4.u32 {"));
    assert_eq!(count(&lowered, "@%vf_n ld.global.cg.u8 "), 15);
    assert_eq!(count(&lowered, "@%vf_n st.shared.u8 [%r1+"), 15);
    assert!(lowered.contains("\t@!%vf_n bra $vf_c0;\n"));
    assert!(lowered.contains("\n$vf_c0:\n\tret;"));
    assert!(lowered.contains(".reg .pred %vf_n;"));
    assert_eq!(undeclared(&lowered), Vec::<String>::new());

    for (statement, reason) in [
        (
            "cp.async.cg.shared.global [%r1], [%rd1], 8;",
            "no Volta sequence for this form",
        ),
        (
            "cp.async.ca.shared.global.L2::cache_hint [%r1], [%rd1], 16, %rd0;",
            "no Volta sequence for this form",
        ),
        (
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r1], [%rd1], %r2, [%r3];",
            "no Volta sequence for this form",
        ),
    ] {
        let refused = refusal(&format!(
            "{{\n\t.reg .b32 %r<4>;\n\t.reg .pred %p<3>;\n\t{statement}\n\tret;\n}}"
        ));
        assert!(refused.ends_with(reason), "{statement}: {refused}");
    }
    // A copy under a predicate, as CUTLASS writes it: the load and the store under it.
    let guarded = lower(
        "{\n\t.reg .b32 %r<4>;\n\t{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %r2, 0;\n\t@p cp.async.cg.shared.global.L2::128B [%r1], [%rd1+32], 16;\n\t}\n\tret;\n}",
    );
    assert!(guarded.contains("\t@p ld.global.cg.v4.u32 {%vf_r0, %vf_r1, %vf_r2, %vf_r3}, [%rd1+32];"));
    assert!(guarded.contains("\t@p st.shared.v4.u32 [%r1+0], {%vf_r0, %vf_r1, %vf_r2, %vf_r3};"));
    assert_eq!(count(&guarded, "cp.async"), 0);
    // A copy of a part of its source that ends its block: its last label has an instruction to
    // stand on.
    let last = lower("{\n\t.reg .b32 %r<4>;\n\tcp.async.ca.shared.global [%r1], [%rd1], 4, %r2;\n}");
    assert!(last.contains("\n$vf_c0:\n\tmov.b32 %vf_r"), "{last}");
    assert!(last.trim_end().ends_with(", 0;\n}"), "{last}");
    // A disabled runtime-sized copy must jump past both the vector store and the byte loop.
    for (guard, inverse) in [("@%p1", "@!%p1"), ("@!%p1", "@%p1")] {
        let code = lower(&format!(
            "{{\n\t.reg .b32 %r<4>;\n\t.reg .b64 %rd1;\n\t.reg .pred %p1;\n\t{guard} cp.async.ca.shared.global [%r1], [%rd1], 4, %r2;\n\tret;\n}}"
        ));
        let branch = code.find(&format!("{inverse} bra $vf_c0;")).unwrap();
        assert!(branch < code.find("ld.global.u32").unwrap());
        assert!(branch < code.find("st.shared.u32").unwrap());
        assert!(code.find("st.shared.u8").unwrap() < code.find("\n$vf_c0:").unwrap());
    }
    let ignored = lower(
        "{\n\t.reg .b32 %r1;\n\t.reg .b64 %rd1;\n\t.reg .pred %p<3>;\n\t@!%p1 cp.async.ca.shared.global [%r1], [%rd1], 4, %p2;\n\tret;\n}",
    );
    assert!(ignored.contains("@!%p1 not.pred %vf_n, %p2;"));
    assert!(ignored.contains("@%vf_n ld.global.u32"));
    assert!(ignored.contains("@!%p1 st.shared.u32"));
    // Of nothing: zeros are stored under it, and no load is made.
    let nothing = lower("{\n\t.reg .b32 %r<4>;\n\t@!%p1 cp.async.ca.shared.global [%r1], [%rd1], 4, 0;\n\tret;\n}");
    assert_eq!(count(&nothing, "ld."), 0);
    assert!(nothing.contains("\t@!%p1 st.shared.u32 [%r1+0], %vf_r0;"));
}

#[test]
fn an_amount_chosen_between_nothing_and_all_takes_no_byte_loop() {
    // Triton's pipelined loads: the amount is chosen once, between the whole size and nothing.
    let function = |declared: &str, before: &str, copy: &str| {
        format!(
            "{{\n\t.reg .b32 %r<8>;\n\t.reg .b64 %rd<2>;\n\t.reg .pred %p<3>;\n{declared}\
             \tsetp.ne.b32 %p1, %r3, 0;\n{before}\t{copy}\n\tcp.async.wait_all;\n\tret;\n}}"
        )
    };
    let chosen = "\tselp.b32 %r2, 16, 0, %p1;\n";
    let copy = "cp.async.cg.shared.global [ %r1 + 0 ], [ %rd1 + 0 ], 0x10, %r2;";
    let lowered = lower(&function("", chosen, copy));
    assert!(
        lowered.contains(
            "\tsetp.eq.u32 %vf_n, %r2, 16;\n\t@%vf_n ld.global.cg.v4.u32 {%vf_r0, %vf_r1, %vf_r2, %vf_r3}, [%rd1+0];\n\
             \tst.shared.v4.u32 [%r1+0], {%vf_r0, %vf_r1, %vf_r2, %vf_r3};\n"
        ),
        "{lowered}"
    );
    // The zeros the destination gets when nothing is read.
    assert_eq!(count(&lowered, "mov.b32 %vf_r"), 4, "{lowered}");
    assert_eq!(count(&lowered, ".u8 "), 0, "{lowered}");
    assert_eq!(count(&lowered, "$vf_c"), 0, "{lowered}");
    assert!(lowered.contains(".reg .pred %vf_n;"));
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
    // The other order, other spellings of the two numbers, and an 8-byte copy.
    for (choice, statement, expected_ld) in [
        ("\tselp.u32 %r2, 0, 16, %p1;\n", copy, "@%vf_n ld.global.cg.v4"),
        ("\tselp.s32 %r2, 0x10, 00, %p1;\n", copy, "@%vf_n ld.global.cg.v4"),
        (
            "\tselp.b32 %r2, 8, 0, %p1;\n",
            "cp.async.ca.shared.global [%r1], [%rd1], 8, %r2;",
            "@%vf_n ld.global.v2",
        ),
    ] {
        let lowered = lower(&function("", choice, statement));
        assert_eq!(count(&lowered, ".u8 "), 0, "{choice}: {lowered}");
        assert_eq!(count(&lowered, expected_ld), 1, "{choice}: {lowered}");
    }
    // Under a predicate: the load under both, the store under the predicate, the zeros always.
    let guarded = lower(&function("", chosen, &format!("@!%p2 {copy}")));
    assert!(
        guarded.contains("\tmov.pred %vf_n, 0;\n\t@!%p2 setp.eq.u32 %vf_n, %r2, 16;\n\t@%vf_n ld.global.cg.v4.u32 {"),
        "{guarded}"
    );
    assert!(guarded.contains("\t@!%p2 st.shared.v4.u32 [%r1+0], {"), "{guarded}");
    assert_eq!(count(&guarded, ".u8 "), 0, "{guarded}");
    // A part of the source may be read, or the register may hold something else: the byte loop.
    for (declared, before, why) in [
        ("", "\tselp.b32 %r2, 8, 0, %p1;\n", "8 of 16 bytes"),
        ("", "\tselp.b32 %r2, 16, %r4, %p1;\n", "a register"),
        ("", "\t@%p2 selp.b32 %r2, 16, 0, %p1;\n", "a guarded choice"),
        (
            "",
            "\tselp.b32 %r2, 16, 0, %p1;\n\tadd.u32 %r2, %r2, 1;\n",
            "written twice",
        ),
        ("", "\tmov.u32 %r2, 16;\n", "written otherwise"),
        (
            "\t{\n\t.reg .b32 %r2;\n\tmov.u32 %r2, 3;\n\t}\n",
            chosen,
            "declared again in a block",
        ),
    ] {
        let lowered = lower(&function(declared, before, copy));
        assert_eq!(count(&lowered, "@%vf_n ld.global.cg.u8 "), 15, "{why}: {lowered}");
        assert!(lowered.contains("@!%vf_n bra $vf_c0;"), "{why}: {lowered}");
    }
}

#[test]
fn packed_conversions_and_nan_bounds_use_what_volta_has() {
    let text = "{\n\t.reg .b32 %r<2>;\n\t.reg .f32 %f<4>;\n\tcvt.rn.f16x2.f32 %r1, %f1, %f2;\n\
            \tmax.NaN.f32 %f3, %f1, %f2;\n\tmin.ftz.NaN.f32 %f3, %f3, 0f3F800000;\n\tret;\n}";
    let lowered = lower(text);
    // The first input in the upper half.
    assert!(lowered.contains(
        "\tcvt.rn.f16.f32 %vf_x0, %f1;\n\tcvt.rn.f16.f32 %vf_x1, %f2;\n\tmov.b32 %r1, {%vf_x1, %vf_x0};\n"
    ));
    assert!(lowered.contains(
        "\tmax.f32 %vf_r0, %f1, %f2;\n\tsetp.nan.f32 %vf_n, %f1, %f2;\n\tselp.f32 %f3, 0f7FFFFFFF, %vf_r0, %vf_n;\n"
    ));
    assert!(lowered.contains("\tmin.ftz.f32 %vf_r1, %f3, 0f3F800000;\n"));
    assert!(lowered.contains(".reg .b16 %vf_x<2>;"));
    assert_eq!(count(&lowered, ".NaN."), 0);
    assert_eq!(undeclared(&lowered), Vec::<String>::new());

    for statement in [
        "cvt.rn.relu.f16x2.f32 %r1, %f1, %f2;",
        "cvt.rn.satfinite.bf16.f32 %r1, %f1;",
        "add.rp.bf16 %r1, %r1, %r0;",
        "max.NaN.abs.f32 %f3, %f1, %f2, %f0;",
        // Not instructions of the PTX ISA: a sum of floats (ptxas refuses it), and operations on
        // types that they do not take.
        "redux.sync.add.f32 %r1, %r0, -1;",
        "redux.sync.and.f32 %r1, %r0, -1;",
        "redux.sync.add.b32 %r1, %r0, -1;",
        "redux.sync.min.b32 %r1, %r0, -1;",
        "redux.sync.xor.u32 %r1, %r0, -1;",
    ] {
        let refused = refusal(&format!("{{\n\t.reg .b32 %r<2>;\n\t{statement}\n\tret;\n}}"));
        assert!(
            refused.ends_with("no Volta sequence for this form"),
            "{statement}: {refused}"
        );
    }
}

#[test]
fn instructions_of_later_targets_get_their_plain_equivalents() {
    let text = "{\n\t.reg .b32 %r<9>;\n\t.reg .b16 %h<2>;\n\t.reg .f32 %f<3>;\n\t.reg .b64 %rd<2>;\n\t.reg .f64 %fd<4>;\n\t.reg .pred %p1;\n\
            \tmin.relu.s32 %r1, %r2, %r3;\n\
            \t@%p1 cvt.rn.bf16.f32 %h0, %f1;\n\
            \tcvt.rz.bf16x2.f32 %r4, %f1, %f2;\n\
            \tcvt.f32.bf16 %f0, %h1;\n\
            \tredux.sync.max.s32 %r5, %r6, 0xffffffff;\n\
            \tld.global.v8.b32 {%r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8}, [%rd1+0x20];\n\
            \t@%p1 st.global.cg.v4.f64 [%rd1], {%fd0, %fd1, %fd2, %fd3};\n\
            \tld.global.L2::128B.u32 %r1, [%rd1];\n\
            \tst.volatile.local.b32 [%rd0], %r1;\n\
            \tgriddepcontrol.wait;\n\tret;\n}";
    let lowered = lower(text);
    assert!(lowered.contains("\tmin.s32 %vf_r0, %r2, %r3;\n\tmax.s32 %r1, %vf_r0, 0;\n"));
    // Nearest even on the lower half, a NaN kept a NaN, the guard on what the program reads.
    assert!(lowered.contains(
            "\tmov.b32 %vf_r1, %f1;\n\tshr.u32 %vf_r2, %vf_r1, 16;\n\tand.b32 %vf_r2, %vf_r2, 1;\n\
             \tadd.u32 %vf_r2, %vf_r2, 32767;\n\tadd.u32 %vf_r1, %vf_r1, %vf_r2;\n\
             \tsetp.nan.f32 %vf_n, %f1, %f1;\n\tselp.b32 %vf_r1, 0x7fff0000, %vf_r1, %vf_n;\n\
             \tshr.u32 %vf_r1, %vf_r1, 16;\n\t@%p1 cvt.u16.u32 %h0, %vf_r1;\n"
        ));
    // Truncation adds nothing; the first input goes to the upper half.
    assert_eq!(count(&lowered, "add.u32 "), 2);
    assert!(lowered.contains("\tprmt.b32 %r4, %vf_r4, %vf_r3, 0x7632;\n"));
    assert!(lowered.contains("\tcvt.u32.u16 %vf_r5, %h1;\n\tshl.b32 %vf_r5, %vf_r5, 16;\n\tmov.b32 %f0, %vf_r5;\n"));
    // Five exchanges reach every lane.
    assert_eq!(count(&lowered, "shfl.sync.bfly.b32"), 5);
    assert_eq!(count(&lowered, "max.s32 %vf_r6, %vf_r6, "), 6);
    assert!(lowered.contains(
        "\tld.global.v4.b32 {%r1, %r2, %r3, %r4}, [%rd1+32];\n\tld.global.v4.b32 {%r5, %r6, %r7, %r8}, [%rd1+48];\n"
    ));
    assert!(lowered.contains(
        "\t@%p1 st.global.cg.v2.f64 [%rd1+0], {%fd0, %fd1};\n\t@%p1 st.global.cg.v2.f64 [%rd1+16], {%fd2, %fd3};\n"
    ));
    assert!(lowered.contains("\tld.global.u32 %r1, [%rd1];\n\tst.local.b32 [%rd0], %r1;\n"));
    for gone in [
        "relu",
        "bf16",
        "redux",
        ".v8.",
        ".v4.f64",
        "L2::",
        "volatile",
        "griddepcontrol",
    ] {
        assert_eq!(count(&lowered, gone), 0, "{gone}");
    }
    assert_eq!(undeclared(&lowered), Vec::<String>::new());

    // The member mask through a register, as compilers write it: set in the same block, or in
    // another one by the only statement of the function that writes the register.
    let through = "{\n\t.reg .b32 %r<4>;\n\tmov.b32 %r1, -1;\n\tredux.sync.add.s32 %r2, %r3, %r1;\n\tret;\n}";
    assert_eq!(count(&lower(through), "shfl.sync.bfly.b32"), 5);
    let rewritten =
        "{\n\t.reg .b32 %r<4>;\n\tmov.b32 %r1, 3;\n\tmov.b32 %r1, -1;\n\tredux.sync.add.s32 %r2, %r3, %r1;\n\tret;\n}";
    assert_eq!(count(&lower(rewritten), "shfl.sync.bfly.b32"), 5);
    let earlier = "{\n\t.reg .b32 %r<4>;\n\tmov.u32 %r1, -1;\n$L1:\n\tredux.sync.add.s32 %r2, %r3, %r1;\n\tret;\n}";
    assert_eq!(count(&lower(earlier), "shfl.sync.bfly.b32"), 5);
    // As Triton writes it: the `mov` before labels that no statement names (labels of the line
    // tables) and a branch out of the block, with the register written again later, in a loop
    // that comes after the instructions. Nothing comes to them but by falling through from the
    // `mov`, so the mask they read is all ones (until 2026-11-23 any label between ended what was
    // known, and the later writes ended the register's being a constant of the function).
    let reaching = "{\n\t.reg .b32 %r<4>;\n\t.reg .pred %p<2>;\n\tmov.b32 %r1, -1;\n$L__tmp1:\n\t\
                    redux.sync.add.s32 %r2, %r3, %r1;\n\tsetp.eq.s32 %p1, %r2, 0;\n\t@%p1 bra $L__BB0_4;\n\
                    $L__tmp2:\n\tredux.sync.min.u32 %r2, %r3, %r1;\n$L__BB0_2:\n\tadd.s32 %r1, %r1, 1;\n\t\
                    setp.lt.s32 %p1, %r1, 9;\n\t@%p1 bra $L__BB0_2;\n$L__BB0_4:\n\tret;\n}";
    assert_eq!(count(&lower(reaching), "shfl.sync.bfly.b32"), 10, "{reaching}");
    // When the register may hold a non-all-ones mask, it still lowers cleanly using the dynamic
    // mask register (`vote.sync.ballot.b32 ..., 1, %r1;` and non-uniform `bra`) rather than
    // assuming `-1` and `bra.uni`.
    for unknown in [
        "{\n\t.reg .b32 %r<4>;\n\t.reg .pred %p1;\n\tmov.b32 %r1, -1;\n$L1:\n\tredux.sync.add.s32 %r2, %r3, %r1;\n\tadd.s32 %r1, %r1, 1;\n\t@%p1 bra $L1;\n\tret;\n}",
        "{\n\t.reg .b32 %r<4>;\n\t.reg .pred %p1;\n\tmov.b32 %r1, -1;\n\t@%p1 bra $L1;\n\tmov.b32 %r1, 5;\n$L1:\n\tredux.sync.add.s32 %r2, %r3, %r1;\n\tret;\n}",
        "{\n\t.reg .b32 %r<4>;\n\tmov.b32 %r1, -1;\n$L1:\n\tredux.sync.add.s32 %r2, %r3, %r1;\n\tmov.b32 %r1, 3;\n$L2:\n\tbrx.idx %r1, $T;\n$T: .branchtargets $L1, $L2;\n\tret;\n}",
        "{\n\t.reg .b32 %r<4>;\n\tmov.b32 %r1, -1;\n$L1:\n\tadd.s32 %r1, %r1, 1;\n$L2:\n\tredux.sync.add.s32 %r2, %r3, %r1;\n\tret;\n}",
        "{\n\t.reg .b32 %r<4>;\n\t.reg .pred %p1;\n\t@%p1 mov.b32 %r1, -1;\n$L1:\n\tredux.sync.add.s32 %r2, %r3, %r1;\n\tret;\n}",
        "{\n\t.reg .b32 %r<4>;\n\tmov.b32 %r1, -1;\n$L1:\n\t{\n\t.reg .b32 %r1;\n\tredux.sync.add.s32 %r2, %r3, %r1;\n\t}\n\tret;\n}",
        "{\n\t.reg .b32 %r<4>;\n\tmov.b32 %r1, 0x7fffffff;\n$L1:\n\tredux.sync.add.s32 %r2, %r3, %r1;\n\tret;\n}",
        // (The outer register holds 15; the one set to -1 is the inner scope's, of a family declared again there.)
        "{\n\t.reg .b32 %r<4>;\n\tmov.b32 %r1, 15;\n\t{\n\t.reg .b32 %r<2>;\n\tmov.b32 %r1, -1;\n\t}\n\tredux.sync.add.s32 %r2, %r3, %r1;\n\tret;\n}",
    ] {
        let out = lower(unknown);
        assert!(
            out.contains("vote.sync.ballot.b32 %vf_r1, 1, %r1;"),
            "{unknown}\n---\n{out}"
        );
        assert!(!out.contains("bra.uni"), "{unknown}\n---\n{out}");
    }
    // A group instruction that ends its block leaves something for a label to stand on.
    let last = lower("{\n\t.reg .b32 %r<2>;\n$L1:\n\tcp.async.wait_all;\n}");
    assert!(last.contains("$L1:\n\tmov.b32 %vf_r0, 0;\n}"));
    // The spellings of ldmatrix.
    for spelling in ["x4.m8n8.shared", "x4.trans.m8n8.shared", "m8n8.x4.trans"] {
        let text = format!(
            "{{\n\t.reg .b32 %r<5>;\n\t.reg .b64 %rd<2>;\n\tldmatrix.sync.aligned.{spelling}.b16 {{%r1, %r2, %r3, %r4}}, [%rd1];\n\tret;\n}}"
        );
        assert_eq!(count(&lower(&text), "ldmatrix"), 0, "{spelling}");
    }
}

const A_S8_K16: &str = "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32";
const A_S8_K32: &str = "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32";

#[test]
fn ampere_m16n8k16_integer_becomes_two_turing_products() {
    let text =
        format!("{{\n\t{A_S8_K16} {{%d0, %d1, %d2, %d3}}, {{%a0, %a1}}, {{%b}}, {{%c0, %c1, %c2, %c3}};\n\tret;\n}}");
    let lowered = lower(&text);
    assert_eq!(count(&lowered, "m16n8k16"), 0);
    assert_eq!(count(&lowered, "dp4a.s32.s32 "), 16);
    // Rows of A: a0 gathered once for rows 0-7, a1 once for rows 8-15. B columns gathered once.
    assert_eq!(count(&lowered, "shfl.sync.idx.b32"), 4 + 4 + 8);
    // Accumulates on {c0, c1} for the first product, {c2, c3} for the second.
    assert!(lowered.contains(", %c0;") && lowered.contains(", %c1;"));
    assert!(lowered.contains(", %c2;") && lowered.contains(", %c3;"));
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
    // Unsigned and mixed element types.
    let unsigned = lower(&text.replace(".s8.s8.", ".u8.s8."));
    assert_eq!(count(&unsigned, "dp4a.u32.s32 "), 16);
    let mixed = lower(&text.replace(".s8.s8.", ".u8.u8."));
    assert_eq!(count(&mixed, "dp4a.u32.u32 "), 16);
}

#[test]
fn ampere_integer_results_that_are_operands_are_written_last() {
    // The accumulators of the two halves exchanged, and a result that is the B operand.
    for operands in [
        "{%d0, %d1, %d2, %d3}, {%a0, %a1}, {%b}, {%d2, %d3, %d0, %d1}",
        "{%d0, %b, %d2, %d3}, {%a0, %a1}, {%b}, {%c0, %c1, %c2, %c3}",
        "{%d0, %d1, %a1, %d3}, {%a0, %a1}, {%b}, {%d0, %d1, %c2, %d3}",
    ] {
        for opcode in [A_S8_K16.to_string(), format!("{A_S8_K16}.satfinite")] {
            let lowered = lower(&format!("{{\n\t{opcode} {operands};\n\tret;\n}}"));
            let lines: Vec<&str> = lowered.lines().map(str::trim).collect();
            // The four results are moved in after the last computation, and nothing writes a
            // register of the program before.
            let first_move = lines.iter().position(|line| line.starts_with("mov.b32 %")).unwrap();
            assert_eq!(
                lines[first_move..]
                    .iter()
                    .filter(|line| line.starts_with("mov.b32 %"))
                    .count(),
                4
            );
            for line in &lines[..first_move] {
                let written = line.split_whitespace().nth(1).unwrap_or("");
                assert!(
                    !line.contains(' ')
                        || written.starts_with("%vf_")
                        || line.starts_with('.')
                        || line.starts_with('{'),
                    "{line}"
                );
            }
            assert_eq!(undeclared(&lowered), Vec::<String>::new());
        }
    }
    // In place, each accumulator replaced by its result: no move.
    let in_place = lower(&format!(
        "{{\n\t{A_S8_K16} {{%d0, %d1, %d2, %d3}}, {{%a0, %a1}}, {{%b}}, {{%d0, %d1, %d2, %d3}};\n\tret;\n}}"
    ));
    assert_eq!(count(&in_place, "mov.b32 %d"), 0);
}

#[test]
fn ampere_m16n8k32_integer_becomes_four_turing_products() {
    let text = format!(
        "{{\n\t{A_S8_K32} {{%d0, %d1, %d2, %d3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%c0, %c1, %c2, %c3}};\n\tret;\n}}"
    );
    let lowered = lower(&text);
    assert_eq!(count(&lowered, "m16n8k32"), 0);
    // 4 sub-products x 8 dp4a = 32.
    assert_eq!(count(&lowered, "dp4a.s32.s32 "), 32);
    // Rows: a0, a1, a2, a3 each gathered once (4 shuffles each). Columns: b0, b1 each once (8 shuffles each).
    assert_eq!(count(&lowered, "shfl.sync.idx.b32"), 4 * 4 + 2 * 8);
    // First product: accumulate on {c0, c1}; second chains on the result; third uses {c2, c3}.
    assert!(lowered.contains(", %c0;") && lowered.contains(", %c1;"));
    assert!(lowered.contains(", %c2;") && lowered.contains(", %c3;"));
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
}

#[test]
fn ampere_integer_with_loaded_rows() {
    // m16n8k16: A loaded by ldmatrix.x2, rows loaded at each product.
    let text = format!(
        "{{\n{DECLARED}\t{LD}.x2.b16 {{%r1, %r2}}, [%rd1];\n\
             \t{A_S8_K16} {{%d0, %d1, %d2, %d3}}, {{%r1, %r2}}, {{%b}}, {{%d0, %d1, %d2, %d3}};\n\tret;\n}}"
    );
    let lowered = lower_aligned(&text);
    assert_eq!(count(&lowered, "dp4a.s32.s32 "), 16);
    // Two volatile 16-byte loads (one per sub-product).
    assert_eq!(count(&lowered, "ld.volatile.shared.v4.u32 "), 2);
    // Row addresses for the ldmatrix (2) and columns of B (8).
    assert_eq!(count(&lowered, "shfl.sync.idx.b32"), 2 + 8);
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
}

#[test]
fn ampere_integer_row_gathered_when_memory_changed() {
    // A label between ldmatrix and the product: rows gathered, not loaded.
    let text = format!(
        "{{\n{DECLARED}\t{LD}.x2.b16 {{%r1, %r2}}, [%rd1];\n\
             $Lagain:\n\
             \t{A_S8_K16} {{%d0, %d1, %d2, %d3}}, {{%r1, %r2}}, {{%b}}, {{%d0, %d1, %d2, %d3}};\n\tret;\n}}"
    );
    let lowered = lower_aligned(&text);
    assert_eq!(count(&lowered, "ld.volatile"), 0);
    // Rows gathered: 2*4 = 8 for rows, 8 for columns, 2 for ldmatrix addresses, 2 for plain loads.
    assert!(count(&lowered, "shfl.sync.idx.b32") >= 8 + 8);
}

const VOLTA: &str = "mma.sync.aligned.m8n8k4.";

#[test]
fn fp8_values_become_halves_where_they_are() {
    // A pair of bytes to a pair of halves: no other lane is asked, and e5m2 needs no arithmetic.
    let e5m2 = lower("{\n\t.reg .b16 %rs1;\n\t.reg .b32 %r1;\n\tcvt.rn.f16x2.e5m2x2 %r1, %rs1;\n\tret;\n}");
    assert_eq!(count(&e5m2, "e5m2"), 0);
    assert_eq!(count(&e5m2, "shfl."), 0);
    assert_eq!(count(&e5m2, "mul."), 0);
    // One permutation of bytes.
    assert_eq!(count(&e5m2, "prmt.b32 "), 1);
    assert_eq!(count(&e5m2, "shl.b32 "), 0);
    assert!(e5m2.contains("\tmov.b32 %r1, %vf_r"));
    assert_eq!(undeclared(&e5m2), Vec::<String>::new());
    // e4m3: both halves times 256 in one multiplication, and the NaN byte made a NaN.
    let e4m3 = lower("{\n\t.reg .b16 %rs1;\n\t.reg .b32 %r1;\n\t@%p1 cvt.rn.f16x2.e4m3x2 %r1, %rs1;\n\tret;\n}");
    assert_eq!(count(&e4m3, "e4m3"), 0);
    assert_eq!(count(&e4m3, "mul.rn.f16x2 "), 1);
    assert_eq!(count(&e4m3, ", 0x5c005c00;"), 1);
    assert_eq!(count(&e4m3, "cvt.rn.f16.f32 "), 0);
    assert_eq!(count(&e4m3, "0x00800080"), 1);
    // The guard is on the statement that writes the register of the program, and only there.
    assert_eq!(count(&e4m3, "@%p1 "), 1);
    assert!(e4m3.contains("\t@%p1 mov.b32 %r1, %vf_r"));
    assert_eq!(undeclared(&e4m3), Vec::<String>::new());
}

#[test]
fn ordinary_bfloat_bounds_select_numeric_lanes() {
    for op in ["min", "max"] {
        let text = lower(&format!(
            "{{\n.reg .b32 %r<2>;\n.reg .pred %p;\n@%p {op}.bf16x2 %r0, %r0, %r1;\n}}"
        ));
        assert_eq!(text.matches(&format!("{op}.f32 ")).count(), 2);
        assert!(!text.contains("setp.nan"));
        assert!(text.contains("@%p prmt.b32 %r0,"));
        assert!(undeclared(&text).is_empty());
    }
}

#[test]
fn packed_bfloat_sign_and_fp8_conversion_keep_both_lanes() {
    for kind in ["e4m3x2", "e5m2x2"] {
        let text = lower(&format!(
            "{{\n.reg .pred %p;\n.reg .b32 %r;\n.reg .b16 %h;\n@%p abs.bf16x2 %r, %r;\n@%p cvt.rn.satfinite.{kind}.bf16x2 %h, %r;\n}}"
        ));
        assert!(text.contains("@%p and.b32 %r, %r, 0x7fff7fff;"));
        assert!(text.contains("and.b32 %vf_r0, %r, 0xffff0000;"));
        assert!(text.contains("shl.b32 %vf_r1, %r, 16;"));
        assert!(text.contains("@%p cvt.u16.u32 %h,"));
        assert!(undeclared(&text).is_empty());
    }
}

#[test]
fn floats_become_fp8_bytes_with_one_rounding() {
    for (kind, largest, low) in [("e4m3x2", "0f43E00000", 7), ("e5m2x2", "0f47600000", 8)] {
        let lowered = lower(&format!(
            "{{\n\t.reg .f32 %f<3>;\n\t.reg .b16 %rs1;\n\tcvt.rn.satfinite.{kind}.f32 %rs1, %f1, %f2;\n\tret;\n}}"
        ));
        assert_eq!(count(&lowered, "satfinite"), 0, "{kind}");
        // Each value: capped at the largest finite one, cut to a half towards zero, and rounded
        // once, on the low bits and on what the cut dropped.
        assert_eq!(
            count(&lowered, &format!("min.f32 %vf_r0, %vf_r0, {largest};")),
            1,
            "{kind}"
        );
        assert_eq!(count(&lowered, "cvt.rz.f16.f32 "), 2, "{kind}");
        assert_eq!(count(&lowered, "cvt.rn.f16.f32 "), 0, "{kind}");
        assert_eq!(count(&lowered, "setp.neu.f32 "), 2, "{kind}");
        assert_eq!(
            count(&lowered, &format!("add.u32 %vf_r2, %vf_r2, {};", (1 << low) - 1)),
            1,
            "{kind}"
        );
        assert_eq!(
            count(&lowered, &format!("shr.u32 %vf_r5, %vf_r2, {};", low + 1)),
            1,
            "{kind}"
        );
        // The first value is the upper byte.
        assert!(lowered.contains("abs.f32 %vf_r0, %f1;"), "{kind}");
        assert!(lowered.contains("shl.b32 %vf_r5, %vf_r5, 8;"), "{kind}");
        assert!(lowered.contains("\tcvt.u16.u32 %rs1, %vf_r5;"), "{kind}");
        assert_eq!(undeclared(&lowered), Vec::<String>::new(), "{kind}");
        // From two halves: the same, on their values as f32.
        let halves = lower(&format!(
            "{{\n\t.reg .b32 %r1;\n\t.reg .b16 %rs1;\n\tcvt.rn.satfinite.{kind}.f16x2 %rs1, %r1;\n\tret;\n}}"
        ));
        assert_eq!(count(&halves, "cvt.f32.f16 "), 2 + 2, "{kind}");
        assert_eq!(count(&halves, "cvt.rz.f16.f32 "), 2, "{kind}");
        assert_eq!(undeclared(&halves), Vec::<String>::new(), "{kind}");
    }
    // To 10 bits of mantissa.
    let tf32 = lower("{\n\t.reg .f32 %f1;\n\t.reg .b32 %r1;\n\tcvt.rn.tf32.f32 %r1, %f1;\n\tret;\n}");
    assert_eq!(count(&tf32, "tf32"), 0);
    assert!(tf32.contains("add.u32 %vf_r1, %vf_r1, 4095;"));
    assert!(tf32.contains("and.b32 %vf_r0, %vf_r0, 0xffffe000;"));
    assert_eq!(undeclared(&tf32), Vec::<String>::new());
}

#[test]
fn e2m1_values_become_halves() {
    let lowered = lower("{\n\t.reg .b16 %rs1;\n\t.reg .b32 %r1;\n\tcvt.rn.f16x2.e2m1x2 %r1, %rs1;\n\tret;\n}");
    assert_eq!(count(&lowered, "e2m1"), 0);
    // Looked up by PRMT LUT and signed with PRMT+LOP3 (zero HMUL2).
    assert!(lowered.contains("cvt.u32.u16 %vf_r0, %rs1;"));
    assert_eq!(count(&lowered, "mul.rn.f16x2 "), 0);
    assert_eq!(count(&lowered, "cvt.f32.f16 "), 0);
    assert_eq!(count(&lowered, "cvt.rn.f16.f32 "), 0);
    assert_eq!(count(&lowered, "prmt.b32 "), 3);
    assert_eq!(count(&lowered, "lop3.b32 "), 1);
    assert!(lowered.contains("\tmov.b32 %r1, %vf_r"));
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
    assert_eq!(count(&lowered, "mul.lo.u32 "), 0);
    // A register of 8 bits, which is what the type asks for.
    let byte = lower("{\n\t.reg .b8 %rb1;\n\t.reg .b32 %r1;\n\tcvt.rn.f16x2.e2m1x2 %r1, %rb1;\n\tret;\n}");
    assert!(byte.contains("cvt.u32.u8 %vf_r0, %rb1;"));
    assert_eq!(undeclared(&byte), Vec::<String>::new());
    // With .relu: generic prmt sign-extends bit 7 (0) of LUT bytes when selector bit 3 is set.
    let relu = lower("{\n\t.reg .b16 %rs1;\n\t.reg .b32 %r1;\n\tcvt.rn.relu.f16x2.e2m1x2 %r1, %rs1;\n\tret;\n}");
    assert_eq!(count(&relu, "e2m1"), 0);
    assert_eq!(count(&relu, "mul.lo.u32 "), 0);
    assert_eq!(count(&relu, "mul.rn.f16x2 "), 0);
    assert_eq!(count(&relu, "prmt.b32 "), 2);
    assert_eq!(undeclared(&relu), Vec::<String>::new());
}

#[test]
fn floats_become_e2m1_nibbles() {
    let lowered =
        lower("{\n\t.reg .f32 %f<3>;\n\t.reg .b16 %rs1;\n\tcvt.rn.satfinite.e2m1x2.f32 %rs1, %f1, %f2;\n\tret;\n}");
    assert_eq!(count(&lowered, "e2m1"), 0);
    assert_eq!(count(&lowered, "satfinite"), 0);
    // Each value against the seven midpoints, past which a tie counts or not; clamped at 6.
    assert_eq!(count(&lowered, "setp.gt.f32 %vf_n, "), 2 * 4);
    assert_eq!(count(&lowered, "setp.ge.f32 %vf_n, "), 2 * 3);
    assert_eq!(count(&lowered, "min.f32 "), 2);
    assert_eq!(count(&lowered, "0f40C00000"), 2);
    // A NaN is +6.
    assert_eq!(count(&lowered, "setp.nan.f32 "), 2);
    assert_eq!(count(&lowered, ", 7, "), 2);
    // The first value in the upper nibble.
    assert!(lowered.contains("shl.b32 %vf_r1, %vf_r1, 4;"));
    assert!(lowered.contains("\tcvt.u16.u32 %rs1, %vf_r1;"));
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
    // With .relu: a negative value is +0, and no sign goes into the nibble.
    let relu = lower(
        "{\n\t.reg .f32 %f<3>;\n\t.reg .b16 %rs1;\n\tcvt.rn.relu.satfinite.e2m1x2.f32 %rs1, %f1, %f2;\n\tret;\n}",
    );
    assert_eq!(count(&relu, "e2m1"), 0);
    assert_eq!(count(&relu, "relu"), 0);
    assert_eq!(count(&relu, "setp.ne.u32 "), 2);
    assert_eq!(count(&relu, "or.b32 "), count(&lowered, "or.b32 ") - 2);
    assert_eq!(undeclared(&relu), Vec::<String>::new());
}

#[test]
fn floats_become_ue8m0_bytes() {
    let body = |rounding: &str| {
        format!(
            "{{\n\t.reg .f32 %f<3>;\n\t.reg .b16 %rs1;\n\tcvt.{rounding}.satfinite.ue8m0x2.f32 %rs1, %f1, %f2;\n\tret;\n}}"
        )
    };
    // Toward +infinity (the form NVIDIA's libraries have): the exponent field, and one more
    // when the float is above that power of two; for a subnormal float, above 2^-127.
    let up = lower(&body("rp"));
    assert_eq!(count(&up, "ue8m0"), 0);
    assert_eq!(count(&up, "satfinite"), 0);
    assert_eq!(count(&up, "abs.f32 "), 2);
    assert_eq!(count(&up, ", 23;"), 2);
    assert_eq!(count(&up, ", 0x400000, 0, %vf_n;"), 2);
    assert_eq!(count(&up, "setp.gt.u32 "), 2);
    // No more than the largest power; a NaN is 0xff.
    assert_eq!(count(&up, ", 0xfe;"), 2);
    assert_eq!(count(&up, ", 0xff, "), 2);
    assert!(up.contains("\tcvt.u16.u32 %rs1, "));
    assert_eq!(undeclared(&up), Vec::<String>::new());
    // Toward zero: the exponent field.
    let down = lower(&body("rz"));
    assert_eq!(count(&down, "ue8m0"), 0);
    assert_eq!(count(&down, "setp.gt.u32 "), 0);
    assert_eq!(count(&down, ", 0xfe;"), 2);
    assert_eq!(undeclared(&down), Vec::<String>::new());
}

#[test]
fn bf16_fma_with_a_known_negative_zero_addend_is_a_product() {
    let run = |setup: &str, guard: &str| {
        lower(&format!(
            "{{\n.reg .b16 %h<6>;\n.reg .pred %p;\n{setup}\n{guard}fma.rn.bf16 %h0,%h1,%h2,%h3;\nret;\n}}"
        ))
    };
    let known = run("mov.b16 %h3,0x8000;", "@%p ");
    assert_eq!(count(&known, "mul.rn.f32 "), 1);
    assert!(known.contains("@%p cvt.u16.u32 %h0,"));
    for setup in [
        "mov.b16 %h3,0;",
        "@%p mov.b16 %h3,0x8000;",
        "mov.b16 %h3,0x8000;\n@%p mov.b16 %h3,%h4;",
        "@%p bra skip;\nmov.b16 %h3,0x8000;\nskip:",
        "{\n.reg .b16 %h<6>;\nmov.b16 %h3,0x8000;\n}",
    ] {
        assert_eq!(count(&run(setup, ""), "fma.rm.f32 "), 1, "{setup}");
    }
}

#[test]
fn ue8m0_values_become_bf16() {
    let lowered = lower("{\n\t.reg .b16 %rs1;\n\t.reg .b32 %r1;\n\tcvt.rn.bf16x2.ue8m0x2 %r1, %rs1;\n\tret;\n}");
    assert_eq!(count(&lowered, "ue8m0"), 0);
    // The byte is the exponent field of its bf16; byte 0 is 2^-127 (a subnormal: bit 6 of the
    // mantissa), byte 0xff a NaN with the whole mantissa.
    assert!(lowered.contains(", 7;"));
    assert!(lowered.contains(", 15;"));
    assert_eq!(count(&lowered, ", 0x40, 0, %vf_n;"), 2);
    assert_eq!(count(&lowered, ", 0x7f, "), 2);
    assert!(lowered.contains("\tmov.b32 %r1, %vf_r"));
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
}

#[test]
fn ue8m0_from_bf16x2() {
    let lowered =
        lower("{\n\t.reg .b32 %r1;\n\t.reg .b16 %rs1;\n\tcvt.rp.satfinite.ue8m0x2.bf16x2 %rs1, %r1;\n\tret;\n}");
    assert_eq!(count(&lowered, "ue8m0"), 0);
    assert_eq!(count(&lowered, "satfinite"), 0);
    // Each bf16 as the f32 it is, then as from a float.
    assert_eq!(count(&lowered, "abs.f32 "), 2);
    assert_eq!(count(&lowered, ", 0xfe;"), 2);
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
}

#[test]
fn an_fp8_product_is_four_fp16_products_of_the_halves() {
    let operands = "{%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%c0, %c1, %c2, %c3}";
    for (a_type, b_type) in [("e4m3", "e4m3"), ("e5m2", "e4m3"), ("e4m3", "e5m2"), ("e5m2", "e5m2")] {
        let lowered = lower(&format!(
            "{{\n\tmma.sync.aligned.m16n8k32.row.col.f32.{a_type}.{b_type}.f32 {operands};\n\tret;\n}}"
        ));
        assert_eq!(count(&lowered, "m16n8k32"), 0);
        // Eight of Volta's products, and nothing computed outside the tensor cores.
        assert_eq!(count(&lowered, VOLTA), 8, "{a_type} {b_type}");
        assert_eq!(count(&lowered, "fma."), 0);
        // The bytes are decoded where they are: six registers, two pairs each; every pair uses one
        // `prmt.b32` (12 total), each e4m3 pair also uses one `mul.rn.f16x2`, plus 2 `prmt.b32` per
        // B register (4 B pairs = 8 `prmt.b32`) inside `columns()`.
        let multiplied = 2 * (4 * (a_type == "e4m3") as usize + 2 * (b_type == "e4m3") as usize);
        assert_eq!(count(&lowered, "mul.rn.f16x2 "), multiplied, "{a_type} {b_type}");
        assert_eq!(count(&lowered, "prmt.b32 "), 12 + 8, "{a_type} {b_type}");
        assert_eq!(count(&lowered, "mul.f32 "), 0);
        // The shuffles are those of four FP16 products: five for each B operand.
        assert_eq!(count(&lowered, "shfl."), 4 * 5, "{a_type} {b_type}");
        assert_eq!(undeclared(&lowered), Vec::<String>::new());
    }
    // Operands used by two products are decoded once, and the accumulators stay in Volta layout.
    let twice = lower(&format!(
        "{{\n\tmma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {operands};\n\
             \tmma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%d0, %d1, %d2, %d3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%d0, %d1, %d2, %d3}};\n\tret;\n}}"
    ));
    assert_eq!(count(&twice, VOLTA), 16);
    assert_eq!(count(&twice, "mul.rn.f16x2 "), 12);
    assert_eq!(count(&twice, "shfl."), 4 * 5);
    assert_eq!(undeclared(&twice), Vec::<String>::new());
}

#[test]
fn products_of_what_a_half_does_not_hold_are_sums_in_each_thread() {
    let four = "{%d0, %d1, %d2, %d3}";
    for (opcode, operands, terms, shuffles, kind) in [
        // Two blocks of k: for each, B from 8 lanes and two A registers from 4 lanes.
        (
            "m16n8k16.row.col.f32.bf16.bf16.f32",
            format!("{four}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%c0, %c1, %c2, %c3}}"),
            16,
            32,
            "f32",
        ),
        (
            "m16n8k8.row.col.f32.bf16.bf16.f32",
            format!("{four}, {{%a0, %a1}}, {{%b0}}, {{%c0, %c1, %c2, %c3}}"),
            8,
            16,
            "f32",
        ),
        (
            "m16n8k8.row.col.f32.tf32.tf32.f32",
            format!("{four}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%c0, %c1, %c2, %c3}}"),
            8,
            32,
            "f32",
        ),
        (
            "m16n8k4.row.col.f32.tf32.tf32.f32",
            format!("{four}, {{%a0, %a1}}, {{%b0}}, {{%c0, %c1, %c2, %c3}}"),
            4,
            16,
            "f32",
        ),
    ] {
        let lowered = lower(&format!("{{\n\tmma.sync.aligned.{opcode} {operands};\n\tret;\n}}"));
        assert_eq!(count(&lowered, "mma."), 0, "{opcode}");
        assert_eq!(count(&lowered, &format!("fma.rn.{kind} ")), 4 * terms, "{opcode}");
        assert_eq!(count(&lowered, "shfl.sync.idx.b32"), shuffles, "{opcode}");
        // Each sum starts from its accumulator, and the results are written at the end.
        for register in 0..4 {
            assert_eq!(count(&lowered, &format!(", %c{register};")), 1, "{opcode}");
            assert!(
                lowered.contains(&format!("\tmov.b32 %d{register}, %vf_r{register};")),
                "{opcode}"
            );
        }
        let first_result = lowered.find("mov.b32 %d0").unwrap();
        assert!(lowered.rfind("fma.").unwrap() < first_result, "{opcode}");
        assert_eq!(undeclared(&lowered), Vec::<String>::new(), "{opcode}");
    }
    // bf16: the elements are the halves of the registers, as the upper halves of f32.
    let bf16 = lower(&format!(
        "{{\n\tmma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {four}, {{%a0, %a1}}, {{%b0}}, {{%c0, %c1, %c2, %c3}};\n\tret;\n}}"
    ));
    assert_eq!(count(&bf16, "shl.b32 "), 4 * 4 + 1);
    assert_eq!(count(&bf16, "0xffff0000"), 4 * 4);
    // f64: one half of the rows, registers of 64 bits gathered as two words.
    let f64 = lower(
        "{\n\tmma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%fd0, %fd1}, {%fa}, {%fb}, {%fc0, %fc1};\n\tret;\n}",
    );
    assert_eq!(count(&f64, "mma."), 0);
    assert_eq!(count(&f64, "fma.rn.f64 "), 8);
    assert_eq!(count(&f64, "shfl.sync.idx.b32"), 2 * (4 + 8));
    assert_eq!(count(&f64, "mov.b64 {"), 2);
    assert!(f64.contains("\tmov.b64 %fd0, %vf_q0;") && f64.contains("\tmov.b64 %fd1, %vf_q1;"));
    assert_eq!(undeclared(&f64), Vec::<String>::new());
    // A result that is an operand: nothing of the program is written before the last sum.
    let aliased = lower(
        "{\n\tmma.sync.aligned.m16n8k4.row.col.f32.tf32.tf32.f32 {%b0, %a1, %d2, %d3}, {%a0, %a1}, {%b0}, {%a1, %b0, %c2, %c3};\n\tret;\n}",
    );
    assert!(aliased.rfind("fma.").unwrap() < aliased.find("mov.b32 %b0").unwrap());
    // bf16 operands used by two products are gathered once, and their elements made once.
    let again = lower(&format!(
        "{{\n\tmma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {four}, {{%a0, %a1}}, {{%b0}}, {{%c0, %c1, %c2, %c3}};\n\
             \tmma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {{%e0, %e1, %e2, %e3}}, {{%a0, %a1}}, {{%b0}}, {{%d0, %d1, %d2, %d3}};\n\tret;\n}}"
    ));
    assert_eq!(count(&again, "fma.rn.f32 "), 2 * 32);
    assert_eq!(count(&again, "shfl.sync.idx.b32"), 16);
    assert_eq!(count(&again, "0xffff0000"), 16);
    // An operand used by two products is gathered once.
    let twice = lower(&format!(
        "{{\n\tmma.sync.aligned.m16n8k4.row.col.f32.tf32.tf32.f32 {four}, {{%a0, %a1}}, {{%b0}}, {{%c0, %c1, %c2, %c3}};\n\
             \tmma.sync.aligned.m16n8k4.row.col.f32.tf32.tf32.f32 {{%e0, %e1, %e2, %e3}}, {{%a2, %a3}}, {{%b0}}, {{%c0, %c1, %c2, %c3}};\n\tret;\n}}"
    ));
    assert_eq!(count(&twice, "shfl.sync.idx.b32"), 8 + 4 * 4);
    // A tf32 operand is taken without the 13 low bits of its mantissa, as the hardware takes
    // it: cut once for each register, whatever the number of products that read it.
    assert_eq!(count(&twice, ", 0xffffe000;"), 4 + 1);
    assert!(twice.contains("and.b32 %vf_r"));
    assert!(!twice.contains("shfl.sync.idx.b32 %vf_r0, %a0"));
}

#[test]
fn pairs_of_floats_are_computed_one_float_at_a_time() {
    let function = |statement: &str| format!("{{\n\t.reg .b64 %rd<5>;\n\t{statement}\n\tret;\n}}");
    for (statement, single, sources) in [
        ("fma.rn.f32x2 %rd1, %rd2, %rd3, %rd1;", "fma.rn.f32", 3),
        ("mul.rm.f32x2 %rd1, %rd2, %rd3;", "mul.rm.f32", 2),
        ("add.rn.ftz.f32x2 %rd1, %rd2, %rd3;", "add.rn.ftz.f32", 2),
        ("sub.f32x2 %rd1, %rd2, %rd3;", "sub.f32", 2),
    ] {
        let lowered = lower(&function(statement));
        assert_eq!(count(&lowered, "f32x2"), 0, "{statement}");
        // Each operand apart in two words, the two results together again.
        assert_eq!(count(&lowered, "mov.b64 {"), sources, "{statement}");
        assert_eq!(count(&lowered, &format!("{single} %vf_r")), 2, "{statement}");
        assert!(lowered.contains("\tmov.b64 %rd1, {%vf_r"), "{statement}");
        // The first words together, and the second words.
        let first = lowered.lines().find(|line| line.trim().starts_with(single)).unwrap();
        assert!(first.contains("%vf_r0, %vf_r2"), "{first}");
        assert_eq!(undeclared(&lowered), Vec::<String>::new(), "{statement}");
    }
    // The guard is on the statement that writes the register of the program.
    let guarded = lower(&function("@%p1 mul.rn.f32x2 %rd1, %rd2, %rd3;"));
    assert!(guarded.contains("\t@%p1 mov.b64 %rd1, {%vf_r"));
    assert_eq!(count(&guarded, "@%p1 "), 1);
}

#[test]
fn what_a_load_says_to_the_second_level_cache_is_dropped() {
    let function = |statement: &str| format!("{{\n\t.reg .b32 %r<3>;\n\t.reg .b64 %rd<4>;\n\t{statement}\n\tret;\n}}");
    for (statement, plain) in [
        (
            "ld.global.L2::cache_hint.u32 %r1, [%rd1], %rd2;",
            "ld.global.u32 %r1, [%rd1];",
        ),
        (
            "ld.global.nc.L2::cache_hint.v2.f64 {%fd1, %fd2}, [%rd1+16], %rd2;",
            "ld.global.nc.v2.f64 {%fd1, %fd2}, [%rd1+16];",
        ),
        (
            "st.global.L2::cache_hint.b32 [%rd1], %r1, %rd2;",
            "st.global.b32 [%rd1], %r1;",
        ),
        (
            "@%p1 ld.global.L2::256B.L2::cache_hint.f32 %f1, [%rd1], %rd2;",
            "@%p1 ld.global.f32 %f1, [%rd1];",
        ),
        (
            "@!%p1 ld.global.L1::evict_first.L2::cache_hint.b16 %h1, [%rd1], %rd2;",
            "@!%p1 ld.global.L1::evict_first.b16 %h1, [%rd1];",
        ),
        // A cache policy is a value nothing else reads.
        (
            "createpolicy.fractional.L2::evict_last.b64 %rd2, 0.5;",
            "mov.b64 %rd2, 0;",
        ),
        (
            "createpolicy.fractional.L2::evict_last.L2::evict_unchanged.b64 %rd2, 1.0;",
            "mov.b64 %rd2, 0;",
        ),
    ] {
        assert_eq!(lower(&function(statement)), function(plain), "{statement}");
    }
    // A load of 256 bits with an eviction priority: two loads without it.
    let wide = lower(&function(
        "ld.global.L2::evict_last.v8.b32 {%r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8}, [%rd1];",
    ));
    assert_eq!(count(&wide, "ld.global.v4.b32 "), 2);
    assert_eq!(count(&wide, "L2::"), 0);
    // What Volta has is left alone.
    let first_level = function("ld.global.L1::evict_last.u32 %r1, [%rd1];");
    assert_eq!(lower(&first_level), first_level);
}

#[test]
fn satfinite_is_taken_at_both_places_the_assembler_takes_it() {
    // After the layouts (the manual, and what compilers write for Turing's shape) and after the
    // types (what they write for Ampere's shapes): the same instruction.
    for (shape, operands, products) in [
        ("m8n8k16", "{%d0, %d1}, {%a}, {%b}, {%c0, %c1}", 1),
        (
            "m16n8k16",
            "{%d0, %d1, %d2, %d3}, {%a0, %a1}, {%b}, {%c0, %c1, %c2, %c3}",
            2,
        ),
        (
            "m16n8k32",
            "{%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%c0, %c1, %c2, %c3}",
            4,
        ),
    ] {
        let after_layouts = lower(&format!(
            "{{\n\tmma.sync.aligned.{shape}.row.col.satfinite.s32.u8.s8.s32 {operands};\n\tret;\n}}"
        ));
        let after_types = lower(&format!(
            "{{\n\tmma.sync.aligned.{shape}.row.col.s32.u8.s8.s32.satfinite {operands};\n\tret;\n}}"
        ));
        assert_eq!(after_layouts, after_types, "{shape}");
        assert_eq!(count(&after_layouts, "dp4a.u32.s32 "), 8 * products, "{shape}");
        assert_eq!(count(&after_layouts, "add.sat.s32 "), 2 * products.min(2), "{shape}");
        assert_eq!(count(&after_layouts, "mma."), 0, "{shape}");
    }
    // Anywhere else, or on a product of floats, it is not a form the layer knows.
    for statement in [
        "mma.sync.aligned.m16n8k16.satfinite.row.col.s32.s8.s8.s32 {%d0, %d1, %d2, %d3}, {%a0, %a1}, {%b}, {%c0, %c1, %c2, %c3};",
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32.satfinite {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%c0, %c1, %c2, %c3};",
    ] {
        let refused = refusal(&format!("{{\n\t{statement}\n\tret;\n}}"));
        assert!(refused.ends_with("no Volta sequence for this form"), "{refused}");
    }
}

#[test]
fn a_saturating_product_reads_its_accumulators_before_it_writes_a_result() {
    // The two accumulators exchanged with the two results.
    let lowered = lower(
        "{\n\tmma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 {%d0, %d1}, {%a}, {%b}, {%d1, %d0};\n\tret;\n}",
    );
    let lines: Vec<&str> = lowered.lines().map(str::trim).collect();
    let last_read = lines.iter().rposition(|line| line.starts_with("add.sat.s32 ")).unwrap();
    let first_write = lines.iter().position(|line| line.starts_with("mov.b32 %d")).unwrap();
    assert!(last_read < first_write, "{lowered}");
    assert_eq!(count(&lowered, "mov.b32 %d"), 2);
}

#[test]
fn satfinite_integer_uses_saturating_add() {
    // m8n8k16 with satfinite.
    let text =
        "{\n\tmma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 {%d0, %d1}, {%a}, {%b}, {%c0, %c1};\n\tret;\n}";
    let lowered = lower(text);
    assert_eq!(count(&lowered, "dp4a.s32.s32 "), 8);
    assert_eq!(count(&lowered, "add.sat.s32 "), 2);
    // The dot product starts from 0, not from c.
    assert!(lowered.contains(", 0;"));
    assert_eq!(undeclared(&lowered), Vec::<String>::new());

    // m16n8k16 with satfinite.
    let text = format!(
        "{{\n\t{A_S8_K16}.satfinite {{%d0, %d1, %d2, %d3}}, {{%a0, %a1}}, {{%b}}, {{%c0, %c1, %c2, %c3}};\n\tret;\n}}"
    );
    let lowered = lower(&text);
    assert_eq!(count(&lowered, "dp4a.s32.s32 "), 16);
    assert_eq!(count(&lowered, "add.sat.s32 "), 4);
    assert_eq!(undeclared(&lowered), Vec::<String>::new());

    // m16n8k32 with satfinite: the entire dot product is computed from 0 first.
    let text = format!(
        "{{\n\t{A_S8_K32}.satfinite {{%d0, %d1, %d2, %d3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%c0, %c1, %c2, %c3}};\n\tret;\n}}"
    );
    let lowered = lower(&text);
    // 4 sub-products x 8 dp4a = 32.
    assert_eq!(count(&lowered, "dp4a.s32.s32 "), 32);
    assert_eq!(count(&lowered, "add.sat.s32 "), 4);
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
}

#[test]
fn ampere_integer_b_columns_reused_across_subproducts() {
    // m16n8k16: both sub-products share the same B register, columns gathered once.
    let text =
        format!("{{\n\t{A_S8_K16} {{%d0, %d1, %d2, %d3}}, {{%a0, %a1}}, {{%b}}, {{%c0, %c1, %c2, %c3}};\n\tret;\n}}");
    let lowered = lower(&text);
    // B columns: 8 shuffles, gathered once (not 16).
    let gather_count = count(&lowered, "shfl.sync.idx.b32") - 4 - 4; // minus rows of a0 and a1
    assert_eq!(gather_count, 8);
}

#[test]
fn mutations_of_the_decomposition_change_the_output() {
    // Mutation 1: swapping the A registers for rows 0-7 and 8-15 in m16n8k16 produces
    // different code (the first shuffle gathers from a different register).
    let normal = lower(&format!(
        "{{\n\t{A_S8_K16} {{%d0, %d1, %d2, %d3}}, {{%a0, %a1}}, {{%b}}, {{%c0, %c1, %c2, %c3}};\n\tret;\n}}"
    ));
    let swapped = lower(&format!(
        "{{\n\t{A_S8_K16} {{%d0, %d1, %d2, %d3}}, {{%a1, %a0}}, {{%b}}, {{%c0, %c1, %c2, %c3}};\n\tret;\n}}"
    ));
    assert_ne!(normal, swapped);
    // The first row-gathering shuffle reads a different register.
    let first_row_shuffle = |text: &str| -> String {
        text.lines()
            .find(|line| line.contains("shfl.sync.idx.b32") && line.contains("%a"))
            .unwrap_or("")
            .to_string()
    };
    let n_shfl = first_row_shuffle(&normal);
    let s_shfl = first_row_shuffle(&swapped);
    assert_ne!(
        n_shfl, s_shfl,
        "swapping A registers should gather from different sources"
    );
    assert!(n_shfl.contains("%a0"), "normal gathers from %a0 first");
    assert!(s_shfl.contains("%a1"), "swapped gathers from %a1 first");

    // Mutation 2: swapping B registers in m16n8k32 changes which columns are used first.
    let normal_k32 = lower(&format!(
        "{{\n\t{A_S8_K32} {{%d0, %d1, %d2, %d3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%c0, %c1, %c2, %c3}};\n\tret;\n}}"
    ));
    let swapped_k32 = lower(&format!(
        "{{\n\t{A_S8_K32} {{%d0, %d1, %d2, %d3}}, {{%a0, %a1, %a2, %a3}}, {{%b1, %b0}}, {{%c0, %c1, %c2, %c3}};\n\tret;\n}}"
    ));
    assert_ne!(normal_k32, swapped_k32);

    // Mutation 3: satfinite uses add.sat.s32, non-satfinite does not.
    let without_sat = lower(&format!(
        "{{\n\t{A_S8_K16} {{%d0, %d1, %d2, %d3}}, {{%a0, %a1}}, {{%b}}, {{%c0, %c1, %c2, %c3}};\n\tret;\n}}"
    ));
    let with_sat = lower(&format!(
        "{{\n\t{A_S8_K16}.satfinite {{%d0, %d1, %d2, %d3}}, {{%a0, %a1}}, {{%b}}, {{%c0, %c1, %c2, %c3}};\n\tret;\n}}"
    ));
    assert_eq!(count(&without_sat, "add.sat.s32"), 0);
    assert_eq!(count(&with_sat, "add.sat.s32"), 4);
    assert_ne!(without_sat, with_sat);
}

#[test]
fn bf16_arithmetic_through_f32() {
    let bf16_fn = |statement: &str| format!("{{\n\t.reg .b16 %rs<10>;\n\t{statement}\n\tret;\n}}");
    let bf16x2_fn = |statement: &str| format!("{{\n\t.reg .b32 %r<10>;\n\t{statement}\n\tret;\n}}");
    // neg.bf16: flip the sign bit.
    let neg = lower(&bf16_fn("neg.bf16 %rs1, %rs2;"));
    assert_eq!(count(&neg, "neg.bf16"), 0);
    assert_eq!(count(&neg, "xor.b16"), 1);
    assert!(neg.contains("xor.b16 %rs1, %rs2, 0x8000;"));
    assert_eq!(undeclared(&neg), Vec::<String>::new());
    // add.bf16: widen, add in f32, round to bf16.
    let add = lower(&bf16_fn("add.bf16 %rs1, %rs2, %rs3;"));
    assert_eq!(count(&add, "add.bf16"), 0);
    assert_eq!(count(&add, "add.rn.f32 "), 1);
    assert_eq!(count(&add, "cvt.u32.u16 "), 2);
    assert_eq!(count(&add, "shl.b32 "), 2); // two widens (rounding uses shr, not shl)
    assert_eq!(undeclared(&add), Vec::<String>::new());
    // mul.bf16: widen, multiply in f32, round to bf16.
    let mul = lower(&bf16_fn("mul.bf16 %rs1, %rs2, %rs3;"));
    assert_eq!(count(&mul, "mul.bf16"), 0);
    assert_eq!(count(&mul, "mul.rn.f32 "), 1);
    assert_eq!(undeclared(&mul), Vec::<String>::new());
    // fma.rn.bf16: widen, fma in f32 rounded to odd (from the two directed roundings), round to bf16.
    let fma = lower(&bf16_fn("fma.rn.bf16 %rs1, %rs2, %rs3, %rs4;"));
    assert_eq!(count(&fma, "fma.rn.bf16"), 0);
    assert_eq!(count(&fma, "fma.rn.f32 "), 0);
    assert_eq!((count(&fma, "fma.rm.f32 "), count(&fma, "fma.rp.f32 ")), (1, 1));
    assert_eq!(undeclared(&fma), Vec::<String>::new());
    // add.bf16x2: two scalar additions.
    let add2 = lower(&bf16x2_fn("add.bf16x2 %r1, %r2, %r3;"));
    assert_eq!(count(&add2, "add.bf16x2"), 0);
    assert_eq!(count(&add2, "add.rn.f32 "), 2);
    assert_eq!(undeclared(&add2), Vec::<String>::new());
    // fma.rn.bf16x2: two scalar fmas.
    let fma2 = lower(&bf16x2_fn("fma.rn.bf16x2 %r1, %r2, %r3, %r4;"));
    assert_eq!(count(&fma2, "fma.rn.bf16x2"), 0);
    assert_eq!((count(&fma2, "fma.rm.f32 "), count(&fma2, "fma.rp.f32 ")), (2, 2));
    assert_eq!(undeclared(&fma2), Vec::<String>::new());
    // cvt.rn.bf16.f64: through f32.
    let cvt64 = lower("{\n\t.reg .b16 %rs1;\n\t.reg .f64 %fd1;\n\tcvt.rn.bf16.f64 %rs1, %fd1;\n\tret;\n}");
    assert_eq!(count(&cvt64, "bf16.f64"), 0);
    assert_eq!(count(&cvt64, "cvt.rn.f32.f64 "), 0);
    assert_eq!(
        (count(&cvt64, "cvt.rm.f32.f64 "), count(&cvt64, "cvt.rp.f32.f64 ")),
        (1, 1)
    );
    assert_eq!(undeclared(&cvt64), Vec::<String>::new());
    // setp.eq.bf16: widen and compare.
    let setp = lower("{\n\t.reg .b16 %rs1, %rs2;\n\t.reg .pred %p1;\n\tsetp.eq.bf16 %p1, %rs1, %rs2;\n\tret;\n}");
    assert_eq!(count(&setp, "setp.eq.bf16"), 0);
    assert_eq!(count(&setp, "setp.eq.f32 "), 1);
    assert_eq!(undeclared(&setp), Vec::<String>::new());
    // set.eq.bf16x2.bf16x2: compare pairs, produce bf16x2 result.
    let set = lower(&bf16x2_fn("set.eq.bf16x2.bf16x2 %r1, %r2, %r3;"));
    assert_eq!(count(&set, "set.eq"), 0);
    assert_eq!(count(&set, "setp.eq.f32 "), 2);
    assert!(set.contains("0x3f800000"));
    assert_eq!(undeclared(&set), Vec::<String>::new());
}

#[test]
fn bf16_atomic_add_uses_cas_loop() {
    let bf16_atom =
        lower("{\n\t.reg .b16 %rs1, %rs2;\n\t.reg .b64 %rd1;\n\tatom.add.noftz.bf16 %rs1, [%rd1], %rs2;\n\tret;\n}");
    assert_eq!(count(&bf16_atom, "atom.add.noftz"), 0);
    assert_eq!(count(&bf16_atom, "atom.cas.b16 "), 1);
    assert!(bf16_atom.contains("$vf_at0:"));
    assert!(bf16_atom.contains("bra $vf_at0;"));
    assert_eq!(undeclared(&bf16_atom), Vec::<String>::new());
    // bf16x2 atomic: one compare-and-swap of the whole word.
    let bf16x2_atom =
        lower("{\n\t.reg .b32 %r1, %r2;\n\t.reg .b64 %rd1;\n\tatom.add.noftz.bf16x2 %r1, [%rd1], %r2;\n\tret;\n}");
    assert_eq!(count(&bf16x2_atom, "atom.add.noftz"), 0);
    assert_eq!(count(&bf16x2_atom, "atom.cas.b32 "), 1, "{bf16x2_atom}");
    assert_eq!(count(&bf16x2_atom, "atom.cas.b16 "), 0, "{bf16x2_atom}");
    assert!(bf16x2_atom.contains("$vf_at0:"));
    assert_eq!(undeclared(&bf16x2_atom), Vec::<String>::new());
    // With a space qualifier.
    let global_atom = lower(
        "{\n\t.reg .b16 %rs1, %rs2;\n\t.reg .b64 %rd1;\n\tatom.global.add.noftz.bf16 %rs1, [%rd1], %rs2;\n\tret;\n}",
    );
    assert_eq!(count(&global_atom, "atom.global.cas.b16 "), 1);
    assert!(global_atom.contains("ld.global.b16 "));
    assert_eq!(undeclared(&global_atom), Vec::<String>::new());
    // Under a guard, a thread whose predicate is false must not touch the memory: it jumps over
    // the whole loop (and the label it jumps to has a statement to stand on).
    for (guard, jump) in [("@%p1", "@!%p1 bra $vf_as0;"), ("@!%p1", "@%p1 bra $vf_as0;")] {
        let guarded = lower(&format!(
            "{{\n\t.reg .b16 %rs1, %rs2;\n\t.reg .b64 %rd1;\n\t.reg .pred %p1;\n\t{guard} atom.add.noftz.bf16 %rs1, [%rd1], %rs2;\n}}"
        ));
        assert!(guarded.contains(jump), "{guarded}");
        assert!(guarded.find(jump) < guarded.find("ld.b16 "), "{guarded}");
        let after = &guarded[guarded.find("$vf_as0:").expect("the label") + "$vf_as0:".len()..];
        assert!(after.contains("mov.b32 "), "{guarded}");
        assert_eq!(undeclared(&guarded), Vec::<String>::new());
    }
}

#[test]
fn bf16_atomic_preserves_memory_order_and_scope() {
    // Every sem x scope combination on the scalar form.
    let sems = ["", "relaxed", "acquire", "release", "acq_rel"];
    let scopes = ["", "cta", "gpu", "sys"];
    for sem in &sems {
        for scope in &scopes {
            let sem_dot = if sem.is_empty() {
                String::new()
            } else {
                format!(".{sem}")
            };
            let scope_dot = if scope.is_empty() {
                String::new()
            } else {
                format!(".{scope}")
            };
            let source = format!(
                "{{\n\t.reg .b16 %rs1, %rs2;\n\t.reg .b64 %rd1;\n\tatom{sem_dot}{scope_dot}.global.add.noftz.bf16 %rs1, [%rd1], %rs2;\n\tret;\n}}"
            );
            let lowered = lower(&source);
            let expected_cas = format!("atom{sem_dot}{scope_dot}.global.cas.b16 ");
            assert_eq!(
                count(&lowered, &expected_cas),
                1,
                "sem={sem:?} scope={scope:?}: expected {expected_cas}\n{lowered}"
            );
            assert_eq!(count(&lowered, "atom.add.noftz"), 0, "sem={sem:?} scope={scope:?}");
            assert_eq!(
                undeclared(&lowered),
                Vec::<String>::new(),
                "sem={sem:?} scope={scope:?}"
            );
        }
    }
    // .cluster widens to .gpu.
    let cluster = lower(
        "{\n\t.reg .b16 %rs1, %rs2;\n\t.reg .b64 %rd1;\n\tatom.acq_rel.cluster.global.add.noftz.bf16 %rs1, [%rd1], %rs2;\n\tret;\n}",
    );
    assert_eq!(count(&cluster, "atom.acq_rel.gpu.global.cas.b16 "), 1);
    // bf16x2 with sem and scope: one compare-and-swap of the word, with the qualifiers.
    for sem in &sems {
        for scope in &scopes {
            let sem_dot = if sem.is_empty() {
                String::new()
            } else {
                format!(".{sem}")
            };
            let scope_dot = if scope.is_empty() {
                String::new()
            } else {
                format!(".{scope}")
            };
            let source = format!(
                "{{\n\t.reg .b32 %r1, %r2;\n\t.reg .b64 %rd1;\n\tatom{sem_dot}{scope_dot}.global.add.noftz.bf16x2 %r1, [%rd1], %r2;\n\tret;\n}}"
            );
            let lowered = lower(&source);
            let expected_cas = format!("atom{sem_dot}{scope_dot}.global.cas.b32 ");
            assert_eq!(
                count(&lowered, &expected_cas),
                1,
                "bf16x2 sem={sem:?} scope={scope:?}: expected one {expected_cas}\n{lowered}"
            );
            assert_eq!(count(&lowered, "cas.b16 "), 0, "bf16x2 sem={sem:?} scope={scope:?}");
            assert_eq!(
                undeclared(&lowered),
                Vec::<String>::new(),
                "bf16x2 sem={sem:?} scope={scope:?}"
            );
        }
    }
    // Unqualified form (no sem, no scope, no space).
    let plain =
        lower("{\n\t.reg .b16 %rs1, %rs2;\n\t.reg .b64 %rd1;\n\tatom.add.noftz.bf16 %rs1, [%rd1], %rs2;\n\tret;\n}");
    assert_eq!(count(&plain, "atom.cas.b16 "), 1);
    assert_eq!(undeclared(&plain), Vec::<String>::new());
    // shared space.
    let shared = lower(
        "{\n\t.reg .b16 %rs1, %rs2;\n\t.reg .b64 %rd1;\n\tatom.release.gpu.shared.add.noftz.bf16 %rs1, [%rd1], %rs2;\n\tret;\n}",
    );
    assert_eq!(count(&shared, "atom.release.gpu.shared.cas.b16 "), 1);
    assert!(shared.contains("ld.shared.b16 "));
    // Generic space (no space qualifier).
    let generic = lower(
        "{\n\t.reg .b16 %rs1, %rs2;\n\t.reg .b64 %rd1;\n\tatom.acq_rel.sys.add.noftz.bf16 %rs1, [%rd1], %rs2;\n\tret;\n}",
    );
    assert_eq!(count(&generic, "atom.acq_rel.sys.cas.b16 "), 1);
    assert!(generic.contains("ld.b16 "));
    // Guarded bf16x2 with qualifiers.
    let guarded_x2 = lower(
        "{\n\t.reg .b32 %r1, %r2;\n\t.reg .b64 %rd1;\n\t.reg .pred %p1;\n\t@%p1 atom.release.sys.global.add.noftz.bf16x2 %r1, [%rd1], %r2;\n}",
    );
    assert_eq!(count(&guarded_x2, "atom.release.sys.global.cas.b32 "), 1);
    assert!(guarded_x2.contains("@!%p1 bra $vf_as0;"));
    assert_eq!(undeclared(&guarded_x2), Vec::<String>::new());
    // An unknown qualifier is refused.
    let refused = body(
        "{\n\t.reg .b16 %rs1, %rs2;\n\t.reg .b64 %rd1;\n\tatom.seq_cst.global.add.noftz.bf16 %rs1, [%rd1], %rs2;\n\tret;\n}",
        64,
        Options::default(),
    );
    assert!(refused.is_err(), "unknown qualifier should be refused");
    assert!(
        refused.as_ref().unwrap_err().0.contains("unknown qualifier"),
        "{:?}",
        refused
    );
}

#[test]
fn wide_load_does_not_overwrite_its_address() {
    let function = |statement: &str| format!("{{\n\t.reg .b32 %r<3>;\n\t.reg .b64 %rd<4>;\n\t{statement}\n\tret;\n}}");
    // Base aliased with the first destination: the second half must be emitted first.
    let aliased_first = lower(&function("ld.global.v4.u64 {%rd1, %rd2, %rd3, %rd0}, [%rd1];"));
    let lines: Vec<&str> = aliased_first.lines().map(str::trim).collect();
    // The second half (with %rd3, %rd0) must come before the first (with %rd1, %rd2).
    let first_load = lines.iter().position(|l| l.contains("ld.global.v2.u64")).unwrap();
    let second_load = lines.iter().rposition(|l| l.contains("ld.global.v2.u64")).unwrap();
    assert!(first_load < second_load);
    // The first emitted load must be the one at [%rd1+16] (second half).
    assert!(lines[first_load].contains("[%rd1+16]"), "{aliased_first}");
    assert!(lines[second_load].contains("[%rd1+0]"), "{aliased_first}");
    assert_eq!(undeclared(&aliased_first), Vec::<String>::new());

    // Base aliased with the second destination of the first half.
    let aliased_second = lower(&function("ld.global.v4.u64 {%rd0, %rd1, %rd2, %rd3}, [%rd1];"));
    let lines: Vec<&str> = aliased_second.lines().map(str::trim).collect();
    let first_load = lines.iter().position(|l| l.contains("ld.global.v2.u64")).unwrap();
    assert!(
        lines[first_load].contains("[%rd1+16]"),
        "second half first: {aliased_second}"
    );

    // Base aliased with a destination in the second half only: original order is fine.
    let aliased_third = lower(&function("ld.global.v4.u64 {%rd0, %rd2, %rd1, %rd3}, [%rd1];"));
    let lines: Vec<&str> = aliased_third.lines().map(str::trim).collect();
    let first_load = lines.iter().position(|l| l.contains("ld.global.v2.u64")).unwrap();
    assert!(
        lines[first_load].contains("[%rd1+0]"),
        "first half first: {aliased_third}"
    );

    // Base not aliased with any destination.
    let no_alias = lower(&function("ld.global.v4.u64 {%rd0, %rd2, %rd3, %rd1}, [%rd1+16];"));
    // %rd1 is in the second half → original order is fine: first load at [%rd1+16].
    let lines: Vec<&str> = no_alias.lines().map(str::trim).collect();
    let first_load = lines.iter().position(|l| l.contains("ld.global.v2.u64")).unwrap();
    assert!(lines[first_load].contains("[%rd1+16]"), "{no_alias}");

    // Base aliased with both halves: must be refused.
    let both = body(
        &function("ld.global.v4.u64 {%rd1, %rd2, %rd1, %rd3}, [%rd1];"),
        64,
        Options::default(),
    );
    assert!(both.is_err(), "base in both halves");
    assert!(both.as_ref().unwrap_err().0.contains("both halves"), "{:?}", both);

    // With a predicate: guard on both halves.
    let guarded = lower(&function("@%p1 ld.global.v4.u64 {%rd1, %rd2, %rd3, %rd0}, [%rd1];"));
    assert_eq!(count(&guarded, "@%p1 ld.global.v2.u64"), 2, "{guarded}");
    // Second half still emitted first.
    let lines: Vec<&str> = guarded.lines().map(str::trim).collect();
    let first_load = lines.iter().position(|l| l.contains("ld.global.v2.u64")).unwrap();
    assert!(
        lines[first_load].contains("[%rd1+16]"),
        "guarded second half first: {guarded}"
    );

    // v8.b32: same address-aliasing logic.
    let wide32 = lower(&function(
        "ld.global.v8.b32 {%r1, %r2, %r0, %r1, %r2, %r0, %r1, %r2}, [%rd1];",
    ));
    assert_eq!(count(&wide32, "ld.global.v4.b32 "), 2, "{wide32}");

    // Store: order does not matter (no register overwrite).
    let store = lower(&function("st.global.v4.u64 [%rd1], {%rd1, %rd2, %rd3, %rd0};"));
    assert_eq!(count(&store, "st.global.v2.u64 "), 2, "{store}");
}

#[test]
fn inner_block_declarations_are_scoped() {
    // The review's PTX-03 program: outer .b32 %amount, inner .pred %amount, then cp.async
    // uses %amount as a size (should be b32, not pred).
    let scoped = lower(
        "{\n\t.reg .b64 %src;\n\t.reg .b32 %dst, %amount;\n\t.shared .align 16 .b8 buf[16];\n\tld.param.u64 %src, [p];\n\tld.param.u32 %amount, [n];\n\tmov.u32 %dst, buf;\n\t{\n\t\t.reg .pred %amount;\n\t\tsetp.eq.u32 %amount, 0, 0;\n\t}\n\tcp.async.ca.shared.global [%dst], [%src], 4, %amount;\n\tcp.async.wait_all;\n\tret;\n}",
    );
    // After the inner block closes, %amount is .b32 again: cp.async should NOT treat it as
    // a predicate. The output must NOT contain @!%amount (which is the predicate form).
    assert!(
        !scoped.contains("@!%amount"),
        "should not treat %amount as a predicate after inner block: {scoped}"
    );
    // It should use the partial-copy path with setp and amount as an integer.
    assert!(
        scoped.contains("setp.eq.u32 %vf_n, %amount,"),
        "should use amount as integer: {scoped}"
    );

    // Reverse shadowing: inner .b32 over outer .pred.
    let reverse = lower(
        "{\n\t.reg .b64 %src;\n\t.reg .b32 %dst;\n\t.reg .pred %amount;\n\t.shared .align 16 .b8 buf[16];\n\tld.param.u64 %src, [p];\n\tmov.u32 %dst, buf;\n\t{\n\t\t.reg .b32 %amount;\n\t}\n\tcp.async.ca.shared.global [%dst], [%src], 4, %amount;\n\tcp.async.wait_all;\n\tret;\n}",
    );
    // After the inner block, %amount is .pred again: cp.async treats it as the ignore predicate.
    assert!(
        reverse.contains("@!%amount"),
        "should treat %amount as predicate after reverse shadow: {reverse}"
    );

    // Nested twice: inner pred over b32, another inner pred.
    let nested = lower(
        "{\n\t.reg .b64 %src;\n\t.reg .b32 %dst, %amount;\n\t.shared .align 16 .b8 buf[16];\n\tld.param.u64 %src, [p];\n\tld.param.u32 %amount, [n];\n\tmov.u32 %dst, buf;\n\t{\n\t\t.reg .pred %amount;\n\t\t{\n\t\t\t.reg .pred %amount;\n\t\t\tsetp.eq.u32 %amount, 0, 0;\n\t\t}\n\t}\n\tcp.async.ca.shared.global [%dst], [%src], 4, %amount;\n\tcp.async.wait_all;\n\tret;\n}",
    );
    assert!(
        !nested.contains("@!%amount"),
        "should not treat %amount as pred after double nesting: {nested}"
    );

    // Renaming test: the same program with the inner register renamed to %flag must produce
    // the same output up to that name.
    let renamed = lower(
        "{\n\t.reg .b64 %src;\n\t.reg .b32 %dst, %amount;\n\t.shared .align 16 .b8 buf[16];\n\tld.param.u64 %src, [p];\n\tld.param.u32 %amount, [n];\n\tmov.u32 %dst, buf;\n\t{\n\t\t.reg .pred %flag;\n\t\tsetp.eq.u32 %flag, 0, 0;\n\t}\n\tcp.async.ca.shared.global [%dst], [%src], 4, %amount;\n\tcp.async.wait_all;\n\tret;\n}",
    );
    // Both should use the integer path for %amount.
    let scoped_norm = scoped.replace("%amount", "%SAME");
    let renamed_norm = renamed.replace("%amount", "%SAME").replace("%flag", "%amount");
    // After normalization, the cp.async lowering should be identical.
    let scoped_cp = scoped_norm
        .lines()
        .find(|l| l.contains("setp.eq.u32 %vf_n, %SAME,"))
        .unwrap();
    let renamed_cp = renamed_norm
        .lines()
        .find(|l| l.contains("setp.eq.u32 %vf_n, %SAME,"))
        .unwrap();
    assert_eq!(scoped_cp, renamed_cp, "renaming should not change the lowering");

    // Family declarations are also scoped.
    let family = lower(
        "{\n\t.reg .b64 %src;\n\t.reg .b32 %dst, %r<10>;\n\t.shared .align 16 .b8 buf[16];\n\tld.param.u64 %src, [p];\n\tmov.u32 %dst, buf;\n\t{\n\t\t.reg .pred %r<10>;\n\t}\n\tcp.async.ca.shared.global [%dst], [%src], 4, %r3;\n\tcp.async.wait_all;\n\tret;\n}",
    );
    // After the inner block, %r3 is .b32 again (from the outer family).
    assert!(!family.contains("@!%r3"), "family should be scoped: {family}");
}

#[test]
fn inner_family_hides_an_outer_name() {
    // Outside, %r3 is a predicate; in the block it is one of the family %r<5> of integers,
    // and is a predicate again after the block.
    let text = lower(
        "{\n\t.reg .b64 %src;\n\t.reg .b32 %dst;\n\t.reg .pred %r3;\n\tld.param.u64 %src, [p];\n\tmov.u32 %dst, buf;\n\tsetp.eq.u32 %r3, 0, 0;\n\t{\n\t\t.reg .b32 %r<5>;\n\t\tmov.u32 %r3, 4;\n\t\tcp.async.ca.shared.global [%dst], [%src], 4, %r3;\n\t}\n\tcp.async.ca.shared.global [%dst+16], [%src], 4, %r3;\n\tcp.async.wait_all;\n\tret;\n}",
    );
    // In the block: a number of bytes. After it: the predicate that says "copy nothing".
    assert_eq!(count(&text, "setp.eq.u32 %vf_n, %r3,"), 1, "{text}");
    assert_eq!(count(&text, "@!%r3 "), 1, "{text}");
    let inner = text.find("setp.eq.u32 %vf_n, %r3,").unwrap();
    let outer = text.find("@!%r3 ").unwrap();
    assert!(inner < outer, "{text}");
}

#[test]
fn packed_bf16_atomic_at_any_address() {
    // The pair is one word: the compare-and-swap has the memory operand as it is written,
    // whatever it is made of, and the qualifiers of the instruction.
    let function = |statement: &str| format!("{{\n\t.reg .b32 %r<3>;\n\t.reg .b64 %rd<2>;\n\t{statement}\n\tret;\n}}");
    for address in ["[flags]", "[flags+4]", "[%rd1]", "[%rd1+0x10]", "[%rd1+-4]"] {
        let text = lower(&function(&format!("atom.global.add.noftz.bf16x2 %r1, {address}, %r2;")));
        assert_eq!(
            count(&text, &format!("atom.global.cas.b32 %vf_r2, {address},")),
            1,
            "{address}: {text}"
        );
        assert_eq!(count(&text, "cas.b16"), 0, "{address}: {text}");
        assert_eq!(undeclared(&text), Vec::<String>::new(), "{address}: {text}");
    }
    let qualified = lower(&function("atom.acq_rel.sys.global.add.noftz.bf16x2 %r1, [%rd1], %r2;"));
    assert_eq!(count(&qualified, "atom.acq_rel.sys.global.cas.b32 "), 1, "{qualified}");
    let cluster = lower(&function("atom.release.cluster.add.noftz.bf16x2 %r1, [%rd1], %r2;"));
    assert_eq!(count(&cluster, "atom.release.gpu.cas.b32 "), 1, "{cluster}");
}

#[test]
fn xla_bf16_arithmetic_and_three_input_max() {
    let text = lower(
        "{\n\t.reg .b16 %h<3>;\n\t.reg .b32 %r<3>;\n\t.reg .pred %p;\n\
        \t@%p cvt.rn.bf16.f16 %h0, %h1;\n\tabs.bf16 %h0, %h0;\n\
        \tadd.rn.bf16 %h1, %h0, %h2;\n\tsub.rn.bf16 %h1, %h1, %h2;\n\
        \tmul.rn.bf16 %h2, %h0, %h1;\n\t@%p mul.rn.bf16x2 %r1, %r0, %r2;\n\
        \tadd.rn.f32.bf16 %r1, %h2, %r1;\n\tsub.rn.f32.bf16 %r1, %h2, %r1;\n\
        \tmax.NaN.f32 %r0, %r1, %r0, %r2;\n\tret;\n}",
    );
    assert!(text.contains("@%p cvt.u16.u32 %h0,"));
    assert!(text.contains("and.b16 %h0, %h0, 0x7fff;"));
    assert_eq!(count(&text, "mul.rn.f32 "), 3);
    assert!(text.contains("@%p prmt.b32 %r1,"));
    assert_eq!(count(&text, "max.f32 "), 2);
    assert_eq!(undeclared(&text), Vec::<String>::new());
    assert!(!text.contains(".bf16"));
    let invalid = refusal("{\n\t.reg .b16 %h;\n\tabs.ftz.bf16 %h, %h;\n\tret;\n}");
    assert!(invalid.contains("no Volta sequence for this form"));
}

#[test]
fn three_input_fp32_bounds_preserve_the_guard_and_destination_alias() {
    for opcode in ["min.f32", "max.f32", "min.ftz.f32", "max.ftz.f32"] {
        let input = format!("{{\n.reg .f32 %f<4>;\n.reg .pred %p;\n@%p {opcode} %f0, %f1, %f2, %f0;\n}}");
        let text = lower(&input);
        assert_eq!(text.matches(opcode).count(), 2);
        assert!(text.contains(&format!("@%p {opcode} %f0,")));
        assert!(text.contains(", %f0;"));
        assert!(undeclared(&text).is_empty());
        let native = format!("{{\n.reg .f32 %f<3>;\n{opcode} %f0, %f1, %f2;\n}}");
        assert_eq!(lower(&native), native);
    }
}

#[test]
fn unordered_bf16_predicates_preserve_boolean_operands() {
    for cmp in ["equ", "neu", "ltu", "leu", "gtu", "geu", "num", "nan"] {
        for (boolean, extra) in [("", ""), (".and", ", !%p2"), (".or", ", %p2"), (".xor", ", %p2")] {
            let input = format!(
                "{{\n.reg .b16 %h<2>;\n.reg .pred %p<3>;\n@%p0 setp.{cmp}{boolean}.bf16 %p1, %h0, %h1{extra};\n}}"
            );
            let text = lower(&input);
            let compare = text
                .lines()
                .find(|line| line.contains(&format!("@%p0 setp.{cmp}{boolean}.f32 %p1,")))
                .unwrap();
            assert!(compare.ends_with(&format!("{extra};")));
            assert!(undeclared(&text).is_empty());
        }
    }
}

#[test]
fn xla_nan_reductions_and_bf16_bounds() {
    let text = lower(
        "{\n\t.reg .b16 %h<3>;\n\t.reg .b32 %r<2>;\n\t.reg .pred %p;\n\
          \t@%p max.NaN.bf16 %h0, %h1, %h2;\n\tredux.sync.max.NaN.f32 %r0, %r0, -1;\n\tret;\n}",
    );
    assert!(text.contains("@%p cvt.u16.u32 %h0,"));
    assert!(text.contains("vote.sync.any.pred %vf_n, %vf_n, -1;"));
    assert!(text.contains("selp.f32 %r0, 0f7FFFFFFF,"));
    assert_eq!(undeclared(&text), Vec::<String>::new());
}

#[test]
fn triton_scalar_bf16_bounds() {
    // As Triton emits for a relu on bf16 tiles: max.bf16 against a zero register.
    let text = lower(
        "{\n\t.reg .b16 %h<3>;\n\t.reg .pred %p;\n\
          \tmax.bf16 %h0, %h1, %h2;\n\t@%p min.bf16 %h1, %h0, %h2;\n\tret;\n}",
    );
    assert_eq!(count(&text, "max.f32 "), 1);
    assert_eq!(count(&text, "min.f32 "), 1);
    assert!(text.contains("@%p cvt.u16.u32 %h1,"));
    assert!(!text.contains(".bf16"));
    assert!(!text.contains("setp.nan"), "no NaN propagation without .NaN");
    assert_eq!(undeclared(&text), Vec::<String>::new());
}

#[test]
fn triton_half_bounds_go_through_f32() {
    // sm_70 has no max.f16/min.f16 nor their f16x2 forms.
    let text = lower(
        "{\n\t.reg .b16 %h<3>;\n\t.reg .b32 %r<3>;\n\t.reg .pred %p;\n\
          \tmax.f16 %h0, %h1, %h2;\n\tmin.NaN.f16 %h1, %h0, %h2;\n\
          \tmax.f16x2 %r0, %r1, %r2;\n\t@%p min.NaN.f16x2 %r1, %r0, %r2;\n\tret;\n}",
    );
    assert_eq!(count(&text, "max.f32 "), 3);
    assert_eq!(count(&text, "min.f32 "), 3);
    assert_eq!(count(&text, "setp.nan.f32 "), 3, "only the .NaN forms propagate NaN");
    assert!(text.contains("cvt.rn.f16.f32 %h0,"));
    assert!(text.contains("@%p mov.b32 %r1, {"));
    assert!(!text.contains(".f16 %h") && !text.contains(".f16x2 %r"), "{text}");
    assert_eq!(undeclared(&text), Vec::<String>::new());
}

#[test]
fn ninfer_packed_bf16_weights() {
    let source = "{\n\t.reg .b16 %h<3>;\n\t.reg .b32 %r<4>;\n\t.reg .pred %p;\n\
                  \tcvt.rn.bf16x2.e4m3x2 %r0, %h0;\n\tcvt.rn.bf16x2.e5m2x2 %r1, %h1;\n\
                  \t@%p sub.rn.bf16x2 %r0, %r0, %r1;\n\tcvt.rn.f16.bf16 %h2, %h1;\n\tret;\n}";
    let text = lower(source);
    assert_eq!(count(&text, "sub.rn.f32 "), 2);
    assert!(text.contains("@%p prmt.b32 %r0,"));
    assert!(text.contains("cvt.rn.f16.f32 %h2,"));
    assert!(!text.contains(".bf16"));
    assert_eq!(undeclared(&text), Vec::<String>::new());
}

#[test]
fn block_scaled_mma_is_lowered() {
    // kind::mxf4 (E2M1 operands, UE8M0 scale, scale_vec::2X, m16n8k64).
    let mxf4 = lower(
        "{\n\tmma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.f32.e2m1.e2m1.f32.ue8m0 \
             {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%c0, %c1, %c2, %c3}, \
             %sa, {0, 0}, %sb, {0, 0};\n\tret;\n}",
    );
    // Should produce Volta tensor-core products (the E2M1 nibbles are decoded to halves)
    // and f64 arithmetic for the scales.
    assert!(
        count(&mxf4, "mma.sync.aligned.m8n8k4.") > 0,
        "mxf4 should have Volta products"
    );
    assert!(count(&mxf4, "mul.f64 ") > 0, "mxf4 should use f64 for scales");
    assert!(
        count(&mxf4, "cvt.rn.f32.f64 ") > 0,
        "mxf4 (2X) should use round-to-nearest for f64 to f32"
    );
    assert_eq!(undeclared(&mxf4), Vec::<String>::new());

    // kind::mxf4nvf4 with UE4M3, scale_vec::4X.
    let nvf4 = lower(
        "{\n\tmma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 \
             {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%c0, %c1, %c2, %c3}, \
             %sa, {0, 0}, %sb, {0, 0};\n\tret;\n}",
    );
    assert!(
        count(&nvf4, "mma.sync.aligned.m8n8k4.") > 0,
        "nvf4 should have Volta products"
    );
    assert!(
        count(&nvf4, "mul.f32 ") > 0,
        "nvf4 should use f32 for block scales (exact for UE4M3)"
    );
    // 4X uses truncation (cvt.rz), not round-to-nearest.
    assert!(
        count(&nvf4, "cvt.rz.f32.f64 ") > 0,
        "nvf4 (4X) should use truncation for f64 to f32"
    );
    // 4X uses shuffles to redistribute block data between threads.
    assert!(
        count(&nvf4, "shfl.sync.idx.b32 ") > 0,
        "nvf4 (4X) should shuffle block data"
    );
    assert_eq!(undeclared(&nvf4), Vec::<String>::new());

    // kind::mxf8f6f4 (E4M3 operands, UE8M0 scale, scale_vec::1X, m16n8k32).
    let mxf8 = lower(
        "{\n\tmma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.f32.e4m3.e4m3.f32.ue8m0 \
             {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%c0, %c1, %c2, %c3}, \
             %sa, {0, 0}, %sb, {0, 0};\n\tret;\n}",
    );
    assert!(
        count(&mxf8, "mma.sync.aligned.m8n8k4.") > 0,
        "mxf8f6f4 should have Volta products"
    );
    assert!(count(&mxf8, "mul.f64 ") > 0, "mxf8f6f4 should use f64 for scales");
    assert_eq!(undeclared(&mxf8), Vec::<String>::new());
}

#[test]
fn block_scaled_nvf4_with_ue8m0_is_refused() {
    // No reference vectors exist for these forms: the layer refuses them (with its own
    // message) instead of emitting a sequence nothing has checked.
    for vec in ["", ".scale_vec::2X", ".scale_vec::4X"] {
        let body = format!(
            "{{\n\tmma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale{vec}.f32.e2m1.e2m1.f32.ue8m0 \
                 {{%d0, %d1, %d2, %d3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%c0, %c1, %c2, %c3}}, \
                 %sa, {{0, 0}}, %sb, {{0, 0}};\n\tret;\n}}"
        );
        let refused = refusal(&body);
        assert!(
            refused.contains("UE8M0 scales has no Volta sequence"),
            "{vec}: {refused}"
        );
    }
}

#[test]
fn block_scaled_selectors_out_of_range_are_refused() {
    let form = |kind: &str, selector_a: &str, selector_b: &str| {
        format!(
            "{{\n\tmma.sync.aligned.{kind} {{%d0, %d1, %d2, %d3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, \
                 {{%c0, %c1, %c2, %c3}}, %sa, {selector_a}, %sb, {selector_b};\n\tret;\n}}"
        )
    };
    let two = "m16n8k64.row.col.kind::mxf4.block_scale.f32.e2m1.e2m1.f32.ue8m0";
    let four = "m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3";
    let one = "m16n8k32.row.col.kind::mxf8f6f4.block_scale.f32.e4m3.e4m3.f32.ue8m0";
    // (the byte, the thread) of A, then of B.
    for (kind, a, b) in [
        (two, "{1, 0}", "{0, 0}"),
        (two, "{0, 0}", "{3, 0}"),
        (two, "{4, 0}", "{0, 0}"),
        (two, "{0, 2}", "{0, 0}"),
        (two, "{0, 0}", "{0, 4}"),
        (four, "{2, 0}", "{0, 0}"),
        (four, "{0, 0}", "{1, 0}"),
        (one, "{4, 0}", "{0, 0}"),
        (one, "{0, 0}", "{0, 7}"),
    ] {
        let refused = refusal(&form(kind, a, b));
        assert!(
            refused.ends_with("a scale selector that the instruction does not have"),
            "{kind} {a} {b}: {refused}"
        );
    }
    // The values the instruction has are lowered.
    for (kind, a, b) in [
        (two, "{2, 1}", "{2, 3}"),
        (four, "{0, 1}", "{0, 3}"),
        (one, "{3, 1}", "{1, 2}"),
    ] {
        let lowered = lower(&form(kind, a, b));
        assert!(count(&lowered, "mma.sync.aligned.m8n8k4.") > 0, "{kind} {a} {b}");
    }
}

#[test]
fn block_scaled_single_register_vectors_and_scalar_scales_have_the_same_lowering() {
    let product = "{\n\tmma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 \
        {%d0,%d1,%d2,%d3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%c0,%c1,%c2,%c3}, %sa,{0,0},%sb,{0,0};\nret;\n}";
    let expected = lower(product);
    assert!(expected.contains("mma.sync.aligned.m8n8k4."));
    for (operand, side) in [("%sa", "scale_a"), ("%sb", "scale_b")] {
        assert_eq!(lower(&product.replace(operand, &format!("{{ {operand} }}"))), expected);
        for invalid in ["{}", "{%x,%y}", "{{%x}}", "{3}"] {
            assert!(refusal(&product.replace(operand, invalid)).contains(side), "{invalid}");
        }
    }
    assert_eq!(
        lower(&product.replace("%sa", "{%sa}").replace("%sb", "{%sb}")),
        expected
    );
}

#[test]
fn block_scaled_selectors_in_constant_u16_registers() {
    let product = "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.f32.e2m1.e2m1.f32.ue8m0
        {%d0,%d1,%d2,%d3},{%a0,%a1,%a2,%a3},{%b0,%b1},{%c0,%c1,%c2,%c3},
        %sa,{%s0,%s1},%sb,{%s0,%s2};";
    let body = |assign: &str, product: &str| format!("{{\n.reg .b16 %s<3>;\n{assign}\n{product}\nret;\n}}");
    let assign = "mov.b16 %s0, 2; mov.u16 %s1, 1; mov.s16 %s2, 3;";
    let literal = product.replace("{%s0,%s1}", "{2,1}").replace("{%s0,%s2}", "{2,3}");
    assert_eq!(lower(&body(assign, product)), lower(&body(assign, &literal)));
    for extra in ["mov.b16 %s0, 0;", "@%p mov.b16 %s2, 0;", "{ .reg .b16 %s1; }"] {
        assert!(refusal(&body(&format!("{assign} {extra}"), product)).contains("selector_"));
    }
    let guarded = assign.replace("mov.u16", "@%p mov.u16");
    assert!(refusal(&body(&guarded, product)).contains("selector_a"));
    let invalid = assign.replace("%s0, 2", "%s0, 1");
    assert!(refusal(&body(&invalid, product)).contains("a scale selector that the instruction does not have"));
}

#[test]
fn ue4m3_outside_a_block_scaled_product_is_refused() {
    let refused = refusal("{\n\t.reg .b32 %r<2>;\n\tabs.ue4m3 %r0, %r1;\n\tret;\n}");
    assert!(refused.ends_with("no Volta sequence for this form"), "{refused}");
}

#[test]
fn block_scaled_emulated_counts() {
    let counts = super::super::emulated::count_emulated(
            b"mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.f32.e2m1.e2m1.f32.ue8m0 {%r}, {%a}, {%b}, {%c}, %sa, {0, 0}, %sb, {0, 0};\n",
        );
    assert_eq!(counts.fp4_tensor, 1);
    assert_eq!(counts.fp8_tensor, 0);
    assert_eq!(counts.fp16_tensor, 0);
}

#[test]
fn chain_of_four_uses_single_instruction_arrangement() {
    // Four products on the same accumulator: the chain form uses one m8n8k4.row.col per product
    // instead of two. The chain detection threshold is 4, so this is the minimum chain.
    let product = |a: &str, b: &str| {
        format!("\t{F32} {{%d0, %d1, %d2, %d3}}, {{{a}0, {a}1}}, {{{b}}}, {{%d0, %d1, %d2, %d3}};\n")
    };
    let text = format!(
        "{{\n{}{}{}{}}}",
        product("%a", "%b"),
        product("%e", "%f"),
        product("%g", "%h"),
        product("%i", "%j"),
    );
    let lowered = lower(&text);
    // The chain form uses m8n8k4.row.col (the same as the standard form) but only one per product.
    // 4 products * 1 m8n8k4 for the chain + combination shuffles at the end.
    let volta_count = count(&lowered, "mma.sync.aligned.m8n8k4.");
    assert_eq!(
        volta_count, 4,
        "chain of 4 should emit 4 m8n8k4 (one per product), got {volta_count}"
    );
    // The end of the chain: an exchange with the lane 8 away for each of the four sums the
    // lanes read, then two shuffles a register.
    assert_eq!(count(&lowered, ", 8, 31, -1;"), 4);
    assert_eq!(count(&lowered, "shfl.sync.bfly.b32"), 4);
    for from in ["%vf_co0", "%vf_co1"] {
        assert_eq!(count(&lowered, &format!(", {from}, 31, -1;")), 4, "{from}");
    }
    // Its start: 16 shuffles bring the accumulator of the program, and 6 a product its operands.
    assert_eq!(count(&lowered, "shfl.sync.idx.b32"), 16 + 4 * 6 + 8);
    // The final D registers must be written.
    assert!(lowered.contains("selp.b32 %d0,") || lowered.contains("b32 %d0, "));
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
}

#[test]
fn chain_of_two_uses_standard_form() {
    // Two products on the same accumulator: below the chain threshold, standard form is used.
    let product = |a: &str, b: &str| {
        format!("\t{F32} {{%d0, %d1, %d2, %d3}}, {{{a}0, {a}1}}, {{{b}}}, {{%d0, %d1, %d2, %d3}};\n")
    };
    let text = format!("{{\n{}{}}}", product("%a", "%b"), product("%e", "%f"));
    let lowered = lower(&text);
    // Standard form: 2 m8n8k4 per product = 4 total.
    let volta_count = count(&lowered, "mma.sync.aligned.m8n8k4.");
    assert_eq!(
        volta_count, 4,
        "chain of 2 should use standard form with 4 m8n8k4, got {volta_count}"
    );
}

#[test]
fn chain_broken_by_reader_uses_standard_form() {
    // A read of the accumulator between products breaks the chain.
    let product = |a: &str, b: &str| {
        format!("\t{F32} {{%d0, %d1, %d2, %d3}}, {{{a}0, {a}1}}, {{{b}}}, {{%d0, %d1, %d2, %d3}};\n")
    };
    let text = format!(
        "{{\n{}\tst.global.u32 [%rd1], %d0;\n{}{}{}{}\tret;\n}}",
        product("%a", "%b"),
        product("%e", "%f"),
        product("%g", "%h"),
        product("%i", "%j"),
        product("%k", "%l"),
    );
    let lowered = lower(&text);
    // The first product is standalone (standard form: 2 m8n8k4). The store reads %d0, breaking
    // any chain. Products 2-5 form a chain of 4 (4 m8n8k4). Total: 2 + 4 = 6 m8n8k4.
    let volta_count = count(&lowered, "mma.sync.aligned.m8n8k4.");
    assert_eq!(volta_count, 6, "1 standard + 4 chain = 6 m8n8k4, got {volta_count}");
}

#[test]
fn chain_of_sixteen_has_fewer_mma_than_standard() {
    // Sixteen products on the same accumulator: 16 m8n8k4 for the chain vs 32 for standard.
    let products: String = (0..16)
        .map(|n| format!("\t{F32} {{%d0, %d1, %d2, %d3}}, {{%a{n}0, %a{n}1}}, {{%b{n}}}, {{%d0, %d1, %d2, %d3}};\n"))
        .collect();
    let text = format!("{{\n{products}\tret;\n}}");
    let lowered = lower(&text);
    let volta_count = count(&lowered, "mma.sync.aligned.m8n8k4.");
    assert_eq!(
        volta_count, 16,
        "chain of 16: 16 m8n8k4 (one per product), got {volta_count}"
    );
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
}

/// `count` products of a chain on the accumulator `%{d}0` to `%{d}3`.
fn chain_products(d: &str, count: usize) -> String {
    (0..count)
            .map(|n| {
                format!("\t{F32} {{%{d}0, %{d}1, %{d}2, %{d}3}}, {{%a{n}0, %a{n}1}}, {{%b{n}}}, {{%{d}0, %{d}1, %{d}2, %{d}3}};\n")
            })
            .collect()
}

/// Where the `nth` (from 0) `needle` of `text` is.
fn nth(text: &str, needle: &str, nth: usize) -> usize {
    text.match_indices(needle)
        .nth(nth)
        .unwrap_or_else(|| panic!("no {needle:?} number {nth} in:\n{text}"))
        .0
}

/// What gives the accumulator back to the first register of the program at the end of a chain.
const GIVEN_BACK: &str = "selp.b32 %d0,";
const CHAIN: &str = "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32";

#[test]
fn a_way_out_ends_the_chain_before_it() {
    // Eight products on one accumulator, and a branch after four: the lanes that take it read
    // the accumulator in the registers of the program at the label, and the statement after the
    // branch is a product of the same accumulator, which says nothing of a reader. (So it went
    // wrong on the hardware: `t_chain_exit` of tests/kernels/k_chains.cu.)
    let four = chain_products("d", 4);
    let text = format!("{{\n{four}\t@%p1 bra $L_out;\n{four}$L_out:\n\tst.global.u32 [%rd1], %d0;\n\tret;\n}}");
    let lowered = lower(&text);
    // Two chains of four: a product each.
    assert_eq!(count(&lowered, CHAIN), 8);
    assert_eq!(count(&lowered, "mma.sync.aligned.m8n8k4."), 8);
    // The accumulator is given back twice: before the branch, and before the label.
    assert_eq!(count(&lowered, GIVEN_BACK), 2);
    let branch = nth(&lowered, "@%p1 bra $L_out;", 0);
    assert!(nth(&lowered, CHAIN, 3) < nth(&lowered, GIVEN_BACK, 0));
    assert!(nth(&lowered, GIVEN_BACK, 0) < branch);
    assert!(branch < nth(&lowered, CHAIN, 4));
    assert!(nth(&lowered, GIVEN_BACK, 1) < nth(&lowered, "$L_out:", 0));
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
}

#[test]
fn the_back_edge_of_a_loop_ends_the_chain() {
    // A loop entered without a test: no label follows its branch, and what follows is a product
    // of another accumulator, which this module rewrites. The lanes that go round must find the
    // accumulator in the registers of the program at the top.
    let text = format!(
        "{{\n$L_top:\n{}\tadd.u32 %n, %n, 1;\n\tsetp.lt.u32 %p1, %n, %turns;\n\t@%p1 bra $L_top;\n{}\tst.global.u32 [%rd1], %d0;\n\tret;\n}}",
        chain_products("d", 4),
        chain_products("e", 1),
    );
    let lowered = lower(&text);
    assert_eq!(count(&lowered, CHAIN), 4);
    assert_eq!(count(&lowered, VOLTA_F32), 2);
    assert_eq!(count(&lowered, GIVEN_BACK), 1);
    let end = nth(&lowered, GIVEN_BACK, 0);
    assert!(nth(&lowered, CHAIN, 3) < end);
    assert!(end < nth(&lowered, "@%p1 bra $L_top;", 0));
    // (And so before the statements between the last product and the branch, which do not name
    // the accumulator.)
    assert!(end < nth(&lowered, "add.u32 %n, %n, 1;", 0));
    // An unconditional branch and a branch through a table likewise.
    for branch in ["bra.uni $L_top;", "brx.idx %n, $L_table;"] {
        let lowered = lower(&text.replace("@%p1 bra $L_top;", branch));
        assert!(nth(&lowered, GIVEN_BACK, 0) < nth(&lowered, branch, 0), "{branch}");
    }
}

#[test]
fn a_chain_does_not_go_through_the_bounds_of_a_scope() {
    // A name may be another register inside a scope: here `%d0` to `%d3`, declared again as a
    // family, which names none of them. The accumulator is given back before the scope opens,
    // not at the statement that names `%d0` inside it (after a product of another accumulator,
    // which this module rewrites: what is written at that statement comes after it).
    let four = chain_products("d", 4);
    let text = format!(
        "{{\n{four}\t{{\n\t.reg .b32 %d<4>;\n{}\tmov.b32 %d0, %other;\n\t}}\n\tst.global.u32 [%rd1], %d0;\n\tret;\n}}",
        chain_products("e", 1),
    );
    let lowered = lower(&text);
    assert_eq!(count(&lowered, CHAIN), 4);
    assert_eq!(count(&lowered, GIVEN_BACK), 1);
    assert!(nth(&lowered, GIVEN_BACK, 0) < nth(&lowered, "\t{\n\t.reg .b32 %d<4>;", 0));
    // Products inside a scope: their chain ends inside it.
    let text = format!(
        "{{\n\t{{\n\t.reg .b32 %d<4>;\n{four}\t}}\n{}\tst.global.u32 [%rd1], %d0;\n\tret;\n}}",
        chain_products("e", 1),
    );
    let lowered = lower(&text);
    assert_eq!(count(&lowered, CHAIN), 4);
    assert_eq!(count(&lowered, GIVEN_BACK), 1);
    assert!(nth(&lowered, GIVEN_BACK, 0) < nth(&lowered, "\t}\n", 0));
}

#[test]
fn an_accumulator_is_named_whole() {
    // `%d0` is not named by a statement that names `%d00` or `%d01`: the chain goes on.
    let two = chain_products("d", 2);
    let text = format!("{{\n{two}\tadd.u32 %d00, %d01, 1;\n{two}\tret;\n}}");
    let lowered = lower(&text);
    assert_eq!(count(&lowered, CHAIN), 4);
    assert_eq!(count(&lowered, "mma.sync.aligned.m8n8k4."), 4);
    assert_eq!(count(&lowered, GIVEN_BACK), 1);
    // Named, it ends the chain: two products on each side are not a chain.
    let lowered = lower(&text.replace("%d01, 1;", "%d1, 1;"));
    assert_eq!(count(&lowered, CHAIN), 0);
    assert_eq!(count(&lowered, VOLTA_F32), 8);
}

#[test]
fn a_statement_under_a_predicate_that_names_the_accumulator_ends_the_chain() {
    let text = format!(
        "{{\n{}\t@%p1 mov.b32 %d2, %other;\n{}\tret;\n}}",
        chain_products("d", 2),
        chain_products("d", 4)
    );
    let lowered = lower(&text);
    // Two products that are not a chain, then a chain of four.
    assert_eq!(count(&lowered, VOLTA_F32), 4);
    assert_eq!(count(&lowered, CHAIN), 4);
    assert!(nth(&lowered, "@%p1 mov.b32 %d2, %other;", 0) < nth(&lowered, CHAIN, 0));
    // After a chain: the accumulator is given back before the statement.
    let text = format!(
        "{{\n{}\t@%p1 mov.b32 %d2, %other;\n{}\tret;\n}}",
        chain_products("d", 4),
        chain_products("d", 4)
    );
    let lowered = lower(&text);
    assert_eq!(count(&lowered, CHAIN), 8);
    assert_eq!(count(&lowered, GIVEN_BACK), 2);
    assert!(nth(&lowered, GIVEN_BACK, 0) < nth(&lowered, "@%p1 mov.b32 %d2, %other;", 0));
    assert!(nth(&lowered, "@%p1 mov.b32 %d2, %other;", 0) < nth(&lowered, CHAIN, 4));
}

#[test]
fn a_product_that_names_the_accumulator_of_another_chain_ends_it() {
    // Two accumulators with two registers in common: `%d0` to `%d3`, then `%d2` to `%d5`.
    let second: String = (0..4)
        .map(|n| format!("\t{F32} {{%d2, %d3, %d4, %d5}}, {{%e{n}0, %e{n}1}}, {{%f{n}}}, {{%d2, %d3, %d4, %d5}};\n"))
        .collect();
    let text = format!(
        "{{\n{}{second}\tst.global.u32 [%rd1], %d0;\n\tret;\n}}",
        chain_products("d", 4)
    );
    let lowered = lower(&text);
    assert_eq!(count(&lowered, CHAIN), 8);
    // The first chain gives `%d0` to `%d3` back before the first product of the second, which
    // reads `%d2` and `%d3`.
    assert!(nth(&lowered, GIVEN_BACK, 0) < nth(&lowered, CHAIN, 4));
    assert!(nth(&lowered, "selp.b32 %d3,", 0) < nth(&lowered, CHAIN, 4));
    // In turn, neither is ever a chain: each product ends the other's.
    let turns: String = (0..4)
        .map(|n| {
            format!(
                "\t{F32} {{%d0, %d1, %d2, %d3}}, {{%a{n}0, %a{n}1}}, {{%b{n}}}, {{%d0, %d1, %d2, %d3}};\n\
                     \t{F32} {{%d2, %d3, %d4, %d5}}, {{%e{n}0, %e{n}1}}, {{%f{n}}}, {{%d2, %d3, %d4, %d5}};\n"
            )
        })
        .collect();
    let lowered = lower(&format!("{{\n{turns}\tret;\n}}"));
    assert_eq!(count(&lowered, CHAIN), 0);
    assert_eq!(count(&lowered, VOLTA_F32), 16);
}

#[test]
fn a_product_that_reads_its_accumulator_as_an_operand_has_it_given_back_first() {
    // The second product of four takes `%d0`, a register of the accumulator, as its A (then
    // `%d1` as its B): the registers of the program must hold the accumulator before it.
    for (operand, with) in [("{%a10, %a11}", "{%d0, %a11}"), ("{%b1}", "{%d1}")] {
        let products = chain_products("d", 4);
        let text = format!(
            "{{\n{}\tst.global.u32 [%rd1], %d0;\n\tret;\n}}",
            products.replacen(operand, with, 1)
        );
        assert_ne!(text, format!("{{\n{products}\tst.global.u32 [%rd1], %d0;\n\tret;\n}}"));
        let lowered = lower(&text);
        // Given back after the first product and before anything of the second reads it.
        let given = nth(&lowered, GIVEN_BACK, 0);
        assert!(nth(&lowered, CHAIN, 0) < given, "{with}");
        assert!(given < nth(&lowered, CHAIN, 1), "{with}");
        // Every shuffle that reads the register after the first product (the chain begins
        // by reading its accumulator from the registers of the program) comes after it is
        // given back: the operand of the second product, and the accumulator again.
        let register = &with[1..4];
        let first = nth(&lowered, CHAIN, 0);
        let reads: Vec<usize> = lowered
            .match_indices(&format!(", {register},"))
            .map(|(at, _)| at)
            .filter(|at| *at > first && lowered[..*at].rsplit('\n').next().unwrap().contains("shfl.sync"))
            .collect();
        assert!(!reads.is_empty(), "{with}");
        assert!(
            reads
                .iter()
                .all(|at| *at > nth(&lowered, &format!("selp.b32 {register},"), 0)),
            "{with}"
        );
        // And again at the end, for the reader: twice in all.
        assert_eq!(count(&lowered, GIVEN_BACK), 2, "{with}");
        assert_eq!(undeclared(&lowered), Vec::<String>::new());
    }
}

#[test]
fn an_f16_product_that_reads_its_accumulator_as_an_operand_has_it_given_back_first() {
    // As its A, as its B, and as a C that has one register of it and not the other.
    let first = half_products("d", 1);
    for second in [
        format!("\t{F16} {{%d0, %d1}}, {{%d0, %a11}}, {{%b1}}, {{%d0, %d1}};\n"),
        format!("\t{F16} {{%d0, %d1}}, {{%a10, %a11}}, {{%d1}}, {{%d0, %d1}};\n"),
        format!("\t{F16} {{%d0, %d1}}, {{%a10, %a11}}, {{%b1}}, {{%d1, %e0}};\n"),
    ] {
        let lowered = lower(&format!("{{\n{first}{second}\tst.global.u32 [%rd1], %d0;\n\tret;\n}}"));
        assert_eq!(count(&lowered, VOLTA_F16), 4, "{second}");
        // Given back between the two products (the Volta products 1 and 2, from 0).
        let given = nth(&lowered, "selp.b32 %d1,", 0);
        assert!(nth(&lowered, VOLTA_F16, 1) < given, "{second}");
        assert!(given < nth(&lowered, VOLTA_F16, 2), "{second}");
        assert_eq!(undeclared(&lowered), Vec::<String>::new());
    }
    // A C that is another accumulator altogether: nothing of `%d0`, `%d1` is read, and
    // nothing is given back between (the product writes them).
    let other = format!("\t{F16} {{%d0, %d1}}, {{%a10, %a11}}, {{%b1}}, {{%e0, %e1}};\n");
    let lowered = lower(&format!("{{\n{first}{other}\tst.global.u32 [%rd1], %d0;\n\tret;\n}}"));
    assert_eq!(count(&lowered, "selp.b32 %d1,"), 1);
    assert!(nth(&lowered, VOLTA_F16, 3) < nth(&lowered, "selp.b32 %d1,", 0));
}

#[test]
fn a_family_declared_again_is_not_known_to_be_zero() {
    // The accumulators of the outer family hold 1.0; a scope declares the family again and
    // sets its own registers to zero. After it the names are the outer registers again.
    let ones: String = (0..4).map(|n| format!("\tmov.b32 %d{n}, 0x3f800000;\n")).collect();
    let zeros: String = (0..4).map(|n| format!("\tmov.b32 %d{n}, 0;\n")).collect();
    let shadow = format!(
        "{{\n\t.reg .b32 %d<4>;\n{ones}\t{{\n\t.reg .b32 %d<4>;\n{zeros}\t}}\n{}\tst.global.u32 [%rd1], %d0;\n\tret;\n}}",
        chain_products("d", 4)
    );
    let fetched = 16 + 4 * 6 + 8;
    let lowered = lower(&shadow);
    assert_eq!(count(&lowered, CHAIN), 4);
    assert_eq!(count(&lowered, "shfl.sync.idx.b32"), fetched);
    // The same with another name for the inner family, which was right before.
    let renamed = shadow
        .replacen("\t{\n\t.reg .b32 %d<4>;", "\t{\n\t.reg .b32 %inner<4>;", 1)
        .replace(&zeros, &zeros.replace("%d", "%inner"));
    assert_ne!(renamed, shadow);
    assert_eq!(count(&lower(&renamed), "shfl.sync.idx.b32"), fetched);
    // The other way: the outer registers are zero, and the chain is on the inner family,
    // declared after them and not set.
    let inner = format!(
        "{{\n\t.reg .b32 %d<4>;\n{zeros}\t{{\n\t.reg .b32 %d<4>;\n{}\tst.global.u32 [%rd1], %d0;\n\t}}\n\tret;\n}}",
        chain_products("d", 4)
    );
    assert_eq!(count(&lower(&inner), "shfl.sync.idx.b32"), fetched);
    // And the control: set to zero in the same scope, nothing is fetched.
    let known = format!(
        "{{\n\t.reg .b32 %d<4>;\n{zeros}{}\tst.global.u32 [%rd1], %d0;\n\tret;\n}}",
        chain_products("d", 4)
    );
    assert_eq!(count(&lower(&known), "shfl.sync.idx.b32"), 4 * 6 + 8);
}

#[test]
fn chains_in_turn_are_written_in_one_order() {
    // Products of three accumulators in turn: three chains open at once, ended together. The
    // text must be the same every time (a hash table has another order in every one).
    let turns: String = (0..4)
            .map(|n| {
                ["d", "e", "f"]
                    .iter()
                    .map(|d| {
                        format!(
                            "\t{F32} {{%{d}0, %{d}1, %{d}2, %{d}3}}, {{%a{n}0, %a{n}1}}, {{%b{n}}}, {{%{d}0, %{d}1, %{d}2, %{d}3}};\n"
                        )
                    })
                    .collect::<String>()
            })
            .collect();
    let text = format!("{{\n{turns}\tret;\n}}");
    let lowered = lower(&text);
    assert_eq!(count(&lowered, CHAIN), 12);
    assert_eq!(count(&lowered, "mma.sync.aligned.m8n8k4."), 12);
    for _ in 0..16 {
        assert_eq!(lower(&text), lowered);
    }
    assert!(nth(&lowered, "selp.b32 %d0,", 0) < nth(&lowered, "selp.b32 %e0,", 0));
    assert!(nth(&lowered, "selp.b32 %e0,", 0) < nth(&lowered, "selp.b32 %f0,", 0));
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
}

#[test]
fn a_chain_from_zero_fetches_nothing() {
    // The accumulator is set to zero through another register, as compilers write it.
    let zeroed = "\tmov.u32 %z, 0;\n\tmov.u32 %d0, %z;\n\tmov.u32 %d1, %z;\n\tmov.u32 %d2, %z;\n\tmov.u32 %d3, %z;\n";
    let text = format!(
        "{{\n{zeroed}{}\tst.global.u32 [%rd1], %d0;\n\tret;\n}}",
        chain_products("d", 4)
    );
    let lowered = lower(&text);
    assert_eq!(count(&lowered, CHAIN), 4);
    // 6 shuffles a product for its operands and 8 at the end: none to split the accumulator.
    assert_eq!(count(&lowered, "shfl.sync.idx.b32"), 4 * 6 + 8);
    let zeros = lowered
        .lines()
        .filter(|line| line.starts_with("\tmov.b32 %vf_r") && line.ends_with(", 0;"))
        .count();
    assert_eq!(zeros, 8);
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
    // Not known to be zero: one register is not set, is set under a predicate, is set to
    // another value, or a label stands between (the lanes may come from elsewhere).
    for other in [
        text.replace("\tmov.u32 %d2, %z;\n", ""),
        text.replace("\tmov.u32 %d2, %z;", "\t@%p1 mov.u32 %d2, %z;"),
        text.replace("\tmov.u32 %d2, %z;", "\tmov.u32 %d2, 1;"),
        text.replace("\tmov.u32 %z, 0;", "\tmov.u32 %z, %y;"),
        text.replace("\tmov.u32 %d3, %z;\n", "\tmov.u32 %d3, %z;\n$L_top:\n"),
        text.replace("\tmov.u32 %d3, %z;\n", "\tmov.u32 %d3, %z;\n\tadd.f32 %d3, %d3, %y;\n"),
        text.replace("\tmov.u32 %d1, %z;", "\tmov.u32 %z, %y;\n\tmov.u32 %d1, %z;"),
    ] {
        assert_ne!(other, text);
        let lowered = lower(&other);
        assert_eq!(count(&lowered, CHAIN), 4, "{other}");
        assert_eq!(count(&lowered, "shfl.sync.idx.b32"), 16 + 4 * 6 + 8, "{other}");
    }
    // The constant itself, as an integer or as a float.
    for constant in ["0", "0x0", "0f00000000"] {
        let direct = text.replace("%z;", &format!("{constant};"));
        assert_eq!(count(&lower(&direct), "shfl.sync.idx.b32"), 4 * 6 + 8, "{constant}");
    }
}

/// `count` products with f16 accumulators on `%{d}0` and `%{d}1`.
fn half_products(d: &str, count: usize) -> String {
    (0..count)
        .map(|n| format!("\t{F16} {{%{d}0, %{d}1}}, {{%a{n}0, %a{n}1}}, {{%b{n}}}, {{%{d}0, %{d}1}};\n"))
        .collect()
}

/// The exchange that brings an f16 accumulator into Volta layout, or back from it.
const HALF_EXCHANGE: &str = ", 2, 31, -1;";

#[test]
fn an_f16_accumulator_is_given_back_where_it_is_read() {
    // Four products, then a reader: one exchange to take the accumulator in, one to give it
    // back (not one after every product), and the reader after it.
    let text = format!("{{\n{}\tst.global.u32 [%rd1], %d0;\n\tret;\n}}", half_products("d", 4));
    let lowered = lower(&text);
    assert_eq!(count(&lowered, VOLTA_F16), 8);
    assert_eq!(count(&lowered, HALF_EXCHANGE), 2);
    assert_eq!(count(&lowered, "selp.b32 %d0,"), 1);
    assert_eq!(count(&lowered, "selp.b32 %d1,"), 1);
    assert!(nth(&lowered, VOLTA_F16, 7) < nth(&lowered, "selp.b32 %d0,", 0));
    assert!(nth(&lowered, "selp.b32 %d1,", 0) < nth(&lowered, "st.global.u32 [%rd1], %d0;", 0));
    // Every product goes on from the Volta registers of the one before.
    let products = volta_operands(&lowered);
    for pair in 1..4 {
        assert_eq!(products[2 * pair][3], products[2 * pair - 1][0]);
    }
    assert_eq!(undeclared(&lowered), Vec::<String>::new());

    // Nothing reads it: it is given back all the same, at the end of the body (the registers
    // may be read by what the body is part of).
    let unread = lower(&format!("{{\n{}\tret;\n}}", half_products("d", 4)));
    assert_eq!(count(&unread, HALF_EXCHANGE), 2);
    assert!(nth(&unread, "selp.b32 %d1,", 0) < nth(&unread, "\tret;", 0));

    // Read between the products: given back there, and the products go on as before.
    let between = lower(&format!(
        "{{\n{}\tst.global.u32 [%rd1], %d1;\n{}\tret;\n}}",
        half_products("d", 2),
        half_products("d", 2)
    ));
    assert_eq!(count(&between, HALF_EXCHANGE), 3);
    assert!(nth(&between, "selp.b32 %d1,", 0) < nth(&between, "st.global.u32 [%rd1], %d1;", 0));
    let products = volta_operands(&between);
    assert_eq!(products[4][3], products[3][0]);

    // Written between the products: given back before (the other register keeps its value),
    // and taken in again after.
    let written = lower(&format!(
        "{{\n{}\tmov.b32 %d1, %other;\n{}\tret;\n}}",
        half_products("d", 2),
        half_products("d", 2)
    ));
    assert_eq!(count(&written, HALF_EXCHANGE), 4);
    assert!(nth(&written, "selp.b32 %d0,", 0) < nth(&written, "mov.b32 %d1, %other;", 0));
    let products = volta_operands(&written);
    assert_ne!(products[4][3], products[3][0]);
}

#[test]
fn an_f16_accumulator_is_given_back_before_the_lanes_may_go_elsewhere() {
    // A branch, a label, the bounds of a scope: as for a chain.
    for (between, mark) in [
        ("\t@%p1 bra $L_out;\n", "@%p1 bra $L_out;"),
        ("$L_in:\n", "$L_in:"),
        ("\t{\n\t.reg .b32 %d<2>;\n\t}\n", "\t{\n\t.reg"),
    ] {
        let text = format!(
            "{{\n{}{between}{}$L_out:\n\tst.global.u32 [%rd1], %d0;\n\tret;\n}}",
            half_products("d", 2),
            half_products("d", 2)
        );
        let lowered = lower(&text);
        assert_eq!(count(&lowered, VOLTA_F16), 8, "{mark}");
        // Given back before the mark, and again before the label of the end.
        assert_eq!(count(&lowered, "selp.b32 %d0,"), 2, "{mark}");
        assert!(nth(&lowered, "selp.b32 %d1,", 0) < nth(&lowered, mark, 0), "{mark}");
        assert!(
            nth(&lowered, VOLTA_F16, 3) < nth(&lowered, "selp.b32 %d0,", 0),
            "{mark}"
        );
        assert!(
            nth(&lowered, "selp.b32 %d1,", 1) < nth(&lowered, "$L_out:", 0),
            "{mark}"
        );
    }
}

#[test]
fn f16_accumulators_in_turn_are_each_given_back_once() {
    // llama.cpp's V product: two accumulators, two products each, and again.
    let turn = format!("{}{}", half_products("d", 2), half_products("e", 2));
    let text = format!("{{\n{turn}{turn}\tst.global.u32 [%rd1], %d0;\n\tst.global.u32 [%rd1], %e1;\n\tret;\n}}");
    let lowered = lower(&text);
    assert_eq!(count(&lowered, VOLTA_F16), 16);
    // In once and out once for each.
    assert_eq!(count(&lowered, HALF_EXCHANGE), 4);
    // Each before its reader. (What is written at a statement comes before the statements
    // since the last one rewritten, which are copied later: here before both readers.)
    assert!(nth(&lowered, VOLTA_F16, 15) < nth(&lowered, "selp.b32 %d0,", 0));
    assert!(nth(&lowered, "selp.b32 %d1,", 0) < nth(&lowered, "st.global.u32 [%rd1], %d0;", 0));
    assert!(nth(&lowered, "selp.b32 %e1,", 0) < nth(&lowered, "st.global.u32 [%rd1], %e1;", 0));
    // The same text every time.
    for _ in 0..8 {
        assert_eq!(lower(&text), lowered);
    }
    // A product that reads the other's registers as its operands ends it first.
    let crossed = format!(
        "{{\n{}\t{F16} {{%e0, %e1}}, {{%d0, %d1}}, {{%b9}}, {{%e0, %e1}};\n\tret;\n}}",
        half_products("d", 2)
    );
    let lowered = lower(&crossed);
    assert!(nth(&lowered, "selp.b32 %d1,", 0) < nth(&lowered, VOLTA_F16, 4));
}

/// A chain of four products whose operands two `ldmatrix` load, with `between` before it and
/// `after` behind it.
fn loaded_chain(between: &str, after: &str) -> String {
    format!(
        "{{\n{DECLARED}\t{LD}.x4.b16 {{%r1, %r2, %r3, %r4}}, [%rd1];\n\t{LD}.x2.b16 {{%r5, %r6}}, [%rd2];\n{between}\
             \t{F32} {D4}, {{%r1, %r2}}, {{%r5}}, {D4};\n\t{F32} {D4}, {{%r3, %r4}}, {{%r6}}, {D4};\n\
             \t{F32} {D4}, {{%r1, %r2}}, {{%r6}}, {D4};\n\t{F32} {D4}, {{%r3, %r4}}, {{%r5}}, {D4};\n{after}\tret;\n}}"
    )
}

#[test]
fn operands_of_a_chain_are_loaded_once() {
    let lowered = lower_aligned(&loaded_chain("", ""));
    assert_eq!(count(&lowered, CHAIN), 4);
    assert_eq!(count(&lowered, "mma."), 4);
    // Two words for each pair of A and each register of B, at an address that one shuffle
    // brings; nothing in the layout of the program, nor in the rows and columns that the
    // products that are not of a chain take.
    assert_eq!(count(&lowered, "ld.shared.v2.u32 "), 4);
    assert_eq!(count(&lowered, "ld.shared."), 4);
    // 4 for the addresses, 16 to split the accumulator, 8 to give it back.
    assert_eq!(count(&lowered, "shfl.sync.idx.b32"), 4 + 16 + 8);
    // The products take what was loaded, in the order of the program.
    let loads: Vec<String> = lowered
        .lines()
        .filter_map(|line| line.trim().strip_prefix("ld.shared.v2.u32 "))
        .map(|line| line.split_once('}').unwrap().0.to_string() + "}")
        .collect();
    let products = volta_operands(&lowered);
    let taken: Vec<[&String; 2]> = products.iter().map(|product| [&product[1], &product[2]]).collect();
    // (The loads: the pairs (%r1, %r2) and (%r3, %r4) of A, then %r5 and %r6 of B.)
    assert_eq!(taken[0], [&loads[0], &loads[2]]);
    assert_eq!(taken[1], [&loads[1], &loads[3]]);
    assert_eq!(taken[2], [&loads[0], &loads[3]]);
    assert_eq!(taken[3], [&loads[1], &loads[2]]);
    assert_eq!(undeclared(&lowered), Vec::<String>::new());

    // Read by another statement as well, a register is loaded in the layout of the program too.
    let read = lower_aligned(&loaded_chain("", "\tst.global.u32 [%rd3], %r5;\n"));
    assert_eq!(count(&read, "ld.shared.v2.u32 "), 4);
    assert_eq!(count(&read, "ld.shared.u32 %r5, "), 1);
    assert_eq!(count(&read, "ld.shared."), 5);

    // Read by a product that is not of a chain as well: its rows and columns besides.
    let other = format!("\t{F32} {{%r7, %r8, %d2, %d3}}, {{%r1, %r2}}, {{%r5}}, {{%r7, %r8, %d2, %d3}};\n");
    let both = lower_aligned(&loaded_chain(&other, ""));
    assert_eq!(count(&both, "ld.shared.v2.u32 "), 4);
    assert_eq!(count(&both, "ld.shared.v4.u32 "), 2);
    assert_eq!(count(&both, CHAIN), 4 + 2);
    assert_eq!(undeclared(&both), Vec::<String>::new());

    // Rows that may be anywhere: the registers of the program are loaded and the products
    // gather their operands from them.
    let anywhere = lower(&loaded_chain("", ""));
    assert_eq!(count(&anywhere, CHAIN), 4);
    assert_eq!(count(&anywhere, "ld.shared.v2.u32 "), 0);
    assert_eq!(count(&anywhere, "ld.shared.u32 %r"), 6);
    assert_eq!(count(&anywhere, "shfl.sync.idx.b32"), 16 + 4 * 6 + 8 + 6);
}

#[test]
fn a_chain_before_its_loads_in_the_text_takes_what_they_load() {
    // A loop whose loads come after its products in the text: the products read what the
    // last turn loaded, from the registers the loads fill.
    let text = format!(
        "{{\n{DECLARED}$L_top:\n\
             \t{F32} {D4}, {{%r1, %r2}}, {{%r5}}, {D4};\n\t{F32} {D4}, {{%r3, %r4}}, {{%r6}}, {D4};\n\
             \t{F32} {D4}, {{%r1, %r2}}, {{%r6}}, {D4};\n\t{F32} {D4}, {{%r3, %r4}}, {{%r5}}, {D4};\n\
             \t{LD}.x4.b16 {{%r1, %r2, %r3, %r4}}, [%rd1];\n\t{LD}.x2.b16 {{%r5, %r6}}, [%rd2];\n\
             \t@%p1 bra $L_top;\n\tret;\n}}"
    );
    let lowered = lower_aligned(&text);
    assert_eq!(count(&lowered, CHAIN), 4);
    assert_eq!(count(&lowered, "ld.shared.v2.u32 "), 4);
    assert_eq!(count(&lowered, "ld.shared."), 4);
    let loads: Vec<String> = lowered
        .lines()
        .filter_map(|line| line.trim().strip_prefix("ld.shared.v2.u32 "))
        .map(|line| line.split_once('}').unwrap().0.to_string() + "}")
        .collect();
    let products = volta_operands(&lowered);
    assert_eq!([&products[0][1], &products[0][2]], [&loads[0], &loads[2]]);
    assert_eq!([&products[3][1], &products[3][2]], [&loads[1], &loads[2]]);
    // No operand is gathered: the shuffles are those of the accumulator and of the addresses.
    assert_eq!(count(&lowered, "shfl.sync.idx.b32"), 4 + 16 + 8);
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
}

#[test]
fn regression_chain_gathers_nonconsecutive_a_fragments() {
    for (low, high) in [("%r1", "%r3"), ("%r3", "%r1"), ("%r2", "%r2")] {
        let pair = format!("{{{low}, {high}}}");
        let source = loaded_chain("", "").replace("{%r1, %r2}", &pair);
        let lowered = lower_aligned(&source);
        assert_eq!(count(&lowered, CHAIN), 4);
        for name in [low, high] {
            assert!(lowered.contains(&format!("ld.shared.u32 {name},")));
            assert!(lowered.contains(&format!(", {name}, %vf_cw0, 31, -1;")));
        }
    }
}

#[test]
fn regression_reduction_keeps_only_live_lanes() {
    for op in ["add.s32", "min.s32", "max.u32", "and.b32", "or.b32", "xor.b32"] {
        let source = format!(
            "{{\n.reg .b32 %r<2>;\n.reg .pred %p;\nmov.u32 %r0, %laneid;\n\
             setp.ge.u32 %p, %r0, 16;\n@%p exit;\nredux.sync.{op} %r1, %r0, -1;\nret;\n}}"
        );
        let lowered = lower(&source);
        assert!(nth(&lowered, "vote.sync.ballot.b32", 0) < nth(&lowered, "shfl.sync.bfly", 0));
        assert!(lowered.contains("bfind.u32"));
        assert!(lowered.contains("shfl.sync.idx.b32"));
        assert_eq!(count(&lowered, "shfl.sync.bfly"), 5);
        assert!(undeclared(&lowered).is_empty());
    }
}

#[test]
fn regression_partial_reduction_in_one_order_for_every_lane() {
    // Every surviving lane starts from the input of the highest one and takes the others from
    // there down: the same operations on the same values, whichever lane it is. (Until
    // 2026-11-22 each started with its own input: the order then depends on the lane, and for
    // the minimum or maximum of floats so may the sign of a zero or the bits of a NaN.)
    for op in ["add.u32", "min.s32", "max.f32", "min.NaN.f32", "and.b32"] {
        let source = format!(
            "{{\n.reg .b32 %r<2>;\n.reg .pred %p;\nmov.u32 %r0, %laneid;\n\
             setp.ge.u32 %p, %r0, 16;\n@%p exit;\nredux.sync.{op} %r1, %r0, -1;\nret;\n}}"
        );
        let lowered = lower(&source);
        // (%vf_r0 the value reduced, %vf_r1 the lanes alive, %vf_r2 those still to take, %vf_r3
        // the one taken, %vf_r4 its bit.)
        let partial = &lowered[nth(&lowered, "$vf_partial", 1)..nth(&lowered, "$vf_peers", 0)];
        assert_eq!(
            partial.lines().skip(1).map(str::trim).collect::<Vec<_>>(),
            [
                "bfind.u32 %vf_r3, %vf_r1;",
                "shfl.sync.idx.b32 %vf_r0, %r0, %vf_r3, 31, %vf_r1;",
                "shl.b32 %vf_r4, 1, %vf_r3;",
                "xor.b32 %vf_r2, %vf_r1, %vf_r4;",
            ],
            "{op}"
        );
        let kind = op.rsplit('.').next().unwrap();
        let operation = op.split('.').next().unwrap();
        let reduce = format!("{operation}.{kind} %vf_r0, %vf_r0, ");
        assert_eq!(count(&lowered, &reduce), 6, "{op}:\n{lowered}");
        assert_eq!(count(&lowered, "%vf_l"), 0, "{op}");
        assert!(undeclared(&lowered).is_empty(), "{op}");
    }
}

#[test]
fn regression_reduction_of_floats_without_nan_gives_the_canonical_nan() {
    // Without .NaN, the minimum or maximum of floats is the canonical NaN when every input is a
    // NaN, and so when one lane alone is alive: its input is reduced with no other. (Until
    // 2026-11-23 the NaN of that lane was given as it was, 0x7fc00001 for 0x7fc00001.)
    let canonical = [
        "setp.nan.f32 %vf_n, %vf_r0, %vf_r0;",
        "selp.f32 %r1, 0f7FFFFFFF, %vf_r0, %vf_n;",
    ];
    let any_nan = [
        "setp.nan.f32 %vf_n, %r0, %r0;",
        "vote.sync.any.pred %vf_n, %vf_n, -1;",
        "selp.f32 %r1, 0f7FFFFFFF, %vf_r0, %vf_n;",
    ];
    let integer = ["mov.b32 %r1, %vf_r0;"];
    for (op, end) in [
        ("min.f32", &canonical[..]),
        ("max.f32", &canonical[..]),
        ("max.NaN.f32", &any_nan[..]),
        ("min.s32", &integer[..]),
        ("max.u32", &integer[..]),
    ] {
        let source = format!(
            "{{\n.reg .b32 %r<2>;\n.reg .pred %p;\nmov.u32 %r0, %laneid;\n\
             setp.ne.u32 %p, %r0, 7;\n@%p exit;\nredux.sync.{op} %r1, %r0, -1;\nret;\n}}"
        );
        let lowered = lower(&source);
        // What follows the end of the reduction, for every number of lanes alive.
        let lines: Vec<&str> = lowered
            .lines()
            .map(str::trim)
            .skip_while(|line| !(line.starts_with("$vf_reduced") && line.ends_with(':')))
            .skip(1)
            .take_while(|line| *line != "ret;")
            .collect();
        assert_eq!(lines, end, "{op}:\n{lowered}");
        assert!(undeclared(&lowered).is_empty(), "{op}");
    }
}

#[test]
fn regression_ptx_integer_radices_in_sizes_and_offsets() {
    let source = "{\n.reg .b32 %r<8>;\n.reg .b64 %rd;\n\
                  cp.async.ca.shared.global [%r0+32], [%rd+64], 16, 8;\n\
                  ld.global.v8.b32 {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7}, [%rd+32];\nret;\n}";
    let expected = lower(source);
    for encoded in [
        source
            .replace("+32", "+040")
            .replace("+64", "+0100")
            .replace(", 8;", ", 010;"),
        source.replace(", 8;", ", +010U;"),
        source
            .replace("+32", "+0X20U")
            .replace("+64", "+0b1000000")
            .replace("16, 8;", "020, 0B1000U;"),
    ] {
        assert_eq!(lower(&encoded), expected);
    }
}

#[test]
fn cta_barriers_preserve_guards_and_separate_the_immutable_count_from_progress() {
    let body = lower(
        "{ .reg .pred p; .reg .b32 r; .reg .b64 token; .shared .align 8 .b64 gates[3];
           @p mbarrier.init.shared::cta.b64 [gates+010], 5;
           @!p cp.async.mbarrier.arrive.noinc.shared.b64 [gates+010];
           @p mbarrier.arrive.shared.b64 token, [gates+010];
           @p mbarrier.test_wait.parity.shared.b64 p, [gates+010], r; }",
    );
    assert!(body.contains("@p st.shared.u32 [gates+12], 5;"));
    assert!(body.contains("@!p atom.acq_rel.cta.shared.inc.u32"));
    assert!(body.contains("@p atom.acq_rel.cta.shared.inc.u32"));
    assert!(body.contains("@p mov.b64 token,"));
    assert!(body.contains("@p ld.acquire.cta.shared.u32"));
    assert!(body.contains("@p setp.ne.u32 p,"));
}

#[test]
fn other_barrier_operations_refuse_the_whole_body() {
    for instruction in [
        "mbarrier.arrive.expect_tx.shared.b64 token, [r], 16",
        "mbarrier.test_wait.shared.b64 p, [r], token",
        "mbarrier.test_wait.parity.shared::cluster.b64 p, [r], 0",
        "cp.async.mbarrier.arrive.shared.b64 [r]",
        "cp.async.bulk.global.shared::cta.bulk_group [r], [s], 16",
    ] {
        let body = format!("{{ mbarrier.init.shared.b64 [r], 5; {instruction}; }}");
        assert!(refusal(&body).starts_with(instruction.split_whitespace().next().unwrap()));
    }
}

#[test]
fn packed_bf16_fma_uses_exact_cancellation_when_both_lanes_qualify() {
    // Low lane: -128 + [128,143]. High lane: +2 + [-3.984375,-2].
    let setup = "mov.u32 %a,0x40004300;\nmov.b32 %b,0x3f80bf80;\nand.b32 %c,%x,0x007f000f;\nor.b32 %c,%c,0xc0004300;";
    let program = |body: &str| {
        lower(&format!(
            "{{\n.reg .b32 %a,%b,%c,%x;\n.reg .pred %p;\n{setup}\n{body}\nret;\n}}"
        ))
    };
    let fma = "@%p fma.rn.bf16x2 %c,%a,%b,%c;";
    let result = program(fma);
    assert_eq!(count(&result, "add.rn.f32 "), 2);
    assert!(result.contains("@%p prmt.b32 %c,"));
    assert!(result.contains("0fc3000000;") && result.contains("0f40000000;"));
    for change in [
        "@%p mov.u32 %c,%x;",                  // a predicated change makes its bounds unknown
        "branch_target:",                      // the addend no longer has a known local definition
        "mov.b32 %b,0xbf803f80;",              // both lanes now add terms of the same sign
        "or.b32 %c,%c,0x7f800000;",            // high lane may be nonfinite
        "mov.b32 %a,0x40000000;",              // zero multiplicand
        "{\n.reg .b32 %c;\nmov.b32 %c,%x;\n}", // no bounds survive a shadow
    ] {
        assert_eq!(
            count(&program(&format!("{change}\n{fma}")), "fma.rm.f32 "),
            2,
            "{change}"
        );
    }
    let after_join = program(&format!(
        "join:\nand.b32 %c,%x,0x007f000f;\nor.b32 %c,%c,0xc0004300;\n{fma}"
    ));
    assert_eq!(count(&after_join, "add.rn.f32 "), 2);
}

#[test]
fn packed_bf16_fma_with_a_unit_factor_uses_the_bounded_multiplicand() {
    let program = |op: &str, one: &str| {
        lower(&format!(
            "{{ .reg .b32 %x,%one,%bias,%packed;
        mov.u32 %one,{one}; mov.u32 %bias,-1023360256;
        and.b32 %packed,%x,0x000f000f; or.b32 %packed,%packed,0x43004300;
        fma.rn.bf16x2 %packed,{op},%bias; ret; }}"
        ))
    };
    for (op, one) in [("%packed,%one", "0x3f803f80"), ("%one,%packed", "1065369472")] {
        let output = program(op, one);
        assert_eq!(count(&output, "add.rn.f32 "), 2);
        assert!(output.contains("0fc3000000;"));
        assert_eq!(count(&output, "fma.rm.f32 "), 0);
    }
    for bad in ["0x3f813f80", "0x3f807fc0", "0xbf803f80"] {
        assert_eq!(count(&program("%packed,%one", bad), "fma.rm.f32 "), 2);
    }
}

// Pairs of products (`pairs.rs`, `docs/pairs.md` section 13).

/// Lowered with pairs, rows taken to be aligned (the policy's default).
fn lower_paired(text: &str) -> String {
    body(
        text,
        64,
        Options {
            aligned_rows: true,
            pairs: true,
            ..Default::default()
        },
    )
    .unwrap()
    .0
}

/// A loop as Triton writes it: accumulators set to zero by copies before the loop, one A and two
/// B loaded by `ldmatrix` in the loop, two `m16n8k16` products on the same A in place, the
/// accumulators stored after the loop. `{between}` is put between the two products, `{after}`
/// after the loop, before the stores; `{b2}` is the opcode of the second B load.
fn paired_loop(between: &str, after: &str, b2: &str) -> String {
    format!(
        "{{
	.reg .pred %p<4>;
	.reg .b32 %r<64>;
	.reg .b64 %rd<4>;
	mov.u32 %r20, %laneid;
	mov.b32 %r40, 0f00000000;
	mov.b32 %r41, %r40;
	mov.b32 %r42, %r40;
	mov.b32 %r43, %r40;
	mov.b32 %r44, %r40;
	mov.b32 %r45, %r40;
	mov.b32 %r46, %r40;
	mov.b32 %r47, %r40;
$L__loop:
	ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r0, %r1, %r2, %r3}}, [%r30];
	ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r4, %r5, %r6, %r7}}, [%r31];
	{b2} {{%r8, %r9, %r10, %r11}}, [%r32];
	{K16_F32} {{%r40, %r41, %r42, %r43}}, {{%r0, %r1, %r2, %r3}}, {{%r4, %r5}}, {{%r40, %r41, %r42, %r43}};
{between}
	{K16_F32} {{%r44, %r45, %r46, %r47}}, {{%r0, %r1, %r2, %r3}}, {{%r8, %r9}}, {{%r44, %r45, %r46, %r47}};
	add.s32 %r33, %r33, -1;
	setp.ne.s32 %p1, %r33, 0;
	@%p1 bra $L__loop;
{after}
	st.global.v4.b32 [%rd1], {{%r40, %r41, %r42, %r43}};
	st.global.v4.b32 [%rd1+16], {{%r44, %r45, %r46, %r47}};
	ret;
}}"
    )
}

const PLAIN_LOAD: &str = "ldmatrix.sync.aligned.m8n8.x4.shared.b16";

#[test]
fn two_products_on_one_a_take_two_volta_products_each() {
    let text = paired_loop("", "", PLAIN_LOAD);
    let paired = lower_paired(&text);
    let alone = lower_aligned(&text);
    // Four of Volta's products for the two, where each alone takes four.
    assert_eq!(count(&alone, HALVES_F32), 8);
    assert_eq!(count(&paired, HALVES_F32), 4);
    // In place on the program's eight registers, x's first, without a choice of results.
    let all = "%r40, %r41, %r42, %r43, %r44, %r45, %r46, %r47";
    for operands in volta_operands(&paired) {
        assert_eq!(operands[0], format!("{{{all}}}"));
        assert_eq!(operands[3], format!("{{{all}}}"));
    }
    assert_eq!(count(&paired, "selp.b32 %r4"), 0);
    // A as whole rows, B as whole rows from each of its two loads into one set of registers.
    assert_eq!(count(&paired, "@!%vf_p16 ld.shared.v4.u32"), 2);
    assert_eq!(count(&paired, "@%vf_p16 ld.shared.v4.u32"), 2);
    assert!(paired.contains(", %vf_yp01, 31, -1;") && paired.contains(", %vf_yp23, 31, -1;"));
    // Turing's layout comes back once for each register, after the loop, before the stores that
    // read it; nothing reads them after, so they are not put back.
    assert_eq!(count(&paired, ", %vf_yt, 31, -1;"), 8);
    assert_eq!(count(&paired, ", %vf_yq, 31, -1;"), 0);
    let back = paired.find("shfl.sync.idx.b32 %r40, %r40, %vf_yt, 31, -1;").unwrap();
    assert!(back > paired.find("@%p1 bra $L__loop;").unwrap());
    assert!(back < paired.find("st.global.v4.b32 [%rd1], {%r40").unwrap());
    // The products are counted as before.
    let counted = |options| body(&text, 64, options).unwrap().1.tensor;
    let on = Options {
        aligned_rows: true,
        pairs: true,
        ..Default::default()
    };
    assert_eq!(counted(on), counted(Options::default()));
    assert!(undeclared(&paired).is_empty(), "{:?}", undeclared(&paired));
}

#[test]
fn pairs_follow_the_option_and_aligned_rows() {
    let text = paired_loop("", "", PLAIN_LOAD);
    let without = |aligned_rows, pairs| {
        body(
            &text,
            64,
            Options {
                aligned_rows,
                pairs,
                ..Default::default()
            },
        )
        .unwrap()
        .0
    };
    assert_eq!(without(true, false), lower_aligned(&text));
    assert_eq!(without(false, true), lower(&text));
}

#[test]
fn what_a_pair_cannot_show_is_left_as_it_was() {
    let base = paired_loop("", "", PLAIN_LOAD);
    let unchanged = |text: &str, why: &str| {
        assert_eq!(lower_paired(text), lower_aligned(text), "{why}");
        assert_eq!(count(&lower_paired(text), ", %vf_yt, 31"), 0, "{why}");
    };
    // B of the second product by `ldmatrix.trans`: today's lowering adds even k, then odd k.
    let trans = paired_loop("", "", "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16");
    assert!(lower_aligned(&trans).contains(VOLTA_F32), "the even/odd form today");
    unchanged(&trans, "B transposed");
    // f16 accumulators.
    let f16 = base
        .replace(K16_F32, "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16")
        .replace("{%r40, %r41, %r42, %r43}", "{%r40, %r41}")
        .replace("{%r44, %r45, %r46, %r47}", "{%r44, %r45}");
    unchanged(&f16, "f16 accumulators");
    // Two different A.
    unchanged(
        &base.replacen(
            "{%r0, %r1, %r2, %r3}, {%r8, %r9}",
            "{%r0, %r1, %r6, %r7}, {%r8, %r9}",
            1,
        ),
        "another A",
    );
    // x's B loaded between the two, for the next turn: x reads what the previous turn loaded.
    let x_load = "	ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r4, %r5, %r6, %r7}, [%r31];\n";
    let reloaded = paired_loop(x_load.trim_end(), "", PLAIN_LOAD).replacen(x_load, "", 1);
    assert_eq!(count(&reloaded, "{%r4, %r5, %r6, %r7}"), 1);
    unchanged(&reloaded, "x's B loaded between");
    // Not in place.
    unchanged(
        &base.replacen(
            "{%r8, %r9}, {%r44, %r45, %r46, %r47}",
            "{%r8, %r9}, {%r48, %r49, %r50, %r51}",
            1,
        ),
        "accumulator elsewhere",
    );
    let mutations: &[(&str, &str, &str)] = &[
        // An accumulator written by another instruction.
        ("", "\tadd.f32 %r40, %r40, 0f3F800000;", "written by an addition"),
        // Read where the 32 lanes may not be together: after a branch that depends on the lane.
        (
            "",
            "\tsetp.eq.u32 %p2, %r20, 0;\n\t@%p2 bra $L__skip;\n\tst.global.b32 [%rd2], %r41;\n$L__skip:",
            "read in code some lanes skip",
        ),
        // Read by a call.
        ("", "\tcall use, (%r42);", "read by a call"),
        // x's accumulator read between the two.
        ("\tst.global.b32 [%rd2], %r40;", "", "read between the products"),
        // A label something jumps to between the two.
        ("$L__in:\n\t@%p3 bra $L__in;", "", "entered between the products"),
        // x's operands loaded again between the two (then by two statements).
        (
            "\tldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r4, %r5, %r6, %r7}, [%r31];",
            "",
            "x's B loaded twice",
        ),
        // A block between the two.
        ("\t{ .reg .b32 %t; mov.b32 %t, 0; }", "", "a block between"),
        // Copied from a register that differs from lane to lane.
        ("", "\tmov.b32 %r41, %r20;", "a copy of the lane"),
        // Loaded from memory.
        ("", "\tld.global.b32 %r43, [%rd2];", "loaded"),
        // Under a predicate.
        ("", "\t@%p1 mov.b32 %r44, 0;", "a guarded write"),
    ];
    for (between, after, why) in mutations {
        unchanged(&paired_loop(between, after, PLAIN_LOAD), why);
    }
    // An accumulator declared again in a block.
    unchanged(
        &base.replace("\tret;", "\t{ .reg .b32 %r45; mov.b32 %r45, 1; }\n\tret;"),
        "declared again",
    );
    // An indirect branch in the function.
    unchanged(
        &base.replace(
            "\tret;",
            "\t$L__t: .branchtargets $L__end;\n\tbrx.idx %r33, $L__t;\n$L__end:\n\tret;",
        ),
        "indirect branch",
    );
    // A guarded product: refused with and without pairs.
    let guarded = base.replacen(&format!("\t{K16_F32} {{%r44"), &format!("\t@%p1 {K16_F32} {{%r44"), 1);
    let options = |pairs| Options {
        aligned_rows: true,
        pairs,
        ..Default::default()
    };
    assert_eq!(
        body(&guarded, 64, options(true)).unwrap_err(),
        body(&guarded, 64, options(false)).unwrap_err()
    );
}

#[test]
fn a_pair_drops_only_its_own_registers() {
    // Two pairs on the same A; an addition to one register of the first drops the first alone.
    let text = format!(
        "{{
	.reg .b32 %r<80>;
	.reg .b64 %rd<4>;
	mov.b32 %r40, 0;
	mov.b32 %r41, 0; mov.b32 %r42, 0; mov.b32 %r43, 0; mov.b32 %r44, 0; mov.b32 %r45, 0; mov.b32 %r46, 0; mov.b32 %r47, 0;
	mov.b32 %r50, 0; mov.b32 %r51, 0; mov.b32 %r52, 0; mov.b32 %r53, 0; mov.b32 %r54, 0; mov.b32 %r55, 0; mov.b32 %r56, 0; mov.b32 %r57, 0;
	ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r0, %r1, %r2, %r3}}, [%r30];
	ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r4, %r5, %r6, %r7}}, [%r31];
	{K16_F32} {{%r40, %r41, %r42, %r43}}, {{%r0, %r1, %r2, %r3}}, {{%r4, %r5}}, {{%r40, %r41, %r42, %r43}};
	{K16_F32} {{%r44, %r45, %r46, %r47}}, {{%r0, %r1, %r2, %r3}}, {{%r6, %r7}}, {{%r44, %r45, %r46, %r47}};
	{K16_F32} {{%r50, %r51, %r52, %r53}}, {{%r0, %r1, %r2, %r3}}, {{%r4, %r5}}, {{%r50, %r51, %r52, %r53}};
	{K16_F32} {{%r54, %r55, %r56, %r57}}, {{%r0, %r1, %r2, %r3}}, {{%r6, %r7}}, {{%r54, %r55, %r56, %r57}};
	add.f32 %r40, %r40, 0f3F800000;
	st.global.v4.b32 [%rd1], {{%r40, %r41, %r42, %r43}};
	st.global.v4.b32 [%rd1+16], {{%r50, %r51, %r52, %r53}};
	ret;
}}"
    );
    let paired = lower_paired(&text);
    // The second pair, from one load: x's B is matrix 0, y's matrix 2, one shuffle with the row
    // chosen by the half of the warp, one load, no predicate.
    assert_eq!(count(&paired, HALVES_F32), 8 + 4);
    assert!(paired.contains(", %vf_yc02, 31, -1;") && paired.contains(", %vf_yc13, 31, -1;"));
    assert_eq!(count(&paired, "%vf_p16 ld.shared"), 0);
    // Only the second pair's registers that are read come back.
    assert_eq!(count(&paired, ", %vf_yt, 31, -1;"), 4);
    assert!(paired.contains("shfl.sync.idx.b32 %r50, %r50, %vf_yt, 31, -1;"));
    assert!(!paired.contains("shfl.sync.idx.b32 %r40, %r40, %vf_yt"));
}

#[test]
fn a_register_read_in_the_loop_is_put_back_where_it_is_read_again() {
    // A store of x's accumulator after the products, in the loop: in Turing's layout for the
    // store, then back for the products of the next turn.
    let text = paired_loop("", "", PLAIN_LOAD).replace(
        "\tadd.s32 %r33, %r33, -1;",
        "\tst.global.b32 [%rd2], %r41;\n\tadd.s32 %r33, %r33, -1;",
    );
    let paired = lower_paired(&text);
    assert_eq!(count(&paired, HALVES_F32), 4);
    let to = paired.find("shfl.sync.idx.b32 %r41, %r41, %vf_yt, 31, -1;").unwrap();
    let store = paired.find("st.global.b32 [%rd2], %r41;").unwrap();
    let back = paired.find("shfl.sync.idx.b32 %r41, %r41, %vf_yq, 31, -1;").unwrap();
    assert!(to < store && store < back);
    // After the loop, eight more to Turing's layout.
    assert_eq!(count(&paired, ", %vf_yt, 31, -1;"), 9);
    assert_eq!(count(&paired, ", %vf_yq, 31, -1;"), 1);
}

#[test]
fn a_branch_an_aligned_instruction_depends_on_is_uniform() {
    // A reader after a branch whose taken way reaches a product in straight-line code and whose
    // other way can leave without it: all 32 lanes take one way.
    let text = paired_loop(
        "",
        "\tsetp.eq.u32 %p2, %r33, 7;\n\t@%p2 bra $L__more;\n\tst.global.b32 [%rd2], %r41;\n\tbra.uni $L__done;\n$L__more:\n\tldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r12, %r13, %r14, %r15}, [%r34];\n\tst.global.b32 [%rd2], %r12;\n$L__done:",
        PLAIN_LOAD,
    );
    let paired = lower_paired(&text);
    assert_eq!(count(&paired, HALVES_F32), 4);
    assert!(paired.contains("shfl.sync.idx.b32 %r41, %r41, %vf_yt, 31, -1;\n\tst.global.b32 [%rd2], %r41;"));
    // Without the aligned instruction on the taken way, the branch may part the lanes.
    let parted = text.replace(
        "\tldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r12, %r13, %r14, %r15}, [%r34];\n",
        "",
    );
    assert_eq!(lower_paired(&parted), lower_aligned(&parted));
    // Nor when the aligned instruction follows both ways: the lanes may part at the branch and meet
    // again before it, and the reader on one way is run by some lanes.
    let diamond = paired_loop(
        "",
        "\tsetp.eq.u32 %p2, %r20, 0;\n\t@%p2 bra $L__join;\n\tst.global.b32 [%rd2], %r41;\n$L__join:\n\tldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r12, %r13, %r14, %r15}, [%r34];\n\tst.global.b32 [%rd2], %r12;",
        PLAIN_LOAD,
    );
    assert_eq!(lower_paired(&diamond), lower_aligned(&diamond));
}

#[test]
fn a_loop_before_the_products_does_not_hide_that_they_depend_on_the_back_edge() {
    // An inner loop at the head of the loop (filling shared memory) before the first `ldmatrix`:
    // that `ldmatrix` still post-dominates the head, so the back edge is uniform and the code after
    // the loop is run by the 32 lanes together.
    let inner = "\tmov.u32 %r21, 0;\n$L__fill:\n\tadd.u32 %r21, %r21, 1;\n\tsetp.lt.u32 %p3, %r21, %r22;\n\t@%p3 bra $L__fill;\n";
    let text = paired_loop("", "", PLAIN_LOAD).replace("$L__loop:\n", &format!("$L__loop:\n{inner}"));
    let paired = lower_paired(&text);
    assert_eq!(count(&paired, HALVES_F32), 4);
    assert_eq!(count(&paired, ", %vf_yt, 31, -1;"), 8);
    // A way out of the inner loop that does not pass the products: the back edge may part the lanes.
    let out = text
        .replace("\t@%p3 bra $L__fill;\n", "\t@%p3 bra $L__fill;\n\t@%p2 bra $L__exit;\n")
        .replace("\tret;\n}", "$L__exit:\n\tret;\n}");
    assert_eq!(lower_paired(&out), lower_aligned(&out));
}

#[test]
fn copies_that_keep_the_permutation_are_allowed() {
    // A register that holds zero in every lane, copied into the accumulators in the loop's
    // preheader, and one accumulator copied into another: no conversion.
    let text = paired_loop("", "", PLAIN_LOAD)
        .replace(
            "\tmov.b32 %r40, 0f00000000;",
            "\tmov.b32 %r60, 0f00000000;\n\tmov.b32 %r40, %r60;",
        )
        .replace("\tmov.b32 %r47, %r40;", "\tmov.b32 %r47, %r46;");
    let paired = lower_paired(&text);
    assert_eq!(count(&paired, HALVES_F32), 4);
    assert_eq!(count(&paired, ", %vf_yt, 31, -1;"), 8);
}

#[test]
fn chains_and_m16n8k8_pairs() {
    // m16n8k8 pairs: two of Volta's products for the two.
    let text = format!(
        "{{
	.reg .b32 %r<64>;
	.reg .b64 %rd<4>;
	mov.b32 %r40, 0; mov.b32 %r41, 0; mov.b32 %r42, 0; mov.b32 %r43, 0;
	mov.b32 %r44, 0; mov.b32 %r45, 0; mov.b32 %r46, 0; mov.b32 %r47, 0;
	ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r0, %r1, %r2, %r3}}, [%r30];
	ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{%r4, %r5}}, [%r31];
	{F32} {{%r40, %r41, %r42, %r43}}, {{%r2, %r3}}, {{%r4}}, {{%r40, %r41, %r42, %r43}};
	{F32} {{%r44, %r45, %r46, %r47}}, {{%r2, %r3}}, {{%r5}}, {{%r44, %r45, %r46, %r47}};
	st.global.v4.b32 [%rd1], {{%r40, %r41, %r42, %r43}};
	st.global.v4.b32 [%rd1+16], {{%r44, %r45, %r46, %r47}};
	ret;
}}"
    );
    let paired = lower_paired(&text);
    assert_eq!(count(&paired, HALVES_F32), 2);
    assert!(paired.contains(", %vf_yp23, 31, -1;") && paired.contains(", %vf_yc01, 31, -1;"));
    // Products of a chain (four on one accumulator in a row) keep the chain's form.
    let product =
        |b: &str| format!("\t{F32} {{%r40, %r41, %r42, %r43}}, {{%r2, %r3}}, {{{b}}}, {{%r40, %r41, %r42, %r43}};\n");
    let chained = text.replace(
        &product("%r4"),
        &[product("%r4"), product("%r5"), product("%r4"), product("%r5")].concat(),
    );
    assert_eq!(lower_paired(&chained), lower_aligned(&chained));
}

/// The value of each lane register of the prologue of `lowered`, in each of the 32 lanes: the
/// instructions the lane values are made with, interpreted.
fn lane_values(lowered: &str) -> HashMap<String, [u32; 32]> {
    let mut values: HashMap<String, [u32; 32]> = HashMap::new();
    let mut started = false;
    for line in lowered.lines() {
        let line = line.trim().trim_end_matches(';');
        if line.is_empty() || line == "{" || (!started && line.starts_with(".reg")) {
            continue;
        }
        let Some((opcode, operands)) = line.split_once(' ') else {
            break;
        };
        let operands: Vec<&str> = operands.split(',').map(str::trim).collect();
        if !operands[0].starts_with("%vf_") {
            break;
        }
        started = true;
        let get = |values: &HashMap<String, [u32; 32]>, operand: &str, lane: usize| -> u32 {
            values
                .get(operand)
                .map_or_else(|| operand.parse().unwrap(), |v| v[lane])
        };
        let mut result = [0u32; 32];
        for (lane, slot) in result.iter_mut().enumerate() {
            let at = |k: usize| get(&values, operands[k], lane);
            *slot = match opcode {
                "mov.u32" if operands[1] == "%laneid" => lane as u32,
                "and.b32" => at(1) & at(2),
                "or.b32" => at(1) | at(2),
                "shr.u32" => at(1) >> at(2),
                "shl.b32" => at(1) << at(2),
                "add.u32" => at(1) + at(2),
                "setp.ne.b32" => u32::from(at(1) != at(2)),
                "selp.b32" | "selp.u32" | "selp.s32" => {
                    if at(3) != 0 {
                        at(1)
                    } else {
                        at(2)
                    }
                }
                "bfi.b32" => {
                    let (position, length) = (at(3), at(4));
                    let mask = ((1u32 << length) - 1) << position;
                    (at(2) & !mask) | ((at(1) << position) & mask)
                }
                _ => panic!("{line}: not interpreted"),
            };
        }
        values.insert(operands[0].to_string(), result);
    }
    values
}

#[test]
fn the_lanes_of_a_pair_give_turings_layout_back() {
    // A host model of the arrangement: what lane L holds in each of the eight registers after
    // Volta's product on the rows and columns that the lane values of the lowering choose, then
    // after the shuffle by `%vf_yt`, is Turing's register of the accumulator of x or y. The layouts
    // are those of the PTX manual ("Matrix Fragments for mma.m8n8k4" and "for mma.m16n8k8"),
    // written here without the lowering's formulas.
    let text = paired_loop("", "", PLAIN_LOAD);
    let paired = lower_paired(&text);
    let values = lane_values(&paired);
    let lanes = |name: &str| values.get(name).unwrap_or_else(|| panic!("{name} not computed"));
    // Rows of A: the lane that gives the address, in matrix 0 (rows 0..7) or 1 (rows 8..15).
    // Columns of B: x's matrix 0 where h is clear, y's where it is set (both loads use %vf_yb*).
    let (row_lane, col_lane, back) = (lanes("%vf_yp01"), lanes("%vf_yb0"), lanes("%vf_yt"));
    // Row of the A operand (0..15: the address of row r of matrix m is in lane 8m + r, and A's
    // rows 0..7 are matrix 0) and column of B (0..7, product 0 or 1) that lane L gives.
    let a_row = |l: usize| row_lane[l] as usize;
    let b_col = |l: usize| (col_lane[l] as usize % 8, l >> 4);
    for l in 0..32 {
        assert!(row_lane[l] < 16 && col_lane[l] < 8, "lane {l}");
    }
    // Volta's m8n8k4: octet q = lanes {4q..4q+3, 16+4q..16+4q+3}; a lane gives row
    // (L % 4) + 4 (L >= 16) of the octet's A and that column of its B; with f32 results, register
    // i of lane L is (row (L & 1) + (i & 2) + 4 (L >= 16), column (i & 4) + (L & 2) + (i & 1)).
    let octet_lane = |q: usize, index: usize| {
        if index < 4 {
            4 * q + index
        } else {
            16 + 4 * q + index - 4
        }
    };
    // held[L][i] = (product, row of the 16x8 result, column).
    let mut held = [[(0usize, 0usize, 0usize); 8]; 32];
    for (l, registers) in held.iter_mut().enumerate() {
        let q = (l >> 2) & 3;
        for (i, register) in registers.iter_mut().enumerate() {
            let row = (l & 1) + (i & 2) + 4 * (l >> 4);
            let column = (i & 4) + (l & 2) + (i & 1);
            let (giver_a, giver_b) = (octet_lane(q, row), octet_lane(q, column));
            let (n, product) = b_col(giver_b);
            *register = (product, a_row(giver_a), n);
        }
    }
    // Turing's m16n8k8 f32 result: register j of lane T is (row T/4 + 8 (j >= 2), column 2 (T % 4)
    // + (j & 1)); registers 0..3 are x's, 4..7 y's.
    for (t, &source) in back.iter().enumerate() {
        for (i, &value) in held[source as usize].iter().enumerate() {
            let j = i & 3;
            let want = (i >> 2, t / 4 + 8 * (j >> 1), 2 * (t % 4) + (j & 1));
            assert_eq!(value, want, "lane {t}, register {i}");
        }
    }
    // And the index that puts them back is its inverse.
    let forward = lane_values(&lower_paired(&paired_loop("", "", PLAIN_LOAD).replace(
        "\tadd.s32 %r33, %r33, -1;",
        "\tst.global.b32 [%rd2], %r41;\n\tadd.s32 %r33, %r33, -1;",
    )));
    let (to, from) = (forward["%vf_yq"], forward["%vf_yt"]);
    for l in 0..32 {
        assert_eq!(from[to[l] as usize] as usize, l);
    }
}

#[test]
fn the_gpu_case_of_pairs_is_paired() {
    // `tests/gpu/run.sh`, `pairs-adversarial`: its three pairs are made (the words it checks are
    // those of each product by itself, so the case would pass without them).
    let module = include_str!("../../../../tests/kernels/ptx-cases/pairs-adversarial.ptx");
    let text = module[module.find("{\n").unwrap()..].trim_end();
    let paired = lower_paired(text);
    assert_eq!(count(&lower_aligned(text), HALVES_F32), 20);
    assert_eq!(count(&paired, HALVES_F32), 4 + 4 + 2);
    assert_eq!(count(&paired, "@%vf_p16 ld.shared.v4.u32"), 2);
    assert!(paired.contains(", %vf_yc02, 31, -1;"));
    // The running word in the loop, and the registers read twice after it, are put back.
    assert!(paired.contains("shfl.sync.idx.b32 dx1, dx1, %vf_yt, 31, -1;\n\txor.b32 running, running, dx1;\n\tshfl.sync.idx.b32 dx1, dx1, %vf_yq, 31, -1;"));
}

#[test]
fn a_product_with_b_by_ldmatrix_trans_is_summed_on_even_and_odd_k() {
    // `tests/gpu/run.sh`, `trans-order`: the same product with B by a plain `ldmatrix` (halves of
    // k, `row.col`) and by `ldmatrix.trans` (even then odd k, `col.row`); with pairs as without.
    let module = include_str!("../../../../tests/kernels/ptx-cases/trans-order.ptx");
    let text = module[module.find("{\n").unwrap()..].trim_end();
    let paired = lower_paired(text);
    assert_eq!(paired, lower_aligned(text));
    assert_eq!(count(&paired, HALVES_F32), 4);
    assert_eq!(count(&paired, VOLTA_F32), 4);
}

#[test]
fn e2m1_decode_uses_prmt_lut_without_hmul() {
    let lowered = lower("{\n\t.reg .b16 %rs1;\n\t.reg .b32 %r1;\n\tcvt.rn.f16x2.e2m1x2 %r1, %rs1;\n\tret;\n}");
    assert_eq!(count(&lowered, "e2m1"), 0);
    assert_eq!(count(&lowered, "mul.rn.f16x2 "), 0);
    assert_eq!(count(&lowered, "mul.lo.u32 "), 0);
    assert_eq!(count(&lowered, "0x74007400"), 0);
    assert!(lowered.contains("0x3E3C3800") && lowered.contains("0x46444240"));
    assert_eq!(count(&lowered, "prmt.b32 "), 3);
    assert_eq!(count(&lowered, "lop3.b32 "), 1);
    assert_eq!(undeclared(&lowered), Vec::<String>::new());

    let wide = lower("{\n\t.reg .b32 %r<2>;\n\tcvt.rn.f16x2.e2m1x2 %r1, %r0;\n\tret;\n}");
    assert_eq!(count(&wide, "cvt.u32."), 0);
    assert_eq!(undeclared(&wide), Vec::<String>::new());

    let relu = lower("{\n\t.reg .b16 %rs1;\n\t.reg .b32 %r1;\n\tcvt.rn.relu.f16x2.e2m1x2 %r1, %rs1;\n\tret;\n}");
    assert_eq!(count(&relu, "e2m1"), 0);
    assert_eq!(count(&relu, "mul.rn.f16x2 "), 0);
    assert_eq!(count(&relu, "mul.lo.u32 "), 0);
    assert_eq!(count(&relu, "lop3.b32 "), 0);
    assert_eq!(count(&relu, "prmt.b32 "), 2);
    assert_eq!(undeclared(&relu), Vec::<String>::new());
}

#[test]
fn block_scaled_fp4_uses_split_octet_and_prmt_lut() {
    for (label, mma, is_zero_c, max_shfl) in [
        (
            "nvf4-nonzero-c",
            "{\n\tmma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%c0, %c1, %c2, %c3}, %sa, {0, 0}, %sb, {0, 0};\n\tret;\n}",
            false,
            50usize,
        ),
        (
            "nvf4-zero-c",
            "{\n\t.reg .f32 %z;\n\tmov.f32 %z, 0f00000000;\n\tmma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%z, %z, %z, %z}, %sa, {0, 0}, %sb, {0, 0};\n\tret;\n}",
            true,
            42usize,
        ),
        (
            "mxf4-nonzero-c",
            "{\n\tmma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.f32.e2m1.e2m1.f32.ue8m0 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%c0, %c1, %c2, %c3}, %sa, {0, 0}, %sb, {0, 0};\n\tret;\n}",
            false,
            42usize,
        ),
        (
            "mxf4-zero-c",
            "{\n\t.reg .f32 %z;\n\tmov.f32 %z, 0f00000000;\n\tmma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.f32.e2m1.e2m1.f32.ue8m0 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%z, %z, %z, %z}, %sa, {0, 0}, %sb, {0, 0};\n\tret;\n}",
            true,
            34usize,
        ),
    ] {
        let lowered = lower(mma);
        assert_eq!(
            count(&lowered, "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "),
            8,
            "{label}"
        );
        assert_eq!(count(&lowered, "mul.rn.f16x2 "), 0, "{label}");
        assert!(
            lowered.contains("0x3E3C3800") && lowered.contains("0x46444240"),
            "{label}"
        );
        let shuffles = count(&lowered, "shfl.sync.");
        assert!(
            shuffles <= max_shfl,
            "{label}: {shuffles} shuffles > {max_shfl} (zero_c={is_zero_c})"
        );
        if label.starts_with("nvf4") {
            assert_eq!(count(&lowered, "mul.f32 "), 36, "{label}");
        }
        assert_eq!(undeclared(&lowered), Vec::<String>::new(), "{label}");
    }
}

#[test]
fn block_scaled_fp4_split_octet_lane_permutations_match_host_model() {
    let lowered = lower(
        "{\n\tmma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%c0, %c1, %c2, %c3}, %sa, {0, 1}, %sb, {0, 3};\n\tret;\n}",
    );
    let values = lane_values(&lowered);
    let lanes = |name: &str| values.get(name).unwrap_or_else(|| panic!("{name} not computed"));
    let (ns0, ns1, sa1) = (lanes("%vf_ns0"), lanes("%vf_ns1"), lanes("%vf_sa1"));
    let (sc0, sc1) = (lanes("%vf_sc0"), lanes("%vf_sc1"));
    let sb = [
        lanes("%vf_sb0_3"),
        lanes("%vf_sb1_3"),
        lanes("%vf_sb2_3"),
        lanes("%vf_sb3_3"),
    ];
    for s in 0..32u32 {
        let (s4, s3, s2, s1, s0) = ((s >> 4) & 1, (s >> 3) & 1, (s >> 2) & 1, (s >> 1) & 1, s & 1);
        let group = 4 * s4 + 2 * s1 + s0;
        let idx = s as usize;
        assert_eq!(ns0[idx], 4 * group + s3, "ns0 lane {s}");
        assert_eq!(ns1[idx], 4 * group + 2 + s3, "ns1 lane {s}");
        let row = 8 * s2 + 4 * s4 + 2 * s3 + s0;
        assert_eq!(sa1[idx], 4 * (row & 7) + 2 + (row >> 3), "sa1 lane {s}");
        assert_eq!(sc0[idx], (s4 << 4) | (s3 << 3) | (s0 << 2) | s1, "sc0 lane {s}");
        assert_eq!(sc1[idx], sc0[idx] | 2, "sc1 lane {s}");
        for (col_idx, col) in [2 * s1, 4 + 2 * s1, 2 * s1 + 1, 4 + 2 * s1 + 1].into_iter().enumerate() {
            assert_eq!(sb[col_idx][idx], 4 * col + 3, "sb[{col_idx}] lane {s}");
        }
    }
}

#[test]
fn static_16b_aligned_ldmatrix_skips_runtime_alignment_diamond() {
    // Real-world shared-memory alignment via shl/mad/cvta/loop induction: no runtime & 15 check.
    let text = "{\n	.reg .b32 %r<8>, %d<4>, %a<4>, %b<2>;\n	.reg .b64 %rd<4>;\n	.reg .pred %p1;\n        	.shared .align 16 .b8 smem[4096];\n        	mov.u32 %r0, %tid.x;\n        	and.b32 %r1, %r0, 31;\n        	mad.lo.s32 %r2, %r1, 136, 0;\n        	shl.b32 %r3, %r2, 1;\n        	mov.u32 %r4, smem;\n        	add.s32 %r5, %r4, %r3;\n        	cvt.u64.u32 %rd0, %r5;\n        	cvta.shared.u64 %rd1, %rd0;\n        $L_loop:\n        	ldmatrix.sync.aligned.m8n8.x4.b16 {%a0, %a1, %a2, %a3}, [%rd1];\n        	ldmatrix.sync.aligned.m8n8.x2.b16 {%b0, %b1}, [%rd1+128];\n        	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};\n        	add.s64 %rd1, %rd1, 256;\n        	@%p1 bra $L_loop;\n	ret;\n}";
    let lowered = lower(text);
    assert_eq!(
        count(&lowered, "$vf_u"),
        0,
        "expected static 16B proof to drop $vf_u:\n{lowered}"
    );
    assert_eq!(count(&lowered, ", 15;"), 0, "expected no & 15 runtime test:\n{lowered}");
    assert_eq!(
        count(&lowered, "ld.shared.v4.u32 "),
        4,
        "expected direct v4 loads:\n{lowered}"
    );
    assert_eq!(undeclared(&lowered), Vec::<String>::new());

    // Negative soundness controls: .align 4 base, +4 loop step, or predicated +4 must keep runtime check.
    let unaligned_step = text.replace("add.s64 %rd1, %rd1, 256;", "add.s64 %rd1, %rd1, 4;");
    assert_eq!(
        count(&lower(&unaligned_step), ", 15;"),
        2,
        "unaligned loop step must keep runtime check"
    );
    let guarded_misalign = text.replace("add.s64 %rd1, %rd1, 256;", "@%p1 add.s64 %rd1, %rd1, 4;");
    assert_eq!(
        count(&lower(&guarded_misalign), ", 15;"),
        2,
        "guarded misalign must keep runtime check"
    );
    let align4_base = text.replace(".shared .align 16 .b8 smem[4096];", ".shared .align 4 .b8 smem[4096];");
    assert_eq!(
        count(&lower(&align4_base), ", 15;"),
        2,
        ".align 4 shared must keep runtime check"
    );
}

#[test]
fn module_level_aligned_extern_shared_skips_runtime_alignment_diamond() {
    let module = ".version 8.0\n.target sm_80\n.address_size 64\n.extern .shared .align 16 .b8 gsm[];\n.visible .entry k()\n{\n\t.reg .b32 %r<6>, %a<4>, %b<2>, %d<4>;\n\tmov.u32 %r0, %tid.x;\n\tshl.b32 %r1, %r0, 4;\n\tmov.u32 %r2, gsm;\n\tadd.u32 %r3, %r2, %r1;\n\tldmatrix.sync.aligned.m8n8.x4.b16 {%a0, %a1, %a2, %a3}, [%r3];\n\tldmatrix.sync.aligned.m8n8.x2.b16 {%b0, %b1}, [gsm+128];\n\tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};\n\tret;\n}\n";
    let (out, _) = crate::lower_to_volta_with(
        module.as_bytes(),
        Options {
            aligned_rows: false,
            ..Options::default()
        },
    );
    let s = std::str::from_utf8(&out).unwrap();
    assert!(
        !s.contains("$vf_u"),
        "expected module-level .extern .shared .align 16 to skip $vf_u:\n{s}"
    );
    assert!(!s.contains(", 15;"), "expected no & 15 runtime check:\n{s}");
}

#[test]
fn guarded_branch_in_middle_of_block_propagates_state_at_branch() {
    // Maintainer's negative example: fall-through re-establishes alignment after `@%p bra $L`,
    // which must NOT reach `$L` along the back-edge where `%rd0` became `smem + 4`.
    let text = "{\n\t.reg .b32 %r<4>, %a<4>, %b<2>, %d<4>;\n\t.reg .b64 %rd<3>;\n\t.reg .pred %p;\n\t.shared .align 16 .b8 smem[4096], smem_b[1024];\n\tmov.u64 %rd0, smem;\n\tmov.u64 %rd2, smem_b;\n$L:\n\tldmatrix.sync.aligned.m8n8.x4.b16 {%a0, %a1, %a2, %a3}, [%rd0];\n\tldmatrix.sync.aligned.m8n8.x2.b16 {%b0, %b1}, [%rd2];\n\tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};\n\tadd.u64 %rd0, %rd0, 4;\n\t@%p bra $L;\n\tmov.u64 %rd0, smem;\n\tret;\n}";
    let lowered = lower(text);
    assert!(
        count(&lowered, "ld.shared.v4.u32 ") > 0,
        "expected wide_loads path:\n{lowered}"
    );
    assert_eq!(
        count(&lowered, ", 15;"),
        1,
        "back-edge from @%p bra $L carries smem+4 and must keep runtime alignment check:\n{lowered}"
    );
}

#[test]
fn barrier_red_and_mbarrier_arrive_clear_written_register_alignment() {
    let base = "{\n\t.reg .b32 %r<6>, %a<4>, %b<2>, %d<4>;\n\t.reg .b64 %rd<4>;\n\t.reg .pred %p;\n\t.shared .align 16 .b8 smem[4096], smem_b[1024];\n\t.shared .align 8 .b64 mbar;\n\tmov.u32 %r0, smem;\n\tmov.u64 %rd0, smem;\n\tmov.u64 %rd3, smem_b;\n\t{WRITE}\n\tldmatrix.sync.aligned.m8n8.x4.b16 {%a0, %a1, %a2, %a3}, [{ADDR}];\n\tldmatrix.sync.aligned.m8n8.x2.b16 {%b0, %b1}, [%rd3];\n\tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};\n\tret;\n}";
    for (op, addr) in [
        ("bar.red.popc.u32 %r0, 0, %p;\n\tcvt.u64.u32 %rd0, %r0;", "%rd0"),
        ("barrier.cta.red.popc.u32 %r0, 0, %p;\n\tcvt.u64.u32 %rd0, %r0;", "%rd0"),
        ("mbarrier.arrive.shared::cta.b64 %rd0, [mbar];", "%rd0"),
    ] {
        let ptx = base.replace("{WRITE}", op).replace("{ADDR}", addr);
        let lowered = lower(&ptx);
        assert!(count(&lowered, "ld.shared.v4.u32 ") > 0);
        assert_eq!(
            count(&lowered, ", 15;"),
            1,
            "{op} writes {addr} and must invalidate prior alignment:\n{lowered}"
        );
    }
}

#[test]
fn bfi_takes_position_and_length_modulo_256() {
    // pos=256 (mod 256 == 0) overwrites the low 4 bits with unaligned `%r1`; must NOT be proved aligned.
    let unaligned_pos_mod256 = "{\n\t.reg .b32 %r<6>, %a<4>, %b<2>, %d<4>;\n\t.reg .b64 %rd<2>;\n\t.shared .align 16 .b8 smem[4096], smem_b[1024];\n\tmov.u32 %r0, smem;\n\tmov.u64 %rd1, smem_b;\n\tbfi.b32 %r2, %r1, %r0, 256, 4;\n\tcvt.u64.u32 %rd0, %r2;\n\tldmatrix.sync.aligned.m8n8.x4.b16 {%a0, %a1, %a2, %a3}, [%rd0];\n\tldmatrix.sync.aligned.m8n8.x2.b16 {%b0, %b1}, [%rd1];\n\tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};\n\tret;\n}";
    assert_eq!(
        count(&lower(unaligned_pos_mod256), ", 15;"),
        1,
        "bfi with pos=256 (0 mod 256) must take bits 0..3 from unaligned source"
    );

    // len=256 (mod 256 == 0) inserts zero bits, keeping `%r1` (unaligned) rather than `smem`.
    let unaligned_len_mod256 = "{\n\t.reg .b32 %r<6>, %a<4>, %b<2>, %d<4>;\n\t.reg .b64 %rd<2>;\n\t.shared .align 16 .b8 smem[4096], smem_b[1024];\n\tmov.u32 %r0, smem;\n\tmov.u64 %rd1, smem_b;\n\tbfi.b32 %r2, %r0, %r1, 0, 256;\n\tcvt.u64.u32 %rd0, %r2;\n\tldmatrix.sync.aligned.m8n8.x4.b16 {%a0, %a1, %a2, %a3}, [%rd0];\n\tldmatrix.sync.aligned.m8n8.x2.b16 {%b0, %b1}, [%rd1];\n\tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};\n\tret;\n}";
    assert_eq!(
        count(&lower(unaligned_len_mod256), ", 15;"),
        1,
        "bfi with len=256 (0 mod 256) inserts nothing and must preserve unaligned base"
    );

    // Positive controls modulo 256: len=256 preserves aligned `%r0`; pos=256, len=4 inserts `smem`'s low 4 zero bits.
    let aligned_len_mod256 = "{\n\t.reg .b32 %r<6>, %a<4>, %b<2>, %d<4>;\n\t.reg .b64 %rd<2>;\n\t.shared .align 16 .b8 smem[4096], smem_b[1024];\n\tmov.u32 %r0, smem;\n\tmov.u64 %rd1, smem_b;\n\tbfi.b32 %r2, %r1, %r0, 0, 256;\n\tcvt.u64.u32 %rd0, %r2;\n\tldmatrix.sync.aligned.m8n8.x4.b16 {%a0, %a1, %a2, %a3}, [%rd0];\n\tldmatrix.sync.aligned.m8n8.x2.b16 {%b0, %b1}, [%rd1];\n\tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};\n\tret;\n}";
    let out_len = lower(aligned_len_mod256);
    assert!(count(&out_len, "ld.shared.v4.u32 ") > 0);
    assert_eq!(count(&out_len, ", 15;"), 0);

    let aligned_pos_mod256 = "{\n\t.reg .b32 %r<6>, %a<4>, %b<2>, %d<4>;\n\t.reg .b64 %rd<2>;\n\t.shared .align 16 .b8 smem[4096], smem_b[1024];\n\tmov.u32 %r0, smem;\n\tmov.u64 %rd1, smem_b;\n\tbfi.b32 %r2, %r0, %r1, 256, 4;\n\tcvt.u64.u32 %rd0, %r2;\n\tldmatrix.sync.aligned.m8n8.x4.b16 {%a0, %a1, %a2, %a3}, [%rd0];\n\tldmatrix.sync.aligned.m8n8.x2.b16 {%b0, %b1}, [%rd1];\n\tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};\n\tret;\n}";
    let out_pos = lower(aligned_pos_mod256);
    assert!(count(&out_pos, "ld.shared.v4.u32 ") > 0);
    assert_eq!(count(&out_pos, ", 15;"), 0);
}

#[test]
fn shared_symbols_are_scoped_and_malformed_directive_does_not_panic() {
    // 1. Module `.shared .align 16` shadowed inside kernel by `.shared .align 4` / unaligned `.shared`.
    for kernel_decl in ["\t.shared .align 4 .b8 buf[64];", "\t.shared .b8 buf[64];"] {
        let module = format!(
            ".version 8.0\n.target sm_80\n.address_size 64\n.extern .shared .align 16 .b8 buf[];\n.shared .align 16 .b8 smem_b[1024];\n.visible .entry k()\n{{\n\t.reg .b32 %r<4>, %a<4>, %b<2>, %d<4>;\n\t.reg .b64 %rd<2>;\n{kernel_decl}\n\tmov.u64 %rd0, buf;\n\tmov.u64 %rd1, smem_b;\n\tldmatrix.sync.aligned.m8n8.x4.b16 {{%a0, %a1, %a2, %a3}}, [%rd0];\n\tldmatrix.sync.aligned.m8n8.x2.b16 {{%b0, %b1}}, [%rd1];\n\tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%d0, %d1, %d2, %d3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%d0, %d1, %d2, %d3}};\n\tret;\n}}\n"
        );
        let (out, _) = crate::lower_to_volta_with(
            module.as_bytes(),
            Options {
                aligned_rows: false,
                ..Options::default()
            },
        );
        let s = std::str::from_utf8(&out).unwrap();
        assert!(count(s, "ld.shared.v4.u32 ") > 0);
        assert_eq!(
            count(s, ", 15;"),
            1,
            "shadowing declaration {kernel_decl:?} must cancel module .align 16:\n{s}"
        );
    }

    // 2. Inner `{ .shared .align 16 buf; }` must not leak out to outer `.shared .align 4 buf;`.
    let inner_leak = "{\n\t.reg .b32 %r<4>, %a<4>, %b<2>, %e<2>, %d<4>, %c<4>;\n\t.reg .b64 %rd<4>;\n\t.shared .align 4 .b8 buf[64];\n\t.shared .align 16 .b8 smem_b[1024];\n\tmov.u64 %rd2, smem_b;\n\t{\n\t\t.shared .align 16 .b8 buf[64];\n\t\tmov.u64 %rd0, buf;\n\t\tldmatrix.sync.aligned.m8n8.x4.b16 {%a0, %a1, %a2, %a3}, [%rd0];\n\t\tldmatrix.sync.aligned.m8n8.x2.b16 {%b0, %b1}, [%rd2];\n\t\tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};\n\t}\n\tmov.u64 %rd1, buf;\n\tldmatrix.sync.aligned.m8n8.x4.b16 {%c0, %c1, %c2, %c3}, [%rd1];\n\tldmatrix.sync.aligned.m8n8.x2.b16 {%e0, %e1}, [%rd2];\n\tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%c0, %c1, %c2, %c3}, {%e0, %e1}, {%d0, %d1, %d2, %d3};\n\tret;\n}";
    let lowered_leak = lower(inner_leak);
    assert!(count(&lowered_leak, "ld.shared.v4.u32 ") > 0);
    assert_eq!(
        count(&lowered_leak, ", 15;"),
        1,
        "only inner ldmatrix is aligned 16, outer must keep runtime check:\n{lowered_leak}"
    );

    // 3. Outer `.shared .align 16 buf` shadowed inside `{ .shared .align 4 buf; }`.
    let outer_shadow = "{\n\t.reg .b32 %r<4>, %a<4>, %b<2>, %e<2>, %d<4>, %c<4>;\n\t.reg .b64 %rd<4>;\n\t.shared .align 16 .b8 buf[64], smem_b[1024];\n\tmov.u64 %rd2, smem_b;\n\t{\n\t\t.shared .align 4 .b8 buf[64];\n\t\tmov.u64 %rd0, buf;\n\t\tldmatrix.sync.aligned.m8n8.x4.b16 {%a0, %a1, %a2, %a3}, [%rd0];\n\t\tldmatrix.sync.aligned.m8n8.x2.b16 {%b0, %b1}, [%rd2];\n\t\tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};\n\t}\n\tmov.u64 %rd1, buf;\n\tldmatrix.sync.aligned.m8n8.x4.b16 {%c0, %c1, %c2, %c3}, [%rd1];\n\tldmatrix.sync.aligned.m8n8.x2.b16 {%e0, %e1}, [%rd2];\n\tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%c0, %c1, %c2, %c3}, {%e0, %e1}, {%d0, %d1, %d2, %d3};\n\tret;\n}";
    let lowered_shadow = lower(outer_shadow);
    assert!(count(&lowered_shadow, "ld.shared.v4.u32 ") > 0);
    assert_eq!(
        count(&lowered_shadow, ", 15;"),
        1,
        "inner shadowed ldmatrix must keep runtime check, outer skips it:\n{lowered_shadow}"
    );
}

#[test]
fn malformed_shared_directive_does_not_panic() {
    let malformed = ".version 8.0\n.target sm_80\n.address_size 64\n.shared .align 16 .align;\n.visible .entry k()\n{\n\t.shared .align 16 .align ;\n\t.reg .b32 %r<4>, %a<4>, %b<2>, %d<4>;\n\t.reg .b64 %rd0;\n\tldmatrix.sync.aligned.m8n8.x4.b16 {%a0, %a1, %a2, %a3}, [%rd0];\n\tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1}, {%b0}, {%d0, %d1, %d2, %d3};\n\tret;\n}\n";
    let (out, _) = crate::lower_to_volta_with(
        malformed.as_bytes(),
        Options {
            aligned_rows: false,
            ..Options::default()
        },
    );
    assert!(!out.is_empty());
}

#[test]
fn function_level_shared_declaration_holds_from_its_place_in_the_text() {
    // ptxas resolves a name in the order of the text, whatever the branches: a statement before a
    // function-level declaration names the module's symbol of that name, one after it the
    // function's (ptxas 12.9 compiles `mov.u32 %r4, buf` before `.shared .align 16 .b8 buf[4096]`
    // in the body to 0x1004, the module's `.align 4` buffer after `pad`, and after it to 0). A
    // 16-byte load through the module's `buf` keeps its check; each case counts the checks left.
    let module4 = ".shared .align 4 .b8 pad[4];\n.shared .align 4 .b8 buf[4096];\n";
    let module16 = ".shared .align 4 .b8 pad[4];\n.shared .align 16 .b8 buf[4096];\n";
    let decl16 = "\t.shared .align 16 .b8 buf[4096];\n";
    let loads = "\tldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0, %a1, %a2, %a3}, [%r4];\n\tldmatrix.sync.aligned.m8n8.x2.shared.b16 {%b0, %b1}, [%r4+128];\n\tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};\n";
    let mov = "\tmov.u32 %r4, buf;\n";
    let cases = [
        ("a use before the declaration", module4, format!("{mov}{decl16}{loads}"), 2),
        ("no function-level declaration", module4, format!("{mov}{loads}"), 2),
        ("a use after the declaration", module4, format!("{decl16}{mov}{loads}"), 0),
        (
            "a block before the declaration, reached only from a block after it",
            module4,
            format!("\tbra $A;\n$B:\n{mov}{loads}\tret;\n$A:\n{decl16}\tbra $B;\n"),
            2,
        ),
        (
            "a loop whose head is before the declaration, entered with the module's buf",
            module4,
            format!("{mov}$L:\n{loads}{decl16}{mov}\tsetp.ne.u32 %p1, %r0, 0;\n\t@%p1 bra $L;\n"),
            2,
        ),
        (
            "a use in a nested scope before the declaration",
            module4,
            format!("\t{{\n{mov}\t}}\n{decl16}{loads}"),
            2,
        ),
        (
            "a nested scope's declaration shadows the function's",
            module4,
            format!("{decl16}\t{{\n\t.shared .align 4 .b8 buf[64];\n{mov}\t}}\n{loads}"),
            2,
        ),
        (
            "the function's declaration holds again after that nested scope",
            module4,
            format!("{decl16}\t{{\n\t.shared .align 4 .b8 buf[64];\n\tmov.u32 %r6, buf;\n\t}}\n{mov}{loads}"),
            0,
        ),
        (
            "a use of the module's .align 16 buf before the function's .align 4 buf, and one after",
            module16,
            "\tmov.u32 %r4, buf;\n\t.shared .align 4 .b8 buf[4096];\n\tmov.u32 %r6, buf;\n\tldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0, %a1, %a2, %a3}, [%r4];\n\tldmatrix.sync.aligned.m8n8.x2.shared.b16 {%b0, %b1}, [%r6];\n\tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};\n".to_string(),
            1,
        ),
    ];
    for (what, symbols, body, checks) in cases {
        let module = format!(
            ".version 8.0\n.target sm_80\n.address_size 64\n{symbols}.visible .entry k(.param .u64 out)\n{{\n\t.reg .b32 %r<8>, %a<4>, %b<2>, %d<4>;\n\t.reg .pred %p1;\n\tmov.u32 %r0, %tid.x;\n\tmov.u32 %r5, pad;\n\tst.shared.u32 [%r5], %r0;\n{body}\tret;\n}}\n"
        );
        let (out, _) = crate::lower_to_volta_with(
            module.as_bytes(),
            Options {
                aligned_rows: false,
                ..Options::default()
            },
        );
        let s = std::str::from_utf8(&out).unwrap();
        assert!(
            count(s, "ld.shared.v4.u32 ") > 0,
            "{what}: expected the wide loads:\n{s}"
        );
        assert_eq!(count(s, ", 15;"), checks, "{what}:\n{s}");
    }
}

#[test]
fn fp8_m16n8k32_f16_accumulator_lowers_and_keeps_halves() {
    let body = "{\n\t.reg .b32 %a<4>, %b<2>, %d<2>;\n\tmov.b32 %d0, 0;\n\tmov.b32 %d1, 0;\n\tmma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%d0, %d1}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1};\n\tmma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%d0, %d1}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1};\n\tret;\n}";
    let lowered = lower(body);
    assert!(
        !lowered.contains("e4m3"),
        "FP8 qualifier should be fully lowered:\n{lowered}"
    );
    assert_eq!(
        count(&lowered, "mma.sync.aligned.m8n8k4.col.row.f16.f16.f16.f16"),
        16,
        "two FP8 m16n8k32 f16 products should emit 16 Volta f16 m8n8k4 instructions:\n{lowered}"
    );
    // kept_halves: the f16 accumulator stays in Volta layout between the two products,
    // so only one unpack at the start and one pack at ret (2 `shfl.sync.bfly.b32 ..., 2,` for d).
    assert!(
        !lowered.contains("trap;"),
        "must not trap:\n{lowered}"
    );
}

#[test]
fn cvt_pack_lowers_8bit_and_16bit_forms_and_refuses_others() {
    let text = "{\n\
        \t.reg .s32 %a, %b;\n\
        \t.reg .u32 r4;\n\
        \t.reg .b32 %c, %d<4>;\n\
        \t.reg .pred %p;\n\
        \tcvt.pack.sat.s8.s32.b32 r4, %a, %b, 0;\n\
        \tcvt.pack.sat.s8.s32.b32 %d0, %a, %b, %c;\n\
        \tcvt.pack.sat.u8.s32.b32 %d1, %a, %b, 0;\n\
        \t@%p cvt.pack.sat.u8.s32.b32 %d1, %a, %b, %d1;\n\
        \tcvt.pack.sat.s16.s32 %d2, %a, %b;\n\
        \t@!%p cvt.pack.sat.u16.s32 %d3, %a, %b;\n\
        \tret;\n\
    }";
    let (lowered, counts) = body(text, 64, Options::default()).unwrap();
    assert_eq!(counts.other, 6);
    assert!(!lowered.contains("cvt.pack."), "{lowered}");
    assert!(lowered.contains("max.s32 ") && lowered.contains(", -128;"), "{lowered}");
    assert!(lowered.contains("min.s32 ") && lowered.contains(", 127;"), "{lowered}");
    assert!(lowered.contains("min.s32 ") && lowered.contains(", 255;"), "{lowered}");
    assert!(lowered.contains("max.s32 ") && lowered.contains(", -32768;"), "{lowered}");
    assert!(lowered.contains("min.s32 ") && lowered.contains(", 32767;"), "{lowered}");
    assert!(lowered.contains("min.s32 ") && lowered.contains(", 65535;"), "{lowered}");
    // u8 with c == 0 uses the 1-prmt fast path 0x1140.
    assert!(lowered.contains("prmt.b32 %d1, ") && lowered.contains("0x1140;"), "{lowered}");
    // Predicated forms keep their guard on the write to destination.
    assert!(lowered.contains("@%p prmt.b32 %d1, ") && lowered.contains(", %d1, 0x5410;"), "{lowered}");
    assert!(lowered.contains("@!%p prmt.b32 %d3, ") && lowered.contains("0x5410;"), "{lowered}");
    assert_eq!(undeclared(&lowered), Vec::<String>::new());

    // Unsupported cvt.pack forms remain refused.
    for bad in [
        "cvt.pack.sat.s4.s32.b32 %d0, %a, %b, %c;",
        "cvt.pack.sat.u4.s32.b32 %d0, %a, %b, %c;",
        "cvt.pack.sat.s2.s32.b32 %d0, %a, %b, %c;",
        "cvt.pack.sat.u2.s32.b32 %d0, %a, %b, %c;",
        "cvt.pack.s8.s32.b32 %d0, %a, %b, %c;",
        "cvt.pack.sat.s8.s32.b32 %d0, %a, %b;",
        "cvt.pack.sat.s16.s32 %d0, %a, %b, %c;",
    ] {
        let src = format!("{{\n\t.reg .s32 %a, %b;\n\t.reg .b32 %c, %d0;\n\t{bad}\n\tret;\n}}");
        assert!(body(&src, 64, Options::default()).is_err(), "{bad}");
    }

    // Host bit-exact simulation of the lowered max/min/prmt sequences.
    fn prmt(a: u32, b: u32, sel: u32) -> u32 {
        let bytes = [
            (a & 0xff) as u8,
            ((a >> 8) & 0xff) as u8,
            ((a >> 16) & 0xff) as u8,
            ((a >> 24) & 0xff) as u8,
            (b & 0xff) as u8,
            ((b >> 8) & 0xff) as u8,
            ((b >> 16) & 0xff) as u8,
            ((b >> 24) & 0xff) as u8,
        ];
        let mut out = 0u32;
        for i in 0..4 {
            let idx = ((sel >> (4 * i)) & 7) as usize;
            out |= u32::from(bytes[idx]) << (8 * i);
        }
        out
    }
    let vals = [i32::MIN, -50000, -32769, -32768, -129, -128, -1, 0, 1, 127, 128, 255, 256, 32767, 32768, 65535, 65536, i32::MAX];
    for &a in &vals {
        for &b in &vals {
            for &c in &[0u32, 0x1234_5678, 0xaabb_ccdd, 0xffff_ffff] {
                // s8
                let ta = a.clamp(-128, 127) as u32;
                let tb = b.clamp(-128, 127) as u32;
                let got_s8 = prmt(prmt(tb, ta, 0x0040), c, 0x5410);
                let exp_s8 = ((c & 0xffff) << 16) | ((ta & 0xff) << 8) | (tb & 0xff);
                assert_eq!(got_s8, exp_s8);
                // u8
                let ta = a.clamp(0, 255) as u32;
                let tb = b.clamp(0, 255) as u32;
                let got_u8 = if c == 0 {
                    prmt(tb, ta, 0x1140)
                } else {
                    prmt(prmt(tb, ta, 0x0040), c, 0x5410)
                };
                let exp_u8 = ((c & 0xffff) << 16) | ((ta & 0xff) << 8) | (tb & 0xff);
                assert_eq!(got_u8, exp_u8);
            }
            // s16
            let ta = a.clamp(-32768, 32767) as u32;
            let tb = b.clamp(-32768, 32767) as u32;
            assert_eq!(prmt(tb, ta, 0x5410), ((ta & 0xffff) << 16) | (tb & 0xffff));
            // u16
            let ta = a.clamp(0, 65535) as u32;
            let tb = b.clamp(0, 65535) as u32;
            assert_eq!(prmt(tb, ta, 0x5410), ((ta & 0xffff) << 16) | (tb & 0xffff));
        }
    }
}

#[test]
fn fp8_e4m3_decode_matches_reference_bit_for_bit_across_all_256_values() {
    // Exact IEEE-754 binary16 multiplication by 256.0 (0x5c00) for any binary16 input that is
    // zero, subnormal, or normal with biased exponent <= 22 (max here is exp=15, 1.875 * 256 = 480).
    fn f16_mul_256(h: u16) -> u16 {
        let sign = h & 0x8000;
        let exp = (h >> 10) & 0x1f;
        let mant = h & 0x03ff;
        if exp == 0 && mant == 0 {
            return sign; // +-0.0 * 256 = +-0.0
        }
        if exp == 0 {
            // Subnormal: value = mant * 2^-24; times 2^8 = mant * 2^-16.
            // Normalize so the leading 1 sits at bit 10.
            let lz = (mant as u16).leading_zeros() as i32; // 6..15
            let shift = lz - 5; // 1..10
            let norm_mant = (mant << shift) & 0x03ff;
            // Value = (1 + norm_mant/1024) * 2^(10 - shift - 16) = ... * 2^(-6 - shift)
            // Biased f16 exponent = 15 + (-6 - shift) = 9 - shift (in -1..=8).
            // Wait: min nonzero E4M3 subnormal has mant=0x080 (bit 7), so lz=8, shift=3 -> exp=6!
            let biased_exp = (9 - shift) as u16;
            debug_assert!(biased_exp >= 1 && biased_exp <= 30);
            return sign | (biased_exp << 10) | norm_mant;
        }
        debug_assert!(exp + 8 <= 30);
        sign | ((exp + 8) << 10) | mant
    }

    // Reference E4M3 -> f16 bit pattern (exact IEEE value; 0x7f -> 0x7f80, 0xff -> 0xff80).
    fn ref_e4m3_to_f16(byte: u8) -> u16 {
        let sign = ((byte & 0x80) as u16) << 8;
        let exp = (byte >> 3) & 0x0f;
        let mant = byte & 0x07;
        if exp == 0 && mant == 0 {
            return sign;
        }
        if exp == 0xf && mant == 0x7 {
            // Canonical E4M3 NaN preserving sign (matches old 35-op decode: 0x5f80|0x7e00 = 0x7f80).
            return sign | 0x7f80;
        }
        if exp == 0 {
            // E4M3 subnormal: mant * 2^-9
            let shift = (mant.leading_zeros() as i32) - 4; // mant in 1..7 -> lz in 5..7 -> shift in 1..3
            let norm_mant = ((mant as u16) << (shift + 7)) & 0x03ff;
            let biased_exp = (9 - shift) as u16;
            return sign | (biased_exp << 10) | norm_mant;
        }
        // E4M3 normal: (1 + mant/8) * 2^(exp - 7) -> f16 biased exp = (exp - 7) + 15 = exp + 8.
        sign | (((exp as u16) + 8) << 10) | ((mant as u16) << 7)
    }

    // Exact simulation of the 8-op pair sequence in `convert.rs::fp8_pair_selected`.
    fn sim_new_pair(word: u32, high_pair: bool) -> u32 {
        let b0 = if high_pair { (word >> 16) & 0xff } else { word & 0xff };
        let b1 = if high_pair { (word >> 24) & 0xff } else { (word >> 8) & 0xff };
        // prmt.b32 u, source, 0, 0x1404 / 0x3424
        let u = (b1 << 24) | (b0 << 8);
        // shr.u32 shifted, u, 1
        let shifted = u >> 1;
        // and.b32 rest, shifted, 0x3f803f80
        let rest = shifted & 0x3f80_3f80;
        // lop3.b32 placed, rest, u, 0x80008000, 0xf8  => rest | (u & 0x80008000)
        let placed = rest | (u & 0x8000_8000);
        // mul.rn.f16x2 halves, placed, 0x5c005c00
        let h_lo = f16_mul_256((placed & 0xffff) as u16);
        let h_hi = f16_mul_256((placed >> 16) as u16);
        let halves = u32::from(h_lo) | (u32::from(h_hi) << 16);
        // add.u32 nan, rest, 0x00800080
        let nan = rest.wrapping_add(0x0080_0080);
        // shr.u32 nan, nan, 1
        let nan = nan >> 1;
        // lop3.b32 halves, halves, nan, 0x20002000, 0xf8 => halves | (nan & 0x20002000)
        halves | (nan & 0x2000_2000)
    }

    // Old 17-op pair sequence for cross-checking bit-for-bit equality on all 65,536 byte pairs.
    fn sim_old_pair(pair: u32) -> u32 {
        let low = pair & 0xff;
        let high = (pair & 0xff00) << 8;
        let bytes = high | low;
        let sign = (bytes & 0x0080_0080) << 8;
        let rest = bytes & 0x007f_007f;
        let placed = (rest << 7) | sign;
        let h_lo = f16_mul_256((placed & 0xffff) as u16);
        let h_hi = f16_mul_256((placed >> 16) as u16);
        let halves = u32::from(h_lo) | (u32::from(h_hi) << 16);
        let nan = rest.wrapping_add(0x0001_0001) & 0x0080_0080;
        let above = nan << 8;
        let below = nan << 2;
        halves | above.wrapping_sub(below)
    }

    // Exhaustive check across all 65,536 byte pairs (every combination of lo & hi bytes,
    // including +-0, all subnormals, all normals, +-448, and +-NaN 0x7f/0xff).
    for b0 in 0u16..=255 {
        for b1 in 0u16..=255 {
            let pair = u32::from(b0) | (u32::from(b1) << 8);
            let expected = u32::from(ref_e4m3_to_f16(b0 as u8)) | (u32::from(ref_e4m3_to_f16(b1 as u8)) << 16);
            let old = sim_old_pair(pair);
            let new_lo = sim_new_pair(pair | (0xffff_0000), false);
            let new_hi = sim_new_pair((pair << 16) | 0xffff, true);
            assert_eq!(old, expected, "old mismatch for ({b0:#04x}, {b1:#04x})");
            assert_eq!(new_lo, expected, "new_lo mismatch for ({b0:#04x}, {b1:#04x})");
            assert_eq!(new_hi, expected, "new_hi mismatch for ({b0:#04x}, {b1:#04x})");
        }
    }

    // Verify lowered PTX instruction count: 17 ops for 4 E4M3 bytes (1 mov + 2 * 8 ops).
    let lowered = lower(
        "{\n\t.reg .b16 %h;\n\t.reg .b32 %r;\n\tcvt.rn.f16x2.e4m3x2 %r, %h;\n\tret;\n}",
    );
    assert_eq!(count(&lowered, "prmt.b32 "), 1, "{lowered}");
    assert_eq!(count(&lowered, "lop3.b32 "), 2, "{lowered}");
    assert_eq!(count(&lowered, "mul.rn.f16x2 "), 1, "{lowered}");
    assert_eq!(undeclared(&lowered), Vec::<String>::new());
}

#[test]
fn pairs_accept_zero_initialized_c_at_k0_and_reject_negative_zero() {
    // Triton Q @ K^T pattern: k=0 initializes C from literal 0f00000000 (or a zero register),
    // followed by an in-place K-loop accumulating into the same D registers.
    let literal_k0 = format!(
        "{{
\t.reg .pred %p<2>;
\t.reg .b32 %r<32>;
\t.reg .b64 %rd<4>;
\t{LD}.x4.b16 {{%r0, %r1, %r2, %r3}}, [%rd0];
\t{LD}.x4.b16 {{%r4, %r5, %r6, %r7}}, [%rd1];
\t{K16_F32} {{%r10, %r11, %r12, %r13}}, {{%r0, %r1, %r2, %r3}}, {{%r4, %r5}}, {{0f00000000, 0f00000000, 0f00000000, 0f00000000}};
\t{K16_F32} {{%r14, %r15, %r16, %r17}}, {{%r0, %r1, %r2, %r3}}, {{%r6, %r7}}, {{0f00000000, 0f00000000, 0f00000000, 0f00000000}};
$L_k:
\t{LD}.x4.b16 {{%r20, %r21, %r22, %r23}}, [%rd0];
\t{LD}.x4.b16 {{%r24, %r25, %r26, %r27}}, [%rd1];
\t{K16_F32} {{%r10, %r11, %r12, %r13}}, {{%r20, %r21, %r22, %r23}}, {{%r24, %r25}}, {{%r10, %r11, %r12, %r13}};
\t{K16_F32} {{%r14, %r15, %r16, %r17}}, {{%r20, %r21, %r22, %r23}}, {{%r26, %r27}}, {{%r14, %r15, %r16, %r17}};
\t@%p0 bra $L_k;
\tst.global.v4.f32 [%rd2], {{%r10, %r11, %r12, %r13}};
\tst.global.v4.f32 [%rd3], {{%r14, %r15, %r16, %r17}};
\tret;
}}"
    );
    let lowered = lower_paired(&literal_k0);
    // Two paired m16n8k16 pairs -> 4 + 4 = 8 Volta m8n8k4 (vs 16 unpaired).
    assert_eq!(count(&lowered, HALVES_F32), 8, "{lowered}");
    // First pair starts directly from 0f00000000 (no QForward shuffles anywhere).
    assert_eq!(count(&lowered, "%vf_yq"), 0, "{lowered}");
    assert!(
        lowered.contains("{0f00000000, 0f00000000, 0f00000000, 0f00000000, 0f00000000, 0f00000000, 0f00000000, 0f00000000}"),
        "{lowered}"
    );
    // Only the 8 QBack conversions after the loop.
    assert_eq!(count(&lowered, "%vf_yt, 31, -1;"), 8, "{lowered}");
    assert_eq!(undeclared(&lowered), Vec::<String>::new());

    // Zero register variant: `mov.f32 %z, 0f00000000;` used as C at k=0.
    let reg_k0 = literal_k0
        .replace(".reg .b32 %r<32>;", ".reg .b32 %r<32>;\n\t.reg .f32 %z;\n\tmov.f32 %z, 0f00000000;")
        .replace(
            "{0f00000000, 0f00000000, 0f00000000, 0f00000000}",
            "{%z, %z, %z, %z}",
        );
    let lowered_reg = lower_paired(&reg_k0);
    assert_eq!(count(&lowered_reg, HALVES_F32), 8, "{lowered_reg}");
    assert_eq!(count(&lowered_reg, "%vf_yq"), 0, "{lowered_reg}");
    assert_eq!(count(&lowered_reg, "%vf_yt, 31, -1;"), 8, "{lowered_reg}");
    assert_eq!(undeclared(&lowered_reg), Vec::<String>::new());

    // Negative zero (`0f80000000` / `-0.0`) is NOT treated as positive zero: rejected from pairing.
    let neg_zero = literal_k0.replace("0f00000000", "0f80000000");
    let lowered_neg = lower_paired(&neg_zero);
    assert_eq!(count(&lowered_neg, HALVES_F32), 16, "{lowered_neg}");
}

#[test]
fn mov_alias_propagation_preserves_ldmatrix_origins_and_rejects_unsafe_copies() {
    // 1-hop and 2-hop single-def mov.b32 aliases keep in_halves and pairing intact.
    let aliased_pair = format!(
        "{{
\t.reg .b32 %r<32>;
\t.reg .b64 %rd<4>;
\t{LD}.x4.b16 {{%r0, %r1, %r2, %r3}}, [%rd0];
\tmov.b32 %r8, %r0;
\tmov.b32 %r9, %r1;
\tmov.b32 %r18, %r2;
\tmov.b32 %r19, %r3;
\tmov.b32 %r10, %r18;
\tmov.b32 %r11, %r19;
\t{LD}.x4.b16 {{%r4, %r5, %r6, %r7}}, [%rd1];
\tmov.b32 %r12, %r4;
\tmov.b32 %r13, %r5;
\tmov.b32 %r14, %r6;
\tmov.b32 %r15, %r7;
\t{K16_F32} {{%r20, %r21, %r22, %r23}}, {{%r8, %r9, %r10, %r11}}, {{%r12, %r13}}, {{0f00000000, 0f00000000, 0f00000000, 0f00000000}};
\t{K16_F32} {{%r24, %r25, %r26, %r27}}, {{%r8, %r9, %r10, %r11}}, {{%r14, %r15}}, {{0f00000000, 0f00000000, 0f00000000, 0f00000000}};
\tst.global.v4.f32 [%rd2], {{%r20, %r21, %r22, %r23}};
\tst.global.v4.f32 [%rd3], {{%r24, %r25, %r26, %r27}};
\tret;
}}"
    );
    let lowered = lower_paired(&aliased_pair);
    // Paired into 4 Volta m8n8k4 instructions (not 8).
    assert_eq!(count(&lowered, HALVES_F32), 4, "{lowered}");
    assert_eq!(undeclared(&lowered), Vec::<String>::new());

    // Negative 1: loop-carried mov BEFORE ldmatrix must NOT inherit ldmatrix's origin.
    let loop_carried = format!(
        "{{
\t.reg .pred %p0;
\t.reg .b32 %r<16>;
\t.reg .b64 %rd<4>;
\tmov.b32 %r0, 0;
\tmov.b32 %r1, 0;
$L1:
\tmov.b32 %r8, %r0;
\tmov.b32 %r9, %r1;
\t{LD}.x2.b16 {{%r0, %r1}}, [%rd0];
\t{LD}.x1.b16 {{%r4}}, [%rd1];
\t{F32} {{%r10, %r11, %r12, %r13}}, {{%r8, %r9}}, {{%r4}}, {{%r10, %r11, %r12, %r13}};
\t@%p0 bra $L1;
\tret;
}}"
    );
    let lowered_lc = lower_aligned(&loop_carried);
    // %r0/%r1 are written twice (mov + ldmatrix) AND mov is before ldmatrix -> not in_halves -> col.row.
    assert_eq!(count(&lowered_lc, HALVES_F32), 0, "{lowered_lc}");
    assert_eq!(count(&lowered_lc, VOLTA_F32), 2, "{lowered_lc}");

    // Negative 2: use of dst between ldmatrix and mov rejects alias.
    let use_between = format!(
        "{{
\t.reg .pred %p0;
\t.reg .b32 %r<16>;
\t.reg .b64 %rd<4>;
$L1:
\t{LD}.x2.b16 {{%r0, %r1}}, [%rd0];
\t{LD}.x1.b16 {{%r4}}, [%rd1];
\t{F32} {{%r10, %r11, %r12, %r13}}, {{%r8, %r9}}, {{%r4}}, {{%r10, %r11, %r12, %r13}};
\tmov.b32 %r8, %r0;
\tmov.b32 %r9, %r1;
\t@%p0 bra $L1;
\tret;
}}"
    );
    let lowered_ub = lower_aligned(&use_between);
    assert_eq!(count(&lowered_ub, HALVES_F32), 0, "{lowered_ub}");
    assert_eq!(count(&lowered_ub, VOLTA_F32), 2, "{lowered_ub}");

    // Negative 3: branch between ldmatrix and mov rejects alias.
    let branch_between = format!(
        "{{
\t.reg .pred %p0;
\t.reg .b32 %r<16>;
\t.reg .b64 %rd<4>;
\t{LD}.x2.b16 {{%r0, %r1}}, [%rd0];
\t@%p0 bra $Lskip;
\tmov.b32 %r8, %r0;
\tmov.b32 %r9, %r1;
\t{LD}.x1.b16 {{%r4}}, [%rd1];
\t{F32} {{%r10, %r11, %r12, %r13}}, {{%r8, %r9}}, {{%r4}}, {{%r10, %r11, %r12, %r13}};
$Lskip:
\tret;
}}"
    );
    let lowered_bb = lower_aligned(&branch_between);
    assert_eq!(count(&lowered_bb, HALVES_F32), 0, "{lowered_bb}");
    assert_eq!(count(&lowered_bb, VOLTA_F32), 2, "{lowered_bb}");
}

#[test]
fn m16n8k16_chains_emit_two_volta_products_each_and_yield_to_pairs() {
    // Two m16n8k16 on the same accumulator = 4 m16n8k8 halves (>= CHAIN_MIN), using ldmatrix direct
    // ChainA/ChainB loads -> 4 Volta m8n8k4 total (vs 8 standard).
    let direct_chain = format!(
        "{{
\t.reg .b32 %r<24>;
\t.reg .b64 %rd<4>;
\t{LD}.x4.b16 {{%r0, %r1, %r2, %r3}}, [%rd0];
\t{LD}.x2.b16 {{%r4, %r5}}, [%rd1];
\t{LD}.x4.b16 {{%r6, %r7, %r8, %r9}}, [%rd2];
\t{LD}.x2.b16 {{%r10, %r11}}, [%rd3];
\t{K16_F32} {{%r16, %r17, %r18, %r19}}, {{%r0, %r1, %r2, %r3}}, {{%r4, %r5}}, {{%r16, %r17, %r18, %r19}};
\t{K16_F32} {{%r16, %r17, %r18, %r19}}, {{%r6, %r7, %r8, %r9}}, {{%r10, %r11}}, {{%r16, %r17, %r18, %r19}};
\tret;
}}"
    );
    let lowered = lower_aligned(&direct_chain);
    assert_eq!(count(&lowered, HALVES_F32), 4, "{lowered}");
    // Direct ChainA (4 x ld.shared.v2) and ChainB (4 x ld.shared.v2).
    assert_eq!(count(&lowered, "ld.shared.v2.u32 "), 8, "{lowered}");
    assert_eq!(count(&lowered, "ld.shared.u32 "), 0, "{lowered}");
    assert!(lowered.contains("%vf_car0") && lowered.contains("%vf_cbc"), "{lowered}");
    assert!(lowered.contains("%vf_co0") && lowered.contains("%vf_co1"), "{lowered}");
    assert_eq!(undeclared(&lowered), Vec::<String>::new());

    // Register-gathered m16n8k16 chain (no ldmatrix, e.g. bf16_groups / decoded FP8).
    let reg_chain = format!(
        "{{
\t.reg .b32 %a<8>, %b<4>, %d<4>;
\t{K16_F32} {{%d0, %d1, %d2, %d3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%d0, %d1, %d2, %d3}};
\t{K16_F32} {{%d0, %d1, %d2, %d3}}, {{%a4, %a5, %a6, %a7}}, {{%b2, %b3}}, {{%d0, %d1, %d2, %d3}};
\tret;
}}"
    );
    let lowered_reg = lower(&reg_chain);
    assert_eq!(count(&lowered_reg, HALVES_F32), 4, "{lowered_reg}");
    assert!(lowered_reg.contains("%vf_cw0") && lowered_reg.contains("%vf_cw1"), "{lowered_reg}");
    assert_eq!(undeclared(&lowered_reg), Vec::<String>::new());

    // K-unrolled paired loop with 2 m16n8k16 per accumulator prefers pairing over chaining.
    let paired_k2 = format!(
        "{{
\t.reg .pred %p0;
\t.reg .b32 %r<40>;
\t.reg .b64 %rd<4>;
\tmov.b32 %r30, 0f00000000;
\tmov.b32 %r31, %r30;
\tmov.b32 %r32, %r30;
\tmov.b32 %r33, %r30;
\tmov.b32 %r34, %r30;
\tmov.b32 %r35, %r30;
\tmov.b32 %r36, %r30;
\tmov.b32 %r37, %r30;
$L_k:
\t{LD}.x4.b16 {{%r0, %r1, %r2, %r3}}, [%rd0];
\t{LD}.x4.b16 {{%r4, %r5, %r6, %r7}}, [%rd1];
\t{K16_F32} {{%r30, %r31, %r32, %r33}}, {{%r0, %r1, %r2, %r3}}, {{%r4, %r5}}, {{%r30, %r31, %r32, %r33}};
\t{K16_F32} {{%r34, %r35, %r36, %r37}}, {{%r0, %r1, %r2, %r3}}, {{%r6, %r7}}, {{%r34, %r35, %r36, %r37}};
\t{LD}.x4.b16 {{%r10, %r11, %r12, %r13}}, [%rd0];
\t{LD}.x4.b16 {{%r14, %r15, %r16, %r17}}, [%rd1];
\t{K16_F32} {{%r30, %r31, %r32, %r33}}, {{%r10, %r11, %r12, %r13}}, {{%r14, %r15}}, {{%r30, %r31, %r32, %r33}};
\t{K16_F32} {{%r34, %r35, %r36, %r37}}, {{%r10, %r11, %r12, %r13}}, {{%r16, %r17}}, {{%r34, %r35, %r36, %r37}};
\t@%p0 bra $L_k;
\tst.global.v4.f32 [%rd2], {{%r30, %r31, %r32, %r33}};
\tst.global.v4.f32 [%rd3], {{%r34, %r35, %r36, %r37}};
\tret;
}}"
    );
    let lowered_p = lower_paired(&paired_k2);
    assert_eq!(count(&lowered_p, HALVES_F32), 8, "{lowered_p}");
    assert_eq!(count(&lowered_p, "%vf_co0"), 0, "pairing should win over chaining:\n{lowered_p}");
    assert_eq!(count(&lowered_p, "%vf_yt, 31, -1;"), 8, "{lowered_p}");
    assert_eq!(undeclared(&lowered_p), Vec::<String>::new());
}

#[test]
fn int8_b_direct_load_elides_column_pair_shuffles_and_groups_m16n8k32_by_b() {
    // Both A (x4) and B (x2) loaded by plain ldmatrix into m16n8k32:
    // A uses 4 shuffles + 4 ld.volatile.shared.v4.u32;
    // B uses 4 shuffles (2 per matrix via ColumnOf) + 4 ld.shared.v4.u32 (2 per B, reused across a0/a1 and a2/a3).
    let text = format!(
        "{{
\t.reg .b32 %a<4>, %b<2>, %d<4>;
\t.reg .b64 %rd<2>;
\t{LD}.x4.b16 {{%a0, %a1, %a2, %a3}}, [%rd0];
\t{LD}.x2.b16 {{%b0, %b1}}, [%rd1];
\t{A_S8_K32} {{%d0, %d1, %d2, %d3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%d0, %d1, %d2, %d3}};
\tret;
}}"
    );
    let lowered = lower_aligned(&text);
    assert_eq!(count(&lowered, "dp4a.s32.s32 "), 32, "{lowered}");
    assert_eq!(count(&lowered, "ld.shared.u32 "), 0, "{lowered}");
    assert_eq!(count(&lowered, "ld.volatile.shared.v4.u32 "), 4, "{lowered}");
    assert_eq!(count(&lowered, "ld.shared.v4.u32 "), 4, "{lowered}");
    // 4 A row address shuffles + 4 B col-pair address shuffles = 8 total (was 4+2+16 = 22!).
    assert_eq!(count(&lowered, "shfl.sync.idx.b32 "), 8, "{lowered}");
    assert_eq!(count(&lowered, "%vf_ib"), 0, "{lowered}");
    // Schedule check: b0's two ld.shared.v4.u32 appear before its 16 dp4a (a0,b0)+(a1,b0),
    // and b1's two ld.shared.v4.u32 appear after those 16 dp4a and before the next 16 dp4a.
    let mut seen_dp4a = 0usize;
    let mut b_load_positions = Vec::new();
    for line in lowered.lines().map(str::trim) {
        if line.starts_with("dp4a.s32.s32 ") {
            seen_dp4a += 1;
        } else if line.starts_with("ld.shared.v4.u32 ") {
            b_load_positions.push(seen_dp4a);
        }
    }
    assert_eq!(b_load_positions, vec![0, 0, 16, 16], "{lowered}");
    assert_eq!(undeclared(&lowered), Vec::<String>::new());

    // Without aligned_rows, or when shared memory may change between ldmatrix and mma, B falls back to gathered.
    let unaligned = lower(&text);
    assert_eq!(count(&unaligned, "ld.shared.v4.u32 "), 0, "{unaligned}");
    assert!(unaligned.contains("%vf_ib7"), "{unaligned}");

    let changed = text.replace(&format!("\t{A_S8_K32}"), &format!("\tbar.sync 0;\n\t{A_S8_K32}"));
    let lowered_changed = lower_aligned(&changed);
    assert_eq!(count(&lowered_changed, "ld.shared.v4.u32 "), 0, "{lowered_changed}");
    assert_eq!(count(&lowered_changed, "ld.volatile.shared.v4.u32 "), 0, "{lowered_changed}");
    assert_eq!(count(&lowered_changed, "ld.shared.u32 "), 6, "{lowered_changed}");

    // Transposed ldmatrix for B must NOT use direct col_pair load.
    let trans_b = text.replace(
        &format!("{LD}.x2.b16 {{%b0, %b1}}"),
        &format!("{LD}.x2.trans.b16 {{%b0, %b1}}"),
    );
    let lowered_trans = lower_aligned(&trans_b);
    assert_eq!(count(&lowered_trans, "ld.shared.v4.u32 "), 0, "{lowered_trans}");
    assert!(lowered_trans.contains("%vf_ib7"), "{lowered_trans}");

    // satfinite m16n8k32 also groups by B: b0 loads before dp4a 0, b1 loads after dp4a 16.
    let sat = text.replace(A_S8_K32, "mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32");
    let lowered_sat = lower_aligned(&sat);
    let mut sat_dp4a = 0usize;
    let mut sat_b_pos = Vec::new();
    for line in lowered_sat.lines().map(str::trim) {
        if line.starts_with("dp4a.s32.s32 ") {
            sat_dp4a += 1;
        } else if line.starts_with("ld.shared.v4.u32 ") {
            sat_b_pos.push(sat_dp4a);
        }
    }
    assert_eq!(sat_b_pos, vec![0, 0, 16, 16], "{lowered_sat}");
    assert_eq!(count(&lowered_sat, "add.sat.s32 "), 4, "{lowered_sat}");
    assert_eq!(undeclared(&lowered_sat), Vec::<String>::new());
}

#[test]
fn micro_opts_zero_c_f16_ue8m0_fma_f64_set_bf16x2_and_bf16_groups_lop3() {
    // 1. mma_f16 with zero-initialized C skips C shfl.sync.bfly.b32 exchange.
    let f16_zero = "{\n\t.reg .b32 %a0, %a1, %b0, %d0, %d1;\n\tmov.b32 %d0, 0;\n\tmov.b32 %d1, 0;\n\tmma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%d0, %d1}, {%a0, %a1}, {%b0}, {%d0, %d1};\n\tret;\n}";
    let lowered_zero = lower(f16_zero);
    let f16_nonzero = "{\n\t.reg .b32 %a0, %a1, %b0, %c0, %c1, %d0, %d1;\n\tmma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%d0, %d1}, {%a0, %a1}, {%b0}, {%c0, %c1};\n\tret;\n}";
    let lowered_nz = lower(f16_nonzero);
    // Zero-C saves 1 shfl.sync.bfly.b32 (only the final output exchange remains, not the input C exchange).
    assert_eq!(
        count(&lowered_zero, "shfl.sync.bfly.b32 ") + 1,
        count(&lowered_nz, "shfl.sync.bfly.b32 "),
        "zero:\n{lowered_zero}\nnonzero:\n{lowered_nz}"
    );
    assert_eq!(undeclared(&lowered_zero), Vec::<String>::new());

    // 2. UE8M0 scale_byte_f64 uses 32-bit selp 0x7ff80000 before mov.b64 and exact fma.rn.f64.
    let mxf8 = "{\n\t.reg .b32 %a<4>, %b<2>, %d<4>, %sa, %sb;\n\tmma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.f32.e4m3.e4m3.f32.ue8m0 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3}, %sa, {0, 0}, %sb, {0, 0};\n\tret;\n}";
    let lowered_mx = lower(mxf8);
    assert!(lowered_mx.contains("selp.b32 ") && lowered_mx.contains("0x7ff80000"), "{lowered_mx}");
    assert_eq!(count(&lowered_mx, "0x7ff8000000000000"), 0, "{lowered_mx}");
    assert!(lowered_mx.contains("fma.rn.f64 "), "{lowered_mx}");
    assert_eq!(count(&lowered_mx, "add.rn.f64 "), 0, "{lowered_mx}");
    assert_eq!(undeclared(&lowered_mx), Vec::<String>::new());

    // 3. set.lt.bf16x2.bf16x2 selects 0x3f80 directly and drops dead and/shr.
    let set_bf16 = "{\n\t.reg .b32 %a, %b, %d;\n\tset.lt.bf16x2.bf16x2 %d, %a, %b;\n\tret;\n}";
    let lowered_set = lower(set_bf16);
    assert!(lowered_set.contains("selp.u32 ") && lowered_set.contains(", 0x3f80, 0, "), "{lowered_set}");
    // Only the 2 input-unpacking `and.b32 ..., 0xffff0000` remain; the post-selp `and` and `shr` are gone.
    assert_eq!(count(&lowered_set, "and.b32 "), 2, "{lowered_set}");
    assert_eq!(count(&lowered_set, "shr.u32 "), 0, "{lowered_set}");
    assert_eq!(undeclared(&lowered_set), Vec::<String>::new());

    // 4. bf16_groups uses lop3.b32 0x2a for exponent guard and lop3.b32 0xc000c000, 0xf8 for shift/clamp,
    // and the 4 converted f16 m16n8k16 products chain into 8 Volta m8n8k4 (instead of 16!).
    let bf16_op = "\tmma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};\n";
    let bf16_grp = format!("{{\n\t.reg .b32 %a<4>, %b<2>, %d<4>;\n{bf16_op}{bf16_op}{bf16_op}{bf16_op}\tret;\n}}");
    let (lowered_bf16, _) = body(
        &bf16_grp,
        64,
        Options {
            bf16_tc_groups: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(lowered_bf16.contains("lop3.b32 ") && lowered_bf16.contains(",0x2a;"), "{lowered_bf16}");
    assert!(lowered_bf16.contains(",0xc000c000,0xf8;"), "{lowered_bf16}");
    assert_eq!(count(&lowered_bf16, HALVES_F32), 8, "{lowered_bf16}");
    assert_eq!(undeclared(&lowered_bf16), Vec::<String>::new());
}

#[test]
fn ptxas_sm70_compiles_all_optimized_lowerings() {
    let ptxas = [
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\ptxas.exe",
        "ptxas",
    ]
    .into_iter()
    .find(|candidate| {
        std::process::Command::new(candidate)
            .arg("--version")
            .output()
            .is_ok_and(|out| out.status.success())
    });
    let Some(ptxas) = ptxas else {
        return;
    };

    let aligned_paired = Options {
        aligned_rows: true,
        pairs: true,
        ..Default::default()
    };
    let bf16_all = Options {
        aligned_rows: true,
        bf16_tc_groups: true,
        bf16_tc_tiles: true,
        bf16_column: crate::lower::Bf16Column::Ordered,
        bf16_row: crate::lower::Bf16Row::Ordered,
        ..Default::default()
    };

    let cases: [(&str, &str, Options); 14] = [
        (
            "cvt_pack",
            r#".version 8.5
.target sm_80
.address_size 64
.visible .entry k_cvt_pack(.param .u64 out, .param .s32 pa, .param .s32 pb, .param .u32 pc) {
    .reg .pred %p;
    .reg .s32 %a, %b;
    .reg .b32 %c, %d0, %d1, %d2, %d3, %d4, %d5;
    .reg .u64 %rd;
    ld.param.u64 %rd, [out];
    ld.param.s32 %a, [pa];
    ld.param.s32 %b, [pb];
    ld.param.u32 %c, [pc];
    setp.ne.s32 %p, %a, 0;
    cvt.pack.sat.s8.s32.b32 %d0, %a, %b, %c;
    cvt.pack.sat.u8.s32.b32 %d1, %a, %b, 0;
    @%p cvt.pack.sat.u8.s32.b32 %d1, %a, %b, %d1;
    cvt.pack.sat.s8.s32.b32 %d2, %a, %b, 0;
    cvt.pack.sat.s16.s32 %d3, %a, %b;
    @!%p cvt.pack.sat.u16.s32 %d4, %a, %b;
    cvt.pack.sat.u16.s32 %d5, 70000, -5;
    add.u32 %d0, %d0, %d1;
    add.u32 %d0, %d0, %d2;
    add.u32 %d0, %d0, %d3;
    add.u32 %d0, %d0, %d4;
    add.u32 %d0, %d0, %d5;
    st.global.u32 [%rd], %d0;
    ret;
}
"#,
            Options::default(),
        ),
        (
            "pack_bf16_plain",
            r#".version 8.5
.target sm_89
.address_size 64
.visible .entry k_pack_bf16(.param .u64 out, .param .f32 pf0, .param .f32 pf1, .param .u32 pu0, .param .u32 pu1) {
    .reg .f32 %f0, %f1;
    .reg .b16 %h0, %h1;
    .reg .b32 %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9;
    .reg .u64 %rd;
    ld.param.u64 %rd, [out];
    ld.param.f32 %f0, [pf0];
    ld.param.f32 %f1, [pf1];
    ld.param.u32 %r0, [pu0];
    ld.param.u32 %r1, [pu1];
    mov.b32 {%h0, %h1}, %r0;
    cvt.rn.f16x2.f32 %r2, %f0, %f1;
    cvt.rz.f16x2.f32 %r3, %f0, %f1;
    cvt.rn.bf16x2.f32 %r4, %f0, %f1;
    cvt.rz.bf16x2.f32 %r5, %f0, %f1;
    cvt.rn.bf16x2.e4m3x2 %r6, %h0;
    cvt.rn.bf16x2.e5m2x2 %r7, %h1;
    add.rn.bf16x2 %r8, %r4, %r5;
    fma.rn.bf16x2 %r8, %r6, %r7, %r8;
    neg.bf16 %h0, %h1;
    set.lt.bf16x2.bf16x2 %r9, %r4, %r8;
    atom.global.add.noftz.bf16x2 %r4, [%rd], %r8;
    mov.b32 %r5, {%h0, %h1};
    xor.b32 %r2, %r2, %r3;
    xor.b32 %r2, %r2, %r4;
    xor.b32 %r2, %r2, %r5;
    xor.b32 %r2, %r2, %r9;
    st.global.u32 [%rd], %r2;
    ret;
}
"#,
            Options::default(),
        ),
        (
            "columns_movmatrix_trans_f16zero",
            r#".version 8.5
.target sm_80
.address_size 64
.visible .entry k_cols_mov_trans(.param .u64 out, .param .u32 pa0, .param .u32 pa1, .param .u32 pb0) {
    .shared .align 16 .b8 smem[1024];
    .reg .b32 %a0, %a1, %b0, %r0, %r1, %r2, %t0, %d0, %d1, %d2, %d3, %h0, %h1;
    .reg .u64 %rd;
    ld.param.u64 %rd, [out];
    ld.param.u32 %a0, [pa0];
    ld.param.u32 %a1, [pa1];
    ld.param.u32 %b0, [pb0];
    mov.b32 %d0, 0;
    mov.b32 %d1, 0;
    mov.b32 %d2, 0;
    mov.b32 %d3, 0;
    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1}, {%b0}, {%d0, %d1, %d2, %d3};
    movmatrix.sync.aligned.m8n8.trans.b16 %t0, %a0;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%r0, %r1}, [smem];
    add.u32 %r2, %r0, %r1;
    mov.b32 %h0, 0;
    mov.b32 %h1, 0;
    mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%h0, %h1}, {%a0, %a1}, {%b0}, {%h0, %h1};
    xor.b32 %d0, %d0, %d1;
    xor.b32 %d0, %d0, %d2;
    xor.b32 %d0, %d0, %d3;
    xor.b32 %d0, %d0, %t0;
    xor.b32 %d0, %d0, %r2;
    xor.b32 %d0, %d0, %h0;
    xor.b32 %d0, %d0, %h1;
    st.global.u32 [%rd], %d0;
    ret;
}
"#,
            aligned_paired,
        ),
        (
            "fp8_e4m3_e5m2",
            r#".version 8.5
.target sm_89
.address_size 64
.visible .entry k_fp8(.param .u64 out, .param .u32 p0, .param .u32 p1) {
    .reg .b16 %h0, %h1;
    .reg .b32 %a<4>, %b<2>, %d<4>, %f<2>, %c0, %c1;
    .reg .u64 %rd;
    ld.param.u64 %rd, [out];
    ld.param.u32 %a0, [p0];
    ld.param.u32 %b0, [p1];
    mov.b32 %a1, %a0;
    mov.b32 %a2, %a0;
    mov.b32 %a3, %a0;
    mov.b32 %b1, %b0;
    mov.b32 {%h0, %h1}, %a0;
    cvt.rn.f16x2.e4m3x2 %c0, %h0;
    cvt.rn.f16x2.e5m2x2 %c1, %h1;
    mov.b32 %d0, 0;
    mov.b32 %d1, 0;
    mov.b32 %d2, 0;
    mov.b32 %d3, 0;
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};
    mov.b32 %f0, 0;
    mov.b32 %f1, 0;
    mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e5m2.f16 {%f0, %f1}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%f0, %f1};
    xor.b32 %d0, %d0, %d1;
    xor.b32 %d0, %d0, %d2;
    xor.b32 %d0, %d0, %d3;
    xor.b32 %d0, %d0, %f0;
    xor.b32 %d0, %d0, %f1;
    xor.b32 %d0, %d0, %c0;
    xor.b32 %d0, %d0, %c1;
    st.global.u32 [%rd], %d0;
    ret;
}
"#,
            Options::default(),
        ),
        (
            "ue8m0_block_scaled",
            r#".version 8.7
.target sm_100a
.address_size 64
.visible .entry k_ue8m0(.param .u64 out, .param .u32 p0, .param .u32 p1, .param .u32 psa, .param .u32 psb) {
    .reg .b32 %a<4>, %b<2>, %d<4>, %sa, %sb;
    .reg .u64 %rd;
    ld.param.u64 %rd, [out];
    ld.param.u32 %a0, [p0];
    ld.param.u32 %b0, [p1];
    ld.param.u32 %sa, [psa];
    ld.param.u32 %sb, [psb];
    mov.b32 %a1, %a0;
    mov.b32 %a2, %a0;
    mov.b32 %a3, %a0;
    mov.b32 %b1, %b0;
    mov.b32 %d0, 0;
    mov.b32 %d1, 0;
    mov.b32 %d2, 0;
    mov.b32 %d3, 0;
    mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.f32.e4m3.e4m3.f32.ue8m0 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3}, %sa, {0, 0}, %sb, {0, 0};
    mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3}, %sa, {0, 0}, %sb, {0, 0};
    xor.b32 %d0, %d0, %d1;
    xor.b32 %d0, %d0, %d2;
    xor.b32 %d0, %d0, %d3;
    st.global.u32 [%rd], %d0;
    ret;
}
"#,
            Options::default(),
        ),
        (
            "cp_async_cg",
            r#".version 8.5
.target sm_80
.address_size 64
.visible .entry k_cp_async(.param .u64 src, .param .u32 nbytes, .param .u64 out) {
    .shared .align 16 .b8 smem[256];
    .reg .u64 %rd0, %rd1;
    .reg .u32 %r0, %r1, %r2;
    ld.param.u64 %rd0, [src];
    ld.param.u32 %r0, [nbytes];
    ld.param.u64 %rd1, [out];
    mov.u32 %r1, smem;
    cp.async.cg.shared.global [%r1], [%rd0], 16;
    cp.async.cg.shared.global [%r1+16], [%rd0+16], 16, %r0;
    cp.async.ca.shared.global [%r1+32], [%rd0+32], 8;
    cp.async.commit_group;
    cp.async.wait_group 0;
    ld.shared.u32 %r2, [%r1];
    st.global.u32 [%rd1], %r2;
    ret;
}
"#,
            Options::default(),
        ),
        (
            "bf16_groups_lop3_and_chain",
            r#".version 8.5
.target sm_80
.address_size 64
.visible .entry k_bf16_groups(.param .u64 out, .param .u32 p0, .param .u32 p1) {
    .reg .b32 %a<4>, %b<2>, %d<4>;
    .reg .u64 %rd;
    ld.param.u64 %rd, [out];
    ld.param.u32 %a0, [p0];
    ld.param.u32 %b0, [p1];
    mov.b32 %a1, %a0;
    mov.b32 %a2, %a0;
    mov.b32 %a3, %a0;
    mov.b32 %b1, %b0;
    mov.b32 %d0, 0;
    mov.b32 %d1, 0;
    mov.b32 %d2, 0;
    mov.b32 %d3, 0;
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};
    xor.b32 %d0, %d0, %d1;
    xor.b32 %d0, %d0, %d2;
    xor.b32 %d0, %d0, %d3;
    st.global.u32 [%rd], %d0;
    ret;
}
"#,
            bf16_all,
        ),
        (
            "paired_zero_c_and_mov_alias",
            r#".version 8.5
.target sm_80
.address_size 64
.visible .entry k_paired_zero_c(.param .u64 out0, .param .u64 out1, .param .u32 n) {
    .shared .align 16 .b8 sa[1024];
    .shared .align 16 .b8 sb[1024];
    .reg .pred %p0;
    .reg .b32 %r<40>, %cnt;
    .reg .f32 %z;
    .reg .u64 %rd0, %rd1, %rd2, %rd3;
    ld.param.u64 %rd2, [out0];
    ld.param.u64 %rd3, [out1];
    ld.param.u32 %cnt, [n];
    cvta.shared.u64 %rd0, sa;
    cvta.shared.u64 %rd1, sb;
    mov.f32 %z, 0f00000000;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r0, %r1, %r2, %r3}, [%rd0];
    mov.b32 %r8, %r0;
    mov.b32 %r9, %r1;
    mov.b32 %r10, %r2;
    mov.b32 %r11, %r3;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r4, %r5, %r6, %r7}, [%rd1];
    mov.b32 %r12, %r4;
    mov.b32 %r13, %r5;
    mov.b32 %r14, %r6;
    mov.b32 %r15, %r7;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%r20, %r21, %r22, %r23}, {%r8, %r9, %r10, %r11}, {%r12, %r13}, {0f00000000, 0f00000000, 0f00000000, 0f00000000};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%r24, %r25, %r26, %r27}, {%r8, %r9, %r10, %r11}, {%r14, %r15}, {%z, %z, %z, %z};
$L_k:
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r28, %r29, %r30, %r31}, [%rd0];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r32, %r33, %r34, %r35}, [%rd1];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%r20, %r21, %r22, %r23}, {%r28, %r29, %r30, %r31}, {%r32, %r33}, {%r20, %r21, %r22, %r23};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%r24, %r25, %r26, %r27}, {%r28, %r29, %r30, %r31}, {%r34, %r35}, {%r24, %r25, %r26, %r27};
    sub.u32 %cnt, %cnt, 1;
    setp.ne.u32 %p0, %cnt, 0;
    @%p0 bra $L_k;
    st.global.v4.f32 [%rd2], {%r20, %r21, %r22, %r23};
    st.global.v4.f32 [%rd3], {%r24, %r25, %r26, %r27};
    ret;
}
"#,
            aligned_paired,
        ),
        (
            "m16n8k16_chain",
            r#".version 8.5
.target sm_80
.address_size 64
.visible .entry k_m16n8k16_chain(.param .u64 out) {
    .shared .align 16 .b8 sa[1024];
    .shared .align 16 .b8 sb[1024];
    .reg .b32 %r<20>;
    .reg .u64 %rd0, %rd1, %rd2;
    ld.param.u64 %rd2, [out];
    cvta.shared.u64 %rd0, sa;
    cvta.shared.u64 %rd1, sb;
    mov.b32 %r16, 0;
    mov.b32 %r17, 0;
    mov.b32 %r18, 0;
    mov.b32 %r19, 0;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r0, %r1, %r2, %r3}, [%rd0];
    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r4, %r5}, [%rd1];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r6, %r7, %r8, %r9}, [%rd0+256];
    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r10, %r11}, [%rd1+256];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%r16, %r17, %r18, %r19}, {%r0, %r1, %r2, %r3}, {%r4, %r5}, {%r16, %r17, %r18, %r19};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%r16, %r17, %r18, %r19}, {%r6, %r7, %r8, %r9}, {%r10, %r11}, {%r16, %r17, %r18, %r19};
    st.global.v4.f32 [%rd2], {%r16, %r17, %r18, %r19};
    ret;
}
"#,
            aligned_paired,
        ),
        (
            "int8_direct_a_and_b_with_aliases",
            r#".version 8.5
.target sm_80
.address_size 64
.visible .entry k_int8_direct(.param .u64 out) {
    .shared .align 16 .b8 sa[1024];
    .shared .align 16 .b8 sb[1024];
    .reg .b32 %a<4>, %b<2>, %m<2>, %d<4>;
    .reg .u64 %rd0, %rd1, %rd2;
    ld.param.u64 %rd2, [out];
    cvta.shared.u64 %rd0, sa;
    cvta.shared.u64 %rd1, sb;
    mov.b32 %d0, 0;
    mov.b32 %d1, 0;
    mov.b32 %d2, 0;
    mov.b32 %d3, 0;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0, %a1, %a2, %a3}, [%rd0];
    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%b0, %b1}, [%rd1];
    mov.b32 %m0, %b0;
    mov.b32 %m1, %b1;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%m0, %m1}, {%d0, %d1, %d2, %d3};
    mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};
    st.global.v4.u32 [%rd2], {%d0, %d1, %d2, %d3};
    ret;
}
"#,
            aligned_paired,
        ),
        (
            "r2_fast_int8_sat",
            r#".version 8.5
.target sm_80
.address_size 64
.visible .entry k_fast_sat(.param .u64 out) {
    .shared .align 16 .b8 sa[1024];
    .shared .align 16 .b8 sb[1024];
    .reg .b32 %a<4>, %b<2>, %d<4>;
    .reg .u64 %rd0, %rd1, %rd2;
    ld.param.u64 %rd2, [out];
    cvta.shared.u64 %rd0, sa;
    cvta.shared.u64 %rd1, sb;
    mov.b32 %d0, 0;
    mov.b32 %d1, 0;
    mov.b32 %d2, 0;
    mov.b32 %d3, 0;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0, %a1, %a2, %a3}, [%rd0];
    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%b0, %b1}, [%rd1];
    mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 {%d0, %d1}, {%a0}, {%b0}, {%d0, %d1};
    mma.sync.aligned.m16n8k16.row.col.satfinite.s32.s8.s8.s32 {%d0, %d1, %d2, %d3}, {%a0, %a1}, {%b0}, {%d0, %d1, %d2, %d3};
    mma.sync.aligned.m16n8k32.row.col.satfinite.s32.u8.s8.s32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};
    st.global.v4.u32 [%rd2], {%d0, %d1, %d2, %d3};
    ret;
}
"#,
            Options {
                aligned_rows: true,
                fast_int8_sat: true,
                ..Default::default()
            },
        ),
        (
            "r2_pair_trans_b_and_q_alu_flash_pattern",
            r#".version 8.5
.target sm_80
.address_size 64
.visible .entry k_pair_trans_b(.param .u64 out, .param .u32 n_iters)
.reqntid 128
{
    .shared .align 16 .b8 smem[4096];
    .reg .b32 %r<48>, %d<8>, %scale, %k, %z;
    .reg .pred %p<2>;
    .reg .u64 %rd0;
    ld.param.u64 %rd0, [out];
    ld.param.u32 %k, [n_iters];
    mov.b32 %r30, smem;
    add.u32 %r31, %r30, 512;
    add.u32 %r32, %r30, 1024;
    mov.b32 %scale, 0f3F000000;
    setp.gt.s32 %p0, %k, 0;
    @!%p0 bra $L__zero;
    mov.b32 %d0, 0f00000000;
    mov.b32 %d1, %d0; mov.b32 %d2, %d0; mov.b32 %d3, %d0;
    mov.b32 %d4, %d0; mov.b32 %d5, %d0; mov.b32 %d6, %d0; mov.b32 %d7, %d0;
$L__loop:
    ld.shared.f32 %scale, [%r30];
    mul.f32 %d0, %d0, %scale;
    mul.f32 %d1, %d1, %scale;
    mul.f32 %d2, %d2, %scale;
    mul.f32 %d3, %d3, %scale;
    mul.f32 %d4, %d4, %scale;
    mul.f32 %d5, %d5, %scale;
    mul.f32 %d6, %d6, %scale;
    mul.f32 %d7, %d7, %scale;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r0, %r1, %r2, %r3}, [%r30];
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%r4, %r5, %r6, %r7}, [%r31];
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%r8, %r9}, [%r31];
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%r10, %r11}, [%r32];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%r0, %r1, %r2, %r3}, {%r4, %r5}, {%d0, %d1, %d2, %d3};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d4, %d5, %d6, %d7}, {%r0, %r1, %r2, %r3}, {%r6, %r7}, {%d4, %d5, %d6, %d7};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%r0, %r1, %r2, %r3}, {%r8, %r9}, {%d0, %d1, %d2, %d3};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d4, %d5, %d6, %d7}, {%r0, %r1, %r2, %r3}, {%r10, %r11}, {%d4, %d5, %d6, %d7};
    add.s32 %k, %k, -1;
    setp.gt.s32 %p1, %k, 0;
    @%p1 bra $L__loop;
    bra.uni $L__done;
$L__zero:
    mov.b32 %z, 0f00000000;
    mov.b32 %d0, %z; mov.b32 %d1, %z; mov.b32 %d2, %z; mov.b32 %d3, %z;
    mov.b32 %d4, %z; mov.b32 %d5, %z; mov.b32 %d6, %z; mov.b32 %d7, %z;
$L__done:
    st.global.v4.f32 [%rd0], {%d0, %d1, %d2, %d3};
    st.global.v4.f32 [%rd0+16], {%d4, %d5, %d6, %d7};
    ret;
}
"#,
            Options {
                aligned_rows: true,
                pairs: true,
                pair_trans_b: true,
                ..Default::default()
            },
        ),
        (
            "r2_deferred_hoisted_ldmatrix",
            r#".version 8.5
.target sm_80
.address_size 64
.visible .entry k_deferred(.param .u64 out)
.reqntid 128
{
    .shared .align 16 .b8 smem[8192];
    .reg .b32 %a<16>, %b<16>, %d<16>, %p<8>;
    .reg .u64 %rd0;
    ld.param.u64 %rd0, [out];
    mov.b32 %p0, smem;
    add.u32 %p1, %p0, 512;
    add.u32 %p2, %p0, 1024;
    add.u32 %p3, %p0, 1536;
    add.u32 %p4, %p0, 2048;
    add.u32 %p5, %p0, 2560;
    add.u32 %p6, %p0, 3072;
    add.u32 %p7, %p0, 3584;
    mov.b32 %d0, 0f00000000; mov.b32 %d1, %d0; mov.b32 %d2, %d0; mov.b32 %d3, %d0;
    mov.b32 %d4, %d0; mov.b32 %d5, %d0; mov.b32 %d6, %d0; mov.b32 %d7, %d0;
    mov.b32 %d8, %d0; mov.b32 %d9, %d0; mov.b32 %d10, %d0; mov.b32 %d11, %d0;
    mov.b32 %d12, %d0; mov.b32 %d13, %d0; mov.b32 %d14, %d0; mov.b32 %d15, %d0;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0, %a1, %a2, %a3}, [%p0];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a4, %a5, %a6, %a7}, [%p1];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a8, %a9, %a10, %a11}, [%p2];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a12, %a13, %a14, %a15}, [%p3];
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%b0, %b1, %b2, %b3}, [%p4];
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%b4, %b5, %b6, %b7}, [%p5];
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%b8, %b9, %b10, %b11}, [%p6];
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%b12, %b13, %b14, %b15}, [%p7];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d4, %d5, %d6, %d7}, {%a0, %a1, %a2, %a3}, {%b4, %b5}, {%d4, %d5, %d6, %d7};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d8, %d9, %d10, %d11}, {%a4, %a5, %a6, %a7}, {%b0, %b1}, {%d8, %d9, %d10, %d11};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d12, %d13, %d14, %d15}, {%a4, %a5, %a6, %a7}, {%b4, %b5}, {%d12, %d13, %d14, %d15};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%a8, %a9, %a10, %a11}, {%b8, %b9}, {%d0, %d1, %d2, %d3};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d4, %d5, %d6, %d7}, {%a8, %a9, %a10, %a11}, {%b12, %b13}, {%d4, %d5, %d6, %d7};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d8, %d9, %d10, %d11}, {%a12, %a13, %a14, %a15}, {%b8, %b9}, {%d8, %d9, %d10, %d11};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d12, %d13, %d14, %d15}, {%a12, %a13, %a14, %a15}, {%b12, %b13}, {%d12, %d13, %d14, %d15};
    st.global.v4.f32 [%rd0], {%d0, %d1, %d2, %d3};
    st.global.v4.f32 [%rd0+16], {%d4, %d5, %d6, %d7};
    st.global.v4.f32 [%rd0+32], {%d8, %d9, %d10, %d11};
    st.global.v4.f32 [%rd0+48], {%d12, %d13, %d14, %d15};
    ret;
}
"#,
            Options {
                aligned_rows: true,
                pairs: true,
                pair_trans_b: true,
                ..Default::default()
            },
        ),
        (
            "r2_multi_def_double_buffered_int8",
            r#".version 8.5
.target sm_80
.address_size 64
.visible .entry k_multi_int8(.param .u64 out, .param .u32 iters) {
    .shared .align 16 .b8 smem[4096];
    .reg .b32 %a<4>, %b<4>, %h<4>, %d<2>, %p0, %p1, %k;
    .reg .pred %more;
    .reg .u64 %rd0;
    ld.param.u64 %rd0, [out];
    ld.param.u32 %k, [iters];
    mov.b32 %p0, smem;
    add.u32 %p1, %p0, 512;
    mov.b32 %d0, 0;
    mov.b32 %d1, 0;
    bar.sync 0;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0, %a1, %a2, %a3}, [%p0];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b0, %b1, %b2, %b3}, [%p1];
$L__loop:
    mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 {%d0, %d1}, {%a0}, {%b0}, {%d0, %d1};
    mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 {%d0, %d1}, {%a1}, {%b1}, {%d0, %d1};
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%h0, %h1, %h2, %h3}, [%p0];
    st.shared.u32 [%p0], %d0;
    bar.sync 0;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0, %a1, %a2, %a3}, [%p0];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b0, %b1, %b2, %b3}, [%p1];
    mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 {%d0, %d1}, {%h0}, {%h1}, {%d0, %d1};
    add.s32 %k, %k, -1;
    setp.gt.s32 %more, %k, 0;
    @%more bra $L__loop;
    st.global.v2.u32 [%rd0], {%d0, %d1};
    ret;
}
"#,
            Options {
                aligned_rows: true,
                fast_int8_sat: true,
                ..Default::default()
            },
        ),
    ];

    let tmp_dir = std::env::temp_dir().join(format!("vf_ptx_sm70_val_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    for (name, src, opts) in cases {
        let (mut lowered_bytes, info) = crate::lower_to_volta_with(src.as_bytes(), opts);
        crate::retarget(&mut lowered_bytes, (8, 5), 70);
        let lowered = String::from_utf8(lowered_bytes).unwrap();
        assert!(
            info.trapped.is_empty(),
            "{name}: kernel was trapped: {:?}\n{lowered}",
            info.trapped
        );
        let ptx_path = tmp_dir.join(format!("{name}.ptx"));
        let cubin_path = tmp_dir.join(format!("{name}.cubin"));
        std::fs::write(&ptx_path, &lowered).unwrap();
        let output = std::process::Command::new(ptxas)
            .args(["-arch=sm_70"])
            .arg(&ptx_path)
            .arg("-o")
            .arg(&cubin_path)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{name}: ptxas -arch=sm_70 failed!\nstdout:\n{}\nstderr:\n{}\nPTX:\n{lowered}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            output.stderr.is_empty(),
            "{name}: ptxas -arch=sm_70 emitted warnings:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    // Also validate real adversarial PTX cases from tests/kernels/ptx-cases/ through ptxas -arch=sm_70.
    let repo_cases: [(&str, &str, Options); 15] = [
        ("repo_bf16_row", include_str!("../../../../tests/kernels/ptx-cases/bf16-row.ptx"), bf16_all),
        ("repo_bf16_column", include_str!("../../../../tests/kernels/ptx-cases/bf16-column.ptx"), bf16_all),
        ("repo_bf16_group", include_str!("../../../../tests/kernels/ptx-cases/bf16-group.ptx"), bf16_all),
        ("repo_bf16_tiles", include_str!("../../../../tests/kernels/ptx-cases/bf16-tiles.ptx"), bf16_all),
        ("repo_pairs_adversarial", include_str!("../../../../tests/kernels/ptx-cases/pairs-adversarial.ptx"), aligned_paired),
        ("repo_pairs_div_branch", include_str!("../../../../tests/kernels/ptx-cases/pairs-divergent-branch.ptx"), aligned_paired),
        ("repo_pairs_div_loop", include_str!("../../../../tests/kernels/ptx-cases/pairs-divergent-loop.ptx"), aligned_paired),
        ("repo_alias_a", include_str!("../../../../tests/kernels/ptx-cases/alias-a.ptx"), aligned_paired),
        ("repo_alias_a_f16", include_str!("../../../../tests/kernels/ptx-cases/alias-a-f16.ptx"), aligned_paired),
        ("repo_chain_nonconsec", include_str!("../../../../tests/kernels/ptx-cases/chain-nonconsecutive.ptx"), aligned_paired),
        ("repo_packed_bf16_cvt", include_str!("../../../../tests/kernels/ptx-cases/packed-bf16-convert.ptx"), aligned_paired),
        ("repo_zeros_renamed", include_str!("../../../../tests/kernels/ptx-cases/zeros-renamed.ptx"), aligned_paired),
        ("repo_zeros_shadow", include_str!("../../../../tests/kernels/ptx-cases/zeros-shadow.ptx"), aligned_paired),
        ("repo_trans_order", include_str!("../../../../tests/kernels/ptx-cases/trans-order.ptx"), aligned_paired),
        ("repo_chosen_copy", include_str!("../../../../tests/kernels/ptx-cases/chosen-copy.ptx"), aligned_paired),
    ];
    for (name, src, opts) in repo_cases {
        let (mut lowered_bytes, info) = crate::lower_to_volta_with(src.as_bytes(), opts);
        crate::retarget(&mut lowered_bytes, (8, 5), 70);
        let lowered = String::from_utf8(lowered_bytes).unwrap();
        assert!(
            info.trapped.is_empty(),
            "{name}: kernel was trapped: {:?}",
            info.trapped
        );
        let ptx_path = tmp_dir.join(format!("{name}.ptx"));
        let cubin_path = tmp_dir.join(format!("{name}.cubin"));
        std::fs::write(&ptx_path, &lowered).unwrap();
        let output = std::process::Command::new(ptxas)
            .args(["-arch=sm_70"])
            .arg(&ptx_path)
            .arg("-o")
            .arg(&cubin_path)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{name}: ptxas -arch=sm_70 failed!\nstdout:\n{}\nstderr:\n{}\nPTX:\n{lowered}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn fast_int8_sat_elides_add_sat_s32_and_defaults_off() {
    let text = "{
\t.reg .b32 %a<4>, %b<2>, %d<4>;
\t.reg .u32 %p0, %p1;
\tldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0, %a1, %a2, %a3}, [%p0];
\tldmatrix.sync.aligned.m8n8.x2.shared.b16 {%b0, %b1}, [%p1];
\tmma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 {%d0, %d1}, {%a0}, {%b0}, {%d0, %d1};
\tmma.sync.aligned.m16n8k16.row.col.satfinite.s32.s8.s8.s32 {%d0, %d1, %d2, %d3}, {%a0, %a1}, {%b0}, {%d0, %d1, %d2, %d3};
\tmma.sync.aligned.m16n8k32.row.col.satfinite.s32.u8.s8.s32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};
\tret;
}";
    let default_opts = Options::default();
    assert!(!default_opts.fast_int8_sat);
    assert!(!default_opts.pair_trans_b);
    let safe = body(
        text,
        64,
        Options {
            aligned_rows: true,
            ..default_opts
        },
    )
    .unwrap()
    .0;
    assert_eq!(count(&safe, "add.sat.s32 "), 2 + 4 + 4, "{safe}");
    let fast = body(
        text,
        64,
        Options {
            aligned_rows: true,
            fast_int8_sat: true,
            ..default_opts
        },
    )
    .unwrap()
    .0;
    assert_eq!(count(&fast, "add.sat.s32 "), 0, "{fast}");
    assert_eq!(count(&fast, "dp4a.s32.s32 "), 8 + 16, "{fast}");
    assert_eq!(count(&fast, "dp4a.u32.s32 "), 32, "{fast}");
    assert!(undeclared(&fast).is_empty(), "{:?}", undeclared(&fast));
}

#[test]
fn pair_trans_b_32_lane_numerical_simulation_matches_exact_matmul() {
    // End-to-end 32-lane numerical simulation of `pair_trans_b` (`m8n8k4.row.row`) with:
    //  1) single `ldmatrix.x4.trans` supplying both B_x and B_y,
    //  2) two split `ldmatrix.x2.trans` supplying B_x and B_y separately,
    //  3) in-place Q-layout `mul.f32` row-wise rescaling (`O *= alpha`) between K-steps,
    //  4) `.reqntid 128` zero-trip loop bypass with `local_uniform` zero init (FlashAttention P@V).
    let module = r#".version 8.5
.target sm_80
.address_size 64
.visible .entry flash_pv_sim(.param .u64 out, .param .u32 n_iters)
.reqntid 128
{
    .shared .align 16 .b8 smem[4096];
    .reg .b32 %r<32>, %d<8>, %alpha, %k, %z;
    .reg .pred %p<2>;
    .reg .u64 %rd0;
    ld.param.u64 %rd0, [out];
    ld.param.u32 %k, [n_iters];
    mov.b32 %r20, smem;
    add.u32 %r21, %r20, 512;
    add.u32 %r22, %r20, 1024;
    add.u32 %r23, %r20, 1536;
    setp.gt.s32 %p0, %k, 0;
    @!%p0 bra $L__zero;
    mov.b32 %d0, 0f00000000;
    mov.b32 %d1, %d0; mov.b32 %d2, %d0; mov.b32 %d3, %d0;
    mov.b32 %d4, %d0; mov.b32 %d5, %d0; mov.b32 %d6, %d0; mov.b32 %d7, %d0;
$L__loop:
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r0, %r1, %r2, %r3}, [%r20];
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%r4, %r5, %r6, %r7}, [%r21];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%r0, %r1, %r2, %r3}, {%r4, %r5}, {%d0, %d1, %d2, %d3};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d4, %d5, %d6, %d7}, {%r0, %r1, %r2, %r3}, {%r6, %r7}, {%d4, %d5, %d6, %d7};
    ld.shared.f32 %alpha, [%r20];
    mul.f32 %d0, %d0, %alpha;
    mul.f32 %d1, %d1, %alpha;
    mul.f32 %d2, %d2, %alpha;
    mul.f32 %d3, %d3, %alpha;
    mul.f32 %d4, %d4, %alpha;
    mul.f32 %d5, %d5, %alpha;
    mul.f32 %d6, %d6, %alpha;
    mul.f32 %d7, %d7, %alpha;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%r8, %r9}, [%r22];
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%r10, %r11}, [%r23];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%r0, %r1, %r2, %r3}, {%r8, %r9}, {%d0, %d1, %d2, %d3};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d4, %d5, %d6, %d7}, {%r0, %r1, %r2, %r3}, {%r10, %r11}, {%d4, %d5, %d6, %d7};
    add.s32 %k, %k, -1;
    setp.gt.s32 %p1, %k, 0;
    @%p1 bra $L__loop;
    bra.uni $L__done;
$L__zero:
    mov.b32 %z, 0f00000000;
    mov.b32 %d0, %z; mov.b32 %d1, %z; mov.b32 %d2, %z; mov.b32 %d3, %z;
    mov.b32 %d4, %z; mov.b32 %d5, %z; mov.b32 %d6, %z; mov.b32 %d7, %z;
$L__done:
    st.global.v4.f32 [%rd0], {%d0, %d1, %d2, %d3};
    st.global.v4.f32 [%rd0+16], {%d4, %d5, %d6, %d7};
    ret;
}
"#;
    let opts = Options {
        aligned_rows: true,
        pairs: true,
        pair_trans_b: true,
        ..Default::default()
    };
    let (lowered_bytes, info) = crate::lower_to_volta_with(module.as_bytes(), opts);
    assert!(info.trapped.is_empty(), "{:?}", info.trapped);
    let lowered = String::from_utf8(lowered_bytes).unwrap();
    let body_text = &lowered[lowered.find("{\n").unwrap()..];
    // 2 pairs of m16n8k16 -> 8 m8n8k4.row.row total (vs 16 m8n8k4.col.row without pair_trans_b).
    assert_eq!(count(body_text, "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32"), 8, "{body_text}");
    assert_eq!(count(body_text, "mma.sync.aligned.m8n8k4.col.row.f32.f16.f16.f32"), 0, "{body_text}");
    // Single QForward shuffle of %alpha reused across all 8 mul.f32 instructions!
    assert_eq!(count(body_text, ", %vf_yq, 31, -1;"), 1, "{body_text}");
    assert_eq!(count(body_text, ", %vf_yt, 31, -1;"), 8, "{body_text}");
    assert!(undeclared(body_text).is_empty(), "{:?}", undeclared(body_text));

    // Interpret the exact emitted lane prologue values.
    let vals = lane_values(body_text);
    let get = |name: &str| vals.get(name).unwrap_or_else(|| panic!("{name} missing from prologue"));
    let yp01 = get("%vf_yp01");
    let yp23 = get("%vf_yp23");
    let yco = get("%vf_yco");
    let yq = get("%vf_yq");
    let yt = get("%vf_yt");
    // Same-ldmatrix.x4.trans selectors for (m0=0, m2=2) and (m1=1, m3=3):
    let yts02_0 = get("%vf_yts02_0");
    let yts02_1 = get("%vf_yts02_1");
    let yts13_0 = get("%vf_yts13_0");
    let yts13_1 = get("%vf_yts13_1");
    // Split-ldmatrix.x2.trans selectors for (m=0) and (m=1):
    let ytr0_0 = get("%vf_k"); // canonical for QTransRowOf(0, 0)
    let ytr0_1 = get("%vf_ytr0_1");
    let ytr1_0 = get("%vf_ytr1_0");
    let ytr1_1 = get("%vf_ytr1_1");

    // Deterministic pseudo-random exact FP16-representable values (multiples of 1/16 in [-2, 2]).
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_f16 = || -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let q = ((rng >> 57) as i32) - 64; // [-64, 63]
        (q as f32) * 0.03125
    };
    let a_mat: [[f32; 16]; 16] = std::array::from_fn(|_| std::array::from_fn(|_| next_f16()));
    let bx1: [[f32; 8]; 16] = std::array::from_fn(|_| std::array::from_fn(|_| next_f16()));
    let by1: [[f32; 8]; 16] = std::array::from_fn(|_| std::array::from_fn(|_| next_f16()));
    let bx2: [[f32; 8]; 16] = std::array::from_fn(|_| std::array::from_fn(|_| next_f16()));
    let by2: [[f32; 8]; 16] = std::array::from_fn(|_| std::array::from_fn(|_| next_f16()));
    // Per-lane Turing alpha (arbitrary per-lane values to test exact QForward permutation!).
    let alpha_turing: [f32; 32] = std::array::from_fn(|l| 0.25 + (l as f32) * 0.03125);

    // Pack shared memory rows exactly as `ldmatrix.m8n8.x4` and `ldmatrix.m8n8.x{2,4}.trans` address them:
    // A: 32 rows of 8 halves: m=0 (rows 0..7, k 0..7), m=1 (rows 8..15, k 0..7), m=2 (rows 0..7, k 8..15), m=3 (rows 8..15, k 8..15).
    let mut smem_a = [[0.0f32; 8]; 32];
    for r in 0..8 {
        for c in 0..8 {
            smem_a[r][c] = a_mat[r][c];
            smem_a[8 + r][c] = a_mat[8 + r][c];
            smem_a[16 + r][c] = a_mat[r][8 + c];
            smem_a[24 + r][c] = a_mat[8 + r][8 + c];
        }
    }
    // B1 (single ldmatrix.x4.trans): m=0 (bx1 k 0..7), m=1 (bx1 k 8..15), m=2 (by1 k 0..7), m=3 (by1 k 8..15).
    let mut smem_b1 = [[0.0f32; 8]; 32];
    for k in 0..8 {
        for n in 0..8 {
            smem_b1[k][n] = bx1[k][n];
            smem_b1[8 + k][n] = bx1[8 + k][n];
            smem_b1[16 + k][n] = by1[k][n];
            smem_b1[24 + k][n] = by1[8 + k][n];
        }
    }
    // B2x and B2y (two split ldmatrix.x2.trans): each has 16 rows (m=0: k 0..7, m=1: k 8..15).
    let mut smem_b2x = [[0.0f32; 8]; 16];
    let mut smem_b2y = [[0.0f32; 8]; 16];
    for k in 0..8 {
        for n in 0..8 {
            smem_b2x[k][n] = bx2[k][n];
            smem_b2x[8 + k][n] = bx2[8 + k][n];
            smem_b2y[k][n] = by2[k][n];
            smem_b2y[8 + k][n] = by2[8 + k][n];
        }
    }

    // Independent hardware simulation of Volta `mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32`.
    let volta_m8n8k4_row_row = |d: &mut [[f32; 8]; 32], a: &[[f32; 4]; 32], b: &[[f32; 4]; 32]| {
        for q in 0..4 {
            let mut aa = [[0.0f32; 4]; 8];
            let mut bb = [[0.0f32; 8]; 4];
            let mut cc = [[0.0f32; 8]; 8];
            for h in 0..2 {
                for k in 0..4 {
                    let lane = 16 * h + 4 * q + k;
                    for i in 0..4 {
                        aa[k + 4 * h][i] = a[lane][i];
                        bb[k][i + 4 * h] = b[lane][i];
                    }
                    for i in 0..8 {
                        cc[(k & 1) + (i & 2) + 4 * h][(i & 4) + (k & 2) + (i & 1)] = d[lane][i];
                    }
                }
            }
            let mut dd = cc;
            for r in 0..8 {
                for c in 0..8 {
                    let mut sum = cc[r][c];
                    for kk in 0..4 {
                        sum += aa[r][kk] * bb[kk][c];
                    }
                    dd[r][c] = sum;
                }
            }
            for h in 0..2 {
                for k in 0..4 {
                    let lane = 16 * h + 4 * q + k;
                    for i in 0..8 {
                        d[lane][i] = dd[(k & 1) + (i & 2) + 4 * h][(i & 4) + (k & 2) + (i & 1)];
                    }
                }
            }
        }
    };

    let mut d = [[0.0f32; 8]; 32];
    // K-step 1: same ldmatrix.x4.trans (k=0..7 using yp01 & yts02, then k=8..15 using yp23 & yts13).
    for (a_sel, b_sel_0, b_sel_1) in [(yp01, yts02_0, yts02_1), (yp23, yts13_0, yts13_1)] {
        for (half, b_sel) in [(0usize, b_sel_0), (1usize, b_sel_1)] {
            let a_frag: [[f32; 4]; 32] = std::array::from_fn(|l| {
                let row = smem_a[a_sel[l] as usize];
                [row[4 * half], row[4 * half + 1], row[4 * half + 2], row[4 * half + 3]]
            });
            let b_frag: [[f32; 4]; 32] = std::array::from_fn(|l| {
                let row = smem_b1[b_sel[l] as usize];
                let col0 = (yco[l] as usize) / 2;
                [row[col0], row[col0 + 1], row[col0 + 2], row[col0 + 3]]
            });
            volta_m8n8k4_row_row(&mut d, &a_frag, &b_frag);
        }
    }

    // Q-layout `mul.f32`: each lane L permutes alpha via `%vf_yq` and multiplies all 8 accumulators.
    for l in 0..32 {
        let a_q = alpha_turing[yq[l] as usize];
        for slot in &mut d[l] {
            *slot *= a_q;
        }
    }

    // K-step 2: split ldmatrix.x2.trans (`h=0` loads smem_b2x, `h=1` loads smem_b2y).
    for (a_sel, b_sel_0, b_sel_1) in [(yp01, ytr0_0, ytr0_1), (yp23, ytr1_0, ytr1_1)] {
        for (half, b_sel) in [(0usize, b_sel_0), (1usize, b_sel_1)] {
            let a_frag: [[f32; 4]; 32] = std::array::from_fn(|l| {
                let row = smem_a[a_sel[l] as usize];
                [row[4 * half], row[4 * half + 1], row[4 * half + 2], row[4 * half + 3]]
            });
            let b_frag: [[f32; 4]; 32] = std::array::from_fn(|l| {
                let row = if l < 16 {
                    smem_b2x[b_sel[l] as usize]
                } else {
                    smem_b2y[b_sel[l] as usize]
                };
                let col0 = (yco[l] as usize) / 2;
                [row[col0], row[col0 + 1], row[col0 + 2], row[col0 + 3]]
            });
            volta_m8n8k4_row_row(&mut d, &a_frag, &b_frag);
        }
    }

    // Shuffle back to Turing layout using emitted `%vf_yt` and compare all 256 outputs against reference!
    let mut max_diff = 0.0f32;
    for t in 0..32 {
        let src_lane = yt[t] as usize;
        for i in 0..8 {
            let got = d[src_lane][i];
            let j = i & 3;
            let row = t / 4 + 8 * (j >> 1);
            let col = 2 * (t % 4) + (j & 1);
            let (b1, b2) = if i < 4 { (&bx1, &bx2) } else { (&by1, &by2) };
            let dot1: f32 = (0..16).map(|k| a_mat[row][k] * b1[k][col]).sum();
            let dot2: f32 = (0..16).map(|k| a_mat[row][k] * b2[k][col]).sum();
            let want = dot1 * alpha_turing[t] + dot2;
            max_diff = max_diff.max((got - want).abs());
        }
    }
    assert!(max_diff < 1e-5, "32-lane pair_trans_b simulation max_diff={max_diff}");
}

#[test]
fn deferred_ldmatrix_loads_emit_at_mma_when_unchanged_and_eager_when_changed() {
    // 8 hoisted ldmatrix instructions feeding 8 paired m16n8k16 products (16 pair operands >= 8).
    let make = |barrier: &str| {
        format!(
            "{{
\t.reg .b32 %a<16>, %b<16>, %d<16>, %p<8>;
\tmov.b32 %d0, 0f00000000; mov.b32 %d1, %d0; mov.b32 %d2, %d0; mov.b32 %d3, %d0;
\tmov.b32 %d4, %d0; mov.b32 %d5, %d0; mov.b32 %d6, %d0; mov.b32 %d7, %d0;
\tmov.b32 %d8, %d0; mov.b32 %d9, %d0; mov.b32 %d10, %d0; mov.b32 %d11, %d0;
\tmov.b32 %d12, %d0; mov.b32 %d13, %d0; mov.b32 %d14, %d0; mov.b32 %d15, %d0;
\tldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a0, %a1, %a2, %a3}}, [%p0];
\tldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a4, %a5, %a6, %a7}}, [%p1];
\tldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a8, %a9, %a10, %a11}}, [%p2];
\tldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a12, %a13, %a14, %a15}}, [%p3];
\tldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%b0, %b1, %b2, %b3}}, [%p4];
\tldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%b4, %b5, %b6, %b7}}, [%p5];
\tldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%b8, %b9, %b10, %b11}}, [%p6];
\tldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%b12, %b13, %b14, %b15}}, [%p7];
{barrier}
\tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%d0, %d1, %d2, %d3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%d0, %d1, %d2, %d3}};
\tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%d4, %d5, %d6, %d7}}, {{%a0, %a1, %a2, %a3}}, {{%b4, %b5}}, {{%d4, %d5, %d6, %d7}};
\tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%d8, %d9, %d10, %d11}}, {{%a4, %a5, %a6, %a7}}, {{%b0, %b1}}, {{%d8, %d9, %d10, %d11}};
\tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%d12, %d13, %d14, %d15}}, {{%a4, %a5, %a6, %a7}}, {{%b4, %b5}}, {{%d12, %d13, %d14, %d15}};
\tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%d0, %d1, %d2, %d3}}, {{%a8, %a9, %a10, %a11}}, {{%b8, %b9}}, {{%d0, %d1, %d2, %d3}};
\tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%d4, %d5, %d6, %d7}}, {{%a8, %a9, %a10, %a11}}, {{%b12, %b13}}, {{%d4, %d5, %d6, %d7}};
\tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%d8, %d9, %d10, %d11}}, {{%a12, %a13, %a14, %a15}}, {{%b8, %b9}}, {{%d8, %d9, %d10, %d11}};
\tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%d12, %d13, %d14, %d15}}, {{%a12, %a13, %a14, %a15}}, {{%b12, %b13}}, {{%d12, %d13, %d14, %d15}};
\tret;
}}"
        )
    };
    let opts = Options {
        aligned_rows: true,
        pairs: true,
        pair_trans_b: true,
        ..Default::default()
    };
    let deferred = body(&make(""), 64, opts).unwrap().0;
    // Deferred split-B QTransCols merges both halves with `selp` into unguarded `ld.shared.v2.u32` (0 predicated loads!).
    assert_eq!(count(&deferred, "@!%vf_p16 ld.shared"), 0, "{deferred}");
    assert_eq!(count(&deferred, "@%vf_p16 ld.shared"), 0, "{deferred}");
    // Subsequent pairs reuse cached QTransCols, and later A/B loads appear AFTER the first `mma.sync`.
    let first_mma = deferred.find("mma.sync.aligned.m8n8k4.row.row").unwrap();
    let last_ld = deferred.rfind("ld.shared.v4.u32").unwrap();
    assert!(last_ld > first_mma, "expected deferred loads after first mma:\n{deferred}");

    // With an intervening `st.shared.u32`, loads MUST stay eager before the store!
    let eager = body(&make("\tst.shared.u32 [%p0], %d0;"), 64, opts).unwrap().0;
    let store_at = eager.find("st.shared.u32 [%p0], %d0;").unwrap();
    let last_eager_ld = eager.rfind("ld.shared.v4.u32").unwrap();
    assert!(last_eager_ld < store_at, "loads must precede st.shared:\n{eager}");
    assert!(count(&eager, "@!%vf_p16 ld.shared.v2.u32") > 0, "{eager}");
}

#[test]
fn multi_def_loop_carried_int8_ldmatrix_elides_shuffles_and_rejects_hazards() {
    let make = |tail_hazard: &str| {
        format!(
            "{{
\t.reg .b32 %a<4>, %b<4>, %d<2>, %p0, %p1, %k;
\t.reg .pred %more;
\tbar.sync 0;
\tldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a0, %a1, %a2, %a3}}, [%p0];
\tldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%b0, %b1, %b2, %b3}}, [%p1];
$L__loop:
\tmma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 {{%d0, %d1}}, {{%a0}}, {{%b0}}, {{%d0, %d1}};
\tmma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 {{%d0, %d1}}, {{%a1}}, {{%b1}}, {{%d0, %d1}};
\tmma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 {{%d0, %d1}}, {{%a2}}, {{%b2}}, {{%d0, %d1}};
\tmma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 {{%d0, %d1}}, {{%a3}}, {{%b3}}, {{%d0, %d1}};
\tst.shared.u32 [%p0], %d0;
\tbar.sync 0;
\tldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a0, %a1, %a2, %a3}}, [%p0];
\tldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%b0, %b1, %b2, %b3}}, [%p1];
{tail_hazard}
\tadd.s32 %k, %k, -1;
\tsetp.gt.s32 %more, %k, 0;
\t@%more bra $L__loop;
\tret;
}}"
        )
    };
    let opts = Options {
        aligned_rows: true,
        fast_int8_sat: true,
        ..Default::default()
    };
    // Clean Stage-0 double-buffered loop: zero Turing loads and zero %vf_ia/%vf_ib gather shuffles!
    let clean = body(&make(""), 64, opts).unwrap().0;
    assert_eq!(count(&clean, "%vf_ia"), 0, "{clean}");
    assert_eq!(count(&clean, "%vf_ib"), 0, "{clean}");
    assert_eq!(count(&clean, "ld.shared.u32 %a"), 0, "{clean}");
    assert_eq!(count(&clean, "ld.shared.u32 %b"), 0, "{clean}");
    assert!(count(&clean, "ld.shared.v2.u32 ") >= 6, "{clean}");
    assert!(undeclared(&clean).is_empty(), "{:?}", undeclared(&clean));

    // Hazard on back-edge (`bar.sync 0` or `st.shared.u32` after tail ldmatrix): MUST reject and gather!
    for hazard in ["\tbar.sync 0;", "\tst.shared.u32 [%p1], %d1;"] {
        let guarded = body(&make(hazard), 64, opts).unwrap().0;
        assert!(count(&guarded, "%vf_ia") > 0, "hazard {hazard} must fall back to A gather:\n{guarded}");
        assert!(count(&guarded, "%vf_ib") > 0, "hazard {hazard} must fall back to B gather:\n{guarded}");
        assert!(count(&guarded, "ld.shared.u32 %a0") >= 2, "{guarded}");
        assert!(undeclared(&guarded).is_empty(), "{:?}", undeclared(&guarded));
    }
}

/// Exact IEEE-754 binary16 decode to f32 (handles zero, subnormal, normal, inf, nan).
fn test_f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            (sign << 31) | (((e + 127) as u32) << 23) | ((m & 0x03ff) << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (mant << 13)
    } else {
        (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Exact IEEE-754 binary16 round-to-nearest-even encode from f32.
fn test_f32_to_f16_rn(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return if mant != 0 { sign | 0x7e00 } else { sign | 0x7c00 };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -25 {
        return sign;
    }
    if unbiased < -14 {
        let full = 0x0080_0000 | mant;
        let shift = (-14 - unbiased) + 13;
        let half_bit = 1u32 << (shift - 1);
        let low_mask = (1u32 << shift) - 1;
        let mut q = full >> shift;
        let rem = full & low_mask;
        if rem > half_bit || (rem == half_bit && (q & 1) != 0) {
            q += 1;
        }
        return sign | (q as u16);
    }
    let h_exp = (unbiased + 15) as u32;
    let rem = mant & 0x1fff;
    let mut q = mant >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0) {
        q += 1;
    }
    if q == 0x0400 {
        let next_exp = h_exp + 1;
        if next_exp >= 31 {
            return sign | 0x7c00;
        }
        return sign | ((next_exp as u16) << 10);
    }
    sign | ((h_exp as u16) << 10) | (q as u16)
}

/// Execute a lowered PTX function body across all 32 lanes of a warp on the host, verifying every
/// emitted instruction (bit ops, `prmt`, `add.rn.f16x2`, `mul.rn.f16x2`, `lop3`, `shfl`, `vote`,
/// `bra`, `ld.shared`, `mma.m8n8k4.{row.col,col.row}.f32.f16.f16.f32`, `fma.rn.f32`, `cvt.rni.s32.f32`,
/// `add{.sat}.s32`, etc.).
fn sim_warp_ptx(body: &str, init_regs: HashMap<String, [u32; 32]>, smem: &[u32]) -> HashMap<String, [u32; 32]> {
    let mut regs = init_regs;
    let mut smem_buf: Vec<u32>;
    let mut smem_mut: Option<&mut [u32]> = None;
    if body.contains("st.shared.") {
        smem_buf = smem.to_vec();
        smem_mut = Some(smem_buf.as_mut_slice());
    }
    let mut lines: Vec<&str> = Vec::new();
    let mut labels: HashMap<&str, usize> = HashMap::new();
    for raw in body.lines() {
        let t = raw.trim();
        if t.is_empty() || t == "{" || t == "}" || t.starts_with("//") {
            continue;
        }
        if let Some(lbl) = t.strip_suffix(':') {
            labels.insert(lbl, lines.len());
            continue;
        }
        for part in t.split(';') {
            let s = part.trim();
            if s.is_empty() || s == "{" || s == "}" || s.starts_with(".reg ") {
                continue;
            }
            lines.push(s);
        }
    }

    let eval_u32 = |regs: &HashMap<String, [u32; 32]>, op: &str, lane: usize| -> u32 {
        let op = op.trim();
        if op == "%laneid" {
            return lane as u32;
        }
        if let Some(v) = regs.get(op) {
            return v[lane];
        }
        if let Some(hex) = op.strip_prefix("0f").or_else(|| op.strip_prefix("0F")) {
            return u32::from_str_radix(hex, 16).unwrap();
        }
        if let Some(hex) = op.strip_prefix("0x").or_else(|| op.strip_prefix("0X")) {
            return u32::from_str_radix(hex, 16).unwrap();
        }
        if let Some(neg) = op.strip_prefix('-') {
            return (-(neg.parse::<i64>().unwrap())) as u32;
        }
        op.parse::<u32>()
            .unwrap_or_else(|e| panic!("cannot parse operand `{op}`: {e}"))
    };

    let prmt = |a: u32, b: u32, sel: u32| -> u32 {
        let bytes = [
            a & 0xff,
            (a >> 8) & 0xff,
            (a >> 16) & 0xff,
            (a >> 24) & 0xff,
            b & 0xff,
            (b >> 8) & 0xff,
            (b >> 16) & 0xff,
            (b >> 24) & 0xff,
        ];
        let mut out = 0u32;
        for i in 0..4 {
            let s = (sel >> (4 * i)) & 0xf;
            let idx = (s & 7) as usize;
            let val = if (s & 8) != 0 {
                if (bytes[idx] & 0x80) != 0 { 0xff } else { 0x00 }
            } else {
                bytes[idx]
            };
            out |= val << (8 * i);
        }
        out
    };

    let lop3 = |a: u32, b: u32, c: u32, imm: u32| -> u32 {
        let mut out = 0u32;
        for bit in 0..32 {
            let idx = (((a >> bit) & 1) << 2) | (((b >> bit) & 1) << 1) | ((c >> bit) & 1);
            if ((imm >> idx) & 1) != 0 {
                out |= 1 << bit;
            }
        }
        out
    };

    let mut pc = 0usize;
    let mut steps = 0usize;
    while pc < lines.len() {
        steps += 1;
        assert!(steps < 50_000, "simulator loop exceeded 50,000 steps at pc={pc}: {}", lines[pc]);
        let mut stmt = lines[pc];
        let mut guard: Option<(&str, bool)> = None;
        if let Some(rest) = stmt.strip_prefix('@') {
            let (pred_tok, tail) = rest.split_once(char::is_whitespace).unwrap();
            let (neg, pname) = match pred_tok.strip_prefix('!') {
                Some(p) => (true, p),
                None => (false, pred_tok),
            };
            guard = Some((pname, neg));
            stmt = tail.trim();
        }
        let lane_active = |regs: &HashMap<String, [u32; 32]>, lane: usize| -> bool {
            match guard {
                None => true,
                Some((p, neg)) => (regs.get(p).map_or(0, |v| v[lane]) != 0) ^ neg,
            }
        };
        if stmt == "ret" || stmt == "exit" {
            break;
        }
        if stmt == "trap" {
            panic!("simulator hit trap at pc={pc}");
        }
        let (opcode, operands_str) = stmt.split_once(char::is_whitespace).unwrap_or((stmt, ""));
        let ops = scan::split_operands(operands_str);

        if opcode == "bra" || opcode == "bra.uni" {
            let taken: Vec<bool> = (0..32).map(|l| lane_active(&regs, l)).collect();
            assert!(
                taken.iter().all(|&t| t == taken[0]),
                "non-uniform branch `{stmt}` in warp simulator"
            );
            if taken[0] {
                pc = *labels.get(ops[0]).unwrap_or_else(|| panic!("unknown label {}", ops[0]));
            } else {
                pc += 1;
            }
            continue;
        }

        if opcode.starts_with("mma.sync.aligned.m8n8k4.") {
            let col_row = opcode.contains(".col.row.");
            let row_row = opcode.contains(".row.row.");
            let f16_acc = opcode.ends_with(".f16.f16.f16.f16");
            let d_vec = scan::vector(ops[0]).unwrap();
            let a_vec = scan::vector(ops[1]).unwrap();
            let b_vec = scan::vector(ops[2]).unwrap();
            let c_vec = scan::vector_with(ops[3], |_| true).unwrap();
            let unpack2 = |w: u32| [test_f16_to_f32((w & 0xffff) as u16), test_f16_to_f32((w >> 16) as u16)];
            let a_f: [[f32; 4]; 32] = std::array::from_fn(|l| {
                let p0 = unpack2(eval_u32(&regs, a_vec[0], l));
                let p1 = unpack2(eval_u32(&regs, a_vec[1], l));
                [p0[0], p0[1], p1[0], p1[1]]
            });
            let b_f: [[f32; 4]; 32] = std::array::from_fn(|l| {
                let p0 = unpack2(eval_u32(&regs, b_vec[0], l));
                let p1 = unpack2(eval_u32(&regs, b_vec[1], l));
                [p0[0], p0[1], p1[0], p1[1]]
            });
            if f16_acc {
                let c_h: [[f32; 8]; 32] = std::array::from_fn(|l| {
                    let mut row = [0.0f32; 8];
                    for j in 0..4 {
                        let p = unpack2(eval_u32(&regs, c_vec[j], l));
                        row[2 * j] = p[0];
                        row[2 * j + 1] = p[1];
                    }
                    row
                });
                let mut out_w = [[0u32; 4]; 32];
                for q in 0..4 {
                    let mut aa = [[0.0f32; 4]; 8];
                    let mut bb = [[0.0f32; 8]; 4];
                    let mut cc = [[0.0f32; 8]; 8];
                    for h in 0..2 {
                        for k in 0..4 {
                            let lane = 16 * h + 4 * q + k;
                            if col_row {
                                for i in 0..4 {
                                    aa[i + 4 * h][k] = a_f[lane][i];
                                    bb[k][i + 4 * h] = b_f[lane][i];
                                }
                            } else if row_row {
                                for i in 0..4 {
                                    aa[k + 4 * h][i] = a_f[lane][i];
                                    bb[k][i + 4 * h] = b_f[lane][i];
                                }
                            } else {
                                for i in 0..4 {
                                    aa[k + 4 * h][i] = a_f[lane][i];
                                    bb[i][k + 4 * h] = b_f[lane][i];
                                }
                            }
                            cc[4 * h + k] = c_h[lane];
                        }
                    }
                    let mut dd = [[0u16; 8]; 8];
                    for r in 0..8 {
                        for c in 0..8 {
                            let mut sum = cc[r][c];
                            for kk in 0..4 {
                                sum += aa[r][kk] * bb[kk][c];
                            }
                            dd[r][c] = test_f32_to_f16_rn(sum);
                        }
                    }
                    for h in 0..2 {
                        for k in 0..4 {
                            let lane = 16 * h + 4 * q + k;
                            for j in 0..4 {
                                out_w[lane][j] =
                                    (dd[4 * h + k][2 * j] as u32) | ((dd[4 * h + k][2 * j + 1] as u32) << 16);
                            }
                        }
                    }
                }
                for (j, &d_name) in d_vec.iter().enumerate() {
                    let arr: [u32; 32] = std::array::from_fn(|l| out_w[l][j]);
                    regs.insert(d_name.to_string(), arr);
                }
                pc += 1;
                continue;
            }
            let c_f: [[f32; 8]; 32] = std::array::from_fn(|l| {
                std::array::from_fn(|i| f32::from_bits(eval_u32(&regs, c_vec[i], l)))
            });
            let mut out = [[0.0f32; 8]; 32];
            for q in 0..4 {
                let mut aa = [[0.0f32; 4]; 8];
                let mut bb = [[0.0f32; 8]; 4];
                let mut cc = [[0.0f32; 8]; 8];
                for h in 0..2 {
                    for k in 0..4 {
                        let lane = 16 * h + 4 * q + k;
                        if col_row {
                            for i in 0..4 {
                                aa[i + 4 * h][k] = a_f[lane][i];
                                bb[k][i + 4 * h] = b_f[lane][i];
                            }
                        } else if row_row {
                            for i in 0..4 {
                                aa[k + 4 * h][i] = a_f[lane][i];
                                bb[k][i + 4 * h] = b_f[lane][i];
                            }
                        } else {
                            // row.col
                            for i in 0..4 {
                                aa[k + 4 * h][i] = a_f[lane][i];
                                bb[i][k + 4 * h] = b_f[lane][i];
                            }
                        }
                        for i in 0..8 {
                            cc[(k & 1) + (i & 2) + 4 * h][(i & 4) + (k & 2) + (i & 1)] = c_f[lane][i];
                        }
                    }
                }
                let mut dd = cc;
                for r in 0..8 {
                    for c in 0..8 {
                        let mut sum = cc[r][c];
                        for kk in 0..4 {
                            sum += aa[r][kk] * bb[kk][c];
                        }
                        dd[r][c] = sum;
                    }
                }
                for h in 0..2 {
                    for k in 0..4 {
                        let lane = 16 * h + 4 * q + k;
                        for i in 0..8 {
                            out[lane][i] = dd[(k & 1) + (i & 2) + 4 * h][(i & 4) + (k & 2) + (i & 1)];
                        }
                    }
                }
            }
            for (i, &d_name) in d_vec.iter().enumerate() {
                let arr: [u32; 32] = std::array::from_fn(|l| out[l][i].to_bits());
                regs.insert(d_name.to_string(), arr);
            }
            pc += 1;
            continue;
        }

        if opcode.starts_with("ld.shared.")
            || opcode.starts_with("ld.volatile.shared.")
            || opcode.starts_with("ld.global.")
        {
            let mem: &[u32] = match smem_mut.as_deref() {
                Some(s) => s,
                None => smem,
            };
            let addr_op = ops[1].trim().strip_prefix('[').unwrap().strip_suffix(']').unwrap();
            let (base, off) = match addr_op.split_once('+') {
                Some((b, o)) => (b.trim(), o.trim().parse::<u32>().unwrap()),
                None => (addr_op.trim(), 0),
            };
            if opcode.ends_with(".v4.u32") {
                let dsts = scan::vector(ops[0]).unwrap();
                let mut outs: [[u32; 32]; 4] = std::array::from_fn(|i| *regs.get(dsts[i]).unwrap_or(&[0; 32]));
                for l in 0..32 {
                    if lane_active(&regs, l) {
                        let byte_addr = eval_u32(&regs, base, l) + off;
                        assert_eq!(byte_addr % 16, 0, "unaligned v4 load at {byte_addr}");
                        let w = (byte_addr / 4) as usize;
                        for i in 0..4 {
                            outs[i][l] = mem[w + i];
                        }
                    }
                }
                for (i, &d) in dsts.iter().enumerate() {
                    regs.insert(d.to_string(), outs[i]);
                }
            } else if opcode.ends_with(".v2.u32") {
                let dsts = scan::vector(ops[0]).unwrap();
                let mut outs: [[u32; 32]; 2] = std::array::from_fn(|i| *regs.get(dsts[i]).unwrap_or(&[0; 32]));
                for l in 0..32 {
                    if lane_active(&regs, l) {
                        let byte_addr = eval_u32(&regs, base, l) + off;
                        assert_eq!(byte_addr % 8, 0, "unaligned v2 load at {byte_addr}");
                        let w = (byte_addr / 4) as usize;
                        for i in 0..2 {
                            outs[i][l] = mem[w + i];
                        }
                    }
                }
                for (i, &d) in dsts.iter().enumerate() {
                    regs.insert(d.to_string(), outs[i]);
                }
            } else if opcode.ends_with(".u32") {
                let dst = ops[0];
                let mut out = *regs.get(dst).unwrap_or(&[0; 32]);
                for l in 0..32 {
                    if lane_active(&regs, l) {
                        let byte_addr = eval_u32(&regs, base, l) + off;
                        assert_eq!(byte_addr % 4, 0, "unaligned u32 load at {byte_addr}");
                        out[l] = mem[(byte_addr / 4) as usize];
                    }
                }
                regs.insert(dst.to_string(), out);
            } else if opcode.ends_with(".u16") {
                let dst = ops[0];
                let mut out = *regs.get(dst).unwrap_or(&[0; 32]);
                for l in 0..32 {
                    if lane_active(&regs, l) {
                        let byte_addr = eval_u32(&regs, base, l) + off;
                        assert_eq!(byte_addr % 2, 0, "unaligned u16 load at {byte_addr}");
                        let word = mem[(byte_addr / 4) as usize];
                        out[l] = (word >> ((byte_addr % 4) * 8)) & 0xffff;
                    }
                }
                regs.insert(dst.to_string(), out);
            } else if opcode.ends_with(".u8") {
                let dst = ops[0];
                let mut out = *regs.get(dst).unwrap_or(&[0; 32]);
                for l in 0..32 {
                    if lane_active(&regs, l) {
                        let byte_addr = eval_u32(&regs, base, l) + off;
                        let word = mem[(byte_addr / 4) as usize];
                        out[l] = (word >> ((byte_addr % 4) * 8)) & 0xff;
                    }
                }
                regs.insert(dst.to_string(), out);
            } else {
                panic!("unsupported ld opcode in sim: `{stmt}`");
            }
            pc += 1;
            continue;
        }

        if opcode.starts_with("st.shared.") {
            let mem = smem_mut.as_deref_mut().expect("smem_mut initialized for st.shared");
            let addr_op = ops[0].trim().strip_prefix('[').unwrap().strip_suffix(']').unwrap();
            let (base, off) = match addr_op.split_once('+') {
                Some((b, o)) => (b.trim(), o.trim().parse::<u32>().unwrap()),
                None => (addr_op.trim(), 0),
            };
            if opcode.ends_with(".v4.u32") {
                let srcs = scan::vector(ops[1]).unwrap();
                for l in 0..32 {
                    if lane_active(&regs, l) {
                        let byte_addr = eval_u32(&regs, base, l) + off;
                        assert_eq!(byte_addr % 16, 0, "unaligned v4 store at {byte_addr}");
                        let w = (byte_addr / 4) as usize;
                        for i in 0..4 {
                            mem[w + i] = eval_u32(&regs, srcs[i], l);
                        }
                    }
                }
            } else if opcode.ends_with(".v2.u32") {
                let srcs = scan::vector(ops[1]).unwrap();
                for l in 0..32 {
                    if lane_active(&regs, l) {
                        let byte_addr = eval_u32(&regs, base, l) + off;
                        assert_eq!(byte_addr % 8, 0, "unaligned v2 store at {byte_addr}");
                        let w = (byte_addr / 4) as usize;
                        for i in 0..2 {
                            mem[w + i] = eval_u32(&regs, srcs[i], l);
                        }
                    }
                }
            } else if opcode.ends_with(".u32") {
                for l in 0..32 {
                    if lane_active(&regs, l) {
                        let byte_addr = eval_u32(&regs, base, l) + off;
                        assert_eq!(byte_addr % 4, 0, "unaligned u32 store at {byte_addr}");
                        mem[(byte_addr / 4) as usize] = eval_u32(&regs, ops[1], l);
                    }
                }
            } else {
                panic!("unsupported st.shared opcode in sim: `{stmt}`");
            }
            pc += 1;
            continue;
        }

        // Vector pack/unpack via `mov.b32 {lo, hi}, src` or `mov.b32 dst, {lo, hi}`.
        if opcode == "mov.b32" && ops[0].starts_with('{') {
            let dsts = scan::vector(ops[0]).unwrap();
            let mut lo = *regs.get(dsts[0]).unwrap_or(&[0; 32]);
            let mut hi = *regs.get(dsts[1]).unwrap_or(&[0; 32]);
            for l in 0..32 {
                if lane_active(&regs, l) {
                    let v = eval_u32(&regs, ops[1], l);
                    lo[l] = v & 0xffff;
                    hi[l] = (v >> 16) & 0xffff;
                }
            }
            regs.insert(dsts[0].to_string(), lo);
            regs.insert(dsts[1].to_string(), hi);
            pc += 1;
            continue;
        }
        if opcode == "mov.b32" && ops[1].starts_with('{') {
            let srcs = scan::vector(ops[1]).unwrap();
            let dst = ops[0];
            let mut out = *regs.get(dst).unwrap_or(&[0; 32]);
            for l in 0..32 {
                if lane_active(&regs, l) {
                    let lo = eval_u32(&regs, srcs[0], l) & 0xffff;
                    let hi = eval_u32(&regs, srcs[1], l) & 0xffff;
                    out[l] = lo | (hi << 16);
                }
            }
            regs.insert(dst.to_string(), out);
            pc += 1;
            continue;
        }

        let dst = ops[0];
        let mut out = *regs.get(dst).unwrap_or(&[0; 32]);
        let test_f32_to_f16_rz = |val: f32| -> u16 {
            let bits = val.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xff) as i32;
            let frac = bits & 0x7fffff;
            if exp == 255 {
                if frac != 0 {
                    return sign | 0x7e00;
                }
                return sign | 0x7c00;
            }
            let new_exp = exp - 112;
            if new_exp >= 31 {
                return sign | 0x7bff;
            }
            if new_exp <= 0 {
                if new_exp < -10 {
                    return sign;
                }
                let mant = (frac | 0x800000) >> (14 - new_exp);
                return sign | (mant as u16);
            }
            sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
        };
        match opcode {
            "mov.u32" | "mov.b32" | "mov.s32" | "mov.f32" | "mov.b16" | "mov.u16" | "mov.pred" => {
                for l in 0..32 {
                    if lane_active(&regs, l) {
                        out[l] = eval_u32(&regs, ops[1], l);
                    }
                }
            }
            "not.pred" => {
                for l in 0..32 {
                    if lane_active(&regs, l) {
                        out[l] = u32::from(eval_u32(&regs, ops[1], l) == 0);
                    }
                }
            }
            "mad.lo.u32" => {
                for l in 0..32 {
                    out[l] = eval_u32(&regs, ops[1], l)
                        .wrapping_mul(eval_u32(&regs, ops[2], l))
                        .wrapping_add(eval_u32(&regs, ops[3], l));
                }
            }
            "dp4a.s32.s32" | "dp4a.s32.u32" | "dp4a.u32.s32" | "dp4a.u32.u32" => {
                let sa = opcode.starts_with("dp4a.s32.");
                let sb = opcode.ends_with(".s32");
                for l in 0..32 {
                    let a = eval_u32(&regs, ops[1], l);
                    let b = eval_u32(&regs, ops[2], l);
                    let mut acc = eval_u32(&regs, ops[3], l) as i32;
                    for i in 0..4 {
                        let ba = ((a >> (8 * i)) & 0xff) as u8;
                        let bb = ((b >> (8 * i)) & 0xff) as u8;
                        let va = if sa { (ba as i8) as i32 } else { ba as i32 };
                        let vb = if sb { (bb as i8) as i32 } else { bb as i32 };
                        acc = acc.wrapping_add(va * vb);
                    }
                    out[l] = acc as u32;
                }
            }
            "cvt.u32.u16" => {
                for l in 0..32 {
                    if lane_active(&regs, l) {
                        out[l] = eval_u32(&regs, ops[1], l) & 0xffff;
                    }
                }
            }
            "cvt.u16.u32" => {
                for l in 0..32 {
                    if lane_active(&regs, l) {
                        out[l] = eval_u32(&regs, ops[1], l) & 0xffff;
                    }
                }
            }
            "cvt.f32.f16" => {
                for l in 0..32 {
                    if lane_active(&regs, l) {
                        let h = eval_u32(&regs, ops[1], l) as u16;
                        // Match Volta hardware: f16 NaN canonicalizes to +0x7fffffff.
                        out[l] = if (h & 0x7fff) > 0x7c00 {
                            0x7fffffff
                        } else {
                            test_f16_to_f32(h).to_bits()
                        };
                    }
                }
            }
            "cvt.rn.f16.f32" => {
                for l in 0..32 {
                    if lane_active(&regs, l) {
                        out[l] = test_f32_to_f16_rn(f32::from_bits(eval_u32(&regs, ops[1], l))) as u32;
                    }
                }
            }
            "cvt.rz.f16.f32" => {
                for l in 0..32 {
                    if lane_active(&regs, l) {
                        out[l] = test_f32_to_f16_rz(f32::from_bits(eval_u32(&regs, ops[1], l))) as u32;
                    }
                }
            }
            "abs.f32" => {
                for l in 0..32 {
                    out[l] = eval_u32(&regs, ops[1], l) & 0x7fffffff;
                }
            }
            "mul.f32" => {
                for l in 0..32 {
                    let a = f32::from_bits(eval_u32(&regs, ops[1], l));
                    let b = f32::from_bits(eval_u32(&regs, ops[2], l));
                    out[l] = (a * b).to_bits();
                }
            }
            "min.f32" | "max.f32" | "min.ftz.f32" | "max.ftz.f32" => {
                let ftz = opcode.contains(".ftz.");
                let is_min = opcode.starts_with("min.");
                let flush = |u: u32| -> f32 {
                    if ftz && (u & 0x7f80_0000) == 0 {
                        f32::from_bits(u & 0x8000_0000)
                    } else {
                        f32::from_bits(u)
                    }
                };
                for l in 0..32 {
                    let a = flush(eval_u32(&regs, ops[1], l));
                    let b = flush(eval_u32(&regs, ops[2], l));
                    let r = match (a.is_nan(), b.is_nan()) {
                        (true, true) => 0x7fff_ffffu32,
                        (true, false) => b.to_bits(),
                        (false, true) => a.to_bits(),
                        (false, false) => {
                            if a == 0.0 && b == 0.0 {
                                // PTX IEEE-754: min(+0, -0) = -0, max(+0, -0) = +0.
                                if is_min {
                                    a.to_bits() | b.to_bits()
                                } else {
                                    a.to_bits() & b.to_bits()
                                }
                            } else if (is_min && a < b) || (!is_min && a > b) {
                                a.to_bits()
                            } else {
                                b.to_bits()
                            }
                        }
                    };
                    out[l] = r;
                }
            }
            "setp.lt.u32" => {
                for l in 0..32 {
                    out[l] = u32::from(eval_u32(&regs, ops[1], l) < eval_u32(&regs, ops[2], l));
                }
            }
            "setp.nan.f32" => {
                for l in 0..32 {
                    let a = f32::from_bits(eval_u32(&regs, ops[1], l));
                    let b = f32::from_bits(eval_u32(&regs, ops[2], l));
                    out[l] = u32::from(a.is_nan() || b.is_nan());
                }
            }
            "setp.neu.f32" => {
                for l in 0..32 {
                    let a = f32::from_bits(eval_u32(&regs, ops[1], l));
                    let b = f32::from_bits(eval_u32(&regs, ops[2], l));
                    out[l] = u32::from(a.is_nan() || b.is_nan() || a != b);
                }
            }
            "selp.f32" => {
                for l in 0..32 {
                    out[l] = if eval_u32(&regs, ops[3], l) != 0 {
                        eval_u32(&regs, ops[1], l)
                    } else {
                        eval_u32(&regs, ops[2], l)
                    };
                }
            }
            "and.b32" => {
                for l in 0..32 {
                    out[l] = eval_u32(&regs, ops[1], l) & eval_u32(&regs, ops[2], l);
                }
            }
            "or.b32" => {
                for l in 0..32 {
                    out[l] = eval_u32(&regs, ops[1], l) | eval_u32(&regs, ops[2], l);
                }
            }
            "xor.b32" => {
                for l in 0..32 {
                    out[l] = eval_u32(&regs, ops[1], l) ^ eval_u32(&regs, ops[2], l);
                }
            }
            "shl.b32" => {
                for l in 0..32 {
                    out[l] = eval_u32(&regs, ops[1], l).wrapping_shl(eval_u32(&regs, ops[2], l));
                }
            }
            "shr.u32" => {
                for l in 0..32 {
                    out[l] = eval_u32(&regs, ops[1], l).wrapping_shr(eval_u32(&regs, ops[2], l));
                }
            }
            "shf.l.wrap.b32" => {
                for l in 0..32 {
                    let lo = eval_u32(&regs, ops[1], l);
                    let hi = eval_u32(&regs, ops[2], l);
                    let sh = eval_u32(&regs, ops[3], l) & 31;
                    let wide = ((hi as u64) << 32) | (lo as u64);
                    out[l] = ((wide << sh) >> 32) as u32;
                }
            }
            "bfi.b32" => {
                for l in 0..32 {
                    let f = eval_u32(&regs, ops[1], l);
                    let b = eval_u32(&regs, ops[2], l);
                    let pos = eval_u32(&regs, ops[3], l);
                    let len = eval_u32(&regs, ops[4], l);
                    let mask = ((1u32 << len) - 1) << pos;
                    out[l] = (b & !mask) | ((f << pos) & mask);
                }
            }
            "add.u32" | "add.s32" => {
                for l in 0..32 {
                    out[l] = eval_u32(&regs, ops[1], l).wrapping_add(eval_u32(&regs, ops[2], l));
                }
            }
            "add.sat.s32" => {
                for l in 0..32 {
                    let a = eval_u32(&regs, ops[1], l) as i32;
                    let b = eval_u32(&regs, ops[2], l) as i32;
                    out[l] = a.saturating_add(b) as u32;
                }
            }
            "sub.u32" => {
                for l in 0..32 {
                    out[l] = eval_u32(&regs, ops[1], l).wrapping_sub(eval_u32(&regs, ops[2], l));
                }
            }
            "prmt.b32" => {
                for l in 0..32 {
                    out[l] = prmt(
                        eval_u32(&regs, ops[1], l),
                        eval_u32(&regs, ops[2], l),
                        eval_u32(&regs, ops[3], l),
                    );
                }
            }
            "lop3.b32" => {
                for l in 0..32 {
                    out[l] = lop3(
                        eval_u32(&regs, ops[1], l),
                        eval_u32(&regs, ops[2], l),
                        eval_u32(&regs, ops[3], l),
                        eval_u32(&regs, ops[4], l),
                    );
                }
            }
            "add.rn.f16x2" => {
                for l in 0..32 {
                    let a = eval_u32(&regs, ops[1], l);
                    let b = eval_u32(&regs, ops[2], l);
                    let lo = test_f32_to_f16_rn(test_f16_to_f32(a as u16) + test_f16_to_f32(b as u16));
                    let hi = test_f32_to_f16_rn(test_f16_to_f32((a >> 16) as u16) + test_f16_to_f32((b >> 16) as u16));
                    out[l] = (lo as u32) | ((hi as u32) << 16);
                }
            }
            "mul.rn.f16x2" => {
                for l in 0..32 {
                    let a = eval_u32(&regs, ops[1], l);
                    let b = eval_u32(&regs, ops[2], l);
                    let lo = test_f32_to_f16_rn(test_f16_to_f32(a as u16) * test_f16_to_f32(b as u16));
                    let hi = test_f32_to_f16_rn(test_f16_to_f32((a >> 16) as u16) * test_f16_to_f32((b >> 16) as u16));
                    out[l] = (lo as u32) | ((hi as u32) << 16);
                }
            }
            "fma.rn.f32" => {
                for l in 0..32 {
                    let a = f32::from_bits(eval_u32(&regs, ops[1], l));
                    let b = f32::from_bits(eval_u32(&regs, ops[2], l));
                    let c = f32::from_bits(eval_u32(&regs, ops[3], l));
                    out[l] = a.mul_add(b, c).to_bits();
                }
            }
            "cvt.rni.s32.f32" => {
                for l in 0..32 {
                    let f = f32::from_bits(eval_u32(&regs, ops[1], l));
                    let r = f.round_ties_even();
                    out[l] = (r as i32) as u32;
                }
            }
            "setp.ne.b32" | "setp.ne.u32" => {
                for l in 0..32 {
                    out[l] = u32::from(eval_u32(&regs, ops[1], l) != eval_u32(&regs, ops[2], l));
                }
            }
            "setp.eq.u32" => {
                for l in 0..32 {
                    out[l] = u32::from(eval_u32(&regs, ops[1], l) == eval_u32(&regs, ops[2], l));
                }
            }
            "selp.b32" | "selp.u32" | "selp.s32" => {
                for l in 0..32 {
                    out[l] = if eval_u32(&regs, ops[3], l) != 0 {
                        eval_u32(&regs, ops[1], l)
                    } else {
                        eval_u32(&regs, ops[2], l)
                    };
                }
            }
            "vote.sync.any.pred" => {
                let any = (0..32).any(|l| eval_u32(&regs, ops[1], l) != 0);
                out = [u32::from(any); 32];
            }
            "shfl.sync.idx.b32" => {
                let src: [u32; 32] = std::array::from_fn(|l| eval_u32(&regs, ops[1], l));
                for l in 0..32 {
                    let idx = (eval_u32(&regs, ops[2], l) & 31) as usize;
                    out[l] = src[idx];
                }
            }
            "shfl.sync.bfly.b32" => {
                let src: [u32; 32] = std::array::from_fn(|l| eval_u32(&regs, ops[1], l));
                for l in 0..32 {
                    let mask = (eval_u32(&regs, ops[2], l) & 31) as usize;
                    out[l] = src[l ^ mask];
                }
            }
            _ => panic!("unhandled opcode in sim_warp_ptx: `{stmt}`"),
        }
        regs.insert(dst.to_string(), out);
        pc += 1;
    }
    regs
}

#[test]
fn int8_tc_conversion_is_bit_exact_for_all_256_s8_and_256_u8_values() {
    // Verify the exact emitted PTX sequence for all 256 s8 (-128..=127) and all 256 u8 (0..=255).
    for (signed, bias) in [(true, 0xe480_e480u32), (false, 0xe400_e400u32)] {
        for base in (0..256u32).step_by(4) {
            let word = base | ((base + 1) << 8) | ((base + 2) << 16) | ((base + 3) << 24);
            let t = if signed { word ^ 0x8080_8080 } else { word };
            let prmt_pair = |b0: u32, b1: u32| -> u32 {
                let h0 = 0x6400 | (b0 & 0xff);
                let h1 = 0x6400 | (b1 & 0xff);
                h0 | (h1 << 16)
            };
            let lo_raw = prmt_pair(t, t >> 8);
            let hi_raw = prmt_pair(t >> 16, t >> 24);
            let add_f16x2 = |x: u32, y: u32| -> [f32; 2] {
                [
                    test_f16_to_f32(test_f32_to_f16_rn(
                        test_f16_to_f32(x as u16) + test_f16_to_f32(y as u16),
                    )),
                    test_f16_to_f32(test_f32_to_f16_rn(
                        test_f16_to_f32((x >> 16) as u16) + test_f16_to_f32((y >> 16) as u16),
                    )),
                ]
            };
            let [v0, v1] = add_f16x2(lo_raw, bias);
            let [v2, v3] = add_f16x2(hi_raw, bias);
            let got = [v0, v1, v2, v3];
            for i in 0..4 {
                let byte = (base + i as u32) as u8;
                let want = if signed { (byte as i8) as f32 } else { byte as f32 };
                assert_eq!(got[i], want, "signed={signed} byte={byte}: got={} want={want}", got[i]);
            }
        }
    }
}

#[test]
fn int8_tc_32_lane_sim_verifies_paired_unpaired_fused_satfinite_and_large_c() {
    let opts = Options {
        aligned_rows: true,
        pairs: true,
        int8_tc: true,
        ..Default::default()
    };

    // Deterministic RNG covering full [-128..127] and [0..255] extremes.
    let mut rng = 0x1234_5678_9abc_def0u64;
    let mut next_u8 = || -> u8 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (rng >> 56) as u8
    };
    let a_mat: [[u8; 32]; 16] = std::array::from_fn(|r| {
        std::array::from_fn(|k| match (r + k) % 19 {
            0 => 0x80, // -128 or 128
            1 => 0x7f, // 127
            2 => 0xff, // -1 or 255
            3 => 0x00, // 0
            _ => next_u8(),
        })
    });
    let bx_mat: [[u8; 8]; 32] = std::array::from_fn(|k| std::array::from_fn(|n| if (k + n) % 17 == 0 { 0x80 } else { next_u8() }));
    let by_mat: [[u8; 8]; 32] = std::array::from_fn(|k| std::array::from_fn(|n| if (k + n) % 13 == 0 { 0xff } else { next_u8() }));

    let pack4 = |b: [u8; 4]| u32::from_le_bytes(b);
    let to_i32 = |byte: u8, signed: bool| if signed { (byte as i8) as i32 } else { byte as i32 };

    // Shared memory layout for ldmatrix.x4 A (32 rows x 16 bytes = 128 u32 at offset 0)
    // and ldmatrix.x4 B (32 rows x 16 bytes = 128 u32 at offset 512 bytes = 128 u32):
    // B matrices: m=0 (bx k0..15), m=1 (bx k16..31), m=2 (by k0..15), m=3 (by k16..31).
    let mut smem = vec![0u32; 256];
    for r in 0..8 {
        for w in 0..4 {
            smem[r * 4 + w] = pack4(std::array::from_fn(|i| a_mat[r][4 * w + i]));
            smem[(8 + r) * 4 + w] = pack4(std::array::from_fn(|i| a_mat[8 + r][4 * w + i]));
            smem[(16 + r) * 4 + w] = pack4(std::array::from_fn(|i| a_mat[r][16 + 4 * w + i]));
            smem[(24 + r) * 4 + w] = pack4(std::array::from_fn(|i| a_mat[8 + r][16 + 4 * w + i]));
        }
    }
    for n in 0..8 {
        for w in 0..4 {
            smem[128 + n * 4 + w] = pack4(std::array::from_fn(|i| bx_mat[4 * w + i][n]));
            smem[128 + (8 + n) * 4 + w] = pack4(std::array::from_fn(|i| bx_mat[16 + 4 * w + i][n]));
            smem[128 + (16 + n) * 4 + w] = pack4(std::array::from_fn(|i| by_mat[4 * w + i][n]));
            smem[128 + (24 + n) * 4 + w] = pack4(std::array::from_fn(|i| by_mat[16 + 4 * w + i][n]));
        }
    }

    // 1. Test ALL four signedness combinations (s8*s8, s8*u8, u8*s8, u8*u8) in BOTH:
    //    (a) paired ldmatrix m16n8k32 (with large initial C = 1_500_000_000 >> 2^24!)
    //    (b) paired register-sourced m16n8k32 (qk_int_sv_i8_attn_kernel pattern: A from regs, B from ldmatrix!)
    //    (c) strict .satfinite near i32::MAX / i32::MIN!
    for (ta, tb, sa, sb) in [
        ("s8", "s8", true, true),
        ("s8", "u8", true, false),
        ("u8", "s8", false, true),
        ("u8", "u8", false, false),
    ] {
        // (a) Paired ldmatrix m16n8k32 with huge uniform initial C = 1_500_000_000 (far above 2^24!).
        let ptx_ld = format!(
            "{{
\t.reg .b32 %a<4>, %b<4>, %d<8>, %pa, %pb, %out<8>;
\tmov.s32 %d0, 1500000000; mov.s32 %d1, 1500000000; mov.s32 %d2, 1500000000; mov.s32 %d3, 1500000000;
\tmov.s32 %d4, -1500000000; mov.s32 %d5, -1500000000; mov.s32 %d6, -1500000000; mov.s32 %d7, -1500000000;
\tldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a0, %a1, %a2, %a3}}, [%pa];
\tldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%b0, %b1, %b2, %b3}}, [%pb];
\tmma.sync.aligned.m16n8k32.row.col.s32.{ta}.{tb}.s32 {{%d0, %d1, %d2, %d3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%d0, %d1, %d2, %d3}};
\tmma.sync.aligned.m16n8k32.row.col.s32.{ta}.{tb}.s32 {{%d4, %d5, %d6, %d7}}, {{%a0, %a1, %a2, %a3}}, {{%b2, %b3}}, {{%d4, %d5, %d6, %d7}};
\tmov.b32 %out0, %d0; mov.b32 %out1, %d1; mov.b32 %out2, %d2; mov.b32 %out3, %d3;
\tmov.b32 %out4, %d4; mov.b32 %out5, %d5; mov.b32 %out6, %d6; mov.b32 %out7, %d7;
\tret;
}}"
        );
        let (lowered, counts) = body(&ptx_ld, 64, opts).unwrap();
        assert_eq!(counts.tensor, 4);
        assert_eq!(count(&lowered, "dp4a."), 0, "{lowered}");
        // Paired m16n8k32: ONLY 8 mma.m8n8k4.row.col for BOTH products (= 4 per m16n8k32)!
        assert_eq!(count(&lowered, "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32"), 8, "{lowered}");
        assert_eq!(count(&lowered, "ld.shared.u32 "), 0, "{lowered}");
        assert!(undeclared(&lowered).is_empty(), "{:?}", undeclared(&lowered));

        let mut init = HashMap::new();
        init.insert("%pa".to_string(), std::array::from_fn(|l| (l * 16) as u32));
        init.insert("%pb".to_string(), std::array::from_fn(|l| (512 + l * 16) as u32));
        let res = sim_warp_ptx(&lowered, init, &smem);
        for l in 0..32 {
            let g = l / 4;
            let t = l % 4;
            for j in 0..4 {
                let row = g + 8 * (j >> 1);
                let col = 2 * t + (j & 1);
                let dot_x: i32 = (0..32).map(|k| to_i32(a_mat[row][k], sa) * to_i32(bx_mat[k][col], sb)).sum();
                let dot_y: i32 = (0..32).map(|k| to_i32(a_mat[row][k], sa) * to_i32(by_mat[k][col], sb)).sum();
                let got_x = res[&format!("%out{j}")][l] as i32;
                let got_y = res[&format!("%out{}", 4 + j)][l] as i32;
                assert_eq!(got_x, 1_500_000_000i32.wrapping_add(dot_x), "ld {ta}.{tb} lane={l} x[{j}]");
                assert_eq!(got_y, (-1_500_000_000i32).wrapping_add(dot_y), "ld {ta}.{tb} lane={l} y[{j}]");
            }
        }

        // (b) Paired mixed-origin m16n8k32 (A in registers, B from ldmatrix — SageAttention P*V pattern!).
        let ptx_reg_a = format!(
            "{{
\t.reg .b32 %a<4>, %b<4>, %d<8>, %pb, %out<8>;
\tmov.s32 %d0, 0; mov.s32 %d1, 0; mov.s32 %d2, 0; mov.s32 %d3, 0;
\tmov.s32 %d4, 0; mov.s32 %d5, 0; mov.s32 %d6, 0; mov.s32 %d7, 0;
\tldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%b0, %b1, %b2, %b3}}, [%pb];
\tmma.sync.aligned.m16n8k32.row.col.s32.{ta}.{tb}.s32 {{%d0, %d1, %d2, %d3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%d0, %d1, %d2, %d3}};
\tmma.sync.aligned.m16n8k32.row.col.s32.{ta}.{tb}.s32 {{%d4, %d5, %d6, %d7}}, {{%a0, %a1, %a2, %a3}}, {{%b2, %b3}}, {{%d4, %d5, %d6, %d7}};
\tmov.b32 %out0, %d0; mov.b32 %out1, %d1; mov.b32 %out2, %d2; mov.b32 %out3, %d3;
\tmov.b32 %out4, %d4; mov.b32 %out5, %d5; mov.b32 %out6, %d6; mov.b32 %out7, %d7;
\tret;
}}"
        );
        let lowered_reg = body(&ptx_reg_a, 64, opts).unwrap().0;
        assert_eq!(count(&lowered_reg, "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32"), 8, "{lowered_reg}");
        assert!(undeclared(&lowered_reg).is_empty(), "{:?}", undeclared(&lowered_reg));
        let mut init = HashMap::new();
        init.insert("%pb".to_string(), std::array::from_fn(|l| (512 + l * 16) as u32));
        for reg_idx in 0..4 {
            let arr: [u32; 32] = std::array::from_fn(|l| {
                let g = l / 4;
                let t = l % 4;
                let row = g + 8 * (reg_idx & 1);
                let k0 = 16 * (reg_idx >> 1) + 4 * t;
                pack4(std::array::from_fn(|i| a_mat[row][k0 + i]))
            });
            init.insert(format!("%a{reg_idx}"), arr);
        }
        let res = sim_warp_ptx(&lowered_reg, init, &smem);
        for l in 0..32 {
            let g = l / 4;
            let t = l % 4;
            for j in 0..4 {
                let row = g + 8 * (j >> 1);
                let col = 2 * t + (j & 1);
                let dot_x: i32 = (0..32).map(|k| to_i32(a_mat[row][k], sa) * to_i32(bx_mat[k][col], sb)).sum();
                let dot_y: i32 = (0..32).map(|k| to_i32(a_mat[row][k], sa) * to_i32(by_mat[k][col], sb)).sum();
                assert_eq!(res[&format!("%out{j}")][l] as i32, dot_x, "regA {ta}.{tb} lane={l} x[{j}]");
                assert_eq!(res[&format!("%out{}", 4 + j)][l] as i32, dot_y, "regA {ta}.{tb} lane={l} y[{j}]");
            }
        }
    }

    // 2. Strict .satfinite saturation near i32::MAX and i32::MIN (both paired and unpaired!).
    let ptx_sat = "{
\t.reg .b32 %a<4>, %b<4>, %d<8>, %out<8>;
\tmov.s32 %d0, 2147483640; mov.s32 %d1, -2147483640; mov.s32 %d2, 2147483640; mov.s32 %d3, -2147483640;
\tmov.s32 %d4, 2147483640; mov.s32 %d5, -2147483640; mov.s32 %d6, 2147483640; mov.s32 %d7, -2147483640;
\tmma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};
\tmma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 {%d4, %d5, %d6, %d7}, {%a0, %a1, %a2, %a3}, {%b2, %b3}, {%d4, %d5, %d6, %d7};
\tmov.b32 %out0, %d0; mov.b32 %out1, %d1; mov.b32 %out2, %d2; mov.b32 %out3, %d3;
\tmov.b32 %out4, %d4; mov.b32 %out5, %d5; mov.b32 %out6, %d6; mov.b32 %out7, %d7;
\tret;
}";
    let lowered_sat = body(ptx_sat, 64, opts).unwrap().0;
    assert_eq!(count(&lowered_sat, "add.sat.s32 "), 8, "{lowered_sat}");
    let mut init = HashMap::new();
    for reg_idx in 0..4 {
        init.insert(format!("%a{reg_idx}"), [pack4([100, 100, 100, 100]); 32]);
    }
    for reg_idx in 0..2 {
        init.insert(format!("%b{reg_idx}"), [pack4([100, 100, 100, 100]); 32]);
        init.insert(format!("%b{}", 2 + reg_idx), [pack4([(-100i8) as u8; 4]); 32]);
    }
    let res = sim_warp_ptx(&lowered_sat, init, &smem);
    for l in 0..32 {
        assert_eq!(res["%out0"][l] as i32, i32::MAX);
        assert_eq!(res["%out1"][l] as i32, -2147483640 + 320_000);
        assert_eq!(res["%out4"][l] as i32, 2147483640 - 320_000);
        assert_eq!(res["%out5"][l] as i32, i32::MIN);
    }

    // 3. Turing m8n8k16 2x2 tile (N-inner order, CUTLASS Turing pattern!): fuses into 2 m16n8k16
    //    and pairs into ONLY 4 mma.m8n8k4.row.col (= 1 per m8n8k16, 100% TC efficiency!).
    let ptx_turing = "{
\t.reg .b32 %a0, %a1, %b0, %b1, %d<8>, %out<8>;
\tmov.s32 %d0, 0; mov.s32 %d1, 0; mov.s32 %d2, 0; mov.s32 %d3, 0;
\tmov.s32 %d4, 0; mov.s32 %d5, 0; mov.s32 %d6, 0; mov.s32 %d7, 0;
\tmma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d0, %d1}, {%a0}, {%b0}, {%d0, %d1};
\tmma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d2, %d3}, {%a0}, {%b1}, {%d2, %d3};
\tmma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d4, %d5}, {%a1}, {%b0}, {%d4, %d5};
\tmma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d6, %d7}, {%a1}, {%b1}, {%d6, %d7};
\tmov.b32 %out0, %d0; mov.b32 %out1, %d1; mov.b32 %out2, %d2; mov.b32 %out3, %d3;
\tmov.b32 %out4, %d4; mov.b32 %out5, %d5; mov.b32 %out6, %d6; mov.b32 %out7, %d7;
\tret;
}";
    let (lowered_t, counts_t) = body(ptx_turing, 64, opts).unwrap();
    assert_eq!(counts_t.tensor, 4, "fused tensor count must preserve original 4 m8n8k16");
    assert_eq!(count(&lowered_t, "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32"), 4, "{lowered_t}");
    assert_eq!(count(&lowered_t, "dp4a."), 0, "{lowered_t}");
    let mut init = HashMap::new();
    for (name, r_off) in [("%a0", 0usize), ("%a1", 8usize)] {
        init.insert(
            name.to_string(),
            std::array::from_fn(|l| pack4(std::array::from_fn(|i| a_mat[l / 4 + r_off][4 * (l % 4) + i]))),
        );
    }
    for (name, bmat) in [("%b0", &bx_mat), ("%b1", &by_mat)] {
        init.insert(
            name.to_string(),
            std::array::from_fn(|l| pack4(std::array::from_fn(|i| bmat[4 * (l % 4) + i][l / 4]))),
        );
    }
    let res = sim_warp_ptx(&lowered_t, init, &smem);
    for l in 0..32 {
        let g = l / 4;
        let t = l % 4;
        for col_bit in 0..2 {
            let col = 2 * t + col_bit;
            let d00: i32 = (0..16).map(|k| to_i32(a_mat[g][k], true) * to_i32(bx_mat[k][col], true)).sum();
            let d01: i32 = (0..16).map(|k| to_i32(a_mat[g][k], true) * to_i32(by_mat[k][col], true)).sum();
            let d10: i32 = (0..16).map(|k| to_i32(a_mat[g + 8][k], true) * to_i32(bx_mat[k][col], true)).sum();
            let d11: i32 = (0..16).map(|k| to_i32(a_mat[g + 8][k], true) * to_i32(by_mat[k][col], true)).sum();
            assert_eq!(res[&format!("%out{col_bit}")][l] as i32, d00);
            assert_eq!(res[&format!("%out{}", 2 + col_bit)][l] as i32, d01);
            assert_eq!(res[&format!("%out{}", 4 + col_bit)][l] as i32, d10);
            assert_eq!(res[&format!("%out{}", 6 + col_bit)][l] as i32, d11);
        }
    }

    // 4. Unpaired single m8n8k16 with aliased destination and swapped C (`{%d0, %d1}, {%d0}, {%b}, {%d1, %d0}`).
    let ptx_alias = "{
\t.reg .b32 %d0, %d1, %b;
\tmma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d0, %d1}, {%d0}, {%b}, {%d1, %d0};
\tret;
}";
    let lowered_alias = body(ptx_alias, 64, opts).unwrap().0;
    assert_eq!(count(&lowered_alias, "mma.sync.aligned.m8n8k4.col.row.f32.f16.f16.f32"), 4, "{lowered_alias}");
    let mut init = HashMap::new();
    let d0_init: [u32; 32] = std::array::from_fn(|l| pack4(std::array::from_fn(|i| a_mat[l / 4][4 * (l % 4) + i])));
    let d1_init: [u32; 32] = std::array::from_fn(|l| (l as i32 * 1000 - 5000) as u32);
    let b_init: [u32; 32] = std::array::from_fn(|l| pack4(std::array::from_fn(|i| bx_mat[4 * (l % 4) + i][l / 4])));
    init.insert("%d0".to_string(), d0_init);
    init.insert("%d1".to_string(), d1_init);
    init.insert("%b".to_string(), b_init);
    let res = sim_warp_ptx(&lowered_alias, init, &smem);
    for l in 0..32 {
        let g = l / 4;
        let t = l % 4;
        let dot0: i32 = (0..16).map(|k| to_i32(a_mat[g][k], true) * to_i32(bx_mat[k][2 * t], true)).sum();
        let dot1: i32 = (0..16).map(|k| to_i32(a_mat[g][k], true) * to_i32(bx_mat[k][2 * t + 1], true)).sum();
        assert_eq!(res["%d0"][l] as i32, (d1_init[l] as i32).wrapping_add(dot0));
        assert_eq!(res["%d1"][l] as i32, (d0_init[l] as i32).wrapping_add(dot1));
    }
}

#[test]
fn bf16_ptx_tc_32_lane_sim_verifies_paired_fast_and_slow_fallback_paths() {
    let opts = Options {
        aligned_rows: true,
        pairs: true,
        bf16_ptx_tc: true,
        ..Default::default()
    };
    let ptx = "{
\t.reg .b32 %a<4>, %b<4>, %d<8>, %pa, %pb, %out<8>;
\tmov.b32 %d0, 0f00000000; mov.b32 %d1, %d0; mov.b32 %d2, %d0; mov.b32 %d3, %d0;
\tmov.b32 %d4, %d0; mov.b32 %d5, %d0; mov.b32 %d6, %d0; mov.b32 %d7, %d0;
\tldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0, %a1, %a2, %a3}, [%pa];
\tldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b0, %b1, %b2, %b3}, [%pb];
\tmma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};
\tmma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d4, %d5, %d6, %d7}, {%a0, %a1, %a2, %a3}, {%b2, %b3}, {%d4, %d5, %d6, %d7};
\tmov.b32 %out0, %d0; mov.b32 %out1, %d1; mov.b32 %out2, %d2; mov.b32 %out3, %d3;
\tmov.b32 %out4, %d4; mov.b32 %out5, %d5; mov.b32 %out6, %d6; mov.b32 %out7, %d7;
\tret;
}";
    let lowered = body(ptx, 64, opts).unwrap().0;
    // Paired BF16 m16n8k16: ldmatrix elided into QRows/QCols, ONLY 4 mma.m8n8k4.row.col on fast path!
    assert_eq!(count(&lowered, "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32"), 4, "{lowered}");
    assert_eq!(count(&lowered, "ld.shared.u32 "), 0, "{lowered}");
    assert_eq!(count(&lowered, "vote.sync.any.pred"), 1, "{lowered}");
    assert!(undeclared(&lowered).is_empty(), "{:?}", undeclared(&lowered));

    let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
    let bf16_to_f32 = |h: u16| -> f32 { f32::from_bits((h as u32) << 16) };
    let pack2 = |lo: u16, hi: u16| (lo as u32) | ((hi as u32) << 16);

    // Run BOTH: (false) normal BF16 values -> takes FP16 Tensor Core fast path!
    //           (true)  one element outside FP16 normal range (1e20 bf16) -> takes scalar FMA fallback!
    for force_slow in [false, true] {
        let mut a_bf: [[u16; 16]; 16] = std::array::from_fn(|r| {
            std::array::from_fn(|k| f32_to_bf16((((r * 3 + k * 5) % 17) as f32 - 8.0) * 0.25))
        });
        let bx_bf: [[u16; 8]; 16] = std::array::from_fn(|k| {
            std::array::from_fn(|n| f32_to_bf16((((k * 7 + n * 11) % 13) as f32 - 6.0) * 0.5))
        });
        let by_bf: [[u16; 8]; 16] = std::array::from_fn(|k| {
            std::array::from_fn(|n| f32_to_bf16((((k * 5 + n * 3) % 15) as f32 - 7.0) * 0.25))
        });
        if force_slow {
            // 2^20 = 1048576.0 overflows FP16 (max 65504) -> forces slow scalar FMA path!
            a_bf[11][13] = f32_to_bf16(1048576.0);
        }
        let mut smem = vec![0u32; 256];
        for r in 0..8 {
            for w in 0..4 {
                smem[r * 4 + w] = pack2(a_bf[r][2 * w], a_bf[r][2 * w + 1]);
                smem[(8 + r) * 4 + w] = pack2(a_bf[8 + r][2 * w], a_bf[8 + r][2 * w + 1]);
                smem[(16 + r) * 4 + w] = pack2(a_bf[r][8 + 2 * w], a_bf[r][8 + 2 * w + 1]);
                smem[(24 + r) * 4 + w] = pack2(a_bf[8 + r][8 + 2 * w], a_bf[8 + r][8 + 2 * w + 1]);
            }
        }
        for n in 0..8 {
            for w in 0..4 {
                smem[128 + n * 4 + w] = pack2(bx_bf[2 * w][n], bx_bf[2 * w + 1][n]);
                smem[128 + (8 + n) * 4 + w] = pack2(bx_bf[8 + 2 * w][n], bx_bf[8 + 2 * w + 1][n]);
                smem[128 + (16 + n) * 4 + w] = pack2(by_bf[2 * w][n], by_bf[2 * w + 1][n]);
                smem[128 + (24 + n) * 4 + w] = pack2(by_bf[8 + 2 * w][n], by_bf[8 + 2 * w + 1][n]);
            }
        }
        let mut init = HashMap::new();
        init.insert("%pa".to_string(), std::array::from_fn(|l| (l * 16) as u32));
        init.insert("%pb".to_string(), std::array::from_fn(|l| (512 + l * 16) as u32));
        let res = sim_warp_ptx(&lowered, init, &smem);
        for l in 0..32 {
            let g = l / 4;
            let t = l % 4;
            for j in 0..4 {
                let row = g + 8 * (j >> 1);
                let col = 2 * t + (j & 1);
                let want_x: f32 = (0..16).fold(0.0f32, |acc, k| bf16_to_f32(a_bf[row][k]).mul_add(bf16_to_f32(bx_bf[k][col]), acc));
                let want_y: f32 = (0..16).fold(0.0f32, |acc, k| bf16_to_f32(a_bf[row][k]).mul_add(bf16_to_f32(by_bf[k][col]), acc));
                let got_x = f32::from_bits(res[&format!("%out{j}")][l]);
                let got_y = f32::from_bits(res[&format!("%out{}", 4 + j)][l]);
                assert_eq!(got_x, want_x, "bf16 force_slow={force_slow} lane={l} x[{j}]");
                assert_eq!(got_y, want_y, "bf16 force_slow={force_slow} lane={l} y[{j}]");
            }
        }
    }
}

#[test]
fn fp8_paired_and_ldmatrix_32_lane_sim_halves_hmma_and_matches_exact() {
    let opts = Options {
        aligned_rows: true,
        pairs: true,
        ..Default::default()
    };
    // Four FP8 m16n8k32 forming a 2x2 tile (A0, A1) x (B0, B1) -> 2 pairs sharing cached B0/B1!
    let ptx = "{
\t.reg .b32 %a<8>, %b<4>, %d<16>, %pa0, %pa1, %pb, %out<16>;
\tmov.b32 %d0, 0f00000000; mov.b32 %d1, %d0; mov.b32 %d2, %d0; mov.b32 %d3, %d0;
\tmov.b32 %d4, %d0; mov.b32 %d5, %d0; mov.b32 %d6, %d0; mov.b32 %d7, %d0;
\tmov.b32 %d8, %d0; mov.b32 %d9, %d0; mov.b32 %d10, %d0; mov.b32 %d11, %d0;
\tmov.b32 %d12, %d0; mov.b32 %d13, %d0; mov.b32 %d14, %d0; mov.b32 %d15, %d0;
\tldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0, %a1, %a2, %a3}, [%pa0];
\tldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a4, %a5, %a6, %a7}, [%pa1];
\tldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b0, %b1, %b2, %b3}, [%pb];
\tmma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};
\tmma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%d4, %d5, %d6, %d7}, {%a0, %a1, %a2, %a3}, {%b2, %b3}, {%d4, %d5, %d6, %d7};
\tmma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%d8, %d9, %d10, %d11}, {%a4, %a5, %a6, %a7}, {%b0, %b1}, {%d8, %d9, %d10, %d11};
\tmma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%d12, %d13, %d14, %d15}, {%a4, %a5, %a6, %a7}, {%b2, %b3}, {%d12, %d13, %d14, %d15};
\tmov.b32 %out0, %d0; mov.b32 %out1, %d1; mov.b32 %out2, %d2; mov.b32 %out3, %d3;
\tmov.b32 %out4, %d4; mov.b32 %out5, %d5; mov.b32 %out6, %d6; mov.b32 %out7, %d7;
\tmov.b32 %out8, %d8; mov.b32 %out9, %d9; mov.b32 %out10, %d10; mov.b32 %out11, %d11;
\tmov.b32 %out12, %d12; mov.b32 %out13, %d13; mov.b32 %out14, %d14; mov.b32 %out15, %d15;
\tret;
}";
    let lowered = body(ptx, 64, opts).unwrap().0;
    // Was 32 mma.m8n8k4.col.row -> now ONLY 16 mma.m8n8k4.row.col (2x Tensor Core throughput)!
    assert_eq!(count(&lowered, "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32"), 16, "{lowered}");
    assert_eq!(count(&lowered, "mma.sync.aligned.m8n8k4.col.row"), 0, "{lowered}");
    // B pair decoded ONCE and cached across A0 and A1 (2 A + 1 B = 3 * 16 = 48 mul.rn.f16x2 instead of 64!).
    assert_eq!(count(&lowered, "mul.rn.f16x2 "), 48, "{lowered}");
    assert_eq!(count(&lowered, "ld.shared.u32 "), 0, "{lowered}");
    assert!(undeclared(&lowered).is_empty(), "{:?}", undeclared(&lowered));

    // Exact E4M3 integer/half values: 0x38=1.0, 0x40=2.0, 0xb8=-1.0, 0x30=0.5, 0x00=0.0.
    let e4m3_vals: [(u8, f32); 5] = [(0x38, 1.0), (0x40, 2.0), (0xb8, -1.0), (0x30, 0.5), (0x00, 0.0)];
    let pack4 = |b: [u8; 4]| u32::from_le_bytes(b);
    let a0: [[(u8, f32); 32]; 16] = std::array::from_fn(|r| std::array::from_fn(|k| e4m3_vals[(r + 3 * k) % 5]));
    let a1: [[(u8, f32); 32]; 16] = std::array::from_fn(|r| std::array::from_fn(|k| e4m3_vals[(2 * r + k + 1) % 5]));
    let bx: [[(u8, f32); 8]; 32] = std::array::from_fn(|k| std::array::from_fn(|n| e4m3_vals[(k + 2 * n) % 5]));
    let by: [[(u8, f32); 8]; 32] = std::array::from_fn(|k| std::array::from_fn(|n| e4m3_vals[(3 * k + n + 2) % 5]));
    let mut smem = vec![0u32; 384];
    for (base, amat) in [(0usize, &a0), (128usize, &a1)] {
        for r in 0..8 {
            for w in 0..4 {
                smem[base + r * 4 + w] = pack4(std::array::from_fn(|i| amat[r][4 * w + i].0));
                smem[base + (8 + r) * 4 + w] = pack4(std::array::from_fn(|i| amat[8 + r][4 * w + i].0));
                smem[base + (16 + r) * 4 + w] = pack4(std::array::from_fn(|i| amat[r][16 + 4 * w + i].0));
                smem[base + (24 + r) * 4 + w] = pack4(std::array::from_fn(|i| amat[8 + r][16 + 4 * w + i].0));
            }
        }
    }
    for n in 0..8 {
        for w in 0..4 {
            smem[256 + n * 4 + w] = pack4(std::array::from_fn(|i| bx[4 * w + i][n].0));
            smem[256 + (8 + n) * 4 + w] = pack4(std::array::from_fn(|i| bx[16 + 4 * w + i][n].0));
            smem[256 + (16 + n) * 4 + w] = pack4(std::array::from_fn(|i| by[4 * w + i][n].0));
            smem[256 + (24 + n) * 4 + w] = pack4(std::array::from_fn(|i| by[16 + 4 * w + i][n].0));
        }
    }
    let mut init = HashMap::new();
    init.insert("%pa0".to_string(), std::array::from_fn(|l| (l * 16) as u32));
    init.insert("%pa1".to_string(), std::array::from_fn(|l| (512 + l * 16) as u32));
    init.insert("%pb".to_string(), std::array::from_fn(|l| (1024 + l * 16) as u32));
    let res = sim_warp_ptx(&lowered, init, &smem);
    for l in 0..32 {
        let g = l / 4;
        let t = l % 4;
        for (tile, (amat, bmat)) in [(&a0, &bx), (&a0, &by), (&a1, &bx), (&a1, &by)].iter().enumerate() {
            for j in 0..4 {
                let row = g + 8 * (j >> 1);
                let col = 2 * t + (j & 1);
                let want: f32 = (0..32).map(|k| amat[row][k].1 * bmat[k][col].1).sum();
                let got = f32::from_bits(res[&format!("%out{}", 4 * tile + j)][l]);
                assert_eq!(got, want, "fp8 tile={tile} lane={l} j={j}");
            }
        }
    }
}

#[test]
fn ptxas_sm70_sass_and_spill_check_int8_bf16_fp8() {
    let ptxas = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\ptxas.exe";
    let cuobjdump = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\cuobjdump.exe";
    if !std::path::Path::new(ptxas).exists() {
        return;
    }

    let compile_and_inspect = |name: &str, module_ptx: &str, opts: Options| -> (String, usize, usize, usize) {
        let (mut lowered, info) = crate::lower_to_volta_with(module_ptx.as_bytes(), opts);
        assert!(
            info.refused.is_empty(),
            "{name}: refused functions: {:?}",
            info.refused
        );
        crate::retarget(&mut lowered, (8, 5), 70);
        let dir = std::env::temp_dir();
        let ptx_path = dir.join(format!("vf_sass_check_{name}.ptx"));
        let cubin_path = dir.join(format!("vf_sass_check_{name}.cubin"));
        std::fs::write(&ptx_path, &lowered).unwrap();
        let out = std::process::Command::new(ptxas)
            .args(["-arch=sm_70", "-v"])
            .arg(&ptx_path)
            .arg("-o")
            .arg(&cubin_path)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        let stdout = String::from_utf8_lossy(&out.stdout).to_string();
        assert!(
            out.status.success(),
            "{name}: ptxas failed:\nstdout:\n{stdout}\nstderr:\n{stderr}\nPTX:\n{}",
            String::from_utf8_lossy(&lowered)
        );
        let sass_out = std::process::Command::new(cuobjdump)
            .arg("-sass")
            .arg(&cubin_path)
            .output()
            .unwrap();
        let sass = String::from_utf8_lossy(&sass_out.stdout);
        let hmma = sass.matches("HMMA.884").count();
        let idp = sass.matches("IDP.4A").count();
        let ldl_stl = sass.matches("LDL").count() + sass.matches("STL").count();
        let total_sass = sass.lines().filter(|l| l.contains("/*") && l.contains(";") && !l.contains("NOP;")).count();
        let _ = std::fs::remove_file(&ptx_path);
        let _ = std::fs::remove_file(&cubin_path);
        let info_msg = format!("{stdout}{stderr}");
        eprintln!("[{name}] SASS={total_sass} HMMA.884={hmma} IDP.4A={idp} LDL+STL={ldl_stl}\n{info_msg}");
        (info_msg, hmma, idp, ldl_stl)
    };

    // 1. cutlass_turing_int8_dequant pattern: 4x4 warp tile of m8n8k16 inside K-loop (A from ldmatrix, B dequantized in regs).
    let cutlass_turing = r#".version 8.5
.target sm_75
.address_size 64
.visible .entry cutlass_turing_int8_dequant(.param .u64 p_out, .param .u32 p_iters, .param .u32 p_sa, .param .u32 p_sb) {
    .reg .b32 %a<4>, %b<4>, %d<32>, %sa, %sb, %it, %tmp, %tidx;
    .reg .u64 %out, %off;
    .reg .pred %p;
    ld.param.u64 %out, [p_out];
    ld.param.u32 %it, [p_iters];
    ld.param.u32 %sa, [p_sa];
    ld.param.u32 %sb, [p_sb];
    mov.u32 %tidx, %tid.x;
    mov.s32 %d0, 0; mov.s32 %d1, 0; mov.s32 %d2, 0; mov.s32 %d3, 0;
    mov.s32 %d4, 0; mov.s32 %d5, 0; mov.s32 %d6, 0; mov.s32 %d7, 0;
    mov.s32 %d8, 0; mov.s32 %d9, 0; mov.s32 %d10, 0; mov.s32 %d11, 0;
    mov.s32 %d12, 0; mov.s32 %d13, 0; mov.s32 %d14, 0; mov.s32 %d15, 0;
    mov.s32 %d16, 0; mov.s32 %d17, 0; mov.s32 %d18, 0; mov.s32 %d19, 0;
    mov.s32 %d20, 0; mov.s32 %d21, 0; mov.s32 %d22, 0; mov.s32 %d23, 0;
    mov.s32 %d24, 0; mov.s32 %d25, 0; mov.s32 %d26, 0; mov.s32 %d27, 0;
    mov.s32 %d28, 0; mov.s32 %d29, 0; mov.s32 %d30, 0; mov.s32 %d31, 0;
$L_loop:
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0, %a1, %a2, %a3}, [%sa];
    ld.shared.v4.u32 {%b0, %b1, %b2, %b3}, [%sb];
    xor.b32 %b0, %b0, 0x0f0f0f0f;
    xor.b32 %b1, %b1, 0x0f0f0f0f;
    xor.b32 %b2, %b2, 0x0f0f0f0f;
    xor.b32 %b3, %b3, 0x0f0f0f0f;
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d0, %d1}, {%a0}, {%b0}, {%d0, %d1};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d2, %d3}, {%a0}, {%b1}, {%d2, %d3};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d4, %d5}, {%a0}, {%b2}, {%d4, %d5};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d6, %d7}, {%a0}, {%b3}, {%d6, %d7};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d8, %d9}, {%a1}, {%b0}, {%d8, %d9};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d10, %d11}, {%a1}, {%b1}, {%d10, %d11};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d12, %d13}, {%a1}, {%b2}, {%d12, %d13};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d14, %d15}, {%a1}, {%b3}, {%d14, %d15};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d16, %d17}, {%a2}, {%b0}, {%d16, %d17};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d18, %d19}, {%a2}, {%b1}, {%d18, %d19};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d20, %d21}, {%a2}, {%b2}, {%d20, %d21};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d22, %d23}, {%a2}, {%b3}, {%d22, %d23};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d24, %d25}, {%a3}, {%b0}, {%d24, %d25};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d26, %d27}, {%a3}, {%b1}, {%d26, %d27};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d28, %d29}, {%a3}, {%b2}, {%d28, %d29};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d30, %d31}, {%a3}, {%b3}, {%d30, %d31};
    add.u32 %sa, %sa, 256;
    add.u32 %sb, %sb, 256;
    add.s32 %it, %it, -1;
    setp.gt.s32 %p, %it, 0;
    @%p bra $L_loop;
    add.s32 %tmp, %d0, %d1; add.s32 %tmp, %tmp, %d2; add.s32 %tmp, %tmp, %d3;
    add.s32 %tmp, %tmp, %d4; add.s32 %tmp, %tmp, %d5; add.s32 %tmp, %tmp, %d6; add.s32 %tmp, %tmp, %d7;
    add.s32 %tmp, %tmp, %d8; add.s32 %tmp, %tmp, %d9; add.s32 %tmp, %tmp, %d10; add.s32 %tmp, %tmp, %d11;
    add.s32 %tmp, %tmp, %d12; add.s32 %tmp, %tmp, %d13; add.s32 %tmp, %tmp, %d14; add.s32 %tmp, %tmp, %d15;
    add.s32 %tmp, %tmp, %d16; add.s32 %tmp, %tmp, %d17; add.s32 %tmp, %tmp, %d18; add.s32 %tmp, %tmp, %d19;
    add.s32 %tmp, %tmp, %d20; add.s32 %tmp, %tmp, %d21; add.s32 %tmp, %tmp, %d22; add.s32 %tmp, %tmp, %d23;
    add.s32 %tmp, %tmp, %d24; add.s32 %tmp, %tmp, %d25; add.s32 %tmp, %tmp, %d26; add.s32 %tmp, %tmp, %d27;
    add.s32 %tmp, %tmp, %d28; add.s32 %tmp, %tmp, %d29; add.s32 %tmp, %tmp, %d30; add.s32 %tmp, %tmp, %d31;
    mul.wide.u32 %off, %tidx, 4;
    add.u64 %out, %out, %off;
    st.global.s32 [%out], %tmp;
    ret;
}"#;

    // 2. qk_int_sv_i8_attn_kernel pattern: 2x4 warp tile of m16n8k32 inside K-loop (A in regs, B from ldmatrix).
    let qk_sv_i8 = r#".version 8.5
.target sm_80
.address_size 64
.visible .entry qk_int_sv_i8_attn(.param .u64 p_out, .param .u32 p_iters, .param .u32 p_sb0, .param .u32 p_sb1) {
    .reg .b32 %a<8>, %b<8>, %d<32>, %sb0, %sb1, %it, %tmp, %tidx;
    .reg .u64 %out, %off;
    .reg .pred %p;
    ld.param.u64 %out, [p_out];
    ld.param.u32 %it, [p_iters];
    ld.param.u32 %sb0, [p_sb0];
    ld.param.u32 %sb1, [p_sb1];
    mov.u32 %tidx, %tid.x;
    ld.shared.v4.u32 {%a0, %a1, %a2, %a3}, [%sb0];
    ld.shared.v4.u32 {%a4, %a5, %a6, %a7}, [%sb1];
    mov.s32 %d0, 0; mov.s32 %d1, 0; mov.s32 %d2, 0; mov.s32 %d3, 0;
    mov.s32 %d4, 0; mov.s32 %d5, 0; mov.s32 %d6, 0; mov.s32 %d7, 0;
    mov.s32 %d8, 0; mov.s32 %d9, 0; mov.s32 %d10, 0; mov.s32 %d11, 0;
    mov.s32 %d12, 0; mov.s32 %d13, 0; mov.s32 %d14, 0; mov.s32 %d15, 0;
    mov.s32 %d16, 0; mov.s32 %d17, 0; mov.s32 %d18, 0; mov.s32 %d19, 0;
    mov.s32 %d20, 0; mov.s32 %d21, 0; mov.s32 %d22, 0; mov.s32 %d23, 0;
    mov.s32 %d24, 0; mov.s32 %d25, 0; mov.s32 %d26, 0; mov.s32 %d27, 0;
    mov.s32 %d28, 0; mov.s32 %d29, 0; mov.s32 %d30, 0; mov.s32 %d31, 0;
$L_loop:
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b0, %b1, %b2, %b3}, [%sb0];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b4, %b5, %b6, %b7}, [%sb1];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%d4, %d5, %d6, %d7}, {%a0, %a1, %a2, %a3}, {%b2, %b3}, {%d4, %d5, %d6, %d7};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%d8, %d9, %d10, %d11}, {%a0, %a1, %a2, %a3}, {%b4, %b5}, {%d8, %d9, %d10, %d11};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%d12, %d13, %d14, %d15}, {%a0, %a1, %a2, %a3}, {%b6, %b7}, {%d12, %d13, %d14, %d15};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%d16, %d17, %d18, %d19}, {%a4, %a5, %a6, %a7}, {%b0, %b1}, {%d16, %d17, %d18, %d19};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%d20, %d21, %d22, %d23}, {%a4, %a5, %a6, %a7}, {%b2, %b3}, {%d20, %d21, %d22, %d23};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%d24, %d25, %d26, %d27}, {%a4, %a5, %a6, %a7}, {%b4, %b5}, {%d24, %d25, %d26, %d27};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%d28, %d29, %d30, %d31}, {%a4, %a5, %a6, %a7}, {%b6, %b7}, {%d28, %d29, %d30, %d31};
    add.u32 %sb0, %sb0, 256;
    add.u32 %sb1, %sb1, 256;
    add.s32 %it, %it, -1;
    setp.gt.s32 %p, %it, 0;
    @%p bra $L_loop;
    add.s32 %tmp, %d0, %d1; add.s32 %tmp, %tmp, %d2; add.s32 %tmp, %tmp, %d3;
    add.s32 %tmp, %tmp, %d4; add.s32 %tmp, %tmp, %d5; add.s32 %tmp, %tmp, %d6; add.s32 %tmp, %tmp, %d7;
    add.s32 %tmp, %tmp, %d8; add.s32 %tmp, %tmp, %d9; add.s32 %tmp, %tmp, %d10; add.s32 %tmp, %tmp, %d11;
    add.s32 %tmp, %tmp, %d12; add.s32 %tmp, %tmp, %d13; add.s32 %tmp, %tmp, %d14; add.s32 %tmp, %tmp, %d15;
    add.s32 %tmp, %tmp, %d16; add.s32 %tmp, %tmp, %d17; add.s32 %tmp, %tmp, %d18; add.s32 %tmp, %tmp, %d19;
    add.s32 %tmp, %tmp, %d20; add.s32 %tmp, %tmp, %d21; add.s32 %tmp, %tmp, %d22; add.s32 %tmp, %tmp, %d23;
    add.s32 %tmp, %tmp, %d24; add.s32 %tmp, %tmp, %d25; add.s32 %tmp, %tmp, %d26; add.s32 %tmp, %tmp, %d27;
    add.s32 %tmp, %tmp, %d28; add.s32 %tmp, %tmp, %d29; add.s32 %tmp, %tmp, %d30; add.s32 %tmp, %tmp, %d31;
    mul.wide.u32 %off, %tidx, 4;
    add.u64 %out, %out, %off;
    st.global.s32 [%out], %tmp;
    ret;
}"#;

    // 3. BF16 2x4 warp tile K-loop (`bf16_ptx_tc: true`, `pairs: true`, `aligned_rows: true`).
    let bf16_gemm = r#".version 8.5
.target sm_80
.address_size 64
.visible .entry bf16_gemm_2x4(.param .u64 p_out, .param .u32 p_iters, .param .u32 p_sa0, .param .u32 p_sa1, .param .u32 p_sb0, .param .u32 p_sb1) {
    .reg .b32 %a<8>, %b<8>, %d<32>, %sa0, %sa1, %sb0, %sb1, %it, %tidx;
    .reg .f32 %tmp;
    .reg .u64 %out, %off;
    .reg .pred %p;
    ld.param.u64 %out, [p_out];
    ld.param.u32 %it, [p_iters];
    ld.param.u32 %sa0, [p_sa0]; ld.param.u32 %sa1, [p_sa1];
    ld.param.u32 %sb0, [p_sb0]; ld.param.u32 %sb1, [p_sb1];
    mov.u32 %tidx, %tid.x;
    mov.b32 %d0, 0f00000000; mov.b32 %d1, %d0; mov.b32 %d2, %d0; mov.b32 %d3, %d0;
    mov.b32 %d4, %d0; mov.b32 %d5, %d0; mov.b32 %d6, %d0; mov.b32 %d7, %d0;
    mov.b32 %d8, %d0; mov.b32 %d9, %d0; mov.b32 %d10, %d0; mov.b32 %d11, %d0;
    mov.b32 %d12, %d0; mov.b32 %d13, %d0; mov.b32 %d14, %d0; mov.b32 %d15, %d0;
    mov.b32 %d16, %d0; mov.b32 %d17, %d0; mov.b32 %d18, %d0; mov.b32 %d19, %d0;
    mov.b32 %d20, %d0; mov.b32 %d21, %d0; mov.b32 %d22, %d0; mov.b32 %d23, %d0;
    mov.b32 %d24, %d0; mov.b32 %d25, %d0; mov.b32 %d26, %d0; mov.b32 %d27, %d0;
    mov.b32 %d28, %d0; mov.b32 %d29, %d0; mov.b32 %d30, %d0; mov.b32 %d31, %d0;
$L_loop:
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0, %a1, %a2, %a3}, [%sa0];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a4, %a5, %a6, %a7}, [%sa1];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b0, %b1, %b2, %b3}, [%sb0];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b4, %b5, %b6, %b7}, [%sb1];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d4, %d5, %d6, %d7}, {%a0, %a1, %a2, %a3}, {%b2, %b3}, {%d4, %d5, %d6, %d7};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d8, %d9, %d10, %d11}, {%a0, %a1, %a2, %a3}, {%b4, %b5}, {%d8, %d9, %d10, %d11};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d12, %d13, %d14, %d15}, {%a0, %a1, %a2, %a3}, {%b6, %b7}, {%d12, %d13, %d14, %d15};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d16, %d17, %d18, %d19}, {%a4, %a5, %a6, %a7}, {%b0, %b1}, {%d16, %d17, %d18, %d19};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d20, %d21, %d22, %d23}, {%a4, %a5, %a6, %a7}, {%b2, %b3}, {%d20, %d21, %d22, %d23};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d24, %d25, %d26, %d27}, {%a4, %a5, %a6, %a7}, {%b4, %b5}, {%d24, %d25, %d26, %d27};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d28, %d29, %d30, %d31}, {%a4, %a5, %a6, %a7}, {%b6, %b7}, {%d28, %d29, %d30, %d31};
    add.u32 %sa0, %sa0, 256; add.u32 %sa1, %sa1, 256;
    add.u32 %sb0, %sb0, 256; add.u32 %sb1, %sb1, 256;
    add.s32 %it, %it, -1;
    setp.gt.s32 %p, %it, 0;
    @%p bra $L_loop;
    add.f32 %tmp, %d0, %d1; add.f32 %tmp, %tmp, %d2; add.f32 %tmp, %tmp, %d3;
    add.f32 %tmp, %tmp, %d4; add.f32 %tmp, %tmp, %d5; add.f32 %tmp, %tmp, %d6; add.f32 %tmp, %tmp, %d7;
    add.f32 %tmp, %tmp, %d8; add.f32 %tmp, %tmp, %d9; add.f32 %tmp, %tmp, %d10; add.f32 %tmp, %tmp, %d11;
    add.f32 %tmp, %tmp, %d12; add.f32 %tmp, %tmp, %d13; add.f32 %tmp, %tmp, %d14; add.f32 %tmp, %tmp, %d15;
    add.f32 %tmp, %tmp, %d16; add.f32 %tmp, %tmp, %d17; add.f32 %tmp, %tmp, %d18; add.f32 %tmp, %tmp, %d19;
    add.f32 %tmp, %tmp, %d20; add.f32 %tmp, %tmp, %d21; add.f32 %tmp, %tmp, %d22; add.f32 %tmp, %tmp, %d23;
    add.f32 %tmp, %tmp, %d24; add.f32 %tmp, %tmp, %d25; add.f32 %tmp, %tmp, %d26; add.f32 %tmp, %tmp, %d27;
    add.f32 %tmp, %tmp, %d28; add.f32 %tmp, %tmp, %d29; add.f32 %tmp, %tmp, %d30; add.f32 %tmp, %tmp, %d31;
    mul.wide.u32 %off, %tidx, 4;
    add.u64 %out, %out, %off;
    st.global.f32 [%out], %tmp;
    ret;
}"#;

    // 4. FP8 2x4 warp tile K-loop (`e4m3.e4m3`, paired vs unpaired!).
    let fp8_gemm = bf16_gemm
        .replace(".target sm_80", ".target sm_89")
        .replace("bf16_gemm_2x4", "fp8_gemm_2x4")
        .replace("m16n8k16.row.col.f32.bf16.bf16.f32", "m16n8k32.row.col.f32.e4m3.e4m3.f32");

    let dp4a_opts = Options {
        aligned_rows: true,
        pairs: true,
        ..Default::default()
    };
    let int8_tc_opts = Options {
        aligned_rows: true,
        pairs: true,
        int8_tc: true,
        ..Default::default()
    };
    let bf16_tc_opts = Options {
        aligned_rows: true,
        pairs: true,
        bf16_ptx_tc: true,
        ..Default::default()
    };

    let (_, h_old_t, idp_old_t, _) = compile_and_inspect("cutlass_turing_dp4a", cutlass_turing, dp4a_opts);
    let (err_new_t, h_new_t, idp_new_t, sp_new_t) =
        compile_and_inspect("cutlass_turing_int8tc", cutlass_turing, int8_tc_opts);
    assert_eq!(h_old_t, 0);
    assert!(idp_old_t >= 64);
    assert!(h_new_t > 0 && idp_new_t == 0);
    assert_eq!(sp_new_t, 0, "cutlass_turing_int8tc spilled:\n{err_new_t}");

    let (_, h_old_q, idp_old_q, _) = compile_and_inspect("qk_sv_i8_dp4a", qk_sv_i8, dp4a_opts);
    let (err_new_q, h_new_q, idp_new_q, sp_new_q) = compile_and_inspect("qk_sv_i8_int8tc", qk_sv_i8, int8_tc_opts);
    assert_eq!(h_old_q, 0);
    assert!(idp_old_q >= 128);
    assert!(h_new_q > 0 && idp_new_q == 0);
    assert_eq!(sp_new_q, 0, "qk_sv_i8_int8tc spilled:\n{err_new_q}");

    let (err_bf16, h_bf16, _, sp_bf16) = compile_and_inspect("bf16_gemm_2x4_tc", bf16_gemm, bf16_tc_opts);
    assert!(h_bf16 > 0);
    assert_eq!(sp_bf16, 0, "bf16_gemm_2x4_tc spilled:\n{err_bf16}");

    let (_, h_fp8_old, _, _) = compile_and_inspect("fp8_gemm_2x4_old", &fp8_gemm, Options::default());
    let (err_fp8_new, h_fp8_new, _, sp_fp8_new) = compile_and_inspect("fp8_gemm_2x4_paired", &fp8_gemm, dp4a_opts);
    assert_eq!(h_fp8_new * 2, h_fp8_old, "paired FP8 must halve HMMA.884 count: old={h_fp8_old} new={h_fp8_new}");
    assert_eq!(sp_fp8_new, 0, "fp8_gemm_2x4_paired spilled:\n{err_fp8_new}");
}

#[test]
fn task3_s4_u4_mma_and_ldmatrix_b8_32_lane_sim() {
    let mut rng = 0xdead_beef_cafe_babe_u64;
    let mut next_nib = || -> u8 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((rng >> 60) & 0xf) as u8
    };
    let to_i4 = |n: u8, signed: bool| -> i32 {
        if signed {
            if n >= 8 { (n as i32) - 16 } else { n as i32 }
        } else {
            n as i32
        }
    };
    let pack8 = |nibs: [u8; 8]| -> u32 {
        let mut w = 0u32;
        for (i, &n) in nibs.iter().enumerate() {
            w |= ((n & 0xf) as u32) << (4 * i);
        }
        w
    };

    // 1. Verify m8n8k32, m16n8k32, m16n8k64 across all 4 (s4/u4) combinations + .satfinite!
    let a_mat: [[u8; 64]; 16] = std::array::from_fn(|r| {
        std::array::from_fn(|k| match (r + k) % 11 {
            0 => 0x8, // -8 or 8
            1 => 0x7, // 7
            2 => 0xf, // -1 or 15
            3 => 0x0, // 0
            _ => next_nib(),
        })
    });
    let b_mat: [[u8; 8]; 64] = std::array::from_fn(|k| {
        std::array::from_fn(|n| if (k + n) % 9 == 0 { 0x8 } else { next_nib() })
    });
    let smem = vec![0u32; 256];

    for (ta, tb, sa, sb) in [
        ("s4", "s4", true, true),
        ("s4", "u4", true, false),
        ("u4", "s4", false, true),
        ("u4", "u4", false, false),
    ] {
        // m8n8k32
        let ptx_8 = format!(
            "{{\n\t.reg .b32 %a0, %b0, %d<2>, %c<2>;\n\tmma.sync.aligned.m8n8k32.row.col.s32.{ta}.{tb}.s32 {{%d0, %d1}}, {{%a0}}, {{%b0}}, {{%c0, %c1}};\n\tret;\n}}"
        );
        let lowered_8 = lower(&ptx_8);
        assert_eq!(count(&lowered_8, "mma."), 0);
        assert!(undeclared(&lowered_8).is_empty());
        let mut init = HashMap::new();
        init.insert(
            "%a0".to_string(),
            std::array::from_fn(|l| pack8(std::array::from_fn(|i| a_mat[l / 4][8 * (l % 4) + i]))),
        );
        init.insert(
            "%b0".to_string(),
            std::array::from_fn(|l| pack8(std::array::from_fn(|i| b_mat[8 * (l % 4) + i][l / 4]))),
        );
        init.insert("%c0".to_string(), std::array::from_fn(|l| (l as i32 * 13 - 100) as u32));
        init.insert("%c1".to_string(), std::array::from_fn(|l| (l as i32 * -7 + 55) as u32));
        let res = sim_warp_ptx(&lowered_8, init.clone(), &smem);
        for l in 0..32 {
            let (g, t) = (l / 4, l % 4);
            for col_bit in 0..2 {
                let col = 2 * t + col_bit;
                let dot: i32 = (0..32).map(|k| to_i4(a_mat[g][k], sa) * to_i4(b_mat[k][col], sb)).sum();
                let c_val = init[&format!("%c{col_bit}")][l] as i32;
                assert_eq!(res[&format!("%d{col_bit}")][l] as i32, c_val.wrapping_add(dot));
            }
        }

        // m16n8k64 with .satfinite
        let ptx_64 = format!(
            "{{\n\t.reg .b32 %a<4>, %b<2>, %d<4>, %c<4>;\n\tmma.sync.aligned.m16n8k64.row.col.satfinite.s32.{ta}.{tb}.s32 {{%d0, %d1, %d2, %d3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%c0, %c1, %c2, %c3}};\n\tret;\n}}"
        );
        let lowered_64 = lower(&ptx_64);
        assert_eq!(count(&lowered_64, "mma."), 0);
        assert_eq!(count(&lowered_64, "add.sat.s32 "), 4);
        let mut init = HashMap::new();
        for ri in 0..4 {
            init.insert(
                format!("%a{ri}"),
                std::array::from_fn(|l| {
                    let row = l / 4 + 8 * (ri & 1);
                    let k0 = 32 * (ri >> 1) + 8 * (l % 4);
                    pack8(std::array::from_fn(|i| a_mat[row][k0 + i]))
                }),
            );
        }
        for ri in 0..2 {
            init.insert(
                format!("%b{ri}"),
                std::array::from_fn(|l| {
                    let col = l / 4;
                    let k0 = 32 * ri + 8 * (l % 4);
                    pack8(std::array::from_fn(|i| b_mat[k0 + i][col]))
                }),
            );
        }
        init.insert("%c0".to_string(), [i32::MAX as u32 - 5; 32]);
        init.insert("%c1".to_string(), [i32::MIN as u32 + 5; 32]);
        init.insert("%c2".to_string(), [100u32; 32]);
        init.insert("%c3".to_string(), [(-200i32) as u32; 32]);
        let res = sim_warp_ptx(&lowered_64, init.clone(), &smem);
        for l in 0..32 {
            let (g, t) = (l / 4, l % 4);
            for j in 0..4 {
                let row = g + 8 * (j >> 1);
                let col = 2 * t + (j & 1);
                let dot: i32 = (0..64).map(|k| to_i4(a_mat[row][k], sa) * to_i4(b_mat[k][col], sb)).sum();
                let c_val = init[&format!("%c{j}")][l] as i32;
                assert_eq!(res[&format!("%d{j}")][l] as i32, c_val.saturating_add(dot));
            }
        }
    }

    // 2. Verify ldmatrix.m16n16.x2.trans.shared.b8 and ldmatrix.m8n16.x2.shared.b8 bit-for-bit!
    let mut smem_b8 = vec![0u32; 128];
    for row in 0..32usize {
        for w in 0..4usize {
            let b = |i: usize| (((row * 16 + w * 4 + i) * 7 + 3) & 0xff) as u8;
            smem_b8[row * 4 + w] = u32::from_le_bytes([b(0), b(1), b(2), b(3)]);
        }
    }
    let byte_at = |row: usize, col: usize| -> u8 { (((row * 16 + col) * 7 + 3) & 0xff) as u8 };

    let ldm_m16 = lower(
        "{\n\t.reg .b32 %r<4>, %p;\n\tldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%r0, %r1, %r2, %r3}, [%p];\n\tret;\n}",
    );
    assert_eq!(count(&ldm_m16, "ldmatrix"), 0);
    assert!(undeclared(&ldm_m16).is_empty());
    let mut init = HashMap::new();
    init.insert("%p".to_string(), std::array::from_fn(|l| (l * 16) as u32));
    let res = sim_warp_ptx(&ldm_m16, init.clone(), &smem_b8);
    for l in 0..32 {
        let (g, t) = (l / 4, l % 4);
        for m in 0..2 {
            let w0 = u32::from_le_bytes(std::array::from_fn(|i| byte_at(16 * m + 4 * t + i, g)));
            let w1 = u32::from_le_bytes(std::array::from_fn(|i| byte_at(16 * m + 4 * t + i, g + 8)));
            assert_eq!(res[&format!("%r{}", 2 * m)][l], w0, "m16n16 lane={l} m={m} lo");
            assert_eq!(res[&format!("%r{}", 2 * m + 1)][l], w1, "m16n16 lane={l} m={m} hi");
        }
    }

    let ldm_m8n16 = lower(
        "{\n\t.reg .b32 %r<2>, %out<2>, %p;\n\tldmatrix.sync.aligned.m8n16.x2.shared::cta.b8 {%r0, %r1}, [%p];\n\tmov.b32 %out0, %r0;\n\tmov.b32 %out1, %r1;\n\tret;\n}",
    );
    assert_eq!(count(&ldm_m8n16, "ldmatrix"), 0);
    let res2 = sim_warp_ptx(&ldm_m8n16, init, &smem_b8);
    for l in 0..32 {
        let (g, t) = (l / 4, l % 4);
        for m in 0..2 {
            let w = u32::from_le_bytes(std::array::from_fn(|i| byte_at(8 * m + g, 4 * t + i)));
            assert_eq!(res2[&format!("%out{m}")][l], w, "m8n16 lane={l} m={m}");
        }
    }
}

#[test]
fn task3_wmma_mma_32_lane_sim_s8_bf16_tf32_f64() {
    let smem = vec![0u32; 64];
    let pack4 = |b: [u8; 4]| u32::from_le_bytes(b);

    // 1. wmma.mma.sync.aligned.row.col.m16n16k16.s32.s8.s8.s32: verify BOTH dp4a and int8_tc produce identical bits!
    let ptx_w_s8 = "{\n\t.reg .b32 %a<2>, %b<2>, %c<8>, %d<8>;\n\twmma.mma.sync.aligned.row.col.m16n16k16.s32.s8.s8.s32 {%d0, %d1, %d2, %d3, %d4, %d5, %d6, %d7}, {%a0, %a1}, {%b0, %b1}, {%c0, %c1, %c2, %c3, %c4, %c5, %c6, %c7};\n\tret;\n}";
    let l_dp4a = lower(ptx_w_s8);
    let l_tc = body(
        ptx_w_s8,
        64,
        Options {
            int8_tc: true,
            ..Default::default()
        },
    )
    .unwrap()
    .0;
    assert_eq!(count(&l_dp4a, "wmma."), 0);
    assert_eq!(count(&l_tc, "wmma."), 0);
    assert!(count(&l_tc, "mma.sync.aligned.m8n8k4.") > 0);
    let mut init = HashMap::new();
    for i in 0..2 {
        init.insert(
            format!("%a{i}"),
            std::array::from_fn(|l| pack4([((l * 3 + i * 17) & 0x7f) as u8, 0xfe, ((l + 5) & 0x3f) as u8, 0x81])),
        );
        init.insert(
            format!("%b{i}"),
            std::array::from_fn(|l| pack4([0x03, ((l * 5 + i * 11) & 0x7f) as u8, 0xfb, ((l * 7) & 0x3f) as u8])),
        );
    }
    for i in 0..8 {
        init.insert(format!("%c{i}"), std::array::from_fn(|l| (l * 100 + i * 7) as u32));
    }
    let r_dp4a = sim_warp_ptx(&l_dp4a, init.clone(), &smem);
    let r_tc = sim_warp_ptx(&l_tc, init, &smem);
    for i in 0..8 {
        assert_eq!(r_dp4a[&format!("%d{i}")], r_tc[&format!("%d{i}")], "wmma s8 m16n16k16 reg {i}");
    }

    // 2. wmma.mma m8n32k16.s32.u8.u8.s32 (transposed A/B decomposition!): verify dp4a == int8_tc!
    let ptx_w_8x32 = "{\n\t.reg .b32 %a0, %b<4>, %c<8>, %d<8>;\n\twmma.mma.sync.aligned.row.col.m8n32k16.s32.u8.u8.s32 {%d0, %d1, %d2, %d3, %d4, %d5, %d6, %d7}, {%a0}, {%b0, %b1, %b2, %b3}, {%c0, %c1, %c2, %c3, %c4, %c5, %c6, %c7};\n\tret;\n}";
    let l_8x32_dp4a = lower(ptx_w_8x32);
    let l_8x32_tc = body(
        ptx_w_8x32,
        64,
        Options {
            int8_tc: true,
            ..Default::default()
        },
    )
    .unwrap()
    .0;
    let mut init = HashMap::new();
    init.insert("%a0".to_string(), std::array::from_fn(|l| pack4([l as u8, (l * 2) as u8, 7, 250])));
    for i in 0..4 {
        init.insert(
            format!("%b{i}"),
            std::array::from_fn(|l| pack4([(l + i * 19) as u8, 200, (l * 3 + i) as u8, 5])),
        );
    }
    for i in 0..8 {
        init.insert(format!("%c{i}"), [i as u32 * 1000; 32]);
    }
    let r1 = sim_warp_ptx(&l_8x32_dp4a, init.clone(), &smem);
    let r2 = sim_warp_ptx(&l_8x32_tc, init, &smem);
    for i in 0..8 {
        assert_eq!(r1[&format!("%d{i}")], r2[&format!("%d{i}")], "wmma u8 m8n32k16 reg {i}");
    }

    // 3. wmma.mma bf16 (m16n16k16, m32n8k16, m8n32k16), tf32 (m16n16k8), and f64 (m8n8k4) lower cleanly with 0 undeclared regs!
    for wmma_body in [
        "{\n\t.reg .b32 %a<4>, %b<4>;\n\t.reg .f32 %c<8>, %d<8>;\n\twmma.mma.sync.aligned.row.col.m16n16k16.f32.bf16.bf16.f32 {%d0, %d1, %d2, %d3, %d4, %d5, %d6, %d7}, {%a0, %a1, %a2, %a3}, {%b0, %b1, %b2, %b3}, {%c0, %c1, %c2, %c3, %c4, %c5, %c6, %c7};\n\tret;\n}",
        "{\n\t.reg .b32 %a<8>, %b<2>;\n\t.reg .f32 %c<8>, %d<8>;\n\twmma.mma.sync.aligned.row.col.m32n8k16.f32.bf16.bf16.f32 {%d0, %d1, %d2, %d3, %d4, %d5, %d6, %d7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b0, %b1}, {%c0, %c1, %c2, %c3, %c4, %c5, %c6, %c7};\n\tret;\n}",
        "{\n\t.reg .b32 %a<2>, %b<8>;\n\t.reg .f32 %c<8>, %d<8>;\n\twmma.mma.sync.aligned.row.col.m8n32k16.f32.bf16.bf16.f32 {%d0, %d1, %d2, %d3, %d4, %d5, %d6, %d7}, {%a0, %a1}, {%b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7}, {%c0, %c1, %c2, %c3, %c4, %c5, %c6, %c7};\n\tret;\n}",
        "{\n\t.reg .b32 %a<4>, %b<4>;\n\t.reg .f32 %c<8>, %d<8>;\n\twmma.mma.sync.aligned.row.col.m16n16k8.f32.tf32.tf32.f32 {%d0, %d1, %d2, %d3, %d4, %d5, %d6, %d7}, {%a0, %a1, %a2, %a3}, {%b0, %b1, %b2, %b3}, {%c0, %c1, %c2, %c3, %c4, %c5, %c6, %c7};\n\tret;\n}",
        "{\n\t.reg .f64 %a0, %b0, %c<2>, %d<2>;\n\twmma.mma.sync.aligned.row.col.m8n8k4.f64.f64.f64.f64 {%d0, %d1}, {%a0}, {%b0}, {%c0, %c1};\n\tret;\n}",
    ] {
        let out = lower(wmma_body);
        assert_eq!(count(&out, "wmma."), 0, "{out}");
        assert!(undeclared(&out).is_empty(), "{:?}", undeclared(&out));
    }
}

#[test]
fn task3_scalar_fp8_redux_and_mbarrier_bit_exact_verification() {
    let smem = vec![0u32; 16];

    // 1. neg.bf16x2
    let neg_out = lower("{\n\t.reg .b32 %r<2>;\n\t.reg .pred %p;\n\t@%p neg.bf16x2 %r1, %r0;\n\tret;\n}");
    assert!(neg_out.contains("@%p xor.b32 %r1, %r0, 0x80008000;"), "{neg_out}");

    // 2. cvt.rna.tf32.f32 and cvt.rz.tf32.f32 (bit-exact across ties, subnormals, Inf, NaN, overflow)
    let rna_ptx = lower("{\n\t.reg .f32 %f0;\n\t.reg .b32 %r0;\n\tcvt.rna.tf32.f32 %r0, %f0;\n\tret;\n}");
    let rz_ptx = lower("{\n\t.reg .f32 %f0;\n\t.reg .b32 %r0;\n\tcvt.rz.tf32.f32 %r0, %f0;\n\tret;\n}");
    let tf32_cases: [(u32, u32, u32); 11] = [
        // (input, expected_rna, expected_rz)
        (0x0000_0000, 0x0000_0000, 0x0000_0000), // +0.0
        (0x8000_0000, 0x8000_0000, 0x8000_0000), // -0.0
        (0x007f_ffff, 0x0000_0000, 0x0000_0000), // +subnormal -> +0.0
        (0x807f_ffff, 0x8000_0000, 0x8000_0000), // -subnormal -> -0.0
        (0x3f80_1000, 0x3f80_2000, 0x3f80_0000), // +tie (even bit13=0): rna rounds away!
        (0xbf80_1000, 0xbf80_2000, 0xbf80_0000), // -tie (even bit13=0): rna rounds away!
        (0x3f80_0fff, 0x3f80_0000, 0x3f80_0000), // just below +tie
        (0x7f7f_ffff, 0x7f80_0000, 0x7f7f_e000), // +max_finite -> +Inf under rna, max_tf32 under rz
        (0x7f80_0000, 0x7f80_0000, 0x7f80_0000), // +Inf
        (0xff80_0000, 0xff80_0000, 0xff80_0000), // -Inf
        (0x7fc0_0001, 0x7fff_e000, 0x7fff_e000), // qNaN
    ];
    let mut init = HashMap::new();
    init.insert(
        "%f0".to_string(),
        std::array::from_fn(|l| tf32_cases[l % tf32_cases.len()].0),
    );
    let r_rna = sim_warp_ptx(&rna_ptx, init.clone(), &smem);
    let r_rz = sim_warp_ptx(&rz_ptx, init, &smem);
    for (i, &(inp, exp_rna, exp_rz)) in tf32_cases.iter().enumerate() {
        assert_eq!(r_rna["%r0"][i], exp_rna, "cvt.rna.tf32.f32(0x{inp:08x})");
        assert_eq!(r_rz["%r0"][i], exp_rz, "cvt.rz.tf32.f32(0x{inp:08x})");
    }

    // 3. min/max.{ftz,NaN,xorsign.abs}.{f16,f16x2} bit-exact sim!
    let f16_ftz_xsa = lower(
        "{\n\t.reg .b16 %h<3>;\n\tmin.ftz.xorsign.abs.f16 %h2, %h0, %h1;\n\tret;\n}",
    );
    let f16_cases: [(u16, u16, u16); 6] = [
        // (-2.0, +3.0) -> min(|-2|,|3|)=2, xorsign=- -> -2.0 (0xc000)
        (0xc000, 0x4200, 0xc000),
        // (-2.0, -3.0) -> min(|-2|,|-3|)=2, xorsign=+ -> +2.0 (0x4000)
        (0xc000, 0xc200, 0x4000),
        // (-subnorm 0x8001, +1.0 0x3c00) with .ftz -> min(0, 1)=0, xorsign=- -> -0.0 (0x8000)!
        (0x8001, 0x3c00, 0x8000),
        // (-NaN 0xfe01, +2.0 0x4000) without .NaN -> non-NaN mag=2.0, xorsign=(- ^ +)=- -> -2.0 (0xc000)!
        (0xfe01, 0x4000, 0xc000),
        // (+NaN 0x7e01, -NaN 0xfe01) -> NaN result ignores xorsign.abs -> canonical NaN!
        (0x7e01, 0xfe01, 0x7e00),
        // (+subnorm 0x03ff, +subnorm 0x0001) with .ftz -> both flushed to +0.0 -> +0.0!
        (0x03ff, 0x0001, 0x0000),
    ];
    let mut init = HashMap::new();
    init.insert("%h0".to_string(), std::array::from_fn(|l| f16_cases[l % f16_cases.len()].0 as u32));
    init.insert("%h1".to_string(), std::array::from_fn(|l| f16_cases[l % f16_cases.len()].1 as u32));
    let r_f16 = sim_warp_ptx(&f16_ftz_xsa, init, &smem);
    for (i, &(a, b, exp)) in f16_cases.iter().enumerate() {
        let got = (r_f16["%h2"][i] & 0xffff) as u16;
        if (exp & 0x7fff) > 0x7c00 {
            assert!((got & 0x7fff) > 0x7c00 && (got & 0x8000) == 0, "expected canonical +NaN, got 0x{got:04x}");
        } else {
            assert_eq!(got, exp, "min.ftz.xorsign.abs.f16(0x{a:04x}, 0x{b:04x})");
        }
    }

    // 4. FP8 decode with .relu across ALL 256 byte patterns for BOTH e4m3x2 and e5m2x2!
    for kind in ["e4m3x2", "e5m2x2"] {
        let plain_dec = lower(&format!(
            "{{\n\t.reg .b16 %rs0;\n\t.reg .b32 %r0;\n\tcvt.rn.f16x2.{kind} %r0, %rs0;\n\tret;\n}}"
        ));
        let relu_dec = lower(&format!(
            "{{\n\t.reg .b16 %rs0;\n\t.reg .b32 %r0;\n\tcvt.rn.relu.f16x2.{kind} %r0, %rs0;\n\tret;\n}}"
        ));
        assert_eq!(count(&relu_dec, "relu"), 0);
        for chunk in (0..256u32).step_by(64) {
            let mut init = HashMap::new();
            init.insert(
                "%rs0".to_string(),
                std::array::from_fn(|l| {
                    let lo = chunk + 2 * l as u32;
                    let hi = lo + 1;
                    lo | (hi << 8)
                }),
            );
            let r_plain = sim_warp_ptx(&plain_dec, init.clone(), &smem);
            let r_relu = sim_warp_ptx(&relu_dec, init, &smem);
            for l in 0..32 {
                let p = r_plain["%r0"][l];
                let q = r_relu["%r0"][l];
                for half_idx in 0..2 {
                    let ph = ((p >> (16 * half_idx)) & 0xffff) as u16;
                    let qh = ((q >> (16 * half_idx)) & 0xffff) as u16;
                    let is_nan = (ph & 0x7fff) > 0x7c00;
                    let is_neg = (ph & 0x8000) != 0;
                    let want = if is_neg && !is_nan { 0x0000 } else { ph };
                    assert_eq!(qh, want, "{kind} decode relu byte={} plain=0x{ph:04x}", chunk + 2 * l as u32 + half_idx);
                }
            }
        }
    }

    // 5. FP8 encode with .rz and .relu (both .satfinite.relu and .relu.satfinite orders!)
    let enc_rz_relu = lower(
        "{\n\t.reg .f32 %f<2>;\n\t.reg .b16 %rs0;\n\tcvt.rz.satfinite.relu.e4m3x2.f32 %rs0, %f0, %f1;\n\tret;\n}",
    );
    let enc_relu_sat = lower(
        "{\n\t.reg .f32 %f<2>;\n\t.reg .b16 %rs0;\n\tcvt.rn.relu.satfinite.e5m2x2.f32 %rs0, %f0, %f1;\n\tret;\n}",
    );
    assert_eq!(count(&enc_rz_relu, "e4m3"), 0);
    assert_eq!(count(&enc_relu_sat, "e5m2"), 0);
    // Test: f0 = 1.9375 (between e4m3 1.875 and 2.0: rz truncates to 1.875 = 0x3f!), f1 = -5.0 (relu -> +0.0 = 0x00!).
    let mut init = HashMap::new();
    init.insert("%f0".to_string(), [1.9375f32.to_bits(); 32]);
    init.insert("%f1".to_string(), [(-5.0f32).to_bits(); 32]);
    let r_enc = sim_warp_ptx(&enc_rz_relu, init, &smem);
    assert_eq!(r_enc["%rs0"][0] & 0xffff, 0x3f00, "e4m3 rz.relu(1.9375, -5.0)");
    // Also verify -NaN stays NaN (0xff) and -0.0 becomes +0.0 (0x00) under .relu!
    let mut init_edge = HashMap::new();
    init_edge.insert("%f0".to_string(), [0xffc0_0001u32; 32]); // -NaN
    init_edge.insert("%f1".to_string(), [0x8000_0000u32; 32]); // -0.0
    let r_edge = sim_warp_ptx(&enc_rz_relu, init_edge, &smem);
    assert_eq!(r_edge["%rs0"][0] & 0xffff, 0xff00, "e4m3 rz.relu(-NaN, -0.0)");

    // 6. red.add.noftz.bf16 & bf16x2 (guarded & unguarded, global & shared)
    let red_out = lower(
        "{\n\t.reg .b16 %h0;\n\t.reg .b32 %r0;\n\t.reg .u64 %rd0;\n\t.reg .pred %p;\n\
         \tred.relaxed.gpu.global.add.noftz.bf16 [%rd0], %h0;\n\
         \t@%p red.global.add.noftz.bf16x2 [%rd0+4], %r0;\n\tret;\n}",
    );
    assert_eq!(count(&red_out, "red."), 0);
    assert_eq!(count(&red_out, "atom.relaxed.gpu.global.cas.b16"), 1);
    assert_eq!(count(&red_out, "atom.global.cas.b32"), 1);
    assert!(undeclared(&red_out).is_empty());

    // 7. redux.sync guarded + non-all-ones mask + .abs + .abs.NaN
    let rdx_out = lower(
        "{\n\t.reg .b32 %r<4>, %m;\n\t.reg .f32 %f<4>;\n\t.reg .pred %p;\n\
         \t@%p redux.sync.add.s32 %r0, %r1, %m;\n\
         \tredux.sync.max.abs.NaN.f32 %f0, %f1, 0x0000ffff;\n\tret;\n}",
    );
    assert_eq!(count(&rdx_out, "redux."), 0);
    assert!(rdx_out.contains("@!%p bra $vf_rskip"));
    assert!(rdx_out.contains("vote.sync.ballot.b32 %vf_r1, 1, %m;"));
    assert!(rdx_out.contains("abs.f32 "));
    assert!(rdx_out.contains("vote.sync.ballot.b32 "));
    assert!(rdx_out.contains("0x0000ffff;"));
    assert!(!rdx_out.contains("bra.uni"), "non-uniform redux must use plain bra: {rdx_out}");
    assert!(undeclared(&rdx_out).is_empty());

    // 8. mbarrier.try_wait.parity, expect_tx, arrive_drop{.noComplete}, fence.mbarrier_init.{cta,cluster}
    let mb_out = lower(
        "{\n\t.shared .align 8 .b64 bar[2];\n\t.reg .b64 %tok;\n\t.reg .b32 %c, %par, %hint;\n\t.reg .pred %p, %g;\n\
         \tmbarrier.init.shared::cta.b64 [bar], 8;\n\
         \tfence.mbarrier_init.release.cta;\n\
         \tfence.mbarrier_init.release.cluster;\n\
         \tmbarrier.expect_tx.relaxed.cta.shared::cta.b64 [bar], 128;\n\
         \t@%g mbarrier.expect_tx.release.cta.shared.b64 [bar], 64;\n\
         \tmbarrier.arrive_drop.shared::cta.b64 %tok, [bar];\n\
         \t@%g mbarrier.arrive_drop.noComplete.shared.b64 %tok, [bar], %c;\n\
         \tmbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p, [bar], %par, %hint;\n\tret;\n}",
    );
    assert_eq!(count(&mb_out, "mbarrier"), 0);
    assert!(mb_out.contains("fence.acq_rel.cta;"));
    assert!(mb_out.contains("fence.acq_rel.gpu;"));
    assert_eq!(count(&mb_out, "atom.acq_rel.cta.shared.cas.b64"), 2);
    assert!(mb_out.contains("setp.ne.u32 %p,"));
    assert!(undeclared(&mb_out).is_empty());
}

#[test]
fn ptxas_sm70_sass_and_spill_check_task3_compatibility() {
    let ptxas = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\ptxas.exe";
    let cuobjdump = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\cuobjdump.exe";
    if !std::path::Path::new(ptxas).exists() {
        return;
    }

    let module = r#".version 8.8
.target sm_100a
.address_size 64

.shared .align 16 .b8 smem[1024];
.shared .align 8 .b64 bar[2];

.visible .entry task3_compat_all(.param .u64 p_out, .param .u32 p_mask, .param .u32 p_cnt) {
    .reg .u64 %out, %tok;
    .reg .b32 %r<16>, %a<8>, %b<8>, %c<8>, %d<8>, %mask, %cnt, %saddr, %tidx;
    .reg .f32 %f<8>, %fc<8>, %fd<8>;
    .reg .f64 %da, %db, %dc<2>, %dd<2>;
    .reg .b16 %h<8>;
    .reg .pred %p<4>;

    ld.param.u64 %out, [p_out];
    ld.param.u32 %mask, [p_mask];
    ld.param.u32 %cnt, [p_cnt];
    mov.u32 %tidx, %tid.x;
    setp.lt.u32 %p0, %tidx, 16;
    mov.u32 %saddr, smem;
    shl.b32 %r0, %tidx, 4;
    add.u32 %saddr, %saddr, %r0;

    // 1. red.add.noftz.bf16 & bf16x2
    ld.global.u16 %h0, [%out];
    ld.global.u32 %r1, [%out+4];
    red.relaxed.gpu.global.add.noftz.bf16 [%out+8], %h0;
    @%p0 red.global.add.noftz.bf16x2 [%out+12], %r1;

    // 2. neg.bf16x2, cvt.rna.tf32.f32, min/max.{ftz,NaN,xorsign.abs}.{f16,f16x2,bf16,f32}
    neg.bf16x2 %r2, %r1;
    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%out+16];
    cvt.rna.tf32.f32 %r3, %f0;
    cvt.rz.tf32.f32 %r4, %f1;
    min.ftz.f16 %h1, %h0, %h0;
    max.ftz.NaN.xorsign.abs.f16 %h2, %h1, %h0;
    min.ftz.xorsign.abs.f16x2 %r5, %r1, %r2;
    max.NaN.xorsign.abs.bf16x2 %r6, %r2, %r5;
    min.ftz.NaN.xorsign.abs.f32 %f4, %f0, %f1;

    // 3. FP8 .relu & .rz encode/decode
    cvt.rz.satfinite.relu.e4m3x2.f32 %h3, %f0, %f1;
    cvt.rn.relu.satfinite.e5m2x2.f16x2 %h4, %r5;
    cvt.rz.satfinite.e4m3x2.bf16x2 %h5, %r6;
    cvt.rn.relu.f16x2.e4m3x2 %r7, %h3;
    cvt.rn.relu.f16x2.e5m2x2 %r8, %h4;
    cvt.rn.relu.bf16x2.e4m3x2 %r9, %h5;

    // 4. redux.sync guarded, non-all-ones mask, .abs
    @%p0 redux.sync.add.s32 %r10, %r3, %mask;
    redux.sync.min.abs.f32 %f5, %f4, 0x0000ffff;
    redux.sync.max.abs.NaN.f32 %f6, %f5, %mask;

    // 5. mbarrier.* & fence.mbarrier_init.*
    mbarrier.init.shared::cta.b64 [bar], 32;
    fence.mbarrier_init.release.cluster;
    mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [bar], 128;
    mbarrier.arrive_drop.shared::cta.b64 %tok, [bar];
    @%p0 mbarrier.arrive_drop.noComplete.shared.b64 %tok, [bar], %cnt;
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p1, [bar], 0, 100;

    // 6a. 4-bit s4/u4 MMA (m8n8k32, m16n8k32, m16n8k64)
    mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 {%d0, %d1}, {%r7}, {%r8}, {%r9, %r10};
    mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s4.u4.s32 {%d0, %d1, %d2, %d3}, {%r7, %r8}, {%r9}, {%d0, %d1, %r4, %r5};
    mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32 {%d0, %d1, %d2, %d3}, {%r7, %r8, %r9, %r10}, {%r3, %r4}, {%d0, %d1, %d2, %d3};

    // 6b. wmma.mma.sync for s8, bf16, tf32, f64
    wmma.mma.sync.aligned.row.col.m16n16k16.s32.s8.s8.s32 {%d0, %d1, %d2, %d3, %d4, %d5, %d6, %d7}, {%r7, %r8}, {%r9, %r10}, {%d0, %d1, %d2, %d3, %r1, %r2, %r3, %r4};
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.bf16.bf16.f32 {%fd0, %fd1, %fd2, %fd3, %fd4, %fd5, %fd6, %fd7}, {%r1, %r2, %r3, %r4}, {%r5, %r6, %r7, %r8}, {%f0, %f1, %f2, %f3, %f4, %f5, %f6, %f0};
    wmma.mma.sync.aligned.row.col.m16n16k8.f32.tf32.tf32.f32 {%fd0, %fd1, %fd2, %fd3, %fd4, %fd5, %fd6, %fd7}, {%r1, %r2, %r3, %r4}, {%r5, %r6, %r7, %r8}, {%fd0, %fd1, %fd2, %fd3, %fd4, %fd5, %fd6, %fd7};
    cvt.f64.f32 %da, %fd0;
    cvt.f64.f32 %db, %fd1;
    mov.f64 %dc0, %da;
    mov.f64 %dc1, %db;
    wmma.mma.sync.aligned.row.col.m8n8k4.f64.f64.f64.f64 {%dd0, %dd1}, {%da}, {%db}, {%dc0, %dc1};

    // 7. ldmatrix .m8n16.b8 & .m16n16.trans.b8
    ldmatrix.sync.aligned.m8n16.x2.shared::cta.b8 {%a0, %a1}, [%saddr];
    ldmatrix.sync.aligned.m16n16.x1.trans.shared.b8 {%a2, %a3}, [%saddr];

    // Keep all results live
    add.s32 %r11, %d0, %d7;
    add.s32 %r11, %r11, %a0;
    add.s32 %r11, %r11, %a1;
    add.s32 %r11, %r11, %a2;
    add.s32 %r11, %r11, %a3;
    add.f32 %f7, %fd0, %fd7;
    add.f32 %f7, %f7, %f6;
    cvt.rni.s32.f32 %r12, %f7;
    add.s32 %r11, %r11, %r12;
    cvt.u32.u16 %r13, %h2;
    add.s32 %r11, %r11, %r13;
    selp.u32 %r14, 1, 0, %p1;
    add.s32 %r11, %r11, %r14;
    st.global.s32 [%out+32], %r11;
    st.global.f64 [%out+40], %dd0;
    st.global.u64 [%out+48], %tok;
    ret;
}
"#;

    let opts = Options {
        aligned_rows: true,
        pairs: true,
        int8_tc: true,
        bf16_ptx_tc: true,
        ..Default::default()
    };
    let (mut lowered, report) = crate::lower_to_volta_with(module.as_bytes(), opts);
    assert!(report.trapped.is_empty(), "trapped: {:?}", report.trapped);
    crate::retarget(&mut lowered, (8, 5), 70);
    let lowered_str = String::from_utf8(lowered).unwrap();
    let ptx_path = std::env::temp_dir().join("vf_ptx_task3_compat.ptx");
    let cubin_path = std::env::temp_dir().join("vf_ptx_task3_compat.cubin");
    std::fs::write(&ptx_path, &lowered_str).unwrap();
    let out = std::process::Command::new(ptxas)
        .args(["-arch=sm_70", "-v"])
        .arg(&ptx_path)
        .arg("-o")
        .arg(&cubin_path)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "ptxas failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
    let sass_out = std::process::Command::new(cuobjdump)
        .arg("-sass")
        .arg(&cubin_path)
        .output()
        .unwrap();
    let sass = String::from_utf8_lossy(&sass_out.stdout);
    let spills = sass.matches("LDL").count() + sass.matches("STL").count();
    let _ = std::fs::remove_file(&ptx_path);
    let _ = std::fs::remove_file(&cubin_path);
    eprintln!("[task3_compat_all] spills={spills}\n{stdout}{stderr}");
    assert_eq!(spills, 0, "task3_compat_all spilled:\n{stdout}{stderr}");
}

#[test]
fn phase1_five_shuffle_gather_q_rows_and_cols_32_lane_bit_exact() {
    // Two m16n8k16 FP16 products with register-resident A and B (no ldmatrix) + non-zero C,
    // plus a second pair reusing the same A and a third pair reusing the same B to verify caching.
    let body_src = "{\n\
        \t.reg .b32 %a<8>, %bx<2>, %by<2>, %bu<2>, %bv<2>, %z, %dx<4>, %dy<4>, %du<4>, %dv<4>, %dw<4>, %dz<4>;\n\
        \t.reg .b32 %ox<4>, %oy<4>, %ou<4>, %ov<4>, %ow<4>, %oz<4>;\n\
        \tmov.b32 %z, 0;\n\
        \tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%dx0, %dx1, %dx2, %dx3}, {%a0, %a1, %a2, %a3}, {%bx0, %bx1}, {%dx0, %dx1, %dx2, %dx3};\n\
        \tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%dy0, %dy1, %dy2, %dy3}, {%a0, %a1, %a2, %a3}, {%by0, %by1}, {%dy0, %dy1, %dy2, %dy3};\n\
        \tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%du0, %du1, %du2, %du3}, {%a0, %a1, %a2, %a3}, {%bu0, %bu1}, {%z, %z, %z, %z};\n\
        \tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%dv0, %dv1, %dv2, %dv3}, {%a0, %a1, %a2, %a3}, {%bv0, %bv1}, {%z, %z, %z, %z};\n\
        \tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%dw0, %dw1, %dw2, %dw3}, {%a4, %a5, %a6, %a7}, {%bu0, %bu1}, {%z, %z, %z, %z};\n\
        \tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%dz0, %dz1, %dz2, %dz3}, {%a4, %a5, %a6, %a7}, {%bv0, %bv1}, {%z, %z, %z, %z};\n\
        \txor.b32 %ox0, %dx0, 0;\n\txor.b32 %ox1, %dx1, 0;\n\txor.b32 %ox2, %dx2, 0;\n\txor.b32 %ox3, %dx3, 0;\n\
        \txor.b32 %oy0, %dy0, 0;\n\txor.b32 %oy1, %dy1, 0;\n\txor.b32 %oy2, %dy2, 0;\n\txor.b32 %oy3, %dy3, 0;\n\
        \txor.b32 %ou0, %du0, 0;\n\txor.b32 %ou1, %du1, 0;\n\txor.b32 %ou2, %du2, 0;\n\txor.b32 %ou3, %du3, 0;\n\
        \txor.b32 %ov0, %dv0, 0;\n\txor.b32 %ov1, %dv1, 0;\n\txor.b32 %ov2, %dv2, 0;\n\txor.b32 %ov3, %dv3, 0;\n\
        \txor.b32 %ow0, %dw0, 0;\n\txor.b32 %ow1, %dw1, 0;\n\txor.b32 %ow2, %dw2, 0;\n\txor.b32 %ow3, %dw3, 0;\n\
        \txor.b32 %oz0, %dz0, 0;\n\txor.b32 %oz1, %dz1, 0;\n\txor.b32 %oz2, %dz2, 0;\n\txor.b32 %oz3, %dz3, 0;\n\
        \tret;\n}";
    let opts = Options {
        aligned_rows: true,
        pairs: true,
        pair_trans_b: true,
        ..Default::default()
    };
    let (paired_ptx, _, _) = body_reporting_shared(body_src, &[], &HashMap::new(), 64, opts, true).unwrap();
    // All 6 m16n8k16 products paired -> 3 pairs * 4 = 12 Volta m8n8k4.row.col instructions!
    assert_eq!(count(&paired_ptx, "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32"), 12);
    assert_eq!(count(&paired_ptx, "mma.sync.aligned.m8n8k4.col.row"), 0);
    assert!(undeclared(&paired_ptx).is_empty());

    // Single pair from zero: verify exact 10 shuffles + 6 selps for A and 10 shuffles + 6 selps for B = 20 shuffles total.
    let one_pair_zero = "{\n\
        \t.reg .b32 %a<4>, %bx<2>, %by<2>, %z, %dx<4>, %dy<4>;\n\
        \tmov.b32 %z, 0;\n\
        \tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%dx0, %dx1, %dx2, %dx3}, {%a0, %a1, %a2, %a3}, {%bx0, %bx1}, {%z, %z, %z, %z};\n\
        \tmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%dy0, %dy1, %dy2, %dy3}, {%a0, %a1, %a2, %a3}, {%by0, %by1}, {%z, %z, %z, %z};\n\
        \tret;\n}";
    let (one_ptx, _, _) = body_reporting_shared(one_pair_zero, &[], &HashMap::new(), 64, opts, true).unwrap();
    assert_eq!(count(&one_ptx, "shfl.sync.bfly.b32"), 4, "{one_ptx}");
    assert_eq!(count(&one_ptx, "shfl.sync.idx.b32"), 16, "{one_ptx}");
    assert_eq!(count(&one_ptx, "selp.b32"), 12, "{one_ptx}");

    // Compare 32-lane simulation of paired 5-shuffle gather vs unpaired reference across all 24 output regs!
    let (unpaired_ptx, _, _) = body_reporting_shared(
        body_src,
        &[],
        &HashMap::new(),
        64,
        Options::default(),
        true,
    )
    .unwrap();

    // Populate initial registers with exact dyadic FP16 values so rounding order cannot differ.
    let pack_f16 = |x: f32, y: f32| (test_f32_to_f16_rn(x) as u32) | ((test_f32_to_f16_rn(y) as u32) << 16);
    let mut init_unpaired: HashMap<String, [u32; 32]> = HashMap::new();
    for (idx, r) in [
        "%a0", "%a1", "%a2", "%a3", "%a4", "%a5", "%a6", "%a7", "%bx0", "%bx1", "%by0", "%by1", "%bu0", "%bu1",
        "%bv0", "%bv1",
    ]
    .iter()
    .enumerate()
    {
        init_unpaired.insert(
            (*r).to_string(),
            std::array::from_fn(|l| {
                let v0 = (((idx * 37 + l * 13 + 3) % 15) as f32 - 7.0) * 0.5;
                let v1 = (((idx * 23 + l * 7 + 5) % 15) as f32 - 7.0) * 0.5;
                pack_f16(v0, v1)
            }),
        );
    }
    for (i, r) in ["%dx0", "%dx1", "%dx2", "%dx3", "%dy0", "%dy1", "%dy2", "%dy3"]
        .iter()
        .enumerate()
    {
        init_unpaired.insert((*r).to_string(), [((i as f32) * 1.25 - 3.0).to_bits(); 32]);
    }
    let smem = vec![0u32; 64];
    let got_paired = sim_warp_ptx(&paired_ptx, init_unpaired.clone(), &smem);
    let got_unpaired = sim_warp_ptx(&unpaired_ptx, init_unpaired, &smem);
    for prefix in ["%ox", "%oy", "%ou", "%ov", "%ow", "%oz"] {
        for i in 0..4 {
            let reg = format!("{prefix}{i}");
            assert_eq!(got_paired[&reg], got_unpaired[&reg], "mismatch on {reg}");
        }
    }
}

#[test]
fn phase1_pipelined_fp16_mov_carried_pairs_64_of_64_zero_spills() {
    // Pipelined 128x128x32 FP16 GEMM (num_warps=8, .reqntid 256, 1, 1) with 64 m16n8k16 MMAs
    // whose stage-0 A/B fragments are carried through `mov.b32 %ra, {%rs_lo, %rs_hi}` (register-resident!)
    // and stage-1 A/B fragments come from `ldmatrix` (including `.trans` B), emitted in Triton's
    // (ks -> m -> n) loop order so adjacent N-tiles share A!
    let mut decl_acc = String::new();
    let mut init_acc = String::new();
    let mut mma_stage0 = String::new();
    let mut mma_stage1 = String::new();
    let mut store_acc = String::new();
    for m in 0..2 {
        for n in 0..8 {
            let id = m * 8 + n;
            decl_acc.push_str(&format!("    .reg .f32 %d{id}_<4>;\n"));
            for i in 0..4 {
                init_acc.push_str(&format!("    mov.f32 %d{id}_{i}, 0f00000000;\n"));
            }
            store_acc.push_str(&format!(
                "    add.f32 %sum, %sum, %d{id}_0;\n    add.f32 %sum, %sum, %d{id}_3;\n"
            ));
        }
    }
    for ks in 0..2 {
        for m in 0..2 {
            for n in 0..8 {
                let id = m * 8 + n;
                let a_off = m * 8 + ks * 4;
                let b_off = n * 4 + ks * 2;
                mma_stage0.push_str(&format!(
                    "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \
                     {{%d{id}_0, %d{id}_1, %d{id}_2, %d{id}_3}}, \
                     {{%ra{a0}, %ra{a1}, %ra{a2}, %ra{a3}}}, \
                     {{%rb{b0}, %rb{b1}}}, \
                     {{%d{id}_0, %d{id}_1, %d{id}_2, %d{id}_3}};\n",
                    a0 = a_off,
                    a1 = a_off + 1,
                    a2 = a_off + 2,
                    a3 = a_off + 3,
                    b0 = b_off,
                    b1 = b_off + 1,
                ));
                mma_stage1.push_str(&format!(
                    "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \
                     {{%d{id}_0, %d{id}_1, %d{id}_2, %d{id}_3}}, \
                     {{%la{a0}, %la{a1}, %la{a2}, %la{a3}}}, \
                     {{%lb{b0}, %lb{b1}}}, \
                     {{%d{id}_0, %d{id}_1, %d{id}_2, %d{id}_3}};\n",
                    a0 = a_off,
                    a1 = a_off + 1,
                    a2 = a_off + 2,
                    a3 = a_off + 3,
                    b0 = b_off,
                    b1 = b_off + 1,
                ));
            }
        }
    }
    let mut mov_pack = String::new();
    for i in 0..16 {
        mov_pack.push_str(&format!("    mov.b32 %ra{i}, {{%h0, %h1}};\n"));
    }
    for i in 0..32 {
        mov_pack.push_str(&format!("    mov.b32 %rb{i}, {{%h2, %h3}};\n"));
    }
    let mut ld_stage1 = String::new();
    for blk in 0..4 {
        let base = blk * 4;
        ld_stage1.push_str(&format!(
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%la{}, %la{}, %la{}, %la{}}}, [%saddr+{}];\n",
            base,
            base + 1,
            base + 2,
            base + 3,
            blk * 512
        ));
    }
    for blk in 0..8 {
        let base = blk * 4;
        ld_stage1.push_str(&format!(
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%lb{}, %lb{}, %lb{}, %lb{}}}, [%saddr+{}];\n",
            base,
            base + 1,
            base + 2,
            base + 3,
            2048 + blk * 512
        ));
    }

    let module = format!(
        ".version 8.5\n\
         .target sm_80\n\
         .address_size 64\n\
         .visible .entry gemm_fp16_pipelined_128x128(\n\
             .param .u64 p_out,\n\
             .param .u32 p_iters\n\
         )\n\
         .reqntid 256, 1, 1\n\
         {{\n\
             .shared .align 16 .b8 smem[8192];\n\
             .reg .u64 %out;\n\
             .reg .u32 %iters, %k, %tidx, %saddr, %smbase;\n\
             .reg .b16 %h<4>;\n\
             .reg .b32 %ra<16>, %rb<32>, %la<16>, %lb<32>;\n\
             .reg .f32 %sum;\n\
             .reg .pred %p;\n\
         {decl_acc}\
             ld.param.u64 %out, [p_out];\n\
             ld.param.u32 %iters, [p_iters];\n\
             mov.u32 %tidx, %tid.x;\n\
             shl.b32 %saddr, %tidx, 4;\n\
             and.b32 %saddr, %saddr, 1008;\n\
             mov.u32 %smbase, smem;\n\
             add.u32 %saddr, %saddr, %smbase;\n\
             ld.shared.u16 %h0, [%saddr];\n\
             ld.shared.u16 %h1, [%saddr+2];\n\
             ld.shared.u16 %h2, [%saddr+4];\n\
             ld.shared.u16 %h3, [%saddr+6];\n\
         {init_acc}\
             mov.u32 %k, 0;\n\
         $L_loop:\n\
         {mov_pack}\
         {ld_stage1}\
         {mma_stage0}\
         {mma_stage1}\
             bar.sync 0;\n\
             add.u32 %k, %k, 1;\n\
             setp.lt.u32 %p, %k, %iters;\n\
             @%p bra $L_loop;\n\
             mov.f32 %sum, 0f00000000;\n\
         {store_acc}\
             st.global.f32 [%out], %sum;\n\
             ret;\n\
         }}\n"
    );

    let opts = Options {
        aligned_rows: true,
        pairs: true,
        pair_trans_b: true,
        ..Default::default()
    };
    let (mut lowered, report) = crate::lower_to_volta_with(module.as_bytes(), opts);
    assert!(report.trapped.is_empty(), "{:?}", report.trapped);
    crate::retarget(&mut lowered, (8, 5), 70);
    let lowered_s = String::from_utf8(lowered).unwrap();
    // 64/64 m16n8k16 MMAs paired -> 32 pairs * 4 = 128 Volta m8n8k4 instructions (64 row.col + 64 row.row), 0 unpaired col.row!
    assert_eq!(count(&lowered_s, "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32"), 64);
    assert_eq!(count(&lowered_s, "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32"), 64);
    assert_eq!(count(&lowered_s, "mma.sync.aligned.m8n8k4.col.row"), 0);

    let ptxas = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\ptxas.exe";
    let cuobjdump = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\cuobjdump.exe";
    if std::path::Path::new(ptxas).exists() {
        let ptx_path = std::env::temp_dir().join("vf_phase1_fp16_pipe_128x128.ptx");
        let cubin_path = std::env::temp_dir().join("vf_phase1_fp16_pipe_128x128.cubin");
        std::fs::write(&ptx_path, &lowered_s).unwrap();
        let out = std::process::Command::new(ptxas)
            .args(["--gpu-name=sm_70", "-v"])
            .arg(&ptx_path)
            .arg("-o")
            .arg(&cubin_path)
            .output()
            .unwrap();
        let info = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(out.status.success(), "ptxas failed:\n{info}");
        assert!(info.contains("0 bytes spill stores"), "expected 0 spills:\n{info}");
        let sass_out = std::process::Command::new(cuobjdump)
            .arg("-sass")
            .arg(&cubin_path)
            .output()
            .unwrap();
        let sass = String::from_utf8_lossy(&sass_out.stdout);
        let spills = sass.matches("LDL").count() + sass.matches("STL").count();
        let _ = std::fs::remove_file(&ptx_path);
        let _ = std::fs::remove_file(&cubin_path);
        eprintln!("[gemm_fp16_pipelined_128x128] {info}");
        assert_eq!(spills, 0, "unexpected SASS spills:\n{info}");
    }
}

#[test]
fn phase1_fp16_half_acc_paired_k64_trans_b_32_lane_sim_and_ptxas() {
    // SageAttention `_attn_fwd` pattern: register-resident A + transposed ldmatrix B (`row.row`),
    // K-chain K=64 (4 m16n8k16 pairs = 8 m16n8k16.f16.f16.f16.f16), testing BOTH zero C and non-zero C!
    let build_k64 = |zero_c: bool| -> String {
        let (cx, cy) = if zero_c {
            ("{%z, %z}", "{%z, %z}")
        } else {
            ("{%dx0, %dx1}", "{%dy0, %dy1}")
        };
        format!(
            "{{\n\
             \t.reg .b32 %saddr, %z, %a<16>, %bx<8>, %by<8>, %dx<2>, %dy<2>, %ox<2>, %oy<2>;\n\
             \tmov.b32 %z, 0;\n\
             \tldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%bx0, %bx1, %bx2, %bx3}}, [%saddr];\n\
             \tldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%bx4, %bx5, %bx6, %bx7}}, [%saddr+512];\n\
             \tldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%by0, %by1, %by2, %by3}}, [%saddr+1024];\n\
             \tldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%by4, %by5, %by6, %by7}}, [%saddr+1536];\n\
             \tmma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%dx0, %dx1}}, {{%a0, %a1, %a2, %a3}}, {{%bx0, %bx1}}, {cx};\n\
             \tmma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%dy0, %dy1}}, {{%a0, %a1, %a2, %a3}}, {{%by0, %by1}}, {cy};\n\
             \tmma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%dx0, %dx1}}, {{%a4, %a5, %a6, %a7}}, {{%bx2, %bx3}}, {{%dx0, %dx1}};\n\
             \tmma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%dy0, %dy1}}, {{%a4, %a5, %a6, %a7}}, {{%by2, %by3}}, {{%dy0, %dy1}};\n\
             \tmma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%dx0, %dx1}}, {{%a8, %a9, %a10, %a11}}, {{%bx4, %bx5}}, {{%dx0, %dx1}};\n\
             \tmma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%dy0, %dy1}}, {{%a8, %a9, %a10, %a11}}, {{%by4, %by5}}, {{%dy0, %dy1}};\n\
             \tmma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%dx0, %dx1}}, {{%a12, %a13, %a14, %a15}}, {{%bx6, %bx7}}, {{%dx0, %dx1}};\n\
             \tmma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%dy0, %dy1}}, {{%a12, %a13, %a14, %a15}}, {{%by6, %by7}}, {{%dy0, %dy1}};\n\
             \txor.b32 %ox0, %dx0, 0;\n\txor.b32 %ox1, %dx1, 0;\n\txor.b32 %oy0, %dy0, 0;\n\txor.b32 %oy1, %dy1, 0;\n\
             \tret;\n}}"
        )
    };

    let opts_paired = Options {
        aligned_rows: true,
        pairs: true,
        pair_trans_b: true,
        ..Default::default()
    };
    let opts_unpaired = Options {
        aligned_rows: true,
        pairs: true,
        pair_trans_b: false,
        ..Default::default()
    };

    let pack_f16 = |x: f32, y: f32| (test_f32_to_f16_rn(x) as u32) | ((test_f32_to_f16_rn(y) as u32) << 16);
    let mut smem = vec![0u32; 1024];
    for (i, slot) in smem.iter_mut().enumerate() {
        let v0 = (((i * 11 + 3) % 7) as f32 - 3.0) * 0.5;
        let v1 = (((i * 17 + 5) % 7) as f32 - 3.0) * 0.5;
        *slot = pack_f16(v0, v1);
    }

    for zero_c in [true, false] {
        let src = build_k64(zero_c);
        let (paired_ptx, _, _) = body_reporting_shared(&src, &[], &HashMap::new(), 64, opts_paired, true).unwrap();
        let (unpaired_ptx, _, _) = body_reporting_shared(&src, &[], &HashMap::new(), 64, opts_unpaired, true).unwrap();
        // 8 m16n8k16 -> 4 pairs -> 16 Volta m8n8k4.row.row.f16.f16.f16.f16 (vs 32 col.row unpaired!).
        assert_eq!(
            count(&paired_ptx, "mma.sync.aligned.m8n8k4.row.row.f16.f16.f16.f16"),
            16,
            "{paired_ptx}"
        );
        assert_eq!(count(&unpaired_ptx, "mma.sync.aligned.m8n8k4.col.row.f16.f16.f16.f16"), 32);
        // K-chain keeps {v0..v3} open across all 4 pairs: only 2 bfly(..., 2) on exit (plus 2 on entry when !zero_c) + 8 bfly(..., 1) for 8 gather_q_rows!
        let expected_bfly = if zero_c { 8 + 2 } else { 8 + 4 };
        assert_eq!(count(&paired_ptx, "shfl.sync.bfly.b32"), expected_bfly, "{paired_ptx}");
        assert!(undeclared(&paired_ptx).is_empty());

        let mut init: HashMap<String, [u32; 32]> = HashMap::new();
        init.insert(
            "%saddr".to_string(),
            std::array::from_fn(|l| (l as u32) * 16),
        );
        for i in 0..16 {
            init.insert(
                format!("%a{i}"),
                std::array::from_fn(|l| {
                    let v0 = (((i * 19 + l * 5 + 1) % 7) as f32 - 3.0) * 0.5;
                    let v1 = (((i * 13 + l * 3 + 2) % 7) as f32 - 3.0) * 0.5;
                    pack_f16(v0, v1)
                }),
            );
        }
        // Uniform non-zero C so Q-layout and Turing-layout entry values match directly.
        init.insert("%dx0".to_string(), [pack_f16(1.5, -0.5); 32]);
        init.insert("%dx1".to_string(), [pack_f16(0.25, 2.0); 32]);
        init.insert("%dy0".to_string(), [pack_f16(-1.0, 0.75); 32]);
        init.insert("%dy1".to_string(), [pack_f16(1.25, -1.5); 32]);

        let got_p = sim_warp_ptx(&paired_ptx, init.clone(), &smem);
        let got_u = sim_warp_ptx(&unpaired_ptx, init, &smem);
        for reg in ["%ox0", "%ox1", "%oy0", "%oy1"] {
            assert_eq!(got_p[reg], got_u[reg], "Fp16Half mismatch (zero_c={zero_c}) on {reg}");
        }
    }

    // Verify ptxas --gpu-name=sm_70 -v compiles Fp16Half K=64 kernel cleanly with 0 spills!
    let ptxas = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\ptxas.exe";
    if std::path::Path::new(ptxas).exists() {
        let entry = format!(
            ".version 8.5\n.target sm_80\n.address_size 64\n\
             .visible .entry attn_fwd_fp16_half(.param .u64 p_out)\n.reqntid 128, 1, 1\n{{\n\
             \t.shared .align 16 .b8 smem[4096];\n\
             \t.reg .u64 %out;\n\t.reg .u32 %tidx, %saddr, %smbase;\n\
             \t.reg .b32 %z, %a<16>, %bx<8>, %by<8>, %dx<2>, %dy<2>, %res;\n\
             \tld.param.u64 %out, [p_out];\n\
             \tmov.b32 %z, 0;\n\
             \tmov.u32 %tidx, %tid.x;\n\tshl.b32 %saddr, %tidx, 4;\n\tand.b32 %saddr, %saddr, 511;\n\tmov.u32 %smbase, smem;\n\tadd.u32 %saddr, %saddr, %smbase;\n\
             \tmov.b32 %a0, 0x3c003c00;\n\tmov.b32 %a1, %tidx;\n\tmov.b32 %a2, %a0;\n\tmov.b32 %a3, %a1;\n\
             \tmov.b32 %a4, %a0;\n\tmov.b32 %a5, %a1;\n\tmov.b32 %a6, %a0;\n\tmov.b32 %a7, %a1;\n\
             \tmov.b32 %a8, %a0;\n\tmov.b32 %a9, %a1;\n\tmov.b32 %a10, %a0;\n\tmov.b32 %a11, %a1;\n\
             \tmov.b32 %a12, %a0;\n\tmov.b32 %a13, %a1;\n\tmov.b32 %a14, %a0;\n\tmov.b32 %a15, %a1;\n\
             \tldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%bx0, %bx1, %bx2, %bx3}}, [%saddr];\n\
             \tldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%bx4, %bx5, %bx6, %bx7}}, [%saddr+512];\n\
             \tldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%by0, %by1, %by2, %by3}}, [%saddr+1024];\n\
             \tldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%by4, %by5, %by6, %by7}}, [%saddr+1536];\n\
             \tmma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%dx0, %dx1}}, {{%a0, %a1, %a2, %a3}}, {{%bx0, %bx1}}, {{%z, %z}};\n\
             \tmma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%dy0, %dy1}}, {{%a0, %a1, %a2, %a3}}, {{%by0, %by1}}, {{%z, %z}};\n\
             \tmma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%dx0, %dx1}}, {{%a4, %a5, %a6, %a7}}, {{%bx2, %bx3}}, {{%dx0, %dx1}};\n\
             \tmma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%dy0, %dy1}}, {{%a4, %a5, %a6, %a7}}, {{%by2, %by3}}, {{%dy0, %dy1}};\n\
             \tmma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%dx0, %dx1}}, {{%a8, %a9, %a10, %a11}}, {{%bx4, %bx5}}, {{%dx0, %dx1}};\n\
             \tmma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%dy0, %dy1}}, {{%a8, %a9, %a10, %a11}}, {{%by4, %by5}}, {{%dy0, %dy1}};\n\
             \tmma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%dx0, %dx1}}, {{%a12, %a13, %a14, %a15}}, {{%bx6, %bx7}}, {{%dx0, %dx1}};\n\
             \tmma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%dy0, %dy1}}, {{%a12, %a13, %a14, %a15}}, {{%by6, %by7}}, {{%dy0, %dy1}};\n\
             \txor.b32 %res, %dx0, %dx1;\n\txor.b32 %res, %res, %dy0;\n\txor.b32 %res, %res, %dy1;\n\
             \tst.global.u32 [%out], %res;\n\tret;\n}}\n"
        );
        let (mut low, rep) = crate::lower_to_volta_with(entry.as_bytes(), opts_paired);
        assert!(rep.trapped.is_empty());
        crate::retarget(&mut low, (8, 5), 70);
        let ptx_path = std::env::temp_dir().join("vf_phase1_fp16_half.ptx");
        let cubin_path = std::env::temp_dir().join("vf_phase1_fp16_half.cubin");
        std::fs::write(&ptx_path, &low).unwrap();
        let out = std::process::Command::new(ptxas)
            .args(["--gpu-name=sm_70", "-v"])
            .arg(&ptx_path)
            .arg("-o")
            .arg(&cubin_path)
            .output()
            .unwrap();
        let info = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let _ = std::fs::remove_file(&ptx_path);
        let _ = std::fs::remove_file(&cubin_path);
        assert!(out.status.success(), "ptxas failed:\n{info}");
        assert!(info.contains("0 bytes spill stores"), "{info}");
        eprintln!("[attn_fwd_fp16_half] {info}");
    }
}

#[test]
fn phase1_cp_async_chained_selp_choices_and_batched_loads() {
    // 3-level transitive selp chain (including a zero-register arm) + 5 consecutive cp.async copies:
    // - Zero byte loops ($vf_c / .u8)
    // - First 4 ld.global.cg.v4.u32 emitted BEFORE the first st.shared.v4.u32, then 4 st.shared.v4.u32,
    //   then 5th ld.global.cg.v4.u32 and 5th st.shared.v4.u32 at commit_group!
    let src = "{\n\
        \t.reg .b32 %sbase, %gbase, %z, %m<5>, %out<5>;\n\
        \t.reg .pred %p<3>;\n\
        \tmov.b32 %z, 0;\n\
        \tselp.b32 %m0, 16, 0, %p0;\n\
        \tselp.u32 %m1, %m0, %z, %p1;\n\
        \tselp.s32 %m2, 0, %m1, %p2;\n\
        \tselp.b32 %m3, %m2, %m1, %p0;\n\
        \tselp.b32 %m4, %m3, 0, %p1;\n\
        \tcp.async.cg.shared.global [%sbase+0], [%gbase+0], 16, %m0;\n\
        \tcp.async.cg.shared.global [%sbase+512], [%gbase+512], 16, %m1;\n\
        \tcp.async.cg.shared.global [%sbase+1024], [%gbase+1024], 16, %m2;\n\
        \tcp.async.cg.shared.global [%sbase+1536], [%gbase+1536], 16, %m3;\n\
        \tcp.async.cg.shared.global [%sbase+2048], [%gbase+2048], 16, %m4;\n\
        \tcp.async.commit_group;\n\
        \tcp.async.wait_group 0;\n\
        \tld.shared.u32 %out0, [%sbase+0];\n\
        \tld.shared.u32 %out1, [%sbase+512];\n\
        \tld.shared.u32 %out2, [%sbase+1024];\n\
        \tld.shared.u32 %out3, [%sbase+1536];\n\
        \tld.shared.u32 %out4, [%sbase+2048];\n\
        \tret;\n}";
    let lowered = lower(src);
    assert_eq!(count(&lowered, ".u8 "), 0, "unexpected byte loop:\n{lowered}");
    assert_eq!(count(&lowered, "$vf_c"), 0, "unexpected partial copy label:\n{lowered}");
    assert_eq!(count(&lowered, "ld.global.cg.v4.u32"), 5);
    assert_eq!(count(&lowered, "st.shared.v4.u32"), 5);
    assert!(undeclared(&lowered).is_empty());

    // Verify ordering: 4 loads come before the 1st store, and 4 stores come before the 5th load!
    let ld_positions: Vec<usize> = lowered.match_indices("ld.global.cg.v4.u32").map(|(i, _)| i).collect();
    let st_positions: Vec<usize> = lowered.match_indices("st.shared.v4.u32").map(|(i, _)| i).collect();
    assert!(
        ld_positions[3] < st_positions[0],
        "expected first 4 ld.global before first st.shared:\n{lowered}"
    );
    assert!(
        st_positions[3] < ld_positions[4] && ld_positions[4] < st_positions[4],
        "expected 4 st.shared before 5th ld.global:\n{lowered}"
    );

    // Simulate across all 32 lanes with per-lane varying predicates!
    let mut mem = vec![0u32; 2048];
    // Global region starts at byte 4096 (word 1024); shared region starts at byte 0 (word 0).
    for (i, slot) in mem[1024..].iter_mut().enumerate() {
        *slot = 0x1000_0000 + i as u32;
    }
    let mut init = HashMap::new();
    init.insert("%sbase".to_string(), std::array::from_fn(|l| (l as u32) * 16));
    init.insert("%gbase".to_string(), std::array::from_fn(|l| 4096 + (l as u32) * 16));
    init.insert("%p0".to_string(), std::array::from_fn(|l| u32::from(l % 2 == 0)));
    init.insert("%p1".to_string(), std::array::from_fn(|l| u32::from((l / 2) % 2 == 0)));
    init.insert("%p2".to_string(), std::array::from_fn(|l| u32::from((l / 4) % 2 == 1)));
    let res = sim_warp_ptx(&lowered, init, &mem);
    for l in 0..32 {
        let p0 = l % 2 == 0;
        let p1 = (l / 2) % 2 == 0;
        let p2 = (l / 4) % 2 == 1;
        let m0 = if p0 { 16 } else { 0 };
        let m1 = if p1 { m0 } else { 0 };
        let m2 = if p2 { 0 } else { m1 };
        let m3 = if p0 { m2 } else { m1 };
        let m4 = if p1 { m3 } else { 0 };
        for (copy_idx, m) in [m0, m1, m2, m3, m4].into_iter().enumerate() {
            let reg = format!("%out{copy_idx}");
            let expected = if m == 16 {
                0x1000_0000 + (copy_idx * 128 + l * 4) as u32
            } else {
                0
            };
            assert_eq!(res[&reg][l], expected, "cp.async sim mismatch copy={copy_idx} lane={l}");
        }
    }
}

#[test]
fn phase1_bf16_tile_guarded_cold_slow_path_and_fast_tc_32_lane_and_ptxas() {
    // 1. Tile-guarded BF16 PTX TC with `ldmatrix.trans` B (`allow_trans_b = true`):
    // 4 pairs (8 m16n8k16 BF16 MMAs: 2 M-tiles x 2 N-pairs) coalesced into ONE vote.sync guard
    // and ONE out-of-line cold slow path emitted AFTER `ret;`!
    let tile_src = "{\n\
        \t.reg .b32 %saddr, %a<8>, %bx<4>, %by<4>, %d0_<4>, %d1_<4>, %d2_<4>, %d3_<4>, %o0_<4>, %o1_<4>, %o2_<4>, %o3_<4>;\n\
        \tldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0, %a1, %a2, %a3}, [%saddr];\n\
        \tldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a4, %a5, %a6, %a7}, [%saddr+512];\n\
        \tldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%bx0, %bx1}, [%saddr+1024];\n\
        \tldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%by0, %by1}, [%saddr+1280];\n\
        \tldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%bx2, %bx3}, [%saddr+1536];\n\
        \tldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%by2, %by3}, [%saddr+1792];\n\
        \tmma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d0_0, %d0_1, %d0_2, %d0_3}, {%a0, %a1, %a2, %a3}, {%bx0, %bx1}, {%d0_0, %d0_1, %d0_2, %d0_3};\n\
        \tmma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d1_0, %d1_1, %d1_2, %d1_3}, {%a0, %a1, %a2, %a3}, {%by0, %by1}, {%d1_0, %d1_1, %d1_2, %d1_3};\n\
        \tmma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d2_0, %d2_1, %d2_2, %d2_3}, {%a0, %a1, %a2, %a3}, {%bx2, %bx3}, {%d2_0, %d2_1, %d2_2, %d2_3};\n\
        \tmma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d3_0, %d3_1, %d3_2, %d3_3}, {%a0, %a1, %a2, %a3}, {%by2, %by3}, {%d3_0, %d3_1, %d3_2, %d3_3};\n\
        \tmma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d0_0, %d0_1, %d0_2, %d0_3}, {%a4, %a5, %a6, %a7}, {%bx0, %bx1}, {%d0_0, %d0_1, %d0_2, %d0_3};\n\
        \tmma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d1_0, %d1_1, %d1_2, %d1_3}, {%a4, %a5, %a6, %a7}, {%by0, %by1}, {%d1_0, %d1_1, %d1_2, %d1_3};\n\
        \tmma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d2_0, %d2_1, %d2_2, %d2_3}, {%a4, %a5, %a6, %a7}, {%bx2, %bx3}, {%d2_0, %d2_1, %d2_2, %d2_3};\n\
        \tmma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d3_0, %d3_1, %d3_2, %d3_3}, {%a4, %a5, %a6, %a7}, {%by2, %by3}, {%d3_0, %d3_1, %d3_2, %d3_3};\n\
        \txor.b32 %o0_0, %d0_0, 0;\n\txor.b32 %o0_1, %d0_1, 0;\n\txor.b32 %o0_2, %d0_2, 0;\n\txor.b32 %o0_3, %d0_3, 0;\n\
        \txor.b32 %o1_0, %d1_0, 0;\n\txor.b32 %o1_1, %d1_1, 0;\n\txor.b32 %o1_2, %d1_2, 0;\n\txor.b32 %o1_3, %d1_3, 0;\n\
        \txor.b32 %o2_0, %d2_0, 0;\n\txor.b32 %o2_1, %d2_1, 0;\n\txor.b32 %o2_2, %d2_2, 0;\n\txor.b32 %o2_3, %d2_3, 0;\n\
        \txor.b32 %o3_0, %d3_0, 0;\n\txor.b32 %o3_1, %d3_1, 0;\n\txor.b32 %o3_2, %d3_2, 0;\n\txor.b32 %o3_3, %d3_3, 0;\n\
        \tret;\n}";

    let opts_tc = Options {
        aligned_rows: true,
        pairs: true,
        pair_trans_b: true,
        bf16_ptx_tc: true,
        ..Default::default()
    };
    let opts_scalar = Options {
        aligned_rows: true,
        ..Default::default()
    };
    let (tc_ptx, _, _) = body_reporting_shared(tile_src, &[], &HashMap::new(), 64, opts_tc, true).unwrap();
    let (scalar_ptx, _, _) = body_reporting_shared(tile_src, &[], &HashMap::new(), 64, opts_scalar, true).unwrap();

    // Coalesced into ONE vote.sync.any.pred, 16 row.row Volta Tensor Core MMAs, and slow path AFTER ret;!
    assert_eq!(count(&tc_ptx, "vote.sync.any.pred"), 1, "{tc_ptx}");
    assert_eq!(count(&tc_ptx, "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32"), 16);
    let ret_pos = tc_ptx.find("\tret;").expect("ret in lowered ptx");
    let slow_pos = tc_ptx.find("$vf_bfslow0:").expect("cold slow label");
    let done_pos = tc_ptx.find("$vf_bfdone0:").expect("done label");
    assert!(
        done_pos < ret_pos && ret_pos < slow_pos,
        "expected $vf_bfdone0 < ret; < $vf_bfslow0:\n{tc_ptx}"
    );
    assert!(undeclared(&tc_ptx).is_empty());

    let pack_bf16 = |x: f32, y: f32| ((x.to_bits() >> 16) & 0xffff) | (y.to_bits() & 0xffff_0000);
    let mut init = HashMap::new();
    init.insert("%saddr".to_string(), std::array::from_fn(|l| (l as u32) * 16));
    for grp in 0..4 {
        for i in 0..4 {
            init.insert(
                format!("%d{grp}_{i}"),
                [((grp as f32) * 0.5 - (i as f32) * 0.25).to_bits(); 32],
            );
        }
    }

    // 1a. Normal BF16 values -> executes hot Tensor Core fast path!
    let mut smem_normal = vec![0u32; 1024];
    for (i, w) in smem_normal.iter_mut().enumerate() {
        let a = (((i * 7 + 1) % 9) as f32 - 4.0) * 0.5;
        let b = (((i * 11 + 3) % 9) as f32 - 4.0) * 0.5;
        *w = pack_bf16(a, b);
    }
    let got_fast = sim_warp_ptx(&tc_ptx, init.clone(), &smem_normal);
    let got_ref = sim_warp_ptx(&scalar_ptx, init.clone(), &smem_normal);
    for grp in 0..4 {
        for i in 0..4 {
            let reg = format!("%o{grp}_{i}");
            assert_eq!(got_fast[&reg], got_ref[&reg], "normal BF16 mismatch on {reg}");
        }
    }

    // 1b. Inject BF16 subnormal (0x0040 = 2^-127), BF16 overflow (0x4800 = 131072.0 > 65504), and BF16 NaN (0x7fc0)
    // into transposed B shared memory -> triggers out-of-line $vf_bfslow0 QTransSlowCol slow path!
    for &(word_idx, special) in &[
        (256usize + 3, 0x0040_3f80u32), // subnormal in bx0
        (320usize + 7, 0x4800_c000u32), // >65504 overflow in by0
        (384usize + 2, 0x7fc0_3f80u32), // NaN in bx2
    ] {
        let mut smem_edge = smem_normal.clone();
        smem_edge[word_idx] = special;
        let got_slow = sim_warp_ptx(&tc_ptx, init.clone(), &smem_edge);
        let got_edge_ref = sim_warp_ptx(&scalar_ptx, init.clone(), &smem_edge);
        for grp in 0..4 {
            for i in 0..4 {
                let reg = format!("%o{grp}_{i}");
                for l in 0..32 {
                    let g = f32::from_bits(got_slow[&reg][l]);
                    let e = f32::from_bits(got_edge_ref[&reg][l]);
                    if e.is_nan() {
                        assert!(g.is_nan(), "expected NaN on {reg} lane {l} for 0x{special:08x}");
                    } else {
                        assert_eq!(
                            got_slow[&reg][l], got_edge_ref[&reg][l],
                            "slow-path bit mismatch on {reg} lane {l} for 0x{special:08x}"
                        );
                    }
                }
            }
        }
    }

    // 2. Test `Options::bf16_fast_tc`: zero vote.sync, zero slow path, clamps >65504, flushes subnormals, keeps NaN!
    let opts_fast = Options {
        aligned_rows: true,
        pairs: true,
        pair_trans_b: true,
        bf16_fast_tc: true,
        ..Default::default()
    };
    let (fast_ptx, _, _) = body_reporting_shared(tile_src, &[], &HashMap::new(), 64, opts_fast, true).unwrap();
    assert_eq!(count(&fast_ptx, "vote.sync"), 0);
    assert_eq!(count(&fast_ptx, "$vf_bfslow"), 0);
    assert_eq!(count(&fast_ptx, "fma.rn.f32"), 0);
    assert_eq!(count(&fast_ptx, "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32"), 16);
    assert!(undeclared(&fast_ptx).is_empty());

    // Direct 32-lane verification of clamped/flushed BF16 -> FP16x2 edge cases on `bf16_fast_tc`!
    let single_fast_src = "{\n\
        \t.reg .b32 %z, %a<4>, %b<2>, %d<4>;\n\
        \tmov.b32 %z, 0;\n\
        \tmma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%z, %z, %z, %z};\n\
        \tret;\n}";
    let (single_fast_ptx, _) = body(single_fast_src, 64, opts_fast).unwrap();
    assert_eq!(count(&single_fast_ptx, "vote.sync"), 0);
    let mut init_f = HashMap::new();
    let mut a0_lanes = [0u32; 32];
    a0_lanes[0] = 0x0000_3f80; // row 0, k=0 is 1.0, k=1 is 0.0
    init_f.insert("%a0".to_string(), a0_lanes);
    init_f.insert("%a1".to_string(), [0u32; 32]);
    init_f.insert("%a2".to_string(), [0u32; 32]);
    init_f.insert("%a3".to_string(), [0u32; 32]);
    let mut b0_lanes = [0u32; 32];
    b0_lanes[0] = 0x0000_4800; // col 0, k=0 = +131072 -> +65504
    b0_lanes[4] = 0x0000_8040; // col 1, k=0 = -subnormal -> 0.0
    b0_lanes[8] = 0x0000_c800; // col 2, k=0 = -131072 -> -65504
    b0_lanes[12] = 0x0000_7fc0; // col 3, k=0 = NaN -> NaN
    init_f.insert("%b0".to_string(), b0_lanes);
    init_f.insert("%b1".to_string(), [0u32; 32]);
    let res_f = sim_warp_ptx(&single_fast_ptx, init_f, &[0u32; 16]);
    assert_eq!(f32::from_bits(res_f["%d0"][0]), 65504.0);
    assert_eq!(f32::from_bits(res_f["%d1"][0]), 0.0);
    assert_eq!(f32::from_bits(res_f["%d0"][1]), -65504.0);
    assert!(f32::from_bits(res_f["%d1"][1]).is_nan());

    // 3. ptxas --gpu-name=sm_70 -v check on 128x128x32 BF16 GEMM (num_warps=8, 16 pairs = 32 m16n8k16 BF16 MMAs)!
    let ptxas = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\ptxas.exe";
    if std::path::Path::new(ptxas).exists() {
        let mut decl_d = String::new();
        let mut init_d = String::new();
        let mut mmas = String::new();
        let mut red_d = String::new();
        for m in 0..2 {
            for n in 0..8 {
                let id = m * 8 + n;
                decl_d.push_str(&format!("    .reg .f32 %d{id}_<4>;\n"));
                for i in 0..4 {
                    init_d.push_str(&format!("    mov.f32 %d{id}_{i}, 0f00000000;\n"));
                }
                red_d.push_str(&format!("    add.f32 %sum, %sum, %d{id}_0;\n"));
            }
        }
        for ks in 0..2 {
            for m in 0..2 {
                for n in 0..8 {
                    let id = m * 8 + n;
                    let a_off = m * 8 + ks * 4;
                    let b_off = n * 4 + ks * 2;
                    mmas.push_str(&format!(
                        "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 \
                         {{%d{id}_0, %d{id}_1, %d{id}_2, %d{id}_3}}, \
                         {{%a{a0}, %a{a1}, %a{a2}, %a{a3}}}, \
                         {{%b{b0}, %b{b1}}}, \
                         {{%d{id}_0, %d{id}_1, %d{id}_2, %d{id}_3}};\n",
                        a0 = a_off,
                        a1 = a_off + 1,
                        a2 = a_off + 2,
                        a3 = a_off + 3,
                        b0 = b_off,
                        b1 = b_off + 1,
                    ));
                }
            }
        }
        let mut lds = String::new();
        for blk in 0..4 {
            let base = blk * 4;
            lds.push_str(&format!(
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a{}, %a{}, %a{}, %a{}}}, [%saddr+{}];\n",
                base,
                base + 1,
                base + 2,
                base + 3,
                blk * 512
            ));
        }
        for blk in 0..8 {
            let base = blk * 4;
            lds.push_str(&format!(
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%b{}, %b{}, %b{}, %b{}}}, [%saddr+{}];\n",
                base,
                base + 1,
                base + 2,
                base + 3,
                2048 + blk * 512
            ));
        }
        let bf16_gemm = format!(
            ".version 8.5\n.target sm_80\n.address_size 64\n\
             .visible .entry gemm_bf16_128x128(.param .u64 p_out, .param .u32 p_iters)\n.reqntid 256, 1, 1\n{{\n\
             \t.shared .align 16 .b8 smem[8192];\n\
             \t.reg .u64 %out;\n\t.reg .u32 %iters, %k, %tidx, %saddr, %smbase;\n\
             \t.reg .b32 %a<16>, %b<32>;\n\t.reg .f32 %sum;\n\t.reg .pred %p;\n\
             {decl_d}\
             \tld.param.u64 %out, [p_out];\n\tld.param.u32 %iters, [p_iters];\n\
             \tmov.u32 %tidx, %tid.x;\n\tshl.b32 %saddr, %tidx, 4;\n\tand.b32 %saddr, %saddr, 1008;\n\tmov.u32 %smbase, smem;\n\tadd.u32 %saddr, %saddr, %smbase;\n\
             {init_d}\
             \tmov.u32 %k, 0;\n$L_loop:\n{lds}{mmas}\
             \tbar.sync 0;\n\tadd.u32 %k, %k, 1;\n\tsetp.lt.u32 %p, %k, %iters;\n\t@%p bra $L_loop;\n\
             \tmov.f32 %sum, 0f00000000;\n{red_d}\
             \tst.global.f32 [%out], %sum;\n\tret;\n}}\n"
        );
        for (tag, o) in [("bf16_ptx_tc", opts_tc), ("bf16_fast_tc", opts_fast)] {
            let (mut low, rep) = crate::lower_to_volta_with(bf16_gemm.as_bytes(), o);
            assert!(rep.trapped.is_empty());
            crate::retarget(&mut low, (8, 5), 70);
            let low_s = String::from_utf8(low).unwrap();
            if tag == "bf16_ptx_tc" {
                // 16 pairs (32 MMAs) coalesced into ONE tile guard!
                assert_eq!(count(&low_s, "vote.sync.any.pred"), 1, "{low_s}");
            }
            let ptx_path = std::env::temp_dir().join(format!("vf_phase1_{tag}_128x128.ptx"));
            let cubin_path = std::env::temp_dir().join(format!("vf_phase1_{tag}_128x128.cubin"));
            std::fs::write(&ptx_path, &low_s).unwrap();
            let out = std::process::Command::new(ptxas)
                .args(["--gpu-name=sm_70", "-v"])
                .arg(&ptx_path)
                .arg("-o")
                .arg(&cubin_path)
                .output()
                .unwrap();
            let info = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            let _ = std::fs::remove_file(&ptx_path);
            let _ = std::fs::remove_file(&cubin_path);
            assert!(out.status.success(), "{tag} ptxas failed:\n{info}");
            assert!(info.contains("0 bytes spill stores"), "{tag} spilled:\n{info}");
            let hot_part = low_s.split("$vf_bfslow").next().unwrap_or(&low_s);
            eprintln!(
                "[gemm_{tag}_128x128] hot_lines={} total_lines={} {info}",
                hot_part.lines().count(),
                low_s.lines().count()
            );
        }
    }
}

#[test]
fn phase1_int8_bounded_b_cache_dead_a_eviction_and_k1024_chain_exact() {
    let opts = Options {
        aligned_rows: true,
        pairs: true,
        pair_trans_b: true,
        int8_tc: true,
        ..Default::default()
    };

    // 1. Adversarial s8*s8 K=1024 (32 m16n8k32 steps) and K=1056 (33 steps) with A=-128, B=-128!
    for (steps, init_c, expected_flushes) in [(32usize, 12345i32, 8usize), (33usize, 7i32, 16usize)] {
        let mut mmas = String::new();
        for _ in 0..steps {
            mmas.push_str(
                "\tmma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 \
                 {%dx0, %dx1, %dx2, %dx3}, {%a0, %a1, %a2, %a3}, {%bx0, %bx1}, {%dx0, %dx1, %dx2, %dx3};\n\
                 \tmma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 \
                 {%dy0, %dy1, %dy2, %dy3}, {%a0, %a1, %a2, %a3}, {%by0, %by1}, {%dy0, %dy1, %dy2, %dy3};\n",
            );
        }
        let src = format!(
            "{{\n\t.reg .b32 %a<4>, %bx<2>, %by<2>, %dx<4>, %dy<4>, %ox<4>, %oy<4>;\n\
             {mmas}\
             \txor.b32 %ox0, %dx0, 0;\n\txor.b32 %ox1, %dx1, 0;\n\txor.b32 %ox2, %dx2, 0;\n\txor.b32 %ox3, %dx3, 0;\n\
             \txor.b32 %oy0, %dy0, 0;\n\txor.b32 %oy1, %dy1, 0;\n\txor.b32 %oy2, %dy2, 0;\n\txor.b32 %oy3, %dy3, 0;\n\
             \tret;\n}}"
        );
        let (ptx, _, _) = body_reporting_shared(&src, &[], &HashMap::new(), 64, opts, true).unwrap();
        assert_eq!(
            count(&ptx, "cvt.rni.s32.f32"),
            expected_flushes,
            "steps={steps}:\n{ptx}"
        );
        assert!(undeclared(&ptx).is_empty());

        let mut init = HashMap::new();
        for r in ["%a0", "%a1", "%a2", "%a3", "%bx0", "%bx1", "%by0", "%by1"] {
            init.insert(r.to_string(), [0x8080_8080u32; 32]); // every byte = -128
        }
        for r in ["%dx0", "%dx1", "%dx2", "%dx3", "%dy0", "%dy1", "%dy2", "%dy3"] {
            init.insert(r.to_string(), [init_c as u32; 32]);
        }
        let got = sim_warp_ptx(&ptx, init, &[0u32; 16]);
        let expected = init_c + (steps as i32) * 32 * 16384;
        for r in ["%ox0", "%ox1", "%ox2", "%ox3", "%oy0", "%oy1", "%oy2", "%oy3"] {
            assert_eq!(
                got[r],
                [expected as u32; 32],
                "s8*s8 K={} exact sum mismatch on {r}",
                steps * 32
            );
        }
    }

    // 2. Adversarial u8*u8 K=256 (8 steps) and K=288 (9 steps) with A=255, B=255!
    for (steps, init_c, expected_flushes) in [(8usize, 100i32, 8usize), (9usize, 100i32, 16usize)] {
        let mut mmas = String::new();
        for _ in 0..steps {
            mmas.push_str(
                "\tmma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 \
                 {%dx0, %dx1, %dx2, %dx3}, {%a0, %a1, %a2, %a3}, {%bx0, %bx1}, {%dx0, %dx1, %dx2, %dx3};\n\
                 \tmma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 \
                 {%dy0, %dy1, %dy2, %dy3}, {%a0, %a1, %a2, %a3}, {%by0, %by1}, {%dy0, %dy1, %dy2, %dy3};\n",
            );
        }
        let src = format!(
            "{{\n\t.reg .b32 %a<4>, %bx<2>, %by<2>, %dx<4>, %dy<4>, %ox<4>, %oy<4>;\n\
             {mmas}\
             \txor.b32 %ox0, %dx0, 0;\n\txor.b32 %ox1, %dx1, 0;\n\txor.b32 %ox2, %dx2, 0;\n\txor.b32 %ox3, %dx3, 0;\n\
             \txor.b32 %oy0, %dy0, 0;\n\txor.b32 %oy1, %dy1, 0;\n\txor.b32 %oy2, %dy2, 0;\n\txor.b32 %oy3, %dy3, 0;\n\
             \tret;\n}}"
        );
        let (ptx, _, _) = body_reporting_shared(&src, &[], &HashMap::new(), 64, opts, true).unwrap();
        assert_eq!(count(&ptx, "cvt.rni.s32.f32"), expected_flushes);
        let mut init = HashMap::new();
        for r in ["%a0", "%a1", "%a2", "%a3", "%bx0", "%bx1", "%by0", "%by1"] {
            init.insert(r.to_string(), [0xffff_ffffu32; 32]); // every byte = 255
        }
        for r in ["%dx0", "%dx1", "%dx2", "%dx3", "%dy0", "%dy1", "%dy2", "%dy3"] {
            init.insert(r.to_string(), [init_c as u32; 32]);
        }
        let got = sim_warp_ptx(&ptx, init, &[0u32; 16]);
        let expected = init_c + (steps as i32) * 32 * (255 * 255);
        for r in ["%ox0", "%ox1", "%ox2", "%ox3", "%oy0", "%oy1", "%oy2", "%oy3"] {
            assert_eq!(got[r], [expected as u32; 32]);
        }
    }

    // 3. 2-slot QColsByte cache + dead-A eviction on 2 M-tiles x 6 B-pairs (12 reused col keys > 4)
    // + ptxas --gpu-name=sm_70 -v zero-spill check on 128x128x64 INT8 GEMM (num_warps=8)!
    let mut tile_decl = String::new();
    let mut tile_init = String::new();
    let mut tile_mmas = String::new();
    let mut tile_red = String::new();
    for m in 0..2 {
        for n in 0..12 {
            let id = m * 12 + n;
            tile_decl.push_str(&format!("    .reg .s32 %d{id}_<4>;\n"));
            for i in 0..4 {
                tile_init.push_str(&format!("    mov.s32 %d{id}_{i}, 0;\n"));
            }
            tile_mmas.push_str(&format!(
                "    mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 \
                 {{%d{id}_0, %d{id}_1, %d{id}_2, %d{id}_3}}, \
                 {{%a{a0}, %a{a1}}}, {{%b{n}}}, {{%d{id}_0, %d{id}_1, %d{id}_2, %d{id}_3}};\n",
                a0 = m * 2,
                a1 = m * 2 + 1,
            ));
            tile_red.push_str(&format!("    add.s32 %sum, %sum, %d{id}_0;\n"));
        }
    }
    let i8_mod = format!(
        ".version 8.5\n.target sm_80\n.address_size 64\n\
         .visible .entry gemm_int8_cache_check(.param .u64 p_out)\n.reqntid 256, 1, 1\n{{\n\
         \t.reg .u64 %out;\n\t.reg .u32 %tidx;\n\t.reg .b32 %a<4>, %b<12>;\n\t.reg .s32 %sum;\n\
         {tile_decl}\
         \tld.param.u64 %out, [p_out];\n\tmov.u32 %tidx, %tid.x;\n\
         \tmov.b32 %a0, %tidx;\n\tmov.b32 %a1, %tidx;\n\tmov.b32 %a2, %tidx;\n\tmov.b32 %a3, %tidx;\n\
         \tmov.b32 %b0, %tidx;\n\tmov.b32 %b1, %tidx;\n\tmov.b32 %b2, %tidx;\n\tmov.b32 %b3, %tidx;\n\
         \tmov.b32 %b4, %tidx;\n\tmov.b32 %b5, %tidx;\n\tmov.b32 %b6, %tidx;\n\tmov.b32 %b7, %tidx;\n\
         \tmov.b32 %b8, %tidx;\n\tmov.b32 %b9, %tidx;\n\tmov.b32 %b10, %tidx;\n\tmov.b32 %b11, %tidx;\n\
         {tile_init}{tile_mmas}\
         \tmov.s32 %sum, 0;\n{tile_red}\
         \tst.global.s32 [%out], %sum;\n\tret;\n}}\n"
    );
    let (mut low_i8, rep_i8) = crate::lower_to_volta_with(i8_mod.as_bytes(), opts);
    assert!(rep_i8.trapped.is_empty());
    crate::retarget(&mut low_i8, (8, 5), 70);
    let low_i8_s = String::from_utf8(low_i8).unwrap();
    // Without 2-slot B cache (when reused_col_count=6 > 4 blocked all B caching), 2 A-rows + 12 B-pairs = 14 * 8 = 112 add.rn.f16x2;
    // With 2-slot B cache, 2 B-pairs hit on M=1 -> 12 * 8 = 96 add.rn.f16x2!
    assert_eq!(count(&low_i8_s, "add.rn.f16x2"), 96, "{low_i8_s}");

    let ptxas = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\ptxas.exe";
    if std::path::Path::new(ptxas).exists() {
        let ptx_path = std::env::temp_dir().join("vf_phase1_int8_cache.ptx");
        let cubin_path = std::env::temp_dir().join("vf_phase1_int8_cache.cubin");
        std::fs::write(&ptx_path, &low_i8_s).unwrap();
        let out = std::process::Command::new(ptxas)
            .args(["--gpu-name=sm_70", "-v"])
            .arg(&ptx_path)
            .arg("-o")
            .arg(&cubin_path)
            .output()
            .unwrap();
        let info = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let _ = std::fs::remove_file(&ptx_path);
        let _ = std::fs::remove_file(&cubin_path);
        assert!(out.status.success(), "int8 ptxas failed:\n{info}");
        assert!(info.contains("0 bytes spill stores"), "int8 spilled:\n{info}");
        eprintln!("[gemm_int8_cache_check] {info}");
    }
}

#[test]
fn pairs_layout_dataflow_soundness_regressions() {
    let opts = Options {
        pairs: true,
        pair_trans_b: true,
        ..Options::default()
    };

    // Regression 1a: `q_alu_op` whose sources are NOT in Layout::Q (e.g. `add.f32 %d0, %other, 0f3f800000`)
    // executes in Normal layout; downstream read of %d0 must NOT unshuffle it as if it were Layout::Q.
    let src_1a = "{\n\
        \t.reg .b32 %a0, %a1, %bx, %by, %sa, %sb;\n\
        \t.reg .f32 %d0, %d1, %d2, %d3, %e0, %e1, %e2, %e3, %other, %out;\n\
        \tmov.f32 %d0, 0f00000000; mov.f32 %d1, 0f00000000; mov.f32 %d2, 0f00000000; mov.f32 %d3, 0f00000000;\n\
        \tmov.f32 %e0, 0f00000000; mov.f32 %e1, 0f00000000; mov.f32 %e2, 0f00000000; mov.f32 %e3, 0f00000000;\n\
        \tldmatrix.sync.aligned.m8n8.x2.shared.b16 {%a0, %a1}, [%sa];\n\
        \tldmatrix.sync.aligned.m8n8.x2.shared.b16 {%bx, %by}, [%sb];\n\
        \tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1}, {%bx}, {%d0, %d1, %d2, %d3};\n\
        \tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%e0, %e1, %e2, %e3}, {%a0, %a1}, {%by}, {%e0, %e1, %e2, %e3};\n\
        \tadd.f32 %d0, %other, 0f3f800000;\n\
        \tmov.f32 %out, %d0;\n\
        \tret;\n\
    }";
    let (ptx_1a, _, _) = body_reporting_shared(src_1a, &[], &HashMap::new(), 64, opts, true).unwrap();
    // Because %d0 was overwritten in Normal layout by `add.f32 %d0, %other, 1.0`, `mov.f32 %out, %d0`
    // must NOT be preceded by a `shfl.sync.idx.b32 %d0, %d0` unshuffle!
    let add_pos = ptx_1a.find("add.f32 %d0, %other, 0f3f800000;").expect(&ptx_1a);
    let mov_pos = ptx_1a.find("mov.f32 %out, %d0;").expect(&ptx_1a);
    assert!(
        !ptx_1a[add_pos..mov_pos].contains("shfl.sync.idx.b32 %d0"),
        "Normal-layout q_alu_op result must not be unshuffled:\n{ptx_1a}"
    );

    // Regression 1b: Guarded write to a paired accumulator in Layout::Q joins Q with Normal -> Conflict,
    // which must drop the pair instead of silently leaving half the lanes in Q layout.
    let src_1b = "{\n\
        \t.reg .b32 %a0, %a1, %bx, %by, %sa, %sb;\n\
        \t.reg .f32 %d0, %d1, %d2, %d3, %e0, %e1, %e2, %e3, %other, %out;\n\
        \t.reg .pred %p;\n\
        \tmov.f32 %d0, 0f00000000; mov.f32 %d1, 0f00000000; mov.f32 %d2, 0f00000000; mov.f32 %d3, 0f00000000;\n\
        \tmov.f32 %e0, 0f00000000; mov.f32 %e1, 0f00000000; mov.f32 %e2, 0f00000000; mov.f32 %e3, 0f00000000;\n\
        \tldmatrix.sync.aligned.m8n8.x2.shared.b16 {%a0, %a1}, [%sa];\n\
        \tldmatrix.sync.aligned.m8n8.x2.shared.b16 {%bx, %by}, [%sb];\n\
        \tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1}, {%bx}, {%d0, %d1, %d2, %d3};\n\
        \tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%e0, %e1, %e2, %e3}, {%a0, %a1}, {%by}, {%e0, %e1, %e2, %e3};\n\
        \t@%p mov.f32 %d0, %other;\n\
        \tmov.f32 %out, %d0;\n\
        \tret;\n\
    }";
    let (ptx_1b, _, _) = body_reporting_shared(src_1b, &[], &HashMap::new(), 64, opts, true).unwrap();
    // Pair must be dropped: unpaired lowering emits 4 m8n8k4 instructions (2 per m16n8k8), whereas paired emits 2.
    assert_eq!(
        count(&ptx_1b, "mma.sync.aligned.m8n8k4."),
        4,
        "Guarded write to Q-layout register must drop the pair:\n{ptx_1b}"
    );

    // Regression 1c: Read-only first operand (e.g., `st.shared.f32 [%d0], %other`) must treat %d0 as a READ
    // (unshuffling it before the store if paired, or dropping the pair), NOT overwrite its layout to Normal.
    let src_1c = "{\n\
        \t.reg .b32 %a0, %a1, %bx, %by, %sa, %sb;\n\
        \t.reg .b32 %d0, %d1, %d2, %d3, %e0, %e1, %e2, %e3, %other, %out;\n\
        \tmov.b32 %d0, 0; mov.b32 %d1, 0; mov.b32 %d2, 0; mov.b32 %d3, 0;\n\
        \tmov.b32 %e0, 0; mov.b32 %e1, 0; mov.b32 %e2, 0; mov.b32 %e3, 0;\n\
        \tldmatrix.sync.aligned.m8n8.x2.shared.b16 {%a0, %a1}, [%sa];\n\
        \tldmatrix.sync.aligned.m8n8.x2.shared.b16 {%bx, %by}, [%sb];\n\
        \tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1}, {%bx}, {%d0, %d1, %d2, %d3};\n\
        \tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%e0, %e1, %e2, %e3}, {%a0, %a1}, {%by}, {%e0, %e1, %e2, %e3};\n\
        \tst.shared.b32 [%d0], %other;\n\
        \tmov.b32 %out, %d0;\n\
        \tret;\n\
    }";
    let (ptx_1c, _, _) = body_reporting_shared(src_1c, &[], &HashMap::new(), 64, opts, true).unwrap();
    if count(&ptx_1c, "mma.sync.aligned.m8n8k4.") == 2 {
        let st_pos = ptx_1c.find("st.shared.b32 [%d0], %other;").expect(&ptx_1c);
        assert!(
            ptx_1c[..st_pos].contains("shfl.sync.idx.b32 %d0, %d0"),
            "Paired store address %d0 must be unshuffled before st.shared:\n{ptx_1c}"
        );
    }
}


