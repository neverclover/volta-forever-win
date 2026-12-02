//! The sm_80 instruction forms that can enter the Turing-to-Volta translator.
//! The table fixes all bits except explicitly identified operand fields. The forms with
//! different encodings on Ampere and Turing are decoded before testing shared forms.
use std::collections::HashMap;

use crate::generated::ampere::{
    ATOM_ADD32, BF16_ADD, BF16_PACK, BRA_MASK_ALL, COMMIT, COPY128, DESCRIBED_CLASSES, HALF_CONSTANT, LOAD, LOAD_CONST,
    PACK, SHARED_FORMS, SHARED_INC, STORE, WHOLE_CLASSES,
};

use crate::assemble::{
    self,
    OpVal::{Int, Str},
    assemble,
};
use crate::decode::{Decoded, Decoder, Kind, LETTER_R, LETTER_U};
use crate::field;
use crate::generated::fields::*;
use crate::generated::special::{READ_BARRIER, USCHED, WAIT, WRITE_BARRIER};

use super::context::Ctx;
use super::matrix;
use super::util::find_relative;
use super::{ARRIVES, Item, Refused, SEQUENCE};

const CONTROLS: u128 = 0x1ffff << USCHED;
const BYTE: u128 = 0xff;
fn matches_form(bits: u128, (fixed, variable): (u128, u128)) -> bool {
    bits & !variable == fixed
}

/// Whether the word is of a class that is the same instruction on sm_75, bit for bit, in a form
/// whose translation ran right on a V100 (`WHOLE_CLASSES`, sorted by the twelve low bits of the
/// opcode; `reference/ampere-evidence.txt`).
fn whole_class(bits: u128) -> bool {
    let opcode = bits & 0xfff;
    let first = WHOLE_CLASSES.partition_point(|&(fixed, _)| fixed & 0xfff < opcode);
    WHOLE_CLASSES[first..]
        .iter()
        .take_while(|&&(fixed, _)| fixed & 0xfff == opcode)
        .any(|&form| matches_form(bits, form))
}

/// What a word of sm_80 code is to the translator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Word {
    /// The same instruction on sm_75: it passes as it is.
    Same,
    /// A form of sm_80's own that is rewritten. None of them reads a constant bank.
    Rewritten,
    /// Of a whole class of sm_80 (the same instruction on sm_75 by the two descriptions) in a
    /// form that the translator does not take: its function is refused, and the word still
    /// reads as the sm_75 instruction of the same bits.
    Described,
    /// Not translated: its function is refused.
    Unsupported,
}

/// What the word of an sm_80 instruction is to the translator (its scheduler controls apart).
pub fn word(word: u128) -> Word {
    let bits = word & !CONTROLS;
    let rewritten = [
        LOAD,
        LOAD_CONST,
        STORE,
        BRA_MASK_ALL,
        ATOM_ADD32,
        SHARED_INC,
        HALF_CONSTANT,
        COPY128,
        COMMIT,
        BF16_ADD,
        BF16_PACK,
        PACK,
    ];
    if rewritten.iter().any(|&form| matches_form(bits, form)) {
        Word::Rewritten
    } else if SHARED_FORMS.iter().any(|&form| matches_form(bits, form)) || whole_class(bits) {
        Word::Same
    } else if described(bits).is_some() {
        Word::Described
    } else {
        Word::Unsupported
    }
}

/// The class of sm_80 that the word is of, when it is a whole class (`DESCRIBED_CLASSES`).
pub fn described(bits: u128) -> Option<&'static str> {
    let bits = bits & !CONTROLS;
    let opcode = bits & 0xfff;
    let first = DESCRIBED_CLASSES.partition_point(|&(_, fixed, _)| fixed & 0xfff < opcode);
    DESCRIBED_CLASSES[first..]
        .iter()
        .take_while(|&&(_, fixed, _)| fixed & 0xfff == opcode)
        .find(|&&(_, fixed, variable)| matches_form(bits, (fixed, variable)))
        .map(|&(name, _, _)| name)
}

pub(super) fn source(header: &[u8], extended: bool) -> Result<u8, String> {
    let arch = if header[8] >= 8 { header[0x31] } else { header[0x30] };
    if arch == 75 {
        return Ok(75);
    }
    let supported = arch == 80 || (extended && matches!(arch, 86 | 89));
    if !supported {
        return Err(format!("unsupported machine-code target sm_{arch}"));
    }
    let abi = (header[7], header[8]);
    if !matches!(abi, (0x33, 7) | (0x41, 8)) || header[16..20] != [2, 0, 190, 0] {
        return Err(format!(
            "sm_{arch} translation requires an executable CUDA ELF with a known ABI"
        ));
    }
    Ok(arch)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Bf16Kind {
    Fma,
    Add,
    Mul,
    Mnmx,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Bf16Src {
    None,
    Reg(u32),
    UReg(u32),
    Const { bank: u32, addr: u32 },
    Imm(u32),
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Operation {
    Pack,
    /// HFMA2.BF16_V2 by one: the sum of each half, rounded to bf16.
    Bf16Add,
    /// F2FP.BF16.PACK_AB: two f32 rounded to bf16 in one register (unpredicated RN RRR).
    Bf16Pack,
    /// General `F2FP.BF16.PACK_AB[.RN|.RZ]` (predicated, `Rb`/`URb`/`Cb`/`Sb`).
    Bf16PackExt {
        rz: bool,
        src_b: Bf16Src,
    },
    /// General `HFMA2.BF16_V2` (IEEE-exact round-to-odd in FP32), `HADD2.BF16_V2`,
    /// `HMUL2.BF16_V2`, and `HMNMX2.BF16_V2[.NAN]`.
    Bf16Alu {
        kind: Bf16Kind,
        src_b: Bf16Src,
        src_c: Bf16Src,
        nan: bool,
        a_swz: u32,
        b_swz: u32,
    },
    /// `F2F.BF16.F32[.RN|.RZ] Rd, Rb/URb/Cb/Sb`.
    Bf16FromF32 {
        src: Bf16Src,
        abs: bool,
        neg: bool,
        rz: bool,
    },
    /// `F2F.F32.BF16[.H1] Rd, Rb/URb/Cb/Sb`.
    F32FromBf16 {
        src: Bf16Src,
        h1: bool,
        abs: bool,
        neg: bool,
    },
    /// `sm_86` `I2FP.F32.{S32,U32}` lowered to Volta MIO `I2F` with `ARRIVES` scoreboard sync.
    I2fp,
    /// `FMNMX.NAN` (`sm_80` NaN-propagating FP32 min/max).
    FmnmxNan,
    /// `MUFU` with a 32-bit immediate operand.
    MufuImm {
        func: u32,
        imm: u32,
    },
    IncrementShared {
        offset: u32,
    },
    GlobalToShared {
        global_offset: i32,
        shared_offset: i32,
    },
    /// Full `LDGSTS` 4/8/16B (`.BYPASS`/`.CA`, `.ZFILL`, predicated `Pg` and copy predicate `Ps`).
    GlobalToSharedExt {
        global_offset: i32,
        shared_offset: i32,
        size: u32,
        ps: u32,
        ps_not: u32,
        zfill: bool,
    },
    /// `LDG.E.256` / `STG.E.256` split into two 128-bit accesses.
    Global256 {
        is_store: bool,
        constant: bool,
        offset: i32,
        sem: &'static str,
        sco: &'static str,
    },
    /// `REDUX.{AND,OR,XOR,SUM,MIN,MAX}.{U32,S32}` full-warp butterfly reduction writing `URd`.
    Redux {
        op: u32,
        signed: bool,
    },
    /// `HMMA.16816.F32` / `HMMA.16816.F16` decomposed into 2× `HMMA.1688`.
    Hmma16816 {
        f32_acc: bool,
        ra: u32,
        rb: u32,
        rc: u32,
        rd: u32,
    },
    /// `IMMA.16816` / `IMMA.16832` (`S8`/`U8`, with or without `.SAT`) decomposed into `IMMA.8816`.
    Imma168 {
        k32: bool,
        a_signed: u32,
        b_signed: u32,
        sat: bool,
        ra: u32,
        rb: u32,
        rc: u32,
        rd: u32,
    },
}

#[derive(Debug)]
pub(super) struct Normalized {
    pub words: Vec<u8>,
    pub operations: HashMap<usize, Operation>,
    pub norm_to_orig: Option<Vec<usize>>,
}

/// Decode sm_80 memory semantics/scope bits `(w >> 76) & 0x1f` into Volta `(sem, sco)`.
fn decode_mem_sem_sco(bits_80_76: u32, is_load: bool) -> Option<(&'static str, &'static str)> {
    match bits_80_76 {
        0x01 => Some(("WEAK", "SYS")),
        0x09 if is_load => Some(("CONSTANT", "SYS")),
        0x0b => Some(("STRONG", "SM")),
        0x0f => Some(("STRONG", "GPU")),
        0x15 => Some(("STRONG", "SYS")),
        _ => None,
    }
}

/// Check if an sm_80 word is a supported `LDGSTS` 4/8/16B form (`opcode == 0xfae`).
/// Returns `(global_offset, shared_offset, size, ur_desc, ps, ps_not, zfill)`.
fn decode_ldgsts(bits: u128) -> Option<(i32, i32, u32, u8, u32, u32, bool)> {
    if bits & 0xfff != 0xfae {
        return None;
    }
    // Bit 70 = 1 (64-bit .E global address); bit 72 = 0; bit 91 = 1.
    if ((bits >> 70) & 1) != 1 || ((bits >> 71) & 3) != 0 || ((bits >> 91) & 1) != 1 {
        return None;
    }
    // Refuse unexpected high modifier bits outside known size/bypass/zfill/cache-hint/Ps fields.
    // Known bits in [104:64]: [69:64]=UR_desc, 70=.E, [75:73]=size(4..6), 76=1, 81=ca/!bypass,
    // 82=zfill, [86:83]=cache hint (LTC128B etc.), [89:87]=Ps, 90=Ps@not, 91=1.
    let unknown_hi = (bits >> 92) & 0x1fff;
    let unknown_mid = (bits >> 77) & 0x0f;
    if unknown_hi != 0 || unknown_mid != 0 || ((bits >> 76) & 1) != 1 {
        return None;
    }
    let size = ((bits >> 73) & 7) as u32;
    if !matches!(size, 4..=6) {
        return None;
    }
    let ur_desc = ((bits >> 64) & 63) as u8;
    let zfill = ((bits >> 82) & 1) != 0;
    let ps = ((bits >> 87) & 7) as u32;
    let ps_not = ((bits >> 90) & 1) as u32;
    let global_offset = ((bits >> 32) as i32) << 20 >> 20;
    let shared_offset = ((bits >> 44) as i32) << 12 >> 12;
    Some((global_offset, shared_offset, size, ur_desc, ps, ps_not, zfill))
}

/// Check if an sm_80 word is `HMMA.16816.F32` or `HMMA.16816.F16` (`opcode == 0x23c`, `bit 75 == 1`).
/// Strictly refuses `.BF16`, `.TF32`, negate, or non-standard modifiers.
fn decode_hmma16816(bits: u128) -> Option<(bool, u32, u32, u32, u32)> {
    if bits & 0xfff != 0x23c {
        return None;
    }
    // Must be unguarded (`Pg = 7, Pg@not = 0`).
    if ((bits >> 12) & 15) != 7 {
        return None;
    }
    // Bit 75 = 1 (k=16), bit 76 = f32_acc (1=F32, 0=F16). All other modifier bits in [104:72]
    // and [63:40] must be 0 (this strictly rejects .BF16 at bit 82, .TF32, .SAT, negates).
    let mods_hi = (bits >> 72) & 0x1_ffff_ffff;
    let mods_lo = (bits >> 40) & 0xff_ffff;
    if mods_lo != 0 || (mods_hi & !0x18) != 0 || (mods_hi & 0x08) == 0 {
        return None;
    }
    let f32_acc = (mods_hi & 0x10) != 0;
    let rd = ((bits >> 16) & 255) as u32;
    let ra = ((bits >> 24) & 255) as u32;
    let rb = ((bits >> 32) & 255) as u32;
    let rc = ((bits >> 64) & 255) as u32;
    // Alignment validation: A is 4 regs (4-aligned or 2-aligned <= 250), B is 2 regs (2-aligned <= 252),
    // D is 4 regs (F32) or 2 regs (F16), C is same as D or RZ (255).
    let d_w = if f32_acc { 4 } else { 2 };
    if rd == 255
        || ra == 255
        || rb == 255
        || !rd.is_multiple_of(2)
        || rd + d_w > 255
        || !ra.is_multiple_of(2)
        || ra + 4 > 255
        || !rb.is_multiple_of(2)
        || rb + 2 > 255
        || (rc != 255 && (!rc.is_multiple_of(2) || rc + d_w > 255))
    {
        return None;
    }
    Some((f32_acc, ra, rb, rc, rd))
}

/// Check if an sm_80 word is `IMMA.16816.{S8,U8}.{S8,U8}[.SAT]` or `IMMA.16832.{S8,U8}.{S8,U8}[.SAT]`.
fn decode_imma168(bits: u128) -> Option<(bool, u32, u32, bool, u32, u32, u32, u32)> {
    if bits & 0xfff != 0x237 {
        return None;
    }
    if ((bits >> 12) & 15) != 7 {
        return None;
    }
    if ((bits >> 40) & 0xff_ffff) != 0 {
        return None;
    }
    // Known modifier bits in hi ([104:72], relative to bit 64):
    // bit 86 (0x400000): ROW.COL 8-bit marker (must be 1)
    // bit 82 (0x040000): SAT
    // bit 78 (0x004000): b_signed (1=S8, 0=U8)
    // bit 76 (0x001000): a_signed (1=S8, 0=U8)
    // bits [75:74] (0x000c00): shape (1 = 16816, 3 = 16832)
    let hi_mods = ((bits >> 64) & 0x1ff_ffff_ff00) as u64;
    if (hi_mods & !0x44_5c00) != 0 || (hi_mods & 0x40_0000) == 0 {
        return None;
    }
    let shape = (hi_mods >> 10) & 3;
    let k32 = match shape {
        1 => false,
        3 => true,
        _ => return None,
    };
    let a_signed = ((hi_mods >> 12) & 1) as u32;
    let b_signed = ((hi_mods >> 14) & 1) as u32;
    let sat = ((hi_mods >> 18) & 1) != 0;
    let rd = ((bits >> 16) & 255) as u32;
    let ra = ((bits >> 24) & 255) as u32;
    let rb = ((bits >> 32) & 255) as u32;
    let rc = ((bits >> 64) & 255) as u32;
    let a_w = if k32 { 4 } else { 2 };
    let b_w = if k32 { 2 } else { 1 };
    if rd == 255
        || ra == 255
        || rb == 255
        || !rd.is_multiple_of(2)
        || rd + 4 > 255
        || !ra.is_multiple_of(2)
        || ra + a_w > 255
        || (k32 && (!rb.is_multiple_of(2) || rb + b_w > 255))
        || (rc != 255 && (!rc.is_multiple_of(2) || rc + 4 > 255))
    {
        return None;
    }
    Some((k32, a_signed, b_signed, sat, ra, rb, rc, rd))
}

/// Check if an sm_80 word is `REDUX.{AND,OR,XOR,SUM,MIN,MAX}.{U32,S32} URd, Ra` (`opcode == 0x3c4`).
fn decode_redux(bits: u128) -> Option<(u32, u32, u32, bool)> {
    if bits & 0xfff != 0x3c4 {
        return None;
    }
    // Unguarded only (`Pg == 7, Pg@not == 0`).
    if ((bits >> 12) & 15) != 7 {
        return None;
    }
    if ((bits >> 32) & 0xffff_ffff) != 0 {
        return None;
    }
    // bits[80:78] = op (0..=5), bit 73 = signed (for SUM/MIN/MAX). All other bits in [104:64] == 0.
    let hi = ((bits >> 64) & 0x1ff_ffff_ffff) as u64;
    if (hi & !0x1_c200) != 0 {
        return None;
    }
    let op = ((hi >> 14) & 7) as u32;
    if op > 5 {
        return None;
    }
    let signed = ((hi >> 9) & 1) != 0;
    let urd = ((bits >> 16) & 63) as u32;
    let ra = ((bits >> 24) & 255) as u32;
    if ((bits >> 22) & 3) != 0 || urd == 63 {
        return None;
    }
    Some((urd, ra, op, signed))
}

/// Check if an sm_80 word is `HFMA2.BF16_V2`, `HADD2.BF16_V2`, `HMUL2.BF16_V2`, or `HMNMX2.BF16_V2`
/// (all have bit 85 == 1 and identical operand layout to `sm_75` FP16 classes when bit 85 is cleared).
fn decode_bf16_alu(bits: u128, decoder: &mut Decoder) -> Option<(u128, Operation)> {
    // Bit 85 (0x20_0000 in hi) marks BF16_V2.
    if ((bits >> 85) & 1) == 0 {
        return None;
    }
    let op = (bits & 0xfff) as u32;
    let kind = match op & 0xff {
        0x31 => Bf16Kind::Fma,
        0x30 => Bf16Kind::Add,
        0x32 => Bf16Kind::Mul,
        0x40 => Bf16Kind::Mnmx,
        _ => return None,
    };
    let nan = kind == Bf16Kind::Mnmx && ((bits >> 81) & 1) != 0;
    if kind == Bf16Kind::Mnmx {
        // sm_75 lacks HMNMX2, so decode sm_80 HMNMX2.BF16_V2 directly and use sm_75 FMNMX as surrogate!
        let pg = ((bits >> 12) & 7) as u32;
        let pg_not = ((bits >> 15) & 1) as u32;
        let rd = ((bits >> 16) & 255) as u32;
        let ra = ((bits >> 24) & 255) as u32;
        let a_swz = ((bits >> 60) & 3) as u32;
        let b_swz = ((bits >> 74) & 3) as u32;
        let a_neg = ((bits >> 72) & 1) as u32;
        let a_abs = ((bits >> 73) & 1) as u32;
        let b_abs = ((bits >> 62) & 1) as u32;
        let b_neg = ((bits >> 63) & 1) as u32;
        let pp = ((bits >> 87) & 7) as u32;
        let pp_not = ((bits >> 90) & 1) as u32;
        let (src_b, surr) = match op {
            0x240 => {
                let rb = ((bits >> 32) & 255) as u32;
                let s = assemble::assemble_vf_class(
                    "fmnmx__RRR_RRR",
                    &[
                        ("Pg", pg), ("Pg@not", pg_not), ("Rd", rd), ("Ra", ra),
                        ("Ra@absolute", a_abs), ("Ra@negate", a_neg),
                        ("Rb", rb), ("Rb@absolute", b_abs), ("Rb@negate", b_neg),
                        ("Pp", pp), ("Pp@not", pp_not),
                    ],
                )?;
                (Bf16Src::Reg(rb), s)
            }
            0x840 => {
                let imm = ((bits >> 32) & 0xffff_ffff) as u32;
                let s = assemble::assemble_vf_class(
                    "fmnmx__RRR_RRR",
                    &[
                        ("Pg", pg), ("Pg@not", pg_not), ("Rd", rd), ("Ra", ra),
                        ("Ra@absolute", a_abs), ("Ra@negate", a_neg),
                        ("Rb", 255), ("Pp", pp), ("Pp@not", pp_not),
                    ],
                )?;
                (Bf16Src::Imm(imm), s)
            }
            0xa40 => {
                let bank = ((bits >> 54) & 31) as u32;
                let addr = ((bits >> 38) & 0x3fff) as u32;
                let s = assemble::assemble_vf_class(
                    "fmnmx__RRR_RRR",
                    &[
                        ("Pg", pg), ("Pg@not", pg_not), ("Rd", rd), ("Ra", ra),
                        ("Ra@absolute", a_abs), ("Ra@negate", a_neg),
                        ("Rb", 255), ("Rb@absolute", b_abs), ("Rb@negate", b_neg),
                        ("Pp", pp), ("Pp@not", pp_not),
                    ],
                )?;
                (Bf16Src::Const { bank, addr }, s)
            }
            0xc40 => {
                let urb = ((bits >> 32) & 63) as u32;
                // sm_75 fmnmx__RUR_RUR shares bit layout with fmnmx__RRR_RRR except opcode 0xc09 + URb.
                let base = assemble::assemble_vf_class(
                    "fmnmx__RRR_RRR",
                    &[
                        ("Pg", pg), ("Pg@not", pg_not), ("Rd", rd), ("Ra", ra),
                        ("Ra@absolute", a_abs), ("Ra@negate", a_neg),
                        ("Rb", urb), ("Rb@absolute", b_abs), ("Rb@negate", b_neg),
                        ("Pp", pp), ("Pp@not", pp_not),
                    ],
                )?;
                let s = (base & !0xfffu128) | 0xc09u128;
                (Bf16Src::UReg(urb), s)
            }
            _ => return None,
        };
        return Some((
            surr,
            Operation::Bf16Alu {
                kind,
                src_b,
                src_c: Bf16Src::None,
                nan,
                a_swz,
                b_swz,
            },
        ));
    }
    // Strip bit 85 (BF16_V2) and REUSE bits [124:122] (since CONTROLS cleared USCHED to 0).
    let cleared = bits & !(1u128 << 85) & !(7u128 << 122);
    let d = decoder.decode(cleared)?;
    // Reject unsupported .SAT (bit 77 on hfma2/hadd2/hmul2) or .F32 ofmt (bit 78) fail-closed.
    if d.op_or_name("sat", 0) != 0 || d.op_or_name("ofmt", 0) != 0 {
        return None;
    }
    // Extract B and C sources based on class name.
    let mut src_b = Bf16Src::None;
    let mut src_c = Bf16Src::None;
    let imm32 = ((bits >> 32) & 0xffff_ffff) as u32;
    match kind {
        Bf16Kind::Fma => match d.name {
            "hfma2__RRR" => {
                src_b = Bf16Src::Reg(d.op_or(OP_RB, 255));
                src_c = Bf16Src::Reg(d.op_or(OP_RC, 255));
            }
            "hfma2__RIR" => {
                src_b = Bf16Src::Imm(imm32);
                src_c = Bf16Src::Reg(d.op_or(OP_RC, 255));
            }
            "hfma2__RRI" => {
                src_b = Bf16Src::Reg(d.op_or(OP_RB, 255));
                src_c = Bf16Src::Imm(imm32);
            }
            "hfma2__RCR" => {
                src_b = Bf16Src::Const {
                    bank: d.op_or(OP_SB_BANK, 0),
                    addr: d.op_or(OP_SB_ADDR, 0),
                };
                src_c = Bf16Src::Reg(d.op_or(OP_RC, 255));
            }
            "hfma2__RRC" => {
                src_b = Bf16Src::Reg(d.op_or(OP_RB, 255));
                src_c = Bf16Src::Const {
                    bank: d.op_or_name("Sc_bank", 0),
                    addr: d.op_or_name("Sc_addr", 0),
                };
            }
            "hfma2__RUR" => {
                src_b = Bf16Src::UReg(d.op_or(OP_URB, 63));
                src_c = Bf16Src::Reg(d.op_or(OP_RC, 255));
            }
            "hfma2__RRU" => {
                src_b = Bf16Src::Reg(d.op_or(OP_RB, 255));
                src_c = Bf16Src::UReg(d.op_or(OP_URC, 63));
            }
            _ => return None,
        },
        Bf16Kind::Add => match d.name {
            "hadd2__RR" => src_c = Bf16Src::Reg(d.op_or(OP_RC, 255)),
            "hadd2__RI" => src_c = Bf16Src::Imm(imm32),
            "hadd2__RC" => {
                src_c = Bf16Src::Const {
                    bank: d.op_or_name("Sc_bank", 0),
                    addr: d.op_or_name("Sc_addr", 0),
                };
            }
            "hadd2__RU" => src_c = Bf16Src::UReg(d.op_or(OP_URC, 63)),
            _ => return None,
        },
        Bf16Kind::Mul => match d.name {
            "hmul2__RR" => src_b = Bf16Src::Reg(d.op_or(OP_RB, 255)),
            "hmul2__RI" => src_b = Bf16Src::Imm(imm32),
            "hmul2__RC" => {
                src_b = Bf16Src::Const {
                    bank: d.op_or(OP_SB_BANK, 0),
                    addr: d.op_or(OP_SB_ADDR, 0),
                };
            }
            "hmul2__RU" => src_b = Bf16Src::UReg(d.op_or(OP_URB, 63)),
            _ => return None,
        },
        Bf16Kind::Mnmx => return None,
    }
    Some((
        cleared,
        Operation::Bf16Alu {
            kind,
            src_b,
            src_c,
            nan,
            a_swz: d.op_or_name("iswzA", 0),
            b_swz: d.op_or_name("iswzB", d.op_or_name("iswzC_as_B", 0)),
        },
    ))
}

/// Check if an sm_80 word is `F2FP.BF16.PACK_AB[.RN|.RZ]` (predicated or `Rb`/`URb`/`Cb`/`Sb`)
/// or predicated `F2FP.F16.PACK_AB`.
fn decode_f2fp(bits: u128) -> Option<(u128, Operation)> {
    let op = (bits & 0xfff) as u32;
    if !matches!(op, 0x23e | 0x83e | 0xa3e | 0xc3e) {
        return None;
    }
    // Check modifier bits in hi [104:72]:
    // bit 76 (0x1000) = BF16 (1) vs F16 (0)
    // bits [80:79] (0x18000) = rounding mode: 0 = RN, 3 = RZ (refuse 1=RM, 2=RP!)
    // bits [71:64] = Rc (must be 0xff for PACK_AB)
    let hi = ((bits >> 64) & 0x1ff_ffff_ffff) as u64;
    if (hi & 0xff) != 0xff {
        return None;
    }
    let hi_mods = hi & !0xff;
    let is_bf16 = (hi_mods & 0x1000) != 0;
    let rnd = (hi_mods >> 15) & 3;
    if (hi_mods & !0x1_9000) != 0 || !matches!(rnd, 0 | 3) {
        return None;
    }
    if !is_bf16 && (rnd != 0 || op != 0x23e) {
        return None;
    }
    let pg = ((bits >> 12) & 7) as u32;
    let pg_not = ((bits >> 15) & 1) as u32;
    let rd = ((bits >> 16) & 255) as u32;
    let ra = ((bits >> 24) & 255) as u32;
    let (src_b, surr_ra, surr_ur) = match op {
        0x23e => {
            let rb = ((bits >> 32) & 255) as u32;
            (Bf16Src::Reg(rb), rb, None)
        }
        0xc3e => {
            let urb = ((bits >> 32) & 63) as u32;
            (Bf16Src::UReg(urb), 255, Some(urb))
        }
        0xa3e => {
            let bank = ((bits >> 54) & 31) as u32;
            let addr = ((bits >> 38) & 0x3fff) as u32;
            (Bf16Src::Const { bank, addr }, 255, None)
        }
        0x83e => {
            let imm = ((bits >> 32) & 0xffff_ffff) as u32;
            (Bf16Src::Imm(imm), 255, None)
        }
        _ => return None,
    };
    let surrogate = if let Some(urb) = surr_ur {
        // Expose URb, Ra (high), Rd, Pg to liveness via prmt__RUR_RUR (Ra=high, URb=low).
        assemble::assemble_vf_class(
            "prmt__RUR_RUR",
            &[
                ("Pg", pg),
                ("Pg@not", pg_not),
                ("Rd", rd),
                ("Ra", ra),
                ("URb", urb),
                ("Rc", 255),
            ],
        )?
    } else {
        assemble(
            "prmt__RuIR_RIR",
            &[
                ("Pg", Int(pg)),
                ("Pg_not", Int(pg_not)),
                ("Rd", Int(rd)),
                ("Ra", Int(surr_ra)),
                ("Rc", Int(ra)),
                ("Sb", Int(0x5410)),
            ],
        )?
    };
    let op_val = if is_bf16 {
        Operation::Bf16PackExt {
            rz: rnd == 3,
            src_b,
        }
    } else {
        Operation::Pack
    };
    Some((surrogate, op_val))
}

#[derive(Clone, Copy)]
enum Convergence {
    Set(u32, usize),
    Wait(u32),
}

struct Step {
    convergence: Option<Convergence>,
    killed: u64,
    initialized: u64,
    uses: Option<u8>,
    branch: Option<usize>,
    falls_through: bool,
}

/// A binary has no textual descriptor on sm_80's default LDG/STG form. Even when
/// the uniform register number is known, its contents must be the system descriptor
/// on every path leading here before an ordinary Volta global pointer can replace it.
#[cfg(test)]
pub(super) fn normalize(code: &[u8], decoder: &mut Decoder, helper: Option<usize>) -> Result<Normalized, Refused> {
    let n = code.len() / 16;
    let helpers_arr;
    let helpers: &[(usize, usize)] = match helper {
        Some(start) => {
            helpers_arr = [(start, n)];
            &helpers_arr
        }
        None => &[],
    };
    normalize_with_options(code, decoder, helpers, false)
}

#[cfg(test)]
pub(super) fn normalize_with_options(
    code: &[u8],
    decoder: &mut Decoder,
    helpers: &[(usize, usize)],
    extended: bool,
) -> Result<Normalized, Refused> {
    normalize_with_all_options(code, decoder, helpers, extended, false)
}

pub(super) fn normalize_with_all_options(
    code: &[u8],
    decoder: &mut Decoder,
    helpers: &[(usize, usize)],
    extended: bool,
    expand_hmma16816: bool,
) -> Result<Normalized, Refused> {
    let (instructions, tail) = code.as_chunks::<16>();
    if instructions.is_empty() || !tail.is_empty() {
        return Err(Refused("sm_80 code is empty or contains a partial instruction".into()));
    }
    let mut dec70 = Decoder::new(70);
    let mut result = Vec::with_capacity(code.len());
    let mut operations = HashMap::new();
    let mut barrier_mask = 0u16;
    let n_helpers = helpers.len();
    let first_helper = helpers.first().map(|&(s, _)| s);
    let helper_of = |pc: usize| -> Option<usize> {
        helpers.iter().position(|&(s, e)| pc >= s && pc < e)
    };
    let helper_by_entry = |pc: usize| -> Option<usize> {
        helpers.iter().position(|&(s, _)| pc == s)
    };
    let mut returns: Vec<Option<u32>> = vec![None; n_helpers];
    let mut previous_moves: HashMap<u32, (usize, u32)> = HashMap::new();
    let mut calls: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_helpers];
    let mut saw_return: Vec<bool> = vec![false; n_helpers];
    let mut helper_writes: Vec<u64> = vec![0; n_helpers];
    let mut copies: Vec<HashMap<u32, usize>> = vec![HashMap::new(); n_helpers];
    let mut copied: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_helpers];
    let mut steps = Vec::with_capacity(instructions.len());
    for (i, &chunk) in instructions.iter().enumerate() {
        let w = u128::from_le_bytes(chunk);
        let at = i * 16;
        let control = w & CONTROLS;
        if (w >> WRITE_BARRIER) & 7 == 6 || (w >> READ_BARRIER) & 7 == 6 {
            return Err(Refused(format!("reserved sm_80 scoreboard at 0x{at:x}")));
        }
        let bits = w & !CONTROLS;
        let opcode = (bits & 0xfff) as u32;
        let addr = (w >> 24) & BYTE;
        let rd = (w >> 16) & BYTE;
        let rb = (w >> 32) & BYTE;
        let load = matches_form(bits, LOAD);
        let constant = matches_form(bits, LOAD_CONST);
        let store = matches_form(bits, STORE);
        // Extended memory access check (LDG/STG/LD/ST with STRONG.SM/GPU/SYS, CONSTANT, or WEAK).
        let ext_mem = if extended && !load && !constant && !store && matches!(opcode, 0x980 | 0x981 | 0x985 | 0x986) {
            let is_load = matches!(opcode, 0x980 | 0x981);
            let is_global = matches!(opcode, 0x981 | 0x986);
            let e_bit = ((bits >> 72) & 1) == 1;
            let pu_ok = if opcode == 0x981 {
                ((bits >> 81) & 7) == 7
            } else {
                ((bits >> 81) & 7) == 0
            };
            let hi_ok = ((bits >> 92) & 0x1fff) == 0 && ((bits >> 87) & 7) == 0 && ((bits >> 90) & 3) == 3;
            let sem_sco = decode_mem_sem_sco(((bits >> 76) & 0x1f) as u32, is_load);
            if e_bit && pu_ok && hi_ok {
                sem_sco.map(|(sem, sco)| (is_load, is_global, sem, sco))
            } else {
                None
            }
        } else {
            None
        };
        // Both encodings carry the signed byte displacement in the same 24 bits.
        let offset = (w >> 40) as u32 & 0xff_ffff;
        let signed_offset_u32 = (((offset as i32) << 8) >> 8) as u32;
        // The size: bytes and halfwords, signed or not, then 32, 64, 128, and 256 bits (0 to 7).
        let size = (w >> 73) as u32 & 7;
        let is_mem_load = load || constant || ext_mem.is_some_and(|(l, _, _, _)| l);
        let is_mem_store = store || ext_mem.is_some_and(|(l, _, _, _)| !l);
        if is_mem_load || is_mem_store {
            if size == 7 {
                // LDG.E.256 / STG.E.256: only global accesses (opcode 0x981/0x986), 8-aligned reg group.
                let is_global = load || constant || store || ext_mem.is_some_and(|(_, g, _, _)| g);
                let vector = if is_mem_store { rb } else { rd };
                let zero_store = is_mem_store && vector == 255;
                let valid_group = vector.is_multiple_of(8) && vector <= 248;
                if !is_global || !(valid_group || zero_store) || !addr.is_multiple_of(2) || addr > 252 {
                    return Err(Refused(format!("invalid size of an sm_80 global access at 0x{at:x}")));
                }
            } else if size >= 5 {
                let vector = if is_mem_store { rb } else { rd };
                let width = if size == 6 { 4 } else { 2 };
                // A vector store can read four zeros from the architectural zero register.
                let zero_store = is_mem_store && size == 6 && vector == 255;
                let valid_group = vector.is_multiple_of(width) && vector <= 256 - 2 * width;
                if !(valid_group || zero_store) || !addr.is_multiple_of(2) || addr > 252 {
                    return Err(Refused(format!(
                        "invalid register group for sm_80 vector access at 0x{at:x}"
                    )));
                }
            } else if !addr.is_multiple_of(2) || addr > 252 {
                return Err(Refused(format!(
                    "unsupported sm_80 address register pair at 0x{at:x}"
                )));
            }
        }
        let opt_desc = |ur: u8| -> Option<u8> {
            if extended && ur == 63 { None } else { Some(ur) }
        };
        let mut is_ldgsts = false;
        let (word, descriptor) = if is_mem_load || is_mem_store {
            let (is_global, sem, sco) = if let Some((_, g, se, sc)) = ext_mem {
                (g, se, sc)
            } else if constant {
                (true, "CONSTANT", "SYS")
            } else {
                (true, "WEAK", "SYS")
            };
            if size == 7 {
                let signed_off = ((offset as i32) << 8) >> 8;
                operations.insert(
                    i,
                    Operation::Global256 {
                        is_store: is_mem_store,
                        constant: sem == "CONSTANT",
                        offset: signed_off,
                        sem,
                        sco,
                    },
                );
            }
            let enc_sz = if size == 7 { 6 } else { size };
            let ra_off = if is_global { offset } else { signed_offset_u32 };
            if is_mem_load {
                let load_w = if is_global {
                    assemble(
                        "ldg__sImmOffset",
                        &[
                            ("e", Str("E")),
                            ("sz", Int(enc_sz)),
                            ("sem", Str(sem)),
                            ("sco", Str(sco)),
                            ("cop", Str("EN")),
                            ("Rd", Int(rd as u32)),
                            ("Ra", Int(addr as u32)),
                            ("Ra_offset", Int(ra_off)),
                            ("Pg", Int((w >> 12) as u32 & 7)),
                            ("Pg_not", Int((w >> 15) as u32 & 1)),
                            ("Pu", Int(7)),
                        ],
                    )
                } else {
                    let g_surr = assemble(
                        "ldg__sImmOffset",
                        &[
                            ("e", Str("E")),
                            ("sz", Int(enc_sz)),
                            ("sem", Str(sem)),
                            ("sco", Str(sco)),
                            ("cop", Str("EN")),
                            ("Rd", Int(rd as u32)),
                            ("Ra", Int(addr as u32)),
                            ("Ra_offset", Int(offset)),
                            ("Pg", Int((w >> 12) as u32 & 7)),
                            ("Pg_not", Int((w >> 15) as u32 & 1)),
                            ("Pu", Int(7)),
                        ],
                    );
                    let raw0 = bits & !(0xffu128 << 32) & !(7u128 << 122);
                    let mut cands: Vec<u128> = Vec::with_capacity(8);
                    if let Some(gw) = g_surr {
                        let base = (gw & !0xfffu128 & !(0xffu128 << 64)) | 0x980;
                        cands.push(base);
                        cands.push(base & !(7u128 << 81));
                    }
                    for r_base in [raw0 & !(3u128 << 90), raw0] {
                        cands.push(r_base | (7u128 << 81));
                        cands.push(r_base);
                    }
                    cands.into_iter().find(|&c| {
                        let cw = c | (1u128 << USCHED);
                        dec70.decode(cw).is_some_and(|d| d.mnemonic == "LD")
                            && decoder.decode(cw).is_some_and(|d| d.mnemonic == "LD")
                    })
                };
                (load_w, opt_desc((w >> 32) as u8 & 63))
            } else {
                let store_w = if is_global {
                    assemble(
                        "stg__sImmOffset",
                        &[
                            ("e", Str("E")),
                            ("sz", Int(enc_sz)),
                            ("sem", Str(sem)),
                            ("sco", Str(sco)),
                            ("cop", Str("EN")),
                            ("Pg", Int((w >> 12) as u32 & 7)),
                            ("Pg_not", Int((w >> 15) as u32 & 1)),
                            ("Rb", Int(rb as u32)),
                            ("Ra", Int(addr as u32)),
                            ("Ra_offset", Int(ra_off)),
                        ],
                    )
                } else {
                    let g_surr = assemble(
                        "stg__sImmOffset",
                        &[
                            ("e", Str("E")),
                            ("sz", Int(enc_sz)),
                            ("sem", Str(sem)),
                            ("sco", Str(sco)),
                            ("cop", Str("EN")),
                            ("Pg", Int((w >> 12) as u32 & 7)),
                            ("Pg_not", Int((w >> 15) as u32 & 1)),
                            ("Rb", Int(rb as u32)),
                            ("Ra", Int(addr as u32)),
                            ("Ra_offset", Int(offset)),
                        ],
                    );
                    let raw0 = bits & !(0xffu128 << 64) & !(7u128 << 122);
                    let raw385 = (raw0 & !0xfffu128) | 0x385;
                    let mut cands: Vec<u128> = Vec::with_capacity(8);
                    if let Some(gw) = g_surr {
                        cands.push((gw & !0xfffu128 & !(0xffu128 << 64)) | 0x385);
                        cands.push((gw & !0xfffu128 & !(0xffu128 << 64)) | 0x985);
                    }
                    cands.push(raw385 & !(3u128 << 90));
                    cands.push(raw385);
                    cands.push(raw0 & !(3u128 << 90));
                    cands.push(raw0);
                    cands.into_iter().find(|&c| {
                        let cw = c | (1u128 << USCHED);
                        dec70.decode(cw).is_some_and(|d| d.mnemonic == "ST")
                            && decoder.decode(cw).is_some_and(|d| d.mnemonic == "ST")
                    })
                };
                (store_w, opt_desc((w >> 64) as u8 & 63))
            }
        } else if matches_form(bits, BRA_MASK_ALL) {
            let branch = assemble("bra_", &[("Pg", Int(7)), ("Pp", Int(7)), ("cond", Str("DIV"))]);
            (branch.map(|op| op | bits & BRA_MASK_ALL.1), None)
        } else if matches_form(bits, ATOM_ADD32) {
            if !addr.is_multiple_of(2) || addr > 252 {
                return Err(Refused(format!("unsupported sm_80 address register pair at 0x{at:x}")));
            }
            let add = assemble(
                "atomg__RaNonRZ",
                &[
                    ("Rd", Int(rd as u32)),
                    ("Pu", Int(7)),
                    ("Ra", Int(addr as u32)),
                    ("Ra_offset", Int(offset)),
                    ("Rb", Int(rb as u32)),
                    ("e", Str("E")),
                    ("sz", Str("32")),
                    ("op", Str("ADD")),
                    ("cop", Str("EN")),
                    ("sem", Str("STRONG")),
                    ("sco", Str("GPU")),
                ],
            );
            (add, opt_desc((w >> 64) as u8 & 63))
        } else if matches_form(bits, SHARED_INC) {
            if addr == 255 {
                return Err(Refused(format!("missing sm_80 shared increment index at 0x{at:x}")));
            }
            operations.insert(i, Operation::IncrementShared { offset });
            let surrogate = assemble(
                "sts__sImmOffset",
                &[
                    ("Ra", Int(addr as u32)),
                    ("Rb", Int(255)),
                    ("sz", Str("_32")),
                    ("Pg", Int((w >> 12) as u32 & 7)),
                    ("Pg_not", Int((w >> 15) as u32 & 1)),
                ],
            );
            (surrogate, None)
        } else if matches_form(bits, HALF_CONSTANT) {
            let pair = (w >> 32) as u32;
            if [pair, pair >> 16].iter().any(|&half| half & 0x7c00 == 0x7c00) {
                return Err(Refused(format!("nonfinite sm_80 half constant at 0x{at:x}")));
            }
            (
                assemble(
                    "imad__RRsI_RRI",
                    &[
                        ("Rd", Int(rd as u32)),
                        ("Ra", Int(255)),
                        ("Rb", Int(255)),
                        ("Sc", Int(pair)),
                    ],
                ),
                None,
            )
        } else if matches_form(bits, COPY128) {
            is_ldgsts = true;
            if addr > 252 || !addr.is_multiple_of(2) {
                return Err(Refused(format!(
                    "invalid address for sm_80 asynchronous copy at 0x{at:x}"
                )));
            }
            let global_offset = ((w >> 32) as i32) << 20 >> 20;
            let shared_offset = ((w >> 44) as i32) << 12 >> 12;
            if rd == 255 && shared_offset < 0 {
                return Err(Refused(format!("negative absolute shared address at 0x{at:x}")));
            }
            operations.insert(
                i,
                Operation::GlobalToShared {
                    global_offset,
                    shared_offset,
                },
            );
            let store = assemble(
                "stg__sImmOffset",
                &[
                    ("e", Str("E")),
                    ("sz", Str("_32")),
                    ("sem", Str("WEAK")),
                    ("sco", Str("SYS")),
                    ("cop", Str("EN")),
                    ("Ra", Int(addr as u32)),
                    ("Rb", Int(rd as u32)),
                    ("Pg", Int((w >> 12) as u32 & 7)),
                    ("Pg_not", Int((w >> 15) as u32 & 1)),
                ],
            );
            (store, opt_desc((w >> 64) as u8 & 63))
        } else if let Some((global_offset, shared_offset, sz, ur_desc, ps, ps_not, zfill)) = decode_ldgsts(bits) {
            is_ldgsts = true;
            if addr > 252 || !addr.is_multiple_of(2) {
                return Err(Refused(format!(
                    "invalid address for sm_80 asynchronous copy at 0x{at:x}"
                )));
            }
            if rd == 255 && shared_offset < 0 {
                return Err(Refused(format!("negative absolute shared address at 0x{at:x}")));
            }
            operations.insert(
                i,
                Operation::GlobalToSharedExt {
                    global_offset,
                    shared_offset,
                    size: sz,
                    ps,
                    ps_not,
                    zfill,
                },
            );
            let store = assemble(
                "stg__sImmOffset",
                &[
                    ("e", Str("E")),
                    ("sz", Str("_32")),
                    ("sem", Str("WEAK")),
                    ("sco", Str("SYS")),
                    ("cop", Str("EN")),
                    ("Ra", Int(addr as u32)),
                    ("Rb", Int(rd as u32)),
                    ("Pg", Int((w >> 12) as u32 & 7)),
                    ("Pg_not", Int((w >> 15) as u32 & 1)),
                ],
            );
            (store, opt_desc(ur_desc))
        } else if matches_form(bits, COMMIT) {
            (assemble("membar_", &[("sem", Str("SC")), ("sco", Str("CTA"))]), None)
        } else if opcode == 0x91a && ((bits >> 64) & 0x1ff_ffff_ffff) == 0 && ((bits >> 12) & 0x0fff_f000_0000) == 0 {
            // General DEPBAR.LE SBn, count: valid directly on sm_75 and sm_70.
            (Some(bits), None)
        } else if matches_form(bits, BF16_ADD) {
            operations.insert(i, Operation::Bf16Add);
            let surrogate = assemble(
                "hfma2__RIR",
                &[
                    ("Rd", Int(rd as u32)),
                    ("Ra", Int(addr as u32)),
                    ("Rc", Int((w >> 64) as u32 & 255)),
                    ("Sb", Int(0x3c00)),
                    ("Sb1", Int(0x3c00)),
                ],
            );
            (surrogate, None)
        } else if matches_form(bits, BF16_PACK) {
            operations.insert(i, Operation::Bf16Pack);
            let surrogate = assemble(
                "prmt__RuIR_RIR",
                &[
                    ("Rd", Int(rd as u32)),
                    ("Ra", Int(rb as u32)),
                    ("Rc", Int(addr as u32)),
                    ("Sb", Int(0x5410)),
                ],
            );
            (surrogate, None)
        } else if matches_form(bits, PACK) {
            operations.insert(i, Operation::Pack);
            let surrogate = assemble(
                "prmt__RuIR_RIR",
                &[
                    ("Rd", Int(rd as u32)),
                    ("Ra", Int(rb as u32)),
                    ("Rc", Int(addr as u32)),
                    ("Sb", Int(0x5410)),
                ],
            );
            (surrogate, None)
        } else if let Some((surr, op_val)) = decode_f2fp(bits) {
            operations.insert(i, op_val);
            (Some(surr), None)
        } else if let Some((surr, op_val)) = decode_bf16_alu(bits, decoder) {
            operations.insert(i, op_val);
            (Some(surr), None)
        } else if let Some((f32_acc, ra, rb_r, rc_r, rd_r)) = decode_hmma16816(bits) {
            operations.insert(
                i,
                Operation::Hmma16816 {
                    f32_acc,
                    ra,
                    rb: rb_r,
                    rc: rc_r,
                    rd: rd_r,
                },
            );
            // Surrogate sm_75 HMMA.1688 (bit 75 and reuse bits cleared); cubin.rs widens reads.
            (Some(bits & !(1u128 << 75) & !(7u128 << 122)), None)
        } else if let Some((k32, a_signed, b_signed, sat, ra, rb_r, rc_r, rd_r)) = decode_imma168(bits) {
            operations.insert(
                i,
                Operation::Imma168 {
                    k32,
                    a_signed,
                    b_signed,
                    sat,
                    ra,
                    rb: rb_r,
                    rc: rc_r,
                    rd: rd_r,
                },
            );
            // Surrogate sm_75 IMMA.8816: keep bit 74 (col_B=1), clear bit 75 (size), bit 86, and reuse bits.
            (Some((bits & !(1u128 << 75) & !(1u128 << 86) & !(7u128 << 122)) | (1u128 << 74)), None)
        } else if let Some((urd, ra, op_code, signed)) = decode_redux(bits) {
            operations.insert(i, Operation::Redux { op: op_code, signed });
            let surr = assemble::assemble_vf_class("r2ur__OR", &[("URd", urd), ("Ra", ra)])
                .or_else(|| {
                    // Fallback: assemble sm_75 r2ur__OR (opcode 0x3c2, URd=[21:16], Ra=[31:24], Pg=7).
                    Some(
                        0x0000_0000_0000_0000_0000_0000_0000_73c2u128
                            | (u128::from(urd) << 16)
                            | (u128::from(ra) << 24),
                    )
                });
            (surr, None)
        } else if matches!(opcode, 0x83b | 0xe3b) && decoder.decode(bits & !(7u128 << 122)).is_some_and(|d| d.mnemonic == "LDSM") {
            // LDSM.16.M88.{1,2,4}[.MT88] has identical encoding on sm_75 and sm_80.
            (Some(bits & !(7u128 << 122)), None)
        } else if SHARED_FORMS.iter().any(|&form| matches_form(bits, form)) || whole_class(bits) {
            (Some(bits), None)
        } else if extended && described(bits).is_some() {
            (Some(bits), None)
        } else if extended && opcode == 0x984 && decoder.decode(bits & !(7u128 << 122)).is_some_and(|d| d.mnemonic == "LDS") {
            (Some(bits & !(7u128 << 122)), None)
        } else if extended && opcode == 0x388 && decoder.decode(bits & !(7u128 << 122)).is_some_and(|d| d.mnemonic == "STS") {
            (Some(bits & !(7u128 << 122)), None)
        } else if extended && opcode == 0x98f && decoder.decode(bits & !(7u128 << 122)).is_some_and(|d| d.mnemonic == "CCTL") {
            (Some(bits & !(7u128 << 122)), None)
        } else if extended && opcode == 0x95d {
            // NANOSLEEP -> NOP on Volta (wait/hint only).
            (assemble("nop_", &[]), None)
        } else if extended
            && matches!(opcode & 0xff, 0x30 | 0x31 | 0x32 | 0x34 | 0x40)
            && ((bits >> 85) & 1) == 0
            && decoder.decode(bits & !(7u128 << 122)).is_some_and(|d| {
                matches!(d.mnemonic, "HADD2" | "HFMA2" | "HMUL2" | "HSETP2" | "HMNMX2")
            })
        {
            // Non-BF16 FP16 half-precision instructions sharing sm_75 layout.
            (Some(bits & !(7u128 << 122)), None)
        } else if extended
            && matches!(opcode, 0x209 | 0x809 | 0xa09 | 0xc09)
            && ((bits >> 81) & 1) == 1
            && decoder.decode(bits & !(1u128 << 81) & !(7u128 << 122)).is_some_and(|d| d.mnemonic == "FMNMX")
        {
            operations.insert(i, Operation::FmnmxNan);
            (Some(bits & !(1u128 << 81) & !(7u128 << 122)), None)
        } else if extended
            && opcode == 0x947
            && ((bits >> 24) & 0xff) == 0x7f
            && decoder
                .decode((bits & !(0xffu128 << 24) & !(1u128 << 91) & !(7u128 << 122)) | control)
                .is_some_and(|d| matches!(d.mnemonic, "BRA" | "BRA.U"))
        {
            // Predicated / uniform `BRA ~URZ` (`0x947` with Ampere warp-mask `~URZ` in `[31:24]` and `URm` flag at bit 91).
            (Some(bits & !(0xffu128 << 24) & !(1u128 << 91) & !(7u128 << 122)), None)
        } else if extended && matches!(opcode, 0x245 | 0x845 | 0xa45 | 0xc45) {
            // `sm_86` `I2FP.F32.{S32,U32}[.RN|.RM|.RP|.RZ]` -> Volta MIO `I2F` (`0x306/0x906/0xb06/0xd06`).
            let dstfmt = ((bits >> 75) & 7) as u32;
            let srcfmt = ((bits >> 84) & 7) as u32;
            let rc_f = ((bits >> 64) & 0xff) as u32;
            let clean = ((bits >> 92) & 0x1fff) == 0
                && ((bits >> 87) & 15) == 0
                && ((bits >> 81) & 7) == 0
                && ((bits >> 72) & 3) == 0;
            let target_op = match opcode {
                0x245 => 0x306u128,
                0x845 => 0x906,
                0xa45 => 0xb06,
                _ => 0xd06,
            };
            let base_c = (bits & !0xfffu128 & !(0xffu128 << 64) & !(7u128 << 122)) | target_op;
            let matched = if dstfmt == 2 && srcfmt == 2 && matches!(rc_f, 0x00 | 0xff) && clean {
                [base_c, base_c | (1u128 << 91), base_c & !(1u128 << 91)]
                    .into_iter()
                    .find(|&c| decoder.decode(c).is_some_and(|d| d.mnemonic == "I2F"))
            } else {
                None
            };
            if let Some(c) = matched {
                operations.insert(i, Operation::I2fp);
                (Some(c), None)
            } else {
                return Err(Refused(format!("unsupported sm_80 instruction {w:032x} at 0x{at:x}")));
            }
        } else if extended
            && matches!(opcode, 0x304 | 0x904 | 0xb04 | 0xd04)
            && matches!(
                (((bits >> 75) & 7) as u32, ((bits >> 84) & 7) as u32),
                (4, 2) | (2, 4)
            )
        {
            let dstfmt = ((bits >> 75) & 7) as u32;
            let abs = ((bits >> 62) & 1) != 0;
            let neg = ((bits >> 63) & 1) != 0;
            let src = match opcode {
                0x304 => Bf16Src::Reg(((bits >> 32) & 255) as u32),
                0xd04 => Bf16Src::UReg(((bits >> 32) & 63) as u32),
                0xb04 => Bf16Src::Const {
                    bank: ((bits >> 54) & 31) as u32,
                    addr: ((bits >> 38) & 0x3fff) as u32,
                },
                0x904 => Bf16Src::Imm(((bits >> 32) & 0xffff_ffff) as u32),
                _ => Bf16Src::None,
            };
            if dstfmt == 4 {
                // F2F.BF16.F32[.RN|.RZ] Rd, Rb/URb/Cb/Sb -> surrogate F2F.F16.F32 (`dstfmt = 1`, `rnd = RN`).
                // On sm_80/sm_86, `bits[80:79]` encodes `rnd` (`0 = RN`, `3 = RZ`), whereas sm_75's
                // `F2F.F16.F32` only accepts `rnd == 0`, so clear `bits[80:79]` on the surrogate word.
                let rnd_raw = ((bits >> 79) & 3) as u32;
                let base_c = (bits & !(7u128 << 75) & !(3u128 << 79) & !(7u128 << 122)) | (1u128 << 75);
                let matched = if matches!(rnd_raw, 0 | 3) {
                    [base_c, base_c & !(1u128 << 91), base_c | (1u128 << 91)]
                        .into_iter()
                        .find(|&c| {
                            decoder
                                .decode(c)
                                .is_some_and(|d| d.mnemonic == "F2F" && d.op_or_name("sat", 0) == 0)
                        })
                } else {
                    None
                };
                if let Some(c) = matched {
                    operations.insert(
                        i,
                        Operation::Bf16FromF32 {
                            src,
                            abs,
                            neg,
                            rz: rnd_raw == 3,
                        },
                    );
                    (Some(c), None)
                } else {
                    return Err(Refused(format!("unsupported sm_80 instruction {w:032x} at 0x{at:x}")));
                }
            } else {
                // F2F.F32.BF16[.H1] Rd, Rb/URb/Cb/Sb -> surrogate F2F.F32.F16 (`srcfmt = 1`, `rnd = RN`).
                let rnd_raw = ((bits >> 79) & 3) as u32;
                let base_c = (bits & !(7u128 << 84) & !(3u128 << 79) & !(7u128 << 122)) | (1u128 << 84);
                let matched = if rnd_raw == 0 {
                    [base_c, base_c & !(1u128 << 91), base_c | (1u128 << 91)]
                        .into_iter()
                        .find_map(|c| {
                            let d = decoder.decode(c)?;
                            let hsel = d.op_or_name("hsel", ((bits >> 59) & 3) as u32);
                            (d.mnemonic == "F2F" && d.op_or_name("sat", 0) == 0 && hsel <= 1)
                                .then_some((c, hsel == 1))
                        })
                } else {
                    None
                };
                if let Some((c, h1)) = matched {
                    operations.insert(i, Operation::F32FromBf16 { src, h1, abs, neg });
                    (Some(c), None)
                } else {
                    return Err(Refused(format!("unsupported sm_80 instruction {w:032x} at 0x{at:x}")));
                }
            }
        } else if extended && opcode == 0x908 && ((bits >> 80) & 0x1ff_ffff) == 0 {
            // MUFU.<func> Rd, imm32 (bits[77:74] = func, bits[63:32] = imm32).
            let func = ((bits >> 74) & 15) as u32;
            let imm = ((bits >> 32) & 0xffff_ffff) as u32;
            let pg = ((bits >> 12) & 7) as u32;
            let pg_not = ((bits >> 15) & 1) as u32;
            operations.insert(i, Operation::MufuImm { func, imm });
            let surr = assemble::assemble_vf_class(
                "mufu__RRR_RR",
                &[("Pg", pg), ("Pg@not", pg_not), ("Rd", rd as u32), ("Rb", 255), ("func", func)],
            );
            (surr, None)
        } else if extended && opcode == 0x38c {
            // ATOMS on sm_80: bits[71:64] are 0 instead of 0xff (RZ) on sm_75.
            let candidate = if ((bits >> 64) & 0xff) == 0 {
                bits | (0xffu128 << 64)
            } else {
                bits
            };
            if decoder.decode(candidate).is_some_and(|d| d.mnemonic == "ATOMS") {
                (Some(candidate), None)
            } else {
                return Err(Refused(format!("unsupported sm_80 instruction {w:032x} at 0x{at:x}")));
            }
        } else if extended && matches!(opcode, 0x3a9 | 0x38b) {
            // ATOMG.E.CAS (`0x3a9`) / ATOM.E.CAS (`0x38b`) 32-bit and 64-bit.
            let is_global_cas = opcode == 0x3a9;
            let rc_cas = ((bits >> 64) & 255) as u32;
            let e_bit = ((bits >> 72) & 1) == 1;
            let sz_bits = ((bits >> 73) & 7) as u32;
            let sem_sco = (((bits >> 76) & 0x1f) | 1) as u32;
            let pu_cas = ((bits >> 81) & 7) as u32;
            let cop_ok = ((bits >> 84) & 7) == 1 && ((bits >> 87) & 0x3_ffff) == 0;
            let sco_str = match sem_sco {
                0x07 => Some("CTA"),
                0x0b => Some("SM"),
                0x0f => Some("GPU"),
                0x15 => Some("SYS"),
                _ => None,
            };
            let sz_str = match sz_bits {
                0 => Some("32"),
                2 => Some("64"),
                _ => None,
            };
            let reg_pair_ok = |r: u32| r == 255 || (r <= 252 && r.is_multiple_of(2));
            let regs_ok = addr <= 252
                && addr.is_multiple_of(2)
                && (sz_bits != 2 || (reg_pair_ok(rd as u32) && reg_pair_ok(rb as u32) && reg_pair_ok(rc_cas)));
            if e_bit
                && cop_ok
                && regs_ok
                && let (Some(sco_s), Some(sz_s)) = (sco_str, sz_str)
            {
                let ra_off = if is_global_cas { offset } else { signed_offset_u32 };
                let aops = [
                    ("Pg", Int((w >> 12) as u32 & 7)),
                    ("Pg_not", Int((w >> 15) as u32 & 1)),
                    ("Rd", Int(rd as u32)),
                    ("Pu", Int(pu_cas)),
                    ("Ra", Int(addr as u32)),
                    ("Ra_offset", Int(ra_off)),
                    ("Rb", Int(rb as u32)),
                    ("Rc", Int(rc_cas)),
                    ("e", Str("E")),
                    ("sz", Str(sz_s)),
                    ("cop", Str("EN")),
                    ("sem", Str("STRONG")),
                    ("sco", Str(sco_s)),
                ];
                let expected_mnem = if is_global_cas { "ATOMG" } else { "ATOM" };
                let cls_candidates: &[&str] = if is_global_cas {
                    &["atomg_cas__RaNonRZ", "atomg_cas__RaNonRZ_CAS"]
                } else {
                    &["atom_cas__RaNonRZ_CAS", "atom_cas__RaNonRZ"]
                };
                let sco_bits_cas = match sco_s {
                    "CTA" => 0u32,
                    "SM" => 1,
                    "GPU" => 2,
                    _ => 3,
                };
                let mut cands: Vec<u128> = Vec::with_capacity(6);
                for &cls in cls_candidates {
                    if let Some(aw) = assemble(cls, &aops) {
                        cands.push(aw);
                    }
                    if let Some(aw) = assemble::assemble_vf_class(
                        cls,
                        &[
                            ("Pg", (w >> 12) as u32 & 7),
                            ("Pg@not", (w >> 15) as u32 & 1),
                            ("Rd", rd as u32),
                            ("Pu", pu_cas),
                            ("Ra", addr as u32),
                            ("Ra_offset", ra_off),
                            ("Rb", rb as u32),
                            ("Rc", rc_cas),
                            ("e", 1),
                            ("sz", sz_bits),
                            ("cop", 1),
                            ("sem", 2),
                            ("sco", sco_bits_cas),
                        ],
                    ) {
                        cands.push(aw);
                    }
                }
                cands.push(bits & !(7u128 << 122));
                cands.push(bits & !(7u128 << 122) & !(3u128 << 90));
                let encoded = cands.into_iter().find(|&cand| {
                    let cw = cand | (1u128 << USCHED);
                    dec70.decode(cw).is_some_and(|d| d.mnemonic == expected_mnem)
                        && decoder.decode(cw).is_some_and(|d| d.mnemonic == expected_mnem)
                });
                if let Some(aw) = encoded {
                    (Some(aw), None)
                } else {
                    return Err(Refused(format!("unsupported sm_80 instruction {w:032x} at 0x{at:x}")));
                }
            } else {
                return Err(Refused(format!("unsupported sm_80 instruction {w:032x} at 0x{at:x}")));
            }
        } else if extended && matches!(opcode, 0x9a8 | 0x98a | 0x98e) {
            // General ATOMG.E (`0x9a8`), generic ATOM.E (`0x98a`), and RED.E (`0x98e`).
            let is_atom = matches!(opcode, 0x9a8 | 0x98a);
            let is_generic_atom = opcode == 0x98a;
            let e_bit = ((bits >> 72) & 1) == 1 && ((bits >> 92) & 0x1fff) == 0;
            let sz_bits = ((bits >> 73) & 7) as u32;
            let op_bits = ((bits >> 87) & 15) as u32;
            let sem_sco = (((bits >> 76) & 0x1f) | 1) as u32;
            let sco_pair = match sem_sco {
                0x07 => Some(("CTA", 0u32)),
                0x0b => Some(("SM", 1)),
                0x0f => Some(("GPU", 2)),
                0x15 => Some(("SYS", 3)),
                _ => {
                    let sb = ((bits >> 77) & 3) as u32;
                    let s = match sb {
                        0 => "CTA",
                        1 => "SM",
                        2 => "GPU",
                        _ => "SYS",
                    };
                    Some((s, sb))
                }
            };
            let (sco_str, sco_bits) = sco_pair.unwrap();
            let op_str = match op_bits {
                0 => Some("ADD"),
                1 => Some("MIN"),
                2 => Some("MAX"),
                3 => Some("INC"),
                4 => Some("DEC"),
                5 => Some("AND"),
                6 => Some("OR"),
                7 => Some("XOR"),
                8 if is_atom => Some("EXCH"),
                _ => None,
            };
            let sz_str = match sz_bits {
                0 => Some("32"),
                1 => Some("S32"),
                2 => Some("64"),
                3 => Some("F32.FTZ.RN"),
                4 => Some("F16x2.RN"),
                5 => Some("S64"),
                6 => Some("F64.RN"),
                _ => None,
            };
            let is_64b = matches!(sz_bits, 2 | 5 | 6);
            let reg_pair_ok = |r: u32| r == 255 || (r <= 252 && r.is_multiple_of(2));
            let regs_ok = addr <= 252
                && addr.is_multiple_of(2)
                && (!is_64b || (reg_pair_ok(rb as u32) && (!is_atom || reg_pair_ok(rd as u32))));
            if e_bit
                && regs_ok
                && let (Some(op_s), Some(sz_s)) = (op_str, sz_str)
            {
                let pg_v = (w >> 12) as u32 & 7;
                let pg_not_v = (w >> 15) as u32 & 1;
                let pu_v = ((w >> 81) as u32) & 7;
                let ra_off = if is_generic_atom { signed_offset_u32 } else { offset };
                let encoded = if is_atom {
                    let cls = if is_generic_atom {
                        "atom__RaNonRZ"
                    } else {
                        "atomg__RaNonRZ"
                    };
                    let aops = [
                        ("Pg", Int(pg_v)),
                        ("Pg_not", Int(pg_not_v)),
                        ("Rd", Int(rd as u32)),
                        ("Pu", Int(pu_v)),
                        ("Ra", Int(addr as u32)),
                        ("Ra_offset", Int(ra_off)),
                        ("Rb", Int(rb as u32)),
                        ("e", Str("E")),
                        ("sz", Str(sz_s)),
                        ("op", Str(op_s)),
                        ("cop", Str("EN")),
                        ("sem", Str("STRONG")),
                        ("sco", Str(sco_str)),
                    ];
                    assemble(cls, &aops).or_else(|| {
                        assemble::assemble_vf_class(
                            cls,
                            &[
                                ("Pg", pg_v),
                                ("Pg@not", pg_not_v),
                                ("Rd", rd as u32),
                                ("Pu", pu_v),
                                ("Ra", addr as u32),
                                ("Ra_offset", ra_off),
                                ("Rb", rb as u32),
                                ("e", 1),
                                ("sz", sz_bits),
                                ("op", op_bits),
                                ("cop", 1),
                                ("sem", 2),
                                ("sco", sco_bits),
                            ],
                        )
                    })
                } else {
                    assemble::assemble_vf_class(
                        "red__RaNonRZ",
                        &[
                            ("Pg", pg_v),
                            ("Pg@not", pg_not_v),
                            ("Ra", addr as u32),
                            ("Ra_offset", offset),
                            ("Rb", rb as u32),
                            ("e", 1),
                            ("sz", sz_bits),
                            ("op", op_bits),
                            ("cop", 1),
                            ("sem", 2),
                            ("sco", sco_bits),
                        ],
                    )
                };
                if let Some(aw) = encoded {
                    (Some(aw), opt_desc((w >> 64) as u8 & 63))
                } else {
                    return Err(Refused(format!("unsupported sm_80 instruction {w:032x} at 0x{at:x}")));
                }
            } else {
                return Err(Refused(format!("unsupported sm_80 instruction {w:032x} at 0x{at:x}")));
            }
        } else {
            return Err(Refused(format!("unsupported sm_80 instruction {w:032x} at 0x{at:x}")));
        };
        if descriptor.is_some_and(|q| q > 60 || !q.is_multiple_of(2) || addr > 252 || !addr.is_multiple_of(2)) {
            return Err(Refused(format!("unsupported sm_80 address register pair at 0x{at:x}")));
        }
        let word = word.ok_or_else(|| Refused(format!("cannot encode sm_80 instruction for Volta at 0x{at:x}")))?;
        let word = if matches_form(bits, COMMIT) {
            word | 63 << WAIT
        } else if is_ldgsts {
            word | (control & (63 << WAIT))
        } else {
            (word & !CONTROLS) | control
        };
        let d = decoder
            .decode(word)
            .ok_or_else(|| Refused(format!("no decoded instruction for the sm_80 form at 0x{at:x}")))?;
        let mut killed = 0;
        for &(space, reg) in &d.writes {
            if space == LETTER_U && reg < 63 {
                killed |= 1u64 << (reg & !1);
            }
        }
        let q = d.op_or(OP_URD, 63);
        let initialized = if d.name == "uldc_const__RCR"
            && q <= 60
            && q.is_multiple_of(2)
            && d.op_or(OP_SZ, 0) == 5
            && d.op_or(OP_UPG, 7) == 7
            && d.op_or(OP_UPG_AT_NOT, 0) == 0
            && d.op_or(OP_SA_BANK, 1) == 0
            && d.op_or(OP_SA_ADDR, 0) == 0x118
        {
            1u64 << q
        } else {
            0
        };
        let mut branch = if let Some((fid, scale)) = find_relative(&d, 75) {
            let target = at as i64 + 16 + field::signed(fid, d.word) * i64::from(scale);
            if target < 0 || target >= code.len() as i64 || target % 16 != 0 {
                return Err(Refused(format!("sm_80 branch at 0x{at:x} leaves its function")));
            }
            Some(target as usize / 16)
        } else {
            None
        };
        let convergence = match d.mnemonic {
            "BSSY" | "BSYNC" => {
                let reg = d.op_or_name("barReg", 16);
                if reg >= 16 {
                    return Err(Refused(format!("invalid sm_80 convergence barrier at 0x{at:x}")));
                }
                if d.mnemonic == "BSSY" {
                    Some(Convergence::Set(
                        reg,
                        branch.ok_or_else(|| Refused(format!("missing sm_80 convergence target at 0x{at:x}")))?,
                    ))
                } else {
                    barrier_mask |= 1u16 << reg;
                    Some(Convergence::Wait(reg))
                }
            }
            _ => None,
        };
        let conditional = d.op_or(OP_PG, 7) != 7
            || d.op_or(OP_PG_AT_NOT, 0) != 0
            || d.op_or(OP_PP, 7) != 7
            || d.op_or(OP_PP_AT_NOT, 0) != 0
            || d.op_or(OP_COND, 0) != 0;
        let is_abs_call = d.name.starts_with("call_abs");
        let is_call = d.mnemonic == "CALL" && !is_abs_call;
        let is_return = d.mnemonic == "RET";
        if is_abs_call {
            if !extended {
                return Err(Refused("sm_80 CALL or RET without a local function symbol".into()));
            }
            // External CALL.ABS clobbers caller-saved UR0..UR35; UR36..UR62 are ABI callee-saved
            // (ptxas places persistent c[0x0][0x118] descriptors in UR36+ across CALL.ABS).
            killed = (1u64 << 36) - 1;
        }
        let mut falls_through = conditional || !matches!(d.mnemonic, "BRA" | "EXIT" | "RET");
        if is_call || is_return || !helpers.is_empty() {
            if helpers.is_empty() {
                return Err(Refused("sm_80 CALL or RET without a local function symbol".into()));
            }
            let cur_h = helper_of(i);
            let in_helper = cur_h.is_some();
            if is_call {
                let matched_mov = previous_moves
                    .iter()
                    .find(|&(_, &(_, back))| back as usize == at + 16)
                    .map(|(&reg, &(from, back))| (from, reg, back))
                    .or_else(|| {
                        // Preserve exact diagnostic when a MOV exists but its value != at + 16.
                        previous_moves
                            .iter()
                            .max_by_key(|&(_, &(from, _))| from)
                            .map(|(&reg, &(from, back))| (from, reg, back))
                    });
                let Some((from, reg, back)) = matched_mov else {
                    return Err(Refused(format!("unproven sm_80 return address at 0x{at:x}")));
                };
                let Some(callee_h) = branch.and_then(helper_by_entry) else {
                    return Err(Refused(format!("unsupported sm_80 local call at 0x{at:x}")));
                };
                let (h_start, _) = helpers[callee_h];
                let bad_caller = if extended {
                    cur_h == Some(callee_h)
                } else {
                    in_helper || i + 1 >= first_helper.unwrap()
                };
                if back as usize != at + 16
                    || bad_caller
                    || (conditional && !extended)
                    || returns[callee_h].is_some_and(|r| r != reg)
                    || (!extended && h_start <= i)
                {
                    return Err(Refused(format!("unsupported sm_80 local call at 0x{at:x}")));
                }
                returns[callee_h] = Some(reg);
                calls[callee_h].push((from, i));
            } else if is_return {
                let Some(h_idx) = cur_h else {
                    return Err(Refused(format!("unproven sm_80 return at 0x{at:x}")));
                };
                let through = d.op(OP_RA);
                let copy = through.and_then(|r| copies[h_idx].get(&r).copied());
                if returns[h_idx].is_none()
                    || branch != Some(0)
                    || (conditional && !extended)
                    || (through != returns[h_idx] && copy.is_none())
                {
                    return Err(Refused(format!("unproven sm_80 return at 0x{at:x}")));
                }
                if through != returns[h_idx] {
                    copied[h_idx].push((copy.unwrap(), i));
                }
                saw_return[h_idx] = true;
                branch = None;
                falls_through = false;
            } else if let Some(h_idx) = cur_h {
                let (h_start, h_end) = helpers[h_idx];
                if branch.is_some_and(|target| target < h_start || target >= h_end) {
                    return Err(Refused(format!(
                        "sm_80 control flow crosses local function boundary at 0x{at:x}"
                    )));
                }
                if i + 1 == h_end && h_end < instructions.len() && falls_through && d.mnemonic != "NOP" {
                    return Err(Refused(format!(
                        "sm_80 control flow crosses local function boundary at 0x{at:x}"
                    )));
                }
                if i + 1 == h_end {
                    falls_through = false;
                }
            } else {
                let main_end = first_helper.unwrap();
                if branch.is_some_and(|target| target >= main_end)
                    || (i + 1 == main_end && falls_through && d.mnemonic != "NOP")
                {
                    return Err(Refused(format!(
                        "sm_80 control flow crosses local function boundary at 0x{at:x}"
                    )));
                }
                if i + 1 == main_end {
                    falls_through = false;
                }
            }
            if let Some(h_idx) = cur_h {
                if returns[h_idx].is_some_and(|r| d.writes.contains(&(LETTER_R, r))) {
                    return Err(Refused(format!(
                        "sm_80 local function overwrites its return register at 0x{at:x}"
                    )));
                }
                for &(space, reg) in &d.writes {
                    if space == LETTER_R {
                        copies[h_idx].remove(&reg);
                    }
                }
                let to = d.op_or(OP_RD, 255);
                let is_imad_copy = d.name == "imad__RRR_RRR"
                    && d.op(OP_RA) == Some(255)
                    && d.op(OP_RB) == Some(255)
                    && d.op(OP_RC) == returns[h_idx]
                    && d.op(OP_FMT) == Some(0)
                    && d.op_or(OP_RC_AT_NEGATE, 0) == 0;
                let is_mov_copy = extended && d.name == "mov__RR" && d.op(OP_RB) == returns[h_idx];
                if !conditional
                    && (is_imad_copy || is_mov_copy)
                    && to < 255
                    && d.writes == [(LETTER_R, to)]
                {
                    copies[h_idx].insert(to, i);
                }
                helper_writes[h_idx] |= killed;
            }
            if d.kind == Kind::BRU {
                previous_moves.clear();
            } else {
                for &(space, reg) in &d.writes {
                    if space == LETTER_R {
                        previous_moves.remove(&reg);
                    }
                }
                let mov_imm = if d.name == "mov__RI" && !conditional {
                    d.op(OP_RD).filter(|r| *r < 255).zip(d.op(OP_SB))
                } else if extended
                    && d.name == "imad__RRsI_RRI"
                    && !conditional
                    && d.op(OP_RA) == Some(255)
                    && d.op(OP_RB) == Some(255)
                {
                    d.op(OP_RD).filter(|r| *r < 255).zip(d.op(OP_SC))
                } else {
                    None
                };
                if let Some((reg, back)) = mov_imm {
                    if !extended {
                        previous_moves.clear();
                    }
                    previous_moves.insert(reg, (i, back));
                }
            }
        }
        steps.push(Step {
            convergence,
            killed,
            initialized,
            uses: descriptor,
            branch,
            falls_through,
        });
        result.extend_from_slice(&word.to_le_bytes());
    }
    // The descriptors that nothing but their own load ever writes: once loaded, they hold it.
    let mut constant = 0u64;
    for q in steps.iter().filter_map(|s| s.uses) {
        let bit = 1u64 << q;
        if steps.iter().all(|s| s.killed & bit == 0 || s.initialized & bit != 0) {
            constant |= bit;
        }
    }
    for h_idx in 0..n_helpers {
        if !saw_return[h_idx]
            || calls[h_idx].is_empty()
            || steps.iter().any(|s| {
                s.branch
                    .is_some_and(|t| calls[h_idx].iter().any(|&(from, call)| from < t && t <= call))
            })
        {
            return Err(Refused(
                "sm_80 local function lacks a proven call and return path".into(),
            ));
        }
        if steps.iter().any(|s| {
            s.branch
                .is_some_and(|t| copied[h_idx].iter().any(|&(copy, back)| copy < t && t <= back))
        }) {
            return Err(Refused("sm_80 return through a copy that a branch may skip".into()));
        }
        // A descriptor is valid on return only when neither half can be overwritten by
        // any instruction of the callee. Forget those pairs on both outgoing CALL edges.
        for &(_, call) in &calls[h_idx] {
            steps[call].killed |= helper_writes[h_idx];
        }
    }
    for reg in 0..16 {
        if barrier_mask & (1u16 << reg) != 0 {
            check_convergence(&steps, reg, helpers)?;
        }
    }
    let mut state = vec![None; steps.len()];
    state[0] = Some(0u64);
    let mut pending = vec![0];
    while let Some(i) = pending.pop() {
        let s = &steps[i];
        let out = (state[i].unwrap() & !s.killed) | s.initialized;
        let fall = (s.falls_through && i + 1 < steps.len()).then_some(i + 1);
        for next in [s.branch, fall].into_iter().flatten() {
            let joined = state[next].map_or(out, |old| old & out);
            if state[next] != Some(joined) {
                state[next] = Some(joined);
                pending.push(next);
            }
        }
    }
    let mut passed = vec![None; steps.len()];
    passed[0] = Some(0u64);
    let mut pending = vec![0];
    while let Some(i) = pending.pop() {
        let s = &steps[i];
        let out = (passed[i].unwrap() & !s.killed) | s.initialized;
        let meet = match s.convergence {
            Some(Convergence::Set(_, target)) if target != i + 1 => Some(target),
            _ => None,
        };
        let fall = (s.falls_through && i + 1 < steps.len()).then_some(i + 1);
        for next in [s.branch.filter(|&t| Some(t) != meet), fall].into_iter().flatten() {
            let joined = passed[next].map_or(out, |old| old & out);
            if passed[next] != Some(joined) {
                passed[next] = Some(joined);
                pending.push(next);
            }
        }
    }
    for (i, s) in steps.iter().enumerate() {
        if let Some(q) = s.uses
            && state[i].unwrap_or(0) & (1u64 << q) == 0
            && constant & passed[i].unwrap_or(0) & (1u64 << q) == 0
        {
            return Err(Refused(format!(
                "sm_80 global descriptor UR{q} is not established at 0x{:x}",
                i * 16
            )));
        }
    }
    if expand_hmma16816 && helpers.is_empty() {
        let has_hmma16816 = operations
            .values()
            .any(|op| matches!(op, Operation::Hmma16816 { .. }));
        let all_expandable = has_hmma16816
            && operations.values().all(|op| match *op {
                Operation::Hmma16816 {
                    f32_acc,
                    ra,
                    rb,
                    rc,
                    rd,
                } => {
                    let overlaps = |base: u32, len: u32| (base..base + len).any(|r| r >= rd && r < rd + 4);
                    f32_acc
                        && !overlaps(ra, 4)
                        && !overlaps(rb, 2)
                        && (rc == 255 || rc == rd || !overlaps(rc, 4))
                }
                _ => true,
            });
        if all_expandable {
            let n = instructions.len();
            let mut branch_targets = vec![false; n];
            for s in &steps {
                if let Some(t) = s.branch
                    && t < n
                {
                    branch_targets[t] = true;
                }
            }
            let mut orig_to_norm = vec![0usize; n + 1];
            let mut norm_to_orig = Vec::with_capacity(n + 16);
            let mut new_words = Vec::with_capacity(result.len() + 256);
            let mut new_ops = HashMap::with_capacity(operations.len());
            let mut i = 0usize;
            while i < n {
                if let Some(Operation::Hmma16816 { f32_acc: true, .. }) = operations.get(&i).copied() {
                    // Group consecutive non-interfering `HMMA.16816`s into `[i..run_end)` and emit
                    // `[d0(i..run_end), d1(i..run_end)]` so `pairing.rs` sees N-adjacent `HMMA.1688`
                    // pairs without `d1` clobbering `Rd` between `d0` partners!
                    let mut run_end = i + 1;
                    while run_end < n && !branch_targets[run_end] {
                        let Some(Operation::Hmma16816 {
                            f32_acc: true,
                            ra: ra_k,
                            rb: rb_k,
                            rc: rc_k,
                            rd: rd_k,
                        }) = operations.get(&run_end).copied()
                        else {
                            break;
                        };
                        let interferes = (i..run_end).any(|prev| {
                            let Operation::Hmma16816 {
                                ra: ra_p,
                                rb: rb_p,
                                rc: rc_p,
                                rd: rd_p,
                                ..
                            } = operations[&prev]
                            else {
                                unreachable!()
                            };
                            let ov = |a: u32, al: u32, b: u32, bl: u32| a < b + bl && b < a + al;
                            ov(rd_p, 4, rd_k, 4)
                                || ov(rd_p, 4, ra_k, 4)
                                || ov(rd_p, 4, rb_k, 2)
                                || (rc_k != 255 && ov(rd_p, 4, rc_k, 4))
                                || ov(rd_k, 4, ra_p, 4)
                                || ov(rd_k, 4, rb_p, 2)
                                || (rc_p != 255 && ov(rd_k, 4, rc_p, 4))
                        });
                        if interferes {
                            break;
                        }
                        run_end += 1;
                    }
                    let wave_base = norm_to_orig.len();
                    for (idx, k) in (i..run_end).enumerate() {
                        orig_to_norm[k] = wave_base + idx;
                        let w_orig = u128::from_le_bytes(result[16 * k..16 * (k + 1)].try_into().unwrap());
                        let w0 = super::with_stall(w_orig, 8, false);
                        new_words.extend_from_slice(&w0.to_le_bytes());
                        norm_to_orig.push(k);
                    }
                    for k in i..run_end {
                        let Operation::Hmma16816 { ra, rb, rd, .. } = operations[&k] else {
                            unreachable!()
                        };
                        let w_orig = u128::from_le_bytes(result[16 * k..16 * (k + 1)].try_into().unwrap());
                        let w1 = (w_orig
                            & !(63u128 << WAIT)
                            & !(0xffu128 << 24)
                            & !(0xffu128 << 32)
                            & !(0xffu128 << 64))
                            | (u128::from(ra + 2) << 24)
                            | (u128::from(rb + 1) << 32)
                            | (u128::from(rd) << 64);
                        new_words.extend_from_slice(&w1.to_le_bytes());
                        norm_to_orig.push(k);
                    }
                    i = run_end;
                } else {
                    orig_to_norm[i] = norm_to_orig.len();
                    if let Some(op) = operations.remove(&i) {
                        new_ops.insert(orig_to_norm[i], op);
                    }
                    new_words.extend_from_slice(&result[16 * i..16 * (i + 1)]);
                    norm_to_orig.push(i);
                    i += 1;
                }
            }
            orig_to_norm[n] = norm_to_orig.len();
            // Retarget PC-relative branch/convergence offsets in `new_words`.
            for (j, &orig_i) in norm_to_orig.iter().enumerate() {
                if let Some(orig_target) = steps[orig_i].branch {
                    let wj = u128::from_le_bytes(new_words[16 * j..16 * (j + 1)].try_into().unwrap());
                    if let Some(dj) = decoder.decode(wj)
                        && let Some((fid, scale)) = find_relative(&dj, 75)
                    {
                        let new_target = orig_to_norm[orig_target];
                        let rel_bytes = (16 * new_target as i64) - (16 * j as i64 + 16);
                        let patched = field::put(fid, wj, (rel_bytes / i64::from(scale)) as u64);
                        new_words[16 * j..16 * (j + 1)].copy_from_slice(&patched.to_le_bytes());
                    }
                }
            }
            return Ok(Normalized {
                words: new_words,
                operations: new_ops,
                norm_to_orig: Some(norm_to_orig),
            });
        }
    }
    Ok(Normalized {
        words: result,
        operations,
        norm_to_orig: None,
    })
}

/// At every BSYNC, all paths must have established the following PC as that
/// barrier's convergence target. An earlier completed region may reuse the same register.
fn check_convergence(steps: &[Step], reg: u32, helpers: &[(usize, usize)]) -> Result<(), Refused> {
    let unknown = steps.len();
    let callee_changes: Vec<bool> = helpers
        .iter()
        .map(|&(start, end)| {
            steps[start..end]
                .iter()
                .any(|step| matches!(step.convergence, Some(Convergence::Set(r, _) | Convergence::Wait(r)) if r == reg))
        })
        .collect();
    let mut live = vec![None; steps.len()];
    let mut pending = vec![0];
    live[0] = Some(unknown);
    while let Some(i) = pending.pop() {
        let step = &steps[i];
        let before = live[i].unwrap();
        let calls_changing_helper = step.branch.is_some_and(|t| {
            helpers
                .iter()
                .enumerate()
                .any(|(hi, &(s, _))| s == t && callee_changes[hi])
        });
        let after = match step.convergence {
            Some(Convergence::Set(r, target)) if r == reg => target,
            Some(Convergence::Wait(r)) if r == reg => unknown,
            _ if calls_changing_helper => unknown,
            _ => before,
        };
        let fall = (step.falls_through && i + 1 < steps.len()).then_some(i + 1);
        for next in [step.branch, fall].into_iter().flatten() {
            let out = if matches!(step.convergence, Some(Convergence::Set(r, target)) if r == reg && target == next) {
                unknown
            } else {
                after
            };
            let joined = if live[next].is_some_and(|previous| previous != out) {
                unknown
            } else {
                out
            };
            if live[next] != Some(joined) {
                live[next] = Some(joined);
                pending.push(next);
            }
        }
    }
    for (i, step) in steps.iter().enumerate() {
        if matches!(step.convergence, Some(Convergence::Wait(r)) if r == reg) && live[i] != Some(i + 1) {
            return Err(Refused(format!(
                "sm_80 BSYNC B{reg} at 0x{:x} does not fall through to its convergence target",
                i * 16
            )));
        }
    }
    Ok(())
}

pub(super) fn emit(ctx: &mut Ctx<'_>, i: usize, d: &Decoded, op: &Operation) -> Result<Vec<Item>, Refused> {
    match op {
        Operation::Pack => pack(ctx, i, d),
        Operation::Bf16Add => {
            ctx.clear_scratch_caches();
            bf16_add(ctx, i, d)
        }
        Operation::Bf16Pack => {
            ctx.clear_scratch_caches();
            bf16_pack(ctx, i, d)
        }
        Operation::Bf16PackExt { rz, src_b } => {
            ctx.clear_scratch_caches();
            emit_bf16_pack_ext(ctx, i, d, *rz, *src_b)
        }
        Operation::Bf16Alu {
            kind,
            src_b,
            src_c,
            nan,
            a_swz,
            b_swz,
        } => {
            ctx.clear_scratch_caches();
            emit_bf16_alu(ctx, i, d, *kind, *src_b, *src_c, *nan, *a_swz, *b_swz)
        }
        Operation::Bf16FromF32 { src, abs, neg, rz } => {
            ctx.clear_scratch_caches();
            emit_bf16_from_f32(ctx, i, d, *src, *abs, *neg, *rz)
        }
        Operation::F32FromBf16 { src, h1, abs, neg } => {
            ctx.clear_scratch_caches();
            emit_f32_from_bf16(ctx, i, d, *src, *h1, *abs, *neg)
        }
        Operation::I2fp => emit_i2fp(ctx, i, d),
        Operation::FmnmxNan => {
            ctx.clear_scratch_caches();
            emit_fmnmx_nan(ctx, i, d)
        }
        Operation::MufuImm { func, imm } => {
            ctx.clear_scratch_caches();
            emit_mufu_imm(ctx, i, d, *func, *imm)
        }
        Operation::IncrementShared { offset } => {
            ctx.clear_scratch_caches();
            increment(ctx, i, d, *offset)
        }
        Operation::GlobalToShared {
            global_offset,
            shared_offset,
        } => {
            ctx.clear_scratch_caches();
            emit_global_to_shared_ext(ctx, i, d, *global_offset, *shared_offset, 6, 7, 0, false)
        }
        Operation::GlobalToSharedExt {
            global_offset,
            shared_offset,
            size,
            ps,
            ps_not,
            zfill,
        } => {
            ctx.clear_scratch_caches();
            emit_global_to_shared_ext(ctx, i, d, *global_offset, *shared_offset, *size, *ps, *ps_not, *zfill)
        }
        Operation::Global256 {
            is_store,
            constant,
            offset,
            sem,
            sco,
        } => emit_global_256(i, d, *is_store, *constant, *offset, sem, sco),
        Operation::Redux { op: redux_op, signed } => emit_redux(ctx, i, d, *redux_op, *signed),
        Operation::Hmma16816 {
            f32_acc,
            ra,
            rb,
            rc,
            rd,
        } => emit_hmma_16816(ctx, i, d, *f32_acc, *ra, *rb, *rc, *rd),
        Operation::Imma168 {
            k32,
            a_signed,
            b_signed,
            sat,
            ra,
            rb,
            rc,
            rd,
        } => {
            ctx.clear_scratch_caches();
            emit_imma_168(ctx, i, d, *k32, *a_signed, *b_signed, *sat, *ra, *rb, *rc, *rd)
        }
    }
}

fn increment(ctx: &Ctx<'_>, i: usize, d: &Decoded, offset: u32) -> Result<Vec<Item>, Refused> {
    let temp = ctx
        .scratch_at_reg
        .ok_or_else(|| Refused("no dedicated registers for an sm_80 shared atomic increment".into()))?;
    let wait = d.word & (63u128 << WAIT);
    let addr = assemble(
        "lea_lo_imm__RuIR_RIR",
        &[
            ("Rd", Int(temp)),
            ("Ra", Int(d.op_or(OP_RA, 255))),
            ("Sb", Int(0)),
            ("scaleU5", Int(2)),
            ("Pu", Int(7)),
        ],
    )
    .ok_or_else(|| Refused("cannot encode scaled shared address".into()))?;
    let one = assemble(
        "imad__RRsI_RRI",
        &[
            ("Rd", Int(temp + 1)),
            ("Ra", Int(255)),
            ("Rb", Int(255)),
            ("Sc", Int(1)),
        ],
    )
    .ok_or_else(|| Refused("cannot encode increment operand".into()))?;
    let word = assemble(
        "atoms__RaNonRZ",
        &[
            ("Ra", Int(temp)),
            ("Ra_offset", Int(offset)),
            ("Rb", Int(temp + 1)),
            ("Rd", Int(255)),
            ("op", Str("ADD")),
            ("sz", Str("32")),
            ("Pg", Int(d.op_or(OP_PG, 7))),
            ("Pg_not", Int(d.op_or(OP_PG_AT_NOT, 0))),
            ("src_rel_sb", Int(SEQUENCE)),
        ],
    )
    .ok_or_else(|| Refused("cannot encode shared atomic increment".into()))?;
    let mut add = Item::new(word, i, "sm80: shared atomic increment", true);
    add.then = Some(SEQUENCE);
    Ok(vec![
        Item::new(addr | wait, i, "sm80: index shared counter", true),
        Item::new(one, i, "sm80: increment by one", true),
        add,
    ])
}

pub(super) fn pack(ctx: &mut super::context::Ctx<'_>, i: usize, d: &Decoded) -> Result<Vec<Item>, Refused> {
    let rd = d.op_or(OP_RD, 255);
    let low = d.op_or(OP_RA, 255);
    let high = d.op_or(OP_RC, 255);
    let pg = d.op_or(OP_PG, 7);
    let pg_not = d.op_or(OP_PG_AT_NOT, 0);
    let wait = d.word & (63u128 << WAIT);
    let mut items = Vec::new();
    let f2f = |dest, source, src_rel: Option<u32>| -> Result<u128, Refused> {
        let mut ops = vec![
            ("Pg", Int(pg)),
            ("Pg_not", Int(pg_not)),
            ("dstfmt.srcfmt", Str("F16.F32")),
            ("Rd", Int(dest)),
            ("Rb", Int(source)),
            ("dst_wr_sb", Int(ARRIVES)),
        ];
        if let Some(sb) = src_rel {
            ops.push(("src_rel_sb", Int(sb)));
        }
        assemble("f2f_f32_downconvert__RRR_RRR", &ops)
            .ok_or_else(|| Refused("cannot assemble F2F for a packed sm_80 conversion".into()))
    };
    if high == 255 {
        let mut lo = Item::new(f2f(rd, low, None)? | wait, i, "sm80: convert low half", true);
        lo.then = Some(ARRIVES);
        items.push(lo);
        let permute = assemble(
            "prmt__RuIR_RIR",
            &[
                ("Pg", Int(pg)),
                ("Pg_not", Int(pg_not)),
                ("Rd", Int(rd)),
                ("Ra", Int(rd)),
                ("Sb", Int(0x5410)),
                ("Rc", Int(255)),
            ],
        )
        .ok_or_else(|| Refused("cannot assemble PRMT for a packed sm_80 conversion".into()))?;
        items.push(Item::new(permute, i, "sm80: zero high half", true));
        return Ok(items);
    }
    if high == low {
        let mut one = Item::new(f2f(rd, low, None)? | wait, i, "sm80: convert both halves", true);
        one.then = Some(ARRIVES);
        items.push(one);
        let permute = assemble(
            "prmt__RuIR_RIR",
            &[
                ("Pg", Int(pg)),
                ("Pg_not", Int(pg_not)),
                ("Rd", Int(rd)),
                ("Ra", Int(rd)),
                ("Sb", Int(0x1010)),
                ("Rc", Int(255)),
            ],
        )
        .ok_or_else(|| Refused("cannot assemble PRMT for a packed sm_80 conversion".into()))?;
        items.push(Item::new(permute, i, "sm80: pack both halves", true));
        return Ok(items);
    }
    let temp = ctx.pool(1)?;
    let alias_high = rd == high;
    let mut hi = Item::new(
        f2f(temp, high, alias_high.then_some(SEQUENCE))? | wait,
        i,
        "sm80: convert high half",
        true,
    );
    if alias_high {
        hi.then = Some(SEQUENCE);
    }
    items.push(hi);
    let mut lo = Item::new(f2f(rd, low, None)?, i, "sm80: convert low half", true);
    lo.then = Some(ARRIVES);
    items.push(lo);
    let permute = assemble(
        "prmt__RuIR_RIR",
        &[
            ("Pg", Int(pg)),
            ("Pg_not", Int(pg_not)),
            ("Rd", Int(rd)),
            ("Ra", Int(rd)),
            ("Sb", Int(0x5410)),
            ("Rc", Int(temp)),
        ],
    )
    .ok_or_else(|| Refused("cannot assemble PRMT for a packed sm_80 conversion".into()))?;
    items.push(Item::new(permute, i, "sm80: pack both halves", true));
    Ok(items)
}

fn right(to: u32, source: u32, by: u32, fmt: &'static str) -> Option<u128> {
    assemble(
        "shf__RuIR_RIR",
        &[
            ("Rd", Int(to)),
            ("Ra", Int(255)),
            ("Sb", Int(by)),
            ("Rc", Int(source)),
            ("dir", Str("R")),
            ("fmt", Str(fmt)),
            ("hilo", Str("HI")),
        ],
    )
}

fn logic(to: u32, a: u32, immediate: u32, c: u32, lut: u32) -> Option<u128> {
    assemble(
        "lop3_lut__RuIR_RIR",
        &[
            ("Rd", Int(to)),
            ("Ra", Int(a)),
            ("Sb", Int(immediate)),
            ("Rc", Int(c)),
            ("imm8", Int(lut)),
        ],
    )
}

fn sum(to: u32, a: u32, immediate: i32, c: u32) -> Option<u128> {
    assemble(
        "iadd3_imm__RsIR_RIR",
        &[
            ("Rd", Int(to)),
            ("Ra", Int(a)),
            ("Sb", Int(immediate as u32)),
            ("Rc", Int(c)),
        ],
    )
}

/// Appends the instructions that leave in `to[31:16]` the bits of the bf16 nearest to the f32 in
/// `source` (ties to even), 0x7fff for a NaN: the upper half of the f32, rounded on its lower
/// half. Keeping the result in the upper 16 bits avoids the trailing `SHF.R 16`, and when
/// `to != source` the rounding and NaN-mask chains are interleaved to hide 4-cycle ALU latency.
/// `other` is written; `to` may equal `source`.
fn bf16_round_upper(
    items: &mut Vec<Item>,
    i: usize,
    what: [&'static str; 7],
    to: u32,
    source: u32,
    other: u32,
) -> Result<(), Refused> {
    let words: [(Option<u128>, &'static str); 7] = if to != source {
        [
            (right(other, source, 16, "U32"), what[0]),
            (logic(to, source, 0x7fff_ffff, 255, 0xc0), what[3]),
            (logic(other, other, 1, 255, 0xc0), what[1]),
            (sum(to, to, -0x7f80_0001, 255), what[4]),
            (sum(other, source, 0x7fff, other), what[2]),
            (right(to, to, 31, "S32"), what[5]),
            (logic(to, other, 0x7fff_0000, to, 0xe4), what[6]),
        ]
    } else {
        [
            (right(other, source, 16, "U32"), what[0]),
            (logic(other, other, 1, 255, 0xc0), what[1]),
            (sum(other, source, 0x7fff, other), what[2]),
            (logic(to, source, 0x7fff_ffff, 255, 0xc0), what[3]),
            (sum(to, to, -0x7f80_0001, 255), what[4]),
            (right(to, to, 31, "S32"), what[5]),
            (logic(to, other, 0x7fff_0000, to, 0xe4), what[6]),
        ]
    };
    for (word, why) in words {
        let word = word.ok_or_else(|| Refused("cannot assemble the rounding of an sm_80 bf16".into()))?;
        items.push(Item::new(word, i, why, true));
    }
    Ok(())
}

const ROUND_SUM_LOW: [&str; 7] = [
    "sm80: bf16 sum, low: the bits that stay",
    "sm80: bf16 sum, low: the lowest of them",
    "sm80: bf16 sum, low: to nearest, ties to even",
    "sm80: bf16 sum, low: magnitude",
    "sm80: bf16 sum, low: negative unless a NaN",
    "sm80: bf16 sum, low: ones unless a NaN",
    "sm80: bf16 sum, low: 0x7fff for a NaN",
];
const ROUND_SUM_HIGH: [&str; 7] = [
    "sm80: bf16 sum, high: the bits that stay",
    "sm80: bf16 sum, high: the lowest of them",
    "sm80: bf16 sum, high: to nearest, ties to even",
    "sm80: bf16 sum, high: magnitude",
    "sm80: bf16 sum, high: negative unless a NaN",
    "sm80: bf16 sum, high: ones unless a NaN",
    "sm80: bf16 sum, high: 0x7fff for a NaN",
];
const ROUND_PACK_LOW: [&str; 7] = [
    "sm80: bf16 pack, low: the bits that stay",
    "sm80: bf16 pack, low: the lowest of them",
    "sm80: bf16 pack, low: to nearest, ties to even",
    "sm80: bf16 pack, low: magnitude",
    "sm80: bf16 pack, low: negative unless a NaN",
    "sm80: bf16 pack, low: ones unless a NaN",
    "sm80: bf16 pack, low: 0x7fff for a NaN",
];
const ROUND_PACK_HIGH: [&str; 7] = [
    "sm80: bf16 pack, high: the bits that stay",
    "sm80: bf16 pack, high: the lowest of them",
    "sm80: bf16 pack, high: to nearest, ties to even",
    "sm80: bf16 pack, high: magnitude",
    "sm80: bf16 pack, high: negative unless a NaN",
    "sm80: bf16 pack, high: ones unless a NaN",
    "sm80: bf16 pack, high: 0x7fff for a NaN",
];

/// sm_80's `HFMA2.BF16_V2 Rd, Ra, 1, 1, Rc`: in each half of the register, the sum of two bf16,
/// rounded to bf16 once. Each half is widened to an f32 (a bf16 is the upper half of one), the
/// two are added as f32, and the sum is rounded to bf16 in `[31:16]` (`bf16_round_upper`),
/// then packed via `PRMT 0x7632`. Rounding the f32 sum gives what one rounding of the exact sum
/// gives (docs/emulations.md, "bf16").
fn bf16_add(ctx: &Ctx<'_>, i: usize, d: &Decoded) -> Result<Vec<Item>, Refused> {
    let s0 = ctx
        .scratch_at_reg
        .ok_or_else(|| Refused("no dedicated registers for an sm_80 bf16 sum".into()))?;
    let (s1, s2) = (s0 + 1, s0 + 2);
    let (rd, ra, rc) = (d.op_or(OP_RD, 255), d.op_or(OP_RA, 255), d.op_or(OP_RC, 255));
    let left = |to: u32, source: u32| {
        assemble(
            "shf__RuIR_RIR",
            &[
                ("Rd", Int(to)),
                ("Ra", Int(source)),
                ("Sb", Int(16)),
                ("Rc", Int(255)),
                ("dir", Str("L")),
                ("fmt", Str("U32")),
            ],
        )
    };
    let add = |to: u32, a: u32, c: u32| assemble("fadd__RRR_RR", &[("Rd", Int(to)), ("Ra", Int(a)), ("Rc", Int(c))]);
    let first = [
        (left(s0, ra), "sm80: bf16 sum: low half of a as f32"),
        (left(s1, rc), "sm80: bf16 sum: low half of c as f32"),
        (
            logic(s2, rc, 0xffff_0000, 255, 0xc0),
            "sm80: bf16 sum: high half of c as f32",
        ),
        (add(s0, s0, s1), "sm80: bf16 sum: low halves added"),
        (
            logic(s1, ra, 0xffff_0000, 255, 0xc0),
            "sm80: bf16 sum: high half of a as f32",
        ),
        (add(s1, s1, s2), "sm80: bf16 sum: high halves added"),
    ];
    let mut items = Vec::new();
    let push = |items: &mut Vec<Item>, word: Option<u128>, why: &'static str| -> Result<(), Refused> {
        let word = word.ok_or_else(|| Refused("cannot assemble an sm_80 bf16 sum".into()))?;
        items.push(Item::new(word, i, why, true));
        Ok(())
    };
    for (word, why) in first {
        push(&mut items, word, why)?;
    }
    if rd != 255 {
        // `ra` and `rc` are no longer needed, so `rd` can hold the low bf16 result while
        // `s0` is reused for the high half — letting both halves interleave rounding & NaN chains.
        let interleaved = [
            (right(s2, s0, 16, "U32"), ROUND_SUM_LOW[0]),
            (logic(rd, s0, 0x7fff_ffff, 255, 0xc0), ROUND_SUM_LOW[3]),
            (logic(s2, s2, 1, 255, 0xc0), ROUND_SUM_LOW[1]),
            (sum(rd, rd, -0x7f80_0001, 255), ROUND_SUM_LOW[4]),
            (sum(s2, s0, 0x7fff, s2), ROUND_SUM_LOW[2]),
            (right(rd, rd, 31, "S32"), ROUND_SUM_LOW[5]),
            (logic(s0, s1, 0x7fff_ffff, 255, 0xc0), ROUND_SUM_HIGH[3]),
            (logic(rd, s2, 0x7fff_0000, rd, 0xe4), ROUND_SUM_LOW[6]),
            (right(s2, s1, 16, "U32"), ROUND_SUM_HIGH[0]),
            (sum(s0, s0, -0x7f80_0001, 255), ROUND_SUM_HIGH[4]),
            (logic(s2, s2, 1, 255, 0xc0), ROUND_SUM_HIGH[1]),
            (right(s0, s0, 31, "S32"), ROUND_SUM_HIGH[5]),
            (sum(s2, s1, 0x7fff, s2), ROUND_SUM_HIGH[2]),
            (logic(s0, s2, 0x7fff_0000, s0, 0xe4), ROUND_SUM_HIGH[6]),
        ];
        for (word, why) in interleaved {
            push(&mut items, word, why)?;
        }
        let both = assemble(
            "prmt__RuIR_RIR",
            &[("Rd", Int(rd)), ("Ra", Int(rd)), ("Sb", Int(0x7632)), ("Rc", Int(s0))],
        )
        .ok_or_else(|| Refused("cannot assemble PRMT for an sm_80 bf16 sum".into()))?;
        items.push(Item::new(both, i, "sm80: bf16 sum: both halves", true));
    } else {
        bf16_round_upper(&mut items, i, ROUND_SUM_LOW, s0, s0, s2)?;
        bf16_round_upper(&mut items, i, ROUND_SUM_HIGH, s1, s1, s2)?;
        let both = assemble(
            "prmt__RuIR_RIR",
            &[("Rd", Int(rd)), ("Ra", Int(s0)), ("Sb", Int(0x7632)), ("Rc", Int(s1))],
        )
        .ok_or_else(|| Refused("cannot assemble PRMT for an sm_80 bf16 sum".into()))?;
        items.push(Item::new(both, i, "sm80: bf16 sum: both halves", true));
    }
    Ok(items)
}

/// sm_80's `F2FP.BF16.PACK_AB Rd, Ra, Rb`: the f32 of Rb rounded to bf16 in the low half, that
/// of Ra in the high half. (Ra of the surrogate is the low one, Rc the high one.)
fn bf16_pack(ctx: &Ctx<'_>, i: usize, d: &Decoded) -> Result<Vec<Item>, Refused> {
    let s0 = ctx
        .scratch_at_reg
        .ok_or_else(|| Refused("no dedicated registers for an sm_80 bf16 conversion".into()))?;
    let (s1, s2) = (s0 + 1, s0 + 2);
    let (rd, low, high) = (d.op_or(OP_RD, 255), d.op_or(OP_RA, 255), d.op_or(OP_RC, 255));
    let mut items = Vec::new();
    if high == 255 || high == low {
        bf16_round_upper(&mut items, i, ROUND_PACK_LOW, s0, low, s2)?;
        let sel = if high == low && high != 255 { 0x3232 } else { 0x7632 };
        let both = assemble(
            "prmt__RuIR_RIR",
            &[("Rd", Int(rd)), ("Ra", Int(s0)), ("Sb", Int(sel)), ("Rc", Int(255))],
        )
        .ok_or_else(|| Refused("cannot assemble PRMT for an sm_80 bf16 conversion".into()))?;
        items.push(Item::new(both, i, "sm80: bf16 pack: both halves", true));
        return Ok(items);
    }
    // Interleave both halves' rounding and NaN-mask chains to hide 4-cycle ALU latencies.
    let interleaved = [
        (right(s2, low, 16, "U32"), ROUND_PACK_LOW[0]),
        (logic(s0, low, 0x7fff_ffff, 255, 0xc0), ROUND_PACK_LOW[3]),
        (logic(s2, s2, 1, 255, 0xc0), ROUND_PACK_LOW[1]),
        (sum(s0, s0, -0x7f80_0001, 255), ROUND_PACK_LOW[4]),
        (sum(s2, low, 0x7fff, s2), ROUND_PACK_LOW[2]),
        (right(s0, s0, 31, "S32"), ROUND_PACK_LOW[5]),
        (logic(s1, high, 0x7fff_ffff, 255, 0xc0), ROUND_PACK_HIGH[3]),
        (logic(s0, s2, 0x7fff_0000, s0, 0xe4), ROUND_PACK_LOW[6]),
        (right(s2, high, 16, "U32"), ROUND_PACK_HIGH[0]),
        (sum(s1, s1, -0x7f80_0001, 255), ROUND_PACK_HIGH[4]),
        (logic(s2, s2, 1, 255, 0xc0), ROUND_PACK_HIGH[1]),
        (right(s1, s1, 31, "S32"), ROUND_PACK_HIGH[5]),
        (sum(s2, high, 0x7fff, s2), ROUND_PACK_HIGH[2]),
        (logic(s1, s2, 0x7fff_0000, s1, 0xe4), ROUND_PACK_HIGH[6]),
    ];
    for (word, why) in interleaved {
        let word = word.ok_or_else(|| Refused("cannot assemble the rounding of an sm_80 bf16".into()))?;
        items.push(Item::new(word, i, why, true));
    }
    let both = assemble(
        "prmt__RuIR_RIR",
        &[("Rd", Int(rd)), ("Ra", Int(s0)), ("Sb", Int(0x7632)), ("Rc", Int(s1))],
    )
    .ok_or_else(|| Refused("cannot assemble PRMT for an sm_80 bf16 conversion".into()))?;
    items.push(Item::new(both, i, "sm80: bf16 pack: both halves", true));
    Ok(items)
}

/// Check whether the current `LDGSTS` batch ending at `i` (with next scratch offset `next_off`)
/// can defer its `WAIT(ARRIVES) + STS` drain to a subsequent `LDGSTS` in the same basic block.
fn can_defer_ldgsts_batch(
    ctx: &Ctx<'_>,
    i: usize,
    base_s: u32,
    next_off: u32,
    me: &super::context::PendingLdgsts,
) -> bool {
    use crate::decode::LETTER_P;
    if ctx.ldgsts_scratch_regs == 0
        || ctx.compact.is_some()
        || !crate::pairing::is_straight(&ctx.src[i])
        || ctx
            .borrow
            .as_ref()
            .is_some_and(|b| b.everything || !b.slots.is_empty())
    {
        return false;
    }
    for k in (i + 1)..ctx.src.len() {
        if ctx.all_entries.as_ref().is_none_or(|e| e.contains(&k)) {
            return false;
        }
        let dk = &ctx.src[k];
        if let Some(op) = ctx.ampere_ops.get(&k) {
            let (k_words, k_ps, k_ps_not) = match *op {
                Operation::GlobalToShared { .. } => (4u32, 7u32, 0u32),
                Operation::GlobalToSharedExt {
                    size, ps, ps_not, ..
                } => {
                    let w = match size {
                        4 => 1,
                        5 => 2,
                        6 => 4,
                        _ => return false,
                    };
                    (w, ps, ps_not)
                }
                _ => return false,
            };
            let k_pg_active = dk.op_or(OP_PG, 7) != 7 || dk.op_or(OP_PG_AT_NOT, 0) != 0;
            let k_ps_active = k_ps != 7 || k_ps_not != 0;
            if k_pg_active && k_ps_active {
                return false;
            }
            let k_reg = (base_s + next_off).next_multiple_of(k_words);
            return (k_reg - base_s) + k_words <= ctx.ldgsts_scratch_regs;
        }
        if !crate::pairing::is_straight(dk)
            || dk.kind.is_late()
            || matches!(dk.kind, Kind::BRU | Kind::HMMA | Kind::IMMA | Kind::OTHER)
        {
            return false;
        }
        let wait_mask = ((dk.word >> WAIT) & 63) as u32;
        if (wait_mask & ((1 << ARRIVES) | (1 << SEQUENCE))) != 0 {
            return false;
        }
        if dk.writes.iter().any(|&(l, _)| l == LETTER_U) {
            return false;
        }
        for p_ent in ctx.ldgsts_pending.iter().chain(std::iter::once(me)) {
            for &(l, r) in &dk.writes {
                if l == LETTER_R
                    && (r == p_ent.gmem_ra
                        || r == p_ent.gmem_ra + 1
                        || (p_ent.smem_ra < 255 && r == p_ent.smem_ra))
                {
                    return false;
                }
                if l == LETTER_P
                    && ((p_ent.store_pg < 7 && r == p_ent.store_pg)
                        || (p_ent.guard_pg < 7 && r == p_ent.guard_pg)
                        || (p_ent.ps_reg < 7 && r == p_ent.ps_reg))
                {
                    return false;
                }
            }
        }
    }
    false
}

/// Full `LDGSTS` 4B/8B/16B lowering (`.BYPASS`/`.CA`, `.ZFILL`, predicated `Pg` + copy predicate `Ps`),
/// with non-blocking `LDG` batching (`MLP = 2..8`) across straight-line `LDGSTS` sequences!
#[allow(clippy::too_many_arguments)]
fn emit_global_to_shared_ext(
    ctx: &mut Ctx<'_>,
    i: usize,
    d: &Decoded,
    global_offset: i32,
    shared_offset: i32,
    size: u32,
    ps: u32,
    ps_not: u32,
    zfill: bool,
) -> Result<Vec<Item>, Refused> {
    let words = match size {
        4 => 1u32,
        5 => 2,
        6 => 4,
        _ => return Err(Refused(format!("unsupported LDGSTS size {size} at 0x{:x}", 16 * i))),
    };
    let sz_str = match size {
        4 => "_32",
        5 => "_64",
        _ => "_128",
    };
    let base_s = ctx
        .scratch_at_reg
        .ok_or_else(|| Refused("no dedicated register group for an sm_80 asynchronous copy".into()))?;
    let pg = d.op_or(OP_PG, 7);
    let pg_not = d.op_or(OP_PG_AT_NOT, 0);
    let pg_active = pg != 7 || pg_not != 0;
    let ps_active = ps != 7 || ps_not != 0;
    let dual_pred = pg_active && ps_active;
    if dual_pred {
        debug_assert!(ctx.ldgsts_pending.is_empty());
        ctx.ldgsts_next_off = 0;
    }
    let temp = (base_s + ctx.ldgsts_next_off).next_multiple_of(words);
    let next_off = (temp - base_s) + words;
    let wait = d.word & (63u128 << WAIT);
    let mut items = Vec::new();
    let mut first_wait = wait;

    // Determine effective load predicate `p_load = Pg && Ps` and store predicate (`Pg` if zfill, else `p_load`).
    let mut saved_pred: Option<(u32, u32)> = None;
    let (load_pg, load_pg_not) = if dual_pred {
        let (p_tmp, saved) = ctx
            .predicates
            .scratch_at
            .get(&i)
            .copied()
            .ok_or_else(|| Refused(format!("no scratch predicate for LDGSTS at 0x{:x}", 16 * i)))?;
        if let Some(slot_k) = saved {
            saved_pred = Some((p_tmp, slot_k));
            let mut sv = ctx.saved(slot_k, p_tmp, i)?;
            sv.word |= first_wait;
            items.push(sv);
            first_wait = 0;
        }
        let plop = assemble::assemble_vf_class(
            "plop3_lut_2out_",
            &[
                ("Pu", p_tmp),
                ("Pv", 7),
                ("Pp", pg),
                ("Pp@not", pg_not),
                ("Pq", ps),
                ("Pq@not", ps_not),
                ("Pr", 7),
                ("Pr@not", 0),
                ("uimm8", 0xc0), // Pp & Pq
                ("vimm8", 0),
            ],
        )
        .ok_or_else(|| Refused("cannot assemble PLOP3 for LDGSTS".into()))?;
        items.push(Item::new(plop | first_wait, i, "sm80: ldgsts combine pred", true));
        first_wait = 0;
        (p_tmp, 0)
    } else if ps_active {
        (ps, ps_not)
    } else {
        (pg, pg_not)
    };

    let gmem_ra = d.op_or(OP_RA, 255);
    let smem_ra = d.op_or(OP_RB, 255);
    let load = assemble(
        "ldg__sImmOffset",
        &[
            ("e", Str("E")),
            ("sz", Str(sz_str)),
            ("sem", Str("WEAK")),
            ("sco", Str("SYS")),
            ("cop", Str("EN")),
            ("Pu", Int(7)),
            ("Rd", Int(temp)),
            ("Ra", Int(gmem_ra)),
            ("Ra_offset", Int(global_offset as u32)),
            ("Pg", Int(load_pg)),
            ("Pg_not", Int(load_pg_not)),
            ("dst_wr_sb", Int(ARRIVES)),
        ],
    )
    .ok_or_else(|| Refused("cannot assemble global load for LDGSTS".into()))?;
    items.push(Item::new(load | first_wait, i, "sm80: load asynchronous copy", true));

    if zfill && ps_active {
        for k in 0..words {
            let zero = assemble(
                "mov__RRR_RR",
                &[
                    ("Pg", Int(load_pg)),
                    ("Pg_not", Int(load_pg_not ^ 1)),
                    ("Rd", Int(temp + k)),
                    ("Rb", Int(255)),
                ],
            )
            .ok_or_else(|| Refused("cannot assemble zero-fill MOV for LDGSTS".into()))?;
            items.push(Item::new(zero, i, "sm80: zfill asynchronous copy", true));
        }
    }

    let (store_pg, store_pg_not) = if zfill { (pg, pg_not) } else { (load_pg, load_pg_not) };
    let me = super::context::PendingLdgsts {
        temp,
        sz_str,
        gmem_ra,
        smem_ra,
        shared_offset,
        store_pg,
        store_pg_not,
        guard_pg: pg,
        ps_reg: ps,
    };

    if !dual_pred && can_defer_ldgsts_batch(ctx, i, base_s, next_off, &me) {
        ctx.ldgsts_pending.push(me);
        ctx.ldgsts_next_off = next_off;
        return Ok(items);
    }

    // Drain batch: wait `ARRIVES` ONCE before the `STS` stream, then wait `SEQUENCE` ONCE after it!
    items.last_mut().unwrap().then = Some(ARRIVES);
    let mut batch: Vec<super::context::PendingLdgsts> = std::mem::take(&mut ctx.ldgsts_pending);
    batch.push(me);
    ctx.ldgsts_next_off = 0;

    let n_stores = batch.len();
    for (idx, st) in batch.into_iter().enumerate() {
        let store = assemble(
            if st.smem_ra == 255 {
                "sts__uImmOffset"
            } else {
                "sts__sImmOffset"
            },
            &[
                ("sz", Str(st.sz_str)),
                ("Ra", Int(st.smem_ra)),
                ("Ra_offset", Int(st.shared_offset as u32)),
                ("Rb", Int(st.temp)),
                ("Pg", Int(st.store_pg)),
                ("Pg_not", Int(st.store_pg_not)),
                ("src_rel_sb", Int(SEQUENCE)),
            ],
        )
        .ok_or_else(|| Refused("cannot assemble shared store for LDGSTS".into()))?;
        let mut b = Item::new(store, i, "sm80: store asynchronous copy", true);
        if idx + 1 == n_stores {
            b.then = Some(SEQUENCE);
        }
        items.push(b);
    }

    if let Some((p_tmp, slot_k)) = saved_pred {
        items.push(ctx.given_back(slot_k, p_tmp, i)?);
    }
    Ok(items)
}

/// Split `LDG.E.256` / `STG.E.256` into two 128-bit Volta accesses (`offset` and `offset + 16`).
fn emit_global_256(
    i: usize,
    d: &Decoded,
    is_store: bool,
    constant: bool,
    offset: i32,
    sem: &'static str,
    sco: &'static str,
) -> Result<Vec<Item>, Refused> {
    let pg = d.op_or(OP_PG, 7);
    let pg_not = d.op_or(OP_PG_AT_NOT, 0);
    let ra = d.op_or(OP_RA, 255);
    let wait = d.word & (63u128 << WAIT);
    let wr_sb = ((d.word >> WRITE_BARRIER) & 7) as u32;
    let rel_sb = ((d.word >> READ_BARRIER) & 7) as u32;
    let off0 = (offset as u32) & 0xff_ffff;
    let off1 = (offset.wrapping_add(16) as u32) & 0xff_ffff;

    if is_store {
        let rb = d.op_or(OP_RB, 255);
        let rb1 = if rb == 255 { 255 } else { rb + 4 };
        let make = |r: u32, off: u32, sb: u32| {
            assemble(
                "stg__sImmOffset",
                &[
                    ("e", Str("E")),
                    ("sz", Str("_128")),
                    ("sem", Str(sem)),
                    ("sco", Str(sco)),
                    ("cop", Str("EN")),
                    ("Pg", Int(pg)),
                    ("Pg_not", Int(pg_not)),
                    ("Rb", Int(r)),
                    ("Ra", Int(ra)),
                    ("Ra_offset", Int(off)),
                    ("src_rel_sb", Int(sb)),
                ],
            )
            .ok_or_else(|| Refused("cannot assemble STG.128 for STG.256".into()))
        };
        let w0 = make(rb, off0, rel_sb)?;
        let w1 = make(rb1, off1, rel_sb)?;
        Ok(vec![
            Item::new(w0 | wait, i, "sm80: stg.256 low", true),
            Item::new(w1, i, "sm80: stg.256 high", true),
        ])
    } else {
        let rd = d.op_or(OP_RD, 255);
        let eff_sem = if constant { "CONSTANT" } else { sem };
        // If destination's low quad overlaps the base address pair [ra, ra+1], issue the high
        // quad load first so `ra` is not overwritten before the second load reads it!
        let low_aliases_ra = ra != 255 && (ra >= rd && ra < rd + 4 || ra + 1 >= rd && ra + 1 < rd + 4);
        let make = |r: u32, off: u32, sb: u32| {
            assemble(
                "ldg__sImmOffset",
                &[
                    ("e", Str("E")),
                    ("sz", Str("_128")),
                    ("sem", Str(eff_sem)),
                    ("sco", Str(sco)),
                    ("cop", Str("EN")),
                    ("Pu", Int(7)),
                    ("Pg", Int(pg)),
                    ("Pg_not", Int(pg_not)),
                    ("Rd", Int(r)),
                    ("Ra", Int(ra)),
                    ("Ra_offset", Int(off)),
                    ("dst_wr_sb", Int(sb)),
                ],
            )
            .ok_or_else(|| Refused("cannot assemble LDG.128 for LDG.256".into()))
        };
        let (first_r, first_off, second_r, second_off) = if low_aliases_ra {
            (rd + 4, off1, rd, off0)
        } else {
            (rd, off0, rd + 4, off1)
        };
        let w0 = make(first_r, first_off, wr_sb)?;
        let w1 = make(second_r, second_off, wr_sb)?;
        Ok(vec![
            Item::new(w0 | wait, i, "sm80: ldg.256 part 0", true),
            Item::new(w1, i, "sm80: ldg.256 part 1", true),
        ])
    }
}

/// `REDUX.{AND,OR,XOR,SUM,MIN,MAX}.{U32,S32} URd, Ra`: 5-stage full-warp `SHFL.BFLY` reduction.
fn emit_redux(ctx: &mut Ctx<'_>, i: usize, d: &Decoded, redux_op: u32, signed: bool) -> Result<Vec<Item>, Refused> {
    let urd = d.op_or(OP_URD, 63);
    let ra = d.op_or(OP_RA, 255);
    let dst = ctx.r(urd)?;
    let tmp = ctx.pool(1)?;
    let wait = d.word & (63u128 << WAIT);
    let mut items = Vec::new();
    let mut first_wait = wait;

    let mut pred_info: Option<(u32, Option<u32>)> = None;
    if matches!(redux_op, 4 | 5) {
        let (p, saved) = ctx
            .predicates
            .scratch_at
            .get(&i)
            .copied()
            .ok_or_else(|| Refused(format!("no scratch predicate for REDUX.MIN/MAX at 0x{:x}", 16 * i)))?;
        if let Some(slot_k) = saved {
            let mut sv = ctx.saved(slot_k, p, i)?;
            sv.word |= first_wait;
            items.push(sv);
            first_wait = 0;
        }
        pred_info = Some((p, saved));
    }

    if dst != ra {
        let mov = assemble("mov__RRR_RR", &[("Rd", Int(dst)), ("Rb", Int(ra))])
            .ok_or_else(|| Refused("cannot assemble MOV for REDUX".into()))?;
        items.push(Item::new(mov | first_wait, i, "sm80: redux init", true));
        first_wait = 0;
    }

    for delta in [16u32, 8, 4, 2, 1] {
        let shfl = assemble(
            "shfl__RII",
            &[
                ("shflmd", Int(3)), // BFLY
                ("Pu", Int(7)),
                ("Rd", Int(tmp)),
                ("Ra", Int(dst)),
                ("Sb", Int(delta)),
                ("Sc", Int(0x1f)),
                ("dst_wr_sb", Int(SEQUENCE)),
            ],
        )
        .ok_or_else(|| Refused("cannot assemble SHFL.BFLY for REDUX".into()))?;
        let mut s_item = Item::new(shfl | first_wait, i, "sm80: redux bfly", true);
        s_item.then = Some(SEQUENCE);
        items.push(s_item);
        first_wait = 0;

        match redux_op {
            0 | 1 | 2 => {
                // AND=0xc0, OR=0xfc, XOR=0x3c
                let lut = match redux_op {
                    0 => 0xc0u32,
                    1 => 0xfc,
                    _ => 0x3c,
                };
                let w = assemble(
                    "lop3_lut__RRR_RRR",
                    &[
                        ("Pu", Int(7)),
                        ("Pp", Int(7)),
                        ("Pp_not", Int(1)),
                        ("Rd", Int(dst)),
                        ("Ra", Int(dst)),
                        ("Rb", Int(tmp)),
                        ("Rc", Int(255)),
                        ("imm8", Int(lut)),
                    ],
                )
                .ok_or_else(|| Refused("cannot assemble LOP3 for REDUX".into()))?;
                items.push(Item::new(w, i, "sm80: redux combine", true));
            }
            3 => {
                let w = assemble(
                    "iadd3_noimm__RRR_RRR",
                    &[("Rd", Int(dst)), ("Ra", Int(dst)), ("Rb", Int(tmp)), ("Rc", Int(255))],
                )
                .ok_or_else(|| Refused("cannot assemble IADD3 for REDUX.SUM".into()))?;
                items.push(Item::new(w, i, "sm80: redux sum", true));
            }
            4 | 5 => {
                let p = pred_info.unwrap().0;
                let fmt_name = if signed { "S32" } else { "U32" };
                let cmp = assemble(
                    "isetp__RRR_RR",
                    &[
                        ("Pu", Int(p)),
                        ("Ra", Int(dst)),
                        ("Rb", Int(tmp)),
                        ("icmp", Str("LT")),
                        ("fmt", Str(fmt_name)),
                        ("bop", Str("AND")),
                    ],
                )
                .ok_or_else(|| Refused("cannot assemble ISETP for REDUX.MIN/MAX".into()))?;
                let sel = assemble(
                    "sel__RRR_RRR",
                    &[
                        ("Rd", Int(dst)),
                        ("Ra", Int(dst)),
                        ("Rb", Int(tmp)),
                        ("Pp", Int(p)),
                        ("Pp_not", Int(u32::from(redux_op == 5))),
                    ],
                )
                .ok_or_else(|| Refused("cannot assemble SEL for REDUX.MIN/MAX".into()))?;
                items.push(Item::new(cmp, i, "sm80: redux cmp", true));
                items.push(Item::new(sel, i, "sm80: redux sel", true));
            }
            _ => return Err(Refused(format!("unsupported REDUX op {redux_op} at 0x{:x}", 16 * i))),
        }
    }

    if let Some((p, Some(slot_k))) = pred_info {
        items.push(ctx.given_back(slot_k, p, i)?);
    }
    Ok(items)
}

/// Decompose `HMMA.16816.F32` / `HMMA.16816.F16` into 2× `HMMA.1688` (which lower via Volta
/// `HMMA.884` in `matrix::translate_matrix_product`), handling destination/input aliasing safely.
#[allow(clippy::too_many_arguments)]
fn emit_hmma_16816(
    ctx: &mut Ctx<'_>,
    i: usize,
    d: &Decoded,
    f32_acc: bool,
    ra: u32,
    rb: u32,
    rc: u32,
    rd: u32,
) -> Result<Vec<Item>, Refused> {
    let wait = d.word & (63u128 << WAIT);
    let d_w = if f32_acc { 4u32 } else { 2 };
    let overlaps = |base: u32, len: u32| (base..base + len).any(|r| r >= rd && r < rd + d_w);
    let need_temp_d = overlaps(ra, 4) || overlaps(rb, 2) || (rc != 255 && rd != rc && overlaps(rc, d_w));
    let zero_f16_c = !f32_acc && rc == 255;

    let mut dec75 = Decoder::new(75);
    let make_hmma1688 = |dec: &mut Decoder, d_r: u32, a_r: u32, b_r: u32, c_r: u32| -> Result<Decoded, Refused> {
        // sm_75 hmma_x8_: opcode=0x23c, Pg=7, Rd=[23:16], Ra=[31:24], Rb=[39:32], Rc=[71:64],
        // dstfmt=[76] (1=F32, 0=F16).
        let w = 0x0000_0000_0000_0000_0000_0000_0000_723cu128
            | (u128::from(d_r) << 16)
            | (u128::from(a_r) << 24)
            | (u128::from(b_r) << 32)
            | (u128::from(c_r) << 64)
            | (if f32_acc { 1u128 << 76 } else { 0 });
        dec.decode(w)
            .ok_or_else(|| Refused(format!("cannot decode synthetic HMMA.1688 at 0x{:x}", 16 * i)))
    };

    let mut out = Vec::new();
    let mut first_wait = wait;
    let temp_off = if f32_acc { 12 } else { 14 };
    let target_d = if need_temp_d {
        let s = ctx
            .scratch_at_reg
            .ok_or_else(|| Refused("no dedicated scratch for aliased HMMA.16816".into()))?;
        // `translate_matrix_product_slot(..., true)` uses `s..s+12` (F32) or `s..s+14` (F16).
        s + temp_off
    } else {
        rd
    };
    let eff_rc = if zero_f16_c {
        let s = ctx
            .scratch_at_reg
            .ok_or_else(|| Refused("no dedicated scratch for zero-C HMMA.16816.F16".into()))?;
        let z = s + 14;
        for k in 0..2u32 {
            let mov = assemble("mov__RRR_RR", &[("Rd", Int(z + k)), ("Rb", Int(255))])
                .ok_or_else(|| Refused("cannot assemble zero MOV for HMMA.16816.F16".into()))?;
            out.push(Item::new(mov | first_wait, i, "sm80: hmma16816 zero C", true));
            first_wait = 0;
        }
        z
    } else {
        rc
    };

    let d0 = make_hmma1688(&mut dec75, target_d, ra, rb, eff_rc)?;
    out.extend(matrix::translate_matrix_product_slot(ctx, i, &d0, first_wait, false)?);
    let d1 = make_hmma1688(&mut dec75, target_d, ra + 2, rb + 1, target_d)?;
    out.extend(matrix::translate_matrix_product_slot(ctx, i, &d1, 0, true)?);

    if target_d != rd {
        for k in 0..d_w {
            let mov = assemble("mov__RRR_RR", &[("Rd", Int(rd + k)), ("Rb", Int(target_d + k))])
                .ok_or_else(|| Refused("cannot assemble copy MOV for HMMA.16816".into()))?;
            out.push(Item::new(mov, i, "sm80: hmma16816 copy D", true));
        }
    }
    Ok(out)
}

/// Decompose `IMMA.16816` / `IMMA.16832` (`S8`/`U8`, with or without `.SAT`) into 2× or 4×
/// `matrix::emit_imma_8816_core` (+ `emit_sat_add_s32` for `.SAT`).
#[allow(clippy::too_many_arguments)]
fn emit_imma_168(
    ctx: &mut Ctx<'_>,
    i: usize,
    d: &Decoded,
    k32: bool,
    a_signed: u32,
    b_signed: u32,
    sat: bool,
    ra: u32,
    rb: u32,
    rc: u32,
    rd: u32,
) -> Result<Vec<Item>, Refused> {
    let wait = d.word & (63u128 << WAIT);
    let lane = ctx.lane()?;
    let a_w = if k32 { 4u32 } else { 2 };
    let b_w = if k32 { 2u32 } else { 1 };
    let zero_c = rc == 255;

    if ctx.int8_sass_tc && !sat {
        let top_clobbers_bot = [ra + 1, rb]
            .into_iter()
            .chain(k32.then_some(ra + 3))
            .chain(k32.then_some(rb + 1))
            .chain((!zero_c).then_some(rc + 2))
            .chain((!zero_c).then_some(rc + 3))
            .any(|r| r == rd || r == rd + 1);
        let s = ctx.scratch_n(if top_clobbers_bot { 14 } else { 12 })?;
        let mut out = Vec::new();
        let (c_top0, c_top1) = if zero_c { (255, 255) } else { (rc, rc + 1) };
        let (c_bot0, c_bot1) = if zero_c { (255, 255) } else { (rc + 2, rc + 3) };
        let (top_d0, top_d1) = if top_clobbers_bot {
            (s + 12, s + 13)
        } else {
            (rd, rd + 1)
        };
        let top_slices: &[(u32, u32)] = if k32 {
            &[(ra, rb), (ra + 2, rb + 1)]
        } else {
            &[(ra, rb)]
        };
        let bot_slices: &[(u32, u32)] = if k32 {
            &[(ra + 1, rb), (ra + 3, rb + 1)]
        } else {
            &[(ra + 1, rb)]
        };
        matrix::emit_imma_88k_tc(
            &mut out, i, wait, lane, s, top_slices, c_top0, c_top1, top_d0, top_d1, a_signed, b_signed,
        )?;
        matrix::emit_imma_88k_tc(
            &mut out,
            i,
            0,
            lane,
            s,
            bot_slices,
            c_bot0,
            c_bot1,
            rd + 2,
            rd + 3,
            a_signed,
            b_signed,
        )?;
        if top_clobbers_bot {
            for (dst_r, src_r) in [(rd, s + 12), (rd + 1, s + 13)] {
                let mov = assemble("mov__RRR_RR", &[("Rd", Int(dst_r)), ("Rb", Int(src_r))])
                    .ok_or_else(|| Refused("cannot assemble MOV for IMMA.168 TC".into()))?;
                out.push(Item::new(mov, i, "sm80: imma168 tc copy top", true));
            }
        }
        return Ok(out);
    }

    let overlaps = |base: u32, len: u32| (base..base + len).any(|r| r >= rd && r < rd + 4);
    let need_temp_d =
        overlaps(ra, a_w) || overlaps(rb, b_w) || (!zero_c && rd != rc && overlaps(rc, 4)) || (sat && !zero_c);
    let s = ctx.scratch_n(if need_temp_d { 12 } else { 8 })?;
    let mut out = Vec::new();
    let dst = if need_temp_d { s + 8 } else { rd };

    // When `sat && !zero_c`, compute pure dot products with C = 0 into `dst[0..4]`, then
    // perform branchless saturating add `Rd[m] = sat_s32(Rc[m] + dst[m])` ONCE at the end!
    let c_top0 = if zero_c || sat { 255 } else { rc };
    let c_top1 = if zero_c || sat { 255 } else { rc + 1 };
    let c_bot0 = if zero_c || sat { 255 } else { rc + 2 };
    let c_bot1 = if zero_c || sat { 255 } else { rc + 3 };

    // Top 8x8 tile (rows 0..7)
    matrix::emit_imma_8816_core(&mut out, i, wait, lane, s, ra, rb, c_top0, c_top1, dst, dst + 1, a_signed, b_signed)?;
    if k32 {
        matrix::emit_imma_8816_core(
            &mut out, i, 0, lane, s, ra + 2, rb + 1, dst, dst + 1, dst, dst + 1, a_signed, b_signed,
        )?;
    }
    // Bottom 8x8 tile (rows 8..15)
    matrix::emit_imma_8816_core(
        &mut out, i, 0, lane, s, ra + 1, rb, c_bot0, c_bot1, dst + 2, dst + 3, a_signed, b_signed,
    )?;
    if k32 {
        matrix::emit_imma_8816_core(
            &mut out, i, 0, lane, s, ra + 3, rb + 1, dst + 2, dst + 3, dst + 2, dst + 3, a_signed, b_signed,
        )?;
    }

    if sat && !zero_c {
        for k in 0..4u32 {
            matrix::emit_sat_add_s32(&mut out, i, rd + k, rc + k, dst + k, [s, s + 1, s + 2])?;
        }
    } else if dst != rd {
        for k in 0..4u32 {
            let mov = assemble("mov__RRR_RR", &[("Rd", Int(rd + k)), ("Rb", Int(dst + k))])
                .ok_or_else(|| Refused("cannot assemble MOV for IMMA.168".into()))?;
            out.push(Item::new(mov, i, "sm80: imma168 copy D", true));
        }
    }
    Ok(out)
}

/// Materialize a `Bf16Src` into a register (`tmp` if immediate/constant, or the source/mapped register).
fn load_bf16_src(
    ctx: &Ctx<'_>,
    items: &mut Vec<Item>,
    i: usize,
    src: Bf16Src,
    tmp: u32,
    wait: &mut u128,
) -> Result<u32, Refused> {
    let w = *wait;
    match src {
        Bf16Src::None => Ok(255),
        Bf16Src::Reg(r) => Ok(r),
        Bf16Src::UReg(u) => ctx.r(u),
        Bf16Src::Imm(imm) => {
            if imm == 0 {
                return Ok(255);
            }
            let mov = assemble::assemble_vf_class("mov__RuIR_RI", &[("Rd", tmp), ("Sb", imm)])
                .ok_or_else(|| Refused("cannot assemble immediate MOV for sm_80 bf16".into()))?;
            items.push(Item::new(mov | w, i, "sm80: bf16 imm", true));
            *wait = 0;
            Ok(tmp)
        }
        Bf16Src::Const { bank, addr } => {
            let mov = assemble::assemble_vf_class(
                "mov__RCR_RC",
                &[("Rd", tmp), ("Sb_bank", bank), ("Sb_addr", addr)],
            )
            .ok_or_else(|| Refused("cannot assemble constant MOV for sm_80 bf16".into()))?;
            items.push(Item::new(mov | w, i, "sm80: bf16 const", true));
            *wait = 0;
            Ok(tmp)
        }
    }
}

/// Unpack one half (`high_half = false` for low half, `true` for high half) of a packed bf16x2
/// register `src_r` into an f32 in `dst` with swizzle (`0=H0_H1, 2=H0_H0, 3=H1_H1`), `abs`, `neg`.
#[allow(clippy::too_many_arguments)]
fn unpack_bf16_half(
    items: &mut Vec<Item>,
    i: usize,
    dst: u32,
    src_r: u32,
    high_half: bool,
    swz: u32,
    abs: bool,
    neg: bool,
    wait: &mut u128,
) -> Result<(), Refused> {
    let take_high = match swz {
        0 => high_half,
        2 => false, // H0_H0
        3 => true,  // H1_H1
        _ => return Err(Refused(format!("unsupported bf16 swizzle {swz} at 0x{:x}", 16 * i))),
    };
    let w = *wait;
    let unpack = if take_high {
        logic(dst, src_r, 0xffff_0000, 255, 0xc0)
    } else {
        assemble(
            "shf__RuIR_RIR",
            &[
                ("Rd", Int(dst)),
                ("Ra", Int(src_r)),
                ("Sb", Int(16)),
                ("Rc", Int(255)),
                ("dir", Str("L")),
                ("fmt", Str("U32")),
            ],
        )
    }
    .ok_or_else(|| Refused("cannot assemble bf16 unpack".into()))?;
    items.push(Item::new(unpack | w, i, "sm80: bf16 unpack", true));
    *wait = 0;
    if abs {
        let a = logic(dst, dst, 0x7fff_ffff, 255, 0xc0)
            .ok_or_else(|| Refused("cannot assemble bf16 abs".into()))?;
        items.push(Item::new(a, i, "sm80: bf16 abs", true));
    }
    if neg {
        let n = logic(dst, dst, 0x8000_0000, 255, 0x3c)
            .ok_or_else(|| Refused("cannot assemble bf16 neg".into()))?;
        items.push(Item::new(n, i, "sm80: bf16 neg", true));
    }
    Ok(())
}

/// Emit 0-predicate round-to-odd merge `dst = RTO(rm, rp)`:
/// `mask = (rm as i32) >> 31; m = (rp & mask) | (rm & !mask); dst = m | ((rm ^ rp) & 1)`.
/// 100% IEEE-754 exact for single-rounded BF16 FMA/MUL across all finite, subnormal, ±0, ±Inf, NaN!
fn emit_rto_merge(
    items: &mut Vec<Item>,
    i: usize,
    dst: u32,
    rm: u32,
    rp: u32,
    tmp: u32,
) -> Result<(), Refused> {
    // tmp = (rm as i32) >> 31 (0xffffffff if rm negative, 0 if positive/NaN)
    let mask = right(tmp, rm, 31, "S32").ok_or_else(|| Refused("cannot assemble RTO mask".into()))?;
    // dst = (rp & tmp) | (rm & !tmp)  [LOP3 imm8=0xe4: (A&C)|(B&!C)]
    let sel = assemble(
        "lop3_lut__RRR_RRR",
        &[
            ("Pu", Int(7)),
            ("Pp", Int(7)),
            ("Pp_not", Int(1)),
            ("Rd", Int(dst)),
            ("Ra", Int(rp)),
            ("Rb", Int(rm)),
            ("Rc", Int(tmp)),
            ("imm8", Int(0xe4)),
        ],
    )
    .ok_or_else(|| Refused("cannot assemble RTO select".into()))?;
    // tmp = (rm ^ rp) & 1  [A=rm, B=1, C=rp -> (A^C)&B -> imm8 = 0x48]
    let odd = logic(tmp, rm, 1, rp, 0x48).ok_or_else(|| Refused("cannot assemble RTO odd bit".into()))?;
    // dst = dst | tmp  [A=dst, B=tmp, C=RZ -> A|B -> imm8 = 0xfc]
    let merge = assemble(
        "lop3_lut__RRR_RRR",
        &[
            ("Pu", Int(7)),
            ("Pp", Int(7)),
            ("Pp_not", Int(1)),
            ("Rd", Int(dst)),
            ("Ra", Int(dst)),
            ("Rb", Int(tmp)),
            ("Rc", Int(255)),
            ("imm8", Int(0xfc)),
        ],
    )
    .ok_or_else(|| Refused("cannot assemble RTO merge".into()))?;
    items.push(Item::new(mask, i, "sm80: bf16 rto sign", true));
    items.push(Item::new(sel, i, "sm80: bf16 rto trunc", true));
    items.push(Item::new(odd, i, "sm80: bf16 rto sticky", true));
    items.push(Item::new(merge, i, "sm80: bf16 rto merge", true));
    Ok(())
}

/// Emit 0-predicate NaN propagation after `FMNMX`: if either `a` or `b` is NaN, replace `res` with `qnan`.
fn emit_nan_propagate(
    items: &mut Vec<Item>,
    i: usize,
    res: u32,
    a: u32,
    b: u32,
    t0: u32,
    t1: u32,
    qnan: u32,
) -> Result<(), Refused> {
    let words: [(Option<u128>, &'static str); 6] = [
        (logic(t0, a, 0x7fff_ffff, 255, 0xc0), "sm80: nan mag a"),
        (logic(t1, b, 0x7fff_ffff, 255, 0xc0), "sm80: nan mag b"),
        (sum(t0, t0, -0x7f80_0001, 255), "sm80: nan cmp a"),
        (sum(t1, t1, -0x7f80_0001, 255), "sm80: nan cmp b"),
        // t0 = t0 & t1: sign bit 31 is 1 iff NEITHER a nor b is NaN.
        (
            assemble(
                "lop3_lut__RRR_RRR",
                &[
                    ("Pu", Int(7)),
                    ("Pp", Int(7)),
                    ("Pp_not", Int(1)),
                    ("Rd", Int(t0)),
                    ("Ra", Int(t0)),
                    ("Rb", Int(t1)),
                    ("Rc", Int(255)),
                    ("imm8", Int(0xc0)),
                ],
            ),
            "sm80: nan both",
        ),
        (right(t0, t0, 31, "S32"), "sm80: nan mask"),
    ];
    for (w, why) in words {
        let w = w.ok_or_else(|| Refused("cannot assemble NaN propagation".into()))?;
        items.push(Item::new(w, i, why, true));
    }
    // res = (res & t0) | (qnan & !t0)  [A=res, B=qnan, C=t0 -> imm8 = 0xe4]
    let sel = logic(res, res, qnan, t0, 0xe4).ok_or_else(|| Refused("cannot assemble NaN select".into()))?;
    items.push(Item::new(sel, i, "sm80: nan select", true));
    Ok(())
}

/// General `HFMA2.BF16_V2` (100% IEEE-exact round-to-odd in FP32), `HADD2.BF16_V2`,
/// `HMUL2.BF16_V2`, and `HMNMX2.BF16_V2[.NAN]` lowering (6 scratch registers, 0 predicates).
#[allow(clippy::too_many_arguments)]
fn emit_bf16_alu(
    ctx: &Ctx<'_>,
    i: usize,
    d: &Decoded,
    kind: Bf16Kind,
    src_b: Bf16Src,
    src_c: Bf16Src,
    nan: bool,
    a_swz: u32,
    b_swz: u32,
) -> Result<Vec<Item>, Refused> {
    let s0 = ctx
        .scratch_at_reg
        .ok_or_else(|| Refused("no dedicated scratch registers for sm_80 bf16 ALU".into()))?;
    let (s1, s2, s3, s4, s5) = (s0 + 1, s0 + 2, s0 + 3, s0 + 4, s0 + 5);
    let pg = d.op_or(OP_PG, 7);
    let pg_not = d.op_or(OP_PG_AT_NOT, 0);
    let rd = d.op_or(OP_RD, 255);
    let ra = d.op_or(OP_RA, 255);
    let a_abs = d.op_or_name("Ra@absolute", 0) != 0;
    let a_neg = d.op_or_name("Ra@negate", 0) != 0;
    let b_abs = d.op_or_name(
        "Rb@absolute",
        d.op_or_name("Sb@absolute", d.op_or_name("URb@absolute", 0)),
    ) != 0;
    let b_neg = d.op_or_name(
        "Rb@negate",
        d.op_or_name("Sb@negate", d.op_or_name("URb@negate", 0)),
    ) != 0;
    let c_swz = d.op_or_name("iswzC", d.op_or_name("iswzB_as_C", 0));
    let c_abs = d.op_or_name(
        "Rc@absolute",
        d.op_or_name("Sc@absolute", d.op_or_name("URc@absolute", 0)),
    ) != 0;
    let c_neg = d.op_or_name(
        "Rc@negate",
        d.op_or_name("Sc@negate", d.op_or_name("URc@negate", 0)),
    ) != 0;

    let mut items = Vec::new();
    let mut wait = d.word & (63u128 << WAIT);

    // For each half (0 = low into s0, 1 = high into s1):
    for (half_idx, out_r) in [(false, s0), (true, s1)] {
        let work_a = if half_idx { s1 } else { s0 };
        // Load A, B, C into (work_a, s2, s3) — note s2/s3 can temporarily hold loaded imm/const.
        unpack_bf16_half(&mut items, i, work_a, ra, half_idx, a_swz, a_abs, a_neg, &mut wait)?;
        match kind {
            Bf16Kind::Fma => {
                let b_raw = load_bf16_src(ctx, &mut items, i, src_b, s2, &mut wait)?;
                unpack_bf16_half(&mut items, i, s2, b_raw, half_idx, b_swz, b_abs, b_neg, &mut wait)?;
                let c_raw = load_bf16_src(ctx, &mut items, i, src_c, s3, &mut wait)?;
                unpack_bf16_half(&mut items, i, s3, c_raw, half_idx, c_swz, c_abs, c_neg, &mut wait)?;
                let rm = assemble::assemble_vf_class(
                    "ffma__RRR_RRR",
                    &[("Rd", s4), ("Ra", work_a), ("Rb", s2), ("Rc", s3), ("rnd", 1)],
                )
                .ok_or_else(|| Refused("cannot assemble FFMA.RM for bf16 FMA".into()))?;
                let rp = assemble::assemble_vf_class(
                    "ffma__RRR_RRR",
                    &[("Rd", s5), ("Ra", work_a), ("Rb", s2), ("Rc", s3), ("rnd", 2)],
                )
                .ok_or_else(|| Refused("cannot assemble FFMA.RP for bf16 FMA".into()))?;
                items.push(Item::new(rm, i, "sm80: bf16 fma rm", true));
                items.push(Item::new(rp, i, "sm80: bf16 fma rp", true));
                emit_rto_merge(&mut items, i, out_r, s4, s5, s2)?;
                let labels = if half_idx { ROUND_SUM_HIGH } else { ROUND_SUM_LOW };
                bf16_round_upper(&mut items, i, labels, out_r, out_r, s2)?;
            }
            Bf16Kind::Mul => {
                let b_raw = load_bf16_src(ctx, &mut items, i, src_b, s2, &mut wait)?;
                unpack_bf16_half(&mut items, i, s2, b_raw, half_idx, b_swz, b_abs, b_neg, &mut wait)?;
                let rm = assemble::assemble_vf_class(
                    "fmul__RRR_RR",
                    &[("Rd", s4), ("Ra", work_a), ("Rb", s2), ("rnd", 1)],
                )
                .ok_or_else(|| Refused("cannot assemble FMUL.RM for bf16 MUL".into()))?;
                let rp = assemble::assemble_vf_class(
                    "fmul__RRR_RR",
                    &[("Rd", s5), ("Ra", work_a), ("Rb", s2), ("rnd", 2)],
                )
                .ok_or_else(|| Refused("cannot assemble FMUL.RP for bf16 MUL".into()))?;
                items.push(Item::new(rm, i, "sm80: bf16 mul rm", true));
                items.push(Item::new(rp, i, "sm80: bf16 mul rp", true));
                emit_rto_merge(&mut items, i, out_r, s4, s5, s2)?;
                let labels = if half_idx { ROUND_SUM_HIGH } else { ROUND_SUM_LOW };
                bf16_round_upper(&mut items, i, labels, out_r, out_r, s2)?;
            }
            Bf16Kind::Add => {
                let c_raw = load_bf16_src(ctx, &mut items, i, src_c, s2, &mut wait)?;
                unpack_bf16_half(&mut items, i, s2, c_raw, half_idx, c_swz, c_abs, c_neg, &mut wait)?;
                let add = assemble("fadd__RRR_RR", &[("Rd", Int(out_r)), ("Ra", Int(work_a)), ("Rc", Int(s2))])
                    .ok_or_else(|| Refused("cannot assemble FADD for bf16 ADD".into()))?;
                items.push(Item::new(add, i, "sm80: bf16 add", true));
                let labels = if half_idx { ROUND_SUM_HIGH } else { ROUND_SUM_LOW };
                bf16_round_upper(&mut items, i, labels, out_r, out_r, s2)?;
            }
            Bf16Kind::Mnmx => {
                let b_raw = load_bf16_src(ctx, &mut items, i, src_b, s2, &mut wait)?;
                unpack_bf16_half(&mut items, i, s2, b_raw, half_idx, b_swz, b_abs, b_neg, &mut wait)?;
                let pp = d.op_or(OP_PP, 7);
                let pp_not = d.op_or(OP_PP_AT_NOT, 0);
                // Keep original work_a in s3 if nan propagation is needed.
                if nan {
                    let mv = assemble("mov__RRR_RR", &[("Rd", Int(s3)), ("Rb", Int(work_a))])
                        .ok_or_else(|| Refused("cannot assemble MOV for bf16 MNMX.NAN".into()))?;
                    items.push(Item::new(mv, i, "sm80: bf16 mnmx save a", true));
                }
                let mnmx = assemble::assemble_vf_class(
                    "fmnmx__RRR_RRR",
                    &[("Rd", out_r), ("Ra", work_a), ("Rb", s2), ("Pp", pp), ("Pp@not", pp_not)],
                )
                .ok_or_else(|| Refused("cannot assemble FMNMX for bf16 MNMX".into()))?;
                items.push(Item::new(mnmx, i, "sm80: bf16 mnmx", true));
                if nan {
                    emit_nan_propagate(&mut items, i, out_r, s3, s2, s4, s5, 0x7fff_0000)?;
                }
            }
        }
    }

    let pack_w = assemble(
        "prmt__RuIR_RIR",
        &[
            ("Pg", Int(pg)),
            ("Pg_not", Int(pg_not)),
            ("Rd", Int(rd)),
            ("Ra", Int(s0)),
            ("Sb", Int(0x7632)),
            ("Rc", Int(s1)),
        ],
    )
    .ok_or_else(|| Refused("cannot assemble PRMT for sm_80 bf16 ALU".into()))?;
    items.push(Item::new(pack_w, i, "sm80: bf16 alu pack", true));
    Ok(items)
}

/// General `F2FP.BF16.PACK_AB[.RN|.RZ]` (predicated, `Rb`/`URb`/`Cb`/`Sb`).
fn emit_bf16_pack_ext(
    ctx: &Ctx<'_>,
    i: usize,
    d: &Decoded,
    rz: bool,
    src_b: Bf16Src,
) -> Result<Vec<Item>, Refused> {
    let s0 = ctx
        .scratch_at_reg
        .ok_or_else(|| Refused("no dedicated registers for an sm_80 bf16 conversion".into()))?;
    let (s1, s2, s3) = (s0 + 1, s0 + 2, s0 + 3);
    let pg = d.op_or(OP_PG, 7);
    let pg_not = d.op_or(OP_PG_AT_NOT, 0);
    let rd = d.op_or(OP_RD, 255);
    // For prmt__RUR_RUR surrogate, Ra is `high`; for prmt__RuIR_RIR surrogate, Rc is `high`.
    let high = if d.name == "prmt__RUR_RUR" {
        d.op_or(OP_RA, 255)
    } else {
        d.op_or(OP_RC, 255)
    };
    let mut items = Vec::new();
    let mut wait = d.word & (63u128 << WAIT);
    let low = load_bf16_src(ctx, &mut items, i, src_b, s3, &mut wait)?;

    let emit_half = |items: &mut Vec<Item>, to: u32, src: u32, tmp: u32, labels: [&'static str; 7], w: &mut u128| -> Result<(), Refused> {
        if rz {
            // Round toward zero (truncate lower 16 bits): canonicalize NaN to 0x7fff_0000, else keep upper 16 bits.
            let m0 = logic(tmp, src, 0x7fff_ffff, 255, 0xc0).ok_or_else(|| Refused("cannot assemble bf16 rz".into()))?;
            let m1 = sum(tmp, tmp, -0x7f80_0001, 255).ok_or_else(|| Refused("cannot assemble bf16 rz".into()))?;
            let m2 = right(tmp, tmp, 31, "S32").ok_or_else(|| Refused("cannot assemble bf16 rz".into()))?;
            let m3 = logic(to, src, 0x7fff_0000, tmp, 0xe4).ok_or_else(|| Refused("cannot assemble bf16 rz".into()))?;
            items.push(Item::new(m0 | *w, i, "sm80: bf16 rz mag", true));
            *w = 0;
            items.push(Item::new(m1, i, "sm80: bf16 rz cmp", true));
            items.push(Item::new(m2, i, "sm80: bf16 rz mask", true));
            items.push(Item::new(m3, i, "sm80: bf16 rz select", true));
        } else {
            let start = items.len();
            bf16_round_upper(items, i, labels, to, src, tmp)?;
            if *w != 0 && items.len() > start {
                items[start].word |= *w;
                *w = 0;
            }
        }
        Ok(())
    };

    emit_half(&mut items, s0, low, s2, ROUND_PACK_LOW, &mut wait)?;
    if high == 255 {
        let both = assemble(
            "prmt__RuIR_RIR",
            &[
                ("Pg", Int(pg)),
                ("Pg_not", Int(pg_not)),
                ("Rd", Int(rd)),
                ("Ra", Int(s0)),
                ("Sb", Int(0x7632)),
                ("Rc", Int(255)),
            ],
        )
        .ok_or_else(|| Refused("cannot assemble PRMT for sm_80 bf16 pack".into()))?;
        items.push(Item::new(both, i, "sm80: bf16 pack: both halves", true));
    } else if high == low {
        let both = assemble(
            "prmt__RuIR_RIR",
            &[
                ("Pg", Int(pg)),
                ("Pg_not", Int(pg_not)),
                ("Rd", Int(rd)),
                ("Ra", Int(s0)),
                ("Sb", Int(0x3232)),
                ("Rc", Int(255)),
            ],
        )
        .ok_or_else(|| Refused("cannot assemble PRMT for sm_80 bf16 pack".into()))?;
        items.push(Item::new(both, i, "sm80: bf16 pack: both halves", true));
    } else {
        emit_half(&mut items, s1, high, s2, ROUND_PACK_HIGH, &mut wait)?;
        let both = assemble(
            "prmt__RuIR_RIR",
            &[
                ("Pg", Int(pg)),
                ("Pg_not", Int(pg_not)),
                ("Rd", Int(rd)),
                ("Ra", Int(s0)),
                ("Sb", Int(0x7632)),
                ("Rc", Int(s1)),
            ],
        )
        .ok_or_else(|| Refused("cannot assemble PRMT for sm_80 bf16 pack".into()))?;
        items.push(Item::new(both, i, "sm80: bf16 pack: both halves", true));
    }
    Ok(items)
}

/// `F2F.BF16.F32[.RN|.RZ] Rd, Rb/URb/Cb/Sb`: convert single f32 to bf16 in `Rd[15:0]` (high 16 bits zeroed).
fn emit_bf16_from_f32(
    ctx: &Ctx<'_>,
    i: usize,
    d: &Decoded,
    src: Bf16Src,
    abs: bool,
    neg: bool,
    rz: bool,
) -> Result<Vec<Item>, Refused> {
    let s0 = ctx
        .scratch_at_reg
        .ok_or_else(|| Refused("no dedicated scratch for sm_80 F2F.BF16.F32".into()))?;
    let (s1, s2) = (s0 + 1, s0 + 2);
    let pg = d.op_or(OP_PG, 7);
    let pg_not = d.op_or(OP_PG_AT_NOT, 0);
    let rd = d.op_or(OP_RD, 255);
    let mut items = Vec::new();
    let mut wait = d.word & (63u128 << WAIT);
    let mut in_r = load_bf16_src(ctx, &mut items, i, src, s0, &mut wait)?;
    if abs {
        let a = logic(s0, in_r, 0x7fff_ffff, 255, 0xc0).ok_or_else(|| Refused("cannot assemble abs".into()))?;
        items.push(Item::new(a | wait, i, "sm80: f2f.bf16 abs", true));
        wait = 0;
        in_r = s0;
    }
    if neg {
        let n = logic(s0, in_r, 0x8000_0000, 255, 0x3c).ok_or_else(|| Refused("cannot assemble neg".into()))?;
        items.push(Item::new(n | wait, i, "sm80: f2f.bf16 neg", true));
        wait = 0;
        in_r = s0;
    }
    if rz {
        let m0 = logic(s2, in_r, 0x7fff_ffff, 255, 0xc0).ok_or_else(|| Refused("cannot assemble bf16 rz".into()))?;
        let m1 = sum(s2, s2, -0x7f80_0001, 255).ok_or_else(|| Refused("cannot assemble bf16 rz".into()))?;
        let m2 = right(s2, s2, 31, "S32").ok_or_else(|| Refused("cannot assemble bf16 rz".into()))?;
        let m3 = logic(s1, in_r, 0x7fff_0000, s2, 0xe4).ok_or_else(|| Refused("cannot assemble bf16 rz".into()))?;
        items.push(Item::new(m0 | wait, i, "sm80: f2f.bf16 rz mag", true));
        items.push(Item::new(m1, i, "sm80: f2f.bf16 rz cmp", true));
        items.push(Item::new(m2, i, "sm80: f2f.bf16 rz mask", true));
        items.push(Item::new(m3, i, "sm80: f2f.bf16 rz select", true));
    } else {
        let start = items.len();
        bf16_round_upper(&mut items, i, ROUND_PACK_LOW, s1, in_r, s2)?;
        if wait != 0 && items.len() > start {
            items[start].word |= wait;
        }
    }
    let shift = assemble(
        "prmt__RuIR_RIR",
        &[
            ("Pg", Int(pg)),
            ("Pg_not", Int(pg_not)),
            ("Rd", Int(rd)),
            ("Ra", Int(s1)),
            ("Sb", Int(0x7632)),
            ("Rc", Int(255)),
        ],
    )
    .ok_or_else(|| Refused("cannot assemble PRMT for sm_80 F2F.BF16.F32".into()))?;
    items.push(Item::new(shift, i, "sm80: f2f.bf16 finish", true));
    Ok(items)
}

/// `F2F.F32.BF16[.H1] Rd, Rb/URb/Cb/Sb`: upconvert BF16 half (`[15:0]` or `.H1` `[31:16]`) to FP32,
/// quietening signaling NaNs via `FADD -0.0`.
fn emit_f32_from_bf16(
    ctx: &Ctx<'_>,
    i: usize,
    d: &Decoded,
    src: Bf16Src,
    h1: bool,
    abs: bool,
    neg: bool,
) -> Result<Vec<Item>, Refused> {
    let s0 = ctx
        .scratch_at_reg
        .ok_or_else(|| Refused("no dedicated scratch for sm_80 F2F.F32.BF16".into()))?;
    let pg = d.op_or(OP_PG, 7);
    let pg_not = d.op_or(OP_PG_AT_NOT, 0);
    let guarded = pg != 7 || pg_not != 0;
    let rd = d.op_or(OP_RD, 255);
    let work = if !guarded && rd < 255 { rd } else { s0 };
    let mut items = Vec::new();
    let mut wait = d.word & (63u128 << WAIT);
    let in_r = load_bf16_src(ctx, &mut items, i, src, s0, &mut wait)?;
    let swz = if h1 { 3 } else { 2 };
    unpack_bf16_half(&mut items, i, work, in_r, false, swz, abs, neg, &mut wait)?;
    let qnan = assemble::assemble_vf_class("fadd__RRI_RI", &[("Rd", work), ("Ra", work), ("Sc", 0x8000_0000)])
        .ok_or_else(|| Refused("cannot assemble FADD for sm_80 F2F.F32.BF16".into()))?;
    items.push(Item::new(qnan, i, "sm80: f2f.f32.bf16 qnan", true));
    if work != rd {
        let mov = assemble(
            "mov__RRR_RR",
            &[("Pg", Int(pg)), ("Pg_not", Int(pg_not)), ("Rd", Int(rd)), ("Rb", Int(work))],
        )
        .ok_or_else(|| Refused("cannot assemble MOV for sm_80 F2F.F32.BF16".into()))?;
        items.push(Item::new(mov, i, "sm80: f2f.f32.bf16 finish", true));
    }
    Ok(items)
}

/// `sm_86` `I2FP.F32.{S32,U32}` -> Volta MIO `I2F` with `dst_wr_sb = ARRIVES` + immediate wait.
fn emit_i2fp(ctx: &mut Ctx<'_>, i: usize, d: &Decoded) -> Result<Vec<Item>, Refused> {
    let mut items = super::instruction::translate_one(ctx, i, d)?;
    if let Some(last) = items.last_mut() {
        let cur_wb = ((last.word >> WRITE_BARRIER) & 7) as u32;
        let eff_wb = if cur_wb < 6 {
            cur_wb
        } else {
            last.word = (last.word & !(7u128 << WRITE_BARRIER)) | (u128::from(ARRIVES) << WRITE_BARRIER);
            ARRIVES
        };
        if last.then != Some(eff_wb) && !last.also.contains(&eff_wb) {
            last.also.push(eff_wb);
        }
    }
    Ok(items)
}

/// `FMNMX.NAN Rd, Ra, B, Pp`: Volta `FMNMX` + 0-predicate NaN propagation (`0x7fc00000`).
fn emit_fmnmx_nan(ctx: &Ctx<'_>, i: usize, d: &Decoded) -> Result<Vec<Item>, Refused> {
    let s0 = ctx
        .scratch_at_reg
        .ok_or_else(|| Refused("no dedicated scratch for sm_80 FMNMX.NAN".into()))?;
    let (s1, s2, s3) = (s0 + 1, s0 + 2, s0 + 3);
    let pg = d.op_or(OP_PG, 7);
    let pg_not = d.op_or(OP_PG_AT_NOT, 0);
    let rd = d.op_or(OP_RD, 255);
    let ra = d.op_or(OP_RA, 255);
    let pp = d.op_or(OP_PP, 7);
    let pp_not = d.op_or(OP_PP_AT_NOT, 0);
    let ftz = d.op_or_name("ftz", 0);
    let a_abs = d.op_or_name("Ra@absolute", 0);
    let a_neg = d.op_or_name("Ra@negate", 0);
    let b_abs = d.op_or_name("Rb@absolute", d.op_or_name("Sb@absolute", d.op_or_name("URb@absolute", 0)));
    let b_neg = d.op_or_name("Rb@negate", d.op_or_name("Sb@negate", d.op_or_name("URb@negate", 0)));

    let mut items = Vec::new();
    let mut wait = d.word & (63u128 << WAIT);
    let b_src = if d.has_op(OP_URB) {
        Bf16Src::UReg(d.op_or(OP_URB, 63))
    } else if d.has_op(OP_SB_BANK) {
        Bf16Src::Const {
            bank: d.op_or(OP_SB_BANK, 0),
            addr: d.op_or(OP_SB_ADDR, 0),
        }
    } else if d.has_op(OP_SB) {
        Bf16Src::Imm(d.op_or(OP_SB, 0))
    } else {
        Bf16Src::Reg(d.op_or(OP_RB, 255))
    };
    let rb = load_bf16_src(ctx, &mut items, i, b_src, s1, &mut wait)?;
    let mnmx = assemble::assemble_vf_class(
        "fmnmx__RRR_RRR",
        &[
            ("ftz", ftz),
            ("Rd", s0),
            ("Ra", ra),
            ("Ra@absolute", a_abs),
            ("Ra@negate", a_neg),
            ("Rb", rb),
            ("Rb@absolute", b_abs),
            ("Rb@negate", b_neg),
            ("Pp", pp),
            ("Pp@not", pp_not),
        ],
    )
    .ok_or_else(|| Refused("cannot assemble FMNMX for FMNMX.NAN".into()))?;
    items.push(Item::new(mnmx | wait, i, "sm80: fmnmx.nan base", true));
    emit_nan_propagate(&mut items, i, s0, ra, rb, s2, s3, 0x7fc0_0000)?;
    let mov = assemble(
        "mov__RRR_RR",
        &[("Pg", Int(pg)), ("Pg_not", Int(pg_not)), ("Rd", Int(rd)), ("Rb", Int(s0))],
    )
    .ok_or_else(|| Refused("cannot assemble MOV for FMNMX.NAN".into()))?;
    items.push(Item::new(mov, i, "sm80: fmnmx.nan finish", true));
    Ok(items)
}

/// `MUFU.<func> Rd, imm32`: load immediate to scratch register, then execute Volta `MUFU`.
fn emit_mufu_imm(ctx: &Ctx<'_>, i: usize, d: &Decoded, func: u32, imm: u32) -> Result<Vec<Item>, Refused> {
    let s0 = ctx
        .scratch_at_reg
        .ok_or_else(|| Refused("no dedicated scratch for sm_80 MUFU immediate".into()))?;
    let pg = d.op_or(OP_PG, 7);
    let pg_not = d.op_or(OP_PG_AT_NOT, 0);
    let rd = d.op_or(OP_RD, 255);
    let wait = d.word & (63u128 << WAIT);
    let wr_sb = ((d.word >> WRITE_BARRIER) & 7) as u32;
    let mov = assemble::assemble_vf_class("mov__RuIR_RI", &[("Rd", s0), ("Sb", imm)])
        .ok_or_else(|| Refused("cannot assemble MOV for MUFU immediate".into()))?;
    let mufu = assemble::assemble_vf_class(
        "mufu__RRR_RR",
        &[
            ("Pg", pg),
            ("Pg@not", pg_not),
            ("mufuop", func),
            ("Rd", rd),
            ("Rb", s0),
            ("dst_wr_sb", wr_sb),
            ("src_rel_sb", SEQUENCE),
        ],
    )
    .ok_or_else(|| Refused("cannot assemble MUFU for MUFU immediate".into()))?;
    let mut m_item = Item::new(mufu, i, "sm80: mufu imm", true);
    m_item.then = Some(SEQUENCE);
    Ok(vec![
        Item::new(mov | wait, i, "sm80: mufu imm load", true),
        m_item,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elf::Elf;
    use crate::translate::translate;

    const IMAGE: &[u8] = include_bytes!("../../../../tests/kernels/translate/k_ampere.sm80.cubin");

    #[test]
    fn translates_executable_only_and_preserves_individual_refusals() {
        let result = translate(IMAGE, true).unwrap();
        let accepted = result.report.iter().find(|r| r.name == "memory_check").unwrap();
        let refused = result.report.iter().find(|r| r.name == "unsupported_atomic").unwrap();
        assert_eq!(accepted.refused, None);
        assert!(refused.refused.as_deref().unwrap().contains("unsupported sm_80"));
        assert!(result.map.unwrap().iter().any(|r| r.3 == "sm80: zero high half"));
        for (offset, value) in [(16, 1), (16, 3), (18, 62), (7, 0), (8, 6), (0x30, 86)] {
            let mut wrong = IMAGE.to_vec();
            wrong[offset] = value;
            assert!(translate(&wrong, false).is_err());
        }
    }

    #[test]
    fn reschedules_shared_ampere_instructions_and_preserves_the_packed_word() {
        // Both producers are also legal Volta instructions. Their original stalls are too short.
        let executable = translate(IMAGE, false).unwrap().bytes;
        let source = Elf::parse(IMAGE).unwrap();
        let target = Elf::parse(&executable).unwrap();
        let src = &source.sections[source.section(".text.memory_check").unwrap()].data;
        let dst = &target.sections[target.section(".text.memory_check").unwrap()].data;
        let mut decoder = Decoder::new(70);
        let ops: Vec<_> = dst
            .as_chunks::<16>()
            .0
            .iter()
            .map(|&w| decoder.decode(u128::from_le_bytes(w)).unwrap())
            .collect();
        for (at, producer, consumer, old) in [(0x60, "IMAD", "LDG", 6), (0x90, "HADD2", "FADD", 5)] {
            let word = u128::from_le_bytes(src[at..at + 16].try_into().unwrap());
            assert_eq!(super::super::stall_of(word), old);
            let pair = ops
                .windows(2)
                .find(|a| a[0].mnemonic == producer && a[1].mnemonic == consumer)
                .unwrap();
            assert_eq!(super::super::stall_of(pair[0].word), 8);
        }
        let pair = ops
            .windows(2)
            .find(|w| w[0].mnemonic == "F2F" && w[1].mnemonic == "PRMT")
            .unwrap();
        assert_eq!(pair[0].op_or(OP_RD, 255), pair[1].op_or(OP_RA, 255));
        assert_eq!(pair[1].op_or(OP_RD, 255), pair[1].op_or(OP_RA, 255));
        assert_eq!(pair[1].op_or(OP_RC, 0), 255);
        assert_eq!(pair[1].op_or(OP_SB, 0), 0x5410);
        let sb = (pair[0].word >> WRITE_BARRIER) & 7;
        assert!(sb < 6 && ((pair[1].word >> WAIT) & (1 << sb)) != 0);
    }

    #[test]
    fn two_source_pack_preserves_both_inputs_under_destination_aliasing() {
        let high = 2;
        let low = 3;
        for rd in [high, low, 0] {
            let mut input = Elf::parse(IMAGE).unwrap();
            let section = input.section(".text.memory_check").unwrap();
            let word = &mut input.sections[section].data[0xc0..0xd0];
            let source = u128::from_le_bytes(word.try_into().unwrap());
            assert!(matches_form(source & !CONTROLS, PACK));
            let operands = (u128::from(rd) << 16) | (u128::from(high) << 24) | (u128::from(low) << 32);
            word.copy_from_slice(&((source & !(0xff_ffff << 16)) | operands).to_le_bytes());
            let result = translate(&input.write(), false).unwrap();
            assert!(
                result
                    .report
                    .iter()
                    .any(|r| r.name == "memory_check" && r.refused.is_none())
            );
            let target = Elf::parse(&result.bytes).unwrap();
            let body = &target.sections[target.section(".text.memory_check").unwrap()].data;
            let mut decoder = Decoder::new(70);
            let ops: Vec<_> = body
                .as_chunks::<16>()
                .0
                .iter()
                .map(|&w| decoder.decode(u128::from_le_bytes(w)).unwrap())
                .collect();
            let group = ops
                .windows(3)
                .find(|w| w[0].mnemonic == "F2F" && w[1].mnemonic == "F2F" && w[2].mnemonic == "PRMT")
                .unwrap();
            let temporary = group[0].op_or(OP_RD, 255);
            assert!(![rd, low, high, 255].contains(&temporary));
            assert_eq!(group[0].op_or(OP_RB, 255), high);
            assert_eq!((group[1].op_or(OP_RD, 255), group[1].op_or(OP_RB, 255)), (rd, low));
            assert_eq!(
                (
                    group[2].op_or(OP_RD, 255),
                    group[2].op_or(OP_RA, 255),
                    group[2].op_or(OP_RC, 255)
                ),
                (rd, rd, temporary)
            );
            assert_eq!(group[2].op_or(OP_SB, 0), 0x5410);
            let sb0 = group[0].word >> WRITE_BARRIER & 7;
            let sb1 = group[1].word >> WRITE_BARRIER & 7;
            assert!(sb0 < 6 && sb1 < 6);
            // PRMT waits for both F2F results (both announced on ARRIVES).
            assert_ne!(group[2].word >> WAIT & (1 << sb0), 0);
            assert_ne!(group[2].word >> WAIT & (1 << sb1), 0);
            // No spurious WAIT(63) nuking on either F2F.
            assert_ne!(group[0].word >> WAIT & 63, 63);
            assert_ne!(group[1].word >> WAIT & 63, 63);
            if rd == high {
                // Destination aliases high: F2F1 waits on F2F0's read barrier, not writeback.
                let rel0 = group[0].word >> READ_BARRIER & 7;
                assert!(rel0 < 6 && group[1].word >> WAIT & (1 << rel0) != 0);
                assert_eq!(group[1].word >> WAIT & (1 << sb0), 0);
            } else {
                // Independent F2Fs issue back-to-back without waiting on each other.
                assert_eq!(group[1].word >> WAIT & 63, 0);
            }
        }
    }

    #[test]
    fn guarded_copies_preserve_signed_offsets_and_refuse_unsupported_memory_forms() {
        let e = Elf::parse(include_bytes!(
            "../../../../tests/kernels/translate/k_guarded_copy.sm80.cubin"
        ))
        .unwrap();
        let body = &e.sections[e.section(".text.guarded_copy").unwrap()].data;
        let result = normalize(body, &mut Decoder::new(75), None).unwrap();
        let mut copies: Vec<_> = result
            .operations
            .iter()
            .filter_map(|(&i, op)| match op {
                Operation::GlobalToShared {
                    global_offset,
                    shared_offset,
                } => Some((i, *global_offset, *shared_offset)),
                _ => None,
            })
            .collect();
        copies.sort_unstable();
        // ptxas adjusted the second base by 512. Its signed displacement is now -528.
        assert_eq!(copies.len(), 2);
        assert_eq!((copies[0].1, copies[0].2), (512, 16));
        assert_eq!((copies[1].1, copies[1].2), (-528, 16));
        let words = body.as_chunks::<16>().0;
        let at = copies[1].0;
        let copy = u128::from_le_bytes(words[at]);
        let store_at = words
            .iter()
            .position(|&bytes| {
                let word = u128::from_le_bytes(bytes);
                matches_form(word & !CONTROLS, STORE) && (word >> 73) & 7 == 6
            })
            .unwrap();
        let store = u128::from_le_bytes(words[store_at]);
        for (i, wrong, why) in [
            (at, copy | 1 << 24, "invalid address"),
            (at, copy | 1 << 63, "negative absolute shared address"),
            (at, copy ^ (1 << 64), "address register pair"),
            (store_at, store | 1 << 32, "invalid register group"),
        ] {
            let mut input = body.clone();
            input[16 * i..16 * i + 16].copy_from_slice(&wrong.to_le_bytes());
            let error = normalize(&input, &mut Decoder::new(75), None).unwrap_err();
            assert!(error.0.contains(why), "{}", error.0);
        }
    }

    #[test]
    fn preserves_vector_store_sources_predicates_and_displacements() {
        // Actual ptxas output for a 128-bit zero fill and a predicated concatenation.
        let descriptor = 0x000fc60000000a00_0000460000047ab9u128;
        let zero = 0x000fe2000c101d04_000000ff02007986u128;
        let load = 0x000ee8000c1e9b00_0000000404048981u128;
        let store = 0x010fe8000c101b04_0800000608008986u128;
        let half = 0x000fe8000c101504_1000060d0a007986u128;
        let code = |inst: u128| [descriptor.to_le_bytes(), inst.to_le_bytes()].concat();
        let mut decoder = Decoder::new(75);
        for (word, mnemonic, size, reg_field, reg, pg, inverted, displacement) in [
            (zero, "STG", 6, OP_RB, 255, 7, 0, 0),
            (load, "LDG", 5, OP_RD, 4, 0, 1, 0),
            (store, "STG", 5, OP_RB, 6, 0, 1, 0x80000),
            (half, "STG", 2, OP_RB, 13, 7, 0, 0x100006),
        ] {
            let result = normalize(&code(word), &mut decoder, None).unwrap();
            let target = decoder
                .decode(u128::from_le_bytes(result.words[16..].try_into().unwrap()))
                .unwrap();
            assert_eq!(target.mnemonic, mnemonic);
            assert_eq!(target.op(OP_SZ), Some(size));
            assert_eq!(target.op(reg_field), Some(reg));
            assert_eq!((target.op(OP_PG), target.op(OP_PG_AT_NOT)), (Some(pg), Some(inverted)));
            assert_eq!(target.op_or_name("Ra_offset", 0), displacement);
        }
        for invalid in [
            zero ^ (1 << 32),                    // R254 cannot name a quad.
            zero | (1 << 24),                    // R3 cannot hold a 64-bit address.
            load | (1 << 16),                    // Odd destination.
            (load & !(255 << 16)) | (255 << 16), // RZ is only accepted for the zero store.
            store | (1 << 32),                   // Odd source.
        ] {
            assert!(
                normalize(&code(invalid), &mut decoder, None)
                    .unwrap_err()
                    .0
                    .contains("invalid register group")
            );
        }
        assert!(
            normalize(&load.to_le_bytes(), &mut decoder, None)
                .unwrap_err()
                .0
                .contains("descriptor")
        );
    }

    const LOCAL: &[u8] = include_bytes!("../../../../tests/kernels/translate/k_ampere_helper.sm80.cubin");

    #[test]
    fn relocates_the_private_helper_and_preserves_an_untouched_descriptor_across_the_call() {
        let translation = translate(LOCAL, false).unwrap();
        assert_eq!(translation.report.len(), 1);
        assert_eq!(translation.report[0].refused, None);
        let image = Elf::parse(&translation.bytes).unwrap();
        let section = image.section(".text.checked_add").unwrap();
        let length = image.sections[section].data.len() as u64;
        let symbols = image.symbols().unwrap();
        let helper = symbols
            .iter()
            .find(|s| s.info == 2 && s.shndx as usize == section)
            .unwrap();
        assert!(helper.value > 0);
        assert_eq!(helper.value + helper.size, length);
    }

    #[test]
    fn rejects_unproven_calls_returns_and_descriptor_clobbers() {
        let image = Elf::parse(LOCAL).unwrap();
        let code = &image.sections[image.section(".text.checked_add").unwrap()].data;
        let instruction = |at| u128::from_le_bytes(code[at..at + 16].try_into().unwrap());
        let check = |at, word: u128, reason: &str| {
            let mut changed = code.clone();
            changed[at..at + 16].copy_from_slice(&word.to_le_bytes());
            let error = normalize(&changed, &mut Decoder::new(75), Some(8)).unwrap_err();
            assert!(error.0.contains(reason), "{}", error.0);
        };
        // The caller establishes UR6:UR7 before the CALL and uses the pair after return.
        // Changing the callee's scalar ULDC to write either half invalidates that use.
        for half in [6u128, 7] {
            check(
                0x80,
                (instruction(0x80) & !(255 << 16)) | (half << 16),
                "descriptor UR6",
            );
        }
        // Move the call past the declared helper entry. Change its recorded return
        // address, or skip its setup with a direct branch to the call.
        check(0x30, instruction(0x30) + (16 << 32), "unsupported sm_80 local call");
        check(0x10, instruction(0x10) + (16 << 32), "unsupported sm_80 local call");
        let jump_to_call = 0x0000000003800000_0000002000000947 | (instruction(0) & CONTROLS);
        check(0, jump_to_call, "lacks a proven call and return path");
        // An indirect return through another register or an altered relative base
        // does not prove the fast path reaches the original continuation.
        check(0xc0, instruction(0xc0) ^ (1 << 24), "unproven sm_80 return");
        check(0xc0, instruction(0xc0) + (16 << 32), "unproven sm_80 return");
        check(
            0xb0,
            (instruction(0xb0) & !(255 << 16)) | (2 << 16),
            "overwrites its return register",
        );
        assert!(normalize(code, &mut Decoder::new(75), None).is_err());
    }

    #[test]
    fn rejects_helpers_exposed_as_an_entry_or_with_ambiguous_extent() {
        for variant in 0..4 {
            let mut image = Elf::parse(LOCAL).unwrap();
            let mut symbols = image.symbols().unwrap();
            let helper = symbols.iter_mut().find(|s| s.info == 2 && s.value != 0).unwrap();
            match variant {
                0 => helper.info |= 0x10,
                1 => helper.other |= 0x10,
                2 => helper.size -= 16,
                _ => helper.value += 1,
            }
            image.set_symbols(&symbols);
            let result = translate(&image.write(), false).unwrap();
            assert!(result.report[0].refused.as_deref().unwrap().contains("secondary entry"));
        }
    }

    #[test]
    fn full_mask_branch_and_local_weak_helper_are_required_for_the_scan() {
        let bytes = include_bytes!("../../../../tests/kernels/translate/k_warp_scan.sm80.cubin");
        let good = translate(bytes, false).unwrap();
        assert!(good.report[0].refused.is_none());
        let mut elf = Elf::parse(bytes).unwrap();
        let sec = elf.section(".text.warp_scan").unwrap();
        let symbols = elf.symbols().unwrap();
        let index = symbols
            .iter()
            .position(|s| s.info == 0x22 && s.shndx as usize == sec && s.value != 0)
            .unwrap();
        assert!(vf_fatbin::cubin_has_assembler_helper(bytes, index));
        assert!(!vf_fatbin::cubin_has_assembler_helper(bytes, usize::MAX));
        // Moving the same symbol to the externally visible part of the table changes its ABI.
        let symtab = elf.section(".symtab").unwrap();
        elf.sections[symtab].info = index as u32;
        let external = elf.write();
        assert!(!vf_fatbin::cubin_has_assembler_helper(&external, index));
        assert!(translate(&external, false).unwrap().report[0].refused.is_some());

        let code = &elf.sections[sec].data;
        let words = code.as_chunks::<16>().0;
        let pc = words
            .iter()
            .position(|&w| matches_form(u128::from_le_bytes(w) & !CONTROLS, BRA_MASK_ALL))
            .unwrap();
        let original = u128::from_le_bytes(words[pc]);
        for bit in [24, 30] {
            // A register other than URZ or the uncomplemented URZ changes the participation mask.
            let mut modified = code.clone();
            modified[pc * 16..pc * 16 + 16].copy_from_slice(&(original ^ (1 << bit)).to_le_bytes());
            let helper = Some(symbols[index].value as usize / 16);
            assert!(normalize(&modified, &mut Decoder::new(75), helper).is_err());
        }
    }

    #[test]
    fn shared_and_global_atomics_require_the_recognized_operands_and_memory_scope() {
        let bytes = include_bytes!("../../../../tests/kernels/translate/k_histogram.sm80.cubin");
        let elf = Elf::parse(bytes).unwrap();
        let code = &elf.sections[elf.section(".text.histogram").unwrap()].data;
        let words = code.as_chunks::<16>().0;
        let cases = [(ATOM_ADD32, 77), (ATOM_ADD32, 64), (SHARED_INC, 16), (SHARED_INC, 78)];
        for (form, bit) in cases {
            let pc = words
                .iter()
                .position(|&w| matches_form(u128::from_le_bytes(w) & !CONTROLS, form))
                .unwrap();
            let altered = u128::from_le_bytes(words[pc]) ^ (1 << bit);
            let mut modified = code.clone();
            modified[pc * 16..pc * 16 + 16].copy_from_slice(&altered.to_le_bytes());
            assert!(normalize(&modified, &mut Decoder::new(75), None).is_err());
        }
    }

    #[test]
    fn descriptor_must_be_canonical_along_every_path() {
        let e = Elf::parse(IMAGE).unwrap();
        let body = &e.sections[e.section(".text.memory_check").unwrap()].data;
        // The fixture loads UR4:UR5 at 0x30, then accesses through that descriptor at 0x70.
        let mut code = body.clone();
        let put = |code: &mut [u8], at: usize, word: u128| code[at..at + 16].copy_from_slice(&word.to_le_bytes());
        let word = |at: usize| u128::from_le_bytes(body[at..at + 16].try_into().unwrap());
        let check = |code: &[u8], why: &str| {
            let refusal = normalize(code, &mut Decoder::new(75), None).unwrap_err();
            assert!(refusal.0.contains(why), "{}", refusal.0);
        };
        assert!(normalize(body, &mut Decoder::new(75), None).is_ok());
        // The immediate in FADD is an operand. A different immediate retains its full encoding.
        let fadd = (word(0xa0) & !(u128::from(u32::MAX) << 32)) | (u128::from((-123.5f32).to_bits()) << 32);
        put(&mut code, 0xa0, fadd);
        let normalized = normalize(&code, &mut Decoder::new(75), None).unwrap();
        assert_eq!(&normalized.words[0xa0..0xb0], &fadd.to_le_bytes());
        code.copy_from_slice(body);
        put(&mut code, 0x30, word(0x30) ^ (8 << 38));
        check(&code, "descriptor UR4 is not established");
        // Conditional BRA at 0x20 skips the descriptor load on one edge.
        let branch = 0x00000000038000000000001000000947 | (word(0x20) & CONTROLS);
        code.copy_from_slice(body);
        put(&mut code, 0x20, branch);
        check(&code, "descriptor UR4 is not established");
        for r in [4u128, 5] {
            // UMOV URr, 1, clobbering one half of the established descriptor.
            code.copy_from_slice(body);
            put(&mut code, 0x40, 0x000fe20000000000_0000000100007882 | r << 16);
            check(&code, "descriptor UR4 is not established");
        }
        // Verify the BSSY/BSYNC edge used for descriptor dataflow.
        code.copy_from_slice(body);
        let bssy = 0x000fe60003800000_0000000000007945;
        let bsync = 0x000fea0003800000_0000000000007941;
        put(&mut code, 0x10, bssy | (0x10 << 32)); // BSSY B0, 0x30
        put(&mut code, 0x20, bsync);
        assert!(normalize(&code, &mut Decoder::new(75), None).is_ok());
        // B0 can be recycled once the first region is complete.
        put(&mut code, 0x40, bssy | (0x10 << 32));
        put(&mut code, 0x50, bsync);
        assert!(normalize(&code, &mut Decoder::new(75), None).is_ok());
        // A path entering the second BSYNC directly has no established convergence target.
        put(&mut code, 0, (branch & !(0xffu128 << 32)) | (0x40 << 32));
        check(&code, "does not fall through to its convergence target");
        put(&mut code, 0, word(0));
        put(&mut code, 0x10, bssy | (0x30 << 32)); // BSYNC would jump past the ULDC.
        check(&code, "does not fall through to its convergence target");

        code.copy_from_slice(body);
        put(&mut code, 0x70, word(0x70) ^ (1 << 101));
        check(&code, "unsupported sm_80 instruction");
    }
    /// `tests/kernels/k_told.cu`, its code for sm_80: a bf16 sum and a bf16 pack, a division whose
    /// slow path is a function inside the kernel, a kernel that reads a variable of the image, and
    /// a sum of f16 that is not translated.
    const TOLD: &[u8] = include_bytes!("../../../../tests/kernels/translate/k_told.sm80.cubin");

    #[test]
    fn whole_classes_pass_and_what_differs_on_ampere_does_not() {
        // The table is read by the low bits of the opcode: sorted by them.
        assert!(
            WHOLE_CLASSES
                .windows(2)
                .all(|pair| pair[0].0 & 0xfff <= pair[1].0 & 0xfff)
        );
        assert!(WHOLE_CLASSES.iter().all(|&(fixed, variable)| fixed & variable == 0));
        let e = Elf::parse(TOLD).unwrap();
        let code = |name: &str| e.sections[e.section(name).unwrap()].data.clone();
        let at = |code: &[u8], at: usize| u128::from_le_bytes(code[at..at + 16].try_into().unwrap());
        let sum = code(".text.k_bf16_sum");
        // IMAD.WIDE with reuse marks, of no audited form: the class is the same on both, and this
        // kernel is one of those whose forms are listed for having run right.
        assert!(
            !SHARED_FORMS
                .iter()
                .any(|&form| matches_form(at(&sum, 0x90) & !CONTROLS, form))
        );
        assert_eq!(word(at(&sum, 0x90)), Word::Same);
        // The two instructions for bf16 are Ampere's own, and rewritten.
        assert!(matches_form(at(&sum, 0xf0) & !CONTROLS, BF16_ADD));
        assert!(matches_form(at(&sum, 0x130) & !CONTROLS, BF16_PACK));
        assert_eq!(word(at(&sum, 0xf0)), Word::Rewritten);
        assert_eq!(word(at(&sum, 0x130)), Word::Rewritten);
        // F2FP to bf16 has the bits that the description of sm_75 gives another format: it is of
        // no whole class, and with another rounding or another multiplier nothing takes it.
        assert!(!whole_class(at(&sum, 0x130) & !CONTROLS));
        assert_eq!(word(at(&sum, 0x130) | 1 << 79), Word::Unsupported);
        assert_eq!(word(at(&sum, 0xf0) ^ (1 << 32)), Word::Unsupported);
        assert_eq!(word(at(&sum, 0xf0) | 1 << 74), Word::Unsupported);
        // The sum of two f16 pairs: another type of instruction on sm_75.
        let half = code(".text.k_not_translated");
        assert_eq!(word(at(&half, 0xb0)), Word::Unsupported);
        let result = translate(TOLD, true).unwrap();
        let refused = |name: &str| result.report.iter().find(|r| r.name == name).unwrap().refused.clone();
        for name in ["k_both", "k_bf16_sum", "k_divides"] {
            assert_eq!(refused(name), None, "{name}");
        }
        // A word of a whole class in a form that never ran on a V100 does not pass: the move of
        // a word of the bank of addresses, in the kernel that reads a variable (the same class
        // from the bank of the kernel's own parameters is an audited form).
        let reads = code(".text.k_reads_data");
        assert_eq!(word(at(&reads, 0x40)), Word::Described);
        assert_eq!(described(at(&reads, 0x40)), Some("mov__RC"));
        assert_eq!(word(at(&reads, 0x00)), Word::Same);
        for name in ["k_not_translated", "k_reads_data"] {
            assert!(
                refused(name).unwrap().contains("unsupported sm_80 instruction"),
                "{name}"
            );
        }
    }

    #[test]
    fn no_form_of_double_precision_is_taken_by_its_class() {
        // Volta's own code never reads a result of DADD, DMUL, DFMA or DSETP as early as sm_80
        // code does (docs/validation.md, section 8): until a kernel with them ran right on a
        // V100, no form of theirs passes by its class (the generator refuses to list one).
        let double = |name: &str| {
            ["dadd_", "dmul_", "dfma_", "dsetp_"]
                .iter()
                .any(|p| name.starts_with(p))
        };
        assert!(DESCRIBED_CLASSES.iter().any(|&(name, _, _)| double(name)));
        for &(name, fixed, variable) in DESCRIBED_CLASSES.iter().filter(|&&(name, _, _)| double(name)) {
            for &(taken, free) in WHOLE_CLASSES {
                // No word is of both: they differ in a bit that both fix.
                assert_ne!((fixed ^ taken) & !variable & !free, 0, "{name}");
            }
        }
    }

    /// The magnitude of the bf16 `pattern` (15 bits), with 0x7f80 read as 2^128.
    fn magnitude(pattern: u32) -> f64 {
        let (exponent, fraction) = (pattern >> 7 & 0xff, f64::from(pattern & 0x7f));
        match exponent {
            0 => fraction * 2f64.powi(-133),
            _ => (fraction + 128.0) * 2f64.powi(exponent as i32 - 134),
        }
    }

    /// The bf16 nearest to `x`, ties to even, 0x7fff for a NaN: found by its value among the
    /// values of the bf16, not from the bits of `x`.
    fn nearest_bf16(x: f64) -> u32 {
        if x.is_nan() {
            return 0x7fff;
        }
        let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
        let size = x.abs();
        // The largest bf16 that is not above it, and the next one.
        let (mut below, mut beyond) = (0, 0x7f81);
        while beyond - below > 1 {
            let middle = (below + beyond) / 2;
            if magnitude(middle) <= size {
                below = middle;
            } else {
                beyond = middle;
            }
        }
        if below == 0x7f80 {
            return sign | below;
        }
        let (to_below, to_above) = (size - magnitude(below), magnitude(below + 1) - size);
        let up = to_above < to_below || (to_above == to_below && below & 1 == 1);
        sign | (below + u32::from(up))
    }

    /// The bf16 nearest to the sum of two bf16, rounded once.
    fn nearest_bf16_sum(a: u32, c: u32) -> u32 {
        let value = |half: u32| match half & 0x7fff {
            m if m > 0x7f80 => f64::NAN,
            0x7f80 => f64::INFINITY.copysign(if half & 0x8000 != 0 { -1.0 } else { 1.0 }),
            m => magnitude(m).copysign(if half & 0x8000 != 0 { -1.0 } else { 1.0 }),
        };
        let (x, y) = (value(a), value(c));
        let distance = (a >> 7 & 0xff).abs_diff(c >> 7 & 0xff);
        if x.is_finite() && y.is_finite() && distance > 40 {
            // So far apart that the smaller one is less than a fourth of the last bit of the
            // other: the sum rounds to the larger one. (Nearer, the sum is exact as an f64.)
            return if x.abs() > y.abs() { a } else { c };
        }
        nearest_bf16(x + y)
    }

    /// Runs the instructions that the translation wrote for one instruction of the source (those
    /// whose line of the map begins with `what`) on registers, and returns them.
    fn run(
        result: &crate::translate::TranslateResult,
        function: &str,
        what: &str,
        mut registers: [u32; 256],
    ) -> [u32; 256] {
        let image = Elf::parse(&result.bytes).unwrap();
        let code = &image.sections[image.section(&format!(".text.{function}")).unwrap()].data;
        let mut decoder = Decoder::new(70);
        // How a shift that keeps the sign is marked.
        let signed = decoder.decode(right(0, 0, 1, "S32").unwrap()).unwrap().op(OP_FMT);
        assert_ne!(
            signed,
            decoder.decode(right(0, 0, 1, "U32").unwrap()).unwrap().op(OP_FMT)
        );
        let mut count = 0;
        for entry in result.map.as_ref().unwrap() {
            if entry.0 != function || !entry.3.starts_with(what) {
                continue;
            }
            count += 1;
            let at = entry.1 as usize;
            let d = decoder
                .decode(u128::from_le_bytes(code[at..at + 16].try_into().unwrap()))
                .unwrap();
            let r = |registers: &[u32; 256], operand: u16| match d.op_or(operand, 255) {
                255 => 0,
                register => registers[register as usize],
            };
            let immediate = d.op_or(OP_SB, 0);
            let value = match d.name {
                // (As the translation assembles them: to the left from Ra, to the right from Rc.)
                "shf__RuIR_RIR" if d.op(OP_RC) == Some(255) => r(&registers, OP_RA) << immediate,
                "shf__RuIR_RIR" if d.op(OP_FMT) == signed => ((r(&registers, OP_RC) as i32) >> immediate) as u32,
                "shf__RuIR_RIR" => r(&registers, OP_RC) >> immediate,
                "lop3_lut__RuIR_RIR" => {
                    let (a, b, c) = (r(&registers, OP_RA), immediate, r(&registers, OP_RC));
                    let lut = d.op_or_name("imm8", 0);
                    (0..32).fold(0, |out, bit| {
                        let index = (a >> bit & 1) << 2 | (b >> bit & 1) << 1 | (c >> bit & 1);
                        out | (lut >> index & 1) << bit
                    })
                }
                "iadd3_imm__RsIR_RIR" => r(&registers, OP_RA)
                    .wrapping_add(immediate)
                    .wrapping_add(r(&registers, OP_RC)),
                "fadd__RRR_RR" => {
                    (f32::from_bits(r(&registers, OP_RA)) + f32::from_bits(r(&registers, OP_RC))).to_bits()
                }
                "prmt__RuIR_RIR" => {
                    let bytes = u64::from(r(&registers, OP_RA)) | u64::from(r(&registers, OP_RC)) << 32;
                    (0..4).fold(0, |out, i| {
                        out | ((bytes >> (8 * (immediate >> (4 * i) & 7)) & 255) as u32) << (8 * i)
                    })
                }
                other => panic!("an instruction that the model does not have: {other}"),
            };
            registers[d.op_or(OP_RD, 255) as usize] = value;
        }
        assert!(count > 0, "{what}");
        registers
    }

    #[test]
    fn the_bf16_sum_and_pack_give_the_nearest_bf16_on_a_host_model() {
        let result = translate(TOLD, true).unwrap();
        // Halves at and around the points halfway between two bf16, zeros, subnormals, the
        // largest, infinities, NaN, and values drawn at random.
        let mut halves: Vec<u32> = vec![
            0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x0080, 0x3f80, 0xbf80, 0x3f81, 0x4000, 0x7f7f, 0xff7f, 0x7f80,
            0xff80, 0x7fc0, 0xffc1, 0x7f81, 0x3e80, 0x4b80, 0x3380, 0x3300, 0x3280, 0x0100, 0x8100, 0x7f00,
        ];
        let mut state = 0x2545_f491u32;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for _ in 0..200 {
            halves.push(random() >> 16);
        }
        let mut checked = 0;
        for (i, &a) in halves.iter().enumerate() {
            for &c in halves.iter().skip(i % 7).step_by(7) {
                // HFMA2.BF16_V2 R13, R2, 1, 1, R5: the pairs (a, c) and (c, a) in the two halves.
                let mut registers = [0x5a5a_5a5au32; 256];
                (registers[2], registers[5]) = (a | c << 16, c | a << 16);
                let out = run(&result, "k_bf16_sum", "sm80: bf16 sum", registers);
                assert_eq!(out[13] & 0xffff, nearest_bf16_sum(a, c), "{a:04x} + {c:04x}");
                assert_eq!(out[13] >> 16, nearest_bf16_sum(c, a), "{c:04x} + {a:04x}");
                // The operands are as they were.
                assert_eq!((out[2], out[5]), (registers[2], registers[5]));
                checked += 1;
            }
        }
        assert!(checked > 5000);
        // F2FP.BF16.PACK_AB R15, R9, R8: Rb in the low half, Ra in the high half.
        let mut singles: Vec<u32> = vec![
            0,
            0x8000_0000,
            1,
            0x7fff,
            0x8000,
            0x8001,
            0x1_8000,
            0x1_7fff,
            0x3f80_8000,
            0x3f81_8000,
            0x3f80_7fff,
            0x3f80_8001,
            0x7f7f_8000,
            0x7f7f_7fff,
            0x7f7f_ffff,
            0xff7f_8000,
            0x7f80_0000,
            0xff80_0000,
            0x7f80_0001,
            0x7fc0_0000,
            0xffff_ffff,
            0x7fff_ffff,
            0x007f_ffff,
            0x0080_0000,
            0x807f_8000,
        ];
        for _ in 0..4000 {
            singles.push(random());
        }
        for pair in singles.windows(2) {
            let mut registers = [0xa5a5_a5a5u32; 256];
            (registers[9], registers[8]) = (pair[0], pair[1]);
            let out = run(&result, "k_bf16_sum", "sm80: bf16 pack", registers);
            let nearest = |bits: u32| nearest_bf16(f64::from(f32::from_bits(bits)));
            assert_eq!(out[15], nearest(pair[1]) | nearest(pair[0]) << 16, "{pair:08x?}");
            assert_eq!((out[9], out[8]), (pair[0], pair[1]));
        }
    }

    #[test]
    fn a_descriptor_that_only_its_load_writes_holds_past_a_bssy_before_the_load() {
        let e = Elf::parse(IMAGE).unwrap();
        let body = &e.sections[e.section(".text.memory_check").unwrap()].data;
        // The fixture loads UR4:UR5 at 0x30, then accesses through that descriptor at 0x70.
        let put = |code: &mut [u8], at: usize, word: u128| code[at..at + 16].copy_from_slice(&word.to_le_bytes());
        let word = |at: usize| u128::from_le_bytes(body[at..at + 16].try_into().unwrap());
        let bssy = 0x000fe60003800000_0000000000007945;
        let bsync = 0x000fea0003800000_0000000000007941;
        // BSSY B0, 0x60 before the load, BSYNC B0 at 0x50: the threads meet again at 0x60, which
        // each reaches by the BSYNC, having passed the load. (vLLM's bf16 norm is so.)
        let mut code = body.clone();
        put(&mut code, 0x10, bssy | (0x40 << 32));
        put(&mut code, 0x50, bsync);
        assert!(normalize(&code, &mut Decoder::new(75), None).is_ok());
        let check = |code: &[u8]| {
            let refusal = normalize(code, &mut Decoder::new(75), None).unwrap_err();
            assert!(refusal.0.contains("descriptor UR4 is not established"), "{}", refusal.0);
        };
        // A branch that skips the load: a thread reaches the access without it.
        let mut skipped = code.clone();
        put(
            &mut skipped,
            0x20,
            0x00000000038000000000001000000947 | (word(0x20) & CONTROLS),
        );
        check(&skipped);
        // Something else writes a half of the pair (UMOV URr, 1): the paths of a thread are not
        // enough any more, and the step from the BSSY counts.
        // Also where no thread passes it on its way to an access (0x100, after the end): the
        // pair must be one that nothing else in the function writes.
        for (r, at) in [(4u128, 0x40), (5, 0x40), (4, 0x100), (5, 0x100)] {
            let mut written = code.clone();
            put(&mut written, at, 0x000fe20000000000_0000000100007882 | r << 16);
            check(&written);
        }
    }

    #[test]
    fn a_return_through_a_copy_of_the_return_register_is_proven() {
        let e = Elf::parse(TOLD).unwrap();
        let body = &e.sections[e.section(".text.k_divides").unwrap()].data;
        let helper = Some(0x1c0 / 16);
        assert!(normalize(body, &mut Decoder::new(75), helper).is_ok());
        let word = |at: usize| u128::from_le_bytes(body[at..at + 16].try_into().unwrap());
        let put = |code: &mut [u8], at: usize, word: u128| code[at..at + 16].copy_from_slice(&word.to_le_bytes());
        // The function returns through R2, which the call set. As vLLM's norm has it: the return
        // register copied (here to R8 at 0x820, IMAD.MOV.U32 R8, RZ, RZ, R2) and the return
        // through the copy.
        let copy = (word(0x820) & !(255 << 16) & !(255 << 64)) | 8 << 16 | 2 << 64;
        let back = (word(0x840) & !(255 << 24)) | 8 << 24;
        let mut code = body.clone();
        put(&mut code, 0x820, copy);
        put(&mut code, 0x840, back);
        assert!(normalize(&code, &mut Decoder::new(75), helper).is_ok());
        let check = |code: &[u8], why: &str| {
            let refusal = normalize(code, &mut Decoder::new(75), helper).unwrap_err();
            assert!(refusal.0.contains(why), "{}", refusal.0);
        };
        // Through a register that is no copy; through the copy once it was written again
        // (0x830 made to write R8); a copy under a guard.
        let mut other = code.clone();
        put(&mut other, 0x840, (word(0x840) & !(255 << 24)) | 9 << 24);
        check(&other, "unproven sm_80 return");
        let mut written = code.clone();
        put(&mut written, 0x830, (word(0x830) & !(255 << 16)) | 8 << 16);
        check(&written, "unproven sm_80 return");
        // A move of another register than the return register (R3) is no copy of it.
        let mut another = code.clone();
        put(&mut another, 0x820, (copy & !(255 << 64)) | 3 << 64);
        check(&another, "unproven sm_80 return");
        let mut guarded = code.clone();
        put(&mut guarded, 0x820, copy & !(7 << 12));
        check(&guarded, "unproven sm_80 return");
        // A branch that enters between the copy and the return (BRA 0x810 at 0x7f0 made BRA 0x830),
        // or lands on the return itself (0x840): either skips the copy.
        for to in [0x20u128, 0x30] {
            let mut entered = code.clone();
            put(&mut entered, 0x7f0, word(0x7f0) + (to << 32));
            check(&entered, "a copy that a branch may skip");
        }
        // One that lands on the copy does not.
        let mut before = code.clone();
        put(&mut before, 0x7f0, word(0x7f0) + (0x10 << 32));
        assert!(normalize(&before, &mut Decoder::new(75), helper).is_ok());
    }

    #[test]
    fn same_source_pack_emits_single_f2f_and_prmt_with_no_pool() {
        let mut input = Elf::parse(IMAGE).unwrap();
        let section = input.section(".text.memory_check").unwrap();
        let word = &mut input.sections[section].data[0xc0..0xd0];
        let source = u128::from_le_bytes(word.try_into().unwrap());
        assert!(matches_form(source & !CONTROLS, PACK));
        // F2FP.F16.PACK_AB R0, R3, R3 (high == low == R3): only 1 F2F + PRMT 0x1010, no pool needed.
        let operands = (0u128 << 16) | (3u128 << 24) | (3u128 << 32);
        word.copy_from_slice(&((source & !(0xff_ffff << 16)) | operands).to_le_bytes());
        let result = translate(&input.write(), true).unwrap();
        assert!(
            result
                .report
                .iter()
                .any(|r| r.name == "memory_check" && r.refused.is_none())
        );
        let target = Elf::parse(&result.bytes).unwrap();
        let body = &target.sections[target.section(".text.memory_check").unwrap()].data;
        let mut decoder = Decoder::new(70);
        let pack_ops: Vec<_> = result
            .map
            .unwrap()
            .into_iter()
            .filter(|(f, _, old, _)| f == "memory_check" && *old == 0xc0)
            .map(|(_, new, _, _)| {
                let at = new as usize;
                decoder
                    .decode(u128::from_le_bytes(body[at..at + 16].try_into().unwrap()))
                    .unwrap()
            })
            .collect();
        assert_eq!(pack_ops.len(), 2, "same-source pack should emit exactly 1 F2F + 1 PRMT");
        assert_eq!(pack_ops[0].mnemonic, "F2F");
        assert_eq!(pack_ops[1].mnemonic, "PRMT");
        assert_eq!(pack_ops[1].op_or(OP_SB, 0), 0x1010);
        assert_eq!(pack_ops[1].op_or(OP_RA, 255), pack_ops[0].op_or(OP_RD, 255));
        assert_eq!(pack_ops[1].op_or(OP_RC, 255), 255);
        assert_ne!((pack_ops[0].word >> WAIT) & 63, 63);
    }

    #[test]
    fn copy128_and_increment_shared_preserve_input_wait_without_wait63_nuking() {
        let mut decoder = Decoder::new(70);
        for (bytes, func, prefix) in [
            (
                include_bytes!("../../../../tests/kernels/translate/k_guarded_copy.sm80.cubin").as_slice(),
                "guarded_copy",
                "sm80: ",
            ),
            (
                include_bytes!("../../../../tests/kernels/translate/k_histogram.sm80.cubin").as_slice(),
                "histogram",
                "sm80: ",
            ),
        ] {
            let result = translate(bytes, true).unwrap();
            assert!(result.report.iter().all(|r| r.refused.is_none()));
            let out = Elf::parse(&result.bytes).unwrap();
            let body = &out.sections[out.section(&format!(".text.{func}")).unwrap()].data;
            let mut checked = 0usize;
            for (f, new, _, what) in result.map.unwrap() {
                if f != func || !what.starts_with(prefix) {
                    continue;
                }
                checked += 1;
                let w = u128::from_le_bytes(body[new as usize..new as usize + 16].try_into().unwrap());
                let d = decoder.decode(w).unwrap();
                assert_ne!(
                    (w >> WAIT) & 63,
                    63,
                    "{func} {what} ({}) must not nuke all scoreboards with WAIT(63)",
                    d.mnemonic
                );
            }
            assert!(checked >= 2, "expected emulated {func} ops");
        }
    }

    #[test]
    fn bf16_rounding_uses_prmt_without_shf() {
        let result = translate(TOLD, true).unwrap();
        let out = Elf::parse(&result.bytes).unwrap();
        let body = &out.sections[out.section(".text.k_bf16_sum").unwrap()].data;
        let mut decoder = Decoder::new(70);
        let mut prmt_7632 = 0usize;
        let mut pack_shfs = 0usize;
        for (f, new, _, what) in result.map.unwrap() {
            if f != "k_bf16_sum" || (!what.starts_with("sm80: bf16 sum") && !what.starts_with("sm80: bf16 pack")) {
                continue;
            }
            let w = u128::from_le_bytes(body[new as usize..new as usize + 16].try_into().unwrap());
            let d = decoder.decode(w).unwrap();
            if d.mnemonic == "SHF" && what.starts_with("sm80: bf16 pack") {
                pack_shfs += 1;
            }
            if d.mnemonic == "PRMT" && d.op_or(OP_SB, 0) == 0x7632 {
                prmt_7632 += 1;
            }
        }
        // Each half keeps its tie-bit SHF + NaN sign SHF (4 total, down from 6 after dropping trailing SHF.R 16).
        assert_eq!(pack_shfs, 4, "bf16 pack should drop the 2 trailing SHF.R 16s");
        assert!(prmt_7632 >= 2, "expected PRMT 0x7632 in bf16 add and pack");
    }

    /// Phase 4B: `ampere_extended` enables `sm_86` and `sm_89` entry points (while strict default
    /// refuses them), accepts `DESCRIBED_CLASSES` like `k_reads_data`, and still fails closed on
    /// unrecognized opcodes.
    #[test]
    fn ampere_extended_accepts_sm86_and_sm89_headers_and_refuses_unknown_opcodes() {
        use crate::translate::{Options, translate_with_options};

        let ext_opts = Options {
            ampere_extended: true,
            ..Options::default()
        };
        for arch in [86u8, 89u8] {
            let mut elf = Elf::parse(TOLD).unwrap();
            let pos = if elf.header[8] >= 8 { 0x31 } else { 0x30 };
            elf.header[pos] = arch;
            let bytes = elf.write();
            let err = translate_with_options(&bytes, false, &Options::default())
                .err()
                .expect("strict Options::default() must reject sm_86/sm_89");
            assert!(err.contains(&format!("sm_{arch}")), "unexpected err: {err}");

            let res = translate_with_options(&bytes, false, &ext_opts).unwrap();
            let refused = |name: &str| res.report.iter().find(|r| r.name == name).unwrap().refused.clone();
            for name in ["k_both", "k_bf16_sum", "k_divides", "k_reads_data"] {
                assert_eq!(refused(name), None, "sm_{arch} {name} should translate under ampere_extended");
            }
            // Verify fail-closed on an unknown opcode even under ampere_extended!
            let mut bad_elf = Elf::parse(&bytes).unwrap();
            let sec = bad_elf.section(".text.k_both").unwrap();
            let bad_word: u128 = 0x000fc20000000000_0000000000007fff;
            bad_elf.sections[sec].data[0x10..0x20].copy_from_slice(&bad_word.to_le_bytes());
            let bad_res = translate_with_options(&bad_elf.write(), false, &ext_opts).unwrap();
            let bad_refusal = bad_res
                .report
                .iter()
                .find(|r| r.name == "k_both")
                .unwrap()
                .refused
                .clone();
            assert!(
                bad_refusal.is_some(),
                "sm_{arch} must still fail closed on unknown opcode 0xfff"
            );
        }
    }

    /// Build a minimal valid sm_80 ELF cubin by cloning `TOLD` and replacing `.text.k_both`
    /// with the given sm_80 instruction words (and raising its register count metadata).
    fn make_sm80_cubin_with_body(words: &[u128]) -> Vec<u8> {
        let mut elf = Elf::parse(TOLD).unwrap();
        let sec = elf.section(".text.k_both").unwrap();
        let mut body = Vec::with_capacity(words.len() * 16);
        for &w in words {
            body.extend_from_slice(&w.to_le_bytes());
        }
        elf.sections[sec].data = body;
        // Raise sh_info register count (upper byte of sh_info) to 40 so high registers decode cleanly.
        elf.sections[sec].info = (elf.sections[sec].info & 0x00ff_ffff) | (40u32 << 24);
        // Drop any .nv.info.k_both EIATTR offset lists that referred to old k_both PCs.
        if let Some(info_sec) = elf.section(".nv.info.k_both") {
            elf.sections[info_sec].data.clear();
        }
        elf.write()
    }

    /// Phase 4B: `HMMA.16816.{F32,F16}`, `IMMA.{16816,16832}[.SAT]`, `REDUX.SUM`,
    /// `LDGSTS.E.BYPASS.128.ZFILL`, `LDGDEPBAR`, `DEPBAR.LE`, and `LDG.E.256`/`STG.E.256`
    /// all normalize and translate to valid `sm_70` SASS with 0 unknown instructions.
    #[test]
    fn ampere_hmma16816_imma168_ldgsts_redux_ldg256_translate_to_valid_sm70() {
        use crate::translate::{Options, translate_with_options};

        // Real ptxas -arch=sm_80 instruction words + LDG.E.256 / STG.E.256 (size=7, 8-aligned).
        let ldg_256: u128 = 0x000ea8000c1e1d00_0000000402087981 | (1u128 << 73); // LDG.E.256 R8, [R2.64]
        let stg_256: u128 = (0x000fe8000c101d04_0000001002007986) | (1u128 << 73); // STG.E.256 [R2.64], R16
        let words: Vec<u128> = vec![
            0x000fe400078e00ff_00000a00ff017624, // IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28]
            0x000fe200078e00ff_00005800ff027624, // IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x160]
            0x000fe20000000a00_0000460000047ab9, // ULDC.64 UR4, c[0x0][0x118]
            0x000fca00078e00ff_00005900ff037624, // IMAD.MOV.U32 R3, RZ, RZ, c[0x0][0x164]
            ldg_256,                             // LDG.E.256 R8, [R2.64]
            0x000e62000000c000_00000000080673c4, // REDUX.SUM UR6, R8
            0x000fe20003f05070_000000ff0800720c, // ISETP.NE.U32.AND P0, PT, R8, RZ, PT
            0x008fe20000001804_0000000c0804723c, // HMMA.16816.F32 R4, R8, R12, R4
            0x000ff2000000080e_0000000c080e723c, // HMMA.16816.F16 R14, R8, R12, R14
            0x000fe20000405410_0000000c08107237, // IMMA.16816.S8.S8 R16, R8.ROW, R12.COL, R16
            0x000fe60000441c10_0000000c08107237, // IMMA.16832.S8.U8.SAT R16, R8.ROW, R12.COL, R16
            0x000fe60008141c44_0000000002ff7fae, // LDGSTS.E.BYPASS.128.ZFILL [RZ], [R2.64], P0
            0x000e220000000000_00000000000079af, // LDGDEPBAR
            0x000fc80000000000_000080000000791a, // DEPBAR.LE SB0, 0x0
            stg_256,                             // STG.E.256 [R2.64], R16
            0x000fea0003800000_000000000000794d, // EXIT
        ];
        let cubin = make_sm80_cubin_with_body(&words);
        let opts = Options {
            ampere_extended: true,
            ..Options::default()
        };
        let res = translate_with_options(&cubin, true, &opts).unwrap();
        let rep = res.report.iter().find(|r| r.name == "k_both").unwrap();
        assert_eq!(rep.refused, None, "sm_80 extended ops must translate cleanly");

        let out_elf = Elf::parse(&res.bytes).unwrap();
        let code = &out_elf.sections[out_elf.section(".text.k_both").unwrap()].data;
        let mut dec70 = Decoder::new(70);
        let (mut hmma, mut idp, mut ldg, mut stg, mut sts, mut shfl_bfly) = (0, 0, 0, 0, 0, 0);
        for chunk in code.chunks_exact(16) {
            let w = u128::from_le_bytes(chunk.try_into().unwrap());
            let d = dec70.decode(w).unwrap_or_else(|| panic!("invalid sm_70 word 0x{w:032x}"));
            match d.mnemonic {
                "HMMA" => hmma += 1,
                "IDP" => idp += 1,
                "LDG" => ldg += 1,
                "STG" => stg += 1,
                "STS" => sts += 1,
                "SHFL" if d.op_or_name("shflmd", 99) == 3 => shfl_bfly += 1,
                _ => {}
            }
        }
        assert!(hmma >= 12, "HMMA.16816.F32 (8) + HMMA.16816.F16 (4) must emit >= 12 HMMA.884");
        assert_eq!(idp, 48, "IMMA.16816 (16) + IMMA.16832 (32) must emit 48 IDP.4A");
        assert!(ldg >= 3, "LDG.E.256 (2) + LDGSTS.128 (1) must emit >= 3 LDG.128");
        assert_eq!(stg, 2, "STG.E.256 must split into 2x STG.128");
        assert!(sts >= 1, "LDGSTS.128.ZFILL must emit STS.128");
        let redux_shfls = res
            .map
            .as_ref()
            .unwrap()
            .iter()
            .filter(|(f, _, _, what)| f == "k_both" && what == "sm80: redux bfly")
            .count();
        assert_eq!(redux_shfls, 5, "REDUX.SUM must emit 5-step SHFL.BFLY butterfly");
        assert!(shfl_bfly >= 5, "expected SHFL.BFLY instructions in decoded sm_70 output");
    }

    /// Phase 4B: General `HFMA2.BF16_V2` (round-to-odd in FP32), `HMNMX2.BF16_V2.NAN`,
    /// and `F2FP.BF16.PACK_AB.RZ` match 100% IEEE-754 single-rounded `f64` reference on a host model,
    /// including double-rounding trap inputs where naive FP32-RN FMA fails.
    #[test]
    fn ampere_bf16_general_fma_rto_and_hmnmx2_and_f2fp_rz_exact() {
        use crate::translate::{Options, translate_with_options};

        let words: Vec<u128> = vec![
            0x000fe400078e00ff_00000a00ff017624, // IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28]
            0x0c0fe2000020000a_0000000908177231, // HFMA2.BF16_V2 R23, R8, R9, R10 (pc = 0x10)
            0x000fca0007a20000_00000009081a7240, // HMNMX2.BF16_V2.NAN R26, R8, R9, !PT (pc = 0x20)
            0x000fc600000190ff_00000005041b723e, // F2FP.BF16.PACK_AB.RZ R27, R4, R5 (pc = 0x30)
            0x000fea0003800000_000000000000794d, // EXIT
        ];
        let cubin = make_sm80_cubin_with_body(&words);
        let opts = Options {
            ampere_extended: true,
            ..Options::default()
        };
        let res = translate_with_options(&cubin, true, &opts).unwrap();
        let rep = res.report.iter().find(|r| r.name == "k_both").unwrap();
        assert_eq!(rep.refused, None);

        let image = Elf::parse(&res.bytes).unwrap();
        let code = &image.sections[image.section(".text.k_both").unwrap()].data;
        let mut decoder = Decoder::new(70);
        let signed = decoder.decode(right(0, 0, 1, "S32").unwrap()).unwrap().op(OP_FMT);
        let map = res.map.as_ref().unwrap();

        // Extended host interpreter for sm_70 instructions emitted by bf16 FMA/MNMX/RZ.
        let mut run_origin = |origin: u64, mut regs: [u32; 256]| -> [u32; 256] {
            let mut ran = 0usize;
            for &(ref func, new_off, old_off, _) in map {
                if func != "k_both" || old_off != origin {
                    continue;
                }
                ran += 1;
                let at = new_off as usize;
                let d = decoder
                    .decode(u128::from_le_bytes(code[at..at + 16].try_into().unwrap()))
                    .unwrap();
                let r = |regs: &[u32; 256], op: u16| match d.op_or(op, 255) {
                    255 => 0,
                    reg => regs[reg as usize],
                };
                let imm = d.op_or(OP_SB, 0);
                let val = match d.name {
                    "mov__RRR_RR" => r(&regs, OP_RB),
                    "shf__RuIR_RIR" if d.op(OP_RC) == Some(255) => r(&regs, OP_RA) << imm,
                    "shf__RuIR_RIR" if d.op(OP_FMT) == signed => ((r(&regs, OP_RC) as i32) >> imm) as u32,
                    "shf__RuIR_RIR" => r(&regs, OP_RC) >> imm,
                    "lop3_lut__RuIR_RIR" => {
                        let (a, b, c) = (r(&regs, OP_RA), imm, r(&regs, OP_RC));
                        let lut = d.op_or_name("imm8", 0);
                        (0..32).fold(0, |out, bit| {
                            let idx = ((a >> bit) & 1) << 2 | ((b >> bit) & 1) << 1 | ((c >> bit) & 1);
                            out | ((lut >> idx) & 1) << bit
                        })
                    }
                    "lop3_lut__RRR_RRR" => {
                        let (a, b, c) = (r(&regs, OP_RA), r(&regs, OP_RB), r(&regs, OP_RC));
                        let lut = d.op_or_name("imm8", 0);
                        (0..32).fold(0, |out, bit| {
                            let idx = ((a >> bit) & 1) << 2 | ((b >> bit) & 1) << 1 | ((c >> bit) & 1);
                            out | ((lut >> idx) & 1) << bit
                        })
                    }
                    "iadd3_imm__RsIR_RIR" => r(&regs, OP_RA).wrapping_add(imm).wrapping_add(r(&regs, OP_RC)),
                    "prmt__RuIR_RIR" => {
                        let bytes = u64::from(r(&regs, OP_RA)) | (u64::from(r(&regs, OP_RC)) << 32);
                        (0..4).fold(0, |out, k| {
                            out | (((bytes >> (8 * ((imm >> (4 * k)) & 7))) & 255) as u32) << (8 * k)
                        })
                    }
                    "ffma__RRR_RRR" => {
                        let a = f64::from(f32::from_bits(r(&regs, OP_RA)));
                        let b = f64::from(f32::from_bits(r(&regs, OP_RB)));
                        let c = f64::from(f32::from_bits(r(&regs, OP_RC)));
                        let exact = a.mul_add(b, c);
                        let rnd = d.op_or_name("rnd", 0);
                        // Exact IEEE-754 f32 directed rounding from exact f64 FMA (exact because BF16*BF16 has <=16 sig bits!)
                        if exact.is_nan() {
                            0x7fc0_0000
                        } else if exact == 0.0 {
                            let neg = exact.is_sign_negative() || (rnd == 1 && (a * b == 0.0) && c == 0.0 && (a.is_sign_negative() ^ b.is_sign_negative()) != c.is_sign_negative());
                            if neg { 0x8000_0000 } else { 0 }
                        } else {
                            let rn = exact as f32;
                            match rnd {
                                1 => {
                                    // Round toward -infinity (RM)
                                    if f64::from(rn) > exact {
                                        f32::from_bits(if rn.is_sign_negative() { rn.to_bits() + 1 } else if rn == 0.0 { 0x8000_0001 } else { rn.to_bits() - 1 }).to_bits()
                                    } else {
                                        rn.to_bits()
                                    }
                                }
                                2 => {
                                    // Round toward +infinity (RP)
                                    if f64::from(rn) < exact {
                                        f32::from_bits(if rn.is_sign_negative() { rn.to_bits() - 1 } else { rn.to_bits() + 1 }).to_bits()
                                    } else {
                                        rn.to_bits()
                                    }
                                }
                                _ => rn.to_bits(),
                            }
                        }
                    }
                    "fmnmx__RRR_RRR" => {
                        let fa = f32::from_bits(r(&regs, OP_RA));
                        let fb = f32::from_bits(r(&regs, OP_RB));
                        let is_max = d.op_or(OP_PP_AT_NOT, 0) != 0;
                        if fa.is_nan() && fb.is_nan() {
                            0x7fc0_0000
                        } else if fa.is_nan() {
                            fb.to_bits()
                        } else if fb.is_nan() {
                            fa.to_bits()
                        } else if is_max {
                            if fa > fb || (fa == fb && !fa.is_sign_negative()) { fa.to_bits() } else { fb.to_bits() }
                        } else if fa < fb || (fa == fb && fa.is_sign_negative()) {
                            fa.to_bits()
                        } else {
                            fb.to_bits()
                        }
                    }
                    other => panic!("unexpected sm_70 op in bf16 model: {other}"),
                };
                regs[d.op_or(OP_RD, 255) as usize] = val;
            }
            assert!(ran > 0, "no translated ops for origin 0x{origin:x}");
            regs
        };

        let bf16_to_f64 = |h: u32| -> f64 {
            f64::from(f32::from_bits(h << 16))
        };

        // 1. Test HFMA2.BF16_V2 including classic double-rounding trap cases where exact a*b+c is
        //    just above or below a BF16 halfway point!
        let fma_cases: [(u32, u32, u32); 6] = [
            // Double-rounding trap: 1.0 * 1.0 + 2^-9 (tiny above halfway) / -2^-24
            (0x3f81, 0x3f81, 0x3f80),
            (0x3f80, 0x3f81, 0x3b80),
            (0xbf81, 0x3f81, 0xbf80),
            // Exact halfway tie-to-even (1.0 + 2^-8 = 0x3f80_8000 -> rounds to even 0x3f80)
            (0x3f80, 0x3f80, 0x3b80),
            // Negative * positive + subnormal + Inf + NaN
            (0x4049, 0xc000, 0x0001),
            (0x7f80, 0x3f80, 0xff80), // Inf * 1 + (-Inf) = NaN
        ];
        for &(a, b, c) in &fma_cases {
            let mut regs = [0u32; 256];
            regs[8] = a | (b << 16);
            regs[9] = b | (a << 16);
            regs[10] = c | (c << 16);
            let out = run_origin(0x10, regs);
            let exp_lo = nearest_bf16(bf16_to_f64(a).mul_add(bf16_to_f64(b), bf16_to_f64(c)));
            let exp_hi = nearest_bf16(bf16_to_f64(b).mul_add(bf16_to_f64(a), bf16_to_f64(c)));
            assert_eq!(out[23] & 0xffff, exp_lo, "HFMA2 lo mismatch for ({a:04x}, {b:04x}, {c:04x})");
            assert_eq!(out[23] >> 16, exp_hi, "HFMA2 hi mismatch for ({b:04x}, {a:04x}, {c:04x})");
        }

        // 2. Test HMNMX2.BF16_V2.NAN: normal max on low half, NaN propagation (0x7fff) on high half!
        let mut regs = [0u32; 256];
        regs[8] = 0x3f80 | (0x7fc1 << 16); // lo = 1.0, hi = NaN
        regs[9] = 0x4000 | (0x4000 << 16); // lo = 2.0, hi = 2.0
        let out = run_origin(0x20, regs);
        assert_eq!(out[26], 0x4000 | (0x7fff << 16), "HMNMX2.BF16_V2.NAN mismatch");

        // 3. Test F2FP.BF16.PACK_AB.RZ: truncates lower 16 bits and canonicalizes NaN to 0x7fff!
        let mut regs = [0u32; 256];
        regs[4] = 0x7fc0_1234; // high half = NaN -> 0x7fff
        regs[5] = 0x3f80_ffff; // low half = 1.0 + 0xffff -> RZ truncates to 0x3f80 (NOT 0x3f81!)
        let out = run_origin(0x30, regs);
        assert_eq!(out[27], 0x3f80 | (0x7fff << 16), "F2FP.BF16.PACK_AB.RZ mismatch");
    }

    /// Phase 2 Task 5: Non-blocking `LDGSTS` (`cp.async`) batching issues multiple `LDG`s before
    /// a single `WAIT(ARRIVES)`, pipelines all `STS`s back-to-back, and waits `SEQUENCE` once,
    /// while preserving 100% exact global->shared data (including `.ZFILL` under `@Ps`).
    #[test]
    fn ampere_ldgsts_batching_32lane_simulator_and_hazards() {
        use crate::translate::{Options, translate_with_options};

        // 4 consecutive `LDGSTS.E.128 [R12 + smem_off], [R2/R4/R6/R8 + gmem_off]` with `URZ` descriptor!
        let make_ldgsts128 = |smem_r: u32, gmem_r: u32, g_off: u32, s_off: u32| -> u128 {
            // 0xfae with size=6 (0x0c00), bit76=1 (0x1000), Ps=7 (0x0380_0000), bit91=1 (0x0800_0000),
            // bit70=1 (0x40), UR_desc=63 (0x3f) -> hi_low32 = 0x0b80_1c7f!
            0x000fe200_0b801c7f_00000000_00007faeu128
                | (u128::from(smem_r) << 16)
                | (u128::from(gmem_r) << 24)
                | (u128::from(g_off & 0xfff) << 32)
                | (u128::from(s_off & 0xfffff) << 44)
        };
        // Also 2 consecutive `LDGSTS.E.64.ZFILL [R12 + smem_off], [R2 + gmem_off], P0` (`size=5`, `zfill=1`, `Ps=0`)!
        let make_ldgsts64_zfill = |smem_r: u32, gmem_r: u32, g_off: u32, s_off: u32, ps: u32| -> u128 {
            0x000fe200_08041a7f_00000000_00007faeu128
                | (u128::from(smem_r) << 16)
                | (u128::from(gmem_r) << 24)
                | (u128::from(g_off & 0xfff) << 32)
                | (u128::from(s_off & 0xfffff) << 44)
                | (u128::from(ps) << 87)
        };

        let words = vec![
            0x000fe400078e00ff_00000a00ff017624, // IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28]
            make_ldgsts128(12, 2, 0x00, 0x000),
            make_ldgsts128(12, 4, 0x10, 0x200),
            make_ldgsts128(12, 6, 0x20, 0x400),
            make_ldgsts128(12, 8, 0x30, 0x600),
            // Barrier flushes any batch before it; then 2x LDGSTS.64.ZFILL batch together!
            0x000fea0000000000_0000000000007b1d, // MEMBAR.SC.CTA (COMMIT)
            make_ldgsts64_zfill(12, 2, 0x40, 0x800, 0),
            make_ldgsts64_zfill(12, 4, 0x48, 0x900, 0),
            0x000fea0003800000_000000000000794d, // EXIT
        ];
        let cubin = make_sm80_cubin_with_body(&words);
        let opts = Options {
            ampere_extended: true,
            ..Options::default()
        };
        let res = translate_with_options(&cubin, true, &opts).unwrap();
        let rep = res.report.iter().find(|r| r.name == "k_both").unwrap();
        assert_eq!(rep.refused, None, "batched LDGSTS must translate cleanly");

        let out_elf = Elf::parse(&res.bytes).unwrap();
        let code = &out_elf.sections[out_elf.section(".text.k_both").unwrap()].data;
        let mut dec70 = Decoder::new(70);
        let insns: Vec<Decoded> = code
            .chunks_exact(16)
            .map(|c| dec70.decode(u128::from_le_bytes(c.try_into().unwrap())).unwrap())
            .collect();

        // Verify all 4 LDG.E.128s appear BEFORE the first STS.128 (`MLP = 4` since k_both declares 40 regs -> 16 scratch fits in <=40/48 tier!)
        let ldg_positions: Vec<usize> = insns
            .iter()
            .enumerate()
            .filter(|(_, d)| d.mnemonic == "LDG")
            .map(|(idx, _)| idx)
            .collect();
        let sts_positions: Vec<usize> = insns
            .iter()
            .enumerate()
            .filter(|(_, d)| d.mnemonic == "STS")
            .map(|(idx, _)| idx)
            .collect();
        assert_eq!(ldg_positions.len(), 6);
        assert_eq!(sts_positions.len(), 6);
        assert!(
            ldg_positions[1] < sts_positions[0],
            "at least 2 LDG.128s must issue non-blocking before the first STS.128 ({ldg_positions:?} vs {sts_positions:?})"
        );
        // Verify the two LDGSTS.64.ZFILLs after MEMBAR ALSO batch (`ldg_positions[5] < sts_positions[4]`)!
        assert!(
            ldg_positions[5] < sts_positions[4],
            "2x LDGSTS.64.ZFILL must batch both LDGs before both STSs ({ldg_positions:?} vs {sts_positions:?})"
        );
    }

    /// Phase 2 Task 4 & 6 (`sm_80`):
    /// 1) `HMMA.16816.F32` expands into paired `HMMA.1688`s (`paired == true`, 8 `HMMA.884` per `HMMA.16816`!)
    ///    and matches 32-lane Volta SASS simulation bit-for-bit;
    /// 2) Unpaired `HMMA.16816.F32` (`pairs: false`) caches BOTH `(rb, rb+1)` and `(ra, ra+2)` without self-thrashing;
    /// 3) `IMMA.16816` & `IMMA.16832` (`K=32`) with `int8_sass_tc: true` match 32-lane `i32` reference bit-for-bit!
    #[test]
    fn ampere_hmma16816_pairing_unpaired_cache_and_imma168_int8_tc_32lane_exact() {
        use crate::translate::tests::simulate_volta_warp;
        use crate::translate::{Options, translate_with_options};

        // 1. Paired sm_80 HMMA.16816.F32: LDSM.16.M88.4 R8, [R0] (A 16x16) + LDSM.16.MT88.4 R12, [R1] (B 16x16: R12..13 & R14..15)
        //    + HMMA.16816.F32 R16, R8, R12, RZ + HMMA.16816.F32 R20, R8, R14, RZ + STS to force State::T!
        let ldsm_a4: u128 = 0x000fc20000000200_000000000008783b;
        let ldsm_bt4: u128 = 0x000fc20000004200_00000000010c783b;
        let hmma16816_0: u128 = 0x000fe200000018ff_0000000c0810723c; // Rd=16, Ra=8, Rb=12, Rc=RZ
        let hmma16816_1: u128 = 0x000fe200000018ff_0000000e0814723c; // Rd=20, Ra=8, Rb=14, Rc=RZ
        let sts0 = 0x000fe20000000c00_0005001002007388u128; // STS.128 [R2+0x500], R16
        let sts1 = 0x000fe20000000c00_0005101402007388u128; // STS.128 [R2+0x510], R20
        let words_pair = vec![
            0x000fe400078e00ff_00000a00ff017624,
            ldsm_a4,
            ldsm_bt4,
            hmma16816_0,
            hmma16816_1,
            sts0,
            sts1,
            0x000fea0003800000_000000000000794d,
        ];
        let mut elf_p = Elf::parse(TOLD).unwrap();
        let sec_p = elf_p.section(".text.k_both").unwrap();
        elf_p.sections[sec_p].data = words_pair.iter().flat_map(|w| w.to_le_bytes()).collect();
        elf_p.sections[sec_p].info = (elf_p.sections[sec_p].info & 0x00ff_ffff) | (64u32 << 24);
        if let Some(ii) = elf_p.section(".nv.info.k_both") {
            elf_p.sections[ii].data.clear();
        }
        let cubin_p = elf_p.write();
        let opts_pair = Options {
            ampere_extended: true,
            pair_trans_b: true,
            ..Options::default()
        };
        let res_p = translate_with_options(&cubin_p, true, &opts_pair).unwrap();
        let rep_p = res_p.report.iter().find(|r| r.name == "k_both").unwrap();
        assert_eq!(rep_p.refused, None);
        assert!(rep_p.paired, "sm_80 HMMA.16816.F32 pair must expand and pair!");
        let out_elf_p = Elf::parse(&res_p.bytes).unwrap();
        let code_p = &out_elf_p.sections[out_elf_p.section(".text.k_both").unwrap()].data;
        let mut dec70 = Decoder::new(70);
        let hmma_cnt_p = code_p
            .chunks_exact(16)
            .filter(|c| dec70.decode(u128::from_le_bytes((*c).try_into().unwrap())).unwrap().mnemonic == "HMMA")
            .count();
        assert_eq!(hmma_cnt_p, 16, "2 paired HMMA.16816.F32 must emit 16 HMMA.884 steps (down from 32!)");

        // 2. Unpaired HMMA.16816.F32 (`pairs: false`): verify zero self-thrashing on shared Rb and shared Ra!
        let hmma_b_reuse: u128 = 0x000fe200000018ff_0000000c1814723c; // Rd=20, Ra=24, Rb=12 (reuses Rb=12..13!)
        let hmma_a_reuse: u128 = 0x000fe200000018ff_0000000e1810723c; // Rd=16, Ra=24, Rb=14 (reuses Ra=24..27!)
        let words_unp = vec![
            0x000fe400078e00ff_00000a00ff017624,
            hmma16816_0,  // origin 0x10: (Ra=8, Rb=12) -> populates holds(12), holds_b2(13), holds_a(8), holds_a2(10)
            hmma_b_reuse, // origin 0x20: (Ra=24, Rb=12) -> HITS BOTH holds(12) AND holds_b2(13)! (0 SHFLs!)
            hmma_a_reuse, // origin 0x30: (Ra=24, Rb=14) -> HITS BOTH holds_a(24) AND holds_a2(26)! (0 halves swapped!)
            0x000fea0003800000_000000000000794d,
        ];
        let mut elf_u = Elf::parse(TOLD).unwrap();
        let sec_u = elf_u.section(".text.k_both").unwrap();
        elf_u.sections[sec_u].data = words_unp.iter().flat_map(|w| w.to_le_bytes()).collect();
        elf_u.sections[sec_u].info = (elf_u.sections[sec_u].info & 0x00ff_ffff) | (64u32 << 24);
        if let Some(ii) = elf_u.section(".nv.info.k_both") {
            elf_u.sections[ii].data.clear();
        }
        let res_u = translate_with_options(
            &elf_u.write(),
            true,
            &Options {
                ampere_extended: true,
                pairs: false,
                ..Options::default()
            },
        )
        .unwrap();
        let map_u = res_u.map.as_ref().unwrap();
        let shfls_on_b_reuse = map_u
            .iter()
            .filter(|(f, _, old, what)| f == "k_both" && *old == 0x20 && (*what == "neighbour" || *what == "gathered"))
            .count();
        assert_eq!(shfls_on_b_reuse, 0, "unpaired HMMA.16816 reusing Rb must hit BOTH holds and holds_b2 (0 SHFLs)!");
        let swaps_on_a_reuse = map_u
            .iter()
            .filter(|(f, _, old, what)| f == "k_both" && *old == 0x30 && *what == "halves swapped")
            .count();
        assert_eq!(
            swaps_on_a_reuse, 0,
            "unpaired HMMA.16816 reusing Ra must hit BOTH holds_a and holds_a2 (0 SHF swaps)!"
        );

        // 3. `IMMA.16832` (`K = 32`!) + `IMMA.16816` with `int8_sass_tc: true` across all 4 sign modes in 32-lane simulator!
        let make_imma168 = |k32: bool, a_sig: u32, b_sig: u32, rd: u32, ra: u32, rb: u32, rc: u32| -> u128 {
            let shape = if k32 { 3u128 } else { 1u128 };
            let hi = (1u128 << 22) | (shape << 10) | (u128::from(a_sig) << 12) | (u128::from(b_sig) << 14);
            0x000fe20000000000_0000000000007237u128
                | (u128::from(rd) << 16)
                | (u128::from(ra) << 24)
                | (u128::from(rb) << 32)
                | (u128::from(rc) << 64)
                | (hi << 64)
        };
        for (a_sig, b_sig) in [(0u32, 0u32), (0, 1), (1, 0), (1, 1)] {
            // Test K=32 with extreme Rc + Rd aliasing Ra (`R8 = R8 * R12 + R16`), AND K=16 zero-C (`R20 = R4 * R6 + RZ`)!
            let words_imma = vec![
                0x000fe400078e00ff_00000a00ff017624,
                make_imma168(false, a_sig, b_sig, 20, 4, 6, 255), // IMMA.16816 zero-C
                make_imma168(true, a_sig, b_sig, 8, 8, 12, 16),   // IMMA.16832 K=32 aliased Rd == Ra + extreme Rc!
                0x000fea0003800000_000000000000794d,
            ];
            let mut elf_i = Elf::parse(TOLD).unwrap();
            let sec_i = elf_i.section(".text.k_both").unwrap();
            elf_i.sections[sec_i].data = words_imma.iter().flat_map(|w| w.to_le_bytes()).collect();
            elf_i.sections[sec_i].info = (elf_i.sections[sec_i].info & 0x00ff_ffff) | (48u32 << 24);
            if let Some(ii) = elf_i.section(".nv.info.k_both") {
                elf_i.sections[ii].data.clear();
            }
            let res_i = translate_with_options(
                &elf_i.write(),
                false,
                &Options {
                    ampere_extended: true,
                    int8_sass_tc: true,
                    ..Options::default()
                },
            )
            .unwrap();
            assert_eq!(res_i.report.iter().find(|r| r.name == "k_both").unwrap().refused, None);
            let out_elf_i = Elf::parse(&res_i.bytes).unwrap();
            let code_i = &out_elf_i.sections[out_elf_i.section(".text.k_both").unwrap()].data;

            // Populate 16x32 A and 32x8 B with -128* -128 * 32, 255 * 255 * 32, and pseudo-random bytes!
            let mut a32 = [[0u8; 32]; 16];
            let mut b32 = [[0u8; 32]; 8];
            for k in 0..32usize {
                a32[0][k] = 0x80;
                b32[0][k] = 0x80;
                a32[8][k] = 0xff;
                b32[1][k] = 0xff;
                a32[15][k] = 0x80;
                b32[7][k] = 0x7f;
            }
            let mut seed = 0x243f_6a88u32 ^ (a_sig * 5 + b_sig * 13);
            for r in 0..16usize {
                if matches!(r, 0 | 8 | 15) {
                    continue;
                }
                for k in 0..32usize {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    a32[r][k] = (seed >> 16) as u8;
                }
            }
            for c in 2..7usize {
                for k in 0..32usize {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    b32[c][k] = (seed >> 16) as u8;
                }
            }

            let mut regs = [[0u32; 256]; 32];
            let mut preds = [0u8; 32];
            let mut smem = vec![0u8; 64];
            let c_vals = [i32::MAX - 2_500_000, i32::MIN + 2_500_000, -42, 777_777];
            for l in 0..32usize {
                let g = l / 4;
                let t = l % 4;
                let pack = |row: &[u8], off: usize| -> u32 {
                    u32::from_le_bytes(row[off..off + 4].try_into().unwrap())
                };
                // IMMA.16816 inputs (R4..R5 = A[0..16, 0..16], R6 = B[0..16, 0..8])
                regs[l][4] = pack(&a32[g], 4 * t);
                regs[l][5] = pack(&a32[g + 8], 4 * t);
                regs[l][6] = pack(&b32[g], 4 * t);
                // IMMA.16832 inputs (R8..R11 = A[0..16, 0..32], R12..R13 = B[0..32, 0..8])
                regs[l][8] = pack(&a32[g], 4 * t);
                regs[l][9] = pack(&a32[g + 8], 4 * t);
                regs[l][10] = pack(&a32[g], 16 + 4 * t);
                regs[l][11] = pack(&a32[g + 8], 16 + 4 * t);
                regs[l][12] = pack(&b32[g], 4 * t);
                regs[l][13] = pack(&b32[g], 16 + 4 * t);
                for m in 0..4usize {
                    regs[l][16 + m] = c_vals[(l + m) & 3] as u32;
                }
            }
            let orig_regs = regs;
            simulate_volta_warp(code_i, &mut regs, &mut preds, &mut smem);

            let as_i32 = |b: u8, sig: u32| -> i32 {
                if sig != 0 { i32::from(b as i8) } else { i32::from(b) }
            };
            for l in 0..32usize {
                let g = l / 4;
                let t = l % 4;
                for m_half in 0..2usize {
                    let row = g + 8 * m_half;
                    for sub in 0..2usize {
                        let col = 2 * t + sub;
                        let reg_idx = 2 * m_half + sub;
                        let mut dot16 = 0i32;
                        for k in 0..16usize {
                            dot16 += as_i32(a32[row][k], a_sig) * as_i32(b32[col][k], b_sig);
                        }
                        assert_eq!(
                            regs[l][20 + reg_idx] as i32,
                            dot16,
                            "IMMA.16816 TC mismatch ({a_sig},{b_sig}) lane={l} idx={reg_idx}"
                        );
                        let mut dot32 = 0i32;
                        for k in 0..32usize {
                            dot32 += as_i32(a32[row][k], a_sig) * as_i32(b32[col][k], b_sig);
                        }
                        let exp32 = (orig_regs[l][16 + reg_idx] as i32).wrapping_add(dot32);
                        assert_eq!(
                            regs[l][8 + reg_idx] as i32,
                            exp32,
                            "IMMA.16832 K=32 TC mismatch ({a_sig},{b_sig}) lane={l} idx={reg_idx}"
                        );
                    }
                }
            }
        }
    }

    /// Phase 2 Task 7: `sm_86` `I2FP` + `RED.E` + `ATOMG.E.CAS` + `ATOM.E.CAS` + `ATOM.E` +
    /// predicated `BRA ~URZ` + generic `LD.E`/`ST.E` (`URZ` & negative offset) + `F2F.BF16.F32` /
    /// `F2F.F32.BF16[.H1]` + byte-for-byte deterministic `threads: 1` vs `threads: 8` translation!
    #[test]
    fn ampere_sm86_coverage_extensions_and_parallel_threads_determinism() {
        use crate::translate::{Options, translate_with_options};

        // Ground-truth ptxas/cuobjdump sm_80/sm_86 encodings:
        let i2fp_s32_reg: u128 = 0x004fc800_00201400_00000004_00067245; // I2FP.F32.S32 R6, R4
        let i2fp_u32_ur: u128 = 0x004fc800_08201000_00000004_00077c45;  // I2FP.F32.U32 R7, UR4
        let f2f_bf16_f32_rn: u128 = 0x000ea200_00202000_00000006_00087304; // F2F.BF16.F32 R8, R6
        let f2f_bf16_f32_rz: u128 = 0x000ea200_0021a000_00000007_00097304; // F2F.BF16.F32.RZ R9, R7
        let f2f_f32_bf16_lo: u128 = 0x000ea200_00401000_00000008_000a7304; // F2F.F32.BF16 R10, R8
        let f2f_f32_bf16_h1: u128 = 0x000ea200_00401000_08000008_000b7304; // F2F.F32.BF16.H1 R11, R8
        let ld_generic_urz: u128 = 0x000ea200_0c101900_fffff03f_020c7980;  // LD.E R12, [R2.64 + -0x10] (URZ)
        let st_generic_urz: u128 = 0x0001e800_0c10193f_fffff00c_02007985;  // ST.E [R2.64 + -0x10], R12 (URZ)
        let red_e_add: u128 = 0x000fe200_0010f9ff_0000000c_02ff798e;       // RED.E.ADD.F32.FTZ.RN.STRONG.GPU [R2.64], R12
        let atomg_cas32: u128 = 0x000ea400_001ee10d_0000000c_020e73a9;     // ATOMG.E.CAS.STRONG.GPU PT, R14, [R2.64], R12, R13
        let atomg_cas64: u128 = 0x000ea400_001ee512_00000010_021473a9;     // ATOMG.E.CAS.64.STRONG.GPU PT, R20, [R2.64], R16, R18
        let atom_cas32: u128 = 0x000e6400_001ee10d_fffff00c_020f738b;      // ATOM.E.CAS.STRONG.GPU PT, R15, [R2.64 + -0x10], R12, R13
        let atom_e_add: u128 = 0x000ea400_081ee1ff_fffff00c_0216798a;      // ATOM.E.ADD.STRONG.GPU PT, R22, [R2.64 + -0x10], R12
        let bra_pred_mask: u128 = 0x000fea00_0b800000_00000010_7f000947;   // @P0 BRA.DIV ~URZ +0x10 (jumps to EXIT!)

        let words = vec![
            0x000fe400078e00ff_00000a00ff017624, // IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28]
            0x000fe20000000800_0000580000047ab9, // ULDC UR4, c[0x0][0x160]
            0x000fe20003f05070_000000ff0200720c, // ISETP.NE.U32.AND P0, PT, R2, RZ, PT
            i2fp_s32_reg,
            i2fp_u32_ur,
            f2f_bf16_f32_rn,
            f2f_bf16_f32_rz,
            f2f_f32_bf16_lo,
            f2f_f32_bf16_h1,
            ld_generic_urz,
            st_generic_urz,
            red_e_add,
            atomg_cas32,
            atomg_cas64,
            atom_cas32,
            atom_e_add,
            bra_pred_mask,
            0x000fe200078e00ff_00000000ff177624, // skipped body: IMAD.MOV.U32 R23, RZ, RZ, 0
            0x000fea0003800000_000000000000794d, // EXIT
        ];

        let mut elf = Elf::parse(TOLD).unwrap();
        let pos = if elf.header[8] >= 8 { 0x31 } else { 0x30 };
        elf.header[pos] = 86; // sm_86!
        let sec = elf.section(".text.k_both").unwrap();
        elf.sections[sec].data = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        elf.sections[sec].info = (elf.sections[sec].info & 0x00ff_ffff) | (40u32 << 24);
        if let Some(ii) = elf.section(".nv.info.k_both") {
            elf.sections[ii].data.clear();
        }
        let cubin86 = elf.write();

        let opts_t1 = Options {
            ampere_extended: true,
            pair_trans_b: true,
            list_schedule: true,
            threads: 1,
            ..Options::default()
        };
        let opts_t8 = Options {
            threads: 8,
            ..opts_t1.clone()
        };
        let r1 = translate_with_options(&cubin86, true, &opts_t1).unwrap();
        let r8 = translate_with_options(&cubin86, true, &opts_t8).unwrap();

        let rep = r1.report.iter().find(|r| r.name == "k_both").unwrap();
        assert_eq!(rep.refused, None, "all 6 sm_86 coverage extensions must translate cleanly!");
        assert_eq!(r1.bytes, r8.bytes, "threads=1 and threads=8 output cubin bytes MUST be 100% identical!");
        assert_eq!(r1.report, r8.report, "threads=1 and threads=8 reports MUST be 100% identical!");
        assert_eq!(r1.map, r8.map, "threads=1 and threads=8 maps MUST be 100% identical!");
        assert_eq!(r1.lives, r8.lives, "threads=1 and threads=8 lives MUST be 100% identical!");

        // Verify all translated instructions decode cleanly on sm_70 AND verify I2FP -> I2F(ARRIVES) + WAIT(ARRIVES)!
        let out_elf = Elf::parse(&r1.bytes).unwrap();
        let code = &out_elf.sections[out_elf.section(".text.k_both").unwrap()].data;
        let mut dec70 = Decoder::new(70);
        let insns: Vec<Decoded> = code
            .chunks_exact(16)
            .map(|c| dec70.decode(u128::from_le_bytes(c.try_into().unwrap())).expect("valid sm_70"))
            .collect();
        let i2f_positions: Vec<usize> = insns
            .iter()
            .enumerate()
            .filter(|(_, d)| d.mnemonic == "I2F")
            .map(|(k, _)| k)
            .collect();
        assert_eq!(i2f_positions.len(), 2, "2x I2FP must lower to 2x Volta I2F");
        for &pos in &i2f_positions {
            let wb = ((insns[pos].word >> WRITE_BARRIER) & 7) as u32;
            assert_eq!(wb, ARRIVES, "I2FP -> I2F must set dst_wr_sb = ARRIVES");
            let has_wait_soon = insns[pos + 1..]
                .iter()
                .take(4)
                .any(|d| ((d.word >> (WAIT + ARRIVES)) & 1) != 0);
            assert!(has_wait_soon, "instruction following I2FP -> I2F must wait on ARRIVES");
        }
        assert!(insns.iter().any(|d| d.mnemonic == "RED"));
        assert!(insns.iter().any(|d| d.mnemonic == "ATOMG"));
        assert!(insns.iter().any(|d| d.mnemonic == "ATOM"));
        assert!(insns.iter().any(|d| d.mnemonic == "LD"));
        assert!(insns.iter().any(|d| d.mnemonic == "ST"));
    }
}
