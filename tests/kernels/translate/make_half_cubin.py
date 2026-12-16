#!/usr/bin/env python3
"""make_half_cubin.py IN.cubin OUT.cubin

k_half.sm75.cubin, made from ptxas's build of k_half.ptx (CUDA 12.9.2):

    toolkits/cuda-12.9.2/bin/ptxas -arch=sm_75 -o IN.cubin tests/kernels/translate/k_half.ptx
    python3 -I tests/kernels/translate/make_half_cubin.py IN.cubin tests/kernels/translate/k_half.sm75.cubin

(that build gives the checked-in file byte for byte). ptxas 12.9 does not write the two Turing
encodings this kernel is for: the zero-fill predicate of a global load (`Pnz`) and the packed
f32-to-f16 conversion (`F2FP.PACK_AB`, which NVIDIA's disassembler does not print for SM75).
The script replaces one load and one IADD3 with the encodings the CUDA 13.5 cuBLAS half GEMM
has, with this kernel's registers:

  the load   `ldg__sImmOffset` with its `Pnz` table at P3 (the table value 4), and its batch at
             5 with the wait hint ptxas gave it (the opex table 178): the load is done where P3
             holds and the destinations are zeroed elsewhere.
  the IADD3  `f2fp__RRR`: two f32 converted to two f16 in one register. Its registers are the
             IADD3's own (`Rd=6, Ra=7, Rb=6`, where the IADD3 was `Rd=6, Ra=6, Rb=7`), so the
             lives of the registers are the same and the validator can check the sequence.

Data for the host only (the unit tests, tests/sass/compare.sh, tests/sass/controls.sh): it is
not run on a GPU, where the conversion would give another number than the sum it replaces.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'reference'))
import elf
import machine

# The half kernel's F2FP word: `F2FP.F16.F32.PACK_AB Rd, Ra, Rb` (the same word the unit tests
# use). Its operands are set for this kernel below.
F2FP = 0x011fe400000000ff000000b8b9b8723e


def put(mc, word, operand, value):
    """`word`, an sm_75 instruction, with its operand `operand` set to `value`."""
    cls = mc.decode(75, word).c
    for kind, fields, data in mc.d75.plan(cls):
        if kind == 'operand' and data == operand:
            return fields[0].put(word, value)
    raise SystemExit('no operand %s in %s' % (operand, cls.name))


def set_table(mc, word, table, value):
    """`word`, an sm_75 instruction, with its table `table` set to `value`."""
    cls = mc.decode(75, word).c
    for kind, fields, data in mc.d75.plan(cls):
        if kind == 'table' and data[0] == table:
            return fields[0].put(word, value)
    raise SystemExit('no table %s in %s' % (table, cls.name))


def make(data):
    e = elf.Elf(data)
    mc = machine.Machine()
    patched = 0
    for s in e.sections:
        if not s.name.startswith('.text.'):
            continue
        words = [int.from_bytes(s.data[at:at + 16], 'little') for at in range(0, len(s.data), 16)]
        decoded = [mc.decode(75, w) for w in words]
        if None in decoded:
            raise SystemExit('%s+0x%x does not decode' % (s.name, 16 * decoded.index(None)))
        load = next((k for k, d in enumerate(decoded)
                     if d.c.name == 'ldg__sImmOffset' and d.ops.get('sz') == 6
                     and d.ops.get('TABLES_Pnz_0(Pnz@not,Pnz)') == 0), None)
        if load is None or load + 1 >= len(decoded):
            raise SystemExit('%s: no 128-bit global load to replace' % s.name)
        after = decoded[load + 1]
        if after.c.name != 'iadd3_noimm__RRR_RRR' or after.ops.get('Rd') != after.ops.get('Ra'):
            raise SystemExit('%s+0x%x: not the IADD3 with Rd=Ra after the load' % (s.name, 16 * (load + 1)))
        # The load: zero fill where P3 holds, batch 5 with the wait hint ptxas gave it.
        word = set_table(mc, words[load], 'TABLES_Pnz_0', 4)
        word = set_table(mc, word, 'TABLES_opex_0', 178)
        d = mc.decode(75, word)
        if d is None or d.ops.get('TABLES_Pnz_0(Pnz@not,Pnz)') != 4:
            raise SystemExit('%s+0x%x: the zero-fill load does not decode' % (s.name, 16 * load))
        words[load] = word
        # The conversion: the IADD3's registers, the high source where the IADD3 read its Rb.
        f2fp = F2FP
        f2fp = put(mc, f2fp, 'Rd', after.ops['Rd'])
        f2fp = put(mc, f2fp, 'Ra', after.ops['Rb'])
        f2fp = put(mc, f2fp, 'Rb', after.ops['Rd'])
        d = mc.decode(75, f2fp)
        if d is None or d.c.name != 'f2fp__RRR':
            raise SystemExit('%s+0x%x: the conversion does not decode' % (s.name, 16 * (load + 1)))
        words[load + 1] = f2fp
        s.data = b''.join(w.to_bytes(16, 'little') for w in words)
        patched += 1
    if patched != 1:
        raise SystemExit('patched %d functions, not 1' % patched)
    return e.write()


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    with open(sys.argv[1], 'rb') as f:
        data = f.read()
    with open(sys.argv[2], 'wb') as f:
        f.write(make(data))


if __name__ == '__main__':
    main()
