#!/usr/bin/env python3
"""make_uflo_imm.py IN.cubin OUT.cubin

k_uflo.imm.sm75.cubin, the immediate form of UFLO (`uflo__URuIUR_URuIR`: `UFLO.U32 UR6,
0xf0001234`), made from nvcc's build of k_uflo.cu (CUDA 13.5.0), which is k_uflo.sm75.cubin:

    toolkits/cuda-13.5.0/bin/nvcc -arch=sm_75 -O3 -cubin -o IN.cubin tests/kernels/translate/k_uflo.cu
    python3 -I tests/kernels/translate/make_uflo_imm.py IN.cubin tests/kernels/translate/k_uflo.imm.sm75.cubin

(that build gives the checked-in files byte for byte). Compilers fold FLO of a constant, so no
source makes them write UFLO of an immediate. nvcc compiles k_uflo_imm to `ULDC URb,
c[0x0][0x174]` (its argument `x`, after `out` and `table` at 0x160 and 0x168 and `n` at 0x170),
then `UFLO.U32` and `UFLO.SH` (signed) of URb. Here each of those two UFLOs reads the immediate
X = 0xf0001234 in place of URb; every other bit of the word (its destination, guard, modifiers,
stall and scoreboards) and every other byte of the file stays as nvcc made it. The kernel then
computes what it computed wherever `x` is X, which is what tests/kernels/translate/diffrun.c gives
it: tests/gpu/run.sh (`translated-uflo-imm`) runs the file against the native sm_70 build and
against what the CPU computes, and the unit tests translate it. Prints the places changed.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'reference'))
import elf
import machine

X = 0xf0001234
KERNEL = 'k_uflo_imm'
ARGUMENT = 0x174            # the offset of `x` in the constant bank 0
REGISTER, IMMEDIATE = 'uflo__URURUR_URURUR', 'uflo__URuIUR_URuIR'


def make(data):
    """The cubin `data` (nvcc's build of k_uflo.cu) with the UFLOs of k_uflo_imm on X."""
    e = elf.Elf(data)
    mc = machine.Machine()
    s = e.section('.text.' + KERNEL)
    if s is None:
        raise SystemExit('no %s in the cubin' % KERNEL)
    words = [int.from_bytes(s.data[at:at + 16], 'little') for at in range(0, len(s.data), 16)]
    decoded = [mc.decode(75, w) for w in words]
    if None in decoded:
        raise SystemExit('%s+0x%x does not decode' % (KERNEL, 16 * decoded.index(None)))
    # The fields of the immediate form that differ from the register form's: its opcode, and the
    # 32 bits of the immediate where the register form has URb and its `~`.
    plan = mc.d75.plan(mc.md75.by_name[IMMEDIATE])
    opcode, opcode_value = next((fields[0], d) for k, fields, d in plan if k == 'opcode')
    immediate = next(fields[0] for k, fields, d in plan if k == 'operand' and d == 'Sb')
    held = {}               # uniform register -> what it holds: X where the ULDC of `x` loaded it
    changed = 0
    for k, d in enumerate(decoded):
        if d.c.name == REGISTER:
            source = d.ops['URb']
            if held.get(source) != 'x' or d.ops['URb@invert']:
                raise SystemExit('%s+0x%x: a UFLO of UR%d, which does not hold x' % (KERNEL, 16 * k, source))
            word = immediate.put(opcode.put(d.word, opcode_value), X)
            new = mc.decode(75, word)
            want = {op: v for op, v in d.ops.items() if op not in ('URb', 'URb@invert')}
            if new is None or new.c.name != IMMEDIATE or new.ops != dict(want, Sb=X):
                raise SystemExit('%s+0x%x: the immediate form does not decode as it should' % (KERNEL, 16 * k))
            if word >> machine.USCHED != d.word >> machine.USCHED:
                raise SystemExit('%s+0x%x: the control bits changed' % (KERNEL, 16 * k))
            words[k] = word
            changed += 1
            print('%s+0x%x: %s of 0x%x in place of UR%d' % (KERNEL, 16 * k, IMMEDIATE, X, source))
        for letter, r, *_ in d.writes:
            if letter == 'U':
                held.pop(r, None)
        if d.mnemonic == 'ULDC' and d.ops.get('Sa_bank') == 0 and d.ops.get('Sa_addr') == ARGUMENT and d.ops.get('sz') == 4:
            held[d.ops['URd']] = 'x'
    if changed != 2:
        raise SystemExit('expected two UFLOs of x in %s; found %d' % (KERNEL, changed))
    s.data = b''.join(w.to_bytes(16, 'little') for w in words)
    return e.write()


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    out = make(open(sys.argv[1], 'rb').read())
    open(sys.argv[2], 'wb').write(out)


if __name__ == '__main__':
    main()
