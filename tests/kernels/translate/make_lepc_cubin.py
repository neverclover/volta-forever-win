#!/usr/bin/env python3
"""make_lepc_cubin.py [--case CASE] IN.cubin OUT.cubin
make_lepc_cubin.py --all IN.cubin DIR

The cubins of tests/kernels/translate with a LEPC immediately before a direct call, made from
nvcc's build of k_lepc.cu (CUDA 12.9.2):

    toolkits/cuda-12.9.2/bin/nvcc -arch=sm_75 -O3 -cubin -o IN.cubin tests/kernels/translate/k_lepc.cu
    python3 -I tests/kernels/translate/make_lepc_cubin.py --all IN.cubin tests/kernels/translate

(that build gives the checked-in files byte for byte). nvcc gives the direct call of k_lepc a
MOV of its return address before it and the callee a RET.REL; NVIDIA's libraries give some
direct calls a LEPC immediately before them, and callees that return by `RET.ABS.NODEC Rd 0x20`
(two instructions after the LEPC: the instruction after the call). These files have that shape
without being NVIDIA's code. Data for the host only (the unit tests, tests/sass/compare.sh,
tests/sass/controls.sh): none of them is run on a GPU, and all but k_lepc.sm75.cubin would
return to wrong places there, as they are or translated as pairs.

`LEPC Rd` writes the pair Rd:Rd+1 and `RET.ABS Ra` reads it. The pair is the lowest even one
that no instruction of the function reads or writes but what is put here (the MOV's own
register when it is free), within the function's register count; the script refuses when there
is none. The cases (CASE, and the file that --all writes):

  pair              k_lepc.sm75.cubin: the MOV becomes `LEPC Rd` and every RET of the callee
                    `RET.ABS.NODEC Rd 0x20`: the call's return address is the LEPC's. The kernel
                    computes what it computed (with R6:R7: out[i] = in[i] + 1).
  upper-written     k_lepc.upper-written.sm75.cubin: the same on the MOV's own register R4,
                    which is not free: the callee writes R5, its result, between the LEPC and the
                    return, which goes to ((in[i] + 1) << 32 | the low half) + 0x20. The first
                    build of the pair, kept as a case to refuse.
  guarded-return    k_lepc.guarded-return.sm75.cubin: the MOV of the return address kept, in
                    place of the load before it (out[i] is then the low half of the address of
                    in[i], plus one), the LEPC before the call, the callee's `RET.ABS` under
                    the guard P0 and its RET.REL after it, in place of the branch that ends the
                    code. No lane that calls has P0: all return by the RET.REL, to where the MOV
                    says. Right as it is; wrong where a translation takes the pair and leaves the
                    MOV, and what follows the call moves. A case to refuse.
  second-predicate  k_lepc.second-predicate.sm75.cubin: the same, with P0 the second predicate
                    of the `RET.ABS` (`RET.ABS.NODEC P0, R6 0x20`) and no guard.
  guarded-lepc      k_lepc.guarded-lepc.sm75.cubin: the pair with the LEPC under P0, which
                    every lane that calls skips. A case to refuse.
  beside-call       k_lepc.beside-call.sm75.cubin: the MOV kept as in guarded-return, the LEPC
                    before the call, the callee returning by its RET.REL, and the store storing
                    the LEPC's Rd (the place of the LEPC) in place of the callee's result: an
                    ordinary call beside a LEPC whose number changes where a translation moves
                    it. A case to refuse.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'reference'))
import elf
import machine
import translate

CASES = {
    'pair': 'k_lepc.sm75.cubin',
    'upper-written': 'k_lepc.upper-written.sm75.cubin',
    'guarded-return': 'k_lepc.guarded-return.sm75.cubin',
    'second-predicate': 'k_lepc.second-predicate.sm75.cubin',
    'guarded-lepc': 'k_lepc.guarded-lepc.sm75.cubin',
    'beside-call': 'k_lepc.beside-call.sm75.cubin',
}
RET_ABS = 0x140fea0003e000000000002080007950        # RET.ABS.NODEC R128 0x20


def put(mc, word, operand, value):
    """`word`, an sm_75 instruction, with its operand `operand` set to `value`."""
    cls = mc.decode(75, word).c
    for kind, fields, data in mc.d75.plan(cls):
        if kind == 'operand' and data == operand:
            return fields[0].put(word, value)
    raise SystemExit('no operand %s in %s' % (operand, cls.name))


def registers_of(d):
    """The general registers that an instruction reads or writes."""
    return {r for l, r, *_ in d.reads + d.writes if l == 'R' and r != 255}


def make(data, case):
    """The cubin `data` (nvcc's build of k_lepc.cu) made into the case `case`."""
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
        call = next((k for k, d in enumerate(decoded) if d.c.name.startswith('call_rel')), None)
        if call is None:
            continue
        # The MOV of the return address immediately before the call: MOV Rr, the address after it.
        mov = decoded[call - 1] if call > 0 else None
        if mov is None or mov.mnemonic != 'MOV' or 'Sb' not in mov.ops:
            raise SystemExit('%s: no MOV of a return address before the call' % s.name)
        register, back = mov.ops['Rd'], mov.ops['Sb']
        if back != 16 * (call + 1):
            raise SystemExit('%s: the MOV holds 0x%x, not the address after the call (0x%x)'
                             % (s.name, back, 16 * (call + 1)))
        # The callee: the target of the call, up to the end of what is here.
        rel = translate.relative(mc, 75, decoded[call])
        if rel is None:
            raise SystemExit('%s: the call has no relative target' % s.name)
        off = translate.signed(rel[0], decoded[call].word) * rel[1]
        target = (16 * call + 16 + off) // 16
        if not 0 <= target < len(decoded):
            raise SystemExit('%s: the call goes outside what is here' % s.name)
        rets = [k for k in range(target, len(decoded)) if decoded[k].mnemonic == 'RET']
        if not rets:
            raise SystemExit('%s: the callee returns nowhere' % s.name)
        written = {r for k in range(target, len(decoded)) for l, r in decoded[k].writes if l == 'R' and r != 255}
        keeps_mov = case in ('guarded-return', 'second-predicate', 'beside-call')
        if case == 'upper-written':
            if register + 1 not in written:
                raise SystemExit('%s: the callee does not write R%d' % (s.name, register + 1))
        else:
            # The lowest pair that nothing of the function reads or writes but what is put here
            # (the LEPC in place of the MOV, or of what the MOV goes in place of; the returns),
            # within its register count: then the caller holds nothing there across the call,
            # and the callee leaves both halves alone.
            replaced = set(rets) | {call - 2 if keeps_mov else call - 1}
            used = set().union(*(registers_of(d) for k, d in enumerate(decoded) if k not in replaced))
            count = s.info >> 24
            candidates = [register] + list(range(4, 252, 2))
            register = next((r for r in candidates if r % 2 == 0 and r + 1 < count and not {r, r + 1} & used), None)
            if register is None:
                raise SystemExit('%s: no pair of registers below its count (%d) that the function leaves alone' % (s.name, count))
        lepc = mc.assemble('lepc_', Rd=register)
        if mc.decode(75, lepc) is None or mc.decode(75, lepc).mnemonic != 'LEPC':
            raise SystemExit('cannot make a LEPC of R%d' % register)
        if case == 'guarded-lepc':
            lepc = put(mc, lepc, 'Pg', 0)
        if keeps_mov:
            # The MOV goes up, in place of the instruction before it (the load of in[i]).
            words[call - 2] = words[call - 1]
        words[call - 1] = lepc
        if case != 'beside-call':
            abs_ret = put(mc, RET_ABS, 'Ra', register)
            for k in rets:
                words[k] = abs_ret
        if case in ('guarded-return', 'second-predicate'):
            k = rets[0]
            if len(rets) != 1 or k + 1 >= len(words) or decoded[k + 1].mnemonic != 'BRA':
                raise SystemExit('%s: not one return followed by the branch that ends the code' % s.name)
            words[k] = put(mc, words[k], 'Pg' if case == 'guarded-return' else 'Pp', 0)
            # The RET.REL one instruction further: its distance to the start of the function,
            # which its register counts from, one instruction longer.
            field, scale = translate.relative(mc, 75, decoded[k])
            words[k + 1] = field.put(decoded[k].word, (-(16 * k + 32) // scale) & ((1 << len(field)) - 1))
        if case == 'beside-call':
            store = next((k for k in range(call + 1, target) if decoded[k].mnemonic == 'STG'), None)
            if store is None:
                raise SystemExit('%s: no store after the call' % s.name)
            words[store] = put(mc, words[store], 'Rb', register)
        patched += 1
        s.data = b''.join(w.to_bytes(16, 'little') for w in words)
    if patched != 1:
        raise SystemExit('expected one call with a return address; found %d' % patched)
    return e.write()


def main():
    args = sys.argv[1:]
    if len(args) == 3 and args[0] == '--all':
        data = open(args[1], 'rb').read()
        for case, name in CASES.items():
            open(os.path.join(args[2], name), 'wb').write(make(data, case))
        return
    case = 'pair'
    if len(args) == 4 and args[0] == '--case' and args[1] in CASES:
        case, args = args[1], args[2:]
    if len(args) != 2:
        raise SystemExit(__doc__)
    open(args[1], 'wb').write(make(open(args[0], 'rb').read(), case))


if __name__ == '__main__':
    main()
