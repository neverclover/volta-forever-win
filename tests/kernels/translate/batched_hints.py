#!/usr/bin/env python3
"""batched_hints.py IN.sm75.cubin OUT.sm75.cubin: the same code with every LDG that carries a
cache hint (LTC64B, LTC128B) naming the batch BARRIER_EXEMPT, as the loads of NVIDIA's own matrix
products do.

The three bits above the wait mask of a load name a batch (NVIDIA's tables TABLES_opex_*): NOP
(0) in all that ptxas makes, for sm_70 and for sm_75 alike; BARRIER_EXEMPT (5) on 7,592 of the
12,546 LDGs of the four sm_70 cubins of cuBLASLt 12.9 that hold volta_sgemm, and on the hinted
LDGs of cuBLASLt 13's turing_sgemm (the same loads with LTC128B, in the same places: 0x610 to
0x710 of turing_sgemm_fp16_128x128_lower_nt and volta_sgemm_int8_128x128_lower_nt). A load keeps
its batch when it loses its hint, as on Volta's own code; until the validator was told so, it
objected to every such load (11,270 times in 14 cubins of cuBLASLt 13 that a pull request made
translatable).

k_hints.batched.sm75.cubin is k_hints.sm75.cubin made so, for tests/sass/compare.sh, the
validator and tests/gpu/run.sh (`translated-hints-batched`). Prints the places changed.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../reference'))
import elf, machine
from machine import USCHED

EXEMPT = 5


def main():
    source, target = sys.argv[1], sys.argv[2]
    mc = machine.Machine()
    # The value of the field for (batch, stall), by NVIDIA's table of the class.
    values = {}
    e = elf.Elf(open(source, 'rb').read())
    changed = 0
    for s in e.sections:
        if not (s.name.startswith('.text.') and s.type == 1):
            continue
        data = bytearray(s.data)
        for at in range(0, len(data), 16):
            w = int.from_bytes(data[at:at + 16], 'little')
            d = mc.decode(75, w)
            if d is None or d.mnemonic != 'LDG' or not d.ops.get('sp2'):
                continue
            field, name = next((fields[0], data_[0]) for kind, fields, data_ in mc.d75.plan(d.c) if kind == 'table' and data_[0].startswith('TABLES_opex'))
            if name not in values:
                values[name] = {(int(a[0]), int(a[1])): int(v) for a, v in mc.md75.tables[name]}
            stall = (w >> USCHED) & 31
            if (EXEMPT, stall) not in values[name] or w & machine.REUSE:
                continue
            w = field.put(w, values[name][(EXEMPT, stall)])
            assert (w >> USCHED) & 31 == stall and mc.decode(75, w) is not None
            data[at:at + 16] = w.to_bytes(16, 'little')
            changed += 1
            print('%s+0x%x: BARRIER_EXEMPT' % (s.name[len('.text.'):], at))
        s.data = bytes(data)
    open(target, 'wb').write(e.write())
    print('%d loads changed' % changed)


if __name__ == '__main__':
    main()
