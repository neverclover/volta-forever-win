"""One library on every GPU of a process, loaded in each GPU's context and with none (issue #27):
for a machine with a V100 beside a later GPU, run through the layer (`vf python3 THIS`); on V100s
alone it checks what they get.

The library is a bare cubin of machine code for sm_80 (the sm_80 entry of
tests/kernels/k_told.135.sm75-sm80.fatbin), as cuBLASLt 12.9 loads its cubins on an RTX 3090
(`cuLibraryLoadData`). For each GPU that a load is made under (its primary context current, then
none), every GPU of the process takes two kernels of it:

  k_divides         a division of f32, which the layer translates for the V100: given on every
                    GPU, and each quotient equal to the host's (an f32 division is rounded right)
  k_not_translated  a sum of two f16 pairs, which the layer does not translate from sm_80 code:
                    refused on a V100 (218, a NULL handle), given on a later GPU (sm_80 and later
                    of major 8), with the host's sum

What is checked depends on each GPU's own architecture, which this program is not told by default:
it calls the driver from libffi (ctypes), a caller without GPU code of its own, which the layer
tells 7.5 of a V100 under `vf`. So it sets the capability itself, and runs twice, each time in a
process of its own (the layer reads VF_CAPABILITY when it is loaded):

  VF_CAPABILITY=7.0     every GPU is told its own architecture (a V100 7.0, as asked; any other GPU
                        its own, which the layer never changes): the architectures are taken from
                        there, and the library checked on each GPU
  VF_CAPABILITY unset   each GPU is told what the layer tells this program by default, checked: a
                        V100 7.5 (7.0 without the launcher, which tells a program without GPU code
                        the truth), any other GPU its own architecture; and the library checked on
                        each GPU again, by the architectures of the first run

Prints one line for each GPU told and for each load and GPU, and PASS or FAIL; exit status 1 on any
FAIL. Until issue #27 a later GPU was given the V100's translation of the cubin, which it cannot
run, whatever context was current at the load, also when the process saw no V100. Until 2026-12-01
this test took what it was told for the architecture: under `vf` it took a V100, told 7.5, for a
Turing card, and did not check the refusal there (seen by the reporter of issue #27).

Run with:  vf python3 tests/gpu/mixed-gpus.py      (CUDA_VISIBLE_DEVICES chooses the GPUs, in order;
VF_CAPABILITY is set by the test, as above)
"""
import ctypes as c
import os
from pathlib import Path
import struct
import subprocess
import sys

FATBIN = Path(__file__).resolve().parents[1] / "kernels/k_told.135.sm75-sm80.fatbin"
INVALID_PTX = 218
N = 1000


def sm80_cubin():
    image = FATBIN.read_bytes()
    size, offset = struct.unpack_from("<Q", image, 8)[0], 16
    while offset < 16 + size:
        kind = struct.unpack_from("<H", image, offset)[0]
        header, stored = struct.unpack_from("<IQ", image, offset + 4)
        if kind == 2 and struct.unpack_from("<I", image, offset + 0x1c)[0] == 80:
            return image[offset + header:offset + header + stored]
        offset += header + stored
    sys.exit(f"no sm_80 code in {FATBIN}")


cuda = None  # libcuda.so.1, in a run (`run`)


def check(result, what):
    if result != 0:
        raise RuntimeError(f"{what}: error {result}")


def f16(x):
    """`x` rounded to the nearest f16, as a float."""
    return struct.unpack("<e", struct.pack("<e", x))[0]


class Gpu:
    def __init__(self, ordinal):
        self.ordinal = ordinal
        self.device = c.c_int()
        check(cuda.cuDeviceGet(c.byref(self.device), ordinal), "cuDeviceGet")
        major, minor = c.c_int(), c.c_int()
        check(cuda.cuDeviceGetAttribute(c.byref(major), 75, self.device), "cuDeviceGetAttribute")
        check(cuda.cuDeviceGetAttribute(c.byref(minor), 76, self.device), "cuDeviceGetAttribute")
        # What this program is told; its architecture (`sm`) is set by `main`.
        self.told = major.value * 10 + minor.value
        self.sm = self.told
        name = c.create_string_buffer(256)
        check(cuda.cuDeviceGetName(name, 256, self.device), "cuDeviceGetName")
        self.name = name.value.decode()
        self.context = c.c_void_p()
        check(cuda.cuDevicePrimaryCtxRetain(c.byref(self.context), self.device), "cuDevicePrimaryCtxRetain")

    def current(self):
        check(cuda.cuCtxSetCurrent(self.context), "cuCtxSetCurrent")

    def buffer(self, data):
        pointer = c.c_uint64()
        check(cuda.cuMemAlloc_v2(c.byref(pointer), max(len(data), 4)), "cuMemAlloc")
        check(cuda.cuMemcpyHtoD_v2(pointer, data, len(data)), "cuMemcpyHtoD")
        return pointer

    def read(self, pointer, size):
        out = c.create_string_buffer(size)
        check(cuda.cuMemcpyDtoH_v2(out, pointer, size), "cuMemcpyDtoH")
        return out.raw

    def launch(self, kernel, *arguments):
        values = [c.c_uint64(a.value) if isinstance(a, c.c_uint64) else c.c_int(a) for a in arguments]
        pointers = (c.c_void_p * len(values))(*[c.cast(c.byref(v), c.c_void_p) for v in values])
        check(cuda.cuLaunchKernel(kernel, (N + 127) // 128, 1, 1, 128, 1, 1, 0, None, pointers, None), "cuLaunchKernel")
        check(cuda.cuCtxSynchronize(), "cuCtxSynchronize")


def kernel(library, name):
    handle = c.c_void_p()
    return cuda.cuLibraryGetKernel(c.byref(handle), library, name), handle


def divides(gpu, library):
    result, handle = kernel(library, b"k_divides")
    if result != 0:
        return False, f"k_divides refused ({result})"
    a = [float(i % 97) + 0.25 for i in range(N)]
    b = [float(i % 13) + 3.0 for i in range(N)]
    pa, pb = gpu.buffer(struct.pack(f"<{N}f", *a)), gpu.buffer(struct.pack(f"<{N}f", *b))
    out = gpu.buffer(bytes(4 * N))
    gpu.launch(handle, pa, pb, out, N)
    got = struct.unpack(f"<{N}f", gpu.read(out, 4 * N))
    want = struct.unpack(f"<{N}f", struct.pack(f"<{N}f", *[x / y for x, y in zip(a, b)]))
    wrong = sum(g != w for g, w in zip(got, want))
    return wrong == 0, f"k_divides {N - wrong}/{N} quotients equal to the host's"


def not_translated(gpu, library):
    result, handle = kernel(library, b"k_not_translated")
    later = gpu.sm // 10 == 8
    if gpu.sm == 70:
        ok = result == INVALID_PTX and not handle.value
        return ok, f"k_not_translated refused ({result}{', NULL' if not handle.value else ''})"
    if not later:
        return True, f"k_not_translated: no sm_80 code runs on sm_{gpu.sm} (lookup {result})"
    if result != 0:
        return False, f"k_not_translated refused ({result})"
    halves = [1.5, 2.25, 0.125, -3.0]
    a = gpu.buffer(struct.pack("<4e", *halves))
    out = gpu.buffer(bytes(8))
    gpu.launch(handle, a, out)
    got = struct.unpack("<2e", gpu.read(out, 4))
    want = (f16(halves[0] + halves[2]), f16(halves[1] + halves[3]))
    return got == want, f"k_not_translated {got} (the host: {want})"


def run(archs):
    """One run: `archs`, the architecture of each GPU (None: what this program is told, at
    VF_CAPABILITY=7.0). Prints the architectures last, for the caller of the first run."""
    global cuda
    cuda = c.CDLL("libcuda.so.1")
    check(cuda.cuInit(0), "cuInit")
    count = c.c_int()
    check(cuda.cuDeviceGetCount(c.byref(count)), "cuDeviceGetCount")
    gpus = [Gpu(i) for i in range(count.value)]
    failed = False
    if archs is not None:
        if len(archs) != len(gpus):
            print(f"FAIL  {len(gpus)} GPUs, where the run at VF_CAPABILITY=7.0 had {len(archs)}")
            return 1
        # Under the launcher a caller without GPU code of its own (libffi, here) is told 7.5 of a V100,
        # as it may load code for sm_75 from a file; without it, the truth.
        v100 = 75 if os.environ.get("VOLTA_FOREVER") else 70
        for gpu, sm in zip(gpus, archs):
            gpu.sm = sm
            want = v100 if sm == 70 else sm
            ok = gpu.told == want
            print(f"{'ok  ' if ok else 'FAIL'}  GPU {gpu.ordinal} {gpu.name} (sm_{sm}) is told "
                  f"{gpu.told // 10}.{gpu.told % 10}{', its own' if want == sm else ''}"
                  f"{'' if ok else f', not {want // 10}.{want % 10}'}")
            failed |= not ok
    cubin = c.create_string_buffer(sm80_cubin())
    for under in gpus + [None]:
        if under:
            under.current()
        else:
            check(cuda.cuCtxSetCurrent(None), "cuCtxSetCurrent")
        library = c.c_void_p()
        result = cuda.cuLibraryLoadData(c.byref(library), cubin, None, None, 0, None, None, 0)
        where = f"GPU {under.ordinal} (sm_{under.sm})" if under else "no context"
        if result != 0:
            print(f"FAIL  loaded under {where}: cuLibraryLoadData error {result}")
            failed = True
            continue
        for gpu in gpus:
            gpu.current()
            for test in (divides, not_translated):
                try:
                    ok, said = test(gpu, library)
                except RuntimeError as error:
                    ok, said = False, f"{test.__name__}: {error}"
                print(f"{'ok  ' if ok else 'FAIL'}  loaded under {where}, on GPU {gpu.ordinal} {gpu.name} "
                      f"(sm_{gpu.sm}): {said}")
                failed |= not ok
        check(cuda.cuLibraryUnload(library), "cuLibraryUnload")
    print(f"architectures: {','.join(str(gpu.sm) for gpu in gpus)}")
    return 1 if failed else 0


def main():
    """The two runs, each in a process of its own."""
    failed, archs = False, None
    for told in ("7.0", None):
        env = {name: value for name, value in os.environ.items() if name != "VF_CAPABILITY"}
        if told:
            env["VF_CAPABILITY"] = told
        print(f"VF_CAPABILITY={told} (every GPU is told its own architecture):" if told else
              "VF_CAPABILITY unset (a V100 is told what the layer tells this program, any other GPU its own):")
        sys.stdout.flush()
        arguments = [] if archs is None else ["--architectures", ",".join(map(str, archs))]
        done = subprocess.run([sys.executable, __file__, "--run", *arguments], env=env, stdout=subprocess.PIPE,
                              text=True)
        for line in done.stdout.splitlines():
            if line.startswith("architectures: "):
                archs = archs or [int(sm) for sm in line.split(": ")[1].split(",")]
            else:
                print(line)
        failed |= done.returncode != 0
        if archs is None:
            print("FAIL  the run at VF_CAPABILITY=7.0 did not say the architectures")
            return 1
    print("FAIL mixed-gpus" if failed else
          f"PASS mixed-gpus: one library on {len(archs)} GPU{'s' if len(archs) > 1 else ''}, loaded under each and "
          "none, at VF_CAPABILITY=7.0 and unset")
    return 1 if failed else 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--run"]:
        given = sys.argv[3].split(",") if sys.argv[2:3] == ["--architectures"] else None
        sys.exit(run(None if given is None else [int(sm) for sm in given]))
    sys.exit(main())
