"""A process with a V100 beside a later GPU, or with later GPUs only (issue #27), against the stand-in
for the driver of launch_guard.py (guard_mock_driver.c), made to list devices of chosen
architectures (`device_count`, `device_arch`).

The driver loads a library (cuLibraryLoadData) for every GPU of the process, whatever context is
current at the load. Until this test, the layer adapted the image of every library for the V100,
and a bare cubin had nowhere to keep its code beside the translation: cuBLASLt 12.9, which loads
bare cubins for sm_80 on an RTX 3090, had them replaced by machine code for the V100, which the 3090
cannot run, also in a process that saw only the 3090. What must hold:

  later-only     a process whose GPUs are all later cards (sm_86): the driver is given the program's
                 images as they are (the same pointer), with a context and without; nothing is said
                 of a translation or a refusal; a kernel that the layer does not translate is given
  mixed-*        a V100 (device 0) and an sm_86 card (device 1), a context on each: a bare cubin for
                 sm_80, loaded under the later card's context, the V100's, or none, is given to the
                 driver in a fat binary of the program's cubin, byte for byte, labelled sm_80, and its
                 translation, labelled sm_70; a kernel not translated is refused in a context on the
                 V100, and given in one on the later card, in either order of the lookups; that kernel,
                 launched in the V100's context, is refused, in the later card's, launched
  text-*         PTX for sm_75 loaded as a library: in the mixed process, under VF_LAZY=1 too, a fat
                 binary of the program's text, byte for byte (labelled sm_75), and the text lowered for
                 sm_70; in the later-only process, the text as it is
  mixed-between  beside a V100 and an sm_86 card, a Turing card (sm_75), which takes the V100's
                 translation of a cubin for sm_80, and an sm_90 card, which runs neither: the kernel
                 not translated is refused at its lookup on both, and the handle given on the sm_86
                 card refused at its launch on the Turing card
  v100-only      (control) a process with V100s only: the translation alone, as before; PTX deferred
                 under VF_LAZY=1, as before
  asked-once     the driver is asked once which GPUs the process has, at the first load, whether
                 it answers (a V100 and an sm_86 card) or not (cuDeviceGetCount fails, 801): not at
                 each load or lookup
  cache          two processes and more sharing the layer's cache, in both orders, VF_LAZY=0 and 1: a
                 later-only process after a V100-only one takes nothing adapted; the V100's entry of
                 the mixed process's fat binary is the V100-only process's translation, byte for byte

What a caller is told of each GPU (`told-*`, by default and at VF_CAPABILITY=8.0): a CUDA 13 runtime
(a library named libcudart.so.13, which the layer tells 7.5 of a V100: its code starts there) asks
the capability of each device (cuDeviceGetAttribute 75 and 76, cuDeviceComputeCapability), loads a
module in each later card's context, and a library. A GPU that the layer does not adapt code for is
told its own architecture, and the line that says what a caller is told is said only once the caller
is told of a V100, naming it in a process with a later card:

  told-later-only  later cards only: every answer is the card's own, the architecture of a kernel's
                   machine code too, and no line says what the runtime is told (until this test,
                   `libcudart.so.13 is told compute capability 7.5: its code starts there`, said at
                   its first question about the card, and at VF_CAPABILITY=8.0 at its first load)
  told-mixed-*     a V100 and an sm_86 card, either listed first, two V100s beside one, and a Turing card
                   (sm_75, whose major is the V100's) with both: the later cards' questions and loads
                   first, each answered its own, with no line; then the V100's, answered 7.5 (8.0), and
                   one line, which names the V100s; the later cards again, their own
  told-v100-only   (control) V100s only: 7.5 (8.0), and the line as it always was

Run with python3 tests/proxy/mixed_gpus.py path/to/libcuda.so.1. Each case runs in a process of its
own.
"""
import ctypes as c
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

KERNELS = Path(__file__).resolve().parents[1] / "kernels"
INVALID_PTX = 218
REFUSED = b"k_not_translated"  # in k_told's code for sm_80 only, which the layer does not translate
TRANSLATED = b"k_bf16_sum"


def cubin_len(cubin):
    """How far a cubin reaches: its section headers, or its program headers (as the stand-in reads)."""
    programs, sections = struct.unpack_from("<QQ", cubin, 0x20)
    program_entry, program_count, section_entry, section_count = struct.unpack_from("<HHHH", cubin, 0x36)
    return max(programs + program_entry * program_count, sections + section_entry * section_count)


def entries(image):
    """The (kind, architecture, payload) of each entry of a fat binary (stored uncompressed): the
    payload of a PTX entry without its zero bytes, of a cubin without the bytes after it."""
    if image[:4] != struct.pack("<I", 0xBA55ED50):
        return None
    size, offset, found = struct.unpack_from("<Q", image, 8)[0], 16, []
    while offset < 16 + size:
        kind = struct.unpack_from("<H", image, offset)[0]
        header, stored = struct.unpack_from("<IQ", image, offset + 4)
        sm = struct.unpack_from("<I", image, offset + 0x1c)[0]
        payload = image[offset + header:offset + header + stored]
        found.append((kind, sm, payload.rstrip(b"\0") if kind == 1 else payload[:cubin_len(payload)]))
        offset += header + stored
    return found


def cubin_sm(cubin):
    flags = struct.unpack_from("<I", cubin, 0x30)[0]
    return (flags >> 8) & 0xFF if cubin[8] >= 8 else flags & 0xFF


def cubin_for(sm):
    """The machine code for `sm` of k_told's fat binary: a bare cubin, as a library loads one."""
    for kind, arch, payload in entries((KERNELS / "k_told.135.sm75-sm80.fatbin").read_bytes()):
        if kind == 2 and arch == sm:
            return payload  # (as far as it reaches: the driver is given it so)
    raise AssertionError(f"no sm_{sm} code")


CUBIN = cubin_for(80)
TEXT = (KERNELS / "k_basic.135.sm75.ptx").read_bytes()

# A CUDA 13 runtime, to the layer (its file is named libcudart.so.13): it calls the functions of the
# driver it is given, so that the address they return to is in it (no tail call, at -O0).
CLIENT = """
int query(int (*f)(int *, int, int), int *value, int attribute, int device) { return f(value, attribute, device); }
int both(int (*f)(int *, int *, int), int *major, int *minor, int device) { return f(major, minor, device); }
int module(int (*f)(void **, const void *), void **module, const void *image) { return f(module, image); }
int library(int (*f)(void **, const void *, int *, void **, unsigned, int *, void **, unsigned), void **library,
            const void *image) {
    return f(library, image, 0, 0, 0, 0, 0, 0);
}
int binary(int (*f)(int *, int, void *, int), int *value, void *kernel, int device) { return f(value, 6, kernel, device); }
"""


class Process:
    """The layer over the stand-in, which lists devices of the architectures `archs`."""

    def __init__(self, proxy, mock, archs):
        self.archs = archs
        self.api = c.CDLL(proxy)
        self.driver = c.CDLL(mock)
        c.c_int.in_dll(self.driver, "device_count").value = len(archs)
        table = (c.c_int * 8).in_dll(self.driver, "device_arch")
        for i, arch in enumerate(archs):
            table[i] = arch
        assert self.api.cuInit(0) == 0
        self.contexts = []
        for device in range(max(len(archs), 1)):
            context = c.c_void_p()
            assert self.api.cuCtxCreate_v2(c.byref(context), 0, device) == 0
            self.contexts.append(context)
        self.kept = []

    def current(self, device):
        """Make the context on `device` current; None: no context."""
        context = None if device is None else self.contexts[device]
        assert self.api.cuCtxSetCurrent(context) == 0

    def library(self, image, under):
        """A library of `image`, loaded with the context on `under` current: its handle, and the image
        that the driver was given (None when it is the program's own, at the same address)."""
        self.current(under)
        buffer = c.create_string_buffer(image)
        self.kept.append(buffer)
        handle = c.c_void_p()
        assert self.api.cuLibraryLoadData(c.byref(handle), buffer, None, None, 0, None, None, 0) == 0
        given = c.c_void_p.in_dll(self.driver, "library_image").value
        size = c.c_size_t.in_dll(self.driver, "library_size").value
        return handle, None if given == c.addressof(buffer) else c.string_at(given, size)

    def kernel(self, library, name, under):
        self.current(under)
        kernel = c.c_void_p()
        return self.api.cuLibraryGetKernel(c.byref(kernel), library, name), kernel

    def launch(self, kernel, under):
        """What a launch of `kernel` answers with the context on `under` current, and whether the
        driver launched it."""
        self.current(under)
        before = c.c_uint.in_dll(self.driver, "launched").value
        result = self.api.cuLaunchKernel(kernel, 1, 1, 1, 1, 1, 1, 0, None, None, None)
        return result, c.c_uint.in_dll(self.driver, "launched").value - before


def log():
    path = Path(os.environ["VF_LOG"])
    return path.read_text() if path.exists() else ""


def save(name, data):
    """For the parent: what this process gave the driver."""
    out = os.environ.get("MIXED_OUT")
    if out and data is not None:
        Path(out, name).write_bytes(data)


def kept_beside(given, original, kind, sm):
    """`given` is a fat binary of `original`, byte for byte, labelled `sm`, and of one entry for sm_70
    (machine code for sm_70 when `kind` is 2, else PTX lowered for sm_70): that entry's payload."""
    found = entries(given) if given else None
    assert found is not None, "the driver was not given a fat binary"
    assert (kind, sm, original.rstrip(b"\0") if kind == 1 else original) in found, \
        f"the program's code is not in the fat binary as an entry for sm_{sm}: {[(k, s) for k, s, _ in found]}"
    made = [payload for k, s, payload in found if s == 70]
    assert len(found) == 2 and len(made) == 1, [(k, s) for k, s, _ in found]
    if kind == 2:
        assert made[0][:4] == b"\x7fELF" and cubin_sm(made[0]) == 70
    else:
        assert b".target sm_70" in made[0]
    return made[0]


def later_only(p):
    """Later cards only: nothing adapted, with a context and without, nothing said; every kernel given."""
    for under in (0, None):
        library, given = p.library(CUBIN, under)
        assert given is None, f"under {under}: the driver was not given the program's cubin"
        assert p.kernel(library, REFUSED, 0)[0] == 0
        _, given = p.library(TEXT, under)
        assert given is None, f"under {under}: the driver was not given the program's text"
    said = [line for line in log().splitlines()
            if "translated" in line or "retargeted" in line or "cannot run on this GPU" in line]
    assert not said, said


def mixed(p, under, order):
    """A V100 and a later card: the cubin kept beside its translation, whatever context is current at
    the load; the kernel not translated refused on the V100 and given on the later card, looked up in
    either order; launched on the V100, refused."""
    library, given = p.library(CUBIN, under)
    save("cubin-sm70", kept_beside(given, CUBIN, 2, 80))
    answers = {device: p.kernel(library, REFUSED, device) for device in order}
    assert answers[0][0] == INVALID_PTX and not answers[0][1].value, answers[0]
    assert answers[1][0] == 0 and answers[1][1].value, answers[1]
    assert p.kernel(library, TRANSLATED, 0)[0] == 0 and p.kernel(library, TRANSLATED, 1)[0] == 0
    kernel = answers[1][1]
    assert p.launch(kernel, 0) == (INVALID_PTX, 0), "launched on the V100"
    assert p.launch(kernel, 1) == (0, 1), "not launched on the later card"


def text(p):
    """PTX loaded as a library: kept beside what is lowered for sm_70, not deferred."""
    _, given = p.library(TEXT, 1)
    save("text-sm70", kept_beside(given, TEXT, 1, 75))


def v100_only(p):
    """(Control.) V100s only: the translation alone; the text deferred under VF_LAZY=1."""
    _, given = p.library(CUBIN, 0)
    assert given and entries(given) is None and cubin_sm(given) == 70, "not the translation alone"
    save("cubin-sm70", given)
    _, given = p.library(TEXT, 0)
    if os.environ.get("VF_LAZY") == "0":
        assert given and b".target sm_70" in given and entries(given) is None
        save("text-sm70", given.rstrip(b"\0"))


CASES = {
    "later-only": ([86], later_only),
    "later-only-two": ([86, 89], later_only),
    "mixed-later": ([70, 86], lambda p: mixed(p, 1, (1, 0))),
    "mixed-v100": ([70, 86], lambda p: mixed(p, 0, (0, 1))),
    "mixed-none": ([70, 86], lambda p: mixed(p, None, (1, 0))),
    "mixed-later-first": ([86, 70], lambda p: mixed_reordered(p)),
    "mixed-between": ([70, 86, 75, 90], lambda p: mixed_between(p)),
    "text-mixed": ([70, 86], text),
    "text-later-only": ([86], lambda p: later_only(p)),
    "v100-only": ([70, 70], v100_only),
    "asked-once": ([70, 86], lambda p: asked_once(p)),
    "asked-once-no-answer": ([], lambda p: asked_once(p)),
}


def mixed_between(p):
    """A V100, an sm_86 card and a Turing card (sm_75), which cannot run a cubin for sm_80 and takes
    the V100's translation of it (as it takes code for sm_70 of any fat binary): there the kernel not
    translated is refused at its lookup, and the handle that the sm_86 card was given is refused at
    its launch; an sm_90 card, which runs neither, is not given it either."""
    library, given = p.library(CUBIN, 1)
    kept_beside(given, CUBIN, 2, 80)
    assert p.kernel(library, REFUSED, 2)[0] == INVALID_PTX, "given on the Turing card"
    assert p.kernel(library, REFUSED, 3)[0] == INVALID_PTX, "given on the sm_90 card"
    assert p.kernel(library, TRANSLATED, 2)[0] == 0
    found, kernel = p.kernel(library, REFUSED, 1)
    assert found == 0 and kernel.value
    assert p.launch(kernel, 2) == (INVALID_PTX, 0), "launched on the Turing card"
    assert p.launch(kernel, 0) == (INVALID_PTX, 0), "launched on the V100"
    assert p.launch(kernel, 1) == (0, 1), "not launched on the sm_86 card"


def asked_once(p):
    """The driver is asked once in the process which GPUs it has, whether it answers or not: not at
    each load or lookup (until the fix of issue #27 was finished, a driver that did not answer was
    asked again at each, some 25,000 calls more in tests/proxy/driver_calls.py)."""
    counted = lambda: c.c_uint.in_dll(p.driver, "counted").value  # noqa: E731
    library, _ = p.library(CUBIN, 0)
    first = counted()  # (the census, and the question about multicast at the first adaptation)
    assert 1 <= first <= 2, f"cuDeviceGetCount called {first} times at the first load"
    for under in (0, None, 0):
        library, _ = p.library(CUBIN, under)
        for _ in range(3):
            p.kernel(library, REFUSED, 0)
            p.kernel(library, TRANSLATED, 0)
        p.library(TEXT, under)
    assert counted() == first, f"cuDeviceGetCount called {counted() - first} times more after the first load"


def mixed_reordered(p):
    """The later card is device 0 (CUDA_VISIBLE_DEVICES naming it first): the same, by device."""
    library, given = p.library(CUBIN, 0)
    kept_beside(given, CUBIN, 2, 80)
    assert p.kernel(library, REFUSED, 0)[0] == 0
    assert p.kernel(library, REFUSED, 1)[0] == INVALID_PTX


def told_lines():
    """The lines that say what a caller is told."""
    return [line for line in log().splitlines() if " is told " in line]


def told(p):
    """What a CUDA 13 runtime (CLIENT, as libcudart.so.13) is told of each device, and when it is said:
    the questions and loads of the later cards first, then the V100's, then the later cards' again."""
    client = c.CDLL(os.environ["MIXED_CLIENT"])
    asked = os.environ.get("VF_CAPABILITY")
    v100 = (8, 0) if asked == "8.0" else (7, 5)
    later = [device for device, sm in enumerate(p.archs) if sm != 70]
    v100s = [device for device, sm in enumerate(p.archs) if sm == 70]

    def keep(image):
        buffer = c.create_string_buffer(image)
        p.kept.append(buffer)
        return buffer

    def answers(device):
        """The device's capability, through each function: the V100's as told, any other GPU's own."""
        major, minor, pair = c.c_int(-1), c.c_int(-1), (c.c_int(-1), c.c_int(-1))
        assert client.query(p.api.cuDeviceGetAttribute, c.byref(major), 75, device) == 0
        assert client.query(p.api.cuDeviceGetAttribute, c.byref(minor), 76, device) == 0
        assert client.both(p.api.cuDeviceComputeCapability, c.byref(pair[0]), c.byref(pair[1]), device) == 0
        got = {(major.value, minor.value), (pair[0].value, pair[1].value)}
        want = v100 if p.archs[device] == 70 else divmod(p.archs[device], 10)
        assert got == {want}, f"device {device} (sm_{p.archs[device]}) answered {got}, not {want}"

    for device in later:
        p.current(device)
        assert client.module(p.api.cuModuleLoadData, c.byref(c.c_void_p()), keep(TEXT)) == 0
        answers(device)
    if not v100s:
        library = c.c_void_p()
        assert client.library(p.api.cuLibraryLoadData, c.byref(library), keep(CUBIN)) == 0
        found, kernel = p.kernel(library, TRANSLATED, later[0])
        assert found == 0
        for device in later:
            value = c.c_int(-1)
            assert client.binary(p.api.cuKernelGetAttribute, c.byref(value), kernel, device) == 0
            assert value.value == p.archs[device], f"device {device}: machine code of sm_{value.value}"
    assert told_lines() == [], f"said before the runtime was told of a V100: {told_lines()}"
    if not v100s:
        return
    p.current(v100s[0])
    assert client.library(p.api.cuLibraryLoadData, c.byref(c.c_void_p()), keep(CUBIN)) == 0
    for device in v100s:
        answers(device)
    lines = told_lines()
    # Beside a later card the line names the V100s; with V100s only it is what it always was.
    head = f"[volta-forever] {os.environ['MIXED_CLIENT']} is told compute capability {v100[0]}.{v100[1]}"
    if later:
        head += f" for GPU {', '.join(map(str, v100s))} "
    tail = ", as VF_CAPABILITY asks" if asked else ": its code starts there"
    assert len(lines) == 1 and lines[0].startswith(head) and lines[0].endswith(tail), \
        f"not one line that starts {head!r} and ends {tail!r}: {lines}"
    assert later or lines[0] == head + tail, lines
    for device in later:
        answers(device)
    assert told_lines() == lines, told_lines()


# Each by default and at VF_CAPABILITY=8.0, with CLIENT.
TOLD = {
    "told-later-only": ([86], told),
    "told-later-only-two": ([86, 89], told),
    "told-mixed": ([70, 86], told),
    "told-mixed-later-first": ([86, 70], told),
    "told-mixed-two": ([70, 86, 70], told),
    "told-mixed-turing": ([75, 70, 86], told),
    "told-v100-only": ([70, 70], told),
}


def child(proxy, mock, case):
    archs, run = {**CASES, **TOLD}[case]
    run(Process(proxy, mock, archs))


def run(proxy, mock, case, tmp, **settings):
    """Case `case` in a process of its own, with `settings` in its environment (None: not set)."""
    env = dict(os.environ, VF_REAL_LIBCUDA=mock, VF_PROXY_CACHE="0", VF_LOG=str(Path(tmp) / f"{case}.log"),
               VF_LOG_LEVEL="2")
    env.update(settings)
    env = {name: value for name, value in env.items() if value is not None}
    Path(env["VF_LOG"]).unlink(missing_ok=True)
    done = subprocess.run([sys.executable, __file__, proxy, mock, case], env=env, timeout=300,
                          capture_output=True, text=True)
    label = " ".join(f"{k}={v}" for k, v in settings.items() if k not in ("MIXED_OUT", "MIXED_CLIENT") and v)
    print(f"{'ok  ' if done.returncode == 0 else 'FAIL'}  {case} {label}".rstrip())
    if done.returncode != 0:
        print("      " + (done.stderr.strip().splitlines() or ["(nothing)"])[-1])
    return done.returncode == 0


def cache(proxy, mock, tmp, order, lazy):
    """Processes sharing one cache, in `order`: what each gives the driver, compared."""
    where = Path(tmp) / f"cache-{'-'.join(order)}-{lazy}"
    ok = True
    outputs = {}
    for case in order:
        out = where / f"out-{case}"
        out.mkdir(parents=True)
        outputs[case] = out
        ok &= run(proxy, mock, case, tmp, VF_PROXY_CACHE=str(where / "cache"), VF_LAZY=lazy, MIXED_OUT=str(out))
    both = [outputs[case] / "cubin-sm70" for case in ("mixed-later", "v100-only")]
    same = all(path.exists() for path in both) and both[0].read_bytes() == both[1].read_bytes()
    print(f"{'ok  ' if same else 'FAIL'}  cache {' then '.join(order)} VF_LAZY={lazy}: the V100's entry is the "
          "V100-only process's translation")
    return ok and same


if __name__ == "__main__":
    if len(sys.argv) == 4:
        child(*sys.argv[1:])
        sys.exit(0)
    proxy = sys.argv[1]
    with tempfile.TemporaryDirectory() as tmp:
        mock = str(Path(tmp) / "guard.so")
        subprocess.run(["cc", "-shared", "-fPIC", "-Wl,-Bsymbolic", "-o", mock,
                        Path(__file__).with_name("guard_mock_driver.c")], check=True)
        ok = True
        for case in CASES:
            for lazy in ("1", "0"):
                ok &= run(proxy, mock, case, tmp, VF_LAZY=lazy)
        # The V100's entries of the mixed process are what a V100-only process makes, without a cache.
        outs = {}
        for case in ("v100-only", "text-mixed", "mixed-later"):
            outs[case] = Path(tmp) / f"plain-{case}"
            outs[case].mkdir()
            ok &= run(proxy, mock, case, tmp, VF_LAZY="0", MIXED_OUT=str(outs[case]))
        for what, mixed_case in (("text-sm70", "text-mixed"), ("cubin-sm70", "mixed-later")):
            both = [outs[case] / what for case in ("v100-only", mixed_case)]
            same = all(path.exists() for path in both) and both[0].read_bytes() == both[1].read_bytes()
            print(f"{'ok  ' if same else 'FAIL'}  {what}: the V100's entry of the mixed process is the V100-only "
                  "process's image")
            ok &= same
        for lazy in ("1", "0"):
            ok &= cache(proxy, mock, tmp, ("v100-only", "later-only", "mixed-later"), lazy)
            ok &= cache(proxy, mock, tmp, ("mixed-later", "later-only", "v100-only"), lazy)
        client = Path(tmp) / "runtime" / "libcudart.so.13"
        client.parent.mkdir()
        subprocess.run(["cc", "-shared", "-fPIC", "-O0", "-o", str(client), "-x", "c", "-"], input=CLIENT, text=True,
                       check=True)
        for case in TOLD:
            for asked in (None, "8.0"):
                ok &= run(proxy, mock, case, tmp, VF_CAPABILITY=asked, MIXED_CLIENT=str(client))
        print("PASS mixed_gpus: a later card is given its own code and told its own capability, in a process with a "
              "V100 and without"
              if ok else "FAIL mixed_gpus")
        sys.exit(0 if ok else 1)
