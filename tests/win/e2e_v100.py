"""Full-stack Windows V100 end-to-end verification for volta-forever.

Validates:
1. nvcuda.dll redirection (bare name, LOAD_LIBRARY_SEARCH_SYSTEM32, absolute path)
2. NVML compute capability spoofing (7.0 -> 7.5)
3. PTX 9.0 + sm_75 + tanh.approx.f32 lowering & execution on physical V100
4. CUDA 13.5 stripped sm_75 SASS cubin translation & loading on physical V100
5. nvJitLink_130_0.dll (-arch=sm_80, -Ofc=1, PTX 9.0 -> sm_70 cubin -> live V100 execution)
6. cublas64_13.dll -> cublas64_12.dll forwarding via Win64 MASM trampoline (14-arg SGEMM on V100!)
"""
import ctypes, math, os, sys

k32 = ctypes.WinDLL("kernel32.dll")
k32.LoadLibraryExW.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p, ctypes.c_uint32]
k32.LoadLibraryExW.restype = ctypes.c_void_p
k32.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
k32.GetModuleFileNameW.restype = ctypes.c_uint32

def mod_path(handle):
    buf = ctypes.create_unicode_buffer(1024)
    k32.GetModuleFileNameW(handle, buf, 1024)
    return buf.value

print("=== [1] nvcuda.dll redirection ===")
cu = ctypes.WinDLL("nvcuda.dll")
p1 = mod_path(cu._handle)
assert "dist\\win\\nvcuda.dll" in p1.lower(), f"bare nvcuda not redirected: {p1}"
h_sys = k32.LoadLibraryExW("nvcuda.dll", None, 0x00000800) # LOAD_LIBRARY_SEARCH_SYSTEM32
assert "dist\\win\\nvcuda.dll" in mod_path(h_sys).lower(), "SEARCH_SYSTEM32 not redirected"
cu.volta_forever_version.restype = ctypes.c_char_p
print("  OK: nvcuda.dll ->", p1, "version =", cu.volta_forever_version().decode())

assert cu.cuInit(0) == 0
dev = ctypes.c_int()
assert cu.cuDeviceGet(ctypes.byref(dev), 0) == 0
maj, minv = ctypes.c_int(), ctypes.c_int()
assert cu.cuDeviceComputeCapability(ctypes.byref(maj), ctypes.byref(minv), dev) == 0
assert (maj.value, minv.value) == (7, 5), f"expected 7.5, got {maj.value}.{minv.value}"
ctx = ctypes.c_void_p()
assert cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0

print("=== [2] NVML spoofing ===")
nvml = ctypes.WinDLL("nvml.dll")
assert nvml.nvmlInit_v2() == 0
ndev = ctypes.c_void_p()
assert nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(ndev)) == 0
nmaj, nmin = ctypes.c_int(), ctypes.c_int()
assert nvml.nvmlDeviceGetCudaComputeCapability(ndev, ctypes.byref(nmaj), ctypes.byref(nmin)) == 0
assert (nmaj.value, nmin.value) == (7, 5), f"NVML expected 7.5, got {nmaj.value}.{nmin.value}"
nvml.nvmlShutdown()
print(f"  OK: nvmlDeviceGetCudaComputeCapability -> {nmaj.value}.{nmin.value}")

print("=== [3] PTX 9.0 sm_75 tanh.approx.f32 on V100 ===")
ptx_tanh = b""".version 9.0
.target sm_75
.address_size 64
.visible .entry vf_win_tanh(.param .u64 out_ptr, .param .f32 x_val) {
    .reg .f32 %f<3>; .reg .b64 %rd<2>;
    ld.param.u64 %rd1, [out_ptr];
    ld.param.f32 %f1, [x_val];
    tanh.approx.f32 %f2, %f1;
    st.global.f32 [%rd1], %f2;
    ret;
}
\0"""
mod = ctypes.c_void_p()
assert cu.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(ptx_tanh)) == 0
fn = ctypes.c_void_p()
assert cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"vf_win_tanh") == 0
d_out = ctypes.c_uint64()
assert cu.cuMemAlloc_v2(ctypes.byref(d_out), ctypes.c_size_t(4)) == 0
x = ctypes.c_float(0.75)
params = (ctypes.c_void_p * 2)(ctypes.addressof(d_out), ctypes.addressof(x))
assert cu.cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, None, params, None) == 0
assert cu.cuCtxSynchronize() == 0
h_out = ctypes.c_float()
assert cu.cuMemcpyDtoH_v2(ctypes.byref(h_out), d_out, ctypes.c_size_t(4)) == 0
assert abs(h_out.value - math.tanh(0.75)) < 1e-4
print(f"  OK: tanh(0.75) = {h_out.value:.7f} (diff {abs(h_out.value - math.tanh(0.75)):.2e})")
cu.cuModuleUnload(mod)

print("=== [4] CUDA 13.5 stripped sm_75 SASS cubin on V100 ===")
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
cubin_path = os.path.join(repo_root, "tests", "kernels", "k_basic.135.sm75.cubin")
with open(cubin_path, "rb") as f:
    cubin = f.read()
mod_sass = ctypes.c_void_p()
buf_sass = ctypes.create_string_buffer(cubin, len(cubin))
assert cu.cuModuleLoadData(ctypes.byref(mod_sass), buf_sass) == 0
cu.cuModuleUnload(mod_sass)
print("  OK: CUDA 13.5 sm_75 cubin translated & loaded on V100")

print("=== [5] nvJitLink_130_0.dll (-arch=sm_80, PTX 9.0 -> sm_70 cubin -> V100 run) ===")
jl = ctypes.WinDLL("nvJitLink_130_0.dll")
print("  nvJitLink_130_0.dll ->", mod_path(jl._handle))
assert "dist\\win\\nvjitlink_130_0.dll" in mod_path(jl._handle).lower()
jmaj, jmin = ctypes.c_uint(), ctypes.c_uint()
assert jl.nvJitLinkVersion(ctypes.byref(jmaj), ctypes.byref(jmin)) == 0
assert (jmaj.value, jmin.value) == (13, 5), f"unexpected nvJitLinkVersion: {jmaj.value}.{jmin.value}"

opts = (ctypes.c_char_p * 2)(b"-arch=sm_80", b"-Ofc=1")
jh = ctypes.c_void_p()
assert jl.nvJitLinkCreate(ctypes.byref(jh), 2, opts) == 0
ptx_add = b""".version 9.0
.target sm_80
.address_size 64
.visible .entry vf_jit_add(.param .u64 out_ptr, .param .f32 a, .param .f32 b) {
    .reg .f32 %f<4>; .reg .b64 %rd<2>;
    ld.param.u64 %rd1, [out_ptr];
    ld.param.f32 %f1, [a];
    ld.param.f32 %f2, [b];
    add.f32 %f3, %f1, %f2;
    st.global.f32 [%rd1], %f3;
    ret;
}
"""
NVJITLINK_INPUT_PTX = 2
assert jl.nvJitLinkAddData(jh, NVJITLINK_INPUT_PTX, ctypes.c_char_p(ptx_add), ctypes.c_size_t(len(ptx_add)), b"add.ptx") == 0
assert jl.nvJitLinkComplete(jh) == 0
csize = ctypes.c_size_t()
assert jl.nvJitLinkGetLinkedCubinSize(jh, ctypes.byref(csize)) == 0
cbuf = ctypes.create_string_buffer(csize.value)
assert jl.nvJitLinkGetLinkedCubin(jh, cbuf) == 0
assert jl.nvJitLinkDestroy(ctypes.byref(jh)) == 0

mod_jl = ctypes.c_void_p()
assert cu.cuModuleLoadData(ctypes.byref(mod_jl), cbuf) == 0
fn_jl = ctypes.c_void_p()
assert cu.cuModuleGetFunction(ctypes.byref(fn_jl), mod_jl, b"vf_jit_add") == 0
a, b = ctypes.c_float(19.5), ctypes.c_float(22.5)
params2 = (ctypes.c_void_p * 3)(ctypes.addressof(d_out), ctypes.addressof(a), ctypes.addressof(b))
assert cu.cuLaunchKernel(fn_jl, 1, 1, 1, 1, 1, 1, 0, None, params2, None) == 0
assert cu.cuCtxSynchronize() == 0
assert cu.cuMemcpyDtoH_v2(ctypes.byref(h_out), d_out, ctypes.c_size_t(4)) == 0
assert abs(h_out.value - 42.0) < 1e-5, f"expected 42.0, got {h_out.value}"
cu.cuModuleUnload(mod_jl)
print(f"  OK: nvJitLink 13.5 -> 12.9 sm_70 cubin ({csize.value} bytes) computed 19.5 + 22.5 = {h_out.value}")

print("=== [6] cublas64_13.dll -> cublas64_12.dll (14-arg SGEMM via Win64 MASM trampoline!) ===")
cublas = ctypes.WinDLL("cublas64_13.dll")
print("  cublas64_13.dll ->", mod_path(cublas._handle))
assert "dist\\win\\forward\\cublas64_13.dll" in mod_path(cublas._handle).lower()
bh = ctypes.c_void_p()
rc = cublas.cublasCreate_v2(ctypes.byref(bh))
assert rc == 0, f"cublasCreate_v2 failed: {rc}"

# 2x2 column-major SGEMM: C = 1.0 * A * B + 0.0 * C
# A = [[1, 2], [3, 4]] (col-major: [1, 3, 2, 4])
# B = [[5, 6], [7, 8]] (col-major: [5, 7, 6, 8])
# A*B = [[19, 22], [43, 50]] (col-major: [19, 43, 22, 50])
hA = (ctypes.c_float * 4)(1.0, 3.0, 2.0, 4.0)
hB = (ctypes.c_float * 4)(5.0, 7.0, 6.0, 8.0)
hC = (ctypes.c_float * 4)(0.0, 0.0, 0.0, 0.0)
dA, dB, dC = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64()
assert cu.cuMemAlloc_v2(ctypes.byref(dA), 16) == 0
assert cu.cuMemAlloc_v2(ctypes.byref(dB), 16) == 0
assert cu.cuMemAlloc_v2(ctypes.byref(dC), 16) == 0
assert cu.cuMemcpyHtoD_v2(dA, hA, 16) == 0
assert cu.cuMemcpyHtoD_v2(dB, hB, 16) == 0

alpha = ctypes.c_float(1.0)
beta = ctypes.c_float(0.0)
cublas.cublasSgemm_v2.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_uint64, ctypes.c_int,
    ctypes.c_uint64, ctypes.c_int,
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_uint64, ctypes.c_int,
]
cublas.cublasSgemm_v2.restype = ctypes.c_int
rc = cublas.cublasSgemm_v2(bh, 0, 0, 2, 2, 2, ctypes.byref(alpha), dA, 2, dB, 2, ctypes.byref(beta), dC, 2)
assert rc == 0, f"cublasSgemm_v2 failed: {rc}"
assert cu.cuCtxSynchronize() == 0
assert cu.cuMemcpyDtoH_v2(hC, dC, 16) == 0
got = [hC[i] for i in range(4)]
expected = [19.0, 43.0, 22.0, 50.0]
assert all(abs(g - e) < 1e-4 for g, e in zip(got, expected)), f"SGEMM mismatch: {got} != {expected}"
print(f"  OK: cublas64_13 SGEMM 2x2 on V100 = {got} (exact match!)")

assert cublas.cublasDestroy_v2(bh) == 0
cu.cuMemFree_v2(dA); cu.cuMemFree_v2(dB); cu.cuMemFree_v2(dC); cu.cuMemFree_v2(d_out)
cu.cuCtxDestroy_v2(ctx)
print("\n=== ALL 6 FULL-STACK WINDOWS V100 E2E CHECKS PASSED! ===")
