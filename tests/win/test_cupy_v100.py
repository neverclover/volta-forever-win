"""CuPy 14.2.0 (cupy-cuda13x) verification suite on Windows Tesla V100."""
import time
import numpy as np
import cupy as cp

t0 = time.perf_counter()
print(f"CuPy: {cp.__version__}, runtime: {cp.cuda.runtime.runtimeGetVersion()}, cap: {cp.cuda.Device(0).compute_capability}")

a = cp.random.randn(512, 512, dtype=cp.float32)
b = cp.random.randn(512, 512, dtype=cp.float32)
c = a @ b
d_mm = float(np.max(np.abs(cp.asnumpy(c) - (cp.asnumpy(a) @ cp.asnumpy(b)))))
assert d_mm < 1e-3, f"matmul diff {d_mm}"

kern = cp.RawKernel(
    r"""
    extern "C" __global__ void saxpy(float a, const float* x, const float* y, float* out, int n) {
        int i = blockDim.x * blockIdx.x + threadIdx.x;
        if (i < n) out[i] = a * x[i] + y[i];
    }
    """,
    "saxpy",
)
x = cp.random.randn(10000, dtype=cp.float32)
y = cp.random.randn(10000, dtype=cp.float32)
out = cp.empty_like(x)
kern((40,), (256,), (np.float32(2.5), x, y, out, 10000))
d_rk = float(np.max(np.abs(cp.asnumpy(out) - (2.5 * cp.asnumpy(x) + cp.asnumpy(y)))))
assert d_rk < 1e-5, f"rawkernel diff {d_rk}"

f = cp.fft.fft2(a)
d_fft = float(np.max(np.abs(cp.asnumpy(f) - np.fft.fft2(cp.asnumpy(a)))))
assert d_fft < 1e-2, f"fft2 diff {d_fft}"

u, s, vh = cp.linalg.svd(a[:64, :64])
d_svd = float(np.max(np.abs(cp.asnumpy(u @ cp.diag(s) @ vh) - cp.asnumpy(a[:64, :64]))))
assert d_svd < 1e-4, f"svd diff {d_svd}"

print(f"[PASS] CuPy 14.2.0 (cu13x): matmul={d_mm:.2e}, NVRTC={d_rk:.2e}, fft2={d_fft:.2e}, svd={d_svd:.2e} ({time.perf_counter()-t0:.2f}s)")
