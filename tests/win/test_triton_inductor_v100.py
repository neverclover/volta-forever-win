"""Triton 3.9 + torch.compile (Inductor) verification suite on Windows Tesla V100."""
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

print(f"PyTorch: {torch.__version__}, Triton: {triton.__version__}, Cap: {torch.cuda.get_device_capability()}")
assert torch.cuda.is_available()


@triton.jit
def softmax_kernel(out_ptr, in_ptr, in_row_stride, out_row_stride, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(in_ptr + row * in_row_stride + cols, mask=mask, other=-float("inf"))
    x_max = tl.max(x, axis=0)
    num = tl.exp(x - x_max)
    den = tl.sum(num, axis=0)
    tl.store(out_ptr + row * out_row_stride + cols, num / den, mask=mask)


@triton.jit
def matmul_fp16_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptr + offs_m[:, None] * stride_am + (k + offs_k[None, :]) * stride_ak)
        b = tl.load(b_ptr + (k + offs_k[:, None]) * stride_bk + offs_n[None, :] * stride_bn)
        acc += tl.dot(a, b)
    tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, acc.to(tl.float16))


@triton.jit
def rmsnorm_kernel(x_ptr, w_ptr, y_ptr, stride, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / N
    rstd = 1.0 / tl.sqrt(mean_sq + eps)
    y = x * rstd * w
    tl.store(y_ptr + row * stride + cols, y.to(tl.bfloat16), mask=mask)


def test_triton_softmax():
    t0 = time.perf_counter()
    x = torch.randn(2048, 1024, device="cuda", dtype=torch.float32)
    out = torch.empty_like(x)
    softmax_kernel[(x.shape[0],)](out, x, x.stride(0), out.stride(0), x.shape[1], BLOCK=1024)
    torch.cuda.synchronize()
    ref = torch.softmax(x, dim=-1)
    diff = (out - ref).abs().max().item()
    assert diff < 1e-6, f"softmax diff {diff}"
    print(f"[PASS] Triton fused softmax (2048x1024 FP32): max_diff={diff:.2e} ({time.perf_counter()-t0:.2f}s)")


def test_triton_fp16_matmul():
    t0 = time.perf_counter()
    M, N, K = 512, 512, 512
    a = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.1
    b = torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.1
    c = torch.empty((M, N), device="cuda", dtype=torch.float16)
    BM, BN, BK = 64, 64, 32
    matmul_fp16_kernel[(M // BM, N // BN)](
        a, b, c, M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        BM=BM, BN=BN, BK=BK,
    )
    torch.cuda.synchronize()
    ref = (a.float() @ b.float()).half()
    diff = (c.float() - ref.float()).abs().max().item()
    assert diff < 1e-2, f"matmul diff {diff}"
    print(f"[PASS] Triton tl.dot FP16 GEMM (512x512x512): max_diff={diff:.2e} ({time.perf_counter()-t0:.2f}s)")


def test_triton_bf16_rmsnorm():
    t0 = time.perf_counter()
    x = torch.randn(256, 1024, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(1024, device="cuda", dtype=torch.bfloat16)
    y = torch.empty_like(x)
    rmsnorm_kernel[(256,)](x, w, y, x.stride(0), 1024, 1e-6, BLOCK=1024)
    torch.cuda.synchronize()
    xf, wf = x.float(), w.float()
    ref = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * wf).bfloat16()
    diff = (y.float() - ref.float()).abs().max().item()
    assert diff < 2e-2, f"rmsnorm diff {diff}"
    print(f"[PASS] Triton BF16 RMSNorm (256x1024): max_diff={diff:.2e} ({time.perf_counter()-t0:.2f}s)")


def test_torch_compile_inductor():
    t0 = time.perf_counter()

    class SwiGLUBlock(nn.Module):
        def __init__(self, d=512, h=1024):
            super().__init__()
            self.norm = nn.LayerNorm(d)
            self.w1 = nn.Linear(d, h)
            self.w2 = nn.Linear(d, h)
            self.w3 = nn.Linear(h, d)

        def forward(self, x):
            n = self.norm(x)
            return x + self.w3(F.silu(self.w1(n)) * self.w2(n))

    torch.manual_seed(0)
    eager = SwiGLUBlock().cuda().half()
    compiled = torch.compile(eager, backend="inductor")

    x1 = torch.randn(16, 128, 512, device="cuda", dtype=torch.float16, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    y_eager = eager(x1)
    y_eager.sum().backward()

    y_comp = compiled(x2)
    y_comp.sum().backward()
    torch.cuda.synchronize()

    fwd_diff = (y_eager.float() - y_comp.float()).abs().max().item()
    bwd_diff = (x1.grad.float() - x2.grad.float()).abs().max().item()
    assert fwd_diff < 5e-2, f"inductor fwd_diff={fwd_diff}"
    assert bwd_diff < 5e-2, f"inductor bwd_diff={bwd_diff}"
    print(f"[PASS] torch.compile(inductor) SwiGLU FP16 fwd+bwd: fwd_diff={fwd_diff:.2e}, bwd_diff={bwd_diff:.2e} ({time.perf_counter()-t0:.2f}s)")


if __name__ == "__main__":
    test_triton_softmax()
    test_triton_fp16_matmul()
    test_triton_bf16_rmsnorm()
    test_torch_compile_inductor()
    print("ALL TRITON + INDUCTOR TESTS PASSED")
