"""Comprehensive PyTorch 2.14.1+cu130 on Windows Tesla V100 vs CPU validation suite."""
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

print(f"PyTorch: {torch.__version__}  CUDA: {torch.version.cuda}  cuDNN: {torch.backends.cudnn.version()}")
print(f"CUDA available: {torch.cuda.is_available()}  Devices: {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    print(f"  cuda:{i} = {torch.cuda.get_device_name(i)}  reported_cc={torch.cuda.get_device_capability(i)}")

results = []

def check(name, fn, atol=1e-3, rtol=1e-3):
    t0 = time.perf_counter()
    try:
        gpu_out, cpu_out = fn()
        torch.cuda.synchronize()
        if isinstance(gpu_out, (list, tuple)):
            max_diff = max((g.detach().float().cpu() - c.detach().float().cpu()).abs().max().item()
                           for g, c in zip(gpu_out, cpu_out))
            ok = all(torch.allclose(g.detach().float().cpu(), c.detach().float().cpu(), atol=atol, rtol=rtol)
                     for g, c in zip(gpu_out, cpu_out))
        else:
            diff = (gpu_out.detach().float().cpu() - cpu_out.detach().float().cpu()).abs()
            max_diff = diff.max().item()
            ok = torch.allclose(gpu_out.detach().float().cpu(), cpu_out.detach().float().cpu(), atol=atol, rtol=rtol)
        dt = (time.perf_counter() - t0) * 1000
        status = "PASS" if ok else "DIFF"
        print(f"  [{status}] {name:<42} max_diff={max_diff:.2e}  ({dt:.1f} ms)")
        results.append((name, ok, f"max_diff={max_diff:.2e}"))
    except Exception as e:
        dt = (time.perf_counter() - t0) * 1000
        print(f"  [FAIL] {name:<42} {type(e).__name__}: {e}  ({dt:.1f} ms)")
        results.append((name, False, f"{type(e).__name__}: {e}"))

print("\n--- 1. cuBLAS / cuBLASLt GEMM (FP32 / FP16 / BF16 / Batched) ---")
def test_gemm(dtype):
    a_cpu = torch.randn(256, 512, dtype=dtype)
    b_cpu = torch.randn(512, 128, dtype=dtype)
    return (a_cpu.cuda() @ b_cpu.cuda()), (a_cpu.float() @ b_cpu.float())

check("GEMM FP32 (256x512 @ 512x128)", lambda: test_gemm(torch.float32), atol=1e-3, rtol=1e-3)
check("GEMM FP16 (256x512 @ 512x128)", lambda: test_gemm(torch.float16), atol=5e-2, rtol=2e-2)
check("GEMM BF16 (256x512 @ 512x128)", lambda: test_gemm(torch.bfloat16), atol=2e-1, rtol=5e-2)

def test_bmm():
    a = torch.randn(8, 64, 128)
    b = torch.randn(8, 128, 32)
    return torch.bmm(a.cuda(), b.cuda()), torch.bmm(a, b)
check("Batched GEMM FP32 (8x64x128)", test_bmm, atol=1e-3, rtol=1e-3)

print("\n--- 2. Elementwise, Reductions, Norms, Activations ---")
def test_activations():
    x = torch.randn(64, 256)
    g = lambda t: F.silu(t) + F.gelu(t) + torch.tanh(t) + F.softmax(t, dim=-1)
    return g(x.cuda()), g(x)
check("SiLU + GELU + Tanh + Softmax", test_activations, atol=1e-4, rtol=1e-4)

def test_layernorm():
    x = torch.randn(16, 64, 256)
    w = torch.randn(256)
    b = torch.randn(256)
    return F.layer_norm(x.cuda(), (256,), w.cuda(), b.cuda()), F.layer_norm(x, (256,), w, b)
check("LayerNorm FP32", test_layernorm, atol=1e-4, rtol=1e-4)

def test_sort_topk():
    x = torch.randn(32, 1024)
    vg, _ = torch.topk(x.cuda(), 16, dim=-1)
    vc, _ = torch.topk(x, 16, dim=-1)
    return vg, vc
check("TopK (32x1024, k=16)", test_sort_topk, atol=1e-6, rtol=1e-6)

print("\n--- 3. VF_FIT stress ops (avg_pool2d / interpolate / unfold) ---")
def test_avgpool(dtype):
    x = torch.randn(4, 16, 32, 32, dtype=dtype)
    return F.avg_pool2d(x.cuda(), 3, stride=2, padding=1), F.avg_pool2d(x, 3, stride=2, padding=1)
check("avg_pool2d FP32", lambda: test_avgpool(torch.float32), atol=1e-5, rtol=1e-5)
check("avg_pool2d FP64", lambda: test_avgpool(torch.float64), atol=1e-10, rtol=1e-10)

def test_interp(dtype):
    x = torch.randn(4, 16, 24, 24, dtype=dtype)
    return (F.interpolate(x.cuda(), size=(48, 48), mode="bilinear", align_corners=False),
            F.interpolate(x, size=(48, 48), mode="bilinear", align_corners=False))
check("interpolate bilinear FP32", lambda: test_interp(torch.float32), atol=1e-5, rtol=1e-5)
check("interpolate bilinear FP64", lambda: test_interp(torch.float64), atol=1e-10, rtol=1e-10)

def test_unfold():
    x = torch.randn(4, 16, 32, 32)
    return F.unfold(x.cuda(), kernel_size=3, padding=1), F.unfold(x, kernel_size=3, padding=1)
check("unfold FP32", test_unfold, atol=1e-5, rtol=1e-5)

print("\n--- 4. cuDNN (Conv2d / BatchNorm / MaxPool / Backward) ---")
def test_conv2d(dtype):
    x = torch.randn(4, 16, 32, 32, dtype=dtype)
    w = torch.randn(32, 16, 3, 3, dtype=dtype)
    b = torch.randn(32, dtype=dtype)
    return (F.conv2d(x.cuda(), w.cuda(), b.cuda(), padding=1),
            F.conv2d(x.float(), w.float(), b.float(), padding=1))
check("cuDNN Conv2d FP32", lambda: test_conv2d(torch.float32), atol=2e-3, rtol=2e-3)
check("cuDNN Conv2d FP16", lambda: test_conv2d(torch.float16), atol=5e-2, rtol=5e-2)

print("\n--- 5. Scaled Dot-Product Attention (Forward + Backward) ---")
def test_sdpa(dtype):
    q = torch.randn(2, 4, 64, 64, dtype=dtype, requires_grad=True)
    k = torch.randn(2, 4, 64, 64, dtype=dtype, requires_grad=True)
    v = torch.randn(2, 4, 64, 64, dtype=dtype, requires_grad=True)
    out_cpu = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True)
    out_cpu.sum().backward()
    qg, kg, vg = q.detach().cuda().requires_grad_(True), k.detach().cuda().requires_grad_(True), v.detach().cuda().requires_grad_(True)
    out_gpu = F.scaled_dot_product_attention(qg, kg, vg, is_causal=True)
    out_gpu.sum().backward()
    return (out_gpu, qg.grad, kg.grad, vg.grad), (out_cpu, q.grad, k.grad, v.grad)
check("SDPA Causal FP32 fwd+bwd", lambda: test_sdpa(torch.float32), atol=2e-3, rtol=2e-3)
check("SDPA Causal FP16 fwd+bwd", lambda: test_sdpa(torch.float16), atol=5e-2, rtol=5e-2)

print("\n--- 6. cuFFT / cuSOLVER / cuSPARSE ---")
def test_fft():
    x = torch.randn(16, 128)
    return torch.fft.rfft(x.cuda()).abs(), torch.fft.rfft(x).abs()
check("cuFFT rfft (16x128)", test_fft, atol=1e-4, rtol=1e-4)

def test_svd():
    x = torch.randn(64, 32)
    _, sg, _ = torch.linalg.svd(x.cuda(), full_matrices=False)
    _, sc, _ = torch.linalg.svd(x, full_matrices=False)
    return sg, sc
check("cuSOLVER linalg.svd (64x32)", test_svd, atol=1e-3, rtol=1e-3)

def test_cholesky():
    a = torch.randn(64, 64)
    spd = a @ a.T + torch.eye(64) * 10.0
    return torch.linalg.cholesky(spd.cuda()), torch.linalg.cholesky(spd)
check("cuSOLVER linalg.cholesky (64x64)", test_cholesky, atol=1e-3, rtol=1e-3)

def test_sparse():
    dense = torch.randn(64, 64)
    dense[dense.abs() < 1.0] = 0
    sp = dense.to_sparse_csr()
    rhs = torch.randn(64, 32)
    return torch.sparse.mm(sp.cuda(), rhs.cuda()), torch.sparse.mm(sp, rhs)
check("cuSPARSE CSR mm (64x64 @ 64x32)", test_sparse, atol=1e-3, rtol=1e-3)

print("\n--- 7. Full Transformer Block (fwd + bwd + AdamW) & CUDA Graph ---")
def test_transformer():
    torch.manual_seed(0)
    layer_cpu = nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=256, dropout=0.0, batch_first=True)
    layer_gpu = nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=256, dropout=0.0, batch_first=True).cuda()
    layer_gpu.load_state_dict(layer_cpu.state_dict())
    x_cpu = torch.randn(4, 32, 128, requires_grad=True)
    x_gpu = x_cpu.detach().cuda().requires_grad_(True)
    y_cpu = layer_cpu(x_cpu)
    y_cpu.pow(2).mean().backward()
    y_gpu = layer_gpu(x_gpu)
    y_gpu.pow(2).mean().backward()
    return (y_gpu, x_gpu.grad), (y_cpu, x_cpu.grad)
check("TransformerEncoderLayer fwd+bwd", test_transformer, atol=2e-3, rtol=2e-3)

def test_cuda_graph():
    x = torch.randn(256, 256, device="cuda")
    w = torch.randn(256, 256, device="cuda")
    expected = F.relu(x.cpu() @ w.cpu())
    # Warmup
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            y = F.relu(x @ w)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_y = F.relu(x @ w)
    g.replay()
    torch.cuda.synchronize()
    return static_y, expected
check("CUDA Graph capture & replay", test_cuda_graph, atol=1e-3, rtol=1e-3)

print("\n--- 8. Multi-GPU (All 3 V100s: WDDM + TCC) ---")
def test_multi_gpu():
    n = torch.cuda.device_count()
    x0 = torch.randn(128, 128)
    cur = x0.to("cuda:0")
    ref = x0.clone()
    for d in range(n):
        cur = cur.to(f"cuda:{d}")
        cur = cur @ cur.T * 0.01
        ref = ref @ ref.T * 0.01
    return cur, ref
check(f"Multi-GPU chain ({torch.cuda.device_count()} V100s WDDM+TCC)", test_multi_gpu, atol=1e-3, rtol=1e-3)

print("\n--- 9. FP16 Tensor Core GEMM Throughput Benchmark (4096x4096 on V100) ---")
a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
b = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
for _ in range(5):
    _ = a @ b
torch.cuda.synchronize()
t0 = time.perf_counter()
iters = 20
for _ in range(iters):
    _ = a @ b
torch.cuda.synchronize()
elapsed = time.perf_counter() - t0
tflops = (2.0 * 4096**3 * iters) / elapsed / 1e12
print(f"  V100 FP16 4096x4096 GEMM: {tflops:.2f} TFLOPS ({elapsed/iters*1000:.2f} ms/iter)")

passed = sum(1 for _, ok, _ in results if ok)
failed = [(n, m) for n, ok, m in results if not ok]
print(f"\n=== SUMMARY: {passed}/{len(results)} passed ===")
if failed:
    for n, m in failed:
        print(f"  FAILED: {n}: {m}")
    raise SystemExit(1)
