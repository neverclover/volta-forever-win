# volta-forever on Windows x86_64

Native Windows port of [`nbald/volta-forever`](https://github.com/nbald/volta-forever) (`v0.1.6`) bringing a **native-grade CUDA 13 experience** to NVIDIA Volta (`sm_70`: Tesla V100, Titan V, Quadro GV100) on Windows under the R580 driver branch.

## Verified Frameworks & Benchmarks

Measured on **Windows x86_64 + 3 × Tesla V100-SXM2-16GB (Driver `582.78`, WDDM + TCC)**:

| Framework / Version | Native Requirement | Without VF (V100) | With VF (Windows) | Reference Accuracy | Throughput / Result |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **PyTorch `2.14.1+cu130`** (stock Windows wheel) | CUDA 13.0, cuDNN 9.24, `sm_75+` | Unsupported (`sm_70` dropped) | **PASS (23/23)** — cuBLAS/cuBLASLt, cuDNN, SDPA, cuFFT, cuSOLVER, cuSPARSE, CUDA Graphs, 3-GPU WDDM+TCC | Transformer block `max_diff=7.15e-07`, 3-GPU `5.82e-11` | **FP16 4096×4096 GEMM: 89.75 TFLOPS** (`1.53 ms/iter`), `exit=0` |
| **Official `llama.cpp b12843`** (`win-cuda-13.5-x64`) | CUDA 13.5, `ARCHS=750..1210` (no `sm_70`) | Fatal crash: `no kernel image` | **PASS** — Qwen2.5-0.5B Q4_K_M, FlashAttention ON, CUDA Graphs ON | Greedy 31/32 tokens exact vs CPU | `sm_75`: **pp512 = 9,952 tok/s**, **tg128 = 336 tok/s**<br>`sm_80` (`VF_CAPABILITY=8.0`, `cp.async`): **pp512 = 9,967 tok/s**, **tg128 = 316 tok/s** |
| **Triton `3.9.0`** (`triton-windows`) + **`torch.compile(inductor)`** | CUDA 13, `sm_75+`, JIT `cuda_utils.pyd` | `no kernel image` | **PASS** — Fused Softmax, FP16 `tl.dot`, BF16 RMSNorm, Inductor SwiGLU fwd+bwd | Softmax `7.45e-09`, FP16 GEMM `4.88e-04`, Inductor fwd `3.91e-03` / bwd `9.77e-04` | Warm 4-test suite `4.88s`, `exit=0` |
| **Transformers `5.24.1`** (`Qwen2.5-0.5B-Instruct`) | PyTorch `cu130`, pure `bfloat16` & `float16` + SDPA | No `cu130` / no native BF16 | **PASS** — Both pure BF16 (emulated) and FP16 (Tensor Core) | BF16 `logit_cos=0.999884`; FP16 `logit_cos=0.999990` (token-for-token vs CPU FP32) | BF16 `25.0 tok/s`; FP16 `30.8 tok/s`, `exit=0` |
| **CuPy `14.2.0`** (`cupy-cuda13x`, runtime `13020`) | CUDA 13.x (NVRTC, cuBLAS, cuFFT, cuSOLVER) | Missing CUDA 13 DLLs & `sm_70` | **PASS** — Standalone zero-prefix run | `matmul=6.29e-05`, `NVRTC=9.54e-07`, `fft2=5.27e-04`, `svd=3.93e-06` | `1.51s`, `exit=0` |
| **`bitsandbytes 0.50.2`** | CUDA 13.0 (`-rdc=true` cubins) | Cannot run | Pure `cuda130` fail-closed refused (`vf-sass` code relocations + `UBREV`); **`BNB_CUDA_VERSION=128` PASS** inside PyTorch `cu130` | `quantize_blockwise`, `Linear8bitLt`, `Linear4bit` (NF4), `AdamW8bit` all `finite=True` | `exit=0` with `BNB_CUDA_VERSION=128` |

## Requirements

- **OS**: Windows 10 / 11 / Server x86_64
- **GPU & Driver**: Tesla V100 / Titan V / Quadro GV100 (`sm_70`) with NVIDIA **R580** driver (e.g. `582.78`, WDDM or TCC mode)
- **CUDA 12.9 runtime DLLs**: Auto-detected if CUDA Toolkit 12.9 is installed (`CUDA_PATH`), or downloaded automatically via `vf fetch --all`
- **Building from source**:
  - Rust `>= 1.88` (`x86_64-pc-windows-msvc`, edition 2024)
  - Visual Studio 2022 Build Tools (`cl.exe`, `ml64.exe`, `link.exe`) + Windows SDK

## Build & Package

```powershell
# 1. Run unit tests, build all Release binaries, and generate 22 CUDA 13 -> 12.9 forwarding DLLs into dist\win\
powershell -ExecutionPolicy Bypass -File scripts\build-win.ps1

# (Optional) Match exports against a specific CUDA 13 DLL directory (e.g. PyTorch torch\lib):
powershell -ExecutionPolicy Bypass -File scripts\build-win.ps1 -Cuda13Bin ".venv\Lib\site-packages\torch\lib"

# 2. Package a distributable ZIP archive + SHA256 into dist\
powershell -ExecutionPolicy Bypass -File scripts\package-win.ps1
```

### Build Layout (`dist\win\`)

- `vf.exe` — Native Windows launcher (`vf <cmd>`, `vf shell`, `vf venv`, `vf fetch`, `vf doctor`, `vf deploy`)
- `vf_inject.dll` — Early DLL redirector (`ntdll!LdrLoadDll`), child-process inheritance (`CreateProcessW`), `nvcuda.dll` early preloader (for static PE imports like `cudnn` and Triton's `cuda_utils.pyd`), `ntdll!RtlExitUserProcess` safe teardown guard, and NVML/cuDNN hooks
- `nvcuda.dll` — CUDA Driver API proxy (722 exports, lazy Win64 initialization outside `DllMain`, `nvcuda64.dll` + `cuGetProcAddress` registration, PE64 caller classification, PTX lowering, `sm_75 -> sm_70` SASS translation, NTFS sparse cache)
- `nvJitLink_130_0.dll` — CUDA 13.5 → 12.9.2 `nvJitLink` adapter
- `forward\*.dll` — 22 Win64 PE + MASM (`ml64.exe`) CUDA 13 → 12.9 forwarding DLLs (`cublas64_13.dll`, `cublasLt64_13.dll`, `cufft64_12.dll`, `cufftw64_12.dll`, `curand64_10.dll`, `cusolver64_12.dll`, `cusolverMg64_12.dll`, `cusparse64_12.dll`, `npp*64_13.dll`, `nvjpeg64_13.dll`, `nvrtc64_130_0.dll`, `nvrtc-builtins64_135.dll`)
- `vf-translate.exe` — Offline fatbin/PTX/cubin inspection and translation tool
- `bin\` — Empty directory required by `cuda-pathfinder` / CuPy 14.x when deriving `CUDA_PATH\bin` from redirected `nvrtc64_130_0.dll`

## Usage

```powershell
# Add dist\win to PATH
$env:PATH = "$PWD\dist\win;$env:PATH"

# 1. Check GPUs, driver branch, WDDM/TCC mode, CUDA 12.9 DLLs, and VF layout
vf doctor

# 2. Run any unmodified CUDA 13 executable
vf llama-completion.exe -m model.gguf -p "Hello" -n 48 -ngl 99 -no-cnv

# 3. Override reported capability (e.g. Ampere sm_80 PTX path)
$env:VF_CAPABILITY = "8.0"
vf llama-bench.exe -m model.gguf -p 512 -n 128 -ngl 99 -fa 1

# 4. Interactive shell where all child processes automatically inherit VF
vf shell

# 5. Zero-prefix Python virtual environment (works in terminal, VS Code, PyCharm, Jupyter)
vf venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python -c "import torch; print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())"

# Disable later if needed:
vf venv --off .venv

# 6. Optional drop-in deployment (no process injection; copies proxy + forwarders into target directory)
vf deploy C:\path\to\app
```

## Windows Architecture Notes

1. **Windows `nvcuda.dll` → `nvcuda64.dll` Split**: On Windows, `C:\Windows\System32\nvcuda.dll` is a thin stub forwarding to `DriverStore\...\nvcuda64.dll`. `vf-proxy` indexes exports from both `nvcuda.dll` and `nvcuda64.dll` (plus `cuGetProcAddress` results) in `OWN_ENTRY` so CUDA Runtime (`cudart64_13.dll`) always routes through hooks.
2. **Transitive Static PE Imports**: DLLs such as `cudnn_engines_precompiled64_9.dll` and Triton's JIT-compiled `cuda_utils.pyd` statically import `nvcuda.dll`, bypassing `LdrLoadDll` hooks via internal `LdrpSnapModule`. `vf_inject.dll` preloads `dist\win\nvcuda.dll` ahead of user DLLs so Windows's `LdrpFindLoadedDllByName` binds all static imports to `vf-proxy`.
3. **Clean Process Teardown (`RtlExitUserProcess`)**: Dynamically loaded CUDA 12.9 libraries can detach before `torch_cuda.dll` static destructors run under `LdrShutdownProcess`. `vf_inject.dll` hooks `ntdll!RtlExitUserProcess` to switch forwarder dispatch slots to a safe no-op before DLL detach begins, guaranteeing clean `exit_code = 0`.
4. **Upstream Fail-Closed Semantics**: No kernel refusal is weakened on Windows. When an image requires an untranslatable instruction or unsupported code relocation (such as `libbitsandbytes_cuda130.dll`'s CUB `sm_75` code relocations and `UBREV`), VF refuses the kernel cleanly and reports the exact reason.

## Test Suites

```powershell
# Core Rust workspace unit tests (513 tests on Windows)
cargo test --workspace

# Physical V100 end-to-end driver / PTX / SASS / nvJitLink / cuBLAS test
vf python tests\win\e2e_v100.py

# Stock PyTorch cu130 (23 tests + FP16 GEMM TFLOPS benchmark)
.venv\Scripts\python tests\win\test_pytorch_v100.py

# Triton 3.9 + torch.compile(inductor)
.venv\Scripts\python tests\win\test_triton_inductor_v100.py

# HuggingFace Transformers Qwen2.5-0.5B BF16 & FP16
.venv\Scripts\python tests\win\test_transformers_v100.py

# CuPy 14.x (cupy-cuda13x)
.venv\Scripts\python tests\win\test_cupy_v100.py
```

## License & Attribution

This Windows port is built on top of [`nbald/volta-forever`](https://github.com/nbald/volta-forever) and preserves its licensing:
- **Apache License 2.0** ([LICENSE](LICENSE))
- **LGPL 2.1** for instruction tables derived from `denvdis` ([crates/vf-tables/LICENSE](crates/vf-tables/LICENSE))
- Third-party notices: [NOTICE](NOTICE)
