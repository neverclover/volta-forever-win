# volta-forever on Windows x86_64

Native Windows port of [`nbald/volta-forever`](https://github.com/nbald/volta-forever) (`v0.1.6`) enhanced with **Phase II universal `sm_70` physical-limit optimizations**, bringing full-precision CUDA 13 acceleration (`FP16 / BF16 / FP8 / INT8 / 4-bit NF4 / W4A4 / Blackwell NVFP4`) and **previously impossible attention mechanisms** (`SageAttention`, compiled CUDA C++ pure-INT8 attention) to NVIDIA Volta (`sm_70`: Tesla V100, Titan V, Quadro GV100) on Windows under the R580 driver branch.

## Verified Production Workloads & Frameworks

Measured on **Windows x86_64 + 3 × Tesla V100-SXM2-16GB (Driver `582.78`, WDDM + TCC)**:

| Framework / Production Workload | Native Requirement | Without VF (V100) | With VF (Windows Phase II + CUDA 13) | Reference Accuracy | Throughput / Speedup |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ComfyUI Krea 2 FP8** (`1080×1920`, 10 steps) | CUDA 13, `sm_89+` FP8 `_scaled_mm_v2`, `sm_80+` SageAttn | FP8 falls back to 25 GB dequant (`17.57 s/it`, `268.3s`); native `cu126` ceiling `7.21 s/it` (`80.9s`) | **PASS** — `--supports-fp8-compute --fast fp8_matrix_mult --use-sage-attention` | `FP8 cos=0.99930`, crisp zero-artifact output | **`4.46 s/it`** (`44s` KSampler, `50.04s` E2E) — **`5.36×` vs legacy FP8**, **`+61.6%` vs native CUDA 12.6** |
| **ComfyUI Anima Pure BF16** (`1024×1024`, 20 steps) | Native BF16 TC + `torch.compile(inductor)` + SageAttn | No hardware BF16 TC; xFormers `1.23 it/s` (`16s`) | **PASS** — `--bf16-unet` + SageAttention + `TorchCompileModel(inductor)` | `BF16 cos >= 0.99999` | **`1.63 it/s`** (`12s` KSampler, `15.29s` E2E, **`+32.5%`**) |
| **ComfyUI MiniMax-H3 Audio-Video** (`512×288×13f`) | CUDA 13 DiT + fused kernels | Baseline `2.45 s/it` | **PASS** — Fused `rms_adaln` (`7.63×`) + BF16/INT8 TC | Verified E2E | **`1.94 s/it`** steady-state (**`+26.3%`**) |
| **Attention Optimizations** (`SageAttention` & `comfy_kitchen.int8_attention`) | `sm_80+` (SageAttn) / `sm_75+` (CK INT8 Attn) | Impossible on native `sm_70` | **PASS** — Triton 3.9 zero-spill TC + `vf-sass` IMMA lowering | `SageAttn cos=0.999913` | **SageAttn `40.25 TF` (`1.65×` vs xFormers `24.33 TF`)** · **CK INT8 Attn `29.74 TF`** |
| **PyTorch `2.14.1+cu130`** (stock Windows wheel) | CUDA 13.0, cuDNN 9.24, `sm_75+` / `sm_89+` FP8 | Unsupported (`sm_70` dropped) | **PASS** — cuBLAS/cuBLASLt, cuDNN, SDPA, `aten::_scaled_mm_v2` FP8, BF16 TC, CUDA Graphs, 3-GPU | FP8 `cos=0.99930`; Transformer `7.15e-07` | **FP16 `89.75 TF`**, **FP8 `84.72 TF`**, **BF16 `81.10 TF`**, **BF16 Decode `819.5 GB/s`** (91.1% HBM2), **INT8 Decode `728.1 GB/s` (`6.09×`)** |
| **`bitsandbytes 0.50.2 cu130`** (stock CUDA 13 wheel) | CUDA 13.0 (`0006.sm_75.cubin`, `-rdc=true`, `CALL.ABS` + `UBREV`) | Cannot run on `sm_70` | **PASS (`206 / 206` cubins 100% translated)** — zero patches | `NF4+BF16 cos=0.9959`, `AdamW8bit finite=True` | **4-bit NF4 `81.27 TF`** (`M=1` `0.106 ms`), **NF4+BF16 `62.36 TF`**, **AdamW8bit `1.76 ms`** |
| **Triton `3.9.0`** (`triton-windows`) + **`torch.compile(inductor)`** | CUDA 13, `sm_75+`, JIT `cuda_utils.pyd` | `no kernel image` (or `2.80 TF` scalar fallback) | **PASS** — `VF_TRITON_TC=1` zero-spill 5-Shuffle TC + `VF_TORCH_BF16_INDUCTOR=1` | INT8 **`max_abs_err = 0`** (incl. `-128×-128`) | **FP16 `36.94 TF` (`13.19×`)**, **INT8 `45.76 TOPS`**, **BF16 `18.91 TF`** |
| **Cross-Gen Quantization** (`comfy_kitchen` W4A4 / Blackwell `sm_100`) | `sm_80+` / `sm_100` | Impossible on `sm_70` | **PASS** — ConvRot W4A4, Fused `rms_adaln`, `NVFP4`, `MXFP8` | `rms_adaln cos=1.0`, `NVFP4 0.9955`, `MXFP8 0.9996` | **W4A4 `39.22 TOPS`**, **`rms_adaln 7.63×`** (`0.405 ms`) |
| **Official `llama.cpp b12843`** (`win-cuda-13.5-x64`) | CUDA 13.5, `ARCHS=750..1210` (no `sm_70`) | Fatal crash: `no kernel image` | **PASS** — Qwen2.5-0.5B Q4_K_M, FlashAttention ON, CUDA Graphs ON | Greedy 31/32 tokens exact vs CPU | `sm_75`: **pp512 = 9,952 tok/s**, **tg128 = 336 tok/s**; `sm_80`: **pp512 = 9,967 tok/s** |
| **Transformers `5.24.1`** & **CuPy `14.2.0`** (`cupy-cuda13x`) | PyTorch `cu130` / CUDA 13.x NVRTC | Missing CUDA 13 DLLs & `sm_70` | **PASS** — Standalone zero-prefix run | BF16 `logit_cos=0.999884`; CuPy `6.29e-05` | Clean `exit=0` |

## Requirements

- **OS**: Windows 10 / 11 / Server x86_64
- **GPU & Driver**: Tesla V100 / Titan V / Quadro GV100 (`sm_70`) with NVIDIA **R580** driver (e.g. `582.78`, WDDM or TCC mode)
- **CUDA 12.9 runtime DLLs**: Auto-detected if CUDA Toolkit 12.9 is installed (`CUDA_PATH`), or downloaded automatically via `vf fetch --all`
- **Building from source**:
  - Rust `>= 1.88` (`x86_64-pc-windows-msvc`, edition 2024)
  - Visual Studio 2022 Build Tools (`cl.exe`, `ml64.exe`, `link.exe`) + Windows SDK
  - CUDA Toolkit 12.9 (`nvcc`) for compiling `vf_cublas_bf16.dll` (`scripts\build-bf16-kernels.ps1`)

## Build & Package

```powershell
# 1. Build BF16/FP8/INT8 single-pass Tensor Core & Decode GEMV kernels into dist\win\forward\vf_cublas_bf16.dll
powershell -ExecutionPolicy Bypass -File scripts\build-bf16-kernels.ps1

# 2. Run unit tests, build all Release binaries, and generate 22 CUDA 13 -> 12.9 forwarding DLLs into dist\win\
powershell -ExecutionPolicy Bypass -File scripts\build-win.ps1

# 3. Package a clean distributable ZIP archive + SHA256 into dist\
powershell -ExecutionPolicy Bypass -File scripts\package-win.ps1 -Tag "0.1.6-win.2"
```

### Build Layout (`dist\win\`)

- `vf.exe` — Native Windows launcher (`vf <cmd>`, `vf shell`, `vf venv`, `vf fetch`, `vf doctor`, `vf deploy`), automatically injecting `python\` into `PYTHONPATH` unless `VF_SAFE=1`
- `vf_inject.dll` — Early DLL redirector (`ntdll!LdrLoadDll`), child-process inheritance (`CreateProcessW`), `nvcuda.dll` early preloader, `ntdll!RtlExitUserProcess` safe teardown guard, and NVML/cuDNN hooks
- `nvcuda.dll` — CUDA Driver API proxy (722 exports, lazy Win64 init outside `DllMain`, `nvcuda64.dll` + `cuGetProcAddress` arity-safe dispatch, PTX lowering with Triton 3.9 zero-spill TC, 8-thread parallel `sm_75/80/86 -> sm_70` SASS translation with `CALL.ABS`/`SHT_RELA`/`UFLO`/`UBREV`, NTFS sparse cache)
- `nvJitLink_130_0.dll` — CUDA 13.5 → 12.9.2 `nvJitLink` adapter
- `forward\*.dll` — 22 Win64 PE + MASM (`ml64.exe`) CUDA 13 → 12.9 forwarding DLLs plus `vf_cublas_bf16.dll` (fused FP8 `_scaled_mm_v2`, BF16/INT8 TC, `MLP=4` Decode GEMV)
- `python\` — Zero-code-edit Python hooks (`sitecustomize.py`, `volta_forever_torch.py`, `volta_forever_triton.py`, `volta_forever_triton_client.py`, `volta_forever_triton_helper.py`) bridging PyTorch 2.14 `aten::_scaled_mm_v2`, `torch.compile(inductor)` BF16, and Triton 3.9 `sm_80` TC
- `vf-translate.exe` — Offline fatbin/PTX/cubin inspection and translation tool
- `bin\` — Empty directory required by `cuda-pathfinder` / CuPy 14.x

## Opt-In Extreme Acceleration Flags & Safety Gate

| Environment Variable | Effect | Default |
|---|---|---|
| `VF_CUBLAS_BF16_TC_FAST=1` | Enables single-pass BF16 Tensor Core (`81.10 TF`) & `MLP=4` BF16 Decode GEMV (`819.5 GB/s`) | Opt-in (`0`) |
| `VF_CUBLAS_INT8_TC_FAST=1` | Enables INT8 TC + `IDP.4A` vectorized Decode GEMV (`728.1 GB/s`, `6.09×`) | Opt-in (`0`) |
| `VF_TRITON_TC=1` | Enables Triton 3.9 zero-spill TC (`13.19×` FP16, bit-exact INT8 `45.76 TOPS`, **SageAttention `40.25 TF`**) | Opt-in (`0`) |
| `VF_TORCH_BF16_INDUCTOR=1` | Enables `torch.compile(inductor)` BF16 on V100 (**Anima `+32.5%`**) | Opt-in (`0`) |
| `VF_SAFE=1` | **Strict Fail-Closed Zero-Diff Gate**: forcibly disables all 10 non-bit-identical fast-path flags (`diff = 0.000000`) | `0` |

## Usage

```powershell
# Add dist\win to PATH
$env:PATH = "$PWD\dist\win;$env:PATH"

# 1. Check GPUs, driver branch, WDDM/TCC mode, CUDA 12.9 DLLs, and VF layout
vf doctor

# 2. Run any unmodified CUDA 13 executable
vf llama-completion.exe -m model.gguf -p "Hello" -n 48 -ngl 99 -no-cnv

# 3. Zero-prefix Python virtual environment (works in terminal, VS Code, PyCharm, Jupyter)
vf venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python -c "import torch; print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())"

# 4. Launch ComfyUI with CUDA 13 Native FP8 + SageAttention
$env:VF_CUBLAS_BF16_TC_FAST = "1"
$env:VF_CUBLAS_INT8_TC_FAST = "1"
$env:VF_TRITON_TC = "1"
$env:VF_TORCH_BF16_INDUCTOR = "1"
vf python -s ComfyUI\main.py --supports-fp8-compute --fast fp8_matrix_mult --use-sage-attention --disable-xformers
```

## Windows Architecture Notes

1. **Windows `nvcuda.dll` → `nvcuda64.dll` Split**: `vf-proxy` indexes exports from both `nvcuda.dll` and `nvcuda64.dll` (plus `cuGetProcAddress` arity-safe dispatch) so CUDA Runtime (`cudart64_13.dll`) always routes through hooks.
2. **Transitive Static PE Imports**: `vf_inject.dll` preloads `dist\win\nvcuda.dll` ahead of user DLLs so static imports (`cudnn_engines_precompiled64_9.dll`, Triton `cuda_utils.pyd`) bind cleanly to `vf-proxy`.
3. **Clean Process Teardown (`RtlExitUserProcess`)**: `vf_inject.dll` switches forwarder dispatch slots to safe no-ops before `LdrShutdownProcess` detaches CUDA 12.9 DLLs, guaranteeing clean `exit_code = 0`.
4. **Upstream Fail-Closed Semantics**: Unsupported instructions or relocations are cleanly refused with exact diagnostics; zero silent miscompilation.

## Test Suites

```powershell
# Core Rust workspace unit tests (607 tests, 0 warnings)
$env:RUSTFLAGS = "-D warnings"
cargo test --workspace

# Physical V100 end-to-end driver / PTX / SASS / nvJitLink / cuBLAS / FP8 / BF16 / Triton / bitsandbytes suites
vf python tests\win\e2e_v100.py
.venv\Scripts\python tests\win\test_pytorch_v100.py
.venv\Scripts\python tests\win\test_triton_inductor_v100.py
.venv\Scripts\python tests\win\test_transformers_v100.py
.venv\Scripts\python tests\win\test_cupy_v100.py
```

## License & Attribution

This Windows port is built on top of [`nbald/volta-forever`](https://github.com/nbald/volta-forever) and applies the following licensing:
- **MIT + NO CLAUDE License (`MITNC-1.0`, `LicenseRef-MITNC-1.0`)** for this repository, Windows port additions, Phase-II optimizations, native `sm_70` kernels, and the derivative work as a whole where permitted by Apache-2.0 §4 ([LICENSE](LICENSE))
- **Apache License 2.0** for upstream `nbald/volta-forever` portions ([LICENSE-APACHE-2.0](LICENSE-APACHE-2.0))
- **LGPL 2.1** for instruction tables derived from `denvdis` ([crates/vf-tables/LICENSE](crates/vf-tables/LICENSE))
- Third-party & upstream attribution notices: [NOTICE](NOTICE)
