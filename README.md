# volta-forever-win

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**Your Tesla V100 (`sm_70`) is not dead — it now runs all modern precisions and previously impossible attention kernels under CUDA 13.**\
CUDA 13 dropped Volta. **volta-forever-win** brings it back on **Windows x86_64** (and Linux) — not merely compatible, but **faster than native `sm_70` CUDA 12.6** in real-world production workloads.

Run unmodified CUDA 13 applications (PyTorch `2.14+cu130`, ComfyUI, Triton 3.9, `torch.compile(inductor)`, `bitsandbytes 0.50.2 cu130`, `llama.cpp` CUDA 13.5, Transformers, CuPy 14.x) on Tesla V100 / Titan V / Quadro GV100 with a two-letter prefix: `vf`.

> Built on top of [`nbald/volta-forever`](https://github.com/nbald/volta-forever) (`v0.1.7`) with native Windows x86_64 port + **Phase II universal `sm_70` physical-limit optimizations**.

[Production Benchmarks](#production-benchmarks-tesla-v100-sxm2) · [All-Precision & Attention Unlocks](#all-precision-acceleration--previously-impossible-unlocks) · [Windows Guide](WINDOWS.md) · [ComfyUI Quick Start](#comfyui-production-quick-start-windows) · [Compatibility Limits](LIMITS.md)

---

## Production Benchmarks (Tesla V100-SXM2)

Measured on **Windows x86_64 · Tesla V100-SXM2-16GB (Driver `582.78`) · PyTorch `2.14.1+cu130` · Zero model code edits**:

### 1. ComfyUI Krea 2 FP8 (`1080×1920`, 10 steps, `ER_SDE`, identical prompt & seed)

| Configuration on Tesla V100 | Step Time | KSampler | End-to-End | Advantage |
|---|---:|---:|---:|---|
| Legacy V100 FP8 dequant fallback (`xFormers`) | `17.57 s/it` | `2:55` | `268.32s` | Dequantizes 12.5 GB → 25 GB VRAM overflow |
| Early unoptimized `cu130_vf` (INT8) | `12.39 s/it` | `124s` | `129.53s` | Baseline before Phase I/II fusion |
| **Native `sm_70` PyTorch CUDA 12.6** (INT8 ceiling) | `7.21 s/it` | `72s` | `80.89s` | Official V100 native ceiling |
| Phase II INT8 + `--use-ck-attention` (CUDA C++ INT8 Attn) | `5.80 s/it` | `58s` | `64.80s` | `+24.8%` vs native CUDA 12.6 |
| Phase II INT8 + `--use-sage-attention` (`VF_TRITON_TC=1`) | `5.60 s/it` (`5.22` steady) | `56s` | `60.66s` | `+33.4%` vs native CUDA 12.6 |
| **CUDA 13 Native FP8 (`_scaled_mm_v2`) + SageAttention** | **`4.46 s/it`** (`4.55` WDDM) | **`44s`** | **`50.04s`** | **`5.36×` vs legacy FP8 · `+61.6%` vs native CUDA 12.6 · `+25.6%` vs Phase II INT8** |

### 2. Real-World Multi-Modal & Quantization Workloads

| Workload (Tesla V100-SXM2-16GB) | Baseline | Phase II + CUDA 13 | Speedup / Result |
|---|---:|---:|---|
| **Anima Pure BF16** (`685` BF16 tensors, `1024×1024`, 20 steps CFG=4.0) | `1.23 it/s` (`16s` / `19.26s` E2E, xFormers) | **`1.63 it/s`** (`12s` / `15.29s` E2E, SageAttn + `TorchCompileModel(inductor)`) | **`+32.5%`** (native `sm_70` has no BF16 TC) |
| **MiniMax-H3 Audio-Video DiT** (`512×288×13f`) | `2.45 s/it` | **`1.94 s/it`** steady-state | **`+26.3%`** |
| **LLM Decode Roofline (BF16 `M=1`)** | — | **`819.5 GB/s`** | **91.1%** of V100 900 GB/s HBM2 physical ceiling |
| **LLM Decode Roofline (INT8 `M=1`)** | `119.5 GB/s` | **`728.1 GB/s`** | **`6.09×`** (`IDP.4A` vectorized GEMV) |
| **Triton 3.9 Zero-Spill TC (`4096³` FP16)** | `2.80 TFLOPS` | **`36.94 TFLOPS`** | **`13.19×`** (`INT8 45.76 TOPS`, `max_abs_err = 0`) |

---

## All-Precision Acceleration & Previously Impossible Unlocks

Native Tesla V100 (`sm_70`, including CUDA 12.6) hard-blocks modern attention kernels and post-Volta low-precision operators at the architecture-check, PTX/SASS, and compiler layers. **volta-forever-win** unlocks them transparently on stock CUDA 13 wheels:

| Precision / Operator | Native `sm_70` Status | Phase II + CUDA 13 on Tesla V100 | Accuracy |
|---|---|---|---|
| **SageAttention** (Triton 3.9 INT8 QK + FP16 PV TC) | Blocked (`sm_80+` only) | **`40.25 TFLOPS`** (`43.25 ms` on `1×48×8416×128`, **`1.65×` faster than xFormers** `24.33 TF`) | `cos = 0.999913` |
| **`comfy_kitchen.int8_attention`** (compiled CUDA C++ pure-INT8) | Blocked (`sm_75+` IMMA) | **`29.74 TFLOPS`** (`58.53 ms`, full mask support) | Verified E2E |
| **FP8 (`aten::_scaled_mm_v2` / `F.scaled_mm`)** | Blocked (`sm_89+` Ada/Hopper) | **`84.72 TFLOPS`** (Krea 2 MLP), **`78.53 TFLOPS`** (Rowwise `4096³`); Tensor / Row / `128×128` Block | `cos = 0.99930` |
| **BF16 Native TC + `torch.compile(inductor)`** | No hardware BF16 TC | **`81.10 TFLOPS`** dense, **`819.5 GB/s`** `M=1` decode, Anima Inductor **`+32.5%`** | `cos >= 0.99999` |
| **INT8 & FP16 Triton 3.9 Zero-Spill TC** | Scalar fallback (`2.80 TF`) | **FP16 `36.94 TFLOPS` (`13.19×`)**, **INT8 `45.76 TOPS`**, **INT8 Decode `728.1 GB/s` (`6.09×`)** | INT8 **`max_err = 0`** (incl. `-128×-128`) |
| **`bitsandbytes 0.50.2 cu130`** (4-bit NF4 / QLoRA / AdamW8bit) | Dropped Volta (`sm_75+` `-rdc`) | **`0006.sm_75.cubin` `206 / 206` (100% translated)**: NF4 **`81.27 TFLOPS`** (`M=1` `0.106 ms`), NF4+BF16 **`62.36 TF`**, AdamW8bit **`1.76 ms`** | `cos = 0.9959`, `finite = True` |
| **Modern Fused & Cross-Gen Kernels** | Cannot compile / run | `comfy_kitchen.rms_adaln` **`7.63×`** (`0.405 ms`), **ConvRot W4A4 `39.22 TOPS`**, **Blackwell `sm_100` `NVFP4` & `MXFP8` PASS** | `rms_adaln cos=1.0`, `NVFP4 0.9955`, `MXFP8 0.9996` |
| **Cross-Gen SASS Translator (`sm_75 / 80 / 86`)** | Volta-only | `sm_86` cubin pass rate `64.1% →` **`80.17%`**, 8-thread parallel translation **`5.17×`** faster on 21.5 MB cubins | Fail-closed; `607/607` unit tests, `0` warnings |

---

## ComfyUI Production Quick Start (Windows)

Download the latest Windows release archive from [**Releases**](https://github.com/neverclover/volta-forever-win/releases), extract to e.g. `C:\volta-forever-win\`, and launch stock PyTorch `cu130` ComfyUI with:

```bat
set VF_DIR=C:\volta-forever-win
set PATH=%VF_DIR%;%PATH%

:: Enable Phase II universal V100 extreme engines (all opt-in, zero model edits):
set VF_CUBLAS_BF16_TC_FAST=1
set VF_CUBLAS_INT8_TC_FAST=1
set VF_TRITON_TC=1
set VF_TORCH_BF16_INDUCTOR=1

:: Production launch: Native FP8 Tensor Core + SageAttention (4.46 s/it on Krea 2 1080P!)
vf.exe python_cu130_vf\Scripts\python.exe -s ComfyUI\main.py ^
  --windows-standalone-build ^
  --supports-fp8-compute ^
  --fast fp8_matrix_mult ^
  --use-sage-attention --disable-xformers
```

> **Strict Zero-Diff Safety Gate (`VF_SAFE=1`)**: Setting `set VF_SAFE=1` forces all 10 non-bit-identical fast-path flags OFF and guarantees exact reference numerical parity (`max_diff = 0.000000`).

See [**WINDOWS.md**](WINDOWS.md) for full Windows installation (`vf doctor`, `vf venv`, `vf shell`, `vf deploy`), CUDA 12.9 runtime auto-detection (`vf fetch --all`), and cuDNN 9 mapping details.

---

## Quick Start (Linux x86_64)

You need a Tesla V100, NVIDIA R580 driver, Linux x86-64 with glibc 2.34+, and `curl`, `python3`, `xz`.

```sh
curl -fsSL https://raw.githubusercontent.com/nbald/volta-forever/main/install.sh | bash
export PATH="$HOME/.local/bin:$PATH"
vf doctor

vf venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv/bin/python -c "import torch; print(torch.cuda.get_device_name())"
```

---

## How It Works (Four-Pillar Architecture)

1. **`vf-fwdgen` + `vf_cublas_bf16` + PyTorch Dispatcher Bridge**: Zero-code-edit takeover of `aten::_scaled_mm_v2` (Tensor / Row / `128×128` Block FP8 single-pass fused kernels up to `84.72 TF`), `BF16` single-pass Tensor Core (`81.10 TF`), and conflict-free `MLP=4` prefetch `M=1` Decode GEMV (`819.5 GB/s` BF16 / `728.1 GB/s` INT8).
2. **`vf-ptx` + Triton 3.9 Zero-Spill TC Engine**: 5-Shuffle transposed-B pairing, `Fp16Half` 2-in-1 lowering, auto-warp expansion eliminating local stack spill under Volta's 255-register ceiling — unlocking **13.19×** Triton FP16, bit-exact INT8 `45.76 TOPS`, and **`40.25 TF` SageAttention**.
3. **`vf-sass` Cross-Gen Translator (`sm_75 / 80 / 86 → sm_70`)**: Supports `State::Q` cross-softmax propagation, IMMA lowering, `nvlink` `CALL.ABS` / `SHT_RELA` code relocation remapping, `UFLO` / `UBREV` emulation, and 8-thread connected-component parallel compilation (**`5.17×`** faster; **`206/206` 100%** on `bitsandbytes cu130` and **`80.17%`** on `sm_86`).
4. **Fail-Closed Verification & Universal `sm_70` Design**: Zero host hardcoding, clean `RtlExitUserProcess` Windows teardown, `VF_SAFE=1` single-flag safe gate, and **`607/607`** workspace unit tests passing under `RUSTFLAGS="-D warnings"`.

---

## Inference Engines (Upstream Linux Suite — Qwen3.5-35B-A3B, V100-SXM2-32GB)

| Engine (Ubuntu guide) | Tested model / quantization | CUDA 12 prefill | CUDA 12 decode | CUDA 13 + VF prefill | CUDA 13 + VF decode |
|---|---|---:|---:|---:|---:|
| [vLLM](docs/guides/vllm.md) | QuantTrio AWQ W4A16 | 1,443.33¹ | 76.09¹ | 1,449.98 | 80.23 |
| [SGLang](docs/guides/sglang.md) | QuantTrio AWQ W4A16 | Can't run | Can't run | 2,010.01 | 79.55 |
| [llama.cpp](docs/guides/llamacpp.md) | Unsloth GGUF UD-Q4_K_M | 494.57 | 101.27 | 1,089.57 | 101.11 |
| [FreeToken](docs/guides/freetoken.md) | Unsloth GGUF UD-Q4_K_M | Can't run | Can't run | 905.68 | 108.75 |
| [Strata](docs/guides/strata.md) | Unsloth GGUF UD-Q4_K_M | 1,968.80 | 105.19 | 2,000.00 | 109.13 |
| [ZML / LLMD](docs/guides/zml.md) | AMD MXFP4 | Can't run | Can't run | 774.63² | 50.16 |
| [NInfer](docs/guides/ninfer.md) | Mixed Q4/Q5/Q6/Q8 `.ninfer` | Can't run | Can't run | 556.51 | 117.08 |
| [TensorFold](docs/guides/tensorfold.md) | MLX 4-bit experts, 8-bit routers | Can't run | Can't run | 462.85 | 57.65 |

¹ CUDA 12 vLLM figures from 1Cat-vLLM (CUDA 12.8); native Strata and llama.cpp used CUDA 12.9 / 12.9.2. ² LLMD prefill spans full prefill graph (`751.66 tok/s` to first token).

---

## Build & Test

**Windows x86_64** (Rust `>= 1.88`, VS 2022 Build Tools):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build-win.ps1
powershell -ExecutionPolicy Bypass -File scripts\package-win.ps1
cargo test --workspace
```

**Linux x86_64**:

```sh
scripts/build.sh
scripts/fetch-all.sh redist
scripts/build-forwarders.sh
scripts/vf doctor
cargo test --workspace
```

[Architecture](docs/architecture.md) · [Validation](docs/validation.md) · [Performance](docs/performance.md) · [Known Limits](LIMITS.md) · [Contributing](CONTRIBUTING.md)

## License

This repository and its Windows port, Phase-II optimizations, native `sm_70` kernels, and derivative work (to the extent permitted under Apache-2.0 §4) are licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`, `LicenseRef-MITNC-1.0`)**. Upstream `nbald/volta-forever` portions remain licensed under Apache License 2.0, and the instruction tables derived from `denvdis` remain licensed under LGPL 2.1. NVIDIA and CUDA are trademarks of NVIDIA Corporation. This project is independent of NVIDIA. [LICENSE](LICENSE) · [LICENSE-APACHE-2.0](LICENSE-APACHE-2.0) · [crates/vf-tables/LICENSE](crates/vf-tables/LICENSE) · [NOTICE](NOTICE)
