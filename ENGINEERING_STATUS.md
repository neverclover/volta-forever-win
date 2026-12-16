# Volta-Forever (Windows) 工程开发状态与交接文档

> **快照日期**：`2026-12-16`  
> **目标读者**：接手继续开发、重构、回归验证或发版 `volta-forever-win` 的工程师与 AI Agent。  
> **配套文档**：若仅需复用本机环境部署其他 AI 框架，请参阅 [AGENT_DEPLOYMENT_GUIDE.md](AGENT_DEPLOYMENT_GUIDE.md)；若需修改底层 Rust/PTX/SASS 代码并向上游贡献，请参阅 [AGENTS.md](AGENTS.md) 与 [WINDOWS.md](WINDOWS.md)。

---

## 1. 仓库基线与构建健康度

| 维度 | 当前状态 |
|---|---|
| **本地仓库路径** | `C:\Users\skynet\.gemini\antigravity\scratch\volta-forever-win` |
| **分支与远端** | `main` 同步于 `origin/main`（`https://github.com/neverclover/volta-forever-win.git`），`HEAD = 69bd7c4` |
| **已发布 Tag** | `v0.1.6-win.1` (`095b0c9`) → `v0.1.6-win.2` (`477c635`)；其后 `main` 已有 2 个新 commit (`cd975b3`、`69bd7c4`) 尚未打新 tag |
| **Rust 单元测试** | **全绿通过**：`RUSTFLAGS="-D warnings" cargo test --workspace` → **`608 passed, 0 failed, 1 ignored`（0 warnings）** |
| **运行态产物同步** | `dist\win\python\` 与 `python\` **SHA256 100% 一致**；`dist\win\forward\vf_flash_attn_sm70.dll`（`1,517,568 bytes`，`2026-12-05`）已包含最新未提交的 SOL-Attn + H3 CUDA 算子 |
| **实机环境** | Windows x86_64 + 3 × Tesla V100-SXM2-16GB（GPU 0 WDDM，GPU 1/2 TCC），NVIDIA Driver `582.78`，CUDA Toolkit `v12.9` / `v12.4`，参考环境 `.venv-cu130`（Python `3.12.10` + PyTorch `2.14.1+cu130`） |

### 近期已合入 `main` 的关键里程碑

- `095b0c9` (`v0.1.6-win.1`)：Windows x86_64 原生移植（`vf.exe`、`vf_inject.dll`、Win64 `nvcuda.dll` proxy、22 个 MASM forwarding DLL）。
- `0483f7a`：修复 `cuGetProcAddress` v1/v2 参数个数别名问题及 cuDNN 9 预加载/版本 hook。
- `f70319f` / `6cf0471` / `477c635` (`v0.1.6-win.2`)：Phase II 全精度物理极限优化（BF16 TC、FP8 `_scaled_mm`/`_scaled_mm_v2`、零误差 INT8 TC、`MLP=4` Decode GEMV、Triton 3.9 零溢出 TC、`bitsandbytes 0.50.2` 206/206 cubin 全翻译、SageAttention、W4A4/NVFP4/MXFP8）。
- `cd975b3`：通用 `sm_70` FlashAttention-2（Dense & Causal）、通用 `F.scaled_dot_product_attention` Hook 与盲审安全加固。
- `69bd7c4`：按字节预算与显存余量感知的 LoRA GPU Cache 及 ComfyUI 显存生命周期回收 Hook。

---

## 2. 工作区未提交的 3 条并行开发线（接手必看）

当前 `git status` 存在 **5 个已修改跟踪文件 + 3 个未跟踪文件**，分属 **3 条独立工作线**。接手后建议**先按职责拆分分支/提交**，不要混入同一个 commit：

### 2.1 实验线：NVAPI D3D12 NGX / DLSS-G `sm_70` 实时翻译（WIP）

- **涉及文件**：
  - `Cargo.lock`（`+1`）
  - `crates/vf-win-inject/Cargo.toml`（`+1`，新增 `vf-fatbin` 依赖）
  - `crates/vf-win-inject/src/lib.rs`（`+234` 行）
- **改动内容**：在 `vf_inject.dll` 中加入动态 NVAPI D3D12 Hook（`maybe_hook_nvapi`、`hooked_nvapi_create_cu_module`、`hooked_nvapi_create_cubin{,_ex,_name,_ex_v2}`、`NVAPI_ADAPT_CACHE` 与磁盘缓存），尝试将 D3D12 NGX / DLSS-G 的 `sm_75/86/89` cubin/PTX 实时降级到 Volta `sm_70`。
- **当前状态**：已通过 `RUSTFLAGS="-D warnings" cargo test --workspace`，但尚未完成端到端 D3D12/NGX 实机验收。
- **建议动作**：单独切出实验分支（如 `feat/nvapi-d3d12-lowering`）继续验证，避免与主线 AI 框架发版耦合。

### 2.2 主线待提交：SOL-Attn 稀疏注意力 + MiniMax-H3 原生 `sm_70` 算子与 ComfyUI 深化

- **涉及文件**：
  - `crates/vf-fwdgen/bf16tc/sol_attn_sm70.cu`（未跟踪，`42,200 bytes`）— 原生 `sm_70` Sparse Online Attention (`SOL-Attn`) CUDA kernel。
  - `crates/vf-fwdgen/bf16tc/h3_ops_sm70.cu`（未跟踪，`14,577 bytes`）— MiniMax-H3 专用融合 `sm_70` CUDA kernel。
  - `scripts/build-win.ps1`（`+16` 行）— 联合编译 `flash_attn_sm70.cu` + `sol_attn_sm70.cu` + `h3_ops_sm70.cu` 生成 `dist\win\forward\vf_flash_attn_sm70.dll`，并修复 `vswhere` 查询条件（增加 `-products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64`）。
  - `python/volta_forever_torch.py`（`+675/-50` 行）— 新增 `_bind_sm70_extra_ops` / `_load_sm70_sol_ops` / `_load_sm70_h3_ops` / `_has_vram_headroom` / `_install_sm70_sol_attn`、强化 `_nvfp4_direct_linear` 与 `_fp8_direct_linear`（含 `out_buf` 与 LoRA 融合），以及 MiniMax-H3 / 稀疏注意力 Hook。
- **当前状态**：已实际编入 `dist\win\forward\vf_flash_attn_sm70.dll` 并同步至 `dist\win\python\volta_forever_torch.py`，但尚未录入独立回归测试与 git commit。
- **建议动作**：补跑 `tests\win\test_pytorch_v100.py` 与 `VF_SAFE=1` 零误差对照回归后，作为独立 feature commit 合入 `main`。

### 2.3 文档线：Agent 环境复用与工程交接文档

- **涉及文件**：
  - `AGENT_DEPLOYMENT_GUIDE.md`（未跟踪，`23,898 bytes`）— 面向后续 AI Agent 部署其他 AI 框架的完整操作手册。
  - `ENGINEERING_STATUS.md`（本文档）— 工程开发状态与交接快照。
- **建议动作**：可直接作为独立 `docs:` commit 提交到 `main`。

---

## 3. 代码库架构与规模地图

| 模块层级 | Crate / 目录 | 文件数 | 源码行数 | 职责 |
|---|---|---:|---:|---|
| **指令表** | `crates/vf-tables` | 8 | 127,851 | `sm_70/75/80/86` SASS 指令编码与解码表（LGPL 2.1） |
| **PTX 降级引擎** | `crates/vf-ptx` | 34 | 30,699 | PTX 解析、Triton 3.9 TC 零溢出重写、新架构指令 Volta 模拟 |
| **SASS 翻译器** | `crates/vf-sass` | 27 | 30,354 | `sm_75/80/86 -> sm_70` 机器码翻译、IMMA→HMMA、指令调度、寄存器紧凑化 |
| **CUDA Driver 代理** | `crates/vf-proxy` | 17 | 19,901 | `nvcuda.dll`（722 导出）、多线程翻译与磁盘缓存、`cuGetProcAddress` 调度 |
| **Forwarder & 原生算子** | `crates/vf-fwdgen` | 17 | 16,906 | 22 个 CUDA 13→12.9 Win64 MASM 转发 DLL + `bf16tc/` (`vf_cublas_bf16.dll`, `vf_flash_attn_sm70.dll`) |
| **策略与解析层** | `crates/vf-adapt`, `vf-fatbin`, `vf-jitlink`, `vf-audit` | 8 | 7,710 | Fatbin 读取、算力报告策略、`nvJitLink_130_0.dll` 13.5→12.9.2 适配 |
| **Windows 启动与注入** | `crates/vf-launcher`, `vf-win-inject`, `vf-cli` | 7 | 3,319 | `vf.exe` CLI、`vf_inject.dll`（LdrLoadDll/CreateProcessW/RtlExitUserProcess/NVAPI WIP）、`vf-translate.exe` |
| **Python 零侵入 Hook 层** | `python/` (`sitecustomize.py`, `volta_forever_torch.py`, `volta_forever_triton*.py`) | 5 | 6,268 | `sitecustomize` 自动挂接、PyTorch FP8/SDPA/Inductor/ComfyUI/GGUF Hook（其中 `volta_forever_torch.py` 占 **3,457 行**）、Triton 3.9 TC 桥接 |
| **构建、打包与 V100 测试** | `scripts/build-bf16-kernels.ps1`, `scripts/build-win.ps1`, `scripts/package-win.ps1`, `tests/win/*.py` | — | — | 一键编译、热替换、Release 打包及 5 套 V100 端到端测试套件（`e2e_v100`, `test_pytorch_v100`, `test_triton_inductor_v100`, `test_transformers_v100`, `test_cupy_v100`） |

---

## 4. 构建与产物注意事项

### 4.1 完整构建与测试命令

```powershell
cd C:\Users\skynet\.gemini\antigravity\scratch\volta-forever-win

# 1. 仅当改动 crates\vf-fwdgen\bf16tc\*（BF16/FP8/INT8 cuBLAS 算子）时重编 vf_cublas_bf16.dll
powershell -ExecutionPolicy Bypass -File scripts\build-bf16-kernels.ps1

# 2. 重编全部 Rust 组件 + vf_flash_attn_sm70.dll + 22 个 forwarding DLL，并同步 python\ -> dist\win\python\
powershell -ExecutionPolicy Bypass -File scripts\build-win.ps1

# 3. Rust 单元测试（必须 0 warnings 全绿）
$env:RUSTFLAGS = "-D warnings"
cargo test --workspace

# 4. V100 实机回归（优先使用 TCC 卡 GPU 1）
$env:CUDA_VISIBLE_DEVICES = "1"
.venv-cu130\Scripts\python tests\win\test_pytorch_v100.py
.venv-cu130\Scripts\python tests\win\test_triton_inductor_v100.py
.venv-cu130\Scripts\python tests\win\test_transformers_v100.py
.venv-cu130\Scripts\python tests\win\test_cupy_v100.py

# 5. 严格零误差安全门禁验证
$env:VF_SAFE = "1"
.venv-cu130\Scripts\python tests\win\test_pytorch_v100.py

# 6. 打干净的 Release ZIP + SHA256（自动剔除 *.prev* / .exp / .lib / .gen / __pycache__）
powershell -ExecutionPolicy Bypass -File scripts\package-win.ps1 -Tag "0.1.6-win.3"
```

### 4.2 `dist\win\` 历史热替换残留文件

以下 9 个热替换备份文件仍留在本地 `dist\win\` 目录（`package-win.ps1` 打包时会自动跳过，但本地维护时可酌情清理）：
- `dist\win\nvcuda.dll.prev` / `.prev2` / `.prev_191549`
- `dist\win\nvJitLink_130_0.dll.prev` / `.prev2`
- `dist\win\vf_inject.dll.prev2`
- `dist\win\forward\vf_cublas_bf16.dll.prev` / `.prev3`
- `dist\win\forward\vf_flash_attn_sm70.dll.prev`

---

## 5. 技术债与下一步优先待办（Roadmap）

1. **P0 — 整理脏工作区并拆分提交**
   - 切分支隔离 NVAPI D3D12 WIP（`Cargo.lock`、`crates/vf-win-inject/*`）；
   - 回归验证并提交 SOL-Attn + MiniMax-H3 原生 `sm_70` 算子与 `build-win.ps1`/`volta_forever_torch.py`；
   - 单独提交 `AGENT_DEPLOYMENT_GUIDE.md` 与 `ENGINEERING_STATUS.md`。
2. **P1 — 模块化拆分 `python/volta_forever_torch.py`（当前 3,457 行）**
   - 该单文件已同时承担通用 PyTorch 兼容层（`_scaled_mm`、`F.sdpa`、`Inductor`、`vf_flash_attn_sm70.dll` 加载）与 ComfyUI / MiniMax-H3 / GGUF 专项优化；
   - 建议拆分为清晰的内部模块（如 `torch_core`、`attention_sm70`、`comfy_ops`、`minimax_h3`、`gguf_ops`），由 `volta_forever_torch.py` 统一入口按需懒加载，降低非 ComfyUI 框架的耦合与维护成本。
3. **P2 — 统一行尾符与清理备份产物**
   - 仓库当前存在 `LF/CRLF` 混用告警（`git diff` 已提示），建议新增 `.gitattributes` 统一 `.rs` / `.py` / `.cu` / `.c` / `.md` 行尾规则；
   - 清理 `dist\win\` 下 9 个 `*.prev*` 残留文件。
4. **P2 — 准备 `v0.1.6-win.3` 发版**
   - 合入 SOL-Attn/H3 并完成全套 V100 实机 + `VF_SAFE=1` 回归后，使用 `scripts\package-win.ps1 -Tag "0.1.6-win.3"` 生成发布包（并评估是否将 `AGENT_DEPLOYMENT_GUIDE.md` 纳入打包清单）。
5. **P3 — 上游规则红线提醒**
   - 绝不可向仓库提交任何 NVIDIA 专有头文件、DLL 或文档原文；
   - 所有新增加速路径必须服从 `VF_SAFE=1` 零误差安全门禁，不可绕过 fail-closed 拒绝语义。
