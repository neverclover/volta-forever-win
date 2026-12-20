# Volta-Forever (Windows) 工程开发状态与交接文档

> **快照日期**：`2026-12-20`  
> **目标读者**：接手继续开发、重构、回归验证或发版 `volta-forever-win` 的工程师与 AI Agent。  
> **配套文档**：若仅需复用本机环境部署其他 AI 框架，请参阅 [AGENT_DEPLOYMENT_GUIDE.md](AGENT_DEPLOYMENT_GUIDE.md)；若需修改底层 Rust/PTX/SASS 代码，请参阅 [AGENTS.md](AGENTS.md) 与 [WINDOWS.md](WINDOWS.md)。

---

## 1. 仓库基线、协议与构建健康度

| 维度 | 当前状态 |
|---|---|
| **本地仓库路径** | `C:\Users\skynet\.gemini\antigravity\scratch\volta-forever-win` |
| **分支与远端** | • `main`：同步于 `origin/main`（`https://github.com/neverclover/volta-forever-win.git`），基于 `v0.1.7-win.1` (`9d3783c`) 并完成 `MITNC-1.0` 协议切换与状态同步<br>• `upstream/main`：`https://github.com/nbald/volta-forever.git` 最新为 `v0.1.7` (`184a917`)，核心功能与 PR #31 已合入本仓<br>• `feat/nvapi-d3d12-lowering` (`2cddc53`)：实验性 NVAPI D3D12 NGX `sm_70` 翻译分支（独立于 `main`） |
| **已发布 Release / Tag** | `v0.1.6-win.1` (`095b0c9`) → `v0.1.6-win.2` (`477c635`) → **`v0.1.7-win.1`** (`9d3783c`, GitHub Latest Release) |
| **仓库协议** | **MIT + NO CLAUDE License (`MITNC-1.0`, `LicenseRef-MITNC-1.0`)**（[LICENSE](LICENSE)）；上游 `nbald/volta-forever` 原始部分保留 **Apache License 2.0**（[LICENSE-APACHE-2.0](LICENSE-APACHE-2.0)）；`crates/vf-tables` 保留 **LGPL-2.1-only**（[crates/vf-tables/LICENSE](crates/vf-tables/LICENSE)）；完整归属见 [NOTICE](NOTICE) |
| **Rust 单元测试** | **全绿通过**：`RUSTFLAGS="-D warnings" cargo test --workspace` → **`639 passed, 0 failed, 1 ignored`（0 warnings）** |
| **运行态产物同步** | `dist\win\python\` 与 `python\` **SHA256 100% 一致**；`dist\win\forward\vf_cublas_bf16.dll`（`3,683,328 bytes`）与 `vf_flash_attn_sm70.dll`（`1,517,568 bytes`）均为 `2026-12-17` 最新构建 |
| **实机环境** | Windows x86_64 + 3 × Tesla V100-SXM2-16GB（GPU 0 WDDM，GPU 1/2 TCC），NVIDIA Driver `582.78`，CUDA Toolkit `v12.9` / `v12.4`，参考环境 `.venv-cu130`（Python `3.12.10` + PyTorch `2.14.1+cu130`） |

### 已合入 `main` 的关键里程碑

- `095b0c9` (`v0.1.6-win.1`) / `0483f7a`：Windows x86_64 原生移植、`cuGetProcAddress` v1/v2 防别名、cuDNN 9 预加载与版本 hook。
- `f70319f` / `6cf0471` / `477c635` (`v0.1.6-win.2`)：Phase II 全精度物理极限优化（BF16 TC、FP8 `_scaled_mm`/`_scaled_mm_v2`、零误差 INT8 TC、`MLP=4` Decode GEMV、Triton 3.9 零溢出 TC、`bitsandbytes 0.50.2` 206/206 cubin 全翻译、SageAttention、W4A4/NVFP4/MXFP8）。
- `cd975b3` / `69bd7c4`：通用 `sm_70` FlashAttention-2（Dense & Causal）、通用 `F.scaled_dot_product_attention` Hook、显存余量感知 LoRA GPU Cache 与 ComfyUI 内存生命周期 Hook。
- `ec26023` / `ea4b054`：新增 `AGENT_DEPLOYMENT_GUIDE.md`、原生 `sm_70` SOL-Attn 与 MiniMax-H3 CUDA 算子及 PyTorch Hook。
- `bc9648f` / `bdb3ce2` / `108ef4d` / `585a57c` / `9d3783c` (`v0.1.7-win.1`)：同步上游 `v0.1.7`（混合 GPU 隔离、缓存边界、`LEPC`、`UFLO` barrier、`ERRBAR` drain、hint batch、`lea_hi_noimm_sx32`）、移植上游 PR #31（`F2FP.PACK_AB`、zero-fill `LDG`、`MUFU.TANH`、top-frame room、L3 extend）并完成发版前审查修复。
- **本轮变更**：同步 `origin` / `upstream` 状态并更新文档；将仓库主协议切换为 **MIT + NO CLAUDE (`MITNC-1.0`)**，同时按 Apache-2.0 §4 与 LGPL-2.1 要求完整保留 `LICENSE-APACHE-2.0`、`crates/vf-tables/LICENSE` 与 `NOTICE`，更新 `Cargo.toml`（`license-file = "LICENSE"`）及 `scripts/package-win.ps1`。

---

## 2. 分支与并行工作线状态

| 分支 | 最新提交 | 状态说明 |
|---|---|---|
| `main` | `v0.1.7-win.1` + `MITNC-1.0` 协议更新 | 干净可发布主线，639 项单元测试 0 warnings 全绿 |
| `feat/nvapi-d3d12-lowering` | `2cddc53` (`wip(win-inject): experimental NVAPI D3D12 NGX sm_70 lowering hooks`) | 实验分支（分叉自 `ea4b054`），为 `vf_inject.dll` 增加动态 NVAPI D3D12 Cubin/PTX 翻译拦截；后续若继续开发需先 `rebase main` 并做 D3D12/NGX 实机验收 |

---

## 3. 代码库架构与规模地图

| 模块层级 | Crate / 目录 | 职责 |
|---|---|---|
| **指令表** | `crates/vf-tables` (`LGPL-2.1-only`) | `sm_70/75/80/86` SASS 指令编码与解码表（衍生自 `denvdis`） |
| **PTX 降级引擎** | `crates/vf-ptx` | PTX 解析、Triton 3.9 TC 零溢出重写、新架构指令 Volta 模拟 |
| **SASS 翻译器** | `crates/vf-sass` | `sm_75/80/86 -> sm_70` 机器码翻译、IMMA→HMMA、PR #31 指令集、指令调度与寄存器紧凑化 |
| **CUDA Driver 代理** | `crates/vf-proxy` | `nvcuda.dll`（722 导出）、混合 GPU 隔离、多线程翻译与磁盘缓存、`cuGetProcAddress` 调度 |
| **Forwarder & 原生算子** | `crates/vf-fwdgen` | 22 个 CUDA 13→12.9 Win64 MASM 转发 DLL + `bf16tc/` (`vf_cublas_bf16.dll`, `vf_flash_attn_sm70.dll`) |
| **策略与解析层** | `crates/vf-adapt`, `vf-fatbin`, `vf-jitlink`, `vf-audit` | Fatbin 读取、算力报告策略、`nvJitLink_130_0.dll` 13.5→12.9.2 适配 |
| **Windows 启动与注入** | `crates/vf-launcher`, `vf-win-inject`, `vf-cli` | `vf.exe` CLI、`vf_inject.dll`（LdrLoadDll / CreateProcessW / RtlExitUserProcess）、`vf-translate.exe` |
| **Python 零侵入 Hook 层** | `python/` (`sitecustomize.py`, `volta_forever_torch.py`, `volta_forever_triton*.py`) | `sitecustomize` 自动挂接、PyTorch FP8/SDPA/Inductor/SOL-Attn/ComfyUI/MiniMax-H3/GGUF Hook、Triton 3.9 TC 桥接 |
| **构建、打包与 V100 测试** | `scripts/build-bf16-kernels.ps1`, `scripts/build-win.ps1`, `scripts/package-win.ps1`, `tests/win/*.py` | 一键编译、热替换、Release 打包（含全部 License/Notice 文件）及 5 套 V100 端到端测试套件 |

---

## 4. 构建、回归与发版命令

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

# 6. 打干净的 Release ZIP + SHA256（自动包含 LICENSE / LICENSE-APACHE-2.0 / LICENSE.LGPL-2.1 / NOTICE，剔除 *.prev*）
powershell -ExecutionPolicy Bypass -File scripts\package-win.ps1 -Tag "0.1.7-win.2"
```

---

## 5. 后续优先待办（Roadmap）

1. **P1 — 模块化拆分 `python/volta_forever_torch.py`（当前约 3,457 行单文件）**
   - 将通用 PyTorch 兼容层（`_scaled_mm`、`F.sdpa`、`Inductor`、`vf_flash_attn_sm70.dll` 绑定）与 ComfyUI / MiniMax-H3 / GGUF 专项优化拆分为按需懒加载子模块，降低维护成本。
2. **P2 — 评估上游 `v0.1.7` 验证器（PR #23 `Flow::reaching`）是否全量移植**
   - `upstream/main`（`184a917`）包含面向 `sm_75` 的 dense `Flow::reaching` scoreboard/reuse 验证增强；若后续在 `vf-sass` 新增更多 `sm_75`/`sm_80` 改写规则，建议跟进同步。
3. **P2 — 推进或归档 `feat/nvapi-d3d12-lowering` 分支**
   - 该分支目前停留在 `ea4b054` 之上，如需继续 D3D12/NGX 适配，先 `rebase main` 再补充实机用例。
4. **P3 — 清理 `dist\win\` 历史热替换残留 & 规范换行符**
   - 本地 `dist\win\` 仍保留 9 个热替换 `*.prev*` 文件（`package-win.ps1` 打包时会自动跳过，平时可清理）；可补充 `.gitattributes` 统一跨平台行尾符。
5. **红线提醒**
   - 绝不可向仓库提交任何 NVIDIA 专有头文件、DLL 或文档原文；
   - 保留 `LICENSE` (`MITNC-1.0`)、`LICENSE-APACHE-2.0`、`crates/vf-tables/LICENSE` (`LGPL-2.1`) 与 `NOTICE` 完整归属链；
   - 所有新增加速路径必须服从 `VF_SAFE=1` 零误差安全门禁，不可绕过 fail-closed 拒绝语义。
