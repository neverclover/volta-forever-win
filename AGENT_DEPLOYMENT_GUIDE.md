# Volta-Forever (Windows) 环境复用与新 AI 框架部署指南（面向 AI Agent）

> **目标读者**：接手本机环境、准备借助 `volta-forever-win` 在 **Tesla V100 (`sm_70`) + Windows x86_64** 上部署任意新 AI 框架（如 Diffusers、Transformers、vLLM/SGLang 移植、llama.cpp、ONNX Runtime、Audio/Video/TTS、自定义 PyTorch/CUDA 扩展等）的 AI Agent。
>
> 本文档聚焦**“如何借用现有环境把新框架稳、快、准地跑起来”**。若需修改 VF 底层 Rust/PTX/SASS 代码，请同时阅读 [AGENTS.md](AGENTS.md) 与 [WINDOWS.md](WINDOWS.md)。

---

## 1. 本机环境与硬件快照（实测已就绪）

在开始部署前，先了解当前机器的实际配置，不要重复造轮子：

| 项目 | 当前实机状态 |
|---|---|
| **GPU 拓扑** | **3 × Tesla V100-SXM2-16GB** (`sm_70`, 单卡 16 GB HBM2, 900 GB/s 带宽)<br>• **GPU 0**：`WDDM` 模式（可能承担桌面显示，受 WDDM 2 秒 TDR 限制）<br>• **GPU 1 / GPU 2**：`TCC` 模式（纯计算模式，**无 TDR 超时、kernel 启动延迟更低**） |
| **驱动与工具链** | NVIDIA Driver `582.78`（R580 分支）；系统已装 CUDA Toolkit `v12.9` 与 `v12.4`（位于 `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin`，`vf` 会自动发现，无需再跑 `vf fetch`） |
| **VF 分发根目录** | `C:\Users\skynet\.gemini\antigravity\scratch\volta-forever-win\dist\win`（所有即用型二进制、DLL、Python Hook 都在此处） |
| **参考虚拟环境** | `C:\Users\skynet\.gemini\antigravity\scratch\volta-forever-win\.venv-cu130`（Python `3.12.10` + PyTorch `2.14.1+cu130`，已验证全套算子可用） |
| **翻译缓存目录** | `%LOCALAPPDATA%\volta-forever\proxy`（默认上限 2 GB，可用 `VF_PROXY_CACHE` / `VF_PROXY_CACHE_MAX` 调整） |

### 给 Agent 的 4 条核心铁律

1. **先跑 `vf doctor`**：部署任何新框架前先执行 `dist\win\vf.exe doctor`，确认 `proxy DLL`、`inject DLL`、`bf16/i8 TC`、`Triton TC`、`CUDA 12.9` 全部为 `ok`。
2. **先默认启动，再按需加环境变量**：本项目的 Windows Phase II 默认已自动开启 BF16 TC、FP8 `_scaled_mm`/`_scaled_mm_v2`、INT8 TC 与通用 `sm_70` FlashAttention-2，**不要一上来就盲目堆砌 `VF_CAPABILITY=8.0` 或 `VF_CAPABILITY_ALL=1`**。
3. **拒绝盲猜（Refuse rather than guess）**：若出现 `[volta-forever]` 拒绝执行某 kernel，严禁通过随手删算子或吞异常来“假装跑通”。必须先对照第 6 节定位原因，并对核心输出做数值校验（对照 CPU 或 `VF_SAFE=1`）。
4. **单卡基准/长任务优先选 TCC 卡**：跑长算子或性能压测时，优先设 `$env:CUDA_VISIBLE_DEVICES = "1"` 或 `"1,2"`，避免 GPU 0 的 WDDM 调度开销和 TDR 复位。

---

## 2. 运行时文件布局与四层拦截原理

`dist\win\` 目录下包含完整的四层兼容与加速栈：

```text
dist\win\
├── vf.exe                          # 启动器：vf <cmd> / vf shell / vf venv / vf deploy / vf doctor / vf fetch
├── vf_inject.dll                   # 第1层：早期注入，hook LdrLoadDll + CreateProcessW(子进程继承) + RtlExitUserProcess(干净退出)
├── nvcuda.dll                      # 第2层：CUDA Driver 代理（722导出）；实时 PTX 降级 + 8线程 sm_75/80/86->sm_70 SASS 翻译
├── nvJitLink_130_0.dll             # 第2层：CUDA 13.5 -> 12.9.2 nvJitLink 适配层
├── vf-translate.exe                # 离线工具：检查/翻译 fatbin、PTX、cubin
├── bin\                            # 空目录（cuda-pathfinder / CuPy 14.x 探测需要保留）
├── forward\                        # 第3层：22个 CUDA 13 -> 12.9 Win64 MASM 转发 DLL + 高速 sm_70 计算库
│   ├── cublas64_13.dll / cublasLt64_13.dll / cufft64_12.dll / cusparse64_12.dll / nvrtc64_130_0.dll ...
│   ├── vf_cublas_bf16.dll          # 单趟 BF16 TC (80 TF)、FP8 TC (86 TF)、零误差 INT8 TC (85 TOPS)、MLP=4 Decode GEMV (849 GB/s)
│   └── vf_flash_attn_sm70.dll      # 原生 sm_70 HMMA.884 FlashAttention-2（Dense & Causal，D=64/128，FP16/BF16，GQA，46~62 TF）
└── python\                         # 第4层：零代码侵入 Python Hook（自动注入 PYTHONPATH）
    ├── sitecustomize.py            # Python 启动时自动挂接 PyTorch / Triton / ComfyUI 拦截器，并设默认防碎片显存分配策略
    ├── volta_forever_torch.py      # 桥接 torch._scaled_mm / aten::_scaled_mm_v2 (FP8)、通用 F.sdpa (FA2)、Inductor BF16 等
    └── volta_forever_triton*.py    # 当 VF_TRITON_TC=1 时，引导 Triton 3.9 走 sm_80 PTX -> sm_70 零溢出 Tensor Core 管线
```

---

## 3. 四种接入方式（按框架形态选择）

设 `$VF_HOME = "C:\Users\skynet\.gemini\antigravity\scratch\volta-forever-win\dist\win"`。

### 方式 A：`vf venv <新环境路径>`（推荐用于所有标准 Python AI 框架）

**适用**：Diffusers、Transformers、FastAPI 推理服务、音频/视频生成、Jupyter、PyTorch 训练/微调脚本。  
**原理**：在 `<DIR>\Lib\site-packages\` 写入 `volta_forever_venv.pth` 和 `volta_forever_bootstrap.py`，此后**无需 `vf` 前缀**，直接运行该 venv 里的 `python` / `pytest` / `uvicorn` 即可自动激活全部四层。

```powershell
$VF = "C:\Users\skynet\.gemini\antigravity\scratch\volta-forever-win\dist\win\vf.exe"

# 1. 创建并绑定新的隔离 venv（强烈建议每个新框架建独立 venv，不要污染 .venv-cu130）
& $VF venv D:\ai-apps\my-framework\.venv

# 2. 直接安装官方 CUDA 13.0 PyTorch 与框架依赖（注意：用 cu130 wheel，不要混装旧版 cu118/cu121）
D:\ai-apps\my-framework\.venv\Scripts\pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
D:\ai-apps\my-framework\.venv\Scripts\pip install transformers diffusers accelerate

# 3. 零前缀直接运行（IDE、终端、子进程均自动生效）
D:\ai-apps\my-framework\.venv\Scripts\python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
```

> **重要避坑（Embedded Python / 隔离参数）**：
> - `vf venv` 要求目标目录具有标准 `Lib\site-packages` 结构。若目标框架自带 **Embedded Python**（如 `python_embeded` 带 `python312._pth`），或者启动命令带了 `-I` / `-S` / `-E`（禁用 `site` 或忽略 `PYTHONPATH`），`.pth` 与 `sitecustomize.py` **不会自动触发**！
> - 遇到便携版/Embedded Python 时，请改用 **方式 B（`vf python_embeded\python.exe ...`）**，且避免传 `-I` / `-E`；若无法去掉 `-s`（仅禁 user-site，不影响 `sitecustomize.py`），`-s` 是安全的。
> - 如需临时在一个已绑定 `vf venv` 的环境中关闭 VF，设 `$env:VF_VENV = "0"`，或执行 `& $VF venv --off <DIR>` 移除。

### 方式 B：`vf <program> [args...]`（推荐用于原生 C++/Rust 程序与便携版 Python）

**适用**：`llama.cpp`（官方 `win-cuda-13.5-x64` 预编译包）、`ollama`、ComfyUI portable、ONNX Runtime C++ 工具、任何外部 `.exe`。

```powershell
$env:PATH = "C:\Users\skynet\.gemini\antigravity\scratch\volta-forever-win\dist\win;$env:PATH"

# 示例：直接运行官方 CUDA 13.5 编译的 llama.cpp
vf D:\tools\llama-cuda135\llama-server.exe -m D:\models\model.gguf -ngl 99 --port 8080
```

> `vf.exe` 会以 `CREATE_SUSPENDED` 启动进程并注入 `vf_inject.dll`，且通过 `CreateProcessW` hook 自动让所有子进程继承 VF 能力（可用 `$env:VF_NO_INHERIT = "1"` 关闭子进程继承）。

### 方式 C：`vf shell [pwsh|cmd]`（适合交互式构建、安装与多步调试）

```powershell
& "C:\Users\skynet\.gemini\antigravity\scratch\volta-forever-win\dist\win\vf.exe" shell
# 进入 [vf] PS > 提示符后，当前终端及所有派生命令全部运行在 VF 环境下
```

### 方式 D：`vf deploy <APP_DIR>`（无进程注入的 Drop-in DLL 部署）

**适用**：被安全软件拦截 `CreateRemoteThread` 注入、或作为 Windows 服务运行的纯原生 C++ 可执行程序目录。

```powershell
& $VF deploy D:\ai-apps\my-native-engine\bin
# 卸载清理：
& $VF deploy --off D:\ai-apps\my-native-engine\bin
```

> **局限**：`vf deploy` 只拷贝 `nvcuda.dll`、`nvJitLink_130_0.dll` 及 `forward\*.dll` 到目标目录，**不含 `vf_inject.dll`**（无子进程注入与 `RtlExitUserProcess` 进程退出保护）也**不自动注入 `python\` Hook**。Python 框架请优先用方式 A 或方式 B。

---

## 4. 各类 AI 框架部署配方（Framework Playbooks）

### 4.1 V100 + VF 的真实算力画像（指导精度与量化选型）

部署新框架选模型精度（FP32 / FP16 / BF16 / FP8 / NF4 / INT8）时，务必遵循 V100 在本环境下的实测性能特性：

| 精度 / 算子 | 单卡实测性能 | 给 Agent 的选型建议 |
|---|---|---|
| **FP16 (FP32 累加)** | **85.4 – 91.1 TFLOPS** | **最稳最快首选**（等效 RTX 4080 / A10） |
| **BF16 (FP32 累加)** | **66.2 – 79.9 TFLOPS**（Decode **849 GB/s**） | **完全可用且极快**（默认已开 `VF_CUBLAS_BF16_TC_FAST`，等效 RTX 5070 Ti），不再需要强行把 BF16 模型魔改成 FP16 |
| **FP8 (`E4M3`/`E5M2`)** | **73.5 – 86.8 TFLOPS**（`_scaled_mm` / `_scaled_mm_v2`） | **极度推荐用于显存受限的大模型**（16GB 单卡显存减半且保持 FP16 TC 满速；但 Blockwise 128×128 仅 ~26.4 TF） |
| **4-bit (`bitsandbytes` NF4 / NVFP4)** | **NF4 81.3 TF** / **NVFP4 65.5 eff TF** | 16GB 单卡跑 14B~32B 模型首选；`bitsandbytes 0.50.2+cu130` 零补丁 206/206 cubin 100% 翻译通过 |
| **INT8 (`W8A8`)** | **75.1 – 84.8 TOPS**（Decode **728 GB/s**） | 零误差 INT8-in-FP16-TC，超过原生 `dp4a` 上限 |
| **FP32 (CUDA Core)** | **~12.25 TFLOPS**（无 TF32） | **尽量避免用纯 FP32 跑大矩阵前向**，仅用于 LayerNorm/SoftMax/数值敏感小算子 |
| **原生 `sm_70` FA2 (`F.sdpa`)** | **46.4 TF** (FP32 累加) / **61.9 TF** (FP16 累加) | 开箱自动接管 `F.scaled_dot_product_attention`（支持 Dense & Causal、GQA、`D=64/128`、seq ≥ 256） |

### 4.2 PyTorch 生态框架（Transformers / Diffusers / Audio / Video）

1. **推荐基础配置**：直接用 `vf venv` + PyTorch `cu130`。以下优化**默认自动生效**，无需额外配置：
   - cuBLAS / cuBLASLt 的 BF16 TC、FP8 TC、INT8 TC 与高带宽 Decode GEMV；
   - `torch._scaled_mm` 与 PyTorch 2.14 `aten::_scaled_mm_v2`（FP8 矩阵乘）；
   - `torch.nn.functional.scaled_dot_product_attention` 推理自动路由至 `vf_flash_attn_sm70.dll`（带完整 `requires_grad` / `attn_mask` / `dropout` / `torch.compile` 守卫，训练或带自定义 mask 时自动安全回退原实现）；
   - `PYTORCH_CUDA_ALLOC_CONF` 默认设为 `max_split_size_mb:128,garbage_collection_threshold:0.8` 减少 16GB 显存碎片。
2. **如果框架使用 Triton 算子或 `torch.compile(backend="inductor")`**（例如 SageAttention、Flux/DiT 编译、自定义 Triton kernel）：
   - 安装 `triton-windows`（参考 `.venv-cu130` 已验证版本 `triton-windows` / Triton `3.9.0`）；
   - 显式开启两个 Opt-in 环境变量：
     ```powershell
     $env:VF_TRITON_TC = "1"
     $env:VF_TORCH_BF16_INDUCTOR = "1"
     ```
   - 注意：首次运行会编译并缓存 Triton kernel，耗时数秒到数十秒属正常现象。
3. **Attention 后端优先级（非常重要）**：
   - **第一选择（默认）**：PyTorch 原生 **SDPA**（框架参数通常为 `attn_implementation="sdpa"`）。VF 会自动把符合条件的调用路由给原生 `sm_70` FlashAttention-2，零溢出、无精度漂移，46.4–61.9 TF。
   - **第二选择**：**SageAttention**（需开 `VF_TRITON_TC=1`，实测 40.25 TF）。
   - **第三选择**：`xformers` 或 `eager`/`math`。
   - **禁止强装**：不要强行使用 Dao-AILab 的 **`flash-attn` (FA2/FA3 预编译 `sm_80+` C++ wheel)**，它包含未覆盖的 `sm_80` 异步指令/stub，会导致报错或直接拒绝。若框架硬编码 `import flash_attn`，请通过配置切换至 `sdpa`。

### 4.3 需要从源码编译 CUDA C++ 扩展的框架（`nvcc` / `setup.py` / CMake）

如果新框架没有预编译 wheel、必须本地编译 CUDA 扩展（如 `causal-conv1d`、`mamba-ssm`、自定义算子库）：

1. **优先原生编译 `sm_70`**（本机已装完整 CUDA 12.9 与 MSVC Build Tools）：
   ```powershell
   $env:TORCH_CUDA_ARCH_LIST = "7.0"
   ```
2. **如果源码宏检查强制要求 `sm_75+` 或 `sm_80+`（例如代码里写了 `#if __CUDA_ARCH__ >= 750` 或使用了 `sm_75` PTX）**：
   - **务必保留 PTX**，让 VF 在运行时把 PTX 降级编译到 Volta，**切忌只编译 `sm_80` cubin 而丢弃 PTX**：
     ```powershell
     # PyTorch 扩展：
     $env:TORCH_CUDA_ARCH_LIST = "7.5+PTX"
     # 或 CMake / nvcc：
     # -gencode arch=compute_75,code=compute_75
     ```
3. **检查 CUDA 版本校验**：PyTorch `cu130` 编译扩展时会校验本地 `nvcc` 版本（本机系统 `nvcc` 为 12.9）。若 `torch.utils.cpp_extension` 因 `12.9 != 13.0` 拒绝编译，可在编译阶段评估是否需要放宽小版本检查或改用纯 Triton/PyTorch 实现。

### 4.4 原生 C++ / GGML 推理引擎（llama.cpp / Ollama / ONNX Runtime / ninfer）

- 直接下载官方最新的 Windows **CUDA 13.x** 预编译包，用 `vf <exe>` 启动即可（`llama.cpp b12843 win-cuda-13.5-x64` 已验证 100% 运行，FlashAttention ON、CUDA Graphs ON、31/32 greedy token 与 CPU 严格一致）。
- 若框架支持选择执行提供程序（如 ONNX Runtime），安装 `onnxruntime-gpu` 对应的 CUDA 12/13 wheel，并在 `vf` / `vf venv` 下运行；注意避免拉入未测试的 TensorRT 10 `sm_80+` 专有引擎缓存。

### 4.5 多卡（3 × V100）部署注意事项

- **Windows 无原生 NCCL**：Linux 下基于 `libnccl.so.2` 的多卡张量并行（如原版 Linux vLLM/SGLang 多卡 NCCL）在 Windows 上不可直接套用。
- **Windows 下可行的多卡策略**：
  1. **HF Accelerate / Diffusers 流水线并行**：`device_map="auto"` 或显式指定 `max_memory={0: "13GiB", 1: "15GiB", 2: "15GiB"}`（GPU 0 预留 2–3 GiB 给 WDDM 桌面）。
  2. **原生 CUDA P2P / 跨卡拷贝引擎**：如 `ninfer`、手写 `cudaMemcpyPeerAsync` 引擎可直接利用多卡（优先把计算卡配在 `1,2` TCC 卡上）。
  3. **多实例数据并行**：用 `CUDA_VISIBLE_DEVICES=1` 和 `CUDA_VISIBLE_DEVICES=2` 各起一个独立推理服务实例，上层做负载均衡，零通信开销。

---

## 5. 环境变量权威速查表（核对自源码）

### 5.1 默认开启的加速开关（非 `VF_SAFE=1` 时自动生效）

| 环境变量 | 默认值 | 作用 | 关闭方法 |
|---|---|---|---|
| `VF_CUBLAS_BF16_TC_FAST` | `1` | 单趟 BF16 Tensor Core（~80 TF）+ `MLP=4` BF16 Decode GEMV（~849 GB/s） | 设 `=0`（退回切片模式或 12.9） |
| `VF_CUBLAS_INT8_TC` | `1` | 零误差 INT8-in-FP16-TC（`K_slice=1024`，零精度损失） | 设 `=0` |
| `VF_CUBLAS_FP8` | `1` | cuBLASLt FP8 直接路由至 `vf_cublas_bf16.dll`（~86 TF） | 设 `=0` |
| `VF_CUBLAS_FUSED_8BIT` | `1` | 自动融合 8-bit 反量化与矩阵乘（`0`=关, `1`=自动, `2`=强制） | 设 `=0` |
| `VF_TORCH_SCALED_MM` | `1` | Hook `torch._scaled_mm` 与 `aten::_scaled_mm_v2` | 设 `=0` |
| `VF_SM70_FLASH_ATTN` / `VF_UNIVERSAL_SDPA` | `1` / `1` | Hook `F.scaled_dot_product_attention` 到原生 `sm_70` FA2（默认 `VF_SM70_FA_MIN_SEQ=256`，`VF_SM70_FA_FP32_ACC=1`） | 任一设 `=0` |
| `VF_FP8_DIRECT_FP16` / `VF_NVFP4_SCALED_FP16` | `1` / `1` | FP8/NVFP4 直通 FP16 TC 加速路径 | 设 `=0` |
| `VF_AMPERE_EXTENDED` / `VF_SASS_INT8_TC` / `VF_LIST_SCHEDULE` / `VF_COMPACT_OCCUPANCY` | `1` | `sm_80` 扩展 SASS 翻译、IMMA->HMMA 降级、指令重排与防溢出优化 | 对应设 `=0` |

### 5.2 按需开启的 Opt-in 加速开关（默认关闭）

| 环境变量 | 推荐设置 | 作用与适用场景 |
|---|---|---|
| `VF_TRITON_TC` | `1` | **Triton 加速必开**：让 Triton 3.9 `tl.dot` 走零溢出 `sm_70` Tensor Core（FP16 提速 `13×`、SageAttention 必需） |
| `VF_TORCH_BF16_INDUCTOR` | `1` | 绕过 PyTorch Inductor 的 `sm >= 8.0` BF16 门禁，使 `torch.compile` 支持 BF16 模型 |
| `VF_CUBLAS_INT8_TC_FAST` | `1` | 取消 INT8 TC 的 `K_slice=1024` 切片以冲击极速（大 `K` 极端饱和值时注意校验精度） |
| `VF_CUBLAS_FP16_ACC` | `1` | 允许 FP16 GEMM 使用 FP16 累加（仅在对累加精度不敏感的纯推理中开启） |
| `VF_SM70_FA_FP32_ACC` | `0` | 将非因果（Dense）`sm_70` FA2 切为 FP16 累加（`46.4 TF -> 61.9 TF`；Causal 模式始终保持 FP32 累加） |
| `VF_SM70_FA_MIN_SEQ` | 如 `64` / `128` | 调整通用 SDPA 触发原生 FA2 的最小序列长度阈值（默认 `256`） |

### 5.3 安全门禁、能力伪装与诊断排错开关

| 环境变量 | 设置值 | 作用 |
|---|---|---|
| **`VF_SAFE`** | **`1`**（严格等于 `1`） | **严格零误差基准门禁**：一键关闭全部非逐比特一致的加速路径、扩展翻译和 Python Hook。**用于定位“结果不对是框架本身问题还是 VF 优化引起”的黄金开关！** |
| `VF_LOG_LEVEL` | `0`~`3`（默认 `1`） | 设为 `2` 可打印每个被适配的 cubin/PTX、每个调用方看到的 Compute Capability 与拦截详情 |
| `VF_SUMMARY` | `1` | 程序退出时打印翻译、拦截、回退的汇总统计 |
| `VF_TRACE_LAUNCH` / `VF_FAULT_TRACE` | `1` | 追踪每次 kernel 启动与异常故障点（严重卡死/illegal memory access 排错用） |
| `VF_TRANSLATE_DUMP` | `<目录路径>` | 将送入翻译器的原始 SASS/cubin 转储到磁盘，配合 `vf-translate.exe` 离线分析 |
| `VF_CAPABILITY` | 如 `8.0` | **谨慎使用**：修改对直接调用方报告的算力版本（默认 CUDA 13 调用方看到 `7.5`，原生 Volta 代码看到 `7.0`） |
| `VF_CAPABILITY_ALL` | `1` | **高危！默认勿开**：强制 CUDA Runtime 与 PyTorch 也看到 `VF_CAPABILITY`。在 PyTorch 中设为 `8.0` 会导致其选中 `sm_80` stub attention kernel 并被 VF 拒绝（error 218），除非你已接管全部受影响算子并完整验证输出 |

---

## 6. 5 分钟冒烟验证与排错手册

### 6.1 部署新环境后的标准冒烟自检

每建好一个新框架的 venv，立刻跑这段自检（应在 10 秒内以 `exit code = 0` 退出）：

```powershell
# 1. 确认底层 VF 组件健康
C:\Users\skynet\.gemini\antigravity\scratch\volta-forever-win\dist\win\vf.exe doctor

# 2. 在新 venv 中验证 PyTorch + BF16 + FP8 + 通用 FA2 + 干净退出
$env:CUDA_VISIBLE_DEVICES = "1"   # 优先用 TCC 卡
D:\ai-apps\my-framework\.venv\Scripts\python -c @"
import torch, torch.nn.functional as F
print('torch:', torch.__version__, 'cuda:', torch.version.cuda)
print('device:', torch.cuda.get_device_name(0), 'cap:', torch.cuda.get_device_capability(0))
# BF16 GEMM (应走 vf_cublas_bf16.dll)
a = torch.randn(1024, 1024, device='cuda', dtype=torch.bfloat16)
b = torch.randn(1024, 1024, device='cuda', dtype=torch.bfloat16)
c = a @ b
assert torch.isfinite(c).all()
# FP8 _scaled_mm
af = a.to(torch.float8_e4m3fn)
bf = b.to(torch.float8_e4m3fn).t()
sa = torch.tensor(1.0, device='cuda')
sb = torch.tensor(1.0, device='cuda')
out_fp8 = torch._scaled_mm(af, bf, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
assert torch.isfinite(out_fp8).all()
# Universal sm_70 FA2 (stderr 应打印 Universal F.scaled_dot_product_attention sm_70 FA2 ACTIVE)
q = torch.randn(1, 8, 512, 128, device='cuda', dtype=torch.float16)
k = torch.randn(1, 8, 512, 128, device='cuda', dtype=torch.float16)
v = torch.randn(1, 8, 512, 128, device='cuda', dtype=torch.float16)
o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
assert torch.isfinite(o).all()
print('ALL SMOKE CHECKS PASSED')
"@
Write-Host "ExitCode=$LASTEXITCODE"
```

### 6.2 常见报错速查与处理策略

| 现象 / `[volta-forever]` 日志 | 真实原因 | 正确处理方式 |
|---|---|---|
| `kernel NAME cannot run on this GPU and is not given to the program` (`CUDA_ERROR_INVALID_PTX` / `218`) | 该 kernel 使用了 V100 物理不存在且 VF 未模拟的指令（如 `sm_90` TMA/WGMMA、`sm_80` 特定 `cp.async` 变体），或寄存器超限 | 1. 切换框架算子后端（例如 `flash_attn` -> `sdpa` / `eager`）<br>2. 若是自编译扩展，改用 `7.0` 或 `7.5+PTX` 重编<br>3. 若需向 VF 补充指令支持，开 `VF_LOG_LEVEL=2` + `VF_TRANSLATE_DUMP` 记录最小复现 |
| `kernel NAME has no code in its image (...): its body is a trap and nothing else` (`error 218`) | 程序选了只给其他架构编译的空壳 stub kernel（最常见原因：开了 `VF_CAPABILITY=8.0` + `VF_CAPABILITY_ALL=1` 导致 PyTorch 调用 `sm_80` stub） | **取消 `VF_CAPABILITY_ALL`**，回到默认能力报告；或在框架侧改用兼容后端 |
| `named symbol not found` (`error 500`) | 跨架构拉取的 `sm_80` kernel 依赖了原镜像数据段或未支持翻译 | 去掉 `VF_CAPABILITY` 覆盖，或切换框架 kernel 实现 |
| 输出乱码 / NaN / 图像发灰 / 精度偏差 | 可能是新框架触发了某个激进路径（FP8/BF16/Triton/FA2）的边界情况 | **立刻用 `$env:VF_SAFE = "1"` 重跑同一输入做对照**！<br>• 若 `VF_SAFE=1` 正常：说明是某个加速开关触发，二分关闭 `VF_TRITON_TC` / `VF_UNIVERSAL_SDPA` / `VF_CUBLAS_BF16_TC_FAST` / `VF_CUBLAS_FP8` 即可精确定位<br>• 若 `VF_SAFE=1` 也异常：说明是框架配置、权重精度或显存溢出本身的问题 |
| 进程跑完结果正确但退出时崩溃/卡死（非零退出码） | 未使用 `vf_inject.dll`（例如误用 `vf deploy` 或手改 `PATH` 加载了 `nvcuda.dll`），缺少 `RtlExitUserProcess` 卸载保护 | 改用 `vf venv` 或 `vf <program>` 启动 |
| 首次启动卡顿几十秒甚至几分钟 | 首次将大体积 `sm_75/80` fatbin 翻译到 `sm_70` 或编译 Triton kernel | 正常现象，结果会写入 `%LOCALAPPDATA%\volta-forever\proxy` 缓存，第二次启动秒开。可设 `VF_LOG_LEVEL=2` 观察进度 |
| PyTorch 报 `RuntimeError: CUDA error: unspecified launch failure`（仅在 GPU 0 出现） | GPU 0 为 WDDM 模式，单个超长 kernel 超过 2 秒触发 Windows TDR 复位 | 改用 `$env:CUDA_VISIBLE_DEVICES = "1"` 或 `"1,2"`（TCC 模式无 TDR） |
| 16GB 显存 OOM | V100 单卡仅 16GB，大上下文或 FP32 权重容易爆显存 | 1. 启用 FP8 / NF4 / BF16 量化与 CPU offload / gradient checkpointing<br>2. 利用 3 卡流水线（GPU 0 留 3GB 余量，GPU 1/2 各 15GB）<br>3. 检查 `PYTORCH_CUDA_ALLOC_CONF` 是否被框架覆盖 |

---

## 7. 若后续需要重新编译 VF 本身（通常无需操作）

只有在明确需要给 VF 增加新的 PTX/SASS 翻译规则、新算子或修改 `python\volta_forever_torch.py` 时，才需要动源码仓库（`C:\Users\skynet\.gemini\antigravity\scratch\volta-forever-win`）：

- **只改了 `python\*.py`**：需要同步复制到 `dist\win\python\`（或跑一次 `scripts\build-win.ps1`），注意确认修改不破坏其他已验证框架（尤其是 `VF_SAFE=1` 门禁）。
- **完整重编顺序**：
  ```powershell
  cd C:\Users\skynet\.gemini\antigravity\scratch\volta-forever-win
  # 1. 若修改了 CUDA kernel（crates\vf-fwdgen\bf16tc\*.cu）
  powershell -ExecutionPolicy Bypass -File scripts\build-bf16-kernels.ps1
  # 2. 重编全部 Rust 组件、22个 forwarding DLL 并同步到 dist\win\
  powershell -ExecutionPolicy Bypass -File scripts\build-win.ps1
  # 3. 回归单元测试（必须 0 warnings 全绿）
  $env:RUSTFLAGS = "-D warnings"
  cargo test --workspace
  ```
- **工作区纪律**：提交或修改前先执行 `git status`，勿覆盖仓库中已有的用户未提交 WIP 文件，且绝不可将任何 NVIDIA 专有头文件/DLL 提交入库。
