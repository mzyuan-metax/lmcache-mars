# AGENTS.md — lmcache-mars

> 面向 AI agent 与开发者：本仓库是什么、如何编译与测试、迁移概要，以及实机关键坑。
> 本文件不含厂商源码细节与运维凭据。

## 1. 仓库概述

- **项目**：LMCache（LLM 推理 KV cache 管理层），内部版本线 **0.5.4**
  （上游 tag `v0.5.4`，2026-08；wheel 版本由 `SETUPTOOLS_SCM_PRETEND_VERSION` 承载）。
- **Mars 版本**：`lmcache0.5.4-hpcc3.10.2.6`（wheel 文件名中 PEP 440 规范化为
  `+lmcache0.5.4.hpcc3.10.2.6`，pip 显示回连字符形态，二者同义）。
- **目标栈**：Mars HTHPCC（hpcc），GPU 架构 htcore1000/htcore1500（Mars GPU）；
  torch 基线 2.13.1（H2D 修复版）、triton 3.6、Python 3.12。
- **迁移概要**：上游为中立 Python 源码 + 标准 CUDA/C++ 扩展，**无命名空间迁移需求**。
  Python 面零改动直接对齐；C++/CUDA 面经 cu-bridge（nvcc→cucc→htcc）构建；
  源码适配仅 2 处（见 §5.1/§5.2，均为死代码/不可移植 PTX 的守护性处理）。
  平台检测零改动：目标栈 `torch.cuda` 可用 → 上游平台抽象层自动选择 cuda 后端。
- **分支**：`main`（基线）+ `0.5.4`（版本分支），孤儿单提交。

## 2. 迁移规则与工具（固化在技能，本文件不赘列）

- **转换 CLI**：`mars-hpcc-convert` 技能（本包未用到——上游为中立命名，
  无厂商栈命名迁移需求）。
- **权威规则表**：`mars-hpcc-vllm` 技能 `references/rules.json`。
- **本包迁移案例**：无符号替换；适配点全部为构建/内核可移植性级别（§5）。

## 3. 目录结构

- `lmcache/` — Python 核心包（v1 缓存引擎、存储后端、集成层、平台抽象层）
- `lmcache/v1/platform/` — 平台抽象层（DeviceSpec 注册表 + cuda/cpu 等后端 + torch_ops 纯 torch 回退）
- `csrc/cuda/` — CUDA 扩展源码（`lmcache.cuda_ops`：KV 传输/flash 提取回填/RoPE-K/AC 编解码/pinned 内存）
- `csrc/lmcache_native/` — 纯 C++ 扩展（位图/TTL 锁/模式匹配/fold/事件通知器）
- `csrc/storage_backends/` — Redis/文件系统连接器 C++ 扩展
- `setup_extensions/` — 策略驱动构建（BuildPolicy + cuda/rocm/musa/sycl profile + 存储后端 profile）
- `tests/` — 上游测试套件（本仓验证门禁载体）
- `operator/` — K8s operator（Go，不随 wheel 构建）；`rust/raw_block` — 可选 Rust io_uring 组件（不随 wheel 构建）
- `examples/`、`docs/`、`docker/`、`benchmarks/` — 上游示例/文档/容器/基准（原样保留）

## 4. 构建指南

### 4.1 前置（SDK / torch / 工具链）

- HTHPCC SDK（`/opt/hpcc`）+ cu-bridge（`/opt/hpcc/tools/cu-bridge`）
- cu-bridge 包装目录 `~/fa-cudir`（`bin/nvcc`、`bin/gnu` → `cucc`；`include` → SDK 头；
  `lib64/libcudart.so → libhcruntime.so`、`lib64/libcuda.so → libruntime_cu.so`）
- 目标栈 torch（2.13.1 基线，含 triton 3.6）；Python 3.10–3.13（实测 3.12）
- 构建期 Python 依赖：`setuptools_scm`、`ninja`、`packaging`、`wheel`、torch
  （`--no-build-isolation` 模式，构建环境直接提供）
- 运行期依赖（完整清单见 `requirements/common.txt`，wheel 元数据原样保留）：
  离线安装用 `--no-deps` + 预置 wheelhouse；`numba`（+`llvmlite`、`numpy<=2.2.6`）
  是 `import lmcache` 的硬依赖（`torch_ops` 模块级 `from numba import njit`），
  缺失时 lmcache 降级为 CLI-only 模式

### 4.2 环境变量（完整 export 块）

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HOME/fa-cudir
export CUDA_PATH=$HOME/fa-cudir
export HPCC_CLANG_PATH=/opt/hpcc/htgpu_llvm/bin
export PATH=$HOME/fa-cudir/bin:/opt/hpcc/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export PYTORCH_NVCC=$HOME/fa-cudir/bin/nvcc
# 构建开关
export BUILD_WITH_CUDA=1            # 显式选择 CUDA profile（无回退）
export TORCH_CUDA_ARCH_LIST=8.0     # 单 arch 确定性构建
export MAX_JOBS=16                  # 共享机错峰
export SETUPTOOLS_SCM_PRETEND_VERSION="0.5.4+lmcache0.5.4-hpcc3.10.2.6"
```

### 4.3 编译器包装目录

cu-bridge 包装器（`nvcc`/`gnu` → `cucc`）按 `mars-hpcc-offline-build` 技能
`scripts/setup_cubridge.sh` 口径搭建；`CUDA_HOME` 直指包装目录本尊
（不要软链 cucc/nvcc 进中转目录——驱动依赖自身目录定位 conf）。

### 4.4 构建步骤（命令 + 产物）

```bash
cd lmcache-mars
BUILD_WITH_CUDA=1 TORCH_CUDA_ARCH_LIST=8.0 \
  python -m pip wheel . --no-build-isolation --no-deps -w dist
# 产物：dist/lmcache-0.5.4+lmcache0.5.4.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
# 含 4 个扩展：lmcache_native / lmcache_redis / lmcache_fs / cuda_ops
```

- 隔离 venv 口径：`python -m venv --system-site-packages`（基 interpreter 指向
  含 torch 的环境），torch 等基线依赖只读继承，严禁向基线环境 pip install
- 安装：`pip install --no-index --no-deps dist/lmcache-*.whl`
- 全机构建实测：4 扩展 + 730 文件，wheel ≈3.0MB，十余分钟（MAX_JOBS=16）

### 4.5 内存/资源提示

- 上游测试 `test_extract_and_load_back` 单次申请 4GB pinned + 数 GB GPU 缓存，
  多参数化用例串行执行；共享机注意显存占用
- htcc 编译单 TU 内存可观，`MAX_JOBS` 按机器内存裁剪（16 为共享机安全值）

## 5. 已知问题与规避（实机编译总结）

1. **`cuda_fp8.h` 与 torch 构建标志冲突**：目标 SDK 的 `cuda_fp8.h` shim
   （`hpcc_fp8_impl.hpp`）在低 arch 回退路径使用 `__half` 比较运算符，与 torch
   cpp_extension 的 `-D__CUDA_NO_HALF_OPERATORS__` 等标志组合产生
   "use of overloaded operator '>' is ambiguous" 编译错误。该头文件在本树为
   **死包含**（csrc 无任何 fp8 符号使用）。→ 规避：包含点加 `LMCACHE_INCLUDE_CUDA_FP8`
   守护宏（默认关），见 `csrc/cuda/mem_kernels.cu`。
2. **内联 PTX 不可移植**：`mp_mem_kernels.cu` 的 `ld_cs`/`st_cs` 使用
   `ld.global.cs.v4.u32`/`st.global.cs.v4.u32` 内联 PTX + `"l"` 64 位地址约束
   （htcc asm 约束仅 32 位整型；cu-bridge 无 PTX 指令级翻译；且 cu-bridge 将
   `-gencode` 翻译为 `-D__CUDA_ARCH__=700`，`#ifdef __CUDA_ARCH__` 分支必编译）。
   → 规避：两函数替换为普通向量访问（`.cs` 仅为缓存流提示，无语义变化），
   见 `csrc/cuda/mp_mem_kernels.cu` 注释。
3. **slot_mapping 重复条目是契约外输入**：native 内核无重复 slot 原子性，
   重复条目时块调度胜出顺序与 torch 顺序赋值不一致 → 对拍必"失配"。
   → 规避：测试/探针一律使用唯一 slot（上游测试用 `random.sample`）。
   本条曾误导排查方向（疑似 blockDim/64-lane warp 问题，二分实证与 blockDim 无关）。
4. **pytest 源树遮蔽已装 wheel**：从源码树根运行 pytest 时本地 `lmcache/` 包
   （无 .so）遮蔽 site-packages 安装态。→ 规避：将已安装 .so 拷入源树
   （`site-packages/lmcache/*.so` → `src/lmcache/`），或从中立目录运行。
5. **`calculate_cdf` dtype 契约**：文档写 uint8，实现为
   `packed_accessor64<int8_t, 3>` → 输入必须 **int8**；且 `num_bins < 64`
   （MAX_BINS_SUPPORTED）。AC 编解码往返（encode→decode）位级一致。
6. **native 内核的主机内存输入必须 pinned/registered**：
   `get_kernel_ptr` 对 CPU 张量走 `cudaHostGetDevicePointer`，非 pinned 输入抛
   "Host tensor not registered/pinned (or bad ptr)"。纯 torch 回退无此约束
   （行为差异，调用方须知）。
7. **numba 硬依赖**：`import lmcache` 计算后端加载链模块级导入 numba；
   缺失时静默降级 CLI-only（`lmcache.device_ops` 不存在）→ 下游
   `from lmcache import device_ops` 报 ImportError。离线部署务必带 numba。
8. **事件 IPC 平台缺口**（非编译问题，见 §7）：`torch.cuda.Event.ipc_handle()`
   在目标栈抛 invalid configuration argument；`record()`/`synchronize()` 正常。

## 6. 验证状态（真卡已完成）

**上游测试套件（Mars GPU 真卡，隔离 venv；2026-12-24 功能测试闭环全量）**：

| 套件 | 结果 |
|---|---|
| `tests/v1/lmcache_native/` + `platform/test_device_ops.py` + `test_cuda_ops_parity.py` + `test_config.py` + `platform/test_event_ipc*.py` | **514 passed, 2 skipped**（skip=非 CUDA 设备专属用例） |
| `tests/v1/test_mem_kernels.py`（native 数值 oracle：提取/回填、单层/多层传输全格式、memcpy_async） | **56 passed** |
| `tests/v1/test_fused_rerope.py` | **2 passed** |
| `tests/v1/test_torch_ops.py`（torch_ops vs cuda_ops 场景对拍） | **96 passed** |
| `tests/v1/test_mp_mem_kernels.py`（mp 块 KV 传输，守护适配 #2 行为确认） | **64 passed** |
| cache engine core（`test_cache_engine/connector/manager/gpu_connector/connector_discovery/ec_connector`） | **153 passed, 4 skipped** |
| `tests/cli/`（CLI 全子面；air-gapped 离线守护后） | **631 passed**（一次退出时段错误未复现，KNOWN-ISSUES mars/docs #9） |
| `tests/v1/cache_controller/` + `lookup_client/` | **228 passed, 9 skipped** |
| storage local 后端族（local_cpu/local_disk/fs_connector/fs_native/path_sharder/audit/batched_message_sender） | **113 passed** |
| 根测试（serde/utils/banner/observability/usage_telemetry） | **176 passed, 1 xpassed** |
| 上游套件合计 | **2033 passed, 15 skipped, 1 xpassed, 0 failed** |

**结构化套件（`mars/tests/`，batch2 + 修复复跑 + 补充批次，全 EXIT=0）**：平台后端 6 /
KV 引擎 e2e 3 / 守护适配 5 / CLI 面 6 / 服务 API 2（socket 协议 HEALTH/PUT/GET/EXIST
位级往返 + controller HTTP openapi 面）；补充批次 valkey connector 66 /
internal_api_server 104 / mp_coordinator 310——结果见 `mars/reports/` 与
`mars/docs/PORT-HISTORY.md`「功能测试闭环」。

**测试覆盖明细（五类中涉及三类）**：

| 类别 | 覆盖率 | 清单 |
|---|---|---|
| 函数 API | 27/36 = 75%（四态：支持 27 / 不支持 9 / 初判不支持 4 待深挖） | `mars/reports/api-coverage.md`、明细 `mars/docs/api-support-list.md` |
| CLI | 15/15 = 100%（初判不支持 1：真实服务端到端面） | `mars/reports/cli-coverage.md`、明细 `mars/docs/cli-surface-list.md` |
| 服务 API | 11/12 = 92%（初判不支持 2） | `mars/reports/service-api-coverage.md`、明细 `mars/docs/service-api-list.md` |

复现入口：`bash mars/tests/run_all.sh`（GPU 排队口径见
`mars/docs/test-usage.md`）；测试方法/脚本用法见 `mars/docs/test-usage.md`。

**自研探针对拍（cuda_ops native vs torch_ops 纯 torch 参考，位级/容差）**：

| 项 | 结果 |
|---|---|
| 平台检测（torch_device_type=cuda 自动选择、CudaDeviceOps native bound） | PASS |
| `load_and_reshape_flash`（GPU→pinned CPU，D2H） | 位级一致 |
| `reshape_and_cache_back_flash`（GPU→GPU 与 pinned→GPU，K/V） | 位级一致（唯一 slot） |
| `single_layer_kv_transfer` H2D / D2H（NL_X_TWO_NB_BS_NH_HS） | 位级一致 |
| `rotary_embedding_k_fused` fp16(neox)/bf16(GPT-J) | fp16 max\|diff\|=7.8e-3（容差内）；bf16 位级一致 |
| AC 编解码：`calculate_cdf`+`encode_fast_new`+`decode_fast_new`+往返 | 全位级一致 |
| pinned 分配 + H2D（pinned→GPU） | 位级一致 |
| `get_gpu_pci_bus_id` | 返回真实 bus id（与 ht-smi 一致） |
| stderr HCR 错误 | **0**（全部测试/探针运行） |

**构建产物**：`lmcache-0.5.4+lmcache0.5.4.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl`
（≈3.0MB；sha256 见发布台账）。`pip install` 实测可解析（版本标识规范化见 §1）。

**厂商参照取证结论**（调用方须知）：
- 厂商预编 lmcache wheel 在本机**不存在**（wheel 目录、全盘 find、sglang-mars/vllm-mars
  镜像 pip list 三查均无）→ 无 oracle 对拍轨，替代轨=厂商栈集成代码契约语义参考。
- 厂商栈版本 pin 证据：vllm-mars-0.32 树 `requirements/hpcc_private.txt` 载
  `lmcache==0.5.3+hpcc3.8.2.201`（厂商自建线，旧 SDK 代际）→ 本仓 0.5.4 线
  为任务定调版本（上游 v0.5.4 tag 直接对齐）。
- 厂商栈 vllm 0.35 代集成代码（lmcache_connector/lmcache_integration）引用的
  `lmcache.config.LMCacheEngineMetadata` 在 0.5.x 线不存在（含 v0.5.9 亦无）→
  该代集成契约指向更新的 lmcache 代际；本仓 0.5.4 线的集成面以
  `lmcache/integration/vllm/`（vllm_v1_adapter 等）为准，契约漂移如实记录。

## 7. 已知限制 / 边界

- **跨进程事件 IPC 不可用**：`torch.cuda.Event.ipc_handle()` 目标栈不支持
  （`record` 正常，IPC 导出抛 invalid configuration argument）。影响：mp
  （多进程）架构中依赖事件 IPC handle 的跨进程同步路径（qstore/blend 等）
  不可用；上游代码有 `hasattr(from_ipc_handle)` 守护，优雅降级不崩溃。
  单进程缓存引擎与不依赖事件 IPC 的路径不受影响。
- **D2H DMA → CPU 读取缓存一致性**：`wcudaMemcpyAsync` D2H 写入主机 pinned
  内存后，数据落内存（设备侧/后续 DMA 读取可见），但主机侧 CPU 读取可能看到
  陈旧缓存行（复现：D2H 128KB 后 ctypes 读回不等，0.2s 后重读仍不等；同缓冲
  H2D 读回位级正确）。平台级语义（厂商同款运行时会遇到），主机侧回读需
  缓存失效手段或经设备侧消费。
- **量化面**：AC 算术编码压缩（cachegen）位级验证通过；KV 数据搬运为 dtype
  不可知字节级处理（fp16/bf16/int8 等任意 KV dtype 搬运不受硬件门控影响）；
  分布式 serde 的 fp8/turboquant/asym-k16-v8 压缩路径在树内但**未验证**
  （分布式模式不在验证范围；fp8/fp4 计算路径非硬件支持范围）。
- **可选后端未启用**：nixl、GDS（cufile-python）、S3（awscrt）、BigTable、
  SageMaker HyperPod 等存储后端依赖不适配/未安装（wheel 元数据保留上游依赖
  清单，离线安装 `--no-deps`）；`rust/raw_block`（Rust）与 K8s operator（Go）
  不随 wheel 构建。
- **torch.compile 不可用**（目标栈 inductor 缺配置）→ eager 回退，语义不变。
- **hcTriton 面**：`lmcache/v1/compute/attention/triton_kernels/` 与
  distributed serde 的 Triton kernel 未纳入本仓验证面（调用时受 hcTriton
  后端缺口约束，见相关技能）。
- **端到端生成验证不在范围**：本仓验证面为算子/引擎级（上游测试套件 + 对拍
  探针）；vLLM/SGLang 端到端服务验证属集成栈范畴。

## 8. 相关技能

- `mars-hpcc-offline-build` — 离线真卡编译/验证方法论（cu-bridge、venv、取证四件套）
- `mars-hpcc-github` — 仓库命名/README/AGENTS/发布规范
- `mars-hpcc-dev-frameworks` — hcPyTorch（torch.cuda 映射与兼容边界）
- `mars-hpcc-dev-runtime` — hc_runtime API 参考（event/内存/流语义）