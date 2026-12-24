# PORT-DIFF — 相对上游的差异清单

> 人可读的移植差异：守护补丁位置、构建系统改动、平台守护宏。便于复盘与向上游回馈。
> 基线：上游 LMCache tag v0.5.4。

## 1. 源码守护性适配（仅 2 处，均为死代码/不可移植面）

| # | 文件 | 差异 | 原因 |
|---|---|---|---|
| 1 | `csrc/cuda/mem_kernels.cu` | `#include <cuda_fp8.h>` 加 `LMCACHE_INCLUDE_CUDA_FP8` 守护宏（默认关） | 死包含；SDK shim 与 torch 构建标志组合产生编译歧义（KNOWN-ISSUES #1） |
| 2 | `csrc/cuda/mp_mem_kernels.cu` | `ld_cs`/`st_cs` 内联 PTX（`ld/st.global.cs.v4.u32` + `"l"` 约束）→ 普通向量访问 | htcc asm 约束仅 32 位整型、cu-bridge 无 PTX 指令级翻译；`.cs` 仅缓存流提示无语义变化（KNOWN-ISSUES #2） |

## 2. Python 面

**零改动**。上游为中立 Python 源码（无厂商栈命名），平台抽象层
（`lmcache/v1/platform/`）在目标栈 `torch.cuda` 可用时自动选择 cuda 后端。

## 3. 构建系统

无源码级改动；构建经环境变量驱动（AGENTS.md §4.2）：

- `BUILD_WITH_CUDA=1` 显式选择 CUDA profile；
- `TORCH_CUDA_ARCH_LIST=8.0` 单 arch 确定性构建；
- `SETUPTOOLS_SCM_PRETEND_VERSION` 承载 wheel 版本标识；
- cu-bridge 包装目录（`nvcc`/`gnu` → `cucc`）承接 torch cpp_extension 调用链。

## 4. 删除/裁剪的上游文件

无。上游树原样保留（`operator/`、`rust/raw_block` 等上游即不随 wheel 构建的
组件保持原样）。

## 5. 本仓新增（非上游）

全部移植新增文件在 `mars/` 目录（测试、文档、报告、脚本），不触碰源码树。
上游 README 备份于 `mars/README.orig.md`。

## 6. 测试体系新增（mars/tests/）

结构化套件 5 文件（平台后端 / KV 引擎 e2e / 守护适配确认 / CLI 面 / 服务 API）
+ 运行脚本（run_all.sh / env_setup.sh / run_upstream_suites.sh / conftest.py）。
其中 air-gapped 离线守护（HF_*_OFFLINE）为本仓测试侧新增，非上游内容。
