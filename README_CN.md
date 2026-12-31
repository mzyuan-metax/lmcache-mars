# lmcache-mars

[English](README.md)

## 1. 概述

LMCache 是面向 LLM 推理的 KV cache 管理层。本仓库是 LMCache 在 Mars HTHPCC
平台上的源码移植。

1. 通过跨 GPU / CPU / 磁盘多级存储缓存、卸载与复用 KV cache。
2. 降低 TTFT（Time To First Token），提升长上下文与多轮场景的吞吐。
3. 与 vLLM、SGLang 等推理引擎集成，提供前缀复用、KV 传输、压缩编解码与
   多进程缓存服务等能力。

> 上游源：[LMCache/LMCache](https://github.com/LMCache/LMCache)（Apache-2.0）。
> 版本标识与版本线信息见 [AGENTS.md](AGENTS.md) §1 与 tags。

### 版本

| 分支 | 上游版本 | 特性要点 |
|---|---|---|
| `main` | 0.5.4 | 当前版本线（vLLM/SGLang 集成、多级存储、AC 编解码、平台抽象层） |
| `0.5.4` | 0.5.4 | 与 main 同内容（版本分支） |

## 2. 特性

**支持**：

1. 纯 Python 核心全量保留：v1 缓存引擎（`LMCacheEngine`/`LMCacheEngineBuilder`）、
   多级存储后端（本地 CPU、文件系统、Redis 等）、前缀缓存与查找客户端、
   缓存控制器、配置体系、观测（OpenTelemetry/Prometheus）。
2. 原生 C++ 扩展（`lmcache_native` / `lmcache_redis` / `lmcache_fs`）：位图、TTL 锁、
   模式匹配、fold、Redis/文件系统连接器——系统编译器直接构建。
3. CUDA 扩展（`lmcache.cuda_ops`）经 cu-bridge 工具链构建：单层/多层 KV 传输内核
   （分页/多种引擎 KV 布局）、flash 提取与回填（`load_and_reshape_flash` /
   `reshape_and_cache_back_flash`）、融合 RoPE-K、算术编码（AC）编解码与 CDF 计算、
   pinned 内存分配、异步批量拷贝、GPU PCI bus id、事件/完成记录器。
4. 平台自动检测：目标栈 `torch.cuda` 可用即自动选择 cuda 后端（平台抽象层零改动）。
5. vLLM / SGLang 集成层（`lmcache.integration.vllm` /
   `lmcache.integration.sglang`）。
6. 纯 torch 回退算子（`lmcache.v1.platform.torch_ops`）：与原生路径数值一致
   （上游自带的 native-vs-fallback 双实现设计，真卡位级对拍验证）。
7. 服务面：独立缓存服务（socket 协议）、缓存控制器（HTTP API）、11 子命令 CLI。

**不支持 / 已知限制**：

1. 跨进程事件 IPC（`torch.cuda.Event.ipc_handle`）在目标平台不可用 →
   多进程（mp）模式的跨进程事件同步路径不可用（上游 `hasattr` 守护，优雅降级）。
2. D2H DMA 写入主机 pinned 内存后，主机侧 CPU 读取可能看到陈旧缓存数据
   （设备侧读取正常；平台缓存一致性语义，详见 AGENTS.md）。
3. FP8/FP4 等硬件不支持的量化计算路径不在能力范围（KV 数据搬运为 dtype 不可知的
   字节级处理，不受影响；分布式 serde 的量化压缩路径未验证）。
4. 可选后端未启用：nixl、GDS（cufile）、S3（awscrt）、BigTable 等依赖不适配/未安装；
   `rust/raw_block`（需 Rust 工具链）与 K8s operator（Go）不随 wheel 构建。
5. `torch.compile` 不可用（回退 eager，语义不变）。

逐项清单（四态）见 `mars/reports/` 与 `mars/docs/`。

## 3. 功能

核心功能：

1. KV cache 存取（引擎级 store/lookup/retrieve）。
2. 多级存储后端。
3. 前缀缓存控制器与查找。
4. KV 压缩编解码。
5. 独立缓存服务与 HTTP 控制面。
6. CLI 工具链。
7. vLLM/SGLang 集成层。

测试覆盖情况（涉及类别 = 函数 API + CLI + 服务 API；清单见 `mars/reports/`）：

| 类别 | 结论 |
|---|---|
| 函数 API | 27/36 支持，覆盖率 75%（不支持 9 项为平台缺口/可选依赖/硬件门控，原因逐项见清单） |
| CLI | 15/15 支持，覆盖率 100%（11 子命令 + 3 服务入口；真实服务端到端面待集成栈） |
| 服务 API | 11/12 支持，覆盖率 92%（socket 协议 + HTTP 控制面运行时验证；事件 IPC 服务路径为平台缺口） |

上游测试套件真卡合计 2000+ 用例通过（分批数据见 AGENTS.md §6 与
`mars/docs/PORT-HISTORY.md`）。

## 4. 提示词

```text
移植/维护 lmcache-mars（LMCache → Mars HTHPCC）：先加载 mars-hpcc-github +
mars-hpcc-offline-build + mars-hpcc-lmcache 技能；零命名迁移、C++/CUDA 面经
cu-bridge、仅 2 处守护性适配；真机 air-gapped（HPCC_PATH 先于 import torch、
HF_*_OFFLINE 离线守护、GPU1+flock 排队）；功能测试 bash mars/tests/run_all.sh，
结果入 mars/reports/ 四态清单；文档红线：禁厂商标识/GPU 型号/README SDK 版本号。
```

完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md)。

## 5. 编译

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HOME/fa-cudir
export CUDA_PATH=$HOME/fa-cudir
export HPCC_CLANG_PATH=/opt/hpcc/htgpu_llvm/bin
export PATH=$HOME/fa-cudir/bin:/opt/hpcc/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export PYTORCH_NVCC=$HOME/fa-cudir/bin/nvcc

BUILD_WITH_CUDA=1 TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=16 \
  python -m pip wheel . --no-build-isolation --no-deps -w dist
# wheel 版本标识（SETUPTOOLS_SCM_PRETEND_VERSION 完整 export 块）见 mars/QUICK_START.md §1

python -m venv --system-site-packages ~/venv-lmcache
~/venv-lmcache/bin/pip install --no-index --no-deps dist/lmcache-*.whl
bash mars/scripts/install_deps.sh ~/lmcache-mars-wheelhouse
```

详细步骤与注意事项见 [mars/QUICK_START.md](mars/QUICK_START.md)。

## 6. 验证

```bash
flock -w 7200 /home/test/.gpu-test.lock bash mars/tests/run_all.sh
```

```bash
. mars/tests/env_setup.sh
python -m pytest tests/v1/test_mem_kernels.py tests/v1/test_torch_ops.py \
  tests/v1/test_fused_rerope.py tests/v1/lmcache_native/ \
  tests/v1/platform/test_device_ops.py tests/v1/test_cuda_ops_parity.py \
  tests/v1/test_config.py -q
```

测试条件与逐项数据见 [AGENTS.md](AGENTS.md) §6 与
[mars/docs/test-usage.md](mars/docs/test-usage.md)。

## 7. 运行（Demo）

```bash
# 独立缓存服务（socket 协议）
lmcache_server 127.0.0.1 47250 cpu &

# 缓存控制器（HTTP API）
lmcache_controller --host 127.0.0.1 --port 9000 \
  --monitor-ports '{"pull": 8300, "reply": 8400}'

# CLI
lmcache --help
lmcache describe --url http://127.0.0.1:8000
lmcache ping --url http://127.0.0.1:8000
```

1. 集成示例：上游 `examples/` 与 `lmcache/integration/vllm/`。
2. 本仓验证面为算子/引擎/服务级（无独立 demo 案例目录）。
3. 详细运行说明见 [mars/QUICK_START.md](mars/QUICK_START.md)。

## 8. Requirements

1. **硬件**：Mars GPU。
2. **软件门槛**：HTHPCC SDK ≥ 3.10.2.6（含 cu-bridge 编译链）；驱动随 SDK 配套。
3. **Python**：3.10–3.13（实测 3.12）。

| 依赖 | 版本 |
|---|---|
| torch（Mars 栈基线） | 2.13.1（H2D 修复版） |
| triton（Mars 栈） | 3.6 |
| numpy / numba | ≤2.2.6 / 0.68（`import lmcache` 硬依赖） |
| fastapi / uvicorn / pydantic | 服务面 |
| pyzmq / redis | 服务协议 / Redis 后端 |

完整精确版本锁定：[mars/requirements.txt](mars/requirements.txt)；
离线安装脚本：[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)。

## 9. Release 情况

1. 各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
2. 许可与引用：见 [LICENSE](LICENSE)（Apache-2.0）；若对您的研究有帮助，
   请引用原始工作（上游 README 含 bibtex）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.