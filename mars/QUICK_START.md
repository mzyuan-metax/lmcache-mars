# mars/QUICK_START — 详细编译 / 验证 / 运行

> 根目录 README 的「编译 / 验证 / 运行」三节只留代码块；完整步骤、条件与
> 排错在本文件。环境口径见 [ENV.md](ENV.md)，约束与踩坑见根目录 AGENTS.md。

## 1. 编译（离线真机）

### 1.1 前置

- HTHPCC SDK（`/opt/hpcc`）+ cu-bridge；cu-bridge 包装目录 `~/fa-cudir`
  （按 `mars-hpcc-offline-build` 技能 `scripts/setup_cubridge.sh` 口径搭建；
  CUDA_HOME 直指包装目录本尊，不要软链 cucc/nvcc 进中转目录）。
- 目标栈 torch（2.13.1 H2D 修复版基线，含 triton 3.6）；Python 3.10–3.13（实测 3.12）。
- 构建期依赖：setuptools_scm、ninja、packaging、wheel、torch（`--no-build-isolation`）。

### 1.2 环境变量

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HOME/fa-cudir
export CUDA_PATH=$HOME/fa-cudir
export HPCC_CLANG_PATH=/opt/hpcc/htgpu_llvm/bin
export PATH=$HOME/fa-cudir/bin:/opt/hpcc/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export PYTORCH_NVCC=$HOME/fa-cudir/bin/nvcc
export BUILD_WITH_CUDA=1            # 显式选择 CUDA profile（无回退）
export TORCH_CUDA_ARCH_LIST=8.0     # 单 arch 确定性构建
export MAX_JOBS=16                  # 共享机错峰
export SETUPTOOLS_SCM_PRETEND_VERSION="0.5.4+lmcache0.5.4-hpcc3.10.2.6"
```

### 1.3 构建与安装

```bash
cd lmcache-mars
BUILD_WITH_CUDA=1 TORCH_CUDA_ARCH_LIST=8.0 \
  python -m pip wheel . --no-build-isolation --no-deps -w dist
# 产物：dist/lmcache-0.5.4+lmcache0.5.4.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
# 含 4 扩展：lmcache_native / lmcache_redis / lmcache_fs / cuda_ops
# 全机实测：4 扩展 + 730 文件，wheel ≈3.0MB，十余分钟（MAX_JOBS=16）

# 隔离 venv（严禁污染基线环境）
python -m venv --system-site-packages ~/venv-lmcache
~/venv-lmcache/bin/pip install --no-index --no-deps dist/lmcache-*.whl
# 运行依赖（离线 wheelhouse）：
bash mars/scripts/install_deps.sh ~/lmcache-mars-wheelhouse
```

### 1.4 编译注意事项

- `test_extract_and_load_back` 类用例单次申请 4GB pinned + 数 GB GPU 缓存，
  多参数化串行；共享机注意显存。
- htcc 单 TU 内存可观，MAX_JOBS 按机器内存裁剪。
- 源树测试遮蔽问题：从源码树跑 pytest 前，把已安装 .so 拷入源树
  （`site-packages/lmcache/*.so` → 源树 `lmcache/`），或从中立目录运行。

## 2. 验证

### 2.1 一键功能测试（推荐）

```bash
# 共享机 GPU 排队（脚本不自 flock 防双锁）
flock -w 7200 /home/test/.gpu-test.lock bash mars/tests/run_all.sh
# 含上游可跑面：
WITH_UPSTREAM=1 flock -w 7200 /home/test/.gpu-test.lock bash mars/tests/run_all.sh
```

### 2.2 手工分批（与真机批次口径一致）

```bash
. mars/tests/env_setup.sh   # HPCC_PATH 先于 torch；含 air-gapped 离线守护
cd ~/lmcache-mars-build/src
python -m pytest tests/v1/test_mem_kernels.py tests/v1/test_torch_ops.py \
  tests/v1/test_fused_rerope.py tests/v1/lmcache_native/ \
  tests/v1/platform/test_device_ops.py tests/v1/test_cuda_ops_parity.py \
  tests/v1/test_config.py -q
```

### 2.3 结果判读

见 [docs/test-usage.md](docs/test-usage.md)；覆盖率清单见 [reports/](reports/)。

## 3. 运行（服务与 CLI）

### 3.1 独立缓存服务（socket 协议）

```bash
lmcache_server 127.0.0.1 47250 cpu &
# 客户端协议：ClientMetaMessage（struct 打包）+ 可选 payload；
# 命令 PUT/GET/EXIST/HEALTH——协议面运行时验证见 mars/tests/test_service_api.py
```

### 3.2 缓存控制器（HTTP API）

```bash
lmcache_controller --host 127.0.0.1 --port 9000 \
  --monitor-ports '{"pull": 8300, "reply": 8400}'
# 路由：GET /（前端，资产未随 wheel 打包时 404）、POST /lookup /health
# /clear /pin /compress /decompress /move /check_finish /query_instance
# /query_worker_info；数据路径需 worker 经 monitor 注册（集成栈范畴）
```

### 3.3 CLI

```bash
lmcache --help          # 11 子命令：bench coordinator describe kvcache mock
                        # ping query quota server tool trace
lmcache describe --url http://127.0.0.1:8000   # 服务状态
lmcache ping --url http://127.0.0.1:8000       # 存活探测
```

### 3.4 注意事项

- air-gapped 环境跑 bench workloads 相关路径时保持 HF_*_OFFLINE 守护
  （env_setup.sh 内置；手工清除会触发 huggingface.co 连接黑洞挂起）。
- Demo/集成示例：上游 `examples/` 与 `lmcache/integration/vllm/`；
  vLLM/SGLang 端到端属集成栈范畴（本仓验证面为算子/引擎/服务级）。
