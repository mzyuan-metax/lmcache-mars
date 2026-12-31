# lmcache-mars

[中文版](README_CN.md)

## 1. Overview

LMCache is a KV cache management layer for LLM inference. This repository is the
source port of LMCache onto the Mars HTHPCC platform.

1. Caches, offloads, and reuses KV cache across multi-tier storage (GPU / CPU / disk).
2. Lowers TTFT (Time To First Token) and improves throughput for long-context
   and multi-turn scenarios.
3. Integrates with inference engines such as vLLM and SGLang, providing prefix
   reuse, KV transfer, compression codecs, and multi-process cache services.

> Upstream source: [LMCache/LMCache](https://github.com/LMCache/LMCache) (Apache-2.0).
> Version identifier and version-line information: see [AGENTS.md](AGENTS.md) §1 and tags.

### Version

| Branch | Upstream version | Highlights |
|---|---|---|
| `main` | 0.5.4 | Current version line (vLLM/SGLang integration, multi-tier storage, AC codec, platform abstraction layer) |
| `0.5.4` | 0.5.4 | Same content as main (version branch) |

## 2. Features

**Supported**:

1. Full pure-Python core retained: v1 cache engine (`LMCacheEngine`/`LMCacheEngineBuilder`),
   multi-tier storage backends (local CPU, filesystem, Redis, etc.), prefix cache and
   lookup client, cache controller, configuration system, observability
   (OpenTelemetry/Prometheus).
2. Native C++ extensions (`lmcache_native` / `lmcache_redis` / `lmcache_fs`): bitmap,
   TTL lock, pattern matching, fold, Redis/filesystem connectors — built directly
   with the system compiler.
3. CUDA extensions (`lmcache.cuda_ops`) built through the cu-bridge toolchain:
   single-/multi-layer KV transfer kernels (paged / multiple engine KV layouts),
   flash extract and backfill (`load_and_reshape_flash` /
   `reshape_and_cache_back_flash`), fused RoPE-K, arithmetic-coding (AC)
   encode/decode and CDF computation, pinned-memory allocation, async batch copy,
   GPU PCI bus id, event/completion recorder.
4. Platform auto-detection: the cuda backend is selected automatically when
   `torch.cuda` is available on the target stack (platform abstraction layer unchanged).
5. vLLM / SGLang integration layer (`lmcache.integration.vllm` /
   `lmcache.integration.sglang`).
6. Pure-torch fallback operators (`lmcache.v1.platform.torch_ops`): numerically
   consistent with the native path (upstream native-vs-fallback dual-implementation
   design, verified by bitwise parity probes on real Mars GPUs).
7. Service surfaces: standalone cache service (socket protocol), cache controller
   (HTTP API), 11-subcommand CLI.

**Not supported / known limitations**:

1. Cross-process event IPC (`torch.cuda.Event.ipc_handle`) is unavailable on the
   target platform → the cross-process event sync path in multi-process (mp) mode
   is unavailable (upstream `hasattr` guard, graceful degradation).
2. After D2H DMA writes into host pinned memory, host-side CPU reads may see stale
   cache data (device-side reads are fine; platform cache-coherence semantics, see
   AGENTS.md).
3. Quantized compute paths not supported by the hardware (FP8/FP4, etc.) are out of
   scope (KV data movement is dtype-agnostic byte-level processing and unaffected;
   the distributed serde quantized compression path is unverified).
4. Optional backends not enabled: nixl, GDS (cufile), S3 (awscrt), BigTable, etc. —
   dependencies not adapted/installed; `rust/raw_block` (needs Rust toolchain) and
   the K8s operator (Go) are not built into the wheel.
5. `torch.compile` unavailable (falls back to eager, semantics unchanged).

Itemized lists (four-state) see `mars/reports/` and `mars/docs/`.

## 3. Functionality

Core functionality:

1. KV cache store/lookup/retrieve (engine level).
2. Multi-tier storage backends.
3. Prefix-cache controller and lookup.
4. KV compression codecs.
5. Standalone cache service and HTTP control plane.
6. CLI toolchain.
7. vLLM/SGLang integration layer.

Test coverage (categories involved = function API + CLI + service API; lists in
`mars/reports/`):

| Category | Result |
|---|---|
| Function API | 27/36 supported, coverage 75% (9 unsupported items are platform gaps / optional dependencies / hardware gating, reasons itemized in the lists) |
| CLI | 15/15 supported, coverage 100% (11 subcommands + 3 service entries; real-server end-to-end face pending the integration stack) |
| Service API | 11/12 supported, coverage 92% (socket protocol + HTTP control plane verified at runtime; the event-IPC service path is a platform gap) |

Upstream test suite: 2000+ cases passed on real Mars GPUs (batch data in
AGENTS.md §6 and `mars/docs/PORT-HISTORY.md`).

## 4. Prompt

```text
Port/maintain lmcache-mars (LMCache -> Mars HTHPCC): load the mars-hpcc-github +
mars-hpcc-offline-build + mars-hpcc-lmcache skills first; zero namespace
migration, C++/CUDA face through cu-bridge, only 2 guarded adaptations; real
air-gapped machine (export HPCC_PATH before importing torch, HF_*_OFFLINE guards,
GPU1 + flock queueing); functional tests via bash mars/tests/run_all.sh, results
into mars/reports/ four-state lists; doc red lines: no vendor identifiers / GPU
model names / SDK version numbers in README.
```

Full version and constraints: see [mars/PROMPT.md](mars/PROMPT.md).

## 5. Build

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
# wheel version identifier (full SETUPTOOLS_SCM_PRETEND_VERSION export block):
# see mars/QUICK_START.md §1

python -m venv --system-site-packages ~/venv-lmcache
~/venv-lmcache/bin/pip install --no-index --no-deps dist/lmcache-*.whl
bash mars/scripts/install_deps.sh ~/lmcache-mars-wheelhouse
```

Detailed steps and notes: see [mars/QUICK_START.md](mars/QUICK_START.md).

## 6. Verification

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

Test conditions and itemized data: see [AGENTS.md](AGENTS.md) §6 and
[mars/docs/test-usage.md](mars/docs/test-usage.md).

## 7. Run (Demo)

```bash
# Standalone cache service (socket protocol)
lmcache_server 127.0.0.1 47250 cpu &

# Cache controller (HTTP API)
lmcache_controller --host 127.0.0.1 --port 9000 \
  --monitor-ports '{"pull": 8300, "reply": 8400}'

# CLI
lmcache --help
lmcache describe --url http://127.0.0.1:8000
lmcache ping --url http://127.0.0.1:8000
```

1. Integration examples: upstream `examples/` and `lmcache/integration/vllm/`.
2. The verification scope of this repository is operator/engine/service level
   (no separate demo case directory).
3. Detailed run instructions: see [mars/QUICK_START.md](mars/QUICK_START.md).

## 8. Requirements

1. **Hardware**: Mars GPU.
2. **Software baseline**: HTHPCC SDK ≥ 3.10.2.6 (incl. the cu-bridge toolchain);
   the driver ships with the SDK.
3. **Python**: 3.10–3.13 (verified on 3.12).

| Dependency | Version |
|---|---|
| torch (Mars stack baseline) | 2.13.1 (H2D fix) |
| triton (Mars stack) | 3.6 |
| numpy / numba | ≤2.2.6 / 0.68 (hard dependency of `import lmcache`) |
| fastapi / uvicorn / pydantic | service surfaces |
| pyzmq / redis | socket service protocol / Redis backend |

Full exact version locks: [mars/requirements.txt](mars/requirements.txt);
offline install script: [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh).

## 9. Release

1. Each version is released via tag, with the prebuilt wheel as an attachment;
   see the [Releases](../../releases) page.
2. License and citation: see [LICENSE](LICENSE) (Apache-2.0); if this work helps
   your research, please cite the original work (bibtex in the upstream README).

## Disclaimer

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.