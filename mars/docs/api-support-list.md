# 函数 API 逐项支持/不支持清单（四态）

> 四态：支持✅ / 不支持❌ / 初判不支持⏳ / 转支持⬆️。
> 覆盖率总结见 [../reports/api-coverage.md](../reports/api-coverage.md)；
> 测试复现入口见 [test-usage.md](test-usage.md)；问题登记见 [KNOWN-ISSUES.md](KNOWN-ISSUES.md)。
> 验证环境：Mars GPU 真卡 + 隔离 venv（venv-lmcache，lmcache 0.5.4 移植 wheel）。

## 支持清单（✅，真卡实测通过）

### 平台抽象层（`lmcache.v1.platform`）

| API | 说明 | 验证方式/结果 |
|---|---|---|
| `torch_dev` / `torch_device_type` | 设备检测（目标栈 torch.cuda 可用 → cuda） | `mars/tests/test_platform_backend.py` PASS |
| `resolve_device_ops` / `device_ops` | 计算后端解析（CudaDeviceOps native bound） | 同上 + `tests/v1/platform/test_device_ops.py`（regression_native 内）PASS |
| DeviceSpec 注册表（cuda/cpu 后端） | 平台自动选择，零改动 | `test_platform_backend.py` PASS |
| `lmcache.v1.platform.torch_ops` 纯 torch 回退 | 与 native 数值一致 | `tests/v1/test_torch_ops.py` 96 passed（场景对拍） |

### CUDA 扩展（`lmcache.cuda_ops`，cu-bridge 构建）

| API | 说明 | 验证方式/结果 |
|---|---|---|
| `single_layer_kv_transfer`（H2D/D2H，NL_X_* 布局族） | 单层 KV 传输 | `tests/v1/test_mem_kernels.py` 56 passed（native 数值 oracle） |
| `multi_layer_kv_transfer` | 多层 KV 传输 | 同上 |
| `load_and_reshape_flash`（D2H 提取） | flash 提取回填 | 同上 + 探针对拍位级一致 |
| `reshape_and_cache_back_flash`（H2D/GPU→GPU 回填） | 同上 | 同上（唯一 slot 契约） |
| `rotary_embedding_k_fused`（RoPE-K） | fp16(neox)/bf16(GPT-J) | `tests/v1/test_fused_rerope.py` 2 passed + 对拍（bf16 位级、fp16 容差内） |
| AC 算术编码 `calculate_cdf`/`encode_fast_new`/`decode_fast_new` | KV 压缩编解码 | regression_native 内往返位级一致 |
| pinned 内存分配 + H2D | 主机钉页路径 | 探针位级一致 |
| `get_gpu_pci_bus_id` | 拓扑 | 返回真实 bus id（与 ht-smi 一致） |
| 事件/完成记录器 | 单进程事件 | regression_native 内 event 用例通过 |

### 纯 C++ 扩展（`lmcache_native`/`lmcache_redis`/`lmcache_fs`，系统编译器）

| API | 说明 | 验证方式/结果 |
|---|---|---|
| 位图 / TTL 锁 / 模式匹配 / fold / 事件通知器 | native 工具内核 | `tests/v1/lmcache_native/`（regression_native 514 passed, 2 skipped） |
| Redis/Valkey 连接器（`lmcache_redis`） | 扩展构建成功；连接器逻辑（mock worker pool） | `tests/v1/storage_backend/test_valkey_connector.py` 66 passed（2026-12-24 补充批次） |
| 文件系统连接器（`lmcache_fs`） | fs native 路径 | storage_local 套件内 fs_native_connector 用例通过 |

### v1 缓存引擎与存储（`lmcache.v1`）

| API | 说明 | 验证方式/结果 |
|---|---|---|
| `LMCacheEngine` / `LMCacheEngineBuilder`（store/lookup/retrieve/destroy） | 核心引擎 | `mars/tests/test_kv_engine_e2e.py`（往返/双引擎/销毁）+ `tests/v1/test_cache_engine.py`（cache_engine_core 153 passed, 4 skipped） |
| 配置体系（`LMCacheConfig` 等） | 配置解析/校验 | `tests/v1/test_config.py`（regression_native 内）PASS |
| `CacheController` + lookup client | 前缀查找/控制器 | `tests/v1/cache_controller/` + `lookup_client/`（controller_lookup 228 passed, 9 skipped） |
| `gpu_connector` | GPU 连接器 | `tests/v1/test_gpu_connector.py`（cache_engine_core 内）PASS |
| connector / manager / ec_connector / connector_discovery | 连接器体系 | cache_engine_core 套件 PASS |
| 本地 CPU 存储后端 | 主机内存后端 | storage_local 套件 PASS |
| 本地磁盘存储后端 | 磁盘后端 | storage_local 套件 PASS |
| 文件系统后端族（fs_connector/fs_native/path_sharder/audit/batched_message_sender） | fs 后端全家 | storage_local 113 passed |
| serde（序列化） | 根测试 | `tests/test_serde.py`（root_tests 176 passed, 1 xpassed 内） |
| observability / usage telemetry / banner / utils | 观测与工具 | root_tests 套件 PASS |
| mp（多进程）块 KV 传输内核 | 守护适配后（PTX→普通向量访问） | `tests/v1/test_mp_mem_kernels.py` 64 passed（含 2 处守护适配行为确认） |

## 不支持清单（❌，原因具体）

| API/面 | 不支持原因 |
|---|---|
| 跨进程事件 IPC（`torch.cuda.Event.ipc_handle()`） | 目标栈运行时不支持（抛 invalid configuration argument；`record`/`synchronize` 正常）。平台级缺口，上游 `hasattr` 守护优雅降级。影响 mp 架构跨进程事件同步路径 |
| nixl 存储后端 | 可选依赖 nixl 未安装于离线真机（air-gapped 无法获取），对应测试（test_nixl_shared_pool 等）无法执行 |
| GDS/cuFile 后端 | 可选依赖 cufile-python 未安装，且 GDS 硬件路径非本验证面 |
| S3 后端（awscrt） | 可选依赖 awscrt 未安装（collect 阶段 ModuleNotFoundError 实证） |
| BigTable 后端 | 可选依赖 google-cloud-bigtable 未安装（collect 阶段实证） |
| FP8/FP4 量化计算路径 | 硬件不支持（fp8 attention 需更高代 htcore）；KV 搬运为 dtype 不可知字节级处理不受影响 |
| `torch.compile` 加速路径 | 目标栈 inductor 缺配置 → eager 回退（语义不变，非功能缺口） |
| `rust/raw_block`（Rust io_uring） | 需 Rust 工具链，不随 wheel 构建（上游即如此裁剪） |
| K8s operator（Go） | 不随 wheel 构建（上游即如此裁剪） |

## 初判不支持（⏳，待深挖；不计入覆盖率分母）

| API/面 | 初判依据 | 后续调研方向 |
|---|---|---|
| vLLM/SGLang 集成层（`lmcache.integration.*`） | 本 venv 无 vllm/sglang（`tests/v1/test_pos_kernels.py` collect 实证 ModuleNotFoundError: vllm）；集成面属集成栈范畴 | 配 vllm-mars/sglang-mars 栈后端到端集成验证（非本仓验证面，已定界） |
| Redis/Valkey 真服务器路径 | 连接器扩展已构建；单测以 mock worker pool 覆盖，真服务器集成未测 | 离线 wheelhouse 补 redis/valkey 服务端后补真服务器对拍（已登记 KNOWN-ISSUES） |
| 分布式 serde 压缩路径（fp8/turboquant/asym-k16-v8） | 分布式模式不在本仓验证范围；fp8/fp4 计算路径非硬件支持 | 随分布式验证专项（如有）再评估 |
| hcTriton 面（`v1/compute/attention/triton_kernels/`） | hcTriton 后端存在已知缺口（tl.sum bf16/shfl 未注册等，见平台技能） | 随 hcTriton 平台迭代复核 |

## 转支持记录（⬆️）

本版本线暂无「初判不支持→转支持」项；机制与追踪见
[PORT-HISTORY.md](PORT-HISTORY.md)「转支持记录」表。
