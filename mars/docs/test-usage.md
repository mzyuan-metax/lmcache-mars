# 测试脚本用法（mars/tests/）

> 一键入口：`bash mars/tests/run_all.sh`。运行条件与纪律见下；逐项结果判读见
> [../reports/](../reports/) 与 [PORT-HISTORY.md](PORT-HISTORY.md)。

## 文件清单

| 文件 | 作用 |
|---|---|
| `run_all.sh` | 一键运行器。Part A（默认）= 结构化套件 5 文件；`WITH_UPSTREAM=1` 追加 Part B（上游可跑面，转调 `run_upstream_suites.sh`）；`SKIP=cli,service` 按名跳过 |
| `env_setup.sh` | 环境门（**必须先于任何 python 启动 source**）：HPCC_PATH 等（torch 导入时门控 hpcc 后端）、GPU1 默认卡、telemetry/bytecode 关闭、**air-gapped 离线守护**（HF_HUB_OFFLINE 等，原因见文件内注释与 KNOWN-ISSUES #7） |
| `conftest.py` | 结构化套件的 pytest 配置（路径/导入门） |
| `test_platform_backend.py` | 平台检测：torch.cuda 可用 → cuda 后端自动选择、DeviceSpec 注册表、torch_ops 回退可导入、HPCC 环境门存在 |
| `test_kv_engine_e2e.py` | KV 引擎 e2e：store/lookup/retrieve 往返、同后端双引擎、destroy 无残留 |
| `test_guard_adaptations.py` | 守护适配确认：fp8 守护宏在源码/构建 profile 不开启/cuda_ops 无 fp8 可导入；mp_mem_kernels 无内联 PTX + 块 KV 传输往返 |
| `test_cli_surface.py` | CLI 面：三入口存在、`lmcache --help` 子命令集、全部子命令 help、mock 功能路径、controller/server 入口契约 |
| `test_service_api.py` | 服务 API 运行时：lmcache_server socket 协议（HEALTH/PUT/GET/EXIST，位级往返）+ lmcache_controller HTTP 面（openapi 路由集） |
| `run_upstream_suites.sh` | Part B：上游测试套件可跑面（10 批次，与真机 run_batch1 口径一致）；不自 flock |

## 运行条件

- **真机**：Part A 的 GPU 相关用例与 Part B 需 Mars GPU 真卡；CLI/服务部分 CPU-only。
- **GPU 纪律**：共享机排队执行（脚本不自 flock 防双锁死锁）：
  ```bash
  flock -w 7200 /home/test/.gpu-test.lock bash mars/tests/run_all.sh
  ```
- **环境**：`env_setup.sh` 由 run_all.sh 自动 source；手工跑单文件时先
  `. mars/tests/env_setup.sh`（HPCC_PATH 必须先于 torch 导入——mars torch
  以 `USE_HPCC = bool(os.getenv("HPCC_PATH"))` 在导入时门控后端）。
- **air-gapped**：离线守护已内置 env_setup.sh；**不要**手工清除 HF_*_OFFLINE
  后跑含 bench workloads 的 cli 用例（会触发 huggingface.co 连接黑洞挂起）。

## 结果判读

- `run_all.sh` 退出码 0 = 全部执行用例通过。
- Part A 输出每文件 pytest 摘要；Part B 每批次 `SUITE_<name>_EXIT`（0=过）。
- skip 语义：非 CUDA 设备专属用例（regression_native 2 skip）、可选后端
  （cache_engine_core 4 skip）——均为预期，不计失败。
- 已知噪声：telemetry 测试的 ERROR 级日志（KNOWN-ISSUES #11）、cli 批次
  偶发退出时段错误（KNOWN-ISSUES #9，用例全过）。

## 上游套件可跑面（Part B 口径）

上游全量 collect = 5991 用例；5 个导入错误（可选依赖缺失，collect_all.log 实证）
+ 需外部服务/可选后端的套件不在门禁内（清单见 mars/docs/ 各 support-list 与
../reports/）。批次构成：regression_native / mem_kernels / rerope / torch_ops /
mp_mem_kernels / cache_engine_core / cli / controller_lookup / storage_local /
root_tests（+ 补充批次：valkey_connector / internal_api_server / mp_coordinator /
service_api）。
