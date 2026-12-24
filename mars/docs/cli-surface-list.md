# CLI 命令逐项清单（四态）

> 入口：`lmcache`（11 个子命令）、`lmcache_server`、`lmcache_controller`
> （pyproject `[project.scripts]` 三入口）。
> 覆盖率总结见 [../reports/cli-coverage.md](../reports/cli-coverage.md)；
> 上游 CLI 测试套件 = `tests/cli/`（cli 批次 631 passed）；
> 结构化入口测试 = `mars/tests/test_cli_surface.py`。

## 支持清单（✅）

| 命令 | 说明 | 验证方式/结果 |
|---|---|---|
| `lmcache --help` + 子命令集 | 入口与 11 子命令注册（自动发现机制） | `test_cli_surface.py::test_lmcache_help_and_subcommand_set` PASS |
| 全部子命令 `--help` | 每个子命令参数面可渲染 | `test_cli_surface.py::test_all_subcommands_help` PASS |
| `lmcache describe` | 运行中服务状态详情（URL 归一/健康/运行请求/metrics 解析） | `tests/cli/test_describe.py`（本地 mock HTTP server 对拍）PASS |
| `lmcache ping` | 服务存活探测 | `tests/cli/test_ping.py` PASS |
| `lmcache bench` | 持续性能基准（engine_bench/l2_adapter_bench/workloads 全子面） | `tests/cli/commands/bench/**`（含 workloads 创建/配置/统计/交互状态机）PASS |
| `lmcache coordinator` | mp coordinator（HTTP）启动 | `tests/cli/commands/test_coordinator.py` PASS |
| `lmcache query` | 单推理请求 + 指标 | `tests/cli/commands/test_query.py` PASS |
| `lmcache quota` | per-salt 配额管理 | `tests/cli/commands/test_quota.py` PASS |
| `lmcache server` | 缓存服务（ZMQ + HTTP）启动 | `tests/cli/commands/test_server.py` + 用法错误路径（`test_server_usage_error_path`）+ 运行时 socket 协议（`mars/tests/test_service_api.py`）PASS |
| `lmcache tool` | 离线分析工具（flamegraph 等） | `tests/cli/commands/tool/test_flamegraph.py` + `tests/cli/test_profiling.py` PASS |
| `lmcache trace` | 存储级 trace 检视/回放 | `tests/cli/commands/trace/test_dispatch.py`/`test_driver.py`/`test_stats.py` PASS |
| `lmcache mock` | 示例/测试命令 | `test_cli_surface.py::test_mock_command_functional` PASS（无服务功能路径） |
| `lmcache kvcache` | KV 缓存状态管理（clear 子命令） | help 面 PASS；服务端 API 面由 `tests/v1/internal_api_server/test_kvcache_check_api.py`/`test_cache_clear.py` 覆盖（补跑批次） |
| `lmcache_controller --help` | 控制器入口 | `test_cli_surface.py::test_controller_help` PASS + HTTP 面运行时验证（`test_service_api.py`） |
| `lmcache_server <host> <port> [storage]` | 服务入口（参数契约） | 用法错误路径 + 运行时 HEALTH/PUT/GET/EXIST 协议（`test_service_api.py`）PASS |

## 不支持清单（❌）

无——CLI 面（参数注册/帮助/离线可测功能路径）全部验证通过。
需外部服务的功能路径（describe/ping/query 对真实 vLLM 服务）属集成栈范畴，
见下节初判不支持。

## 初判不支持（⏳，待深挖；不计入覆盖率分母）

| 项 | 初判依据 | 后续调研方向 |
|---|---|---|
| `describe`/`ping`/`query`/`kvcache clear` 对真实推理服务（vLLM/SGLang）的端到端路径 | 本 venv 无 vllm/sglang；上游测试以 mock server 覆盖协议面 | 集成栈（vllm-mars/sglang-mars）联合验证时补真实服务端到端 |
