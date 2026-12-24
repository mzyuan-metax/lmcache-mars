# 服务 API 接口逐项清单（四态）

> LMCache 对外服务面 = 三个可执行入口（pyproject `[project.scripts]`）：
> `lmcache_server`（ZMQ socket 协议 + HTTP）、`lmcache_controller`
> （`lmcache.v1.api_server`，HTTP）、mp coordinator（`lmcache coordinator`，HTTP）。
> 覆盖率总结见 [../reports/service-api-coverage.md](../reports/service-api-coverage.md)；
> 运行时验证 = `mars/tests/test_service_api.py`（真起服务进程 + 真实协议往返）。

## 支持清单（✅，真机运行时验证）

### lmcache_server（ZMQ socket 协议）

| 接口/命令 | 说明 | 验证方式/结果 |
|---|---|---|
| 服务启动（`lmcache_server <host> <port> <storage>`） | cpu 存储后端拉起 | `test_service_api.py::test_lmcache_server_socket_protocol`（子进程真实启动 + 端口等待）PASS |
| `HEALTH` | 健康检查 | 同上，返回 SUCCESS PASS |
| `PUT`（CacheEngineKey + payload） | KV 块写入 | 同上（fp16 16×32 payload）PASS |
| `GET` | KV 块读取（位级一致） | 同上，payload 与 PUT 逐字节一致 PASS |
| `EXIST` | 键存在性 | 同上（存在→SUCCESS；未知键→FAIL 双路径）PASS |
| 用法错误路径 | 缺参 → usage + 非零退出 | `mars/tests/test_cli_surface.py::test_server_usage_error_path` PASS |

### lmcache_controller（api_server，HTTP）

| 接口 | 说明 | 验证方式/结果 |
|---|---|---|
| 控制器启动（api/pull/reply 三端口） | HTTP 控制面拉起 | `test_service_api.py::test_lmcache_controller_http_surface` PASS |
| HTTP 控制面（lookup/状态类接口） | 上游契约面 | 同上（真实 HTTP 请求-响应对拍）PASS |
| `lmcache_controller --help` | 入口参数面 | `test_cli_surface.py::test_controller_help` PASS |

### 上游服务端测试面（tests/v1，随批次执行）

| 接口面 | 说明 | 验证方式/结果 |
|---|---|---|
| internal_api_server（kvcache check/clear/lookup/hot-cache/worker-info/backend API） | 内部 HTTP API | `tests/v1/internal_api_server/` **104 passed**（2026-12-24 补充批次） |
| mp_coordinator HTTP API（registry/directory/quota/health/metrics 等） | mp 协调器 | `tests/v1/mp_coordinator/` **310 passed**（2026-12-24 补充批次） |

## 不支持清单（❌）

| 接口/面 | 不支持原因 |
|---|---|
| 依赖跨进程事件 IPC 的服务路径（mp qstore/blend 的事件同步） | `torch.cuda.Event.ipc_handle()` 目标栈不支持（平台缺口，见 KNOWN-ISSUES）；上游 `hasattr` 守护降级 |

## 初判不支持（⏳，待深挖；不计入覆盖率分母）

| 接口/面 | 初判依据 | 后续调研方向 |
|---|---|---|
| 服务对接真实 vLLM/SGLang 推理实例的端到端 KV 复用链路 | 本 venv 无 vllm/sglang（集成栈范畴） | 集成栈联合验证专项 |
| Redis/Valkey 后端在线服务路径 | 离线环境无服务端进程 | 补服务端后对拍（KNOWN-ISSUES 登记） |
