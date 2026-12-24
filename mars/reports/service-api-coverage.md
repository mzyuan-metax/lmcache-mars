# 服务 API 覆盖率报告（四态）

> 规范：mars-hpcc-github §5A。逐项明细见
> [../docs/service-api-list.md](../docs/service-api-list.md)；
> 运行时测试代码 `mars/tests/test_service_api.py`（真起服务进程 + 真实协议）
> + 上游 `tests/v1/internal_api_server/`、`tests/v1/mp_coordinator/`。
> 验证环境：真机（服务面 CPU-only），2026-12-24。

## 覆盖率

**11/12 = 91.7%**（=（支持 11 + 转支持 0）/（支持 11 + 转支持 0 + 不支持 1））

| 状态 | 数量 |
|---|---|
| 支持 ✅ | 11 |
| 转支持 ⬆️ | 0 |
| 不支持 ❌ | 1 |
| 初判不支持 ⏳ | 2（不计入分母） |

## 支持（✅，11 项）

**lmcache_server（socket 协议，运行时位级验证）**：服务启动（cpu 后端）、
HEALTH、PUT、GET（payload 位级一致）、EXIST（存在/未知键双路径）、
用法错误路径（6 项）。

**lmcache_controller（HTTP API）**：三端口启动（api/pull/reply）、
HTTP 面路由集 + schema（/openapi.json 确定性校验 11 路由）、
`lmcache_controller --help` 入口（3 项）。

**上游服务端测试面**：internal_api_server 内部 HTTP API
（kvcache check/clear/lookup/hot-cache/worker-info/backend，**104 passed**）、
mp_coordinator HTTP API（registry/directory/quota/health/metrics 等，
**310 passed**）（2 项）。

注：服务 API 测试首跑因协议不匹配失败（HEALTH 需 key、controller 前端资产
不随 wheel），对齐真实协议后复跑 2 passed（KNOWN-ISSUES #8）。
补充批次（2026-12-24，全部 EXIT=0）：valkey connector 66 passed、
internal_api_server 104 passed、mp_coordinator 310 passed。

## 不支持（❌，1 项）

1. 依赖跨进程事件 IPC 的服务路径（mp qstore/blend 事件同步）——
   `torch.cuda.Event.ipc_handle()` 目标栈不支持（平台缺口，上游 hasattr
   守护优雅降级）。

## 初判不支持（⏳，2 项，待深挖，不计入分母）

1. 服务对接真实 vLLM/SGLang 推理实例的端到端 KV 复用链路——集成栈范畴
2. Redis/Valkey 后端**在线服务**路径——离线无服务端进程（连接器 mock 面
   已支持：66 passed）

均已登记 [../docs/KNOWN-ISSUES.md](../docs/KNOWN-ISSUES.md)。

## 转支持（⬆️）

本版本线暂无；机制见 [../docs/PORT-HISTORY.md](../docs/PORT-HISTORY.md)。
