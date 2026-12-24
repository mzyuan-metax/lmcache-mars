# mars/PERF — 性能观测与优化台账

> 口径（mars-hpcc-github §6A.15）：不强制相对基线；记录对照口径与真实测得
> 的绝对值。本仓为功能移植线，**未做平台特性性能优化**，本节只记功能测试
> 过程中的性能观测（测试墙钟/规模口径），供后续优化对照。

## 1. 对照口径

- 无官方/CPU 同口径基线（LMCache 上游无 Mars 栈性能数据；厂商预编 wheel
  在本机不存在，无 oracle 对拍轨——取证见 AGENTS.md §6）。
- 观测来源：真机功能测试批次墙钟（Mars GPU，GPU1，隔离 venv，2026-12-24）。

## 2. 功能测试性能观测（绝对值）

| 观测项 | 口径 | 实测 |
|---|---|---|
| 上游套件全量收集 | 5991 用例 collect | 7.74s（5 可选依赖导入错误） |
| regression_native（514+2skip） | pytest 墙钟 | batch1.log 记录（分钟级） |
| cache_engine_core（153+4skip） | 同上 | 同上 |
| controller_lookup（228+9skip） | 同上 | 5.19s |
| cli（631） | 同上 | 95.8s |
| storage_local（113） | 同上 | 2.31s |
| root_tests（176+1xpass） | 同上 | 7.57s |
| 结构化套件 Part A（22） | 同上 | 210.4s（服务进程起停为主） |
| KV 引擎 e2e 往返 | store/lookup/retrieve 位级 | 功能通过（无计时口径，非性能目标） |
| 服务 socket PUT/GET 往返 | fp16 16×32 payload | 位级一致；服务起停 ~秒级 |

## 3. 平台特性性能优化台账

| 优化项 | 依托平台特性 | 优化前 | 优化后 | 收益 | 回退条件 | 对应技能/提交 |
|---|---|---|---|---|---|---|
| （无——功能移植线，未做优化） | — | — | — | — | — | — |

## 4. 后续优化候选（记录，未实施）

- KV 传输内核（single/multi_layer_kv_transfer）在 64-lane warp 下的 tile/
  向量化调优空间（当前仅功能正确性验证）。
- AC 算术编码编解码吞吐（位级验证通过，无计时基线）。
- 候选经验按 mars-hpcc-github §0.10 反哺平台技能（实证后写入）。

## 5. benchmarks/

本线无独立基准脚本；功能测试脚本即 `mars/tests/`（墙钟数据在各批次日志）。
后续性能专项建立时，原始数据入 `mars/benchmarks/`。
