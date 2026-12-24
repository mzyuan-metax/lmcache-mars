# CLI 覆盖率报告（四态）

> 规范：mars-hpcc-github §5A。逐项明细见
> [../docs/cli-surface-list.md](../docs/cli-surface-list.md)；
> 测试代码：上游 `tests/cli/`（631 用例）+ `mars/tests/test_cli_surface.py`
> （6 用例，入口/子命令集/help/功能路径）。
> 验证环境：Mars GPU 真卡（CLI 面 CPU-only），2026-12-24。

## 覆盖率

**15/15 = 100%**（=（支持 15 + 转支持 0）/（支持 15 + 转支持 0 + 不支持 0））

| 状态 | 数量 |
|---|---|
| 支持 ✅ | 15 |
| 转支持 ⬆️ | 0 |
| 不支持 ❌ | 0 |
| 初判不支持 ⏳ | 1（不计入分母） |

## 支持（✅，15 项）

入口与面：`lmcache --help` 子命令集、全部 11 子命令 `--help`、
`lmcache_controller --help`、`lmcache_server` 参数契约（含用法错误路径）。

子命令：describe、ping、bench（engine_bench/l2_adapter_bench/workloads 全子面）、
coordinator、query、quota、server、tool（flamegraph/profiling）、trace
（dispatch/driver/stats）、mock（无服务功能路径）、kvcache（help 面 + 服务端
API 面由 internal_api_server 测试覆盖）。

关键口径：cli 套件在 air-gapped 真机经 HF 离线守护后 631 全过
（守护前因 huggingface.co 连接黑洞挂起，见 KNOWN-ISSUES #7）。

## 不支持（❌）

无。

## 初判不支持（⏳，1 项，待深挖，不计入分母）

1. describe/ping/query/kvcache clear 对**真实推理服务**（vLLM/SGLang）的
   端到端路径——本 venv 无 vllm/sglang；上游测试以 mock server 覆盖协议面；
   集成栈联合验证时补（已登记 KNOWN-ISSUES）。

## 转支持（⬆️）

本版本线暂无；机制见 [../docs/PORT-HISTORY.md](../docs/PORT-HISTORY.md)。
