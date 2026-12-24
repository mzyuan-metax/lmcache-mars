# mars/ — 移植新增文件目录

本目录集中存放 lmcache-mars 移植新增的全部项目文件（源码树保持上游原始
结构，不重组）。维护依赖技能（仅列名，不随仓推送）：

- `mars-hpcc-github` — 目录/文档/测试报告/发布总规范
- `mars-hpcc-offline-build` — 离线真机编译与验证口径
- `mars-hpcc-lmcache` — 项目专属约定

与根目录的分工：根 `README.md` = 仓库主入口（十节）；根 `AGENTS.md` =
约束/条件/过程/版本标识唯一载体；本目录 = 明细与可复现资产。

## 子目录/文件职责

| 路径 | 职责 |
|---|---|
| [README.orig.md](README.orig.md) | 上游 README 备份（禁串已核验） |
| [QUICK_START.md](QUICK_START.md) | 详细编译/验证/运行步骤（根 README 只留代码块） |
| [ENV.md](ENV.md) | 离线真机环境快照（SDK/工具链/venv/依赖来源；无 IP/凭据） |
| [PERF.md](PERF.md) | 性能观测与平台特性优化台账（本线为功能观测，无优化项） |
| [PROMPT.md](PROMPT.md) | 完整移植/维护提示词（结构化文档） |
| [requirements.txt](requirements.txt) | 运行依赖单一事实源（已验证精确版本） |
| [docs/](docs/) | 项目文档：逐项支持清单（四态）/PORT-HISTORY/KNOWN-ISSUES/PORT-DIFF/UPSTREAM-TRACK/测试用法 |
| [reports/](reports/) | 测试报告与覆盖率摘要（函数 API / CLI / 服务 API 三类） |
| [tests/](tests/) | 可复现测试代码（run_all.sh 一键 + 结构化 5 文件 + 上游可跑面脚本） |
| [scripts/](scripts/) | install_deps.sh（离线感知依赖安装）等 |

## 说明

- 本项目验证面为算子/引擎/服务级（非推理框架），故无 `models/`；
  算子明细随 reports/docs 清单组织（cuda_ops/native 内核逐项见
  docs/api-support-list.md），未单建 `ops/`；无独立 demo 案例，未建
  `samples/`（上游示例保留在树内 `examples/`）。
- 覆盖类别 = 函数 API + CLI + 服务 API（三类，见 reports/）。
