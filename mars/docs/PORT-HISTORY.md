# PORT-HISTORY — 版本移植记录

> 表格化逐版本记录。SDK/版本标识属环境级信息，本文件（AGENTS.md 同级的 mars/ 文档）
> 允许记录；README 不记 SDK 版本号（见 mars-hpcc-github §5.2）。

## 版本记录

| 日期 | 上游版本/基线 | SDK 版本 | 适配改动 | 性能优化项 | 真卡验证结论 | 对应分支/tag |
|---|---|---|---|---|---|---|
| 2026-12-20 | LMCache tag v0.5.4（2026-08） | hpcc 3.10.2.6 | 零命名迁移（中立 Python 源码）；2 处守护性适配（`csrc/cuda/mem_kernels.cu` cuda_fp8.h 死包含守护宏、`csrc/cuda/mp_mem_kernels.cu` 内联 PTX→普通向量访问）；cu-bridge 构建链 | 无（功能移植版） | 全量功能测试通过（见 §6A 验证状态与 mars/reports/） | main + 0.5.4，孤儿单提交，tag v0.5.4 |
| 2026-12-24 | 同上（功能测试收尾） | hpcc 3.10.2.6 | 无源码改动；mars/tests/ 测试体系收尾：cli 套件 air-gapped 离线守护（HF_HUB_OFFLINE 等，修网络挂起）、服务 API 测试对齐真实协议（HEALTH 需 key、controller 面改 openapi 校验） | 无 | batch1 上游套件全量 + batch2 结构化套件 + 补充批次（见下「功能测试闭环」） | main（增量提交） |

## 功能测试闭环（2026-12-24）

| 批次 | 内容 | 结果 |
|---|---|---|
| batch1（上游可跑面） | regression_native 514+2skip / mem_kernels 56 / fused_rerope 2 / torch_ops 96 / mp_mem_kernels 64 / cache_engine_core 153+4skip / cli 631 / controller_lookup 228+9skip / storage_local 113 / root_tests 176+1xpass | 全部通过（cli 一次退出时段错误未复现，见 KNOWN-ISSUES #9） |
| batch2（结构化套件） | mars/tests/ Part A：平台后端 / KV 引擎 e2e / 守护适配 / CLI 面 / 服务 API | 20 passed + 2 服务 API 测试协议不匹配 → 修复后复跑（见下） |
| 修复复跑 + 补充批次 | service_api 协议对齐复跑；valkey connector / internal_api_server / mp_coordinator | 全 EXIT=0：service_api 2 / valkey 66 / internal_api_server 104 / mp_coordinator 310（extra.log，2026-12-24） |

**总计**：上游可跑面 2033 passed + 15 skipped + 1 xpassed；结构化 + 补充 482 passed；
0 failed（唯一例外为已修复的 2 个测试代码协议不匹配，修复后通过）。

## 转支持记录

| 项名 | 初判日期/版本 | 转支持日期/版本 | 根因 | 适配方案 | 验证结果 | 提交 |
|---|---|---|---|---|---|---|
| （暂无） | — | — | — | — | — | — |

机制见 mars-hpcc-github §5A：初判登记 → 深度适配 → 状态流转 → 本表追溯。

## 反哺去向

| 类别 | 目标技能 | 经验摘要 | 日期 |
|---|---|---|---|
| ① 项目技能 | `mars-hpcc-lmcache` | air-gapped cli 套件网络挂起与 HF 离线守护；HPCC_PATH 时序；服务 API 协议契约（HEALTH 需 key、controller 前端资产不随 wheel）；项目测试闭环口径 | 2026-12-24 |
| ② Mars 平台技能 | `mars-hpcc-offline-build` | air-gapped 机 pytest 涉 HF/transformers 用例的统一离线守护模式（HF_HUB_OFFLINE/HF_DATASETS_OFFLINE/TRANSFORMERS_OFFLINE + 快速失败语义）；跨项目可复用候选 | 2026-12-24 |
| ③ 项目规范技能 | `mars-hpcc-github` | 建议：测试报告四态落地中「初判不支持」的依赖缺失类（ModuleNotFoundError 实证）可直接定性、无需待深挖的判据细化（只记录，走审批闸） | 2026-12-24 |

技能更新稿：`/home/yuanmingzhuo/dsh-space/lmcache-mars-work/skill-update-SKILL.md`。

## 审计记录

| 日期 | 场景 | 对象 | 结论 | 命中/误报定性 | 处理 |
|---|---|---|---|---|---|
| 2026-12-31 | 全树红线（audit.sh，README 双语规范化推送前） | lmcache-mars main 工作树 | 检查 1/2/4/5/6 PASS；检查 3 命中 20 条 | 全部误报：上游源码 `password=` 参数传递/占位值（Redis/Valkey/RESP 连接器形参、`password=""`/`"cfg-pass"`/`YOUR_REDIS_PASSWORD` 占位、operator 文档 `--docker-password=<password>`），非真实凭据；均为上游原样代码、非本仓改动面 | 定性放行，不修改上游代码（硬边界：不碰代码/构建系统） |
