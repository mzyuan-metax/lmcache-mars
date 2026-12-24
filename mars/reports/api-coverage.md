# 函数 API 覆盖率报告（四态）

> 规范：mars-hpcc-github §5A。逐项明细（名称/说明/验证方式/不支持原因）见
> [../docs/api-support-list.md](../docs/api-support-list.md)；问题登记见
> [../docs/KNOWN-ISSUES.md](../docs/KNOWN-ISSUES.md)；测试代码 `mars/tests/` +
> 上游套件（复现：`mars/docs/test-usage.md`）。
> 验证环境：Mars GPU 真卡 + 隔离 venv（lmcache 0.5.4 移植 wheel），2026-12-24。

## 覆盖率

**27/36 = 75.0%**（=（支持 27 + 转支持 0）/（支持 27 + 转支持 0 + 不支持 9））

| 状态 | 数量 | 占比口径 |
|---|---|---|
| 支持 ✅ | 27 | 计入分子分母 |
| 转支持 ⬆️ | 0 | 计入分子分母 |
| 不支持 ❌ | 9 | 计入分母（原因具体，逐项见明细） |
| 初判不支持 ⏳ | 4 | **不计入分母**（待深挖，已登记 KNOWN-ISSUES） |

## 支持（✅，27 项）摘要

- **平台抽象层（4）**：设备检测（torch.cuda→cuda 自动选择）、device_ops 解析、
  DeviceSpec 注册表、torch_ops 纯 torch 回退（96 用例对拍）。
- **CUDA 扩展 cuda_ops（9）**：单层/多层 KV 传输（56 用例 native oracle）、
  flash 提取/回填（位级）、融合 RoPE-K（2 用例+对拍）、AC 编解码（往返位级）、
  pinned 分配+H2D、PCI bus id、事件/完成记录器。
- **C++ 扩展（3）**：native 工具内核（514 用例）、Redis/Valkey 连接器
  （扩展构建+mock 逻辑面）、文件系统连接器（fs native 面）。
- **v1 引擎与存储（11）**：LMCacheEngine/Builder（e2e 往返+153 用例）、配置体系、
  CacheController+lookup client（228 用例）、gpu_connector、connector/manager/
  ec_connector/discovery、本地 CPU/磁盘后端、fs 后端族（113 用例）、serde、
  observability/telemetry、mp 块 KV 传输（64 用例，守护适配确认）。

## 不支持（❌，9 项，原因具体）

1. 跨进程事件 IPC（`Event.ipc_handle()`）——目标栈运行时不支持（平台缺口）
2. nixl 后端——可选依赖未安装（air-gapped）
3. GDS/cuFile 后端——cufile-python 未安装 + 非验证面
4. S3 后端——awscrt 未安装（collect 实证）
5. BigTable 后端——google-cloud-bigtable 未安装（collect 实证）
6. FP8/FP4 量化计算路径——硬件不支持（KV 搬运不受影响）
7. torch.compile 路径——目标栈 inductor 缺配置（eager 回退，语义不变）
8. rust/raw_block——需 Rust 工具链（上游即不随 wheel 构建）
9. K8s operator（Go）——上游即不随 wheel 构建

## 初判不支持（⏳，4 项，待深挖，不计入分母）

1. vLLM/SGLang 集成层——本 venv 无 vllm/sglang（collect 实证）；集成栈范畴
2. Redis/Valkey 真服务器路径——离线无服务端（连接器 mock 面已支持）
3. 分布式 serde 压缩路径（fp8/turboquant/asym-k16-v8）——分布式不在验证范围
4. hcTriton 面（attention/triton_kernels）——受 hcTriton 后端缺口约束

均已登记 [../docs/KNOWN-ISSUES.md](../docs/KNOWN-ISSUES.md) 与
[../docs/api-support-list.md](../docs/api-support-list.md)「初判不支持」节。

## 转支持（⬆️）

本版本线暂无；机制与追踪见 [../docs/PORT-HISTORY.md](../docs/PORT-HISTORY.md)。
