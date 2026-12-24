# KNOWN-ISSUES — 已知问题与规避

> 格式：现象 → 根因 → 规避 → 影响版本 → 是否上游缺陷 → 状态。
> 与「不支持项」（能力缺口，见各清单文件）分开记录。

## 1. cuda_fp8.h 与 torch 构建标志冲突（编译期）

- **现象**：构建 cuda_ops 扩展报 "use of overloaded operator '>' is ambiguous"。
- **根因**：目标 SDK 的 `cuda_fp8.h` shim 在低 arch 回退路径使用 `__half` 比较运算符，
  与 torch cpp_extension 的 `-D__CUDA_NO_HALF_OPERATORS__` 标志组合歧义；该头文件
  在本树为死包含（csrc 无 fp8 符号使用）。
- **规避**：包含点加 `LMCACHE_INCLUDE_CUDA_FP8` 守护宏（默认关），
  见 `csrc/cuda/mem_kernels.cu`。
- **影响版本**：0.5.4 线全代际 SDK 均可能复现。**上游缺陷**：否（平台头文件差异）。
- **状态**：已规避（守护适配 #1）。

## 2. 内联 PTX 不可移植（编译期）

- **现象**：`mp_mem_kernels.cu` 的 `ld_cs`/`st_cs` 内联 PTX（`ld/st.global.cs.v4.u32` +
  `"l"` 64 位地址约束）编译失败。
- **根因**：htcc asm 约束仅 32 位整型寄存器；cu-bridge 无 PTX 指令级翻译；
  cu-bridge 将 `-gencode` 翻译为 `-D__CUDA_ARCH__=700`，`#ifdef __CUDA_ARCH__`
  分支必编译。
- **规避**：两函数替换为普通向量访问（`.cs` 仅缓存流提示，无语义变化），
  见 `csrc/cuda/mp_mem_kernels.cu` 注释。
- **影响版本**：0.5.4 线。**上游缺陷**：否。**状态**：已规避（守护适配 #2，
  `tests/v1/test_mp_mem_kernels.py` 64 用例行为确认）。

## 3. slot_mapping 重复条目对拍"失配"（测试契约）

- **现象**：native 内核与 torch 参考在重复 slot 输入下结果不一致。
- **根因**：native 内核无重复 slot 原子性，块调度胜出顺序与 torch 顺序赋值不一致；
  重复条目属契约外输入。
- **规避**：测试/探针一律使用唯一 slot（上游测试用 `random.sample`）。
- **状态**：已规避（曾误导排查方向，二分实证与 blockDim/64-lane warp 无关）。

## 4. pytest 源树遮蔽已装 wheel（测试环境）

- **现象**：从源码树根运行 pytest 时本地 `lmcache/`（无 .so）遮蔽 site-packages。
- **规避**：已安装 .so 拷入源树（`site-packages/lmcache/*.so` → 源树），或从中立
  目录运行（mars/tests Part A 即从中立目录）。
- **状态**：已规避。

## 5. 跨进程事件 IPC 平台缺口（运行时能力）

- **现象**：`torch.cuda.Event.ipc_handle()` 抛 invalid configuration argument
  （`record()`/`synchronize()` 正常）。
- **根因**：目标栈运行时不支持事件 IPC 导出（平台级）。
- **影响**：mp 架构依赖事件 IPC handle 的跨进程同步路径（qstore/blend 等）不可用；
  上游 `hasattr(from_ipc_handle)` 守护，优雅降级不崩溃。单进程缓存引擎不受影响。
- **状态**：平台缺口，已定界（AGENTS.md §7）。

## 6. D2H DMA → CPU 读取缓存一致性（运行时语义）

- **现象**：D2H 写入主机 pinned 内存后，主机侧 CPU 读取可能看到陈旧缓存行
  （复现：D2H 128KB 后 ctypes 读回不等，0.2s 后重读仍不等；同缓冲 H2D 读回位级正确）。
- **根因**：平台级 DMA/缓存一致性语义（设备侧/后续 DMA 读取可见，主机侧需缓存失效）。
- **规避**：主机侧回读需缓存失效手段或经设备侧消费。
- **状态**：平台语义，已定界（AGENTS.md §7）。

## 7. air-gapped cli 套件网络挂起（测试环境，2026-12-24 修复）

- **现象**：`tests/cli/` 套件在离线真机挂起直至超时（EXIT=143 SIGTERM）。
- **根因**：`test_create_workload.py::test_prefix_suffix_tuner` 构造 workload 时
  `try_load_tokenizer("test-model")` → `AutoTokenizer.from_pretrained` →
  huggingface_hub HEAD `https://huggingface.co/...`；离线机连接被黑洞，
  hub 库 5 次指数退避重试（1+2+4+8+16s+）逐用例累积。
- **规避**：`mars/tests/env_setup.sh` 统一离线守护
  `HF_HUB_OFFLINE=1 / HF_DATASETS_OFFLINE=1 / TRANSFORMERS_OFFLINE=1 /
  HF_HUB_DISABLE_TELEMETRY=1`——查找快速失败（LocalEntryNotFoundError），
  `try_load_tokenizer` 已捕获返回 None，测试断言只覆盖 workload config，不受影响。
  修复后 cli 套件 631 passed。
- **影响版本**：0.5.4 线（任何含 HF 依赖路径的测试）。**上游缺陷**：否
  （上游测试假定可联网或 transformers 未安装）。
- **状态**：已规避（离线守护入 mars/tests/，注明原因）。

## 8. 服务 API 测试与真实协议不匹配（测试代码，2026-12-24 修复）

- **现象**：batch2 中 `test_service_api.py` 两测试失败：socket 协议
  `AttributeError: 'NoneType' object has no attribute 'to_string'`；
  controller HTTP `404`。
- **根因**：① `ClientMetaMessage.serialize()` 对一切命令（含 HEALTH）要求
  非空 key（`key.to_string()`），测试对 HEALTH 传了 `key=None`；② controller
  `GET /` 在前端静态资产未随 wheel 打包时返回 404（文档化行为），且
  `/lookup`/`/health` 数据路径需已注册 worker（集成栈范畴）。
- **规避**：① HEALTH 传真实 key（服务端忽略之）；② controller 面改为
  `/openapi.json` 路由集 + schema 确定性校验，`GET /` 接受 200/404 两态。
- **状态**：已修复（复跑结果见 PORT-HISTORY「功能测试闭环」）。

## 9. cli 套件退出时段错误（偶发，未复现）

- **现象**：2026-12-24 一次 cli 批次运行中，631 用例全过后进程退出阶段
  core dump（EXIT=139，"timeout: the monitored command dumped core"）。
- **根因**：未定论——同日 faulthandler 复跑（`-X faulthandler`）EXIT=0 未复现；
  疑似解释器退出阶段与 CUDA/numba teardown 的竞态（同机曾见
  `CudaIPCTypes.cpp: Producer process has been terminated before all shared
  CUDA tensors released` 警告族）。
- **影响**：测试结论不受影响（用例全过）；仅批次退出码。
- **状态**：待观察（若复现，用 faulthandler traceback 定位）。

## 10. 可选后端依赖缺失（collect 阶段 ModuleNotFoundError，实证）

- **现象**：全量 collect（5991 用例）5 个导入错误：
  `test_bigtable_l2_adapter{,_integration}.py`、`test_bigtable_integration.py`
  （缺 `google.cloud.bigtable`）、`test_s3_l2_adapter.py`（缺 `awscrt`）、
  `test_pos_kernels.py`（缺 `vllm`）。
- **根因**：离线真机未安装对应可选依赖（air-gapped）。
- **规避**：这些面定性为不支持/初判不支持（各清单文件），不纳入回归门禁。
- **状态**：已定界。

## 11. usage telemetry 测试日志噪声

- **现象**：telemetry 相关测试输出 ERROR 级日志
  "ContinuousUsageContext instance already created with different metadata"。
- **根因**：测试内多实例构造的预期路径（日志文案自注 "except in test"）。
- **状态**：非问题（日志噪声，测试通过）。
