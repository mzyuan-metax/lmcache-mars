# mars/ENV — 离线真机环境快照

> 真卡机环境口径（事实记录；约束与踩坑见根目录 AGENTS.md）。
> 不含内网 IP / 凭据 / SSH 信息（红线）。

## 硬件

- Mars GPU ×2（Mars HTHPCC 平台；验证使用其一，另一卡可承载外部服务）
- 共享主机（多工作线），GPU 任务经 flock 排队（`/home/test/.gpu-test.lock` 口径）

## 软件栈

| 项 | 版本/口径 |
|---|---|
| HTHPCC SDK | `/opt/hpcc`（3.10.2.6 代际） |
| cu-bridge | `/opt/hpcc/tools/cu-bridge`（nvcc→cucc→htcc 翻译链） |
| cu-bridge 包装目录 | `~/fa-cudir`（`bin/nvcc`、`bin/gnu` → `cucc`；include/lib64 软链；CUDA_HOME 直指本尊） |
| LLVM 工具链 | `/opt/hpcc/htgpu_llvm/bin` |
| Python | 3.12（conda base `/opt/conda`） |
| 项目 venv | `~/venv-lmcache`（`python -m venv --system-site-packages`，基 interpreter 提供 torch） |
| torch | 2.13.1（H2D 修复版，本地版本段 `+torch2.13.1.hpcc3.10.2.6`） |
| triton | 3.6.0（`+mars3.10.2.6`） |
| 项目 wheel | `lmcache-0.5.4+lmcache0.5.4.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl`（≈3.0MB，4 扩展） |

## 环境变量（测试/运行口径）

完整 export 块见 AGENTS.md §4.2 与 `mars/tests/env_setup.sh`（后者为测试入口，
含 air-gapped 离线守护 HF_HUB_OFFLINE / HF_DATASETS_OFFLINE /
TRANSFORMERS_OFFLINE / HF_HUB_DISABLE_TELEMETRY）。

关键时序：**HPCC_PATH 必须先于任何 `import torch`**（mars torch 在导入时以
`USE_HPCC = bool(os.getenv("HPCC_PATH"))` 门控 hpcc 后端）。

## 依赖来源

- 离线 wheelhouse 口径：本地预下载 → rsync 带入 → `pip install --no-index
  --find-links <wheelhouse> --no-deps`（脚本 `mars/scripts/install_deps.sh`，
  版本单一事实源 `mars/requirements.txt`）。
- 可选后端依赖（nixl/awscrt/cufile-python/google-cloud-bigtable/vllm/sglang）
  不在离线环境——对应面定性见 mars/docs/ 各清单。

## 网络

- air-gapped：无外网。任何联网路径必须离线守护（HF_*_OFFLINE 等），
  否则 huggingface_hub 等库重试退避可致挂起（KNOWN-ISSUES #7）。
