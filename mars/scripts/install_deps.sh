#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# lmcache-mars 离线依赖安装脚本（air-gapped 真机口径）。
#
# 用法：
#   bash mars/scripts/install_deps.sh [wheelhouse目录]
#
# 行为：
# - 默认 wheelhouse = $HOME/lmcache-mars-wheelhouse（可用参数覆盖，
#   或设 WHEELHOUSE 环境变量）；
# - 全程离线：pip install --no-index --find-links <wheelhouse> --no-deps，
#   逐包安装 mars/requirements.txt 列出的已验证版本；
# - 幂等：已装且版本匹配则跳过。
#
# 注意：
# - torch/triton/lmcache 为 Mars 生态构建产物，wheelhouse 必须预置对应
#   本地版本标识 wheel（含 SDK 版本段，见 requirements.txt）；
# - 隔离 venv 口径：--system-site-packages 继承基 interpreter 的
#   torch 等基线依赖时，torch/triton/lmcache 三行可跳过（脚本自动探测）。
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
REQ="$HERE/../requirements.txt"
WHEELHOUSE=${1:-${WHEELHOUSE:-$HOME/lmcache-mars-wheelhouse}}
PY=${LMCACHE_PY:-$HOME/venv-lmcache/bin/python}

[ -x "$PY" ] || { echo "ERROR: python not found: $PY (set LMCACHE_PY)" >&2; exit 2; }
[ -d "$WHEELHOUSE" ] || { echo "ERROR: wheelhouse not found: $WHEELHOUSE" >&2; exit 2; }
[ -f "$REQ" ] || { echo "ERROR: requirements file not found: $REQ" >&2; exit 2; }

echo "== lmcache-mars offline dependency install =="
echo "python     : $PY"
echo "wheelhouse : $WHEELHOUSE"

# 离线安装：--no-index 禁网、--find-links 本地轮子、--no-deps 防解析外网
"$PY" -m pip install --no-index --find-links "$WHEELHOUSE" --no-deps \
  -r "$REQ"

echo "== done =="
"$PY" -m pip list 2>/dev/null | grep -i -E "lmcache|torch|triton" || true
