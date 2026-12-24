# SPDX-License-Identifier: Apache-2.0
# Shared environment for lmcache-mars real-card tests.
#
# Source this BEFORE launching any python process:
#   . mars/tests/env_setup.sh
#
# Why the order matters: the mars torch build gates its hpcc backend on
# HPCC_PATH being present at import time (USE_HPCC = bool(os.getenv(...))),
# so HPCC_PATH must be exported before `import torch` happens anywhere.
# run_all.sh and the test modules enforce this too (conftest.py + module
# headers); this script is the primary layer.

export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export CUDA_HOME="${CUDA_HOME:-$HOME/fa-cudir}"
export HPCC_CLANG_PATH="${HPCC_CLANG_PATH:-/opt/hpcc/htgpu_llvm/bin}"
export PATH="$HOME/venv-lmcache/bin:$HOME/fa-cudir/bin:/opt/hpcc/htgpu_llvm/bin:/opt/hpcc/bin:$PATH"
export LD_LIBRARY_PATH="/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:${LD_LIBRARY_PATH:-}"
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200

# Test-run hygiene: no usage telemetry, no bytecode writes, GPU1 by default
# (GPU0 may carry external services on the shared host).
export LMCACHE_TRACK_USAGE=false
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

# Air-gapped offline guard (mandatory on the isolated real-card host).
# Reason: tests/cli/.../workloads/test_create_workload.py builds the
# prefix-suffix-tuner workload, whose constructor calls
# try_load_tokenizer("test-model") -> transformers AutoTokenizer.from_pretrained
# -> huggingface_hub HEAD https://huggingface.co/... On this air-gapped host
# that connection is blackholed: huggingface_hub retries 5 times with
# exponential backoff (1+2+4+8+16s+) per call, and with several such tests
# the cli suite stalls long enough to hit the suite timeout (observed
# EXIT=143 SIGTERM). With HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE set, the
# lookup fails fast with LocalEntryNotFoundError, which try_load_tokenizer
# already catches (returns None, logs a warning) — test assertions only
# cover workload config, so results are unaffected. HF_DATASETS_OFFLINE and
# HF_HUB_DISABLE_TELEMETRY close the remaining hub/telemetry egress paths.
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1

# Optional: source tree for the upstream suite portion of run_all.sh
# (defaults to the conventional real-card build location).
export LMCACHE_SRC="${LMCACHE_SRC:-$HOME/lmcache-mars-build/src}"
