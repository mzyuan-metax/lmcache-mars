#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Upstream test suite runnable surfaces for lmcache-mars (regression gate).
#
# Runs the upstream pytest suites that are executable on the Mars stack
# from the source tree (LMCACHE_SRC, default ~/lmcache-mars-build/src with
# the built extensions copied into the tree per AGENTS.md §5.4). Suites
# requiring optional backends not enabled on this stack (vllm import for
# the EC connector, cuFile/GDS, nixl, awscrt/S3, bigtable, redis server,
# distributed serde) are out of scope — see mars/reports/ for the coverage
# accounting.
#
# Run conditions: real-card Mars GPU host; queue under the GPU lock on
# shared hosts (this script does not self-flock):
#   flock -w 7200 /home/test/.gpu-test.lock bash mars/tests/run_upstream_suites.sh
#
# Usage: bash mars/tests/run_upstream_suites.sh   (env: LMCACHE_SRC,
#        CUDA_VISIBLE_DEVICES; see env_setup.sh for the full env contract)

set -u
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck disable=SC1091
. "$HERE/env_setup.sh"

SRC=${LMCACHE_SRC:?LMCACHE_SRC not set and no default}
if [ ! -d "$SRC/tests" ]; then
  echo "ERROR: source tree with tests/ not found at $SRC" >&2
  exit 2
fi

PY=${LMCACHE_PY:-$HOME/venv-lmcache/bin/python}
cd "$SRC" || exit 2

run() {
  name=$1; shift
  echo ""
  echo "############ SUITE $name ############"
  timeout 3600 "$PY" -m pytest "$@" -q --no-header -p no:cacheprovider 2>&1 | tail -25
  local rc=${PIPESTATUS[0]}
  echo "SUITE_${name}_EXIT=$rc"
  return $rc
}

FAIL=0
note() { [ "$1" != "0" ] && FAIL=1; return 0; }

run regression_native \
  tests/v1/lmcache_native/ tests/v1/platform/test_device_ops.py \
  tests/v1/test_cuda_ops_parity.py tests/v1/test_config.py \
  tests/v1/platform/test_event_ipc.py tests/v1/platform/test_event_ipc_ordering.py
note $?

run regression_mem_kernels tests/v1/test_mem_kernels.py
note $?

run regression_rerope tests/v1/test_fused_rerope.py
note $?

run regression_torch_ops tests/v1/test_torch_ops.py
note $?

run mp_mem_kernels tests/v1/test_mp_mem_kernels.py
note $?

run cache_engine_core \
  tests/v1/test_cache_engine.py tests/v1/test_connector.py \
  tests/v1/test_manager.py tests/v1/test_gpu_connector.py \
  tests/v1/test_connector_discovery.py tests/v1/test_ec_connector.py
note $?

run cli tests/cli/
note $?

run controller_lookup tests/v1/cache_controller/ tests/v1/lookup_client/
note $?

run storage_local \
  tests/v1/storage_backend/test_local_cpu_backend.py \
  tests/v1/storage_backend/test_local_disk_backend.py \
  tests/v1/storage_backend/test_fs_connector.py \
  tests/v1/storage_backend/test_fs_native_connector.py \
  tests/v1/storage_backend/test_path_sharder.py \
  tests/v1/storage_backend/test_audit_connector.py \
  tests/v1/storage_backend/test_batched_message_sender.py
note $?

run root_tests \
  tests/test_serde.py tests/test_utils.py tests/test_banner.py \
  tests/test_observability.py tests/test_usage_telemetry.py
note $?

echo ""
if [ $FAIL -eq 0 ]; then
  echo "UPSTREAM_SUITES_ALL_PASS"
  exit 0
else
  echo "UPSTREAM_SUITES_FAILURES"
  exit 1
fi
