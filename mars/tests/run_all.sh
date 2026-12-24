#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# lmcache-mars functional test one-click runner (mars/tests).
#
# What it runs
# ------------
# Part A (default): the structured mars/tests suite — platform backend
#   detection, KV engine store/retrieve roundtrip, guard-adaptation
#   confirmation, CLI surface, service API (socket + HTTP).
# Part B (opt-in, WITH_UPSTREAM=1): the upstream test suite runnable
#   surfaces (regression + newly covered areas) from the source tree
#   (LMCACHE_SRC). See run_upstream_suites.sh.
#
# Run conditions
# --------------
# * Real-card Mars GPU host for Parts A-GPU tests and B; the CLI/service
#   portions are CPU-only.
# * Shared-host GPU discipline: queue under the GPU lock, e.g.
#     flock -w 7200 /home/test/.gpu-test.lock bash mars/tests/run_all.sh
#   (this script does NOT self-flock to avoid double-lock deadlocks).
# * HPCC_PATH is exported before python starts (env_setup.sh) — the mars
#   torch build gates its hpcc backend on it at import time.
#
# Usage
# -----
#   bash mars/tests/run_all.sh                 # structured suite
#   WITH_UPSTREAM=1 bash mars/tests/run_all.sh # + upstream runnable surfaces
#   SKIP=cli,service bash mars/tests/run_all.sh  # skip named test files
#
# Exit code: 0 only if every executed test passed.

set -u
HERE=$(cd "$(dirname "$0")" && pwd)

# Layer 1 of the env gate: HPCC_PATH & friends before any python starts.
# shellcheck disable=SC1091
. "$HERE/env_setup.sh"

PY=${LMCACHE_PY:-$HOME/venv-lmcache/bin/python}
if [ ! -x "$PY" ]; then
  echo "ERROR: python not found at $PY (set LMCACHE_PY)" >&2
  exit 2
fi

echo "=============================================="
echo " lmcache-mars functional tests"
echo " python : $PY"
echo " HPCC   : $HPCC_PATH"
echo " GPU    : CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "=============================================="

# ---- Part A: structured suite (neutral CWD -> installed wheel wins) -------
cd "$HERE"
TESTS=(test_platform_backend.py test_kv_engine_e2e.py test_guard_adaptations.py
       test_cli_surface.py test_service_api.py)
if [ -n "${SKIP:-}" ]; then
  IFS=',' read -ra SKIP_LIST <<< "$SKIP"
  KEEP=()
  for t in "${TESTS[@]}"; do
    base=${t%.py}
    skip_it=0
    for s in "${SKIP_LIST[@]}"; do
      [ "$base" = "$s" ] && skip_it=1
    done
    [ $skip_it -eq 0 ] && KEEP+=("$t")
  done
  TESTS=("${KEEP[@]}")
fi

echo ""
echo ">>> Part A: structured suite (${TESTS[*]})"
"$PY" -m pytest "${TESTS[@]}" -q --no-header -p no:cacheprovider
PART_A=$?
echo "PART_A_EXIT=$PART_A"

# ---- Part B: upstream runnable surfaces (opt-in) --------------------------
PART_B=0
if [ "${WITH_UPSTREAM:-0}" = "1" ]; then
  echo ""
  echo ">>> Part B: upstream runnable suites (LMCACHE_SRC=$LMCACHE_SRC)"
  bash "$HERE/run_upstream_suites.sh"
  PART_B=$?
  echo "PART_B_EXIT=$PART_B"
fi

echo ""
if [ $PART_A -eq 0 ] && [ $PART_B -eq 0 ]; then
  echo "ALL_TESTS_PASS"
  exit 0
else
  echo "TEST_FAILURES (partA=$PART_A partB=$PART_B)"
  exit 1
fi
