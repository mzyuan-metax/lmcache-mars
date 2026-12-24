# SPDX-License-Identifier: Apache-2.0
"""Pytest conftest for the lmcache-mars functional test suite (mars/tests).

Run conditions (see also run_all.sh / env_setup.sh):
  * Real-card Mars GPU host with a visible GPU (CUDA_VISIBLE_DEVICES).
  * HPCC_PATH exported BEFORE python starts — the mars torch build gates its
    hpcc backend on it at import time. run_all.sh exports it via env_setup.sh;
    this conftest is the second layer for direct ``pytest`` invocations and
    uses setdefault so an explicit export always wins.
  * lmcache installed from the mars wheel (cuda_ops / lmcache_native /
    lmcache_redis / lmcache_fs extensions present).

This file must not import torch/lmcache at module scope beyond the env guard;
test modules do their own imports after the guard.
"""
import os

# Layer 2 of the HPCC_PATH gate (layer 1: env_setup.sh before python start).
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")
os.environ.setdefault("LMCACHE_TRACK_USAGE", "false")
