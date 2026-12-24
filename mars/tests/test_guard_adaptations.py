# SPDX-License-Identifier: Apache-2.0
"""Behavioral confirmation of the two guard adaptations (AGENTS.md §5.1/§5.2).

The lmcache-mars port carries exactly two source adaptations, both defensive
(guarding dead code / non-portable PTX). This module confirms each still
holds on the target stack:

Adaptation 1 — ``cuda_fp8.h`` dead-include guard (csrc/cuda/mem_kernels.cu)
    The target SDK's cuda_fp8 shim pulls in __half comparison operators that
    clash with torch cpp_extension's -D__CUDA_NO_HALF_OPERATORS__ flags. No
    kernel in the tree references any FP8 type (the include is dead), so the
    include is gated behind an opt-in ``LMCACHE_INCLUDE_CUDA_FP8`` macro
    (default off).
    Confirmation: the guard is present in source, the macro is not defined
    by the build profiles, and the extension imports cleanly (the import
    itself proves the guard-off build path works on the target stack).

Adaptation 2 — non-portable inline PTX replaced (csrc/cuda/mp_mem_kernels.cu)
    Upstream used ld.global.cs.v4.u32 / st.global.cs.v4.u32 inline PTX with
    a 64-bit "l" address constraint. htcc asm constraints are 32-bit integer
    only and cu-bridge does no PTX instruction translation; the two helpers
    were replaced with plain vector accesses (.cs is a cache hint only — no
    semantic change).
    Confirmation: no inline asm remains in the file, and the mp block KV
    transfer kernel runs a bit-exact D2H->H2D roundtrip on the real card
    (GPU-side comparison; mirrors tests/v1/test_mp_mem_kernels.py at small
    scale — the full upstream suite is run by run_upstream_suites.sh).

Run conditions
--------------
* Real-card Mars GPU host, GPU visible (CUDA_VISIBLE_DEVICES).
* HPCC_PATH exported before python start (run_all.sh / env_setup.sh).
* Source checks need the repo tree (LMCACHE_SRC env or the checkout
  containing mars/tests); they skip gracefully when absent.

Run
---
    bash mars/tests/run_all.sh            # one-click (recommended)
    # or, from this directory:
    python -m pytest test_guard_adaptations.py -q

Expected: all tests pass on the Mars stack; functional test skips when no
GPU is visible.
"""
import os

# HPCC_PATH gate must precede torch import (see module header).
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

from pathlib import Path

import pytest
import torch

from lmcache import torch_dev, torch_device_type

pytestmark = pytest.mark.cuda


def _source_root():
    """Locate a repo tree containing csrc/ (for source-level checks)."""
    env = os.environ.get("LMCACHE_SRC")
    candidates = []
    if env:
        candidates.append(Path(env))
    candidates.append(Path(__file__).resolve().parents[2])
    for cand in candidates:
        if (cand / "csrc" / "cuda").is_dir():
            return cand
    return None


# --------------------------------------------------------------------------
# Adaptation 1: cuda_fp8.h dead-include guard
# --------------------------------------------------------------------------


def test_fp8_guard_present_in_source():
    root = _source_root()
    if root is None:
        pytest.skip("repo tree with csrc/ not available for source check")
    src = (root / "csrc" / "cuda" / "mem_kernels.cu").read_text()
    assert "#ifdef LMCACHE_INCLUDE_CUDA_FP8" in src
    assert "#include <cuda_fp8.h>" in src
    # the guard must wrap the include (include appears after the #ifdef)
    assert src.index("#ifdef LMCACHE_INCLUDE_CUDA_FP8") < src.index(
        "#include <cuda_fp8.h>"
    )


def test_fp8_guard_not_enabled_by_build_profiles():
    root = _source_root()
    if root is None:
        pytest.skip("repo tree with csrc/ not available for source check")
    # no build profile defines the opt-in macro (default off)
    for prof in (root / "setup_extensions").rglob("*.py"):
        text = prof.read_text()
        if "LMCACHE_INCLUDE_CUDA_FP8" in text:
            # if referenced at all, it must not be defined unconditionally
            raise AssertionError(
                f"build profile defines LMCACHE_INCLUDE_CUDA_FP8: {prof}"
            )


def test_cuda_ops_imports_without_fp8():
    """Guard-off build imports cleanly; no fp8 symbols required."""
    import lmcache.cuda_ops  # noqa: F401

    root = _source_root()
    if root is None:
        return
    # dtype-agnostic byte movement: no FP8 type referenced in kernel sources
    for cu in (root / "csrc" / "cuda").glob("*.cu"):
        text = cu.read_text()
        for token in ("__nv_fp8", "nv_fp8_e4m3", "nv_fp8_e5m2"):
            # allowed only inside comments (the adaptation note)
            for line in text.splitlines():
                if token in line and not line.strip().startswith("//"):
                    raise AssertionError(
                        f"fp8 symbol {token} in active code: {cu}"
                    )


# --------------------------------------------------------------------------
# Adaptation 2: inline PTX replaced by plain vector accesses
# --------------------------------------------------------------------------


def test_no_inline_ptx_in_mp_mem_kernels():
    root = _source_root()
    if root is None:
        pytest.skip("repo tree with csrc/ not available for source check")
    src = (root / "csrc" / "cuda" / "mp_mem_kernels.cu").read_text()
    active_src = "\n".join(
        line for line in src.splitlines() if not line.strip().startswith("//")
    )
    import re

    assert not re.search(r"\basm\b", active_src), (
        "inline asm found in mp_mem_kernels.cu"
    )
    # the .cs cache-hint PTX must be gone (comment mention is fine)
    active = [
        line
        for line in src.splitlines()
        if ("ld.global" in line or "st.global" in line)
        and not line.strip().startswith("//")
    ]
    assert not active, f"residual PTX in active code: {active}"


@pytest.fixture(scope="module", autouse=True)
def _require_gpu():
    if not torch_dev.is_available() or torch_device_type != "cuda":
        pytest.skip("requires the cuda backend on a visible GPU")


def test_mp_block_kv_transfer_roundtrip():
    """Minimal multi-layer block KV transfer D2H->H2D, bit-exact (GPU side).

    Mirrors tests/v1/test_mp_mem_kernels.py::test_block_transfer_roundtrip
    at small scale for the default engine KV layout. Exercises the kernels
    whose host-side helpers were de-PTX'd (adaptation 2).
    """
    import lmcache.cuda_ops as cuda_ops
    import lmcache.lmcache_native as nat

    device = torch.device(torch_device_type)
    nl, nb, bs, nh, hs = 1, 64, 16, 4, 64
    hidden = nh * hs
    num_objects, tokens_per_object = 2, 32
    blocks_per_object = tokens_per_object // bs
    total_blocks = num_objects * blocks_per_object
    fmt = nat.EngineKVFormat.NL_X_TWO_NB_BS_NH_HS
    dtype = torch.bfloat16

    torch.manual_seed(11)
    source = [
        torch.randn(2, nb, bs, nh, hs, device=device, dtype=dtype)
        for _ in range(nl)
    ]
    target = [
        torch.zeros(2, nb, bs, nh, hs, device=device, dtype=dtype)
        for _ in range(nl)
    ]
    mem_objects = [
        torch.zeros(2, nl, tokens_per_object, hidden, dtype=dtype).pin_memory()
        for _ in range(num_objects)
    ]

    import random

    rng = random.Random(42)
    ids_d2h = rng.sample(range(nb), total_blocks)
    rest = [i for i in range(nb) if i not in set(ids_d2h)]
    ids_h2d = random.Random(123).sample(rest, total_blocks)

    shape_desc = nat.PageBufferShapeDesc()
    shape_desc.kv_size = 2
    shape_desc.nl = nl
    shape_desc.nb = nb
    shape_desc.bs = bs
    shape_desc.nh = nh
    shape_desc.hs = hs
    shape_desc.element_size = 2  # bf16 = 2 bytes

    def _transfer(vllm_tensors, direction, block_ids):
        ptrs = torch.tensor(
            [t.data_ptr() for t in vllm_tensors], dtype=torch.int64, device=device
        )
        cuda_ops.multi_layer_block_kv_transfer(
            ptrs,
            [m.data_ptr() for m in mem_objects],
            torch.tensor(block_ids, dtype=torch.int64, device=device),
            device,
            direction,
            shape_desc,
            tokens_per_object,
            fmt,
            0,
        )

    _transfer(source, nat.TransferDirection.D2H, ids_d2h)
    torch_dev.synchronize()
    _transfer(target, nat.TransferDirection.H2D, ids_h2d)
    torch_dev.synchronize()

    for i in range(total_blocks):
        src_blk = source[0][:, ids_d2h[i], :, :, :]
        tgt_blk = target[0][:, ids_h2d[i], :, :, :]
        assert torch.equal(src_blk, tgt_blk), f"block pair {i} mismatch"
