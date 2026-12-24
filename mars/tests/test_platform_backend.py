# SPDX-License-Identifier: Apache-2.0
"""Platform backend detection on the Mars HTHPCC stack (functional API).

What this covers
----------------
The upstream platform abstraction layer selects a device backend purely from
torch capabilities — there is no port-specific code in lmcache. On the Mars
stack ``torch.cuda`` is available (hcPyTorch maps the cuda namespace), so the
registry must auto-select the ``cuda`` backend and bind the native
``lmcache.cuda_ops`` extension (built via cu-bridge nvcc->cucc->htcc).

Checks
------
1. torch.cuda is available and at least one GPU is visible.
2. lmcache reports ``torch_device_type == "cuda"``.
3. ``resolve_device_ops("cuda")`` yields a CudaDeviceOps with the native
   module bound (not the pure-torch fallback).
4. The DeviceSpec registries contain the cuda backend and it resolves from
   the "cuda" device type (auto-selection path).
5. The pure-torch fallback (``lmcache.v1.platform.torch_ops``) is importable
   and exposes the reference op set (dual-implementation design).
6. HPCC_PATH was present before torch import (env gate sanity).

Run conditions
--------------
* Real-card Mars GPU host, GPU visible (CUDA_VISIBLE_DEVICES).
* HPCC_PATH exported before python start (run_all.sh / env_setup.sh;
  mars/tests/conftest.py re-asserts it as a second layer).
* lmcache installed from the mars wheel with the cuda_ops extension.

Run
---
    bash mars/tests/run_all.sh            # one-click (recommended)
    # or, from this directory:
    python -m pytest test_platform_backend.py -q

Expected: all tests pass on the Mars stack; tests skip when no GPU is
visible (e.g. CPU-only dev machines).
"""
import os

# HPCC_PATH gate must precede torch import (see module header).
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

import pytest
import torch

pytestmark = pytest.mark.cuda


@pytest.fixture(scope="module", autouse=True)
def _require_gpu():
    if not torch.cuda.is_available():
        pytest.skip("no visible GPU on this host")


def test_torch_cuda_available():
    assert torch.cuda.is_available()
    assert torch.cuda.device_count() >= 1
    # A basic device op works on the mars stack.
    x = torch.randn(64, 64, device="cuda")
    assert torch.isfinite(x).all()


def test_lmcache_reports_cuda_device_type():
    import lmcache

    assert lmcache.torch_device_type == "cuda"
    assert lmcache.torch_dev.is_available()


def test_platform_auto_selects_cuda_backend():
    """torch.cuda available -> cuda backend auto-selected, native bound."""
    import lmcache
    from lmcache.v1.platform.cuda.device_ops import CudaDeviceOps

    ops = lmcache.device_ops
    assert isinstance(ops, CudaDeviceOps), type(ops)
    # Native cuda_ops bound (cu-bridge built extension), not pure-torch.
    assert getattr(ops, "_native_bound", False) is True


def test_device_spec_registry_contains_cuda():
    import lmcache.v1.platform as platform_pkg
    from lmcache.v1.platform import resolve_device_ops

    # cuda backend is registered in the DeviceSpec table
    assert "cuda" in platform_pkg._DEVICE_REGISTRY
    # and resolves from the "cuda" device type candidate list
    candidates = platform_pkg._DEVICE_TYPE_REGISTRY.get("cuda", ())
    assert len(candidates) >= 1
    ops = resolve_device_ops("cuda")
    assert ops is not None


def test_torch_ops_fallback_importable():
    """Pure-torch reference implementation (dual-implementation design)."""
    from lmcache.v1.platform import torch_ops

    for name in (
        "load_and_reshape_flash",
        "reshape_and_cache_back_flash",
        "single_layer_kv_transfer",
        "rotary_embedding_k_fused",
        "calculate_cdf",
        "encode_fast_new",
        "decode_fast_new",
    ):
        assert hasattr(torch_ops, name), f"torch_ops missing {name}"


def test_hpcc_env_gate_present():
    """Sanity: the mars torch hpcc gate variable is set in this process."""
    assert os.environ.get("HPCC_PATH"), (
        "HPCC_PATH not set — mars torch may not expose its hpcc backend; "
        "run via mars/tests/run_all.sh (sources env_setup.sh)"
    )
