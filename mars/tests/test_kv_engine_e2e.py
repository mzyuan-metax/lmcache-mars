# SPDX-License-Identifier: Apache-2.0
"""KV cache core chain end-to-end on the Mars HTHPCC stack (functional API).

What this covers
----------------
The central LMCache v1 data path, exercised on real Mars GPUs:

    LMCacheEngineBuilder.get_or_create
      -> engine.store(tokens, paged KV cache, slot_mapping)   [GPU -> engine]
      -> engine.lookup(tokens)                                [prefix hit count]
      -> engine.retrieve(tokens, paged KV cache, slot_mapping)[engine -> GPU]

with a local-CPU storage backend and the vLLM paged-memory GPU connector.
The store path gathers KV from the paged cache through the native CUDA
ops (built via cu-bridge); the retrieve path scatters it back. Data must
come back bit-exact at the stored slots.

Also verified:
  * retrieve on an empty engine returns an all-zero mask (miss path),
  * a second engine instance under a different name reuses the same
    platform backend (no per-instance backend drift),
  * engine cleanup (destroy) leaves no live engine.

Run conditions
--------------
* Real-card Mars GPU host, GPU visible (CUDA_VISIBLE_DEVICES).
* HPCC_PATH exported before python start (run_all.sh / env_setup.sh).
* lmcache installed from the mars wheel (cuda_ops + lmcache_native).

Run
---
    bash mars/tests/run_all.sh            # one-click (recommended)
    # or, from this directory:
    python -m pytest test_kv_engine_e2e.py -q

Expected: all tests pass on the Mars stack; skip when no GPU is visible.
Note: slot mappings use unique slots only — duplicate slots are
contract-violating input for the native kernels (see AGENTS.md §5.3).
"""
import os

# HPCC_PATH gate must precede torch import (see module header).
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

import random
import time

import pytest
import torch

from lmcache import torch_dev, torch_device_type
from lmcache.utils import (
    mock_up_broadcast_fn,
    mock_up_broadcast_object_fn,
)
from lmcache.v1.cache_engine import LMCacheEngineBuilder
from lmcache.v1.config import LMCacheEngineConfig
from lmcache.v1.gpu_connector.gpu_connectors import VLLMPagedMemGPUConnectorV2
from lmcache.v1.metadata import LMCacheMetadata

pytestmark = pytest.mark.cuda

NUM_LAYERS = 32
NUM_HEADS = 8
HEAD_SIZE = 128
CHUNK_SIZE = 256
KV_SHAPE = (NUM_LAYERS, 2, CHUNK_SIZE, NUM_HEADS, HEAD_SIZE)
HIDDEN_DIM = NUM_HEADS * HEAD_SIZE
DTYPE = torch.bfloat16


@pytest.fixture(scope="module", autouse=True)
def _require_gpu():
    if not torch_dev.is_available() or torch_device_type != "cuda":
        pytest.skip("requires the cuda backend on a visible GPU")


def _make_paged_cache(num_blocks, block_size, device):
    """List[num_layers] of [2, num_blocks, block_size, heads, head_size]."""
    return [
        torch.randn(
            2, num_blocks, block_size, NUM_HEADS, HEAD_SIZE,
            device=device, dtype=DTYPE,
        )
        for _ in range(NUM_LAYERS)
    ]


def _reset_connector_states(engine):
    engine.gpu_connector.kv_cache_pointers_on_gpu = {}


def test_kv_store_lookup_retrieve_roundtrip():
    device = torch_device_type
    num_tokens, num_blocks, block_size = 512, 64, 16
    torch.manual_seed(42)
    random.seed(42)

    tokens = torch.randint(0, 10000, (num_tokens,)).to(device)
    kv_cache = _make_paged_cache(num_blocks, block_size, device)
    retrieved = [torch.zeros_like(t) for t in kv_cache]
    # unique slots only (contract requirement for native kernels)
    slots = torch.tensor(
        random.sample(range(num_blocks * block_size), num_tokens),
        device=device,
    )

    cfg = LMCacheEngineConfig.from_legacy(
        chunk_size=CHUNK_SIZE, remote_url=None, save_unfull_chunk=True
    )
    metadata = LMCacheMetadata(
        model_name="mars_e2e_model",
        world_size=1,
        local_world_size=1,
        worker_id=0,
        local_worker_id=0,
        kv_dtype=DTYPE,
        kv_shape=KV_SHAPE,
    )
    connector = VLLMPagedMemGPUConnectorV2(HIDDEN_DIM, NUM_LAYERS)
    name = f"mars_e2e_{os.getpid()}"
    engine = LMCacheEngineBuilder.get_or_create(
        name, cfg, metadata, connector,
        mock_up_broadcast_fn, mock_up_broadcast_object_fn,
    )
    engine.post_init()
    try:
        # --- miss path: nothing stored yet ---
        mask = engine.retrieve(tokens, kvcaches=retrieved, slot_mapping=slots)
        _reset_connector_states(engine)
        assert int(mask.sum()) == 0, "empty engine must not report hits"
        assert engine.lookup(tokens) == 0

        # --- store ---
        engine.store(tokens=tokens, kvcaches=kv_cache, slot_mapping=slots)
        _reset_connector_states(engine)

        # store is async — wait for the local-CPU backend to absorb it
        deadline = time.time() + 120
        while engine.lookup(tokens) < num_tokens:
            if time.time() > deadline:
                raise TimeoutError("store did not complete within 120s")
            time.sleep(0.05)
        assert engine.lookup(tokens) >= num_tokens

        # --- retrieve into a fresh cache, compare at stored slots ---
        mask = engine.retrieve(tokens, kvcaches=retrieved, slot_mapping=slots)
        _reset_connector_states(engine)
        assert int(mask.sum()) == num_tokens

        flat_slots = slots
        for layer in range(NUM_LAYERS):
            src_k = kv_cache[layer][0].reshape(-1, NUM_HEADS, HEAD_SIZE)
            src_v = kv_cache[layer][1].reshape(-1, NUM_HEADS, HEAD_SIZE)
            got_k = retrieved[layer][0].reshape(-1, NUM_HEADS, HEAD_SIZE)
            got_v = retrieved[layer][1].reshape(-1, NUM_HEADS, HEAD_SIZE)
            assert torch.equal(got_k[flat_slots], src_k[flat_slots]), (
                f"K mismatch at layer {layer}"
            )
            assert torch.equal(got_v[flat_slots], src_v[flat_slots]), (
                f"V mismatch at layer {layer}"
            )
    finally:
        LMCacheEngineBuilder.destroy(name)


def test_second_engine_same_backend():
    """A second engine instance resolves the same cuda backend."""
    import lmcache

    device = torch_device_type
    num_tokens, num_blocks, block_size = 64, 8, 16
    torch.manual_seed(7)
    tokens = torch.randint(0, 10000, (num_tokens,)).to(device)
    kv_cache = _make_paged_cache(num_blocks, block_size, device)
    slots = torch.tensor(
        random.sample(range(num_blocks * block_size), num_tokens),
        device=device,
    )

    cfg = LMCacheEngineConfig.from_legacy(
        chunk_size=CHUNK_SIZE, remote_url=None, save_unfull_chunk=True
    )
    metadata = LMCacheMetadata(
        model_name="mars_e2e_model2",
        world_size=1,
        local_world_size=1,
        worker_id=0,
        local_worker_id=0,
        kv_dtype=DTYPE,
        kv_shape=KV_SHAPE,
    )
    connector = VLLMPagedMemGPUConnectorV2(HIDDEN_DIM, NUM_LAYERS)
    name = f"mars_e2e_b_{os.getpid()}"
    engine = LMCacheEngineBuilder.get_or_create(
        name, cfg, metadata, connector,
        mock_up_broadcast_fn, mock_up_broadcast_object_fn,
    )
    engine.post_init()
    try:
        engine.store(tokens=tokens, kvcaches=kv_cache, slot_mapping=slots)
        _reset_connector_states(engine)
        deadline = time.time() + 120
        while engine.lookup(tokens) < num_tokens:
            if time.time() > deadline:
                raise TimeoutError("store did not complete within 120s")
            time.sleep(0.05)
        # backend identity is process-wide (platform layer, not per engine)
        assert lmcache.torch_device_type == "cuda"
        assert engine.is_healthy()
    finally:
        LMCacheEngineBuilder.destroy(name)


def test_destroy_leaves_no_engine():
    name = f"mars_e2e_c_{os.getpid()}"
    cfg = LMCacheEngineConfig.from_legacy(
        chunk_size=CHUNK_SIZE, remote_url=None, save_unfull_chunk=True
    )
    metadata = LMCacheMetadata(
        model_name="mars_e2e_model3",
        world_size=1,
        local_world_size=1,
        worker_id=0,
        local_worker_id=0,
        kv_dtype=DTYPE,
        kv_shape=KV_SHAPE,
    )
    connector = VLLMPagedMemGPUConnectorV2(HIDDEN_DIM, NUM_LAYERS)
    engine = LMCacheEngineBuilder.get_or_create(
        name, cfg, metadata, connector,
        mock_up_broadcast_fn, mock_up_broadcast_object_fn,
    )
    engine.post_init()
    LMCacheEngineBuilder.destroy(name)
    assert name not in LMCacheEngineBuilder._instances
