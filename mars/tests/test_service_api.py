# SPDX-License-Identifier: Apache-2.0
"""Service API surface: lmcache_server (socket) + lmcache_controller (HTTP).

LMCache exposes two service processes:

1. ``lmcache_server <host> <port> [storage]`` — a standalone KV cache server
   speaking a struct-packed socket protocol (lmcache/v1/protocol.py):
   ClientMetaMessage header + optional payload; commands PUT / GET / EXIST /
   HEALTH; replies are ServerMetaMessage (+ payload for GET). Storage
   backend "cpu" = in-process LMSLocalBackend.

2. ``lmcache_controller --host H --port P`` — the cache controller API
   server (FastAPI): GET / (dashboard), POST /lookup, /health, /clear,
   /pin, /compress, /decompress, /move, /check_finish, /query_worker_info,
   /query_instance. Workers register via the monitor (pull/reply) sockets.
   NOTE: the data-path endpoints (/lookup, /health, ...) dispatch through
   the controller manager to *registered workers*; with no workers they may
   return 500, and GET / returns 404 when the frontend static assets are
   not bundled (the wheel ships no frontend build). This test therefore
   verifies the HTTP *surface* (route set + schemas via /openapi.json)
   deterministically; worker-backed data paths belong to the integration
   stack scope (see mars/docs/service-api-list.md, 初判不支持 section).

Checks
------
Socket server:
  * HEALTH -> SUCCESS (note: ClientMetaMessage.serialize() requires a key
    for every command — the server ignores it for HEALTH)
  * PUT then GET returns the payload bit-exact (roundtrip through the
    storage backend)
  * EXIST -> SUCCESS for a stored key, FAIL for an unknown key
  * GET for an unknown key -> FAIL
HTTP controller:
  * GET /openapi.json -> 200 and the documented route set is present
  * GET / -> 200 (dashboard) or 404 (frontend assets not bundled)

Run conditions
--------------
* Any host with lmcache installed (CPU-only services; no GPU required).
* Free TCP ports (allocated dynamically).

Run
---
    bash mars/tests/run_all.sh            # one-click (recommended)
    # or, from this directory:
    python -m pytest test_service_api.py -q

Expected: all tests pass wherever the wheel is installed.
"""
import os

os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

import json
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest
import torch

from lmcache.utils import CacheEngineKey
from lmcache.v1.memory_management import MemoryFormat
from lmcache.v1.protocol import (
    ClientCommand,
    ClientMetaMessage,
    ServerMetaMessage,
    ServerReturnCode,
)

VENV_BIN = os.path.dirname(sys.executable)


def _bin(name):
    path = shutil.which(name)
    if path is None:
        candidate = os.path.join(VENV_BIN, name)
        if os.path.exists(candidate):
            return candidate
        pytest.skip(f"{name} entry point not found")
    return path


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _wait_port(port, timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=2):
                return True
        except OSError:
            time.sleep(0.5)
    raise TimeoutError(f"port {port} not listening within {timeout}s")


def _recvall(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def _rpc(port, command, key=None, payload=b"", expect_reply=True):
    """One socket roundtrip; returns (ServerMetaMessage | None, body)."""
    sock = socket.create_connection(("127.0.0.1", port), timeout=60)
    try:
        meta = ClientMetaMessage(
            command,
            key,
            len(payload),
            MemoryFormat.KV_2LTD,
            torch.float16,
            torch.Size((0, 0, 0, 0)),
            None,
        )
        sock.sendall(meta.serialize())
        if payload:
            sock.sendall(payload)
        if not expect_reply:
            return None, b""
        hdr = _recvall(sock, ServerMetaMessage.packlength())
        if len(hdr) < ServerMetaMessage.packlength():
            raise RuntimeError("short header from server")
        resp = ServerMetaMessage.deserialize(hdr)
        body = _recvall(sock, resp.length) if resp.length else b""
        return resp, body
    finally:
        sock.close()


def test_lmcache_server_socket_protocol():
    port = _free_port()
    proc = subprocess.Popen(
        [_bin("lmcache_server"), "127.0.0.1", str(port), "cpu"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_port(port)

        key = CacheEngineKey(
            model_name="mars_svc_model",
            world_size=1,
            worker_id=0,
            chunk_hash=424242,
            dtype=torch.float16,
        )

        # HEALTH (server ignores the key, but ClientMetaMessage.serialize()
        # requires one for every command — pass a real key)
        resp, _ = _rpc(port, ClientCommand.HEALTH, key=key)
        assert resp.code == ServerReturnCode.SUCCESS

        # PUT + GET roundtrip (bit-exact)
        payload_t = torch.randn(16, 32, dtype=torch.float16)
        payload = payload_t.numpy().tobytes()
        resp, _ = _rpc(
            port, ClientCommand.PUT, key=key, payload=payload, expect_reply=False
        )

        resp, _ = _rpc(port, ClientCommand.EXIST, key=key)
        assert resp.code == ServerReturnCode.SUCCESS

        resp, body = _rpc(port, ClientCommand.GET, key=key)
        assert resp.code == ServerReturnCode.SUCCESS
        assert body == payload, "GET payload differs from PUT payload"

        # unknown key -> FAIL
        unknown = CacheEngineKey(
            model_name="mars_svc_model",
            world_size=1,
            worker_id=0,
            chunk_hash=999999,
            dtype=torch.float16,
        )
        resp, _ = _rpc(port, ClientCommand.EXIST, key=unknown)
        assert resp.code == ServerReturnCode.FAIL
        resp, _ = _rpc(port, ClientCommand.GET, key=unknown)
        assert resp.code == ServerReturnCode.FAIL
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_lmcache_controller_http_surface():
    api_port = _free_port()
    pull_port = _free_port()
    reply_port = _free_port()
    proc = subprocess.Popen(
        [
            _bin("lmcache_controller"),
            "--host", "127.0.0.1",
            "--port", str(api_port),
            "--monitor-ports",
            json.dumps({"pull": pull_port, "reply": reply_port}),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_port(api_port, timeout=180)

        # HTTP surface: /openapi.json (FastAPI auto-generated) must expose
        # the documented controller route set. This is deterministic —
        # worker-backed data paths (/lookup, /health, ...) need registered
        # workers and are integration-stack scope.
        with urllib.request.urlopen(
            f"http://127.0.0.1:{api_port}/openapi.json", timeout=30
        ) as r:
            assert r.status == 200
            spec = json.loads(r.read())
        paths = spec.get("paths", {})
        for route in (
            "/",
            "/query_instance",
            "/lookup",
            "/clear",
            "/pin",
            "/compress",
            "/decompress",
            "/move",
            "/health",
            "/check_finish",
            "/query_worker_info",
        ):
            assert route in paths, f"controller route {route} missing"
        assert "post" in paths["/lookup"]
        assert "post" in paths["/health"]

        # GET / -> dashboard HTML when frontend assets are bundled,
        # otherwise the documented 404 "Frontend not found" placeholder.
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{api_port}/", timeout=30
            ) as r:
                assert r.status == 200
                body = r.read().lower()
                assert b"<html" in body or b"<!doctype" in body or b"<h1" in body
        except urllib.error.HTTPError as e:
            assert e.code == 404, f"unexpected status {e.code} on GET /"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
