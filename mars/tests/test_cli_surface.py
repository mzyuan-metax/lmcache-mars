# SPDX-License-Identifier: Apache-2.0
"""CLI entry-point and subcommand surface (command-line coverage).

LMCache ships three console entry points (pyproject.toml [project.scripts]):
  * ``lmcache``             — CLI toolkit (bench / coordinator / describe /
                              kvcache / mock / ping / query / quota / server /
                              tool / trace), subcommands auto-discovered from
                              lmcache.cli.commands.
  * ``lmcache_server``      — standalone KV cache server (socket protocol).
  * ``lmcache_controller``  — cache controller API server (FastAPI/HTTP).

Checks
------
1. All three entry points exist in the active environment's bin directory.
2. ``lmcache --help`` exits 0 and the auto-discovered subcommand set covers
   the documented commands.
3. Every discovered subcommand answers ``--help`` with exit 0.
4. Functional smoke without any server: ``lmcache mock`` generates fake
   metrics and exits 0.
5. ``lmcache_controller --help`` exits 0 (argparse surface).
6. ``lmcache_server`` with missing arguments exits non-zero with a usage
   message (contract error path; the server itself is exercised in
   test_service_api.py).

Run conditions
--------------
* Any host with lmcache installed (no GPU required — CLI tests are CPU-only;
  HPCC_PATH still exported for consistency with the mars stack).

Run
---
    bash mars/tests/run_all.sh            # one-click (recommended)
    # or, from this directory:
    python -m pytest test_cli_surface.py -q

Expected: all tests pass wherever the wheel is installed.
"""
import os

os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

import shutil
import subprocess
import sys

import pytest

VENV_BIN = os.path.dirname(sys.executable)


def _bin(name):
    path = shutil.which(name)
    if path is None:
        # fall back to the venv bin directory next to this interpreter
        candidate = os.path.join(VENV_BIN, name)
        if os.path.exists(candidate):
            return candidate
        pytest.skip(f"{name} entry point not found in {VENV_BIN}")
    return path


def _run(argv, timeout=120):
    return subprocess.run(
        argv, capture_output=True, text=True, timeout=timeout
    )


def test_entry_points_exist():
    for name in ("lmcache", "lmcache_server", "lmcache_controller"):
        assert os.path.exists(os.path.join(VENV_BIN, name)) or shutil.which(name), (
            f"missing entry point: {name}"
        )


def test_lmcache_help_and_subcommand_set():
    r = _run([_bin("lmcache"), "--help"])
    assert r.returncode == 0, r.stderr
    out = r.stdout
    # documented subcommands (auto-discovered registry)
    for cmd in ("describe", "kvcache", "mock", "ping", "query", "server"):
        assert cmd in out, f"subcommand {cmd} missing from lmcache --help"


def test_all_subcommands_help():
    # enumerate the registry in-process, then verify each --help via CLI
    from lmcache.cli.commands import ALL_COMMANDS

    names = sorted(cmd.name() for cmd in ALL_COMMANDS)
    assert names, "no CLI subcommands discovered"
    lmcache = _bin("lmcache")
    for name in names:
        r = _run([lmcache, name, "--help"])
        assert r.returncode == 0, f"lmcache {name} --help failed: {r.stderr}"


def test_mock_command_functional():
    """Server-free functional path: fake metrics generation, exit 0."""
    r = _run([_bin("lmcache"), "mock", "--name", "mars_test", "--num-items", "3"])
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip(), "mock command produced no output"


def test_controller_help():
    r = _run([_bin("lmcache_controller"), "--help"])
    assert r.returncode == 0, r.stderr
    assert "--port" in r.stdout


def test_server_usage_error_path():
    """lmcache_server <host> <port> [storage] — missing args -> usage + exit 1."""
    r = _run([_bin("lmcache_server")])
    assert r.returncode != 0
    combined = (r.stdout + r.stderr).lower()
    assert "usage" in combined or "host" in combined
