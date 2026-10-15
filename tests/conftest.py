"""Shared pytest fixtures: a CUDA skip marker and a hermetic test environment.

The suite never reads the real ``./data`` directory and never opens a network connection:

* ``ACORN_DATA_DIR`` points at a private temp directory before ``acorn`` is imported, so even
  a default argument bound at import time cannot reach the real data.
* An autouse fixture also gives each test its own empty data directory.
* An autouse fixture makes every IP connection and DNS lookup raise, so a download that a test
  forgot to mock fails loudly instead of fetching gigabytes.
"""

from __future__ import annotations

import atexit
import os
import shutil
import socket
import sys
import tempfile
from pathlib import Path

# The tests use tiny tensors, and ``pytest -n auto`` runs one process per core: a single BLAS
# thread per process is faster than every process fighting for every core. Set before torch loads.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
# One private data root per pytest process (set before ``acorn.utils.constants`` is imported).
_SESSION_DATA_DIR = tempfile.mkdtemp(prefix="acorn-test-data-")
os.environ["ACORN_DATA_DIR"] = _SESSION_DATA_DIR
atexit.register(shutil.rmtree, _SESSION_DATA_DIR, ignore_errors=True)

import pytest  # noqa: E402
import torch  # noqa: E402

import acorn.utils.constants as _constants  # noqa: E402

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path_factory, monkeypatch) -> Path:
    """Point the acorn data root at an empty temp dir so no test reads ``./data``.

    ``DATA_DIR`` is imported by value into several modules (loaders, runners, exporters),
    so every ``acorn.*`` module that holds the default path is patched, not only
    ``acorn.utils.constants``. Tests that need files write them under ``DATA_DIR`` or pass
    an explicit ``data_dir``.
    """
    original = _constants.DATA_DIR
    tmp = tmp_path_factory.mktemp("acorn_data")
    for module in list(sys.modules.values()):
        if module is not None and vars(module).get("DATA_DIR") == original:
            monkeypatch.setattr(module, "DATA_DIR", tmp)
    return tmp


@pytest.fixture(autouse=True)
def no_network(monkeypatch) -> None:
    """Fail any test that tries to reach the network (downloads must be mocked)."""
    real_connect = socket.socket.connect

    def _blocked(*_args, **_kwargs):
        raise RuntimeError("network access is blocked in tests; mock the download")

    def connect(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6):
            _blocked()
        return real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket, "getaddrinfo", _blocked)
