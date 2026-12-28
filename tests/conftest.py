"""Shared test setup.

- ``requires_catalog``: the test reads datasets by name (:mod:`tips.catalog`) and runs when ``TIPS_CATALOG`` is set.
- ``requires_uma``: the test runs uma-s-1p1 on the CPU, when its checkpoint is available offline
  (``TIPS_FOUNDATION_CHECKPOINT`` or the fairchem cache).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

# The tests use cached downloads only.
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def uma_available() -> bool:
    """Whether the checkpoint of uma-s-1p1 is available offline."""

    checkpoint = os.environ.get("TIPS_FOUNDATION_CHECKPOINT", "").strip()
    if checkpoint:
        return Path(checkpoint).expanduser().is_file()
    repository = Path(os.environ.get("FAIRCHEM_CACHE_DIR", "~/.cache/fairchem")).expanduser() / "models--facebook--UMA"
    main = repository / "refs" / "main"
    if not main.is_file():
        return False
    snapshot = repository / "snapshots" / main.read_text().strip()
    files = ("checkpoints/uma-s-1p1.pt", "references/iso_atom_elem_refs.yaml", "references/form_elem_refs.yaml")
    return all((snapshot / name).is_file() for name in files)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "requires_catalog: reads datasets by name (needs TIPS_CATALOG)")
    config.addinivalue_line("markers", "requires_uma: runs uma-s-1p1 on the CPU (needs its checkpoint offline)")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    catalog = bool(os.environ.get("TIPS_CATALOG", "").strip())
    uma = None
    for item in items:
        if "requires_catalog" in item.keywords and not catalog:
            item.add_marker(pytest.mark.skip(reason="needs the dataset catalog (TIPS_CATALOG)"))
        if "requires_uma" in item.keywords:
            uma = uma_available() if uma is None else uma
            if not uma:
                item.add_marker(pytest.mark.skip(reason="uma-s-1p1 is not available offline"))


@pytest.fixture
def one_thread():
    """Run torch on one thread, for comparisons at the precision of float32 sums."""

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture
def compiled_kernels():
    """Wait for the background compilation of the kernels, which can swallow warnings of the main thread."""

    from tips import geometry

    geometry.compile_kernels(background=True)
    if geometry._compile_thread is not None:
        geometry._compile_thread.join()
