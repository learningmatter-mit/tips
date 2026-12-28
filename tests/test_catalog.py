"""tips.catalog: dataset names resolve through the TIPS_CATALOG file, then TIPS_DATA_ROOT."""

from __future__ import annotations

from pathlib import Path

import pytest

from tips import catalog


@pytest.fixture
def clean(monkeypatch):
    monkeypatch.delenv(catalog.CATALOG_VARIABLE, raising=False)
    monkeypatch.delenv(catalog.DATA_ROOT_VARIABLE, raising=False)
    return monkeypatch


def test_data_root_fallback(clean, tmp_path):
    clean.setenv(catalog.DATA_ROOT_VARIABLE, str(tmp_path))
    assert catalog.resolve("training-structures") == tmp_path / "training-structures"
    assert catalog.resolve("labels/qha/part-0.parquet") == tmp_path / "labels" / "qha" / "part-0.parquet"


def test_catalog_first_then_data_root(clean, tmp_path):
    listed = tmp_path / "elsewhere"
    (tmp_path / "catalog.yaml").write_text(
        f"cache: {listed}\nrelative: data/rel\nhome: ~/x\nvariable: $TIPS_TEST_ROOT/v\n"
        f"model/cache: {listed}-model\nmodel/cache/l2: /data/l2\n",
        encoding="utf-8",
    )
    clean.setenv(catalog.CATALOG_VARIABLE, str(tmp_path / "catalog.yaml"))
    clean.setenv("TIPS_TEST_ROOT", "/data/root")
    assert catalog.resolve("cache") == listed
    assert catalog.resolve("cache/shard-0") == listed / "shard-0"
    assert catalog.resolve("relative") == tmp_path / "data" / "rel"
    assert catalog.resolve("home") == Path("~/x").expanduser()
    assert catalog.resolve("variable") == Path("/data/root/v")
    assert catalog.resolve("model/cache") == tmp_path / "elsewhere-model"
    assert catalog.resolve("model/cache/rank-0/chunk-1") == tmp_path / "elsewhere-model" / "rank-0" / "chunk-1"
    assert catalog.resolve("model/cache/l2/rank-0") == Path("/data/l2/rank-0")
    assert set(catalog.entries()) == {"cache", "relative", "home", "variable", "model/cache", "model/cache/l2"}
    with pytest.raises(catalog.CatalogError, match="does not list it"):
        catalog.resolve("unlisted")
    clean.setenv(catalog.DATA_ROOT_VARIABLE, str(tmp_path / "pack"))
    assert catalog.resolve("unlisted") == tmp_path / "pack" / "unlisted"


def test_nested_catalog_is_rejected(clean, tmp_path):
    (tmp_path / "nested.yaml").write_text("a:\n  b: c\n", encoding="utf-8")
    clean.setenv(catalog.CATALOG_VARIABLE, str(tmp_path / "nested.yaml"))
    with pytest.raises(catalog.CatalogError, match="flat mapping"):
        catalog.resolve("a")
