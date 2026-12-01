"""Tests for shared `diagnostics/` DuckDB connection and SHA-256 caching."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from apartments.site import diagnostics_store, facts, workbench
from tests.site.test_workbench import default_ads, write_diagnostics


class _ConnSpy:
    """Thin proxy around a DuckDB connection that counts `.close()` calls."""

    def __init__(self, inner: duckdb.DuckDBPyConnection):
        self._inner = inner
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1
        self._inner.close()

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


@pytest.fixture
def isolated_store(monkeypatch):
    """Reset module-level caches for each test and close any leftover store."""
    monkeypatch.setattr(diagnostics_store, "_current_store", None)
    monkeypatch.setattr(diagnostics_store, "_refused", set())
    monkeypatch.setattr(facts, "_open", {})
    monkeypatch.setattr(workbench, "_open", {})
    yield
    store = diagnostics_store._current_store
    if store is not None:
        store.close()
        diagnostics_store._current_store = None


@pytest.mark.parametrize("first", ["facts", "workbench"])
def test_facts_and_workbench_share_connection_lock_and_hashes(
    tmp_path: Path, monkeypatch, isolated_store, first: str
):
    root = tmp_path / "site"
    write_diagnostics(root)

    conns: list[_ConnSpy] = []
    real_connect = duckdb.connect

    def spy_connect(*args, **kwargs):
        proxy = _ConnSpy(real_connect(*args, **kwargs))
        conns.append(proxy)
        return proxy

    hashed: list[str] = []
    real_sha256 = diagnostics_store.sha256

    def spy_sha256(path: Path) -> str:
        hashed.append(path.name)
        return real_sha256(path)

    monkeypatch.setattr(diagnostics_store.duckdb, "connect", spy_connect)
    monkeypatch.setattr(diagnostics_store, "sha256", spy_sha256)

    if first == "facts":
        facts_table = facts.load(root)
        wb_diag = workbench.load(root)
    else:
        wb_diag = workbench.load(root)
        facts_table = facts.load(root)

    assert facts_table is not None and wb_diag is not None
    assert len(conns) == 1
    assert facts_table._connection is wb_diag._connection
    assert facts_table._lock is wb_diag._lock

    # Each parquet file is hashed once across both loaders.
    assert sorted(hashed) == ["ads.parquet", "buildings.parquet", "history.parquet"]

    # Repeated loads do zero extra hashing and open no extra connections.
    assert facts.load(root) is facts_table
    assert workbench.load(root) is wb_diag
    assert len(conns) == 1
    assert len(hashed) == 3

    # Both interfaces query the shared connection cleanly.
    assert facts_table.ad("1001") is not None
    assert wb_diag.has_building("the-grove-250-west-19th-street-new_york")


def test_republish_creates_new_connection_and_closes_old_store(
    tmp_path: Path, monkeypatch, isolated_store
):
    root = tmp_path / "site"
    write_diagnostics(root)

    conns: list[_ConnSpy] = []
    real_connect = duckdb.connect

    def spy_connect(*args, **kwargs):
        proxy = _ConnSpy(real_connect(*args, **kwargs))
        conns.append(proxy)
        return proxy

    monkeypatch.setattr(diagnostics_store.duckdb, "connect", spy_connect)

    facts_first = facts.load(root)
    wb_first = workbench.load(root)
    assert facts_first is not None and wb_first is not None
    assert len(conns) == 1
    first_conn = conns[0]
    assert facts_first._connection is first_conn
    assert first_conn.close_calls == 0

    # Republish with updated content/mtime (temporarily without spy on writer).
    monkeypatch.setattr(diagnostics_store.duckdb, "connect", real_connect)
    write_diagnostics(root, ads=default_ads()[:3])
    monkeypatch.setattr(diagnostics_store.duckdb, "connect", spy_connect)

    facts_second = facts.load(root)
    wb_second = workbench.load(root)
    assert facts_second is not None and wb_second is not None
    assert len(conns) == 2
    assert first_conn.close_calls == 1
    assert facts_second is not facts_first
    assert wb_second is not wb_first
    assert facts_second._connection is wb_second._connection
    assert facts_second._connection is not first_conn
    assert conns[1].close_calls == 0


def test_buildings_mismatch_refuses_workbench_without_breaking_facts(
    tmp_path: Path, monkeypatch, isolated_store
):
    root = tmp_path / "site"
    write_diagnostics(root, sha_override={"buildings": "0" * 64})

    hashed: list[str] = []
    real_sha256 = diagnostics_store.sha256

    def spy_sha256(path: Path) -> str:
        hashed.append(path.name)
        return real_sha256(path)

    monkeypatch.setattr(diagnostics_store, "sha256", spy_sha256)

    facts_table = facts.load(root)
    assert facts_table is not None
    assert facts_table.ad("1001") is not None

    with pytest.raises(workbench.Refused):
        workbench.load(root)
    # Second refusal hits the refused stamp cache without re-hashing buildings.parquet.
    count_after_first_refusal = len(hashed)
    with pytest.raises(workbench.Refused):
        workbench.load(root)
    assert len(hashed) == count_after_first_refusal
    assert facts.load(root) is facts_table


def test_reloading_first_root_after_switching_roots_reopens_live_connection(
    tmp_path: Path, isolated_store
):
    root_a = tmp_path / "site_a"
    root_b = tmp_path / "site_b"
    write_diagnostics(root_a)
    write_diagnostics(root_b, ads=default_ads()[:2])

    facts_a1 = facts.load(root_a)
    assert facts_a1 is not None
    assert facts_a1.ad("1001") is not None

    wb_b = workbench.load(root_b)
    assert wb_b is not None
    assert facts_a1.is_closed

    facts_a2 = facts.load(root_a)
    assert facts_a2 is not None
    assert facts_a2 is not facts_a1
    assert not facts_a2.is_closed
    assert facts_a2.ad("1001") is not None
