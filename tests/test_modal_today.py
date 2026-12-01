"""Unit tests for ops/modal/today.py registry discovery and ops/modal/app.py volume reloads."""

import contextlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from unittest import mock

import pytest

OPS = Path(__file__).resolve().parents[1] / "ops" / "modal"


def load(name):
    sys.path.insert(0, str(OPS))
    spec = importlib.util.spec_from_file_location(
        f"modal_today_{name}", OPS / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_app():
    with mock.patch.dict(sys.modules, {"modal": mock.MagicMock()}):
        return load("app")


def _touch_parquet(path: Path, mtime_ns: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"parquet")
    os.utime(path, ns=(mtime_ns, mtime_ns))
    return path


def test_newest_registry_picks_newest_extend_snapshot_and_ignores_others(
    tmp_path, monkeypatch
):
    today = load("today")
    old = _touch_parquet(tmp_path / "20261110-a-extend" / "registry.parquet", 1_000)
    newer = _touch_parquet(
        tmp_path / "20261123-b-extend-180210" / "registry.parquet", 2_000
    )
    newest = _touch_parquet(
        tmp_path / "20261130-c-5boro-full-extend" / "registry.parquet", 3_000
    )
    # Newer non-extend directory, empty extend dir, and directory named registry.parquet
    # must all be ignored.
    _touch_parquet(tmp_path / "20261201-baseline" / "registry.parquet", 9_000)
    (tmp_path / "20261201-d-extend").mkdir()
    (tmp_path / "20261201-e-extend" / "registry.parquet").mkdir(parents=True)
    os.utime(tmp_path / "20261201-e-extend" / "registry.parquet", ns=(9_000, 9_000))

    assert today.newest_registry(tmp_path) == newest
    assert old != newest and newer != newest

    # Deterministic tie-break by path name when mtime_ns matches.
    same_a = _touch_parquet(tmp_path / "20261202-a-extend" / "registry.parquet", 5_000)
    same_b = _touch_parquet(tmp_path / "20261202-b-extend" / "registry.parquet", 5_000)
    assert today.newest_registry(tmp_path) == same_b
    assert same_a != same_b

    # REGISTRY_ROOT override is honored when called with no arguments.
    monkeypatch.setattr(today, "REGISTRY_ROOT", tmp_path)
    assert today.newest_registry() == same_b


def test_newest_registry_fails_clearly_when_missing_or_empty(tmp_path, monkeypatch):
    today = load("today")
    with pytest.raises(SystemExit, match="no \\*-extend\\*/registry\\.parquet"):
        today.newest_registry(tmp_path)
    with pytest.raises(SystemExit, match="no \\*-extend\\*/registry\\.parquet"):
        today.newest_registry(tmp_path / "nonexistent")

    monkeypatch.setenv("REGISTRY_ROOT", str(tmp_path))
    with pytest.raises(SystemExit, match="no \\*-extend\\*/registry\\.parquet"):
        today.newest_registry()


def test_newest_registry_empty_env_var_falls_back_to_default(tmp_path, monkeypatch):
    monkeypatch.setenv("REGISTRY_ROOT", str(tmp_path / "import_time"))
    today = load("today")
    assert today.REGISTRY_ROOT == today._DEFAULT_REGISTRY_ROOT

    default_root = tmp_path / "default_root"
    expected = _touch_parquet(
        default_root / "20261130-a-extend" / "registry.parquet", 1_000
    )
    monkeypatch.setattr(today, "_DEFAULT_REGISTRY_ROOT", default_root)
    monkeypatch.setattr(today, "REGISTRY_ROOT", default_root)
    monkeypatch.setenv("REGISTRY_ROOT", "")

    assert today.newest_registry() == expected


def test_today_parse_help_does_not_touch_registry_root(tmp_path, monkeypatch):
    today = load("today")
    monkeypatch.setattr(today, "REGISTRY_ROOT", tmp_path / "missing")
    args = today.parse(["HEAD", "run-1", "--out", str(tmp_path / "out")])
    assert args.registry is None
    with pytest.raises(SystemExit) as exc:
        today.parse(["--help"])
    assert exc.value.code == 0


def _setup_today_main(tmp_path, monkeypatch, today):
    frontier = tmp_path / "frontier"
    dataset = frontier / "datasets" / "d"
    dataset.mkdir(parents=True)
    ads = tmp_path / "ads.parquet"
    ads.write_bytes(b"ads")
    (dataset / "manifest.json").write_text(json.dumps({"market": {"ads": str(ads)}}))
    run = frontier / "runs" / "r"
    run.mkdir(parents=True)
    (run / "result.json").write_text(json.dumps({"dataset": str(dataset)}))

    monkeypatch.setattr(today.fit, "OUTPUT_ROOT", frontier)
    monkeypatch.setattr(today.fit, "STATE", tmp_path / "state")
    monkeypatch.setattr(today.fit, "INPUTS", [])
    monkeypatch.setattr(today.fit, "stage_code", lambda sha: tmp_path / "stage")
    monkeypatch.setattr(today.fit, "touch", lambda: None)
    monkeypatch.setattr(today.cap, "reserve", lambda *a, **kw: ("launch-1", 0.0))
    monkeypatch.setattr(today.cap, "settle", lambda *a, **kw: None)
    monkeypatch.setattr(
        today.subprocess,
        "run",
        lambda *a, **kw: mock.Mock(stdout="deadbeef1234\n"),
    )

    captured = {}
    fake_app = mock.MagicMock(
        TODAY_TIMEOUT=3600,
        today_usd_per_second=lambda: 0.0003,
        app=mock.MagicMock(run=lambda: contextlib.nullcontext()),
    )

    def fake_remote(spec):
        captured["spec"] = spec
        return {"exit": 0, "usd_estimate": 0.1}

    fake_app.today_cpu.remote.side_effect = fake_remote
    monkeypatch.setattr(today.importlib, "import_module", lambda name: fake_app)
    monkeypatch.setattr(
        today.fit,
        "sync",
        lambda volume, spec, stage: captured.setdefault("synced", spec["inputs"]),
    )
    monkeypatch.setattr(today, "download", lambda *a, **kw: None)
    monkeypatch.setitem(
        sys.modules, "modal", mock.MagicMock(enable_output=contextlib.nullcontext)
    )
    return captured


def test_today_main_uses_newest_registry_and_explicit_registry_bypasses_it(
    tmp_path, monkeypatch
):
    today = load("today")
    captured = _setup_today_main(tmp_path, monkeypatch, today)

    reg_root = tmp_path / "reg_root"
    _touch_parquet(reg_root / "20261110-old-extend" / "registry.parquet", 1_000)
    newest = _touch_parquet(
        reg_root / "20261130-new-extend" / "registry.parquet", 2_000
    )
    monkeypatch.setattr(today, "REGISTRY_ROOT", reg_root)

    rc = today.main(
        [
            "HEAD",
            "r",
            "--day",
            "2026-11-30",
            "--out",
            str(tmp_path / "out"),
            "--outside-budget",
        ]
    )
    assert rc == 0
    assert captured["spec"]["registry"] == str(newest.resolve())
    assert str(newest.resolve()) in captured["synced"]

    # Explicit --registry must bypass newest_registry() even when REGISTRY_ROOT is empty.
    captured.clear()
    explicit = _touch_parquet(tmp_path / "custom" / "registry.parquet", 500)
    monkeypatch.setattr(today, "REGISTRY_ROOT", tmp_path / "empty_root")
    monkeypatch.setattr(
        today,
        "newest_registry",
        lambda *a, **kw: pytest.fail("newest_registry should not be called"),
    )
    rc = today.main(
        [
            "HEAD",
            "r",
            "--day",
            "2026-11-30",
            "--registry",
            str(explicit),
            "--out",
            str(tmp_path / "out"),
            "--outside-budget",
        ]
    )
    assert rc == 0
    assert captured["spec"]["registry"] == str(explicit.resolve())
    assert str(explicit.resolve()) in captured["synced"]


@pytest.mark.parametrize("kind", ["empty", "missing", "directory"])
def test_today_main_rejects_invalid_explicit_registry_before_reserve_or_run(
    tmp_path, monkeypatch, kind
):
    today = load("today")
    _setup_today_main(tmp_path, monkeypatch, today)

    if kind == "empty":
        bad_registry = ""
    elif kind == "missing":
        bad_registry = str(tmp_path / "does-not-exist.parquet")
    else:
        reg_dir = tmp_path / "reg_dir"
        reg_dir.mkdir()
        bad_registry = str(reg_dir)

    calls = []
    monkeypatch.setattr(today.fit, "stage_code", lambda *a, **kw: calls.append("stage"))
    monkeypatch.setattr(today.cap, "reserve", lambda *a, **kw: calls.append("reserve"))
    monkeypatch.setattr(
        today.importlib, "import_module", lambda *a, **kw: calls.append("modal_app")
    )

    with pytest.raises(SystemExit):
        today.main(
            [
                "HEAD",
                "r",
                "--day",
                "2026-11-30",
                "--registry",
                bad_registry,
                "--out",
                str(tmp_path / "out"),
                "--outside-budget",
            ]
        )
    assert calls == []


def test_app_reloads_volume_before_stage_in_today_publish_and_design(
    tmp_path, monkeypatch
):
    app = load_app()
    monkeypatch.setattr(app, "OUTPUT", tmp_path / "frontier")
    monkeypatch.setattr(app, "RUNS", tmp_path / "frontier" / "runs")
    monkeypatch.setattr(app, "LOO", tmp_path / "frontier" / "loo")
    vol = tmp_path / "vol"
    real_path = app.Path
    monkeypatch.setattr(
        app, "Path", lambda p, *a: real_path(str(p).replace("/vol", str(vol), 1), *a)
    )
    (vol / "out" / "r" / "run").mkdir(parents=True)
    monkeypatch.setattr(app, "_run", lambda *a, **k: 1)

    events = []
    monkeypatch.setattr(app.volume, "reload", lambda: events.append("reload"))
    monkeypatch.setattr(app, "_stage", lambda spec, inputs=None: events.append("stage"))

    app._today({"name": "r", "dataset": "d", "day": "2026-11-30", "registry": "/reg"})
    assert events == ["reload", "stage"]

    events.clear()
    app._publish({"name": "r", "dataset": "d"})
    assert events == ["reload", "stage"]

    events.clear()
    app._design({"name": "r", "dataset": "d", "result": {"dataset": "d"}})
    assert events == ["reload", "stage"]
