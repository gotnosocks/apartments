"""Street View preparation stays safe when shared map data is used concurrently."""

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from apartments.site import streetview, web
from apartments.site.streetview import viewpoint


def _map_data(street_y: float) -> dict:
    buildings = [
        {"id": "a", "x": 0.0, "y": 30.0, "lon": -74.0, "lat": 40.0003},
        {"id": "b", "x": 100.0, "y": 0.0, "lon": -73.999, "lat": 40.0},
        {"id": "c", "x": 0.0, "y": 0.0, "lon": -74.0, "lat": 40.0},
    ]
    return {
        "buildings": buildings,
        "_index": {"a": 0, "b": 1, "c": 2},
        "basemap": {
            "streets": [
                {"name": "W 14 ST", "points": [[-200.0, street_y], [200.0, street_y]]}
            ]
        },
    }


def test_viewpoint_preparation_is_safe_for_concurrent_calls_and_replaced_data(
    monkeypatch,
):
    data = _map_data(0.0)
    workers = 8
    barrier = threading.Barrier(workers)
    original_prepare = streetview._fit_inverse
    calls = 0
    calls_lock = threading.Lock()

    def counted_prepare(buildings):
        nonlocal calls
        with calls_lock:
            calls += 1
        time.sleep(0.02)
        return original_prepare(buildings)

    monkeypatch.setattr(streetview, "_fit_inverse", counted_prepare)

    def call_viewpoint(_):
        barrier.wait(timeout=10)
        return viewpoint(data, "a", "225 West 14th Street")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(call_viewpoint, range(workers)))

    assert calls == 1
    assert len(set(results)) == 1
    lat, lon, heading = results[0]
    assert abs(lat - 40.0) < 1e-9 and abs(lon + 74.0) < 1e-9
    assert round(heading) == 0

    # A newly loaded map must be prepared from its own streets, not the prior
    # map's cached lookup.
    replacement = _map_data(60.0)
    replaced_view = viewpoint(replacement, "a", "225 West 14th Street")
    assert calls == 2
    assert abs(replaced_view[0] - 40.0006) < 1e-9
    assert data is not replacement


def test_rent_map_loads_once_per_version_under_concurrency(tmp_path, monkeypatch):
    path = tmp_path / "map.json"
    payload = {"buildings": [{"id": "first"}]}
    path.write_text(json.dumps(payload))
    web._rent_map.cache_clear()
    original_loads = web.json.loads
    calls = 0
    calls_lock = threading.Lock()

    def counted_loads(text):
        nonlocal calls
        with calls_lock:
            calls += 1
        time.sleep(0.02)
        return original_loads(text)

    monkeypatch.setattr(web.json, "loads", counted_loads)

    def load_same_version():
        return web._rent_map(str(path), path.stat().st_mtime)

    def concurrent_loads():
        barrier = threading.Barrier(8)

        def load(_):
            barrier.wait(timeout=10)
            return load_same_version()

        with ThreadPoolExecutor(max_workers=8) as pool:
            return list(pool.map(load, range(8)))

    first = concurrent_loads()
    assert calls == 1
    assert all(item is first[0] for item in first)

    payload["buildings"] = [{"id": "second"}]
    path.write_text(json.dumps(payload))
    os.utime(
        path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 1_000_000_000)
    )
    replacement = concurrent_loads()
    assert calls == 2
    assert all(item is replacement[0] for item in replacement)
    assert replacement[0] is not first[0]
    assert replacement[0]["buildings"] == [{"id": "second"}]
