"""Street View preparation stays safe when shared map data is used concurrently."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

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


def test_viewpoint_preparation_is_safe_for_concurrent_calls_and_replaced_data():
    data = _map_data(0.0)
    workers = 16
    barrier = Barrier(workers)

    def call_viewpoint(_):
        barrier.wait(timeout=10)
        return viewpoint(data, "a", "225 West 14th Street")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(call_viewpoint, range(workers)))

    assert len(set(results)) == 1
    lat, lon, heading = results[0]
    assert abs(lat - 40.0) < 1e-9 and abs(lon + 74.0) < 1e-9
    assert round(heading) == 0

    # A newly loaded map must be prepared from its own streets, not the prior
    # map's cached lookup.
    replacement = _map_data(60.0)
    replaced_view = viewpoint(replacement, "a", "225 West 14th Street")
    assert abs(replaced_view[0] - 40.0006) < 1e-9
    assert data is not replacement
