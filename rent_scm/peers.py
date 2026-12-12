"""Price comparisons across buildings using the previous 24 months at each month boundary."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .history import closed, dates, days, number

K = 96
WINDOW = 730
BLOCK = 10000


def weighted(values: np.ndarray, w: np.ndarray) -> np.ndarray:
    total = w.sum(axis=1)
    return np.divide(
        (w * values).sum(axis=1), total, out=np.full(len(w), np.nan), where=total > 0
    )


def comparables(
    f: pd.DataFrame,
    x: dict[str, np.ndarray],
    *,
    centered: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    asof: int | None = None,
    since: int | None = None,
    workers: int = 12,
) -> dict[str, np.ndarray]:
    """Embed geography and layout, then refine matches by vintage and property scale.

    The queried month is never part of the search index. Closing prices enter
    only for ads whose release dates precede the same month boundary. The
    reference is the frozen 2014–18 model and never a within-month fit.
    """
    when = dates(f, "day")
    release = closed(f)
    bid = f.bid.to_numpy(dtype=np.int64)
    if (np.diff(when) < 0).any():
        raise ValueError("Expected a chronological panel")
    # Distance scales are design choices, measured in m, bedrooms, bathrooms and log dollars.
    coords = np.column_stack(
        [
            (x["lon"] + 74) * 84400 / 350,
            (x["lat"] - 40.75) * 111100 / 350,
            x["beds"] / 0.75,
            np.nan_to_num(x["baths"], nan=1.0) / 0.8,
            x["reference"] / 0.19,
        ]
    ).astype(float)
    valid = np.isfinite(coords).all(axis=1)
    if centered is None:
        premium, net, close = amounts(f, x["anchor"])
    else:
        premium, net, close = centered
    logsize = np.log1p(np.nan_to_num(x["units"], nan=10))
    vintage = np.nan_to_num(x["built"], nan=1940)
    area = np.nan_to_num(np.log(x["lot_unit_area"].clip(250, 4000)), nan=np.log(850))
    month = (
        f.day.to_numpy(dtype="datetime64[M]").astype("datetime64[D]")
        - np.datetime64("2010-01-01")
    ).astype(int)
    names = (
        "weight",
        "neff",
        "range",
        "premium",
        "level",
        "recent",
        "similar",
        "dispersion",
        "net",
        "concession",
        "net_similar",
        "share_up",
        "share_down",
    )
    result = {f"peer_{k}": np.full(len(f), np.nan, np.float32) for k in names}
    for t in np.unique(month[when >= days("2019-01-01")]):
        if (asof is not None and t != asof) or (since is not None and t < since):
            continue
        a, b = np.searchsorted(when, [t - WINDOW, t])
        pool = np.where(valid[a:b])[0] + a
        if len(pool) < 2:
            continue
        rows = np.where((month == t) & valid)[0]
        tree = cKDTree(coords[pool], leafsize=24)
        for j in range(0, len(rows), BLOCK):
            r = rows[j : j + BLOCK]
            dist, ix = tree.query(coords[r], k=min(K, len(pool)), workers=workers)
            idx = pool[ix]
            exclude = bid[r, None] == bid[idx]
            age = (t - when[idx]) / 365
            w = np.where(exclude, 0, np.exp(-0.7 * age) / (1 + dist**2) ** 1.3)
            wn = w * (release[idx] < t)
            style = (
                np.abs(logsize[r, None] - logsize[idx]) * 0.36
                + np.abs(vintage[r, None] - vintage[idx]) * 0.018
                + np.abs(area[r, None] - area[idx]) * 1.55
                + np.abs(x["RENTAL"][r, None] - x["RENTAL"][idx]) * 0.6
            )
            similar = np.exp(-style)
            v = premium[idx]
            total = w.sum(axis=1)
            mean = weighted(v, w)
            result["peer_weight"][r] = total
            result["peer_neff"][r] = total**2 / (w**2).sum(axis=1).clip(min=1e-16)
            result["peer_range"][r] = weighted(dist, w)
            result["peer_premium"][r] = mean
            result["peer_level"][r] = (
                weighted(v + x["reference"][idx], w) - x["reference"][r]
            )
            result["peer_recent"][r] = weighted(v, w * np.exp(-age * 5))
            result["peer_similar"][r] = weighted(v, w * similar)
            result["peer_dispersion"][r] = (weighted(v * v, w) - mean**2).clip(min=0)
            result["peer_net"][r] = weighted(net[idx], wn)
            result["peer_concession"][r] = weighted(close[idx], wn)
            result["peer_net_similar"][r] = weighted(net[idx], wn * similar)
            result["peer_share_up"][r] = weighted(close[idx] > 0.01, wn)
            result["peer_share_down"][r] = weighted(close[idx] < -0.01, wn)
    return result


def amounts(
    f: pd.DataFrame, anchor: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Store subject-independent historical residuals without keeping current prices."""
    opening = np.log(number(f, "rent"))
    latest = np.log(number(f, "net"))
    return (
        (opening - anchor).clip(-0.6, 0.6),
        (latest - anchor).clip(-0.6, 0.6),
        (latest - opening).clip(-0.3, 0.3),
    )
