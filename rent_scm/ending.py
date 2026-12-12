"""Predict the price grid from earlier posting conventions at the building."""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .evaluate import load
from .prepare import verify

HERE = Path(__file__).with_name("results")
# Test from specific to coarse, giving each earlier ad exactly one vote.
CLASSES = (
    (1000, 0),
    (500, 0),
    (250, 0),
    (100, 0),
    (50, 0),
    (25, 0),
    (10, 0),
    (500, -5),
    (100, -5),
    (5, 0),
    (100, -1),
    (10, -1),
)
COLS = ["ending_" + str(k) for k in range(len(CLASSES) + 1)]


def code(price: np.ndarray) -> np.ndarray:
    return np.select(
        [((price - o) % g == 0) for g, o in CLASSES],
        list(range(len(CLASSES))),
        default=len(CLASSES),
    )


def counts(past: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """Strictly prior 730 days. Subjects sharing a building and day have identical histories."""
    groups, _ = pd.factorize(pd.concat((past.bid, f.bid), ignore_index=True))
    dates = pd.to_datetime(pd.concat((past.day, f.day), ignore_index=True))
    days = (dates - pd.Timestamp("2000-01-01")).dt.days.to_numpy()
    if not np.all((days > 730) & (days < 65000)) or (groups < 0).any():
        raise ValueError("Expected observed dates and buildings within supported range")
    key = groups.astype(np.int64) * 65536 + days
    prev, stop = key[: len(past)], key[len(past) :]
    labels = code(past.rent.to_numpy(dtype=float))
    d = {}
    for j, k in enumerate(COLS):
        earlier = np.sort(prev[labels == j])
        d[k] = (
            np.searchsorted(earlier, stop) - np.searchsorted(earlier, stop - 730)
        ).astype(np.int32)
    return pd.DataFrame(d, index=f.index)


def provenance(work: Path) -> None:
    verify(
        work / "panel.parquet",
        load(HERE / "arrival_plan.json")["history_sha256"]["panel.parquet"],
    )


def archive(work: Path, begin: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    provenance(work)
    with duckdb.connect(config={"memory_limit": "380MB", "threads": 1}) as db:
        db.read_parquet(str(work / "panel.parquet")).create_view("p")
        return db.execute(
            """select bid,day,rent from p where day>=?::date-730 and day<?""",
            [begin, end],
        ).df()


def append(work: Path, f: pd.DataFrame) -> pd.DataFrame:
    past = archive(work, f.day.min(), f.day.max())
    return pd.concat([f, counts(past, f)], axis=1)


def snapshot(work: Path, date: str) -> Path:
    day = pd.Timestamp(date)
    past = archive(work, day, day)
    f = pd.DataFrame({"bid": np.sort(past.bid.unique()), "day": day})
    v = counts(past, f)
    if v.to_numpy().sum() != len(past) or (v.sum(axis=1) == 0).any():
        raise ValueError("Inconsistent snapshot")
    dest = work / "prices" / "endings.parquet"
    pd.concat([f[["bid"]], v], axis=1).to_parquet(dest, compression="zstd", index=False)
    return dest


def design(f: pd.DataFrame, mode: str) -> np.ndarray:
    if mode not in ("context", "building"):
        raise ValueError("Unknown ending predictors")
    amount = f.prev_gross.to_numpy(dtype=float)
    earlier = (code(amount)[:, None] == np.arange(len(COLS))) & np.isfinite(
        amount[:, None]
    )
    x = np.column_stack(
        [
            np.ones(len(f)),
            np.log1p(f.property_n3650) / 4.0,
            f.rent_mu - np.log(3500.0),
            np.log(f.rent_scale / 0.08),
            (f.net_mu - f.rent_mu) * 20,
            np.log(f.net_scale / f.rent_scale) * 3.0,
            (f.p_change - 0.35) * 3.0,
            earlier,
        ]
    ).clip(-4, 4)
    if mode == "building":
        v = f[COLS].to_numpy(dtype=float)
        if np.any(v < 0):
            raise ValueError("Negative price ending count")
        n = v.sum(axis=1, keepdims=True)
        x = np.column_stack([x, np.log1p(n) / 3.0, 3.0 * v / (n + 3.0)])
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite price predictors")
    return x
