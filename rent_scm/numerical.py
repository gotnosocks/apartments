"""Measure any effect of groupwise summation against the original archived forecasts."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .chain import PRICE
from .distribution import apply, metrics
from .evaluate import dump, fingerprint, load
from .prepare import WORK
from .train import TEST_END, TEST_START
from .transition import STATIC

HERE = Path(__file__).with_name("results")
TOLERANCE = 2e-6


def difference(a: pd.DataFrame, b: pd.DataFrame, keys: list[str]) -> dict:
    """Require identical record alignment and missingness, including on masked days."""
    if (
        a.empty
        or not a.listing_id.is_unique
        or not np.array_equal(a.listing_id, b.listing_id)
    ):
        raise ValueError("Observations differ")
    x, y = a[keys].to_numpy(dtype=float), b[keys].to_numpy(dtype=float)
    if (
        np.any(np.isinf(x))
        or np.any(np.isinf(y))
        or not np.array_equal(np.isnan(x), np.isnan(y))
    ):
        raise ValueError("Invalid measurements or changed support")
    delta = np.nan_to_num(np.abs(x - y))
    changed = (delta > TOLERANCE).any(axis=1)
    return dict(
        n=len(x),
        fields=len(keys),
        unequal=int(np.count_nonzero(delta)),
        rows_over_tolerance=int(changed.sum()),
        fraction=float(changed.mean()),
        differences={
            k: dict(
                max_abs=float(d.max()),
                over_tolerance=int((d > TOLERANCE).sum()),
                unequal=int(np.count_nonzero(d)),
            )
            for k, d in zip(keys, delta.T, strict=True)
            if d.any()
        },
    )


def audit(work: Path) -> dict:
    for name, spec in load(HERE / "blend_fit.json")["hashes"].items():
        if fingerprint(work / name) != spec:
            raise ValueError("Pricing model has changed")

    def sorted_rows(path):
        return pd.read_parquet(path).sort_values("listing_id", ignore_index=True)

    before = sorted_rows(work / "blend" / "predictions.parquet")
    after = sorted_rows(work / "index" / "sequential.parquet")
    after = after[after.day.ge(TEST_START)].reset_index(drop=True)
    context = sorted_rows(work / "entry" / "predictions.parquet")
    match = after[after.day.lt("2026-11-01")].reset_index(drop=True)
    result = dict(
        tolerance=TOLERANCE,
        price=difference(before, after, PRICE),
        context=difference(context, match, STATIC),
        first_day=difference(
            before[before.day.eq(TEST_START)], after[after.day.eq(TEST_START)], PRICE
        ),
    )
    for k in ("day", "bid", "uid", "boro", "property_n3650", "gap"):
        pd.testing.assert_series_equal(before[k], after[k], check_dtype=False)
    after[["rent", "net"]] = before[["rent", "net"]]
    cal = load(work / "blend" / "calibration.json")
    for split, mask, targets in (
        ("july_november", before.day.lt(TEST_END), ("rent", "net")),
        ("december", before.day.ge(TEST_END), ("rent",)),
    ):
        result[split] = {}
        for k in targets:
            comparison = result[split][k] = {}
            for name, d in (("archived", before), ("grouped", after)):
                m = metrics(apply(d[mask], k, cal[k]))
                comparison[name] = {
                    a: m[a] for a in ("n", "mdape", "mae", "log_score", "cover80")
                }
    result["hashes"] = {}
    for name in (
        "blend/predictions.parquet",
        "entry/predictions.parquet",
        "index/sequential.parquet",
    ):
        with (work / name).open("rb") as stream:
            result["hashes"][name] = hashlib.file_digest(stream, "sha256").hexdigest()
    dump(work / "numerical.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    print(audit(parser.parse_args().work)["price"])
