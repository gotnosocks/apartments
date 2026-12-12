"""Explore anticipation and policy-day selection using rolling and fixed pre-ad cohorts."""

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .incumbent import CAP, cohorts, contrast, risk_set
from .prepare import WORK

BY = ["area", "layout"]


def summary(f: pd.DataFrame, targets: list[str]) -> dict:
    obj = contrast(f, targets, BY)
    return {
        "used": obj["used"],
        "areas": obj["areas"],
        "exposed25": obj["by_group"][3]["used"],
        **{k: v["excess"] for k, v in obj["outcomes"].items()},
    }


def annotate(f: pd.DataFrame) -> pd.DataFrame:
    """Preserve the day −7 sample whether or not it survives to day zero."""
    f = f.copy()
    f["layout"] = f.beds >= 2
    f["seven_before"] = f.delta7
    f["seven_after"] = f.delta14 - f.delta7
    f["raw14"] = np.log(f.p14 / f.p0)
    f["raw1"] = np.log(f.p1 / f.p0)
    f["tight7"] = f.unbounded.clip(-np.log(1.1), np.log(1.1))
    f["tight14"] = f.raw14.clip(-np.log(1.1), np.log(1.1))
    f["post_exit"] = f.exit14.astype(int) - f.exit7.astype(int)
    for k in (1, 7, 14):
        ratio = f[f"p{k}"] / f.p0
        f[f"moderate{k}"] = ratio.between(1.04, 1.20)
        f[f"big{k}"] = np.abs(np.log(ratio)) > CAP
    return f


def diagnostics(f: pd.DataFrame) -> dict:
    """Count extreme records without publishing individual ad details."""
    g = f.groupby(["yr", "exposed"], observed=True)
    return (
        g.agg(
            n=("bid", "size"),
            large1=("big1", "sum"),
            large7=("big7", "sum"),
            large14=("big14", "sum"),
            low=("unbounded", "min"),
            high=("unbounded", "max"),
        )
        .reset_index()
        .to_dict("records")
    )


def analyze(db: duckdb.DuckDBPyConnection) -> dict:
    cohorts(db, tuple(range(-28, 15)))
    # The log length screen is historical and independent of the focal ad.
    freq = db.sql("""
        select p.bid,avg((len(l.prices)>4)::int) as high_frequency
        from p join logs l using(listing_id) semi join groups0 using(bid)
        where p.day between '2022-01-01' and '2023-12-31' and p.described group by 1
        """).df()
    f = risk_set(db)
    overall = {}
    for key, g in [("explicit", f[~f.exposed | f.marked]), ("broad", f)]:
        path = {}
        for shift, window in g.groupby("shift_day"):
            h = annotate(window)
            path[int(shift)] = summary(
                h, ["delta1", "up1", "down1", "exit1", "moderate1"]
            )
        intervals = {}
        for shift in (-7, 0):
            h = annotate(g[g.shift_day == shift]).merge(freq, on="bid", validate="m:1")
            h["continued"] = ~h.exit7
            if not np.allclose(h.seven_before + h.seven_after, h.delta14):
                raise ValueError("Paired path failed")
            intervals[shift] = {
                "main": contrast(
                    h,
                    [
                        "delta1",
                        "raw1",
                        "seven_before",
                        "seven_after",
                        "delta14",
                        "raw14",
                        "tight7",
                        "tight14",
                        "exit7",
                        "post_exit",
                        "up1",
                        "up7",
                        "up14",
                        "down7",
                        "down14",
                        "moderate1",
                        "moderate7",
                        "moderate14",
                        "big7",
                        "big14",
                    ],
                    BY,
                ),
                "slower": summary(
                    h[h.high_frequency < 0.25], ["delta1", "delta7", "delta14", "up7"]
                ),
                "large_edits": diagnostics(h),
            }
        overall[key] = {"path": path, "intervals": intervals}
    return overall


def run(work: Path) -> None:
    db = duckdb.connect(
        config={
            "threads": 2,
            "memory_limit": "1050MB",
            "preserve_insertion_order": False,
            "temp_directory": str(work / "tmp-timing"),
        }
    )
    db.read_parquet(str(work / "panel.parquet")).create_view("p")
    db.read_parquet(str(work / "events.parquet")).create_view("logs")
    result = analyze(db)
    (work / "timing.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for k in result:
        print(k, result[k]["intervals"][-7]["main"]["outcomes"]["delta14"]["excess"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    run(parser.parse_args().work)
