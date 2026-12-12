"""Observe a fixed four weeks after first-night eligibility, including early exits."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd

from .incumbent import active_prices
from .prepare import WORK

WEEKS = (7, 14, 21, 28)
PATH_START = "2023-01-01"
PATH_FIT_END = "2025-12-01"
PATH_TEST_END = "2026-11-01"
PATH_CUTOFF = "2026-07-01"
DEV_READY = "2026-05-27"  # May 26 + 28 days + seven days is June 30.


def observe(
    db: duckdb.DuckDBPyConnection, start: str, end: str
) -> tuple[pd.DataFrame, dict]:
    """Membership is known by the end of the listing's opening day."""
    db.execute(
        """create temp table b as select listing_id,day,day+1 as t0,rent
                    from p where day>=? and day<?""",
        [start, end],
    )
    f = active_prices(db, WEEKS)
    n = db.sql("select count(*) from b").fetchone()[0]
    active = db.sql("select count(*) from risk").fetchone()[0]
    if not n or not len(f):
        raise ValueError("Empty window")
    cols = ["p0"]
    counts = []
    for k in WEEKS:
        cols.extend([f"p{k}", f"exit{k}"])
        if k > 7:
            prev = f[f"exit{k - 7}"]
            if not (
                f.loc[prev, f"exit{k}"].all()
                and np.allclose(f.loc[prev, f"p{k}"], f.loc[prev, f"p{k - 7}"])
            ):
                raise ValueError("Price or state changed after exit")
        counts.append(int(f[f"exit{k}"].sum()))
    if f[cols].isna().any().any():
        raise ValueError("Missing measurements on selected path")
    audit = dict(
        start=start,
        end_exclusive=end,
        openings=n,
        active=active,
        usable=len(f),
        same_as_opening=int((f.rent == f.p0).sum()),
        exits=counts,
    )
    for table in ("b", "logs0", "risk", "ss", "px"):
        db.sql(f"drop table {table}")
    return f[["listing_id", *cols]], audit


def prepare(work: Path, test: bool = False) -> dict:
    stage = "test" if test else "fit"
    windows = (
        [(PATH_CUTOFF, PATH_TEST_END)]
        if test
        else [
            (PATH_START, "2024-01-01"),
            ("2024-01-01", "2025-01-01"),
            ("2025-01-01", PATH_FIT_END),
            ("2026-01-01", "2026-05-01"),
            ("2026-05-01", DEV_READY),
        ]
    )
    audit = {}
    with TemporaryDirectory(dir=work) as tmp:
        db = duckdb.connect(
            config={
                "threads": 2,
                "memory_limit": "1050MB",
                "temp_directory": tmp,
                "preserve_insertion_order": False,
            }
        )
        db.read_parquet(str(work / "panel.parquet")).create_view("p")
        db.read_parquet(str(work / "events.parquet")).create_view("logs")
        parts = []
        for lo, hi in windows:
            frame, report = observe(db, lo, hi)
            dest = Path(tmp) / f"{lo}.parquet"
            frame.to_parquet(dest, index=False)
            parts.append(str(dest))
            audit[lo] = report
            print(report, flush=True)
            del frame
        db.read_parquet(parts).create_view("follow")
        # Only these outcomes go to the dynamic run. A historical net price
        # is never released by the forecast filter before its own end + 7.
        cutoff = PATH_TEST_END if test else PATH_CUTOFF
        out = work / f"path_{stage}.parquet"
        db.execute(
            """copy (
            select p.* exclude(no_fee,fee,class,washer),follow.* exclude(listing_id)
            from p left join follow using(listing_id) where day<$cutoff
        ) to $dest (format parquet, compression zstd)""",
            {"cutoff": cutoff, "dest": str(out)},
        )
        db.close()
    (work / f"path_{stage}.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    prepare(args.work, args.test)
