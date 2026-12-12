"""Separate first departures, temporary interruptions and posted prices still visible."""

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .calendar_check import measure
from .evaluate import dump, load
from .incumbent import CAP, cohorts, contrast, risk_set
from .prepare import WORK
from .timing import BY

HORIZONS = (8, 15, 36)
REASONS = {
    "contract_or_rented": ["IN_CONTRACT", "RENTED"],
    "removed": ["DELISTED", "NO_LONGER_AVAILABLE"],
    "temporary": ["TEMPORARILY_OFF_MARKET"],
    "review": ["IN_BROKERAGE_REVIEW", "IN_STREETEASY_REVIEW"],
}


def endpoints(db: duckdb.DuckDBPyConnection, f: pd.DataFrame) -> pd.DataFrame:
    """Track the original ID and later ads matching the same unit, building and layout."""
    db.register("entries0", f[["listing_id", "yr", "t0"]])
    db.sql("""
        create temp table candidates as
        with old as (
           select e.*,p.uid,p.bid,p.beds,p.baths from entries0 e join p using(listing_id)
        )
        select e.listing_id as original,e.yr,e.t0,q.listing_id,q.day
        from old e join p q on e.bid=q.bid and e.uid=q.uid
        where q.listing_id=e.listing_id or (
           q.day>=e.t0+interval 6 day and q.day<e.t0+interval 36 day and
           q.beds=e.beds and q.baths=e.baths
        )
    """)
    db.sql("""create temp table routes as
            select * from logs semi join candidates using(listing_id)""")
    for name, field, key in (
        ("status", "statuses", "status"),
        ("prices2", "prices", "price"),
    ):
        db.sql(f"""
            create temp table {name} as
            select listing_id,try_cast(left(u.changedAt,23) as timestamp) as stamp,
                   pos,u.{key} as val
            from routes,unnest({field}) with ordinality s(u,pos)
        """)
        if db.sql(f"select count(*) from {name} where stamp is null").fetchone()[0]:
            raise ValueError("Unusable event time in the candidate set")
    # Resolve ties by event order. Status at the endpoint and first exit are
    # different observations, even for ads with the same offer throughout.
    idx = db.sql("""
        with off as (
            select e.listing_id,
                min((stamp,pos)) filter (val<>'ACTIVE') as gone,
                min(stamp) filter (val<>'ACTIVE') as left_at,
                arg_min(val,(stamp,pos)) filter (val<>'ACTIVE') as why
            from entries0 e left join status using(listing_id)
            where stamp>=e.t0 group by 1
        )
        select o.listing_id,why,left_at,min(stamp) as resumed_at
        from off o left join status s on o.listing_id=s.listing_id
              and (s.stamp,s.pos)>o.gone and s.val='ACTIVE'
        group by all
    """).df()
    d = f.merge(idx, on="listing_id", how="left", validate="1:1")
    if not (d.left_at.eq(d.exit_at) | (d.left_at.isna() & d.exit_at.isna())).all():
        raise ValueError("Departure timestamp drifted from the original risk set")
    for horizon in HORIZONS:
        snap = db.sql(f"""
            with a as (
                select q.original,q.listing_id,q.day,
                    arg_max(s.val,(stamp,pos)) as last_state
                from candidates q join status s using(listing_id)
                where stamp<q.t0+interval {horizon} day and q.day<q.t0+interval {horizon} day
                group by all
            ), b as (
                select q.original,q.listing_id,arg_max(p.val,(stamp,pos)) as price
                from candidates q join prices2 p using(listing_id)
                where stamp<q.t0+interval {horizon} day and p.val>0
                group by all
            )
            select a.original as listing_id,
                bool_or(a.listing_id=a.original and a.last_state='ACTIVE') as same{horizon},
                countif(a.listing_id<>a.original and a.last_state='ACTIVE') as others{horizon},
                arg_max(price,(a.listing_id=a.original,a.day,a.listing_id))
                    filter (last_state='ACTIVE') as liveprice{horizon},
                countif(a.listing_id=a.original and last_state='ACTIVE' and price is null) as no_price
            from a left join b using(original,listing_id)
            group by 1
        """).df()
        if snap.no_price.any() or len(snap) != len(d):
            raise ValueError("Active ad without a price or lost from the status check")
        d = d.merge(snap.drop(columns="no_price"), on="listing_id", validate="1:1")
    return d


def outcomes(d: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    g = d.copy()
    targets = ["capped", "gone_before", "departed", "moderate"]
    for name, states in REASONS.items():
        g[name] = g.departed & g.why.isin(states)
    known = g[list(REASONS)].any(axis=1)
    g["other_status"] = g.departed & ~known
    targets.extend([*REASONS, "other_status"])
    at_risk = ~g.gone_before
    for h in HORIZONS:
        # Early withdrawals retain a fixed zero in every subsequent category.
        end = g.t0 + pd.Timedelta(days=h)
        same = at_risk & g[f"same{h}"]
        replacement = at_risk & ~same & (g[f"others{h}"] > 0)
        ratio = g[f"liveprice{h}"].astype(float) / g.p6
        moderate = ratio.between(1.04, 1.20)
        amount = np.log(ratio).clip(-CAP, CAP)
        if ratio[same | replacement].isna().any():
            raise ValueError("A visible offer needs a posted price")
        series = {
            "ever_resumed": g.departed & (g.resumed_at < end),
            "resumed_active": g.departed & same,
            "exit_still_absent": g.departed & ~same,
            "new_absence": at_risk & ~g.departed & ~same,
            "absent": at_risk & ~same,
            "same_active": same,
            "live_raise": same & moderate,
            "live_other": same & ~moderate,
            "live_contribution": amount.where(same, 0.0),
            "replacement": replacement,
            "unit_absent": at_risk & ~same & ~replacement,
            "unit_raise": (same | replacement) & moderate,
            "unit_other": (same | replacement) & ~moderate,
            "unit_contribution": amount.where(same | replacement, 0.0),
        }
        for prefix in ("live", "unit"):
            missing = "absent" if prefix == "live" else "unit_absent"
            if (
                not (
                    series[missing].astype(int)
                    + series[prefix + "_raise"].astype(int)
                    + series[prefix + "_other"].astype(int)
                    + g.gone_before.astype(int)
                )
                .eq(1)
                .all()
            ):
                raise ValueError(
                    "Every candidate must be assigned to exactly one state"
                )
        if (series["resumed_active"] & ~series["ever_resumed"]).any():
            raise ValueError("First exit was overwritten")
        for key, v in series.items():
            g[f"{key}_{h - 8}"] = v
            targets.append(f"{key}_{h - 8}")
    return g, targets


def run(work: Path) -> dict:
    with duckdb.connect(
        config={
            "memory_limit": "850MB",
            "threads": 2,
            "preserve_insertion_order": False,
            "temp_directory": str(work / "tmp-live"),
        }
    ) as db:
        db.read_parquet(str(work / "panel.parquet")).create_view("p")
        db.read_parquet(str(work / "events.parquet")).create_view("logs")
        cohorts(db, (-7,))
        f = measure(risk_set(db, (6, 7, 8)))
        d = endpoints(db, f)
    g, targets = outcomes(d)
    record = load(work / "calendar_check.json")
    report = {}
    for key, x in (("explicit", g[~g.exposed | g.marked]), ("broad", g)):
        r = contrast(x, targets, BY)
        prior = record[key]["main"]
        if r["by_group"] != prior["by_group"]:
            raise ValueError("Original six-way support changed")
        for check in ("capped", "departed", "moderate", "gone_before"):
            np.testing.assert_allclose(
                r["outcomes"][check]["means"], prior["outcomes"][check]["means"]
            )
        r["all_before_matching"] = {
            "departures": x.loc[x.departed, "why"].value_counts().to_dict(),
            "multiple_active_replacements": [
                int((x[f"others{h}"] > 1).sum()) for h in HORIZONS
            ],
        }
        report[key] = r
    dump(work / "availability.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=WORK)
    result = run(p.parse_args().work)
    for key, r in result.items():
        print(
            key,
            {k: round(100 * v["excess"]["beta"], 3) for k, v in r["outcomes"].items()},
        )
