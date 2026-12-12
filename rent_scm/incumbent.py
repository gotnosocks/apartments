"""Policy timing among ads active before a cutoff, without selecting subsequent survivors."""

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import t

from .prepare import WORK

HORIZONS = (1, 7, 14, 28)
CAP = np.log(1.25)
# Every other Wednesday around June 11 with two same-weekday comparison years.
SHIFTS = tuple(range(-112, 113, 14))


def cohorts(db: duckdb.DuckDBPyConnection, shifts: tuple[int, ...] = SHIFTS) -> None:
    """Construct predetermined groups and calendar. Keep inactive buildings for counts."""
    dates = pd.DataFrame(
        [
            (
                year,
                shift,
                pd.Timestamp("2025-06-11")
                + pd.Timedelta(days=(year - 2025) * 364 + shift),
            )
            for year in (2024, 2025, 2026)
            for shift in shifts
        ],
        columns=["yr", "shift_day", "t0"],
    )
    db.register("calendar_dates", dates)
    db.sql(
        "create temp table cut as select yr,shift_day,t0::date as t0 from calendar_dates"
    )
    db.sql("""
        create temp table groups0 as
        select bid, arg_min(area,(day,listing_id)) as home, count(*) as n,
          avg(no_fee::int) as no_share,
          bool_or(fee and not no_fee) as marked
        from p where day between '2022-01-01' and '2023-12-31' and described
        group by bid having n>=4 and (no_share=0 or no_share>=0.5)
    """)


def risk_set(
    db: duckdb.DuckDBPyConnection, horizons: tuple[int, ...] = HORIZONS
) -> pd.DataFrame:
    """One opening per candidate ad. Log times are local wall times with list-order ties.

    Eligibility uses the last status and price strictly before midnight. Price follow-up
    stops at the first non-ACTIVE status, including temporary withdrawals and contracts.
    The posted pre-exit amount is carried through all remaining horizons. Reposts never
    rescue a selected exit. Nothing filters on a future observation or price change.
    """
    # Overlapping placebo windows can multiply the same nested logs dozens of
    # times. Work through small sets of cutoffs under the local memory limit.
    if 7 not in horizons:
        raise ValueError("Include the seven-day horizon for the reference comparison")
    shifts = [
        r[0] for r in db.sql("select distinct shift_day from cut order by 1").fetchall()
    ]
    parts = []
    for start in range(0, len(shifts), 6):
        current = shifts[start : start + 6]
        db.execute(
            """
            create temp table b as
            select listing_id,bid,area,beds,day,no_share=0 as exposed,marked,yr,shift_day,t0
            from p join groups0 using(bid) join cut on day between t0-60 and t0-1
            where shift_day between ? and ?
        """,
            [current[0], current[-1]],
        )
        parts.append(active_prices(db, horizons))
        if 0 in current:
            db.sql("""create temp table policy_entry as
                select b.yr,b.listing_id,arg_max(s.state,(stamp,pos)) filter (stamp<t0) as before
                from b left join ss s using(listing_id) where shift_day=0 group by all
            """)
        for table in ("b", "logs0", "risk", "ss", "px"):
            db.sql(f"drop table {table}")
    f = pd.concat(parts, ignore_index=True).sort_values(
        ["t0", "listing_id"], ignore_index=True
    )
    del parts
    for k in horizons:
        ratio = np.log(f[f"p{k}"] / f.p0)
        f[f"delta{k}"] = ratio.clip(-CAP, CAP)
        f[f"up{k}"] = ratio > 0
        f[f"down{k}"] = ratio < 0
    f["unbounded"] = np.log(f.p7 / f.p0)
    f["including_ties"] = np.log(f.tie / f.p0).clip(-CAP, CAP)
    f["level"] = np.log(f.p0)
    f["pre"] = np.log(f.p0 / f.prev).clip(-CAP, CAP)
    return f


def active_prices(
    db: duckdb.DuckDBPyConnection, horizons: tuple[int, ...]
) -> pd.DataFrame:
    """Follow the same risk-set definition on any ad-specific index dates in table b."""
    if not horizons or any(not isinstance(k, int) or k <= 0 for k in horizons):
        raise ValueError("Expected positive integer day horizons")
    db.sql("""
        create temp table logs0 as
        select listing_id,statuses,prices from logs semi join b using(listing_id)
    """)
    # Keep the event log separate from the cohort, as the same listing qualifies
    # for several placebo dates. No off-day from a later record selects the sample.
    db.sql("""
        create temp table ss as
        select listing_id,try_cast(left(u.changedAt,23) as timestamp) as stamp,
            pos,u.status as state
        from logs0,unnest(statuses) with ordinality s(u,pos)
    """)
    db.sql("""
        create temp table px as
        select listing_id,try_cast(left(u.changedAt,23) as timestamp) as stamp,
            pos,u.price as amount
        from logs0,unnest(prices) with ordinality s(u,pos)
        where u.price>0
    """)
    for name in ("ss", "px"):
        if db.sql(f"select count(*) from {name} where stamp is null").fetchone()[0]:
            raise ValueError("Check source event timestamps")
    db.sql("""
        create temp table risk as
        select b.*,
        arg_max(s.state,(s.stamp,s.pos)) filter (s.stamp<t0) as before,
        min(s.stamp) filter (s.stamp>=t0 and s.state<>'ACTIVE') as exit_at
        from b join ss s using(listing_id)
        group by all having before='ACTIVE'
    """)
    endpoints = []
    for k in horizons:
        endpoints.extend(
            [
                f"arg_max(amount,(stamp,pos)) filter (stamp<t0+{k} and (exit_at is null or stamp<exit_at)) as p{k}",
                f"coalesce(exit_at<t0+{k},false) as exit{k}",
            ]
        )
    f = db.sql(f"""
        select r.*,t0-day as age,
            arg_max(amount,(stamp,pos)) filter (stamp<t0) as p0,
            arg_max(amount,(stamp,pos)) filter (stamp<t0-7) as prev,
            arg_max(amount,(stamp,pos)) filter (stamp<t0+7 and (exit_at is null or stamp<=exit_at)) as tie,
            {", ".join(endpoints)}
        from risk r join px using(listing_id)
        group by all having p0 between 750 and 50000
        order by t0,listing_id
    """).df()
    if f.duplicated(["listing_id", "t0"]).any():
        raise ValueError("Duplicate cohort entry")
    return f


def interval(x: np.ndarray, weights: np.ndarray, area: np.ndarray) -> dict:
    """Neighborhood score sandwich for a mean of within-cell contrasts.

    Repeated dates and buildings in an area share one score. This conditions on the
    observed overlap and does not make independent-year or independent-ad claims.
    """
    mu = float(weights @ x)
    codes, names = pd.factorize(area)
    m = len(names)
    if m <= 1:
        raise ValueError("Too few independent areas")
    scores = np.bincount(codes, weights=weights * (x - mu))
    se = float(np.sqrt(m / (m - 1) * (scores @ scores)))
    half = float(t.ppf(0.975, m - 1) * se)
    means = np.bincount(codes, weights=weights * x)
    total = np.bincount(codes, weights=weights)
    leave_out = (mu - means) / (1 - total)
    return dict(
        beta=mu,
        se=se,
        lo=mu - half,
        hi=mu + half,
        leave_one_area_out=[float(leave_out.min()), float(leave_out.max())],
    )


def contrast(
    f: pd.DataFrame,
    targets: list[str],
    by: list[str],
    *,
    scores: dict[str, pd.Series] | None = None,
) -> dict:
    """Harmonic overlap across (control, exposed) × (2024, 2025, 2026)."""
    df = f.copy()
    df["group"] = (df.yr - 2024) * 2 + df.exposed.astype(int)
    df["cell"] = df.groupby(by).ngroup()
    cells = df.groupby(["cell", "group"], observed=True)
    counts = cells.size().unstack("group").reindex(columns=range(6)).dropna()
    if counts.empty:
        raise ValueError("No six-way support")
    weight = 1 / (1 / counts).sum(axis=1).to_numpy()
    weight /= weight.sum()
    area = df.groupby("cell").area.first().loc[counts.index].to_numpy()
    means = cells[targets].mean().unstack("group").loc[counts.index]
    included = df[df.cell.isin(counts.index)]
    result = {
        "rows": len(df),
        "used": len(included),
        "buildings": int(included.bid.nunique()),
        "areas": int(pd.Series(area).nunique()),
        "cells": len(counts),
        "max_area_weight": float(pd.Series(weight).groupby(area).sum().max()),
        "by_group": [],
        "outcomes": {},
    }
    for i in range(6):
        before = df[df.group == i]
        after = included[included.group == i]
        result["by_group"].append(
            dict(
                yr=2024 + i // 2,
                exposed=bool(i % 2),
                rows=len(before),
                used=len(after),
                buildings=int(after.bid.nunique()),
                ess=float(1 / (weight**2 / counts[i].to_numpy()).sum()),
            )
        )
    for target in targets:
        x = means[target].reindex(columns=range(6)).to_numpy(dtype=float)
        if not np.isfinite(x).all():
            raise ValueError(f"Missing outcome {target}")
        gaps = x[:, 1::2] - x[:, ::2]
        excess = gaps[:, 1] - 0.5 * (gaps[:, 0] + gaps[:, 2])
        if scores is not None:
            # Sum before sampling. A neighborhood gets the same sign on each
            # date, even when the number of supported cells changes over time.
            residual = weight * (excess - weight @ excess)
            sums = pd.Series(residual).groupby(area).sum()
            scores[target] = sums * np.sqrt(len(sums) / (len(sums) - 1))
        result["outcomes"][target] = {
            "means": (weight @ x).tolist(),
            "gaps": [interval(g, weight, area) for g in gaps.T],
            "excess": interval(excess, weight, area),
            "vs_previous": interval(gaps[:, 1] - gaps[:, 0], weight, area),
        }
    return result


def entries(db: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Balance on historical text volume, including every eligible zero-entry building."""
    return db.sql("""
        with a as (
          select bid,home as area,no_share=0 as exposed,marked,yr,t0,
            case when n>=40 then 3 when n>=15 then 2 when n>=8 then 1 else 0 end as size
          from groups0 cross join cut where shift_day=0
        ), tally as (
          select a.*,count(*) filter (day<t0) as prior,count(*) filter (day>=t0) as after_n
          from a left join p on a.bid=p.bid and p.day between a.t0-28 and a.t0+27
          group by all
        )
        select *,after_n-prior as change,(after_n>0)::int-(prior>0)::int as any_change,
               (after_n>0)::int as any_after
        from tally order by yr,bid
    """).df()


def study(db: duckdb.DuckDBPyConnection) -> dict:
    cohorts(db)
    f = risk_set(db)
    f["layout"] = f.beds >= 2
    f["vintage"] = f.age > 14
    main = f[f.shift_day == 0]
    counts = entries(db)
    outcomes = [f"{x}{k}" for k in HORIZONS for x in ("delta", "exit", "up", "down")]
    outcomes += ["unbounded", "including_ties", "age", "level"]
    by = ["area", "layout"]
    result = {
        "dates": sorted(set(main.t0.dt.strftime("%Y-%m-%d"))),
        "membership": db.sql("""
            select yr,count(*) as recent,sum((before='ACTIVE')::int) as active
            from policy_entry group by 1 order by 1
        """)
        .df()
        .astype(int)
        .to_dict("records"),
        "usable": main.groupby("yr").size().tolist(),
    }
    for key, explicit in [("explicit", True), ("broad", False)]:

        def select(g, explicit=explicit):
            return g[~g.exposed | g.marked] if explicit else g

        g = select(main)
        checks = {
            "primary": contrast(g, outcomes, by),
            "pre": contrast(g[(g.age > 7) & g.prev.notna()], ["pre", "delta7"], by),
            "age_matched": contrast(g, ["delta7", "exit7", "age"], [*by, "vintage"]),
            "entries": contrast(
                select(counts),
                ["change", "any_change", "prior", "after_n", "any_after"],
                ["area", "size"],
            ),
            "calendar": {},
        }
        for shift, window in select(f).groupby("shift_day"):
            temp = contrast(window, ["delta7", "exit7", "up7"], by)
            checks["calendar"][int(shift)] = {
                "used": temp["used"],
                **{k: v["excess"] for k, v in temp["outcomes"].items()},
            }
        result[key] = checks
    return result


def run(work: Path) -> dict:
    db = duckdb.connect(
        config={
            "threads": 2,
            "memory_limit": "1050MB",
            "preserve_insertion_order": False,
            "temp_directory": str(work / "tmp"),
        }
    )
    db.read_parquet(str(work / "panel.parquet")).create_view("p")
    db.read_parquet(str(work / "events.parquet")).create_view("logs")
    result = study(db)
    (work / "incumbent.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    print(run(args.work)["explicit"]["primary"]["outcomes"]["delta7"])
