"""Look for a two-day repricing excess on a cohort selected six days earlier."""

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .evaluate import dump
from .incumbent import CAP, cohorts, contrast, risk_set
from .prepare import WORK
from .timing import BY

WEEKS = tuple(range(-22, 23))
TARGETS = [
    "capped",
    "raw",
    "tue",
    "wed",
    "increased",
    "decreased",
    "moderate",
    "narrow",
    "contribution",
    "remainder",
    "gone_before",
    "departed",
    "extreme",
]


def measure(f: pd.DataFrame) -> pd.DataFrame:
    """Tuesday and Wednesday are days 6 and 7 after midnight on the previous Wednesday."""
    d = f.copy()
    d["week"] = d.shift_day // 7 + 1
    d["layout"] = d.beds >= 2
    ratio = d.p8 / d.p6
    d["raw"] = np.log(ratio)
    d["capped"] = d.raw.clip(-CAP, CAP)
    d["tue"] = np.log(d.p7 / d.p6)
    d["wed"] = np.log(d.p8 / d.p7)
    d["increased"] = ratio > 1
    d["decreased"] = ratio < 1
    d["moderate"] = ratio.between(1.04, 1.20)
    d["narrow"] = ratio.between(1.07, 1.10)
    d["contribution"] = d.capped.where(d.moderate, 0)
    d["remainder"] = d.capped - d.contribution
    d["extreme"] = d.raw.abs() > CAP
    d["gone_before"] = d.exit6
    d["departed"] = d.exit8 & ~d.exit6
    if (
        d.loc[d.gone_before, "raw"].ne(0).any()
        or (d.gone_before & ~d.exit8).any()
        or d[TARGETS].isna().any().any()
    ):
        raise ValueError("A stopped ad cannot reappear in this contrast")
    np.testing.assert_allclose(d.tue + d.wed, d.raw, atol=1.0e-12)
    return d


def simultaneous(
    table: dict[int, dict], scores: dict[int, pd.Series], draws: int = 9999
) -> dict:
    """Max-t sign multipliers on centered area totals shared by the full calendar."""
    mat = pd.DataFrame(scores).fillna(0.0)
    se = np.sqrt((mat**2).sum(axis=0))
    np.testing.assert_allclose(se, [table[w]["capped"]["se"] for w in mat])
    if (se <= 0).any():
        raise ValueError("A calendar estimate has no area variation")
    rng = np.random.default_rng(22611)
    signs = rng.choice([-1, 1], size=(draws, len(mat)))
    stats = np.max(np.abs(signs @ (mat / se).to_numpy()), axis=1)
    critical = float(np.quantile(stats, 0.95, method="higher"))
    for week in mat:
        info = table[week]
        half = critical * se[week]
        info["simultaneous"] = [
            float(info["capped"]["beta"] + a * half) for a in (-1, 1)
        ]
    betas = np.array([abs(v["capped"]["beta"]) for v in table.values()])
    target = abs(table[0]["capped"]["beta"])
    return dict(
        dates=len(table),
        distinct_areas=len(mat),
        absolute_rank=int(1 + (betas > target).sum()),
        at_least_as_large=int((betas >= target).sum()),
        critical95=critical,
        max_other=max(
            (abs(v["capped"]["beta"]) for k, v in table.items() if k), default=None
        ),
        draws=draws,
    )


def calendar(d: pd.DataFrame) -> dict:
    summary, scores = {}, {}
    for week, g in d.groupby("week"):
        z = {}
        result = contrast(
            g, TARGETS if week == 0 else ["capped", "moderate"], BY, scores=z
        )
        scores[int(week)] = z["capped"]
        summary[int(week)] = dict(
            date=str(
                (pd.Timestamp("2025-06-11") + pd.Timedelta(weeks=int(week))).date()
            ),
            n=result["used"],
            areas=result["areas"],
            **{k: result["outcomes"][k]["excess"] for k in ("capped", "moderate")},
        )
        if week == 0:
            main = result
            low = contrast(
                g[g.high_frequency < 0.25], ["capped", "moderate", "contribution"], BY
            )
    tests = simultaneous(summary, scores)
    return dict(calendar=summary, diagnostic=tests, main=main, lower_frequency=low)


def run(work: Path) -> dict:
    with duckdb.connect(
        config={
            "memory_limit": "900MB",
            "threads": 2,
            "preserve_insertion_order": False,
            "temp_directory": str(work / "tmp-calendar"),
        }
    ) as db:
        db.read_parquet(str(work / "panel.parquet")).create_view("p")
        db.read_parquet(str(work / "events.parquet")).create_view("logs")
        cohorts(db, tuple(7 * (k - 1) for k in WEEKS))
        freq = db.sql("""
            select p.bid,avg((len(l.prices)>4)::int) as high_frequency
            from p join logs l using(listing_id) semi join groups0 using(bid)
            where p.day between '2022-01-01' and '2023-12-31' and p.described group by 1
        """).df()
        dated = (
            db.sql("""
            select year(day) as yr,count(*) as ads,countif(described) as described_ads,
              countif(captured < '2025-06-11') as captured_before,
              min(captured)::varchar as first_capture, max(captured)::varchar as last_capture
            from p where day between '2022-01-01' and '2023-12-31'
            group by 1 order by 1
        """)
            .df()
            .to_dict("records")
        )
        d = measure(risk_set(db, (6, 7, 8)))
    f = d.merge(freq, on="bid", validate="m:1", how="left")
    if f.high_frequency.isna().any() or set(f.week) != set(WEEKS):
        raise ValueError("Missing historical edit records or calendar date")
    result = dict(
        historical_capture=dated,
        explicit=calendar(f[~f.exposed | f.marked]),
        broad=calendar(f),
    )
    dump(work / "calendar_check.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=WORK)
    r = run(p.parse_args().work)
    for key in ("explicit", "broad"):
        print(key, r[key]["diagnostic"], r[key]["calendar"][0])
