"""Same-season replication with exact overlap in pre-defined location and layout strata."""

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .effects import absorb, calendar, pairs
from .prepare import WORK


def matches(db: duckdb.DuckDBPyConnection, base: int, year: int) -> pd.DataFrame:
    """Classify using only the two calendar years before baseline. Match one ad per side."""
    return db.execute(
        """
      with flags as (
        select bid,avg(no_fee::int) as share,sum((fee and not no_fee)::int) as fees
        from p where described and year(day) between $base-2 and $base-1
        group by bid having count(*)>=4
      ), chosen as (
        select uid,bid,area,beds,baths,rent,net,gross,year(day) as yr,share,fees
        from p join flags using(bid)
        where year(day) in ($base,$year) and month(day) between 7 and 10
          and (share=0 or share>=0.5)
        qualify row_number() over(partition by uid,year(day) order by day,listing_id)=1
      )
      select a.uid,a.bid,a.area,a.beds,(a.share=0)::int as exposed,a.fees,
        (b.uid is not null)::int as returns, ln(b.rent/a.rent) as y, ln(b.net/a.net) as net,
        ln(b.gross/a.gross) as gross
      from chosen a left join chosen b on a.uid=b.uid and a.bid=b.bid and a.beds=b.beds
        and a.baths=b.baths and b.yr=$year
      where a.yr=$base order by a.uid
    """,
        dict(base=base, year=year),
    ).df()


def overlap(d: pd.DataFrame, targets: list[str]) -> dict:
    """Positive-weight average of treated minus comparison changes over supported cells."""
    d = d.copy()
    d["cell"] = pd.factorize(d.area)[0] * 10 + d.beds
    d = d[d.groupby("cell").exposed.transform("nunique") == 2]
    fit = absorb(d, targets, ["exposed"], ["cell"], ["bid", "area"])
    fit["cells"] = int(d.cell.nunique())
    fit["rate_by_group"] = d.groupby("exposed")[targets].mean().to_dict("index")
    # Verify the FWL estimand with an independent weighted difference of means.
    cells = d.groupby(["cell", "exposed"])
    counts = cells.size().unstack()
    weights = counts[0] * counts[1] / (counts[0] + counts[1])
    fit["largest_weight"] = float(weights.max() / weights.sum())
    for target in targets:
        means = cells[target].mean().unstack()
        estimate = np.average(means[1] - means[0], weights=weights)
        if not np.isclose(
            estimate, fit["terms"]["exposed"]["outcomes"][target]["beta"]
        ):
            raise ArithmeticError("Overlap estimates differ")
    return fit


def trimmed_mean(x: np.ndarray, share: float) -> float:
    """Mean of the lowest specified mass, including a fractional observation."""
    if not (len(x) and 0 < share <= 1):
        raise ValueError("Invalid trimming fraction")
    n = len(x) * share
    weight = (n - np.arange(len(x))).clip(0.0, 1.0)
    return float(weight @ np.sort(x) / n)


def selection(d: pd.DataFrame) -> dict:
    """Within a matched cell, equalize return rates by discarding either tail.

    This is a sensitivity exercise. Interpreting it as a bound requires nested
    selection within each cell and exchangeability of the potential growth paths.
    """
    bounds = []
    for _, g in d.groupby(["area", "beds"]):
        counts = [int((g.exposed == k).sum()) for k in (0, 1)]
        values = [
            g.loc[(g.exposed == k) & (g.returns == 1), "net"].to_numpy() for k in (0, 1)
        ]
        a, b = map(len, values)
        if not min(a, b):
            continue
        rates = np.array([a / counts[0], b / counts[1]])
        shares = rates.min() / rates
        lo, hi = (
            [trimmed_mean(x, q) for x, q in zip(values, shares, strict=True)],
            [-trimmed_mean(-x, q) for x, q in zip(values, shares, strict=True)],
        )
        bounds.append((lo[1] - hi[0], hi[1] - lo[0], a * b / (a + b)))
    lower, upper, w = np.array(bounds).T
    return dict(
        lo=float(np.average(lower, weights=w)), hi=float(np.average(upper, weights=w))
    )


def replication(work: Path, heldout: bool = False) -> dict:
    db = duckdb.connect(config={"threads": 3, "memory_limit": "1700MB"})
    db.read_parquet(str(work / "panel.parquet")).create_view("p")
    result = {}
    for base, year in [(2023, 2024), (2024, 2025), (2024, 2026)]:
        if year == 2026 and not heldout:
            continue
        f = matches(db, base, year)
        for name, g in [("main", f), ("explicit", f[(f.exposed == 0) | (f.fees > 0)])]:
            repeats = g[g.returns == 1]
            obj = {
                "baseline": len(g),
                "selection": selection(g),
                "matched": len(repeats),
                "return": overlap(g, ["returns"]),
                "growth": overlap(repeats, ["net", "y", "gross"]),
            }
            result[f"{name}_{year}"] = obj
            print(
                name,
                year,
                "eligible",
                len(g),
                "pairs",
                len(repeats),
                "overlap",
                obj["growth"]["used"],
                flush=True,
            )
            for which, response in (("growth", "net"), ("return", "returns")):
                row = obj[which]["terms"]["exposed"]["outcomes"][response]
                print(
                    response,
                    *(
                        round(100 * x, 3)
                        for x in (row["beta"], row["area"]["lo"], row["area"]["hi"])
                    ),
                )
    if heldout:
        f = pairs(db, "2026-12-01")
        f = f[(f.day >= "2026-07-01") & (f.l0 == "in_building")].copy()
        calendar(f, "t0", "day")
        f["change"] = (f.laundry != f.l0).astype(int)
        result["laundry_2026"] = absorb(
            f,
            ["y", "net", "renovation", "dishwasher"],
            ["change"],
            ["bid", "start", "end", "start_local", "end_local"],
            ["bid", "area"],
        )
    file = "replication.json" if heldout else "replication_dev.json"
    (work / file).write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--heldout", action="store_true")
    args = parser.parse_args()
    replication(args.work, args.heldout)
