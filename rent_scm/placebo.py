"""Test whether pricing signals predict differences within units and past outcomes."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd

from .behavior import population
from .effects import absorb
from .evaluate import dump
from .prepare import WORK


def pairs(db: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Require true consecutive ads, including ineligible entries when finding lags."""
    return db.sql("""
        with raw as (
          select listing_id,uid,bid,area,boro,day,beds,baths,sqft,regulated,reno,
              ln(p0)-expected as premium,exit28::int as exited,
              (p7<p0 or p14<p7 or p21<p14 or p28<p21)::int as cut,
              (p7>p0 or p14>p7 or p21>p14 or p28>p21)::int as rise
          from p left join ref using(listing_id)
          where day between '2023-01-01' and '2026-05-26'
        ), history as (
          select *, lag(day) over u as earlier,lag(beds) over u as bed0,
            lag(baths) over u as bath0,lag(sqft) over u as size0,
            lag(reno) over u as reno0,lag(regulated) over u as regulated0,
            lag(premium) over u as prior,lag(exited) over u as exit0,
            lag(cut) over u as cut0,lag(rise) over u as rise0
          from raw window u as (partition by uid order by day,listing_id)
        )
        select uid,bid,boro,area,beds,earlier,day,premium,prior,
            (premium-prior) / ln(1.05) as difference,
            premium/ln(1.05) as current_dose, prior/ln(1.05) as previous_dose,
            exited,cut,rise,exit0,cut0,rise0,exited-exit0 as delta_exit,cut-cut0 as delta_cut,
            rise-rise0 as delta_rise, (not (reno or reno0 or regulated or regulated0)) as plain
        from history
        where day-earlier between 180 and 1461 and beds=bed0 and baths=bath0
        and (size0 is null or sqft is null or abs(ln(nullif(sqft,0)/nullif(size0,0)))<.1)
        and premium is not null and prior is not null
        order by day, listing_id
    """).df()


def compare(f: pd.DataFrame) -> dict:
    f = f.copy()
    segment = pd.factorize(f.boro)[0] * 10 + f.beds.clip(upper=3)
    for k, s in [("now", f.day), ("then", f.earlier)]:
        f[k] = segment * 1000 + (s.dt.year - 2023) * 12 + s.dt.month
    ids = ["area", "now", "then"]
    clusters = ["bid", "area"]
    result = {}
    for name, g in [
        ("stable", f),
        ("common", f[(f.prior.abs() <= 0.2) & (f.premium.abs() <= 0.2)]),
        ("plain", f[f.plain]),
    ]:
        result[name] = {
            "difference": absorb(
                g,
                ["delta_exit", "delta_cut", "delta_rise"],
                ["difference"],
                ids,
                clusters,
            ),
            "levels": absorb(
                g,
                ["exited", "cut", "rise", "exit0", "cut0", "rise0"],
                ["current_dose", "previous_dose"],
                ids,
                clusters,
            ),
            "corr": float(np.corrcoef(g.prior, g.premium)[0, 1]),
        }
    return result


def run(work: Path, cloud: bool) -> dict:
    prior = work / "premiums.parquet"
    model = work / "trajectory"
    if not prior.exists():
        if cloud:
            from .remote import pack, submit

            with TemporaryDirectory(dir=work) as tmp:
                out = Path(tmp) / "out"
                submit(
                    work,
                    out,
                    work / "path_fit.parquet",
                    "placebo",
                    pack(model, weights=True),
                )
                (out / "premiums.parquet").rename(prior)
        else:
            f = population(work / "path_fit.parquet", model, False, historical=True)
            f[["listing_id", "expected"]].to_parquet(prior, index=False)
    db = duckdb.connect(config={"threads": 2, "memory_limit": "1050MB"})
    db.read_parquet(str(work / "path_fit.parquet")).create_view("p")
    db.read_parquet(str(prior)).create_view("ref")
    db.read_parquet(str(model / "development.parquet")).create_view("observed")
    n, missing, err = (
        db.sql("""select count(*),countif(r.expected is null),max(abs(o.expected-r.expected))
                            from observed o left join ref r using(listing_id)""").fetchone()
    )
    if not n or missing or err > 2e-6:
        raise ValueError("Development forecast mismatch")
    f = pairs(db)
    db.close()
    out = compare(f)
    out["check"] = {"n": n, "max_difference": err}
    dump(work / "placebo.json", out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--modal", action="store_true")
    args = parser.parse_args()
    stats = run(args.work, args.modal)
    print(stats["stable"]["difference"]["terms"]["difference"]["outcomes"])
