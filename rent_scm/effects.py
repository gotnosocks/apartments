"""Repeat-listing contrasts with absorbed fixed effects and cluster-robust inference.

The regressions define shifts of *log opening asks*. Aggregate and unit
counterfactual interpretations require additional assumptions in the report.
"""

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.linalg import lsmr
from scipy.stats import t

from .prepare import WORK


def codes(values: np.ndarray) -> np.ndarray:
    return np.unique(values, return_inverse=True)[1]


def project(
    data: np.ndarray, groups: list[np.ndarray], tol: float = 1e-9
) -> tuple[np.ndarray, int]:
    """Project onto the complement of the dummy span with normalized sparse least squares."""
    z = np.array(data, order="F", dtype=np.float64, copy=True)
    ix = np.arange(len(z))
    design = hstack(
        [csr_matrix((1 / np.sqrt(np.bincount(g)[g]), (ix, g))) for g in groups],
        format="csr",
    )
    iterations = 0
    for col in z.T:
        fit = lsmr(design, col, atol=1e-13, btol=1e-13, maxiter=5000)
        col -= design @ fit[0]
        iterations = max(iterations, int(fit[2]))
        worst = np.max(np.abs(design.T @ col))
        if worst > tol:
            raise ArithmeticError(f"Absorption did not converge: {worst}")
    return z, iterations


def absorb(
    frame: pd.DataFrame,
    targets: list[str],
    terms: list[str],
    fixed: list[str],
    clusters: list[str],
) -> dict:
    """FWL with the same sample and fixed effects for each response, including placebos."""
    raw = [codes(frame[k].to_numpy()) for k in fixed]
    keep = np.ones(len(frame), dtype=bool)
    # A singleton's dummy fits it exactly. Removing one may create more.
    while True:
        n = keep.sum()
        for g in raw:
            keep &= np.bincount(g[keep], minlength=g.max() + 1)[g] > 1
        if keep.sum() == n:
            break
    if not n:
        raise ValueError("No within-group overlap")
    f = frame.loc[keep]
    z, iterations = project(
        f[terms + targets].to_numpy(dtype=float), [g[keep] for g in raw]
    )
    x, y = z[:, : len(terms)], z[:, len(terms) :]
    if np.linalg.matrix_rank(
        x, tol=1e-9 * max(1.0, np.linalg.norm(f[terms].to_numpy(dtype=float)))
    ) != len(terms):
        raise ValueError("No within-group identifying variation")
    weights = x @ np.linalg.inv(x.T @ x)
    coef = weights.T @ y
    err = y - x @ coef
    result = {
        "rows": len(frame),
        "used": int(n),
        "iterations": iterations,
        "groups": {k: int(f[k].nunique()) for k in clusters},
        "units": int(f.uid.nunique()),
        "terms": {},
    }
    group_ids = {c: codes(f[c].to_numpy()) for c in clusters}
    for i, key in enumerate(terms):
        w = weights[:, i]
        dose = f[key].to_numpy()
        active = dose > 0
        obj = {
            "active": int(active.sum()),
            "active_buildings": int(f.loc[active, "bid"].nunique()),
            "negative_weight": float(-np.minimum(w * dose, 0).sum()),
            "outcomes": {},
        }
        for j, name in enumerate(targets):
            value = {"beta": float(coef[i, j])}
            for c in clusters:
                group = group_ids[c]
                scores = np.bincount(group, weights=w * err[:, j])
                m = len(scores)
                if m < 2:
                    raise ValueError("Need at least two clusters")
                se = float(np.sqrt(m / (m - 1) * (scores @ scores)))
                half = float(t.ppf(0.975, m - 1) * se)
                value[c] = {
                    "se": se,
                    "lo": value["beta"] - half,
                    "hi": value["beta"] + half,
                }
            obj["outcomes"][name] = value
        result["terms"][key] = obj
    return result


def policy_frame(db: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Classify buildings before the event panel, regardless of what the current ad says."""
    return db.sql("""
        with flags as (
            select bid, avg(no_fee::int) as share, count(*) as n,
                sum((fee and not no_fee)::int) as fees
            from p where day between '2022-01-01' and '2023-12-31' and described
            group by bid having count(*)>=4
        )
        select uid,bid,boro,area,beds,baths,share,n,fees,ln(rent) as y, ln(net) as net,ln(gross) as gross,
        (year(day)-2024)*12+month(day) as m, day,
        case when units>=100 then 3 when units>=25 then 2 when units>=6 then 1 else 0 end as size,
        kind='RENTAL' as rental, no_fee::int as mention, (fee and not no_fee)::int as explicit,
        reno::int as renovated, (laundry='in_unit') is true as wd
        from p join flags using(bid) where day between '2024-01-01' and '2026-06-30'
        and (share=0 or share>=0.5) and not (year(day)=2025 and month(day)=6)
        order by day,listing_id
    """).df()


def policy(db: duckdb.DuckDBPyConnection) -> dict:
    f = policy_frame(db)
    f["exposed"] = (f.share == 0).astype(int)
    f["local"] = pd.factorize(f.area)[0] * 100 + f.m
    f["segment"] = (f.beds.clip(upper=3) * 10 + pd.factorize(f.boro)[0]) * 100 + f.m
    f["type_time"] = (f["size"] * 2 + f.rental.astype(int)) * 100 + f.m
    # July–October 2024 is the last reference season before passage.
    f["placebo"] = f.exposed * (f.m <= 6)
    f["anticipation"] = f.exposed * f.m.between(11, 17)
    f["post"] = f.exposed * (f.m >= 19)
    terms = ["placebo", "anticipation", "post"]
    fixed = ["uid", "local", "segment", "type_time"]
    clusters = ["bid", "area"]
    f["period"] = np.select(
        [f.m <= 6, f.m <= 10, f.m <= 17],
        ["early", "reference", "anticipation"],
        default="post",
    )
    result = {
        "composition": f.groupby(["period", "exposed"])
        .agg(
            rows=("uid", "size"),
            buildings=("bid", "nunique"),
            beds=("beds", "mean"),
            no_fee=("mention", "mean"),
            fee=("explicit", "mean"),
        )
        .reset_index()
        .to_dict("records")
    }
    for key, frame in [
        ("main", f),
        ("strict", f[(f.n >= 8) & ((f.share >= 0.75) | (f.share == 0))]),
        ("explicit", f[(f.share >= 0.5) | (f.fees >= 1)]),
        ("same_season", f[f.m.between(7, 10) | f.m.between(19, 22)]),
        (
            "stable_layout",
            f[
                (f.groupby("uid").beds.transform("nunique") == 1)
                & (f.groupby("uid").baths.transform("nunique") == 1)
            ],
        ),
    ]:
        result[key] = absorb(
            frame,
            ["y", "net", "gross", "mention", "explicit", "renovated", "wd"],
            terms if key != "same_season" else ["post"],
            fixed,
            clusters,
        )
    # Flexible event-study path and an alternative allowing within-segment seasonal patterns.
    subdivisions = {"jul_oct": (19, 22), "nov_feb": (23, 26), "mar_jun": (27, 30)}
    for term, (lo, hi) in subdivisions.items():
        f[term] = f.exposed * f.m.between(lo, hi)
    result["path"] = absorb(
        f, ["y", "net"], terms[:2] + list(subdivisions), fixed, clusters
    )
    result["building"] = absorb(f, ["y", "net"], terms, ["bid", *fixed[1:]], clusters)
    # Keep season length equal for extensive-margin and composition checks.
    g = f[f.m.between(7, 10) | f.m.between(19, 22)]
    result["counts"] = (
        g.groupby([g.m.ge(19).rename("after"), "exposed"])
        .agg(
            ads=("uid", "size"),
            buildings=("bid", "nunique"),
            beds=("beds", "mean"),
            mean_log=("y", "mean"),
        )
        .reset_index()
        .to_dict("records")
    )
    return result


def pairs(db: duckdb.DuckDBPyConnection, stop: str = "2026-07-01") -> pd.DataFrame:
    """Consecutive ads, without skipping over missing or conflicting reports."""
    return db.execute(
        """
        with w as (
            select uid,bid,area,boro,day,beds,baths,laundry,rent,net,gross,reno,washer,
             coalesce(dish,false) as dw, coalesce(private_out,false) as yard,
             lag(day) over u as t0, lag(laundry) over u as l0, lag(rent) over u as y0,
             lag(net) over u as n0, lag(gross) over u as g0,lag(reno) over u as r0,lag(washer) over u as w0,
             lag(coalesce(dish,false)) over u as d0,lag(coalesce(private_out,false)) over u as o0,
             lag(beds) over u as b0,lag(baths) over u as a0, lag(sqft) over u as s0,sqft,
             lag(laundry,2) over u as lm,lag(rent,2) over u as ym,lag(net,2) over u as nm,lag(day,2) over u as tm,
             lead(laundry) over u as lp,lead(day) over u as tp
            from p where day<?
            window u as (partition by uid order by day,listing_id)
        )
        select uid,bid,area,boro,day,t0,beds,l0,laundry, ln(rent/y0) as y,ln(net/n0) as net,ln(gross/g0) as gross,
            reno::int-r0::int as renovation, dw::int-d0::int as dishwasher, yard::int-o0::int as outdoor,
            not (reno or r0) as plain, coalesce(washer,false) and w0 is false as coded_change,
            washer is false and w0 is false as coded_stay,
            lm=l0 and t0-tm between 180 and 1461 as prior_stable,
            lp=laundry and tp-day between 180 and 1461 as confirmed,
            ln(y0/ym) as prior,ln(n0/nm) as prior_net,tm
        from w
        where day-t0 between 180 and 1461 and beds=b0 and baths=a0
            and (sqft is null or s0 is null or abs(ln(sqft/s0))<0.1)
            and l0 is not null and laundry is not null
        order by day,uid
    """,
        [stop],
    ).df()


def calendar(f: pd.DataFrame, start: str, end: str) -> None:
    for col, tag in [(start, "start"), (end, "end")]:
        month = (f[col].dt.year - 2010) * 12 + f[col].dt.month - 1
        f[tag] = (pd.factorize(f.boro)[0] * 10 + f.beds.clip(upper=3)) * 300 + month
        f[tag + "_local"] = pd.factorize(f.area)[0] * 100 + month // 12


def laundry(db: duckdb.DuckDBPyConnection) -> dict:
    f = pairs(db)
    calendar(f, "t0", "day")
    f["change"] = (f.laundry != f.l0).astype(int)
    forward = f[f.l0 == "in_building"].copy()
    reverse = f[f.l0 == "in_unit"]
    fixed = ["bid", "start", "end", "start_local", "end_local"]
    result = {}
    for name, g in [
        ("main", forward),
        ("plain", forward[forward.plain]),
        ("reverse", reverse),
        ("coded", forward[forward.coded_change | forward.coded_stay]),
        ("persistent", forward[forward.prior_stable & forward.confirmed]),
        ("recent", forward[forward.t0 >= "2022-01-01"]),
        ("early", forward[forward.day < "2022-01-01"]),
    ]:
        result[name] = absorb(
            g,
            ["y", "net", "gross", "renovation", "dishwasher", "outdoor"],
            ["change"],
            fixed,
            ["bid", "area"],
        )
    pre = forward[forward.prior_stable].copy()
    result["with_prior"] = absorb(pre, ["y", "net"], ["change"], fixed, ["bid", "area"])
    calendar(pre, "tm", "t0")
    result["lead"] = absorb(
        pre, ["prior", "prior_net"], ["change"], fixed, ["bid", "area"]
    )
    return result


def run(work: Path) -> None:
    db = duckdb.connect(config={"threads": 4, "memory_limit": "2400MB"})
    db.read_parquet(str(work / "panel.parquet")).create_view("p")
    for func in (policy, laundry):
        print("Estimating", func.__name__, flush=True)
        result = func(db)
        (work / (func.__name__ + ".json")).write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        for k, v in result.items():
            if isinstance(v, list):
                print(k, v)
                continue
            for term, row in v["terms"].items():
                print(
                    k,
                    term,
                    v["used"],
                    row["active"],
                    "negative",
                    round(row["negative_weight"], 3),
                    {
                        a: tuple(
                            round(100 * x, 2)
                            for x in (b["beta"], b["bid"]["se"], b["area"]["se"])
                        )
                        for a, b in row["outcomes"].items()
                    },
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    run(parser.parse_args().work)
