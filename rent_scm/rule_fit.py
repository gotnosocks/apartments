"""Estimate one-year pricing behavior and test both price margins on later ads."""

import argparse
import hashlib
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .atoms import stats
from .evaluate import dump, load
from .formula import LEVELS, Spikes, fit, schedule, shares
from .joint import common
from .prepare import WORK, verify
from .trajectory import paired_interval

HERE = Path(__file__).with_name("results")


def data(work: Path, stage: str) -> pd.DataFrame:
    starts = {
        "fit": ("2022-12-01", "2025-07-01"),
        "dev": ("2026-05-01", "2026-07-01"),
        "test": ("2026-07-01", "2026-12-01"),
    }
    begin, end = starts[stage]
    with duckdb.connect(config={"memory_limit": "450MB", "threads": 2}) as db:
        db.read_parquet(str(work / "guidelines.parquet")).create_view("d")
        if stage == "fit":
            db.read_parquet(str(work / "panel.parquet")).create_view("p")
            return db.execute(
                """select d.*,p.end_day from d join p using(listing_id,bid,uid)
              where month(d.day) in (12,1,2,3,4,5,6) and d.day>=? and d.day<?
              and p.end_day+7<'2025-10-01' order by d.day,d.listing_id""",
                [begin, end],
            ).df()
        verify(
            work / "index" / "sequential.parquet",
            load(HERE / "numerical.json")["hashes"]["index/sequential.parquet"],
        )
        db.read_parquet(str(work / "index" / "sequential.parquet")).create_view("s")
        db.read_parquet(str(work / "panel.parquet")).create_view("p")
        f = db.execute(
            """select d.*,p.end_day,s.gap,s.beds,s.property_n3650,
                 s.rent_mu,s.rent_scale,s.net_mu,s.net_scale,s.p_change from d
            join s using(listing_id,day,bid,uid,boro)
            join p using(listing_id,day,bid,uid,boro)
            where d.day>=? and d.day<? order by d.day,d.listing_id""",
            [begin, end],
        ).df()
        n = db.execute(
            "select count(*) from d where day>=? and day<?", [begin, end]
        ).fetchone()[0]
    if not n or len(f) != n or not f.listing_id.is_unique:
        raise ValueError("Incorrect validation cohort")
    return f


def base(work: Path) -> tuple[dict, dict]:
    spec = load(HERE / "blend_fit.json")["hashes"]["blend"]
    for key in ("calibration.json", "joint.json"):
        verify(work / "blend" / key, spec[key])
    return load(work / "blend" / "calibration.json"), load(
        work / "blend" / "joint.json"
    )


def compare(
    f: pd.DataFrame, weights: np.ndarray, cal: dict, joint: dict, dev: bool = False
) -> dict:
    """One-dollar bins for both methods, including fractional effective offers."""
    rate = schedule(f)
    original = Spikes.make(f, np.zeros(len(f)), rate)
    fitted = Spikes.make(f, weights, rate)
    other = Spikes.make(f, weights, np.full(len(f), 300.0))
    result = dict(
        n=len(f), buildings=int(f.bid.nunique()), mean_weight=float(weights.mean())
    )
    settle = (
        (f.end_day + pd.Timedelta(days=7) < "2026-07-01").to_numpy()
        if dev
        else np.ones(len(f), bool)
    )
    stay = common(f, cal, joint["offset"])[4]
    unchanged = (f.rent == f.net).to_numpy(dtype=float)
    result["stable"] = {
        k: stats(prob[settle], unchanged[settle])
        for k, prob in (("base", stay), ("rule", (1 - weights) * stay + weights))
    }
    for key in ("rent", "net"):
        mask = settle if key == "net" else np.ones(len(f), bool)
        truth = f[key].to_numpy(dtype=float)
        d = truth[mask]
        summary = result[key] = {}
        forecasts = {}
        for name, m in (("base", original), ("rule", fitted), ("flat_three", other)):
            g = m.values(f, cal[key], key, truth).loc[mask].reset_index(drop=True)
            forecasts[name] = g
            summary[name] = dict(
                n=len(g),
                mdape=float(np.median(np.abs(g.mid / d - 1))),
                mae=float(np.mean(np.abs(g.mid - d))),
                cover80=float(np.mean((g.lo80 <= d) & (g.hi80 >= d))),
                width80=float(np.median(g.hi80 - g.lo80)),
                log_per_dollar=float(g.log_dollar_mass.mean()),
                total_log_probability=float(g.log_dollar_mass.sum()),
            )
        for other_name in ("base", "flat_three"):
            diff = (
                forecasts["rule"].log_dollar_mass
                - forecasts[other_name].log_dollar_mass
            )
            summary["gain_vs_" + other_name] = paired_interval(
                diff.to_numpy(), f.bid[mask]
            )
    return result


def develop(work: Path) -> dict:
    train = data(work, "fit")
    spec = fit(train)
    dev = data(work, "dev")
    cal, joint = base(work)
    scores = {}
    best = "off"
    for level in LEVELS:
        row = scores[level] = compare(dev, shares(dev, spec, level), cal, joint, True)
        if (
            row["rent"]["gain_vs_base"]["mean"] >= 0
            and row["net"]["gain_vs_base"]["mean"]
            > scores[best]["net"]["gain_vs_base"]["mean"]
        ):
            best = level
    y = dict(
        level=best, shares={k: spec[k] for k in LEVELS[1 : LEVELS.index(best) + 1]}
    )
    path = work / "one_year.json"
    dump(path, y)
    info = dict(
        n_train=len(train),
        latest_release=str((train.end_day.max() + pd.Timedelta(days=7)).date()),
        selected=best,
        base_shares={k: v for k, v in spec.items() if k != "building"},
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        validation=scores,
    )
    dump(work / "rule_fit.json", info)
    return info


def locked(work: Path) -> dict:
    result = load(HERE / "rule_fit.json")
    verify(work / "one_year.json", result["sha256"])
    spec = load(work / "one_year.json")
    if spec["level"] != result["selected"]:
        raise ValueError("Inconsistent procedure")
    return spec


def prepared(work: Path) -> pd.DataFrame:
    f = data(work, "test")
    model = locked(work)
    f["weight"] = shares(f, model["shares"], model["level"])
    return f


def test(work: Path) -> dict:
    f = prepared(work)
    cal, joint = base(work)
    cuts = {
        "all": np.ones(len(f), bool),
        "july_september": f.day.lt("2026-10-01"),
        "july_august": f.day.lt("2026-09-01"),
        "september": f.day.dt.month.eq(9),
        "fall": f.day.ge("2026-10-01"),
        "marked": f.marked,
        "other": ~f.marked,
        "grid": ~f.odd,
        "odd": f.odd,
    }
    result = {}
    for label, mask in cuts.items():
        g = f[mask].reset_index(drop=True)
        result[label] = compare(g, g.weight.to_numpy(), cal, joint)
    dump(work / "rule_test.json", result)
    f.to_parquet(work / "one_year.parquet", compression="zstd", index=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "test"])
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    if args.stage == "fit":
        print(develop(args.work)["selected"])
    else:
        print(test(args.work)["all"])
