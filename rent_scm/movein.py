"""Annual rate matches by advertised availability around October. No actual lease dates observed."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd

from .evaluate import dump, load
from .grid_fit import forecast, frozen, metrics
from .guidelines import SCHEDULE, match
from .incremental import interval
from .prepare import ROOT, SNAPSHOT, WORK, manifest, verify
from .rule_fit import base, locked
from .sticker import likelihood

HERE = Path(__file__).with_name("results")


def extract(work: Path, root: Path) -> dict:
    src = manifest(root, SNAPSHOT)["records"]
    verify(root / src["path"], src["sha256"])
    dest = work / "prices" / "dates.parquet"
    dest.parent.mkdir(exist_ok=True)
    with (
        TemporaryDirectory(dir=work) as tmp,
        duckdb.connect(
            config={
                "memory_limit": "950MB",
                "threads": 1,
                "preserve_insertion_order": False,
                "temp_directory": tmp,
            }
        ) as db,
    ):
        db.read_parquet(str(root / src["path"])).create_view("records")
        db.execute(
            """copy (
          with first as (
            select listing_id::bigint listing_id, collected_at, response_id,
                   try_cast(raw_listing_json->>'$.availableAt' as date) as offered
            from records where listing_type='rental'
          )
          select listing_id,offered, to_timestamp(collected_at)::date as captured from first
          qualify row_number() over(partition by listing_id order by collected_at,response_id)=1
          order by listing_id
        ) to ? (format parquet, compression zstd)""",
            [str(dest)],
        )
        n, unique, parsed = (
            db.read_parquet(str(dest))
            .aggregate("count(*),count(distinct listing_id),count(offered)")
            .fetchone()
        )
    if n != unique or not parsed:
        raise ValueError("Ambiguous dates")
    audit = dict(
        n=n, parsed=parsed, sha256=hashlib.sha256(dest.read_bytes()).hexdigest()
    )
    dump(work / "movein_sample.json", audit)
    return audit


def data(work: Path) -> pd.DataFrame:
    file = work / "prices" / "dates.parquet"
    verify(file, load(HERE / "movein_sample.json")["sha256"])
    with duckdb.connect(config={"memory_limit": "480MB", "threads": 1}) as db:
        db.read_parquet(str(file)).create_view("dates")
        db.read_parquet(str(work / "guidelines.parquet")).create_view("d")
        f = db.sql("""select d.*,dates.offered,dates.captured as observed_on
                 from d left join dates using(listing_id)
                 where day>='2023-01-01' order by day,listing_id""").df()
    return asof(f)


def asof(f: pd.DataFrame) -> pd.DataFrame:
    d = f.copy()
    delay = (pd.to_datetime(d.offered) - pd.to_datetime(d.day)).dt.days
    d["plausible"] = delay.between(0, 90)
    d["starts"] = d.offered.where(d.plausible, d.day)
    return d


def window(f: pd.DataFrame, years: tuple, fake: bool) -> pd.DataFrame:
    months = [7, 8] if fake else [8, 9]
    d = f[f.day.dt.month.isin(months) & f.day.dt.year.isin(years) & f.plausible].copy()
    if fake:
        d = d[d.starts.dt.month < 10].copy()
    d["new"] = (d.starts.dt.month >= months[-1] + 1).astype(int)
    d["week"] = d.day.dt.to_period("W").astype(str)
    period = d.day.dt.year
    for name, year in (("earlier", period - 1), ("later", period)):
        hits = np.zeros(len(d), dtype=float)
        for y in year.unique():
            ix = year == y
            hits[ix] = match(d[ix], SCHEDULE[y])
        d["match_" + name] = hits
    d["score"] = (d.match_later - d.match_earlier) / 2
    d["growth"] = np.log(d.rent / d.prev_gross)
    if (d.match_later + d.match_earlier > 1).any():
        raise ArithmeticError("Overlapping match windows")
    return d.reset_index(drop=True)


def components(d: pd.DataFrame, metric: str) -> tuple[float, np.ndarray] | None:
    """Overlap within week. Conditional on cell sizes, the sum of the influence rows is zero."""
    mean = d.groupby("week").new.transform("mean")
    if not ((mean > 0) & (mean < 1)).all() or d.empty:
        return None
    z = d.new - mean
    w = z / (z @ z)
    centered = d[metric] - d.groupby(["week", "new"])[metric].transform("mean")
    return float(w @ d[metric]), (w * centered).to_numpy()


def comparison(d: pd.DataFrame, flag: pd.Series, control: pd.Series) -> dict:
    if (flag & control).any():
        raise ValueError("Overlapping price groups")
    ans = {}
    eligible = []
    for name, mask in (("exposed", flag), ("control", control)):
        a = d[mask]
        m = a.groupby("week").new.transform("mean")
        a = a[(m > 0) & (m < 1)]
        detail = ans[name] = dict(
            n=int(mask.sum()),
            matched=len(a),
            weeks=int(a.week.nunique()),
            buildings=int(a.bid.nunique()),
            areas=int(a.area.nunique()),
            timely=int((a.observed_on <= a.day).sum()),
            cells={},
        )
        for available, g in a.groupby("new"):
            detail["cells"]["after" if available else "before"] = dict(
                n=len(g), old=int(g.match_earlier.sum()), new=int(g.match_later.sum())
            )
        eligible.append(a)
    combined = pd.concat(eligible, ignore_index=True)
    if any(a.area.nunique() < 2 or a.bid.nunique() < 2 for a in eligible):
        return ans
    for key in ("score", "growth"):
        parts = []
        for name, a in zip(("exposed", "control"), eligible, strict=True):
            point, v = components(a, key)
            ans[name][key] = interval(point + len(a) * v, a)
            parts.append((point, v))
        (x, u), (y, v) = parts
        ans[key] = interval(x - y + len(combined) * np.r_[u, -v], combined)
    return ans


def price_diagnostics(work: Path, d: pd.DataFrame) -> dict:
    path = work / "prices" / "replay.parquet"
    verify(path, load(HERE / "grid_test.json")["sha256"])
    x = pd.read_parquet(path)
    a = d[d.day.between("2026-08-01", "2026-09-30") & (d.starts >= "2026-10-01")]
    f = a.merge(
        x[
            [
                "listing_id",
                "beds",
                "gap",
                "property_n3650",
                "rent_mu",
                "rent_scale",
                "net_mu",
                "net_scale",
                "p_change",
                "prior_gap",
                "annual",
            ]
        ],
        on="listing_id",
        validate="1:1",
    )
    if len(a) != len(f) or not f.annual.all():
        raise ValueError("Broken annual linkage")
    cal, _ = base(work)
    model, rule = frozen(work), locked(work)
    alt = f.assign(day=f.starts)
    ans = dict(rows=len(f), available_by_open=int((f.observed_on <= f.day).sum()))
    for k in ("rent", "net"):
        c = likelihood(f, cal, k)
        p = forecast(f, cal, k, model, rule, c)
        q = forecast(alt, cal, k, model, rule, c)
        ans[k] = dict(
            original=metrics(f, k, p),
            advertised=metrics(f, k, q),
            gain=interval((q.logpmf - p.logpmf).to_numpy(), f),
        )
    return ans


def diagnose(work: Path) -> dict:
    d = data(work)
    result = dict(
        n=len(d),
        plausible=int(d.plausible.sum()),
        at_opening=int((d.observed_on <= d.day).sum()),
    )
    for name, years in (("rotations", (2023, 2024, 2025)), ("freeze", (2026,))):
        for fake in (False, True):
            a = window(d, years, fake)
            result[name + ("_placebo" if fake else "")] = dict(
                price_grid=comparison(a, a.odd, ~a.odd),
                language=comparison(a, a.marked, a.comparison),
            )
    result["forecast"] = price_diagnostics(work, d)
    dump(work / "movein.json", result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["extract", "diagnose"])
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args()
    if args.stage == "extract":
        print(extract(args.work, args.root))
    else:
        print(diagnose(args.work)["forecast"])
