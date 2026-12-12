"""Estimate retrospective incremental opening-price policies on the three-borough replay."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from .chain import PRICE
from .distribution import group, quantile
from .evaluate import dump, load
from .history import physical
from .incremental import analyze
from .prepare import WORK, verify
from .transition import STATIC

HERE = Path(__file__).with_name("results")
START = "2026-07-01"
END = "2026-11-01"
PLACEBOS = ["prior_days", "prior_revision"]
FOLDS = 5


def history(db: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Earlier released same-apartment observations. No target-date lifecycle fields."""
    return db.sql("""
        with eligible as (
            select b.listing_id,b.day,p.listing_id as earlier,p.day as prior_day,
              p.end_day as prior_end,
              ln(1+(p.end_day-p.day)) as prior_days,ln(p.net/p.rent) as prior_revision
            from subjects b join panel p using(uid,bid)
            where p.day between b.day::date-1826 and b.day::date-1 and p.end_day+7<b.day
              and b.beds=p.beds and b.baths=p.baths
              and (b.sqft is null or p.sqft is null or
                abs(ln(nullif(p.sqft,0)/nullif(b.sqft,0)))<.1)
        )
        select * from eligible qualify row_number() over (
           partition by listing_id order by prior_day desc,earlier desc)=1
        order by listing_id
    """).df()


def panel(work: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    spec = load(HERE / "numerical.json")
    for member in ("index/sequential.parquet", "entry/predictions.parquet"):
        verify(work / member, spec["hashes"][member])
    for member, digest in load(HERE / "arrival_plan.json")["history_sha256"].items():
        verify(work / member, digest)
    verify(
        work / "blend" / "calibration.json",
        load(HERE / "blend_fit.json")["hashes"]["blend"]["calibration.json"],
    )
    with (
        TemporaryDirectory(dir=work) as tmp,
        duckdb.connect(
            config={
                "memory_limit": "600MB",
                "threads": 2,
                "temp_directory": tmp,
                "preserve_insertion_order": False,
            }
        ) as db,
    ):
        for key, name in (
            ("panel", "panel"),
            ("entry/predictions", "labels"),
            ("index/sequential", "context"),
            ("interior", "spaces"),
            ("parcel", "lots"),
        ):
            db.read_parquet(str(work / (key + ".parquet"))).create_view(name)
        db.execute(
            """create temp table subjects as
            select * from context where day>=? and day<?""",
            [START, END],
        )
        previous = history(db)
        d = db.sql("""select c.*,p.area,y.rent,y.gross,y.net,y.p0,y.exit28 from subjects c
              join labels y using(listing_id,bid,day) join panel p using(listing_id,uid,bid,day)
              order by c.listing_id""").df()
        raw = db.sql("""select p.* from panel p semi join subjects s using(listing_id)
              order by p.listing_id""").df()
        attributes = db.sql("""select s.listing_id,i.* exclude(listing_id),l.* exclude(bid)
              from subjects s join spaces i using(listing_id) join lots l using(bid)
              order by s.listing_id""").df()
    if (
        len(d) != spec["context"]["n"]
        or not d.listing_id.is_unique
        or not d.listing_id.equals(raw.listing_id)
        or not d.listing_id.equals(attributes.listing_id)
    ):
        raise ValueError("Unmatched study population")
    if d.area.isna().any() or not d.day.between(START, END, inclusive="left").all():
        raise ValueError("Unexpected date or area")
    if (previous.prior_end + pd.Timedelta(days=7) >= previous.day).any():
        raise ValueError("Unreleased negative control outcome")
    d = d.merge(
        previous[["listing_id", *PLACEBOS]], on="listing_id", how="left", validate="1:1"
    )
    cal = load(work / "blend" / "calibration.json")["rent"]
    q = {k: float(quantile(np.asarray(v["q"]), 0.5)) for k, v in cal.items()}
    d["benchmark"] = d.rent_mu + d.rent_scale * pd.Series(group(d, cal)).map(q)
    if d.benchmark.isna().any():
        raise ValueError("Missing opening reference")
    x = d[[*STATIC, *PRICE, "benchmark"]].copy()
    x["date"] = (d.day - pd.Timestamp(START)).dt.days
    measures = physical(raw, True)
    extra = pd.DataFrame({k: a for k, a in measures.items() if k not in x})
    x = pd.concat([x, extra, attributes.drop(columns=["listing_id"])], axis=1).astype(
        np.float32
    )
    if x.columns.duplicated().any() or np.isinf(x.to_numpy()).any():
        raise ValueError("Invalid adjustment matrix")
    return d, x


def outcomes(f: pd.DataFrame, controls: bool = False) -> pd.DataFrame:
    if (
        f[["gross", "net", "rent"]].isna().any().any()
        or not (f[["gross", "net", "rent"]] > 0).all().all()
        or (f.gross < f.net).any()
        or f.loc[f.p0.notna(), "exit28"].isna().any()
    ):
        raise ValueError("Incomplete observed asks and exits")
    a = np.log(f.rent.to_numpy(dtype=float)) - f.benchmark
    z = a > 0
    out = pd.DataFrame(
        dict(
            above=z.astype(float),
            opening=a,
            gross_revision=np.log(f.gross / f.rent),
            discount=np.log(f.net / f.gross),
            entered=f.p0.notna().astype(float),
            exit_by_28=(f.p0.notna() & f.exit28.fillna(False).astype(bool)).astype(
                float
            ),
            concession=(f.net < f.gross).astype(float),
        )
    )
    if controls:
        out[PLACEBOS] = f[PLACEBOS]
    if not np.isfinite(out.to_numpy()).all():
        raise ValueError("Nonfinite data")
    return out


def folds(keys: pd.Series, n: int = FOLDS) -> np.ndarray:
    if keys.isna().any() or keys.nunique() < n or n < 2:
        raise ValueError("Need at least one complete group per fold")
    ids, unique = pd.factorize(keys, sort=True)
    return np.random.default_rng(17764).permutation(len(unique))[ids] % n


def predict(
    train: pd.DataFrame, y: np.ndarray, test: pd.DataFrame, binary: bool
) -> np.ndarray:
    if not len(y):
        raise ValueError("A fold lacks a treatment group")
    if np.all(y == y[0]):
        return np.full(len(test), y[0])
    model = lgb.train(
        dict(
            objective="binary" if binary else "regression",
            num_leaves=15,
            learning_rate=0.06,
            min_data_in_leaf=125,
            max_bin=63,
            lambda_l2=10.0,
            feature_fraction=0.8,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
            seed=457,
            num_threads=2,
        ),
        lgb.Dataset(train, label=y),
        num_boost_round=85,
    )
    return model.predict(test, num_threads=2, validate_features=True)


def crossfit(
    x: pd.DataFrame, y: pd.DataFrame, ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """No building (or area in the alternate fit) provides its own nuisance targets."""
    if (
        len(x) != len(y)
        or len(ids) != len(y)
        or not x.index.equals(y.index)
        or len(np.unique(ids)) < 2
    ):
        raise ValueError("Need aligned folds")
    z = y.above.to_numpy()
    p = np.full(len(z), np.nan)
    raw = y.to_numpy(dtype=float)
    responses = [np.full_like(raw, np.nan), np.full_like(raw, np.nan)]
    for j in np.unique(ids):
        train = ids != j
        test = x.loc[~train]
        p[~train] = predict(x.loc[train], z[train], test, True)
        for side, means in enumerate(responses):
            fit = train & (z == side)
            data = x.loc[fit]
            for k, name in enumerate(y.columns):
                if name == "above":
                    means[~train, k] = side
                    continue
                means[~train, k] = predict(
                    data,
                    raw[fit, k],
                    test,
                    name in ("entered", "exit_by_28", "concession"),
                )
    return p, *responses


def evaluate(
    f: pd.DataFrame,
    x: pd.DataFrame,
    grouping: str = "bid",
    placebos: bool = False,
    cache: Path | None = None,
) -> dict:
    ids = folds(f[grouping])
    y = outcomes(f, placebos)
    p, a, b = crossfit(x, y, ids)
    components = ["opening", "gross_revision", "discount"]
    y["net"] = y[components].sum(axis=1)

    def complete(raw):
        return np.column_stack(
            [raw, raw[:, [y.columns.get_loc(k) for k in components]].sum(axis=1)]
        )

    a, b = complete(a), complete(b)
    z = y.above.to_numpy()
    r, diff = analyze(f, z, p, y, a, b)
    r.update(covariates=list(x), folds=np.bincount(ids).tolist(), grouping=grouping)
    r["balance"] = balance(x, z, p)
    if cache:
        packet = f[["listing_id", "bid", "area", "boro", "day", "benchmark"]].copy()
        packet["p_above"] = p
        packet["fold"] = ids
        packet = pd.concat(
            [
                packet,
                y,
                pd.DataFrame(a, columns=y.columns).add_prefix("m0_"),
                pd.DataFrame(b, columns=y.columns).add_prefix("m1_"),
                diff.add_prefix("score_"),
            ],
            axis=1,
        )
        packet.to_parquet(cache, compression="zstd", index=False)
        r["by_boro"] = {}
        for key in sorted(f.boro.unique()):
            mask = f.boro.eq(key).to_numpy()
            r["by_boro"][key] = summarize(
                f[mask].reset_index(drop=True),
                y[mask].reset_index(drop=True),
                p[mask],
                a[mask],
                b[mask],
            )
        early = f.day.lt("2026-10-01").to_numpy()
        r["july_september"] = summarize(
            f[early].reset_index(drop=True),
            y[early].reset_index(drop=True),
            p[early],
            a[early],
            b[early],
        )
    return r


def summarize(f, y, p, a, b):
    table, _ = analyze(f, y.above.to_numpy(), p, y, a, b)
    return table


def balance(x: pd.DataFrame, z: np.ndarray, p: np.ndarray) -> dict:
    """Standardize differences in weighted means by the natural standard deviation."""
    raw = np.where(z == 1, 1 / z.sum(), -1 / (1 - z).sum())
    u = (1 + z) / (1 + p)
    v = (1 - 0.5 * z) / (1 - 0.5 * p)
    diff = u / u.sum() - v / v.sum()
    stats = {}
    for key in x:
        values = x[key].to_numpy(dtype=float, copy=True)
        missing = np.isnan(values)
        if missing.all():
            continue
        if missing.any():
            values[missing] = np.nanmean(values)
        for name, a in ((key, values), (key + "_missing", missing)):
            sd = a.std()
            if sd > 1e-10:
                stats[name] = (
                    float(np.abs(raw @ a) / sd),
                    float(np.abs(diff @ a) / sd),
                )
    return dict(
        tested=len(stats),
        mean_absolute=np.asarray(list(stats.values())).mean(axis=0).tolist(),
        maximum_absolute=np.asarray(list(stats.values())).max(axis=0).tolist(),
        worst=dict(sorted(stats.items(), key=lambda v: -v[1][1])[:8]),
    )


def run(work: Path, variant: str) -> dict:
    d, x = panel(work)
    if variant == "sparse":
        x = x[
            [
                "benchmark",
                "beds",
                "baths",
                "floor",
                "sqft",
                "lat",
                "lon",
                "units",
                "built",
                "month",
                "manhattan",
                "brooklyn",
                "gap",
                "property_n3650",
            ]
        ]
    prior = variant in ("previous", "adjusted")
    if prior:
        mask = d[PLACEBOS].notna().all(axis=1)
        d = d[mask].reset_index(drop=True)
        x = (
            x[mask]
            .reset_index(drop=True)
            .drop(columns=["apt_last_discount", "adj_unit", "adj_sum"])
        )
        if variant == "adjusted":
            x[PLACEBOS] = d[PLACEBOS]
    grouping = "area" if variant == "area" else "bid"
    print(
        "Policy assessment", variant, len(d), "ads", x.shape[1], "controls", flush=True
    )
    cache = work / "policy_scores.parquet" if variant == "main" else None
    result = evaluate(d, x, grouping, variant == "previous", cache)
    dump(work / ("policy_" + variant + ".json"), result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "variant", choices=["main", "sparse", "area", "previous", "adjusted"]
    )
    ap.add_argument("--work", type=Path, default=WORK)
    args = ap.parse_args()
    print(run(args.work, args.variant)["estimates"]["pass_through"])
