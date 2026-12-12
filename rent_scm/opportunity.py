"""A return hurdle and a price mark for a fixed cohort of previously advertised apartments.

Both incidence endpoints have a denominator known at baseline. An additional
extrapolation to hypothetical offers for absent units is kept explicitly separate.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import t

from .evaluate import dump, load
from .incumbent import CAP
from .prepare import WORK
from .replicate import matches

WINDOWS = ((2023, 2024), (2024, 2025), (2024, 2026))
BASE = """lat lon beds baths sqft rooms floor floors built units transit kind elevator
          doorman laundry gym pool dish private_out ph described reno regulated
          month boro area log_volume""".split()
MARKS = ("high", "clipped", "unbounded", "opening")
R_FLOOR = 0.02


def cohort(db: duckdb.DuckDBPyConnection, start: int, end: int) -> pd.DataFrame:
    """Use the exact baseline and endpoints of the season-matched replication."""
    f = matches(db, start, end)
    x = db.execute(
        """
        with history as (
          select bid,ln(count(*)) as log_volume from p
          where described and year(day) between $start-2 and $start-1 group by 1
        )
        select uid,bid,lat,lon,baths,sqft,rooms,floor,floors,built,units,transit,
           kind,elevator,doorman,laundry,gym,pool,dish,private_out,ph,described,
           reno,regulated,month(day) as month,boro,log_volume,ln(net) as baseline
        from p join history using(bid)
        where year(day)=$start and month(day) between 7 and 10
        qualify row_number() over(partition by uid order by day,listing_id)=1
    """,
        dict(start=start),
    ).df()
    g = f.merge(x, on=["uid", "bid"], validate="1:1")
    if len(g) != len(f) or not g.returns.eq(g.net.notna().astype(int)).all():
        raise ValueError("Missing or ambiguous baseline")
    g["eligible"] = (g.exposed == 0) | (g.fees > 0)
    g["end"] = end
    return g.drop(columns=["uid", "fees", "gross"])


def folds(bid: pd.Series) -> np.ndarray:
    """Keep each building in one fold, independent of outcomes or ad counts."""
    keys = np.unique(bid)
    np.random.default_rng(879).shuffle(keys)
    return pd.Series(np.arange(len(keys)) % 5, index=keys).loc[bid].to_numpy()


def covariates(f: pd.DataFrame, prior: bool) -> pd.DataFrame:
    xs = f[BASE + (["baseline"] if prior else [])].copy()
    categories = ["kind", "doorman", "laundry", "boro", "area", "elevator", "month"]
    d = pd.get_dummies(xs, columns=categories, dummy_na=True, dtype=np.float32)
    if not np.isfinite(d[["beds", "baseline"] if prior else ["beds"]]).all().all():
        raise ValueError("Invalid baseline")
    return d.astype(np.float32)


def observed(f: pd.DataFrame) -> np.ndarray:
    """A nonreturn contributes zero to the totals of observed marks."""
    r = f.returns.to_numpy(dtype=float)
    g = f.net.fillna(0).to_numpy(dtype=float)
    first = f.y.fillna(0).to_numpy(dtype=float)
    return np.column_stack(
        [r, (g >= np.log1p(0.05) - 1e-12) * r, r * g.clip(-CAP, CAP), r * g, r * first]
    )


def learn(
    x: np.ndarray, y: np.ndarray, xt: np.ndarray, binary: bool, propensity: bool = False
) -> np.ndarray:
    if np.ptp(y) == 0:
        return np.full(len(xt), y[0])
    options = dict(
        objective="binary" if binary else "regression",
        min_data_in_leaf=min(100, max(25, len(x) // 40)),
        num_leaves=12 if propensity else 8,
        learning_rate=0.05,
        lambda_l2=5,
        max_bin=63,
        num_threads=4,
        deterministic=True,
        seed=208,
        verbosity=-1,
        force_col_wise=True,
    )
    model = lgb.train(
        options, lgb.Dataset(x, label=y), num_boost_round=105 if propensity else 60
    )
    return model.predict(xt, num_threads=4)


def crossfit(
    x: np.ndarray, z: np.ndarray, y: np.ndarray, fold: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate e(X), P(R|Z,X) and E[G|R=1,Z,X] outside each building's fold."""
    arms = np.empty((len(x), 2, y.shape[1]))
    e = np.empty(len(z))
    for k in range(5):
        test = fold == k
        train = ~test
        e[test] = learn(x[train], z[train], x[test], True, True)
        for a in (0, 1):
            sel = train & (z == a)
            arms[test, a, 0] = learn(x[sel], y[sel, 0], x[test], True)
            sel &= y[:, 0] > 0
            for j in range(1, y.shape[1]):
                arms[test, a, j] = learn(x[sel], y[sel, j], x[test], j == 1)
    if not np.isfinite(arms).all() or not ((e > 0) & (e < 1)).all():
        raise ValueError("Invalid nuisance predictions")
    return e, arms


def neff(w: np.ndarray) -> float:
    return float(w.sum() ** 2 / (w @ w))


def balance(x: pd.DataFrame, z: np.ndarray, e: np.ndarray) -> dict:
    """Standardize both sets of mean gaps by the same unweighted pooled spread."""
    d = x.copy()
    missing = d.isna()
    for name in missing.columns[missing.any()]:
        d[name + "_missing"] = missing[name].astype(float)
    d = d.fillna(d.median()).fillna(0).astype(float)
    v = (d[z == 0].var() + d[z == 1].var()) / 2
    keep = v > 1e-10
    d = d.loc[:, keep]
    sd = np.sqrt(v.loc[keep].to_numpy())
    info = {}
    for key, w in (("raw", np.ones(len(z))), ("overlap", np.abs(z - e))):
        means = [np.average(d[z == a], weights=w[z == a], axis=0) for a in (0, 1)]
        gaps = pd.Series(np.abs(means[1] - means[0]) / sd, index=d.columns)
        info[key] = dict(
            mean=float(gaps.mean()),
            over_tenth=int((gaps > 0.1).sum()),
            largest=gaps.nlargest(6).to_dict(),
            n=len(gaps),
            effective=[neff(w[z == a]) for a in (0, 1)],
        )
    return info


def cluster(scores: np.ndarray, group: pd.Series) -> dict:
    """scores are centered influence contributions for an average."""
    codes, names = pd.factorize(group)
    s = np.bincount(codes, weights=scores)
    m = len(names)
    se = float(np.linalg.norm(s) * np.sqrt(m / (m - 1)) / len(scores))
    return dict(groups=m, se=se, half=float(t.ppf(0.975, m - 1) * se))


def compare_means(
    num: np.ndarray, den: np.ndarray, area: pd.Series, bid: pd.Series
) -> dict:
    """Ratio of group-specific moment means with delta-method inference."""
    b = den.mean(axis=0)
    if np.any(b <= 0):
        raise ValueError("No overlap in this outcome")
    levels = num.mean(axis=0) / b
    score = (num - den * levels) / b
    gap = float(levels[1] - levels[0])
    result = dict(control=float(levels[0]), exposed=float(levels[1]), gap=gap)
    for name, key in (("area", area), ("building", bid)):
        obj = cluster(score[:, 1] - score[:, 0], key)
        half = obj.pop("half")
        result[name] = dict(lo=gap - half, hi=gap + half, **obj)
    return result


def moments(
    z: np.ndarray,
    y: np.ndarray,
    e: np.ndarray,
    models: np.ndarray,
    augmented: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Influence-adjusted totals under the overlap population.

    h=e(1-e). The base weight h+h'(Z-e) simplifies to (Z-e)^2.
    In each arm h times inverse treatment probability cancels to the other
    arm's probability. Only extrapolation to all listings needs 1/P(return).
    """
    h = (z - e) ** 2
    b = np.column_stack([(1 - z) * e, z * (1 - e)])
    q = models[:, :, 0]
    predicted = models.copy()
    predicted[:, :, 1:] *= q[:, :, None]
    w = np.repeat(h[:, None], 2, axis=1) if augmented else b
    totals = b[:, :, None] * y[:, None, :]
    if augmented:
        totals += (w - b)[:, :, None] * predicted
    # E[G | X, Z, R=1] projected to all baseline units, plus residuals
    # from observed returns alone. A floor guards extremely rare cells.
    g = models[:, :, 2]
    all_return = w * g + b * (y[:, None, 2] - y[:, None, 0] * g) / q.clip(R_FLOOR, 1)
    return w, totals, all_return


def estimate(
    f: pd.DataFrame, z: np.ndarray, y: np.ndarray, e: np.ndarray, models: np.ndarray
) -> dict:
    def summary(n, d):
        return compare_means(n, d, f.area, f.bid)

    result = {}
    for method in ("raw", "weighted", "augmented"):
        w, a, g = moments(
            z,
            y,
            e if method != "raw" else np.full(len(z), 0.5),
            models,
            method == "augmented",
        )
        r = a[:, :, 0]
        high = a[:, :, 1]
        table = {
            "return": summary(r, w),
            "below_5pct": summary(r - high, w),
            "at_least_5pct": summary(high, w),
        }
        for j, name in enumerate(MARKS[1:], start=2):
            table[name] = summary(a[:, :, j], r)
        table["share_high_among_returns"] = summary(high, r)
        if method == "augmented":
            table["all_return"] = summary(g, w)
            total = summary(a[:, :, 2], w)["gap"]
            absent = 2 - table["return"]["control"] - table["return"]["exposed"]
            table["selection"] = dict(
                absent_sum=absent,
                symmetric_null=-2 * table["all_return"]["gap"] / absent,
                capped_bounds=[total - absent * CAP, total + absent * CAP],
                floor=R_FLOOR,
                floor_by_arm=(models[:, :, 0] < R_FLOOR).sum(axis=0).tolist(),
            )
        result[method] = table
    return result


def design(f: pd.DataFrame, prior: bool) -> dict:
    x = covariates(f, prior)
    z = f.exposed.to_numpy(dtype=float)
    y = observed(f)
    e, models = crossfit(x.to_numpy(), z, y, folds(f.bid))
    obj = estimate(f, z, y, e, models)
    r = models[np.arange(len(f)), z.astype(int), 0]
    obj.update(
        baseline=len(f),
        returned=int(f.returns.sum()),
        buildings=int(f.bid.nunique()),
        areas=int(f.area.nunique()),
        by_arm=[int((z == a).sum()) for a in (0, 1)],
        calibration=dict(
            propensity_brier=float(np.mean((z - e) ** 2)),
            constant_propensity=float(np.var(z)),
            return_brier=float(np.mean((y[:, 0] - r) ** 2)),
            constant_return=float(np.var(y[:, 0])),
            predicted_return=float(r.mean()),
            observed_return=float(y[:, 0].mean()),
            prop_quantiles=np.quantile(e, [0.01, 0.05, 0.5, 0.95, 0.99]).tolist(),
        ),
        balance=balance(x, z, e),
    )
    return obj


def fit(panel: Path, out: Path) -> None:
    frames = pd.read_parquet(panel)
    results = {}
    for _, year in WINDOWS:
        g = frames[frames.end == year]
        for label, v in (("explicit", g[g.eligible]), ("broad", g)):
            for prior in (False, True):
                key = f"{label}_{year}" + ("_with_price" if prior else "")
                results[key] = design(v.reset_index(drop=True), prior)
                print(
                    key, len(v), results[key]["augmented"]["return"]["gap"], flush=True
                )
    dump(out / "opportunity.json", results)


def launch(work: Path, cloud: bool) -> None:
    with TemporaryDirectory(dir=work) as tmp:
        path = Path(tmp) / "opportunity.parquet"
        with duckdb.connect(
            config={
                "threads": 2,
                "memory_limit": "800MB",
                "temp_directory": str(Path(tmp) / "spill"),
            }
        ) as db:
            db.read_parquet(str(work / "panel.parquet")).create_view("p")
            frames = [cohort(db, a, b) for a, b in WINDOWS]
        pd.concat(frames, ignore_index=True).to_parquet(path, index=False)
        if cloud:
            from .remote import submit

            submit(work, work, path, "opportunity", None)
        else:
            fit(path, work)
    matched = load(work / "replication.json")
    for name, obj in load(work / "opportunity.json").items():
        key = name.removesuffix("_with_price").replace("broad", "main")
        if (
            obj["baseline"] != matched[key]["baseline"]
            or obj["returned"] != matched[key]["matched"]
        ):
            raise ValueError("Mismatched risk sets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--modal", action="store_true")
    args = parser.parse_args()
    launch(args.work, args.modal)
