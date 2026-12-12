"""Lagged concession histories, rational effective rent arithmetic and the natural package law."""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from .ending import provenance
from .prepare import ROOT, SNAPSHOT, manifest, verify

# Fractions waived. Pool term combinations that give the same fraction.
RATIOS = [
    (0, 1),
    (1, 12),
    (1, 13),
    (1, 7),
    (1, 24),
    (1, 8),
    (1, 9),
    (1, 6),
    (1, 18),
    (1, 14),
    (1, 16),
    (1, 15),
    (2, 15),
    (3, 26),
    (2, 13),
    (1, 26),
    (3, 28),
    (1, 5),
    (3, 32),
    (1, 10),
    (5, 36),
    (1, 20),
    (1, 30),
    (1, 4),
]
WAIVED, TERM = np.array(RATIOS, dtype=np.int64).T
PAID = TERM - WAIVED
FRACTION = WAIVED / TERM
LOG_COST = np.log(TERM / PAID)
COUNT = len(RATIOS)
WINDOWS = (180, 730)
COLS = [f"contracts_{w}_{i}" for w in WINDOWS for i in range(COUNT)]


def effective(gross: np.ndarray, package: np.ndarray) -> np.ndarray:
    """Integer gross dollars to net cents, with exact half-up ties."""
    a = np.asarray(gross)
    if (a < 1).any() or not np.isfinite(a).all() or (np.floor(a) != a).any():
        raise ValueError("Gross prices must be positive integer dollars")
    return (
        (a.astype(np.int64) * 200 * PAID[package] + TERM[package])
        // (2 * TERM[package])
    ) / 100.0


def gross_ceiling(y: np.ndarray) -> np.ndarray:
    """Greatest integer gross by type giving at most y whole dollars after BOTH roundings."""
    return ((200 * y[..., None] + 99) * TERM - 1) // (200 * PAID)


def package(net: np.ndarray, gross: np.ndarray) -> np.ndarray:
    if not ((net > 0) & (net <= gross) & np.isfinite(gross)).all():
        raise ValueError("Inconsistent net and gross values")
    out = np.zeros(len(net), dtype=int)
    j = net < gross
    reduction = 1 - net[j] / gross[j]
    out[j] = np.abs(reduction[:, None] - FRACTION[None, 1:]).argmin(axis=1) + 1
    return out


def histories(past: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """Release clocks count net prices only after end plus seven days."""
    groups, _ = pd.factorize(pd.concat((past.bid, f.bid), ignore_index=True))
    days = pd.to_datetime(pd.concat([past.released, f.day], ignore_index=True))
    t = (days - pd.Timestamp("2000-01-01")).dt.days.to_numpy()
    if not np.all((t > 730) & (t < 65536)) or np.any(groups < 0):
        raise ValueError("Unknown release dates or building")
    key = groups.astype(np.int64) * 65536 + t
    prior, stop = key[: len(past)], key[len(past) :]
    labels = package(past.net.to_numpy(), past.gross.to_numpy())
    result = {}
    for j in range(COUNT):
        occurred = np.sort(prior[labels == j])
        last = np.searchsorted(occurred, stop)
        for w in WINDOWS:
            result[f"contracts_{w}_{j}"] = (
                last - np.searchsorted(occurred, stop - w)
            ).astype(np.int32)
    return pd.DataFrame(result, index=f.index)[COLS]


def archive(work: Path, start: pd.Timestamp, stop: pd.Timestamp) -> pd.DataFrame:
    provenance(work)
    with duckdb.connect(config={"threads": 1, "memory_limit": "420MB"}) as db:
        db.read_parquet(str(work / "panel.parquet")).create_view("p")
        return db.execute(
            """select bid,net,gross,end_day+7 as released from p
            where end_day+7 >= ?::date-730 and end_day+7 < ?""",
            [start, stop],
        ).df()


def attach(work: Path, f: pd.DataFrame, root: Path = ROOT) -> pd.DataFrame:
    past = archive(work, f.day.min(), f.day.max())
    hist = histories(past, f)
    src = manifest(root, SNAPSHOT)["rows"]
    verify(root / src["path"], src["sha256"])
    with duckdb.connect(config={"threads": 1, "memory_limit": "420MB"}) as db:
        db.read_parquet(str(root / src["path"])).create_view("p")
        db.register("target", f[["listing_id"]])
        labels = db.sql("""select p.listing_id::bigint listing_id,p.latest_gross as gross,p.months_free,p.lease_term
             from p semi join target using(listing_id)""").df()
    out = pd.concat([f, hist], axis=1).merge(labels, on="listing_id", validate="1:1")
    if not out.listing_id.equals(f.listing_id) or out.gross.isna().any():
        raise ValueError("Incomplete contract observations")
    return out


def snapshot(work: Path, date: str) -> Path:
    day = pd.Timestamp(date)
    past = archive(work, day, day)
    f = pd.DataFrame({"bid": np.sort(past.bid.unique()), "day": day})
    v = histories(past, f)
    if v.to_numpy()[:, COUNT:].sum() != len(past):
        raise ValueError("Incorrect contract snapshot")
    dest = work / "prices" / "contracts.parquet"
    pd.concat([f[["bid"]], v], axis=1).to_parquet(dest, compression="zstd", index=False)
    return dest


def design(f: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    v = f[COLS].to_numpy(dtype=float).reshape(len(f), 2, COUNT)
    if np.any(v < 0) or not np.isfinite(v).all():
        raise ValueError("Invalid history")
    features = [
        np.ones(len(f)),
        f.boro.eq("manhattan"),
        f.boro.eq("queens"),
        np.log1p(f.property_n3650) / 4,
        np.minimum(f.beds, 4) / 2,
        f.gap.notna(),
        f.rent_mu - np.log(3500.0),
        np.log(f.net_scale / 0.08),
        (f.rent_mu - f.net_mu) * 20,
        np.log(f.net_scale / f.rent_scale) * 2,
        logit(f.p_change.clip(0.005, 0.995)),
    ]
    for a in (v[:, 0], v[:, 1], v[:, 1] - v[:, 0]):
        n = a.sum(axis=1)
        c = n - a[:, 0]
        features.extend(
            [
                np.log1p(n),
                np.log1p(c),
                np.log1p(a[:, 0]),
                (c > 0).astype(float),
                3 * c / (n + 1),
                logit((c + 0.5) / (n + 2.5)),
            ]
        )
    x = np.column_stack(features).astype(float).clip(-6, 6)
    if not np.isfinite(x).all():
        raise ValueError("Need finite discount predictors")
    # Recent releases get four times the weight of 181–730 day history.
    return x, v[:, 0, 1:] * 0.75 + v[:, 1, 1:] * 0.25


def fit(f: pd.DataFrame) -> dict:
    if (
        not f.day.between("2026-03-01", "2026-04-30").all()
        or not (f.end_day + pd.Timedelta(days=7) < "2026-05-27").all()
    ):
        raise ValueError("Wrong package training window")
    x, _ = design(f)
    y = package(f.net.to_numpy(), f.gross.to_numpy())
    target = (y > 0).astype(float)
    prior = np.bincount(y, minlength=COUNT)[1:] + 0.5

    def loss(b):
        z = x @ b
        return float((np.logaddexp(0.0, z) - target * z).sum() + b @ b), x.T @ (
            expit(z) - target
        ) + 2 * b

    fit = minimize(
        loss,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 2e-15, "maxiter": 1400, "maxcor": 32},
    )
    gap = float(fit.jac @ fit.jac) / (4 * len(f))
    if not fit.success or gap > 1e-8:
        raise ArithmeticError(f"Discount fit incomplete {gap}")
    return dict(
        ratios=RATIOS,
        theta=fit.x.tolist(),
        prior=(prior / prior.sum()).tolist(),
        training_rate=float(target.mean()),
        n=len(f),
        iterations=int(fit.nit),
        gap=gap,
    )


def probabilities(f: pd.DataFrame, spec: dict, market: np.ndarray) -> np.ndarray:
    """Natural package shares given that the latent branch can carry a discount."""
    if list(map(tuple, spec["ratios"])) != RATIOS or market.shape != (len(f),):
        raise ValueError("Incorrect contract dictionary")
    x, counts = design(f)
    amount = counts + 1.5 * np.asarray(spec["prior"])
    # Propensity is learned across all ads. Special rules cannot give discounts.
    # At most 99.5% conditional to retain support on the no-discount branch.
    prob = np.minimum(
        0.995, expit(x @ np.asarray(spec["theta"])) / np.maximum(market, 1e-12)
    )
    return np.column_stack(
        [1 - prob, prob[:, None] * amount / amount.sum(axis=1)[:, None]]
    )
