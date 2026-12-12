"""A latent exact-dollar pricing rule mixed with the unconstrained two-price mechanism."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .distribution import P, group, quantile
from .guidelines import RATES, SCHEDULE, match
from .joint import Revision

LEVELS = ["off", "constant", "grid", "language", "building"]


def schedule(d: pd.DataFrame) -> np.ndarray:
    dates = pd.to_datetime(d.day)
    lookup = (dates.dt.year - dates.dt.month.lt(10).astype(int)).map(SCHEDULE)
    if lookup.isna().any():
        raise ValueError("No rate for that ad date")
    return lookup.to_numpy(dtype=float)


def share_keys(d: pd.DataFrame) -> dict:
    odd = (d.prev_gross % 5 != 0).astype(int).astype(str)
    tag = odd + "-" + d.marked.astype(int).astype(str)
    return dict(
        constant=pd.Series("all", index=d.index),
        grid=odd,
        language=tag,
        building=tag + "-" + d.bid.astype(str),
    )


def fit(d: pd.DataFrame) -> dict:
    """Pool excess matches in a hierarchy fixed before the May–June validation."""
    t = pd.to_datetime(d.day)
    end = pd.to_datetime(d.end_day)
    if not (
        (t.dt.month.isin([12, 1, 2, 3, 4, 5, 6]))
        & t.ge("2022-12-01")
        & t.lt("2025-07-01")
        & (end + pd.Timedelta(days=7)).lt("2025-10-01")
    ).all():
        raise ValueError("Use only the preregistered, released training cohorts")
    if not d.listing_id.is_unique or d.empty:
        raise ValueError("Need unique training ads")
    bp = schedule(d)
    hit = np.column_stack([match(d, r) for r in RATES])
    score = (hit * (np.where(np.array(RATES)[None, :] == bp[:, None], 1.0, -0.5))).sum(
        axis=1
    )
    score *= d.rent.eq(d.net).to_numpy()
    old = np.zeros(len(d))
    spec = {}
    for k, key in share_keys(d).items():
        pseudo = dict(constant=0, grid=40, language=40, building=8)[k]
        g = pd.DataFrame(dict(parent=old, outcome=score)).groupby(key.to_numpy())
        mean = g.parent.first() * pseudo + g.outcome.sum()
        spec[k] = (mean / (pseudo + g.size())).clip(0, 1).to_dict()
        old = key.map(spec[k]).to_numpy(dtype=float)
    return spec


def shares(d: pd.DataFrame, spec: dict, level: str) -> np.ndarray:
    if level not in LEVELS:
        raise ValueError("Unsupported calibration")
    p = np.zeros(len(d))
    if level == "off":
        return p
    for name, keys in share_keys(d).items():
        here = keys.map(spec[name]).to_numpy(dtype=float)
        p = np.where(np.isfinite(here), here, p)
        if name == level:
            break
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Invalid formula probability")
    return p


def rounding(earlier: np.ndarray, bp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Integrate a uniform rounding error of the prior price over the new dollar bins."""
    factor = 1.0 + np.asarray(bp, dtype=float) / 10000
    if (
        earlier.ndim != 1
        or not np.isfinite(earlier).all()
        or (earlier <= 1).any()
        or factor.shape not in ((), earlier.shape)
        or not ((factor >= 0.8) & (factor <= 1.2)).all()
    ):
        raise ValueError("Need positive prior asks and a supported one-year rate")
    mid = earlier * factor
    lo = (earlier - 0.5) * factor
    hi = (earlier + 0.5) * factor
    price = np.floor(mid + 0.5)[:, None] + np.array([-1, 0, 1])
    width = np.minimum(hi[:, None], price + 0.5) - np.maximum(lo[:, None], price - 0.5)
    mass = np.maximum(0.0, width) / (hi - lo)[:, None]
    np.testing.assert_allclose(mass.sum(axis=1), 1.0, atol=1e-10, rtol=0)
    return price, mass


def cdf(q: np.ndarray, z: np.ndarray) -> np.ndarray:
    left = (q[1] - q[0]) * P[0] / (P[1] - P[0])
    right = (q[-1] - q[-2]) * (1 - P[-1]) / (P[-1] - P[-2])
    return np.where(
        z < q[0],
        P[0] * np.exp(np.minimum(z - q[0], 0) / left),
        np.where(
            z > q[-1],
            1.0 - (1 - P[-1]) * np.exp(np.minimum(q[-1] - z, 0) / right),
            np.interp(z, q, P),
        ),
    )


def bin_probability(q: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Survival subtraction in the right tail avoids catastrophic cancellation."""
    if not (hi > lo).all():
        raise ValueError("Empty bin")
    return np.where(
        lo > q[len(q) // 2],
        cdf(-q[::-1], -lo) - cdf(-q[::-1], -hi),
        cdf(q, hi) - cdf(q, lo),
    )


@dataclass
class Spikes:
    weight: np.ndarray
    prices: np.ndarray
    mass: np.ndarray

    @classmethod
    def make(cls, d: pd.DataFrame, weight: np.ndarray, bp: np.ndarray):
        if weight.shape != (len(d),) or not ((weight >= 0) & (weight <= 1)).all():
            raise ValueError("Invalid shares")
        price, mass = rounding(d.prev_gross.to_numpy(dtype=float), bp)
        return cls(weight, price, mass)

    def values(
        self, f: pd.DataFrame, cal: dict, key: str, actual: np.ndarray | None = None
    ) -> pd.DataFrame:
        """Exact marginal mixture quantiles and, optionally, nearest-dollar log probabilities."""
        mu = f[key + "_mu"].to_numpy(dtype=float)
        scale = f[key + "_scale"].to_numpy(dtype=float)
        if (
            len(f) != len(self.weight)
            or not np.isfinite(mu).all()
            or not np.all(np.isfinite(scale) & (scale > 0))
        ):
            raise ValueError("Invalid predictive margins")
        which = group(f, cal)
        out = {k: np.full(len(f), np.nan) for k in ("lo80", "mid", "hi80")}
        if actual is not None:
            if actual.shape != mu.shape or not np.all(
                np.isfinite(actual) & (actual > 1)
            ):
                raise ValueError("Invalid target")
            out["log_dollar_mass"] = np.full(len(f), np.nan)
        for label in sorted(set(which)):
            q = np.asarray(cal[label]["q"])
            rows = which == label
            m, s = mu[rows], scale[rows]
            w = self.weight[rows]
            points = self.prices[rows]
            mass = self.mass[rows]
            knots = (np.log(points) - m[:, None]) / s[:, None]
            prefix = w[:, None] * np.cumsum(mass, axis=1)
            right = (1 - w[:, None]) * cdf(q, knots) + prefix
            left = right - w[:, None] * mass
            for name, prob in (("lo80", 0.1), ("mid", 0.5), ("hi80", 0.9)):
                i = (right < prob).sum(axis=1)
                ix = np.arange(len(i)), np.minimum(i, 2)
                in_jump = (i < 3) & (left[ix] <= prob)
                done = np.where(i == 0, 0, prefix[np.arange(len(i)), i - 1])
                p = (prob - done) / np.maximum(1.0 - w, 1e-15)
                continuous = np.exp(m + s * quantile(q, np.where(in_jump, 0.5, p)))
                out[name][rows] = np.where(in_jump, points[ix], continuous)
            if actual is not None:
                y = np.floor(actual[rows] + 0.5)
                lo = (np.log(y - 0.5) - m) / s
                hi = (np.log(y + 0.5) - m) / s
                base = bin_probability(q, lo, hi)
                atom = (mass * (points == y[:, None])).sum(axis=1)
                pmf = (1 - w) * base + w * atom
                if not ((pmf > 0) & (pmf <= 1 + 1e-12)).all():
                    raise ArithmeticError("Invalid probability of observed dollar bin")
                out["log_dollar_mass"][rows] = np.log(pmf)
        d = pd.DataFrame(out, index=f.index)
        if (
            not np.isfinite(d.to_numpy()).all()
            or not ((d.lo80 <= d.mid) & (d.mid <= d.hi80)).all()
        ):
            raise ArithmeticError("Invalid mixture forecasts")
        return d


def coupled(
    f: pd.DataFrame,
    cal: dict,
    joint: dict,
    weight: float,
    alt_bp: float,
    attribution: float,
    draws: int,
    seed: int = 2103,
) -> dict:
    """Draw a natural pair and its alternative under shared owner and rounding ranks."""
    if (
        len(f) != 1
        or not 0 <= weight <= 1
        or not 0 <= attribution <= 1
        or not -2000 <= alt_bp <= 2000
        or not 100 <= draws <= 500000
    ):
        raise ValueError(
            "One eligible ad, valid probability and rate, and 100 to 500,000 draws required"
        )
    rng = np.random.default_rng(seed)
    base = Revision.from_row(f, cal, joint)
    a, b = (np.exp(v) for v in base.sample(rng, draws))
    uses = rng.random(draws) < weight
    responds = uses & (rng.random(draws) < attribution)
    prior = f.prev_gross.iloc[0] + rng.random(draws) - 0.5
    current = schedule(f)[0]
    price = np.floor(prior * (1 + current / 10000) + 0.5)
    observed = np.where(uses, price, b)
    scenario = np.where(
        responds, np.floor(prior * (1 + alt_bp / 10000) + 0.5), observed
    )
    change = scenario - observed
    return dict(
        weight=weight,
        attribution=attribution,
        draws=draws,
        base_bp=float(current),
        new_bp=alt_bp,
        opening=np.where(uses, price, a),
        alternative_opening=np.where(uses, price, a) + change,
        net=observed,
        alternative_net=scenario,
        difference=change,
    )
