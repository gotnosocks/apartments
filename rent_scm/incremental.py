"""Incremental stochastic policies for the opening price, including a bias calculation.

The policies redraw an opening from its natural within-side distribution.
The conditional probability of drawing from above the frozen median has
its odds multiplied by d. See Kennedy, https://arxiv.org/abs/1704.00211.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import t


@dataclass(frozen=True)
class Policy:
    probability: np.ndarray
    weight: np.ndarray
    plugin: np.ndarray
    score: np.ndarray


def policy(
    z: np.ndarray,
    p: np.ndarray,
    y: np.ndarray,
    m0: np.ndarray,
    m1: np.ndarray,
    d: float,
) -> Policy:
    """Efficient score for a policy that depends on the natural propensity.

    The intervention mean at a given X is E[d^Z Y | X] / E[d^Z | X].
    Differentiating a conditional ratio handles the dependence on p(X).
    Means for output columns of Y are estimated out of fold.
    """
    if (
        not np.isfinite(d)
        or d <= 0
        or p.ndim != 1
        or z.shape != p.shape
        or y.ndim != 2
        or y.shape != m0.shape
        or y.shape != m1.shape
        or not len(y)
        or len(z) != len(y)
        or not np.isin(z, [0, 1]).all()
        or not ((p >= 0) & (p <= 1)).all()
        or not all(np.isfinite(x).all() for x in (y, m0, m1))
    ):
        raise ValueError(
            "Expected finite aligned measurements, binary sides, propensities and positive odds"
        )
    denominator = 1 - p + d * p
    q = shifted(d, p)
    ratio = np.where(z == 1, d, 1.0) / denominator
    average = m0 + q[:, None] * (m1 - m0)
    psi = average + ratio[:, None] * (y - average)
    return Policy(q, ratio, average, psi)


def influence_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Mean is the ratio of means. Centered values give its linearization."""
    denominator = b.mean()
    if not np.isfinite(denominator) or abs(denominator) < 1e-8:
        raise ValueError("The policy contrast is too small to form a ratio")
    r = a.mean() / denominator
    return r + (a - r * b) / denominator


def cluster(v: np.ndarray, groups: pd.Series, level: float = 0.95) -> dict:
    """Clustered standard errors at a fixed fitted policy and set of controls."""
    codes, names = pd.factorize(groups)
    g = len(names)
    if len(v) != len(codes) or g < 2 or (codes < 0).any() or not np.isfinite(v).all():
        raise ValueError("Need at least two known clusters")
    center = v.mean()
    residual = np.bincount(codes, weights=v - center)
    se = float(np.sqrt(g / (g - 1) * (residual @ residual)) / len(v))
    half = se * t.ppf(0.5 + level / 2, g - 1)
    return dict(clusters=g, se=se, lo=float(center - half), hi=float(center + half))


def interval(score: np.ndarray, f: pd.DataFrame, level: float = 0.95) -> dict:
    return dict(
        mean=float(score.mean()),
        building=cluster(score, f.bid, level),
        area=cluster(score, f.area, level),
    )


def analyze(
    f: pd.DataFrame,
    z: np.ndarray,
    p: np.ndarray,
    outs: pd.DataFrame,
    m0: np.ndarray,
    m1: np.ndarray,
    high: float = 2.0,
    low: float = 0.5,
) -> tuple[dict, pd.DataFrame]:
    """Compare the policies on identical ads, prior to any subsequent history updates."""
    y = outs.to_numpy(dtype=float)
    up = policy(z, p, y, m0, m1, high)
    down = policy(z, p, y, m0, m1, low)
    diff = pd.DataFrame(up.score - down.score, columns=outs.columns)
    if not np.isfinite(diff.to_numpy()).all():
        raise ValueError("Nonfinite influence values")
    if "above" not in outs or not np.array_equal(z, outs.above):
        raise ValueError("Include the above-median indicator as its own outcome")
    if not np.allclose(
        diff.above,
        up.probability
        - down.probability
        + (high / (1 + (high - 1) * p) ** 2 - low / (1 + (low - 1) * p) ** 2) * (z - p),
    ):
        raise ValueError("Use exact treatment means 0 and 1 in their respective arms")

    def row(values):
        return interval(values, f)

    results = {}
    for j, key in enumerate(outs.columns):
        score = diff[key].to_numpy()
        results[key] = dict(
            **row(score),
            high=float(up.score[:, j].mean()),
            low=float(down.score[:, j].mean()),
            natural=float(y[:, j].mean()),
            plugin=float((up.plugin[:, j] - down.plugin[:, j]).mean()),
            weighted=float(((up.weight - down.weight) * y[:, j]).mean()),
        )
    if "net" in diff:
        np.testing.assert_allclose(
            diff.net, diff.opening + diff.gross_revision + diff.discount, atol=1.0e-12
        )
        delta = diff.net.to_numpy()
        opening = diff.opening.to_numpy()
        odds = diff.above.to_numpy()

        # Subtract a mean difference in log net under high vs low that
        # would have arisen even without the different opening assignment.
        def sensitivity(bias):
            adjusted = delta - bias * odds
            return dict(
                bias=bias,
                net=row(adjusted),
                ratio=row(influence_ratio(adjusted, opening)),
            )

        results["pass_through"] = row(influence_ratio(delta, opening))
        results["bias_for_zero"] = row(influence_ratio(delta, odds))
        results["bias_for_full"] = row(influence_ratio(delta - opening, odds))
        results["sensitivity"] = [sensitivity(b) for b in (-0.02, 0.0, 0.02, 0.05, 0.1)]
    for k in ("prior_revision", "prior_days"):
        if k in diff:
            results[k]["two_checks"] = interval(diff[k].to_numpy(), f, 0.975)

    def weights(w):
        return dict(
            mean=float(w.mean()),
            maximum=float(w.max()),
            effective_n=float(w.sum() ** 2 / (w @ w)),
        )

    return dict(
        n=len(f),
        odds=[low, high],
        estimates=results,
        support=dict(
            above=float(z.mean()),
            brier=float(((z - p) ** 2).mean()),
            p_quantiles=np.quantile(p, [0, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0]).tolist(),
            high=weights(up.weight),
            low=weights(down.weight),
        ),
    ), diff


def shifted(odds: float, risk: np.ndarray) -> np.ndarray:
    """Counterfactual side assignment with the same boundaries as the empirical law."""
    if not np.isfinite(odds) or odds <= 0 or not ((risk >= 0) & (risk <= 1)).all():
        raise ValueError("Need valid probabilities and odds")
    return odds * risk / (1 - risk + odds * risk)
