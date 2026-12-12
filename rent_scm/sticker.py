"""Observation equation for posted dollars, with common rounding, copying, and a one-year rule."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import softmax

from .distribution import group
from .ending import design
from .formula import bin_probability, cdf, rounding, schedule, shares

STYLES = [
    (1, 0),
    (5, 0),
    (10, 0),
    (20, 0),
    (25, 0),
    (50, 0),
    (100, 0),
    (250, 0),
    (500, 0),
    (1000, 0),
    (10, -1),
    (50, -1),
    (100, -1),
    (500, -1),
    (100, -5),
    (500, -5),
    (1000, -5),
    (100, -10),
    (100, -25),
    (100, -50),
    (500, -50),
    (500, -100),
    (1000, -100),
]
STEP, OFFSET = np.array(STYLES).T
FIRST = np.where(OFFSET % STEP == 0, STEP, OFFSET % STEP)
LEVELS = ("plain", "global", "group", "copy", "rule")


def round_price(latent: np.ndarray, index: np.ndarray) -> np.ndarray:
    """Project onto the positive part of each lattice. Ties go up."""
    g, o = STEP[index], OFFSET[index]
    return np.maximum(FIRST[index], o + g * np.floor((latent - o) / g + 0.5))


def grid_probability(
    q: np.ndarray, m: np.ndarray, s: np.ndarray, y: np.ndarray
) -> np.ndarray:
    """Exact probability of an observed dollar under each rounding policy."""
    if not ((y > 0) & (y == np.floor(y))).all():
        raise ValueError("Expected positive integer dollars")
    i, j = np.nonzero((y[:, None] - OFFSET) % STEP == 0)
    lo = np.where(y[i] == FIRST[j], 0, y[i] - STEP[j] / 2)
    hi = y[i] + STEP[j] / 2
    with np.errstate(divide="ignore"):
        mass = bin_probability(
            q, (np.log(lo) - m[i]) / s[i], (np.log(hi) - m[i]) / s[i]
        )
    probabilities = np.zeros((len(y), len(STYLES)))
    probabilities[i, j] = mass
    if not ((probabilities >= 0) & (probabilities <= 1 + 1e-12)).all():
        raise ArithmeticError("Invalid rounding interval")
    return probabilities


def strata(f: pd.DataFrame, cal: dict, key: str):
    m, s = (f[key + name].to_numpy(dtype=float) for name in ("_mu", "_scale"))
    if not np.all(np.isfinite(m) & np.isfinite(s) & (s > 0)):
        raise ValueError("Invalid location or scale")
    which = group(f, cal[key])
    for name in sorted(set(which)):
        q = np.asarray(cal[key][name]["q"])
        indices = np.flatnonzero(which == name)
        for i in range(0, len(indices), 2048):
            a = indices[i : i + 2048]
            yield a, q, m[a], s[a]


def likelihood(f: pd.DataFrame, cal: dict, key: str) -> np.ndarray:
    y = np.floor(f[key].to_numpy(dtype=float) + 0.5)
    result = np.empty((len(y), len(STYLES)))
    for ix, q, m, s in strata(f, cal, key):
        result[ix] = grid_probability(q, m, s, y[ix])
    if not (result[:, 0] > 0).all():
        raise ArithmeticError("Nearest dollar likelihood underflow")
    return result


def style_key(f: pd.DataFrame) -> np.ndarray:
    previous = f.prev_gross.to_numpy()
    grid = np.select(
        [
            np.isnan(previous),
            previous % 100 == 0,
            previous % 50 == 0,
            previous % 5 == 0,
        ],
        ["missing", "100", "50", "5"],
        default="odd",
    )
    return (f.boro.astype(str) + "-" + grid).to_numpy()


def copy_key(f: pd.DataFrame, cal: dict) -> np.ndarray:
    """Anchor distance depends on the forecast and preceding offer only."""
    expected = np.empty(len(f))
    for ix, q, m, s in strata(f, cal, "rent"):
        expected[ix] = m + s * q[len(q) // 2]
    distance = np.abs(np.log(f.prev_gross.to_numpy()) - expected)
    bucket = np.searchsorted([180, 304, 425, 800], f.prior_gap.to_numpy())
    gap = np.searchsorted([0.02, 0.08], distance)
    return np.where(f.prior_gap.isna(), "missing", (bucket * 3 + gap).astype(str))


def rule_weight(f: pd.DataFrame, rule: dict) -> np.ndarray:
    hit = f.annual.to_numpy(dtype=bool)
    w = np.zeros(len(f))
    w[hit] = shares(f[hit], rule["shares"], rule["level"])
    return w


def as_weights(
    f: pd.DataFrame, model: dict, cal: dict
) -> tuple[np.ndarray, np.ndarray]:
    level = model["grid"]
    if level not in LEVELS[:3]:
        raise ValueError("Unknown price grid")
    if level == "plain":
        w = np.zeros((len(f), len(STYLES)))
        w[:, 0] = 1
    else:
        if list(map(tuple, model["styles"])) != STYLES:
            raise ValueError("Rounding grids have changed")
        w = np.broadcast_to(np.array(model["global"]), (len(f), len(STYLES))).copy()
        if level == "group":
            keys = style_key(f)
            for name, row in model["group"].items():
                w[keys == name] = row
        if model.get("tilt"):
            spec = model["tilt"]
            w = softmax(
                np.log(w) + design(f, spec["mode"]) @ np.asarray(spec["theta"]), axis=1
            )
    copy = np.zeros(len(f))
    if model.get("copy"):
        keys = copy_key(f, cal)
        copy = np.array([model["copy"].get(k, 0.0) for k in keys])
    return w, copy


@dataclass
class Law:
    """Unconditional probabilities. First special point is copying, last three are formula bins."""

    weights: np.ndarray
    points: np.ndarray
    atom: np.ndarray

    @classmethod
    def make(
        cls,
        f: pd.DataFrame,
        cal: dict,
        model: dict,
        rule: dict,
        bp: float | None = None,
        attribution: float = 1.0,
    ):
        if not 0 <= attribution <= 1:
            raise ValueError("Attribution must be between zero and one")
        w, copy = as_weights(f, model, cal)
        prior = f.prev_gross.to_numpy(dtype=float)
        pi = rule_weight(f, rule) if model.get("rule") else np.zeros(len(f))
        base = schedule(f)
        if not (
            (copy >= 0)
            & (copy <= 1)
            & ((copy + pi == 0) | (np.isfinite(prior) & (prior > 1)))
        ).all():
            raise ValueError("Copy or rule without an eligible reference amount")
        old = np.where(np.isfinite(prior), prior, 2.0)
        points, mass = rounding(old, base)
        points = np.column_stack((np.floor(old + 0.5), points))
        atom = np.column_stack(((1 - pi) * copy, pi[:, None] * mass))
        if bp is not None:
            new, prob = rounding(old, np.full(len(old), bp))
            atom[:, 1:] *= 1 - attribution
            points = np.column_stack([points, new])
            atom = np.column_stack([atom, (pi * attribution)[:, None] * prob])
        return cls(((1 - pi) * (1 - copy))[:, None] * w, points, atom)

    def __post_init__(self):
        if (
            self.weights.shape != (len(self.points), len(STYLES))
            or self.atom.shape != self.points.shape
            or not np.all(self.weights >= 0)
            or not np.all(self.atom >= 0)
            or not np.all((self.points >= 1) & (self.points == np.floor(self.points)))
            or not np.allclose(
                self.weights.sum(axis=1) + self.atom.sum(axis=1), 1.0, rtol=0, atol=1e-9
            )
        ):
            raise ValueError("Invalid price law")

    def pmf(self, y: np.ndarray, components: np.ndarray) -> np.ndarray:
        if y.shape != (len(self.points),) or components.shape != self.weights.shape:
            raise ValueError("Misaligned actuals or component likelihoods")
        atoms = (self.atom * (self.points == np.floor(y + 0.5)[:, None])).sum(axis=1)
        return (self.weights * components).sum(axis=1) + atoms

    def quantiles(
        self,
        f: pd.DataFrame,
        cal: dict,
        key: str,
        probs: tuple[float, ...] = (0.1, 0.5, 0.9),
    ) -> np.ndarray:
        p = np.asarray(probs)
        if len(self.weights) != len(f) or not ((p > 0) & (p < 1)).all() or not len(p):
            raise ValueError("Invalid rows or probabilities")
        out = np.empty((len(f), len(p)))
        for a, q, m, s in strata(f, cal, key):
            w = self.weights[a]
            keep = (w > 0).any(axis=0)
            g, o, first = (v[keep] for v in (STEP, OFFSET, FIRST))
            points = self.points[a, None, :]
            mass = self.atom[a, None, :]
            w = w[:, None, keep]

            def value(y):
                z = y[:, :, None]
                last = (z - o) // g * g + o
                # All positive latent values below the first midpoint round up.
                edge = np.maximum(0.5, last + g / 2)
                translated = (np.log(edge) - m[:, None, None]) / s[:, None, None]
                v = np.where(last >= first, cdf(q, translated), 0.0)
                return (v * w).sum(axis=2) + ((z >= points) * mass).sum(axis=2)

            # A bracket also covers an arbitrarily high earlier price and the
            # first positive point. Endpoints use the exact left inverse.
            lo = np.zeros((len(a), len(p)), dtype=np.int64)
            hi = np.full_like(lo, 16384)
            while True:
                short = value(hi) < p
                if not short.any():
                    break
                if hi.max() >= 2**45:
                    raise ArithmeticError("Unable to bracket price")
                hi[short] *= 2
            while (hi - lo).max() > 1:
                pivot = (hi + lo) // 2
                left = value(pivot) < p
                lo = np.where(left, pivot, lo)
                hi = np.where(left, hi, pivot)
            out[a] = hi
        return out
