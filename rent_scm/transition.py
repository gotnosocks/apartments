"""Structural transition kernel for an ad active at first midnight.

Within-week factorization into exit, direction given exit, absolute size given
both, and a within-bin quantile. Conditioning on *realized* exit is only for
fitting or abducting shocks. Marginal forecasts must sum or sample over exits.
"""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from .incumbent import CAP
from .paths import WEEKS

BINS = np.array([0.0, 0.005, 0.02, 0.04, 0.075, 0.125, CAP])
BASIS = np.linspace(0, 1, 101)
STEPS = ("exit", "move", "up", "size")
# Absolute posted price is excluded in both arms. Only the full response uses
# the current log premium relative to the historical model.
STATIC = (
    """
expected beds baths sqft rooms floor floors lat lon units built transit RENTAL CONDO CO_OP
manhattan brooklyn queens gym dish doorman_full_time laundry_in_unit furnish
luxury regulated sublet reno described market momentum season local_shift month weekday dom
area_n35 gap previous_premium property_n3650 property_n45 property_n365 property_disp
layout_n540 layout_disp apt_last_discount building_closed120 building_discount120
building_discount1095 bed_discount365 zone_discount28 hood_discount100 ask_sum ask_sd
adj_sum adj_building adj_unit adj_area adj_sd
"""
).split()


def design_rows(
    f: pd.DataFrame,
    idx: np.ndarray,
    week: int,
    total: np.ndarray,
    last: np.ndarray,
    moves: np.ndarray,
    signal: np.ndarray | None,
) -> pd.DataFrame:
    """Nonterminal states only. No lag may depend on next week's realized decision."""
    h = f.iloc[idx][STATIC].reset_index(drop=True)
    h["week"] = week
    h["next_dom"] = (
        f.day.iloc[idx] + pd.Timedelta(days=1 + 7 * week)
    ).dt.day.to_numpy()
    h["cumulative"] = total
    h["last_change"] = last
    h["prior_changes"] = moves
    if signal is not None:
        h["pressure"] = signal + total
    return h.astype(np.float32)


def observed(f: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    amounts = f[["p0"] + [f"p{k}" for k in WEEKS]].to_numpy(dtype=float)
    exited = f[[f"exit{k}" for k in WEEKS]].to_numpy(dtype=bool)
    if not (np.all(np.isfinite(amounts)) and np.all(amounts > 0)):
        raise ValueError("Positive gross history required")
    changes = np.diff(np.log(amounts), axis=1).clip(-CAP, CAP)
    if (exited[:, :-1] & (~exited[:, 1:] | (changes[:, 1:] != 0))).any():
        raise ValueError("Exit must be absorbing")
    return changes, exited


def transitions(f: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert stopped paths to observed transitions, excluding post-exit weeks."""
    changes, exited = observed(f)
    pressure = np.log(f.p0.to_numpy(dtype=float)) - f.expected.to_numpy()
    rows, targets = [], []
    for j in range(len(WEEKS)):
        ids = np.flatnonzero(~exited[:, j - 1]) if j else np.arange(len(f))
        history = changes[ids, :j]
        y = changes[ids, j]
        rows.append(
            design_rows(
                f,
                ids,
                j,
                history.sum(axis=1),
                history[:, -1] if j else np.zeros(len(ids)),
                np.count_nonzero(history, axis=1),
                pressure[ids],
            )
        )
        targets.append(
            pd.DataFrame(
                {
                    "exit": exited[ids, j].astype(int),
                    "move": (y != 0).astype(int),
                    "up": (y > 0).astype(int),
                    "size": np.searchsorted(BINS[1:-1], np.abs(y)),
                    "magnitude": np.abs(y),
                    "id": ids,
                }
            )
        )
    return pd.concat(rows, ignore_index=True), pd.concat(targets, ignore_index=True)


def select_step(
    h: pd.DataFrame, y: pd.DataFrame, step: str
) -> tuple[pd.DataFrame, np.ndarray]:
    if step not in STEPS:
        raise ValueError(step)
    keep = y.move.eq(1) if step in ("up", "size") else np.ones(len(y), bool)
    z = h.loc[keep].copy()
    if step != "exit":
        z["exit"] = y.exit[keep].to_numpy(dtype=np.float32)
    if step == "size":
        z["up"] = y.up[keep].to_numpy(dtype=np.float32)
    return z, y[step][keep].to_numpy()


def logits(model: lgb.Booster, h: pd.DataFrame, threads: int) -> np.ndarray:
    v = model.predict(h, validate_features=True, raw_score=True, num_threads=threads)
    return np.column_stack([np.zeros(len(v)), v]) if v.ndim == 1 else v


def rescale(raw: np.ndarray, y: np.ndarray) -> list[float]:
    """Shared temperature and class offsets on a fresh, chronologically later sample."""
    n, k = raw.shape
    if n == 0:
        raise ValueError("No calibration rows")
    truth = np.eye(k)[y]

    def objective(theta):
        s = theta[0] * raw + np.r_[0, theta[1:]]
        error = softmax(s, axis=1) - truth
        penalty = theta - np.r_[1, np.zeros(k - 1)]
        loss = logsumexp(s, axis=1).sum() - np.sum(truth * s) + np.dot(penalty, penalty)
        return loss, np.r_[np.sum(error * raw), error[:, 1:].sum(axis=0)] + 2 * penalty

    res = minimize(
        objective,
        np.r_[1.0, np.zeros(k - 1)],
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.15, 3.0)] + [(-5, 5)] * (k - 1),
        options={"ftol": 1e-12},
    )
    if not res.success:
        raise ArithmeticError(res.message)
    return res.x.tolist()


def knots(y: pd.DataFrame) -> list:
    """A continuous quantile on each magnitude bin, with fixed shared endpoints."""
    curves = []
    for up in range(2):
        group = []
        for j, (a, b) in enumerate(zip(BINS[:-1], BINS[1:], strict=True)):
            v = y.loc[(y.move == 1) & (y.up == up) & (y["size"] == j), "magnitude"]
            linear = a + (b - a) * BASIS
            if len(v):
                q = 0.999 * np.quantile(v, BASIS) + 0.001 * linear
                q[0], q[-1] = a, b
            else:
                q = linear
            group.append(q.tolist())
        curves.append(group)
    return curves


def magnitude(
    prob: np.ndarray,
    curves: np.ndarray,
    up: np.ndarray,
    u: np.ndarray,
    inverse: bool = False,
) -> np.ndarray:
    """Invert the continuous magnitude law. In inverse mode map observed values to ranks."""
    cdf = np.column_stack([np.zeros(len(u)), np.cumsum(prob, axis=1)])
    cdf[:, -1] = 1.0
    if inverse:
        which = np.searchsorted(BINS[1:-1], u)
    else:
        which = (u[:, None] > cdf[:, 1:-1]).sum(axis=1)
    out = np.empty(len(u))
    for direction in range(2):
        for j, q in enumerate(curves[direction]):
            hit = (up == direction) & (which == j)
            if not hit.any():
                continue
            lo = cdf[hit, j]
            width = cdf[hit, j + 1] - lo
            if inverse:
                out[hit] = lo + width * np.interp(u[hit], q, BASIS)
            else:
                out[hit] = np.interp((u[hit] - lo) / width, BASIS, q)
    return out


class Kernel:
    """A weekly joint law with independent uniform innovations at each decision."""

    def __init__(self, folder: Path, threads: int = 2):
        self.spec = json.loads((folder / "transitions.json").read_text())
        self.threads = threads
        self.models = {
            name: lgb.Booster(model_file=folder / f"{name}.txt") for name in STEPS
        }
        self.curves = np.array(self.spec["curves"])

    def prob(self, step: str, h: pd.DataFrame) -> np.ndarray:
        theta = self.spec["scales"][step]
        z = logits(self.models[step], h, self.threads)
        return softmax(z * theta[0] + np.r_[0, theta[1:]], axis=1)

    def directions(self, h: pd.DataFrame, exit_value: np.ndarray | float) -> np.ndarray:
        """Return probabilities of lower, unchanged, higher, conditional on exit."""
        at = h.assign(exit=np.float32(exit_value))
        movement = self.prob("move", at)[:, 1]
        up = self.prob("up", at)[:, 1]
        return np.column_stack([movement * (1 - up), 1 - movement, movement * up])

    def joint(self, h: pd.DataFrame) -> np.ndarray:
        """Marginalize the unobserved future exit for genuine predictions."""
        exit_p = self.prob("exit", h)
        return np.column_stack(
            [exit_p[:, j, None] * self.directions(h, j) for j in (0, 1)]
        )

    def step(
        self,
        h: pd.DataFrame,
        noise: np.ndarray,
        fact: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run one forward step, or restrict noise to the preimage of a factual step."""
        prob = self.prob("exit", h)[:, 1]
        if fact is None:
            leave = noise[:, 0] < prob
        else:
            y, leave = fact
            noise[:, 0] = np.where(
                leave, noise[:, 0] * prob, prob + noise[:, 0] * (1 - prob)
            )
        dirs = self.directions(h, leave)
        if fact is None:
            sign = np.where(
                noise[:, 1] < dirs[:, 0],
                -1,
                np.where(noise[:, 1] >= 1 - dirs[:, 2], 1, 0),
            )
        else:
            sign = np.sign(y).astype(int)
            cdf = np.column_stack([np.zeros(len(h)), np.cumsum(dirs, axis=1)])
            ii = np.arange(len(h))
            noise[:, 1] = cdf[ii, sign + 1] + dirs[ii, sign + 1] * noise[:, 1]
        active = sign != 0
        delta = np.zeros(len(h))
        if active.any():
            up = (sign[active] > 0).astype(int)
            at = h.loc[active].assign(
                exit=leave[active].astype(np.float32), up=up.astype(np.float32)
            )
            mass = self.prob("size", at)
            values = noise[active, 2] if fact is None else np.abs(y[active])
            z = magnitude(mass, self.curves, up, values, inverse=fact is not None)
            if fact is not None:
                noise[active, 2] = z
                # Carry exactly the value the forward pass will reconstruct.
                # Inverse interpolation may round a reversal to either side of
                # zero. A later tree can split exactly there.
                z = magnitude(mass, self.curves, up, z)
            delta[active] = sign[active] * z
        return delta, leave

    def run(
        self,
        f: pd.DataFrame,
        noise: np.ndarray,
        shift: float = 0.0,
        sensitivity: float = 1.0,
        abduct: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Simulate an absorbing path or condition innovations on observed decisions.

        shift is a proportional change to the first-night offer. sensitivity determines
        how much of its log change is perceived as extra pressure. The accounting
        change in the ask always applies in full. A zero sensitivity leaves the
        conditional exit and revision laws unchanged under the same innovations.
        """
        if not (
            np.isfinite([shift, sensitivity]).all()
            and abs(shift) <= 0.10
            and 0 <= sensitivity <= 1
        ):
            raise ValueError(
                "Use a shift within ±10% and sensitivity between zero and one"
            )
        if abduct and shift:
            raise ValueError("Abduct on the observed history before intervention")
        n = len(f)
        if (
            n == 0
            or noise.shape != (n, len(WEEKS), 3)
            or not np.isfinite(noise).all()
            or noise.min() < 0
            or noise.max() > 1
        ):
            raise ValueError("Expected three uniform innovations per ad-week")
        if not self.spec["pressure"] and shift:
            raise ValueError("Interventions require the pressure model")
        changes = np.zeros((n, len(WEEKS)))
        exits = np.zeros((n, len(WEEKS)), dtype=bool)
        if abduct:
            observed_y, observed_exit = observed(f)
        p = f.p0.to_numpy(dtype=float)
        if not (np.isfinite(p) & (p > 0)).all():
            raise ValueError("A positive initial posted price is required")
        pressure = np.log(p) - f.expected.to_numpy() + sensitivity * np.log1p(shift)
        for j in range(len(WEEKS)):
            ids = np.flatnonzero(~exits[:, j - 1]) if j else np.arange(n)
            if j:
                exits[:, j] = exits[:, j - 1]
            if not len(ids):
                break
            history = changes[ids, :j]
            h = design_rows(
                f,
                ids,
                j,
                history.sum(axis=1),
                history[:, -1] if j else np.zeros(len(ids)),
                np.count_nonzero(history, axis=1),
                pressure[ids] if self.spec["pressure"] else None,
            )
            local = noise[ids, j].copy()
            fact = (observed_y[ids, j], observed_exit[ids, j]) if abduct else None
            changes[ids, j], exits[ids, j] = self.step(h, local, fact)
            if abduct:
                noise[ids, j] = local
        return p[:, None] * (1 + shift) * np.exp(np.cumsum(changes, axis=1)), exits
