"""A joint observation law for final gross and effective asks after a stopped ad path.

The final fields can include corrections and reposts. The factorization here
does not assert that a concession was announced after all the price changes.
"""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import softmax

from .evaluate import dump, load
from .incumbent import CAP
from .train import THREADS, tree
from .transition import BINS, STATIC, knots, logits, magnitude, observed, rescale

STEPS = ("revision", "revision_size", "discount", "discount_size")


def design(
    f: pd.DataFrame,
    path: np.ndarray,
    left: np.ndarray,
    shift: float = 0.0,
    sensitivity: float = 1.0,
) -> pd.DataFrame:
    """Use only initial measurements and the path generated in the world being scored."""
    if path.shape != (len(f), 4) or left.shape != path.shape:
        raise ValueError("Four weeks expected")
    base = f.p0.to_numpy(dtype=float)
    pressure = np.log(base) - f.expected.to_numpy() + sensitivity * np.log1p(shift)
    move = np.diff(np.log(np.column_stack([base * (1 + shift), path])), axis=1)
    move[np.abs(move) < 1.0e-8] = 0.0
    h = f[STATIC].reset_index(drop=True).astype(np.float32)
    h["signal"] = pressure
    h["stopped_signal"] = pressure + move.sum(axis=1)
    h["net_move"] = move.sum(axis=1)
    h["total_move"] = np.abs(move).sum(axis=1)
    h["exit_week"] = np.where(left[:, -1], 5 - left.sum(axis=1), 0)
    for i in range(4):
        h[f"week_{i + 1}"] = move[:, i]
    return h.astype(np.float32)


def facts(f: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Compute the accounting residual against the same capped path the SCM generates."""
    changes, left = observed(f)
    path = f.p0.to_numpy(dtype=float)[:, None] * np.exp(np.cumsum(changes, axis=1))
    gross = f.gross.to_numpy(dtype=float)
    net = f.net.to_numpy(dtype=float)
    if not (np.isfinite(gross) & np.isfinite(net) & (gross >= net) & (net > 0)).all():
        raise ValueError("Net and gross ask are inconsistent")
    revision = np.log(gross / path[:, -1])
    revision[np.abs(revision) < 1e-8] = 0.0
    discount = np.log(gross / net)
    info = dict(
        n=len(f),
        gross_cap=int((np.abs(revision) > CAP + 1.0e-8).sum()),
        discount_cap=int((discount > CAP + 1.0e-8).sum()),
        adjusted=int((revision != 0).sum()),
        discounted=int((discount > 0).sum()),
    )
    y = np.column_stack([revision.clip(-CAP, CAP), discount.clip(0, CAP)])
    return design(f, path, left), y, info


def data(step: str, h: pd.DataFrame, y: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    rev, discount = y.T
    if step == "revision":
        return h, np.sign(rev).astype(int) + 1
    if step == "revision_size":
        move = rev != 0
        return h.loc[move].assign(up=(rev[move] > 0).astype(np.float32)), bin_index(
            rev[move]
        )
    adjusted = h.assign(revision=rev.astype(np.float32))
    if step == "discount":
        return adjusted, (discount > 0).astype(int)
    if step != "discount_size":
        raise ValueError("Unknown stage")
    return adjusted.loc[discount > 0], bin_index(discount[discount > 0])


def bin_index(y: np.ndarray) -> np.ndarray:
    return np.searchsorted(BINS[1:-1], np.abs(y))


def curves(y: np.ndarray, up: np.ndarray) -> list:
    return knots(
        pd.DataFrame(
            dict(
                move=(y != 0).astype(int),
                up=up.astype(int),
                size=bin_index(y),
                magnitude=np.abs(y),
            )
        )
    )


def fit(train: pd.DataFrame, cal: pd.DataFrame, folder: Path) -> dict:
    return fit_movements(facts(train), facts(cal), folder)


def fit_movements(
    train: tuple, cal: tuple, folder: Path, direct_only: bool = False
) -> dict:
    """Fit signed revisions and nonnegative discounts on a common support.

    In the first-day equation the discount is needed only for ads without a
    weekly path. All other discounts are generated later by the endpoint law.
    """
    a, y, info = train
    b, z, cinfo = cal
    spec = dict(
        train=info,
        calibration=cinfo,
        scales={},
        curves=dict(
            revision_size=curves(y[:, 0], y[:, 0] > 0),
            discount_size=curves(y[:, 1], np.zeros(len(y))),
        ),
    )
    for step in STEPS:
        if direct_only and step == "discount":
            skip = a.entered.eq(0).to_numpy()
            a, y = a.loc[skip].reset_index(drop=True), y[skip]
            skip = b.entered.eq(0).to_numpy()
            b, z = b.loc[skip].reset_index(drop=True), z[skip]
        x, label = data(step, a, y)
        check, truth = data(step, b, z)
        n = len(label)
        size = step.endswith("_size")
        options = dict(
            objective="binary",
            num_leaves=28,
            min_data_in_leaf=150,
            lambda_l2=6.0,
            feature_fraction=0.88,
            learning_rate=0.065,
        )
        if step != "discount":
            options.update(
                objective="multiclass", num_class=len(BINS) - 1 if size else 3
            )
        model = tree(
            {k: x[k].to_numpy() for k in x},
            label,
            np.ones(n, bool),
            folder / (step + ".txt"),
            100 if size else 220,
            options,
        )
        spec["scales"][step] = rescale(logits(model, check, THREADS), truth)
    dump(folder / "observation.json", spec)
    return spec


def categorical(p: np.ndarray, u: np.ndarray, truth: np.ndarray | None) -> np.ndarray:
    """Sample or place each rank in its observed category's probability interval."""
    cdf = np.column_stack([np.zeros(len(p)), np.cumsum(p, axis=1)])
    if truth is None:
        return (u[:, None] >= cdf[:, 1:-1]).sum(axis=1)
    idx = np.arange(len(p))
    u[:] = cdf[idx, truth] + u * p[idx, truth]
    return truth


class Observation:
    def __init__(self, folder: Path, threads: int = 2):
        self.spec = load(folder / "observation.json")
        self.models = {k: lgb.Booster(model_file=folder / f"{k}.txt") for k in STEPS}
        self.threads = threads

    def prob(self, step: str, h: pd.DataFrame) -> np.ndarray:
        theta = self.spec["scales"][step]
        return softmax(
            logits(self.models[step], h, self.threads) * theta[0] + np.r_[0, theta[1:]],
            axis=1,
        )

    def amount(
        self,
        step: str,
        h: pd.DataFrame,
        up: np.ndarray,
        u: np.ndarray,
        truth: np.ndarray | None,
    ) -> np.ndarray:
        knots0 = np.array(self.spec["curves"][step])
        return magnitude(
            self.prob(step, h),
            knots0,
            up,
            u if truth is None else np.abs(truth),
            inverse=truth is not None,
        )

    def generate(
        self, h: pd.DataFrame, noise: np.ndarray, truth: np.ndarray | None = None
    ) -> np.ndarray:
        """Forward sample or abduct the four conditional ranks in place."""
        n = len(h)
        if (
            noise.shape != (n, 4)
            or not np.isfinite(noise).all()
            or np.any((noise < 0) | (noise > 1))
        ):
            raise ValueError("Four uniforms per ad required")
        if truth is not None and (
            truth.shape != (n, 2)
            or not np.isfinite(truth).all()
            or np.any(np.abs(truth) > CAP)
            or np.any(truth[:, 1] < 0)
        ):
            raise ValueError("Invalid adjustment or discount")
        out = np.zeros((n, 2)) if truth is None else truth.copy()
        observed_dir = None if truth is None else np.sign(truth[:, 0]).astype(int) + 1
        order = categorical(self.prob("revision", h), noise[:, 0], observed_dir) - 1
        moved = order != 0
        if moved.any():
            up = (order[moved] > 0).astype(int)
            h0 = h.loc[moved].assign(up=up.astype(np.float32))
            v = self.amount(
                "revision_size",
                h0,
                up,
                noise[moved, 1],
                None if truth is None else truth[moved, 0],
            )
            if truth is None:
                out[moved, 0] = order[moved] * v
            else:
                noise[moved, 1] = v
        h1 = h.assign(revision=out[:, 0].astype(np.float32))
        concession = None if truth is None else (truth[:, 1] > 0).astype(int)
        cut = categorical(self.prob("discount", h1), noise[:, 2], concession).astype(
            bool
        )
        if cut.any():
            v = self.amount(
                "discount_size",
                h1.loc[cut],
                np.zeros(cut.sum(), int),
                noise[cut, 3],
                None if truth is None else truth[cut, 1],
            )
            if truth is None:
                out[cut, 1] = v
            else:
                noise[cut, 3] = v
        return out

    def conditional(self, f: pd.DataFrame) -> dict:
        """Stage diagnostic conditioning on actual preceding events, never labeled a forecast."""
        h, y, info = facts(f)
        for step in STEPS:
            x, labels = data(step, h, y)
            p = self.prob(step, x)
            info[step] = dict(
                n=len(x),
                log_score=float(np.log(p[np.arange(len(x)), labels]).mean()),
                predicted=p.mean(axis=0).tolist(),
                observed=np.eye(p.shape[1])[labels].mean(axis=0).tolist(),
            )
        return info
