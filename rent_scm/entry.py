"""First-day participation, early gross change, and terminal offers outside weekly follow-up."""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .evaluate import dump
from .incumbent import CAP
from .terminal import Observation, categorical, fit_movements
from .train import THREADS, tree
from .transition import STATIC, logits, rescale


def design(
    f: pd.DataFrame, opening: np.ndarray, signal_shift: float = 0.0
) -> pd.DataFrame:
    """Exclude first-day status, revisions and closing outcomes from the initial law."""
    if (
        opening.shape != (len(f),)
        or not np.isfinite(opening).all()
        or opening.min() <= 0
    ):
        raise ValueError("One positive opening per listing is required")
    h = f[STATIC].reset_index(drop=True).astype(np.float32)
    h["signal"] = (np.log(opening) - h.expected.to_numpy() + signal_shift).astype(
        np.float32
    )
    return h


def movements(f: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """The first movement ends at first midnight, or the last gross for nonentrants."""
    o = f.rent.to_numpy(dtype=float)
    h = design(f, o)
    entered = f.p0.notna().to_numpy()
    h["entered"] = entered.astype(np.float32)
    amount = np.where(entered, f.p0, f.gross).astype(float)
    effective = np.where(entered, amount, f.net).astype(float)
    if not (
        np.isfinite(amount)
        & np.isfinite(effective)
        & (effective > 0)
        & (amount >= effective)
    ).all():
        raise ValueError("Inconsistent first-night price or direct endpoint")
    y = np.column_stack([np.log(amount / o), np.log(amount / effective)])
    info = dict(
        n=len(h),
        entered=int(entered.sum()),
        revised=int((entered & (amount != o)).sum()),
        direct=int((~entered).sum()),
        discount=int((y[:, 1] > 0).sum()),
        revision_cap=int((np.abs(y[:, 0]) > CAP + 1e-8).sum()),
        discount_cap=int((y[:, 1] > CAP + 1e-8).sum()),
    )
    return h, y.clip(-CAP, CAP), info


def train_entry(train: pd.DataFrame, cal: pd.DataFrame, folder: Path) -> None:
    """Fit first-night status on all ads. A direct endpoint must be released first."""
    a = design(train, train.rent.to_numpy(dtype=float))
    b = design(cal, cal.rent.to_numpy(dtype=float))
    model = tree(
        {key: a[key].to_numpy() for key in a},
        train.p0.notna().to_numpy(dtype=int),
        np.ones(len(train), bool),
        folder / "active.txt",
        175,
        dict(
            objective="binary",
            num_leaves=28,
            min_data_in_leaf=150,
            lambda_l2=6.0,
            feature_fraction=0.88,
            learning_rate=0.065,
        ),
    )
    scale = rescale(logits(model, b, THREADS), cal.p0.notna().to_numpy(dtype=int))

    def allowed(g, cutoff):
        seen = g.end_day + pd.Timedelta(days=7) < cutoff
        return movements(g[g.p0.notna() | seen])

    spec = fit_movements(
        allowed(train, "2026-01-01"),
        allowed(cal, "2026-05-01"),
        folder,
        direct_only=True,
    )
    spec["scales"]["active"] = scale
    spec["openings"] = dict(train=len(train), calibration=len(cal))
    dump(folder / "observation.json", spec)


class Entry(Observation):
    def __init__(self, folder: Path, threads: int = 2):
        super().__init__(folder, threads)
        self.models["active"] = lgb.Booster(model_file=folder / "active.txt")

    def prob(self, step: str, h: pd.DataFrame) -> np.ndarray:
        if step != "discount":
            return super().prob(step, h)
        # An ad that reached first midnight goes on to the weekly law before
        # drawing any concession. Give the first discount branch zero probability.
        p = np.tile([1.0, 0.0], (len(h), 1))
        direct = h.entered.eq(0).to_numpy()
        if direct.any():
            p[direct] = super().prob(step, h.loc[direct])
        return p

    def first_day(
        self,
        base: pd.DataFrame,
        opening: np.ndarray,
        u: np.ndarray,
        signal_shift: float = 0.0,
        observed: pd.DataFrame | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate, or abduct by conditioning ranks on the observed first-day branch."""
        if (
            u.shape != (len(base), 5)
            or not np.isfinite(u).all()
            or u.min() < 0
            or u.max() > 1
            or (u[:, [0, 1, 3]] >= 1).any()
        ):
            raise ValueError("Invalid first-day ranks")
        y, truth = None, None
        if observed is not None:
            if (
                signal_shift
                or len(observed) != len(base)
                or not np.array_equal(observed.rent, opening)
            ):
                raise ValueError("Condition ranks at the recorded opening")
            _, y, _ = movements(observed)
            truth = observed.p0.notna().to_numpy(dtype=int)
        h = design(base, opening, signal_shift)
        entered = categorical(self.prob("active", h), u[:, 0], truth).astype(bool)
        h["entered"] = entered.astype(np.float32)
        if observed is not None:
            self.generate(h, u[:, 1:], y)
        edits = self.generate(h, u[:, 1:])
        if (edits[entered, 1] != 0).any():
            raise ValueError("An active first night cannot draw a direct concession")
        return entered, edits
