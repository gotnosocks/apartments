"""From first-night posted price to weekly decisions and latest effective offer."""

import numpy as np
import pandas as pd

from .terminal import Observation, design, facts
from .trajectory import paired_interval, support
from .transition import STATIC, Kernel, observed


def innovations(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    return rng.random((n, 4, 3)), rng.random((n, 4))


def initial(f: pd.DataFrame, draws: int) -> pd.DataFrame:
    """Mask even the factual outcomes before expanding a prospective simulation."""
    return (
        f[["day", "p0", *STATIC]]
        .iloc[np.repeat(np.arange(len(f)), draws)]
        .reset_index(drop=True)
    )


def forward(
    base: pd.DataFrame,
    weekly: Kernel,
    end: Observation,
    noise: tuple[np.ndarray, np.ndarray],
    shift: float = 0.0,
    sensitivity: float = 1.0,
) -> dict[str, np.ndarray]:
    path, exited = weekly.run(base, noise[0], shift, sensitivity)
    h = design(base, path, exited, shift, sensitivity)
    y = end.generate(h, noise[1])
    first = base.p0.to_numpy(dtype=float) * (1 + shift)
    stop = path[:, -1]
    gross = stop * np.exp(y[:, 0])
    net = gross * np.exp(-y[:, 1])
    if not ((net > 0) & (net <= gross)).all():
        raise ArithmeticError("The generated discount is inconsistent")
    return dict(
        first=first,
        stopped=stop,
        gross=gross,
        net=net,
        discount=y[:, 1],
        discounted=y[:, 1] > 0,
        revision=y[:, 0],
        last_exit=exited[:, -1],
    )


def abduct(
    f: pd.DataFrame,
    weekly: Kernel,
    end: Observation,
    noise: tuple[np.ndarray, np.ndarray],
) -> None:
    path, exited = weekly.run(f, noise[0], abduct=True)
    _, y, _ = facts(f)
    end.generate(design(f, path, exited), noise[1], y)


def crps(draws: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Fair sample CRPS. The pairwise distance term excludes self-pairs."""
    n, k = draws.shape
    if k < 2 or actual.shape != (n,):
        raise ValueError("Need an actual and at least two draws per ad")
    term = np.abs(draws - actual[:, None]).mean(axis=1)
    gap = np.sort(draws, axis=1) @ (2 * np.arange(k) - k + 1) / (k * (k - 1))
    return term - gap


def scores(
    draws: np.ndarray,
    actual: np.ndarray,
    p0: np.ndarray,
    simulated_opening: np.ndarray | None = None,
) -> tuple[dict, dict]:
    """Use raw recorded net asks, including when the training response was clipped."""
    logcrps = crps(np.log(draws), np.log(actual))
    q = np.quantile(draws, [0.1, 0.5, 0.9], axis=1)
    start = p0[:, None] if simulated_opening is None else simulated_opening
    stay = (np.abs(draws / start - 1) < 1e-7).mean(axis=1)
    brier = (stay - (p0 == actual).astype(float)) ** 2
    fair = brier - stay * (1 - stay) / (draws.shape[1] - 1)
    table = dict(
        crps_mean=float(logcrps.mean()),
        stay_brier=float(brier.mean()),
        stay_fair_brier=float(fair.mean()),
        mean_dollars=float(draws.mean()),
        median_absolute_error=float(np.median(np.abs(q[1] - actual))),
        mae=float(np.abs(q[1] - actual).mean()),
        mdape=float(np.median(np.abs(q[1] / actual - 1))),
        coverage_inclusive=float(
            ((actual >= q[0] - 1.0e-6) & (actual <= q[2] + 1.0e-6)).mean()
        ),
        median_width=float(np.median(q[2] - q[0])),
        p_stay=float(stay.mean()),
        below=float((draws < start - 1e-6).mean()),
    )
    return table, dict(crps=logcrps, stay_brier=fair)


def intervention(
    a: dict, b: dict, sample: pd.DataFrame, keep: np.ndarray, draws: int
) -> dict:
    """Paired changes, averaging over shocks within ad before clustering by building."""

    def estimate(x):
        return paired_interval(
            x.reshape(-1, draws).mean(axis=1)[keep], sample.bid[keep]
        )

    log_moves = {
        key: np.log(b[key] / a[key]) for key in ("first", "stopped", "gross", "net")
    }
    changes = dict(
        initial=log_moves["first"],
        weekly=log_moves["stopped"] - log_moves["first"],
        remaining_gross=b["revision"] - a["revision"],
        discount_effect=a["discount"] - b["discount"],
    )
    np.testing.assert_allclose(
        sum(changes.values()), log_moves["net"], atol=1e-13, rtol=0.0
    )
    return dict(
        net=estimate(b["net"] - a["net"]),
        log_net=estimate(log_moves["net"]),
        log_gross=estimate(log_moves["gross"]),
        log_stopped=estimate(log_moves["stopped"]),
        exit=estimate(b["last_exit"].astype(float) - a["last_exit"]),
        discounted=estimate(b["discounted"].astype(float) - a["discounted"]),
        net_fixed_discount=estimate(b["gross"] * np.exp(-a["discount"]) - a["net"]),
        components={k: estimate(x) for k, x in changes.items()},
    )


def evaluate(
    f: pd.DataFrame,
    weekly: Kernel,
    end: Observation,
    table: dict,
    test: bool,
    draws: int = 96,
) -> dict:
    rng = np.random.default_rng(419)
    sample = f.iloc[
        rng.choice(len(f), size=min(len(f), 3000), replace=False)
    ].reset_index(drop=True)
    keep = support(sample, table, (-0.05, 0.05))
    x = initial(sample, draws)
    noise = innovations(len(x), rng)
    a = forward(x, weekly, end, noise)
    p0 = sample.p0.to_numpy(dtype=float)
    actual = sample.net.to_numpy(dtype=float)
    result = dict(
        rows=len(f),
        sample=len(sample),
        supported=int(keep.sum()),
        draws=draws,
        actual=dict(
            net=float(actual.mean()),
            gross=float(sample.gross.mean()),
            stay=float((p0 == actual).mean()),
            discounted=float((sample.net < sample.gross).mean()),
        ),
        simulation=dict(
            gross=float(a["gross"].mean()), discounted=float(a["discounted"].mean())
        ),
        observed_path_diagnostic=end.conditional(f),
    )
    detail = {}
    for key in ("first", "stopped", "net"):
        result[key], detail[key] = scores(a[key].reshape(-1, draws), actual, p0)
    result["improvements"] = {
        k: {
            v: paired_interval(detail[k][v] - detail["net"][v], sample.bid)
            for v in detail[k]
        }
        for k in ("first", "stopped")
    }
    result["supported_baseline"] = {
        k: float(v.reshape(-1, draws).mean(axis=1)[keep].mean()) for k, v in a.items()
    }
    scenarios = [("raise", 0.05, 1.0)]
    if test:
        scenarios.extend(
            [
                ("lower", -0.05, 1.0),
                ("half_raise", 0.05, 0.5),
                ("half_lower", -0.05, 0.5),
            ]
        )
    result["interventions"] = {}
    for name, change, amount in scenarios:
        b = forward(x, weekly, end, noise, change, amount)
        result["interventions"][name] = intervention(a, b, sample, keep, draws)
    return result


def conditional_check(f: pd.DataFrame, weekly: Kernel, end: Observation) -> dict:
    """Round-trip factual paths, including ads with observed changes and concessions."""
    noise = innovations(len(f), np.random.default_rng(992))
    abduct(f, weekly, end, noise)
    x = initial(f, 1)
    path, left = weekly.run(x, noise[0])
    changes, truth = observed(f)
    expected = f.p0.to_numpy(dtype=float)[:, None] * np.exp(np.cumsum(changes, axis=1))
    np.testing.assert_allclose(path, expected, atol=1e-6, rtol=1e-10)
    np.testing.assert_array_equal(left, truth)
    a = forward(x, weekly, end, noise)
    _, y, info = facts(f)
    errors = []
    for j, k in enumerate(("revision", "discount")):
        errors.append(float(np.max(np.abs(a[k] - y[:, j]))))
        np.testing.assert_allclose(a[k], y[:, j], atol=1.0e-7, rtol=0.0)
    np.testing.assert_array_equal(a["last_exit"], f.exit28)
    info["max_inverse_error"] = errors
    info["max_weekly_dollar_error"] = float(np.max(np.abs(path - expected)))
    return info
