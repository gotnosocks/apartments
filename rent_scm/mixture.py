"""Reweight the no-change mass in a factual forecast made after the opening."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import dump, load
from .lifecycle import Lifecycle, inputs, shocks
from .prepare import WORK
from .projection import crps
from .stay import context, given_opening
from .trajectory import paired_interval

HERE = Path(__file__).with_name("results")
DRAWS = 48


def moves(
    f: pd.DataFrame,
    opening: np.ndarray,
    prob: np.ndarray,
    model: Lifecycle,
    rng: np.random.Generator,
    k: int = DRAWS,
    block: int = 32000,
) -> tuple[np.ndarray, dict]:
    """First k changed log outcomes per ad. Rejection uses independent original paths."""
    if (
        k < 2
        or block <= 0
        or not len(f)
        or opening.shape != (len(f),)
        or prob.shape != opening.shape
        or not np.all((prob >= 0) & (prob < 1))
        or not np.all(np.isfinite(opening) & (opening > 0))
    ):
        raise ValueError(
            "Need valid probabilities and at least two changed outcomes per ad"
        )
    x = inputs(f, 1)
    n = len(f)
    filled = np.zeros(n, dtype=int)
    result = np.empty((n, k))
    attempts = 0
    for iteration in range(30):
        remaining = k - filled
        if not remaining.any():
            return result, dict(attempts=attempts, passes=iteration, retained=n * k)
        proposed = (
            np.ceil((remaining + np.sqrt(remaining * prob)) / (1 - prob))
            .clip(0, 5000)
            .astype(int)
        )
        all_rows = np.repeat(np.arange(n), proposed)
        attempts += len(all_rows)
        for j in range(0, len(all_rows), block):
            ids = all_rows[j : j + block]
            a = model.run(
                x.iloc[ids].reset_index(drop=True), opening[ids], shocks(len(ids), rng)
            )
            changed = a["net"] != opening[ids]
            source = ids[changed]
            if not len(source):
                continue
            amount = np.log(a["net"][changed])
            row, count = np.unique(source, return_counts=True)
            initial = np.repeat(np.cumsum(count) - count, count)
            ranks = filled[source] + np.arange(len(source)) - initial
            use = ranks < k
            result[source[use], ranks[use]] = amount[use]
            filled[row] = np.minimum(k, filled[row] + count)
    raise ArithmeticError(
        "Insufficient changed paths. No incomplete ad can be dropped."
    )


def mixture_score(
    o: np.ndarray, y: np.ndarray, changed: np.ndarray, p: np.ndarray
) -> np.ndarray:
    """Fair log CRPS of p point mass + (1-p) conditional continuous part."""
    if (
        o.shape != y.shape
        or p.shape != y.shape
        or not ((p >= 0) & (p <= 1)).all()
        or not all(np.isfinite(v).all() for v in (o, y, changed))
    ):
        raise ValueError("Invalid mixture")
    # The self-distance within the unchanged group is zero, and both
    # cross directions have the same expectation.
    absolute = np.abs(changed - y[:, None]).mean(axis=1)
    within = absolute - crps(changed, y)
    between = np.abs(changed - o[:, None]).mean(axis=1)
    return (
        p * np.abs(o - y)
        + (1 - p) * absolute
        - (1 - p) ** 2 * within
        - p * (1 - p) * between
    )


def quantiles(
    o: np.ndarray, changed: np.ndarray, p: np.ndarray, qs=(0.1, 0.5, 0.9)
) -> np.ndarray:
    """Left inverse CDF on log amounts. Ties at the opening keep their full mass."""
    if (
        o.shape != p.shape
        or changed.shape[0] != len(p)
        or not ((p >= 0) & (p <= 1)).all()
        or not all(0 < q < 1 for q in qs)
        or changed.shape[1] == 0
    ):
        raise ValueError("A nonempty mixture and interior quantiles are required")
    amount = np.column_stack([o, changed])
    weight = np.column_stack(
        [p, np.repeat(((1 - p) / changed.shape[1])[:, None], changed.shape[1], axis=1)]
    )
    order = np.argsort(amount, axis=1)
    cdf = np.take_along_axis(weight, order, axis=1).cumsum(axis=1)
    cdf[:, -1] = 1.0
    positions = np.column_stack([(cdf < q - 1e-14).sum(axis=1) for q in qs])
    return np.take_along_axis(
        amount, np.take_along_axis(order, positions, axis=1), axis=1
    )


def forecast(opening: np.ndarray, logs: np.ndarray, p: np.ndarray) -> dict:
    """Forecast net given opening, using only nonzero draws for the continuous law."""
    q = quantiles(np.log(opening), logs, p)
    lower = np.mean(logs < np.log(opening)[:, None], axis=1) * (1 - p)
    return dict(
        net_p10=np.exp(q[:, 0]),
        net_p50=np.exp(q[:, 1]),
        net_p90=np.exp(q[:, 2]),
        mean_net=p * opening + (1 - p) * np.mean(np.exp(logs), axis=1),
        lower=lower,
        unchanged=p,
        higher=np.maximum(0.0, 1 - p - lower),
    )


def evaluate(f: pd.DataFrame, logs: np.ndarray, p: np.ndarray, q: np.ndarray) -> dict:
    opening = f.rent.to_numpy(dtype=float)
    net = f.net.to_numpy(dtype=float)
    out = dict(n=len(f), draws=logs.shape[1], observed=float(np.mean(net == opening)))
    errors = {}
    for label, prob in (("dynamic", p), ("reweighted", q)):
        h = forecast(opening, logs, prob)
        score = mixture_score(np.log(opening), np.log(net), logs, prob)
        brier = (prob - (net == opening)) ** 2
        loss = np.abs(h["net_p50"] - net)
        errors[label] = dict(log_crps=score, brier=brier, mae=loss)
        out[label] = dict(
            log_crps=float(score.mean()),
            brier=float(brier.mean()),
            mae=float(loss.mean()),
            predicted_stay=float(prob.mean()),
            predicted_below=float(h["lower"].mean()),
            coverage80_inclusive=float(
                np.mean((h["net_p10"] - 1e-6 <= net) & (net <= h["net_p90"] + 1e-6))
            ),
            width80=float(np.median(h["net_p90"] - h["net_p10"])),
        )
    out["gain"] = {
        k: paired_interval(v - errors["reweighted"][k], f.bid)
        for k, v in errors["dynamic"].items()
    }
    out["improved_both"] = all(
        out["gain"][k]["mean"] > 0 for k in ("brier", "log_crps")
    )
    out["observed_below"] = float(np.mean(net < opening))
    return out


def run(work: Path, stage: str) -> dict:
    test = stage != "dev"
    if test and load(HERE / "mixture_dev.json") != load(work / "mixture_dev.json"):
        raise ValueError("The development comparison changed")
    g = context(work, test)
    if stage == "dev":
        g = g[g.day.ge("2026-05-01") & g.released.lt("2026-07-01")]
    elif stage == "test":
        g = g[g.day.lt("2026-11-01")]
    elif stage == "november":
        g = g[g.day.ge("2026-11-01")]
    else:
        raise ValueError("Unknown stage")
    g = g.sort_values(["day", "listing_id"], ignore_index=True)
    n = len(g)
    if stage != "november":
        pos = np.random.default_rng(51103).choice(n, 3000, replace=False)
        if test:
            original = pd.read_parquet(
                work / "entry" / "predictions.parquet", columns=["listing_id"]
            )
            if not original.listing_id.equals(g.listing_id):
                raise ValueError("The chain sample does not match")
        g = g.iloc[pos].reset_index(drop=True)
    model = Lifecycle.load(work)
    opening = g.rent.to_numpy(dtype=float)
    p, q = given_opening(g, opening, model)
    logs, details = moves(g, opening, p, model, np.random.default_rng(83777))
    result = evaluate(g, logs, p, q)
    result.update(population=n, sampling=details)
    dump(work / f"mixture_{stage}.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=["dev", "test", "november"])
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    print(run(args.work, args.part))
