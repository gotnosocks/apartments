"""Predictive scores for the rows a drift run predicted (`rentfrontier.drift`).

    python -m rentfrontier.drift_score RUN [--out FILE.npz] [--runs DIR]

A drift run keeps, for every row outside its training rows and every kept draw, the row's
location `pred_loc` (x beta + L(t) + eta + the mean of its unit's level u) and the sd of u,
`pred_unit_sd`. Given a draw, the row's log rent is

    y = pred_loc + pred_unit_sd z + sigma_group t,   z ~ Normal(0, 1),  t ~ StudentT(nu),

A run with noise phases (`rentfrontier.drift_building_phase`) keeps each phase's factor
`phase_scale` and each row's phase `pred_phase`, and its sigma_group above is the group's
sigma times the factor of the row's phase.

So the row's predictive density is the average over draws of a Student-t smoothed by a Normal. The
Student-t is a scale mixture of Normals: with lam ~ Gamma(nu / 2, rate nu / 2),

    y | lam ~ Normal(pred_loc, pred_unit_sd^2 + sigma_group^2 / lam),

and I integrate lam on a grid in log lam (`mixture`). The integrand is smooth in log lam
whatever the ratio of the two scales, where a quadrature over z loses the Student-t's peak
once the unit sd is a few times sigma. For each row the output holds
- `elpd`: the log predictive density at the row's own y;
- `cdf`: the predictive probability of a log rent below the row's y. For an ad on the market
  this is the share of the model's distribution under the ask, so a low value marks an ask
  that is low for the apartment;
- `q`: the predictive quantiles at `quantiles`, and `pred`, the predictive median, both from
  `SAMPLES` replicates of y per kept draw, so they carry sampling noise that `elpd` and `cdf`
  do not. With `exact` they are the roots of `cdf` instead (`rentfrontier.drift_quantiles`),
  with no sampling and no seed, as the Deals table takes them;
- `unit_sd`: the mean over draws of the sd of u, which is small for a unit with recent ads
  and sqrt(ss^2 + sd^2) for a unit with none;
- `y` and `group`, and, when the run's dataset is on disk, each row's `listing`, `building`
  and `day`.

The scores read only the run's posterior.npz, so they need no design. A block of `CHUNK` rows
takes about 1 GB for 800 kept draws.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, ndtr

from . import run as run_module

Q = (0.025, 0.05, 0.1, 0.25, 0.75, 0.9, 0.95, 0.975)
NODES = 96
# Replicates of y drawn per kept draw for `q` and `pred`, which alone are Monte Carlo. On a
# backtest of 9,346 ads with 360 kept draws, 4 replicates left 98 ads on the other side of the
# sampled 5% or 95% point from where the exact `cdf` puts them, and 32 leave 29; the time
# went from 15 s to about 40 s and the peak memory stayed at 0.6 GB.
SAMPLES = 32
CHUNK = 250


def mixture(nu, nodes: int = NODES):
    """A grid for the Student-t's mixing scale: for each nu, `lam` and the log weights
    `logw`, both (len(nu), nodes), with sum(exp(logw) f(lam)) the mean of f over
    Gamma(nu / 2, rate nu / 2). The grid is even in x = log lam, where the density is
    exp(a x - a e^x) with a = nu / 2, and the trapezoid rule on it converges fast. The
    grid starts where the density is exp(-30) of its peak, moved down by the shift a row 60
    sigma from its location gives the integrand's peak (to lam near a / (a + 1800)), and ends
    past the upper tail's exp(-a e^x)."""
    a = np.asarray(nu, float)[:, None] / 2
    if a.min() < 0.5 or a.max() > 5000:
        raise ValueError("the mixture grid is checked for nu from 1 to 10,000")
    lo = -(1.0 + 30.0 / a) - np.log1p(1800.0 / a)
    hi = np.log(1.0 + 12.0 / np.sqrt(a) + 30.0 / a)
    x = lo + (hi - lo) * np.linspace(0.0, 1.0, nodes)[None, :]
    logw = a * x - a * np.exp(x)
    logw = logw - logsumexp(logw, axis=1, keepdims=True)
    return np.exp(x), logw


def _density(y, loc, usd, sigma, lam, logw):
    """The log density and the cdf at `y` (rows,) of each draw's mixture, (draws, rows)."""
    var = usd[:, :, None] ** 2 + sigma[:, :, None] ** 2 / lam[:, None, :]
    dev = y[None, :, None] - loc[:, :, None]
    lp = logw[:, None, :] - 0.5 * (np.log(2 * np.pi * var) + dev * dev / var)
    cdf = (np.exp(logw)[:, None, :] * ndtr(dev / np.sqrt(var))).sum(axis=2)
    return logsumexp(lp, axis=2), cdf


def _cdf(y, loc, usd, sigma, lam, logw):
    """The cdf at `y` (rows,) of each draw's mixture, (draws, rows): `_density`'s cdf
    without the log density, for a caller that wants only `cdf_at`."""
    var = usd[:, :, None] ** 2 + sigma[:, :, None] ** 2 / lam[:, None, :]
    dev = y[None, :, None] - loc[:, :, None]
    return (np.exp(logw)[:, None, :] * ndtr(dev / np.sqrt(var))).sum(axis=2)


def score_cdf_at(loc, usd, sigma, nu, at, nodes=NODES) -> np.ndarray:
    """The predictive probability of a log rent below `at` for a block of rows whose
    components are `loc`, `usd` and `sigma` (draws, rows), each with noise degrees of
    freedom `nu` (draws,): `score_rows`' `cdf_at`, without its `elpd`, `q`, `pred` or
    replicates."""
    loc, usd, sigma = (np.asarray(v, float) for v in (loc, usd, sigma))
    at = np.asarray(at, float)
    lam, logw = mixture(nu, nodes)
    return _cdf(at, loc, usd, sigma, lam, logw).mean(axis=0)


def score_rows(
    loc,
    usd,
    sigma,
    nu,
    y,
    seed=0,
    nodes=NODES,
    samples=SAMPLES,
    at=None,
    exact=False,
    workers: int = 1,
) -> dict:
    """Scores for a block of rows: `loc` and `usd` (draws, rows), `sigma` (draws, rows) the
    noise scale of each row's group, `nu` (draws,), `y` (rows,). With `at` (rows,), also
    `cdf_at`, the predictive probability of a log rent below `at`. With `exact`, `q` and
    `pred` solve cdf(q) = p (`drift_quantiles.exact`, on `workers` threads) and `seed` and
    `samples` are not read."""
    loc, usd, sigma = (np.asarray(v, float) for v in (loc, usd, sigma))
    y = np.asarray(y, float)
    nu_ = np.asarray(nu, float)[:, None, None]
    lam, logw = mixture(nu, nodes)
    per_draw, cdf = _density(y, loc, usd, sigma, lam, logw)
    elpd = logsumexp(per_draw, axis=0) - np.log(loc.shape[0])
    cdf = cdf.mean(axis=0)
    if exact:
        from . import drift_quantiles

        q, pred = drift_quantiles.quantiles(loc, usd, sigma, nu, nodes, workers=workers)
    else:
        rng = np.random.default_rng(seed)
        shape = (samples, *loc.shape)
        rep = (
            loc
            + usd * rng.standard_normal(shape)
            + sigma
            * rng.standard_t(np.broadcast_to(nu_[:, :, 0], loc.shape), size=shape)
        ).reshape(-1, loc.shape[1])
        # The quantiles and the median in one pass: one sort, not two.
        quant = np.quantile(rep, (*Q, 0.5), axis=0)
        q, pred = quant[:-1].T, quant[-1]
    # `q` is kept in single precision when sampled, as it always was, and in double when
    # exact, where rounding it would move a quantile by up to 5e-7 in log rent.
    out = dict(
        elpd=elpd,
        cdf=cdf,
        q=q if exact else q.astype(np.float32),
        pred=pred,
        unit_sd=usd.mean(axis=0),
    )
    if at is not None:
        at = np.asarray(at, float)
        out["cdf_at"] = _density(at, loc, usd, sigma, lam, logw)[1].mean(axis=0)
    return out


def _workers_for(rows: int, workers: int | None) -> int:
    """The threads to score `rows` rows on: `workers` when given, else eight on a machine
    that has them for a run of more than one block and one for a small block."""
    if workers is not None:
        return max(1, int(workers))
    return min(8, os.cpu_count() or 1) if rows > CHUNK else 1


def _predicted(run_dir: Path, rows=None) -> dict:
    """The components, asks and group of every row the run at `run_dir` predicted, or of
    the subset `rows` (a boolean mask or index array over the held-out rows)."""
    z = np.load(run_dir / "posterior.npz")
    if "kept/pred_loc" not in z:
        raise SystemExit(f"{run_dir} predicted no rows")
    flat = lambda k: z["kept/" + k].reshape(-1, *z["kept/" + k].shape[2:])  # noqa: E731
    loc, usd, sig, nu = (
        flat("pred_loc"),
        flat("pred_unit_sd"),
        flat("sigma"),
        flat("nu"),
    )
    y, group = z["kept/pred_y"], z["kept/pred_group"]
    phase = factor = None
    if "kept/pred_phase" in z:
        phase, factor = z["kept/pred_phase"], flat("phase_scale")
    row_sel = None if rows is None else np.asarray(rows)
    if row_sel is not None:
        loc = loc[:, row_sel]
        usd = usd[:, row_sel]
        y = y[row_sel]
        group = group[row_sel]
        if phase is not None:
            phase = phase[row_sel]
    return dict(
        z=z,
        loc=loc,
        usd=usd,
        sig=sig,
        nu=nu,
        y=y,
        group=group,
        phase=phase,
        factor=factor,
        row_sel=row_sel,
    )


def _row_sigma(sig, group, phase, factor, sl):
    """The noise scale of the rows `sl` of each draw, with the factor of the row's noise
    phase where the run has them."""
    return (
        sig[:, group[sl]] if phase is None else sig[:, group[sl]] * factor[:, phase[sl]]
    )


def _chunks(starts, part, workers: int):
    """`part` over `starts` in order, on `workers` threads when there is more than one
    block. Each block is independent, so the order and the values do not change."""
    starts = list(starts)
    if workers > 1 and len(starts) > 1:
        with ThreadPoolExecutor(workers) as pool:
            return list(pool.map(part, starts))
    return [part(a) for a in starts]


def score_run(
    run_dir: Path,
    seed: int = 0,
    at=None,
    exact: bool = False,
    open_scale: float = 1.0,
    rows=None,
    workers: int | None = None,
) -> dict:
    """Scores for every row the run at `run_dir` predicted (or the subset `rows` when
    given, a boolean mask or index array over the held-out rows). `at` (rows,) asks for
    `cdf_at`, the predictive probability of a log rent below each row's value. `exact`
    takes the quantiles and the median from the cdf's roots, not from replicates.
    `open_scale` (> 0) scales both `pred_unit_sd` and observation `sigma` uniformly for
    held-out scoring (e.g. to calibrate closed-ad fits for wider open-market ask dispersion
    without target leakage). The `CHUNK`-row blocks are scored on `workers` threads
    (default: eight for a run of more than one block, one for a small block); each block
    keeps its own seed, so the scores do not change."""
    open_scale = float(open_scale)
    if not np.isfinite(open_scale) or open_scale <= 0:
        raise ValueError(f"open_scale must be finite and > 0, got {open_scale}")
    p = _predicted(run_dir, rows)
    z, loc, usd, sig, nu = p["z"], p["loc"], p["usd"], p["sig"], p["nu"]
    y, group, phase, factor = p["y"], p["group"], p["phase"], p["factor"]
    row_sel = p["row_sel"]
    out = {k: [] for k in ("elpd", "cdf", "q", "pred", "unit_sd")}
    if at is not None:
        out["cdf_at"] = []
        at = np.asarray(at, float)
        if row_sel is not None and len(at) != len(y):
            at = at[row_sel]

    def part(a):
        sl = slice(a, a + CHUNK)
        return score_rows(
            loc[:, sl],
            usd[:, sl] * open_scale,
            _row_sigma(sig, group, phase, factor, sl) * open_scale,
            nu,
            y[sl],
            seed + a,
            at=None if at is None else at[sl],
            exact=exact,
            # With `exact` the roots are the whole cost and `drift_quantiles` already
            # splits its blocks over `workers` threads: keep the outer loop sequential so
            # the two pools do not nest.
            workers=1 if not exact else _workers_for(len(y), workers),
        )

    starts = range(0, len(y), CHUNK)
    if exact:
        parts = [part(a) for a in starts]
    else:
        parts = _chunks(starts, part, _workers_for(len(y), workers))
    for part_out in parts:
        for k, v in part_out.items():
            out[k].append(v)
    res = {k: np.concatenate(v) for k, v in out.items()}
    res |= dict(y=y, group=group, quantiles=np.array(Q), heldout=z["heldout"])
    if open_scale != 1.0:
        res["open_scale"] = np.asarray(open_scale, dtype=np.float64)
    dataset = dataset_dir(run_dir)
    if dataset is not None:
        import pandas as pd

        frame = pd.read_parquet(
            dataset / "rows.parquet", columns=["listing_id", "building", "latest_day"]
        )[z["heldout"]]
        if row_sel is not None:
            frame = frame.iloc[row_sel]
        res |= dict(
            listing=frame.listing_id.astype(str).to_numpy().astype("U"),
            building=frame.building.astype(str).to_numpy().astype("U"),
            day=frame.latest_day.astype(str).to_numpy().astype("U"),
        )
    return res


def score_run_cdf_at(
    run_dir: Path, at=None, rows=None, workers: int | None = None
) -> np.ndarray:
    """Only `cdf_at` for every row the run at `run_dir` predicted (or the subset `rows`),
    the predictive probability of a log rent below each row's value `at` (rows,), or
    below the row's own ask when `at` is None. It reads no seed, draws no replicates and
    computes no `elpd`, `q` or `pred`: the Deals check needs only the cdf, and this is
    `score_run(..., at=...)["cdf_at"]` at a fraction of the memory and time. The `CHUNK`
    blocks are scored on `workers` threads (default: eight for a run of more than one
    block)."""
    p = _predicted(run_dir, rows)
    loc, usd, sig, nu = p["loc"], p["usd"], p["sig"], p["nu"]
    y, group, phase, factor, row_sel = (
        p["y"],
        p["group"],
        p["phase"],
        p["factor"],
        p["row_sel"],
    )
    given = at is not None
    at = np.asarray(y if not given else at, float)
    if given and row_sel is not None and len(at) != len(y):
        at = at[row_sel]

    def part(a):
        sl = slice(a, a + CHUNK)
        return score_cdf_at(
            loc[:, sl],
            usd[:, sl],
            _row_sigma(sig, group, phase, factor, sl),
            nu,
            at[sl],
        )

    starts = range(0, len(y), CHUNK)
    parts = _chunks(starts, part, _workers_for(len(y), workers))
    return np.concatenate(parts) if parts else np.empty(0)


def score_run_cdf(run_dir: Path, rows=None, workers: int | None = None) -> np.ndarray:
    """The predictive probability of a log rent below each row's own ask, `score_run`'s
    `cdf`, with no replicates and none of `score_run`'s other arrays."""
    return score_run_cdf_at(run_dir, None, rows, workers)


def stored_scores(
    run_dir: Path, held, keys=("elpd", "cdf", "q", "pred", "unit_sd", "y")
):
    """The arrays `keys` of the `pred_scores.npz` beside the run at `run_dir` when it
    scores the run's own held-out rows `held`, else None. A reader that needs one of them
    can skip the 15 minutes `score_run` takes on a market run, and a file of other rows,
    or of a calibrated fit, is ignored rather than trusted."""
    path = run_dir / "pred_scores.npz"
    if not path.exists():
        return None
    with np.load(path) as z:
        keys = tuple(keys)
        files = set(z.files)
        if any(k not in files for k in keys):
            return None
        if "open_scale" in files and float(z["open_scale"]) != 1.0:
            return None
        held = np.asarray(held)
        mask = held.astype(bool) if held.dtype == bool else None
        if "heldout" in files:
            stored = np.asarray(z["heldout"])
            if stored.dtype == bool:
                if mask is None or not np.array_equal(stored, mask):
                    return None
            elif mask is None or not np.array_equal(
                np.asarray(stored, np.int64), np.flatnonzero(mask)
            ):
                # The run kept its held-out rows as indices; compare them as such.
                return None
        rows = int(mask.sum()) if mask is not None else len(held)
        if any(len(z[k]) != rows for k in keys):
            return None
        return {k: np.array(z[k]) for k in keys}


def dataset_dir(run_dir: Path) -> Path | None:
    """The folder of the run's dataset: the path its `result.json` names or, for a fit that
    ran on another machine, the dataset of that name in this machine's datasets folder. A
    folder counts only when its manifest's rows hash is the one the run recorded, so a
    rebuilt dataset of the same name is not taken for the run's. None when neither does."""
    result = run_dir / "result.json"
    if not result.exists():
        return None
    record = json.loads(result.read_text())
    named, want = Path(record["dataset"]), record.get("dataset_observations_sha256")
    for folder in (named, run_module.RUNS.parent / "datasets" / named.name):
        manifest = folder / "manifest.json"
        if (
            want is None
            or not manifest.exists()
            or not (folder / "rows.parquet").exists()
        ):
            continue
        if json.loads(manifest.read_text()).get("rows_sha256") == want:
            return folder
    return None


def summary(res: dict) -> dict:
    """The run's headline scores: total elpd, RMSE and bias of the predictive median, and
    the central intervals' coverage."""
    y, q = res["y"], res["q"]
    cover = {
        "50": float(np.mean((y >= q[:, 3]) & (y <= q[:, 4]))),
        "80": float(np.mean((y >= q[:, 2]) & (y <= q[:, 5]))),
        "90": float(np.mean((y >= q[:, 1]) & (y <= q[:, 6]))),
        "95": float(np.mean((y >= q[:, 0]) & (y <= q[:, 7]))),
    }
    err = y - res["pred"]
    return {
        "rows": int(len(y)),
        "elpd": float(res["elpd"].sum()),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "median_abs_error": float(np.median(np.abs(err))),
        "bias": float(np.mean(err)),
        "coverage": cover,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run")
    p.add_argument("--out")
    p.add_argument("--runs", default=str(run_module.RUNS))
    p.add_argument(
        "--open-scale",
        type=float,
        default=1.0,
        help="uniform scale multiplier (>0) applied to unit_sd and sigma during scoring",
    )
    args = p.parse_args(argv)
    run_dir = Path(args.runs) / args.run
    res = score_run(run_dir, open_scale=args.open_scale)
    out = Path(args.out) if args.out else run_dir / "pred_scores.npz"
    np.savez_compressed(out, **res)
    print(json.dumps(summary(res), indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
