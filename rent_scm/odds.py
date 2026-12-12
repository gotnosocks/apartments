"""Query the effect of redrawing opening prices with different odds of exceeding the median."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from .evaluate import dump, load
from .incremental import analyze, influence_ratio, interval
from .prepare import WORK, verify

HERE = Path(__file__).with_name("results")
COLUMNS = [
    "above",
    "opening",
    "gross_revision",
    "discount",
    "entered",
    "exit_by_28",
    "concession",
    "net",
]


def records(work: Path) -> pd.DataFrame:
    score = work / "policy_scores.parquet"
    verify(score, load(HERE / "policy_record.json")[score.name])
    d = pd.read_parquet(score)
    if not d.listing_id.is_unique or len(d) != load(HERE / "policy_main.json")["n"]:
        raise ValueError("Unexpected policy records")
    return d


def contrasts(d: pd.DataFrame, low: float, high: float) -> tuple[dict, pd.DataFrame]:
    if not 0.2 <= low < high <= 5:
        raise ValueError("Specify ordered odds multipliers between 0.2 and 5")
    return analyze(
        d,
        d.above.to_numpy(),
        d.p_above.to_numpy(),
        d[COLUMNS],
        d[["m0_" + k for k in COLUMNS]].to_numpy(),
        d[["m1_" + k for k in COLUMNS]].to_numpy(),
        high=high,
        low=low,
    )


def covariance(d: pd.DataFrame, s: pd.DataFrame) -> dict:
    """Two-dimensional cluster covariance for changing the sensitivity parameter."""
    v = s[["net", "above"]]
    clusters = (v - v.mean()).groupby(d.area).sum().to_numpy()
    c = len(clusters)
    cov = (clusters.T @ clusters) * c / (c - 1) / len(d) ** 2
    return dict(critical=float(t.ppf(0.975, c - 1)), cov=cov.tolist())


def chart(work: Path) -> dict:
    f = records(work)
    data = {}
    baseline = load(HERE / "policy_main.json")
    for name in ("all", "manhattan", "brooklyn", "queens"):
        d = f if name == "all" else f[f.boro == name].reset_index(drop=True)
        expected = baseline if name == "all" else baseline["by_boro"][name]
        r, diff = contrasts(d, 0.5, 2.0)
        for k in COLUMNS:
            np.testing.assert_allclose(
                expected["estimates"][k]["mean"], r["estimates"][k]["mean"], atol=1e-12
            )
        scores = d[["score_" + k for k in COLUMNS]].to_numpy()
        np.testing.assert_allclose(diff.to_numpy(), scores, atol=1e-12)
        params = covariance(d, diff)
        for v in r["estimates"]["sensitivity"]:
            h = np.array([1.0, -v["bias"]])
            half = params["critical"] * np.sqrt(h @ np.array(params["cov"]) @ h)
            np.testing.assert_allclose(
                v["net"]["mean"] + half, v["net"]["area"]["hi"], atol=1e-12
            )
        data[name] = dict(
            n=len(d),
            **params,
            low=r["estimates"]["above"]["low"],
            high=r["estimates"]["above"]["high"],
            **{k: r["estimates"][k]["mean"] for k in COLUMNS},
        )
    dump(work / "odds.json", data)
    return data


def simulate(d: pd.DataFrame, low: float, high: float, bias: float) -> dict:
    if not np.isfinite(bias) or abs(bias) > 1:
        raise ValueError("Use a bias in log dollars, e.g. 0.02 for two log points")
    r, s = contrasts(d, low, high)
    y = r["estimates"]
    net = s.net.to_numpy() - bias * s.above.to_numpy()
    shift = interval(net, d)
    ratio = interval(influence_ratio(net, s.opening.to_numpy()), d)

    def amount(key):
        return {
            k: float(np.exp(d.benchmark.mean() + y[key][k]))
            for k in ("low", "high", "natural")
        }

    return dict(
        n=len(d),
        odds=[low, high],
        share_above_median={k: y["above"][k] for k in ("low", "high", "natural")},
        geometric_opening=amount("opening"),
        geometric_net_before_bias_adjustment=amount("net"),
        log_opening_difference=y["opening"]["mean"],
        log_gross_revision_difference=y["gross_revision"]["mean"],
        log_discount_difference=y["discount"]["mean"],
        shift_in_concession_probability=y["concession"]["mean"],
        shift_in_active_first_night_and_exit_by_day_28=y["exit_by_28"]["mean"],
        bias_log_gap=bias,
        log_net_difference=shift,
        percent_net_difference=100 * float(np.expm1(shift["mean"])),
        percent_net_interval_by_area=[
            100 * float(np.expm1(shift["area"][k])) for k in ("lo", "hi")
        ],
        ratio_of_log_differences=ratio,
        log_bias_needed_for_zero=y["bias_for_zero"]["mean"],
        support=r["support"],
        interpretation="Stochastic alternatives within the recorded three-borough cohort. The bias adjusts the net contrast only. Earlier duration differed by today's pricing choice. A causal interpretation depends on residual confounding, valid measurement, selection and interference assumptions.",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--chart", action="store_true")
    ap.add_argument("--low", type=float, default=0.5)
    ap.add_argument("--high", type=float, default=2.0)
    ap.add_argument("--bias", type=float, default=0.0)
    ap.add_argument("--borough", choices=["manhattan", "brooklyn", "queens"])
    args = ap.parse_args()
    if args.chart:
        chart(args.work)
    else:
        data = records(args.work)
        if args.borough:
            data = data[data.boro.eq(args.borough)].reset_index(drop=True)
        try:
            result = simulate(data, args.low, args.high, args.bias)
        except ValueError as e:
            ap.error(str(e))
        print(json.dumps(result, indent=2, allow_nan=False))
