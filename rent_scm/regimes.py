"""Counterfactual states for a matched June 4 listing opportunity.

Distributions at separate horizons do not determine joint outcomes across
worlds. This module supplies one explicit structural realization and all-
coupling bounds. The amount of attribution is a user assumption.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .evaluate import dump, load
from .prepare import WORK

HERE = Path(__file__).with_name("results")
STATES = ("earlier_exit", "absent", "higher_live", "other_live")
EXIT_STATES = (
    "contract_or_rented",
    "removed",
    "temporary",
    "review",
    "other_status",
    "no_two_day_exit",
)


def margins(
    study: dict, horizon: int, unit: bool = False, detail: bool = False
) -> np.ndarray:
    """Observed marginal probabilities in the six matched year-by-exposure groups."""
    v = study["outcomes"]
    if detail:
        # No two-day exit includes those who left before Tuesday.
        means = np.array([v[k]["means"] for k in EXIT_STATES[:-1]])
        a = np.vstack([means, 1.0 - np.array(v["departed"]["means"])])
    else:
        if horizon not in (0, 7, 28):
            raise ValueError("Use 0, 7 or 28 days after June 11")
        fields = (
            ["unit_absent", "unit_raise", "unit_other"]
            if unit
            else ["absent", "live_raise", "live_other"]
        )
        a = np.array(
            [
                v[k]["means"]
                for k in ["gone_before", *[f"{p}_{horizon}" for p in fields]]
            ]
        )
    if a.shape[1] != 6 or not np.isfinite(a).all() or a.min() < 0:
        raise ValueError("Invalid empirical state probabilities")
    np.testing.assert_allclose(a.sum(axis=0), 1.0, rtol=0, atol=1e-12)
    return a


def identify(a: np.ndarray, previous: bool) -> tuple[np.ndarray, np.ndarray, float]:
    """Report feasibility of the additive counterfactual before any sampling."""
    q = a[:, 3]
    gap = a[:, 1::2] - a[:, ::2]
    effect = gap[:, 1] - (gap[:, 0] if previous else 0.5 * (gap[:, 0] + gap[:, 2]))
    # q - fraction * effect must stay nonnegative. Sum is exactly one by design.
    pos = effect > 0
    max_fraction = min(1.0, float(np.min(q[pos] / effect[pos], initial=1.0)))
    return q, effect, max_fraction


def coupling(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Maximize agreement. Allocate residual flows by independent surplus and deficit."""
    keep = np.minimum(p, q)
    mass = (q - keep).sum()
    table = np.diag(keep)
    if mass > 0:
        table += np.outer(p - keep, q - keep) / mass
    np.testing.assert_allclose(table.sum(axis=0), q, atol=1e-12, rtol=0)
    np.testing.assert_allclose(table.sum(axis=1), p, atol=1e-12, rtol=0)
    return table


def paired_states(
    matrix: np.ndarray, shocks: np.ndarray, factual: int | None = None
) -> np.ndarray:
    """Return [no differential shock, observed regime] indices for a shared rank.

    Selecting a factual state conditions the same rank law on the appropriate
    column. Rows and columns refer to economic states with no ordinal ranking.
    """
    u = np.asarray(shocks)
    if (
        u.ndim != 1
        or not np.isfinite(u).all()
        or (u < 0).any()
        or (u >= 1).any()
        or matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or (matrix < 0).any()
        or not np.isclose(matrix.sum(), 1)
    ):
        raise ValueError("Need a valid four-state joint law and ranks in [0,1)")
    weights = matrix.copy()
    if factual is not None:
        if factual not in range(4) or weights[:, factual].sum() == 0:
            raise ValueError("Factual state has no support")
        weights[:, np.arange(4) != factual] = 0
    cdf = np.cumsum(weights.ravel())
    index = np.searchsorted(cdf / cdf[-1], u, side="right")
    return np.column_stack(np.unravel_index(index, weights.shape))


def intersection(a: float, b: float) -> list[float]:
    """Sharp interval for one event under each intervention, without a coupling."""
    return [max(0.0, float(a + b - 1)), min(float(a), float(b))]


def bounds(p: np.ndarray, q: np.ndarray) -> dict:
    """Each range is sharp separately. The extremes need not all occur together."""
    return dict(
        any_different=[
            float(0.5 * np.abs(q - p).sum()),
            float(1 - max(0.0, np.max(p + q) - 1)),
        ],
        new_higher_live=intersection(1 - p[2], q[2]),
        other_live_to_higher_live=intersection(p[3], q[2]),
        new_absent_after_tuesday=intersection(1 - p[1], q[1]),
        active_to_inactive=intersection(p[2:].sum(), q[:2].sum()),
    )


def scenario(
    a: np.ndarray, fraction: float, previous: bool = False, names: tuple = STATES
) -> dict:
    """The observation is the exposed group in 2025. Alter only attribution."""
    if not (0 <= fraction <= 1):
        raise ValueError("The attribution fraction must be between zero and one")
    q, effect, ceiling = identify(a, previous)
    p = q - fraction * effect
    out = dict(
        observed=q.tolist(),
        no_differential_shock=p.tolist(),
        difference=(q - p).tolist(),
        max_fraction=ceiling,
        states=list(names),
        attribution=fraction,
        feasible=bool(np.all(p >= 0)),
        reference="2024" if previous else "average of 2024 and 2026",
        incompatible=[k for k, v in zip(names, p, strict=True) if v < 0 or v > 1],
    )
    if names == STATES and out["feasible"]:
        matrix = coupling(p, q)
        out["all_couplings"] = bounds(p, q)
        out["maximal_agreement"] = matrix.tolist()
    return out


def summary(source: dict) -> dict:
    result = {}
    for key, study in source.items():
        table = {}
        for previous in (False, True):
            comparison = "prior" if previous else "both"
            table[comparison] = dict(
                first_exit=scenario(
                    margins(study, 0, detail=True), 1, previous, EXIT_STATES
                ),
                **{
                    f"{'unit' if unit else 'same'}_{day}": scenario(
                        margins(study, day, unit), 1, previous
                    )
                    for unit in (False, True)
                    for day in (0, 7, 28)
                },
            )
        result[key] = table
    return result


def query(
    study: dict,
    horizon: int,
    unit: bool,
    previous: bool,
    fraction: float,
    factual: str | None = None,
) -> dict:
    result = scenario(margins(study, horizon, unit), fraction, previous)
    result.update(
        days_after_june11=horizon,
        includes_replacements=unit,
        sample=study["used"],
        interpretation="Fixed June 4 matched population. Earlier exit remains a separate state. Higher live means an active offer 4–20% above the start of June 10. Assumes the specified fraction of differential shifts is attributable. Probabilities and separate logical bounds exclude sampling uncertainty. No contract amounts.",
    )
    if not result["feasible"]:
        raise ValueError(
            f"Negative state probabilities for {result['incompatible']}. Maximum feasible attribution {result['max_fraction']:.6g}"
        )
    if factual is not None:
        i = STATES.index(factual)
        m = np.asarray(result["maximal_agreement"])
        s = m[:, i].sum()
        if s <= 0:
            raise ValueError("Factual state has no support")
        result["observed_state"] = factual
        result["conditional_no_shock_maximal_agreement"] = (m[:, i] / s).tolist()
        result["conditional_no_shock_bounds"] = [
            [v / s for v in intersection(t, s)] for t in m.sum(axis=1)
        ]
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    actions = ap.add_subparsers(dest="command", required=True)
    fit = actions.add_parser("audit")
    fit.add_argument("--work", type=Path, default=WORK)
    call = actions.add_parser("simulate")
    call.add_argument("--group", choices=["explicit", "broad"], default="explicit")
    call.add_argument("--days", type=int, choices=[0, 7, 28], default=7)
    call.add_argument("--attribution", type=float, required=True)
    call.add_argument("--observed-state", choices=STATES)
    call.add_argument("--include-replacements", action="store_true")
    call.add_argument("--previous-only", action="store_true")
    args = ap.parse_args()
    if args.command == "audit":
        report = summary(load(args.work / "availability.json"))
        dump(args.work / "regimes.json", report)
        print({k: v["both"]["first_exit"]["incompatible"] for k, v in report.items()})
    else:
        try:
            info = query(
                load(HERE / "availability.json")[args.group],
                args.days,
                args.include_replacements,
                args.previous_only,
                args.attribution,
                args.observed_state,
            )
        except ValueError as exc:
            ap.error(str(exc))
        print(json.dumps(info, indent=2, allow_nan=False))
