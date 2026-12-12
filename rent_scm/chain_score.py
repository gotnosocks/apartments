"""Compare the dynamic and two-price mechanisms at the same information time."""

import numpy as np
import pandas as pd

from .entry import design
from .joint import Revision, common
from .lifecycle import Lifecycle, inputs, shocks, verify_reconstruction
from .projection import scores
from .trajectory import paired_interval, support


def direct(
    f: pd.DataFrame, cal: dict, joint: dict, rng: np.random.Generator, k: int
) -> tuple:
    """Same opening ranks for both unconditional predictions. Withhold all later outcomes."""
    edges, a, b, h, *_ = common(f, cal, joint["offset"])
    first = np.empty((len(f), k))
    sampled = np.empty_like(first)
    conditional = np.empty_like(first)
    beyond = 0
    for i, v in enumerate(np.log(f.rent.to_numpy(dtype=float))):
        pair = Revision(edges[i], a[i], b[i], h[i], joint["rho"])
        first[i], sampled[i] = pair.sample(rng, k)
        conditional[i] = pair.conditional(np.full(k, v), rng)
        if (
            v < edges[i, np.flatnonzero(a[i])[0]]
            or v > edges[i, np.flatnonzero(a[i])[-1] + 1]
        ):
            beyond += 1
    return np.exp(first), np.exp(sampled), np.exp(conditional), beyond


def compare(
    f: pd.DataFrame, law: Lifecycle, first: np.ndarray, simple: np.ndarray, u: tuple
) -> tuple:
    k = first.shape[1]
    x = inputs(f, k)
    draws = law.run(x, first.ravel(), u)
    target = f.net.to_numpy(dtype=float)
    opening = f.rent.to_numpy(dtype=float)
    tables = {}
    stats = {}
    for name, amount in (
        ("no_movement", first),
        ("static", simple),
        ("dynamic", draws["net"].reshape(-1, k)),
    ):
        tables[name], stats[name] = scores(amount, target, opening, first)
    tables["improvements"] = {
        name: {
            key: paired_interval(baseline[key] - stats["dynamic"][key], f.bid)
            for key in baseline
        }
        for name, baseline in stats.items()
        if name != "dynamic"
    }
    tables["selected"] = all(
        tables["dynamic"][key] < tables["static"][key]
        for key in ("crps_mean", "stay_fair_brier")
    )
    return tables, draws


def intervention(a: dict, b: dict, g: pd.DataFrame, keep: np.ndarray, k: int) -> dict:
    """The early contribution is direct-to-gross outside the weekly risk set."""

    def estimate(x):
        return paired_interval(x.reshape(len(g), k).mean(axis=1)[keep], g.bid[keep])

    move = {key: np.log(b[key] / a[key]) for key in ("opening", "gross", "net")}
    early = b["early_or_direct"] - a["early_or_direct"]
    discount = a["discount"] - b["discount"]
    parts = dict(
        opening=move["opening"],
        first_day_or_direct=early,
        later_gross=move["gross"] - move["opening"] - early,
        discount=discount,
    )
    np.testing.assert_allclose(sum(parts.values()), move["net"], atol=1e-10)
    return dict(
        net=estimate(b["net"] - a["net"]),
        log_net=estimate(move["net"]),
        log_gross=estimate(move["gross"]),
        entered=estimate(b["entered"].astype(float) - a["entered"]),
        entered_and_exited=estimate(
            b["entered_and_exited"].astype(float) - a["entered_and_exited"]
        ),
        discounted=estimate(b["discounted"].astype(float) - a["discounted"]),
        components={key: estimate(x) for key, x in parts.items()},
    )


def evaluate(
    f: pd.DataFrame,
    law: Lifecycle,
    cal: dict,
    joint: dict,
    ranges: dict,
    test: bool,
    k: int = 96,
) -> dict:
    eligible = f.p0.notna().to_numpy()
    opening = f.rent.to_numpy(dtype=float)
    prob = law.entry.prob("active", design(f, opening))[:, 1]
    report = dict(
        all_openings=len(f),
        active=int(eligible.sum()),
        entered_rate=float(eligible.mean()),
        entered_predicted=float(prob.mean()),
        entered_brier=float(((prob - eligible) ** 2).mean()),
        n_by_boro=f.boro.value_counts().to_dict(),
    )
    if not test:
        f = f[f.end_day + pd.Timedelta(days=7) < "2026-07-01"].reset_index(drop=True)
    report["reconstruction"] = verify_reconstruction(f, law)
    rng = np.random.default_rng(51103)
    g = f.iloc[rng.choice(len(f), min(len(f), 3000), replace=False)].reset_index(
        drop=True
    )
    o = g.rent.to_numpy(dtype=float)
    known = np.repeat(o[:, None], k, axis=1)
    first, sampled, conditional, beyond = direct(g, cal, joint, rng, k)
    u = shocks(len(g) * k, rng)
    known_table, natural = compare(g, law, known, conditional, u)
    blind_table, _ = compare(g, law, first, sampled, u)
    keep = support(g.assign(p0=o), ranges, (-0.05, 0.05))
    report.update(
        released_or_test=len(f),
        sample=len(g),
        draws=k,
        opening_outside_grid=beyond,
        conditional=known_table,
        blind=blind_table,
        supported=int(keep.sum()),
        actual=dict(
            stay=float((o == g.net).mean()),
            mean_net=float(g.net.mean()),
            discounted=float((g.net < g.gross).mean()),
        ),
        supported_baseline={
            name: float(natural[name].reshape(-1, k).mean(axis=1)[keep].mean())
            for name in (
                "net",
                "gross",
                "entered",
                "entered_and_exited",
                "discounted",
                "opening",
            )
        },
    )
    report["interventions"] = {}
    x = inputs(g, k)
    settings = [("raise", 0.05, 1.0)]
    if test:
        settings.extend(
            [
                ("half_raise", 0.05, 0.5),
                ("lower", -0.05, 1.0),
                ("half_lower", -0.05, 0.5),
            ]
        )
    for name, change, sensitivity in settings:
        alt = law.run(x, known.ravel(), u, change, sensitivity)
        report["interventions"][name] = intervention(natural, alt, g, keep, k)
    return report
