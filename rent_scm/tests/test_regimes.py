"""Check algebraic identification ranges against unconstrained transportation problems."""

import numpy as np
import pytest
from scipy.optimize import linprog

from rent_scm.evaluate import load
from rent_scm.regimes import (
    HERE,
    STATES,
    bounds,
    coupling,
    paired_states,
    query,
    summary,
)


def transport(p, q, cost):
    eq = np.vstack([np.repeat(np.eye(4), 4, axis=1), np.tile(np.eye(4), 4)])

    def solve(sign):
        fit = linprog(
            sign * cost.ravel().astype(float),
            A_eq=eq,
            b_eq=np.r_[p, q],
            bounds=(0, None),
        )
        assert fit.success
        return sign * fit.fun

    return [solve(1), solve(-1)]


@pytest.mark.parametrize(
    "p,q",
    [
        ([0.9, 0.05, 0.04, 0.01], [0.7, 0.15, 0.1, 0.05]),
        ([0.3, 0.35, 0.25, 0.1], [0.1, 0.25, 0.15, 0.5]),
        ([0, 0, 0, 1], [0, 0.5, 0.5, 0]),
        ([0.2, 0.1, 0.6, 0.1], [0.15, 0.15, 0.65, 0.05]),
    ],
)
def test_sharp_bounds_agree_with_programming(p, q):
    p, q = np.array(p), np.array(q)
    table = coupling(p, q)
    measures = bounds(p, q)
    assert np.isclose(1 - np.trace(table), measures["any_different"][0])
    i, j = np.indices((4, 4))
    for key, event in {
        "any_different": i != j,
        "new_higher_live": (i != 2) & (j == 2),
        "other_live_to_higher_live": (i == 3) & (j == 2),
        "new_absent_after_tuesday": (i != 1) & (j == 1),
        "active_to_inactive": (i >= 2) & (j < 2),
    }.items():
        np.testing.assert_allclose(measures[key], transport(p, q, event), atol=1e-12)


def test_no_shift_is_identity_and_reconstruction_uses_factual_column():
    study = load(HERE / "availability.json")["explicit"]
    u = (np.arange(10000) + 0.5) / 10000
    for share in (0, 0.5, 1):
        r = query(study, 7, False, False, share, "higher_live")
        table = np.asarray(r["maximal_agreement"])
        states = paired_states(table, u)
        np.testing.assert_allclose(
            np.bincount(states[:, 0], minlength=4) / len(u),
            r["no_differential_shock"],
            atol=2.0e-4,
        )
        np.testing.assert_allclose(
            np.bincount(states[:, 1], minlength=4) / len(u), r["observed"], atol=2.0e-4
        )
        if share == 0:
            np.testing.assert_array_equal(*states.T)
        restricted = paired_states(table, u, STATES.index("higher_live"))
        assert np.all(restricted[:, 1] == 2)
        np.testing.assert_allclose(
            np.bincount(restricted[:, 0], minlength=4) / len(u),
            r["conditional_no_shock_maximal_agreement"],
            atol=2.0e-4,
        )


def test_no_sampling_of_incompatible_state_laws():
    source = load(HERE / "availability.json")
    checked = summary(source)
    assert checked == load(HERE / "regimes.json")
    assert checked["explicit"]["both"]["first_exit"]["incompatible"] == ["removed"]
    with pytest.raises(ValueError, match="Negative"):
        query(source["broad"], 28, False, False, 1.0)
    with pytest.raises(ValueError, match="no support"):
        query(source["explicit"], 28, False, False, 1.0, "higher_live")


def test_analytical_ranges_also_hold_for_all_feasible_recorded_tables():
    for group in load(HERE / "regimes.json").values():
        for subset in group.values():
            for key, item in subset.items():
                if item["feasible"] and key != "first_exit":
                    test_sharp_bounds_agree_with_programming(
                        item["no_differential_shock"], item["observed"]
                    )
