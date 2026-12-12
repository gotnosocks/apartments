import numpy as np
import pytest

from rent_scm.atoms import stationary
from rent_scm.lifecycle import inputs, shocks
from rent_scm.mixture import forecast, mixture_score, moves, quantiles
from rent_scm.tests.test_lifecycle import fake, sample


def test_mixture_crps_integrates_both_cross_terms_and_omits_self_pairs():
    x = np.array([[1.0, 2.0, 3.0], [3.0, 7.0, 8.0]])
    first = np.array([2.0, 6.0])
    truth = np.array([0.5, 4.0])
    for p in (0.0, 0.2, 0.6, 1.0):
        score = mixture_score(first, truth, x, np.array([p, p]))
        for i, (o, y, v) in enumerate(zip(first, truth, x, strict=True)):
            abs_y = p * abs(o - y) + (1 - p) * np.abs(v - y).mean()
            g = [abs(t - s) for j, t in enumerate(v) for k, s in enumerate(v) if j != k]
            target = abs_y - 0.5 * (
                (1 - p) ** 2 * np.mean(g) + 2 * p * (1 - p) * np.abs(v - o).mean()
            )
            assert score[i] == pytest.approx(target)


def test_left_continuous_quantile_preserves_the_atom():
    a = np.array([0.0, 0.0])
    z = np.array([[-1.0, 2.0], [-2.0, 3.0]])
    p = np.array([1.0, 0.8])
    np.testing.assert_array_equal(
        quantiles(a, z, p), [[0.0, 0.0, 0.0], [-2.0, 0.0, 0.0]]
    )
    f = forecast(np.exp(a), z, p)
    np.testing.assert_allclose(f["lower"] + f["unchanged"] + f["higher"], 1.0)
    np.testing.assert_allclose(f["net_p50"], 1.0)


def test_rejection_retains_the_law_given_an_actual_change():
    f = sample()
    m = fake()
    o = f.rent.to_numpy()
    p = stationary(f, o, m).net.to_numpy()
    rng = np.random.default_rng(499)
    logs, counts = moves(f, o, p, m, rng, k=3000, block=2149)
    assert counts["attempts"] >= counts["retained"] == 9000
    assert np.all(logs != np.log(o)[:, None])
    n = 20000
    all_net = m.run(inputs(f, n), o.repeat(n), shocks(n * len(o), rng))["net"].reshape(
        len(o), n
    )
    a = forecast(o, logs, p)
    np.testing.assert_allclose(
        a["lower"], (all_net < o[:, None]).mean(axis=1), atol=0.025
    )
    np.testing.assert_allclose(a["mean_net"], all_net.mean(axis=1), rtol=0.02)
