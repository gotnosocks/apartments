import numpy as np
import pytest
from scipy import integrate, stats

from rentfrontier import drift_score


def test_scores_match_a_plain_student_t_without_a_unit_sd():
    rng = np.random.default_rng(0)
    draws, rows = 50, 30
    loc = 8 + 0.01 * rng.standard_normal((draws, rows))
    sigma = np.full((draws, rows), 0.1)
    nu = np.full(draws, 4.0)
    y = 8 + 0.1 * rng.standard_normal(rows)
    out = drift_score.score_rows(loc, np.zeros((draws, rows)), sigma, nu, y)
    want = np.log(stats.t.pdf((y - loc) / sigma, 4.0).mean(0) / 0.1)
    np.testing.assert_allclose(out["elpd"], want, atol=1e-7)
    np.testing.assert_allclose(
        out["cdf"], stats.t.cdf((y - loc) / sigma, 4.0).mean(0), atol=1e-8
    )


@pytest.mark.parametrize("nu", [2.2, 4.0, 30.0])
def test_scores_match_the_integral_at_every_ratio_of_the_scales(nu):
    """A narrow Student-t inside a wide Normal, the two alike, and the reverse, at the
    centre and far out: a 21-node rule over the Normal lost up to 0.67 nats a row at
    sigma / unit sd = 1 / 6."""
    cases = [
        (sigma, usd, off)
        for sigma, usd in ((0.02, 0.12), (0.03, 0.1), (0.05, 0.05), (0.08, 0.01))
        for off in (0.0, 0.4, 1.7, 6.0, 25.0)
    ]
    sigma, usd, off = (np.array(v)[None, :] for v in zip(*cases))
    y = 8 + off[0] * np.hypot(sigma[0], usd[0])
    loc = np.full_like(sigma, 8.0)
    out = drift_score.score_rows(loc, usd, sigma, np.array([nu]), y, at=y - 0.03)
    for i, (s, u, _) in enumerate(cases):
        dens = lambda e, s=s, u=u, v=y[i]: (
            stats.t.pdf(e / s, nu)
            / s
            * stats.norm.pdf(  # noqa: E731
                v - 8 - e, 0, u
            )
        )
        mass = lambda e, s=s, u=u, v=y[i]: (
            stats.t.pdf(e / s, nu)
            / s
            * stats.norm.cdf(  # noqa: E731
                v - 8 - e, 0, u
            )
        )
        pts = [0.0, y[i] - 8]
        want = sum(
            integrate.quad(dens, a, b, limit=400, epsabs=0, epsrel=1e-10)[0]
            for a, b in zip([-np.inf, *sorted(pts)], [*sorted(pts), np.inf])
        )
        cdf = sum(
            integrate.quad(mass, a, b, limit=400, epsabs=1e-13, epsrel=1e-10)[0]
            for a, b in zip([-np.inf, *sorted(pts)], [*sorted(pts), np.inf])
        )
        assert abs(out["elpd"][i] - np.log(want)) < 2e-5, (cases[i], out["elpd"][i])
        assert abs(out["cdf"][i] - cdf) < 2e-6, (cases[i], out["cdf"][i], cdf)
    assert (out["cdf_at"] <= out["cdf"]).all() and (out["cdf_at"] < out["cdf"]).any()


def test_unit_sd_widens_the_predictive_distribution():
    rng = np.random.default_rng(1)
    draws, rows = 400, 200
    loc = np.full((draws, rows), 8.0)
    sigma = np.full((draws, rows), 0.05)
    usd = np.full((draws, rows), 0.1)
    nu = np.full(draws, 2000.0)
    # y drawn from the model: the intervals cover at their nominal rates and the cdf is flat.
    y = 8 + 0.1 * rng.standard_normal(rows) + 0.05 * rng.standard_normal(rows)
    out = drift_score.score_rows(loc, usd, sigma, nu, y, samples=8)
    width = out["q"][:, 6] - out["q"][:, 1]
    sd = np.hypot(0.1, 0.05)
    np.testing.assert_allclose(width.mean(), 2 * 1.645 * sd, rtol=0.05)
    assert 0.35 < out["cdf"].mean() < 0.65
    # The density is close to a Normal's with the joined variance.
    want = stats.norm.logpdf(y, 8.0, sd)
    assert np.abs(out["elpd"] - want).max() < 0.01
    res = out | dict(y=y)
    s = drift_score.summary(res)
    assert s["rows"] == rows and 0.8 < s["coverage"]["90"] <= 1.0


def test_more_replicates_bring_the_quantiles_to_the_exact_cdf():
    # `q` is sampled and `cdf` is exact: the share of the distribution below a sampled
    # quantile nears the quantile's level as the replicates grow, and elpd and cdf do not
    # depend on the replicates or the seed.
    rng = np.random.default_rng(2)
    draws, rows = 300, 60
    loc = 8 + 0.03 * rng.standard_normal((draws, rows))
    usd = np.full((draws, rows), 0.08)
    sigma = np.full((draws, rows), 0.05)
    nu = np.full(draws, 3.0)
    y = np.full(rows, 8.0)
    assert drift_score.SAMPLES >= 32
    miss = {}
    for samples in (4, drift_score.SAMPLES):
        out = drift_score.score_rows(loc, usd, sigma, nu, y, seed=5, samples=samples)
        at = drift_score.score_rows(loc, usd, sigma, nu, y, at=out["q"][:, 1])
        np.testing.assert_array_equal(at["elpd"], out["elpd"])
        np.testing.assert_array_equal(at["cdf"], out["cdf"])
        miss[samples] = np.sqrt(np.mean((at["cdf_at"] - 0.05) ** 2))
    assert miss[drift_score.SAMPLES] < 0.6 * miss[4]
    assert miss[drift_score.SAMPLES] < 0.004


def test_score_run_open_scale_widens_predictive_intervals(tmp_path):
    rng = np.random.default_rng(7)
    draws, rows = 80, 40
    loc = np.full((draws, rows), 8.0)
    usd = np.full((draws, rows), 0.06)
    sigma = np.full((draws, 2), 0.04)
    nu = np.full(draws, 6.0)
    y = 8.0 + 0.08 * rng.standard_normal(rows)
    np.savez(
        tmp_path / "posterior.npz",
        **{
            "kept/pred_loc": loc[None],
            "kept/pred_unit_sd": usd[None],
            "kept/sigma": sigma[None],
            "kept/nu": nu[None],
            "kept/pred_y": y,
            "kept/pred_group": np.zeros(rows, dtype=np.int64),
        },
        heldout=np.ones(rows, dtype=bool),
    )
    base = drift_score.score_run(tmp_path, seed=1, exact=True)
    wide = drift_score.score_run(tmp_path, seed=1, exact=True, open_scale=1.12)
    assert "open_scale" not in base
    assert float(wide["open_scale"]) == pytest.approx(1.12)
    np.testing.assert_allclose(wide["pred"], base["pred"], atol=1e-6)
    np.testing.assert_allclose(
        wide["q"][:, 5] - wide["q"][:, 2],
        1.12 * (base["q"][:, 5] - base["q"][:, 2]),
        rtol=1e-5,
    )
    with pytest.raises(ValueError, match="open_scale"):
        drift_score.score_run(tmp_path, open_scale=0.0)


def _many_rows_posterior(tmp_path, rows=20, draws=6, groups=3):
    """A run whose held-out rows span several `CHUNK` blocks at a small CHUNK."""
    rng = np.random.default_rng(11)
    loc = 8 + rng.normal(0, 0.2, (draws, rows))
    usd = np.full((draws, rows), 0.08)
    sigma = rng.uniform(0.03, 0.1, (draws, groups))
    nu = rng.uniform(3, 9, draws)
    y = 8 + rng.normal(0, 0.3, rows)
    np.savez(
        tmp_path / "posterior.npz",
        **{
            "kept/pred_loc": loc[None],
            "kept/pred_unit_sd": usd[None],
            "kept/sigma": sigma[None],
            "kept/nu": nu[None],
            "kept/pred_y": y,
            "kept/pred_group": np.arange(rows) % groups,
        },
        heldout=np.ones(rows, dtype=bool),
    )
    return loc, usd, sigma, nu, y


@pytest.mark.parametrize("exact", [False, True])
def test_score_run_on_threads_matches_one_thread(tmp_path, monkeypatch, exact):
    monkeypatch.setattr(drift_score, "CHUNK", 7)
    _many_rows_posterior(tmp_path)
    one = drift_score.score_run(tmp_path, seed=3, exact=exact, workers=1)
    many = drift_score.score_run(tmp_path, seed=3, exact=exact, workers=4)
    for k in ("elpd", "cdf", "q", "pred", "unit_sd"):
        np.testing.assert_allclose(many[k], one[k], rtol=0, atol=1e-12)


def test_score_run_cdf_at_only_matches_score_run(tmp_path, monkeypatch):
    monkeypatch.setattr(drift_score, "CHUNK", 7)
    _, _, _, _, y = _many_rows_posterior(tmp_path)
    at = y + 0.01
    full = drift_score.score_run(tmp_path, at=at)
    only = drift_score.score_run_cdf_at(tmp_path, at)
    np.testing.assert_allclose(only, full["cdf_at"], rtol=0, atol=1e-12)
    # The row's own cdf, without the sampled quantiles.
    np.testing.assert_array_equal(drift_score.score_run_cdf(tmp_path), full["cdf"])
    # And on more than one thread.
    np.testing.assert_array_equal(
        drift_score.score_run_cdf_at(tmp_path, at, workers=4), only
    )


def test_stored_scores_are_read_only_when_they_are_the_runs_rows(tmp_path):
    _, _, _, _, _ = _many_rows_posterior(tmp_path)
    saved = drift_score.score_run(tmp_path)
    np.savez(tmp_path / "pred_scores.npz", **saved)
    got = drift_score.stored_scores(tmp_path, saved["heldout"], ("cdf",))
    np.testing.assert_array_equal(got["cdf"], saved["cdf"])
    other = saved["heldout"].copy()
    other[0] = not other[0]
    assert drift_score.stored_scores(tmp_path, other) is None
    # A calibrated score of the same rows is not the score of this run.
    np.savez(tmp_path / "pred_scores.npz", **saved, open_scale=np.float64(1.1))
    assert drift_score.stored_scores(tmp_path, saved["heldout"]) is None
