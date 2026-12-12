"""Consistency checks across the frozen experiment record and user-facing examples."""

import json
from pathlib import Path

import numpy as np

from rent_scm.structural import SCENARIOS, Response

HERE = Path(__file__).resolve().parents[1]
RESULTS = HERE / "results"


def test_coverage_and_sample_agree_across_fits():
    result = json.loads((RESULTS / "test.json").read_text())
    n = result["test"]["ads"]
    for variant in ("state", "minimal", "full"):
        for target in ("rent", "net"):
            obj = result[variant][target]
            assert sum(obj[k]["n"] for k in ("brooklyn", "manhattan", "queens")) == n
            assert obj["repeat"]["n"] + obj["new"]["n"] == n
            all_rows = obj["all"]
            assert np.isclose(
                all_rows["cover80"] + all_rows["above80"] + all_rows["below80"], 1
            )
            assert np.isclose(n * all_rows["log_score"], all_rows["elpd"])
    assert result["state"]["net"]["ci"]["log_score_minus_full"][0] > 0


def test_report_uses_fitted_effects_and_well_ordered_intervals():
    raw = (HERE / "report.html").read_text()
    data = json.loads(raw.split("const DATA=")[1].split(";\n/* end data */")[0])
    for name in SCENARIOS:
        response = Response.load(RESULTS, name)
        assert data["effects"][name] == [
            response.opening,
            response.net,
            *response.interval,
        ]
    assert len(data["examples"]) == 474
    for example in data["examples"]:
        assert example[3] >= 20
        assert example[7] <= example[8] <= example[9]
        assert example[11] <= example[12] <= example[13]
        assert 0 <= example[15] <= 100


def test_report_tracks_measured_returns_and_same_dynamic_paths():
    from rent_scm.package import evidence

    raw = (HERE / "report.html").read_text()
    data = json.loads(raw.split("const DATA=")[1].split(";\n/* end data */")[0])
    for key, table in evidence().items():
        assert data[key] == table
    assert len(data["returns"]) == 2 * 3 * 3
    for entry in data["returns"].values():
        assert 0 < entry["seen"] <= entry["n"]
        for k in range(3):
            assert (
                abs(
                    entry["return"][k]
                    - entry["below_5pct"][k]
                    - entry["at_least_5pct"][k]
                )
                < 2.0e-9
            )
        for k in range(2):
            assert np.isclose(
                entry["share_high_among_returns"][k] * entry["return"][k],
                entry["at_least_5pct"][k],
            )
    last = data["last"]
    weekly = data["weekly"]
    assert set(weekly["effect"]) == {"lower", "raise", "half_lower", "half_raise"}
    assert set(weekly["effect"]) == set(last["changes"])
    assert np.isclose(
        weekly["baseline_supported"]["gross"][-1], last["baseline"]["stopped"]
    )
    result = json.loads((RESULTS / "endpoint_test.json").read_text())
    assert result["supported"] == weekly["supported"]
    for key, outcome in last["changes"].items():
        assert np.isclose(weekly["effect"][key]["exit"][-1]["mean"], outcome["exit"])
        assert np.isclose(
            weekly["effect"][key]["log_gross"][-1]["mean"], outcome["log_stopped"]
        )
        parts = result["interventions"][key]["components"]
        assert np.isclose(sum(x["mean"] for x in parts.values()), outcome["log_net"])
    assert result["abduction"]["n"] == result["rows"]
    assert result["abduction"]["max_weekly_dollar_error"] < 1e-6


def test_calendar_and_later_availability_have_the_same_denominators():
    a = json.loads((RESULTS / "calendar_check.json").read_text())
    b = json.loads((RESULTS / "availability.json").read_text())
    for key in ("explicit", "broad"):
        assert a[key]["main"]["by_group"] == b[key]["by_group"]
        assert len(a[key]["calendar"]) == 45
        assert a[key]["diagnostic"]["absolute_rank"] == 1
        rows = b[key]["outcomes"]

        def means(k):
            return np.array(rows[k]["means"])

        np.testing.assert_allclose(
            means("departed"),
            sum(
                means(k)
                for k in [
                    "contract_or_rented",
                    "removed",
                    "temporary",
                    "review",
                    "other_status",
                ]
            ),
        )
        for h in (0, 7, 28):
            np.testing.assert_allclose(
                means("gone_before")
                + means(f"live_raise_{h}")
                + means(f"live_other_{h}")
                + means(f"absent_{h}"),
                1.0,
            )
            np.testing.assert_allclose(
                means(f"new_absence_{h}")
                + means("departed")
                - means(f"resumed_active_{h}"),
                means(f"absent_{h}"),
            )


def test_opening_selection_uses_the_development_gate_and_all_listings():
    study = json.loads((RESULTS / "chain_test.json").read_text())
    dev = json.loads((RESULTS / "chain_dev.json").read_text())
    counts = json.loads((RESULTS / "path_test.json").read_text())["2026-07-01"]
    assert study["all_openings"] == counts["openings"] == study["reconstruction"]["n"]
    assert study["active"] == counts["usable"]
    assert study["active"] + study["reconstruction"]["direct"] == counts["openings"]
    assert study["reconstruction"]["max_dollar_error"] < 0.0001
    for results in (study, dev):
        for key in ("conditional", "blind"):
            row = results[key]
            assert row["selected"] == all(
                row["dynamic"][metric] < row["static"][metric]
                for metric in ("crps_mean", "stay_fair_brier")
            )
        for scenario in results["interventions"].values():
            delta = sum(c["mean"] for c in scenario["components"].values())
            assert np.isclose(delta, scenario["log_net"]["mean"])
    assert dev["conditional"]["selected"] and not dev["blind"]["selected"]


def test_independent_archive_computations_match_exactly():
    val = json.loads((RESULTS / "index_check.json").read_text())
    for name in ("replay", "context"):
        assert val[name]["max_absolute"] == 0 and val[name]["unequal"] == 0
    assert val["replay"]["fields"] == 63
    assert val["context"]["fields"] == 58
    old = json.loads((RESULTS / "numerical.json").read_text())
    assert old["price"]["fraction"] < 0.02
    assert old["first_day"]["unequal"] == 0
    for split in ("july_november", "december"):
        for comparison in old[split].values():
            assert comparison["grouped"]["n"] == comparison["archived"]["n"]
            assert (
                abs(comparison["grouped"]["mdape"] - comparison["archived"]["mdape"])
                < 0.0001
            )
