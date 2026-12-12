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
