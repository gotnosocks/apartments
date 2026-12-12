"""Score the pre-existing forecasts against two follow-ups without changing their inputs."""

import csv
import json
from pathlib import Path
import sys
import tempfile

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "frozen-market-2026-12-12"))
from score import PAIRS, check, sha256
from intraday import D, F


def observed(path):
    m = json.loads((path / "manifest.json").read_text())
    assert m["outcomes_sha256"] == sha256(path / "outcomes.parquet")
    return {
        r["listing_id"]: (r["followup_ask"], r["off_day"])
        for r in pq.read_table(path / "outcomes.parquet").to_pylist()
        if r["reason"] == "observed"
    }


def partition(base, code, run):
    old = observed(D / ("y-" + code))
    new = observed(base / ("y-" + code))
    common = old.keys() & new.keys()
    assert all(old[k] == new[k] for k in common)
    saved = HERE.parent / "frozen-market-2026-12-12" / f"score-{code}.csv"
    prior = list(csv.DictReader(saved.open()))
    for source, day, label, members in [
        (D, "2026-12-11", "removed", old.keys() - common),
        (base, "2026-12-12", "new", new.keys() - common),
    ]:
        scores = check(source, code, run, {"carried": common, label: members})
        all_ads, changed, *parts = scores
        assert all_ads["group"] == "observed" and changed["group"] == "changed"
        if source == D:
            assert [{k: str(v) for k, v in row.items()} for row in scores[:2]] == prior
            before = parts[0]
        else:
            assert before == parts[0]
        assert all_ads["n"] == sum(r["n"] for r in parts)
        assert (
            abs(all_ads["log_score_change"] - sum(r["log_score_change"] for r in parts))
            < 0.00002
        )
        for row in [all_ads, *parts]:
            yield dict(through=day, **row)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        for code, _ in PAIRS:
            (base / ("y-" + code)).symlink_to(
                F / ("dec05" if code == "46c28a7" else "y-" + code)
            )
        rows = [row for code, run in PAIRS for row in partition(base, code, run)]
        with Path(sys.argv[1]).open("x") as f:
            out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
