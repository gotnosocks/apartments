"""Measure a fixed-posterior update to held-out ad descriptions only."""

import argparse
from pathlib import Path
import numpy as np
import duckdb
from exposure import build, groups_for, DB, BASE, HASH, HERE
from compare import load
from shift_score import measure


def main(path):
    info, stored = load(path)
    diag = info["diagnostics"]
    assert diag["passes"] and diag["max_rhat"] <= 1.01 and diag["min_ess"] > 400
    assert info["dataset_observations_sha256"] == HASH and info["split"] == "carried"
    assert Path(info["dataset"]) == BASE
    with duckdb.connect(config=DB) as c:
        build(c)
        ix, building, groups = groups_for(c, stored["listing"])
    assert ix.sum() == 1594 and groups["all"].sum() == 1578
    changes = {
        "unit:laundry_in_unit": ix.astype(float),
        "unit:laundry_in_building": -building.astype(float),
    }
    measure(path, stored, ix, groups, changes, HERE / "fixed.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    main(p.parse_args().control)
