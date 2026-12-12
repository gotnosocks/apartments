"""Verify the full unit-mean increment, then hold every other column fixed."""

import argparse
from pathlib import Path
import duckdb
import numpy as np
from rentfrontier.building_zones_kitchen_sink import past_means, unit_groups
from history import build, groups_for, BASE, DB, HASH, HERE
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
        ix, shift, groups = groups_for(c, stored["listing"])
        data = c.sql("select * from relevant").df()
        held = data.held.to_numpy()
        mask = data.route.notna().to_numpy(float)[:, None]
        mean = past_means(mask, unit_groups(data), data.day, ~held)[:, 0]
        by_id = dict(zip(data.listing_id[held], mean[held], strict=True))
        np.testing.assert_allclose(
            [by_id.get(k, 0) for k in stored["listing"]], shift, rtol=0, atol=1e-12
        )
    assert ix.sum() == 979 and groups["all"].sum() == 950
    measure(
        path,
        stored,
        ix,
        groups,
        {
            "umean:unit:laundry_in_unit": shift,
            "unit:laundry_in_unit": groups["own"] | groups["own_active"],
        },
        HERE / "fixed.csv",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    main(p.parse_args().control)
