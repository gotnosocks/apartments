"""Measure a fixed-posterior update to held-out ad descriptions only."""

import argparse
import csv
from pathlib import Path
import numpy as np
from rentfrontier import drift_score as score
import duckdb
from exposure import build, groups_for, DB, BASE, HASH, HERE
from compare import compare, load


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
    # Subset each saved prediction array before unpacking another.
    with np.load(path / "posterior.npz") as z:

        def kept(key):
            x = z["kept/" + key]
            return x.reshape(-1, *x.shape[2:])

        p = dict(
            loc=kept("pred_loc")[:, ix],
            usd=kept("pred_unit_sd")[:, ix],
            y=z["kept/pred_y"][ix],
            group=z["kept/pred_group"][ix],
            phase=z["kept/pred_phase"][ix],
            factor=kept("phase_scale"),
            sig=kept("sigma"),
            nu=kept("nu"),
        )
        cols = z["names"].tolist()
        beta = kept("beta")
        shift = (
            beta[:, [cols.index("unit:laundry_in_unit")]]
            - beta[:, [cols.index("unit:laundry_in_building")]] * building[ix]
        )
    assert shift.shape == p["loc"].shape and np.array_equal(p["y"], stored["y"][ix])

    def predict(change):
        batches = []
        for i in range(0, len(p["y"]), 128):
            sl = slice(i, i + 128)
            noise = score._row_sigma(p["sig"], p["group"], p["phase"], p["factor"], sl)
            batches.append(
                score.score_rows(
                    p["loc"][:, sl] + change[:, sl],
                    p["usd"][:, sl],
                    noise,
                    p["nu"],
                    p["y"][sl],
                    exact=True,
                    workers=2,
                )
            )
        out = {
            k: np.concatenate([b[k] for b in batches]) for k in ("elpd", "cdf", "pred")
        }
        assert all(np.isfinite(v).all() for v in out.values())
        return dict(**out, building=stored["building"][ix], y=p["y"])

    a = predict(np.zeros_like(shift))
    for k in ("elpd", "cdf"):
        np.testing.assert_allclose(a[k], stored[k][ix], rtol=0, atol=1e-10)
    b = predict(shift)
    rows = [compare(m[ix], a, b, n) for n, m in groups.items() if not m[~ix].any()]
    with (HERE / "fixed.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(rows[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    main(p.parse_args().control)
