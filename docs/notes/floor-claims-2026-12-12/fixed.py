"""Measure a fixed-posterior update to held-out ad descriptions only."""

import argparse
import csv
from pathlib import Path
import numpy as np
from rentfrontier import drift_score as score
from design import replay
from trial import HASHES, OUT, verify, compare, load


def main(path):
    mask, ids, groups = verify()
    info, stored = load(path)
    diag = info["diagnostics"]
    assert diag["passes"] and diag["max_rhat"] <= 1.01 and diag["min_ess"] > 400
    assert (
        info["dataset_observations_sha256"] == HASHES[0] and info["split"] == "carried"
    )
    assert np.array_equal(mask, stored["heldout"]) and np.array_equal(
        ids, stored["listing"]
    )
    delta, elevator = replay()
    ix = groups["affected"] | groups["affected_open"]
    assert set(ids[ix]) == set(delta.index) and len(delta) == ix.sum()
    groups["elevator"] = (
        groups["affected"] & elevator.reindex(ids, fill_value=False).to_numpy()
    )
    groups["other"] = groups["affected"] & ~groups["elevator"]
    p = score._predicted(path, ix)
    with p["z"] as z:
        cols = z["names"].tolist()
        beta = z["kept/beta"].reshape(-1, len(cols))
        shift = (
            beta[:, [cols.index(c) for c in delta.columns]]
            @ delta.loc[ids[ix]].to_numpy(dtype=float).T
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
    with (OUT / "fixed.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(rows[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    main(p.parse_args().control)
