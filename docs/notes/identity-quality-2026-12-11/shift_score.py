"""Check the original stored scores before applying a specified change in location."""

import csv
import numpy as np
from rentfrontier import drift_score as score
from compare import compare


def measure(path, stored, ix, groups, changes, output):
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
        shift = sum(
            beta[:, [cols.index(col)]] * values[ix] for col, values in changes.items()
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
    with output.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(rows[0])
