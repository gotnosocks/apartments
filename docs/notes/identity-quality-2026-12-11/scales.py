"""Audit which held-out noise multipliers changed between paired fixed-scale fits."""

import json
import numpy as np
from compare import BASE, FIT


def read(run):
    meta = json.loads((run / "result.json").read_text())
    factors = meta["phase"]["free_factors"]
    with np.load(run / "posterior.npz") as z:
        phase = z["kept/pred_phase"]
        free = z["kept/phase_factor"]
        scales = z["kept/phase_scale"]
        assert (scales == scales[0, 0]).all() and (free == free[0, 0]).all()
        mult = scales[0, 0, phase]
    with np.load(run / "pred_scores.npz") as z:
        return factors, free[0, 0], mult, z["listing"], z["cdf"]


def report(path):
    names, factors, a, ids, prior = read(BASE)
    other, check, b, keys, trial = read(path)
    assert names == other and np.array_equal(factors, check)
    assert np.array_equal(ids, keys)
    ratio = b / a
    factor = factors[names.index("mark:changed_counts")]
    print(
        "Missing change multiplier",
        factor,
        "matches",
        np.isclose(ratio, 1 / factor, rtol=1e-9, atol=0).sum(),
    )
    for label, rows in [
        ("lower", ratio < 1 - 1e-8),
        ("same", abs(ratio - 1) <= 1e-8),
        ("higher", ratio > 1 + 1e-8),
    ]:
        print(label, rows.sum())
        for cdf in (prior[rows], trial[rows]):
            if len(cdf):
                print(
                    "coverage",
                    np.mean((cdf >= 0.1) & (cdf <= 0.9)),
                    "extreme",
                    np.sum((cdf < 0.01) | (cdf > 0.99)),
                )


if __name__ == "__main__":
    report(FIT)
