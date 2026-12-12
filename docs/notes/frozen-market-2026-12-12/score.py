"""Read pre-existing predictions only. Do not load a future design or write to a run."""

import csv
from pathlib import Path
import json
import sys

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from rentfrontier import drift_score as score
from rentfrontier.b0data import sha256

from compare import HERE, earlier

RUNS = Path("/data1/apartments/frontier/runs")
PAIRS = [("b157a29", "00bc8849"), ("dc38d9c", "87c5f49a"), ("46c28a7", "be73acf1")]


def align(src, fit, z, path):
    m = json.loads((path / "manifest.json").read_text())
    labels = path / "outcomes.parquet"
    assert m["outcomes_sha256"] == sha256(labels)
    assert sha256(src / "rows.parquet") == m["earlier_rows"]
    parent = json.loads((fit / "manifest.json").read_text())
    assert m["earlier_ads"] == parent["market"]["ads_sha256"]
    assert m["scoring_day"] == parent["market"]["scoring_day"]
    mask = z["heldout"]
    indices = pa.array(np.flatnonzero(mask))
    data = pq.read_table(
        fit / "rows.parquet",
        columns=["listing_id", "open", "latest_ask", "latest_day"],
        pre_buffer=False,
    )
    assert len(data) == len(mask)
    assert np.all(mask[data["open"].to_numpy()])
    held = data.take(indices)
    assert np.array_equal(z["listing"], held["listing_id"].to_numpy())
    assert np.allclose(
        z["y"], np.log(held["latest_ask"].to_numpy()), atol=1e-12, rtol=0
    )
    assert np.array_equal(
        z["day"].astype("datetime64[D]"), held["latest_day"].to_numpy()
    )
    chosen = np.flatnonzero(held["open"].to_numpy())
    del data, held
    with duckdb.connect(config={"memory_limit": "900MB", "threads": 2}) as db:
        db.register(
            "selected", pa.table({"listing_id": z["listing"][chosen], "pos": chosen})
        )
        a = db.sql(f"""select pos, y.followup_ask, y.reason='observed' keep,
              (f.status,f.latest_day,f.final_day,f.building,f.bedrooms,f.full_baths,f.half_baths,f.latest_ask)
              is not distinct from
              (p.status,p.latest_day,p.final_day,p.building,p.bedrooms,p.full_baths,p.half_baths,p.latest_ask) matches_parent
              from selected join '{fit}/rows.parquet' f using(listing_id)
              join '{src}/rows.parquet' p using(listing_id)
              join '{labels}' y using(listing_id) where f.open and p.open order by pos""").fetchnumpy()
    assert np.array_equal(chosen, a["pos"]) and a["matches_parent"].all()
    k = a["keep"]
    assert np.array_equal(~np.ma.getmaskarray(a["followup_ask"]), k)
    return (
        chosen[k],
        np.log(np.asarray(a["followup_ask"][k])),
        len(chosen),
        m["scoring_day"],
    )


def check(base, prefix, code, subgroups=None):
    (s,) = RUNS.glob(f"*onefit-{code}*/pred_scores.npz")
    run = s.parent
    r = json.loads((run / "result.json").read_text())
    fit = Path(r["dataset"])
    assert (
        r["reportable"]
        and r["diagnostics"]["passes"]
        and r["started_at"][:10] < "2026-12-11"
    )
    assert sha256(fit / "rows.parquet") == r["dataset_observations_sha256"]
    with np.load(s) as z:
        sel, y, total, day = align(earlier(prefix), fit, z, base / f"y-{prefix}")
        ids = z["listing"][sel]
        old = z["y"][sel]
        median = z["pred"][sel]
        old_cdf, old_elpd = z["cdf"][sel], z["elpd"][sel]
        held = z["heldout"]
    assert len(sel) > 0
    p = score._predicted(run, sel)
    assert np.array_equal(p["z"]["heldout"], held)
    assert np.array_equal(p["y"], old)
    new_cdf = np.empty_like(old_cdf)
    new_elpd = np.empty_like(old_elpd)
    for i in range(0, len(old), score.CHUNK):
        sl = slice(i, i + score.CHUNK)
        sigma = score._row_sigma(p["sig"], p["group"], p["phase"], p["factor"], sl)
        for target in (old, y):
            ev = score.score_rows(
                p["loc"][:, sl], p["usd"][:, sl], sigma, p["nu"], target[sl], samples=1
            )
            if target is old:
                np.testing.assert_allclose(
                    ev["elpd"], old_elpd[sl], rtol=0, atol=1.0e-6
                )
                np.testing.assert_allclose(ev["cdf"], old_cdf[sl], rtol=0, atol=1.0e-6)
            else:
                new_elpd[sl] = ev["elpd"]
                new_cdf[sl] = ev["cdf"]
    p["z"].close()
    delta = y - old
    result = []
    for group, mask in [
        ("observed", np.ones(len(old), bool)),
        ("changed", np.abs(delta) > 1e-8),
        *((k, np.isin(ids, list(v))) for k, v in (subgroups or {}).items()),
    ]:
        if not mask.any():
            continue
        row = dict(
            day=day,
            code=code,
            group=group,
            opened=total,
            n=int(mask.sum()),
            cuts=int((delta[mask] < -1e-8).sum()),
            raises=int((delta[mask] > 1e-8).sum()),
            log_score_change=round((new_elpd - old_elpd)[mask].sum(), 5),
        )
        for tag, target, cdf in [("original", old, old_cdf), ("later", y, new_cdf)]:
            row[f"{tag}_log_error"] = round(np.median(np.abs(target - median)[mask]), 7)
            row[f"{tag}_covered"] = int(((cdf >= 0.1) & (cdf <= 0.9) & mask).sum())
        result.append(row)
        print(row, flush=True)
    return result


if __name__ == "__main__":
    base = Path(sys.argv[1])
    for pair in PAIRS:
        rows = check(base, *pair)
        with (HERE / f"score-{pair[0]}.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
