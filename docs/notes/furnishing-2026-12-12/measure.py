"""Confirm frozen targets and report outcomes by exposure to earlier restored ads."""

import argparse
import csv
import json
from pathlib import Path

import duckdb
import numpy as np
import pyarrow.parquet as pq

from rentfrontier import market, splits
from project import BASE, PIN, DB, OUT, b0data
from restore import TRIAL, NAME
from compare import compare, load

HERE = Path(__file__).resolve().parent
HASH = "789427d4bf1d093797a1924f50a3ce6019b45d0d4ac15e4a4cf627a368eddbd6"


def verify():
    meta = json.loads((TRIAL / "manifest.json").read_text())
    assert (
        meta["restoration"]["source_hash"]
        == PIN
        == b0data.sha256(BASE / "rows.parquet")
    )
    assert meta["rows_sha256"] == HASH == b0data.sha256(TRIAL / "rows.parquet")
    inputs = market.apply_inputs(TRIAL)
    assert inputs == meta["market"]["inputs"]
    assert (
        b0data.sha256(Path(inputs[NAME]) / "unit_features.parquet")
        == meta["restoration"]["unit_features_sha256"]
    )
    assert b0data.sha256(OUT / "eligible.csv") == meta["restoration"]["eligible_sha256"]
    for k, file in inputs.items():
        assert Path(file).exists(), k
        if k.endswith(".ROWS"):
            assert Path(file) == TRIAL / "pipeline.parquet"
    assert b0data.sha256(TRIAL / "pipeline.parquet") == meta["build"]["rows"]["sha256"]
    a = pq.ParquetFile(BASE / "rows.parquet")
    b = pq.ParquetFile(TRIAL / "rows.parquet")
    assert a.schema_arrow == b.schema_arrow
    for x, y in zip(a.iter_batches(), b.iter_batches()):
        assert x.equals(y.slice(0, len(x)))
    masks = [
        splits.carried_split(p.read(columns=["carried_heldout"]).to_pandas())
        for p in (a, b)
    ]
    assert len(masks[0]) == 2717690 and len(masks[1]) == 2724995
    assert (
        np.array_equal(masks[1][: len(masks[0])], masks[0])
        and not masks[1][len(masks[0]) :].any()
    )
    assert masks[1].sum() == 226320
    ads = b.read(columns=["listing_id"])["listing_id"].to_numpy()
    listing = ads[masks[1]]
    with duckdb.connect(config=DB) as c:
        c.sql("set timezone='UTC'")
        c.sql(f"set temp_directory='{OUT}/spill'")
        c.register("held", dict(listing_id=listing, pos=np.arange(len(listing))))
        c.sql(f"create view trial as select * from '{TRIAL}/rows.parquet'")
        assert c.sql("select count(distinct listing_id) from trial").fetchone() == (
            len(ads),
        )
        assert (
            c.sql("""select count(*) from trial a join trial b using(building,unit_id)
              where not a.carried_heldout and b.carried_heldout and
                (a.latest_day>=b.price_at::date or a.price_at>=b.price_at)""").fetchone()
            == (0,)
        )
        c.sql(f"""create temp table added as select listing_id,building,unit_id from trial
                  anti join '{BASE}/rows.parquet' using(listing_id)""")
        t = c.sql(f"""with gains as (select building,unit_id,count(*) as n
                from added group by all)
            select h.pos,x.*,coalesce(g.n,0) as expected, b.building in
                 (select building from added) as site
            from held h join '{OUT}/targets.parquet' x using(listing_id)
            join trial b on b.listing_id=h.listing_id
            left join gains g on b.building=g.building and b.unit_id=g.unit_id
            order by h.pos""").fetchnumpy()
    assert np.array_equal(listing, t["listing_id"]) and np.array_equal(
        t["exposed"], t["site"]
    )
    assert np.array_equal(t["gained"], t["expected"])
    closed = ~t["open"]
    primary = closed & (t["gained"] > 0)
    groups = dict(
        earlier=primary,
        closed=closed,
        even=primary & (t["fold"] == 0),
        odd=primary & (t["fold"] == 1),
        one_prior=primary & (t["prior"] == 1),
        more_priors=primary & (t["prior"] > 1),
        several_gained=primary & (t["gained"] > 1),
        before_2023=primary & (t["yr"] < 2023),
        recent=primary & (t["yr"] >= 2023),
        sites=t["site"] & closed,
        neighbors=t["site"] & closed & ~primary,
        elsewhere=~t["site"] & closed,
        open=t["open"],
        open_earlier=t["open"] & (t["gained"] > 0),
        open_sites=t["open"] & t["site"],
    )
    print({k: int(m.sum()) for k, m in groups.items()}, flush=True)
    assert primary.sum() == 311 and groups["open_earlier"].sum() == 15
    assert len(np.unique(t["building"][primary])) == 99
    return masks, listing, groups


def score(paths):
    masks, listing, groups = verify()
    if not paths:
        return
    runs = []
    for path, mask, digest in zip(paths, masks, (PIN, HASH), strict=True):
        r, s = load(path)
        d = r["diagnostics"]
        assert d["passes"] and d["max_rhat"] <= 1.01 and d["min_ess"] > 400
        assert r["split"] == "carried" and r["dataset_observations_sha256"] == digest
        assert np.array_equal(s["listing"], listing) and np.array_equal(
            s["heldout"], mask
        )
        assert r["sizes"]["train"] == len(mask) - len(listing)
        assert all(np.isfinite(s[k]).all() for k in ("pred", "cdf", "elpd", "y"))
        runs.append((r, s))
    (a, x), (b, y) = runs
    for k in ("split_seed", "ablate_variant", "registry", "model", "sampler_settings"):
        assert a[k] == b[k], k
    assert a["kitchen_sink"]["groups"] == b["kitchen_sink"]["groups"]
    for k in ("y", "listing", "building", "day"):
        assert np.array_equal(x[k], y[k]), k
    rows = [compare(m, x, y, k) for k, m in groups.items()]
    with (HERE / "paired.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(rows[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path, nargs="*")
    score(p.parse_args().runs)
