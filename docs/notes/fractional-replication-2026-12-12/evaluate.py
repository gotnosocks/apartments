"""Check assignment separately from outcomes. Orient changes toward adding the claims."""

import argparse
import csv
import json
from pathlib import Path
import sys

import duckdb
import numpy as np
import pyarrow.parquet as pq

from build import FIRST, WITH, HASH, CHANGES, DST, SRC, HERE, EDITS, sha256

sys.path.insert(0, str(HERE.parent / "identity-quality-2026-12-11"))
from compare import compare, load

WITHOUT = "82812124f158205d7bd6cffbef0cd5673999d7f5860894e8f19e48d268b6aeea"


def check():
    assert sha256(CHANGES) == EDITS
    assert sha256(DST / "rows.parquet") == WITHOUT
    assert sha256(SRC / "rows.parquet") == HASH
    assert sha256(SRC / "inputs.json") == sha256(DST / "inputs.json")
    with (
        np.load(FIRST / "pred_scores.npz") as first,
        np.load(WITH / "pred_scores.npz") as z,
    ):
        original = first["listing"]
        ids = z["listing"]
        mask = z["heldout"]
    assert np.array_equal(
        mask,
        pq.read_table(DST / "rows.parquet", columns=["carried_heldout"])[
            "carried_heldout"
        ].to_numpy(),
    )
    with duckdb.connect(config={"threads": 2, "memory_limit": "1200MB"}) as c:
        c.sql("set timezone='UTC'")
        c.register("original", dict(listing_id=original))
        c.register("held", dict(listing_id=ids, pos=np.arange(len(ids))))
        c.sql(f"""create view src as from '{DST}/rows.parquet'""")
        shared = c.sql("""select count(*),countif(not open) from src
                semi join original using(listing_id) where carried_heldout""").fetchone()
        assert shared == (9981, 0), shared
        assert c.sql("""with used as (select building,unit_id from src semi join original using(listing_id))
                select count(*) from src semi join used using(building,unit_id)
                where carried_heldout and not open""").fetchone() == (0,)
        registry = json.loads((WITH / "result.json").read_text())["registry"]
        data = c.sql(f"""select pos,open,year(price_at) yr,md5_number_lower(s.building)%2=1 reserved,
                substr(r.bbl,1,1) borough,e.listing_id is not null edited from held join src s using(listing_id)
                join '{registry}' r using(building)
                left join read_csv('{CHANGES}',types={{'listing_id':'VARCHAR'}}) e using(listing_id)
                where s.carried_heldout order by pos""").fetchnumpy()
    assert np.array_equal(data["pos"], np.arange(226320))
    opened = data["open"]
    edited = data["edited"]
    closed = ~opened
    target = closed & edited
    groups = dict(
        primary=target & data["reserved"],
        discovery=target & ~data["reserved"],
        edited_closed=target,
        closed=closed,
        other_closed=closed & ~edited,
        open=opened,
        edited_open=opened & edited,
        all_rows=closed | opened,
    )
    for k, q in (
        ("through_2019", data["yr"] < 2020),
        ("pandemic", (data["yr"] >= 2020) & (data["yr"] < 2023)),
        ("recent", data["yr"] >= 2023),
        ("manhattan", data["borough"] == "1"),
        ("brooklyn", data["borough"] == "3"),
        ("queens", data["borough"] == "4"),
    ):
        groups[k] = q & closed
        groups["edited_" + k] = q & target
    assert [groups[k].sum() for k in ("primary", "discovery", "edited_open")] == [
        178,
        168,
        5,
    ]
    print({k: int(v.sum()) for k, v in groups.items()}, flush=True)
    return mask, ids, groups


def score(without):
    mask, ids, groups = check()
    if without is None:
        return
    a, x = load(without)
    b, y = load(WITH)
    for info, scores, expected in ((a, x, WITHOUT), (b, y, HASH)):
        diag = info["diagnostics"]
        assert diag["passes"] and diag["max_rhat"] <= 1.01 and diag["min_ess"] > 400
        assert (
            info["dataset_observations_sha256"] == expected
            and info["split"] == "carried"
        )
        assert np.array_equal(scores["heldout"], mask) and np.array_equal(
            scores["listing"], ids
        )
        assert all(np.isfinite(scores[k]).all() for k in ("elpd", "pred", "cdf", "y"))
    for k in ("split_seed", "ablate_variant", "model", "registry", "sampler_settings"):
        assert a[k] == b[k], k
    assert a["kitchen_sink"]["groups"] == b["kitchen_sink"]["groups"]
    for k in ("y", "day", "building"):
        assert np.array_equal(x[k], y[k])
    results = [compare(m, x, y, k) for k, m in groups.items()]
    with (HERE / "paired.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=results[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(results)
    print(results[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("without", type=Path, nargs="?")
    score(**vars(p.parse_args()))
