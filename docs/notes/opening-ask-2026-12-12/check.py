"""Check the earlier targets, preserved rows and test outcomes in the opening-ask comparison."""

import argparse
import csv
import json
from pathlib import Path
import sys

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ask-chronology-2026-12-12"))
import measure as timing
from compare import compare, load
from rentfrontier.b0data import sha256

FIRST = timing.SAFE.parent / "b0-46c28a792e87f72e-mbq-clock-first-1212"
DIGEST = "31a32fd86b2edad280c554d9b0d5a058d745d02cf4e56082707f422d58ae030e"


def verify():
    paths = [timing.SAFE, timing.TRIAL, FIRST]
    for path, digest in zip(paths, [*timing.HASHES, DIGEST], strict=True):
        manifest = json.loads((path / "manifest.json").read_text())
        assert sha256(path / "rows.parquet") == manifest["rows_sha256"] == digest
        assert (path / "inputs.json").read_bytes() == (
            FIRST / "inputs.json"
        ).read_bytes()
    raw = Path(manifest["build"]["rows"]["path"])
    assert sha256(raw) == manifest["build"]["rows"]["sha256"]
    cut = timing.OUT / "cut.csv"
    assert sha256(cut) == timing.CUT
    with duckdb.connect(
        config=dict(threads=2, memory_limit="1500MB", preserve_insertion_order=False)
    ) as db:
        db.sql("set timezone='UTC'")
        for name, path in zip(("original", "strict", "candidate"), paths, strict=True):
            db.read_parquet(str(path / "rows.parquet")).create_view(name)
        db.sql(f"""create temp table early as select o.listing_id, o.building,o.unit_id
            from original o semi join read_csv('{cut}',all_varchar=true) using(listing_id)
            join '{raw}' r on o.listing_id=r.listing_id::varchar
            where r.months_free is null and r.lease_term is null
            and r.asking_rent=o.first_ask and r.price_at=o.price_at
            and o.price_at::date=o.first_day and not o.open and not o.carried_heldout""")
        assert db.sql(
            "select count(*),count(distinct listing_id) from early"
        ).fetchone() == (1447, 1447)
        # Reconstruct all restored records separately, then compare every incumbent.
        assert (
            db.sql("""with ref as (select * replace(first_ask as latest_ask,
                first_day as latest_day,first_day as final_day,
                'first, before test' as latest_day_how,'first, before test' as latest_ask_how)
                from original semi join early using(listing_id)),
            adds as (select * from candidate semi join early using(listing_id))
            select count(*) from ref a full join adds b using(listing_id) where a is distinct from b""").fetchone()
            == (0,)
        )
        assert db.sql("""select count(*) from strict a full join
            (select * from candidate anti join early using(listing_id)) b using(listing_id)
            where a is distinct from b""").fetchone() == (0,)
        assert (
            db.sql("""select count(*) from candidate a join candidate b using(building,unit_id)
              where not a.carried_heldout and b.carried_heldout
              and (a.latest_day>=b.price_at::date or a.price_at>=b.price_at)""").fetchone()
            == (0,)
        )
        recovered = db.sql("""select listing_id from candidate semi join early using(building,unit_id)
                              where carried_heldout""").fetchnumpy()["listing_id"]
        ids = db.sql("select listing_id from early").to_arrow_table()["listing_id"]
    masks, listings = [], []
    for path in paths:
        arr = pq.read_table(
            path / "rows.parquet", columns=["carried_heldout", "listing_id"]
        )
        masks.append(arr["carried_heldout"].to_numpy())
        listings.append(arr["listing_id"])
    assert (
        listings[2]
        .filter(pc.invert(pc.is_in(listings[2], value_set=ids)))
        .equals(listings[1])
    )
    held = listings[0].to_numpy()[masks[0]]
    for mask, listing in zip(masks, listings, strict=True):
        assert np.array_equal(listing.to_numpy()[mask], held) and mask.sum() == 226320
    groups = timing.groups(held)
    found = np.isin(held, recovered)
    assert found.sum() == len(recovered) and not (found & ~groups["affected"]).any()
    groups.update(
        restored=found,
        with_terms=groups["affected"] & ~found,
        regained_only=groups["lost_all"] & found,
        regained_more=groups["retained_some"] & found,
    )
    print({k: int(v.sum()) for k, v in groups.items()}, flush=True)
    return masks, held, groups


def score(paths):
    masks, held, groups = verify()
    if not paths:
        return
    assert len(paths) == 3
    scores = []
    for path, mask, digest in zip(paths, masks, [*timing.HASHES, DIGEST], strict=True):
        info, s = load(path)
        d = info["diagnostics"]
        assert d["passes"] and d["max_rhat"] <= 1.01 and d["min_ess"] > 400
        assert (
            info["dataset_observations_sha256"] == digest and info["split"] == "carried"
        )
        assert info["sizes"]["train"] == len(mask) - len(held) and np.array_equal(
            s["heldout"], mask
        )
        assert np.array_equal(s["listing"], held)
        assert all(np.isfinite(s[k]).all() for k in ("elpd", "pred", "cdf", "y"))
        if not scores:
            control = info
        for k in (
            "split_seed",
            "ablate_variant",
            "registry",
            "model",
            "sampler_settings",
        ):
            assert control[k] == info[k], k
        assert info["kitchen_sink"]["groups"] == control["kitchen_sink"]["groups"]
        scores.append(s)
        for k in ("listing", "building", "day", "y"):
            assert np.array_equal(scores[0][k], s[k]), k
    for j, label in enumerate(("later", "strict")):
        rows = [compare(m, scores[j], scores[2], k) for k, m in groups.items()]
        with (HERE / f"against-{label}.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(label, rows[0], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*", type=Path)
    score(p.parse_args().runs)
