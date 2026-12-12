"""Recheck disjoint historic tests on the two actual parquet files."""

from pathlib import Path
import json
import hashlib
import duckdb
import numpy as np
import pyarrow.parquet as pq
from rentfrontier import splits

from draw import PAIR, CONTROL, FIRST, DB, fingerprint, sha256


def verify():
    registered = json.loads(Path(__file__).with_name("assignment.json").read_text())
    held = None
    with np.load(FIRST / "pred_scores.npz") as z:
        original = z["heldout"]
    for src, digest in zip(PAIR, registered["rows"], strict=True):
        data = src / "rows.parquet"
        assert digest == sha256(data)
        assert sha256(src / "inputs.json") == sha256(CONTROL / "inputs.json")
        mask = splits.SPLITS["carried"](
            pq.read_table(data, columns=["carried_heldout"]).to_pandas()
        )
        assert hashlib.sha256(mask.tobytes()).hexdigest() == registered["mask_sha256"]
        if held is None:
            held = mask
        assert np.array_equal(mask, held)
        with duckdb.connect(config=DB) as c:
            c.sql("set timezone='UTC'")
            c.sql(f"""create temp view base as
              select building,unit_id,price_at,listing_id,audit_id,open,carried_heldout as held
              from '{data}'""")
            invalid = c.sql("""with times as (
               select building,unit_id,min(price_at) filter(where held) as first_test,
                   max(price_at) filter(where not held) as last_training
               from base group by 1,2)
               select count(*) from times where last_training::date>=first_test::date""").fetchone()
            print(src.name, "same or later training", invalid)
            assert invalid == (0,)
    frame = pq.read_table(PAIR[0] / "rows.parquet", columns=["audit_id", "open"])
    opened = frame["open"].to_numpy()
    assert np.array_equal(held & original, opened)
    assert (
        fingerprint(frame["audit_id"].to_numpy()[held & ~opened])
        == registered["closed_sha256"]
    )
    with duckdb.connect(config=DB) as c:
        c.sql("set timezone='UTC'")
        c.sql(f"""create temp table base as
            select r.building,r.unit_id, r.price_at,r.listing_id,r.bedrooms,r.carried_heldout as held,
                r.open,a.square_feet
            from '{PAIR[0]}/rows.parquet' r
            join '/data1/apartments/pipeline/datasets/rows-46c28a792e87f72e.parquet' a using(listing_id)""")
        counts = c.sql("""with context as (
            select h.listing_id,h.open,h.building,h.bedrooms,h.square_feet,
               bool_or(p.bedrooms<>h.bedrooms) as affected,
               first(p.bedrooms order by p.price_at desc,p.listing_id desc) as prev_beds,
               first(p.square_feet order by p.price_at desc,p.listing_id desc) as prev_sqft
            from base h left join base p on h.building=p.building and h.unit_id=p.unit_id
              and p.price_at<h.price_at and not p.held
            where h.held group by all)
            select open,md5_number_lower(building)%2 as fold,count(*) as n,countif(affected) as changed,
              countif(abs(prev_beds-bedrooms)=1 and prev_sqft is null and square_feet is not null) as primary_n,
              countif(prev_beds is null) as no_history
            from context group by all order by open,fold""").fetchall()
        print(counts)
        assert sum(r[2] for r in counts) == 226320 and all(
            r[5] == 0 for r in counts if not r[0]
        )


if __name__ == "__main__":
    verify()
