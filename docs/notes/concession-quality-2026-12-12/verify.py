"""Require byte-equivalent source arrays and a price-free reconstruction of every new claim."""

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pyarrow.parquet as pq

from extract import BASE, DB, OUT
from rentfrontier.b0data import sha256


def verify(dest, pattern):
    info = json.loads((BASE / "result.json").read_text())
    root = Path(info["dataset"])
    trial = json.loads((dest / "manifest.json").read_text())
    assert sha256(root / "rows.parquet") == info["dataset_observations_sha256"]
    assert sha256(dest / "rows.parquet") == trial["rows_sha256"]
    assert sha256(dest / "inputs.json") == sha256(root / "inputs.json")
    a = pq.ParquetFile(root / "rows.parquet")
    b = pq.ParquetFile(dest / "rows.parquet")
    assert b.schema_arrow.names == a.schema_arrow.names + ["annual_offer_months"]
    for x, y in zip(a.iter_batches(), b.iter_batches(), strict=True):
        for k in x.schema.names:
            assert x.column(k).equals(y.column(k)), k
    with np.load(BASE / "pred_scores.npz") as z:
        ids = z["listing"]
        mask = z["heldout"]
    assert np.array_equal(
        pq.read_table(dest / "rows.parquet", columns=["listing_id"])[
            "listing_id"
        ].to_numpy()[mask],
        ids,
    )
    with duckdb.connect(config=DB) as c:
        c.register("held", {"listing_id": ids})
        c.sql(f"""create temp table check_rows as select r.listing_id, r.open,
              md5_number_lower(r.building)%2 as fold, r.annual_offer_months as claimed,
              s.proposed as expected, h.listing_id is not null as held
            from '{dest}/rows.parquet' r
            left join (select listing_id,proposed from '{OUT}/{pattern}' where months_free is null
                and lease_term is null and proposed>0) s using(listing_id)
            left join held h using(listing_id)""")
        assert c.sql("""select count(*),countif(held),countif(claimed is distinct from expected)
                          from check_rows""").fetchone() == (2719218, 226320, 0)
        print(
            "All original columns identical, all new claims matched. Fold, held, rows, open"
        )
        print(
            c.sql(
                """select fold,held,count(*),countif(open) from check_rows where claimed>0 group by all order by all"""
            ).fetchall()
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--pattern", default="fit-annual-*.parquet")
    args = p.parse_args()
    verify(args.dest, args.pattern)
