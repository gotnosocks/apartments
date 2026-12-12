"""Decompose the observed net changes, using the source of each fitted cohort."""

import csv
from pathlib import Path
import json
import sys

import duckdb
import numpy as np
import pyarrow as pa

from score import HERE, PAIRS, RUNS, sha256, earlier


def collect(db, root, prefix, code):
    (run,) = RUNS.glob(f"*onefit-{code}*/pred_scores.npz")
    with np.load(run) as z:
        db.register("held_ids", pa.table({"listing_id": z["listing"]}))

    def raw(path):
        src = json.loads((path / "manifest.json").read_text())["build"]["rows"]
        assert sha256(Path(src["path"])) == src["sha256"]
        return src["path"]

    before = raw(earlier(prefix))
    after = raw(root / "market")
    db.sql(f"""create or replace temp table paired as
        select y.listing_id, y.later_status ending,a.latest_ask early,b.latest_ask late,
            a.latest_gross gross0,b.latest_gross gross1,
            a.months_free free0,b.months_free free1,a.lease_term term0,b.lease_term term1,
            y.followup_ask,
            case when b.latest_ask>a.latest_ask then 'raise' when b.latest_ask<a.latest_ask then 'cut' else 'equal' end movement,
            case when a.latest_gross<>b.latest_gross then 'gross_changed'
             when a.months_free is not null and b.months_free is null then 'terms_lost'
             when a.months_free is null and b.months_free is not null then 'terms_added'
             when (a.months_free,a.lease_term) is distinct from (b.months_free,b.lease_term) then 'terms_changed'
             else 'stable' end as origin
        from '{root}/y-{prefix}/outcomes.parquet' y join held_ids using(listing_id)
        join '{before}' a using(listing_id) join '{after}' b using(listing_id)
        where y.reason='observed'""")
    n, cuts, raises, wrong = (
        db.sql("""select count(*), countif(movement='cut'),countif(movement='raise'),
        countif(late is distinct from followup_ask) from paired""").fetchone()
    )
    with (HERE / f"score-{prefix}.csv").open() as f:
        expected = next(csv.DictReader(f))
    assert [n, cuts, raises] == [
        int(expected[k]) for k in ("n", "cuts", "raises")
    ] and not wrong
    data = (
        db.sql("""select movement, origin,count(*) ads,
       countif((free0,term0) is distinct from (free1,term1)) terms_changed,
       countif(ending='RENTED') rented, countif(ending='DELISTED') delisted,
       countif(ending='NO_LONGER_AVAILABLE') unavailable,
       round(median(late-early),2) median_change, round(median(gross1-gross0),2) median_gross_change
       from paired group by all order by 1,2""")
        .to_arrow_table()
        .to_pylist()
    )
    for row in data:
        yield dict(day=expected["day"], **row)


if __name__ == "__main__":
    with duckdb.connect(config={"memory_limit": "650MB", "threads": 1}) as db:
        rows = [
            r
            for prefix, code in PAIRS
            for r in collect(db, Path(sys.argv[1]), prefix, code)
        ]
    with (HERE / "account.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
