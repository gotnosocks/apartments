"""Identify prior review overlap, matching source text and exposure in frozen histories."""

import csv
import json
from pathlib import Path

import duckdb
import numpy as np

from packets import ANCHORS
from screen import OUT, DATA, ROWS, DB

HERE = Path(__file__).resolve().parent
ROOT = Path("/data1/apartments/frontier")
CONTROL = (
    ROOT / "runs/drift-building-phase-unitkn-ablate-b0-onefit-bc41e4b1-mbq-frac-1211b"
)
SAFE = ROOT / "datasets/b0-46c28a792e87f72e-mbq-guard-base-1212"


def exposure(c, key=None):
    if key is None:
        key = json.loads((OUT / "key.json").read_text())
        assert len(key) == 601
    c.register(
        "selected",
        dict(
            listing_id=np.array([v["listing_id"] for v in key.values()]),
            id=np.array(list(key)),
        ),
    )
    with np.load(CONTROL / "pred_scores.npz") as z:
        c.register("test", dict(listing_id=z["listing"]))
    source = json.loads((CONTROL / "result.json").read_text())["dataset"]
    c.sql(f"""create temp table model as
        select f.listing_id, f.building,f.unit_id,f.price_at,f.open,f.shared_space_v2,
               h.listing_id is not null as original_holdout,
               g.carried_heldout as replication_holdout,s.id
        from '{source}/rows.parquet' f left join test h using(listing_id)
        left join '{SAFE}/rows.parquet' g using(listing_id)
        left join selected s using(listing_id)""")
    assert c.sql(
        "select count(*),countif(original_holdout),countif(replication_holdout) from model"
    ).fetchone() == (2719218, 226320, 226320)
    c.sql("""create temp table history as select r.id, count(t.listing_id) siblings,
        countif(t.price_at>r.price_at and t.original_holdout) as later_original,
        countif(t.price_at>r.price_at and t.replication_holdout) as later_replication
        from model r left join model t on t.building=r.building and t.unit_id=r.unit_id and t.listing_id<>r.listing_id
        where r.id is not null group by r.id""")
    c.sql(f"""create temp table current as
          select s.id, r.listing_id,r.building, r.bedrooms, strftime(r.period,'%Y-%m') as period,
                 r.unit_id,r.price_at,md5(t.txt) as digest
          from '{DATA}/rows-{ROWS["archive"]}.parquet' r join selected s using(listing_id)
          join 'output/identity/archive.parquet' t using(listing_id)""")
    facts = (
        c.sql(f"""select a.id, a.listing_id,a.period,a.bedrooms,
                p.listing_id is not null as present_before,
                p.building=a.building and p.unit_id=a.unit_id and p.price_at=a.price_at
                  and p.bedrooms=a.bedrooms and strftime(p.period,'%Y-%m')=a.period as same_fields,
                md5(t.txt)=a.digest as same_text,
                f.listing_id is not null as in_model,f.open,f.shared_space_v2,
                f.original_holdout,f.replication_holdout,h.siblings,h.later_original,h.later_replication
         from current a
         left join '{DATA}/rows-{ROWS["fit"]}.parquet' p using(listing_id)
         left join 'output/identity/fit.parquet' t using(listing_id)
         left join model f using(listing_id) left join history h on h.id=a.id
         order by a.listing_id""")
        .to_arrow_table()
        .to_pylist()
    )
    assert len(facts) == len(key) == len({r["listing_id"] for r in facts})
    return facts


def enrich(rows, out=OUT):
    previous = HERE.parent / "commercial-sweep-2026-11-20/candidate_rows.ndjson"
    commerce = {
        str(json.loads(line)["listing_id"])
        for line in previous.read_text().splitlines()
    }
    with (HERE.parent / "archive-outliers-2026-12-11/room-queue.csv").open() as f:
        rooms = {r["listing_id"] for r in csv.DictReader(f)}
    active = {
        str(json.loads(line).get("listing_id"))
        for path in Path("pipeline/ledger").glob("*.ndjson")
        for line in path.read_text().splitlines()
        if line.strip()
    }
    for r in rows:
        k = r["listing_id"]
        r.update(
            anchor=k in ANCHORS,
            prior_business=k in commerce,
            prior_room=k in rooms,
            any_ledger_entry=k in active,
        )
    with (out / "scope.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(
        {
            k: sum(r[k] is True for r in rows)
            for k in rows[0]
            if type(rows[0][k]) is bool
        }
    )


if __name__ == "__main__":
    with duckdb.connect(config=DB) as db:
        db.sql("set timezone='UTC'")
        enrich(exposure(db))
