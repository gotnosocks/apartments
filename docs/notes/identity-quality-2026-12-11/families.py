"""Audit complete two-label histories for collateral damage, blind to prices and fit membership."""

import csv
import json
import re
from pathlib import Path
from collections import defaultdict

import duckdb

from evidence import mask
from snapshot import DB, OUT, setup


def build():
    with duckdb.connect(config=DB) as c:
        setup(c)
        c.sql(Path(__file__).with_name("units.sql").read_text())
        data = (
            c.sql("""select * from history qualify count(distinct label)
            over(partition by building,split_unit)=2
            order by md5(building||'/'||split_unit),label,price_at,listing_id""")
            .to_arrow_table()
            .to_pylist()
        )
    groups = defaultdict(list)
    for r in data:
        groups[(r["building"], r["split_unit"])].append(r)
    packets = [[], []]
    ids = []
    for i, ((building, _), rows) in enumerate(groups.items()):
        family = f"g{i + 1:02d}"
        ads = []
        keys = {}

        def alias(key):
            if key is None:
                return None
            return keys.setdefault(key, len(keys) + 1)

        for j, r in enumerate(rows):
            ref = f"{family}-{j + 1}"
            assert r["label"] == re.sub("[^a-z0-9]", "", r["display_unit"].lower())
            ad = {
                k: r[k]
                for k in [
                    "label",
                    "bedrooms",
                    "full_baths",
                    "half_baths",
                    "square_feet",
                    "listed_floor",
                ]
            }
            ads.append(
                dict(
                    ref=ref,
                    **ad,
                    day=str(r["price_at"])[:10],
                    property_key=alias(r["property_id"]),
                    photos=[alias(p) for p in r["photos"] or []],
                    plans=[alias(p) for p in r["plans"] or []],
                    text=mask(r["txt"]),
                )
            )
            ids.append(dict(family=family, ref=ref, listing_id=r["listing_id"]))
        packets[i % 2].append(dict(family=family, building=building, ads=ads))
    for i, packet in enumerate(packets, 1):
        (OUT / f"blind/families-{i}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in packet)
        )
        print(i, len(packet), sum(len(r["ads"]) for r in packet))
    with (OUT / "families-key.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(ids[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(ids)


if __name__ == "__main__":
    build()
