"""Prioritize explicit commercial offers, mixed with homes and near misses."""

import json
import random
import re
import sys
import duckdb
from find_offers import DB, HERE, OUT

sys.path.insert(0, str(HERE.parent / "product-integrity-2026-12-12"))
from packets import mask

HOME = re.compile(
    r"\b(?:apartments?|bedrooms?|living room|residences?|home|[0-9] ?br|building amenities|loft living|converted warehouse|industrial loft)\b"
)
BIZ = re.compile(
    r"\b(?:retail|commercial|medical|dental|store ?front|office|professional|warehouse|industrial) (?:spaces?|units?|leases?|premises|uses?|rentals?)\b|\b(?:restaurant|salon|pharmacy|storefront|store front|showroom|day ?care|clinic|dry use|all uses|loading docks?)\b"
)
DIRECT = re.compile(
    r"\b(?:retail|commercial|medical|dental|store ?front|industrial|professional) (?:spaces?|leases?|premises|uses?|rentals?)\b|\b(?:dry use|all uses|built to suit|build to suit|loading docks?|taxes and cam|roll[ -]?down gates?)\b"
)


def packets(c, write=False):
    c.sql(f"""create temp table queue as select q.*, t.display_unit,t.txt
        from '{OUT}/archive.parquet' q join 'output/identity/archive.parquet' t using(listing_id)
        anti join 'output/product/archive.parquet' using(listing_id)""")
    priority = []
    controls = []
    for k, uses, store, fitout, unit, text in c.sql(
        "select * from queue order by listing_id"
    ).fetchall():
        t = mask(text)
        d = t.lower()
        if not BIZ.search(d[:500]):
            continue
        if not HOME.search(d) and (
            DIRECT.search(d[:500]) or fitout or (uses and store)
        ):
            priority.append((k, unit, t, "strong"))
        elif (uses and store) or fitout:
            controls.append((k, unit, t, "control"))
    print(len(priority), len(controls), sum(k == "1934647" for k, *_ in priority))
    if not write:
        return
    rng = random.Random(202612189)
    group = priority + rng.sample(controls, min(50, len(controls)))
    rng.shuffle(group)
    target = OUT / "blind"
    target.mkdir(exist_ok=True)
    key = {}
    with (target / "offers.jsonl").open("w") as f:
        for i, (k, unit, t, route) in enumerate(group, 1):
            ident = f"w{i:04}"
            key[ident] = [k, route]
            f.write(
                json.dumps(dict(id=ident, unit=unit, description=t), ensure_ascii=False)
                + "\n"
            )
    (OUT / "key.json").write_text(json.dumps(key))


if __name__ == "__main__":
    with duckdb.connect(config=DB) as c:
        packets(c, "--write" in sys.argv)
