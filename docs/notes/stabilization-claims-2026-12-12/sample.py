"""Separate dwelling and building claims with no labels or rents."""

import csv
import json
from pathlib import Path
import random
import re
import sys
import duckdb
import pyarrow as pa

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "identity-quality-2026-12-11"))
from snapshot import DATA, FILES, OUT as CACHE

sys.path.insert(0, str(HERE.parent / "product-integrity-2026-12-12"))
from packets import mask

OUT = Path("output/stabilization")
BLIND = OUT / "blind"
DB = dict(memory_limit="1350MB", threads=2, preserve_insertion_order=False)
OLD = re.compile(r"rent[- ]stabiliz")
SITE = re.compile(
    r"\brent[- ]stabilized[ -]+(?:building|bldg|development|complex|property|community)\b"
)
UNIT = re.compile(
    r"\bstabili[sz]ed[ -]+(?:apartment|unit|lease|rent|studio|apt|[1-6]|one|two|three|four|home|jr|loft)\b|\brent[ -]*stabili[sz]ed\b"
)
VETO = re.compile(
    r"\b(?:not|no longer|non|never|isn.t|might|may|could|formerly|under certain|if eligible|subject to|qualif\w*|select(?:ed)?|some|other|previously|only if|will be)\b.{0,40}stabili[sz]|stabili[sz].{0,26}\b(?:building|development|bldg|property|apartments|units|complex|leases|community|properties|options|available upon|if|upon approval|eligible|subject to|may|formerly|previously)\b"
)


def tag(text):
    t = text.lower()
    old = len(t) > 20 and bool(OLD.search(t))
    x = " ".join(t.split())
    unique = len(re.findall("stabili[sz]", x)) == 1
    if old and unique and SITE.search(x):
        return "building"
    if not old and unique and len(t) > 20 and UNIT.search(x) and not VETO.search(x):
        return "unit"
    return "remaining" if not old else "retained"


def inventory(c, name):
    c.sql(f"""create or replace temp table ads as
           select listing_id,txt from '{CACHE}/{name}.parquet'
           where regexp_matches(txt,'(?i)stabili[sz]')""")
    values = c.sql("select listing_id,txt from ads order by listing_id").fetchall()
    c.register(
        "labels",
        pa.table(
            {"listing_id": [i for i, _ in values], "arm": [tag(t) for _, t in values]}
        ),
    )
    c.sql(f"""copy (select l.listing_id,l.arm,r.building,md5_number_lower(r.building)%2 as fold
        from labels l join '{DATA}/rows-{FILES[name][0]}.parquet' r using(listing_id)
        order by 1) to '{OUT}/{name}.parquet' (format parquet)""")
    c.unregister("labels")
    summary = c.sql(f"""select arm,fold,count(*) n,count(distinct building) buildings
         from '{OUT}/{name}.parquet' group by 1,2 order by 1,2""")
    with (HERE / f"{name}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(summary.columns)
        w.writerows(summary.fetchall())


def draw(c):
    seen = set()
    texts = set()
    sample = []
    for arm, n in [("unit", 120), ("building", 120), ("remaining", 60)]:
        rows = c.sql(
            f"""select x.listing_id,x.building,a.txt from '{OUT}/archive.parquet' x
              join ads a using(listing_id) where fold=1 and arm=?
              order by md5('stabilization:' || x.building),md5(x.listing_id)""",
            params=[arm],
        ).fetchall()
        for i, b, t in rows:
            description = mask(t)
            if b in seen or description.lower() in texts:
                continue
            seen.add(b)
            texts.add(description.lower())
            sample.append((i, arm, description))
            n -= 1
            if n == 0:
                break
        assert n == 0, (arm, n)
    random.Random(2026121221).shuffle(sample)
    key = {}
    BLIND.mkdir(exist_ok=True, parents=True)
    for j in range(3):
        with (BLIND / f"ads-{j + 1}.jsonl").open("w") as f:
            for index, (i, arm, t) in enumerate(
                sample[100 * j : 100 * j + 100], 100 * j + 1
            ):
                ref = f"r{index:03d}"
                key[ref] = {"listing_id": i, "group": arm}
                print(
                    json.dumps(dict(id=ref, description=t), ensure_ascii=False), file=f
                )
    (OUT / "key.json").write_text(json.dumps(key, indent=2) + "\n")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    with duckdb.connect(config=DB) as c:
        c.sql(f"set temp_directory='{OUT}/spill'")
        for name in ("fit", "archive"):
            inventory(c, name)
        draw(c)
