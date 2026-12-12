"""Sample different buildings and mix ambiguous controls into independent masked reads."""

import json
from pathlib import Path
import random
import sys

import duckdb
from inventory import OUT, DB

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "product-integrity-2026-12-12")
)
from packets import mask

BLIND = OUT / "blind"
ROUTES = ("placed", "subject", "direct")
RULE = """f.floor_status='unresolved_or_conflicting_capture_labels' and
        f.building_floor_count>=1 and s.usable and s.level<=f.building_floor_count"""


def draw(c):
    candidates = c.sql(f"""with a as (
       select f.listing_id,f.building,t.txt,s.level,case when {RULE} then s.route
          when s.route is null and f.ordinal then 'comparison' end as category
       from '{OUT}/archive.parquet' f join '{OUT}/archive-copy.parquet' t using(listing_id)
       left join read_csv('{OUT}/archive-1.csv',types={{'listing_id':'varchar'}}) s using(listing_id)
       where f.fold=1 and f.listed_floor is null)
       select * from a where category is not null and category<>'walk'
       order by md5('floor:1212:'||listing_id),listing_id""").fetchall()
    used, unique = set(), set()
    selected = []
    for group in (*ROUTES, "comparison"):
        goal = 60 if group == "comparison" else 100
        n = 0
        for k, b, t, level, g in candidates:
            if g != group or b in used:
                continue
            text = mask(t)
            if text.lower() in unique:
                continue
            used.add(b)
            unique.add(text.lower())
            selected.append((dict(listing_id=k, route=g, level=level), text))
            n += 1
            if n == goal:
                break
        assert n == goal
    random.Random(202612126).shuffle(selected)
    assert len(selected) == len(used) == len(unique) == 360
    key = {}
    BLIND.mkdir(exist_ok=True)
    for j in range(6):
        with (BLIND / f"levels-{j + 1}.jsonl").open("w") as f:
            for i, (ref, text) in enumerate(
                selected[60 * j : 60 * (j + 1)], 60 * j + 1
            ):
                row = f"f{i:03d}"
                key[row] = ref
                f.write(
                    json.dumps(dict(id=row, description=text), ensure_ascii=False)
                    + "\n"
                )
    (OUT / "key.json").write_text(json.dumps(key, indent=2) + "\n")


if __name__ == "__main__":
    with duckdb.connect(config=DB) as c:
        draw(c)
