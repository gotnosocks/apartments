"""Draw the registered sample, with randomized identifiers and prices masked."""

from collections import Counter
import json
from pathlib import Path
import random
import sys

import duckdb
from census import DB, OUT

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "product-integrity-2026-12-12")
)
from packets import mask

BLIND = OUT / "blind"


def draw(c):
    sample = []
    rng = random.Random(202612127)
    hits = c.sql(f"""select listing_id,building,copy from '{OUT}/undo-archive-1.parquet'
                  order by listing_id""").fetchall()
    by_building = {}
    rng.shuffle(hits)
    for row in hits:
        by_building.setdefault(row[1], []).append(row)
    buildings = sorted(by_building)
    rng.shuffle(buildings)
    seen = set()
    for b in buildings:
        for k, _, copy in by_building[b]:
            val = tuple(mask(t).lower() for t in copy)
            if val not in seen:
                seen.add(val)
                sample.append((k, "building", copy))
                break
        if len(sample) == 150:
            break
    assert len(sample) == 150
    taken = {k for k, _, _ in sample}
    sample.extend(
        (k, "weighted", copy)
        for k, _, copy in rng.sample(
            [(k, b, t) for k, b, t in hits if k not in taken], 50
        )
    )
    missed = c.sql(f"""select listing_id,copy from '{OUT}/missed-archive-1.parquet'
                      order by listing_id""").fetchall()
    sample.extend(
        (k, "required", copy) for k, copy in rng.sample(missed, min(len(missed), 80))
    )
    others = c.sql(f"""select listing_id::varchar,list(distinct txt order by txt)
        from '{OUT}/excluded-archive.parquet' where fold=1 and sole and identified
        and listing_id::varchar not in (select listing_id from '{OUT}/undo-archive-1.parquet')
        group by listing_id having not bool_or(feature or rate) order by listing_id""").fetchall()
    sample.extend(
        (k, "other", copy) for k, copy in rng.sample(others, 300 - len(sample))
    )
    assert len({k for k, _, _ in sample}) == len(sample) == 300
    rng.shuffle(sample)
    BLIND.mkdir(exist_ok=True)
    key = {}
    for j in range(3):
        with (BLIND / f"ads-{j + 1}.jsonl").open("w") as f:
            for i, (k, g, copy) in enumerate(
                sample[j * 100 : j * 100 + 100], j * 100 + 1
            ):
                ref = f"s{i:03d}"
                key[ref] = dict(listing_id=k, group=g)
                print(
                    json.dumps(
                        dict(id=ref, descriptions=[mask(t) for t in copy]),
                        ensure_ascii=False,
                    ),
                    file=f,
                )
    (OUT / "key.json").write_text(json.dumps(key, indent=2) + "\n")
    print(Counter(g for _, g, _ in sample))


if __name__ == "__main__":
    with duckdb.connect(config=DB) as c:
        draw(c)
