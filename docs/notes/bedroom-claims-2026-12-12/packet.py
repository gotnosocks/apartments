"""Blind reviews of unseen buildings, plus comparison ads describing individual rooms."""

import json
import random
import re
import sys
from pathlib import Path
import duckdb

from inventory import DB, OUT

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "product-integrity-2026-12-12")
)
from packets import mask


def draw(c):
    options = c.sql(rf"""select listing_id,building,description,route,stated,bedrooms from '{OUT}/fit.parquet' f
       left join read_csv('{OUT}/fit-1.csv',all_varchar=true) using(listing_id)
       where fold=1 and bedrooms>=2 and (route in ('extra','subject') or
          (route is null and regexp_matches(lower(description),'\b(?:one|1|two|2) bedroom[s]? (?:has|have|fits?|looks?|faces?|sits?|overlooks?)\b')))
       order by md5('explicit:20261212:'||listing_id),listing_id""").fetchall()
    used = set()
    texts = set()
    rows = []
    for label, goal in [("subject", 90), ("extra", 90), (None, 40)]:
        n = 0
        for lid, b, t, route, guess, beds in options:
            if route != label or b in used:
                continue
            description = mask(t)
            token = re.sub(r"\W+", "", description.lower())
            if not token or token in texts:
                continue
            used.add(b)
            texts.add(token)
            rows.append(
                (
                    dict(
                        listing_id=lid,
                        route=route or "comparison",
                        stated=guess,
                        coded=int(beds),
                    ),
                    description,
                )
            )
            n += 1
            if n == goal:
                break
        assert n == goal, (label, n)
    rng = random.Random(202612124)
    rng.shuffle(rows)
    key = {}
    blind = OUT / "blind"
    blind.mkdir(exist_ok=True)
    for j in range(4):
        with (blind / f"claims-{j + 1}.jsonl").open("w") as f:
            for i, (ref, text) in enumerate(rows[j * 55 : (j + 1) * 55], j * 55 + 1):
                k = f"c{i:03d}"
                key[k] = ref
                f.write(
                    json.dumps(dict(id=k, description=text), ensure_ascii=False) + "\n"
                )
    assert len(key) == len(used) == len(texts) == 220
    (OUT / "key.json").write_text(json.dumps(key, indent=2) + "\n")


if __name__ == "__main__":
    with duckdb.connect(config=DB) as db:
        draw(db)
