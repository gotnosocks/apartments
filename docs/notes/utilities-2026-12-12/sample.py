"""Sample billing claims without looking at prices or any scoring output."""

import json
from pathlib import Path
import random
import sys

import duckdb
from inventory import DB, OUT

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "product-integrity-2026-12-12")
)
from packets import mask

BLIND = OUT / "blind"


def draw(c):
    sample = []
    c.sql(f"""create temp table options as select listing_id,route,building
        from read_csv('{OUT}/archive-1.csv',types={{'listing_id':'varchar'}}) join '{OUT}/archive.parquet' using(listing_id)
        qualify row_number() over(partition by building,route order by md5('billpick:'||listing_id))<=2""")
    rows = c.sql(f"""select o.*,txt from options o join '{OUT}/archive.parquet' a using(listing_id)
           qualify row_number() over(partition by route order by md5('billbuild:'||o.building),listing_id)<=1500
           order by md5('billbuild:'||o.building),listing_id""").fetchall()
    used = set()
    texts = set()
    for group, n in [("separate", 90), ("power", 90), ("heat", 90), ("unresolved", 30)]:
        for k, g, b, t in rows:
            if g != group or b in used:
                continue
            ad = mask(t)
            if not ad or ad.lower() in texts:
                continue
            used.add(b)
            texts.add(ad.lower())
            sample.append((k, g, ad))
            n -= 1
            if not n:
                break
        assert n == 0
    random.Random(202612128).shuffle(sample)
    assert len(used) == len(texts) == len(sample) == 300
    BLIND.mkdir(exist_ok=True)
    key = {}
    for j in range(3):
        with (BLIND / f"ads-{j + 1}.jsonl").open("w") as f:
            for i, (k, g, t) in enumerate(sample[j * 100 : j * 100 + 100], j * 100 + 1):
                ref = f"b{i:03d}"
                key[ref] = dict(listing_id=k, group=g)
                print(
                    json.dumps(dict(id=ref, description=t), ensure_ascii=False), file=f
                )
    (OUT / "key.json").write_text(json.dumps(key, indent=2) + "\n")


if __name__ == "__main__":
    with duckdb.connect(config=DB) as c:
        draw(c)
