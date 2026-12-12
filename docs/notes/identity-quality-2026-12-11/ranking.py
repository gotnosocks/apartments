"""Compare default Deals under the same support and blind-review previously unseen ads."""

from collections import Counter
from pathlib import Path
import random
import json

import duckdb

from apartments.site import deals, facts
from snapshot import DB, OUT, ROOT, DATA
from evidence import mask as masked
import csv


def indexed(path):
    with path.open() as stream:
        data = list(csv.DictReader(stream))
    rows = {r["listing_id"]: r for r in data}
    if len(rows) != len(data) or not all(rows):
        raise ValueError(f"missing or duplicate id in {path}")
    return rows


def write(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


REFRESH = (
    ROOT
    / "tmp/deals-refresh"
    / "drift-building-phase-unitkn-ablate-b0-onefit-be73acf1-mbq-live-1205"
)
PRIOR = Path(__file__).parent.parent / "archive-outliers-2026-12-11" / "ranking.csv"


def ranking(path, diag):
    raw = json.loads(path.read_text())
    ids = [r["listing_id"] for r in raw]
    assert len(set(ids)) == len(raw) == 9981
    rows = deals.load_rows(raw, diag=diag.ads_by_id(ids), peers=diag.peers(ids))
    order = deals.choose(rows)
    return {r["listing_id"]: r for r in raw}, [r["listing_id"] for r in order[:100]]


def supplement(new, idx, out, seed):
    rng = random.Random(seed)
    keys = sorted(new) + rng.sample(sorted(set(idx) - new), 20)
    rng.shuffle(keys)
    with duckdb.connect(config=DB) as db:
        texts = {
            str(k): (lease, txt)
            for k, lease, txt in db.sql(f"""
            select listing_id,lease_term,description from '{REFRESH}/texts.parquet'
            join '{DATA}/ads-096b2a43d57b2fac.parquet' using(listing_id)""").fetchall()
        }
    (out / "blind").mkdir(exist_ok=True)
    with (out / "blind/entrants.jsonl").open("w") as f:
        for k in keys:
            ad = {
                field: idx[k][field]
                for field in (
                    "listing_id",
                    "building",
                    "unit",
                    "bedrooms",
                    "full_baths",
                    "half_baths",
                    "square_feet",
                    "months_free",
                )
            }
            ad["lease_term"], desc = texts[k]
            ad["description"] = masked(desc)
            f.write(json.dumps(ad, ensure_ascii=False) + "\n")


def main(out=OUT, seed=20261212, previous=()):
    root = REFRESH / "site-staging"
    diag = facts.load(root)
    assert diag
    x, a = ranking(Path("output/archive-audit/after/deals.json"), diag)
    y, b = ranking(out / "after/deals.json", diag)
    assert x.keys() == y.keys()
    for k in x:
        assert all(
            x[k][col] == y[k][col]
            for col in ("ask", "bedrooms", "full_baths", "half_baths")
        )
    reviews = indexed(PRIOR)
    for rank, k in enumerate(a, 1):
        assert int(reviews[k]["after_rank"]) == rank
    print("Retained", len(set(a) & set(b)), "of 100")
    for panel in previous:
        for k, row in indexed(panel).items():
            reviews.setdefault(k, row)
    extra = out / "blind/entrants.csv"
    unseen = set(b) - reviews.keys()
    if unseen and not extra.is_file():
        supplement(unseen, y, out, seed)
        raise SystemExit("Review the masked supplement before counting displacements")
    if unseen:
        labels = indexed(extra)
        ids = [
            str(json.loads(line)["listing_id"])
            for line in extra.with_suffix(".jsonl").read_text().splitlines()
        ]
        assert list(labels) == ids
        assert all(
            r["verdict"] in {"ordinary", "unclear", "misleading"}
            and r["reason"].strip()
            for r in labels.values()
        )
        reviews.update({k: labels[k] for k in unseen})
    for group in (a, b, sorted(set(a) - set(b)), sorted(set(b) - set(a))):
        print(Counter(reviews[k]["verdict"] for k in group))
    write(
        out / "ranking.csv",
        [
            dict(
                listing_id=k,
                before_rank=a.index(k) + 1 if k in a else "",
                after_rank=b.index(k) + 1 if k in b else "",
                verdict=reviews[k]["verdict"],
            )
            for k in sorted(set(a + b))
        ],
    )


if __name__ == "__main__":
    main()
