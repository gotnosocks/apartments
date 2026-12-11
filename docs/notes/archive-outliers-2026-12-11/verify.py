"""Freeze the confirmation packet without exposing flags, asks, folds or ranks."""

import csv
import json
import random
import re
from sample import DB, OUT
from rentfrontier.fractional_beds import stated_half
import duckdb


def blind(t):
    return " ".join(
        re.sub(
            r"(?i)(?:\$\s*|USD\s*)[\d.,]+|\b\d{1,3},\d{3}\b|\b\d{3,}(?:\.\d+)?(?:k|/mo)?\b|\b\d+(?:\.\d+)?k\b",
            "[masked]",
            t,
        ).split()
    )


def main():
    db = duckdb.connect(config=DB)
    df = (
        db.sql(f"""select * from '{OUT}/fractional.parquet' order by listing_id""")
        .to_arrow_table()
        .to_pylist()
    )
    changes = {}
    yes = []
    no = []
    for row in df:
        k = row["listing_id"]
        val = stated_half(row["txt"], row["bedrooms"])
        if (
            row["bed_text"] is not None
            or row["bed_flex_at"]
            or row["bed_text_fewer"]
            or row["bed_text_more"]
        ):
            continue
        if val is not None:
            changes[k] = val
        if row["fold"] == 1:
            (yes if val is not None else no).append(
                dict(listing_id=k, bedrooms=row["bedrooms"], text=blind(row["txt"]))
            )
    rng = random.Random(121125)
    packet = rng.sample(yes, 100) + rng.sample(no, 40)
    rng.shuffle(packet)
    print(len(changes), len(yes), len(no))
    with (OUT / "blind/confirmation.jsonl").open("w") as f:
        for r in packet:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (OUT / "changes.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["listing_id", "value"])
        w.writerows(changes.items())


if __name__ == "__main__":
    main()
