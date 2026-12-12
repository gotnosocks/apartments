"""Enrich for all incentive keywords plus a random check on the remainder."""

import csv
import json
import random
import re

import pyarrow.parquet as pq

from audit import PRIVATE
from rentfrontier.net_months import masked


def clean(text):
    t = re.sub(
        r"(?i)https?://\S+|[\w.+-]+@[\w.-]+|\b(?:\+?1[ -.])?\(?\d{3}\)?[ -.]*\d{3}[ -.]*\d{4}\b",
        "[contact]",
        text or "",
    )
    return " ".join(masked(t).replace("$0", "[masked]").split())


def run():
    rows = {
        int(r["listing_id"]) for r in csv.DictReader((PRIVATE / "review.csv").open())
    }
    important = []
    other = []
    for batch in pq.ParquetFile(
        "output/active/archive.parquet", pre_buffer=False
    ).iter_batches(batch_size=256):
        for r in batch.to_pylist():
            i = r["listing_id"]
            if i not in rows:
                continue
            a, b = [
                clean(json.loads(r[k + "_raw"]).get("description"))
                for k in ("active", "last")
            ]
            item = dict(listing_id=i, earlier=a, later=b if a != b else None)
            if re.search(
                r"(?i)free|concess|net[ -]?(?:effective|rent|price)|incentiv|credit|compliment|months? off|abatement|waive|discount|\bon us\b",
                a + " " + b,
            ):
                important.append(item)
            else:
                other.append(item)
    rng = random.Random(20261212)
    take = important + rng.sample(other, 25)
    rng.shuffle(take)
    key = []
    (PRIVATE / "blind").mkdir(exist_ok=True)
    with (PRIVATE / "blind" / "terms.jsonl").open("w") as f:
        for j, item in enumerate(take, 1):
            ref = f"e{j:03}"
            key.append(
                dict(
                    id=ref, screen=int(item in important), listing_id=item["listing_id"]
                )
            )
            f.write(
                json.dumps(
                    {"id": ref, "earlier": item["earlier"], "later": item["later"]},
                    ensure_ascii=False,
                )
                + "\n"
            )
    with (PRIVATE / "key.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0]))
        w.writeheader()
        w.writerows(key)
    print(len(important), len(other), len(take))


if __name__ == "__main__":
    run()
