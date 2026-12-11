"""Join trait labels only after the reader finishes. Report uncertainty per group."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from sample import OUT
from reviews import indexed, write

READ = OUT / "misses"
GROUPS = ("low", "control", "high")


def merge():
    records = [json.loads(row) for row in (READ / "ads.jsonl").read_text().splitlines()]
    ids = [str(r["listing_id"]) for r in records]
    key = json.loads((READ / "key.json").read_text())
    labels = indexed(READ / "traits.csv")
    assert set(labels) == set(ids) == set(key) and len(ids) == 60
    assert Counter(key.values()) == {k: 20 for k in GROUPS}
    rows = []
    for k in ids:
        r = labels[k]
        assert r["reason"].strip() and r["traits"].strip()
        traits = r["traits"].split("|")
        # The reader explicitly withdrew confidence in the photo-only staging inference.
        if k == "4401215" and "virtual_staging" in traits:
            traits.remove("virtual_staging")
        rows.append(dict(listing_id=k, group=key[k], traits="|".join(traits)))
    print(
        "Stored images",
        sum(len(r["stored_images"]) for r in records),
        "for",
        sum(bool(r["stored_images"]) for r in records),
        "ads",
    )
    write(OUT / "misses.csv", rows)


def wilson(n, total):
    z = 1.96
    p = n / total
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    center = p + z * z / (2 * total)
    return [
        round(max(0, 100 * (center + d * half) / (1 + z * z / total)), 1)
        for d in (-1, 1)
    ]


def report(path):
    rows = indexed(path)
    counts = {group: Counter() for group in GROUPS}
    for row in rows.values():
        counts[row["group"]].update(set(row["traits"].split("|")))
    for name in sorted(set().union(*counts.values())):
        n = [counts[group][name] for group in GROUPS]
        print(name, n, [wilson(i, 20) for i in n])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--merge", action="store_true")
    args = p.parse_args()
    if args.merge:
        merge()
        report(OUT / "misses.csv")
    else:
        report(Path(__file__).with_name("misses.csv"))
