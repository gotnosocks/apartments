"""Retain votes about entire two-label histories, with no free text."""

import csv
from collections import Counter
import json
from pathlib import Path

from snapshot import OUT


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def merge():
    key = {r["ref"]: r["listing_id"] for r in rows(OUT / "families-key.csv")}
    results = []
    for i, second in [(1, "claude"), (2, "google")]:
        group = [
            json.loads(line)
            for line in (OUT / f"blind/families-{i}.jsonl").read_text().splitlines()
        ]
        ids = [r["family"] for r in group]
        votes = {}
        for name in ("openai", second):
            votes[name] = rows(OUT / f"blind/{name}-families-{i}.csv")
            assert [r["family"] for r in votes[name]] == ids
        for j, g in enumerate(group):
            item = dict(family=g["family"], ads=len(g["ads"]), second_reader=second)
            labels = {a["ref"]: a["label"] for a in g["ads"]}
            assert len(set(labels.values())) == 2
            for k, reader in enumerate(("openai", second), 1):
                vote = votes[reader][j]
                assert (
                    vote["verdict"] in ("supported", "conflict", "unclear")
                    and vote["reason"].strip()
                )
                a, b = vote["ref_a"], vote["ref_b"]
                assert labels[a] != labels[b], (g["family"], reader)
                item.update(
                    {
                        f"vote{k}": vote["verdict"],
                        f"first_ad{k}": key[a],
                        f"second_ad{k}": key[b],
                    }
                )
            results.append(item)
    assert len(results) == 39 and sum(r["ads"] for r in results) == 304
    with (OUT / "family-votes.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(results, key=lambda r: r["family"]))
    return results


def report(records):
    print(Counter((r["vote1"], r["vote2"]) for r in records))
    print([r["family"] for r in records if r["vote1"] == r["vote2"] == "supported"])


if __name__ == "__main__":
    import sys

    report(
        merge()
        if "--merge" in sys.argv
        else rows(Path(__file__).with_name("family-votes.csv"))
    )
