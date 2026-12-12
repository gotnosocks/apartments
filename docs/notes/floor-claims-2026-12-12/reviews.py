"""Verify blind reads and compute the prespecified evidence decisions, at full precision."""

import argparse
import csv
import json
from collections import Counter

from packet import BLIND, ROUTES
from inventory import OUT
from verify import HERE, save

FILE = HERE / "reviews.csv"


def panel(reader, j, ids):
    with (BLIND / f"{reader}-{j}.csv").open() as f:
        data = csv.DictReader(f, strict=True)
        assert data.fieldnames == ["id", "floor", "reason"]
        rows = list(data)
    assert [r["id"] for r in rows] == ids and len(ids) == 60
    valid = {"unclear"} | {str(x) for x in range(1, 100)}
    assert all(
        None not in r and r["floor"] in valid and r["reason"].strip() for r in rows
    ), (reader, j)
    lengths = sum(not 5 <= len(r["reason"].split()) <= 18 for r in rows)
    if lengths:
        print(reader, j, "length exceptions", lengths)
    return {r["id"]: r["floor"] for r in rows}


def merge():
    key = json.loads((OUT / "key.json").read_text())
    out = []
    for j in range(1, 7):
        ids = [
            json.loads(line)["id"]
            for line in (BLIND / f"levels-{j}.jsonl").read_text().splitlines()
        ]
        a, b = [("google", "claude"), ("google", "openai"), ("claude", "openai")][
            (j - 1) // 2
        ]
        one, two = panel(a, j, ids), panel(b, j, ids)
        for k in ids:
            out.append(
                dict(id=k, **key[k], reader1=a, level1=one[k], reader2=b, level2=two[k])
            )
    assert len(out) == len({r["listing_id"] for r in out}) == len(key) == 360
    with FILE.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check():
    evidence = {r["route"]: r for r in read(HERE / "verification.csv")}
    impact = {r["route"]: r for r in read(HERE / "exposure.csv")}
    votes = read(FILE)
    results = []
    for name in ROUTES:
        rows = [r for r in votes if r["route"] == name]
        assert len(rows) == 100
        failure = [
            r["id"] for r in rows if not r["level"] == r["level1"] == r["level2"]
        ]
        print(name, "unsupported", failure)
        ok = 100 - len(failure)
        r = evidence[name]
        label = int(r["label_within"]) / int(r["label_n"])
        same = int(r["repeated_same"]) / int(r["repeat_n"])
        within = int(r["repeated_within"]) / int(r["repeat_n"])
        passes = ok >= 95 and label >= 0.95 and same >= 0.90 and within >= 0.97
        results.append(
            dict(
                route=name,
                support=ok,
                label_within=label,
                repeated_same=same,
                repeated_within=within,
                eligible=passes,
            )
        )
    print(
        "Comparison",
        Counter(
            "both unclear"
            if r["level1"] == r["level2"] == "unclear"
            else "same number"
            if r["level1"] == r["level2"]
            else "disagree"
            for r in votes
            if r["route"] == "comparison"
        ),
    )
    save("checks.csv", results)
    valid = [impact[r["route"]] for r in results if r["eligible"]]
    print(
        {
            k: sum(int(r[k]) for r in valid)
            for k in ("ads", "closed", "ground", "upper", "active")
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--merge", action="store_true")
    if p.parse_args().merge:
        merge()
    check()
