"""Check both reads before associating a decision with a group or listing."""

from collections import Counter
import csv
import json
from pathlib import Path

from sample import BLIND, OUT

HERE = Path(__file__).parent
VALID = {"private", "shared", "excluded", "unclear"}


def panel(reader, j, ids):
    with (BLIND / f"{reader}-{j}.csv").open() as f:
        data = csv.DictReader(f, strict=True)
        assert data.fieldnames == ["id", "verdict", "quote"]
        rows = list(data)
    assert [r["id"] for r in rows] == ids and len(ids) == 100
    for r in rows:
        assert None not in r and r["verdict"] in VALID and r["quote"].strip(), r["id"]
        # The headline is followed immediately by a masked measurement.
        if r["id"] == "o103" and r["quote"] == "Private patio":
            print("short span", reader, r["id"])
        else:
            assert 3 <= len(r["quote"].split()) <= 14, r["id"]
        assert not any(t in r["quote"] for t in ["[masked]", "[contact]", "$", "@"]), r[
            "id"
        ]
    for row, line in zip(
        rows, (BLIND / f"ads-{j}.jsonl").read_text().splitlines(), strict=True
    ):
        assert row["quote"] in json.loads(line)["description"], row["id"]
    return {r["id"]: r["verdict"] for r in rows}


def merge():
    key = json.loads((OUT / "key.json").read_text())
    rows = []
    for j, (a, b) in enumerate(
        [("google", "claude"), ("google", "openai"), ("claude", "openai")], 1
    ):
        ids = [
            json.loads(line)["id"]
            for line in (BLIND / f"ads-{j}.jsonl").read_text().splitlines()
        ]
        x, y = panel(a, j, ids), panel(b, j, ids)
        for k in ids:
            rows.append(
                dict(id=k, **key[k], reader1=a, first=x[k], reader2=b, second=y[k])
            )
    assert len(rows) == len({r["listing_id"] for r in rows}) == len(key) == 300
    with (HERE / "reads.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def check():
    with (HERE / "reads.csv").open() as f:
        rows = list(csv.DictReader(f))
    for name, n, minimum in [
        ("linked", 160, 157),
        ("heading", 80, 79),
        ("control", 60, None),
    ]:
        g = [r for r in rows if r["group"] == name]
        assert len(g) == n
        votes = Counter((r["first"], r["second"]) for r in g)
        print(name, votes)
        if minimum:
            unsupported = [
                r["id"]
                for r in g
                if r["id"] == "o103" or not r["first"] == r["second"] == "private"
            ]
            passed = n - len(unsupported) >= minimum and not any(
                v in {("shared", "shared"), ("excluded", "excluded")} for v in votes
            )
            print("passed", passed, unsupported)


if __name__ == "__main__":
    import sys

    if "--merge" in sys.argv:
        merge()
    check()
