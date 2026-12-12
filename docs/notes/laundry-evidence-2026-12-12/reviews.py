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
        assert data.fieldnames == ["id", "verdict", "reason"]
        rows = list(data)
    assert [r["id"] for r in rows] == ids and len(ids) == 100
    for r in rows:
        assert None not in r and r["verdict"] in VALID and r["reason"].strip(), r["id"]
        if not 5 <= len(r["reason"].split()) <= 18:
            print("length exception", reader, r["id"])
    if reader == "evidence":
        for row, line in zip(
            rows, (BLIND / f"ads-{j}.jsonl").read_text().splitlines(), strict=True
        ):
            assert row["reason"] in json.loads(line)["description"], row["id"]
    return {r["id"]: r["verdict"] for r in rows}


def merge():
    key = json.loads((OUT / "key.json").read_text())
    rows = []
    for j, (a, b) in enumerate(
        [("google", "claude"), ("google", "evidence"), ("claude", "evidence")], 1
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
    for name, n in dict(unset=120, building=120, excluded=30, loose=30).items():
        g = [r for r in rows if r["group"] == name]
        assert len(g) == n
        votes = Counter((r["first"], r["second"]) for r in g)
        print(name, votes)
        if name in ("unset", "building"):
            exceptions = [
                r["id"] for r in g if not r["first"] == r["second"] == "private"
            ]
            print(
                "supported",
                n - len(exceptions) >= 118
                and not any({"shared", "excluded"}.intersection(v) for v in votes),
                "exceptions",
                exceptions,
            )


if __name__ == "__main__":
    import sys

    if "--merge" in sys.argv:
        merge()
    check()
