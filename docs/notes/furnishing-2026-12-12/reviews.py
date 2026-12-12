"""Check both reads before associating a decision with a group or listing."""

from collections import Counter
import csv
import json
from pathlib import Path

from sample import BLIND, OUT

HERE = Path(__file__).parent
VALID = {"amenity", "included", "required", "optional", "other", "unclear"}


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
    for name, n in dict(building=150, weighted=50, required=80, other=20).items():
        group = [r for r in rows if r["group"] == name]
        assert len(group) == n
        votes = Counter((r["first"], r["second"]) for r in group)
        print(name, votes)
        if name == "other":
            continue
        expected = "required" if name == "required" else "amenity"
        failures = [r["id"] for r in group if not r["first"] == r["second"] == expected]
        ok = len(failures) * 100 <= 2 * n
        if expected == "amenity":
            ok = ok and not any("required" in k for k in votes)
        print("supported", ok, "exceptions", failures)


if __name__ == "__main__":
    import sys

    if "--merge" in sys.argv:
        merge()
    check()
