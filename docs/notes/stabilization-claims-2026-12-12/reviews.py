"""Require a literal passage before a positive vote counts. Save no ad text."""

from collections import Counter
import csv
import json
from sample import BLIND, OUT, HERE

VALID = {"unit", "building", "negative", "other", "unclear"}


def panel(reader, j, ads):
    with (BLIND / f"{reader}-{j}.csv").open() as f:
        data = csv.DictReader(f, strict=True)
        assert data.fieldnames == ["id", "verdict", "quote"]
        rows = list(data)
    assert [r["id"] for r in rows] == [a["id"] for a in ads] and len(ads) == 100
    votes = {}
    for r, a in zip(rows, ads, strict=True):
        assert None not in r and r["verdict"] in VALID
        phrase = r["quote"]
        valid = (
            bool(phrase)
            and 2 <= len(phrase.split()) <= 14
            and phrase in a["description"]
        )
        valid = valid and not any(
            t in phrase for t in ["[masked]", "[contact]", "$", "@"]
        )
        votes[r["id"]] = r["verdict"] if valid else "invalid"
    return votes


def merge():
    key = json.loads((OUT / "key.json").read_text())
    rows = []
    for j, (a, b) in enumerate(
        [("google", "claude"), ("google", "openai"), ("claude", "openai")], 1
    ):
        ads = [
            json.loads(s) for s in (BLIND / f"ads-{j}.jsonl").read_text().splitlines()
        ]
        x, y = panel(a, j, ads), panel(b, j, ads)
        for k in x:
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
    for name, n in [("unit", 120), ("building", 120), ("remaining", 60)]:
        group = [r for r in rows if r["group"] == name]
        assert len(group) == n
        votes = Counter((r["first"], r["second"]) for r in group)
        print(name, votes)
        if name != "remaining":
            print(
                "exceptions",
                [r["id"] for r in group if not r["first"] == r["second"] == name],
            )
            print(
                "passed",
                votes[(name, name)] >= 118
                and (name != "unit" or not any("negative" in v for v in votes)),
            )


if __name__ == "__main__":
    import sys

    if "--merge" in sys.argv:
        merge()
    check()
