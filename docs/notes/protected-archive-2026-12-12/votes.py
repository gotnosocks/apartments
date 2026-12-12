"""Validate the masked history reads. Record only anonymous verdict counts."""

import csv
from collections import Counter
import json

from links import SAMPLE, write

OUT = SAMPLE.parent.parent
BLIND = OUT / "blind"


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check():
    ads = list(map(json.loads, (BLIND / "overlap-1.jsonl").read_text().splitlines()))
    ids = [a["pair"] for a in ads]
    assert len(set(ids)) == len(ids) == 92
    key = load(OUT / "overlap-key.csv")
    assert [r["pair"] for r in key] == ids
    assert Counter(r["stratum"] for r in key) == {"overlap": 46, "control": 46}
    reads = []
    for reader in ["google", "claude"]:
        rows = load(BLIND / f"{reader}.csv")
        assert [r["pair"] for r in rows] == ids
        for r in rows:
            assert list(r) == ["pair", "verdict", "code", "reason"]
            assert r["verdict"] in {"same", "different", "unclear"}
            assert r["code"] in {
                "unit",
                "floor",
                "layout",
                "conversion",
                "outdoor",
                "media",
                "copy",
                "sparse",
                "other",
            }
            assert 5 <= len(r["reason"].split()) <= 18
        reads.append(rows)
    counts = Counter(
        (r["stratum"], a["verdict"], b["verdict"])
        for r, a, b in zip(key, *reads, strict=True)
    )
    write(
        "votes.csv",
        [
            dict(group=k[0], google=k[1], claude=k[2], pairs=v)
            for k, v in sorted(counts.items())
        ],
    )
    sensitivity = []
    for group in ("overlap", "control"):
        sample = [
            (r, a, b)
            for k, r, a, b in zip(key, ads, *reads, strict=True)
            if k["stratum"] == group
        ]

        def outdoor(r):
            x, y = (set(r[t].get("outdoor") or []) for t in ("older", "later"))
            return bool(x and y and x != y)

        def agree(a, b):
            return a["verdict"] == b["verdict"] == "same"

        sensitivity.append(
            dict(
                group=group,
                n=len(sample),
                buildings=len({r["building"] for r, _, _ in sample}),
                largest=max(Counter(r["building"] for r, _, _ in sample).values()),
                both_same=sum(agree(a, b) for _, a, b in sample),
                outdoor_conflict=sum(outdoor(r) for r, _, _ in sample),
                same_without_conflict=sum(
                    agree(a, b) and not outdoor(r) for r, a, b in sample
                ),
            )
        )
    write("outdoor.csv", sensitivity)


if __name__ == "__main__":
    check()
