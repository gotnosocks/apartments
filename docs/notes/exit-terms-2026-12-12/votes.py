"""Verify paired reads without publishing excerpts or IDs."""

import csv
from collections import Counter
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path("output/exit")
BLIND = OUT / "blind"


def votes(rows, reviewer):
    with (BLIND / f"{reviewer}.csv").open() as f:
        answers = list(csv.DictReader(f))
    assert len(answers) == len(rows) == 159
    decisions = []
    for r, a in zip(rows, answers, strict=True):
        assert list(a) == ["id", "earlier", "later", "quote"] and a["id"] == r["id"]
        pair = (a["earlier"], a["later"])
        assert set(pair) <= {"offer", "none", "withdrawn", "unclear"}
        if r["later"] is None:
            assert pair[0] == pair[1], a["id"]
        quote = a["quote"]
        if set(pair) & {"offer", "withdrawn"}:
            assert 2 <= len(quote.split()) <= 15 and all(
                k not in quote for k in ("[masked]", "[contact]", "@", "$")
            ), a["id"]
            assert quote in r["earlier"] or quote in (r["later"] or ""), a["id"]
        else:
            assert not quote, a["id"]
        decisions.append(pair)
    return decisions


if __name__ == "__main__":
    rows = list(map(json.loads, (BLIND / "terms.jsonl").read_text().splitlines()))
    with (OUT / "key.csv").open() as f:
        key = list(csv.DictReader(f))
    assert len({r["id"] for r in key}) == 159
    assert [r["id"] for r in key] == [r["id"] for r in rows]
    counts = Counter()
    for meta, first, second in zip(
        key, votes(rows, "google"), votes(rows, "claude"), strict=True
    ):
        counts[meta["screen"], *first, *second] += 1
    with (HERE / "votes.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["screen", "a_first", "a_last", "b_first", "b_last", "ads"])
        for k, v in sorted(counts.items()):
            w.writerow([*k, v])
