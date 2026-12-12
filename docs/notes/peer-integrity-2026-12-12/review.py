"""Unmask source choices after both independent reviews and retain only categorical votes."""

import csv
import json
from collections import Counter
from pathlib import Path

OUT = Path("output/peer")
ROOT = Path(__file__).resolve().parent


def merge():
    ids = [
        json.loads(line)["id"]
        for line in (OUT / "blind/ads.jsonl").read_text().splitlines()
    ]
    key = json.loads((OUT / "key.json").read_text())
    assert ids == list(key) and len(ids) == 52
    rows = {k: dict(id=k, listing_id=key[k]["listing_id"]) for k in ids}
    for reader in ("google", "claude"):
        with (OUT / f"blind/{reader}.csv").open() as f:
            votes = list(csv.DictReader(f))
        assert [v["id"] for v in votes] == ids
        for v in votes:
            k = v["id"]
            assert v["verdict"] in {"A", "B", "neither", "unclear"}
            assert (
                v["code"] in "digit annual copy timing room mixed other sparse".split()
            )
            assert 5 <= len(v["reason"].split()) <= 22
            vote = v["verdict"]
            if vote in ("A", "B"):
                vote = "proposal" if vote == key[k]["proposal"] else "original"
            rows[k][reader] = vote
            rows[k][reader + "_code"] = v["code"]
    print(Counter((v["google"], v["claude"]) for v in rows.values()))
    print(
        "Both support change (either digit/annual)",
        sum(
            v["google"] == v["claude"] == "proposal"
            and bool({v["google_code"], v["claude_code"]} & {"digit", "annual"})
            for v in rows.values()
        ),
    )
    print(
        "Neither cases",
        [(k, v["listing_id"]) for k, v in rows.items() if "neither" in v.values()],
    )
    with (ROOT / "votes.csv").open("w") as f:
        w = csv.DictWriter(
            f, fieldnames=list(next(iter(rows.values()))), lineterminator="\n"
        )
        w.writeheader()
        w.writerows(rows.values())


if __name__ == "__main__":
    merge()
