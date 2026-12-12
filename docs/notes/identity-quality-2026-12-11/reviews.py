"""Check each two-reader packet before exposing the sample strata. No rents or copy in git."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from snapshot import OUT

BLIND = OUT / "blind"
VERDICTS = set("same different unclear".split())
CODES = set("unit floor layout conversion outdoor media copy sparse other".split())
PANELS = {
    "discovery": [("openai", "google"), ("openai", "claude"), ("openai", "claude")],
    "confirmation": [("openai", "google"), ("openai", "claude"), ("google", "claude")],
}


def read(path):
    with path.open() as stream:
        data = list(csv.DictReader(stream))
    assert len(data) == len({row["pair"] for row in data}), path
    return data


def votes(path, ids):
    data = read(path)
    assert [v["pair"] for v in data] == ids, path
    for v in data:
        assert list(v) == ["pair", "verdict", "code", "reason"], (path, v["pair"])
        assert v["verdict"] in VERDICTS and v["code"] in CODES, (path, v["pair"])
        assert len(v["reason"].split()) >= 5, (path, v["pair"])
    long = sum(len(v["reason"].split()) > 18 for v in data)
    if long:
        print(path.name, long, "over-length reasons retained verbatim in local file")
    return data


def merge(stage):
    results = {}
    for i, panel in enumerate(PANELS[stage], 1):
        packet = BLIND / f"{stage}-{i}.jsonl"
        ids = [json.loads(line)["pair"] for line in packet.read_text().splitlines()]
        assert len(set(ids)) == len(ids) and not results.keys() & set(ids)
        group = {pair: {} for pair in ids}
        for slot, reader in enumerate(panel, 1):
            suffix = "confirm-" if stage == "confirmation" else ""
            for v in votes(BLIND / f"{reader}-{suffix}{i}.csv", ids):
                group[v["pair"]].update(
                    {
                        f"reader{slot}": reader,
                        f"vote{slot}": v["verdict"],
                        f"code{slot}": v["code"],
                    }
                )
        results.update(group)
    key = read(OUT / f"{stage}-key.csv")
    assert [r["pair"] for r in key] == list(results)
    assert (
        len(key)
        == len({r["listing_id"] for r in key})
        == (300 if stage == "discovery" else 280)
    )
    dest = OUT / f"{stage}.csv"
    rows = [r | results[r["pair"]] for r in key]
    with dest.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def report(rows):
    counts = defaultdict(Counter)
    for r in rows:
        a, b = r["vote1"], r["vote2"]
        outcome = (
            a if a == b else ("opposed" if "unclear" not in (a, b) else "one_unclear")
        )
        counts[r["stratum"]][outcome] += 1
    print("group n same different both_unclear one_unclear opposed")
    for k, c in sorted(counts.items()):
        print(
            k,
            c.total(),
            *(c[x] for x in ("same", "different", "unclear", "one_unclear", "opposed")),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=PANELS)
    p.add_argument("--merge", action="store_true")
    args = p.parse_args()
    report(
        merge(args.stage)
        if args.merge
        else read(Path(__file__).with_name(args.stage + ".csv"))
    )
