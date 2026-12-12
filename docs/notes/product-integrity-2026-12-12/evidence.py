"""Obtain literal, short support spans from a third provider without revealing initial labels."""

import csv
from collections import defaultdict
import json
import random
import re

from reviews import FIRST, CODES, BLIND, OUT, records

ROOT = OUT / "proof"
EXCLUDE = {"room", "business", "parking"}


def batch():
    key = json.loads((OUT / "second-key.json").read_text())
    offers, by_provider = {}, defaultdict(list)
    for j, provider in FIRST.items():
        packet = records(BLIND / f"offers-{j}.jsonl")
        offers.update(packet)
        for r in key.values():
            if r["first"] in packet:
                others = set(FIRST.values()) - {provider, r["packet"].split("-")[0]}
                assert len(others) == 1
                by_provider[others.pop()].append(r["first"])
    rng = random.Random(202612130)
    ROOT.mkdir(exist_ok=True)
    lookup = {}
    for who, ids in sorted(by_provider.items()):
        rng.shuffle(ids)
        for j in (1, 2):
            name = f"{who}-{j}"
            with (ROOT / f"{name}.jsonl").open("w") as f:
                for k in ids[j - 1 :: 2]:
                    hidden = f"v{rng.getrandbits(36):09x}"
                    assert hidden not in lookup
                    lookup[hidden] = dict(first=k, packet=name)
                    f.write(
                        json.dumps({**offers[k], "id": hidden}, ensure_ascii=False)
                        + "\n"
                    )
    assert len(lookup) == len(key) == len({r["first"] for r in lookup.values()})
    (OUT / "proof-key.json").write_text(json.dumps(lookup, indent=2) + "\n")


def verify():
    key = json.loads((OUT / "proof-key.json").read_text())
    proof = {}
    for name in sorted({r["packet"] for r in key.values()}):
        packet = records(ROOT / f"{name}.jsonl")
        with (ROOT / f"{name}.csv").open() as f:
            reader = csv.DictReader(f, strict=True)
            assert reader.fieldnames == ["id", "verdict", "quote"]
            rows = list(reader)
        assert [r["id"] for r in rows] == list(packet)
        for r in rows:
            h = r["id"]
            assert key[h]["packet"] == name and None not in r and r["verdict"] in CODES
            k = key[h]["first"]
            q = r["quote"].strip()
            text = packet[h]["description"]
            exact = (
                r["verdict"] in EXCLUDE
                and 3 <= len(q.split()) <= 12
                and q in text
                and not re.search(r"\[|\]|@|\$|\d{3}|https?://", q, re.I)
            )
            assert k not in proof
            proof[k] = (r["verdict"], q, exact)
    assert len(proof) == len(key)
    return proof


if __name__ == "__main__":
    batch()
