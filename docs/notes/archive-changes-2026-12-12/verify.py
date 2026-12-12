"""Join two masked readings after checking key alignment. Publish counts only."""

from collections import Counter
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "identity-quality-2026-12-11"))
from reviews import BLIND, OUT, read, votes


def report():
    key = read(OUT / "links-key.csv")
    cases = [
        json.loads(line) for line in (BLIND / "links-1.jsonl").read_text().splitlines()
    ]
    ids = [r["pair"] for r in cases]
    assert len(ids) == 119 and ids == [r["pair"] for r in key]
    a, b = [votes(BLIND / f"links-{name}.csv", ids) for name in ("google", "claude")]
    counts = {}
    sites = {}
    for r, ad, x, y in zip(key, cases, a, b, strict=True):
        group = r["stratum"]
        v, w = x["verdict"], y["verdict"]
        decision = v if v == w else "one_unclear" if "unclear" in (v, w) else "opposed"
        sites.setdefault(group, set()).add(ad["building"])
        counts.setdefault(group, Counter())[decision] += 1
    with (HERE / "links.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        fields = ["same", "different", "unclear", "one_unclear", "opposed"]
        writer.writerow(["stratum", "buildings", "pairs", *fields])
        for name, results in sorted(counts.items()):
            writer.writerow(
                [name, len(sites[name]), results.total(), *[results[k] for k in fields]]
            )


if __name__ == "__main__":
    report()
