"""Check candidate traits from the blind read on a separate half of buildings."""

import argparse
from collections import Counter
import csv
from pathlib import Path

from census import OUT
from followup import PHRASES, report
from miss_read import merge

HERE = Path(__file__).parent
TERMS = {
    "high_ceilings": PHRASES["high_ceilings"],
    "prewar": r"\bpre[- ]?war\b",
    "central_ac": r"\bcentral (?:air|a/?c|cooling)\b",
    "walkup": r"\bwalk[- ]?up\b",
    "heat_included": r"\bheat(?: (?:and|&|\+) hot water)? (?:is |are )?included\b",
    "loft": r"\bloft\b",
    "hardwood": PHRASES["hardwood"],
    "renovated": PHRASES["renovated"],
    "dishwasher": PHRASES["dishwasher"],
}


def check(path, arm):
    root = OUT / arm
    merge(root)
    with (root / "misses.csv").open() as f:
        rows = list(csv.DictReader(f))
    counters = {
        key: Counter(
            trait
            for row in rows
            if row["group"] == key
            for trait in set(row["traits"].split("|"))
        )
        for key in ("low", "control", "high")
    }
    total = sum(counters.values(), Counter())
    with (HERE / f"{arm}-traits.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["trait", *counters])
        for k in sorted(total, key=lambda name: (-total[name], name)):
            if total[k] >= 3:
                w.writerow([k, *[c[k] for c in counters.values()]])
    report(path, HERE / f"{arm}-followup.csv", TERMS)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("arm", choices=["base", "trial"])
    args = p.parse_args()
    check(args.path, args.arm)
