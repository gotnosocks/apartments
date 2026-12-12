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


def check(path, arm, source=OUT, save=HERE, extended=False):
    root = source / arm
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
    with (save / f"{arm}-traits.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["trait", *counters])
        for k in sorted(total, key=lambda name: (-total[name], name)):
            if total[k] >= 3:
                w.writerow([k, *[c[k] for c in counters.values()]])
    terms = TERMS.copy()
    if extended:
        terms.update(
            sparse_text=r"(?s)^.{0,20}$",
            in_unit_laundry=r"\b(?:washer (?:and|&) dryer|washer/dryer|in[- ]unit laundry)\b",
            outdoor=r"\b(?:balcony|terrace|private (?:deck|garden|yard))\b",
            commercial_offer=r"\b(?:retail space|office space for (?:lease|rent)|commercial (?:space|lease))\b",
            luxury=PHRASES["luxury"],
        )
    report(path, save / f"{arm}-followup.csv", terms)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("arm", choices=["base", "trial"])
    p.add_argument("--source", type=Path, default=OUT)
    p.add_argument("--save", type=Path, default=HERE)
    p.add_argument("--extended", action="store_true")
    args = p.parse_args()
    check(args.path, args.arm, args.source, args.save, args.extended)
