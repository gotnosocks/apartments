"""Sensitivity to which of two observed asks is scored, without changing either."""

import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "frozen-market-2026-12-12"))
from score import check, PAIRS


def ids(path):
    with path.open() as f:
        raw = list(csv.DictReader(f))
    values = {r["listing_id"] for r in raw}
    assert len(raw) == len(values)
    return values


if __name__ == "__main__":
    out = Path("output/exit")
    narrow = ids(out / "review.csv")
    broad = ids(out / "lost.csv")
    assert narrow <= broad and len(narrow) == 310 and len(broad) == 541
    rows = []
    for prefix, code in PAIRS:
        observed, changed, *r = check(
            Path(sys.argv[1]), prefix, code, {"lost": broad, "review": narrow}
        )
        with (
            HERE.parent / "frozen-market-2026-12-12" / f"score-{prefix}.csv"
        ).open() as f:
            reference = next(csv.DictReader(f))
        assert all(str(v) == reference[k] for k, v in observed.items())
        rows += r
    with (HERE / "scores.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
