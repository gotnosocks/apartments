"""Validate quote evidence, unmask only roles, and check shorthand independently."""

from collections import Counter
from datetime import datetime
import csv
import json
import re

import pyarrow.parquet as pq

from proof import OUT
from timing import write

BLIND = OUT / "blind"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify(name, texts):
    rows = read(BLIND / f"{name}.csv")
    assert [r["id"] for r in rows] == list(texts)
    for r in rows:
        assert list(r) == ["id", "A", "B", "quote_a", "quote_b"]
        text = texts[r["id"]]
        for key in ("A", "B"):
            label = r[key]
            token = f"[{key}]"
            quote = r["quote_" + key.lower()]
            assert label in {"absent", "gross", "net", "ask", "other", "unclear"}
            assert (token not in text) == (label == "absent") == (not quote)
            if quote:
                assert (
                    token in quote and quote in text and 1 <= len(quote.split()) <= 16
                )
                assert "[contact]" not in quote
    return {r["id"]: r for r in rows}


def main():
    texts = {
        r["id"]: r["description"]
        for r in map(json.loads, (BLIND / "prices.jsonl").read_text().splitlines())
    }
    assert len(texts) == 58
    votes = {k: verify(k, texts) for k in ["claude", "google"]}
    evidence = read(OUT / "evidence.csv")
    assert len({r["listing_id"] for r in evidence}) == len(evidence) == 782
    sample = {r["id"]: r for r in evidence if r["id"]}
    assert sample.keys() == texts.keys()
    counts = Counter()
    calculations = {}
    for i, text in texts.items():
        r = sample[i]
        a = r["previous"]
        b = "B" if a == "A" else "A"
        match = re.search(
            r"\[([AB])\],\s*([12]) on (1[234])\s*,\s*\[([AB])\]", text, re.I
        )
        if match:
            assert match[1] != match[4]
            calculations[int(r["listing_id"])] = (
                int(match[2]),
                int(match[3]),
                match[1] == a,
            )
        roles = tuple(v[i][k] for k in [a, b] for v in votes.values())
        counts[(r["cohort"], r["revision"], *roles, bool(match))] += 1
    keys = [
        "cohort",
        "revision",
        "previous_claude",
        "previous_google",
        "final_claude",
        "final_google",
        "shorthand",
    ]
    write(
        "roles.csv",
        [dict(zip(keys, k, strict=True), ads=v) for k, v in sorted(counts.items())],
    )
    results = Counter()
    for batch in pq.ParquetFile(
        "output/active/archive.parquet", pre_buffer=False
    ).iter_batches(batch_size=256):
        for d in batch.to_pylist():
            case = calculations.pop(d["listing_id"], None)
            if case is None:
                continue
            free, term, previous_first = case
            start, final = [
                json.loads(d[k + "_raw"])["pricing"]["price"]
                for k in ("active", "last")
            ]
            prices = json.loads(d["last_raw"])["pricing"]["priceChanges"]
            assert (
                final
                == max(prices, key=lambda p: datetime.fromisoformat(p["changedAt"]))[
                    "price"
                ]
            )
            results[
                (
                    free,
                    term,
                    previous_first,
                    abs(final * (term - free) / term - start) <= 1,
                    abs(start * (term - free) / term - final) <= 1,
                )
            ] += 1
    assert not calculations
    keys = [
        "free",
        "term",
        "previous_first",
        "previous_equals_discounted_final",
        "final_equals_discounted_previous",
    ]
    write(
        "arithmetic.csv",
        [dict(zip(keys, k, strict=True), ads=v) for k, v in sorted(results.items())],
    )


if __name__ == "__main__":
    main()
