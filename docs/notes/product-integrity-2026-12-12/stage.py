"""Prepare review-only exclusions for stable offers. Keep no raw descriptions in project files."""

import argparse
from collections import Counter
import csv
import json
import re

from evidence import verify, EXCLUDE
from reviews import matched
from scope import HERE, OUT

PROPOSALS = HERE / "2026-12-12-proposals.ndjson"

# Deliberately conservative for a high-precision queue. Even some negated or contextual
# mentions get held back. This filter cannot nominate any new offer for exclusion.
RESIDENTIAL = re.compile(
    r"(?i)\b(?:live.{0,12}work|work.{0,12}live|liv(?:e|ing) (?:in|space|area)|residential|dwelling|apt|apartments?|\d+\s*br|bed\s*rooms?|homes?|sleep(?:ing)?|residen(?:t|ce)s?|overnight|conversion|convert(?:ed|ible)?|zoned|duplex|for sale|also available)\b"
)
WHOLE = re.compile(
    r"(?i)\b(?:whole|entire|all rooms|total rent|full (?:apartment|unit)|matching|or (?:rent|take)|available as|also available|by the room or|for sale)\b"
)


def decide(row, verdict, quote, exact, text, manual):
    if row["first"] not in EXCLUDE or row["first"] != row["second"]:
        return "not_nominated"
    if verdict != row["first"]:
        return "disagree"
    if not exact or quote not in text:
        return "no_span"
    if (
        row["any_ledger_entry"] == "True"
        or row["prior_room"] == "True"
        or row["prior_business"] == "True"
    ):
        return "prior"
    if row["same_text"] != "True" or row["same_fields"] != "True":
        return "snapshot"
    if (WHOLE if verdict == "room" else RESIDENTIAL).search(text):
        return "mixed_screen"
    if row["id"] in manual:
        return "hold"
    # Replay found that removing this ad also separates two retained apartment ads.
    if row["listing_id"] == "1363257":
        return "history"
    return "proposed"


def write(check):
    proof = verify()
    offers, first, second = matched()
    assert set(second) == set(proof)
    with (OUT / "scope.csv").open() as f:
        facts = {r["id"]: r for r in csv.DictReader(f)}
    with (HERE / "reviews.csv").open() as f:
        reviews = list(csv.DictReader(f))
    assert set(offers) == set(facts) == {r["id"] for r in reviews}
    manual = set()
    if not check:
        manual = set((HERE / "hold.txt").read_text().split())
        assert manual <= set(offers)
    # Quote refinements can only strengthen documentation of an already eligible decision.
    with (HERE / "spans.csv").open() as f:
        spans = {r["id"]: r["quote"] for r in csv.DictReader(f)}
    counts = Counter()
    decisions = []
    entries = []
    for review in reviews:
        k = review["id"]
        assert (
            first[k]["verdict"] == review["first"]
            and second.get(k, {}).get("verdict", "") == review["second"]
        )
        assert facts[k]["listing_id"] == review["listing_id"]
        r = review | facts[k]
        verdict, quote, exact = proof.get(k, ("", "", False))
        choice = decide(r, verdict, quote, exact, offers[k]["description"], manual)
        counts[choice] += 1
        decisions.append(dict(id=k, third=verdict, exact=exact, choice=choice))
        if choice != "proposed":
            continue
        if k in spans:
            quote = spans.pop(k)
            assert (
                quote in offers[k]["description"] and 3 <= len(quote.split()) <= 12
            ), k
        if check:
            print(k, verdict, quote)
            continue
        entries.append(
            dict(
                change="exclude",
                listing_id=r["listing_id"],
                reason="shared_space" if verdict == "room" else "nonresidential",
                when=dict(period=r["period"], bedrooms=int(float(r["bedrooms"]))),
                evidence=[
                    dict(kind="ad_text", quote=quote),
                    dict(
                        kind="read",
                        detail=f"Three masked readers identify a {verdict} offer. Product audit {k}.",
                    ),
                ],
                decided="2026-12-12",
            )
        )
    assert not spans, spans
    print(counts)
    if check:
        return
    assert counts["hold"] == len(manual)
    with (HERE / "decisions.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(decisions[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(decisions)
    assert len({r["listing_id"] for r in entries}) == len(entries) > 0
    PROPOSALS.write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    write(p.parse_args().check)
