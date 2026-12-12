"""Require exact supporting text, independent readers and two stable snapshots."""

import argparse
from collections import Counter
import csv
import json
import sys
import duckdb
from find_offers import OUT, HERE, DB

sys.path.insert(0, str(HERE.parent / "product-integrity-2026-12-12"))
from scope import exposure, enrich
from stage import RESIDENTIAL

READERS = ["openai", "claude", "google"]


def votes(records):
    out = []
    for who in READERS:
        entries = []
        for batch in (1, 2):
            with (OUT / f"blind/{who}-{batch}.csv").open() as f:
                entries.extend(csv.DictReader(f))
        assert [r["id"] for r in entries] == list(records)
        for r in entries:
            v = r["verdict"]
            assert v in {"home", "unclear", "business", "parking", "room"}
            q = r["quote"]
            if v in {"home", "unclear"}:
                assert not q
            else:
                assert (
                    3 <= len(q.split()) <= 12
                    and q in records[r["id"]]["description"]
                    and not any(s in q for s in ("[contact]", "[masked]", "$", "@"))
                )
        out.append({r["id"]: r for r in entries})
    return out


def combine(c, stage):
    key = json.loads((OUT / "key.json").read_text())
    records = {r["id"]: r for r in map(json.loads, (OUT / "blind/offers.jsonl").open())}
    assert list(records) == list(key) and len(key) == 319
    reads = votes(records)
    facts = exposure(c, {k: dict(listing_id=v[0]) for k, v in key.items()})
    enrich(facts, OUT)
    raw = dict(
        c.sql("""select listing_id,txt from 'output/identity/archive.parquet'
                       semi join selected using(listing_id)""").fetchall()
    )
    decisions = []
    proposed = []
    for row in facts:
        i = row["id"]
        k, route = key[i]
        assert k == row["listing_id"]
        v = [s[i]["verdict"] for s in reads]
        quotes = [s[i]["quote"] for s in reads]
        if k == "1934647":
            reason = "discovery"
        elif route != "strong":
            reason = "control"
        elif set(v) != {"business"}:
            reason = "not_unanimous"
        elif row["prior_business"] or row["prior_room"] or row["any_ledger_entry"]:
            reason = "prior"
        elif not row["same_fields"] or not row["same_text"]:
            reason = "unstable"
        elif RESIDENTIAL.search(records[i]["description"]):
            reason = "mixed"
        elif not all(q in raw[k] for q in quotes):
            reason = "not_literal"
        else:
            reason = "review"
        decisions.append(
            dict(
                id=i, route=route, **dict(zip(READERS, v, strict=True)), decision=reason
            )
        )
        if reason == "review":
            if not stage:
                print(i, " | ".join(quotes))
                continue
            hold = set((HERE / "hold.txt").read_text().split())
            if i in hold:
                decisions[-1]["decision"] = "hold"
                continue
            q = quotes[READERS.index(stage[i])]
            proposed.append(
                dict(
                    change="exclude",
                    listing_id=k,
                    reason="nonresidential",
                    when=dict(period=row["period"], bedrooms=int(row["bedrooms"])),
                    evidence=[
                        dict(kind="ad_text", quote=q),
                        dict(
                            kind="read",
                            detail=f"Three masked readers identify a commercial offer. Use audit {i}.",
                        ),
                    ],
                    decided="2026-12-12",
                )
            )
            decisions[-1]["decision"] = "proposed"
    print(Counter(r["decision"] for r in decisions))
    if stage:
        assert len(proposed) == len(stage) and proposed
        (HERE / "2026-12-12-proposals.ndjson").write_text(
            "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in proposed)
        )
        with (HERE / "decisions.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(decisions[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(decisions)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", action="store_true")
    args = p.parse_args()
    choices = json.loads((HERE / "spans.json").read_text()) if args.stage else None
    with duckdb.connect(config=DB) as db:
        db.sql("set timezone='UTC'")
        db.sql(f"set temp_directory='{OUT}/spill'")
        combine(db, choices)
