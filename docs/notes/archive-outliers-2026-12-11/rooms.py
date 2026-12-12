"""Secondary audit of room offers. Rank and model flags are hidden from readers."""

import csv
import json
import re
from collections import Counter
from pathlib import Path
import argparse

import duckdb

from sample import BASE, OUT, DB, masked
from signals import PATTERNS
from reviews import join_reviews, write

# Keep only phrases explicitly offering individual rooms. Resist accidentally
# matching "living room for rent", "bath room for rent", and roommate-friendly copy.
OFFER = re.compile(
    r"(?i)(?:^|[.!?:;]\s*|\b(?:single|private|furnished|one|a|large|huge|bright|spacious|individual) )room for rent\b|\b(?:private room in (?:a |an |the )?(?:shared|[2-9]|two|three|four|five)|roommate wanted|renting a room|(?:single|one) room only)\b"
)
NEGATED = re.compile(r"(?i)\b(?:no|not|isn.t|never|without)\b(?:\W+\w+){0,4}\W*$")


def offer(text):
    return any(not NEGATED.search(text[: m.start()]) for m in OFFER.finditer(text))


def draw():
    fit = json.loads((BASE / "result.json").read_text())["dataset"]
    with duckdb.connect(config=DB) as c:
        cases = (
            c.execute(
                f"""select a.listing_id,a.bedrooms,a.full_baths,a.half_baths,a.txt,
            s.stratum,f.shared_space_v2,f.listing_id is not null in_baseline
            from '{OUT}/archive-signals.parquet' a
            join '{OUT}/current/screen.parquet' s using(listing_id)
            left join '{fit}/rows.parquet' f using(listing_id)
            where a.fold=1 and regexp_matches(a.txt,?,'i')
            order by md5('room:1211:'||a.listing_id)""",
                [PATTERNS["room"]],
            )
            .to_arrow_table()
            .to_pylist()
        )
    assert len(cases) == len({r["listing_id"] for r in cases}) == 239
    with (OUT / "blind/rooms.jsonl").open("w") as f:
        for r in cases:
            desc = masked(r.pop("txt"))
            given = {
                k: r[k] for k in ("listing_id", "bedrooms", "full_baths", "half_baths")
            }
            f.write(
                json.dumps(dict(**given, description=desc), ensure_ascii=False) + "\n"
            )
            r["offer"] = int(offer(desc))
    write(OUT / "room-key.csv", cases)


def combine():
    ids, labels = join_reviews(
        "rooms.jsonl", ("openai", "google"), "-rooms", {"room", "whole", "unclear"}, 239
    )
    with (OUT / "room-key.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["listing_id"] for r in rows] == ids
    for row in rows:
        for name, reader in labels.items():
            row[name] = reader[row["listing_id"]]["verdict"]
        for k in ("bedrooms", "full_baths", "half_baths"):
            del row[k]
    write(OUT / "rooms.csv", rows)


def summarize(folder):
    with (folder / "rooms.csv").open() as f:
        rows = list(csv.DictReader(f))
    print(Counter((r["offer"], r["openai"], r["google"]) for r in rows))
    for key in ("room", "whole", "unclear"):
        cases = [r for r in rows if r["openai"] == r["google"] == key]
        print(
            key,
            len(cases),
            Counter((r["stratum"], r["shared_space_v2"]) for r in cases),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["draw", "combine", "report"])
    args = parser.parse_args()
    if args.action == "draw":
        draw()
    elif args.action == "combine":
        combine()
        summarize(OUT)
    else:
        summarize(Path(__file__).parent)
