"""Mask prices and contact information, keeping the candidate measurement readable."""

import csv
import html
import json
import random
import re

import duckdb
from inventory import DB, OUT
from rentfrontier.home_area import MEASURE


def mask(s):
    s = html.unescape(re.sub(r"<[^>]+>", " ", s))
    s = re.sub(
        r"(?i)https?://\S+|[\w.+-]+@[\w.-]+|\b(?:\+?1[ -.])?\(?\d{3}\)?[ -.]*\d{3}[ -.]*\d{4}\b",
        "[contact]",
        s,
    )
    s = re.sub(r"(?i)(?:\$\s*|USD\s*)[\d.,]+[kK]?", "[masked]", s)
    return " ".join(
        re.sub(
            r"(?i)(?<![\d,])\b(?:\d{1,3},\d{3}|\d{3,}|\d+(?:\.\d+)?k)\b(?![ ,-]*\+?[ -]*(?:sq|s\.?f|ft²))",
            "[masked]",
            s,
        ).split()
    )


def collect(c):
    data = c.sql(f"""select m.listing_id,m.bedrooms,m.txt,a.proposed from
        '{OUT}/archive-mentions.parquet' m left join '{OUT}/archive-claims-1.parquet' a using(listing_id)
        where m.fold=1 and m.square_feet is null order by md5('area-evidence:20261212:'||m.listing_id)""")
    positive = []
    negative = []
    for lid, beds, txt, n in data.fetchall():
        if n is not None and len(positive) < 150:
            positive.append((lid, beds, txt, n, True))
        elif n is None and len(negative) < 50:
            measures = MEASURE.findall(re.sub("[‐‑‒–—―]", "-", txt.lower()))
            plausible = [
                int(number.replace(",", ""))
                for number, _ in measures
                if 250 <= int(number.replace(",", "")) <= 4000
            ]
            if plausible:
                negative.append((lid, beds, txt, plausible[0], False))
        if len(positive) == 150 and len(negative) == 50:
            break
    cases = positive + negative
    assert len(cases) == len({r[0] for r in cases}) == 200
    random.Random(20261212).shuffle(cases)
    key = []
    packet = []
    for i, (lid, beds, txt, n, take) in enumerate(cases):
        ref = f"a{i + 1:04d}"
        key.append(dict(id=ref, listing_id=lid, positive=int(take), area=n))
        packet.append(dict(id=ref, bedrooms=beds, candidate_sqft=n, text=mask(txt)))
    (OUT / "blind").mkdir(parents=True, exist_ok=True)
    with (OUT / "key.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(key)
    for i in (0, 1):
        (OUT / f"blind/area-{i + 1}.jsonl").write_text(
            "".join(
                json.dumps(r, ensure_ascii=False) + "\n"
                for r in packet[100 * i : 100 * (i + 1)]
            )
        )
    print(
        "Missing visible number",
        [
            p["id"]
            for p in packet
            if str(p["candidate_sqft"]) not in p["text"].replace(",", "")
        ],
    )


if __name__ == "__main__":
    with duckdb.connect(config=DB) as db:
        collect(db)
