"""Pair independent readings. Treat every inconclusive answer as lack of support."""

import argparse
import csv
import json
from pathlib import Path
from collections import Counter
import duckdb
from inventory import DB, OUT, FIT

HERE = Path(__file__).resolve().parent
SOURCE = FIT.parent / "b0-46c28a792e87f72e-mbq-guard-base-1212"
BLIND = OUT / "blind"
PROVIDERS = {
    1: ("google", "claude"),
    2: ("google", "claude"),
    3: ("google", "openai"),
    4: ("claude", "openai"),
}
FILE = HERE / "votes.csv"


def labels(name, j, expected):
    with (BLIND / f"{name}-{j}.csv").open() as f:
        reader = csv.DictReader(f, strict=True)
        assert reader.fieldnames == ["id", "count", "reason"]
        rows = list(reader)
    assert [r["id"] for r in rows] == expected
    assert all(
        None not in r
        and r["count"] in {"0", "1", "2", "3", "4", "5", "6", "unclear"}
        and r["reason"].strip()
        for r in rows
    )
    print(
        name,
        j,
        "unusual reason length",
        sum(not 5 <= len(r["reason"].split()) <= 18 for r in rows),
    )
    return {r["id"]: r["count"] for r in rows}


def merge():
    records = []
    key = json.loads((OUT / "key.json").read_text())
    for j, (p, q) in PROVIDERS.items():
        ids = [
            json.loads(line)["id"]
            for line in (BLIND / f"claims-{j}.jsonl").read_text().splitlines()
        ]
        assert len(ids) == 55
        a, b = labels(p, j, ids), labels(q, j, ids)
        for k in ids:
            row = key[k]
            records.append(
                dict(id=k, **row, reader1=p, count1=a[k], reader2=q, count2=b[k])
            )
    assert len(records) == len({x["listing_id"] for x in records}) == 220
    with FILE.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def check():
    with FILE.open() as f:
        votes = list(csv.DictReader(f))
    with duckdb.connect(config=DB) as c:
        assert (
            c.sql(f"""select count(*),count(distinct building),count(distinct description) from read_csv('{FILE}',all_varchar=true) v
              join '{OUT}/fit.parquet' f using(listing_id) where f.fold=1 and v.coded::int=f.bedrooms""").fetchone()
            == (220, 220, 220)
        )
        counts = c.sql(f"""select route,count(*), count(distinct building),max(bybuilding),max(bytext),
                countif(carried_heldout and not open),countif(open),countif(carried_heldout and not open and fold=1)
            from (select x.*,w.building,fold,count(*) over(partition by route,w.building) bybuilding,
              count(*) over(partition by route,md5(w.description)) bytext,carried_heldout,v.open
              from read_csv('{OUT}/fit-[01].csv',all_varchar=true) x join '{OUT}/fit.parquet' w using(listing_id)
              left join '{SOURCE}/rows.parquet' v using(listing_id)) group by all order by 1""").fetchall()
        print(
            "route, ads, buildings, max by building, max by description, closed tests, open, odd closed",
            counts,
        )
    valid = []
    for route in ("subject", "extra", "comparison"):
        sample = [v for v in votes if v["route"] == route]
        assert len(sample) == (40 if route == "comparison" else 90)
        yes = sum(v["count1"] == v["count2"] == v["stated"] for v in sample)
        if yes >= 0.95 * len(sample):
            valid.append(route)
        print(
            route,
            yes,
            Counter(
                "agree"
                if v["count1"] == v["count2"] != "unclear"
                else "uncertain"
                if "unclear" in (v["count1"], v["count2"])
                else "conflict"
                for v in sample
            ),
        )
        if route != "comparison":
            print(
                "failures",
                [
                    v["id"]
                    for v in sample
                    if not v["count1"] == v["count2"] == v["stated"]
                ],
            )
    print("eligible", valid, sum(x[5] for x in counts if x[0] in valid))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--merge", action="store_true")
    if p.parse_args().merge:
        merge()
    check()
