"""Measure the reach of billing statements, including a legacy-flag comparison."""

import argparse
import ast
import csv
import re

import duckdb
from claims import classify
from inventory import DB, OUT
from pathlib import Path


def pattern():
    text = Path("frontier/src/rentfrontier/features.py").read_text()
    for node in ast.parse(text).body:
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "ATTRIBUTE_FLAGS"
        ):
            for k, v in zip(node.value.keys, node.value.values, strict=True):
                if ast.literal_eval(k) == "utilities_included":
                    return re.compile(ast.literal_eval(v), re.I)
    raise ValueError("missing legacy flag")


def scan(c, tag, fold):
    old = pattern()
    file = OUT / f"{tag}-{fold}.csv"
    with file.open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["listing_id", "route", "legacy"])
        q = c.execute(
            f"select listing_id,txt from '{OUT}/{tag}.parquet' where fold={fold}"
        )
        while batch := q.fetchmany(1000):
            for k, t in batch:
                was = bool(old.search(t))
                label = classify(t)
                if label or was:
                    w.writerow((k, label or "unresolved", was))
    print(
        tag,
        fold,
        c.sql(f"""select route,count(*),count(distinct building),countif(legacy)
          from read_csv('{file}',types={{'listing_id':'varchar'}}) join '{OUT}/{tag}.parquet' using(listing_id)
          group by route order by route""").fetchall(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=["archive", "fit"])
    p.add_argument("fold", type=int, choices=[0, 1])
    args = p.parse_args()
    with duckdb.connect(config=DB) as c:
        scan(c, args.tag, args.fold)
