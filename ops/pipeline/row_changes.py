"""Audit two completed pipeline exports without opening the live database.

    python ops/pipeline/row_changes.py BEFORE/rows-X.parquet AFTER/rows-Y.parquet
        [--queue NEW.csv] [--memory 2GB]

Print aggregate JSON. Optionally save changed listing IDs and field names
for local investigation. Neither output includes actual rents or ad text.
Each rows file and its ads file must match a completed sibling catalog
entry. For unchanged rows with multiple ads exports, specify the desired
ads filename with --before-ads or --after-ads. Compare the memberships
of history pieces over common rows independently of their numbering.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

import duckdb


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def resolve(rows: Path, ads: str | None = None):
    catalog = rows.parent / "catalog.ndjson"
    sha = digest(rows)
    matches = {}
    with catalog.open() as f:
        for line in f:
            if not line.endswith("\n") or not line.strip():
                continue
            entry = json.loads(line)
            if entry.get("rows", {}).get("sha256") != sha:
                continue
            ad = entry.get("ads_file")
            if not ad or (ads is not None and ad["path"] != ads):
                continue
            matches[ad["sha256"]] = entry
    if len(matches) != 1:
        raise ValueError(
            f"expected one distinct ads export for {rows}, found {len(matches)}"
        )
    entry = next(iter(matches.values()))
    ad = entry["ads_file"]
    path = rows.parent / ad["path"]
    if path.resolve().parent != rows.resolve().parent or digest(path) != ad["sha256"]:
        raise ValueError(f"ads file differs from {catalog}")
    return rows, path, entry


def attach(db, side, build):
    rows, ads, entry = build
    for kind, path, key in (("rows", rows, "rows"), ("ads", ads, "ads_file")):
        table = f"{side}_{kind}"
        db.read_parquet(str(path)).create_view(table)
        n, unique = db.sql(
            f"select count(*),count(distinct listing_id) from {table}"
        ).fetchone()
        if n != unique or n != entry[key]["rows"]:
            raise ValueError(f"{table} row count or listing IDs invalid")
    if db.sql(f"""select count(*) from {side}_ads a full join {side}_rows r using(listing_id)
             where a.in_rows is distinct from (r.listing_id is not null)
                or a.response_id is null""").fetchone()[0]:
        raise ValueError(f"{side} rows disagree with the ads export")
    return {
        k: entry[k]
        for k in ("built", "code", "label_rule", "stale_days", "rows", "ads_file")
        if k in entry
    }


def pairs(db):
    # For common rows only, each old piece contributes choose(n, 2)
    # original pairs. Pairs inside intersections survive both groupings.
    db.sql("""create temp table pieces as
        select a.building old_site,a.split_unit old_piece,
               b.building new_site,b.split_unit new_piece,count(*) n
        from old_rows a join new_rows b using(listing_id) group by all""")
    if db.sql("""select count(*) from pieces where old_site is null or old_piece is null
              or new_site is null or new_piece is null""").fetchone()[0]:
        raise ValueError("missing history key on a common row")

    def count(keys):
        return db.sql(f"""select coalesce(sum(m*(m-1)//2),0)
            from (select sum(n) m from pieces group by {keys})""").fetchone()[0]

    shared = count("old_site,old_piece,new_site,new_piece")
    return {
        "retained": shared,
        "lost": count("old_site,old_piece") - shared,
        "gained": count("new_site,new_piece") - shared,
    }


def compare(db, before, after, queue=None):
    report = {"before": attach(db, "old", before), "after": attach(db, "new", after)}
    a, b = (db.sql(f"select * from {s}_rows limit 0") for s in ("old", "new"))
    if dict(zip(a.columns, a.types)) != dict(zip(b.columns, b.types)):
        raise ValueError("row schemas differ")
    fields = sorted(set(a.columns) - {"listing_id"})
    report["history_pairs_on_common_rows"] = pairs(db)
    db.sql("""create temp table events(listing_id varchar, field varchar)""")
    db.sql("""insert into events select listing_id,
            if(a.listing_id is null,'+row','-row')
            from old_rows a full join new_rows b using(listing_id)
            where a.listing_id is null or b.listing_id is null""")
    # Narrow joins bound memory on the multi-million-row exports.
    for start in range(0, len(fields), 6):
        batch = fields[start : start + 6]
        expr = []
        for i, field in enumerate(batch):
            col = '"' + field.replace('"', '""') + '"'
            expr.append(f"a.{col} is distinct from b.{col} as f{i}")
        db.sql(f"""create or replace temp table diff as
             select listing_id,{",".join(expr)} from old_rows a join new_rows b using(listing_id)""")
        for i, field in enumerate(batch):
            db.execute(
                f"insert into events select listing_id,? from diff where f{i}", [field]
            )
    sources = """case when a.listing_id is null then 'new_ad'
             when b.listing_id is null then 'missing_ad'
             when a.response_id=b.response_id then 'same_response'
             else 'new_response' end"""
    db.sql(f"""create temp table changes as
            with changed as (select listing_id,list(field order by field) fields
            from events group by listing_id)
            select listing_id,{sources} as source, fields
            from changed left join old_ads a using(listing_id)
            left join new_ads b using(listing_id)""")
    counts = {}
    for source, n in db.sql(
        "select source,count(*) from changes group by source"
    ).fetchall():
        counts[source] = {
            "ads": n,
            "fields": dict(
                db.execute(
                    """select field,count(*) from
            (select unnest(fields) as field from changes where source=?) group by field""",
                    [source],
                ).fetchall()
            ),
        }
    report["changes"] = counts
    totals = Counter()
    for val in counts.values():
        totals.update(val["fields"])
    report["changed_fields"] = dict(totals)
    report["common_rows"] = before[2]["rows"]["rows"] - totals["-row"]
    if queue is not None:
        with queue.open("x") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["listing_id", "source", "fields"])
            cursor = db.execute(
                "select listing_id,source,fields from changes order by listing_id"
            )
            while rows := cursor.fetchmany(5000):
                writer.writerows((k, s, "|".join(fields)) for k, s, fields in rows)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("--before-ads")
    p.add_argument("--after-ads")
    p.add_argument("--queue", type=Path)
    p.add_argument("--memory", default="2GB")
    args = p.parse_args()
    a = resolve(args.before, args.before_ads)
    b = resolve(args.after, args.after_ads)
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            config={
                "threads": 2,
                "memory_limit": args.memory,
                "temp_directory": tmp,
                "preserve_insertion_order": False,
                "TimeZone": "UTC",
            }
        ) as db,
    ):
        print(json.dumps(compare(db, a, b, args.queue), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
