"""Compare a full isolated pipeline replay with the matching original catalog entry."""

import argparse
import csv
import json
from pathlib import Path
import duckdb
from census import DATA, FILES, OUT

HERE = Path(__file__).parent


def compare(c, work, tag):
    old = json.loads((work / "baseline.json").read_text())
    new = json.loads((work / "datasets/catalog.ndjson").read_text().splitlines()[-1])
    assert old["rows"]["path"] == "rows-" + FILES[tag][0] + ".parquet"
    for field in ("ads", "buildings", "city"):
        assert old[field]["files"] == new[field]["files"], field
    for field in ("stale_days", "label_rule"):
        assert old[field] == new[field]
    assert old["records"]["sha256"] == new["records"]["sha256"]
    for prefix, source, p in [("old", old, DATA), ("new", new, work / "datasets")]:
        for name, key in [("ads", "ads_file"), ("rows", "rows")]:
            c.sql(
                f"create view {prefix}_{name} as select * from '{p / source[key]['path']}'"
            )
    c.sql(f"""create temp table candidates as select listing_id,building
           from read_parquet('{OUT}/undo-{tag}-*.parquet')""")
    c.sql("""create temp table direct as select a.listing_id,a.building,
           a.exclusion_reasons=['excluded_furnished'] and len(a.identity_reasons)=0 as eligible,
           b.fate,b.label_fate,b.in_rows
           from old_ads a join new_ads b using(listing_id)
           where a.furnished and not coalesce(b.furnished,false)""")
    summary = {}

    def stat(name, sql):
        v = c.sql(sql).fetchone()[0]
        summary[name] = v
        print(name, v, flush=True)
        return v

    assert (
        stat(
            "ads_changed_identity",
            """select count(*) from old_ads a full join new_ads b using(listing_id)
              where a.listing_id is null or b.listing_id is null or a.building is distinct from b.building
              or a.identity_reasons is distinct from b.identity_reasons""",
        )
        == 0
    )
    assert (
        stat(
            "new_furnished_flags",
            """select count(*) from old_ads a join new_ads b using(listing_id)
              where b.furnished and not coalesce(a.furnished,false)""",
        )
        == 0
    )
    stat("removed_furnished_flags", "select count(*) from direct")
    stat("eligible", "select count(*) from direct where eligible")
    assert (
        stat(
            "mismatch_to_screen",
            """select count(*) from (select * from direct where eligible) a
                 full join candidates b using(listing_id) where a.building is distinct from b.building
                 or a.listing_id is null or b.listing_id is null""",
        )
        == 0
    )
    print(
        c.sql(
            """select fate,label_fate,in_rows,count(*) from direct where eligible group by all order by 4 desc"""
        ).fetchall()
    )
    stat("old_rows", "select count(*) from old_rows")
    stat("new_rows", "select count(*) from new_rows")
    c.sql("""create temp table changes as select coalesce(a.listing_id,b.listing_id) listing_id,
        coalesce(a.building,b.building) building,coalesce(a.period,b.period) period,
        a.split_unit old_unit,b.split_unit new_unit,
        case when a.listing_id is null then 'added' when b.listing_id is null then 'lost'
            else 'changed' end kind
        from old_rows a full join new_rows b using(listing_id) where a is distinct from b""")
    stat("direct_recovered", "select count(*) from direct where eligible and in_rows")
    stat(
        "buildings_recovered",
        "select count(distinct building) from direct where eligible and in_rows",
    )
    for kind in ("added", "lost", "changed"):
        stat(kind, f"select count(*) from changes where kind='{kind}'")
    assert (
        summary["old_rows"] + summary["added"] - summary["lost"] == summary["new_rows"]
    )
    c.sql("""create temp table sites as select distinct building from candidates""")
    stat(
        "other_buildings",
        "select count(*) from changes anti join sites using(building)",
    )
    stat(
        "indirect_additions",
        "select count(*) from changes anti join candidates using(listing_id) where kind='added'",
    )
    c.sql("""create temp table common as select a.listing_id,a.building,a.split_unit x,b.split_unit y
            from old_rows a semi join sites using(building) join new_rows b using(listing_id)""")
    for label, u, v in (("pairs_lost", "x", "y"), ("pairs_gained", "y", "x")):
        stat(
            label,
            f"""select count(*) from common a join common b on a.building=b.building and a.{u}=b.{u}
                  where a.listing_id<b.listing_id and a.{v} is distinct from b.{v}""",
        )
    fields = [
        col
        for col in c.sql("select * from old_rows limit 0").columns
        if col != "listing_id"
    ]
    sql = ", ".join(f'countif(a."{col}" is distinct from b."{col}")' for col in fields)
    diff = c.sql(f"""select {sql} from changes c join old_rows a using(listing_id)
                      join new_rows b using(listing_id)""").fetchone()
    for k, v in zip(fields, diff, strict=True):
        if v:
            summary["delta_" + k] = v
            print(k, v)
    stat(
        "active_recovered",
        "select count(*) from candidates join new_ads using(listing_id) where in_rows and status='ACTIVE'",
    )
    c.sql(
        f"copy (select * from changes order by listing_id) to '{OUT}/changes-{tag}.parquet' (format parquet)"
    )
    with (HERE / f"impact-{tag}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("metric", "count"))
        w.writerows(summary.items())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("tag", choices=FILES)
    args = p.parse_args()
    with duckdb.connect(
        config=dict(memory_limit="2100MB", threads=2, preserve_insertion_order=False)
    ) as c:
        c.sql("set timezone='UTC'")
        c.sql(f"set temp_directory='{args.work}/diff-spill'")
        compare(c, args.work, args.tag)
