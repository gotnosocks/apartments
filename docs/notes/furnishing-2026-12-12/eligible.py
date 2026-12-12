"""Isolate direct recoveries. Preserve identities and all incumbent data."""

import argparse
import csv
import json
from pathlib import Path
import duckdb
from project import BASE, DB, KEYS, OUT, PIN, b0data

HERE = Path(__file__).resolve().parent


def keys(c, table, target):
    c.sql(f"""create temp table {target} as
         select listing_id,building,unnest([{",".join(KEYS)}]) as ident,
            unnest([{",".join(repr(k) for k in KEYS)}]) as field from {table}""")


def screen(c, work, proj):
    c.sql("set timezone='UTC'")
    c.sql(f"set temp_directory='{work}/cohort-spill'")
    config = json.loads((BASE / "manifest.json").read_text())
    assert b0data.sha256(BASE / "rows.parquet") == PIN
    src = Path(config["build"]["rows"]["path"])
    assert b0data.sha256(src) == config["build"]["rows"]["sha256"]
    fresh = json.loads((work / "datasets/catalog.ndjson").read_text().splitlines()[-1])
    c.read_parquet(str(src)).create_view("old")
    c.read_parquet(str(work / "datasets" / fresh["rows"]["path"])).create_view("fresh")
    c.read_parquet(str(proj / "subset/study.parquet")).create_view("study")
    c.read_parquet(str(proj / "model/rows.parquet")).create_view("projected")
    c.read_parquet(str(OUT / "changes-fit.parquet")).create_view("delta")
    c.read_parquet(str(BASE / "rows.parquet")).create_view("incumbent")
    c.sql("""create temp table changed as
          select * from old semi join delta using(listing_id)
          union all select * from fresh semi join
             (select listing_id from delta where kind='changed') using(listing_id)""")
    c.sql(
        """create temp table additions as select * from fresh semi join study using(listing_id)"""
    )
    c.sql("""create temp table held as select o.* from old o semi join study using(building)
             semi join (select listing_id from incumbent where carried_heldout) h using(listing_id)""")
    for source, target in [
        ("held", "tests"),
        ("changed", "unsafe"),
        ("additions", "candidates"),
    ]:
        keys(c, source, target)
    c.sql("""create temp table conflict as select distinct listing_id from candidates
            semi join unsafe using(building,field,ident)""")
    c.sql("""create temp table comparison as select distinct a.listing_id, b.listing_id as target,
                b.field from candidates a join tests b using(building,field,ident)""")
    c.sql("""create temp table cutoff as select t.listing_id,min(h.price_at::date) as posted,
              min(r.price_at::date) as original_post
            from comparison t join incumbent h on t.target=h.listing_id
              join held r on r.listing_id=t.target group by 1""")
    c.sql(f"""create temp table status as select s.listing_id,s.building,
            case when p.listing_id is null or p.open or p.status is null then 'not_closed'
             when p.latest_day is null or p.latest_day not between date '{config["trim"]["dense_start"]}'
                and date '{config["market"]["scoring_day"]}' then 'date'
             when x.listing_id is not null then 'unstable'
             when not s.simple then 'price'
             when p.price_at is null or p.latest_day<p.price_at::date
               or greatest(p.latest_day,p.price_at::date)>=least(posted,original_post) then 'timing'
             else 'eligible' end as route
            from study s left join projected p using(listing_id)
            left join cutoff using(listing_id) left join conflict x using(listing_id)""")
    counts = c.sql(
        "select route,count(*),count(distinct building) from status group by all order by 1"
    ).fetchall()
    print(counts)
    c.sql(
        """create temp table chosen as select listing_id,building from status where route='eligible'"""
    )
    assert c.sql(
        """select count(*) from chosen semi join incumbent using(listing_id)"""
    ).fetchone() == (0,)
    assert (
        c.sql("select count(*) from status").fetchone()
        == c.sql("select count(*) from study").fetchone()
    )
    assert (
        c.sql("""select count(*) from chosen join projected using(listing_id)
                    where open or furnished or latest_ask_how like '%nearer building%' or latest_ask_how='page price, digit'""").fetchone()
        == (0,)
    )
    c.sql(
        f"""copy (select listing_id from chosen order by 1) to '{OUT}/eligible.csv' (header)"""
    )
    c.sql(f"""copy (with t as (select target,count(distinct a.listing_id) as gained
                from comparison a semi join chosen using(listing_id) where field='split_unit' group by 1),
            p as (select unit_id,building,count(*) as prior from incumbent where not carried_heldout group by all)
            select h.listing_id,h.building,h.open,coalesce(gained,0) as gained,coalesce(prior,0) as prior,
                md5_number_lower(h.building)%2 as fold,year(h.price_at) as yr,
                h.building in (select building from chosen) as exposed
            from incumbent h left join t on t.target=h.listing_id left join p using(unit_id,building)
            where h.carried_heldout order by 1) to '{OUT}/targets.parquet' (format parquet)""")
    groups = c.sql(f"""select open,fold,count(*),count(distinct building),countif(prior=0)
          from '{OUT}/targets.parquet' where gained>0 group by all order by 1,2""").fetchall()
    print(groups)
    for name, data, cols in [
        ("cohort", counts, ["route", "ads", "buildings"]),
        ("exposed", groups, ["open", "fold", "ads", "buildings", "no_prior"]),
    ]:
        with (HERE / f"{name}.csv").open("w") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(cols)
            w.writerows(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("proj", type=Path)
    args = p.parse_args()
    with duckdb.connect(config=DB) as db:
        screen(db, args.work, args.proj)
