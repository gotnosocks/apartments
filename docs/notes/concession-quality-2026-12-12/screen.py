"""Apply the independent price-masked offer parser to the two source snapshots."""

import argparse
import duckdb
from extract import DB, BUILDS, OUT, DATA
from rentfrontier.net_months import OFFER, PREFILTER, net_months


def screen(c, tag, fold, annual=False):
    c.sql("set timezone='UTC'")
    c.create_function(
        "amount",
        lambda s: net_months(s, annual_only=annual),
        ["VARCHAR"],
        "DOUBLE",
        null_handling="special",
    )
    c.sql(f"""create temp table shortlisted as select r.listing_id,r.building,r.months_free,
          r.lease_term,year(r.price_at) as yr, m.txt
          from '{DATA}/rows-{BUILDS[tag]}.parquet' r
          join (select listing_id,txt from 'output/identity/{tag}.parquet'
             where regexp_matches(txt,'{PREFILTER}') and regexp_matches(txt,'{OFFER}')) m using(listing_id)
          where md5_number_lower(r.building)%2={fold}""")
    print(
        tag,
        fold,
        c.sql("select count(*),count(distinct txt) from shortlisted").fetchone(),
        flush=True,
    )
    c.sql(
        "create temp table claims as select txt,amount(txt) proposed from (select distinct txt from shortlisted)"
    )
    kind = "annual" if annual else "screen"
    path = OUT / f"{tag}-{kind}-{fold}.parquet"
    c.sql(f"""copy (select s.* exclude(txt),p.proposed from shortlisted s join claims p using(txt)
       order by s.listing_id) to '{path}' (format parquet,compression zstd)""")
    print("era, coverage, missing, known, exact, within .05", flush=True)
    print(
        c.sql(f"""select case when yr<2020 then 'early' when yr<2023 then '2020-22' else 'recent' end as era,
             count(*),countif(months_free is null),count(months_free),countif(months_free=proposed),
             countif(abs(months_free-proposed)<=.05) from '{path}' where proposed>0 group by 1 order by 1""").fetchall(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=BUILDS)
    p.add_argument("fold", type=int, choices=[0, 1])
    p.add_argument("--annual", action="store_true")
    args = p.parse_args()
    with duckdb.connect(config=DB) as db:
        screen(db, args.tag, args.fold, args.annual)
