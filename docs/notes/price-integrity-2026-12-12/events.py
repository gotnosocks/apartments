"""Temporal corroboration for a suspected mismatch between offer and listing episode."""

import argparse

import duckdb

from snapshot import DB, DATA, OUT, SNAPSHOTS


def collect(c, tag):
    rows, _, records = SNAPSHOTS[tag]
    c.sql("set timezone='UTC'")
    c.sql(f"""create temp table wanted as select listing_id::bigint as listing_id,response_id
        from '{OUT}/{tag}.parquet' where factor>0 or len(prices)>1""")
    c.sql(f"""copy (with raw as (
      select r.listing_id::varchar listing_id,r.response_id,json_extract_string(raw_listing_json,
       ['$.pricing.priceChanges','$.statusChanges','$.offMarketAt','$.onMarketAt','$.createdAt']) a
        from '{DATA}/records-{records}.parquet' r semi join wanted w using(listing_id,response_id))
       select listing_id,response_id,
          try_cast(left(a[3],10) as date) off_at, try_cast(left(coalesce(nullif(a[4],''),a[5]),10) as date) on_at,
          list_transform(json_extract_string(a[1],'$[*].changedAt'),d->try_cast(left(d,10) as date)) as change_dates,
          list_transform(json_extract_string(a[2],'$[*].changedAt'),d->try_cast(left(d,10) as date)) as status_dates,
          json_extract_string(a[2],'$[*].status') as states
        from raw) to '{OUT}/{tag}-dates.parquet' (format parquet,compression zstd)""")
    c.sql(f"""copy (select r.listing_id::varchar listing_id, r.response_id,greatest(collected_at,last_collected_at) as captured,
        json_extract_string(raw_listing_json,['$.pricing.price','$.pricing.monthsFree','$.pricing.leaseTermMonths',
             '$.pricing.netEffectiveRent','$.status']) as details
        from '{DATA}/records-{records}.parquet' r semi join wanted using(listing_id))
        to '{OUT}/{tag}-versions.parquet' (format parquet,compression zstd)""")
    print(
        tag,
        c.sql(f"""select count(*),countif(len(prices)<>len(change_dates)),countif(off_at is distinct from off_day::date)
        from '{OUT}/{tag}-dates.parquet' join '{OUT}/{tag}.parquet' using(listing_id,response_id)""").fetchone(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=SNAPSHOTS)
    with duckdb.connect(config=DB) as db:
        collect(db, p.parse_args().tag)
