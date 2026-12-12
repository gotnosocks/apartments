"""Retrospective target audit. Do not import this table into model features or sample masks."""

import argparse
from pathlib import Path
import duckdb

OUT = Path("output/prices")
DATA = Path("/data1/apartments/pipeline/datasets")
DB = dict(threads=3, memory_limit="2100MB", preserve_insertion_order=False)
SNAPSHOTS = {
    "archive": ("909cb2223723d2e6", "890e28b70fe742ba", "8a255525ad4ad399"),
    "fit": ("46c28a792e87f72e", "096b2a43d57b2fac", "70586b3678ef518d"),
}


def build(c, tag):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, ads, records = SNAPSHOTS[tag]
    c.sql("set timezone='UTC'")
    c.sql(f"""create temp table newest as select listing_id::bigint as listing_id,response_id
        from 'output/identity/{tag}.parquet'""")
    c.sql(f"""create temp table price as with source as (
      select listing_id::varchar as listing_id,response_id,json_extract_string(raw_listing_json,
        ['$.pricing.price','$.pricing.monthsFree','$.pricing.leaseTermMonths','$.pricing.netEffectiveRent',
        '$.pricing.rentedPrice','$.pricing.priceChanges','$.status']) fields
        from '{DATA}/records-{records}.parquet' r semi join newest n using(listing_id,response_id))
        select listing_id,response_id,try_cast(fields[1] as double) raw_price,
        try_cast(fields[2] as double) raw_months,try_cast(fields[3] as double) raw_term,
        try_cast(fields[4] as double) as stated_net,try_cast(fields[5] as double) as rented,
        list_transform(json_extract_string(fields[6],'$[*].price'),x->try_cast(x as double)) as prices,
        fields[7] as raw_status from source""")
    path = OUT / f"{tag}.parquet"
    c.sql(f"""copy (select p.*,r.building,r.bedrooms,r.asking_rent,r.latest_ask,r.latest_gross,
              r.months_free,r.lease_term,r.price_at,year(r.price_at) as yr,md5_number_lower(r.building)%2 as fold,
              a.page_price,a.first_ask,a.latest_ask as ad_latest,a.on_day,a.off_day,
              (1-r.months_free/r.lease_term) as factor
        from price p join '{DATA}/rows-{rows}.parquet' r using(listing_id)
        join '{DATA}/ads-{ads}.parquet' a using(listing_id) where a.in_rows
        order by p.listing_id) to '{path}' (format parquet,compression zstd)""")
    n, unique = c.sql(
        f"select count(*),count(distinct listing_id) from '{path}'"
    ).fetchone()
    assert n == unique == c.sql("select count(*) from newest").fetchone()[0]
    print(
        tag,
        n,
        c.sql(f"""select countif(page_price is distinct from nullif(raw_price,0)),
        countif(months_free is distinct from raw_months and raw_months>0 and raw_months<raw_term),
        countif(stated_net>0),countif(months_free>0) from '{path}'""").fetchone(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=SNAPSHOTS)
    with duckdb.connect(config=DB) as db:
        build(db, p.parse_args().tag)
