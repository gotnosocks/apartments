"""Audit positive furnishing flags across every retained capture of each excluded ad."""

import argparse
import re
from pathlib import Path

import duckdb

from census import DB, FILES, DATA, OUT


# Frozen reference from d43f2a3b, before the outdoor amenity correction.
def _description_furnished(description):
    """Positive own-advertisement phrases; do not match 'unfurnished'."""
    pattern = (
        r"\b(?:blueground|fully[ -]furnished|comes furnished|furnished apartment)\b"
    )
    for match in re.finditer(pattern, description.lower()):
        prefix = description[max(0, match.start() - 32) : match.start()].lower()
        if not re.search(
            r"\b(?:not|no|never|isn't|aren't)\s+(?:(?:a|an|any)\s+)?$", prefix
        ):
            return True
    return False


def scan(c, tag):
    _, ads, records = FILES[tag]
    c.sql(f"""create temp table flagged as
       select listing_id::bigint as listing_id,building,records as captures,
             exclusion_reasons=['excluded_furnished'] as sole, len(identity_reasons)=0 as identified,
             md5_number_lower(building)%2 as fold
       from '{DATA}/ads-{ads}.parquet' where furnished""")
    c.create_function("legacy", _description_furnished, ["VARCHAR"], "BOOLEAN")
    c.sql(f"""copy (with d as (
       select listing_id,response_id,greatest(collected_at,last_collected_at) ts,
              json_extract_string(raw_listing_json,['$.id','$.description','$.propertyDetails.features.list',
                      '$.propertyDetails.features','$.pricing.furnishedRent']) j
            from '{DATA}/records-{records}.parquet' semi join flagged using(listing_id)),
         x as (
           select a.*,r.response_id,r.ts,coalesce(j[2],'') txt,
                 contains(coalesce(nullif(j[3],'[]'),j[4],''),'"FURNISHED"') feature,
                 coalesce(try_cast(j[5] as double)>0,false) rate
           from d r join flagged a using(listing_id) where j[1]=a.listing_id::varchar)
         select * ,legacy(txt) described from x order by listing_id,ts,response_id)
         to '{OUT}/excluded-{tag}.parquet' (format parquet,compression zstd)""")
    c.sql(f"""create view checks as select listing_id,any_value(captures) as records,
          count(*) n,any_value(sole) sole,any_value(identified) identified,
          bool_or(feature or rate) structured,bool_or(described) words
          from '{OUT}/excluded-{tag}.parquet' group by listing_id""")
    print(
        tag,
        c.sql(
            "select count(*),countif(not (words or structured)),countif(n<>records) from checks"
        ).fetchall(),
        c.sql("select count(*) from flagged").fetchone(),
    )
    print(
        c.sql(
            "select structured,words,count(*),countif(sole),countif(sole and identified) from checks group by all order by 1,2"
        ).fetchall()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=FILES)
    with duckdb.connect(config=DB) as c:
        c.sql(f"set temp_directory='{OUT}/spill'")
        scan(c, p.parse_args().tag)
