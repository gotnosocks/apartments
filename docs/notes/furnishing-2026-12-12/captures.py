"""Reproduce both capture counts from the original answers and projection status."""

import argparse
from pathlib import Path

import duckdb

from census import OUT


def check(path):
    with duckdb.connect(
        str(path), read_only=True, config=dict(threads=2, memory_limit="1350MB")
    ) as c:
        c.sql("set timezone='UTC'")
        c.sql(f"set temp_directory='{OUT}/spill'")
        c.sql(f"""create temp table flagged as select listing_id::varchar as listing_id,any_value(captures) m,count(*) n
              from '{OUT}/excluded-archive.parquet' group by listing_id""")
        c.sql("""create temp table counted as with fetched as (
              select a.listing_id::varchar listing_id,a.record_sha256,a.fetched,
                max(a.fetched) filter(where a.status='ACTIVE') over(partition by a.listing_id) as active
              from ads.answers a semi join flagged f on f.listing_id::bigint=a.listing_id where a.outcome='record'),
            recs as (select listing_id,record_sha256,bool_or(active is null or fetched<=active) keep
                     from fetched group by listing_id,record_sha256)
           select listing_id,countif(keep) as early,count(*) as total,
                  bool_or(furnished::boolean) as furnished from recs a join ads.record_attributes r using(record_sha256)
           where r.parsed and r.id=a.listing_id group by listing_id""")
        result = c.sql("""select count(*),countif(n<>m),countif(early is distinct from m),
                   countif(total is distinct from n),countif(furnished is not true)
                   from flagged full join counted using(listing_id)""").fetchone()
        print("ads, differing clocks, errors in early count, total and flag", result)
        assert result == (110361, 776, 0, 0, 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    check(p.parse_args().path)
