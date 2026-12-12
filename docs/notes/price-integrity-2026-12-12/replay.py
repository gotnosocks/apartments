"""Replay the SQL for kept events and term matching against the archived pricing payloads."""

import argparse
from pathlib import Path

import duckdb

from snapshot import DB, OUT, SNAPSHOTS


def body(name):
    text = (Path("pipeline/models") / f"{name}.sql").read_text()
    return text[text.index("\nWITH ") :].replace("@VAR('stale_days')", "7")


def setup(c, tag):
    c.sql("set timezone='UTC'")
    c.sql("create schema ads")
    c.sql("create schema analysis")
    c.sql(f"""create temp table sample as
      select p.*,d.change_dates,d.states,d.status_dates,d.on_at,d.off_at
      from '{OUT}/{tag}.parquet' p join '{OUT}/{tag}-dates.parquet' d using(listing_id,response_id)
      where factor>0 and list_max(d.change_dates)>d.off_at+7""")
    c.sql("create view ads.touched as select listing_id from sample")
    c.sql("""create view ads.latest_record as select listing_id,raw_status='ACTIVE' as active,
            off_at::varchar as off_day,on_at::varchar as on_day,0::double as collected_at,
            raw_months as months_free, raw_term as lease_term, stated_net as net_effective_rent,
            raw_price as page_price from sample""")
    c.sql("""create view ads.events as select listing_id,unnest(states) as kind,unnest(status_dates) as day,
          'status' as source,to_timestamp(0) as last_seen from sample""")
    c.sql("""create table ads.price_changes as with raw as (
        select listing_id,unnest(prices) as price,unnest(change_dates) as dt,generate_subscripts(prices,1) as idx
        from sample)
      select listing_id, row_number() over(partition by listing_id order by dt,idx) n,dt::varchar as day,
             price from raw where price<>0 and dt is not null""")
    c.sql("create view analysis.kept as select listing_id,asking_rent from sample")
    c.sql("create table ads.kept_changes as " + body("ads/kept_changes"))
    c.sql("create table analysis.concessions as " + body("analysis/concessions"))
    # Check independently which source price, if any, explains the recorded net.
    c.sql("""create table timeline as
      with price_events as (
        select p.*,k.n is not null as retained,
             row_number() over(partition by p.listing_id order by p.n desc) as rev
        from ads.price_changes p left join ads.kept_changes k using(listing_id,n)),
      audit as (
        select s.listing_id, max(p.day::date) as last_at,
            max(p.day::date) filter(where p.retained) as last_kept,
            bool_or(p.retained and abs(p.price*s.factor-s.stated_net)<=1) as kept_match,
            bool_or(p.rev=1 and not p.retained and p.day::date>s.off_at+7
                    and p.day::date<>s.on_at and p.price=s.raw_price
                    and abs(p.price*s.factor-s.stated_net)<=1) as stale_terminal,
            bool_or(p.day::date<=s.off_at+7 and abs(p.price*s.factor-s.stated_net)<=1) as in_window
        from sample s join price_events p using(listing_id) group by s.listing_id)
      select s.listing_id,s.fold,s.yr,s.building,s.raw_status,s.on_at,s.off_at,
            a.last_at,a.last_kept,a.last_at-s.off_at as gap,
            s.stated_net,s.latest_ask,s.latest_gross,s.factor,s.raw_price,s.months_free,s.lease_term,
            abs(s.latest_ask-s.stated_net)>1 as divergent,
            abs(s.latest_ask-s.latest_gross*s.factor)<=.01 as discounted,
            coalesce(a.stale_terminal and not a.kept_match and not a.in_window
                and abs(s.asking_rent*s.factor-s.stated_net)>1 and s.raw_status<>'ACTIVE',false) as stale_only
      from sample s left join audit a using(listing_id)""")


def replay(c, tag):
    setup(c, tag)
    mismatch = c.sql("""select count(*) from timeline s full join analysis.concessions t using(listing_id)
                     where s.stale_only is distinct from t.stale_price_only""").fetchone()[
        0
    ]
    if mismatch:
        raise ValueError(f"{mismatch} differences in temporal check")
    print(
        c.sql("""select count(*),countif(divergent),countif(stale_only),countif(stale_only and discounted),
            countif(stale_only and gap>90) from timeline where fold=0""").fetchone()
    )
    c.sql(
        f"""copy timeline to '{OUT}/{tag}-timeline.parquet' (format parquet,compression zstd)"""
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=SNAPSHOTS)
    with duckdb.connect(config=DB) as db:
        replay(db, p.parse_args().tag)
