"""Examine the final minute separately, including the exact exit instant."""

import csv
from pathlib import Path
import sys
import tempfile

import duckdb

from frozen import check, PAIRS
from timing import HERE, PIPE, source, extract, write, report
from score import check as evaluate


def breakdown(db):
    db.sql("""create temp macro window_name(lag_s) as case
      when lag_s=0 then 'tie' when lag_s<=60 then 'minute'
      when lag_s<=300 then 'five_minutes' when lag_s<=3600 then 'hour'
      else 'earlier' end""")
    db.sql("""create temp table closing as
        select t.*,(epoch_us(t.closed_at)-epoch_us(t.ts))/1000000 lag_s,window_name(lag_s) as proximity
        from timing t where timing in ('at_exit','earlier_same_day')
        and revision in ('cut','raise')""")
    return (
        db.sql("""with repeated as (
       select distinct c.listing_id from closing c join v_kept_changes k using(listing_id)
       join prices p on p.id=k.listing_id::bigint and k.n<p.n and k.price=p.price
    ), evidence as (
       select c.listing_id,arg_max_null(a.page_price,(a.fetched,a.response_id)) page,
           max(a.fetched) active_at
       from closing c join v_answers a on c.listing_id::bigint=a.listing_id
       and a.status='ACTIVE' and a.outcome='record' and a.fetched<c.closed_at group by 1
    )
    select c.revision,c.proximity,count(*) ads,countif(c.status='RENTED') rented,
        countif(c.status='DELISTED') delisted,countif(c.status='NO_LONGER_AVAILABLE') unavailable,
        count(r.listing_id) repeated,countif(abs(c.price*11/12-c.previous_price)<=1) one_month,
        count(e.listing_id) captured,countif(coalesce(e.page=c.price,false)) observed,
        countif(coalesce(e.page=c.previous_price,false)) seen_previous,
        round(median(c.lag_s),3) median_seconds,round(median(c.price-c.previous_price),2) median_delta
    from closing c left join repeated r using(listing_id) left join evidence e using(listing_id)
    group by all order by 1,median_seconds""")
        .to_arrow_table()
        .to_pylist()
    )


def run(db, root):
    source(db)
    extract(db)
    census = report(db)
    counts = breakdown(db)
    assert sum(r["ads"] for r in counts) == sum(
        r["ads"]
        for r in census
        if r["timing"] in {"earlier_same_day", "at_exit"}
        and r["revision"] in {"cut", "raise"}
    )
    write("seconds.csv", counts)
    dates = []
    groups = {}
    for prefix, code in PAIRS:
        initial = check(db, root, prefix, code)
        in_set = set(
            db.sql("""select s.listing_id from sample s join captures using(listing_id)
            where s.timing in ('at_exit','earlier_same_day') and s.previous_price<>s.price
            and (epoch_us(s.closed_at)-epoch_us(s.ts))/1000000 between 0 and 60 and not ever""").fetchnumpy()[
                "listing_id"
            ]
        )
        all_ids = set(
            db.sql("select listing_id from paired").fetchnumpy()["listing_id"]
        )
        assert in_set <= all_ids
        groups[prefix] = {"minute": in_set, "rest": all_ids - in_set}
        detail = (
            db.sql("""select movement,window_name((epoch_us(closed_at)-epoch_us(ts))/1000000) proximity,
            count(*) ads,countif(ever) observed,countif(active_page=previous_price) seen_previous,
            countif(gross1>gross0) gross_raises,countif(previous_price=price) repeats,
            countif(previous_price is null) no_previous
           from sample join captures using(listing_id) where timing in ('at_exit','earlier_same_day')
           group by all order by 1,2""")
            .to_arrow_table()
            .to_pylist()
        )
        dates += [dict(day=initial[0]["day"], **r) for r in detail]
    write("windows.csv", dates)
    return groups


if __name__ == "__main__":
    root = Path(sys.argv[1])
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            str(PIPE / "state/pipeline.duckdb"),
            read_only=True,
            config={
                "memory_limit": "750MB",
                "threads": 1,
                "temp_directory": tmp,
                "preserve_insertion_order": False,
            },
        ) as db,
    ):
        groups = run(db, root)
    scores = []
    for prefix, code in PAIRS:
        original, _, *parts = evaluate(root, prefix, code, groups[prefix])
        with (
            HERE.parent / "frozen-market-2026-12-12" / f"score-{prefix}.csv"
        ).open() as f:
            ref = next(csv.DictReader(f))
        assert all(str(v) == ref[k] for k, v in original.items())
        assert all(r["n"] == len(groups[prefix][r["group"]]) for r in parts)
        assert sum(r["n"] for r in parts) == original["n"]
        scores.extend(parts)
    write("scores.csv", scores)
