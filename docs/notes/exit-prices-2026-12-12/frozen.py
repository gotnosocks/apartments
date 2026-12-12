"""Determine whether an archived revision appeared in an ACTIVE answer."""

import json
from pathlib import Path
import sys
import tempfile

import duckdb

from timing import HERE, PIPE, extract, source, write, report

sys.path.insert(0, str(HERE.parent / "frozen-market-2026-12-12"))
from account import PAIRS, collect, sha256


def check(db, root, prefix, code):
    summary = list(collect(db, root, prefix, code))
    path = root / f"y-{prefix}"
    meta = json.loads((path / "manifest.json").read_text())
    assert meta["outcomes_sha256"] == sha256(path / "outcomes.parquet")
    db.sql(f"""create or replace temp table sample as
       select p.*, t.timing,t.closed_at,t.ts,t.rented_price,t.previous_price,t.price,
         t.latest_gross,t.latest_ask,
         a.fetched initial_time,b.fetched final_time
       from paired p join '{path}/outcomes.parquet' y using(listing_id)
       join timing t using(listing_id)
       join v_answers a on a.listing_id=p.listing_id::bigint and a.response_id=y.prior_response_id
       join v_answers b on b.listing_id=p.listing_id::bigint and b.response_id=y.later_response_id
       where p.origin='gross_changed'""")
    db.sql("""create or replace temp table captures as
       select s.listing_id, arg_max_null(a.page_price,(a.fetched,a.response_id)) active_page,
        max(a.fetched) active_at, bool_or(a.page_price=s.gross1 and a.fetched<s.closed_at) ever
       from sample s join v_answers a on s.listing_id::bigint=a.listing_id
       and a.fetched>=s.initial_time and a.fetched<s.final_time
       and a.status='ACTIVE' and a.outcome='record'
       group by 1""")
    n, ids, errors = db.sql("""select count(*),count(distinct listing_id),
        countif(latest_gross is distinct from gross1 or latest_ask is distinct from late
          or active_at is null or closed_at is null)
        from sample left join captures using(listing_id)""").fetchone()
    assert (
        n == ids == sum(r["ads"] for r in summary if r["origin"] == "gross_changed")
        and errors == 0
    )
    data = (
        db.sql("""select movement,timing,count(*) ads,
          countif(gross1>gross0) gross_raises,
          countif(active_page=gross1) on_last_active,
          countif(active_page=gross0) still_original,
          countif(ever) seen_before_exit,
          countif(active_at>=closed_at) active_after,
          countif(ts<=active_at) revision_by_last_capture,
          countif(rented_price>0) stated,
          countif(rented_price=gross1) equals_revised,
          countif(rented_price=gross0) equals_original,
          round(median(gross1-gross0),2) median_change
       from sample join captures using(listing_id) group by all order by 1,2""")
        .to_arrow_table()
        .to_pylist()
    )
    return [dict(day=meta["scoring_day"], **r) for r in data]


if __name__ == "__main__":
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
        source(db)
        extract(db)
        write("archive.csv", report(db))
        write(
            "frozen.csv",
            [
                r
                for prefix, code in PAIRS
                for r in check(db, Path(sys.argv[1]), prefix, code)
            ],
        )
