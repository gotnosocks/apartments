"""Check the precise timing of the last gross edit in the overnight diagnostic."""

import json
from pathlib import Path
import tempfile

import duckdb
import pyarrow as pa

from intraday import D, F, replay
from stability import sources
from exit_revisions import extract
from row_changes import digest

HERE = Path(__file__).resolve().parent


def compare(db, accepted):
    sources(db)
    ids = pa.table(
        dict(
            listing_id=list(accepted),
            ask=[a for a, d in accepted.values()],
            day=[d for a, d in accepted.values()],
        )
    )
    db.register("ids", ids)
    for prefix, path in [("before_rows", D), ("after_rows", F)]:
        spec = json.loads((path / "market" / "manifest.json").read_text())["build"][
            "rows"
        ]
        assert digest(Path(spec["path"])) == spec["sha256"]
        db.read_parquet(spec["path"]).create_view(prefix)
    db.sql(
        "create temp view eligible as from after_rows semi join ids using(listing_id)"
    )
    # Keep the full event ordering for each selected listing, including
    # zero prices and any events the production price selector skipped.
    for name in ("answer_events", "kept_changes", "latest_record"):
        db.sql(f"""create temp table relevant_{name} as from v_{name}
            semi join ids using(listing_id)""")
        db.sql(f"create or replace temp view v_{name} as from relevant_{name}")
    extract(db)
    db.read_parquet(str(F / "dec11/outcomes.parquet")).create_view("outcomes")
    db.sql("""create temp table matched_offers as
         select t.*,i.day,i.ask,g.latest_gross old_gross,g.latest_ask old_net,
          a.fetched earlier,b.fetched later, b.status ending,
          (epoch_us(t.closed_at)-epoch_us(t.ts))/1000000 seconds_left,
          a.page_price=b.page_price and a.page_price>0 and
            a.months_free>0 and a.months_free<a.lease_term and
            abs(a.page_price*(a.lease_term-a.months_free)/a.lease_term-a.net_effective_rent)<=1 and
            b.months_free is null and b.net_effective_rent is null and b.lease_term is null lost
          from ids i join outcomes y using(listing_id)
          join timing t using(listing_id) join before_rows g using(listing_id)
          join v_answers a on a.listing_id=i.listing_id::bigint and a.response_id=y.prior_response_id
          join v_answers b on b.listing_id=i.listing_id::bigint and b.response_id=y.later_response_id
          where a.outcome='record' and b.outcome='record' and a.status='ACTIVE'""")
    assert db.sql("""select count(*), count(distinct listing_id),
          countif(ask is distinct from latest_ask or ending is distinct from status or
                 day is distinct from exit_day or closed_at is null or earlier>=closed_at
                 or later<closed_at)
          from matched_offers""").fetchone() == (len(accepted), len(accepted), 0)
    return (
        db.sql("""with active as (
           select s.listing_id, bool_or(a.page_price=s.latest_gross) ever from matched_offers s
           join v_answers a on a.listing_id=s.listing_id::bigint and a.outcome='record'
            and a.status='ACTIVE' and a.fetched>=s.earlier and a.fetched<s.closed_at group by 1
         )
         select day=date '2026-12-11' same_day,
           case when ask>old_net then 'up' when ask<old_net then 'down' else 'flat' end movement,
           case when latest_gross<>old_gross then 'gross_changed'
             when lost then 'offer_lost' else 'fixed_gross' end origin,
           case when timing not in ('prior_day','earlier_same_day','at_exit','later_same_day')
               or previous_tie then 'uncertain'
             when seconds_left<0 then 'after'
             when seconds_left=0 then 'exactly'
             when seconds_left<=60 then 'minute' else 'earlier' end timing_group,
           count(*) ads, countif(ever)::bigint gross_seen_active,
           countif(lost is true)::bigint discounts_lost
           from matched_offers join active using(listing_id)
           group by all order by 1,2,3,4""")
        .to_arrow_table()
        .to_pylist()
    )


if __name__ == "__main__":
    report, admitted = replay(D / "market", F / "market", F / "dec11")
    assert report == json.loads((HERE / "intraday.json").read_text())["dec11_to_12"]
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            config=dict(
                threads=1,
                memory_limit="1050MB",
                temp_directory=tmp,
                preserve_insertion_order=False,
            )
        ) as db,
    ):
        groups = compare(db, admitted)
        assert sum(row["ads"] for row in groups) == len(admitted)
        print(json.dumps(groups, indent=2, sort_keys=True))
