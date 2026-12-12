"""Count listings with earlier corroborating records. No prices are used as features."""

import csv
from pathlib import Path
import duckdb
from snapshot import OUT, DATA, DB, SNAPSHOTS


def count(c, tag):
    rows, _, records = SNAPSHOTS[tag]
    c.sql("set timezone='UTC'")
    c.sql(f"""create or replace temp table suspect as
           select * from '{OUT}/{tag}-timeline.parquet' where stale_only""")
    c.sql(f"""create or replace temp table prior as
        with first_seen as (
            select r.response_id,r.listing_id::varchar listing_id,least(collected_at,last_collected_at) seen
            from '{DATA}/records-{records}.parquet' r
            semi join suspect s on r.listing_id=s.listing_id::bigint)
        select s.listing_id, seen, to_timestamp(seen)::date<=s.off_at before_close,
            try_cast(v.details[1] as double)=s.latest_gross gross_supported,
            coalesce(try_cast(v.details[2] as double)=s.months_free and
                try_cast(v.details[3] as double)=s.lease_term,false) same_terms
        from suspect s join first_seen f using(listing_id)
            join '{OUT}/{tag}-versions.parquet' v using(listing_id,response_id)
        where to_timestamp(seen)::date<s.last_at
        qualify row_number() over(partition by s.listing_id order by seen desc, f.response_id desc)=1""")
    items = c.sql(f"""with counts as (
        select fold,count(*) as fit_ready,countif(factor>0) offers,
            countif(factor>0 and abs(latest_ask-stated_net)>1) divergent
        from '{OUT}/{tag}.parquet' group by fold)
        select '{tag}' as dataset,fold,fit_ready,offers,counts.divergent,
            count(*) as flagged,count(distinct building) buildings,
            countif(discounted) adjusted,countif(gap>90) over_90_days,
            countif(abs(latest_ask-stated_net)<=1) already_net,
            count(seen) earlier_captures,countif(same_terms) same_terms,
            countif(before_close) captured_by_close,countif(gross_supported and same_terms) amount_and_terms
        from suspect s left join prior using(listing_id)
        join counts using(fold) group by all order by fold""")
    keys = items.columns
    results = [dict(zip(keys, r, strict=True)) for r in items.fetchall()]
    print(results)
    print(
        c.sql("""select count(distinct building),min(gap),median(gap),max(gap),
          median(latest_gross-latest_ask) filter(where discounted) from suspect""").fetchone()
    )
    for r in results:
        assert r["adjusted"] + r["already_net"] == r["flagged"]
    return results


if __name__ == "__main__":
    with duckdb.connect(config=DB) as c:
        results = [r for tag in SNAPSHOTS for r in count(c, tag)]
    with Path(__file__).with_name("counts.csv").open("w") as stream:
        w = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(results)
