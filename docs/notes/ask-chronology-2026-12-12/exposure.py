"""All strictly prior training ads whose recorded ask had not yet been observed by posting."""

import csv
from pathlib import Path
import duckdb
from census import DB, SAFE, OUT

HERE = Path(__file__).resolve().parent


def inventory(c):
    c.sql("set timezone='UTC'")
    c.sql(f"""create temp view history as select listing_id,building,unit_id,price_at::date as posted,
              latest_day,off_day,open,carried_heldout as held,first_day
              from '{SAFE}/rows.parquet'""")
    c.sql("""create temp table pairs as select h.listing_id,h.open,h.building,h.posted,h.latest_day,
              t.listing_id as train_id,t.posted as train_post,t.latest_day as train_day,t.off_day as train_off,
              t.latest_day>=h.posted as remove, t.latest_day>=h.latest_day as crosses_price,
              t.latest_day>h.latest_day+7 as late_week
         from history h join history t using(building,unit_id) where h.held and not t.held""")
    assert c.sql(
        "select countif(train_post>=posted),countif(latest_day<posted) from pairs"
    ).fetchone() == (0, 0)
    c.sql(f"""copy (select distinct train_id as listing_id from pairs where remove order by train_id)
                to '{OUT}/cut.csv' (header)""")
    c.sql(f"""copy (with counts as (
       select listing_id,count(*) as n, countif(remove) as n_cut, countif(crosses_price) as overlap_count,
           countif(late_week) as late,max(train_day) as last_observation,
           max(train_off) as last_off,min(posted-train_post) as gap
           from pairs group by listing_id)
       select h.listing_id,h.open,md5_number_lower(h.building)%2 as fold,year(h.posted) yr,
           coalesce(n,0) as prior,coalesce(n_cut,0) as removed,coalesce(overlap_count,0) as crosses,
           coalesce(late,0) as late_week,h.posted-last_observation as lead_days,
           h.posted-last_off as off_gap,gap, h.latest_day-h.posted as on_market
       from history h left join counts using(listing_id) where h.held order by h.listing_id)
       to '{OUT}/strata.parquet' (format parquet,compression zstd)""")
    result = (
        c.sql(f"""select s.open, fold, count(*) as n, countif(removed>0) as affected,
        sum(removed)::int as training_cut,countif(removed>0 and prior=removed) as lost_all,
        countif(crosses>0) as crosses_price,countif(late_week>0) as late_week,
        countif(removed>0 and off_gap<0) as both_active,
        count(distinct building) filter(where removed>0) as buildings
        from '{OUT}/strata.parquet' s join history h using(listing_id)
        group by all order by 1,2""")
        .to_arrow_table()
        .to_pylist()
    )
    assert sum(x["n"] for x in result) == 226320
    with (HERE / "exposure.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(result[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(result)
    print((HERE / "exposure.csv").read_text())
    print(
        c.sql(
            "select count(*),count(distinct train_id),count(distinct listing_id),count(distinct building) from pairs where remove"
        ).fetchone()
    )
    print(
        c.sql("""select count(*) from pairs where remove and train_id in
        (select listing_id from pairs where not remove)""").fetchone()
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with duckdb.connect(config=DB) as c:
        inventory(c)
