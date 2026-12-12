"""Rank-free adjacent-pair census under existing unit labels. No asking prices."""

import argparse
import duckdb
from snapshot import DB, OUT, DATA, FILES, setup


def pairs(c, tag):
    rows, ads, _ = FILES[tag]
    c.sql(f"""create temp table history as
        with base as (select listing_id, building, split_unit, label_unit, unit_id, price_at,
          bedrooms,full_baths,half_baths,square_feet,listed_floor,physical_floor,split_part(page,'/',-1) as label
          from '{DATA}/rows-{rows}.parquet')
        select listing_id, lag(listing_id) over w prior_id, building, label, lag(label) over w prior_label,
           split_unit=lag(split_unit) over w same_piece, unit_id=lag(unit_id) over w same_page,
           bedrooms,lag(bedrooms) over w beds0,full_baths,lag(full_baths) over w full0,half_baths,lag(half_baths) over w half0,
           square_feet, lag(square_feet) over w size0,listed_floor,lag(listed_floor) over w floor0,
           physical_floor,lag(physical_floor) over w physical0,price_at,lag(price_at) over w prior_at
        from base window w as (partition by building,label_unit order by price_at,listing_id)
        qualify prior_id is not null""")
    # Assign mutually exclusive strata in this order. All signals are leads only.
    c.sql(f"""copy (with dated as (
        select listing_id,on_day,off_day from '{DATA}/ads-{ads}.parquet' where in_rows)
        select h.*, md5_number_lower(building)%2 as fold,
           date_diff('day',p.on_day,q.on_day) as start_gap, date_diff('day',p.off_day,q.on_day) as gap,
           case when same_piece and abs(bedrooms-beds0)=1 and square_feet is not null and size0 is null then 'exception'
                when same_piece and not same_page and listed_floor<>floor0 then 'floor'
                when same_piece and not same_page then 'alias'
                when same_piece and bedrooms<>beds0 then 'other_flip'
                when same_piece and (greatest(size0,square_feet)>=1.3*least(size0,square_feet) and least(size0,square_feet)>0) then 'area'
                when not same_piece then 'split'
                when same_piece and bedrooms=beds0 and square_feet is not null and size0 is null then 'control'
                else 'other' end as stratum
        from history h join dated p on h.prior_id=p.listing_id join dated q on q.listing_id=h.listing_id
        order by h.listing_id) to '{OUT}/{tag}-pairs.parquet' (format parquet,compression zstd)""")
    print(
        c.sql(f"""select stratum,count(*),countif(fold=0),countif(not same_page),countif(gap< -7),countif(full_baths<>full0),
        countif(listed_floor<>floor0) from '{OUT}/{tag}-pairs.parquet' group by all order by 2 desc""").fetchall()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=FILES)
    with duckdb.connect(config=DB) as c:
        setup(c)
        pairs(c, p.parse_args().tag)
