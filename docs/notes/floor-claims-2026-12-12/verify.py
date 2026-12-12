"""Check separate sources and fit exposure. Labels are proxies, not ground truth."""

import csv
from pathlib import Path
import duckdb

from inventory import DB, MODEL, OUT
from packet import RULE

HERE = Path(__file__).resolve().parent


def save(name, rows):
    with (HERE / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print((HERE / name).read_text())


def table(c, tag):
    c.sql(f"""create or replace temp table cohort as
          select s.*,f.building,f.price_at,f.page,f.split_unit,f.listed_floor,f.floor_status,f.fold,
           ({RULE}) as candidate,md5(lower(trim(t.txt))) as copy_id
          from read_csv('{OUT}/{tag}-[01].csv',types={{'listing_id':'varchar'}}) s
          join '{OUT}/{tag}.parquet' f using(listing_id)
          join '{OUT}/{tag}-copy.parquet' t using(listing_id)
          where s.usable and f.building_floor_count>=1
               and s.level<=f.building_floor_count""")
    assert c.sql(
        "select count(*)-count(distinct listing_id) from cohort"
    ).fetchone() == (0,)


def check(c):
    table(c, "archive")
    # Same comparison as in discovery. Keep only consecutive matches on the same page
    # with different description text. Walk-up-only ads can corroborate an earlier floor.
    rows = (
        c.sql("""with prev as (
             select *,lag(level) over w prev_level,lag(copy_id) over w prev_copy,
                lag(page) over w prev_page,lag(price_at) over w prev_date
             from cohort where fold=1 window w as (partition by building,split_unit order by price_at,listing_id)),
          compared as (
             select *,floor_status='label_proxy' as label,
                candidate and page=prev_page and copy_id<>prev_copy and prev_date<price_at as repeated
             from prev)
          select route,countif(candidate) as missing,countif(label) label_n,
             countif(label and level=listed_floor) label_same,countif(label and abs(level-listed_floor)<=1) label_within,
             countif(repeated) repeat_n,countif(repeated and level=prev_level) repeated_same,
             countif(repeated and abs(level-prev_level)<=1) repeated_within
          from compared group by route order by route""")
        .to_arrow_table()
        .to_pylist()
    )
    save("verification.csv", rows)
    table(c, "fit")
    impact = (
        c.sql(f"""select route, count(*) as ads,count(distinct c.building) buildings,
              countif(m.carried_heldout and not m.open) as closed,
              countif(m.carried_heldout and not m.open and c.fold=1) as reserved,
              countif(m.carried_heldout and not m.open and level=1) as ground,
              countif(m.carried_heldout and not m.open and level>=5) as upper,
              countif(m.open) as active
        from cohort c join '{MODEL}/rows.parquet' m using(listing_id)
        where candidate group by route order by route""")
        .to_arrow_table()
        .to_pylist()
    )
    save("exposure.csv", impact)


if __name__ == "__main__":
    with duckdb.connect(config=DB) as db:
        check(db)
