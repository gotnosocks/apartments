"""Two conservative identity hypotheses and masked confirmation packets."""

import argparse

import duckdb
import pyarrow as pa

from evidence import packet
from snapshot import DB, OUT, setup

# A date alone, URL spelling, change in counts, or shared media never suffices.
# In both directions a previous history must predate the current ad.
RULES = r"""
with evidence as (
   select p.*,l.* exclude(listing_id,prior_id),
     regexp_matches(label, '^[1-9][0-9]?[a-z]$') and
     regexp_matches(prior_label, '^[1-9][0-9]?[a-z]$') and
     label<>prior_label and
     regexp_replace(lower(a.display_unit),'[^0-9a-z]','','g')=label and
     regexp_replace(lower(b.display_unit),'[^0-9a-z]','','g')=prior_label and
     listed_floor=try_cast(regexp_extract(label,'^[0-9]+') as int) and
     floor0=try_cast(regexp_extract(prior_label,'^[0-9]+') as int) explicit_units,
     same_page and same_display and same_property and abs(bedrooms-beds0)=1
     and full_baths=full0 and half_baths=half0
     and (listed_floor is null or floor0 is null or listed_floor=floor0)
     and (size0 is null or square_feet is null or greatest(size0,square_feet)<=1.1*least(size0,square_feet))
     and (gap>=-7 or gap is null) compatible
   from pairs p join links l using(listing_id,prior_id)
   join units a on a.listing_id=p.listing_id
   join units b on b.listing_id=p.prior_id
   where p.prior_at<p.price_at and p.stratum<>'other')
select * exclude(stratum), stratum as source_group,
  case when same_piece and not same_page and explicit_units and
            listed_floor<>floor0 and not coalesce(same_copy,false)
            and coalesce(common_plans,0)=0 and coalesce(common_photos,0)<3 then 'separate'
       when not same_piece and compatible and common_photos>=5 and
            (common_plans>=1 or same_copy or (new_rooms=old_rooms and new_rooms between 1 and 12)) then 'reconnect'
       when not same_piece and compatible and common_photos>=3 then 'near'
       when stratum='exception' then 'exception'
       when stratum='control' then 'control'
  end as stratum
from evidence
"""


def candidates(c, tag):
    for name, file in [("pairs", "-pairs"), ("links", "-links")]:
        c.sql(f"create temp view {name} as select * from '{OUT}/{tag}{file}.parquet'")
    c.sql(
        f"create temp table units as select listing_id,display_unit from '{OUT}/{tag}.parquet'"
    )
    path = OUT / f"{tag}-candidates.parquet"
    c.sql(f"""copy (select * from ({RULES}) where stratum is not null order by listing_id)
            to '{path}' (format parquet, compression zstd)""")
    print(
        c.sql(f"""select fold,stratum,count(*),count(distinct building) from '{path}'
                    group by all order by all""").fetchall(),
        flush=True,
    )


def confirm(c):
    quota = {
        "separate": 100,
        "reconnect": 100,
        "near": 25,
        "exception": 50,
        "control": 25,
    }
    c.register("quota", pa.table({"stratum": list(quota), "n": list(quota.values())}))
    rows = (
        c.sql(f"""select a.*, count(*) over(partition by stratum) population
        from '{OUT}/archive-candidates.parquet' a join quota using(stratum) where fold=1
        qualify row_number() over(partition by stratum order by md5('confirm1212:'||listing_id))<=n
        order by listing_id""")
        .to_arrow_table()
        .to_pylist()
    )
    assert len(rows) == len({r["listing_id"] for r in rows})
    packet(c, rows, "confirmation", 100)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["fit", "archive", "confirm"])
    tag = p.parse_args().action
    with duckdb.connect(config=DB) as c:
        setup(c)
        if tag == "confirm":
            confirm(c)
        else:
            candidates(c, tag)
