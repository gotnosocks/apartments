"""Check the ordering of dated evidence in the entire archive and both model draws."""

from pathlib import Path
import sys
import duckdb
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "identity-quality-2026-12-11")
)
from snapshot import DB, DATA, BASE, FILES

OUT = Path("output/chronology")
SAFE = Path(
    "/data1/apartments/frontier/datasets/b0-46c28a792e87f72e-mbq-guard-base-1212"
)


def archive(c):
    rows, ads, _ = FILES["archive"]
    c.sql(f"""copy (with data as (
      select r.listing_id, r.building, r.split_unit as unit_id, r.price_at::date as posted,
           a.first_day,a.on_day,a.off_day,k.last_change,a.status,r.bedrooms,r.full_baths
      from '{DATA}/rows-{rows}.parquet' r join '{DATA}/ads-{ads}.parquet' a using(listing_id)
      left join (select listing_id,max(day::date) as last_change from ads.kept_changes group by listing_id) k using(listing_id))
      select *, lead(posted) over w next_post, lead(listing_id) over w next_id
      from data window w as (partition by building,unit_id order by posted,listing_id)
      order by listing_id) to '{OUT}/archive.parquet' (format parquet,compression zstd)""")
    print(
        c.sql(f"""select count(*),count(distinct listing_id),countif(next_post=posted),count(next_post),
             countif(first_day>next_post), countif(off_day>next_post), countif(last_change>next_post),
             countif(last_change>off_day),countif(off_day<posted),countif(first_day<posted)
      from '{OUT}/archive.parquet'""").fetchone(),
        flush=True,
    )


def draws(c):
    with np.load(BASE / "pred_scores.npz") as z:
        c.register("orig", dict(listing_id=z["listing"]))
    c.sql(f"""copy (with inputs as (
       select f.listing_id,f.building,f.unit_id,f.price_at::date as posted,f.latest_day,
          f.first_day,f.off_day,f.latest_day_how,f.latest_ask_how,f.open,f.bedrooms,f.full_baths,
          f.carried_heldout as alt, o.listing_id is not null as orig
       from '{SAFE}/rows.parquet' f left join orig o using(listing_id))
       select *,lead(posted) over w as next_post, lead(listing_id) over w as next_id,
          lead(latest_day) over w as next_price, lead(alt) over w as next_alt,
          lead(orig) over w as next_orig,lead(open) over w as next_open
       from inputs window w as (partition by building,unit_id order by posted,listing_id)
       order by listing_id) to '{OUT}/histories.parquet' (format parquet,compression zstd)""")
    print(
        c.sql(f"""select next_alt, next_orig,count(*),
         countif(latest_day>=next_post),countif(latest_day>next_post+7),
         countif(latest_day>=next_price),countif(latest_day>next_price+7),countif(off_day>next_post+7),
         countif(latest_day>off_day+7),countif(latest_day<posted)
         from '{OUT}/histories.parquet' group by all""").fetchall(),
        flush=True,
    )
    print(
        c.sql(f"""select latest_day_how,count(*),countif(latest_day>off_day+7),
        countif(latest_day>=next_post),countif(latest_day>=next_price)
        from '{OUT}/histories.parquet' group by all""").fetchall()
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with duckdb.connect(
        str(DATA.parent / "state/pipeline.duckdb"), read_only=True, config=DB
    ) as c:
        c.sql("set timezone='UTC'")
        c.sql(f"set temp_directory='{OUT}/spill'")
        archive(c)
        draws(c)
