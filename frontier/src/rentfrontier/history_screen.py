"""Screen the newest clean pipeline build for apartment-history review.

    python -m rentfrontier.history_screen --catalog PIPELINE_DATASETS OUT

Retrospective operational review only. Never use this queue to change held-out
data. The screen reads no prices, emits no copy or media, and makes no repairs.
"""

import argparse
import csv
import json
import tempfile
from collections import Counter
from pathlib import Path

import duckdb

from . import api_records
from .b0data import sha256

# Form the window before any filter. Skip ties and their immediate successors
# so the file order of two ads on one day cannot manufacture evidence.
PAIRS = """
with dated as (
  select listing_id,building,label_unit,split_unit,unit_id,price_at::date as day,
    split_part(page,'/',-1) as label, bedrooms,full_baths,half_baths,
    listed_floor,square_feet,
    count(*) over(partition by building,label_unit,price_at::date) as n
  from source_rows
  where building is not null and label_unit is not null and price_at is not null
), adjacent as (
  select *, lag(listing_id) over w as prior_id,lag(n) over w as prior_n,
    lag(day) over w as prior_day, lag(label) over w as prior_label,
    lag(unit_id) over w=unit_id as same_page,lag(split_unit) over w=split_unit as same_piece,
    lag(bedrooms) over w as beds0,lag(full_baths) over w as full0,
    lag(half_baths) over w as half0,lag(listed_floor) over w as floor0,
    lag(square_feet) over w as size0
  from dated window w as (partition by building,label_unit order by day,listing_id)
)
select listing_id,prior_id,day,prior_day,label,prior_label,same_piece,listed_floor,floor0,
       bedrooms,beds0 from adjacent
where n=1 and prior_n=1 and prior_day<day and (
    (same_piece and not same_page and listed_floor<>floor0
     and regexp_matches(label,'^[1-9][0-9]?[a-z]$')
     and regexp_matches(prior_label,'^[1-9][0-9]?[a-z]$')
     and listed_floor=try_cast(regexp_extract(label,'^[0-9]+') as int)
     and floor0=try_cast(regexp_extract(prior_label,'^[0-9]+') as int))
  or (not same_piece and same_page and abs(bedrooms-beds0)=1
      and full_baths=full0 and half_baths=half0
      and (listed_floor is null or floor0 is null or listed_floor=floor0)
      and (size0 is null or square_feet is null or
           greatest(size0,square_feet)<=1.1*least(size0,square_feet))))
"""

# Compaction may retain the response ID of the first identical capture.
# Choose by the last capture time. Pull JSON only for shortlisted listings.
CAPTURES = """
with selected as (
  select listing_id,arg_max(response_id,struct_pack(
      t:=greatest(collected_at,last_collected_at),id:=response_id)) response_id
  from records semi join wanted using(listing_id) group by listing_id
), raw as (
  select listing_id::varchar listing_id, response_id,
    json_extract_string(raw_listing_json,['$.description','$.propertyId',
      '$.propertyDetails.address.displayUnit','$.propertyDetails.roomCount',
      '$.media.photos','$.media.floorPlans']) j
  from records semi join selected using(listing_id,response_id)
)
select listing_id,response_id,lower(trim(j[1])) as txt,j[2] as property_id,
       lower(j[3]) as display_unit,try_cast(j[4] as float) as rooms,
       json_extract_string(j[5],'$[*].key') as photos,
       json_extract_string(j[6],'$[*].key') as plans from raw
"""

QUEUE = """
with evidence as (
    select p.*,a.response_id,b.response_id as prior_response_id,
        a.property_id=b.property_id as same_property,
        a.display_unit=b.display_unit as same_display,
        regexp_replace(a.display_unit,'[^0-9a-z]','','g')=label and
        regexp_replace(b.display_unit,'[^0-9a-z]','','g')=prior_label as labels_match,
        length(a.txt)>=120 and a.txt=b.txt as same_copy,
        a.rooms=b.rooms and a.rooms between 1 and 12 as same_rooms,
        len(list_intersect(a.photos,b.photos)) as common_photos,
        len(list_intersect(a.plans,b.plans)) as common_plans,
        date_diff('day',y.off_day,x.on_day) as gap
    from pairs p join captures a using(listing_id)
      join captures b on b.listing_id=p.prior_id
      join ads x on x.listing_id=p.listing_id and x.in_rows
      join ads y on y.listing_id=p.prior_id and y.in_rows
)
select case when same_piece then 'separate' else 'reconnect' end as review,
       listing_id,prior_id,day,prior_day,listed_floor,floor0,bedrooms,beds0,
       same_property,same_display,same_copy,same_rooms,common_photos,common_plans,
       gap,response_id,prior_response_id
from evidence
where (same_piece and labels_match and not coalesce(same_copy,false)
       and coalesce(common_plans,0)=0 and coalesce(common_photos,0)<3)
   or (not same_piece and same_display and same_property and (gap>=-7 or gap is null)
       and common_photos>=5 and (common_plans>=1 or same_copy or same_rooms))
order by review, day desc, listing_id
"""


def find(db):
    """Query source_rows, records and ads views. Returns a rent-free Arrow table."""
    db.sql("set timezone='UTC'")
    db.sql("create temp table pairs as " + PAIRS)
    db.sql("""create temp table wanted as
        select listing_id::bigint listing_id from pairs union
        select prior_id::bigint from pairs""")
    db.sql("create temp table captures as " + CAPTURES)
    n = db.sql("select count(*) from wanted").fetchone()[0]
    if db.sql(
        "select count(*),count(distinct listing_id) from captures"
    ).fetchone() != (n, n):
        raise ValueError("expected one source capture per shortlisted listing")
    result = db.sql(QUEUE).to_arrow_table()
    if len(set(result["listing_id"].to_pylist())) != len(result):
        raise ValueError("repeated screening result")
    return result


def screen(catalog: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    entry = api_records.catalog_entry(catalog)
    files = {
        name: api_records.checked(entry, key, catalog)
        for name, key in (
            ("source_rows", "rows"),
            ("ads", "ads_file"),
            ("records", "records"),
        )
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        with duckdb.connect(
            config={
                "threads": 3,
                "memory_limit": "2500MB",
                "preserve_insertion_order": False,
                "temp_directory": str(Path(work) / "temp"),
            }
        ) as db:
            for table, item in files.items():
                db.read_parquet(item["path"]).create_view(table)
            queue = find(db)
        dest = Path(work) / "review"
        dest.mkdir()
        path = dest / "pairs.csv"
        with path.open("w") as f:
            writer = csv.DictWriter(
                f, fieldnames=queue.column_names, lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(queue.to_pylist())
        info = {
            "review_only": True,
            "files": files,
            "screen_sha256": sha256(Path(__file__)),
            "queue_sha256": sha256(path),
            "counts": dict(Counter(queue["review"].to_pylist())),
        }
        (dest / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
        dest.rename(out)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(json.dumps(screen(args.catalog, args.out), indent=2))
