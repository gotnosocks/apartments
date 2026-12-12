"""Separate a unit's advertised outdoor space from common areas at the same address."""

import csv
from pathlib import Path
import sys
import duckdb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "identity-quality-2026-12-11"))
from snapshot import OUT as CACHE, DATA, FILES

OUT = Path("output/outdoor")
DB = dict(threads=2, memory_limit="1250MB", preserve_insertion_order=False)
BASE = Path(
    "/data1/apartments/frontier/datasets/b0-46c28a792e87f72e-mbq-clock-split-1212"
)
CODES = Path(
    "/data1/apartments/external/listing-codes/20261205-46c28a7/listing-codes.parquet"
)
TYPES = ["BALCONY", "GARDEN", "PATIO", "PRIVATE_ROOF_DECK", "ROOF_RIGHTS", "TERRACE"]
PLACE = r"(?:balcon(?:y|ies)|terraces?|patios?|back[- ]?yards?|yards?|gardens?|roof[- ]?decks?|roof[- ]?terraces?|roof[- ]?tops?|outdoor (?:space|area)s?)"
CLAIM = rf"\b(?:private|your (?:very )?own|exclusive) (?:[a-z-]+ ){{0,3}}{PLACE}\b"
DIRECT = rf"\b(?:private|your (?:very )?own private) (?:(?:landscaped|spacious|large|oversized|wrap[- ]?around|fenced[- ]in|outdoor|enclosed|south[- ]facing|expansive|planted|sunny|massive|huge|quiet|secluded) )?{PLACE}\b"
VETO = r"\b(?:some|select(?:ed)?|certain|most|many|other) (?:of (?:our |the )?)?(?:units?|homes?|residences?|listings?|apartments?)\b|\b(?:residents? only|residents? private|residents?\W{1,4}private|rent[a-z]* separately|available (?:at|for) (?:an? )?(?:extra|additional)|julie?t+e?|shared|communal|common (?:use|area|outdoor|space)|all tenants|building.s private|private (?:garden|terrace) (?:view|level|apartment|unit|access)|does not (?:have|include)|under construction)\b"
NEG = rf"\b(?:no|not|without|except|exclud[a-z]*|lack[a-z]*|doesn.t|isn.t|won.t)\b[^.!?;]{{0,50}}{CLAIM}|{CLAIM} (?:is |are )?(?:not|unavailable|excluded)\b"


def scan(c, tag):
    c.sql(f"""copy (
      with candidates as (select listing_id,
         lower(regexp_replace(txt,'[[:space:]]+',' ','g')) d,features
         from '{CACHE}/{tag}.parquet' where regexp_matches(lower(txt),'private|your (very )?own|exclusive')),
      screen as (select listing_id,regexp_matches(d,'{DIRECT}') as direct,
          regexp_matches(d,'{VETO}') or regexp_matches(d,'{NEG}') as veto,
          coalesce(contains(features,'PRIVATE_OUTDOOR_SPACE'),false) as stated
          from candidates where regexp_matches(d,'{CLAIM}')),
      joined as (select s.*,r.building,md5_number_lower(r.building)%2 as fold,year(r.price_at) yr
          from screen s join '{DATA}/rows-{FILES[tag][0]}.parquet' r using(listing_id))
      select * from joined order by listing_id) to '{OUT}/{tag}.parquet' (format parquet,compression zstd)""")
    rows = c.sql(f"""select fold,stated,count(*) hits,countif(direct) as placed,countif(direct and not veto) guarded,
          count(distinct building) filter(direct and not veto) buildings
          from '{OUT}/{tag}.parquet' group by 1,2 order by 1,2""")
    print(tag, rows.fetchall(), flush=True)
    with (HERE / f"{tag}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(rows.columns)
        w.writerows(rows.fetchall())


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    with duckdb.connect(config=DB) as c:
        c.sql("set timezone='UTC'")
        c.sql(f"set temp_directory='{OUT}/spill'")
        for tag in FILES:
            scan(c, tag)
