"""Map floor provenance and source coverage across the entire archive without prices."""

from pathlib import Path
import argparse
import json
import duckdb

ROOT = Path("/data1/apartments")
MODEL = ROOT / "frontier/datasets/b0-46c28a792e87f72e-mbq-guard-base-1212"
INPUTS = json.loads((MODEL / "inputs.json").read_text())
DATA = ROOT / "pipeline/datasets"
ROWS = {"archive": "909cb2223723d2e6", "fit": "46c28a792e87f72e"}
OUT = Path("output/floors")
DB = dict(threads=2, memory_limit="1450MB", preserve_insertion_order=False)
WORD = r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth)"
FLOOR = rf"\b(?:[1-9][0-9]?(?:st|nd|rd|th)?|{WORD})[- ]*(?:floor|fl\b)|\bfloor[ :#]+[1-9][0-9]?\b"
FLIGHT = r"\b(?:[1-9]|one|two|three|four|five|six|seven|eight|nine)[- ]+flights?\b"


def scan(c, tag):
    source = DATA / f"rows-{ROWS[tag]}.parquet"
    path = OUT / f"{tag}.parquet"
    c.sql(f"""create temp table hints as
        select listing_id,regexp_matches(t,'{FLOOR}') as ordinal,
               regexp_matches(t,'{FLIGHT}') as flight
        from (select listing_id,lower(regexp_replace(txt,'[[:space:]]+',' ','g')) as t
              from 'output/identity/{tag}.parquet')""")
    c.sql(f"""copy (select s.listing_id,s.building,s.split_unit,s.page,
           s.floor_status,s.listed_floor,s.building_floor_count,s.elevator,s.price_at,
           md5_number_lower(s.building)%2 as fold,coalesce(h.ordinal,false) as ordinal,
           coalesce(h.flight,false) as flight
         from '{source}' s left join hints h using(listing_id) order by s.listing_id)
         to '{path}' (format parquet,compression zstd)""")
    print(
        tag,
        c.sql(f"""select floor_status,count(*),countif(ordinal),countif(flight),countif(ordinal and flight)
                 from '{path}' group by all order by 2 desc""").fetchall(),
        flush=True,
    )
    c.sql(f"""copy (select f.listing_id,t.txt,t.display_unit from '{path}' f join 'output/identity/{tag}.parquet' t
          using(listing_id) where f.ordinal or f.flight order by f.listing_id)
          to '{OUT}/{tag}-copy.parquet' (format parquet,compression zstd)""")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=ROWS)
    OUT.mkdir(exist_ok=True)
    with duckdb.connect(config=DB) as db:
        db.sql("set timezone='UTC'")
        scan(db, p.parse_args().tag)
