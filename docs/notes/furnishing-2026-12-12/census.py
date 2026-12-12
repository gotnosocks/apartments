"""Inventory furnishing language for all archived and model ads without prices."""

from pathlib import Path
import argparse
import sys

import duckdb

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "identity-quality-2026-12-11")
)
from snapshot import DATA, FILES, OUT as EVIDENCE

OUT = Path("output/furnishing")
DB = dict(threads=2, memory_limit="650MB", preserve_insertion_order=False)
CUE = r"(?i)\b(?:un[- ]?)?furnish(?:ed|ing|ings)?\b|\bfurniture\b"


def census(c, tag):
    rows, ads, _ = FILES[tag]
    c.sql(f"""create temp table mentions as
         select listing_id,txt from '{EVIDENCE}/{tag}.parquet' where regexp_matches(txt,'{CUE}')""")
    c.sql(f"""copy (select m.listing_id,m.txt,r.building,r.price_at,r.bedrooms,
               md5_number_lower(r.building)%2 as fold,a.furnished,a.short_term
           from mentions m join '{DATA}/rows-{rows}.parquet' r using(listing_id)
             join '{DATA}/ads-{ads}.parquet' a using(listing_id)
           order by m.listing_id) to '{OUT}/{tag}.parquet' (format parquet,compression zstd)""")
    print(
        tag,
        c.sql(rf"""select count(*),count(distinct listing_id),count(distinct building),
               countif(furnished),countif(short_term),countif(regexp_matches(txt,'(?i)\bfurnished\b'))
               from '{OUT}/{tag}.parquet'""").fetchone(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=FILES)
    tag = p.parse_args().tag
    OUT.mkdir(exist_ok=True, parents=True)
    with duckdb.connect(config=DB) as c:
        c.sql(f"set temp_directory='{OUT}/spill'")
        census(c, tag)
