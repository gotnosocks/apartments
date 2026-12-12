"""Build a rent-free candidate table from each independent history snapshot."""

import argparse
from pathlib import Path

import duckdb

ROOT = Path("/data1/apartments")
DATA = ROOT / "pipeline/datasets"
OUT = Path("output/area")
DB = dict(threads=3, memory_limit="2300MB", preserve_insertion_order=False)
BUILDS = {"archive": "909cb2223723d2e6", "fit": "46c28a792e87f72e"}
BASE = (
    ROOT
    / "frontier/runs/drift-building-phase-unitkn-ablate-b0-onefit-bc41e4b1-mbq-frac-1211b"
)
MENTION = r"[1-9][0-9,]{2,4}[ +~./-]{0,6}(?:sq[ .-]*(?:f|uare)|sf\b|s\.f\b|ft²)"


def inventory(c, tag):
    OUT.mkdir(exist_ok=True, parents=True)
    c.sql("set timezone='UTC'")
    path = OUT / f"{tag}-mentions.parquet"
    c.sql(f"""copy (select r.listing_id,r.building,r.split_unit,r.price_at,r.bedrooms,
        r.full_baths,r.half_baths,r.square_feet, md5_number_lower(r.building)%2 fold,
        r.listed_floor,a.txt from '{DATA}/rows-{BUILDS[tag]}.parquet' r
        join (select listing_id,txt from 'output/identity/{tag}.parquet'
        where regexp_matches(txt,'{MENTION}','i')) a using(listing_id)
        order by listing_id) to '{path}' (format parquet,compression zstd)""")
    print(
        tag,
        c.sql(f"""select fold,count(*),count(square_feet),count(*)-count(square_feet)
            from '{path}' group by 1 order by 1""").fetchall(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=BUILDS)
    with duckdb.connect(config=DB) as db:
        inventory(db, p.parse_args().tag)
