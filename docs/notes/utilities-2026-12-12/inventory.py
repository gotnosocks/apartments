"""Enumerate explicit billing terms across both full archives. Never read a price."""

import argparse
from pathlib import Path

import duckdb

OUT = Path("output/utilities")
DB = dict(threads=1, memory_limit="1800MB", preserve_insertion_order=False)
TAGS = dict(archive="909cb2223723d2e6", fit="46c28a792e87f72e")
DATA = Path("/data1/apartments/pipeline/datasets")
POSSIBLE = (
    r"(?i)\b(?:heating|heat|hot water|gas|electricity|electric|utilities|utility)\b"
)
BILL = r"(?i)\b(?:includ(?:e[ds]?|ing)|pay(?:s|ing)?|responsible|covered|extra|separate(?:ly)?|own|plus|additional|excluding|except|free)\b"


def build(c, tag):
    c.sql(f"""copy (select t.listing_id,t.txt,r.building,md5_number_lower(r.building)%2 as fold,
        year(r.price_at) as yr,r.bedrooms
        from 'output/identity/{tag}.parquet' t join '{DATA}/rows-{TAGS[tag]}.parquet' r using(listing_id)
        where regexp_matches(t.txt,'{POSSIBLE}') and regexp_matches(t.txt,'{BILL}'))
        to '{OUT}/{tag}.parquet' (format parquet,compression zstd,row_group_size 12288)""")
    print(
        tag,
        c.sql(f"""select count(*),count(distinct listing_id),count(distinct building)
                    from '{OUT}/{tag}.parquet'""").fetchone(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=TAGS)
    tag = p.parse_args().tag
    OUT.mkdir(exist_ok=True, parents=True)
    with duckdb.connect(config=DB) as c:
        c.sql(f"set temp_directory='{OUT}/spill'")
        build(c, tag)
