"""Retrieve bedroom claims obscured by articles and room-level syntax. No price fields."""

from pathlib import Path
import argparse
import duckdb

OUT = Path("output/claims")
ROOT = Path("/data1/apartments")
FIT = ROOT / "frontier/datasets/b0-46c28a792e87f72e-mbq-fractional-1211"
ARCHIVE = ROOT / "pipeline/datasets/rows-909cb2223723d2e6.parquet"
DB = dict(threads=2, memory_limit="1350MB", preserve_insertion_order=False)
# Limit the initial scan to ads naming the count immediately below or above the coded one.
NUMBER = [
    "studio",
    "(?:1|one)",
    "(?:2|two)",
    "(?:3|three)",
    "(?:4|four)",
    "(?:5|five)",
    "(?:6|six)",
]


def pattern(n):
    bed = r"[-\s]?(?:bed\s?rooms?|beds?|brs?|bds?|bdrms?)"
    return rf"\b{NUMBER[n]}{bed if n else ''}\b"


def extract(c, tag):
    source = ARCHIVE if tag == "archive" else FIT / "rows.parquet"
    keep = (
        "true"
        if tag == "archive"
        else "(bed_text is null or isnan(bed_text)) and not bed_flex_at and not bed_text_more and not bed_text_fewer"
    )
    cond = " or ".join(
        f"(abs(bedrooms-{n})=1 and regexp_matches(lower(t.txt),'{pattern(n)}'))"
        for n in range(7)
    )
    c.sql(f"""copy (select listing_id,building,bedrooms,md5_number_lower(building)%2 as fold,
                 t.txt as description
              from '{source}' s join 'output/identity/{tag}.parquet' t using(listing_id)
              where {keep} and t.txt is not null and ({cond})
              order by listing_id) to '{OUT}/{tag}.parquet' (format parquet,compression zstd)""")
    print(
        tag,
        c.sql(
            f"select bedrooms,count(*) from '{OUT}/{tag}.parquet' group by all order by 1"
        ).fetchall(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=["archive", "fit"])
    OUT.mkdir(exist_ok=True)
    with duckdb.connect(config=DB) as c:
        c.sql("set timezone='UTC'")
        extract(c, p.parse_args().tag)
