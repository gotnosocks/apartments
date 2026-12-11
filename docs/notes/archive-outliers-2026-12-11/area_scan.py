"""Apply the text-only candidate to discovery or confirmation buildings."""

import argparse
from sample import OUT, DB
from rentfrontier.interior_area import interior_area
import duckdb


def scan(fold, tag):
    with duckdb.connect(config=DB) as c:
        c.create_function("interior_area", interior_area, null_handling="special")
        path = OUT / f"{tag}-size-{fold}.parquet"
        c.sql(rf"""copy (with found as (
            select * exclude(txt), interior_area(txt,bedrooms) as proposed
            from '{OUT}/{tag}-signals.parquet' where fold={fold} and
            regexp_matches(txt,'(?i)[0-9][0-9,]{{2,4}}\s*(sq[. ]*f|sf\b|square[ ]*f)'))
            select * from found where proposed is not null order by listing_id) to '{path}' (format parquet)""")
        print(
            tag,
            fold,
            c.sql(f"""select count(*),count(square_feet),countif(proposed=square_feet),
            countif(abs(proposed-square_feet)<=0.1*square_feet),countif(square_feet is null)
            from '{path}'""").fetchone(),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fold", type=int, choices=[0, 1])
    parser.add_argument("tag", choices=["fit", "archive"])
    a = parser.parse_args()
    scan(a.fold, a.tag)
