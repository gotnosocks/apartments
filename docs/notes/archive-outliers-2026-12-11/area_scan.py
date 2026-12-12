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
    if a.tag == "archive":
        with duckdb.connect(config=DB) as db:
            from sample import DATA

            db.sql("set timezone='UTC'")
            print(
                "Matched to earlier months, within 10%, over 30% away",
                db.sql(f"""select count(*),countif(abs(prev-proposed)<=.10*prev),
                    countif(abs(prev-proposed)>.30*prev) from (
                    select a.listing_id,median(b.square_feet) prev,a.proposed
                    from '{OUT}/archive-size-{a.fold}.parquet' a
                    join '{DATA}/rows-909cb2223723d2e6.parquet' b
                    on a.building=b.building and a.split_unit=b.split_unit
                    and a.bedrooms=b.bedrooms and strftime(b.price_at,'%Y-%m')<a.ym
                    where a.square_feet is null and b.square_feet is not null group by all)""").fetchone(),
            )
